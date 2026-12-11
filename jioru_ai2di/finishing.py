"""
高阶精修与专业交付核心模块:
1. 4:2:0 -> 4:4:4 色度重建 (3:1/1:3 MPEG-2 & Top-Left 色度定位上采样 + 双通道融合 WGIF / 标准引导滤波 / 3x3 彩色引导滤波 + YCbCr<->RGB 矩阵)
2. 随机多半径去色带 (共享空间采样偏移 + 逐通道独立暗部自适应轮廓保护 shadow_protect=True) + 频谱整形周期蓝噪声 TPDF 抖动量化
3. 高光硬裁切柔和膝点滚落与未饱和通道梯度引导过曝高光重建 (--highlight-reconstruct)
4. 抗混叠共址色度降采样 + 单次 TV Range YCbCr 码字量化与专业封装二进制元数据编码器 (MOV/MP4 colr/gama/mdcv/clli/pasp、MXF、DPX 2.0、EXR)
"""

from __future__ import annotations

import struct
from functools import lru_cache
from typing import Dict, Sequence, Tuple
import numpy as np
from scipy.ndimage import uniform_filter


def _as_float(x) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.float32:
        return a
    return a.astype(np.float64, copy=False)


# =============================================================================
# 1. 4:2:0 -> 4:4:4 色度上采样、引导滤波族与 YCbCr <-> RGB 转换
# =============================================================================
YCBCR_COEFFS: Dict[str, Tuple[float, float]] = {
    "BT709": (0.2126, 0.0722),
    "BT601": (0.2990, 0.1140),
    "BT2020": (0.2627, 0.0593),
}


def ycbcr_to_rgb(
    y: np.ndarray,
    cb: np.ndarray,
    cr: np.ndarray,
    matrix: str = "BT709",
) -> np.ndarray:
    """
    归一化浮点 Y in [0, 1], Cb/Cr in [-0.5, 0.5] -> RGB（不硬裁切以保留超白/超黑与超域信息供后续处理）。
    """
    kr, kb = YCBCR_COEFFS[matrix.upper()]
    kg = 1.0 - kr - kb
    Y = _as_float(y)
    dtype = Y.dtype
    Cb = np.asarray(cb, dtype=dtype)
    Cr = np.asarray(cr, dtype=dtype)
    c_cr_r = float(2.0 * (1.0 - kr))
    c_cb_b = float(2.0 * (1.0 - kb))
    c_cb_g = float(2.0 * kb * (1.0 - kb) / kg)
    c_cr_g = float(2.0 * kr * (1.0 - kr) / kg)
    r = Y + c_cr_r * Cr
    b = Y + c_cb_b * Cb
    g = Y - c_cb_g * Cb - c_cr_g * Cr
    return np.stack([r, g, b], axis=-1).astype(dtype, copy=False)


def rgb_to_ycbcr(rgb: np.ndarray, matrix: str = "BT709") -> np.ndarray:
    """归一化浮点 RGB -> (H, W, 3) Y in [0, 1], Cb/Cr in [-0.5, 0.5]。"""
    kr, kb = YCBCR_COEFFS[matrix.upper()]
    kg = 1.0 - kr - kb
    arr = _as_float(rgb)
    dtype = arr.dtype
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = float(kr) * r + float(kg) * g + float(kb) * b
    cb = (b - y) * float(1.0 / (2.0 * (1.0 - kb)))
    cr = (r - y) * float(1.0 / (2.0 * (1.0 - kr)))
    return np.stack([y, cb, cr], axis=-1).astype(dtype, copy=False)


def normalize_yuv_planes(
    y_raw: np.ndarray,
    cb_raw: np.ndarray,
    cr_raw: np.ndarray,
    bit_depth: int = 8,
    full_range: bool = False,
    dtype=np.float64,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将整型 Y/Cb/Cr 平面按 Video Range (SMPTE 有限电平，保留超白 Y>235 与超黑 Y<16) 或 Full Range 归一化。"""
    y_f = np.asarray(y_raw, dtype=dtype)
    cb_f = np.asarray(cb_raw, dtype=dtype)
    cr_f = np.asarray(cr_raw, dtype=dtype)
    shift = bit_depth - 8
    if full_range:
        inv_scale = float(1.0 / ((1 << bit_depth) - 1))
        mid = float(1 << (bit_depth - 1))
        return y_f * inv_scale, (cb_f - mid) * inv_scale, (cr_f - mid) * inv_scale
    y_black = float(16 << shift)
    inv_y_span = float(1.0 / (219 << shift))
    c_mid = float(128 << shift)
    inv_c_span = float(1.0 / (224 << shift))
    return (
        (y_f - y_black) * inv_y_span,
        (cb_f - c_mid) * inv_c_span,
        (cr_f - c_mid) * inv_c_span,
    )


def unpack_yuv420_to_444_cosited(
    y_plane: np.ndarray,
    cb_half: np.ndarray,
    cr_half: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    4:2:0 -> 4:4:4 MPEG-2 / H.264 / Rec.709 (ColorSiting=6) 垂直 3:1/1:3 + 水平左对齐线性上采样。
    支持奇数宽高裁剪安全处理与 float32/float64 原生类型保持。
    """
    Y = _as_float(y_plane)
    dtype = Y.dtype
    H, W = Y.shape
    ch, cw = cb_half.shape

    idx = np.arange(ch)
    idx_prev = np.maximum(idx - 1, 0)
    idx_next = np.minimum(idx + 1, ch - 1)
    cidx = np.arange(cw)
    cidx_next = np.minimum(cidx + 1, cw - 1)

    def _up_plane(c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=dtype)
        v = np.empty((ch * 2, cw), dtype=dtype)
        v[0::2] = 0.75 * c[idx] + 0.25 * c[idx_prev]
        v[1::2] = 0.75 * c[idx] + 0.25 * c[idx_next]
        v = v[:H, :]

        out = np.empty((H, cw * 2), dtype=dtype)
        out[:, 0::2] = v[:, cidx]
        out[:, 1::2] = 0.5 * (v[:, cidx] + v[:, cidx_next])
        return out[:, :W]

    return Y, _up_plane(cb_half), _up_plane(cr_half)


def guided_filter_gray(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
) -> np.ndarray:
    """单通道标准引导滤波（带防除零下界 0.0001）。"""
    I = _as_float(guide)
    dtype = I.dtype
    p = np.asarray(src, dtype=dtype)
    ksize = 2 * radius + 1

    mean_I = uniform_filter(I, size=ksize, mode="reflect")
    mean_p = uniform_filter(p, size=ksize, mode="reflect")
    mean_II = uniform_filter(I * I, size=ksize, mode="reflect")
    mean_Ip = uniform_filter(I * p, size=ksize, mode="reflect")

    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    cov_Ip = mean_Ip - mean_I * mean_p

    a = cov_Ip / np.maximum(0.0001, var_I + float(eps))
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, size=ksize, mode="reflect")
    mean_b = uniform_filter(b, size=ksize, mode="reflect")
    return np.asarray(mean_a * I + mean_b, dtype=dtype)


def weighted_guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
    delta: float = 1e-6,
) -> np.ndarray:
    """加权引导滤波 WGIF：边缘处方差大则有效正则项自动缩小，消除边缘色度光晕。"""
    I = _as_float(guide)
    dtype = I.dtype
    p = np.asarray(src, dtype=dtype)
    ksize = 2 * radius + 1

    mean_I = uniform_filter(I, size=ksize, mode="reflect")
    mean_p = uniform_filter(p, size=ksize, mode="reflect")
    mean_II = uniform_filter(I * I, size=ksize, mode="reflect")
    mean_Ip = uniform_filter(I * p, size=ksize, mode="reflect")

    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    cov_Ip = mean_Ip - mean_I * mean_p

    norm_factor = float(np.mean(var_I, dtype=np.float64)) + float(delta)
    eps_f = float(eps)
    delta_f = float(delta)
    eps_eff = np.where(var_I < 1e-7, eps_f, (eps_f * norm_factor) / (var_I + delta_f))

    a = cov_Ip / np.maximum(var_I + eps_eff, 1e-12)
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, size=ksize, mode="reflect")
    mean_b = uniform_filter(b, size=ksize, mode="reflect")
    return np.asarray(mean_a * I + mean_b, dtype=dtype)


def guided_filter_color_3x3(
    guide_rgb: np.ndarray,
    src: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
    is_fp16_guard: bool = False,
) -> np.ndarray:
    """三通道彩色引导滤波（对称 3x3 协方差伴随求逆 + FP32/FP16 行列式精度保护，解决等亮度彩边渗色）。"""
    I = _as_float(guide_rgb)
    dtype = I.dtype
    p = np.asarray(src, dtype=dtype)
    ksize = 2 * radius + 1
    r, g, b = I[..., 0], I[..., 1], I[..., 2]
    eps_f = float(eps)

    mr = uniform_filter(r, size=ksize, mode="reflect")
    mg = uniform_filter(g, size=ksize, mode="reflect")
    mb = uniform_filter(b, size=ksize, mode="reflect")
    mp = uniform_filter(p, size=ksize, mode="reflect")

    s00 = np.maximum(0.0, uniform_filter(r * r, size=ksize, mode="reflect") - mr * mr) + eps_f
    s11 = np.maximum(0.0, uniform_filter(g * g, size=ksize, mode="reflect") - mg * mg) + eps_f
    s22 = np.maximum(0.0, uniform_filter(b * b, size=ksize, mode="reflect") - mb * mb) + eps_f
    s01 = uniform_filter(r * g, size=ksize, mode="reflect") - mr * mg
    s02 = uniform_filter(r * b, size=ksize, mode="reflect") - mr * mb
    s12 = uniform_filter(g * b, size=ksize, mode="reflect") - mg * mb

    cov_r = uniform_filter(r * p, size=ksize, mode="reflect") - mr * mp
    cov_g = uniform_filter(g * p, size=ksize, mode="reflect") - mg * mp
    cov_b = uniform_filter(b * p, size=ksize, mode="reflect") - mb * mp

    c00 = s11 * s22 - s12 * s12
    c01 = s02 * s12 - s01 * s22
    c02 = s01 * s12 - s02 * s11
    c11 = s00 * s22 - s02 * s02
    c12 = s01 * s02 - s00 * s12
    c22 = s00 * s11 - s01 * s01

    det = s00 * c00 + s01 * c01 + s02 * c02
    use_f32_guard = is_fp16_guard or (dtype == np.float32)
    det_min = 1e-7 if use_f32_guard else 1e-14
    inv_max = 1e7 if use_f32_guard else 1e14
    inv_det = np.where(
        np.abs(det) < det_min,
        np.copysign(inv_max, det),
        1.0 / np.where(np.abs(det) < det_min, 1.0, det),
    )

    ar = inv_det * (cov_r * c00 + cov_g * c01 + cov_b * c02)
    ag = inv_det * (cov_r * c01 + cov_g * c11 + cov_b * c12)
    ab = inv_det * (cov_r * c02 + cov_g * c12 + cov_b * c22)
    bias = mp - ar * mr - ag * mg - ab * mb

    mar = uniform_filter(ar, size=ksize, mode="reflect")
    mag = uniform_filter(ag, size=ksize, mode="reflect")
    mab = uniform_filter(ab, size=ksize, mode="reflect")
    mbias = uniform_filter(bias, size=ksize, mode="reflect")
    return np.asarray(mar * r + mag * g + mab * b + mbias, dtype=dtype)


def reconstruct_420_to_444_guided(
    y_plane: np.ndarray,
    cb_half: np.ndarray,
    cr_half: np.ndarray,
    radius: int = 2,
    eps: float = 1e-4,
    use_wgif: bool = True,
    chroma_mode: str | None = None,
    ycbcr_matrix: str = "BT709",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    4:2:0 -> 4:4:4 引导色度重建管线 (P-5 & V-5):
    - 支持双通道 (Cb, Cr) 共享单次亮度统计量融合滤波，减少 33% 盒滤波开销；
    - 当 chroma_mode == "guided_rgb" 时启用 3x3 彩色协方差引导滤波，消除等亮度红/蓝边缘渗色。
    """
    Y, cb_init, cr_init = unpack_yuv420_to_444_cosited(y_plane, cb_half, cr_half)
    if chroma_mode == "guided_rgb":
        rgb_guide = ycbcr_to_rgb(Y, cb_init, cr_init, matrix=ycbcr_matrix)
        cb_rec = guided_filter_color_3x3(rgb_guide, cb_init, radius=radius, eps=max(eps, 1e-4))
        cr_rec = guided_filter_color_3x3(rgb_guide, cr_init, radius=radius, eps=max(eps, 1e-4))
        return Y, cb_rec, cr_rec

    dtype = Y.dtype
    ksize = 2 * radius + 1
    eps_f = float(eps)
    delta_f = 1e-6

    # P-5: Cb 与 Cr 完全共享同一张引导图 Y 的均值、平方均值、局部方差与自适应权重分母
    mean_I = uniform_filter(Y, size=ksize, mode="reflect")
    mean_II = uniform_filter(Y * Y, size=ksize, mode="reflect")
    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)

    if use_wgif:
        norm_factor = float(np.mean(var_I, dtype=np.float64)) + delta_f
        eps_eff = np.where(var_I < 1e-7, eps_f, (eps_f * norm_factor) / (var_I + delta_f))
        inv_denom = 1.0 / np.maximum(var_I + eps_eff, 1e-12)
    else:
        inv_denom = 1.0 / np.maximum(0.0001, var_I + eps_f)

    mean_cb = uniform_filter(cb_init, size=ksize, mode="reflect")
    mean_cr = uniform_filter(cr_init, size=ksize, mode="reflect")
    cov_cb = uniform_filter(Y * cb_init, size=ksize, mode="reflect") - mean_I * mean_cb
    cov_cr = uniform_filter(Y * cr_init, size=ksize, mode="reflect") - mean_I * mean_cr

    a_cb = cov_cb * inv_denom
    b_cb = mean_cb - a_cb * mean_I
    a_cr = cov_cr * inv_denom
    b_cr = mean_cr - a_cr * mean_I

    cb_rec = uniform_filter(a_cb, size=ksize, mode="reflect") * Y + uniform_filter(
        b_cb, size=ksize, mode="reflect"
    )
    cr_rec = uniform_filter(a_cr, size=ksize, mode="reflect") * Y + uniform_filter(
        b_cr, size=ksize, mode="reflect"
    )
    return Y, np.asarray(cb_rec, dtype=dtype), np.asarray(cr_rec, dtype=dtype)


# =============================================================================
# 2. 随机多半径去色带 (R-2 暗部保护锁死 + V-3 共享采样偏移 + P-5 一维平铺向量化) & 蓝噪声抖动
# =============================================================================
def single_radius_deband(
    img: np.ndarray,
    edge_thr: float = 0.015,
    radius: int = 8,
    seed: int = 1,
    shadow_protect: bool = True,
) -> np.ndarray:
    """单半径对称四点随机去色带（无偏线性斜坡保护 + 暗部自适应门限）。"""
    return multi_radius_stochastic_deband(
        img,
        radii=(radius,),
        thresholds=(edge_thr,),
        seed=seed,
        shadow_protect=shadow_protect,
    )


def multi_radius_stochastic_deband(
    img: np.ndarray,
    radii: Sequence[int] = (6, 12, 20),
    thresholds: Sequence[float] = (0.012, 0.018, 0.024),
    seed: int = 1234,
    shadow_protect: bool = True,
) -> np.ndarray:
    """
    影院级多半径对称四点随机去色带 (R-2 & V-3 & P-5):
    - 对每层半径 (R_k, thr_k) 取对称 4 点均值，线性梯度期望严格无偏；
    - V-3: 同一像素的 R/G/B 共享同一对空间对称采样坐标 (dx, dy)，彻底消除暗部暖色边缘单通道平滑伪彩斑；
    - R-2: shadow_protect=True 时，逐通道独立在极暗部 (|I| < 0.12) 自动按比例收窄阈值至最低 0.25x，
      保证天空/背景强力去色带的同时绝不抹平人物下颌线、黑衣褶皱等暗部微弱轮廓；
    - P-5: 采用一维平铺线性索引 gather 向量化实现，支持 float32/float64 原生吞吐加速。
    """
    src = _as_float(img)
    dtype = src.dtype
    is_2d = src.ndim == 2
    cur = src.copy()
    H, W = cur.shape[:2]
    C = 1 if is_2d else cur.shape[2]

    rng = np.random.default_rng(seed)
    yy = np.arange(H, dtype=np.int32)[:, None]
    xx = np.arange(W, dtype=np.int32)[None, :]
    max_dx_bound = np.minimum(xx, W - 1 - xx)
    max_dy_bound = np.minimum(yy, H - 1 - yy)
    base_idx = yy * W + xx
    inv_shadow = float(1.0 / 0.12)

    flat = cur.reshape(H * W) if is_2d else cur.reshape(H * W, C)

    for r, thr in zip(radii, thresholds):
        rmax = max(int(r), 1)
        dx = rng.integers(1, rmax + 1, size=(H, W), dtype=np.int32)
        dy = rng.integers(1, rmax + 1, size=(H, W), dtype=np.int32)
        dx = np.minimum(dx, max_dx_bound)
        dy_w = np.minimum(dy, max_dy_bound) * W

        i1 = (base_idx + dy_w + dx).ravel()
        i2 = (base_idx - dy_w - dx).ravel()
        i3 = (base_idx - dy_w + dx).ravel()
        i4 = (base_idx + dy_w - dx).ravel()

        p1 = flat[i1]
        p2 = flat[i2]
        p3 = flat[i3]
        p4 = flat[i4]

        avg = 0.25 * (p1 + p2 + p3 + p4)
        max_diff = np.maximum(
            np.maximum(np.abs(flat - p1), np.abs(flat - p2)),
            np.maximum(np.abs(flat - p3), np.abs(flat - p4)),
        )
        thr_f = float(thr)
        if shadow_protect:
            eff_thr = thr_f * np.clip(np.abs(flat) * inv_shadow, 0.25, 1.0)
        else:
            eff_thr = thr_f
        ok = (np.abs(flat - avg) < eff_thr) & (max_diff < (1.5 * eff_thr))
        flat = np.where(ok, avg, flat).astype(dtype, copy=False)

    return flat.reshape((H, W)) if is_2d else flat.reshape((H, W, C))


def generate_blue_noise_tile(
    size: int = 64, iters: int = 12, seed: int = 2025
) -> np.ndarray:
    """频域径向高通 + 空域秩次均匀化生成严格 U(0,1) 周期可平铺蓝噪声纹理。"""
    rng = np.random.default_rng(seed)
    tile = rng.random((size, size))

    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.fftfreq(size)[None, :]
    fr2 = fx * fx + fy * fy
    hp_mask = 1.0 - np.exp(-fr2 / (2.0 * (0.18**2)))
    hp_mask[0, 0] = 0.0

    n_total = size * size
    ranks_uniform = (np.arange(n_total, dtype=np.float64) + 0.5) / n_total

    for _ in range(iters):
        F = np.fft.fft2(tile - 0.5)
        F *= hp_mask
        shaped = np.fft.ifft2(F).real
        order = np.argsort(shaped.ravel())
        out = np.empty(n_total, dtype=np.float64)
        out[order] = ranks_uniform
        tile = out.reshape((size, size))
    return tile


@lru_cache(maxsize=4)
def get_cached_blue_noise_tile(size: int = 128, seed: int = 2025) -> np.ndarray:
    """缓存 128x128 周期蓝噪声抖动表，避免视频逐帧重复生成。"""
    return generate_blue_noise_tile(size=size, iters=12, seed=seed)


def apply_tpdf_blue_noise_dither(
    img: np.ndarray,
    bit_depth: int = 10,
    tile: np.ndarray | None = None,
    temporal_frame_idx: int = 0,
) -> np.ndarray:
    """
    TPDF 蓝噪声抖动量化:
    d_tpdf = n1 - n2 in (-1, +1), E[d]=0, Var(d)=1/6，带帧间 Weyl 偏移与通道间互质错位。
    """
    src = _as_float(img)
    dtype = src.dtype
    if tile is None:
        tile = get_cached_blue_noise_tile(size=128, seed=2025)
    tile_f = tile.astype(dtype, copy=False)
    S = tile_f.shape[0]
    L = float((1 << bit_depth) - 1)
    inv_L = float(1.0 / L)
    H, W = src.shape[:2]

    ox1 = int((temporal_frame_idx * 37) % S)
    oy1 = int((temporal_frame_idx * 23) % S)
    ox2 = (ox1 + S // 2) % S
    oy2 = (oy1 + S // 2) % S

    yy = np.arange(H, dtype=np.int32)[:, None]
    xx = np.arange(W, dtype=np.int32)[None, :]

    if src.ndim == 3:
        out = np.empty_like(src)
        for c in range(src.shape[2]):
            c_shift = c * 19
            nc1 = tile_f[(yy + oy1 + c_shift) % S, (xx + ox1 + c_shift) % S]
            nc2 = tile_f[(yy + oy2 + c_shift) % S, (xx + ox2 + c_shift) % S]
            out[..., c] = np.clip(np.rint(src[..., c] * L + (nc1 - nc2)), 0.0, L) * inv_L
        return out

    n1 = tile_f[(yy + oy1) % S, (xx + ox1) % S]
    n2 = tile_f[(yy + oy2) % S, (xx + ox2) % S]
    return np.asarray(np.clip(np.rint(src * L + (n1 - n2)), 0.0, L) * inv_L, dtype=dtype)


# =============================================================================
# 2B. M-1: 抗混叠共址色度降采样 ([1, 2, 1]/4) 与 TV Range YCbCr 单次蓝噪声量化
# =============================================================================
def downsample_chroma_422_cosited(c_plane: np.ndarray) -> np.ndarray:
    """ITU-R 标准水平对称共址抗混叠低通滤波 [1, 2, 1]/4 (4:4:4 -> 4:2:2)。"""
    c = _as_float(c_plane)
    H, W = c.shape
    cw = (W + 1) // 2
    even = np.minimum(np.arange(cw) * 2, W - 1)
    left = np.maximum(even - 1, 0)
    right = np.minimum(even + 1, W - 1)
    return (0.25 * c[:, left] + 0.5 * c[:, even] + 0.25 * c[:, right]).astype(c.dtype, copy=False)


def downsample_chroma_420_antialiased(
    c_plane: np.ndarray, siting: str = "mpeg2"
) -> np.ndarray:
    """
    ITU-R 标准二维抗混叠色度下采样 (4:4:4 -> 4:2:0):
    - 水平方向统一采用 [1, 2, 1]/4 左共址抗混叠低通；
    - 垂直方向:
      * siting == "topleft" (ITU-R BT.2100 / HDR10 Type 2 左上共址): 偶行中心 [1, 2, 1]/4 滤波；
      * siting == "mpeg2"   (Rec.709 / MPEG-2 Type 0 垂直半像素居中): [1, 3, 3, 1]/8 四抽头抗混叠滤波。
    """
    h_sub = downsample_chroma_422_cosited(c_plane)
    H, _ = h_sub.shape
    ch = (H + 1) // 2
    r0 = np.minimum(np.arange(ch) * 2, H - 1)
    if siting.lower() == "topleft":
        up = np.maximum(r0 - 1, 0)
        dn = np.minimum(r0 + 1, H - 1)
        return (0.25 * h_sub[up, :] + 0.5 * h_sub[r0, :] + 0.25 * h_sub[dn, :]).astype(
            h_sub.dtype, copy=False
        )
    rm1 = np.maximum(r0 - 1, 0)
    r1 = np.minimum(r0 + 1, H - 1)
    r2 = np.minimum(r0 + 2, H - 1)
    return (
        0.125 * h_sub[rm1, :]
        + 0.375 * h_sub[r0, :]
        + 0.375 * h_sub[r1, :]
        + 0.125 * h_sub[r2, :]
    ).astype(h_sub.dtype, copy=False)


def quantize_rgb_to_tv_ycbcr_planes(
    rgb_norm: np.ndarray,
    *,
    matrix: str = "BT709",
    bit_depth: int = 10,
    subsampling: str = "444",
    chroma_siting: str = "mpeg2",
    apply_dither: bool = True,
    tile: np.ndarray | None = None,
    temporal_frame_idx: int = 0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    M-1: 将浮点 RGB 直接转换为 TV Range YCbCr 平面并仅在最终目标码字上施加一次蓝噪声 TPDF 抖动，
    彻底消除预抖动 10-bit RGB 经过 FFmpeg swscale 二次乘除截断造成的拍频摩尔纹。
    返回 (<u2, <u2, <u2) 平面元组 (Y, Cb, Cr)，可直接喂给 FFmpeg yuv444p12le/yuv444p10le/yuv422p10le/yuv420p10le。
    """
    yuv = rgb_to_ycbcr(rgb_norm, matrix=matrix)
    Y_f = yuv[..., 0]
    Cb_f = yuv[..., 1]
    Cr_f = yuv[..., 2]

    if subsampling == "422":
        Cb_f = downsample_chroma_422_cosited(Cb_f)
        Cr_f = downsample_chroma_422_cosited(Cr_f)
    elif subsampling == "420":
        Cb_f = downsample_chroma_420_antialiased(Cb_f, siting=chroma_siting)
        Cr_f = downsample_chroma_420_antialiased(Cr_f, siting=chroma_siting)

    shift = bit_depth - 8
    y_black = float(16 << shift)
    y_span = float(219 << shift)
    y_min = float(16 << shift)
    y_max = float(235 << shift)

    c_mid = float(128 << shift)
    c_span = float(224 << shift)
    c_min = float(16 << shift)
    c_max = float(240 << shift)

    y_code = y_black + y_span * Y_f
    cb_code = c_mid + c_span * Cb_f
    cr_code = c_mid + c_span * Cr_f

    if apply_dither:
        if tile is None:
            tile = get_cached_blue_noise_tile(size=128, seed=2025)
        tile_f = tile.astype(Y_f.dtype, copy=False)
        S = tile_f.shape[0]
        ox1 = int((temporal_frame_idx * 37) % S)
        oy1 = int((temporal_frame_idx * 23) % S)
        ox2 = (ox1 + S // 2) % S
        oy2 = (oy1 + S // 2) % S

        H, W = Y_f.shape
        yy = np.arange(H, dtype=np.int32)[:, None]
        xx = np.arange(W, dtype=np.int32)[None, :]
        ny1 = tile_f[(yy + oy1) % S, (xx + ox1) % S]
        ny2 = tile_f[(yy + oy2) % S, (xx + ox2) % S]
        y_code = y_code + (ny1 - ny2)

        ch, cw = Cb_f.shape
        cyy = np.arange(ch, dtype=np.int32)[:, None]
        cxx = np.arange(cw, dtype=np.int32)[None, :]
        ncb1 = tile_f[(cyy + oy1 + 19) % S, (cxx + ox1 + 19) % S]
        ncb2 = tile_f[(cyy + oy2 + 19) % S, (cxx + ox2 + 19) % S]
        ncr1 = tile_f[(cyy + oy1 + 38) % S, (cxx + ox1 + 38) % S]
        ncr2 = tile_f[(cyy + oy2 + 38) % S, (cxx + ox2 + 38) % S]
        cb_code = cb_code + (ncb1 - ncb2)
        cr_code = cr_code + (ncr1 - ncr2)

    y_u16 = np.clip(np.rint(y_code), y_min, y_max).astype("<u2")
    cb_u16 = np.clip(np.rint(cb_code), c_min, c_max).astype("<u2")
    cr_u16 = np.clip(np.rint(cr_code), c_min, c_max).astype("<u2")
    return y_u16, cb_u16, cr_u16


# =============================================================================
# 3. 高光硬裁切柔和膝点滚落与 V-5 未饱和通道梯度引导过曝高光重建
# =============================================================================
def reconstruct_clipped_highlights(
    rgb: np.ndarray,
    clip_thr: float = 0.985,
    strength: float = 1.0,
) -> np.ndarray:
    """
    V-5: 未饱和通道梯度引导过曝高光重建 (--highlight-reconstruct):
    针对 AI 生成视频/图像中单通道或双通道先顶死 255 造成的高光平顶与品红/黄断层，
    利用同位置未饱和通道的高频纹理细节平滑外推饱和通道的凸包高光，而三通道全白高光保持中性白不变。
    """
    arr = _as_float(rgb)
    if strength <= 0.0 or arr.ndim != 3 or arr.shape[2] != 3:
        return arr
    knee = float(clip_thr) - 0.05
    cmax = np.max(arr, axis=-1)
    if not bool(np.any(cmax > knee)):
        return arr

    dtype = arr.dtype
    cmin = np.min(arr, axis=-1)
    # 仅在存在至少一个未完全饱和通道的区域重建，纯白镜面高光保持中性不变
    partial_mask = (cmax > knee) & (cmin < float(clip_thr))
    if not bool(np.any(partial_mask)):
        return arr

    low_r = uniform_filter(arr[..., 0], size=9, mode="reflect")
    low_g = uniform_filter(arr[..., 1], size=9, mode="reflect")
    low_b = uniform_filter(arr[..., 2], size=9, mode="reflect")
    low = np.stack([low_r, low_g, low_b], axis=-1)
    detail = arr - low

    # 未饱和置信权重: 越远离 clip_thr 权重越高
    unsat_w = np.clip((float(clip_thr) - arr) / 0.15, 0.0, 1.0)
    w_sum = np.sum(unsat_w, axis=-1, keepdims=True)
    ref_detail = np.sum(unsat_w * detail, axis=-1, keepdims=True) / np.maximum(w_sum, 1e-6)

    sat_ramp = np.square(np.clip((arr - knee) / max(1.0 - knee, 1e-4), 0.0, 1.0))
    # 用局部色彩比与未饱和高频正向细节恢复平顶凸度（上限温和控制在 +0.25 内供后续膝点柔化）
    boost = np.clip(np.maximum(ref_detail, 0.0) * 1.35, 0.0, 0.25)
    gate = (partial_mask & (w_sum[..., 0] > 0.05))[..., None]
    reconstructed = arr + np.where(gate, sat_ramp * boost * float(strength), 0.0)
    return np.asarray(reconstructed, dtype=dtype)


def aces_roll_white_fwd(
    x: np.ndarray, new_wht: float = 0.918, width: float = 0.5
) -> np.ndarray:
    """ACES 二次 C1 白点滚落前向函数。"""
    val = _as_float(x)
    x0 = -1.0
    x1 = x0 + float(width)
    y0 = -float(new_wht)
    y1 = x1
    m1 = x1 - x0
    a = y0 - y1 + m1
    b = 2.0 * (y1 - y0) - m1
    c = y0
    t = (-val - x0) * float(1.0 / (x1 - x0))
    out = np.where(
        t < 0.0,
        -(t * b + c),
        np.where(t > 1.0, val, -((t * a + b) * t + c)),
    )
    return np.asarray(out, dtype=val.dtype)


def aces_roll_white_rev(
    y: np.ndarray, new_wht: float = 0.918, width: float = 0.5
) -> np.ndarray:
    """ACES 二次白点滚落 Citardauq 数值稳健解析逆解。"""
    val = _as_float(y)
    x0 = -1.0
    x1 = x0 + float(width)
    y0 = -float(new_wht)
    y1 = x1
    m1 = x1 - x0
    a = y0 - y1 + m1
    b = 2.0 * (y1 - y0) - m1
    c = y0 + val
    discrim = np.sqrt(np.abs(b * b - 4.0 * a * c))
    denom = np.where(np.abs(-discrim - b) > 1e-18, -discrim - b, -1e-18)
    t = (2.0 * c) / denom
    quad_inv = -((t * (x1 - x0)) + x0)
    out = np.where(-val < y0, -x0, np.where(-val > y1, val, quad_inv))
    return np.asarray(out, dtype=val.dtype)


def power_rational_rolloff(
    x: np.ndarray,
    p_in: float = 1.0,
    c1: float = 0.0,
    c2: float = 1.5,
    c3: float = 0.5,
    p_rolloff: float = 1.0,
    scale: float = 1.0,
    offset: float = 0.0,
    p_out: float = 1.0,
) -> np.ndarray:
    """幂次有理肩部滚落核。"""
    val = _as_float(x)
    i = np.clip(val, 0.0, 1.0)
    i = np.power(i, float(p_in))
    i = np.power(
        np.maximum(0.0, (float(c1) + float(c2) * i) / np.maximum(1.0 + float(c3) * i, 1e-12)),
        float(p_rolloff),
    )
    i = np.power(np.maximum(0.0, i * float(scale) + float(offset)), float(p_out))
    return np.asarray(np.clip(i, 0.0, 1.0), dtype=val.dtype)


def soft_clip_knee_rolloff(
    rgb: np.ndarray,
    knee: float = 0.8,
    ceiling: float = 1.0,
    preserve_hue_mix: float = 0.7,
) -> np.ndarray:
    """
    通用 C2 光滑保色相 tanh 高光膝点滚落:
    - x <= knee 线性直通；x > knee 按 knee + d*tanh((x-knee)/d) 平滑渐近至 ceiling。
    - preserve_hue_mix in [0, 1] 在逐通道自然去饱和与最大通道严格保色相间插值。
    """
    arr = _as_float(rgb)
    k = float(knee)
    d = float(max(ceiling - knee, 1e-6))
    inv_d = float(1.0 / d)

    def _f(v: np.ndarray) -> np.ndarray:
        return np.where(v <= k, v, k + d * np.tanh(np.maximum(v - k, 0.0) * inv_d))

    per_ch = _f(arr)
    if preserve_hue_mix <= 0.0:
        return np.asarray(per_ch, dtype=arr.dtype)
    m = np.max(arr, axis=-1, keepdims=True)
    m_safe = np.where(m > 1e-12, m, 1.0)
    scale = np.where(m > 1e-12, _f(m) / m_safe, 1.0)
    hue_preserved = arr * scale
    a = float(np.clip(preserve_hue_mix, 0.0, 1.0))
    return np.asarray((1.0 - a) * per_ch + a * hue_preserved, dtype=arr.dtype)


def soft_clip_knee_rolloff_inv_scalar(
    y: np.ndarray,
    knee: float = 0.8,
    ceiling: float = 1.0,
) -> np.ndarray:
    """soft_clip_knee_rolloff 标量精确逆变换 (arctanh)。"""
    arr = _as_float(y)
    k = float(knee)
    d = float(max(ceiling - knee, 1e-6))
    u = np.clip((arr - k) * float(1.0 / d), 0.0, 1.0 - 1e-7)
    out = np.where(arr <= k, arr, k + d * np.arctanh(u))
    return np.asarray(out, dtype=arr.dtype)


# =============================================================================
# 4. 专业封装与元数据字节级编码器 (MOV/MP4, MXF, DPX 2.0, OpenEXR, SMPTE ST 12-1)
# =============================================================================
CICP_PRESETS: Dict[str, Tuple[int, int, int]] = {
    "REC709": (1, 1, 1),
    "REC709_A": (1, 1, 1),
    "REC709_SCENE": (1, 1, 1),
    "REC709_24": (1, 2, 1),
    "SRGB": (1, 13, 1),
    "P3_D65": (12, 1, 1),
    "P3_D65_PQ": (12, 16, 9),
    "REC2020_PQ": (9, 16, 9),
    "REC2020_HLG": (9, 18, 9),
    "REC2020_SDR": (9, 14, 9),
    "UNSPECIFIED_LOG": (2, 2, 2),
}

MXF_COLOR_PRIMARIES_UL: Dict[str, bytes] = {
    "REC709": bytes.fromhex("060e2b34040101060401010103030000"),
    "P3_D65": bytes.fromhex("060e2b340401010d0401010103060000"),
    "REC2020": bytes.fromhex("060e2b340401010d0401010103040000"),
}
MXF_TRANSFER_UL: Dict[str, bytes] = {
    "REC709": bytes.fromhex("060e2b34040101010401010101020000"),
    "PQ_ST2084": bytes.fromhex("060e2b340401010d04010101010a0000"),
    "HLG": bytes.fromhex("060e2b340401010d04010101010b0000"),
    "LINEAR": bytes.fromhex("060e2b34040101060401010101060000"),
}
MXF_CODING_EQUATIONS_UL: Dict[str, bytes] = {
    "REC709": bytes.fromhex("060e2b34040101010401010102020000"),
    "REC2020": bytes.fromhex("060e2b340401010d0401010102060000"),
}


def build_qt_colr_atom(
    primaries: int,
    transfer: int,
    matrix: int,
    is_mp4_nclx: bool = False,
    full_range: bool = False,
) -> bytes:
    """构造二进制 QuickTime MOV (`nclc` 18B) 或 MP4 (`nclx` 19B) `colr` Box。"""
    if is_mp4_nclx:
        payload = struct.pack(
            ">4sHHHB", b"nclx", primaries, transfer, matrix, 0x80 if full_range else 0x00
        )
    else:
        payload = struct.pack(">4sHHH", b"nclc", primaries, transfer, matrix)
    return struct.pack(">I4s", 8 + len(payload), b"colr") + payload


def build_qt_gama_atom(gamma: float = 1.961) -> bytes:
    """构造 QuickTime `gama` Box (16.16 定点数, 12B)。"""
    return struct.pack(">I4sI", 12, b"gama", int(round(gamma * 65536.0)))


def build_qt_mdcv_atom(
    rx: float,
    ry: float,
    gx: float,
    gy: float,
    bx: float,
    by: float,
    wx: float,
    wy: float,
    max_nits: float = 1000.0,
    min_nits: float = 0.005,
) -> bytes:
    """构造 SMPTE ST 2086 `mdcv` Box (32B, 原色顺序为 G->B->R->WhitePoint)。"""
    s5 = lambda v: int(round(v * 50000.0))
    s4 = lambda v: int(round(v * 10000.0))
    payload = struct.pack(
        ">HHHHHHHHII",
        s5(gx),
        s5(gy),
        s5(bx),
        s5(by),
        s5(rx),
        s5(ry),
        s5(wx),
        s5(wy),
        s4(max_nits),
        s4(min_nits),
    )
    return struct.pack(">I4s", 8 + len(payload), b"mdcv") + payload


def build_qt_clli_atom(max_cll: int, max_fall: int) -> bytes:
    """构造 Content Light Level Info `clli` Box (12B, ISO/IEC 14496-12 / QuickTime 12B 标准变体)。"""
    return struct.pack(
        ">I4sHH",
        12,
        b"clli",
        min(max(int(max_cll), 0), 65535),
        min(max(int(max_fall), 0), 65535),
    )


def build_qt_pasp_atom(h_spacing: int = 1, v_spacing: int = 1) -> bytes:
    """构造 Pixel Aspect Ratio `pasp` Box (16B)。"""
    return struct.pack(">I4sII", 16, b"pasp", int(h_spacing), int(v_spacing))


def encode_smpte_timecode_bcd(
    hours: int, minutes: int, seconds: int, frames: int, drop_frame: bool = False
) -> int:
    """将 HH:MM:SS:FF (;FF) 编码为 SMPTE ST 12-1 32-bit BCD 整数（含 0x40 Drop-Frame 标志位）。"""
    bcd = lambda v: ((int(v) // 10) << 4) | (int(v) % 10)
    ff = bcd(frames) | (0x40 if drop_frame else 0x00)
    return (bcd(hours) << 24) | (bcd(minutes) << 16) | (bcd(seconds) << 8) | ff


def mxf_cdci_color_levels(bit_depth: int, is_full_range: bool) -> Dict[str, int]:
    """计算 SMPTE MXF CDCI 电平参数（Video Range vs Full Range）。"""
    if bit_depth < 8:
        raise ValueError("bit_depth 必须 >= 8")
    shift = bit_depth - 8
    if is_full_range:
        max_v = (1 << bit_depth) - 1
        return {"BlackRefLevel": 0, "WhiteRefLevel": max_v, "ColorRange": max_v}
    return {
        "BlackRefLevel": 16 << shift,
        "WhiteRefLevel": 235 << shift,
        "ColorRange": (224 << shift) + 1,
    }


def build_mxf_picture_descriptor(
    width: int,
    height: int,
    bit_depth: int = 10,
    subsampling: str = "422",
    is_full_range: bool = False,
    primaries_key: str = "REC2020",
    transfer_key: str = "PQ_ST2084",
    matrix_key: str = "REC2020",
    mastering_primaries_rgb: Tuple[
        Tuple[float, float], Tuple[float, float], Tuple[float, float]
    ]
    | None = None,
    mastering_wp: Tuple[float, float] = (0.3127, 0.3290),
    max_nits: float = 1000.0,
    min_nits: float = 0.005,
) -> dict:
    """构造 MXF CDCI + GenericPictureEssenceDescriptor 元数据字典（R-G-B 原色序）。"""
    sub_map = {"444": (1, 1, 0), "422": (2, 1, 0), "420": (2, 2, 6)}
    hsub, vsub, siting = sub_map[subsampling]
    levels = mxf_cdci_color_levels(bit_depth, is_full_range)
    desc = {
        "StoredWidth": width,
        "StoredHeight": height,
        "ComponentDepth": bit_depth,
        "HorizontalSubsampling": hsub,
        "VerticalSubsampling": vsub,
        "ColorSiting": siting,
        "FrameLayout": 0,
        "SignalStandard": 4 if height == 1080 else (5 if height == 720 else 0),
        **levels,
        "ColorPrimariesUL": MXF_COLOR_PRIMARIES_UL[primaries_key].hex(),
        "TransferCharacteristicUL": MXF_TRANSFER_UL[transfer_key].hex(),
        "CodingEquationsUL": MXF_CODING_EQUATIONS_UL[matrix_key].hex(),
    }
    if mastering_primaries_rgb is not None:
        desc["MasteringDisplayPrimaries"] = [
            (int(round(px * 50000)), int(round(py * 50000)))
            for px, py in mastering_primaries_rgb
        ]
        desc["MasteringDisplayWhitePointChromaticity"] = (
            int(round(mastering_wp[0] * 50000)),
            int(round(mastering_wp[1] * 50000)),
        )
        desc["MasteringDisplayMaximumLuminance"] = int(round(max_nits * 10000))
        desc["MasteringDisplayMinimumLuminance"] = int(round(min_nits * 10000))
    return desc


def build_dpx2_header_bytes(
    width: int,
    height: int,
    bit_depth: int = 10,
    transfer_code: int = 3,
    colorimetric_code: int = 2,
    fps: float = 24.0,
    gamma: float = 2.4,
    timecode_hmsf: Tuple[int, int, int, int] = (1, 0, 0, 0),
    drop_frame: bool = False,
    creator: str = "JIORU AI-to-DI",
) -> bytes:
    """构造严格符合 SMPTE ST 268 (DPX 2.0, Big-Endian `SDPX`) 的 2048 字节文件头。"""
    if bit_depth == 10:
        data_bytes = width * height * 4
        packing = 1
    elif bit_depth == 16:
        data_bytes = width * height * 6
        packing = 0
    else:
        raise ValueError(f"DPX 2.0 仅支持 10-bit 或 16-bit，收到 {bit_depth}")

    hdr = bytearray(2048)
    struct.pack_into(
        ">4sI8sI", hdr, 0, b"SDPX", 2048, b"V2.0\x00\x00\x00\x00", 2048 + data_bytes
    )
    struct.pack_into(">I", hdr, 20, 1)
    struct.pack_into(">II", hdr, 24, 1664, 384)
    cbytes = creator.encode("ascii", errors="ignore")[:99]
    hdr[160 : 160 + len(cbytes)] = cbytes

    struct.pack_into(">HHII", hdr, 768, 0, 1, width, height)
    struct.pack_into(
        ">BBBBHH",
        hdr,
        800,
        50,
        transfer_code,
        colorimetric_code,
        bit_depth,
        packing,
        0,
    )
    struct.pack_into(">I", hdr, 808, 2048)

    tc_bcd = encode_smpte_timecode_bcd(*timecode_hmsf, drop_frame=drop_frame)
    struct.pack_into(">I", hdr, 1920, tc_bcd)
    struct.pack_into(">f", hdr, 1952, float(fps))
    struct.pack_into(">f", hdr, 1960, float(gamma))
    return bytes(hdr)


def build_exr_metadata_dict(
    primaries_8: Sequence[float] = (
        0.7347,
        0.2653,
        0.0,
        1.0,
        0.0001,
        -0.0770,
        0.32168,
        0.33767,
    ),
    fps_num: int = 24,
    fps_den: int = 1,
    timecode_hmsf: Tuple[int, int, int, int] = (1, 0, 0, 0),
    drop_frame: bool = False,
    is_aces_ap0: bool = True,
    compression: str = "ZIP",
) -> dict:
    """构造 OpenEXR 属性字典（含 ACES SMPTE ST 2065-4 标志与 SMPTE ST 12-1 BCD 时间码）。"""
    return {
        "compression": compression,
        "lineOrder": "INCREASING_Y",
        "chromaticities": tuple(float(v) for v in primaries_8),
        "adoptedNeutral": (float(primaries_8[6]), float(primaries_8[7])),
        "acesImageContainerFlag": 1 if is_aces_ap0 else 0,
        "framesPerSecond": (int(fps_num), int(fps_den)),
        "timeCode": encode_smpte_timecode_bcd(*timecode_hmsf, drop_frame=drop_frame),
    }
