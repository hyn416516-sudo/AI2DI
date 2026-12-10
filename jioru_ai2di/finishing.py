"""
高阶精修与专业交付核心模块:
1. 4:2:0 -> 4:4:4 色度重建 (3:1/1:3 MPEG-2 色度定位上采样 + 标准引导滤波 / WGIF / 3x3 彩色引导滤波 + YCbCr<->RGB 矩阵)
2. 随机多半径去色带 (单半径与多半径对称四点去色带 + 暗部自适应保护) + 频谱整形周期蓝噪声 TPDF 抖动量化
3. 高光硬裁切柔和膝点滚落 (ACES roll_white_fwd/rev、通用幂次有理肩部滚落、通用 C2 保色相 tanh 膝点滚落)
4. 专业封装元数据字节级编码器 (MOV/MP4 colr/nclc/nclx/gama/mdcv/clli/pasp、MXF CDCI/UL/ST2086、DPX 2.0 2048B 头、EXR ACES 属性)
"""

from __future__ import annotations

import struct
from functools import lru_cache
from typing import Dict, Sequence, Tuple
import numpy as np
from scipy.ndimage import uniform_filter


# =============================================================================
# 1. 4:2:0 -> 4:4:4 色度上采样、引导滤波族与 YCbCr <-> RGB 转换
# =============================================================================
# 常用 YCbCr 亮度系数 (Kr, Kb)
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
    归一化浮点 Y in [0, 1], Cb/Cr in [-0.5, 0.5] -> RGB in [0, 1]（不硬裁切以保留超域信息供后续处理）。
    """
    kr, kb = YCBCR_COEFFS[matrix.upper()]
    kg = 1.0 - kr - kb
    Y = np.asarray(y, dtype=np.float64)
    Cb = np.asarray(cb, dtype=np.float64)
    Cr = np.asarray(cr, dtype=np.float64)
    r = Y + 2.0 * (1.0 - kr) * Cr
    b = Y + 2.0 * (1.0 - kb) * Cb
    g = Y - (2.0 * kb * (1.0 - kb) / kg) * Cb - (2.0 * kr * (1.0 - kr) / kg) * Cr
    return np.stack([r, g, b], axis=-1)


def rgb_to_ycbcr(rgb: np.ndarray, matrix: str = "BT709") -> np.ndarray:
    """归一化浮点 RGB -> (H, W, 3) Y in [0, 1], Cb/Cr in [-0.5, 0.5]。"""
    kr, kb = YCBCR_COEFFS[matrix.upper()]
    kg = 1.0 - kr - kb
    arr = np.asarray(rgb, dtype=np.float64)
    r, g, b = arr[..., 0], arr[..., 1], arr[..., 2]
    y = kr * r + kg * g + kb * b
    cb = (b - y) / (2.0 * (1.0 - kb))
    cr = (r - y) / (2.0 * (1.0 - kr))
    return np.stack([y, cb, cr], axis=-1)


def normalize_yuv_planes(
    y_raw: np.ndarray,
    cb_raw: np.ndarray,
    cr_raw: np.ndarray,
    bit_depth: int = 8,
    full_range: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """将整型 Y/Cb/Cr 平面按 Video Range (SMPTE 有限电平) 或 Full Range 归一化为 Y in [0,1], Cb/Cr in [-0.5,0.5]。"""
    y_f = np.asarray(y_raw, dtype=np.float64)
    cb_f = np.asarray(cb_raw, dtype=np.float64)
    cr_f = np.asarray(cr_raw, dtype=np.float64)
    shift = bit_depth - 8
    if full_range:
        scale = float((1 << bit_depth) - 1)
        mid = float(1 << (bit_depth - 1))
        return y_f / scale, (cb_f - mid) / scale, (cr_f - mid) / scale
    y_black = float(16 << shift)
    y_span = float(219 << shift)
    c_mid = float(128 << shift)
    c_span = float(224 << shift)
    return (y_f - y_black) / y_span, (cb_f - c_mid) / c_span, (cr_f - c_mid) / c_span


def unpack_yuv420_to_444_cosited(
    y_plane: np.ndarray,
    cb_half: np.ndarray,
    cr_half: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    4:2:0 -> 4:4:4 MPEG-2 / H.264 / Rec.709 (ColorSiting=6) 垂直 3:1/1:3 + 水平左对齐线性上采样。
    支持奇数宽高裁剪安全处理。
    """
    Y = np.asarray(y_plane, dtype=np.float64)
    H, W = Y.shape
    ch, cw = cb_half.shape

    def _up_plane(c: np.ndarray) -> np.ndarray:
        c = np.asarray(c, dtype=np.float64)
        v = np.empty((ch * 2, cw), dtype=np.float64)
        idx = np.arange(ch)
        idx_prev = np.maximum(idx - 1, 0)
        idx_next = np.minimum(idx + 1, ch - 1)
        v[0::2] = 0.75 * c[idx] + 0.25 * c[idx_prev]
        v[1::2] = 0.75 * c[idx] + 0.25 * c[idx_next]
        v = v[:H, :]

        out = np.empty((H, cw * 2), dtype=np.float64)
        cidx = np.arange(cw)
        cidx_next = np.minimum(cidx + 1, cw - 1)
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
    I = np.asarray(guide, dtype=np.float64)
    p = np.asarray(src, dtype=np.float64)
    ksize = 2 * radius + 1

    mean_I = uniform_filter(I, size=ksize, mode="reflect")
    mean_p = uniform_filter(p, size=ksize, mode="reflect")
    mean_II = uniform_filter(I * I, size=ksize, mode="reflect")
    mean_Ip = uniform_filter(I * p, size=ksize, mode="reflect")

    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    cov_Ip = mean_Ip - mean_I * mean_p

    a = cov_Ip / np.maximum(0.0001, var_I + eps)
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, size=ksize, mode="reflect")
    mean_b = uniform_filter(b, size=ksize, mode="reflect")
    return mean_a * I + mean_b


def weighted_guided_filter(
    guide: np.ndarray,
    src: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
    delta: float = 1e-6,
) -> np.ndarray:
    """加权引导滤波 WGIF：边缘处方差大则有效正则项自动缩小，消除边缘色度光晕。"""
    I = np.asarray(guide, dtype=np.float64)
    p = np.asarray(src, dtype=np.float64)
    ksize = 2 * radius + 1

    mean_I = uniform_filter(I, size=ksize, mode="reflect")
    mean_p = uniform_filter(p, size=ksize, mode="reflect")
    mean_II = uniform_filter(I * I, size=ksize, mode="reflect")
    mean_Ip = uniform_filter(I * p, size=ksize, mode="reflect")

    var_I = np.maximum(0.0, mean_II - mean_I * mean_I)
    cov_Ip = mean_Ip - mean_I * mean_p

    norm_factor = float(np.mean(var_I + delta))
    eps_eff = np.where(var_I < 1e-7, eps, eps * norm_factor / (var_I + delta))

    a = cov_Ip / np.maximum(var_I + eps_eff, 1e-12)
    b = mean_p - a * mean_I

    mean_a = uniform_filter(a, size=ksize, mode="reflect")
    mean_b = uniform_filter(b, size=ksize, mode="reflect")
    return mean_a * I + mean_b


def guided_filter_color_3x3(
    guide_rgb: np.ndarray,
    src: np.ndarray,
    radius: int = 4,
    eps: float = 1e-3,
    is_fp16_guard: bool = False,
) -> np.ndarray:
    """三通道彩色引导滤波（对称 3x3 协方差伴随求逆 + FP32/FP16 行列式精度保护）。"""
    I = np.asarray(guide_rgb, dtype=np.float64)
    p = np.asarray(src, dtype=np.float64)
    ksize = 2 * radius + 1
    r, g, b = I[..., 0], I[..., 1], I[..., 2]

    mr = uniform_filter(r, size=ksize, mode="reflect")
    mg = uniform_filter(g, size=ksize, mode="reflect")
    mb = uniform_filter(b, size=ksize, mode="reflect")
    mp = uniform_filter(p, size=ksize, mode="reflect")

    s00 = np.maximum(0.0, uniform_filter(r * r, size=ksize, mode="reflect") - mr * mr) + eps
    s11 = np.maximum(0.0, uniform_filter(g * g, size=ksize, mode="reflect") - mg * mg) + eps
    s22 = np.maximum(0.0, uniform_filter(b * b, size=ksize, mode="reflect") - mb * mb) + eps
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
    det_min = 1e-7 if is_fp16_guard else 1e-14
    inv_max = 1e7 if is_fp16_guard else 1e14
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
    return mar * r + mag * g + mab * b + mbias


def reconstruct_420_to_444_guided(
    y_plane: np.ndarray,
    cb_half: np.ndarray,
    cr_half: np.ndarray,
    radius: int = 2,
    eps: float = 1e-4,
    use_wgif: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    4:2:0 -> 4:4:4 亮度引导色度重建管线:
    Stage 1: 3:1/1:3 垂直 + 水平左对齐色度定位上采样；
    Stage 2: 以全分辨率锐利亮度 Y 引导 WGIF 滤波，消除 4:2:0 彩边锯齿与渗色。
    """
    Y, cb_init, cr_init = unpack_yuv420_to_444_cosited(y_plane, cb_half, cr_half)
    fn = weighted_guided_filter if use_wgif else guided_filter_gray
    cb_rec = fn(Y, cb_init, radius=radius, eps=eps)
    cr_rec = fn(Y, cr_init, radius=radius, eps=eps)
    return Y, cb_rec, cr_rec


# =============================================================================
# 2. 随机多半径去色带 + 频谱整形周期蓝噪声 TPDF 抖动量化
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
    影院级多半径对称四点随机去色带:
    - 对每层半径 (R_k, thr_k) 取对称 4 点均值，线性梯度期望严格无偏；
    - shadow_protect=True 时，在极暗部 (I < 0.12) 自动按比例收窄阈值至最小 0.25x，
      避免将人物暗部轮廓（如下颌线、暗衣褶皱）误当成色带抹平。
    """
    out = np.asarray(img, dtype=np.float64).copy()
    if out.ndim == 3:
        return np.stack(
            [
                multi_radius_stochastic_deband(
                    out[..., c], radii, thresholds, seed + c * 97, shadow_protect=shadow_protect
                )
                for c in range(out.shape[2])
            ],
            axis=-1,
        )

    H, W = out.shape
    rng = np.random.default_rng(seed)
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.int32), np.arange(W, dtype=np.int32), indexing="ij"
    )

    for r, thr in zip(radii, thresholds):
        cur = out
        dx = rng.integers(1, max(r, 1) + 1, size=(H, W), dtype=np.int32)
        dy = rng.integers(1, max(r, 1) + 1, size=(H, W), dtype=np.int32)
        dx = np.minimum(dx, np.minimum(xx, W - 1 - xx))
        dy = np.minimum(dy, np.minimum(yy, H - 1 - yy))

        p1 = cur[yy + dy, xx + dx]
        p2 = cur[yy - dy, xx - dx]
        p3 = cur[yy - dy, xx + dx]
        p4 = cur[yy + dy, xx - dx]

        avg = 0.25 * (p1 + p2 + p3 + p4)
        max_diff = np.maximum(
            np.maximum(np.abs(cur - p1), np.abs(cur - p2)),
            np.maximum(np.abs(cur - p3), np.abs(cur - p4)),
        )
        if shadow_protect:
            eff_thr = thr * np.clip(np.abs(cur) / 0.12, 0.25, 1.0)
        else:
            eff_thr = thr
        ok = (np.abs(cur - avg) < eff_thr) & (max_diff < 1.5 * eff_thr)
        out = np.where(ok, avg, cur)
    return out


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
    src = np.asarray(img, dtype=np.float64)
    if tile is None:
        tile = get_cached_blue_noise_tile(size=128, seed=2025)
    S = tile.shape[0]
    L = float((1 << bit_depth) - 1)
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
            nc1 = tile[(yy + oy1 + c_shift) % S, (xx + ox1 + c_shift) % S]
            nc2 = tile[(yy + oy2 + c_shift) % S, (xx + ox2 + c_shift) % S]
            out[..., c] = np.clip(np.rint(src[..., c] * L + (nc1 - nc2)), 0.0, L) / L
        return out

    n1 = tile[(yy + oy1) % S, (xx + ox1) % S]
    n2 = tile[(yy + oy2) % S, (xx + ox2) % S]
    return np.clip(np.rint(src * L + (n1 - n2)), 0.0, L) / L


# =============================================================================
# 3. 高光硬裁切柔和膝点滚落 (Highlight Roll-off)
# =============================================================================
def aces_roll_white_fwd(
    x: np.ndarray, new_wht: float = 0.918, width: float = 0.5
) -> np.ndarray:
    """ACES 二次 C1 白点滚落前向函数。"""
    val = np.asarray(x, dtype=np.float64)
    x0 = -1.0
    x1 = x0 + width
    y0 = -new_wht
    y1 = x1
    m1 = x1 - x0
    a = y0 - y1 + m1
    b = 2.0 * (y1 - y0) - m1
    c = y0
    t = (-val - x0) / (x1 - x0)
    return np.where(
        t < 0.0,
        -(t * b + c),
        np.where(t > 1.0, val, -((t * a + b) * t + c)),
    )


def aces_roll_white_rev(
    y: np.ndarray, new_wht: float = 0.918, width: float = 0.5
) -> np.ndarray:
    """ACES 二次白点滚落 Citardauq 数值稳健解析逆解。"""
    val = np.asarray(y, dtype=np.float64)
    x0 = -1.0
    x1 = x0 + width
    y0 = -new_wht
    y1 = x1
    m1 = x1 - x0
    a = y0 - y1 + m1
    b = 2.0 * (y1 - y0) - m1
    c = y0 + val
    discrim = np.sqrt(np.abs(b * b - 4.0 * a * c))
    t = (2.0 * c) / np.where(np.abs(-discrim - b) > 1e-18, -discrim - b, -1e-18)
    quad_inv = -((t * (x1 - x0)) + x0)
    return np.where(-val < y0, -x0, np.where(-val > y1, val, quad_inv))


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
    i = np.clip(np.asarray(x, dtype=np.float64), 0.0, 1.0)
    i = np.power(i, p_in)
    i = np.power(
        np.maximum(0.0, (c1 + c2 * i) / np.maximum(1.0 + c3 * i, 1e-12)), p_rolloff
    )
    i = np.power(np.maximum(0.0, i * scale + offset), p_out)
    return np.clip(i, 0.0, 1.0)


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
    rgb = np.asarray(rgb, dtype=np.float64)
    d = max(ceiling - knee, 1e-6)

    def _f(v: np.ndarray) -> np.ndarray:
        return np.where(
            v <= knee, v, knee + d * np.tanh(np.maximum(v - knee, 0.0) / d)
        )

    per_ch = _f(rgb)
    if preserve_hue_mix <= 0.0:
        return per_ch
    m = np.max(rgb, axis=-1, keepdims=True)
    m_safe = np.where(m > 1e-12, m, 1.0)
    scale = np.where(m > 1e-12, _f(m) / m_safe, 1.0)
    hue_preserved = rgb * scale
    a = float(np.clip(preserve_hue_mix, 0.0, 1.0))
    return (1.0 - a) * per_ch + a * hue_preserved


def soft_clip_knee_rolloff_inv_scalar(
    y: np.ndarray,
    knee: float = 0.8,
    ceiling: float = 1.0,
) -> np.ndarray:
    """soft_clip_knee_rolloff 标量精确逆变换 (arctanh)。"""
    y = np.asarray(y, dtype=np.float64)
    d = max(ceiling - knee, 1e-6)
    u = np.clip((y - knee) / d, 0.0, 1.0 - 1e-7)
    return np.where(y <= knee, y, knee + d * np.arctanh(u))


# =============================================================================
# 4. 专业封装与元数据字节级编码器 (MOV/MP4, MXF, DPX 2.0, OpenEXR)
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
    """构造 Content Light Level Info `clli` Box (12B)。"""
    return struct.pack(">I4sHH", 12, b"clli", int(max_cll), int(max_fall))


def build_qt_pasp_atom(h_spacing: int = 1, v_spacing: int = 1) -> bytes:
    """构造 Pixel Aspect Ratio `pasp` Box (16B)。"""
    return struct.pack(">I4sII", 16, b"pasp", int(h_spacing), int(v_spacing))


def encode_smpte_timecode_bcd(
    hours: int, minutes: int, seconds: int, frames: int, drop_frame: bool = False
) -> int:
    """将 HH:MM:SS:FF 编码为 SMPTE ST 12M 32-bit BCD 整数。"""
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
    transfer_code: int = 3,  # SMPTE ST 268: 1=PrintingDensity, 2=Linear, 3=Log, 6=Rec.709
    colorimetric_code: int = 2,  # 2=User-defined / Wide Gamut, 6=Rec.709
    fps: float = 24.0,
    gamma: float = 2.4,
    timecode_hmsf: Tuple[int, int, int, int] = (1, 0, 0, 0),
    creator: str = "JIORU AI-to-DI",
) -> bytes:
    """构造严格符合 SMPTE ST 268 (DPX 2.0, Big-Endian `SDPX`) 的 2048 字节文件头。"""
    if bit_depth == 10:
        data_bytes = width * height * 4
        packing = 1  # Filled to 32-bit Method A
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
        50,  # RGB descriptor
        transfer_code,
        colorimetric_code,
        bit_depth,
        packing,
        0,
    )
    struct.pack_into(">I", hdr, 808, 2048)

    tc_bcd = encode_smpte_timecode_bcd(*timecode_hmsf)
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
    is_aces_ap0: bool = True,
    compression: str = "ZIP",
) -> dict:
    """构造 OpenEXR 属性字典（含 ACES SMPTE ST 2065-4 标志与 BCD 时间码）。"""
    return {
        "compression": compression,
        "lineOrder": "INCREASING_Y",
        "chromaticities": tuple(float(v) for v in primaries_8),
        "adoptedNeutral": (float(primaries_8[6]), float(primaries_8[7])),
        "acesImageContainerFlag": 1 if is_aces_ap0 else 0,
        "framesPerSecond": (int(fps_num), int(fps_den)),
        "timeCode": encode_smpte_timecode_bcd(*timecode_hmsf),
    }
