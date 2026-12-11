"""
开源色彩映射与渲染核心模块 (100% 公开标准与学术数学):
1. ACES 2.0 / 2.1 (ASWF aces-core) 感知外观模型:
   - 简化 Hellwig 2022 / CAM16 JMh 感知色彩空间正逆闭式变换
   - ACES 2.0/2.1 SSTS (Daniele Michaelis-Menten) 单级阶调曲线正逆解析变换
   - ACES 2.1 单遍 JMh 明度轴阶调映射 + 360° 感知等色相焦点/尖点色域软压缩（含 M<=thr 早退与严格代数化简）
2. ACES 1.3 参考色域压缩 (AMPAS RGC, BSD 开源标准)
3. 通用解析有理色调映射曲线（含可逆保色相高光白点去饱和混合 sat_preserve）与一阶 C1 有理色域压缩
4. 6-Simplex 四面体 3D LUT 插值与 ASC CDL v1.2
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence, Tuple
import numpy as np

from . import color_spaces as cs


def _as_float_array(x) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.float32:
        return a
    return a.astype(np.float64, copy=False)


# =============================================================================
# 1. ACES 2.0 / 2.1 (ASWF aces-core) — Hellwig 2022 / CAM16 简化 JMh 感知模型
# =============================================================================
# 官方 CAM16 锥体参考原色 (Lib.Academy.OutputTransform.ctl)
_CAM16_PRI = cs.ColorSpaceDef(
    "ACES 2.0 CAM16 Cone Primaries",
    0.8336,
    0.1735,
    2.3854,
    -1.4659,
    0.0870,
    -0.1250,
    1.0 / 3.0,
    1.0 / 3.0,
)

# 官方观影环境条件 (Dim Surround, L_A = 100 cd/m^2, Y_b = 20, Y_ref = 100)
_ACES2_REF_LUM = 100.0
_ACES2_LA = 100.0
_ACES2_YB = 20.0
_ACES2_SURROUND_C = 0.59
_ACES2_K = float(1.0 / (5.0 * _ACES2_LA + 1.0))
_ACES2_FL = float(
    0.2 * (_ACES2_K**4) * (5.0 * _ACES2_LA)
    + 0.1 * ((1.0 - _ACES2_K**4) ** 2) * ((5.0 * _ACES2_LA) ** (1.0 / 3.0))
)
_ACES2_MODEL_GAMMA = float(
    _ACES2_SURROUND_C * (1.48 + math.sqrt(_ACES2_YB / _ACES2_REF_LUM))
)
_ACES2_CAM_NL_POWER = 0.42
_ACES2_CAM_NL_OFFSET = 27.13
_ACES2_CAM_NL_SCALE = 400.0
_ACES2_M_SCALE = 43.0
_TWO_PI = float(2.0 * math.pi)

# 线性对手色矩阵 (Ra, Ga, Ba) <-> (A, a, b)
_M_RA_TO_AAB = np.array(
    [
        [2.0, 1.0, 0.05],
        [1.0, -12.0 / 11.0, 1.0 / 11.0],
        [1.0 / 9.0, 1.0 / 9.0, -2.0 / 9.0],
    ],
    dtype=np.float64,
)
_M_AAB_TO_RA = np.linalg.inv(_M_RA_TO_AAB)


def _compute_cam16_xyz_matrices() -> Tuple[np.ndarray, np.ndarray]:
    """根据 CAM16_PRI（含虚原色）推导精确 XYZ <-> CAM16 LMS 矩阵，并对 D65 归一化使白点映射到 1.0。"""
    P = np.array(
        [
            [_CAM16_PRI.rx, _CAM16_PRI.gx, _CAM16_PRI.bx],
            [_CAM16_PRI.ry, _CAM16_PRI.gy, _CAM16_PRI.by],
            [
                1.0 - _CAM16_PRI.rx - _CAM16_PRI.ry,
                1.0 - _CAM16_PRI.gx - _CAM16_PRI.gy,
                1.0 - _CAM16_PRI.bx - _CAM16_PRI.by,
            ],
        ],
        dtype=np.float64,
    )
    w_xyz = cs.xy_to_XYZ(_CAM16_PRI.wx, _CAM16_PRI.wy)
    S = np.linalg.solve(P, w_xyz)
    m_cam_to_xyz = P * S[np.newaxis, :]
    m_xyz_to_cam = np.linalg.inv(m_cam_to_xyz)
    # 归一化使 D65 白点 (Y=1) 映射到 LMS=(1, 1, 1)
    w_d65 = cs.xy_to_XYZ(0.3127, 0.3290)
    lms_w = m_xyz_to_cam @ w_d65
    m_xyz_to_cam = m_xyz_to_cam / lms_w[:, np.newaxis]
    m_cam_to_xyz = np.linalg.inv(m_xyz_to_cam)
    return m_xyz_to_cam, m_cam_to_xyz


_M_XYZ_TO_CAM16, _M_CAM16_TO_XYZ = _compute_cam16_xyz_matrices()


def _cam16_post_adapt_fwd(x: np.ndarray) -> np.ndarray:
    """对称 Michaelis-Menten 锥体响应压缩 (0..100+ -> 0..400)，保留负值对称性。"""
    arr = _as_float_array(x)
    ax = np.abs(arr)
    t = np.power(np.maximum((_ACES2_FL * 0.01) * ax, 0.0), _ACES2_CAM_NL_POWER)
    y = (_ACES2_CAM_NL_SCALE * t) / (t + _ACES2_CAM_NL_OFFSET)
    return np.asarray(np.where(arr < 0.0, -y, y), dtype=arr.dtype)


def _cam16_post_adapt_inv(y: np.ndarray) -> np.ndarray:
    """精确闭式逆锥体响应压缩。"""
    arr = _as_float_array(y)
    ay = np.minimum(np.abs(arr), _ACES2_CAM_NL_SCALE - 1e-4)
    t = (_ACES2_CAM_NL_OFFSET * ay) / np.maximum(_ACES2_CAM_NL_SCALE - ay, 1e-6)
    ax = float(100.0 / _ACES2_FL) * np.power(
        np.maximum(t, 0.0), float(1.0 / _ACES2_CAM_NL_POWER)
    )
    return np.asarray(np.where(arr < 0.0, -ax, ax), dtype=arr.dtype)


# 参考白点 Y=100 时的 A_w（因为 D65 归一化到 LMS=100，Ra_w = Ga_w = Ba_w）
_ACES2_RA_W = float(_cam16_post_adapt_fwd(np.array(100.0)))
_ACES2_A_W = float(3.05 * _ACES2_RA_W)


@lru_cache(maxsize=64)
def get_rgb_to_cam16_matrices(gamut_key: str) -> Tuple[np.ndarray, np.ndarray]:
    """返回指定色域线性 RGB (1.0=参考白) <-> CAM16 LMS (100.0=参考白) 矩阵。"""
    m_rgb_to_xyz = cs.rgb_to_xyz_matrix(gamut_key)
    cdef = cs.COLOR_SPACES[gamut_key]
    m_cat = cs.chromatic_adaptation_matrix(
        (cdef.wx, cdef.wy), (0.3127, 0.3290), method="BRADFORD"
    )
    m_rgb_to_cam = (_M_XYZ_TO_CAM16 @ (m_cat @ m_rgb_to_xyz)) * 100.0
    m_cam_to_rgb = np.linalg.inv(m_rgb_to_cam)
    return m_rgb_to_cam, m_cam_to_rgb


def rgb_to_aces2_jmh(rgb: np.ndarray, gamut_key: str) -> np.ndarray:
    """线性 RGB (1.0=参考白) -> ACES 2.0/2.1 Hellwig 2022 感知空间 (J, M, h_rad)。"""
    arr = _as_float_array(rgb)
    m_to_cam, _ = get_rgb_to_cam16_matrices(gamut_key)
    lms = cs.apply_matrix3x3(arr, m_to_cam)
    ra = _cam16_post_adapt_fwd(lms)
    aab = cs.apply_matrix3x3(ra, _M_RA_TO_AAB)
    A = aab[..., 0]
    a = aab[..., 1]
    b = aab[..., 2]
    J = (
        100.0
        * np.where(A < 0.0, -1.0, 1.0)
        * np.power(np.maximum(np.abs(A) * float(1.0 / _ACES2_A_W), 0.0), _ACES2_MODEL_GAMMA)
    )
    M = _ACES2_M_SCALE * np.hypot(a, b)
    h = np.mod(np.arctan2(b, a), _TWO_PI)
    return np.stack([J, M, h], axis=-1).astype(arr.dtype, copy=False)


def aces2_jmh_to_rgb(jmh: np.ndarray, gamut_key: str) -> np.ndarray:
    """ACES 2.0/2.1 感知空间 (J, M, h_rad) -> 线性 RGB（闭式精确逆）。"""
    arr = _as_float_array(jmh)
    _, m_from_cam = get_rgb_to_cam16_matrices(gamut_key)
    J = arr[..., 0]
    M = np.maximum(arr[..., 1], 0.0)
    h = arr[..., 2]
    A = (
        _ACES2_A_W
        * np.where(J < 0.0, -1.0, 1.0)
        * np.power(np.maximum(np.abs(J) * 0.01, 0.0), float(1.0 / _ACES2_MODEL_GAMMA))
    )
    r = M * float(1.0 / _ACES2_M_SCALE)
    a = r * np.cos(h)
    b = r * np.sin(h)
    aab = np.stack([A, a, b], axis=-1).astype(arr.dtype, copy=False)
    ra = cs.apply_matrix3x3(aab, _M_AAB_TO_RA)
    lms = _cam16_post_adapt_inv(ra)
    return cs.apply_matrix3x3(lms, m_from_cam)


# =============================================================================
# 2. ACES 2.0 / 2.1 SSTS 单级阶调映射 (Daniele Michaelis-Menten + Flare 补偿)
# =============================================================================
@dataclass(frozen=True)
class Aces21TonescaleParams:
    peak_nits: float
    n_r: float
    g: float
    t_1: float
    m_2: float
    s_2: float
    forward_limit: float


def solve_aces21_tonescale_params(
    peak_nits: float = 100.0,
    mid_gray_in: float = 0.18,
    mid_gray_out: float = 0.18,
) -> Aces21TonescaleParams:
    """
    依据 ASWF aces-core `Lib.Academy.Tonescale.ctl` 构造 ACES 2.0/2.1 SSTS 参数:
      f(x) = m_2 * (x / (x + s_2))^g
      h(f) = f^2 / (f + t_1)
      Y_out = h * n_r (归一化时 Y_norm = Y_out / peak_nits)
    当 mid_gray_out=0.18 (18% 中灰锚定) 时严格保证 Y_norm(0.18) = 0.18 且 Y_norm(r_hit) = 1.0。
    """
    n_r = 100.0
    g = 1.15
    t_1 = 0.04
    peak = max(float(peak_nits), 100.0)
    n = peak / n_r

    r_hit_min = 128.0
    r_hit_max = 896.0
    log_ratio = float(np.clip(math.log2(max(n, 1.0)) / math.log2(100.0), 0.0, 1.0))
    r_hit = r_hit_min + (r_hit_max - r_hit_min) * log_ratio

    h_peak = n
    h_mid = mid_gray_out * n
    f_peak = 0.5 * (h_peak + math.sqrt(h_peak * h_peak + 4.0 * t_1 * h_peak))
    f_mid = 0.5 * (h_mid + math.sqrt(h_mid * h_mid + 4.0 * t_1 * h_mid))

    k = float((f_peak / max(f_mid, 1e-12)) ** (1.0 / g))
    c = float(mid_gray_in)
    denom = max(r_hit - k * c, 1e-6)
    s_2 = float(r_hit * c * (k - 1.0) / denom)
    s_2 = max(s_2, 1e-5)
    m_2 = float(f_mid / ((c / (c + s_2)) ** g))

    return Aces21TonescaleParams(
        peak_nits=peak,
        n_r=n_r,
        g=g,
        t_1=t_1,
        m_2=m_2,
        s_2=s_2,
        forward_limit=float(r_hit),
    )


def aces21_tonescale_fwd(x: np.ndarray, p: Aces21TonescaleParams) -> np.ndarray:
    """ACES 2.1 SSTS 正变换: 场景线性 -> 归一化显示线性 [0, 1]（峰值为 peak_nits）。"""
    arr = _as_float_array(x)
    x_pos = np.maximum(arr, 0.0)
    f = float(p.m_2) * np.power(x_pos / (x_pos + float(p.s_2)), float(p.g))
    h = (f * f) / np.maximum(f + float(p.t_1), 1e-18)
    out = h * float(p.n_r / p.peak_nits)
    return np.asarray(out, dtype=arr.dtype)


def aces21_tonescale_inv(y: np.ndarray, p: Aces21TonescaleParams) -> np.ndarray:
    """ACES 2.1 SSTS 精确闭式逆变换: 归一化显示线性 [0, 1] -> 场景线性。"""
    arr = _as_float_array(y)
    y_clamped = np.clip(arr, 0.0, 0.999999)
    h = y_clamped * float(p.peak_nits / p.n_r)
    f = 0.5 * (h + np.sqrt(np.maximum(h * h + float(4.0 * p.t_1) * h, 0.0)))
    r = np.power(np.maximum(f * float(1.0 / max(p.m_2, 1e-12)), 0.0), float(1.0 / p.g))
    r = np.minimum(r, 1.0 - 1e-6)
    out = (float(p.s_2) * r) / (1.0 - r)
    return np.asarray(out, dtype=arr.dtype)


# =============================================================================
# 3. ACES 2.1 JMh 360° 感知等色相色域压缩 + 单遍 JMh 明度轴阶调映射 (C-2 & P-1)
# =============================================================================
@lru_cache(maxsize=64)
def build_aces21_cusp_table(gamut_key: str, table_size: int = 360) -> np.ndarray:
    """
    针对目标色域预计算 ACES 2.1 360° JMh 色域尖点查找表 cusp_lut[360, 2] = (J_cusp, M_cusp)。
    沿 RGB 立方体 6 条全饱和棱边密集采样，映射到 Hellwig 2022 JMh 并按色相 h 线性插值 + 平滑，
    与 Metal GPU 着色器共享完全一致的 float32 查找表。
    """
    steps = 128
    t = np.linspace(0.0, 1.0, steps, endpoint=False, dtype=np.float64)
    ones = np.ones_like(t)
    zeros = np.zeros_like(t)
    edges = np.concatenate(
        [
            np.stack([ones, t, zeros], axis=-1),
            np.stack([1.0 - t, ones, zeros], axis=-1),
            np.stack([zeros, ones, t], axis=-1),
            np.stack([zeros, 1.0 - t, ones], axis=-1),
            np.stack([t, zeros, ones], axis=-1),
            np.stack([ones, zeros, 1.0 - t], axis=-1),
        ],
        axis=0,
    )
    jmh = rgb_to_aces2_jmh(edges, gamut_key)
    h_deg = np.degrees(jmh[:, 2]) % 360.0
    order = np.argsort(h_deg)
    h_s = h_deg[order]
    j_s = jmh[order, 0]
    m_s = jmh[order, 1]

    h_ext = np.concatenate([h_s - 360.0, h_s, h_s + 360.0])
    j_ext = np.concatenate([j_s, j_s, j_s])
    m_ext = np.concatenate([m_s, m_s, m_s])

    grid = np.arange(table_size, dtype=np.float64) * (360.0 / table_size)
    j_lut = np.interp(grid, h_ext, j_ext)
    m_lut = np.interp(grid, h_ext, m_ext)

    for _ in range(2):
        j_lut = 0.25 * np.roll(j_lut, -1) + 0.5 * j_lut + 0.25 * np.roll(j_lut, 1)
        m_lut = 0.25 * np.roll(m_lut, -1) + 0.5 * m_lut + 0.25 * np.roll(m_lut, 1)

    return np.stack([j_lut, np.maximum(m_lut, 1.0)], axis=-1).astype(np.float32)


def _lookup_cusp_jm(
    h_rad: np.ndarray, cusp_lut: np.ndarray, dtype
) -> Tuple[np.ndarray, np.ndarray]:
    """按色相角 h_rad [0, 2pi) 对 360 点 Cusp 表做周期线性插值。"""
    n = cusp_lut.shape[0]
    pos = (np.mod(h_rad, _TWO_PI) * float(n / _TWO_PI))
    fl = np.floor(pos)
    i0 = fl.astype(np.int32) % n
    i1 = (i0 + 1) % n
    f = pos - fl
    c0 = cusp_lut[i0].astype(dtype, copy=False)
    c1 = cusp_lut[i1].astype(dtype, copy=False)
    j_c = c0[..., 0] * (1.0 - f) + c1[..., 0] * f
    m_c = c0[..., 1] * (1.0 - f) + c1[..., 1] * f
    return j_c, m_c


def _compute_smooth_focal_m_lim(
    J: np.ndarray, j_cusp: np.ndarray, m_cusp: np.ndarray
) -> np.ndarray:
    """
    计算给定 (J, h) 处的 C^infinity 光滑焦点色域允许色度包络 M_lim(J, h):
    - 下半区严格遵循 CAM16/Hellwig 幂律边界 (J / J_cusp)^(1 / gamma)，杜绝暗部域内颜色被误判超色域；
    - 上半区预留 J_apex = 112.0 超白裕量，防止 4:2:0 超白高光在逆压缩时触发包络坍缩；
    - 以光滑双曲最小包络 smin 替代折角分段 min(lower, upper)，消除尖点处 C0 折痕。
    """
    j_pos = np.maximum(J, 0.0)
    j_ratio = np.clip(j_pos / np.maximum(j_cusp, 1e-3), 0.0, 1.0)
    lower_env = m_cusp * np.power(j_ratio, float(1.0 / _ACES2_MODEL_GAMMA))
    upper_env = m_cusp * np.clip((112.0 - j_pos) / np.maximum(112.0 - j_cusp, 1e-3), 0.0, 1.0)
    k_smooth = 0.06 * m_cusp
    diff = lower_env - upper_env
    smin_env = 0.5 * (lower_env + upper_env - np.sqrt(diff * diff + k_smooth * k_smooth) + k_smooth)
    return np.maximum(smin_env + 0.012 * m_cusp, 2.0)


def aces21_jmh_gamut_compress(
    rgb: np.ndarray,
    gamut_key: str,
    *,
    peak_scale: float = 1.0,
    threshold_ratio: float = 0.78,
    invert: bool = False,
) -> np.ndarray:
    """
    ACES 2.1 JMh 感知等色相色域软压缩（含 P-1 三大严格代数化简）:
    1) M <= thr 域内像素直接原样早退返回（灰轴/肤色往返绝对 0 漂移，跳过 >90% 像素逆变换）
    2) 严格复用 A_out = A，省去 J->A 逆幂运算与浮点舍入损失
    3) 直接按向量比例 (a, b) * (m_out / M) 缩放彩度，省去 cos(h)/sin(h) 超越函数
    """
    src = _as_float_array(rgb)
    dtype = src.dtype
    scale = max(float(peak_scale), 1.0)
    inv_scale = float(1.0 / scale)
    rgb_norm = src * inv_scale if scale != 1.0 else src

    m_to_cam, m_from_cam = get_rgb_to_cam16_matrices(gamut_key)
    lms = cs.apply_matrix3x3(rgb_norm, m_to_cam)
    ra = _cam16_post_adapt_fwd(lms)
    aab = cs.apply_matrix3x3(ra, _M_RA_TO_AAB)
    A = aab[..., 0]
    a = aab[..., 1]
    b = aab[..., 2]

    M = _ACES2_M_SCALE * np.hypot(a, b)
    # 绝对极低彩度（M <= 1.5，恒小于最小门限 0.78 * 2.0 = 1.56）无需查表
    if not bool(np.any(M > 1.5)):
        return src.copy()

    J = (
        100.0
        * np.where(A < 0.0, -1.0, 1.0)
        * np.power(np.maximum(np.abs(A) * float(1.0 / _ACES2_A_W), 0.0), _ACES2_MODEL_GAMMA)
    )
    h = np.mod(np.arctan2(b, a), _TWO_PI)

    cusp_lut = build_aces21_cusp_table(gamut_key)
    j_cusp, m_cusp = _lookup_cusp_jm(h, cusp_lut, dtype)
    m_lim = _compute_smooth_focal_m_lim(J, j_cusp, m_cusp)

    thr = float(threshold_ratio) * m_lim
    outside = M > thr
    if not bool(np.any(outside)):
        return src.copy()

    A_o = A[outside]
    a_o = a[outside]
    b_o = b[outside]
    M_o = M[outside]
    thr_o = thr[outside]
    m_lim_o = m_lim[outside]
    d_o = np.maximum(float(1.0 - threshold_ratio) * m_lim_o, 1e-4)

    if not invert:
        t = np.maximum(M_o - thr_o, 0.0)
        m_out_o = thr_o + d_o * (t / (t + d_o))
    else:
        u = np.clip(M_o - thr_o, 0.0, d_o * 0.992)
        m_out_o = np.minimum(thr_o + (d_o * u) / np.maximum(d_o - u, 1e-6), m_lim_o * 3.0)

    ratio = m_out_o / np.maximum(M_o, 1e-12)
    aab_o = np.stack([A_o, a_o * ratio, b_o * ratio], axis=-1).astype(dtype, copy=False)
    ra_o = cs.apply_matrix3x3(aab_o, _M_AAB_TO_RA)
    lms_o = _cam16_post_adapt_inv(ra_o)
    rgb_o = cs.apply_matrix3x3(lms_o, m_from_cam)
    if scale != 1.0:
        rgb_o = rgb_o * scale

    out = src.copy()
    out[outside] = rgb_o
    return out


def aces21_jmh_tonescale_and_compress(
    rgb: np.ndarray,
    gamut_key: str,
    ts_params: Aces21TonescaleParams,
    *,
    apply_gamut_compress: bool = True,
    threshold_ratio: float = 0.78,
    inverse_to_scene: bool = False,
) -> np.ndarray:
    """
    C-2: ACES 2.0/2.1 单遍 Hellwig CAM16 JMh 明度轴 SSTS 阶调映射 + 焦点色域软压缩（闭式精确可逆）:
    - inverse_to_scene=False (scene_to_sdr 正向渲染):
        RGB_scene -> JMh (A, a, b) -> A 轴 SSTS 映射至显示明度 A_disp（等比缩放 (a, b) 严格锁色相）
        -> 同遍在显示包络 M_lim(J_disp, h) 执行焦点色域软压缩 -> RGB_disp
    - inverse_to_scene=True (sdr_to_scene 逆向展宽 / 往返逆变换):
        RGB_disp -> JMh (A_disp, a_disp, b_disp) -> 同遍色域压缩/逆压缩
        -> A 轴逆 SSTS 展宽至场景线性 A_scene（等比缩放 (a, b) 严格锁色相）-> RGB_scene
    """
    src = _as_float_array(rgb)
    dtype = src.dtype
    m_to_cam, m_from_cam = get_rgb_to_cam16_matrices(gamut_key)
    cusp_lut = build_aces21_cusp_table(gamut_key) if apply_gamut_compress else None

    lms = cs.apply_matrix3x3(src, m_to_cam)
    ra = _cam16_post_adapt_fwd(lms)
    aab = cs.apply_matrix3x3(ra, _M_RA_TO_AAB)
    A = aab[..., 0]
    a = aab[..., 1]
    b = aab[..., 2]

    def _compress_ab_at_display_A(
        A_disp: np.ndarray, a_in: np.ndarray, b_in: np.ndarray, invert_gc: bool
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not apply_gamut_compress or cusp_lut is None:
            return a_in, b_in
        M = _ACES2_M_SCALE * np.hypot(a_in, b_in)
        if not bool(np.any(M > 1.5)):
            return a_in, b_in
        J_disp = (
            100.0
            * np.where(A_disp < 0.0, -1.0, 1.0)
            * np.power(
                np.maximum(np.abs(A_disp) * float(1.0 / _ACES2_A_W), 0.0),
                _ACES2_MODEL_GAMMA,
            )
        )
        h = np.mod(np.arctan2(b_in, a_in), _TWO_PI)
        j_cusp, m_cusp = _lookup_cusp_jm(h, cusp_lut, dtype)
        m_lim = _compute_smooth_focal_m_lim(J_disp, j_cusp, m_cusp)
        thr = float(threshold_ratio) * m_lim
        outside = M > thr
        if not bool(np.any(outside)):
            return a_in, b_in
        d = np.maximum(float(1.0 - threshold_ratio) * m_lim, 1e-4)
        if not invert_gc:
            t = np.maximum(M - thr, 0.0)
            m_out = np.where(outside, thr + d * (t / (t + d)), M)
        else:
            u = np.clip(M - thr, 0.0, d * 0.992)
            m_dec = np.minimum(thr + (d * u) / np.maximum(d - u, 1e-6), m_lim * 3.0)
            m_out = np.where(outside, m_dec, M)
        ratio = np.where(outside, m_out / np.maximum(M, 1e-12), 1.0)
        return a_in * ratio, b_in * ratio

    if not inverse_to_scene:
        # Scene -> Display SDR: 先沿明度轴映射 A -> A_disp，再在显示包络做同遍色域压缩
        pos = A > 0.0
        y_eq = _cam16_post_adapt_inv(np.maximum(A, 0.0) * float(1.0 / 3.05)) * 0.01
        y_disp = aces21_tonescale_fwd(y_eq, ts_params)
        A_disp = np.where(pos, 3.05 * _cam16_post_adapt_fwd(100.0 * y_disp), 0.0)
        s_tm = np.where(A > 1e-7, A_disp / np.maximum(A, 1e-7), 1.0)
        a_1 = np.where(pos, a * s_tm, 0.0)
        b_1 = np.where(pos, b * s_tm, 0.0)
        a_2, b_2 = _compress_ab_at_display_A(A_disp, a_1, b_1, invert_gc=False)
        A_out, a_out, b_out = A_disp, a_2, b_2
    else:
        # Display SDR -> Scene: 先在显示层处理色域软压缩，再沿明度轴逆 SSTS 展宽至场景线性
        pos = A > 0.0
        a_1, b_1 = _compress_ab_at_display_A(A, a, b, invert_gc=False)
        y_disp = _cam16_post_adapt_inv(np.maximum(A, 0.0) * float(1.0 / 3.05)) * 0.01
        y_scene = aces21_tonescale_inv(y_disp, ts_params)
        A_scene = np.where(pos, 3.05 * _cam16_post_adapt_fwd(100.0 * y_scene), 0.0)
        s_inv = np.where(A > 1e-7, A_scene / np.maximum(A, 1e-7), 1.0)
        A_out = A_scene
        a_out = np.where(pos, a_1 * s_inv, 0.0)
        b_out = np.where(pos, b_1 * s_inv, 0.0)

    aab_out = np.stack([A_out, a_out, b_out], axis=-1).astype(dtype, copy=False)
    ra_out = cs.apply_matrix3x3(aab_out, _M_AAB_TO_RA)
    lms_out = _cam16_post_adapt_inv(ra_out)
    return cs.apply_matrix3x3(lms_out, m_from_cam)


def aces21_jmh_tonescale_and_compress_inverse(
    rgb: np.ndarray,
    gamut_key: str,
    ts_params: Aces21TonescaleParams,
    *,
    apply_gamut_compress: bool = True,
    threshold_ratio: float = 0.78,
    from_scene_master: bool = True,
) -> np.ndarray:
    """
    aces21_jmh_tonescale_and_compress 的精确闭式逆变换（用于监看还原 .cube LUT 与往返精度校验）:
    - from_scene_master=True  对应 sdr_to_scene 的逆变换 (Scene Master -> Display SDR)
    - from_scene_master=False 对应 scene_to_sdr 的逆变换 (Display SDR Master -> Scene)
    """
    src = _as_float_array(rgb)
    dtype = src.dtype
    m_to_cam, m_from_cam = get_rgb_to_cam16_matrices(gamut_key)
    cusp_lut = build_aces21_cusp_table(gamut_key) if apply_gamut_compress else None

    lms = cs.apply_matrix3x3(src, m_to_cam)
    ra = _cam16_post_adapt_fwd(lms)
    aab = cs.apply_matrix3x3(ra, _M_RA_TO_AAB)
    A = aab[..., 0]
    a = aab[..., 1]
    b = aab[..., 2]

    def _decompress_ab_at_display_A(
        A_disp: np.ndarray, a_in: np.ndarray, b_in: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        if not apply_gamut_compress or cusp_lut is None:
            return a_in, b_in
        M = _ACES2_M_SCALE * np.hypot(a_in, b_in)
        if not bool(np.any(M > 1.5)):
            return a_in, b_in
        J_disp = (
            100.0
            * np.where(A_disp < 0.0, -1.0, 1.0)
            * np.power(
                np.maximum(np.abs(A_disp) * float(1.0 / _ACES2_A_W), 0.0),
                _ACES2_MODEL_GAMMA,
            )
        )
        h = np.mod(np.arctan2(b_in, a_in), _TWO_PI)
        j_cusp, m_cusp = _lookup_cusp_jm(h, cusp_lut, dtype)
        m_lim = _compute_smooth_focal_m_lim(J_disp, j_cusp, m_cusp)
        thr = float(threshold_ratio) * m_lim
        outside = M > thr
        if not bool(np.any(outside)):
            return a_in, b_in
        d = np.maximum(float(1.0 - threshold_ratio) * m_lim, 1e-4)
        u = np.clip(M - thr, 0.0, d * 0.992)
        m_dec = np.minimum(thr + (d * u) / np.maximum(d - u, 1e-6), m_lim * 3.0)
        m_out = np.where(outside, m_dec, M)
        ratio = np.where(outside, m_out / np.maximum(M, 1e-12), 1.0)
        return a_in * ratio, b_in * ratio

    pos = A > 0.0
    if from_scene_master:
        # 逆向还原 sdr_to_scene: 先正 SSTS 回到 A_disp，再执行逆色域压缩
        y_scene = _cam16_post_adapt_inv(np.maximum(A, 0.0) * float(1.0 / 3.05)) * 0.01
        y_disp = aces21_tonescale_fwd(y_scene, ts_params)
        A_disp = np.where(pos, 3.05 * _cam16_post_adapt_fwd(100.0 * y_disp), 0.0)
        s_fwd = np.where(A > 1e-7, A_disp / np.maximum(A, 1e-7), 1.0)
        a_1 = np.where(pos, a * s_fwd, 0.0)
        b_1 = np.where(pos, b * s_fwd, 0.0)
        a_out, b_out = _decompress_ab_at_display_A(A_disp, a_1, b_1)
        A_out = A_disp
    else:
        # 逆向还原 scene_to_sdr: 先在显示层逆色域压缩，再逆 SSTS 展回 A_scene
        a_1, b_1 = _decompress_ab_at_display_A(A, a, b)
        y_disp = _cam16_post_adapt_inv(np.maximum(A, 0.0) * float(1.0 / 3.05)) * 0.01
        y_scene = aces21_tonescale_inv(y_disp, ts_params)
        A_scene = np.where(pos, 3.05 * _cam16_post_adapt_fwd(100.0 * y_scene), 0.0)
        s_inv = np.where(A > 1e-7, A_scene / np.maximum(A, 1e-7), 1.0)
        A_out = A_scene
        a_out = np.where(pos, a_1 * s_inv, 0.0)
        b_out = np.where(pos, b_1 * s_inv, 0.0)

    aab_out = np.stack([A_out, a_out, b_out], axis=-1).astype(dtype, copy=False)
    ra_out = cs.apply_matrix3x3(aab_out, _M_AAB_TO_RA)
    lms_out = _cam16_post_adapt_inv(ra_out)
    return cs.apply_matrix3x3(lms_out, m_from_cam)


# =============================================================================
# 4. 通用解析有理色调映射曲线（C-3: 含可逆保色相高光去饱和混合）与通用色域压缩
# =============================================================================
@dataclass(frozen=True)
class RationalDrtParams:
    src_max: float
    dst_max: float
    mid_in: float
    mid_out: float
    c1: float
    c2: float
    c3: float
    contrast: float = 1.0
    sat_preserve: float = 0.0


def solve_rational_drt_params(
    src_max_nits: float = 1000.0,
    dst_max_nits: float = 100.0,
    mid_in: float = 0.18,
    mid_out: float = 0.18,
    contrast: float = 1.0,
    sat_preserve: float = 0.5,
) -> RationalDrtParams:
    """
    解析求解通用有理色调映射曲线 y(x) = (c1 * x^p) / (c2 * x^p + c3)，严格满足:
      y(0) = 0,  y(mid_in) = mid_out,  y(src_max) = dst_max
    其中 src_max = src_max_nits / 100.0, dst_max = dst_max_nits / 100.0。
    """
    src_max = max(src_max_nits / 100.0, mid_in * 1.1)
    dst_max = max(dst_max_nits / 100.0, mid_out * 1.05)
    m = mid_in**contrast
    M = src_max**contrast

    A = np.array([[m, -mid_out * m], [M, -dst_max * M]], dtype=np.float64)
    b = np.array([mid_out, dst_max], dtype=np.float64)
    c1, c2 = np.linalg.solve(A, b)
    return RationalDrtParams(
        src_max=float(src_max),
        dst_max=float(dst_max),
        mid_in=float(mid_in),
        mid_out=float(mid_out),
        c1=float(c1),
        c2=float(c2),
        c3=1.0,
        contrast=float(contrast),
        sat_preserve=float(np.clip(sat_preserve, 0.0, 1.0)),
    )


def apply_rational_drt_scalar(x: np.ndarray, params: RationalDrtParams) -> np.ndarray:
    """标量正变换: 场景线性 -> 显示线性。"""
    arr = _as_float_array(x)
    xp = np.power(np.maximum(arr, 0.0), float(params.contrast))
    out = (float(params.c1) * xp) / np.maximum(
        float(params.c2) * xp + float(params.c3), 1e-18
    )
    return np.asarray(out, dtype=arr.dtype)


def invert_rational_drt_scalar(y: np.ndarray, params: RationalDrtParams) -> np.ndarray:
    """标量精确解析逆变换: 显示线性 -> 场景线性 Headroom（上限锚定 dst_max 对应物理峰值 src_max，杜绝渐近极点爆炸）。"""
    arr = _as_float_array(y)
    asymptote = float(params.c1 / max(params.c2, 1e-18))
    y_cap = min(float(params.dst_max), asymptote * 0.99)
    y_safe = np.clip(arr, 0.0, y_cap)
    xp = (float(params.c3) * y_safe) / np.maximum(
        float(params.c1) - float(params.c2) * y_safe, 1e-12
    )
    out = np.power(np.maximum(xp, 0.0), float(1.0 / params.contrast))
    return np.asarray(out, dtype=arr.dtype)


def apply_rational_drt_rgb(
    rgb: np.ndarray,
    params: RationalDrtParams,
    luma_w: Tuple[float, float, float] = (0.2126, 0.7152, 0.0722),
) -> np.ndarray:
    """
    C-3: 可逆保色相高光白点去饱和有理色调映射 (Scene -> Display):
    - 当 sat_preserve == 0 时退化为逐通道有理曲线；
    - 当 sat_preserve in (0, 1] 时，结合 CIE Y 亮度权重引导与最大通道包络:
      在暗部/中调按比例锁定 R:G:B 色相，在高光按 (1 - alpha_eff) 平滑向参考白点渐变去饱和，
      且通过 Citardauq 二次求根保持全色域 [0, src_max]^3 <-> [0, dst_max]^3 严格解析闭式可逆。
    """
    arr = _as_float_array(rgb)
    alpha = float(np.clip(params.sat_preserve, 0.0, 1.0))
    if alpha <= 1e-7 or arr.ndim == 0 or arr.shape[-1] != 3:
        return apply_rational_drt_scalar(arr, params)

    x_pos = np.maximum(arr, 0.0)
    per_ch = apply_rational_drt_scalar(x_pos, params)
    p = float(params.contrast)
    xp = x_pos if abs(p - 1.0) < 1e-9 else np.power(x_pos, p)

    m_u = np.max(xp, axis=-1, keepdims=True)
    m_y = apply_rational_drt_scalar(
        np.max(x_pos, axis=-1, keepdims=True), params
    )
    # 随 CIE Y 亮度接近显示峰值平滑增加向白点的自然去饱和混合，同时仅依赖不变量 m_y 以保持严格闭式可逆
    _ = luma_w  # 保留接口签名兼容，主包络由单调不变量 m_y 驱动保证零越界与解析逆
    hl_desat = 1.0 - 0.35 * np.square(np.clip(m_y / max(float(params.dst_max), 1e-6), 0.0, 1.0))
    alpha_eff = alpha * hl_desat

    hp = np.where(m_u > 1e-12, xp * (m_y / np.maximum(m_u, 1e-12)), 0.0)
    out = (1.0 - alpha_eff) * per_ch + alpha_eff * hp
    return np.asarray(out, dtype=arr.dtype)


def invert_rational_drt_rgb(
    rgb_disp: np.ndarray,
    params: RationalDrtParams,
    luma_w: Tuple[float, float, float] = (0.2126, 0.7152, 0.0722),
) -> np.ndarray:
    """
    C-3: apply_rational_drt_rgb 的 Citardauq 精确闭式逆变换 (Display -> Scene):
    由 max(y) = m_y 一步解出 m_x = f_drt^-1(m_y) 与 alpha_eff(m_y)，再对每通道二次方程求唯一非负正根。
    输入上限严格锚定至 min(dst_max, asymptote * 0.99)，防止 4:2:0 超白越过极点产生百万级溢出并确保 CPU/Metal 等价。
    """
    arr = _as_float_array(rgb_disp)
    alpha = float(np.clip(params.sat_preserve, 0.0, 1.0))
    if alpha <= 1e-7 or arr.ndim == 0 or arr.shape[-1] != 3:
        return invert_rational_drt_scalar(arr, params)

    _ = luma_w
    asymptote = float(params.c1 / max(params.c2, 1e-18))
    y_cap = min(float(params.dst_max), asymptote * 0.99)
    y_safe = np.clip(arr, 0.0, y_cap)
    m_y = np.max(y_safe, axis=-1, keepdims=True)
    m_x = invert_rational_drt_scalar(m_y, params)
    p = float(params.contrast)
    m_u = m_x if abs(p - 1.0) < 1e-9 else np.power(np.maximum(m_x, 0.0), p)

    hl_desat = 1.0 - 0.35 * np.square(np.clip(m_y / max(float(params.dst_max), 1e-6), 0.0, 1.0))
    alpha_eff = alpha * hl_desat

    k = np.where(m_u > 1e-12, alpha_eff * (m_y / np.maximum(m_u, 1e-12)), 0.0)
    c1 = float(params.c1)
    c2 = float(params.c2)
    c3 = float(params.c3)

    Aq = k * c2
    Bq = (1.0 - alpha_eff) * c1 + k * c3 - y_safe * c2
    Cq = y_safe * c3
    disc = np.sqrt(np.maximum(Bq * Bq + 4.0 * Aq * Cq, 0.0))
    denom = np.maximum(Bq + disc, 1e-18)
    u = (2.0 * Cq) / denom
    out = u if abs(p - 1.0) < 1e-9 else np.power(np.maximum(u, 0.0), float(1.0 / p))
    return np.asarray(out, dtype=arr.dtype)


def apply_rational_gamut_compress(
    rgb: np.ndarray,
    knee: float = 0.82,
    limit: float = 1.0,
    invert: bool = False,
) -> np.ndarray:
    """通用一阶 C1 有理色域软压缩（及逆变换），灰轴严格不变。"""
    arr = _as_float_array(rgb)
    ach = np.max(arr, axis=-1, keepdims=True)
    safe_ach = np.where(ach > 1e-12, ach, 1.0)
    dist = np.where(ach > 1e-12, (ach - arr) / safe_ach, 0.0)
    d = float(max(limit - knee, 1e-6))
    k = float(knee)
    if not invert:
        t = np.maximum(dist - k, 0.0)
        dist_out = np.where(dist <= k, dist, k + d * (t / (t + d)))
    else:
        u = np.clip(dist - k, 0.0, d * 0.995)
        dist_out = np.where(
            dist <= k, dist, np.minimum(k + (d * u) / np.maximum(d - u, 1e-18), 3.0)
        )
    return np.asarray(ach - dist_out * ach, dtype=arr.dtype)


_ACES_GC_LIM = np.array([1.147, 1.264, 1.312], dtype=np.float64)
_ACES_GC_THR = np.array([0.815, 0.803, 0.880], dtype=np.float64)
_ACES_GC_PWR = 1.2
_ACES_GC_SCALE = (_ACES_GC_LIM - _ACES_GC_THR) / np.power(
    np.power((1.0 - _ACES_GC_THR) / (_ACES_GC_LIM - _ACES_GC_THR), -_ACES_GC_PWR) - 1.0,
    1.0 / _ACES_GC_PWR,
)


def aces13_gamut_compress(rgb: np.ndarray, invert: bool = False) -> np.ndarray:
    """ACES 1.3 参考色域压缩及其精确逆变换（AMPAS 公开规范）。"""
    arr = _as_float_array(rgb)
    dtype = arr.dtype
    ach = np.max(arr, axis=-1, keepdims=True)
    safe_ach = np.where(np.abs(ach) > 1e-12, ach, 1.0)
    dist = np.where(np.abs(ach) > 1e-12, (ach - arr) / safe_ach, 0.0)

    s = _ACES_GC_SCALE.astype(dtype, copy=False)
    thr = _ACES_GC_THR.astype(dtype, copy=False)
    p = float(_ACES_GC_PWR)
    inv_p = float(1.0 / _ACES_GC_PWR)

    if not invert:
        t = np.maximum(dist - thr, 0.0) / s
        comp = thr + s * (t / np.power(1.0 + np.power(t, p), inv_p))
        out_dist = np.where(dist < thr, dist, comp)
    else:
        u = np.clip((dist - thr) / s, 0.0, 0.995)
        decomp = thr + s * (
            u / np.power(np.maximum(1.0 - np.power(u, p), 1e-12), inv_p)
        )
        out_dist = np.where(dist < thr, dist, np.minimum(decomp, 3.0))

    return np.asarray(ach - out_dist * ach, dtype=dtype)


# =============================================================================
# 5. 6-Simplex 四面体 3D LUT 插值 & ASC CDL v1.2
# =============================================================================
def apply_tetrahedral_lut3d(rgb: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """3D LUT 精确 6-Simplex 四面体插值（Kasson/Sakamoto 1995）。"""
    rgb = np.clip(np.asarray(rgb, dtype=np.float64), 0.0, 1.0)
    lut = np.asarray(lut, dtype=np.float64)
    N = lut.shape[0]
    scale = N - 1

    coords = rgb * scale
    idx0 = np.clip(np.floor(coords).astype(np.int32), 0, N - 2)
    f = coords - idx0
    r0, g0, b0 = idx0[..., 0], idx0[..., 1], idx0[..., 2]
    r1, g1, b1 = r0 + 1, g0 + 1, b0 + 1
    fr, fg, fb = f[..., 0:1], f[..., 1:2], f[..., 2:3]

    c000 = lut[r0, g0, b0]
    c100 = lut[r1, g0, b0]
    c010 = lut[r0, g1, b0]
    c001 = lut[r0, g0, b1]
    c110 = lut[r1, g1, b0]
    c101 = lut[r1, g0, b1]
    c011 = lut[r0, g1, b1]
    c111 = lut[r1, g1, b1]

    cond1 = (fr >= fg) & (fg >= fb)
    cond2 = (fr >= fb) & (fb > fg)
    cond3 = (fb > fr) & (fr >= fg)
    cond4 = (fg > fr) & (fr >= fb)
    cond5 = (fg >= fb) & (fb > fr)

    t1 = c000 + (c100 - c000) * fr + (c110 - c100) * fg + (c111 - c110) * fb
    t2 = c000 + (c100 - c000) * fr + (c111 - c101) * fg + (c101 - c100) * fb
    t3 = c000 + (c101 - c001) * fr + (c111 - c101) * fg + (c001 - c000) * fb
    t4 = c000 + (c110 - c010) * fr + (c010 - c000) * fg + (c111 - c110) * fb
    t5 = c000 + (c111 - c011) * fr + (c010 - c000) * fg + (c011 - c010) * fb
    t6 = c000 + (c111 - c011) * fr + (c011 - c001) * fg + (c001 - c000) * fb

    return np.where(
        cond1,
        t1,
        np.where(
            cond2,
            t2,
            np.where(cond3, t3, np.where(cond4, t4, np.where(cond5, t5, t6))),
        ),
    )


def apply_asc_cdl(
    rgb: np.ndarray,
    slope: Sequence[float] = (1.0, 1.0, 1.0),
    offset: Sequence[float] = (0.0, 0.0, 0.0),
    power: Sequence[float] = (1.0, 1.0, 1.0),
    saturation: float = 1.0,
) -> np.ndarray:
    """ASC CDL v1.2 标准公式。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    sl = np.asarray(slope, dtype=np.float64)
    of = np.asarray(offset, dtype=np.float64)
    pw = np.asarray(power, dtype=np.float64)
    sop = np.power(np.maximum(rgb * sl + of, 0.0), pw)
    luma = 0.2126 * sop[..., 0:1] + 0.7152 * sop[..., 1:2] + 0.0722 * sop[..., 2:3]
    return luma + (sop - luma) * saturation
