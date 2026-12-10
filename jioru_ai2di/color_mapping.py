"""
开源色彩映射与渲染核心模块 (100% 公开标准与学术数学):
1. ACES 2.0 / 2.1 (ASWF aces-core) 感知外观模型:
   - 简化 Hellwig 2022 / CAM16 JMh 感知色彩空间正逆闭式变换
   - ACES 2.0/2.1 SSTS (Daniele Michaelis-Menten) 单级阶调曲线正逆解析变换
   - ACES 2.1 JMh 360° 感知等色相色域尖点 (Cusp) 色域软压缩正逆闭式变换
2. ACES 1.3 参考色域压缩 (AMPAS RGC, BSD 开源标准)
3. 通用解析有理色调映射曲线与一阶 C1 有理色域压缩
4. 6-Simplex 四面体 3D LUT 插值与 ASC CDL v1.2
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import Sequence, Tuple
import numpy as np

from . import color_spaces as cs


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
_ACES2_K = 1.0 / (5.0 * _ACES2_LA + 1.0)
_ACES2_FL = (
    0.2 * (_ACES2_K**4) * (5.0 * _ACES2_LA)
    + 0.1 * ((1.0 - _ACES2_K**4) ** 2) * ((5.0 * _ACES2_LA) ** (1.0 / 3.0))
)
_ACES2_MODEL_GAMMA = _ACES2_SURROUND_C * (1.48 + np.sqrt(_ACES2_YB / _ACES2_REF_LUM))
_ACES2_CAM_NL_POWER = 0.42
_ACES2_CAM_NL_OFFSET = 27.13
_ACES2_CAM_NL_SCALE = 400.0
_ACES2_M_SCALE = 43.0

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
    ax = np.abs(x)
    t = np.power(np.maximum(_ACES2_FL * ax / 100.0, 0.0), _ACES2_CAM_NL_POWER)
    y = (_ACES2_CAM_NL_SCALE * t) / (t + _ACES2_CAM_NL_OFFSET)
    return np.where(x < 0.0, -y, y)


def _cam16_post_adapt_inv(y: np.ndarray) -> np.ndarray:
    """精确闭式逆锥体响应压缩。"""
    ay = np.minimum(np.abs(y), _ACES2_CAM_NL_SCALE - 1e-4)
    t = (_ACES2_CAM_NL_OFFSET * ay) / np.maximum(_ACES2_CAM_NL_SCALE - ay, 1e-6)
    ax = (100.0 / _ACES2_FL) * np.power(np.maximum(t, 0.0), 1.0 / _ACES2_CAM_NL_POWER)
    return np.where(y < 0.0, -ax, ax)


# 参考白点 Y=100 时的 A_w（因为 D65 归一化到 LMS=100，Ra_w = Ga_w = Ba_w）
_ACES2_RA_W = float(_cam16_post_adapt_fwd(np.array(100.0)))
_ACES2_A_W = 3.05 * _ACES2_RA_W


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
    m_to_cam, _ = get_rgb_to_cam16_matrices(gamut_key)
    lms = cs.apply_matrix3x3(rgb, m_to_cam)
    ra = _cam16_post_adapt_fwd(lms)
    aab = cs.apply_matrix3x3(ra, _M_RA_TO_AAB)
    A = aab[..., 0]
    a = aab[..., 1]
    b = aab[..., 2]
    J = (
        100.0
        * np.where(A < 0.0, -1.0, 1.0)
        * np.power(np.maximum(np.abs(A) / _ACES2_A_W, 0.0), _ACES2_MODEL_GAMMA)
    )
    M = _ACES2_M_SCALE * np.sqrt(a * a + b * b)
    h = np.mod(np.arctan2(b, a), 2.0 * np.pi)
    return np.stack([J, M, h], axis=-1)


def aces2_jmh_to_rgb(jmh: np.ndarray, gamut_key: str) -> np.ndarray:
    """ACES 2.0/2.1 感知空间 (J, M, h_rad) -> 线性 RGB（闭式精确逆）。"""
    _, m_from_cam = get_rgb_to_cam16_matrices(gamut_key)
    J = jmh[..., 0]
    M = np.maximum(jmh[..., 1], 0.0)
    h = jmh[..., 2]
    A = (
        _ACES2_A_W
        * np.where(J < 0.0, -1.0, 1.0)
        * np.power(np.maximum(np.abs(J) / 100.0, 0.0), 1.0 / _ACES2_MODEL_GAMMA)
    )
    r = M / _ACES2_M_SCALE
    a = r * np.cos(h)
    b = r * np.sin(h)
    aab = np.stack([A, a, b], axis=-1)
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

    # r_hit 随峰值亮度按对数在 [128, 896] 间缩放（源自 Lib.Academy.Tonescale.ctl）
    r_hit_min = 128.0
    r_hit_max = 896.0
    log_ratio = np.clip(np.log2(max(n, 1.0)) / np.log2(100.0), 0.0, 1.0)
    r_hit = r_hit_min + (r_hit_max - r_hit_min) * log_ratio

    # 解出对应 h_mid 与 h_peak 的 f_mid 与 f_peak（因为 h = f^2 / (f + t_1) => f = (h + sqrt(h^2 + 4*t_1*h))/2）
    h_peak = n
    h_mid = mid_gray_out * n
    f_peak = 0.5 * (h_peak + np.sqrt(h_peak * h_peak + 4.0 * t_1 * h_peak))
    f_mid = 0.5 * (h_mid + np.sqrt(h_mid * h_mid + 4.0 * t_1 * h_mid))

    # 由 (f_peak / f_mid)^(1/g) = (r_hit / (r_hit + s_2)) / (c / (c + s_2)) 精确解析求出 s_2 与 m_2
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
    x_pos = np.maximum(np.asarray(x, dtype=np.float64), 0.0)
    f = p.m_2 * np.power(x_pos / (x_pos + p.s_2), p.g)
    h = (f * f) / np.maximum(f + p.t_1, 1e-18)
    return (h * p.n_r) / p.peak_nits


def aces21_tonescale_inv(y: np.ndarray, p: Aces21TonescaleParams) -> np.ndarray:
    """ACES 2.1 SSTS 精确闭式逆变换: 归一化显示线性 [0, 1] -> 场景线性。"""
    y_clamped = np.clip(np.asarray(y, dtype=np.float64), 0.0, 0.999999)
    h = (y_clamped * p.peak_nits) / p.n_r
    f = 0.5 * (h + np.sqrt(np.maximum(h * h + 4.0 * p.t_1 * h, 0.0)))
    r = np.power(np.maximum(f / max(p.m_2, 1e-12), 0.0), 1.0 / p.g)
    r = np.minimum(r, 1.0 - 1e-6)
    return (p.s_2 * r) / (1.0 - r)


# =============================================================================
# 3. ACES 2.1 JMh 360° 感知等色相色域尖点 (Cusp) 色域软压缩 (正逆闭式可逆)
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
    # 6 条色相环棱边: R->Y->G->C->B->M->R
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

    # 首尾周期延拓以便 0..360 完美无缝插值
    h_ext = np.concatenate([h_s - 360.0, h_s, h_s + 360.0])
    j_ext = np.concatenate([j_s, j_s, j_s])
    m_ext = np.concatenate([m_s, m_s, m_s])

    grid = np.arange(table_size, dtype=np.float64) * (360.0 / table_size)
    j_lut = np.interp(grid, h_ext, j_ext)
    m_lut = np.interp(grid, h_ext, m_ext)

    # ACES 2.0 smooth_cusps 轻度 3 点周期平滑，消除 6 主色尖角处 C0 折痕
    for _ in range(2):
        j_lut = 0.25 * np.roll(j_lut, -1) + 0.5 * j_lut + 0.25 * np.roll(j_lut, 1)
        m_lut = 0.25 * np.roll(m_lut, -1) + 0.5 * m_lut + 0.25 * np.roll(m_lut, 1)

    return np.stack([j_lut, np.maximum(m_lut, 1.0)], axis=-1).astype(np.float32)


def _lookup_cusp_jm(h_rad: np.ndarray, cusp_lut: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """按色相角 h_rad [0, 2pi) 对 360 点 Cusp 表做周期线性插值。"""
    n = cusp_lut.shape[0]
    pos = (np.mod(h_rad, 2.0 * np.pi) / (2.0 * np.pi)) * n
    i0 = np.floor(pos).astype(np.int32) % n
    i1 = (i0 + 1) % n
    f = pos - np.floor(pos)
    c0 = cusp_lut[i0].astype(np.float64)
    c1 = cusp_lut[i1].astype(np.float64)
    j_c = c0[..., 0] * (1.0 - f) + c1[..., 0] * f
    m_c = c0[..., 1] * (1.0 - f) + c1[..., 1] * f
    return j_c, m_c


def aces21_jmh_gamut_compress(
    rgb: np.ndarray,
    gamut_key: str,
    *,
    peak_scale: float = 1.0,
    threshold_ratio: float = 0.78,
    invert: bool = False,
) -> np.ndarray:
    """
    ACES 2.1 JMh 感知等色相色域软压缩（正变换 & 精确闭式逆变换）:
    - 在 Hellwig 2022 JMh 空间保持亮度 J 与感知色相 h 严格不变（彻底杜绝蓝变紫/红变黄）
    - 结合目标色域 360° 平滑尖点查找表计算色域容限包络 M_lim(J, h)
    - 阈值 threshold_ratio * M_lim 以内正常色彩 100% 原封不动；超出部分平滑 C1 压入色域
    - peak_scale 表示目标线性空间相对参考白的动态范围倍率（SDR=1.0，HDR/Log 场景线性可按 peak_nits/100 伸缩）
    """
    src = np.asarray(rgb, dtype=np.float64)
    scale = max(float(peak_scale), 1.0)
    # 归一化到 [0, 1] 参考白尺度进入 CAM16 JMh，保证场景高光与 SDR 共享同一套尖点几何
    rgb_norm = src / scale
    jmh = rgb_to_aces2_jmh(rgb_norm, gamut_key)
    J = jmh[..., 0]
    M = jmh[..., 1]
    h = jmh[..., 2]

    cusp_lut = build_aces21_cusp_table(gamut_key)
    j_cusp, m_cusp = _lookup_cusp_jm(h, cusp_lut)

    # 计算给定 (J, h) 处的平滑色域允许色度包络 M_lim(J, h)
    # 下半区 [0, J_cusp] 线性锥体；上半区 [J_cusp, 100] 平滑高光收敛；超过 100 按高光宽容度保底
    j_pos = np.maximum(J, 0.0)
    lower_env = m_cusp * np.clip(j_pos / np.maximum(j_cusp, 1e-3), 0.0, 1.0)
    upper_env = m_cusp * np.clip((100.0 - j_pos) / np.maximum(100.0 - j_cusp, 1e-3), 0.0, 1.0)
    # 使用柔和最小包络避免尖点处折角（平滑系数 s = 0.08 * m_cusp）
    s_soft = 0.08 * m_cusp
    env = np.where(j_pos <= j_cusp, lower_env, upper_env)
    # 高亮/极暗保护地板防止除以零，同时在纯灰轴 (M=0) 恒为 0
    m_lim = np.maximum(env + 0.15 * s_soft, 2.0)

    thr = threshold_ratio * m_lim
    d = np.maximum((1.0 - threshold_ratio) * m_lim, 1e-4)

    if not invert:
        t = np.maximum(M - thr, 0.0)
        m_comp = thr + d * (t / (t + d))
        m_out = np.where(M <= thr, M, m_comp)
    else:
        u = np.clip(M - thr, 0.0, d * 0.992)
        m_decomp = thr + (d * u) / np.maximum(d - u, 1e-6)
        m_out = np.where(M <= thr, M, np.minimum(m_decomp, m_lim * 3.0))

    jmh_out = np.stack([J, m_out, h], axis=-1)
    return aces2_jmh_to_rgb(jmh_out, gamut_key) * scale


# =============================================================================
# 4. 通用解析有理色调映射曲线与通用色域压缩 (ACES 1.3 & 一阶有理压缩)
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
        src_max=src_max,
        dst_max=dst_max,
        mid_in=mid_in,
        mid_out=mid_out,
        c1=float(c1),
        c2=float(c2),
        c3=1.0,
        contrast=contrast,
        sat_preserve=sat_preserve,
    )


def apply_rational_drt_scalar(x: np.ndarray, params: RationalDrtParams) -> np.ndarray:
    """正变换: 场景线性 -> 显示线性。"""
    x = np.asarray(x, dtype=np.float64)
    xp = np.power(np.maximum(x, 0.0), params.contrast)
    return (params.c1 * xp) / np.maximum(params.c2 * xp + params.c3, 1e-18)


def invert_rational_drt_scalar(y: np.ndarray, params: RationalDrtParams) -> np.ndarray:
    """精确解析逆变换: 显示线性 -> 场景线性 Headroom。"""
    y = np.asarray(y, dtype=np.float64)
    asymptote = params.c1 / max(params.c2, 1e-18)
    y_safe = np.clip(y, 0.0, asymptote - 1e-9)
    xp = (params.c3 * y_safe) / np.maximum(params.c1 - params.c2 * y_safe, 1e-18)
    return np.power(np.maximum(xp, 0.0), 1.0 / params.contrast)


def apply_rational_gamut_compress(
    rgb: np.ndarray,
    knee: float = 0.82,
    limit: float = 1.0,
    invert: bool = False,
) -> np.ndarray:
    """通用一阶 C1 有理色域软压缩（及逆变换），灰轴严格不变。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    ach = np.max(rgb, axis=-1, keepdims=True)
    safe_ach = np.where(ach > 1e-12, ach, 1.0)
    dist = np.where(ach > 1e-12, (ach - rgb) / safe_ach, 0.0)
    d = max(limit - knee, 1e-6)
    if not invert:
        t = np.maximum(dist - knee, 0.0)
        dist_out = np.where(dist <= knee, dist, knee + d * (t / (t + d)))
    else:
        u = np.clip(dist - knee, 0.0, d * 0.995)
        dist_out = np.where(
            dist <= knee, dist, np.minimum(knee + (d * u) / np.maximum(d - u, 1e-18), 3.0)
        )
    return ach - dist_out * ach


_ACES_GC_LIM = np.array([1.147, 1.264, 1.312], dtype=np.float64)
_ACES_GC_THR = np.array([0.815, 0.803, 0.880], dtype=np.float64)
_ACES_GC_PWR = 1.2


def _aces_gc_scale(lim: np.ndarray, thr: np.ndarray, pwr: float) -> np.ndarray:
    return (lim - thr) / np.power(
        np.power((1.0 - thr) / (lim - thr), -pwr) - 1.0, 1.0 / pwr
    )


def aces13_gamut_compress(rgb: np.ndarray, invert: bool = False) -> np.ndarray:
    """ACES 1.3 参考色域压缩及其精确逆变换（AMPAS 公开规范）。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    ach = np.max(rgb, axis=-1, keepdims=True)
    safe_ach = np.where(np.abs(ach) > 1e-12, ach, 1.0)
    dist = np.where(np.abs(ach) > 1e-12, (ach - rgb) / safe_ach, 0.0)

    s = _aces_gc_scale(_ACES_GC_LIM, _ACES_GC_THR, _ACES_GC_PWR)
    thr = _ACES_GC_THR
    p = _ACES_GC_PWR

    if not invert:
        t = np.maximum(dist - thr, 0.0) / s
        comp = thr + s * (t / np.power(1.0 + np.power(t, p), 1.0 / p))
        out_dist = np.where(dist < thr, dist, comp)
    else:
        u = np.clip((dist - thr) / s, 0.0, 0.995)
        decomp = thr + s * (
            u / np.power(np.maximum(1.0 - np.power(u, p), 1e-12), 1.0 / p)
        )
        out_dist = np.where(dist < thr, dist, np.minimum(decomp, 3.0))

    return ach - out_dist * ach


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
