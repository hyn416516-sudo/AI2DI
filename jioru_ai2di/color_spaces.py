"""
色彩空间定义、RGB<->XYZ 矩阵求解、8 种线性色适应变换 (CAT) + 非线性 Bradford 与感知色彩空间变换。
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Tuple
import numpy as np


@dataclass(frozen=True)
class ColorSpaceDef:
    """CIE 1931 (x, y) 原色坐标与参考白点定义。"""

    name: str
    rx: float
    ry: float
    gx: float
    gy: float
    bx: float
    by: float
    wx: float
    wy: float


COLOR_SPACES: Dict[str, ColorSpaceDef] = {
    "REC709": ColorSpaceDef("Rec.709 / sRGB", 0.64, 0.33, 0.30, 0.60, 0.15, 0.06, 0.3127, 0.3290),
    "REC2020": ColorSpaceDef("Rec.2020", 0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290),
    "P3_D65": ColorSpaceDef("P3-D65", 0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3127, 0.3290),
    "P3_DCI": ColorSpaceDef("P3-DCI", 0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.3140, 0.3510),
    "P3_D60": ColorSpaceDef("P3-D60 (ACES)", 0.680, 0.320, 0.265, 0.690, 0.150, 0.060, 0.32168, 0.33767),
    "ADOBE_RGB": ColorSpaceDef(
        "Adobe RGB (1998)", 0.6400, 0.3300, 0.2100, 0.7100, 0.1500, 0.0600, 0.3127, 0.3290
    ),
    "PROPHOTO_RGB": ColorSpaceDef(
        "ProPhoto RGB (ROMM D50)", 0.7347, 0.2653, 0.1596, 0.8404, 0.0366, 0.0001, 0.3457, 0.3585
    ),
    "DAVINCI_WIDE_GAMUT": ColorSpaceDef(
        "DaVinci Wide Gamut", 0.8000, 0.3130, 0.1682, 0.9877, 0.0790, -0.1155, 0.3127, 0.3290
    ),
    "ACES_AP0": ColorSpaceDef(
        "ACES 2065-1 (AP0)", 0.7347, 0.2653, 0.0000, 1.0000, 0.0001, -0.0770, 0.32168, 0.33767
    ),
    "ACES_AP1": ColorSpaceDef(
        "ACEScg / ACEScct (AP1)", 0.713, 0.293, 0.165, 0.830, 0.128, 0.044, 0.32168, 0.33767
    ),
    "ARRI_AWG3": ColorSpaceDef(
        "ARRI Wide Gamut 3", 0.6840, 0.3130, 0.2210, 0.8480, 0.0861, -0.1020, 0.3127, 0.3290
    ),
    "ARRI_AWG4": ColorSpaceDef(
        "ARRI Wide Gamut 4", 0.7347, 0.2653, 0.1424, 0.8576, 0.0991, -0.0308, 0.3127, 0.3290
    ),
    "RED_WIDE_GAMUT_RGB": ColorSpaceDef(
        "REDWideGamutRGB", 0.780308, 0.304253, 0.121595, 1.493994, 0.095612, -0.084589, 0.3127, 0.3290
    ),
    "SONY_SGAMUT": ColorSpaceDef(
        "Sony S-Gamut", 0.730, 0.280, 0.140, 0.855, 0.100, -0.050, 0.3127, 0.3290
    ),
    "SONY_SGAMUT3": ColorSpaceDef(
        "Sony S-Gamut3", 0.730, 0.280, 0.140, 0.855, 0.100, -0.050, 0.3127, 0.3290
    ),
    "SONY_SGAMUT3_CINE": ColorSpaceDef(
        "Sony S-Gamut3.Cine", 0.766, 0.275, 0.225, 0.800, 0.089, -0.087, 0.3127, 0.3290
    ),
    "CANON_CINEMA_GAMUT": ColorSpaceDef(
        "Canon Cinema Gamut", 0.740, 0.270, 0.170, 1.140, 0.080, -0.100, 0.3127, 0.3290
    ),
    "PANASONIC_VGAMUT": ColorSpaceDef(
        "Panasonic V-Gamut", 0.730, 0.280, 0.165, 0.840, 0.100, -0.030, 0.3127, 0.3290
    ),
    "BMD_WG_GEN4": ColorSpaceDef(
        "Blackmagic Wide Gamut Gen 4/5",
        0.7177215,
        0.3171181,
        0.2280410,
        0.8615690,
        0.1005841,
        -0.0820452,
        0.3127170,
        0.3290312,
    ),
    "APPLE_WIDE_GAMUT": ColorSpaceDef(
        "Apple Wide Gamut (Apple Log 2)",
        0.7250,
        0.3010,
        0.2210,
        0.8140,
        0.0680,
        -0.0760,
        0.3127,
        0.3290,
    ),
    "FUJI_FGAMUT": ColorSpaceDef(
        "Fujifilm F-Gamut", 0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290
    ),
    "FUJI_FGAMUT_C": ColorSpaceDef(
        "Fujifilm F-Gamut C", 0.7347, 0.2653, 0.1292, 0.8708, 0.0942, -0.0258, 0.3127, 0.3290
    ),
    "DJI_DGAMUT": ColorSpaceDef(
        "DJI D-Gamut", 0.710, 0.310, 0.210, 0.880, 0.090, -0.080, 0.3127, 0.3290
    ),
    "XYZ_E": ColorSpaceDef(
        "CIE XYZ (Illuminant E)", 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0 / 3.0, 1.0 / 3.0
    ),
    "XYZ_D65": ColorSpaceDef(
        "CIE XYZ (D65)", 1.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.3127, 0.3290
    ),
}

CAT_MATRICES: Dict[str, np.ndarray] = {
    "XYZ_SCALING": np.eye(3, dtype=np.float64),
    "VON_KRIES": np.array(
        [
            [0.4002400, 0.7076000, -0.0808100],
            [-0.2263000, 1.1653200, 0.0457000],
            [0.0000000, 0.0000000, 0.9182200],
        ],
        dtype=np.float64,
    ),
    "BRADFORD": np.array(
        [
            [0.8951000, 0.2664000, -0.1614000],
            [-0.7502000, 1.7135000, 0.0367000],
            [0.0389000, -0.0685000, 1.0296000],
        ],
        dtype=np.float64,
    ),
    "CAT02": np.array(
        [
            [0.7328000, 0.4296000, -0.1624000],
            [-0.7036000, 1.6975000, 0.0061000],
            [0.0030000, 0.0136000, 0.9834000],
        ],
        dtype=np.float64,
    ),
    "CAT16": np.array(
        [
            [0.401288, 0.650173, -0.051461],
            [-0.250268, 1.204414, 0.045854],
            [-0.002079, 0.048952, 0.953127],
        ],
        dtype=np.float64,
    ),
    "SHARP": np.array(
        [
            [1.2694000, -0.0988000, -0.1706000],
            [-0.8364000, 1.8006000, 0.0357000],
            [0.0297000, -0.0315000, 1.0018000],
        ],
        dtype=np.float64,
    ),
    "CMCCAT2000": np.array(
        [
            [0.7982000, 0.3389000, -0.1371000],
            [-0.5918000, 1.5512000, 0.0406000],
            [0.0008000, 0.0239000, 0.9753000],
        ],
        dtype=np.float64,
    ),
    "BIANCO2010": np.array(
        [
            [0.8752000, 0.2787000, -0.1539000],
            [-0.8904000, 1.8709000, 0.0195000],
            [-0.0061000, 0.0162000, 0.9899000],
        ],
        dtype=np.float64,
    ),
}


def xy_to_XYZ(x: float, y: float, Y: float = 1.0) -> np.ndarray:
    """将 CIE xy 色度坐标与亮度 Y 转换为三刺激值 XYZ。"""
    if y <= 0.0:
        raise ValueError(f"CIE y 必须为正数，收到 {y}")
    return np.array([Y * x / y, Y, Y * (1.0 - x - y) / y], dtype=np.float64)


def rgb_to_xyz_matrix(cs: ColorSpaceDef | str) -> np.ndarray:
    """计算 3x3 线性 RGB -> CIE XYZ 转换矩阵。"""
    if isinstance(cs, str):
        cs = COLOR_SPACES[cs.upper()]
    if cs.name.startswith("CIE XYZ"):
        return np.eye(3, dtype=np.float64)

    P = np.array(
        [
            [cs.rx, cs.gx, cs.bx],
            [cs.ry, cs.gy, cs.by],
            [1.0 - cs.rx - cs.ry, 1.0 - cs.gx - cs.gy, 1.0 - cs.bx - cs.by],
        ],
        dtype=np.float64,
    )
    W = xy_to_XYZ(cs.wx, cs.wy, 1.0)
    S = np.linalg.solve(P, W)
    return P * S[np.newaxis, :]


def xyz_to_rgb_matrix(cs: ColorSpaceDef | str) -> np.ndarray:
    """计算 3x3 CIE XYZ -> 线性 RGB 转换矩阵。"""
    return np.linalg.inv(rgb_to_xyz_matrix(cs))


def chromatic_adaptation_matrix(
    src_wp_xy: Tuple[float, float],
    dst_wp_xy: Tuple[float, float],
    method: str = "BRADFORD",
) -> np.ndarray:
    """计算 3x3 线性色适应矩阵 M_CAT = M_A^-1 @ diag(LMS_dst / LMS_src) @ M_A。"""
    m_key = method.upper()
    if m_key == "BRADFORD_NONLINEAR":
        m_key = "BRADFORD"
    M_A = CAT_MATRICES[m_key]
    W_src = xy_to_XYZ(src_wp_xy[0], src_wp_xy[1], 1.0)
    W_dst = xy_to_XYZ(dst_wp_xy[0], dst_wp_xy[1], 1.0)
    lms_src = M_A @ W_src
    lms_dst = M_A @ W_dst
    scale = np.diag(lms_dst / lms_src)
    return np.linalg.inv(M_A) @ scale @ M_A


def chromatic_adaptation_bradford_nonlinear(
    xyz: np.ndarray,
    src_wp_xy: Tuple[float, float],
    dst_wp_xy: Tuple[float, float],
) -> np.ndarray:
    """非线性 Bradford (CIECAM97s / CAT97) 色适应变换（对调 src_wp_xy/dst_wp_xy 即为精确闭式逆）。"""
    orig = np.asarray(xyz)
    work_dtype = np.float32 if orig.dtype == np.float32 else np.float64
    arr = orig.astype(work_dtype, copy=False)
    if src_wp_xy == dst_wp_xy:
        return arr.copy()
    M_BFD = CAT_MATRICES["BRADFORD"]
    M_BFD_INV = np.linalg.inv(M_BFD)
    W_src = xy_to_XYZ(src_wp_xy[0], src_wp_xy[1], 1.0)
    W_dst = xy_to_XYZ(dst_wp_xy[0], dst_wp_xy[1], 1.0)

    rgb_src_w = M_BFD @ W_src
    rgb_dst_w = M_BFD @ W_dst
    p = float((rgb_src_w[2] / rgb_dst_w[2]) ** 0.0834)

    lms = apply_matrix3x3(arr, M_BFD)
    r = lms[..., 0] * float(rgb_dst_w[0] / rgb_src_w[0])
    g = lms[..., 1] * float(rgb_dst_w[1] / rgb_src_w[1])
    b_norm = lms[..., 2] * float(1.0 / rgb_src_w[2])
    bw_d = float(rgb_dst_w[2])
    b = np.where(
        b_norm >= 0.0,
        bw_d * np.power(np.maximum(b_norm, 0.0), p),
        -bw_d * np.power(np.maximum(-b_norm, 0.0), p),
    )
    lms_out = np.stack([r, g, b], axis=-1).astype(work_dtype, copy=False)
    return apply_matrix3x3(lms_out, M_BFD_INV)


def rgb_to_rgb_matrix(
    src: ColorSpaceDef | str,
    dst: ColorSpaceDef | str,
    cat_method: str = "BRADFORD",
) -> np.ndarray:
    """计算源色域到目标色域的复合 3x3 线性矩阵（含白点色适应）。"""
    src_cs = COLOR_SPACES[src.upper()] if isinstance(src, str) else src
    dst_cs = COLOR_SPACES[dst.upper()] if isinstance(dst, str) else dst
    M_src = rgb_to_xyz_matrix(src_cs)
    M_dst_inv = xyz_to_rgb_matrix(dst_cs)
    if (src_cs.wx, src_cs.wy) == (dst_cs.wx, dst_cs.wy):
        return M_dst_inv @ M_src
    M_cat = chromatic_adaptation_matrix(
        (src_cs.wx, src_cs.wy), (dst_cs.wx, dst_cs.wy), cat_method
    )
    return M_dst_inv @ M_cat @ M_src


def transform_rgb_gamut(
    rgb: np.ndarray,
    src: ColorSpaceDef | str,
    dst: ColorSpaceDef | str,
    cat_method: str = "BRADFORD",
    precomputed_matrix: np.ndarray | None = None,
) -> np.ndarray:
    """支持线性 3x3 CAT 与 BRADFORD_NONLINEAR 非线性色适应的通用色域转换。"""
    if cat_method.upper() == "BRADFORD_NONLINEAR":
        src_cs = COLOR_SPACES[src.upper()] if isinstance(src, str) else src
        dst_cs = COLOR_SPACES[dst.upper()] if isinstance(dst, str) else dst
        if (src_cs.wx, src_cs.wy) != (dst_cs.wx, dst_cs.wy):
            xyz_src = apply_matrix3x3(rgb, rgb_to_xyz_matrix(src_cs))
            xyz_dst = chromatic_adaptation_bradford_nonlinear(
                xyz_src, (src_cs.wx, src_cs.wy), (dst_cs.wx, dst_cs.wy)
            )
            return apply_matrix3x3(xyz_dst, xyz_to_rgb_matrix(dst_cs))
    m = (
        precomputed_matrix
        if precomputed_matrix is not None
        else rgb_to_rgb_matrix(src, dst, cat_method=cat_method)
    )
    return apply_matrix3x3(rgb, m)


def apply_matrix3x3(rgb: np.ndarray, m: np.ndarray) -> np.ndarray:
    """对 (..., 3) RGB/XYZ 数组执行精确 3x3 线性变换（保持 float32/float64 原生精度并规避 Accelerate matmul 虚假告警）。"""
    orig = np.asarray(rgb)
    dtype = np.float32 if orig.dtype == np.float32 else np.float64
    arr = orig.astype(dtype, copy=False)
    r = arr[..., 0]
    g = arr[..., 1]
    b = arr[..., 2]
    out = np.empty_like(arr)
    out[..., 0] = r * float(m[0, 0]) + g * float(m[0, 1]) + b * float(m[0, 2])
    out[..., 1] = r * float(m[1, 0]) + g * float(m[1, 1]) + b * float(m[1, 2])
    out[..., 2] = r * float(m[2, 0]) + g * float(m[2, 1]) + b * float(m[2, 2])
    return out


def primaries_tuple8(cs: ColorSpaceDef | str) -> Tuple[float, ...]:
    """返回 OpenEXR chromaticities 格式 8 元组 (rx,ry,gx,gy,bx,by,wx,wy)。"""
    c = COLOR_SPACES[cs.upper()] if isinstance(cs, str) else cs
    return (c.rx, c.ry, c.gx, c.gy, c.bx, c.by, c.wx, c.wy)


def luma_weights(cs: ColorSpaceDef | str) -> Tuple[float, float, float]:
    """提取指定色彩空间的精确线性亮度权重（RGB->XYZ 矩阵第 2 行）。"""
    M = rgb_to_xyz_matrix(cs)
    return (float(M[1, 0]), float(M[1, 1]), float(M[1, 2]))


# =============================================================================
# 感知色彩空间: JzAzBz / JzCzHz, CIE Lab, HSV, 球坐标 HSL
# =============================================================================
_JZ_B = 1.15
_JZ_G = 0.66
_JZ_C1 = 3424.0 / 4096.0
_JZ_C2 = 2413.0 / 128.0
_JZ_C3 = 2392.0 / 128.0
_JZ_N = 2610.0 / 16384.0
_JZ_P = 1.7 * 2523.0 / 32.0
_JZ_D = -0.56
_JZ_D0 = 1.6295499532821566e-11

_XYZ_TO_LMS_JZ = np.array(
    [
        [0.41478972, 0.579999, 0.0146480],
        [-0.2015100, 1.120649, 0.0531008],
        [-0.0166008, 0.264800, 0.6684799],
    ],
    dtype=np.float64,
)
_LMS_TO_XYZ_JZ = np.linalg.inv(_XYZ_TO_LMS_JZ)

_LMS_TO_IZAZBZ = np.array(
    [
        [0.5, 0.5, 0.0],
        [3.524000, -4.066708, 0.542708],
        [0.199076, 1.096799, -1.295875],
    ],
    dtype=np.float64,
)
_IZAZBZ_TO_LMS = np.linalg.inv(_LMS_TO_IZAZBZ)


def xyz_to_jzazbz(xyz: np.ndarray) -> np.ndarray:
    """CIE XYZ (cd/m^2, 100.0=标称白) -> JzAzBz。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    X, Y, Z = xyz[..., 0], xyz[..., 1], xyz[..., 2]
    Xp = _JZ_B * X - (_JZ_B - 1.0) * Z
    Yp = _JZ_G * Y - (_JZ_G - 1.0) * X
    xyz_p = np.stack([Xp, Yp, Z], axis=-1)

    lms = np.maximum(xyz_p @ _XYZ_TO_LMS_JZ.T, 0.0)
    lms_n = np.power(lms / 10000.0, _JZ_N)
    lms_pq = np.power((_JZ_C1 + _JZ_C2 * lms_n) / (1.0 + _JZ_C3 * lms_n), _JZ_P)

    izab = lms_pq @ _LMS_TO_IZAZBZ.T
    Iz, az, bz = izab[..., 0], izab[..., 1], izab[..., 2]
    Jz = ((1.0 + _JZ_D) * Iz) / (1.0 + _JZ_D * Iz) - _JZ_D0
    return np.stack([Jz, az, bz], axis=-1)


def jzazbz_to_xyz(jzazbz: np.ndarray) -> np.ndarray:
    """JzAzBz -> CIE XYZ (cd/m^2) 精确逆变换。"""
    jzazbz = np.asarray(jzazbz, dtype=np.float64)
    Jz, az, bz = jzazbz[..., 0], jzazbz[..., 1], jzazbz[..., 2]
    Jz_shift = Jz + _JZ_D0
    Iz = Jz_shift / (1.0 + _JZ_D - _JZ_D * Jz_shift)

    izab = np.stack([Iz, az, bz], axis=-1)
    lms_pq = np.maximum(izab @ _IZAZBZ_TO_LMS.T, 0.0)
    lms_p_inv = np.power(lms_pq, 1.0 / _JZ_P)
    ratio = np.maximum(
        (lms_p_inv - _JZ_C1) / np.maximum(_JZ_C2 - _JZ_C3 * lms_p_inv, 1e-18), 0.0
    )
    lms = 10000.0 * np.power(ratio, 1.0 / _JZ_N)

    xyz_p = lms @ _LMS_TO_XYZ_JZ.T
    Xp, Yp, Z = xyz_p[..., 0], xyz_p[..., 1], xyz_p[..., 2]
    X = (Xp + (_JZ_B - 1.0) * Z) / _JZ_B
    Y = (Yp + (_JZ_G - 1.0) * X) / _JZ_G
    return np.stack([X, Y, Z], axis=-1)


def xyz_to_lab(xyz: np.ndarray, wp_xy: Tuple[float, float] = (0.3127, 0.3290)) -> np.ndarray:
    """CIE XYZ (Y=1.0 白点) -> CIE 1976 L*a*b*。"""
    xyz = np.asarray(xyz, dtype=np.float64)
    W = xy_to_XYZ(wp_xy[0], wp_xy[1], 1.0)
    t = xyz / W
    eps = 216.0 / 24389.0
    kappa = 24389.0 / 27.0
    f = np.where(t > eps, np.cbrt(np.maximum(t, 0.0)), (kappa * t + 16.0) / 116.0)
    L = 116.0 * f[..., 1] - 16.0
    a = 500.0 * (f[..., 0] - f[..., 1])
    b = 200.0 * (f[..., 1] - f[..., 2])
    return np.stack([L, a, b], axis=-1)


def lab_to_xyz(lab: np.ndarray, wp_xy: Tuple[float, float] = (0.3127, 0.3290)) -> np.ndarray:
    """CIE 1976 L*a*b* -> CIE XYZ。"""
    lab = np.asarray(lab, dtype=np.float64)
    W = xy_to_XYZ(wp_xy[0], wp_xy[1], 1.0)
    L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
    fy = (L + 16.0) / 116.0
    fx = fy + a / 500.0
    fz = fy - b / 200.0
    delta = 6.0 / 29.0
    inv = lambda f: np.where(f > delta, f**3, 3.0 * (delta**2) * (f - 4.0 / 29.0))
    return np.stack([inv(fx) * W[0], inv(fy) * W[1], inv(fz) * W[2]], axis=-1)


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB -> HSV (H in [0, 1), S, V)。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    cmax = np.maximum(np.maximum(r, g), b)
    cmin = np.minimum(np.minimum(r, g), b)
    delta = cmax - cmin

    h = np.zeros_like(cmax)
    mask = delta > 1e-12
    rm = mask & (cmax == r)
    gm = mask & (cmax == g) & (~rm)
    bm = mask & (~rm) & (~gm)
    h[rm] = np.mod((g[rm] - b[rm]) / delta[rm], 6.0) / 6.0
    h[gm] = ((b[gm] - r[gm]) / delta[gm] + 2.0) / 6.0
    h[bm] = ((r[bm] - g[bm]) / delta[bm] + 4.0) / 6.0

    s = np.where(cmax > 1e-12, delta / np.where(cmax > 1e-12, cmax, 1.0), 0.0)
    return np.stack([h, s, cmax], axis=-1)


def hsv_to_rgb(hsv: np.ndarray) -> np.ndarray:
    """HSV -> RGB。"""
    hsv = np.asarray(hsv, dtype=np.float64)
    h = np.mod(hsv[..., 0], 1.0) * 6.0
    s, v = hsv[..., 1], hsv[..., 2]
    i = np.floor(h).astype(np.int32)
    f = h - i
    p = v * (1.0 - s)
    q = v * (1.0 - f * s)
    t = v * (1.0 - (1.0 - f) * s)
    i = i % 6

    r = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [v, q, p, p, t, v])
    g = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [t, v, v, q, p, p])
    b = np.select([i == 0, i == 1, i == 2, i == 3, i == 4, i == 5], [p, p, t, v, v, q])
    return np.stack([r, g, b], axis=-1)


def rgb_to_spherical_hsl(rgb: np.ndarray) -> np.ndarray:
    """球坐标 HSL (H in [0, 1), S in [0, pi/2], L)。"""
    rgb = np.asarray(rgb, dtype=np.float64)
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    z = (r + g + b) / np.sqrt(3.0)
    x = (2.0 * r - g - b) / np.sqrt(6.0)
    y = (g - b) / np.sqrt(2.0)
    chroma = np.hypot(x, y)
    L = np.sqrt(r * r + g * g + b * b) / np.sqrt(3.0)
    S = np.arctan2(chroma, z)
    H = np.mod(np.arctan2(y, x) / (2.0 * np.pi), 1.0)
    return np.stack([H, S, L], axis=-1)


def spherical_hsl_to_rgb(hsl: np.ndarray) -> np.ndarray:
    """球坐标 HSL -> RGB 精确逆变换。"""
    hsl = np.asarray(hsl, dtype=np.float64)
    H, S, L = hsl[..., 0], hsl[..., 1], hsl[..., 2]
    radius = L * np.sqrt(3.0)
    z = radius * np.cos(S)
    chroma = radius * np.sin(S)
    ang = H * 2.0 * np.pi
    x = chroma * np.cos(ang)
    y = chroma * np.sin(ang)

    inv_s3 = 1.0 / np.sqrt(3.0)
    inv_s6 = 1.0 / np.sqrt(6.0)
    inv_s2 = 1.0 / np.sqrt(2.0)
    r = z * inv_s3 + 2.0 * x * inv_s6
    g = z * inv_s3 - x * inv_s6 + y * inv_s2
    b = z * inv_s3 - x * inv_s6 - y * inv_s2
    return np.stack([r, g, b], axis=-1)


def estimate_auto_cdl_jzazbz(
    rgb_lin: np.ndarray,
    gamut_key: str = "REC709",
) -> Tuple[
    Tuple[float, float, float],
    Tuple[float, float, float],
    Tuple[float, float, float],
    float,
]:
    """
    C-8: 利用 JzAzBz 恒定亮度感知空间测算源素材的黑位底偏 (Offset) 与中灰曝光/白平衡微调 (Slope)，
    生成可供调色师一键加载或参考的智能 ASC CDL Sidecar 参数（不改动母版像素本身）。
    """
    arr = np.asarray(rgb_lin, dtype=np.float64)
    if arr.size == 0 or arr.shape[-1] != 3:
        return (1.0, 1.0, 1.0), (0.0, 0.0, 0.0), (1.0, 1.0, 1.0), 1.0

    flat_rgb = np.maximum(arr.reshape(-1, 3), 0.0)
    # 若像素过多，均匀步进抽样以保持亚毫秒级开销
    if flat_rgb.shape[0] > 16384:
        step = max(1, flat_rgb.shape[0] // 16384)
        flat_rgb = flat_rgb[::step]

    m_to_xyz = rgb_to_xyz_matrix(gamut_key)
    cdef = COLOR_SPACES[gamut_key.upper()]
    m_cat_d65 = chromatic_adaptation_matrix(
        (cdef.wx, cdef.wy), (0.3127, 0.3290), method="BRADFORD"
    )
    xyz_100 = apply_matrix3x3(flat_rgb, (m_cat_d65 @ m_to_xyz) * 100.0)
    jzab = xyz_to_jzazbz(np.maximum(xyz_100, 0.0))
    jz = jzab[:, 0]

    # 1. 黑位底偏估计: 取 2% 分位极暗部测算浮黑与暗部偏色，温和修正 (限幅 [-0.03, 0.03])
    p02 = float(np.percentile(jz, 2.0))
    dark_mask = jz <= max(p02, 1e-6)
    dark_rgb = np.median(flat_rgb[dark_mask], axis=0) if np.any(dark_mask) else np.zeros(3)
    offset_vec = np.clip(-0.5 * dark_rgb, -0.03, 0.03)

    # 2. 中灰曝光与灰世界白平衡估计 (基于 JzAzBz 20%..80% 中调区)
    p20, p80 = np.percentile(jz, [20.0, 80.0])
    mid_mask = (jz >= p20) & (jz <= max(p80, p20 + 1e-6))
    if np.any(mid_mask):
        mid_jzab = np.median(jzab[mid_mask], axis=0)
        w_ref_jz = float(xyz_to_jzazbz(xy_to_XYZ(0.3127, 0.3290, 18.0))[0])
        jz_cur = max(float(mid_jzab[0]), 1e-4)
        # 温和 30% 曝光对齐权重 + 移除 50% 中调色偏 (az, bz)
        target_jz = jz_cur * 0.7 + w_ref_jz * 0.3
        neutral_xyz = jzazbz_to_xyz(
            np.array([[target_jz, mid_jzab[1] * 0.5, mid_jzab[2] * 0.5]])
        )[0]
        cur_xyz = jzazbz_to_xyz(
            np.array([[jz_cur, mid_jzab[1], mid_jzab[2]]])
        )[0]
        m_xyz_to_rgb = np.linalg.inv(m_cat_d65 @ m_to_xyz)
        tgt_rgb = np.maximum(m_xyz_to_rgb @ (neutral_xyz * 0.01), 1e-4)
        src_rgb = np.maximum(m_xyz_to_rgb @ (cur_xyz * 0.01), 1e-4)
        slope_vec = np.clip(tgt_rgb / src_rgb, 0.80, 1.25)
    else:
        slope_vec = np.ones(3, dtype=np.float64)

    slope = (round(float(slope_vec[0]), 6), round(float(slope_vec[1]), 6), round(float(slope_vec[2]), 6))
    offset = (round(float(offset_vec[0]), 6), round(float(offset_vec[1]), 6), round(float(offset_vec[2]), 6))
    return slope, offset, (1.0, 1.0, 1.0), 1.0

