"""
传递函数 (Transfer Functions / OETF / EOTF / 相机 Log 编码与解码) 完整注册表。

涵盖 33 条公开国际标准与厂商白皮书影视 Log、显示 Gamma 与 HDR 曲线，
统一提供 encode(name, x) (Linear -> Encoded) 与 decode(name, y) (Encoded -> Linear)，
并内置 ITU-R BT.2100 HLG 可逆系统 OOTF 与归一化 [0, 1] STOPS 对数档位编码。
"""

from __future__ import annotations

import math
from typing import Callable, Dict, Tuple
import numpy as np


def _arr(x) -> np.ndarray:
    a = np.asarray(x)
    if a.dtype == np.float32:
        return a
    return a.astype(np.float64, copy=False)


def _match_dtype(res: np.ndarray, ref: np.ndarray) -> np.ndarray:
    return np.asarray(res, dtype=ref.dtype)


# 1. DaVinci Intermediate
_DI_A = 0.0075
_DI_B = 7.0
_DI_C = 0.07329248
_DI_M = 10.44426855
_DI_LIN_CUT = 0.00262409
_DI_LOG_CUT = 0.02740668


def davinci_intermediate_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x <= _DI_LIN_CUT,
        x * _DI_M,
        (np.log2(np.maximum(x + _DI_A, 1e-18)) + _DI_B) * _DI_C,
    )
    return _match_dtype(out, x)


def davinci_intermediate_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip((y / _DI_C) - _DI_B, -60.0, 60.0)
    out = np.where(
        y <= _DI_LOG_CUT,
        y / _DI_M,
        np.exp2(exp_arg) - _DI_A,
    )
    return _match_dtype(out, y)


# 2. Apple Log
_AL_R0 = -0.05641088
_AL_RT = 0.01
_AL_C = 47.28711236
_AL_BETA = 0.00964052
_AL_GAMMA = 0.08550479
_AL_DELTA = 0.69336945
_AL_PT = float(_AL_C * (_AL_RT - _AL_R0) ** 2)


def apple_log_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x < _AL_R0,
        0.0,
        np.where(
            x < _AL_RT,
            _AL_C * np.square(x - _AL_R0),
            _AL_GAMMA * np.log2(np.maximum(x + _AL_BETA, 1e-18)) + _AL_DELTA,
        ),
    )
    return _match_dtype(out, x)


def apple_log_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip((y - _AL_DELTA) / _AL_GAMMA, -60.0, 60.0)
    out = np.where(
        y < 0.0,
        _AL_R0,
        np.where(
            y < _AL_PT,
            np.sqrt(np.maximum(y / _AL_C, 0.0)) + _AL_R0,
            np.exp2(exp_arg) - _AL_BETA,
        ),
    )
    return _match_dtype(out, y)


# 3. ARRI LogC3 (EI 800) & LogC4
_LC3_CUT = 0.010591
_LC3_A = 5.555556
_LC3_B = 0.052272
_LC3_C = 0.247190
_LC3_D = 0.385537
_LC3_E = 5.367655
_LC3_F = 0.092809
_LC3_ECUT = float(_LC3_E * _LC3_CUT + _LC3_F)


def arri_logc3_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x > _LC3_CUT,
        _LC3_C * np.log10(np.maximum(_LC3_A * x + _LC3_B, 1e-18)) + _LC3_D,
        _LC3_E * x + _LC3_F,
    )
    return _match_dtype(out, x)


def arri_logc3_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip((y - _LC3_D) / _LC3_C, -30.0, 30.0)
    out = np.where(
        y > _LC3_ECUT,
        (np.power(10.0, p_arg) - _LC3_B) / _LC3_A,
        (y - _LC3_F) / _LC3_E,
    )
    return _match_dtype(out, y)


_LC4_A = float((2.0**18 - 16.0) / 117.45)
_LC4_B = float((1023.0 - 95.0) / 1023.0)
_LC4_C = float(95.0 / 1023.0)
_LC4_S = float(
    (7.0 * math.log(2.0) * (2.0 ** (7.0 - 14.0 * _LC4_C / _LC4_B))) / (_LC4_A * _LC4_B)
)
_LC4_T = float((2.0 ** (14.0 * (-_LC4_C / _LC4_B) + 6.0) - 64.0) / _LC4_A)


def arri_logc4_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x >= _LC4_T,
        (np.log2(np.maximum(_LC4_A * x + 64.0, 1e-18)) - 6.0) / 14.0 * _LC4_B + _LC4_C,
        (x - _LC4_T) / _LC4_S,
    )
    return _match_dtype(out, x)


def arri_logc4_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip(14.0 * ((y - _LC4_C) / _LC4_B) + 6.0, -60.0, 60.0)
    out = np.where(
        y >= 0.0,
        (np.exp2(exp_arg) - 64.0) / _LC4_A,
        y * _LC4_S + _LC4_T,
    )
    return _match_dtype(out, y)


# 4. RED Log3G10 (v2)
_L3G10_A = 0.224282
_L3G10_B = 155.975327
_L3G10_C = 0.01
_L3G10_G = 15.1927


def red_log3g10_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    xs = x + _L3G10_C
    out = np.where(
        xs < 0.0,
        xs * _L3G10_G,
        _L3G10_A * np.log10(np.maximum(xs * _L3G10_B + 1.0, 1e-18)),
    )
    return _match_dtype(out, x)


def red_log3g10_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip(y / _L3G10_A, -30.0, 30.0)
    out = np.where(
        y < 0.0,
        y / _L3G10_G - _L3G10_C,
        (np.power(10.0, p_arg) - 1.0) / _L3G10_B - _L3G10_C,
    )
    return _match_dtype(out, y)


# 5. Sony S-Log / S-Log2 / S-Log3
def _sony_10bit_scale(s: np.ndarray) -> np.ndarray:
    return ((940.0 - 64.0) * s + 64.0) / 1023.0


def _sony_10bit_unscale(y: np.ndarray) -> np.ndarray:
    return (y * 1023.0 - 64.0) / (940.0 - 64.0)


def sony_slog1_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    xs = x / 0.9
    s = np.where(
        xs > 0.0,
        0.432699 * np.log10(np.maximum(xs + 0.037584, 1e-18)) + 0.616596 + 0.03,
        5.0 * xs + 0.030001222851889303,
    )
    return _match_dtype(_sony_10bit_scale(s), x)


def sony_slog1_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    s = _sony_10bit_unscale(y)
    cut = 0.030001222851889303
    p_arg = np.clip((s - 0.616596 - 0.03) / 0.432699, -30.0, 30.0)
    xs = np.where(
        s > cut,
        np.power(10.0, p_arg) - 0.037584,
        (s - cut) / 5.0,
    )
    return _match_dtype(xs * 0.9, y)


def sony_slog2_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    xs = x / 0.9
    s = np.where(
        xs > 0.0,
        0.432699 * np.log10(np.maximum(155.0 * xs / 219.0 + 0.037584, 1e-18))
        + 0.616596
        + 0.03,
        3.53881278538813 * xs + 0.030001222851889303,
    )
    return _match_dtype(_sony_10bit_scale(s), x)


def sony_slog2_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    s = _sony_10bit_unscale(y)
    cut = 0.030001222851889303
    p_arg = np.clip((s - 0.616596 - 0.03) / 0.432699, -30.0, 30.0)
    xs = np.where(
        s > cut,
        (np.power(10.0, p_arg) - 0.037584) * (219.0 / 155.0),
        (s - cut) / 3.53881278538813,
    )
    return _match_dtype(xs * 0.9, y)


def sony_slog3_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x >= 0.01125000,
        (420.0 + np.log10(np.maximum((x + 0.01) / (0.18 + 0.01), 1e-18)) * 261.5)
        / 1023.0,
        (x * (171.2102946929 - 95.0) / 0.01125000 + 95.0) / 1023.0,
    )
    return _match_dtype(out, x)


def sony_slog3_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip((y * 1023.0 - 420.0) / 261.5, -30.0, 30.0)
    out = np.where(
        y >= 171.2102946929 / 1023.0,
        np.power(10.0, p_arg) * (0.18 + 0.01) - 0.01,
        (y * 1023.0 - 95.0) * 0.01125000 / (171.2102946929 - 95.0),
    )
    return _match_dtype(out, y)


# 6. Canon Log / Log 2 / Log 3
def canon_log_encode(x: np.ndarray) -> np.ndarray:
    orig = _arr(x)
    xs = orig / 0.9
    out = np.where(
        xs < 0.0,
        -0.529136 * np.log10(np.maximum(-10.1596 * xs + 1.0, 1e-18)) + 0.0730597,
        0.529136 * np.log10(np.maximum(10.1596 * xs + 1.0, 1e-18)) + 0.0730597,
    )
    return _match_dtype(out, orig)


def canon_log_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_neg = np.clip((0.0730597 - y) / 0.529136, -30.0, 30.0)
    p_pos = np.clip((y - 0.0730597) / 0.529136, -30.0, 30.0)
    x = np.where(
        y < 0.0730597,
        -(np.power(10.0, p_neg) - 1.0) / 10.1596,
        (np.power(10.0, p_pos) - 1.0) / 10.1596,
    )
    return _match_dtype(x * 0.9, y)


def canon_log2_encode(x: np.ndarray) -> np.ndarray:
    orig = _arr(x)
    xs = orig / 0.9
    out = np.where(
        xs < 0.0,
        -0.24136077 * np.log10(np.maximum(-87.09937546 * xs + 1.0, 1e-18))
        + 0.092864125,
        0.24136077 * np.log10(np.maximum(87.09937546 * xs + 1.0, 1e-18))
        + 0.092864125,
    )
    return _match_dtype(out, orig)


def canon_log2_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_neg = np.clip((0.092864125 - y) / 0.24136077, -30.0, 30.0)
    p_pos = np.clip((y - 0.092864125) / 0.24136077, -30.0, 30.0)
    x = np.where(
        y < 0.092864125,
        -(np.power(10.0, p_neg) - 1.0) / 87.09937546,
        (np.power(10.0, p_pos) - 1.0) / 87.09937546,
    )
    return _match_dtype(x * 0.9, y)


def canon_log3_encode(x: np.ndarray) -> np.ndarray:
    orig = _arr(x)
    xs = orig / 0.9
    out = np.where(
        xs < -0.014,
        -0.36726845 * np.log10(np.maximum(-14.98325 * xs + 1.0, 1e-18)) + 0.12783901,
        np.where(
            xs <= 0.014,
            1.9754798 * xs + 0.12512219,
            0.36726845 * np.log10(np.maximum(14.98325 * xs + 1.0, 1e-18)) + 0.12240537,
        ),
    )
    return _match_dtype(out, orig)


def canon_log3_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_neg = np.clip((0.12783901 - y) / 0.36726845, -30.0, 30.0)
    p_pos = np.clip((y - 0.12240537) / 0.36726845, -30.0, 30.0)
    x = np.where(
        y < 0.097465473,
        -(np.power(10.0, p_neg) - 1.0) / 14.98325,
        np.where(
            y <= 0.15277891,
            (y - 0.12512219) / 1.9754798,
            (np.power(10.0, p_pos) - 1.0) / 14.98325,
        ),
    )
    return _match_dtype(x * 0.9, y)


# 7. BMD Film Gen 5 (Blackmagic Generation 5 公开白皮书公式)
_BMD5_A = 0.08692876065491224
_BMD5_B = 0.005494072432257808
_BMD5_C = 0.5300133392291939
_BMD5_D = 8.283605932402494
_BMD5_E = 0.09246575342465753
_BMD5_LIN_CUT = 0.005
_BMD5_LOG_CUT = float(_BMD5_D * _BMD5_LIN_CUT + _BMD5_E)


def bmd_film_gen5_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x < _BMD5_LIN_CUT,
        _BMD5_D * x + _BMD5_E,
        _BMD5_A * np.log(np.maximum(x + _BMD5_B, 1e-18)) + _BMD5_C,
    )
    return _match_dtype(out, x)


def bmd_film_gen5_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip((y - _BMD5_C) / _BMD5_A, -40.0, 40.0)
    out = np.where(
        y < _BMD5_LOG_CUT,
        (y - _BMD5_E) / _BMD5_D,
        np.exp(exp_arg) - _BMD5_B,
    )
    return _match_dtype(out, y)


# 8. Panasonic V-Log / Fujifilm / Nikon / Cineon
def panasonic_vlog_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x < 0.01,
        5.6 * x + 0.125,
        0.241514 * np.log10(np.maximum(x + 0.00873, 1e-18)) + 0.598206,
    )
    return _match_dtype(out, x)


def panasonic_vlog_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip((y - 0.598206) / 0.241514, -30.0, 30.0)
    out = np.where(
        y < 0.181,
        (y - 0.125) / 5.6,
        np.power(10.0, p_arg) - 0.00873,
    )
    return _match_dtype(out, y)


def fuji_flog_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x < 0.00089,
        8.735631 * x + 0.092864,
        0.344676 * np.log10(np.maximum(0.555556 * x + 0.009468, 1e-18)) + 0.790453,
    )
    return _match_dtype(out, x)


def fuji_flog_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip((y - 0.790453) / 0.344676, -30.0, 30.0)
    out = np.where(
        y < 0.100537775223865,
        (y - 0.092864) / 8.735631,
        (np.power(10.0, p_arg) - 0.009468) / 0.555556,
    )
    return _match_dtype(out, y)


def fuji_flog2_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x < 0.000889,
        8.799461 * x + 0.092864,
        0.245281 * np.log10(np.maximum(5.555556 * x + 0.064829, 1e-18)) + 0.384316,
    )
    return _match_dtype(out, x)


def fuji_flog2_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip((y - 0.384316) / 0.245281, -30.0, 30.0)
    out = np.where(
        y < 0.100686685370811,
        (y - 0.092864) / 8.799461,
        (np.power(10.0, p_arg) - 0.064829) / 5.555556,
    )
    return _match_dtype(out, y)


def nikon_nlog_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x < 0.328,
        (650.0 * np.power(np.maximum(x + 0.0075, 0.0), 1.0 / 3.0)) / 1023.0,
        (150.0 * np.log(np.maximum(x, 1e-18)) + 619.0) / 1023.0,
    )
    return _match_dtype(out, x)


def nikon_nlog_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip((y * 1023.0 - 619.0) / 150.0, -40.0, 40.0)
    out = np.where(
        y < 452.0 / 1023.0,
        np.power(np.maximum(y * 1023.0 / 650.0, 0.0), 3.0) - 0.0075,
        np.exp(exp_arg),
    )
    return _match_dtype(out, y)


_CINEON_GAIN = float(1.0 / (1.0 - (10.0 ** ((95.0 - 685.0) * 0.002 / 0.6))))
_CINEON_OFFSET = float(_CINEON_GAIN - 1.0)


def cineon_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.clip(
        (685.0 + 300.0 * np.log10(np.maximum((x + _CINEON_OFFSET) / _CINEON_GAIN, 1e-18)))
        / 1023.0,
        0.0,
        1.0,
    )
    return _match_dtype(out, x)


def cineon_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    p_arg = np.clip((y * 1023.0 - 685.0) / 300.0, -30.0, 30.0)
    out = _CINEON_GAIN * np.power(10.0, p_arg) - _CINEON_OFFSET
    return _match_dtype(out, y)


# 9. ACEScc / ACEScct / PQ / HLG (含 BT.2100 系统 OOTF) / STOPS ([0, 1] 归一化)
_ACESCC_MIN = float((-16.0 + 9.72) / 17.52)
_ACESCC_CUT_LIN = float(2.0**-15)
_ACESCC_CUT_LOG = float((9.72 - 15.0) / 17.52)


def acescc_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x <= 0.0,
        _ACESCC_MIN,
        np.where(
            x < _ACESCC_CUT_LIN,
            (np.log2(np.maximum(2.0**-16 + x * 0.5, 1e-18)) + 9.72) / 17.52,
            (np.log2(np.maximum(x, 1e-18)) + 9.72) / 17.52,
        ),
    )
    return _match_dtype(out, x)


def acescc_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip(y * 17.52 - 9.72, -60.0, 60.0)
    out = np.where(
        y <= _ACESCC_CUT_LOG,
        (np.exp2(exp_arg) - 2.0**-16) * 2.0,
        np.exp2(exp_arg),
    )
    return _match_dtype(out, y)


def acescct_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    out = np.where(
        x <= 0.0078125,
        10.5402377416545 * x + 0.0729055341958355,
        (np.log2(np.maximum(x, 1e-18)) + 9.72) / 17.52,
    )
    return _match_dtype(out, x)


def acescct_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    exp_arg = np.clip(y * 17.52 - 9.72, -60.0, 60.0)
    out = np.where(
        y <= 0.155251141552511,
        (y - 0.0729055341958355) / 10.5402377416545,
        np.exp2(exp_arg),
    )
    return _match_dtype(out, y)


_PQ_M1 = float(2610.0 / 16384.0)
_PQ_M2 = float(2523.0 / 32.0)
_PQ_C1 = float(3424.0 / 4096.0)
_PQ_C2 = float(2413.0 / 128.0)
_PQ_C3 = float(2392.0 / 128.0)


def pq_encode(x: np.ndarray, ref_white_nits: float = 100.0) -> np.ndarray:
    x = _arr(x)
    L = np.maximum(x * float(ref_white_nits / 10000.0), 0.0)
    Lm = np.power(L, _PQ_M1)
    out = np.power((_PQ_C1 + _PQ_C2 * Lm) / (1.0 + _PQ_C3 * Lm), _PQ_M2)
    return _match_dtype(out, x)


def pq_decode(y: np.ndarray, ref_white_nits: float = 100.0) -> np.ndarray:
    y = _arr(y)
    N = np.clip(y, 0.0, 1.0)
    Np = np.power(N, 1.0 / _PQ_M2)
    num = np.maximum(Np - _PQ_C1, 0.0)
    den = np.maximum(_PQ_C2 - _PQ_C3 * Np, 1e-18)
    L = np.power(num / den, 1.0 / _PQ_M1)
    out = L * float(10000.0 / ref_white_nits)
    return _match_dtype(out, y)


_HLG_A = 0.17883277
_HLG_B = float(1.0 - 4.0 * _HLG_A)
_HLG_C = float(0.5 - _HLG_A * math.log(4.0 * _HLG_A))


def hlg_oetf(e: np.ndarray) -> np.ndarray:
    e = _arr(e)
    epos = np.maximum(e, 0.0)
    out = np.where(
        epos <= 1.0 / 12.0,
        np.sqrt(3.0 * epos),
        _HLG_A * np.log(np.maximum(12.0 * epos - _HLG_B, 1e-18)) + _HLG_C,
    )
    return _match_dtype(out, e)


def hlg_oetf_inv(ep: np.ndarray) -> np.ndarray:
    ep = _arr(ep)
    ep_pos = np.maximum(ep, 0.0)
    exp_arg = np.clip((ep_pos - _HLG_C) / _HLG_A, -40.0, 40.0)
    out = np.where(
        ep_pos <= 0.5,
        (ep_pos * ep_pos) / 3.0,
        (np.exp(exp_arg) + _HLG_B) / 12.0,
    )
    return _match_dtype(out, ep)


def hlg_system_gamma(peak_nits: float = 1000.0) -> float:
    """ITU-R BT.2100-2 Table 5 HLG 系统伽马: gamma = 1.2 + 0.42 * log10(L_W / 1000)。"""
    lw = max(float(peak_nits), 100.0)
    return float(1.2 + 0.42 * math.log10(lw / 1000.0))


def hlg_ootf_fwd(rgb_scene: np.ndarray, peak_nits: float = 1000.0) -> np.ndarray:
    """
    ITU-R BT.2100 HLG 正向系统 OOTF: 归一化场景线性 E -> 归一化显示线性 D = E * Y_S^(gamma - 1)。
    沿 BT.2020 亮度轴等比缩放 R/G/B，严格保持 CIE (x, y) 色品坐标不变。
    """
    e = _arr(rgb_scene)
    gamma = hlg_system_gamma(peak_nits)
    if abs(gamma - 1.0) < 1e-9 or e.ndim == 0 or e.shape[-1] != 3:
        return _match_dtype(np.power(np.maximum(e, 0.0), gamma), e)
    ys = np.maximum(
        0.2627 * e[..., 0:1] + 0.6780 * e[..., 1:2] + 0.0593 * e[..., 2:3], 0.0
    )
    gain = np.where(ys > 1e-12, np.power(np.maximum(ys, 1e-12), gamma - 1.0), 0.0)
    return _match_dtype(e * gain, e)


def hlg_ootf_inv(rgb_display: np.ndarray, peak_nits: float = 1000.0) -> np.ndarray:
    """
    ITU-R BT.2100 HLG 精确闭式逆系统 OOTF: 归一化显示线性 D -> 归一化场景线性 E = D * Y_D^(1/gamma - 1)。
    """
    d = _arr(rgb_display)
    gamma = hlg_system_gamma(peak_nits)
    inv_g = 1.0 / gamma
    if abs(gamma - 1.0) < 1e-9 or d.ndim == 0 or d.shape[-1] != 3:
        return _match_dtype(np.power(np.maximum(d, 0.0), inv_g), d)
    yd = np.maximum(
        0.2627 * d[..., 0:1] + 0.6780 * d[..., 1:2] + 0.0593 * d[..., 2:3], 0.0
    )
    gain = np.where(yd > 1e-12, np.power(np.maximum(yd, 1e-12), inv_g - 1.0), 0.0)
    return _match_dtype(d * gain, d)


def hlg_display_encode(
    lin_rgb: np.ndarray, peak_nits: float = 1000.0, ref_white_nits: float = 100.0
) -> np.ndarray:
    """
    BT.2100 HLG 完整逆 EOTF 编码（含 BT.2408 参考白比例与逆 OOTF）:
    lin_rgb (1.0 = ref_white_nits) -> D = lin_rgb * (ref_white_nits / peak_nits) -> Inverse OOTF -> HLG OETF。
    """
    arr = _arr(lin_rgb)
    peak = max(float(peak_nits), float(ref_white_nits), 100.0)
    d_norm = np.maximum(arr, 0.0) * float(ref_white_nits / peak)
    e_scene = hlg_ootf_inv(d_norm, peak_nits=peak)
    return hlg_oetf(e_scene)


def hlg_display_decode(
    hlg_rgb: np.ndarray, peak_nits: float = 1000.0, ref_white_nits: float = 100.0
) -> np.ndarray:
    """
    BT.2100 HLG 完整 EOTF 解码（含 HLG OETF^-1 + 系统 OOTF + BT.2408 参考白归一化）:
    HLG E' -> OETF^-1 -> OOTF -> Display Linear (1.0 = ref_white_nits)。
    """
    arr = _arr(hlg_rgb)
    peak = max(float(peak_nits), float(ref_white_nits), 100.0)
    e_scene = hlg_oetf_inv(np.maximum(arr, 0.0))
    d_norm = hlg_ootf_fwd(e_scene, peak_nits=peak)
    return _match_dtype(d_norm * float(peak / ref_white_nits), arr)


# 10. 标准显示 Gamma 与线性传递函数（R-1: REC709 保持标准暗部线性趾部 y / 4.5）
def rec709_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    s = np.sign(x)
    ax = np.abs(x)
    out = s * np.where(
        ax < 0.018, 4.5 * ax, 1.099 * np.power(np.maximum(ax, 1e-18), 0.45) - 0.099
    )
    return _match_dtype(out, x)


def rec709_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    s = np.sign(y)
    ay = np.abs(y)
    out = s * np.where(
        ay < 0.081,
        ay / 4.5,
        np.power(np.maximum((ay + 0.099) / 1.099, 0.0), 1.0 / 0.45),
    )
    return _match_dtype(out, y)


def srgb_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    s = np.sign(x)
    ax = np.abs(x)
    out = s * np.where(
        ax <= 0.0031308,
        12.92 * ax,
        1.055 * np.power(np.maximum(ax, 1e-18), 1.0 / 2.4) - 0.055,
    )
    return _match_dtype(out, x)


def srgb_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    s = np.sign(y)
    ay = np.abs(y)
    out = s * np.where(
        ay <= 0.04045,
        ay / 12.92,
        np.power(np.maximum((ay + 0.055) / 1.055, 0.0), 2.4),
    )
    return _match_dtype(out, y)


# BT.2020 10-bit / 12-bit 传递函数 (ITU-R BT.2020-2 精确 alpha/beta)
_BT2020_ALPHA = 1.09929682680944
_BT2020_BETA = 0.018053968510807


def bt2020_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    s = np.sign(x)
    ax = np.abs(x)
    out = s * np.where(
        ax < _BT2020_BETA,
        4.5 * ax,
        _BT2020_ALPHA * np.power(np.maximum(ax, 1e-18), 0.45) - (_BT2020_ALPHA - 1.0),
    )
    return _match_dtype(out, x)


def bt2020_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    s = np.sign(y)
    ay = np.abs(y)
    y_cut = float(4.5 * _BT2020_BETA)
    out = s * np.where(
        ay < y_cut,
        ay / 4.5,
        np.power(
            np.maximum((ay + (_BT2020_ALPHA - 1.0)) / _BT2020_ALPHA, 0.0), 1.0 / 0.45
        ),
    )
    return _match_dtype(out, y)


# ProPhoto RGB (ROMM RGB ISO 22028-2, gamma=1.8 with linear toe)
_ROMM_ET = float(1.0 / 512.0)


def prophoto_encode(x: np.ndarray) -> np.ndarray:
    x = _arr(x)
    s = np.sign(x)
    ax = np.abs(x)
    out = s * np.where(
        ax < _ROMM_ET, 16.0 * ax, np.power(np.maximum(ax, 1e-18), 1.0 / 1.8)
    )
    return _match_dtype(out, x)


def prophoto_decode(y: np.ndarray) -> np.ndarray:
    y = _arr(y)
    s = np.sign(y)
    ay = np.abs(y)
    out = s * np.where(ay < 16.0 * _ROMM_ET, ay / 16.0, np.power(np.maximum(ay, 0.0), 1.8))
    return _match_dtype(out, y)


def _power_encode(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    inv_g = float(1.0 / gamma)

    def _fn(x: np.ndarray) -> np.ndarray:
        a = _arr(x)
        return _match_dtype(np.sign(a) * np.power(np.abs(a), inv_g), a)

    return _fn


def _power_decode(gamma: float) -> Callable[[np.ndarray], np.ndarray]:
    g = float(gamma)

    def _fn(y: np.ndarray) -> np.ndarray:
        a = _arr(y)
        return _match_dtype(np.sign(a) * np.power(np.abs(a), g), a)

    return _fn


# C-6: 归一化可逆 STOPS 对数档位编码（18% 中灰 -> 0.5，覆盖 +/-10 档，带 C1 线性趾部保护）
_STOPS_RANGE = 10.0
_STOPS_TOE_EV = -8.0


def stops_encode(
    x: np.ndarray, mid_gray: float = 0.18, range_stops: float = _STOPS_RANGE
) -> np.ndarray:
    a = _arr(x)
    mg = float(mid_gray)
    span = float(2.0 * range_stops)
    x_cut = float(mg * (2.0**_STOPS_TOE_EV))
    y_cut = float(_STOPS_TOE_EV / span + 0.5)
    slope = float(1.0 / (span * math.log(2.0) * x_cut))
    out = np.where(
        a < x_cut,
        slope * (a - x_cut) + y_cut,
        np.log2(np.maximum(a / mg, 1e-18)) / span + 0.5,
    )
    return _match_dtype(out, a)


def stops_decode(
    y: np.ndarray, mid_gray: float = 0.18, range_stops: float = _STOPS_RANGE
) -> np.ndarray:
    a = _arr(y)
    mg = float(mid_gray)
    span = float(2.0 * range_stops)
    x_cut = float(mg * (2.0**_STOPS_TOE_EV))
    y_cut = float(_STOPS_TOE_EV / span + 0.5)
    slope = float(1.0 / (span * math.log(2.0) * x_cut))
    exp_arg = np.clip(span * (a - 0.5), -60.0, 60.0)
    out = np.where(
        a < y_cut,
        (a - y_cut) / slope + x_cut,
        mg * np.exp2(exp_arg),
    )
    return _match_dtype(out, a)


TRANSFER_REGISTRY: Dict[
    str, Tuple[Callable[[np.ndarray], np.ndarray], Callable[[np.ndarray], np.ndarray]]
] = {
    "LINEAR": (lambda x: _arr(x), lambda y: _arr(y)),
    "DAVINCI_INTERMEDIATE": (davinci_intermediate_encode, davinci_intermediate_decode),
    "APPLE_LOG": (apple_log_encode, apple_log_decode),
    "ARRI_LOGC3": (arri_logc3_encode, arri_logc3_decode),
    "ARRI_LOGC4": (arri_logc4_encode, arri_logc4_decode),
    "RED_LOG3G10": (red_log3g10_encode, red_log3g10_decode),
    "SONY_SLOG1": (sony_slog1_encode, sony_slog1_decode),
    "SONY_SLOG2": (sony_slog2_encode, sony_slog2_decode),
    "SONY_SLOG3": (sony_slog3_encode, sony_slog3_decode),
    "CANON_LOG": (canon_log_encode, canon_log_decode),
    "CANON_LOG2": (canon_log2_encode, canon_log2_decode),
    "CANON_LOG3": (canon_log3_encode, canon_log3_decode),
    "BMD_FILM_GEN5": (bmd_film_gen5_encode, bmd_film_gen5_decode),
    "PANASONIC_VLOG": (panasonic_vlog_encode, panasonic_vlog_decode),
    "FUJI_FLOG": (fuji_flog_encode, fuji_flog_decode),
    "FUJI_FLOG2": (fuji_flog2_encode, fuji_flog2_decode),
    "NIKON_NLOG": (nikon_nlog_encode, nikon_nlog_decode),
    "CINEON": (cineon_encode, cineon_decode),
    "ACESCC": (acescc_encode, acescc_decode),
    "ACESCCT": (acescct_encode, acescct_decode),
    "PQ_ST2084": (pq_encode, pq_decode),
    "PQ_ST2084_203": (
        lambda x: pq_encode(x, ref_white_nits=203.0),
        lambda y: pq_decode(y, ref_white_nits=203.0),
    ),
    "HLG": (hlg_oetf, hlg_oetf_inv),
    "REC709": (rec709_encode, rec709_decode),
    "BT2020": (bt2020_encode, bt2020_decode),
    "REC709_APPLE": (_power_encode(1.961), _power_decode(1.961)),
    "SRGB": (srgb_encode, srgb_decode),
    "ADOBE_RGB": (_power_encode(563.0 / 256.0), _power_decode(563.0 / 256.0)),
    "PROPHOTO_RGB": (prophoto_encode, prophoto_decode),
    "GAMMA_22": (_power_encode(2.2), _power_decode(2.2)),
    "GAMMA_24": (_power_encode(2.4), _power_decode(2.4)),
    "GAMMA_26": (_power_encode(2.6), _power_decode(2.6)),
    "STOPS": (stops_encode, stops_decode),
}


def encode(name: str, x: np.ndarray) -> np.ndarray:
    """将线性光值 x 编码为指定传递函数。"""
    return TRANSFER_REGISTRY[name.upper()][0](x)


def decode(name: str, y: np.ndarray) -> np.ndarray:
    """将指定传递函数编码值 y 解码为线性光值。"""
    return TRANSFER_REGISTRY[name.upper()][1](y)
