"""
Apple Metal GPU 原生加速桥接层 (ctypes -> libjioru_metal.dylib):
- 在 Apple Silicon (M1/M2/M3/M4) 统一内存架构下实现零拷贝单 CommandBuffer 端到端 GPU 处理
- 支持 4:2:0->4:4:4 WGIF / 3x3 彩色引导重建、暗部保护多半径/单半径去色带、CBM3D 空域去噪、
  过曝高光重建、3 层金字塔 TV-L1 代理光流 + 暗部保护时域 NLM 去闪烁、
  全部 25 色域 x 33 传递函数 Mega-Kernel（含 BT.2100 HLG OOTF、单遍 JMh ACES 2.1 与 Citardauq DRT）、
  片上 Threadgroup 帧级统计归约 (MaxCLL/MaxFALL/min/max) 与 4:4:4 TV-Range YCbCr 单次蓝噪声直出
- 在非 macOS、无 GPU 或沙盒环境中自动平滑回退到 NumPy CPU 后端
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import platform
import subprocess
import tempfile
from pathlib import Path
from typing import Dict, Optional, Tuple
import numpy as np

from . import finishing as fin

_METAL_DIR = Path(__file__).resolve().parent / "metal"
_DYLIB_PATH = _METAL_DIR / "libjioru_metal.dylib"
_MM_PATH = _METAL_DIR / "metal_engine.mm"
_KERNELS_PATH = _METAL_DIR / "kernels.metal"

_LIB: Optional[ctypes.CDLL] = None
_LIB_LOAD_ATTEMPTED = False

# C-7: 全部 33 种传递函数 ID 映射（与 kernels.metal decode_tf_scalar / encode_tf_scalar 严格一致）
METAL_TRANSFER_IDS: Dict[str, int] = {
    "LINEAR": 0,
    "REC709": 1,
    "SRGB": 2,
    "GAMMA_22": 3,
    "GAMMA_24": 4,
    "GAMMA_26": 5,
    "REC709_APPLE": 6,
    "BT2020": 7,
    "ADOBE_RGB": 8,
    "PROPHOTO_RGB": 9,
    "DAVINCI_INTERMEDIATE": 10,
    "ARRI_LOGC3": 11,
    "ARRI_LOGC4": 12,
    "SONY_SLOG3": 13,
    "RED_LOG3G10": 14,
    "CANON_LOG2": 15,
    "BMD_FILM_GEN5": 16,
    "APPLE_LOG": 17,
    "ACESCCT": 18,
    "PQ_ST2084": 19,
    "HLG": 20,
    "ACESCC": 21,
    "SONY_SLOG1": 22,
    "SONY_SLOG2": 23,
    "CANON_LOG": 24,
    "CANON_LOG3": 25,
    "PANASONIC_VLOG": 26,
    "FUJI_FLOG": 27,
    "FUJI_FLOG2": 28,
    "NIKON_NLOG": 29,
    "CINEON": 30,
    "PQ_ST2084_203": 31,
    "STOPS": 32,
}

DIRECTION_MODE_IDS = {
    "sdr_to_scene": 0,
    "sdr_to_sdr": 1,
    "scene_to_sdr": 2,
    "scene_to_scene": 3,
}

ROLLOFF_MODE_IDS = {
    "none": 0,
    "aces_roll_white": 1,
    "soft_knee": 2,
}

GAMUT_COMPRESS_IDS = {
    "none": 0,
    "aces13": 1,
    "rational": 2,
    "aces21": 3,
}

TONE_MAP_MODE_IDS = {
    "rational": 0,
    "aces21": 1,
}

YCBCR_MATRIX_IDS = {
    "BT709": 0,
    "BT601": 1,
    "BT2020": 2,
}

CHROMA_MODE_IDS = {
    "auto": 0,
    "wgif": 0,
    "guided": 1,
    "cosited": 2,
    "guided_rgb": 3,
}

DEBAND_MODE_IDS = {
    "none": 0,
    "multi_radius": 1,
    "single_radius": 2,
}


class ColorTransformParamsC(ctypes.Structure):
    _fields_ = [
        ("width", ctypes.c_uint32),
        ("height", ctypes.c_uint32),
        ("direction_mode", ctypes.c_uint32),
        ("input_tf", ctypes.c_uint32),
        ("target_tf", ctypes.c_uint32),
        ("rolloff_mode", ctypes.c_uint32),
        ("gamut_compress", ctypes.c_uint32),
        ("apply_dither", ctypes.c_uint32),
        ("dither_bits", ctypes.c_uint32),
        ("tile_size", ctypes.c_uint32),
        ("frame_idx", ctypes.c_uint32),
        ("output_mode", ctypes.c_uint32),
        ("tone_map_mode", ctypes.c_uint32),
        ("out_ycbcr_matrix", ctypes.c_uint32),
        ("drt_c1", ctypes.c_float),
        ("drt_c2", ctypes.c_float),
        ("drt_c3", ctypes.c_float),
        ("drt_contrast", ctypes.c_float),
        ("drt_sat_preserve", ctypes.c_float),
        ("drt_dst_max", ctypes.c_float),
        ("hdr_diffuse_nits", ctypes.c_float),
        ("hlg_peak_nits", ctypes.c_float),
        ("inp_peak_nits", ctypes.c_float),
        ("m00", ctypes.c_float),
        ("m01", ctypes.c_float),
        ("m02", ctypes.c_float),
        ("m10", ctypes.c_float),
        ("m11", ctypes.c_float),
        ("m12", ctypes.c_float),
        ("m20", ctypes.c_float),
        ("m21", ctypes.c_float),
        ("m22", ctypes.c_float),
        ("aces2_g", ctypes.c_float),
        ("aces2_t1", ctypes.c_float),
        ("aces2_m2", ctypes.c_float),
        ("aces2_s2", ctypes.c_float),
        ("aces2_peak_nits", ctypes.c_float),
        ("aces2_gc_scale", ctypes.c_float),
        ("cam_f00", ctypes.c_float),
        ("cam_f01", ctypes.c_float),
        ("cam_f02", ctypes.c_float),
        ("cam_f10", ctypes.c_float),
        ("cam_f11", ctypes.c_float),
        ("cam_f12", ctypes.c_float),
        ("cam_f20", ctypes.c_float),
        ("cam_f21", ctypes.c_float),
        ("cam_f22", ctypes.c_float),
        ("cam_i00", ctypes.c_float),
        ("cam_i01", ctypes.c_float),
        ("cam_i02", ctypes.c_float),
        ("cam_i10", ctypes.c_float),
        ("cam_i11", ctypes.c_float),
        ("cam_i12", ctypes.c_float),
        ("cam_i20", ctypes.c_float),
        ("cam_i21", ctypes.c_float),
        ("cam_i22", ctypes.c_float),
    ]


class FrameStatsC(ctypes.Structure):
    _fields_ = [
        ("min_val", ctypes.c_float),
        ("max_val", ctypes.c_float),
        ("max_cll_nits", ctypes.c_float),
        ("max_fall_nits", ctypes.c_float),
    ]


assert ctypes.sizeof(ColorTransformParamsC) == 224, (
    f"ColorTransformParamsC size {ctypes.sizeof(ColorTransformParamsC)} != 224"
)
assert ctypes.sizeof(FrameStatsC) == 16, (
    f"FrameStatsC size {ctypes.sizeof(FrameStatsC)} != 16"
)


def _metal_source_digest() -> str:
    """P-4: 联合计算 metal_engine.mm + kernels.metal 的 SHA-256 摘要，杜绝着色器更新后旧缓存失配。"""
    h = hashlib.sha256()
    if _MM_PATH.exists():
        h.update(_MM_PATH.read_bytes())
    if _KERNELS_PATH.exists():
        h.update(_KERNELS_PATH.read_bytes())
    return h.hexdigest()[:14]


def _select_metal_cache_dir() -> Optional[Path]:
    candidates = []
    env_cache = os.environ.get("JIORU_AI2DI_CACHE_DIR")
    if env_cache:
        candidates.append(Path(env_cache) / "metal")
    candidates.append(Path.home() / "Library" / "Caches" / "jioru-ai2di" / "metal")
    candidates.append(Path(tempfile.gettempdir()) / "jioru-ai2di" / "metal")
    for cache_dir in candidates:
        try:
            cache_dir.mkdir(parents=True, exist_ok=True)
            return cache_dir
        except OSError:
            continue
    return None


def _resolve_or_compile_metallib() -> Optional[Path]:
    """P-4: 尝试使用 xcrun metal/metallib 预编译并磁盘缓存 .metallib（无工具链时自动静默跳过）。"""
    if platform.system() != "Darwin" or not _KERNELS_PATH.exists():
        return None
    cache_dir = _select_metal_cache_dir()
    if cache_dir is None:
        return None
    digest = _metal_source_digest()
    target_lib = cache_dir / f"jioru_kernels_{digest}.metallib"
    if target_lib.exists():
        return target_lib

    pid = os.getpid()
    air_tmp = cache_dir / f".jioru_{digest}_{pid}.air"
    lib_tmp = cache_dir / f".jioru_{digest}_{pid}.metallib.tmp"
    try:
        subprocess.check_call(
            [
                "xcrun",
                "-sdk",
                "macosx",
                "metal",
                "-O3",
                "-c",
                str(_KERNELS_PATH),
                "-o",
                str(air_tmp),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call(
            ["xcrun", "-sdk", "macosx", "metallib", str(air_tmp), "-o", str(lib_tmp)],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(lib_tmp, target_lib)
        return target_lib
    except Exception:
        return None
    finally:
        for p in (air_tmp, lib_tmp):
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass


def _resolve_or_compile_dylib() -> Optional[Path]:
    """优先复用与当前源码时间戳/联合哈希匹配的 dylib，缺失时由源码即时编译。"""
    if _DYLIB_PATH.exists():
        mm_ok = not _MM_PATH.exists() or _DYLIB_PATH.stat().st_mtime >= _MM_PATH.stat().st_mtime
        kl_ok = not _KERNELS_PATH.exists() or _DYLIB_PATH.stat().st_mtime >= _KERNELS_PATH.stat().st_mtime
        if mm_ok and kl_ok:
            return _DYLIB_PATH

    if not _MM_PATH.exists():
        return None
    cache_dir = _select_metal_cache_dir()
    if cache_dir is None:
        return None
    arch = platform.machine() or "unknown"
    digest = _metal_source_digest()
    target_path = cache_dir / f"libjioru_metal_{arch}_{digest}.dylib"
    if target_path.exists():
        return target_path

    tmp_path = target_path.with_name(f".{target_path.name}.{os.getpid()}.tmp")
    try:
        subprocess.check_call(
            [
                "clang++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fobjc-arc",
                "-install_name",
                "@rpath/libjioru_metal.dylib",
                str(_MM_PATH),
                "-framework",
                "Metal",
                "-framework",
                "Foundation",
                "-o",
                str(tmp_path),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        os.replace(tmp_path, target_path)
        return target_path
    except Exception:
        try:
            if tmp_path.exists():
                tmp_path.unlink()
        except OSError:
            pass
        return None


def _ensure_dylib() -> Optional[ctypes.CDLL]:
    global _LIB, _LIB_LOAD_ATTEMPTED
    if _LIB_LOAD_ATTEMPTED:
        return _LIB
    _LIB_LOAD_ATTEMPTED = True
    if platform.system() != "Darwin":
        return None
    dylib_path = _resolve_or_compile_dylib()
    if dylib_path is None or not dylib_path.exists():
        return None

    try:
        lib = ctypes.CDLL(str(dylib_path))
    except OSError:
        return None

    lib.jioru_metal_available.argtypes = []
    lib.jioru_metal_available.restype = ctypes.c_int

    lib.jioru_metal_device_name.argtypes = [ctypes.c_char_p, ctypes.c_int]
    lib.jioru_metal_device_name.restype = ctypes.c_int

    lib.jioru_metal_create.argtypes = [
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_float),
        ctypes.c_uint32,
        ctypes.c_char_p,
        ctypes.c_int,
    ]
    lib.jioru_metal_create.restype = ctypes.c_void_p

    lib.jioru_metal_destroy.argtypes = [ctypes.c_void_p]
    lib.jioru_metal_destroy.restype = None

    lib.jioru_metal_set_cusp_lut.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_float),
    ]
    lib.jioru_metal_set_cusp_lut.restype = ctypes.c_int

    lib.jioru_metal_get_input_420_ptrs.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.jioru_metal_get_input_420_ptrs.restype = ctypes.c_int

    lib.jioru_metal_get_input_rgb16_ptr.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
    lib.jioru_metal_get_input_rgb16_ptr.restype = ctypes.c_void_p

    lib.jioru_metal_get_output_ptr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.jioru_metal_get_output_ptr.restype = ctypes.c_void_p

    lib.jioru_metal_process_420_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ColorTransformParamsC),
        ctypes.c_void_p,
        ctypes.POINTER(FrameStatsC),
    ]
    lib.jioru_metal_process_420_frame.restype = ctypes.c_int

    lib.jioru_metal_process_rgb16_frame.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ColorTransformParamsC),
        ctypes.c_void_p,
        ctypes.POINTER(FrameStatsC),
    ]
    lib.jioru_metal_process_rgb16_frame.restype = ctypes.c_int

    lib.jioru_metal_deflicker_push_420.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.jioru_metal_deflicker_push_420.restype = ctypes.c_int

    lib.jioru_metal_deflicker_push_rgb16.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
    ]
    lib.jioru_metal_deflicker_push_rgb16.restype = ctypes.c_int

    lib.jioru_metal_deflicker_emit.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ColorTransformParamsC),
        ctypes.c_void_p,
        ctypes.POINTER(FrameStatsC),
    ]
    lib.jioru_metal_deflicker_emit.restype = ctypes.c_int

    lib.jioru_metal_submit_420_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_int32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ColorTransformParamsC),
    ]
    lib.jioru_metal_submit_420_async.restype = ctypes.c_int

    lib.jioru_metal_submit_rgb16_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_float,
        ctypes.c_uint32,
        ctypes.POINTER(ColorTransformParamsC),
    ]
    lib.jioru_metal_submit_rgb16_async.restype = ctypes.c_int

    lib.jioru_metal_deflicker_emit_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.c_uint32,
        ctypes.POINTER(ColorTransformParamsC),
    ]
    lib.jioru_metal_deflicker_emit_async.restype = ctypes.c_int

    lib.jioru_metal_collect_async.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint32,
        ctypes.c_void_p,
        ctypes.POINTER(FrameStatsC),
    ]
    lib.jioru_metal_collect_async.restype = ctypes.c_int

    _LIB = lib
    return _LIB


def is_metal_available() -> bool:
    lib = _ensure_dylib()
    if lib is None or not _KERNELS_PATH.exists():
        return False
    return bool(lib.jioru_metal_available())


def metal_device_name() -> Optional[str]:
    lib = _ensure_dylib()
    if lib is None:
        return None
    buf = ctypes.create_string_buffer(256)
    if lib.jioru_metal_device_name(buf, 256):
        return buf.value.decode("utf-8", errors="replace")
    return None


def metal_supports_pipeline(
    *,
    input_transfer: str,
    target_transfer: str,
    bm3d_sigma: float,
    deband_mode: str,
    deflicker: bool,
    deflicker_radius: int,
    chroma_mode: str = "wgif",
    cat_method: str = "BRADFORD",
    cross_whitepoint: bool = False,
) -> Tuple[bool, str]:
    """检查当前配置是否全部由 Metal GPU 原生支持（全部 33 条曲线、CBM3D、single_radius 与 guided_rgb 均原生支持）。"""
    _ = bm3d_sigma
    if not is_metal_available():
        return False, "Metal GPU 不可用"
    if input_transfer.upper() not in METAL_TRANSFER_IDS:
        return False, f"输入曲线 {input_transfer} 未纳入 Metal 内核"
    if target_transfer.upper() not in METAL_TRANSFER_IDS:
        return False, f"目标曲线 {target_transfer} 未纳入 Metal 内核"
    if deband_mode not in DEBAND_MODE_IDS:
        return False, f"未知去色带模式 {deband_mode}"
    if chroma_mode not in CHROMA_MODE_IDS:
        return False, f"未知色度重建模式 {chroma_mode}"
    if cat_method.upper() == "BRADFORD_NONLINEAR" and cross_whitepoint:
        return False, "非线性 Bradford 跨白点色适应走逐像素 CPU 精确幂次路径"
    if deflicker and deflicker_radius > 2:
        return False, "Metal 时域 NLM 窗口半径上限为 2（5 帧）"
    return True, "ok"


def _resolve_deband_mode_id(enable_deband: bool, deband_mode: Optional[str]) -> int:
    if not enable_deband:
        return 0
    if deband_mode is None:
        return 1
    return DEBAND_MODE_IDS.get(deband_mode, 1)


def _check_rc(rc: int, op: str) -> None:
    if rc != 0:
        raise RuntimeError(f"Apple Metal {op} 执行失败 (rc={rc})")


class MetalGPUContext:
    """封装单视频任务的 Metal GPU 资源上下文（可复用于同分辨率批处理所有帧，零重复分配）。"""

    def __init__(
        self,
        width: int,
        height: int,
        *,
        deflicker_radius: int = 0,
        blue_tile: Optional[np.ndarray] = None,
    ) -> None:
        lib = _ensure_dylib()
        if lib is None:
            raise RuntimeError("Metal 共享库加载失败")
        self._lib = lib
        self.width = int(width)
        self.height = int(height)
        self.cw = (self.width + 1) // 2
        self.ch = (self.height + 1) // 2
        self.max_window = (2 * deflicker_radius + 1) if deflicker_radius > 0 else 1
        tile = (
            np.ascontiguousarray(blue_tile, dtype=np.float32)
            if blue_tile is not None
            else np.ascontiguousarray(
                fin.get_cached_blue_noise_tile(128, 2025), dtype=np.float32
            )
        )
        self.tile_size = int(tile.shape[0])
        metallib_path = _resolve_or_compile_metallib()
        metallib_bytes = str(metallib_path).encode("utf-8") if metallib_path else b""
        err_buf = ctypes.create_string_buffer(1024)
        handle = lib.jioru_metal_create(
            str(_KERNELS_PATH).encode("utf-8"),
            metallib_bytes,
            ctypes.c_uint32(self.width),
            ctypes.c_uint32(self.height),
            ctypes.c_uint32(self.max_window),
            tile.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            ctypes.c_uint32(self.tile_size),
            err_buf,
            1024,
        )
        if not handle:
            raise RuntimeError(
                f"初始化 Apple Metal 引擎失败: {err_buf.value.decode('utf-8', errors='replace')}"
            )
        self._handle = handle
        self._out_u16 = np.empty((self.height, self.width, 3), dtype="<u2")
        self._out_yuv_planar = np.empty((3, self.height, self.width), dtype="<u2")
        self._out_f32 = np.empty((self.height, self.width, 3), dtype=np.float32)
        self._out_u16_banks = [
            np.empty((self.height, self.width, 3), dtype="<u2"),
            np.empty((self.height, self.width, 3), dtype="<u2"),
        ]
        self._out_yuv_banks = [
            np.empty((3, self.height, self.width), dtype="<u2"),
            np.empty((3, self.height, self.width), dtype="<u2"),
        ]
        self._out_f32_banks = [
            np.empty((self.height, self.width, 3), dtype=np.float32),
            np.empty((self.height, self.width, 3), dtype=np.float32),
        ]
        self.last_frame_stats = FrameStatsC()
        self.bank_frame_stats = [FrameStatsC(), FrameStatsC()]

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.jioru_metal_destroy(self._handle)
            self._handle = None

    def __enter__(self) -> "MetalGPUContext":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()

    def set_cusp_lut(self, cusp_360x2: np.ndarray) -> None:
        arr = np.ascontiguousarray(cusp_360x2, dtype=np.float32)
        if arr.shape != (360, 2):
            raise ValueError(f"ACES 2.1 Cusp LUT 需要 shape=(360, 2)，收到 {arr.shape}")
        rc = self._lib.jioru_metal_set_cusp_lut(
            self._handle,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        )
        _check_rc(rc, "set_cusp_lut")

    def get_shared_420_arrays(
        self, slot: int, src_bits: int
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """P-3: 返回直接映射统一内存 MTLResourceStorageModeShared 的 (Y, Cb, Cr) NumPy 视图。"""
        yp = ctypes.c_void_p()
        cbp = ctypes.c_void_p()
        crp = ctypes.c_void_p()
        rc = self._lib.jioru_metal_get_input_420_ptrs(
            self._handle,
            ctypes.c_uint32(slot),
            ctypes.byref(yp),
            ctypes.byref(cbp),
            ctypes.byref(crp),
        )
        _check_rc(rc, "get_input_420_ptrs")
        bps = 2 if src_bits > 8 else 1
        dtype = np.dtype("<u2") if bps == 2 else np.dtype(np.uint8)
        yb = (ctypes.c_uint8 * (self.height * self.width * bps)).from_address(yp.value)  # type: ignore[arg-type]
        cbb = (ctypes.c_uint8 * (self.ch * self.cw * bps)).from_address(cbp.value)  # type: ignore[arg-type]
        crb = (ctypes.c_uint8 * (self.ch * self.cw * bps)).from_address(crp.value)  # type: ignore[arg-type]
        return (
            np.frombuffer(yb, dtype=dtype).reshape((self.height, self.width)),
            np.frombuffer(cbb, dtype=dtype).reshape((self.ch, self.cw)),
            np.frombuffer(crb, dtype=dtype).reshape((self.ch, self.cw)),
        )

    def get_shared_rgb16_array(self, slot: int) -> np.ndarray:
        """P-3: 返回直接映射统一内存 MTLResourceStorageModeShared 的 (H, W, 3) uint16 视图。"""
        ptr = self._lib.jioru_metal_get_input_rgb16_ptr(
            self._handle, ctypes.c_uint32(slot)
        )
        if not ptr:
            raise RuntimeError(f"无法获取 slot={slot} 的共享 RGB16 缓冲区")
        buf = (ctypes.c_uint8 * (self.height * self.width * 6)).from_address(ptr)
        return np.frombuffer(buf, dtype="<u2").reshape((self.height, self.width, 3))

    def build_color_params(
        self,
        *,
        direction_mode: str,
        input_transfer: str,
        target_transfer: str,
        rolloff_mode: str,
        gamut_compress: str,
        apply_dither: bool,
        dither_bits: int,
        frame_idx: int,
        output_mode: int,  # 0=uint16_rgb48, 1=float32_rgb, 2=uint16_yuv444_planar_tv
        drt_c1: float,
        drt_c2: float,
        drt_c3: float,
        drt_contrast: float,
        hdr_diffuse_nits: float,
        m_src_to_dst: np.ndarray,
        drt_sat_preserve: float = 0.0,
        drt_dst_max: float = 1.0,
        hlg_peak_nits: Optional[float] = None,
        inp_peak_nits: Optional[float] = None,
        hlg_peak_scale: Optional[float] = None,
        inp_peak_scale: Optional[float] = None,
        out_ycbcr_matrix: str = "BT709",
        tone_map_mode: str = "rational",
        aces2_g: float = 1.15,
        aces2_t1: float = 0.04,
        aces2_m2: float = 1.0,
        aces2_s2: float = 1.0,
        aces2_peak_nits: float = 100.0,
        aces2_gc_scale: float = 1.0,
        m_cam_fwd: Optional[np.ndarray] = None,
        m_cam_inv: Optional[np.ndarray] = None,
    ) -> ColorTransformParamsC:
        M = np.asarray(m_src_to_dst, dtype=np.float64)
        CF = np.eye(3, dtype=np.float64) if m_cam_fwd is None else np.asarray(m_cam_fwd, dtype=np.float64)
        CI = np.eye(3, dtype=np.float64) if m_cam_inv is None else np.asarray(m_cam_inv, dtype=np.float64)
        eff_hlg_peak = (
            float(hlg_peak_nits)
            if hlg_peak_nits is not None
            else (float(hlg_peak_scale) * 100.0 if hlg_peak_scale is not None else 1000.0)
        )
        eff_inp_peak = (
            float(inp_peak_nits)
            if inp_peak_nits is not None
            else (float(inp_peak_scale) * 100.0 if inp_peak_scale is not None else 1000.0)
        )
        return ColorTransformParamsC(
            width=self.width,
            height=self.height,
            direction_mode=DIRECTION_MODE_IDS[direction_mode],
            input_tf=METAL_TRANSFER_IDS[input_transfer.upper()],
            target_tf=METAL_TRANSFER_IDS[target_transfer.upper()],
            rolloff_mode=ROLLOFF_MODE_IDS[rolloff_mode],
            gamut_compress=GAMUT_COMPRESS_IDS[gamut_compress],
            apply_dither=1 if apply_dither else 0,
            dither_bits=int(dither_bits),
            tile_size=self.tile_size,
            frame_idx=int(frame_idx),
            output_mode=int(output_mode),
            tone_map_mode=TONE_MAP_MODE_IDS[tone_map_mode],
            out_ycbcr_matrix=YCBCR_MATRIX_IDS.get(out_ycbcr_matrix.upper(), 0),
            drt_c1=float(drt_c1),
            drt_c2=float(drt_c2),
            drt_c3=float(drt_c3),
            drt_contrast=float(drt_contrast),
            drt_sat_preserve=float(drt_sat_preserve),
            drt_dst_max=float(drt_dst_max),
            hdr_diffuse_nits=float(hdr_diffuse_nits),
            hlg_peak_nits=eff_hlg_peak,
            inp_peak_nits=eff_inp_peak,
            m00=float(M[0, 0]),
            m01=float(M[0, 1]),
            m02=float(M[0, 2]),
            m10=float(M[1, 0]),
            m11=float(M[1, 1]),
            m12=float(M[1, 2]),
            m20=float(M[2, 0]),
            m21=float(M[2, 1]),
            m22=float(M[2, 2]),
            aces2_g=float(aces2_g),
            aces2_t1=float(aces2_t1),
            aces2_m2=float(aces2_m2),
            aces2_s2=float(aces2_s2),
            aces2_peak_nits=float(aces2_peak_nits),
            aces2_gc_scale=float(aces2_gc_scale),
            cam_f00=float(CF[0, 0]),
            cam_f01=float(CF[0, 1]),
            cam_f02=float(CF[0, 2]),
            cam_f10=float(CF[1, 0]),
            cam_f11=float(CF[1, 1]),
            cam_f12=float(CF[1, 2]),
            cam_f20=float(CF[2, 0]),
            cam_f21=float(CF[2, 1]),
            cam_f22=float(CF[2, 2]),
            cam_i00=float(CI[0, 0]),
            cam_i01=float(CI[0, 1]),
            cam_i02=float(CI[0, 2]),
            cam_i10=float(CI[1, 0]),
            cam_i11=float(CI[1, 1]),
            cam_i12=float(CI[1, 2]),
            cam_i20=float(CI[2, 0]),
            cam_i21=float(CI[2, 1]),
            cam_i22=float(CI[2, 2]),
        )

    def _select_out_array(self, output_mode: int, bank: Optional[int] = None) -> np.ndarray:
        if bank is None:
            if output_mode == 1:
                return self._out_f32
            if output_mode == 2:
                return self._out_yuv_planar
            return self._out_u16
        b = bank & 1
        if output_mode == 1:
            return self._out_f32_banks[b]
        if output_mode == 2:
            return self._out_yuv_banks[b]
        return self._out_u16_banks[b]

    def process_420_frame(
        self,
        y_arr: Optional[np.ndarray],
        cb_arr: Optional[np.ndarray],
        cr_arr: Optional[np.ndarray],
        *,
        src_bits: int,
        full_range: bool,
        chroma_mode: str,
        wgif_radius: int,
        wgif_eps: float,
        ycbcr_matrix: str,
        enable_deband: bool,
        color_params: ColorTransformParamsC,
        deband_mode: Optional[str] = None,
        bm3d_sigma: float = 0.0,
        highlight_reconstruct: bool = False,
    ) -> np.ndarray:
        y_ptr = np.ascontiguousarray(y_arr).ctypes.data if y_arr is not None else 0
        cb_ptr = np.ascontiguousarray(cb_arr).ctypes.data if cb_arr is not None else 0
        cr_ptr = np.ascontiguousarray(cr_arr).ctypes.data if cr_arr is not None else 0
        out_arr = self._select_out_array(color_params.output_mode)
        rc = self._lib.jioru_metal_process_420_frame(
            self._handle,
            y_ptr,
            cb_ptr,
            cr_ptr,
            ctypes.c_uint32(src_bits),
            ctypes.c_uint32(1 if full_range else 0),
            ctypes.c_uint32(CHROMA_MODE_IDS[chroma_mode]),
            ctypes.c_int32(wgif_radius),
            ctypes.c_float(wgif_eps),
            ctypes.c_uint32(YCBCR_MATRIX_IDS[ycbcr_matrix.upper()]),
            ctypes.c_uint32(_resolve_deband_mode_id(enable_deband, deband_mode)),
            ctypes.c_float(bm3d_sigma),
            ctypes.c_uint32(1 if highlight_reconstruct else 0),
            ctypes.byref(color_params),
            out_arr.ctypes.data,
            ctypes.byref(self.last_frame_stats),
        )
        _check_rc(rc, "process_420_frame")
        return out_arr

    def process_rgb16_frame(
        self,
        rgb16_arr: Optional[np.ndarray],
        *,
        enable_deband: bool,
        color_params: ColorTransformParamsC,
        ycbcr_matrix: str = "BT709",
        deband_mode: Optional[str] = None,
        bm3d_sigma: float = 0.0,
        highlight_reconstruct: bool = False,
    ) -> np.ndarray:
        in_ptr = (
            np.ascontiguousarray(rgb16_arr, dtype="<u2").ctypes.data
            if rgb16_arr is not None
            else 0
        )
        out_arr = self._select_out_array(color_params.output_mode)
        rc = self._lib.jioru_metal_process_rgb16_frame(
            self._handle,
            in_ptr,
            ctypes.c_uint32(YCBCR_MATRIX_IDS.get(ycbcr_matrix.upper(), 0)),
            ctypes.c_uint32(_resolve_deband_mode_id(enable_deband, deband_mode)),
            ctypes.c_float(bm3d_sigma),
            ctypes.c_uint32(1 if highlight_reconstruct else 0),
            ctypes.byref(color_params),
            out_arr.ctypes.data,
            ctypes.byref(self.last_frame_stats),
        )
        _check_rc(rc, "process_rgb16_frame")
        return out_arr

    def deflicker_push_420(
        self,
        slot: int,
        prev_slot: int,
        y_arr: Optional[np.ndarray],
        cb_arr: Optional[np.ndarray],
        cr_arr: Optional[np.ndarray],
        *,
        src_bits: int,
        full_range: bool,
        chroma_mode: str,
        wgif_radius: int,
        wgif_eps: float,
        ycbcr_matrix: str,
        enable_deband: bool,
        frame_idx: int,
        deband_mode: Optional[str] = None,
        bm3d_sigma: float = 0.0,
        highlight_reconstruct: bool = False,
    ) -> None:
        y_ptr = np.ascontiguousarray(y_arr).ctypes.data if y_arr is not None else 0
        cb_ptr = np.ascontiguousarray(cb_arr).ctypes.data if cb_arr is not None else 0
        cr_ptr = np.ascontiguousarray(cr_arr).ctypes.data if cr_arr is not None else 0
        rc = self._lib.jioru_metal_deflicker_push_420(
            self._handle,
            ctypes.c_uint32(slot),
            ctypes.c_int32(prev_slot),
            y_ptr,
            cb_ptr,
            cr_ptr,
            ctypes.c_uint32(src_bits),
            ctypes.c_uint32(1 if full_range else 0),
            ctypes.c_uint32(CHROMA_MODE_IDS[chroma_mode]),
            ctypes.c_int32(wgif_radius),
            ctypes.c_float(wgif_eps),
            ctypes.c_uint32(YCBCR_MATRIX_IDS[ycbcr_matrix.upper()]),
            ctypes.c_uint32(_resolve_deband_mode_id(enable_deband, deband_mode)),
            ctypes.c_float(bm3d_sigma),
            ctypes.c_uint32(1 if highlight_reconstruct else 0),
            ctypes.c_uint32(frame_idx),
        )
        _check_rc(rc, "deflicker_push_420")

    def deflicker_push_rgb16(
        self,
        slot: int,
        prev_slot: int,
        rgb16_arr: Optional[np.ndarray],
        *,
        ycbcr_matrix: str,
        enable_deband: bool,
        frame_idx: int,
        deband_mode: Optional[str] = None,
        bm3d_sigma: float = 0.0,
        highlight_reconstruct: bool = False,
    ) -> None:
        in_ptr = (
            np.ascontiguousarray(rgb16_arr, dtype="<u2").ctypes.data
            if rgb16_arr is not None
            else 0
        )
        rc = self._lib.jioru_metal_deflicker_push_rgb16(
            self._handle,
            ctypes.c_uint32(slot),
            ctypes.c_int32(prev_slot),
            in_ptr,
            ctypes.c_uint32(YCBCR_MATRIX_IDS[ycbcr_matrix.upper()]),
            ctypes.c_uint32(_resolve_deband_mode_id(enable_deband, deband_mode)),
            ctypes.c_float(bm3d_sigma),
            ctypes.c_uint32(1 if highlight_reconstruct else 0),
            ctypes.c_uint32(frame_idx),
        )
        _check_rc(rc, "deflicker_push_rgb16")

    def deflicker_emit(
        self,
        active_slots: list[int],
        center_pos: int,
        *,
        ycbcr_matrix: str,
        color_params: ColorTransformParamsC,
    ) -> np.ndarray:
        n = len(active_slots)
        slots_c = (ctypes.c_uint32 * n)(*active_slots)
        out_arr = self._select_out_array(color_params.output_mode)
        rc = self._lib.jioru_metal_deflicker_emit(
            self._handle,
            slots_c,
            ctypes.c_uint32(n),
            ctypes.c_uint32(center_pos),
            ctypes.c_uint32(YCBCR_MATRIX_IDS[ycbcr_matrix.upper()]),
            ctypes.byref(color_params),
            out_arr.ctypes.data,
            ctypes.byref(self.last_frame_stats),
        )
        _check_rc(rc, "deflicker_emit")
        return out_arr

    def submit_420_async(
        self,
        bank: int,
        y_arr: Optional[np.ndarray],
        cb_arr: Optional[np.ndarray],
        cr_arr: Optional[np.ndarray],
        *,
        src_bits: int,
        full_range: bool,
        chroma_mode: str,
        wgif_radius: int,
        wgif_eps: float,
        ycbcr_matrix: str,
        enable_deband: bool,
        color_params: ColorTransformParamsC,
        deband_mode: Optional[str] = None,
        bm3d_sigma: float = 0.0,
        highlight_reconstruct: bool = False,
    ) -> None:
        y_ptr = np.ascontiguousarray(y_arr).ctypes.data if y_arr is not None else 0
        cb_ptr = np.ascontiguousarray(cb_arr).ctypes.data if cb_arr is not None else 0
        cr_ptr = np.ascontiguousarray(cr_arr).ctypes.data if cr_arr is not None else 0
        rc = self._lib.jioru_metal_submit_420_async(
            self._handle,
            ctypes.c_uint32(bank & 1),
            y_ptr,
            cb_ptr,
            cr_ptr,
            ctypes.c_uint32(src_bits),
            ctypes.c_uint32(1 if full_range else 0),
            ctypes.c_uint32(CHROMA_MODE_IDS[chroma_mode]),
            ctypes.c_int32(wgif_radius),
            ctypes.c_float(wgif_eps),
            ctypes.c_uint32(YCBCR_MATRIX_IDS[ycbcr_matrix.upper()]),
            ctypes.c_uint32(_resolve_deband_mode_id(enable_deband, deband_mode)),
            ctypes.c_float(bm3d_sigma),
            ctypes.c_uint32(1 if highlight_reconstruct else 0),
            ctypes.byref(color_params),
        )
        _check_rc(rc, "submit_420_async")

    def submit_rgb16_async(
        self,
        bank: int,
        rgb16_arr: Optional[np.ndarray],
        *,
        enable_deband: bool,
        color_params: ColorTransformParamsC,
        ycbcr_matrix: str = "BT709",
        deband_mode: Optional[str] = None,
        bm3d_sigma: float = 0.0,
        highlight_reconstruct: bool = False,
    ) -> None:
        in_ptr = (
            np.ascontiguousarray(rgb16_arr, dtype="<u2").ctypes.data
            if rgb16_arr is not None
            else 0
        )
        rc = self._lib.jioru_metal_submit_rgb16_async(
            self._handle,
            ctypes.c_uint32(bank & 1),
            in_ptr,
            ctypes.c_uint32(YCBCR_MATRIX_IDS.get(ycbcr_matrix.upper(), 0)),
            ctypes.c_uint32(_resolve_deband_mode_id(enable_deband, deband_mode)),
            ctypes.c_float(bm3d_sigma),
            ctypes.c_uint32(1 if highlight_reconstruct else 0),
            ctypes.byref(color_params),
        )
        _check_rc(rc, "submit_rgb16_async")

    def deflicker_emit_async(
        self,
        bank: int,
        active_slots: list[int],
        center_pos: int,
        *,
        ycbcr_matrix: str,
        color_params: ColorTransformParamsC,
    ) -> None:
        n = len(active_slots)
        slots_c = (ctypes.c_uint32 * n)(*active_slots)
        rc = self._lib.jioru_metal_deflicker_emit_async(
            self._handle,
            ctypes.c_uint32(bank & 1),
            slots_c,
            ctypes.c_uint32(n),
            ctypes.c_uint32(center_pos),
            ctypes.c_uint32(YCBCR_MATRIX_IDS[ycbcr_matrix.upper()]),
            ctypes.byref(color_params),
        )
        _check_rc(rc, "deflicker_emit_async")

    def collect_async(self, bank: int, output_mode: int = 0) -> np.ndarray:
        b = bank & 1
        out_arr = self._select_out_array(output_mode, bank=b)
        rc = self._lib.jioru_metal_collect_async(
            self._handle,
            ctypes.c_uint32(b),
            out_arr.ctypes.data,
            ctypes.byref(self.bank_frame_stats[b]),
        )
        _check_rc(rc, "collect_async")
        self.last_frame_stats = self.bank_frame_stats[b]
        return out_arr


class MetalContextPool:
    """P-4: 批处理 (batch) 跨文件 GPU 上下文复用池，同分辨率/窗口尺寸视频零缓冲重分配、零 PSO 重建。"""

    def __init__(self) -> None:
        self._pool: Dict[Tuple[int, int, int], MetalGPUContext] = {}

    def acquire(
        self,
        width: int,
        height: int,
        *,
        deflicker_radius: int = 0,
        blue_tile: Optional[np.ndarray] = None,
    ) -> MetalGPUContext:
        max_win = (2 * deflicker_radius + 1) if deflicker_radius > 0 else 1
        key = (int(width), int(height), int(max_win))
        ctx = self._pool.get(key)
        if ctx is None or getattr(ctx, "_handle", None) is None:
            ctx = MetalGPUContext(
                width, height, deflicker_radius=deflicker_radius, blue_tile=blue_tile
            )
            self._pool[key] = ctx
        return ctx

    def close_all(self) -> None:
        for ctx in self._pool.values():
            ctx.close()
        self._pool.clear()

    def __enter__(self) -> "MetalContextPool":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close_all()
