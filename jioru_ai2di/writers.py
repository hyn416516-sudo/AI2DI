"""
专业电影媒体与 Sidecar 写入器:
1. 纯 Python 标准 OpenEXR 2.0 16-bit Half-Float 扫描线写入器 (支持 NONE / ZIP 压缩与完整 ACES/时间码/色度坐标属性)
2. 纯 Python 标准 SMPTE ST 268 DPX 2.0 (SDPX, 10-bit Method A & 16-bit RGB) 写入器
3. FFmpeg 16-bit 管道专业视频编码器 (ProRes 4444 / 4444 XQ / 422 HQ / DNxHR 444 / HQX / FFV1 12-bit + 精确 NCLC 元数据)
4. 3D .cube LUT 生成器/解析器 & ASC CDL v1.2 XML 写入器
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import zlib
from pathlib import Path
from typing import Callable, Dict, Sequence, Tuple
import numpy as np

from . import finishing as fin


# =============================================================================
# 1. 纯 Python 标准 OpenEXR 2.0 (16-bit Half-Float) 写入器
# =============================================================================
def _exr_attr(name: str, type_name: str, payload: bytes) -> bytes:
    return (
        name.encode("ascii")
        + b"\x00"
        + type_name.encode("ascii")
        + b"\x00"
        + struct.pack("<I", len(payload))
        + payload
    )


def _exr_zip_compress(raw: bytes) -> bytes:
    """OpenEXR 标准 ZIP 预处理: 字节奇偶交错重排 + 差分预测编码 + zlib 压缩。"""
    arr = np.frombuffer(raw, dtype=np.uint8)
    n = arr.size
    half = (n + 1) // 2
    reordered = np.empty(n, dtype=np.uint8)
    reordered[:half] = arr[0::2]
    reordered[half:] = arr[1::2]
    # Predictor: out[0] = reordered[0]; out[i] = (reordered[i] - reordered[i-1] + 128) & 0xFF
    pred = np.empty(n, dtype=np.uint8)
    if n > 0:
        pred[0] = reordered[0]
        if n > 1:
            diff = (
                reordered[1:].astype(np.int16) - reordered[:-1].astype(np.int16) + 128
            ) & 0xFF
            pred[1:] = diff.astype(np.uint8)
    return zlib.compress(pred.tobytes(), level=6)


def write_exr_half(
    path: str | Path,
    rgb: np.ndarray,
    *,
    primaries_8: Sequence[float],
    fps_num: int = 24,
    fps_den: int = 1,
    timecode_hmsf: Tuple[int, int, int, int] = (1, 0, 0, 0),
    is_aces_ap0: bool = False,
    compression: str = "ZIP",
    creator: str = "JIORU AI-to-DI",
) -> dict:
    """
    写入严格符合 OpenEXR 2.0 规范的单部扫描线 16-bit Half-Float EXR 文件:
    - 通道严格按字母序 B, G, R 存储 (pixelType=1 HALF)
    - 写入 chromaticities、adoptedNeutral、acesImageContainerFlag、framesPerSecond、timeCode
    - compression 支持 "ZIP" (16行块, code=3) 或 "NONE" (1行块, code=0)
    """
    arr = np.asarray(rgb, dtype=np.float32)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"OpenEXR 写入需要 (H, W, 3) RGB 数组，收到 {arr.shape}")
    H, W, _ = arr.shape
    comp_upper = compression.upper()
    if comp_upper == "ZIP":
        comp_code = 3
        lines_per_chunk = 16
    elif comp_upper == "NONE":
        comp_code = 0
        lines_per_chunk = 1
    else:
        raise ValueError(f"OpenEXR 写入仅支持 ZIP 或 NONE，收到 {compression}")

    # 转为小端 IEEE 754 float16 (<f2)
    half_rgb = np.clip(arr, -65504.0, 65504.0).astype("<f2")

    # 1. 构造 Header
    chlist = bytearray()
    for ch_name in ("B", "G", "R"):
        chlist += ch_name.encode("ascii") + b"\x00"
        chlist += struct.pack("<iB3sii", 1, 0, b"\x00\x00\x00", 1, 1)
    chlist += b"\x00"

    meta_dict = fin.build_exr_metadata_dict(
        primaries_8=primaries_8,
        fps_num=fps_num,
        fps_den=fps_den,
        timecode_hmsf=timecode_hmsf,
        is_aces_ap0=is_aces_ap0,
        compression=comp_upper,
    )

    header = bytearray()
    header += b"\x76\x2f\x31\x01"  # OpenEXR magic
    header += struct.pack("<I", 2)  # version 2, single-part scanline
    header += _exr_attr("channels", "chlist", bytes(chlist))
    header += _exr_attr("compression", "compression", struct.pack("<B", comp_code))
    header += _exr_attr("dataWindow", "box2i", struct.pack("<4i", 0, 0, W - 1, H - 1))
    header += _exr_attr(
        "displayWindow", "box2i", struct.pack("<4i", 0, 0, W - 1, H - 1)
    )
    header += _exr_attr("lineOrder", "lineOrder", struct.pack("<B", 0))
    header += _exr_attr("pixelAspectRatio", "float", struct.pack("<f", 1.0))
    header += _exr_attr("screenWindowCenter", "v2f", struct.pack("<2f", 0.0, 0.0))
    header += _exr_attr("screenWindowWidth", "float", struct.pack("<f", 1.0))
    header += _exr_attr(
        "chromaticities", "chromaticities", struct.pack("<8f", *meta_dict["chromaticities"])
    )
    header += _exr_attr(
        "adoptedNeutral", "v2f", struct.pack("<2f", *meta_dict["adoptedNeutral"])
    )
    header += _exr_attr(
        "acesImageContainerFlag",
        "int",
        struct.pack("<i", meta_dict["acesImageContainerFlag"]),
    )
    header += _exr_attr(
        "framesPerSecond", "rational", struct.pack("<iI", int(fps_num), int(fps_den))
    )
    header += _exr_attr(
        "timeCode", "timecode", struct.pack("<II", int(meta_dict["timeCode"]), 0)
    )
    header += _exr_attr("software", "string", creator.encode("ascii", errors="ignore"))
    header += b"\x00"  # end of header

    # 2. 构造 Scanline Chunks
    chunks: list[tuple[int, bytes]] = []
    for y0 in range(0, H, lines_per_chunk):
        y1 = min(y0 + lines_per_chunk, H)
        block = half_rgb[y0:y1]  # (nh, W, 3) in R, G, B
        # OpenEXR 行内按通道字母序 B, G, R 排列
        bgr_planar = np.stack([block[..., 2], block[..., 1], block[..., 0]], axis=1)
        raw = bgr_planar.tobytes()
        if comp_code == 3:
            comp = _exr_zip_compress(raw)
            payload = comp if len(comp) < len(raw) else raw
        else:
            payload = raw
        chunks.append((y0, payload))

    # 3. 写入偏移表与数据块
    num_chunks = len(chunks)
    offset = len(header) + num_chunks * 8
    offsets = []
    chunk_blobs = []
    for y0, payload in chunks:
        offsets.append(offset)
        blob = struct.pack("<ii", y0, len(payload)) + payload
        chunk_blobs.append(blob)
        offset += len(blob)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(header)
        f.write(struct.pack(f"<{num_chunks}Q", *offsets))
        for blob in chunk_blobs:
            f.write(blob)

    return meta_dict


# =============================================================================
# 2. 纯 Python 标准 SMPTE ST 268 DPX 2.0 (SDPX) 写入器
# =============================================================================
def write_dpx2(
    path: str | Path,
    rgb_norm: np.ndarray,
    *,
    bit_depth: int = 10,
    transfer_code: int = 3,
    colorimetric_code: int = 2,
    fps: float = 24.0,
    gamma: float = 2.4,
    timecode_hmsf: Tuple[int, int, int, int] = (1, 0, 0, 0),
    creator: str = "JIORU AI-to-DI",
) -> None:
    """
    写入严格符合 SMPTE ST 268 (DPX 2.0 Big-Endian `SDPX`) 的 10-bit Method A 或 16-bit RGB 文件。
    输入 rgb_norm 应在 [0, 1] 归一化范围内。
    """
    arr = np.clip(np.asarray(rgb_norm, dtype=np.float64), 0.0, 1.0)
    H, W, C = arr.shape
    if C != 3:
        raise ValueError(f"DPX 写入需要 3 通道 RGB，收到 {arr.shape}")

    hdr = fin.build_dpx2_header_bytes(
        width=W,
        height=H,
        bit_depth=bit_depth,
        transfer_code=transfer_code,
        colorimetric_code=colorimetric_code,
        fps=fps,
        gamma=gamma,
        timecode_hmsf=timecode_hmsf,
        creator=creator,
    )

    if bit_depth == 10:
        q = np.rint(arr * 1023.0).astype(np.uint32)
        packed = (q[..., 0] << 22) | (q[..., 1] << 12) | (q[..., 2] << 2)
        pixel_bytes = packed.astype(">u4").tobytes()
    elif bit_depth == 16:
        q = np.rint(arr * 65535.0).astype(">u2")
        pixel_bytes = q.tobytes()
    else:
        raise ValueError(f"不支持的 DPX 位深: {bit_depth}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(hdr)
        f.write(pixel_bytes)


# =============================================================================
# 2B. 16-bit 无损 TIFF / PNG 序列写入器 (Adobe RGB / ProPhoto RGB / Display P3)
# =============================================================================
def write_rgb16_image(
    path: str | Path,
    rgb_norm: np.ndarray,
    *,
    fmt: str = "tiff",
) -> None:
    """
    通过 FFmpeg 写入真 16-bit RGB (rgb48le) 无损 TIFF 或 PNG（绕开 Pillow RGB 仅支持 8-bit 的限制）。
    """
    arr = np.clip(np.asarray(rgb_norm, dtype=np.float64), 0.0, 1.0)
    H, W, C = arr.shape
    if C != 3:
        raise ValueError(f"16-bit 图像写入需要 3 通道 RGB，收到 {arr.shape}")
    q16 = np.rint(arr * 65535.0).astype("<u2")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    codec = "tiff" if fmt.lower() in ("tif", "tiff") else "png"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        f"{W}x{H}",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-c:v",
        codec,
        "-pix_fmt",
        "rgb48le" if codec == "tiff" else "rgb48be",
        str(p),
    ]
    res = subprocess.run(cmd, input=q16.tobytes(), capture_output=True)
    if res.returncode != 0:
        raise RuntimeError(
            f"写入 16-bit {codec.upper()} 失败: {res.stderr.decode('utf-8', errors='replace').strip()}"
        )


# =============================================================================
# 3. FFmpeg 16-bit 管道专业视频编码器 (ProRes / DNxHR / HEVC Main10 HDR10 / FFV1)
# =============================================================================
_CICP_TO_FFMPEG_PRIM = {
    1: "bt709",
    2: "unknown",
    9: "bt2020",
    11: "smpte431",
    12: "smpte432",
}
_CICP_TO_FFMPEG_TRC = {
    1: "bt709",
    2: "unknown",
    13: "iec61966-2-1",
    14: "bt2020-10",
    16: "smpte2084",
    18: "arib-std-b67",
}
_CICP_TO_FFMPEG_MAT = {1: "bt709", 2: "unknown", 9: "bt2020nc"}


class FFmpegMasterWriter:
    """将 16-bit RGB (rgb48le) 帧无损管道喂入 FFmpeg，编码为高色深 DI/HDR10 中间母版。"""

    def __init__(
        self,
        output_path: str | Path,
        width: int,
        height: int,
        fps: float,
        codec: str = "prores4444",
        nclc: Tuple[int, int, int] = (2, 2, 1),
        timecode: str = "01:00:00:00",
        audio_source: str | Path | None = None,
        hdr_master_display_x265: str | None = None,
        hdr_max_cll_x265: str | None = None,
        hw_encode: bool = False,
    ) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.codec = codec
        self.hw_encode = bool(hw_encode)
        self.encoder_used = codec
        self._proc: subprocess.Popen | None = None

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{fps:.6f}",
            "-i",
            "pipe:0",
        ]
        if audio_source is not None:
            audio_codec = "aac" if codec == "hevc10" else "pcm_s24le"
            cmd += ["-i", str(audio_source), "-map", "0:v:0", "-map", "1:a?", "-c:a", audio_codec]
        else:
            cmd += ["-map", "0:v:0", "-an"]

        prim, trc, mat = nclc
        ff_prim = _CICP_TO_FFMPEG_PRIM.get(prim, "unknown")
        ff_trc = _CICP_TO_FFMPEG_TRC.get(trc, "unknown")
        ff_mat = _CICP_TO_FFMPEG_MAT.get(mat, "bt709")
        scale_mat = "bt2020" if ff_mat == "bt2020nc" else "bt709"

        # 精确指定 RGB->YUV 转换矩阵与 AVFrame 色彩属性，确保 ProRes/DNxHR/HEVC 比特流头与容器 colr 双重对齐
        vf_parts = [f"scale=in_range=full:out_color_matrix={scale_mat}:out_range=tv"]
        setparams_args = [f"colorspace={ff_mat}", "range=tv"]
        if ff_prim != "unknown":
            setparams_args.append(f"color_primaries={ff_prim}")
        if ff_trc != "unknown":
            setparams_args.append(f"color_trc={ff_trc}")
        vf_parts.append("setparams=" + ":".join(setparams_args))
        cmd += ["-vf", ",".join(vf_parts)]

        if codec == "prores4444":
            if self.hw_encode:
                self.encoder_used = "prores_videotoolbox"
                cmd += ["-c:v", "prores_videotoolbox", "-profile:v", "4", "-pix_fmt", "p416le"]
            else:
                self.encoder_used = "prores_ks"
                cmd += ["-c:v", "prores_ks", "-profile:v", "4", "-bits_per_mb", "1000", "-pix_fmt", "yuv444p12le"]
        elif codec == "prores4444xq":
            if self.hw_encode:
                self.encoder_used = "prores_videotoolbox"
                cmd += ["-c:v", "prores_videotoolbox", "-profile:v", "5", "-pix_fmt", "p416le"]
            else:
                self.encoder_used = "prores_ks"
                cmd += ["-c:v", "prores_ks", "-profile:v", "5", "-bits_per_mb", "1200", "-pix_fmt", "yuv444p12le"]
        elif codec == "prores422hq":
            if self.hw_encode:
                self.encoder_used = "prores_videotoolbox"
                cmd += ["-c:v", "prores_videotoolbox", "-profile:v", "3", "-pix_fmt", "p216le"]
            else:
                self.encoder_used = "prores_ks"
                cmd += ["-c:v", "prores_ks", "-profile:v", "3", "-pix_fmt", "yuv422p10le"]
        elif codec == "dnxhr-444":
            self.encoder_used = "dnxhd"
            cmd += ["-c:v", "dnxhd", "-profile:v", "dnxhr_444", "-pix_fmt", "yuv444p10le"]
        elif codec == "dnxhr-hqx":
            self.encoder_used = "dnxhd"
            cmd += ["-c:v", "dnxhd", "-profile:v", "dnxhr_hqx", "-pix_fmt", "yuv422p10le"]
        elif codec == "hevc10":
            self.encoder_used = "libx265"
            x265_opts = [
                f"colorprim={ff_prim}",
                f"transfer={ff_trc}",
                f"colormatrix={ff_mat}",
                "repeat-headers=1",
            ]
            if hdr_master_display_x265:
                x265_opts.append("hdr10=1")
                x265_opts.append("hdr10-opt=1")
                x265_opts.append(f"master-display={hdr_master_display_x265}")
            if hdr_max_cll_x265:
                x265_opts.append(f"max-cll={hdr_max_cll_x265}")
            cmd += [
                "-c:v",
                "libx265",
                "-profile:v",
                "main10",
                "-crf",
                "16",
                "-preset",
                "medium",
                "-pix_fmt",
                "yuv420p10le",
                "-tag:v",
                "hvc1",
                "-x265-params",
                ":".join(x265_opts),
            ]
        elif codec == "ffv1-12bit":
            self.encoder_used = "ffv1"
            cmd += ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-pix_fmt", "yuv444p12le"]
        else:
            raise ValueError(f"不支持的视频编码器: {codec}")

        cmd += [
            "-color_primaries",
            ff_prim,
            "-color_trc",
            ff_trc,
            "-colorspace",
            ff_mat,
            "-color_range",
            "tv",
        ]
        if codec != "hevc10":
            cmd += ["-timecode", timecode]
        if self.output_path.suffix.lower() in (".mov", ".mp4"):
            cmd += ["-movflags", "+write_colr+faststart"]

        cmd.append(str(self.output_path))
        self.command = cmd
        self._proc = subprocess.Popen(
            cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE
        )

    def write_frame(self, rgb_norm: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegMasterWriter 未打开")
        q16 = np.rint(np.clip(rgb_norm, 0.0, 1.0) * 65535.0).astype("<u2")
        self._proc.stdin.write(q16.tobytes())

    def write_frame_u16(self, rgb16: np.ndarray) -> None:
        """零浮点转换高速写入已由 GPU 量化的 <u2 (rgb48le) 帧缓冲。"""
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegMasterWriter 未打开")
        arr = np.ascontiguousarray(rgb16, dtype="<u2")
        self._proc.stdin.write(memoryview(arr))

    def close(self) -> None:
        if self._proc is None:
            return
        if self._proc.stdin:
            self._proc.stdin.close()
        stderr = ""
        if self._proc.stderr:
            stderr = self._proc.stderr.read().decode("utf-8", errors="replace")
            self._proc.stderr.close()
        ret = self._proc.wait()
        self._proc = None
        if ret != 0:
            raise RuntimeError(f"FFmpeg 编码失败 (exit {ret}): {stderr.strip()}")

    def __enter__(self) -> "FFmpegMasterWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# =============================================================================
# 4. 3D .cube LUT 生成/解析 与 ASC CDL XML 写入
# =============================================================================
def write_cube_lut(
    path: str | Path,
    transform_fn: Callable[[np.ndarray], np.ndarray],
    *,
    title: str = "JIORU AI-to-DI Viewing Restore LUT",
    size: int = 33,
    domain_min: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    domain_max: Tuple[float, float, float] = (1.0, 1.0, 1.0),
) -> np.ndarray:
    """
    生成标准 `.cube` 3D LUT（R 变化最快，其次 G，最后 B）。
    返回 shape=(size, size, size, 3) 轴序为 [R, G, B, ch] 的 LUT 数组以便验证。
    """
    rs = np.linspace(domain_min[0], domain_max[0], size, dtype=np.float64)
    gs = np.linspace(domain_min[1], domain_max[1], size, dtype=np.float64)
    bs = np.linspace(domain_min[2], domain_max[2], size, dtype=np.float64)
    # .cube 规范: 外层循环 B, 中层 G, 内层 R
    bb, gg, rr = np.meshgrid(bs, gs, rs, indexing="ij")
    grid_bgr_order = np.stack([rr, gg, bb], axis=-1)  # (B, G, R, 3)
    mapped = np.clip(transform_fn(grid_bgr_order), 0.0, 1.0)

    lines = [
        f'TITLE "{title}"',
        "# Generated by JIORU AI-to-DI (Deterministic Color Science)",
        f"LUT_3D_SIZE {size}",
        f"DOMAIN_MIN {domain_min[0]:.6f} {domain_min[1]:.6f} {domain_min[2]:.6f}",
        f"DOMAIN_MAX {domain_max[0]:.6f} {domain_max[1]:.6f} {domain_max[2]:.6f}",
        "",
    ]
    flat = mapped.reshape(-1, 3)
    for r_v, g_v, b_v in flat:
        lines.append(f"{r_v:.6f} {g_v:.6f} {b_v:.6f}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

    # 转为 [R, G, B, 3] 轴序供 apply_tetrahedral_lut3d 使用
    return np.transpose(mapped, (2, 1, 0, 3)).copy()


def load_cube_lut(path: str | Path) -> Tuple[np.ndarray, dict]:
    """解析标准 `.cube` 3D LUT，返回 (lut[R,G,B,3], metadata)。"""
    p = Path(path)
    title = p.stem
    size = 0
    domain_min = [0.0, 0.0, 0.0]
    domain_max = [1.0, 1.0, 1.0]
    values = []

    for raw in p.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("TITLE"):
            title = line.split(None, 1)[1].strip().strip('"')
        elif line.startswith("LUT_3D_SIZE"):
            size = int(line.split()[1])
        elif line.startswith("DOMAIN_MIN"):
            domain_min = [float(x) for x in line.split()[1:4]]
        elif line.startswith("DOMAIN_MAX"):
            domain_max = [float(x) for x in line.split()[1:4]]
        else:
            parts = line.split()
            if len(parts) == 3:
                values.append([float(parts[0]), float(parts[1]), float(parts[2])])

    if size <= 1 or len(values) != size**3:
        raise ValueError(f"无效的 3D LUT 文件: size={size}, entries={len(values)}")

    arr_bgr = np.asarray(values, dtype=np.float64).reshape((size, size, size, 3))
    lut_rgb = np.transpose(arr_bgr, (2, 1, 0, 3)).copy()
    return lut_rgb, {
        "title": title,
        "size": size,
        "domain_min": domain_min,
        "domain_max": domain_max,
    }


def write_asc_cdl_xml(
    path: str | Path,
    *,
    shot_id: str,
    slope: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    offset: Tuple[float, float, float] = (0.0, 0.0, 0.0),
    power: Tuple[float, float, float] = (1.0, 1.0, 1.0),
    saturation: float = 1.0,
    description: str = "JIORU AI-to-DI Neutral Base CDL",
) -> None:
    """写入标准 ASC CDL v1.2 XML 文件。"""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<ColorDecisionList xmlns="urn:ASC:CDL:v1.01">
  <Description>{description}</Description>
  <ColorDecision>
    <ColorCorrection id="{shot_id}">
      <SOPNode>
        <Slope>{slope[0]:.6f} {slope[1]:.6f} {slope[2]:.6f}</Slope>
        <Offset>{offset[0]:.6f} {offset[1]:.6f} {offset[2]:.6f}</Offset>
        <Power>{power[0]:.6f} {power[1]:.6f} {power[2]:.6f}</Power>
      </SOPNode>
      <SatNode>
        <Saturation>{saturation:.6f}</Saturation>
      </SatNode>
    </ColorCorrection>
  </ColorDecision>
</ColorDecisionList>
"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(xml, encoding="utf-8")


def write_aces_amf_xml(
    path: str | Path,
    *,
    shot_id: str,
    input_transform_id: str,
    gamut_compress_id: str,
    output_transform_id: str,
    aces_version: str = "2.1.0",
    description: str = "JIORU AI-to-DI ACES 2.1 Metadata File",
) -> None:
    """写入符合 ACES 2.1 AMF v2.0 规范的 XML 元数据 Sidecar。"""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<aces:acesMetadataFile xmlns:aces="urn:ampas:aces:amf:v2.0" version="2.0">
  <aces:amfInfo>
    <aces:description>{description}</aces:description>
    <aces:author>
      <aces:name>JIORU AI-to-DI</aces:name>
    </aces:author>
    <aces:uuid>urn:uuid:00000000-0000-4000-8000-000000000000</aces:uuid>
  </aces:amfInfo>
  <aces:clipId>
    <aces:clipName>{shot_id}</aces:clipName>
  </aces:clipId>
  <aces:pipeline>
    <aces:pipelineInfo>
      <aces:description>ACES {aces_version} Deterministic DI Pipeline</aces:description>
      <aces:systemVersion>
        <aces:majorVersion>2</aces:majorVersion>
        <aces:minorVersion>1</aces:minorVersion>
        <aces:patchVersion>0</aces:patchVersion>
      </aces:systemVersion>
    </aces:pipelineInfo>
    <aces:inputTransform applied="true">
      <aces:transformId>{input_transform_id}</aces:transformId>
    </aces:inputTransform>
    <aces:lookTransform applied="true">
      <aces:transformId>{gamut_compress_id}</aces:transformId>
    </aces:lookTransform>
    <aces:outputTransform>
      <aces:transformId>{output_transform_id}</aces:transformId>
    </aces:outputTransform>
  </aces:pipeline>
</aces:acesMetadataFile>
"""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(xml, encoding="utf-8")


def write_json_passport(path: str | Path, data: dict) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
