"""
专业电影媒体与 Sidecar 写入器:
1. 纯 Python 标准 OpenEXR 2.0 16-bit Half-Float 扫描线写入器 (ThreadPoolExecutor 并行 ZIP 块压缩 + ACES/Drop-Frame 时间码)
2. 纯 Python 标准 SMPTE ST 268 DPX 2.0 & 原生零子进程 16-bit 无损 TIFF (rgb48le) / PNG (rgb48be) 序列写入器
3. FFmpeg 管道专业视频编码器 (支持 TV Range YCbCr 原生平面直通消除二次量化 + 异步 stderr 防死锁守护线程 + Top-Left HDR10 色度定位)
4. ISOBMFF / QuickTime (.mov / .mp4) 尾部二进制 `gama` / `mdcv` / 实测动态 `clli` 样本表原子无损注入器 (自动同步父级 Box 与 stco/co64)
5. 3D .cube LUT 生成器/解析器 & XML 实体安全转义的 ASC CDL v1.2 / ACES 2.1 AMF Sidecar 写入器
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import json
import os
import platform
import shutil
import struct
import subprocess
import threading
from xml.sax.saxutils import escape as _xml_escape
import zlib
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple
import numpy as np

from . import finishing as fin


# =============================================================================
# 1. 纯 Python 标准 OpenEXR 2.0 (16-bit Half-Float, 并行 ZIP 块压缩) 写入器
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
    pred = np.empty(n, dtype=np.uint8)
    if n > 0:
        pred[0] = reordered[0]
        if n > 1:
            diff = (
                reordered[1:].astype(np.int16) - reordered[:-1].astype(np.int16) + 128
            ) & 0xFF
            pred[1:] = diff.astype(np.uint8)
    return zlib.compress(pred.tobytes(), level=6)


def _encode_exr_chunk(args: Tuple[int, np.ndarray, int]) -> Tuple[int, bytes]:
    y0, block, comp_code = args
    bgr_planar = np.stack([block[..., 2], block[..., 1], block[..., 0]], axis=1)
    raw = bgr_planar.tobytes()
    if comp_code == 3:
        comp = _exr_zip_compress(raw)
        payload = comp if len(comp) < len(raw) else raw
    else:
        payload = raw
    return y0, payload


def write_exr_half(
    path: str | Path,
    rgb: np.ndarray,
    *,
    primaries_8: Sequence[float],
    fps_num: int = 24,
    fps_den: int = 1,
    timecode_hmsf: Tuple[int, int, int, int] = (1, 0, 0, 0),
    drop_frame: bool = False,
    is_aces_ap0: bool = False,
    compression: str = "ZIP",
    creator: str = "JIORU AI-to-DI",
) -> dict:
    """
    写入严格符合 OpenEXR 2.0 规范的单部扫描线 16-bit Half-Float EXR 文件 (P-5 并行 ZIP 块压缩):
    - 通道严格按字母序 B, G, R 存储 (pixelType=1 HALF)
    - 写入 chromaticities、adoptedNeutral、acesImageContainerFlag、framesPerSecond、timeCode (含 Drop-Frame)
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

    half_rgb = np.clip(arr, -65504.0, 65504.0).astype("<f2")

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
        drop_frame=drop_frame,
        is_aces_ap0=is_aces_ap0,
        compression=comp_upper,
    )

    header = bytearray()
    header += b"\x76\x2f\x31\x01"
    header += struct.pack("<I", 2)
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
    header += b"\x00"

    tasks = [
        (y0, half_rgb[y0 : min(y0 + lines_per_chunk, H)], comp_code)
        for y0 in range(0, H, lines_per_chunk)
    ]
    if comp_code == 3 and len(tasks) >= 8:
        with ThreadPoolExecutor(max_workers=4) as pool:
            chunks = list(pool.map(_encode_exr_chunk, tasks))
    else:
        chunks = [_encode_exr_chunk(t) for t in tasks]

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
    drop_frame: bool = False,
    creator: str = "JIORU AI-to-DI",
) -> None:
    """写入严格符合 SMPTE ST 268 (DPX 2.0 Big-Endian `SDPX`) 的 10-bit Method A 或 16-bit RGB 文件。"""
    arr = np.clip(np.asarray(rgb_norm, dtype=np.float32), 0.0, 1.0)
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
        drop_frame=drop_frame,
        creator=creator,
    )

    if bit_depth == 10:
        q = np.rint(arr * np.float32(1023.0)).astype(np.uint32)
        packed = (q[..., 0] << 22) | (q[..., 1] << 12) | (q[..., 2] << 2)
        pixel_bytes = packed.astype(">u4").tobytes()
    elif bit_depth == 16:
        q = np.rint(arr * np.float32(65535.0)).astype(">u2")
        pixel_bytes = q.tobytes()
    else:
        raise ValueError(f"不支持的 DPX 位深: {bit_depth}")

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "wb") as f:
        f.write(hdr)
        f.write(pixel_bytes)


# =============================================================================
# 2B. P-5: 原生零子进程真 16-bit 无损 TIFF (rgb48le) / PNG (rgb48be) 序列写入器
# =============================================================================
def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def _write_png16_native(p: Path, arr_f32: np.ndarray) -> None:
    """写入符合 ISO/IEC 15948 标准的真 16-bit RGB (rgb48be) PNG，彻底消灭逐帧拉起 ffmpeg 子进程开销。"""
    H, W, _ = arr_f32.shape
    q16_be = np.rint(arr_f32 * np.float32(65535.0)).astype(">u2")
    raw_rows = q16_be.view(np.uint8).reshape(H, W * 6)
    # 使用 PNG Sub(1) 行内字节差分滤波提升无损 zlib 压缩率与速度
    filtered = np.empty((H, 1 + W * 6), dtype=np.uint8)
    filtered[:, 0] = 1  # Filter Type 1: Sub (bpp = 6 bytes)
    filtered[:, 1:7] = raw_rows[:, :6]
    if W > 1:
        filtered[:, 7:] = (raw_rows[:, 6:] - raw_rows[:, :-6]).astype(np.uint8)
    compressed = zlib.compress(filtered.tobytes(), level=4)

    ihdr = struct.pack(">IIBBBBB", W, H, 16, 2, 0, 0, 0)
    with open(p, "wb") as f:
        f.write(b"\x89PNG\r\n\x1a\n")
        f.write(_png_chunk(b"IHDR", ihdr))
        f.write(_png_chunk(b"IDAT", compressed))
        f.write(_png_chunk(b"IEND", b""))


def _write_tiff16_native(p: Path, arr_f32: np.ndarray) -> None:
    """写入符合 Baseline TIFF 6.0 规范的真 16-bit RGB (rgb48le, Deflate 无损压缩) 文件。"""
    H, W, _ = arr_f32.shape
    q16_le = np.rint(arr_f32 * np.float32(65535.0)).astype("<u2")
    compressed_strip = zlib.compress(q16_le.tobytes(), level=4)

    # IFD 共 11 个标准 Tag (按 Tag ID 严格升序):
    # Header(8B) + NumEntries(2B) + 11*12B(132B) + NextIFD(4B) = 146B
    # 随后存放 BitsPerSample(6B @ 146) + XRes(8B @ 152) + YRes(8B @ 160) -> Strip 起始于 168
    num_tags = 11
    bps_offset = 8 + 2 + num_tags * 12 + 4  # 146
    xres_offset = bps_offset + 6            # 152
    yres_offset = xres_offset + 8           # 160
    strip_offset = yres_offset + 8          # 168
    strip_byte_count = len(compressed_strip)

    def _tag(tag_id: int, typ: int, count: int, val_or_off: int) -> bytes:
        return struct.pack("<HHII", tag_id, typ, count, val_or_off)

    ifd = bytearray()
    ifd += struct.pack("<H", num_tags)
    ifd += _tag(256, 4, 1, W)                   # ImageWidth (LONG)
    ifd += _tag(257, 4, 1, H)                   # ImageLength (LONG)
    ifd += _tag(258, 3, 3, bps_offset)          # BitsPerSample = (16, 16, 16)
    ifd += _tag(259, 3, 1, 8)                   # Compression = 8 (Adobe Deflate Lossless)
    ifd += _tag(262, 3, 1, 2)                   # PhotometricInterpretation = 2 (RGB)
    ifd += _tag(273, 4, 1, strip_offset)        # StripOffsets
    ifd += _tag(277, 3, 1, 3)                   # SamplesPerPixel = 3
    ifd += _tag(278, 4, 1, H)                   # RowsPerStrip = H
    ifd += _tag(279, 4, 1, strip_byte_count)    # StripByteCounts
    ifd += _tag(282, 5, 1, xres_offset)         # XResolution (72/1)
    ifd += _tag(283, 5, 1, yres_offset)         # YResolution (72/1)
    ifd += struct.pack("<I", 0)                 # Next IFD = 0

    extra = bytearray()
    extra += struct.pack("<HHH", 16, 16, 16)
    extra += struct.pack("<II", 72, 1)
    extra += struct.pack("<II", 72, 1)

    with open(p, "wb") as f:
        f.write(b"II" + struct.pack("<HI", 42, 8))
        f.write(ifd)
        f.write(extra)
        f.write(compressed_strip)


def write_rgb16_image(
    path: str | Path,
    rgb_norm: np.ndarray,
    *,
    fmt: Optional[str] = None,
) -> None:
    """原生高速写入真 16-bit RGB 无损 TIFF (`rgb48le`) 或 PNG (`rgb48be`)，兼容 [0,1] 浮点与 uint16 输入。"""
    raw = np.asarray(rgb_norm)
    if np.issubdtype(raw.dtype, np.integer):
        arr = np.clip(raw.astype(np.float32) * np.float32(1.0 / 65535.0), 0.0, 1.0)
    else:
        arr = np.clip(raw.astype(np.float32, copy=False), 0.0, 1.0)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"16-bit 图像写入需要 3 通道 RGB，收到 {arr.shape}")
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    eff_fmt = (fmt or p.suffix.lstrip(".") or "tiff").lower()
    if eff_fmt in ("tif", "tiff"):
        _write_tiff16_native(p, arr)
    else:
        _write_png16_native(p, arr)


# =============================================================================
# 3. M-2: ISOBMFF / QuickTime (.mov / .mp4) 尾部二进制 Box 无损注入器
# =============================================================================
_CONTAINER_4CC = {b"moov", b"trak", b"mdia", b"minf", b"stbl"}


def _iter_iso_boxes(buf: bytes | bytearray, start: int, end: int) -> List[Tuple[int, int, int, bytes]]:
    """遍历 [start, end) 内的顶层或子级 ISO/QT Box，返回 (box_start, hdr_len, box_end, fourcc)。"""
    out: List[Tuple[int, int, int, bytes]] = []
    pos = start
    while pos + 8 <= end:
        size32 = struct.unpack_from(">I", buf, pos)[0]
        fourcc = bytes(buf[pos + 4 : pos + 8])
        if size32 == 0:
            # QuickTime 末尾 4B 零终止符或直到容器尾部
            if fourcc == b"\x00\x00\x00\x00":
                break
            box_end = end
            hdr_len = 8
        elif size32 == 1:
            if pos + 16 > end:
                break
            size64 = struct.unpack_from(">Q", buf, pos + 8)[0]
            if size64 < 16 or pos + size64 > end:
                break
            box_end = pos + int(size64)
            hdr_len = 16
        else:
            if size32 < 8 or pos + size32 > end:
                break
            box_end = pos + int(size32)
            hdr_len = 8
        out.append((pos, hdr_len, box_end, fourcc))
        pos = box_end
    return out


def inject_qt_video_sample_atoms(
    media_path: str | Path,
    atoms: Sequence[bytes],
) -> bool:
    """
    M-2: 在编码完成后向 .mov / .mp4 的视频轨 `moov/trak/mdia/minf/stbl/stsd/[VisualSampleEntry]`
    精确注入二进制扩展原子（如 `gama`、`mdcv`、实测动态 `clli`），并自动同步:
    1) 剔除已有同名 4CC 原子避免重复；
    2) 逐层更新 VisualSampleEntry -> stsd -> stbl -> minf -> mdia -> trak -> moov 的 Box 长度；
    3) 遍历全片所有轨道的 `stco` (32-bit) 与 `co64` (64-bit) 块偏移表，对所有位于插入点之后的媒体数据偏移精确加上字节增量。
    """
    valid_atoms = [a for a in atoms if a and len(a) >= 8]
    if not valid_atoms:
        return False
    p = Path(media_path)
    if not p.exists() or p.suffix.lower() not in (".mov", ".mp4", ".m4v"):
        return False

    data = bytearray(p.read_bytes())
    file_len = len(data)
    top_boxes = _iter_iso_boxes(data, 0, file_len)
    moov_box = next((b for b in top_boxes if b[3] == b"moov"), None)
    if moov_box is None:
        return False

    moov_s, moov_hl, moov_e, _ = moov_box
    if moov_hl != 8:
        return False

    # 定位视频轨 (vmhd 所在的 trak) 的 stsd VisualSampleEntry
    target_chain: List[Tuple[int, int]] | None = None
    entry_box: Tuple[int, int] | None = None

    for trak_s, trak_hl, trak_e, t_cc in _iter_iso_boxes(data, moov_s + moov_hl, moov_e):
        if t_cc != b"trak" or trak_hl != 8:
            continue
        for mdia_s, mdia_hl, mdia_e, m_cc in _iter_iso_boxes(data, trak_s + 8, trak_e):
            if m_cc != b"mdia" or mdia_hl != 8:
                continue
            is_video = False
            minf_tuple = None
            for sub_s, sub_hl, sub_e, sub_cc in _iter_iso_boxes(data, mdia_s + 8, mdia_e):
                if sub_cc == b"hdlr" and sub_e - sub_s >= 20:
                    # ISO/QT hdlr component subtype at offset +16
                    if bytes(data[sub_s + 16 : sub_s + 20]) == b"vide":
                        is_video = True
                elif sub_cc == b"minf" and sub_hl == 8:
                    minf_tuple = (sub_s, sub_e)
            if not is_video or minf_tuple is None:
                continue
            minf_s, minf_e = minf_tuple
            for stbl_s, stbl_hl, stbl_e, s_cc in _iter_iso_boxes(data, minf_s + 8, minf_e):
                if s_cc != b"stbl" or stbl_hl != 8:
                    continue
                for stsd_s, stsd_hl, stsd_e, sd_cc in _iter_iso_boxes(data, stbl_s + 8, stbl_e):
                    if sd_cc != b"stsd" or stsd_hl != 8 or stsd_e - stsd_s < 16 + 86:
                        continue
                    ent_s = stsd_s + 16
                    ent_size = struct.unpack_from(">I", data, ent_s)[0]
                    ent_e = ent_s + ent_size
                    if ent_size >= 86 and ent_e <= stsd_e:
                        target_chain = [
                            (moov_s, moov_e),
                            (trak_s, trak_e),
                            (mdia_s, mdia_e),
                            (minf_s, minf_e),
                            (stbl_s, stbl_e),
                            (stsd_s, stsd_e),
                        ]
                        entry_box = (ent_s, ent_e)
                        break
                if entry_box is not None:
                    break
            if entry_box is not None:
                break
        if entry_box is not None:
            break

    if target_chain is None or entry_box is None:
        return False

    ent_s, ent_e = entry_box
    ext_start = ent_s + 86  # VisualSampleEntry 86B 固定头之后即为扩展子原子区
    replace_4ccs = {bytes(a[4:8]) for a in valid_atoms}

    kept_children = bytearray()
    has_qt_zero_term = False
    pos = ext_start
    while pos + 4 <= ent_e:
        if pos + 4 == ent_e and bytes(data[pos : pos + 4]) == b"\x00\x00\x00\x00":
            has_qt_zero_term = True
            pos += 4
            break
        if pos + 8 > ent_e:
            kept_children += data[pos:ent_e]
            break
        c_size = struct.unpack_from(">I", data, pos)[0]
        c_4cc = bytes(data[pos + 4 : pos + 8])
        if c_size == 0 and c_4cc == b"\x00\x00\x00\x00":
            has_qt_zero_term = True
            kept_children += data[pos + 4 : ent_e]
            break
        if c_size < 8 or pos + c_size > ent_e:
            kept_children += data[pos:ent_e]
            break
        if c_4cc not in replace_4ccs:
            kept_children += data[pos : pos + c_size]
        pos += c_size

    new_ext = bytearray(kept_children)
    for atom in valid_atoms:
        new_ext += atom
    if has_qt_zero_term:
        new_ext += b"\x00\x00\x00\x00"

    old_ext_len = ent_e - ext_start
    delta = len(new_ext) - old_ext_len

    # 1. 先在原地更新所有祖先容器的 32-bit 长度字段（这些长度头均位于 ext_start 之前）
    for box_s, box_e in target_chain:
        old_sz = struct.unpack_from(">I", data, box_s)[0]
        struct.pack_into(">I", data, box_s, old_sz + delta)
    old_ent_sz = struct.unpack_from(">I", data, ent_s)[0]
    struct.pack_into(">I", data, ent_s, old_ent_sz + delta)

    # 2. 替换扩展子原子区字节
    data[ext_start:ent_e] = new_ext
    new_moov_e = moov_e + delta

    # 3. 递归修补新 moov 内所有轨道的 stco (32-bit) 与 co64 (64-bit) 媒体块偏移表
    def _patch_chunk_offsets(start: int, end: int) -> None:
        for bs, bhl, be, bcc in _iter_iso_boxes(data, start, end):
            if bcc in _CONTAINER_4CC:
                _patch_chunk_offsets(bs + bhl, be)
            elif bcc == b"stco" and be - bs >= 16:
                cnt = struct.unpack_from(">I", data, bs + 12)[0]
                off_pos = bs + 16
                for i in range(cnt):
                    p_i = off_pos + i * 4
                    if p_i + 4 <= be:
                        v = struct.unpack_from(">I", data, p_i)[0]
                        if v >= ext_start:
                            struct.pack_into(">I", data, p_i, v + delta)
            elif bcc == b"co64" and be - bs >= 16:
                cnt = struct.unpack_from(">I", data, bs + 12)[0]
                off_pos = bs + 16
                for i in range(cnt):
                    p_i = off_pos + i * 8
                    if p_i + 8 <= be:
                        v = struct.unpack_from(">Q", data, p_i)[0]
                        if v >= ext_start:
                            struct.pack_into(">Q", data, p_i, v + delta)

    if delta != 0:
        _patch_chunk_offsets(moov_s + moov_hl, new_moov_e)

    tmp_p = p.with_name(f".{p.name}.{os.getpid()}.tmp")
    tmp_p.write_bytes(data)
    os.replace(tmp_p, p)
    return True


# =============================================================================
# 4. FFmpeg 专业视频编码器 (M-1 TV Range YCbCr 单次量化直通 + M-5 异步 stderr 守护线程)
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

_CODEC_PLANAR_YUV_FMT = {
    "prores4444": ("yuv444p12le", 12, "444"),
    "prores4444xq": ("yuv444p12le", 12, "444"),
    "dnxhr-444": ("yuv444p10le", 10, "444"),
    "ffv1-12bit": ("yuv444p12le", 12, "444"),
    "prores422hq": ("yuv422p10le", 10, "422"),
    "dnxhr-hqx": ("yuv422p10le", 10, "422"),
    "hevc10": ("yuv420p10le", 10, "420"),
}


@lru_cache(maxsize=1)
def is_prores_videotoolbox_available() -> bool:
    """
    真实探测当前 macOS 宿主机的 Apple VideoToolbox ProRes 硬件编码会话是否可用。
    在无物理 Apple Media Engine 的 macOS 虚拟机（如 GitHub Actions Apple Paravirtual device）
    或不支持硬件 ProRes 的机器上会返回 False，避免运行期出现 -12908 编码会话创建失败。
    """
    if platform.system() != "Darwin" or not shutil.which("ffmpeg"):
        return False
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "-s",
        "64x64",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-frames:v",
        "1",
        "-c:v",
        "prores_videotoolbox",
        "-profile:v",
        "4",
        "-pix_fmt",
        "p416le",
        "-f",
        "null",
        "-",
    ]
    try:
        res = subprocess.run(
            cmd,
            input=bytes(64 * 64 * 6),
            capture_output=True,
            timeout=5,
        )
        return res.returncode == 0
    except Exception:
        return False


class FFmpegMasterWriter:
    """
    专业 DI / HDR10 视频母版写入器:
    - direct_yuv=True (M-1): 接收已做抗混叠共址滤波与单次蓝噪声 TPDF 抖动的 TV Range YCbCr 平面，
      完全绕开 FFmpeg swscale RGB->YUV 二次截断量化；
    - direct_yuv=False: 向后兼容接收 rgb48le 帧；
    - M-5: 内置后台守护线程实时排空 stderr 管道，彻底消除 64 KB OS 缓冲写满死锁。
    """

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
        direct_yuv: bool = False,
        chroma_siting: str = "mpeg2",
    ) -> None:
        if codec not in _CODEC_PLANAR_YUV_FMT:
            raise ValueError(f"不支持的视频编码器: {codec}")
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.codec = codec
        self.hw_encode = bool(
            hw_encode
            and codec in ("prores4444", "prores4444xq", "prores422hq")
            and is_prores_videotoolbox_available()
        )
        self.direct_yuv = bool(direct_yuv)
        self.chroma_siting = chroma_siting
        self.encoder_used = codec
        self._proc: subprocess.Popen | None = None
        self._stderr_chunks: List[bytes] = []
        self._stderr_thread: threading.Thread | None = None

        in_yuv_fmt, self.yuv_bit_depth, self.yuv_subsampling = _CODEC_PLANAR_YUV_FMT[codec]
        in_pix_fmt = in_yuv_fmt if self.direct_yuv else "rgb48le"

        prim, trc, mat = nclc
        ff_prim = _CICP_TO_FFMPEG_PRIM.get(prim, "unknown")
        ff_trc = _CICP_TO_FFMPEG_TRC.get(trc, "unknown")
        ff_mat = _CICP_TO_FFMPEG_MAT.get(mat, "bt709")
        scale_mat = "bt2020" if ff_mat == "bt2020nc" else "bt709"
        self.ycbcr_matrix_name = "BT2020" if ff_mat == "bt2020nc" else "BT709"

        cmd = [
            "ffmpeg",
            "-y",
            "-hide_banner",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            in_pix_fmt,
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            f"{fps:.6f}",
        ]
        if self.direct_yuv:
            cmd += ["-color_range", "tv", "-colorspace", ff_mat]
            if ff_prim != "unknown":
                cmd += ["-color_primaries", ff_prim]
            if ff_trc != "unknown":
                cmd += ["-color_trc", ff_trc]
        cmd += ["-i", "pipe:0"]

        if audio_source is not None:
            audio_codec = "aac" if codec == "hevc10" else "pcm_s24le"
            cmd += [
                "-i",
                str(audio_source),
                "-map",
                "0:v:0",
                "-map",
                "1:a?",
                "-c:a",
                audio_codec,
            ]
        else:
            cmd += ["-map", "0:v:0", "-an"]

        setparams_args = [f"colorspace={ff_mat}", "range=tv"]
        if ff_prim != "unknown":
            setparams_args.append(f"color_primaries={ff_prim}")
        if ff_trc != "unknown":
            setparams_args.append(f"color_trc={ff_trc}")

        if self.direct_yuv:
            # M-1: 已直接提供精确 TV Range YCbCr 码字，仅挂接零像素改动的元数据 setparams
            cmd += ["-vf", "setparams=" + ":".join(setparams_args)]
        else:
            vf_parts = [f"scale=in_range=full:out_color_matrix={scale_mat}:out_range=tv"]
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
            is_topleft = self.chroma_siting.lower() == "topleft" or ff_mat == "bt2020nc"
            x265_opts = [
                f"colorprim={ff_prim}",
                f"transfer={ff_trc}",
                f"colormatrix={ff_mat}",
                "range=limited",
                f"chromaloc={2 if is_topleft else 0}",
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
                "-chroma_sample_location",
                "topleft" if is_topleft else "left",
                "-tag:v",
                "hvc1",
                "-x265-params",
                ":".join(x265_opts),
            ]
        elif codec == "ffv1-12bit":
            self.encoder_used = "ffv1"
            cmd += ["-c:v", "ffv1", "-level", "3", "-coder", "1", "-pix_fmt", "yuv444p12le"]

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

        def _drain_stderr(pipe) -> None:
            try:
                while True:
                    chunk = pipe.read(4096)
                    if not chunk:
                        break
                    self._stderr_chunks.append(chunk)
            except Exception:
                pass

        if self._proc.stderr is not None:
            self._stderr_thread = threading.Thread(
                target=_drain_stderr, args=(self._proc.stderr,), daemon=True
            )
            self._stderr_thread.start()

    def write_yuv_planes(
        self, y_u16: np.ndarray, cb_u16: np.ndarray, cr_u16: np.ndarray
    ) -> None:
        """零二次量化直接写入平面 TV Range YCbCr (<u2)。"""
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegMasterWriter 未打开")
        if not self.direct_yuv:
            raise RuntimeError("当前 FFmpegMasterWriter 未以 direct_yuv=True 初始化")
        self._proc.stdin.write(memoryview(np.ascontiguousarray(y_u16, dtype="<u2")))
        self._proc.stdin.write(memoryview(np.ascontiguousarray(cb_u16, dtype="<u2")))
        self._proc.stdin.write(memoryview(np.ascontiguousarray(cr_u16, dtype="<u2")))

    def write_yuv444_planar_u16(self, yuv_planar_u16: np.ndarray) -> None:
        """高速零拷贝写入由 Metal GPU 直接生成的连续 (3, H, W) <u2 TV Range YCbCr 平面缓冲。"""
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegMasterWriter 未打开")
        arr = np.ascontiguousarray(yuv_planar_u16, dtype="<u2")
        self._proc.stdin.write(memoryview(arr))

    def write_frame(self, rgb_norm: np.ndarray) -> None:
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegMasterWriter 未打开")
        if self.direct_yuv:
            y_p, cb_p, cr_p = fin.quantize_rgb_to_tv_ycbcr_planes(
                rgb_norm,
                matrix=self.ycbcr_matrix_name,
                bit_depth=self.yuv_bit_depth,
                subsampling=self.yuv_subsampling,
                chroma_siting=self.chroma_siting,
                apply_dither=False,
            )
            self.write_yuv_planes(y_p, cb_p, cr_p)
            return
        q16 = np.rint(np.clip(rgb_norm, 0.0, 1.0) * 65535.0).astype("<u2")
        self._proc.stdin.write(memoryview(q16))

    def write_frame_u16(self, rgb16: np.ndarray) -> None:
        """零浮点转换高速写入已由 GPU 量化的 <u2 (rgb48le) 帧缓冲。"""
        if self._proc is None or self._proc.stdin is None:
            raise RuntimeError("FFmpegMasterWriter 未打开")
        arr = np.ascontiguousarray(rgb16, dtype="<u2")
        self._proc.stdin.write(memoryview(arr))

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except BrokenPipeError:
            pass
        ret = self._proc.wait()
        if self._stderr_thread is not None:
            self._stderr_thread.join(timeout=5.0)
            self._stderr_thread = None
        if self._proc.stderr:
            self._proc.stderr.close()
        stderr_txt = b"".join(self._stderr_chunks).decode("utf-8", errors="replace")
        self._proc = None
        if ret != 0:
            raise RuntimeError(f"FFmpeg 编码失败 (exit {ret}): {stderr_txt.strip()}")

    def __enter__(self) -> "FFmpegMasterWriter":
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self.close()


# =============================================================================
# 5. 3D .cube LUT 生成/解析 与 M-6 XML 实体安全转义 ASC CDL / ACES AMF 写入
# =============================================================================
def write_cube_lut(
    path: str | Path,
    transform_fn: Callable[[np.ndarray], np.ndarray],
    *,
    title: str = "JIORU AI-to-DI Viewing Restore LUT",
    size: int = 65,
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
    bb, gg, rr = np.meshgrid(bs, gs, rs, indexing="ij")
    grid_bgr_order = np.stack([rr, gg, bb], axis=-1)
    mapped = np.clip(transform_fn(grid_bgr_order), 0.0, 1.0)

    safe_title = title.replace('"', "'").replace("\n", " ")
    lines = [
        f'TITLE "{safe_title}"',
        "# Generated by JIORU AI-to-DI (Deterministic Color Science)",
        f"LUT_3D_SIZE {size}",
        f"DOMAIN_MIN {domain_min[0]:.6f} {domain_min[1]:.6f} {domain_min[2]:.6f}",
        f"DOMAIN_MAX {domain_max[0]:.6f} {domain_max[1]:.6f} {domain_max[2]:.6f}",
        "",
    ]
    flat = mapped.reshape(-1, 3)
    lines.extend(f"{r_v:.6f} {g_v:.6f} {b_v:.6f}" for r_v, g_v, b_v in flat)

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text("\n".join(lines) + "\n", encoding="utf-8")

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


def _esc_xml(text: str) -> str:
    return _xml_escape(str(text), {'"': "&quot;", "'": "&apos;"})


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
    """写入标准 ASC CDL v1.2 XML 文件 (M-6 实体安全转义)。"""
    safe_desc = _esc_xml(description)
    safe_id = _esc_xml(shot_id)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<ColorDecisionList xmlns="urn:ASC:CDL:v1.01">
  <Description>{safe_desc}</Description>
  <ColorDecision>
    <ColorCorrection id="{safe_id}">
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
    """写入符合 ACES 2.1 AMF v2.0 规范的 XML 元数据 Sidecar (M-6 实体安全转义)。"""
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<aces:acesMetadataFile xmlns:aces="urn:ampas:aces:amf:v2.0" version="2.0">
  <aces:amfInfo>
    <aces:description>{_esc_xml(description)}</aces:description>
    <aces:author>
      <aces:name>JIORU AI-to-DI</aces:name>
    </aces:author>
    <aces:uuid>urn:uuid:00000000-0000-4000-8000-000000000000</aces:uuid>
  </aces:amfInfo>
  <aces:clipId>
    <aces:clipName>{_esc_xml(shot_id)}</aces:clipName>
  </aces:clipId>
  <aces:pipeline>
    <aces:pipelineInfo>
      <aces:description>ACES {_esc_xml(aces_version)} Deterministic DI Pipeline</aces:description>
      <aces:systemVersion>
        <aces:majorVersion>2</aces:majorVersion>
        <aces:minorVersion>1</aces:minorVersion>
        <aces:patchVersion>0</aces:patchVersion>
      </aces:systemVersion>
    </aces:pipelineInfo>
    <aces:inputTransform applied="true">
      <aces:transformId>{_esc_xml(input_transform_id)}</aces:transformId>
    </aces:inputTransform>
    <aces:lookTransform applied="true">
      <aces:transformId>{_esc_xml(gamut_compress_id)}</aces:transformId>
    </aces:lookTransform>
    <aces:outputTransform>
      <aces:transformId>{_esc_xml(output_transform_id)}</aces:transformId>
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
