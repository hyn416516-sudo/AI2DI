"""
AI 生成素材专业信号体检引擎 (Signal Audit):
结合 ffprobe 元数据解析与像素级统计，诊断:
- 分辨率、帧率、位深、色度子采样 (4:2:0 / 4:2:2 / 4:4:4)
- NCLC/colr 标签是否缺失或互相冲突
- Video Range vs Full Range 真实电平分布
- 高光硬裁切比例、黑位压死比例
- 8-bit 阶梯色带严重度估计 & 连续三联帧突发采样帧间亮度/色度闪烁度估计 (消除偶数步长奈奎斯特混叠)
- 真 16-bit PNG/TIFF/DPX 与浮点 OpenEXR 静帧高精度读取
"""

from __future__ import annotations

import json
import struct
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import List, Tuple
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {
    ".png",
    ".jpg",
    ".jpeg",
    ".webp",
    ".tif",
    ".tiff",
    ".bmp",
    ".exr",
    ".dpx",
}


@dataclass
class MediaProbeInfo:
    path: str
    is_image: bool
    width: int
    height: int
    fps: float
    fps_num: int
    fps_den: int
    nb_frames: int
    duration_sec: float
    codec_name: str
    pix_fmt: str
    bit_depth: int
    subsampling: str
    color_primaries: str
    color_transfer: str
    color_space: str
    color_range: str
    has_audio: bool


def _parse_fps(rate_str: str) -> Tuple[float, int, int]:
    if not rate_str or rate_str in ("0/0", "N/A"):
        return 24.0, 24, 1
    try:
        frac = Fraction(rate_str)
        if frac <= 0:
            return 24.0, 24, 1
        return float(frac), frac.numerator, frac.denominator
    except Exception:
        return 24.0, 24, 1


def _infer_pix_fmt_details(pix_fmt: str) -> Tuple[int, str]:
    pf = (pix_fmt or "").lower()
    if "f32" in pf or "f16" in pf or "16" in pf or "48" in pf or "64" in pf:
        bits = 16
    elif "12" in pf or "36" in pf:
        bits = 12
    elif "10" in pf or "30" in pf:
        bits = 10
    else:
        bits = 8

    if "420" in pf:
        sub = "420"
    elif "422" in pf:
        sub = "422"
    else:
        sub = "444"
    return bits, sub


def _probe_png_fast(p: Path) -> Tuple[int, int, int] | None:
    """直接读取 PNG IHDR 块获取精确宽高与真实位深 (8 或 16)，避免 Pillow RGB 模式掩盖 16-bit PNG。"""
    try:
        with open(p, "rb") as f:
            hdr = f.read(29)
        if len(hdr) >= 26 and hdr[:8] == b"\x89PNG\r\n\x1a\n" and hdr[12:16] == b"IHDR":
            w, h, bit_depth = struct.unpack(">IIB", hdr[16:25])
            return int(w), int(h), int(bit_depth)
    except OSError:
        pass
    return None


def probe_media(path: str | Path) -> MediaProbeInfo:
    """使用头字节探测 + ffprobe / Pillow 获取视频与 8/10/16-bit 静帧精确技术参数 (M-3)。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"输入文件不存在: {p}")

    ext = p.suffix.lower()
    if ext in IMAGE_EXTENSIONS:
        if ext == ".png":
            png_info = _probe_png_fast(p)
            if png_info is not None:
                w, h, bits = png_info
                return MediaProbeInfo(
                    path=str(p),
                    is_image=True,
                    width=w,
                    height=h,
                    fps=24.0,
                    fps_num=24,
                    fps_den=1,
                    nb_frames=1,
                    duration_sec=1.0 / 24.0,
                    codec_name="png",
                    pix_fmt="rgb48be" if bits > 8 else "rgb24",
                    bit_depth=bits,
                    subsampling="444",
                    color_primaries="unknown",
                    color_transfer="unknown",
                    color_space="unknown",
                    color_range="pc",
                    has_audio=False,
                )

        if ext in (".jpg", ".jpeg", ".webp", ".bmp"):
            with Image.open(p) as im:
                w, h = im.size
                mode = im.mode
            return MediaProbeInfo(
                path=str(p),
                is_image=True,
                width=w,
                height=h,
                fps=24.0,
                fps_num=24,
                fps_den=1,
                nb_frames=1,
                duration_sec=1.0 / 24.0,
                codec_name=ext.lstrip("."),
                pix_fmt=mode,
                bit_depth=8,
                subsampling="444",
                color_primaries="unknown",
                color_transfer="unknown",
                color_space="unknown",
                color_range="pc",
                has_audio=False,
            )

        # 对 .tif / .tiff / .exr / .dpx 使用 ffprobe 获取真实 10/16-bit / float 像素格式
        cmd_img = [
            "ffprobe",
            "-v",
            "error",
            "-show_streams",
            "-of",
            "json",
            str(p),
        ]
        res_img = subprocess.run(cmd_img, capture_output=True, text=True)
        if res_img.returncode == 0:
            d_img = json.loads(res_img.stdout)
            vs = next(
                (s for s in d_img.get("streams", []) if s.get("codec_type") == "video"),
                None,
            )
            if vs is not None:
                pf = str(vs.get("pix_fmt") or "rgb48le")
                bits_raw = vs.get("bits_per_raw_sample")
                inferred_bits, sub = _infer_pix_fmt_details(pf)
                bits = (
                    int(bits_raw)
                    if (bits_raw and str(bits_raw).isdigit())
                    else inferred_bits
                )
                return MediaProbeInfo(
                    path=str(p),
                    is_image=True,
                    width=int(vs.get("width", 0)),
                    height=int(vs.get("height", 0)),
                    fps=24.0,
                    fps_num=24,
                    fps_den=1,
                    nb_frames=1,
                    duration_sec=1.0 / 24.0,
                    codec_name=str(vs.get("codec_name") or ext.lstrip(".")),
                    pix_fmt=pf,
                    bit_depth=bits,
                    subsampling=sub,
                    color_primaries=str(vs.get("color_primaries") or "unknown"),
                    color_transfer=str(vs.get("color_transfer") or "unknown"),
                    color_space=str(vs.get("color_space") or "unknown"),
                    color_range="pc",
                    has_audio=False,
                )

        with Image.open(p) as im:
            w, h = im.size
            mode = im.mode
        bit_depth = 16 if mode in ("I;16", "I;16L", "I;16B", "F") else 8
        return MediaProbeInfo(
            path=str(p),
            is_image=True,
            width=w,
            height=h,
            fps=24.0,
            fps_num=24,
            fps_den=1,
            nb_frames=1,
            duration_sec=1.0 / 24.0,
            codec_name=ext.lstrip("."),
            pix_fmt=mode,
            bit_depth=bit_depth,
            subsampling="444",
            color_primaries="unknown",
            color_transfer="unknown",
            color_space="unknown",
            color_range="pc",
            has_audio=False,
        )

    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_streams",
        "-show_format",
        "-of",
        "json",
        str(p),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        raise RuntimeError(f"ffprobe 解析失败: {res.stderr.strip()}")
    data = json.loads(res.stdout)
    streams = data.get("streams", [])
    v_stream = next((s for s in streams if s.get("codec_type") == "video"), None)
    if v_stream is None:
        raise ValueError(f"未在文件中检测到视频流: {p}")
    has_audio = any(s.get("codec_type") == "audio" for s in streams)

    width = int(v_stream.get("width", 0))
    height = int(v_stream.get("height", 0))
    fps, fps_num, fps_den = _parse_fps(
        v_stream.get("avg_frame_rate") or v_stream.get("r_frame_rate") or "24/1"
    )
    fmt = data.get("format", {})
    duration_sec = float(v_stream.get("duration") or fmt.get("duration") or 0.0)
    nb_frames_raw = v_stream.get("nb_frames")
    if nb_frames_raw and str(nb_frames_raw).isdigit():
        nb_frames = int(nb_frames_raw)
    elif duration_sec > 0:
        nb_frames = max(1, int(round(duration_sec * fps)))
    else:
        nb_frames = 1

    pix_fmt = str(v_stream.get("pix_fmt") or "yuv420p")
    bits_raw = v_stream.get("bits_per_raw_sample")
    inferred_bits, subsampling = _infer_pix_fmt_details(pix_fmt)
    bit_depth = (
        int(bits_raw) if (bits_raw and str(bits_raw).isdigit()) else inferred_bits
    )

    color_range = str(v_stream.get("color_range") or "unknown")
    if color_range == "unknown" and pix_fmt.startswith("yuvj"):
        color_range = "pc"

    return MediaProbeInfo(
        path=str(p),
        is_image=False,
        width=width,
        height=height,
        fps=fps,
        fps_num=fps_num,
        fps_den=fps_den,
        nb_frames=nb_frames,
        duration_sec=duration_sec,
        codec_name=str(v_stream.get("codec_name") or "unknown"),
        pix_fmt=pix_fmt,
        bit_depth=bit_depth,
        subsampling=subsampling,
        color_primaries=str(v_stream.get("color_primaries") or "unknown"),
        color_transfer=str(v_stream.get("color_transfer") or "unknown"),
        color_space=str(v_stream.get("color_space") or "unknown"),
        color_range=color_range,
        has_audio=has_audio,
    )


def decode_still_image_float(
    info: MediaProbeInfo, dtype=np.float32
) -> np.ndarray:
    """
    M-3: 高精度解码单张静帧图像:
    - 对 8-bit JPG/PNG/WebP 直接走 Pillow 快速解码；
    - 对 .exr 采用 FFmpeg gbrpf32le 保留超白 (>1.0) 与负场景线性值；
    - 对 >8-bit PNG / TIFF / DPX 采用 FFmpeg rgb48le 保留真 16-bit 精度。
    """
    ext = Path(info.path).suffix.lower()
    if ext == ".exr":
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            info.path,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "gbrpf32le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True)
        expected = info.width * info.height * 3 * 4
        if res.returncode == 0 and len(res.stdout) >= expected:
            gbr = np.frombuffer(res.stdout[:expected], dtype="<f4").reshape(
                (3, info.height, info.width)
            )
            rgb = np.stack([gbr[2], gbr[0], gbr[1]], axis=-1)
            return rgb.astype(dtype, copy=False)

    if info.bit_depth > 8 or ext in (".dpx", ".tif", ".tiff", ".exr"):
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            info.path,
            "-frames:v",
            "1",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True)
        expected = info.width * info.height * 3 * 2
        if res.returncode == 0 and len(res.stdout) >= expected:
            u16 = np.frombuffer(res.stdout[:expected], dtype="<u2").reshape(
                (info.height, info.width, 3)
            )
            return (u16.astype(dtype) * float(1.0 / 65535.0)).astype(dtype, copy=False)

    with Image.open(info.path) as im:
        arr = np.asarray(im.convert("RGB"), dtype=dtype) * float(1.0 / 255.0)
    return arr.astype(dtype, copy=False)


def _sample_rgb_frames_with_triplets(
    info: MediaProbeInfo, max_samples: int = 8
) -> Tuple[List[np.ndarray], List[Tuple[int, int]]]:
    """
    M-4: 采样用于信号体检的浮点 RGB 帧，并返回真实相邻帧索引对 adjacent_pairs:
    - 短视频 (nb_frames <= max(max_samples, 12)) 直接连续读取前 N 帧，相邻对覆盖全部连续帧；
    - 长视频在全片均匀布置 3~4 组连续三联帧 (k, k+1, k+2)，彻底消除偶数步长对 (-1)^t 交替闪烁的奈奎斯特混叠，
      同时仅在组内真实连续帧间计算闪烁，避免跨镜头切镜误报闪烁。
    """
    if info.is_image:
        return [decode_still_image_float(info, dtype=np.float32)], []

    total = max(1, info.nb_frames)
    target_n = max(1, int(max_samples))

    if total <= max(target_n, 12) or target_n < 3:
        n_read = min(total, max(target_n, min(total, 9)))
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            info.path,
            "-frames:v",
            str(n_read),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb48le" if info.bit_depth > 8 else "rgb24",
            "pipe:1",
        ]
        res = subprocess.run(cmd, capture_output=True)
        if res.returncode != 0 or not res.stdout:
            raise RuntimeError(
                f"无法采样视频帧进行像素体检: {res.stderr.decode('utf-8', errors='replace')}"
            )
        if info.bit_depth > 8:
            fb = info.width * info.height * 6
            n = len(res.stdout) // fb
            buf = np.frombuffer(res.stdout[: n * fb], dtype="<u2").reshape(
                (n, info.height, info.width, 3)
            )
            frames = [buf[i].astype(np.float32) * np.float32(1.0 / 65535.0) for i in range(n)]
        else:
            fb = info.width * info.height * 3
            n = len(res.stdout) // fb
            buf = np.frombuffer(res.stdout[: n * fb], dtype=np.uint8).reshape(
                (n, info.height, info.width, 3)
            )
            frames = [buf[i].astype(np.float32) * np.float32(1.0 / 255.0) for i in range(n)]
        pairs = [(i, i + 1) for i in range(max(0, len(frames) - 1))]
        return frames, pairs

    # 构造 3~4 组互不重叠的连续三联帧 (k, k+1, k+2)
    n_bursts = max(2, min(4, target_n // 3 if target_n >= 6 else 3))
    max_start = max(0, total - 3)
    starts = sorted({int(round(i * max_start / max(n_bursts - 1, 1))) for i in range(n_bursts)})

    ranges: List[Tuple[int, int]] = []
    for s in starts:
        e = min(s + 2, total - 1)
        if ranges and s <= ranges[-1][1] + 1:
            ranges[-1] = (ranges[-1][0], max(ranges[-1][1], e))
        else:
            ranges.append((s, e))

    expr = "+".join(f"between(n\\,{a}\\,{b})" for a, b in ranges)
    vf = f"select='{expr}'"
    expected_frames = sum(b - a + 1 for a, b in ranges)
    pix = "rgb48le" if info.bit_depth > 8 else "rgb24"

    def _build_cmd(vfr_flag: str) -> List[str]:
        return [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            info.path,
            "-vf",
            vf,
            vfr_flag,
            "vfr",
            "-frames:v",
            str(expected_frames),
            "-f",
            "rawvideo",
            "-pix_fmt",
            pix,
            "pipe:1",
        ]

    res = subprocess.run(_build_cmd("-fps_mode"), capture_output=True)
    if res.returncode != 0 and b"fps_mode" in res.stderr:
        res = subprocess.run(_build_cmd("-vsync"), capture_output=True)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(
            f"无法采样视频帧进行像素体检: {res.stderr.decode('utf-8', errors='replace')}"
        )

    if info.bit_depth > 8:
        fb = info.width * info.height * 6
        n = len(res.stdout) // fb
        buf = np.frombuffer(res.stdout[: n * fb], dtype="<u2").reshape(
            (n, info.height, info.width, 3)
        )
        frames = [buf[i].astype(np.float32) * np.float32(1.0 / 65535.0) for i in range(n)]
    else:
        fb = info.width * info.height * 3
        n = len(res.stdout) // fb
        buf = np.frombuffer(res.stdout[: n * fb], dtype=np.uint8).reshape(
            (n, info.height, info.width, 3)
        )
        frames = [buf[i].astype(np.float32) * np.float32(1.0 / 255.0) for i in range(n)]

    pairs = []
    cursor = 0
    for a, b in ranges:
        seg_len = b - a + 1
        for j in range(seg_len - 1):
            if cursor + j + 1 < len(frames):
                pairs.append((cursor + j, cursor + j + 1))
        cursor += seg_len
    return frames, pairs


def _sample_rgb_frames(info: MediaProbeInfo, max_samples: int = 8) -> List[np.ndarray]:
    """向后兼容辅助接口。"""
    frames, _ = _sample_rgb_frames_with_triplets(info, max_samples=max_samples)
    return frames


def estimate_banding_index(rgb: np.ndarray) -> float:
    """
    估计 8-bit 量化色带严重度 [0.0, 1.0]:
    统计平缓区域中相邻像素恰好跳变 1~2 个 8-bit 台阶且局部梯度稀疏的比例。
    """
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    dx = np.abs(luma[:, 1:] - luma[:, :-1])
    dy = np.abs(luma[1:, :] - luma[:-1, :])
    step1 = 1.0 / 255.0
    smooth_x = dx <= 3.0 * step1
    flat_x = dx < 0.25 * step1
    stair_x = (dx >= 0.75 * step1) & (dx <= 1.25 * step1)
    n_smooth = float(np.sum(smooth_x)) + 1e-6
    flat_ratio = float(np.sum(flat_x)) / n_smooth
    stair_ratio = float(np.sum(stair_x)) / n_smooth
    smooth_y = dy <= 3.0 * step1
    stair_y = (dy >= 0.75 * step1) & (dy <= 1.25 * step1)
    stair_avg = 0.5 * (
        stair_ratio + float(np.sum(stair_y)) / (float(np.sum(smooth_y)) + 1e-6)
    )
    return float(np.clip(flat_ratio * min(1.0, stair_avg * 6.0), 0.0, 1.0))


def inspect_media(path: str | Path, sample_frames: int = 8) -> dict:
    """执行完整 AI 素材信号体检，返回结构化诊断报告与推荐参数。"""
    info = probe_media(path)
    frames, adj_pairs = _sample_rgb_frames_with_triplets(
        info, max_samples=max(1, sample_frames)
    )

    clip_high_list = []
    crush_low_list = []
    banding_list = []
    luma_means = []
    chroma_stds = []

    for f in frames:
        clip_high_list.append(float(np.mean(np.max(f, axis=-1) >= (253.0 / 255.0))))
        crush_low_list.append(float(np.mean(np.min(f, axis=-1) <= (2.0 / 255.0))))
        banding_list.append(estimate_banding_index(f))
        luma = 0.2126 * f[..., 0] + 0.7152 * f[..., 1] + 0.0722 * f[..., 2]
        luma_means.append(float(np.mean(luma)))
        chroma_stds.append(float(np.std(f[..., 0] - f[..., 2])))

    if len(adj_pairs) >= 2:
        luma_diffs = [luma_means[b] - luma_means[a] for a, b in adj_pairs]
        chroma_diffs = [chroma_stds[b] - chroma_stds[a] for a, b in adj_pairs]
        # 结合二阶差分/均方根捕捉周期为 2 帧的交替微闪烁及随机呼吸抖动
        temporal_luma_flicker = float(
            max(np.std(luma_diffs), np.sqrt(np.mean(np.square(luma_diffs))) * 0.5)
        )
        temporal_chroma_flicker = float(
            max(np.std(chroma_diffs), np.sqrt(np.mean(np.square(chroma_diffs))) * 0.5)
        )
    elif len(adj_pairs) == 1:
        a, b = adj_pairs[0]
        temporal_luma_flicker = float(abs(luma_means[b] - luma_means[a]) * 0.5)
        temporal_chroma_flicker = float(abs(chroma_stds[b] - chroma_stds[a]) * 0.5)
    else:
        temporal_luma_flicker = 0.0
        temporal_chroma_flicker = 0.0

    warnings: List[str] = []
    if info.bit_depth <= 8:
        warnings.append("源素材为 8-bit，直接调色极易产生色带断层，建议开启 --deband 与 12-bit/16f 输出。")
    if info.subsampling == "420":
        warnings.append("源素材为 4:2:0 色度子采样，抠像/拉饱和度易出彩边，建议开启 --chroma-mode wgif。")
    if not info.is_image and (
        info.color_primaries == "unknown" or info.color_transfer == "unknown"
    ):
        warnings.append("容器缺失 NCLC/colr 色彩元数据标签（典型 AI 平台导出特征），进达芬奇/QuickTime 易伽马漂移。")
    if float(np.mean(clip_high_list)) > 0.02:
        warnings.append("检测到明显高光硬裁切区域 (>2%)，建议开启高光膝点柔化 (--rolloff aces_roll_white)。")
    if temporal_luma_flicker > 0.004:
        warnings.append("检测到帧间亮度微闪烁，建议开启光流时域 NLM 去闪烁 (--deflicker)。")

    if not info.is_image and info.color_transfer == "iec61966-2-1":
        warnings.append(
            "视频容器标记 transfer=iec61966-2-1（常见于 Veo 等 Web/AI 平台导出），"
            "推荐保持 --input-profile rec709（ITU-R BT.709 线性趾部 y/4.5）对齐达芬奇默认解释，避免 sRGB (y/12.92) 黑切暗部。"
        )

    if info.is_image:
        rec_input = "acescg" if Path(info.path).suffix.lower() == ".exr" else "srgb"
    elif info.color_transfer == "smpte2084":
        rec_input = "hdr10-pq"
    elif info.color_transfer == "arib-std-b67":
        rec_input = "bt2020-hlg"
    elif info.color_primaries in ("smpte432", "display_p3"):
        rec_input = "p3-d65"
    else:
        rec_input = "rec709"

    return {
        "media": asdict(info),
        "signal_metrics": {
            "sampled_frames": len(frames),
            "highlight_clip_ratio": round(float(np.mean(clip_high_list)), 5),
            "shadow_crush_ratio": round(float(np.mean(crush_low_list)), 5),
            "banding_severity_index": round(float(np.mean(banding_list)), 4),
            "mean_luma": round(float(np.mean(luma_means)), 4),
            "temporal_luma_flicker": round(temporal_luma_flicker, 5),
            "temporal_chroma_flicker": round(temporal_chroma_flicker, 5),
        },
        "warnings": warnings,
        "recommended_pipeline": {
            "input_profile": rec_input,
            "chroma_mode": "wgif" if info.subsampling == "420" else "direct",
            "deband": info.bit_depth <= 8,
            "deflicker": temporal_luma_flicker > 0.004,
            "rolloff": "aces_roll_white"
            if float(np.mean(clip_high_list)) > 0.01
            else "none",
            "suggested_preset": "arri-logc4",
            "suggested_codec": "prores4444",
        },
    }
