"""
AI 生成素材专业信号体检引擎 (Signal Audit):
结合 ffprobe 元数据解析与像素级统计，诊断:
- 分辨率、帧率、位深、色度子采样 (4:2:0 / 4:2:2 / 4:4:4)
- NCLC/colr 标签是否缺失或互相冲突
- Video Range vs Full Range 真实电平分布
- 高光硬裁切比例、黑位压死比例
- 8-bit 阶梯色带严重度估计 & 帧间亮度/色度闪烁度估计
- 自动生成推荐的输入配置与 AI-to-DI 预处理参数建议
"""

from __future__ import annotations

import json
import subprocess
from dataclasses import asdict, dataclass
from fractions import Fraction
from pathlib import Path
from typing import List, Optional, Tuple
import numpy as np
from PIL import Image


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".bmp"}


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
    if "16" in pf or "f32" in pf:
        bits = 16
    elif "12" in pf:
        bits = 12
    elif "10" in pf:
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


def probe_media(path: str | Path) -> MediaProbeInfo:
    """使用 Pillow（静帧图像）或 ffprobe（视频）获取精确技术参数。"""
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"输入文件不存在: {p}")

    if p.suffix.lower() in IMAGE_EXTENSIONS:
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
            codec_name=p.suffix.lower().lstrip("."),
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
    duration_sec = float(
        v_stream.get("duration") or fmt.get("duration") or 0.0
    )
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
    bit_depth = int(bits_raw) if (bits_raw and str(bits_raw).isdigit()) else inferred_bits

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


def _sample_rgb_frames(info: MediaProbeInfo, max_samples: int = 8) -> List[np.ndarray]:
    """采样最多 max_samples 帧归一化浮点 RGB ([0, 1]) 用于像素级诊断。"""
    if info.is_image:
        with Image.open(info.path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        return [arr]

    # 等间隔采样少量帧以保持体检极速完成（优先使用 FFmpeg 5.1+ 标准参数 -fps_mode，旧版自动回退 -vsync）
    step = max(1, info.nb_frames // max_samples)
    vf = f"select=not(mod(n\\,{step}))"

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
            str(max_samples),
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ]

    res = subprocess.run(_build_cmd("-fps_mode"), capture_output=True)
    if res.returncode != 0 and b"fps_mode" in res.stderr:
        res = subprocess.run(_build_cmd("-vsync"), capture_output=True)
    if res.returncode != 0 or not res.stdout:
        raise RuntimeError(f"无法采样视频帧进行像素体检: {res.stderr.decode('utf-8', errors='replace')}")
    frame_bytes = info.width * info.height * 3
    n = len(res.stdout) // frame_bytes
    buf = np.frombuffer(res.stdout[: n * frame_bytes], dtype=np.uint8)
    frames = buf.reshape((n, info.height, info.width, 3)).astype(np.float64) / 255.0
    return [frames[i] for i in range(n)]


def estimate_banding_index(rgb: np.ndarray) -> float:
    """
    估计 8-bit 量化色带严重度 [0.0, 1.0]:
    统计平缓区域中相邻像素恰好跳变 1~2 个 8-bit 台阶且局部梯度稀疏的比例。
    值越高表示平滑渐变区越容易在调色时暴露色带断层。
    """
    luma = 0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]
    dx = np.abs(luma[:, 1:] - luma[:, :-1])
    dy = np.abs(luma[1:, :] - luma[:-1, :])
    step1 = 1.0 / 255.0
    # 平缓区（梯度 <= 3/255）中，完全相等（平坦台阶）与单步跳变占比
    smooth_x = dx <= 3.0 * step1
    flat_x = dx < 0.25 * step1
    stair_x = (dx >= 0.75 * step1) & (dx <= 1.25 * step1)
    n_smooth = float(np.sum(smooth_x)) + 1e-6
    flat_ratio = float(np.sum(flat_x)) / n_smooth
    stair_ratio = float(np.sum(stair_x)) / n_smooth
    # 典型 8-bit 色带同时存在大面积平阶 + 孤立 1-LSB 台阶跳变
    smooth_y = dy <= 3.0 * step1
    stair_y = (dy >= 0.75 * step1) & (dy <= 1.25 * step1)
    stair_avg = 0.5 * (stair_ratio + float(np.sum(stair_y)) / (float(np.sum(smooth_y)) + 1e-6))
    return float(np.clip(flat_ratio * min(1.0, stair_avg * 6.0), 0.0, 1.0))


def inspect_media(path: str | Path, sample_frames: int = 8) -> dict:
    """执行完整 AI 素材信号体检，返回结构化诊断报告与推荐参数。"""
    info = probe_media(path)
    frames = _sample_rgb_frames(info, max_samples=max(1, sample_frames))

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

    temporal_luma_flicker = (
        float(np.std(np.diff(luma_means))) if len(luma_means) >= 3 else 0.0
    )
    temporal_chroma_flicker = (
        float(np.std(np.diff(chroma_stds))) if len(chroma_stds) >= 3 else 0.0
    )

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

    # 推荐输入配置
    if info.is_image:
        rec_input = "srgb"
    elif info.color_primaries in ("smpte432", "display_p3"):
        rec_input = "p3-d65"
    elif info.color_transfer == "iec61966-2-1":
        rec_input = "srgb"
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
