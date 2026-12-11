"""
JIORU AI-to-DI 命令行入口 (jioru-ai2di):
100% 本地离线运行、零云端依赖、支持人类可读交互菜单与 --json AI Agent 结构化输出。
"""

from __future__ import annotations

import argparse
import importlib.metadata
import json
import platform
import shutil
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Dict, List, Sequence
import numpy as np

from . import __version__
from . import color_mapping as cm
from . import color_spaces as cs
from . import finishing as fin
from . import metal_backend as mb
from . import transfer_functions as tf
from . import vision_compute as vc
from .inspect import inspect_media
from .pipeline import (
    ColorTransformCore,
    PipelineConfig,
    convert_ai_to_di,
    resolve_effective_preset,
)
from .presets import INPUT_PROFILES, SUPPORTED_CODECS, TARGET_PRESETS
from .writers import is_prores_videotoolbox_available, load_cube_lut, write_cube_lut


_VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".m4v", ".mxf", ".avi"}
_IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".tif", ".tiff", ".exr", ".dpx"}
_CODEC_OUT_EXT = {
    "prores4444": ".mov",
    "prores4444xq": ".mov",
    "prores422hq": ".mov",
    "dnxhr-444": ".mov",
    "dnxhr-hqx": ".mov",
    "hevc10": ".mp4",
    "ffv1-12bit": ".mkv",
}


def _print_json(obj: dict) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def _check_ffmpeg_encoder(name: str) -> bool:
    if not shutil.which("ffmpeg"):
        return False
    try:
        res = subprocess.run(
            ["ffmpeg", "-hide_banner", "-h", f"encoder={name}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        return res.returncode == 0 and f"Encoder {name}" in res.stdout
    except Exception:
        return False


def _get_cmd_first_line(cmd: List[str]) -> str | None:
    if not shutil.which(cmd[0]):
        return None
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
        line = (res.stdout or res.stderr).splitlines()
        return line[0].strip() if line else None
    except Exception:
        return None


# =============================================================================
# 1. doctor: 环境、依赖与硬件加速自检
# =============================================================================
def _cmd_doctor(args: argparse.Namespace) -> int:
    deps: Dict[str, str | None] = {}
    for pkg in ("numpy", "scipy", "Pillow"):
        try:
            deps[pkg] = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            deps[pkg] = None

    ffmpeg_ver = _get_cmd_first_line(["ffmpeg", "-version"])
    ffprobe_ver = _get_cmd_first_line(["ffprobe", "-version"])
    metal_avail = mb.is_metal_available()
    metal_dev = mb.metal_device_name() if metal_avail else None
    vt_prores = is_prores_videotoolbox_available()
    x265_ok = _check_ffmpeg_encoder("libx265")
    prores_ks_ok = _check_ffmpeg_encoder("prores_ks")

    issues: List[str] = []
    if not ffmpeg_ver or not ffprobe_ver:
        issues.append("未找到 ffmpeg / ffprobe，请安装 FFmpeg（macOS: brew install ffmpeg）。")
    for pkg, ver in deps.items():
        if ver is None:
            issues.append(f"缺少 Python 依赖 {pkg}，请执行 pip install -e .。")

    report = {
        "ok": len(issues) == 0,
        "version": __version__,
        "platform": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
            "python": platform.python_version(),
        },
        "dependencies": deps,
        "ffmpeg": {
            "ffmpeg": ffmpeg_ver,
            "ffprobe": ffprobe_ver,
            "prores_ks": prores_ks_ok,
            "prores_videotoolbox": vt_prores,
            "libx265": x265_ok,
        },
        "acceleration": {
            "metal_available": metal_avail,
            "metal_device": metal_dev,
            "recommended_flags": (
                "--backend auto --hw-encode"
                if (metal_avail and vt_prores)
                else ("--backend auto" if metal_avail else "--backend cpu")
            ),
        },
        "issues": issues,
    }
    if args.json:
        _print_json(report)
        return 0 if report["ok"] else 1

    print(f"=== JIORU AI-to-DI v{__version__} 环境与硬件自检 (doctor) ===\n")
    print(f"系统平台     : {platform.system()} {platform.release()} ({platform.machine()}) | Python {platform.python_version()}")
    print(
        "Python 依赖  : "
        + " | ".join(f"{k}={v or '缺失'}" for k, v in deps.items())
    )
    print(f"FFmpeg       : {ffmpeg_ver or '未安装'}")
    print(
        f"视频编码器   : prores_ks={'可用' if prores_ks_ok else '不可用'} | "
        f"prores_videotoolbox(硬件)={'可用' if vt_prores else '不可用'} | "
        f"libx265(HDR10)={'可用' if x265_ok else '不可用'}"
    )
    if metal_avail:
        print(f"GPU 加速     : Apple Metal 就绪 ({metal_dev}) — 可实现 100x+ 计算加速")
    else:
        print("GPU 加速     : 未检测到 Metal GPU（将自动使用 NumPy CPU 后端）")
    print(f"推荐加速参数 : {report['acceleration']['recommended_flags']}")
    if issues:
        print("\n[需要处理的问题]")
        for item in issues:
            print(f"  ! {item}")
        return 1
    print("\n状态         : 全部就绪，可直接运行 jioru-ai2di convert / batch。")
    return 0


# =============================================================================
# 2. guide: 终端内置中文速查手册
# =============================================================================
_GUIDE_TOPICS: Dict[str, str] = {
    "quickstart": """=== 快速上手指南 (Quickstart) ===

1. 检查运行环境与 Metal GPU 加速状态:
   jioru-ai2di doctor

2. 先对 AI 视频做信号体检（自动检测 8-bit/4:2:0/裁切/色带/闪烁）:
   jioru-ai2di inspect ./ai_shot.mp4

3. 转为达芬奇通用 12-bit ProRes 4444 XQ 母版（Apple Silicon 全速硬件加速）:
   jioru-ai2di convert ./ai_shot.mp4 \\
     --preset dwg-di --codec prores4444xq --deflicker --hw-encode \\
     -o ./masters/ai_shot_dwg.mov

4. 批量处理整个文件夹的 AI 视频:
   jioru-ai2di batch ./ai_raw_clips/ -o ./di_masters/ \\
     --preset dwg-di --codec prores4444 --deflicker --hw-encode
""",
    "workflows": """=== 常见影视工业工作流配方 (Workflows) ===

[1] 进 DaVinci Resolve 通用宽色域调色（最推荐）
    jioru-ai2di convert shot.mp4 --preset dwg-di --codec prores4444xq --deflicker --hw-encode -o shot_dwg.mov

[2] 与 ARRI Alexa 35 / Sony FX6 / Apple Log 2 实拍混剪
    jioru-ai2di convert shot.mp4 --preset arri-logc4 --codec prores4444 --hw-encode -o shot_logc4.mov
    jioru-ai2di convert shot.mp4 --preset sony-slog3 --codec prores422hq --hw-encode -o shot_slog3.mov
    jioru-ai2di convert shot.mp4 --preset apple-log2 --codec prores4444 --hw-encode -o shot_applelog2.mov

[3] 原生 ACES 2.1 管线（达芬奇 20 / Nuke 16 / OCIO 2.6，自动附带 .amf）
    jioru-ai2di convert shot.mp4 --preset acescct-prores --tone-map aces21 --hw-encode -o shot_acescct.mov
    jioru-ai2di convert shot.mp4 --preset acescg-exr --tone-map aces21 -o ./exr_acescg/

[4] HDR10 (1000 nit PQ) 与 BT.2100 HLG 广电交付
    jioru-ai2di convert shot.mp4 --preset hdr10-pq --codec hevc10 -o shot_hdr10.mp4
    jioru-ai2di convert shot.mp4 --preset bt2020-hlg --codec prores422hq --hw-encode -o shot_hlg.mov

[5] 平面/剧照/印刷广色域 16-bit 无损精修（Photoshop / Lightroom）
    jioru-ai2di convert still.png --input-profile srgb --preset adobe-rgb --codec tiff16 -o still_adobergb.tif
""",
    "davinci": """=== DaVinci Resolve 正确导入指南 (避免暗部发灰或偏色) ===

[方案 A: DWG/DI 或相机 Log 预设（如 --preset dwg-di / arri-logc4）]
  1. 在达芬奇 Project Settings -> Color Management:
     - Color Science: DaVinci YRGB Color Managed (或节点手动挂 CST)
     - Timeline Color Space: DaVinci Wide Gamut / Intermediate
  2. 右键导入的母版 -> Input Color Space -> 选择对应目标空间:
     - dwg-di     -> DaVinci WG / Intermediate
     - arri-logc4 -> ARRI LogC4
     - apple-log2 -> Apple Log 2 (ACES 2.1 / Resolve 20+)
  3. 如在非色彩管理 (DaVinci YRGB) 项目中监看还原原画，直接把附带的
     *_viewing_restore.cube 拖到最后一个节点即可 1:1 还原。

[方案 B: ACES 2.1 项目（--preset acescct-prores --tone-map aces21）]
  - 直接将母版与同目录 .amf 文件导入 ACES 2.0/2.1 项目，
    选择 Input Transform = ACEScct，无需外挂还原 LUT。
""",
    "presets": """=== 预设选择速查 (运行 jioru-ai2di presets 看全部 23 套) ===

  广电/显示 SDR : rec709 (1-1-1) | rec709-a (macOS) | bt2020-sdr | p3-d65 | p3-dci
  平面/印刷 16f : adobe-rgb (TIFF16) | prophoto-rgb (TIFF16)
  HDR 交付      : hdr10-pq (1000nit) | hdr10-pq-4000 | p3-d65-pq | bt2020-hlg
  电影相机 Log  : dwg-di | arri-logc4 | arri-logc3 | sony-slog3 | red-log3g10
                  canon-clog2 | bmd-gen5 | apple-log | apple-log2 (ACES 2.1)
  ACES 电影交换 : acescct-prores | acescg-exr | aces2065-exr

  自由组合覆盖  : 任意 --target-gamut (25种) x --target-transfer (33种)
""",
    "hdr": """=== HDR10 / HLG 交付注意事项 ===

  - 影院参考白使用默认 --hdr-diffuse-nits 100.0；
    广电/流媒体 ITU-R BT.2408 基准可设为 --hdr-diffuse-nits 203.0。
  - --preset hdr10-pq --codec hevc10 会自动逐帧统计 CTA-861.3 MaxCLL / MaxFALL，
    并在 MP4/x265 码流中写入 ST 2086 master-display、max-cll 与 NCLC 9-16-9。
  - 若需要 4000 nit 母版级空间，使用 --preset hdr10-pq-4000 或 --src-max-nits 4000。
""",
    "metal": """=== Apple Metal GPU 与硬件编码加速说明 ===

  - --backend auto（默认）：在 Apple Silicon (M1/M2/M3/M4) 自动启用原生 Metal GPU，
    纯计算内核比 CPU 快 100x~120x；在 Linux/Windows 或受限环境自动回退 CPU。
  - --hw-encode：对 prores422hq / prores4444 / prores4444xq 启用 Apple VideoToolbox
    硬件 ProRes 编码器 (prores_videotoolbox)，在 Apple M4 上 240 帧全功能端到端约 3 秒。
  - 随时运行 jioru-ai2di benchmark --width 1920 --height 1080 --deflicker 实测本机速度。
""",
}


def _cmd_guide(args: argparse.Namespace) -> int:
    topic = (args.topic or "quickstart").lower()
    if args.json:
        _print_json({"topic": topic, "available_topics": list(_GUIDE_TOPICS.keys()), "content": _GUIDE_TOPICS[topic]})
        return 0
    print(_GUIDE_TOPICS[topic].rstrip())
    print(f"\n更多主题: jioru-ai2di guide <{' | '.join(_GUIDE_TOPICS.keys())}>")
    print("完整手册: docs/MANUAL.md")
    return 0


# =============================================================================
# 3. presets: 列出全部输入配置、预设与编码器
# =============================================================================
def _cmd_presets(args: argparse.Namespace) -> int:
    metal_avail = mb.is_metal_available()
    metal_name = mb.metal_device_name() if metal_avail else None
    data = {
        "version": __version__,
        "acceleration": {
            "metal_available": metal_avail,
            "metal_device": metal_name,
            "default_backend": "auto",
        },
        "input_profiles": {
            k: {
                "label": v.label,
                "gamut": v.gamut,
                "transfer": v.transfer,
                "encoding_kind": v.encoding_kind,
                "ycbcr_matrix": v.ycbcr_matrix,
            }
            for k, v in INPUT_PROFILES.items()
        },
        "target_presets": {
            k: {
                "category": v.category,
                "label": v.label,
                "description": v.description,
                "target_gamut": v.target_gamut,
                "target_transfer": v.target_transfer,
                "encoding_kind": v.encoding_kind,
                "default_codec": v.default_codec,
                "default_bit_depth": v.default_bit_depth,
                "gamut_compress": v.gamut_compress,
                "nclc_hint": list(v.nclc_hint),
            }
            for k, v in TARGET_PRESETS.items()
        },
        "custom_color_spaces": sorted(cs.COLOR_SPACES.keys()),
        "custom_transfer_functions": sorted(tf.TRANSFER_REGISTRY.keys()),
        "codecs": SUPPORTED_CODECS,
    }
    if args.json:
        _print_json(data)
        return 0

    print(f"JIORU AI-to-DI v{__version__} — 全色彩编码与专业 DI 预设清单")
    if metal_avail:
        print(f"硬件加速状态 : Apple Metal GPU 就绪 ({metal_name}) + VideoToolbox 硬件 ProRes 可选 (--hw-encode)\n")
    else:
        print("硬件加速状态 : NumPy CPU 模式（未检测到可用 Metal GPU，自动回退）\n")
    cat_titles = [
        ("display_sdr", "广电 / 显示 / 院线 SDR 精修母版 (Rec.709 / BT.2020 / P3)"),
        ("photo_print", "平面 / 修图 / 印刷广色域 (Adobe RGB / ProPhoto RGB)"),
        ("hdr", "高动态范围 HDR 母版 (HDR10 ST 2084 PQ / BT.2100 HLG)"),
        ("cinema_log", "电影摄影机 Log & 宽色域工作空间"),
        ("aces", "ACES 2.1 电影工业交换体系"),
    ]
    for cat_key, cat_title in cat_titles:
        print(f"[{cat_title}]")
        for k, v in TARGET_PRESETS.items():
            if v.category != cat_key:
                continue
            print(
                f"  {k:<16} | {v.label:<50} | 默认 {v.default_codec} ({v.default_bit_depth}-bit, GC={v.gamut_compress})"
            )
            print(f"                   └─ {v.description}")
        print()
    print("[输入信号配置 (--input-profile)]")
    for k, v in INPUT_PROFILES.items():
        print(f"  {k:<16} | {v.label}")
    print("\n[支持的专业封装编码器 (--codec)]")
    for k, v in SUPPORTED_CODECS.items():
        print(f"  {k:<16} | {v['label']}")
    print(
        f"\n[自由组合模式] 支持任意 --target-gamut ({len(cs.COLOR_SPACES)} 种) × --target-transfer ({len(tf.TRANSFER_REGISTRY)} 种) 覆盖"
    )
    return 0


# =============================================================================
# 4. inspect: 专业信号体检
# =============================================================================
def _cmd_inspect(args: argparse.Namespace) -> int:
    report = inspect_media(args.input, sample_frames=args.frames)
    if args.json:
        _print_json(report)
        return 0

    m = report["media"]
    s = report["signal_metrics"]
    rec = report["recommended_pipeline"]
    print(f"=== JIORU AI-to-DI 信号体检报告: {m['path']} ===")
    print(
        f"分辨率/帧率 : {m['width']}x{m['height']} @ {m['fps']:.3f} fps ({m['nb_frames']} 帧)"
    )
    print(
        f"编码/位深   : {m['codec_name']} / {m['pix_fmt']} ({m['bit_depth']}-bit, {m['subsampling']})"
    )
    print(
        f"色彩元数据  : primaries={m['color_primaries']}, transfer={m['color_transfer']}, "
        f"matrix={m['color_space']}, range={m['color_range']}"
    )
    print(
        f"信号质量    : 高光裁切={s['highlight_clip_ratio']*100:.2f}%, "
        f"黑位压死={s['shadow_crush_ratio']*100:.2f}%, "
        f"色带指数={s['banding_severity_index']:.4f}, "
        f"亮度闪烁={s['temporal_luma_flicker']:.5f}"
    )
    if report["warnings"]:
        print("\n[诊断告警]")
        for w in report["warnings"]:
            print(f"  ! {w}")
    print("\n[推荐转换参数]")
    print(
        f"  --input-profile {rec['input_profile']} --preset {rec['suggested_preset']} "
        f"--codec {rec['suggested_codec']} --chroma-mode {rec['chroma_mode']} "
        f"--rolloff {rec['rolloff']}"
        + (" --deband" if rec["deband"] else "")
        + (" --deflicker" if rec["deflicker"] else "")
    )
    return 0


# =============================================================================
# 5 & 6. convert / batch 共享参数构造与执行
# =============================================================================
def _build_config_from_args(args: argparse.Namespace) -> PipelineConfig:
    return PipelineConfig(
        input_profile=args.input_profile,
        target_preset=args.preset,
        target_gamut_override=args.target_gamut,
        target_transfer_override=args.target_transfer,
        codec=args.codec,
        chroma_mode=args.chroma_mode,
        wgif_radius=args.wgif_radius,
        wgif_eps=args.wgif_eps,
        deband=not args.no_deband,
        deband_mode=args.deband_mode,
        deflicker=args.deflicker,
        deflicker_radius=args.deflicker_radius,
        bm3d_sigma=args.bm3d_sigma,
        highlight_reconstruct=args.highlight_reconstruct,
        rolloff_mode=args.rolloff,
        tone_map=args.tone_map,
        sat_preserve=args.sat_preserve,
        src_max_nits=args.src_max_nits,
        hdr_diffuse_nits=args.hdr_diffuse_nits,
        gamut_compress=args.gamut_compress,
        cat_method=args.cat,
        dither=not args.no_dither,
        full_range_input=True
        if args.full_range
        else (False if args.video_range else None),
        timecode=args.timecode,
        keep_audio=not args.no_audio,
        emit_lut=not args.no_lut,
        lut_size=args.lut_size,
        emit_cdl=not args.no_cdl,
        auto_cdl=args.auto_cdl,
        emit_amf=True if args.emit_amf else (False if args.no_amf else None),
        emit_passport=not args.no_passport,
        verify_roundtrip=not args.no_verify,
        max_frames=args.max_frames,
        backend=args.backend,
        hw_encode=args.hw_encode,
    )


def _cmd_convert(args: argparse.Namespace) -> int:
    cfg = _build_config_from_args(args)

    def _progress(done: int, total: int) -> None:
        if not args.json and not args.quiet and (done == 1 or done == total or done % 10 == 0):
            print(f"  [进度] 已处理 {done}/{total} 帧...", file=sys.stderr)

    passport = convert_ai_to_di(args.input, args.out, cfg, progress_cb=_progress)
    if args.json:
        _print_json(passport)
        return 0

    p = passport["pipeline"]
    v = passport["verification"]
    o = passport["outputs"]
    print(f"=== 转换完成: {o['primary_path']} ===")
    print(f"目标色彩空间 : {p['target_label']} ({p['codec']}, {p['bit_depth']}-bit {p['subsampling']})")
    print(
        f"加速与耗时   : {p['compute_backend']} | 编码器={p['video_encoder']} | "
        f"耗时 {p['elapsed_sec']:.2f}s ({p['effective_fps']:.1f} fps, 共 {o['frames_written']} 帧)"
    )
    print(
        f"精修管线     : 色度={p['chroma_reconstruction']} | 去色带={p['deband']} | "
        f"时域去闪烁={p['deflicker']} | 色调映射={p['tone_map']} | 高光滚落={p['rolloff_mode']} | "
        f"色域压缩={p['gamut_compression']} | TPDF蓝噪声抖动={p['tpdf_blue_noise_dither']}"
    )
    print(
        f"数值校验     : 18%中灰编码={v['mid_gray_018_encoded_value'][0]:.4f} | "
        f"中灰往返误差={v['mid_gray_roundtrip_error']:.2e} | "
        f"帧往返MAE={v['frame_roundtrip_mae']} | "
        f"色带指数 {v['banding_index_before']} -> {v['banding_index_after']}"
    )
    if v.get("hdr_measured_max_cll_nits") is not None:
        print(
            f"HDR 亮度统计 : MaxCLL={v['hdr_measured_max_cll_nits']} cd/m^2 | "
            f"MaxFALL={v['hdr_measured_max_fall_nits']} cd/m^2 | NCLC={passport['professional_metadata']['nclc_cicp']}"
        )
    if o.get("viewing_restore_lut"):
        print(
            f"监看还原LUT  : {o['viewing_restore_lut']} (四面体 MAE={v['lut_3d_tetrahedral_mae']})"
        )
    if o.get("asc_cdl"):
        print(f"ASC CDL      : {o['asc_cdl']}")
    if o.get("aces_amf"):
        print(f"ACES 2.1 AMF : {o['aces_amf']}")
    if o.get("color_passport"):
        print(f"色彩护照JSON : {o['color_passport']}")
    return 0


def _cmd_batch(args: argparse.Namespace) -> int:
    in_dir = Path(args.input_dir)
    if not in_dir.is_dir():
        raise ValueError(f"输入目录不存在或不是文件夹: {in_dir}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    cfg = _build_config_from_args(args)
    preset = resolve_effective_preset(cfg)
    codec = cfg.codec or preset.default_codec
    codec_info = SUPPORTED_CODECS[codec]
    is_seq = bool(codec_info["is_sequence"])

    if args.glob:
        candidates = sorted(p for p in in_dir.glob(args.glob) if p.is_file())
    else:
        allowed = _VIDEO_EXTS | _IMAGE_EXTS
        candidates = sorted(
            p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in allowed
        )

    if not candidates:
        raise ValueError(f"在目录 {in_dir} 中未找到可处理的媒体文件（glob={args.glob or '默认视频/图像'}）")

    t_all = time.perf_counter()
    results: List[dict] = []
    ok_count = 0
    skip_count = 0
    fail_count = 0
    total_frames = 0

    with mb.MetalContextPool() as metal_pool:
        for idx, src_path in enumerate(candidates, start=1):
            if is_seq:
                target_out = out_dir / f"{src_path.stem}_{preset.id}"
                exists = target_out.exists() and any(target_out.iterdir())
            else:
                ext = _CODEC_OUT_EXT.get(codec, ".mov")
                target_out = out_dir / f"{src_path.stem}_{preset.id}{ext}"
                exists = target_out.exists()

            if args.skip_existing and exists:
                skip_count += 1
                results.append({"input": str(src_path), "output": str(target_out), "status": "skipped"})
                if not args.json and not args.quiet:
                    print(f"[{idx}/{len(candidates)}] 跳过已存在: {src_path.name}", file=sys.stderr)
                continue

            if not args.json and not args.quiet:
                print(f"[{idx}/{len(candidates)}] 正在处理: {src_path.name} -> {target_out.name}", file=sys.stderr)
            try:
                passport = convert_ai_to_di(src_path, target_out, cfg, metal_pool=metal_pool)
                ok_count += 1
                frames = int(passport["outputs"]["frames_written"])
                total_frames += frames
                results.append(
                    {
                        "input": str(src_path),
                        "output": str(target_out),
                        "status": "ok",
                        "frames": frames,
                        "elapsed_sec": passport["pipeline"]["elapsed_sec"],
                        "effective_fps": passport["pipeline"]["effective_fps"],
                        "backend": passport["pipeline"]["compute_backend"],
                    }
                )
            except Exception as exc:
                fail_count += 1
                results.append({"input": str(src_path), "output": str(target_out), "status": "failed", "error": str(exc)})
                if not args.continue_on_error:
                    raise

    elapsed_total = round(time.perf_counter() - t_all, 3)
    summary = {
        "ok": fail_count == 0,
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "preset": preset.id,
        "codec": codec,
        "total_files": len(candidates),
        "succeeded": ok_count,
        "skipped": skip_count,
        "failed": fail_count,
        "total_frames": total_frames,
        "elapsed_sec": elapsed_total,
        "overall_fps": round(total_frames / max(elapsed_total, 1e-6), 2),
        "items": results,
    }
    if args.json:
        _print_json(summary)
        return 0 if fail_count == 0 else 1

    print(f"\n=== 批量入库完成: {out_dir} ===")
    print(
        f"文件统计 : 共 {len(candidates)} 个 | 成功 {ok_count} | 跳过 {skip_count} | 失败 {fail_count}"
    )
    print(
        f"总吞吐量 : 共处理 {total_frames} 帧 | 总耗时 {elapsed_total:.2f}s ({summary['overall_fps']:.1f} fps)"
    )
    for item in results:
        if item["status"] == "ok":
            print(
                f"  [OK]   {Path(item['input']).name} -> {Path(item['output']).name} "
                f"({item['frames']} 帧, {item['elapsed_sec']:.2f}s, {item['effective_fps']:.1f} fps)"
            )
        elif item["status"] == "skipped":
            print(f"  [SKIP] {Path(item['input']).name}")
        else:
            print(f"  [FAIL] {Path(item['input']).name}: {item['error']}")
    return 0 if fail_count == 0 else 1


# =============================================================================
# 7 & 8. lut / verify-lut
# =============================================================================
def _cmd_lut(args: argparse.Namespace) -> int:
    inp = INPUT_PROFILES[args.input_profile]
    preset = TARGET_PRESETS[args.preset]
    if preset.is_linear_scene:
        raise ValueError("线性 EXR 预设请使用 OCIO/矩阵直接线性处理，.cube LUT 仅适用于归一化 [0,1] Log/SDR/HDR 预设。")
    eff_rolloff = (
        "none"
        if (inp.encoding_kind == "display_sdr" and preset.encoding_kind == "display_sdr" and args.rolloff == "aces_roll_white")
        else args.rolloff
    )
    core = ColorTransformCore(
        inp,
        preset,
        src_max_nits=args.src_max_nits or preset.default_src_max_nits,
        rolloff_mode=eff_rolloff,
        tone_map=args.tone_map,
        sat_preserve=args.sat_preserve,
        gamut_compress=args.gamut_compress,
        cat_method=args.cat,
    )
    fn = (
        core.forward_display_to_di
        if args.direction == "forward"
        else core.inverse_di_to_display
    )
    title = (
        f"JIORU {inp.id} to {preset.id} Forward"
        if args.direction == "forward"
        else f"JIORU {preset.id} to {inp.id} Viewing Restore"
    )
    lut = write_cube_lut(args.out, fn, title=title, size=args.size)
    result = {
        "ok": True,
        "output": str(Path(args.out)),
        "title": title,
        "direction": args.direction,
        "size": args.size,
        "min": round(float(np.min(lut)), 6),
        "max": round(float(np.max(lut)), 6),
    }
    if args.json:
        _print_json(result)
    else:
        print(f"已生成 {args.size}^3 .cube LUT: {args.out} ({title})")
    return 0


def _cmd_verify_lut(args: argparse.Namespace) -> int:
    lut, meta = load_cube_lut(args.lut)
    diag = np.array([lut[i, i, i] for i in range(meta["size"])])
    luma_diag = 0.2126 * diag[:, 0] + 0.7152 * diag[:, 1] + 0.0722 * diag[:, 2]
    is_monotonic = bool(np.all(np.diff(luma_diag) >= -1e-6))
    has_nan = bool(np.any(~np.isfinite(lut)))
    mid = cm.apply_tetrahedral_lut3d(np.array([[[0.5, 0.5, 0.5]]]), lut)[0, 0]
    report = {
        "ok": (not has_nan) and is_monotonic,
        "metadata": meta,
        "min_value": round(float(np.min(lut)), 6),
        "max_value": round(float(np.max(lut)), 6),
        "neutral_axis_monotonic": is_monotonic,
        "has_non_finite": has_nan,
        "mid_probe_0_5": [round(float(v), 6) for v in mid],
    }
    if args.json:
        _print_json(report)
    else:
        print(f"LUT 检验: {args.lut} -> {'通过' if report['ok'] else '异常'}")
        print(
            f"  尺寸={meta['size']}^3 | 范围=[{report['min_value']}, {report['max_value']}] | "
            f"灰轴单调={is_monotonic} | 中点0.5映射={report['mid_probe_0_5']}"
        )
    return 0 if report["ok"] else 2


# =============================================================================
# 9. benchmark: CPU vs Apple Metal GPU 纯计算性能基准
# =============================================================================
def _cmd_benchmark(args: argparse.Namespace) -> int:
    """在当前机器上对比纯计算内核 CPU (NumPy) vs Apple Metal GPU 真实性能加速比。"""
    W, H = int(args.width), int(args.height)
    n_frames = max(3, int(args.frames))
    inp = INPUT_PROFILES[args.input_profile]
    preset = TARGET_PRESETS[args.preset]
    transform = ColorTransformCore(
        inp,
        preset,
        tone_map=args.tone_map,
        gamut_compress=args.gamut_compress,
    )
    blue_tile = fin.get_cached_blue_noise_tile(128, 2025)

    rng = np.random.default_rng(42)
    ch, cw = (H + 1) // 2, (W + 1) // 2
    ramp_x = np.linspace(40.0, 210.0, W, dtype=np.float32)
    base_y = np.tile(ramp_x, (H, 1))
    frames_420 = []
    for t in range(n_frames):
        y_u8 = np.clip(
            base_y + rng.normal(0.0, 1.2, (H, W)).astype(np.float32) + 2.0 * ((-1) ** t),
            16,
            235,
        ).astype(np.uint8)
        cb_u8 = np.full((ch, cw), 120 + (t % 3), dtype=np.uint8)
        cr_u8 = np.full((ch, cw), 136 - (t % 3), dtype=np.uint8)
        frames_420.append((y_u8, cb_u8, cr_u8))

    cpu_frames = min(n_frames, 3 if args.deflicker else 4)
    t0 = time.perf_counter()
    if not args.deflicker:
        for i in range(cpu_frames):
            y_u8, cb_u8, cr_u8 = frames_420[i]
            Yf, Cbh, Crh = fin.normalize_yuv_planes(y_u8, cb_u8, cr_u8, bit_depth=8, full_range=False, dtype=np.float32)
            Y4, Cb4, Cr4 = fin.reconstruct_420_to_444_guided(Yf, Cbh, Crh, radius=2, eps=1e-4, use_wgif=True)
            rgb = fin.ycbcr_to_rgb(Y4, Cb4, Cr4, matrix="BT709")
            rgb = fin.multi_radius_stochastic_deband(rgb, radii=(6, 12, 18), thresholds=(0.010, 0.015, 0.020), seed=1234 + i * 31)
            di = transform.forward_display_to_di(rgb)
            _ = fin.apply_tpdf_blue_noise_dither(di, bit_depth=12, tile=blue_tile, temporal_frame_idx=i)
    else:
        yuv_list = []
        for i in range(cpu_frames):
            y_u8, cb_u8, cr_u8 = frames_420[i]
            Yf, Cbh, Crh = fin.normalize_yuv_planes(y_u8, cb_u8, cr_u8, bit_depth=8, full_range=False, dtype=np.float32)
            Y4, Cb4, Cr4 = fin.reconstruct_420_to_444_guided(Yf, Cbh, Crh, radius=2, eps=1e-4, use_wgif=True)
            rgb = fin.ycbcr_to_rgb(Y4, Cb4, Cr4, matrix="BT709")
            rgb = fin.multi_radius_stochastic_deband(rgb, radii=(6, 12, 18), thresholds=(0.010, 0.015, 0.020), seed=1234 + i * 31)
            yuv_list.append(fin.rgb_to_ycbcr(rgb, matrix="BT709").astype(np.float32))
        flows_fwd = [None] * cpu_frames
        flows_bwd = [None] * cpu_frames
        for i in range(cpu_frames - 1):
            flows_fwd[i] = vc.tvl1_optical_flow_proxy(yuv_list[i][..., 0], yuv_list[i + 1][..., 0], max_dim=240, warps=3, iters=20).astype(np.float32)
            flows_bwd[i + 1] = vc.tvl1_optical_flow_proxy(yuv_list[i + 1][..., 0], yuv_list[i][..., 0], max_dim=240, warps=3, iters=20).astype(np.float32)
        for i in range(cpu_frames):
            fused = vc.temporal_nlm_denoise(yuv_list, center_idx=i, flows_fwd=flows_fwd, flows_bwd=flows_bwd)
            rgb = fin.ycbcr_to_rgb(fused[..., 0], fused[..., 1], fused[..., 2], matrix="BT709")
            di = transform.forward_display_to_di(rgb)
            _ = fin.apply_tpdf_blue_noise_dither(di, bit_depth=12, tile=blue_tile, temporal_frame_idx=i)
    cpu_ms = (time.perf_counter() - t0) * 1000.0 / cpu_frames

    metal_avail = mb.is_metal_available()
    metal_ms = None
    speedup = None
    device_name = mb.metal_device_name() if metal_avail else None
    if metal_avail:
        with mb.MetalGPUContext(
            W, H, deflicker_radius=(1 if args.deflicker else 0), blue_tile=blue_tile
        ) as gpu:
            gpu.set_cusp_lut(transform.cusp_lut)

            def _cp(fi: int) -> mb.ColorTransformParamsC:
                return gpu.build_color_params(
                    direction_mode=transform.direction_mode,
                    input_transfer=inp.transfer,
                    target_transfer=preset.target_transfer,
                    rolloff_mode=transform.rolloff_mode,
                    gamut_compress=transform.gamut_compress,
                    apply_dither=True,
                    dither_bits=12,
                    frame_idx=fi,
                    output_mode=0,
                    drt_c1=transform.drt_params.c1,
                    drt_c2=transform.drt_params.c2,
                    drt_c3=transform.drt_params.c3,
                    drt_contrast=transform.drt_params.contrast,
                    drt_sat_preserve=transform.drt_params.sat_preserve,
                    drt_dst_max=transform.drt_params.dst_max,
                    hdr_diffuse_nits=transform.hdr_diffuse_nits,
                    hlg_peak_scale=transform.hlg_peak_scale,
                    hlg_peak_nits=transform.hlg_peak_nits,
                    inp_peak_scale=max(inp.peak_nits / 100.0, 1.0),
                    inp_peak_nits=transform.inp_peak_nits,
                    m_src_to_dst=transform.m_src_to_dst,
                    tone_map_mode=transform.tone_map,
                    aces2_g=transform.aces21_ts_params.g,
                    aces2_t1=transform.aces21_ts_params.t_1,
                    aces2_m2=transform.aces21_ts_params.m_2,
                    aces2_s2=transform.aces21_ts_params.s_2,
                    aces2_peak_nits=transform.aces21_ts_params.peak_nits,
                    aces2_gc_scale=transform.aces21_gc_scale,
                    m_cam_fwd=transform.cam_fwd,
                    m_cam_inv=transform.cam_inv,
                )

            y0, cb0, cr0 = frames_420[0]
            _ = gpu.process_420_frame(
                y0, cb0, cr0, src_bits=8, full_range=False, chroma_mode="wgif",
                wgif_radius=2, wgif_eps=1e-4, ycbcr_matrix="BT709", enable_deband=True,
                color_params=_cp(0),
            )

            t1 = time.perf_counter()
            if not args.deflicker:
                pending_bank = None
                for i in range(n_frames):
                    y_u8, cb_u8, cr_u8 = frames_420[i]
                    bank = i & 1
                    gpu.submit_420_async(
                        bank, y_u8, cb_u8, cr_u8, src_bits=8, full_range=False, chroma_mode="wgif",
                        wgif_radius=2, wgif_eps=1e-4, ycbcr_matrix="BT709", enable_deband=True,
                        color_params=_cp(i),
                    )
                    if pending_bank is not None:
                        _ = gpu.collect_async(pending_bank, 0)
                    pending_bank = bank
                if pending_bank is not None:
                    _ = gpu.collect_async(pending_bank, 0)
            else:
                win: deque[tuple[int, int]] = deque()
                next_emit = 0
                pending_bank = None
                for i in range(n_frames):
                    y_u8, cb_u8, cr_u8 = frames_420[i]
                    slot = i % 3
                    prev_slot = win[-1][1] if win else -1
                    gpu.deflicker_push_420(
                        slot, prev_slot, y_u8, cb_u8, cr_u8,
                        src_bits=8, full_range=False, chroma_mode="wgif",
                        wgif_radius=2, wgif_eps=1e-4, ycbcr_matrix="BT709",
                        enable_deband=True, frame_idx=i,
                    )
                    win.append((i, slot))
                    while win and i >= next_emit + 1:
                        cpos = next_emit - win[0][0]
                        bank = next_emit & 1
                        gpu.deflicker_emit_async(bank, [x[1] for x in win], cpos, ycbcr_matrix="BT709", color_params=_cp(next_emit))
                        if pending_bank is not None:
                            _ = gpu.collect_async(pending_bank, 0)
                        pending_bank = bank
                        next_emit += 1
                        while win and win[0][0] < next_emit - 1:
                            win.popleft()
                while win and next_emit <= win[-1][0]:
                    cpos = next_emit - win[0][0]
                    bank = next_emit & 1
                    gpu.deflicker_emit_async(bank, [x[1] for x in win], cpos, ycbcr_matrix="BT709", color_params=_cp(next_emit))
                    if pending_bank is not None:
                        _ = gpu.collect_async(pending_bank, 0)
                    pending_bank = bank
                    next_emit += 1
                    while win and win[0][0] < next_emit - 1:
                        win.popleft()
                if pending_bank is not None:
                    _ = gpu.collect_async(pending_bank, 0)
            metal_ms = (time.perf_counter() - t1) * 1000.0 / n_frames
            speedup = cpu_ms / max(metal_ms, 1e-6)

    res = {
        "resolution": f"{W}x{H}",
        "preset": preset.id,
        "tone_map": transform.tone_map,
        "gamut_compress": transform.gamut_compress,
        "deflicker": bool(args.deflicker),
        "cpu_ms_per_frame": round(cpu_ms, 2),
        "cpu_fps": round(1000.0 / max(cpu_ms, 1e-6), 2),
        "metal_available": metal_avail,
        "metal_device": device_name,
        "metal_ms_per_frame": round(metal_ms, 3) if metal_ms is not None else None,
        "metal_fps": round(1000.0 / metal_ms, 1) if metal_ms else None,
        "speedup_x": round(speedup, 1) if speedup is not None else None,
    }
    if args.json:
        _print_json(res)
        return 0

    print(
        f"=== JIORU AI-to-DI 纯计算内核基准 ({W}x{H}, preset={preset.id}, "
        f"tone_map={transform.tone_map}, gc={transform.gamut_compress}, deflicker={args.deflicker}) ==="
    )
    print(f"CPU (NumPy)        : {res['cpu_ms_per_frame']:.2f} ms/帧 ({res['cpu_fps']:.2f} fps)")
    if metal_avail:
        print(f"Metal ({device_name}) : {res['metal_ms_per_frame']:.3f} ms/帧 ({res['metal_fps']:.1f} fps)")
        print(f"实测计算加速比     : {res['speedup_x']:.1f}x")
    else:
        print("Metal GPU          : 不可用（当前环境无 Metal 访问权限或非 macOS）")
    return 0


# =============================================================================
# CLI 菜单与分组参数定义
# =============================================================================
def _add_convert_option_groups(p: argparse.ArgumentParser) -> None:
    """为 convert 与 batch 挂载语义清晰的 6 大参数分组。"""
    g_color = p.add_argument_group("1. 输入与目标色彩空间")
    g_color.add_argument("--input-profile", default="rec709", choices=list(INPUT_PROFILES.keys()), help="输入信号配置（AI 视频 MP4/MOV 必须保持默认 rec709 防暗部黑切；仅 PNG/WebP 静帧选 srgb）")
    g_color.add_argument("--preset", default="arri-logc4", choices=list(TARGET_PRESETS.keys()), help="目标 DI/HDR/印刷预设（23 套可选，默认 arri-logc4；通用调色推荐 dwg-di）")
    g_color.add_argument("--target-gamut", default=None, choices=sorted(cs.COLOR_SPACES.keys()), help="自由覆盖目标色域（25 种公开标准色域，含 APPLE_WIDE_GAMUT）")
    g_color.add_argument("--target-transfer", default=None, choices=sorted(tf.TRANSFER_REGISTRY.keys()), help="自由覆盖目标传递曲线（33 种正逆曲线）")
    g_color.add_argument("--cat", default="BRADFORD", choices=["BRADFORD", "BRADFORD_NONLINEAR", "CAT02", "CAT16", "VON_KRIES", "SHARP", "CMCCAT2000", "BIANCO2010", "XYZ_SCALING"], help="白点色适应矩阵（默认 BRADFORD；可选 BRADFORD_NONLINEAR 非线性 Bradford）")

    g_fix = p.add_argument_group("2. 视觉精修与信号修复")
    g_fix.add_argument("--chroma-mode", default="auto", choices=["auto", "wgif", "guided", "guided_rgb", "cosited", "direct"], help="4:2:0->4:4:4 色度重建模式（默认 auto=WGIF 亮度引导；guided_rgb=三通道协方差彩边抑制）")
    g_fix.add_argument("--wgif-radius", type=int, default=2, help="WGIF 引导滤波窗口半径（默认 2）")
    g_fix.add_argument("--wgif-eps", type=float, default=1e-4, help="WGIF 正则项（默认 1e-4）")
    g_fix.add_argument("--deband-mode", default="multi_radius", choices=["multi_radius", "single_radius", "none"], help="去色带算法（默认 multi_radius 暗部保护三半径对称四点）")
    g_fix.add_argument("--no-deband", action="store_true", help="禁用去色带")
    g_fix.add_argument("--deflicker", action="store_true", help="启用三层金字塔双向 TV-L1 光流 + 暗部保护时域 NLM 去闪烁")
    g_fix.add_argument("--deflicker-radius", type=int, default=1, help="时域滑窗单侧半径（默认 1=3帧，Metal 支持上限 2=5帧）")
    g_fix.add_argument("--bm3d-sigma", type=float, default=0.0, help="可选 CBM3D 亮度共享协同去噪强度（0=关闭，建议 0.01~0.025，支持 Metal GPU 与 CPU）")
    g_fix.add_argument("--highlight-reconstruct", action="store_true", help="启用单通道过曝高光梯度重建（利用未饱和通道细节修复 AI 死白边缘）")

    g_tm = p.add_argument_group("3. 色调映射、色域压缩与高光控制")
    g_tm.add_argument("--tone-map", default="rational", choices=["rational", "aces21"], help="正逆色调映射引擎（默认 rational 精确解析曲线；可选 aces21 启用 ACES 2.1 单遍 JMh 阶调）")
    g_tm.add_argument("--sat-preserve", type=float, default=0.5, help="rational 色调映射高光保色相/向参考白去饱和混合比例（0..1，默认 0.5）")
    g_tm.add_argument("--gamut-compress", default=None, choices=["aces21", "aces13", "rational", "none"], help="色域软压缩算法（默认随预设自动判定；子集 SDR->SDR 自动跳过零偏色）")
    g_tm.add_argument("--rolloff", default="aces_roll_white", choices=["aces_roll_white", "soft_knee", "none"], help="高光硬裁切柔化（默认 aces_roll_white；SDR->SDR 自动保持 1:1 none）")
    g_tm.add_argument("--src-max-nits", type=float, default=None, help="HDR/Log 展宽峰值亮度 nit（如 1000.0 或 4000.0）")
    g_tm.add_argument("--hdr-diffuse-nits", type=float, default=100.0, help="PQ 参考白亮度 nit（默认 100.0；广电 BT.2408 可设 203.0）")
    g_tm.add_argument("--no-dither", action="store_true", help="禁用 128x128 周期蓝噪声 TPDF 抖动量化")

    g_enc = p.add_argument_group("4. 封装编码与硬件加速")
    g_enc.add_argument("--codec", default=None, choices=list(SUPPORTED_CODECS.keys()), help="覆盖默认封装编码器（12 种：prores / dnxhr / hevc10 / ffv1 / exr16f / dpx / tiff16 / png16）")
    g_enc.add_argument("--backend", default="auto", choices=["auto", "metal", "cpu"], help="计算后端（默认 auto：Apple Silicon 自动启用 Metal GPU，否则平滑回退 CPU）")
    g_enc.add_argument("--hw-encode", action="store_true", help="启用 Apple VideoToolbox 硬件 ProRes 编码器 (prores_videotoolbox)")
    g_enc.add_argument("--full-range", action="store_true", help="强制将输入 YUV 视为 Full Range (0..255)")
    g_enc.add_argument("--video-range", action="store_true", help="强制将输入 YUV 视为 Video Range (16..235)")
    g_enc.add_argument("--timecode", default="01:00:00:00", help="起始 SMPTE 时间码（默认 01:00:00:00；29.97/59.94 支持 ';' 丢帧格式）")
    g_enc.add_argument("--no-audio", action="store_true", help="不透传源音频")

    g_sc = p.add_argument_group("5. 配套交付件 (Sidecars) 与质检")
    g_sc.add_argument("--no-lut", action="store_true", help="不生成监看还原 .cube 3D LUT")
    g_sc.add_argument("--lut-size", type=int, default=65, help=".cube 3D LUT 网格尺寸（默认 65，工业级相机 Log 暗部高精度标准；可选 33）")
    g_sc.add_argument("--no-cdl", action="store_true", help="不生成 ASC CDL XML")
    g_sc.add_argument("--auto-cdl", action="store_true", help="基于 JzAzBz 恒定亮度空间自动测算底偏与中灰曝光写入 .cdl Sidecar（不改动母版像素）")
    g_sc.add_argument("--emit-amf", action="store_true", help="强制生成 ACES 2.1 AMF (.amf) 元数据文件")
    g_sc.add_argument("--no-amf", action="store_true", help="不生成 ACES 2.1 AMF 元数据文件")
    g_sc.add_argument("--no-passport", action="store_true", help="不生成 JSON 色彩护照")
    g_sc.add_argument("--no-verify", action="store_true", help="跳过往返精度抽样校验")

    g_misc = p.add_argument_group("6. 试样与输出控制")
    g_misc.add_argument("--max-frames", type=int, default=None, help="仅处理前 N 帧（用于快速试样）")
    g_misc.add_argument("-q", "--quiet", action="store_true", help="静默模式（抑制进度输出）")
    g_misc.add_argument("--json", action="store_true", help="输出结构化 JSON（AI Agent / 脚本集成）")


def build_parser() -> argparse.ArgumentParser:
    epilog = """\
命令分类导航:
  [环境与查阅]  doctor      自检 Python/FFmpeg/Apple Metal GPU 与硬件 ProRes 环境
                presets     查看全部 15 输入配置 / 23 目标预设 / 25 色域 / 33 曲线 / 12 编码器
                guide       阅读内置实战速查手册 (quickstart / workflows / davinci / hdr / metal)
  [体检与转换]  inspect     分析 AI 素材位深、4:2:0、NCLC、裁切、色带与闪烁并给出推荐参数
                convert     单条视频或静帧转换为专业 DI / HDR / 印刷母版
                batch       批量清洗转换整个文件夹的 AI 素材并生成汇总质检报告
  [LUT 与基准]  lut         独立生成正向转换或监看还原 3D .cube LUT
                verify-lut  校验 .cube LUT 完整性、范围与灰轴单调性
                benchmark   实测本机 CPU (NumPy) vs Apple Metal GPU 纯计算加速比

极速示例:
  jioru-ai2di doctor
  jioru-ai2di inspect ./ai_shot.mp4
  jioru-ai2di convert ./ai_shot.mp4 --preset dwg-di --codec prores4444xq --deflicker --hw-encode -o ./master.mov
  jioru-ai2di batch ./ai_raw/ -o ./di_masters/ --preset dwg-di --codec prores4444 --hw-encode
  jioru-ai2di guide davinci
"""
    parser = argparse.ArgumentParser(
        prog="jioru-ai2di",
        description=f"JIORU AI-to-DI v{__version__} — 电影级 AI 生成素材可调色母版预处理 CLI（纯本地、ACES 2.1、Apple Metal 100x+ 加速）",
        epilog=epilog,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<command>", required=True)

    # doctor
    p_doc = sub.add_parser(
        "doctor",
        help="自检 Python 依赖、FFmpeg、Apple Metal GPU 与硬件 ProRes 可用性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_doc.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_doc.set_defaults(func=_cmd_doctor)

    # guide
    p_gd = sub.add_parser(
        "guide",
        help="内置中文终端速查手册（quickstart / workflows / davinci / presets / hdr / metal）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_gd.add_argument(
        "topic",
        nargs="?",
        default="quickstart",
        choices=list(_GUIDE_TOPICS.keys()),
        help="指南主题（默认 quickstart）",
    )
    p_gd.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_gd.set_defaults(func=_cmd_guide)

    # presets
    p_pre = sub.add_parser(
        "presets",
        help="列出所有输入配置、23 套目标 DI/HDR/印刷预设与 12 种封装编码器",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_pre.add_argument("--json", action="store_true", help="输出结构化 JSON（AI Agent 友好）")
    p_pre.set_defaults(func=_cmd_presets)

    # inspect
    p_ins = sub.add_parser(
        "inspect",
        help="对 AI 视频或静帧执行专业信号体检（NCLC/位深/裁切/色带/闪烁）",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_ins.add_argument("input", help="输入视频或图像路径")
    p_ins.add_argument("--frames", type=int, default=8, help="最大采样帧数（默认 8）")
    p_ins.add_argument("--json", action="store_true", help="输出结构化 JSON")
    p_ins.set_defaults(func=_cmd_inspect)

    # convert
    p_conv = sub.add_parser(
        "convert",
        help="将单条 AI 视频或静帧转为宽色域/高色深 DI/HDR/印刷母版",
        description="将单条 AI 生成素材经由 WGIF、暗部保护去色带、光流去闪烁、ACES 2.1 JMh 色域压缩与蓝噪声抖动转为工业级母版。",
        epilog=(
            "常用配方:\n"
            "  进达芬奇通用母版: jioru-ai2di convert in.mp4 --preset dwg-di --codec prores4444xq --deflicker --hw-encode -o out.mov\n"
            "  ACES 2.1 工作流 : jioru-ai2di convert in.mp4 --preset acescct-prores --tone-map aces21 --hw-encode -o out.mov\n"
            "  HDR10 1000 nit  : jioru-ai2di convert in.mp4 --preset hdr10-pq --codec hevc10 -o out_hdr10.mp4\n"
            "  Adobe RGB 剧照  : jioru-ai2di convert in.png --input-profile srgb --preset adobe-rgb --codec tiff16 -o out.tif\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_conv.add_argument("input", help="输入 AI 视频或图像路径")
    p_conv.add_argument("-o", "--out", required=True, help="输出母版路径（视频为文件，EXR/DPX 序列为目录或静帧路径）")
    _add_convert_option_groups(p_conv)
    p_conv.set_defaults(func=_cmd_convert)

    # batch
    p_bat = sub.add_parser(
        "batch",
        help="批量处理整个目录的 AI 视频或静帧并生成工业母版与汇总报告",
        description="扫描输入目录中的全部视频/图像文件，统一应用指定的 DI 精修与 ACES 2.1 转换参数批量输出。",
        epilog=(
            "示例:\n"
            "  jioru-ai2di batch ./ai_clips/ -o ./di_masters/ --preset dwg-di --codec prores4444 --deflicker --hw-encode\n"
            "  jioru-ai2di batch ./stills/ -o ./print_tiff/ --glob '*.png' --input-profile srgb --preset adobe-rgb --codec tiff16\n"
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_bat.add_argument("input_dir", help="输入素材文件夹路径")
    p_bat.add_argument("-o", "--out-dir", required=True, help="输出母版目标文件夹路径")
    p_bat.add_argument("--glob", default=None, help="自定义文件匹配模式（如 '*.mp4' 或 'shot_*.png'）")
    p_bat.add_argument("--skip-existing", action="store_true", help="跳过输出目录中已存在的目标文件（断点续跑）")
    p_bat.add_argument("--continue-on-error", action="store_true", help="单个文件失败时继续处理后续文件")
    _add_convert_option_groups(p_bat)
    p_bat.set_defaults(func=_cmd_batch)

    # benchmark
    p_bm = sub.add_parser(
        "benchmark",
        help="对比本机 CPU (NumPy) vs Apple Metal GPU 纯计算内核性能加速比",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_bm.add_argument("--width", type=int, default=1280, help="测试分辨率宽（默认 1280）")
    p_bm.add_argument("--height", type=int, default=720, help="测试分辨率高（默认 720）")
    p_bm.add_argument("--frames", type=int, default=24, help="GPU 测试帧数（默认 24）")
    p_bm.add_argument("--input-profile", default="rec709", choices=list(INPUT_PROFILES.keys()))
    p_bm.add_argument("--preset", default="dwg-di", choices=list(TARGET_PRESETS.keys()))
    p_bm.add_argument("--tone-map", default="rational", choices=["rational", "aces21"])
    p_bm.add_argument("--gamut-compress", default=None, choices=["aces21", "aces13", "rational", "none"])
    p_bm.add_argument("--deflicker", action="store_true", help="包含 TV-L1 代理光流 + 时域 NLM 去闪烁基准")
    p_bm.add_argument("--json", action="store_true")
    p_bm.set_defaults(func=_cmd_benchmark)

    # lut
    p_lut = sub.add_parser(
        "lut",
        help="独立生成正向（AI->DI）或监看还原（DI->Display）3D .cube LUT",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_lut.add_argument("--input-profile", default="rec709", choices=list(INPUT_PROFILES.keys()))
    p_lut.add_argument("--preset", default="arri-logc4", choices=list(TARGET_PRESETS.keys()))
    p_lut.add_argument("--direction", default="restore", choices=["restore", "forward"], help="restore=DI->Display 监看还原 LUT；forward=Display->DI 转换 LUT")
    p_lut.add_argument("--rolloff", default="aces_roll_white", choices=["aces_roll_white", "soft_knee", "none"])
    p_lut.add_argument("--tone-map", default="rational", choices=["rational", "aces21"])
    p_lut.add_argument("--sat-preserve", type=float, default=0.5, help="rational 色调映射高光保色相混合比例（默认 0.5）")
    p_lut.add_argument("--src-max-nits", type=float, default=None)
    p_lut.add_argument("--gamut-compress", default=None, choices=["aces21", "aces13", "rational", "none"])
    p_lut.add_argument("--cat", default="BRADFORD", choices=["BRADFORD", "BRADFORD_NONLINEAR", "CAT02", "CAT16", "VON_KRIES", "SHARP", "CMCCAT2000", "BIANCO2010", "XYZ_SCALING"])
    p_lut.add_argument("--size", type=int, default=65, help=".cube 3D LUT 网格尺寸（默认 65，工业级相机 Log 暗部高精度标准；可选 33）")
    p_lut.add_argument("-o", "--out", required=True, help="输出 .cube 文件路径")
    p_lut.add_argument("--json", action="store_true")
    p_lut.set_defaults(func=_cmd_lut)

    # verify-lut
    p_vl = sub.add_parser(
        "verify-lut",
        help="校验 .cube 3D LUT 完整性、范围与灰轴单调性",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_vl.add_argument("lut", help=".cube LUT 路径")
    p_vl.add_argument("--json", action="store_true")
    p_vl.set_defaults(func=_cmd_verify_lut)

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except Exception as exc:
        if getattr(args, "json", False):
            _print_json({"ok": False, "error": str(exc)})
        else:
            print(f"[错误] {exc}", file=sys.stderr)
        return 1
