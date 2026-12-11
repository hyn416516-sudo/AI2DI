---
name: jioru-ai2di
description: Use when checking environment readiness, inspecting, or converting/batch-converting AI-generated videos/images (8-bit 4:2:0 MP4/PNG/WebP) into professional film DI, HDR10/HLG, or 16-bit print masters (12-bit ProRes 4444/XQ, 10-bit ProRes 422 HQ, DNxHR, HEVC Main10, 16f OpenEXR, SMPTE DPX 2.0, 16-bit TIFF/PNG) using WGIF chroma reconstruction, shadow-protected multi-radius debanding, optical-flow deflicker, ACES 2.1 JMh gamut compression and SSTS tone mapping, Apple Metal GPU acceleration, and companion .cube LUT / ASC CDL / ACES 2.1 AMF / JSON Color Passport.
---

# JIORU AI-to-DI Agent Skill (`jioru-ai2di` v0.2.0)

## 适用场景

当用户需要把 AI 生成的单个或多个视频/静帧（如 Sora / Veo / Kling / Wan / Runway / Muse 输出的 8-bit Rec.709/sRGB 素材）清洗、体检并标准化转化为可进入 DaVinci Resolve、Nuke、Premiere、Photoshop 等专业后期管线的可调色母版时，使用本工具。

## 标准调用流程（始终优先加 `--json`）

1. **可选：先查环境与 GPU 加速状态**：
   ```bash
   python3 -m jioru_ai2di doctor --json
   ```
   根据 `acceleration.recommended_flags` 决定是否追加 `--hw-encode`。

2. **信号体检**：
   ```bash
   python3 -m jioru_ai2di inspect <input_file> --json
   ```
   检查 `warnings` 与 `recommended_pipeline`，向用户说明位深、4:2:0 子采样、NCLC 缺失、高光裁切率、黑位压死率、色带指数与帧间闪烁度。

3. **查询可用目标预设（23 套预设 / 25 色域 / 33 曲线 / 12 编码器）**：
   ```bash
   python3 -m jioru_ai2di presets --json
   ```
   推荐目标映射：
   - 达芬奇通用广色域调色：`--preset dwg-di --codec prores4444xq`（或 `prores4444`）
   - 实拍摄影机混剪：`--preset arri-logc4` / `arri-logc3` / `sony-slog3` / `red-log3g10` / `canon-clog2` / `bmd-gen5` / `apple-log` / `apple-log2`
   - 原生 ACES 2.1 工作流：`--preset acescct-prores --tone-map aces21` 或 `--preset acescg-exr --tone-map aces21`（自动产出 `.amf`）
   - 广电/流媒体 HDR：`--preset hdr10-pq --codec hevc10` / `--preset hdr10-pq-4000` / `--preset bt2020-hlg`
   - 广电/显示 SDR：`--preset rec709` / `--preset rec709-a` / `--preset bt2020-sdr` / `--preset p3-d65`
   - 平面印刷 16-bit：`--input-profile srgb --preset adobe-rgb --codec tiff16` / `prophoto-rgb`

4. **单条转换或目录批量入库**：
   ```bash
   # 单条转换
   python3 -m jioru_ai2di convert <input_file> \
     --preset <preset> --codec <codec> --backend auto --hw-encode \
     -o <output_path> --json

   # 整个目录批量清洗入库
   python3 -m jioru_ai2di batch <input_dir> \
     -o <output_dir> --preset <preset> --codec <codec> --backend auto --hw-encode \
     --skip-existing --json
   ```
   - **严禁对 MP4/MOV 视频传 `--input-profile srgb`**（即使容器标记 `iec61966-2-1` 也必须保持默认 `--input-profile rec709` 即 ITU-R BT.709 `y/4.5` 场景线性趾部，防止达芬奇波形暗部黑切成横线；`srgb` 仅用于 PNG/WebP/TIFF 静帧）；
   - 体检提示闪烁明显时追加 `--deflicker`；
   - 默认色域压缩已为 **ACES 2.1 JMh 感知等色相压缩 (`aces21`)**，默认附带 **65³ 高精度 `.cube` 监看还原 LUT**，无需额外指定；
   - 快速试样可追加 `--max-frames 24`；
   - 如需内建帮助，可调用 `guide <quickstart|workflows|davinci|presets|hdr|metal> --json`。

5. **汇报结果**：
   向用户清晰汇报 `pipeline`（计算后端、编码器、耗时、实时 fps）、`verification`（18% 中灰编码与往返误差、帧往返 MAE、色带指数前后对比、HDR MaxCLL/MaxFALL）及产物路径（主母版、65³ `.cube` 还原 LUT、`.cdl`、`.amf`、`_passport.json`）。

## 安全约束

- 100% 纯本地离线运行，绝不联网上传用户素材。
- 严禁覆盖用户原始输入文件，始终输出到独立目标路径或新目录。
