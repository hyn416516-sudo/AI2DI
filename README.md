# JIORU AI-to-DI (`jioru-ai2di`)

**Industrial-Grade Pre-DI Sanitization & Cinema Color Pipeline CLI for AI-Generated Video & Stills**  
**面向商业电影 DI 调色、VFX 合成与 HDR 交付的 AI 生成素材工业级预处理 CLI**

[English](#english) · [简体中文](#简体中文) · [Full Chinese Manual / 完整中文手册](./docs/MANUAL.md) · [AI Agent Skill](./SKILL.md)

> **More related research / 更多相关研究**：[jioru.com](https://jioru.com)  
> **Contact / 欢迎联系**：[cto@jioru.com](mailto:cto@jioru.com)

---

## English

Convert consumer AI-generated videos and stills (8-bit 4:2:0 MP4, 8/16-bit PNG/TIFF, EXR, DPX, WebP from generators such as Sora, Veo, Kling, Wan, Runway, Muse, etc.) through a **100% local, offline, deterministic, hallucination-free signal finishing and color-science pipeline** built on **open international cinema standards (ASWF ACES 2.1 / CIE / ITU-R / SMPTE)** into 10/12/16-bit grading-ready intermediate masters (ARRI, RED, Sony, Apple Log 2, DaVinci Wide Gamut, ACES), natively accelerated by **Apple Silicon Metal GPU (100×–120×)** and **Apple VideoToolbox hardware ProRes**.

### Core Features

- **100% Local Offline, Zero Cloud Cost, Zero Uploads**: Makes no network requests and never uploads unreleased commercial footage.
- **Pre-DI Signal Sanitization for AI Video & 16-bit Stills**:
  - **True 4:2:0 → 4:4:4 WGIF & 3×3 Color-Guided (`guided_rgb`) Chroma Reconstruction**: Reads raw un-upsampled Y/Cb/Cr planes directly to suppress chroma bleeding, isoluminant red/blue fringing, and keying stair-stepping.
  - **Shadow-Protected Multi-Radius Symmetric 4-Point Debanding**: Breaks up 8-bit banding in skies and gradients with shared `(dx, dy)` spatial offsets while narrowing smoothing thresholds (`0.25×` floor for `I < 0.12`) to protect subtle dark jawlines and fabric folds without color blotches.
  - **3-Level Pyramid Bidirectional TV-L1 Optical Flow + Occlusion-Aware Shadow-Protected Temporal NLM Deflicker (`--deflicker`)**: Tracks fast large-displacement motion (`60p → 120p → 240p`), suppresses occlusion ghosting via `3×3` patch SAD and forward/backward consistency, and protects dark contours across frames.
  - **Optional CBM3D Denoising (`--bm3d-sigma`, Metal GPU + CPU) & Clipped Highlight Reconstruction (`--highlight-reconstruct`)**: Shared-luma block matching with highlight texture protection (`Y > 0.4`), plus single-channel clipped highlight gradient recovery.
  - **Single-Pass Blue-Noise TPDF Dithering & Direct TV-Range YCbCr Output**: Eliminates `swscale` double-quantization beat patterns, applies ITU-R `[1, 2, 1]/4` co-sited anti-alias chroma downsampling, and injects binary QuickTime/ISOBMFF `colr`, `gama`, `mdcv`, and measured `clli` boxes directly into `.mov` / `.mp4` (with `;` drop-frame timecode & true 16-bit PNG/TIFF/EXR input support).
- **Native ACES 2.1 & ITU-R BT.2100 Open Standard Support**:
  - **Single-Pass CAM16 `JMh` Lightness-Axis SSTS + Focal Gamut Compression (`--tone-map aces21`)** and **Hue-Preserving Invertible Rational DRT (`--tone-map rational --sat-preserve`)** with superwhite pole guards for strict CPU/Metal parity.
  - Automatic zero-shift gamut-compression bypass on subset SDR→SDR transforms (`srgb → adobe-rgb`, `rec709 → p3-d65`), lossless superwhite/negative-toe preservation for camera Log/HDR inputs, reversible ITU-R BT.2100 HLG system OOTF, and normalized `[0, 1]` `STOPS` encoding.
  - Includes **Apple Wide Gamut / Apple Log 2 (`apple-log2`)**, `BRADFORD_NONLINEAR` CAT, `JzAzBz`-estimated `--auto-cdl` sidecars, XML-escaped `.cdl`/`.amf`, and automatic **ACES 2.1 AMF v2.0 (`.amf`)** sidecars.
- **23 Presets × 25 Gamuts × 33 Transfer Curves × 12 Codecs (100% Native on Metal GPU & CPU)**:
  - Broadcast SDR (Rec.709 / Rec.709-A / BT.2020 / Display P3 / DCI-P3), 16-bit Print/Photo (Adobe RGB / ProPhoto RGB), HDR (HDR10 1000/4000 nit PQ / P3 PQ / BT.2100 HLG), major cinema camera Logs, and linear ACEScg / ACES 2065-1 OpenEXR.
- **Apple Silicon Metal GPU 100×+ Native Acceleration**:
  - Strict `float32` imaging precision, precompiled `.metallib` disk cache, zero-copy `readinto` unified-memory ingest, on-chip SRAM 2D fused box filters, Function-Constant specialized Mega-Kernels, on-chip `threadgroup` full-frame `MaxCLL`/`MaxFALL` reduction, and `MetalContextPool` reuse across `batch` runs.
  - Optional `--hw-encode` routes directly to Apple Silicon's dedicated ProRes hardware media engine; seamlessly falls back to NumPy CPU on Linux, Intel Macs, or headless environments.

### Apple M4 Benchmarks

| Benchmark Scenario | NumPy CPU | Apple M4 Metal GPU | Speedup |
| :--- | ---: | ---: | ---: |
| 720p Standard Full Pipeline (WGIF + Deband + Color + 12-bit Dither) | 399.73 ms/frame (2.5 fps) | **3.99 ms/frame (250.8 fps)** | **100.3×** |
| 720p with `--deflicker` (+ Bidirectional Optical Flow + Temporal NLM) | 690.30 ms/frame (1.5 fps) | **6.56 ms/frame (152.4 fps)** | **105.2×** |
| 720p **ACES 2.1 Full** (JMh Gamut Compress + SSTS + `--deflicker`) | 808.84 ms/frame (1.2 fps) | **6.76 ms/frame (147.9 fps)** | **119.6×** |
| 1080p with `--deflicker` Full Pipeline | 1448.22 ms/frame (0.7 fps) | **13.51 ms/frame (74.0 fps)** | **107.2×** |
| **240-Frame Real Video End-to-End** (Decode + Deflicker + 12-bit ProRes 4444 XQ + Audio + LUT/CDL/Passport) | 178.0 s (1.35 fps) | **2.99 s (80.4 fps)** (with `--hw-encode`) | **59.5× E2E** |

### Architecture

```mermaid
flowchart LR
    In["AI 8-bit 4:2:0 Video / Stills"] --> Inspect["inspect Signal Diagnostics"]
    In --> Decode["FFmpeg Raw Plane Reader"]
    Decode --> GPU{"Apple Metal GPU (--backend auto)"}
    GPU -- "Apple Silicon" --> Metal["kernels.metal + metal_engine.mm (On-Demand Cached Build)\nWGIF -> Deband -> TV-L1 Flow NLM -> ACES 2.1 -> Blue-Noise Dither"]
    GPU -- "Auto Fallback" --> CPU["NumPy / SciPy Float Pipeline"]
    Metal --> Enc["Master Encoders\nProRes 4444/XQ (VideoToolbox) / DNxHR / HEVC10 / EXR16f / DPX / TIFF16"]
    CPU --> Enc
    Enc --> Sidecar["Delivery Sidecars\n.cube Viewing LUT + .cdl + .amf + _passport.json"]
```

### Quick Start (30 Seconds)

Prerequisites: Python 3.9+ (`numpy`, `scipy`, `Pillow`) and system `ffmpeg` / `ffprobe` (macOS: `brew install ffmpeg`). To enable Metal GPU acceleration on Apple Silicon macOS, install Xcode Command Line Tools (`xcode-select --install`); the native library compiles automatically from source on first run and caches to your user cache directory.

```bash
# 1. Editable local install (registers the jioru-ai2di CLI)
pip install -e .

# Or run directly without installing:
python3 -m jioru_ai2di --help

# 2. Check environment, FFmpeg codecs & Metal GPU status
jioru-ai2di doctor

# 3. Inspect AI footage signal health (triplet burst flicker & bit-depth audit)
jioru-ai2di inspect ./ai_shot.mp4

# 4. Convert a single clip to 12-bit ProRes 4444 XQ DaVinci Wide Gamut master
jioru-ai2di convert ./ai_shot.mp4 \
  --preset dwg-di --codec prores4444xq --deflicker --auto-cdl --hw-encode \
  -o ./masters/ai_shot_dwg.mov

# 5. Batch-sanitize an entire folder of AI clips
jioru-ai2di batch ./ai_raw_clips/ -o ./di_masters/ \
  --preset dwg-di --codec prores4444 --deflicker --hw-encode --skip-existing
```

### CLI Reference (9 Subcommands)

| Category | Command | Description |
| :--- | :--- | :--- |
| **Environment & Reference** | `jioru-ai2di doctor [--json]` | Check Python dependencies, FFmpeg encoders, Metal GPU & VideoToolbox ProRes |
| | `jioru-ai2di presets [--json]` | List all 15 input profiles / 23 presets / 25 gamuts / 33 curves / 12 codecs |
| | `jioru-ai2di guide [topic]` | Built-in CLI handbook (`quickstart` / `workflows` / `davinci` / `presets` / `hdr` / `metal`) |
| **Inspect & Convert** | `jioru-ai2di inspect <file> [--json]` | Signal audit (bit depth, 4:2:0, NCLC, clipping, shadow crush, banding, flicker & recommendation) |
| | `jioru-ai2di convert <in> -o <out>` | Full-featured single-file video/still conversion with 6 parameter groups & `--json` |
| | `jioru-ai2di batch <in_dir> -o <out_dir>` | Batch folder ingest (`--glob`, `--skip-existing`, `--continue-on-error`) |
| **LUT & Benchmark** | `jioru-ai2di lut --preset <id> -o <out.cube>` | Standalone forward or viewing-restore 3D `.cube` LUT generation |
| | `jioru-ai2di verify-lut <file.cube>` | Validate `.cube` LUT range, NaN safety & neutral-axis monotonicity |
| | `jioru-ai2di benchmark [--deflicker]` | Benchmark local NumPy CPU vs Apple Metal GPU pure compute speedup |

### Common Recipes

```bash
# A. DaVinci Wide Gamut / Intermediate (12-bit 4:4:4 + deflicker + hardware ProRes)
jioru-ai2di convert shot.mp4 --preset dwg-di --codec prores4444xq --deflicker --hw-encode -o shot_dwg.mov

# B. Match Live-Action Cinema Cameras (ARRI LogC4 / Sony S-Log3 / Apple Log 2)
jioru-ai2di convert shot.mp4 --preset arri-logc4 --codec prores4444 --hw-encode -o shot_logc4.mov
jioru-ai2di convert shot.mp4 --preset apple-log2 --codec prores4444 --hw-encode -o shot_applelog2.mov

# C. Native ACES 2.1 Workflow (DaVinci Resolve 20 / Nuke 16, auto-generates .amf)
jioru-ai2di convert shot.mp4 --preset acescct-prores --tone-map aces21 --hw-encode -o shot_acescct.mov
jioru-ai2di convert shot.mp4 --preset acescg-exr --tone-map aces21 -o ./exr_acescg/

# D. HDR10 (1000 nit PQ) & BT.2100 HLG Delivery (auto MaxCLL/MaxFALL + ST 2086 metadata)
jioru-ai2di convert shot.mp4 --preset hdr10-pq --codec hevc10 -o shot_hdr10.mp4
jioru-ai2di convert shot.mp4 --preset bt2020-hlg --codec prores422hq --hw-encode -o shot_hlg.mov

# E. Broadcast Rec.709 (1-1-1) & macOS QuickTime Consistent Master (Rec.709-A)
jioru-ai2di convert shot.mp4 --preset rec709 --codec prores422hq --hw-encode -o shot_rec709.mov
jioru-ai2di convert shot.mp4 --preset rec709-a --codec prores422hq --hw-encode -o shot_rec709a.mov

# F. 16-bit Lossless Wide-Gamut Print / Photography Stills (Photoshop / Lightroom)
jioru-ai2di convert still.png --input-profile srgb --preset adobe-rgb --codec tiff16 -o still_adobergb.tif

# G. Arbitrary 25 Gamuts × 33 Transfer Curves Override
jioru-ai2di convert shot.mp4 --target-gamut P3_D65 --target-transfer GAMMA_22 --codec prores4444 -o shot_p3.mov
```

### Default Parameters

Behavior when running `jioru-ai2di convert input.mp4 -o output.mov`:

| Option | Default | Notes |
| :--- | :--- | :--- |
| `--input-profile` | `rec709` | ITU-R BT.709 Scene OETF (with linear toe to preserve shadow detail) |
| `--preset` | `arri-logc4` | Defaults to 12-bit ProRes 4444; use `--preset dwg-di` for general grading |
| `--backend` / `--hw-encode` | `auto` / `False` | Auto-uses Metal GPU on Apple Silicon; add `--hw-encode` for hardware ProRes |
| `--chroma-mode` | `auto` (`wgif`) | Automatically enables WGIF for 4:2:0 sources; optional `guided_rgb` for 3×3 color-guided edge de-fringing |
| `--deband-mode` | `multi_radius` | Shadow-protected (`0.25×` floor for `I < 0.12`) shared-offset 3-radius symmetric 4-point debanding |
| `--deflicker` | `False` | Enable 3-level pyramid TV-L1 flow + occlusion-aware shadow-protected temporal NLM when flicker is detected |
| `--tone-map` / `--sat-preserve` | `rational` / `0.5` | Hue-preserving invertible rational DRT; optional `--tone-map aces21` (single-pass CAM16 JMh SSTS) |
| `--gamut-compress` | `aces21` (auto `none` on subset SDR) | ACES 2.1 JMh hue-preserving gamut compression; automatically bypassed on subset SDR→SDR for zero color shift |
| `--rolloff` | `aces_roll_white` | Automatically `none` for SDR→SDR to preserve 1:1 fidelity |
| Dither & Sidecars | Single-pass Blue-Noise TPDF + LUT/CDL/Passport | Direct TV-range YCbCr dither, optional `--auto-cdl` (`JzAzBz`), auto `.amf` for ACES presets & `--tone-map aces21` |

### Security, Compliance, Testing & Contact

- **Pure Local Deterministic Pipeline**: Zero networking, zero external APIs, zero generative hallucination; all transforms are strictly implemented from published open standards and peer-reviewed papers.
- **Third-Party Trademarks & Open Standards**: All supported color spaces, transfer curves, and container formats are implemented for interoperability based on open international standards and publicly published manufacturer white papers. All trademarks belong to their respective owners; this project has no affiliation with or endorsement from those vendors. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
- **License & Governance**: Released under the [MIT License](./LICENSE). See [SECURITY.md](./SECURITY.md) and [CONTRIBUTING.md](./CONTRIBUTING.md).
- **Research & Contact**: More related research is published at **[jioru.com](https://jioru.com)**. For technical collaboration, research inquiries, or commercial workflow questions, feel free to reach out at **[cto@jioru.com](mailto:cto@jioru.com)**.

```bash
# Run the full automated unit test suite (21 tests: 8 regression locks, ACES 2.1, binary container atoms, CPU/Metal equivalence)
python3 -m unittest discover -s tests -v
```

---

## 简体中文

将消费级 AI 生成视频与静帧（如 Sora / Veo / Kling / Wan / Runway / Muse 导出的 8-bit 4:2:0 MP4、8/16-bit PNG/TIFF、EXR、DPX、WebP），经由 **100% 纯本地离线、确定性、零画面幻觉、基于公开国际电影标准（ASWF ACES 2.1 / CIE / ITU-R / SMPTE）** 的信号精修与色彩科学管线，一键转化为可与 ARRI / RED / Sony / Apple Log 2 / ACES 实拍无缝混剪的 10/12/16-bit 专业中间母版，并原生支持 **Apple Silicon Metal GPU 100×~120× 加速** 与 **VideoToolbox 硬件 ProRes 编码**。

> 完整使用手册请见 [docs/MANUAL.md](./docs/MANUAL.md) · AI Agent 技能规范请见 [SKILL.md](./SKILL.md)  
> 更多相关研究在 **[jioru.com](https://jioru.com)**，欢迎联系 **[cto@jioru.com](mailto:cto@jioru.com)**。

### 核心特性

- **100% 本地离线、零费用、零云端上传**：不发起任何网络请求，不消耗云端 API 额度，保护商业项目未公开素材机密。
- **面向 AI 视频与高色深静帧的入库前信号清洗（Pre-DI Sanitization）**：
  - **真 4:2:0 → 4:4:4 WGIF 与 `guided_rgb` 三通道协方差引导色度重建**：直读未上采样原始 Y/Cb/Cr 平面，消除彩边渗色、等亮度红蓝边缘串色与抠像锯齿；
  - **暗部自适应轮廓保护 + 跨通道共享偏移三半径去色带**：打散天空/墙面 8-bit 断层，在 `I < 0.12` 暗部自动收窄门限至最低 `0.25×`，保住人物下颌线与黑衣褶皱且无伪彩斑；
  - **三层金字塔双向 TV-L1 光流 + 遮挡感知暗部保护时域 NLM 去闪烁（`--deflicker`）**：`60p → 120p → 240p` 大位移追踪 + `3×3` Patch SAD + 前后向闭环遮挡抑制 + 暗部同步锁边；
  - **支持 Metal/CPU 双端 `CBM3D` 协同去噪（`--bm3d-sigma`）与单通道过曝高光梯度重建（`--highlight-reconstruct`）**；
  - **直通 TV Range YCbCr 单次蓝噪声 TPDF 抖动 + 二进制 `gama` / `mdcv` / 实测 `clli` 盒子注入**：消除二次量化拍频，兼容 `;` 丢帧时间码与真 16-bit PNG/TIFF/EXR 输入。
- **全面对齐 ACES 2.1 与 ITU-R BT.2100 国际标准**：
  - 支持双色调映射引擎：`--tone-map rational`（默认，支持 `--sat-preserve` 可逆保色相高光去饱和与超白极点安全锚定）与 `--tone-map aces21`（单遍 Hellwig CAM16 `JMh` 明度轴 $J$ SSTS 阶调 + 焦点射线色域压缩）；
  - 子集色域 SDR→SDR（如 `srgb → adobe-rgb`、`rec709 → p3-d65`）自动跳过色域压缩实现零偏色，相机 Log/HDR 保留完整超白与负线性趾部，补齐可逆 BT.2100 HLG 系统 OOTF、`BRADFORD_NONLINEAR` 与基于 `JzAzBz` 的 `--auto-cdl` 智能一级底偏测算；
  - 内置 **Apple Wide Gamut / Apple Log 2（`apple-log2`）** 预设与标准 XML 转义 **AMF v2.0（`.amf`）** 元数据 Sidecar。
- **全能覆盖 23 套预设 × 25 色域 × 33 曲线 × 12 封装（Metal GPU & CPU 100% 原生全覆盖）**：
  - 广电 SDR（Rec.709 / Rec.709-A / BT.2020 / Display P3 / DCI-P3）、平面印刷 16-bit（Adobe RGB / ProPhoto RGB）、HDR（HDR10 1000/4000 nit PQ / P3 PQ / BT.2100 HLG）、各大摄影机 Log 与 ACEScg / ACES 2065-1 EXR。
- **Apple Silicon Metal GPU 100×+ 原生加速**：
  - 严守 `float32` 主画质精度、预编译 `.metallib` 磁盘缓存、零拷贝 `readinto` 统一内存读取、片上 SRAM 2D 融合盒滤波、Function Constant 特化 Mega-Kernel、片上 `threadgroup` 全帧 `MaxCLL`/`MaxFALL` 归约与 `batch` 跨任务 `MetalContextPool` 复用；
  - 可选 `--hw-encode` 直通 Apple Silicon 独立 ProRes 硬件媒体引擎，无 GPU 环境自动平滑回退 NumPy CPU。

### Apple M4 实测性能

| 测试场景 | NumPy CPU | Apple M4 Metal GPU | 加速比 |
| :--- | ---: | ---: | ---: |
| 720p 标准全功能（WGIF + 去色带 + 色彩变换 + 12-bit 抖动） | 399.73 ms/帧 (2.5 fps) | **3.99 ms/帧 (250.8 fps)** | **100.3×** |
| 720p 含 `--deflicker`（+ 双向光流 + 时域 NLM） | 690.30 ms/帧 (1.5 fps) | **6.56 ms/帧 (152.4 fps)** | **105.2×** |
| 720p **ACES 2.1 全功能**（JMh 色域压缩 + SSTS + `--deflicker`） | 808.84 ms/帧 (1.2 fps) | **6.76 ms/帧 (147.9 fps)** | **119.6×** |
| 1080p 含 `--deflicker` 全功能 | 1448.22 ms/帧 (0.7 fps) | **13.51 ms/帧 (74.0 fps)** | **107.2×** |
| **240 帧真实视频端到端**（解码 + 光流去闪烁 + 12-bit ProRes 4444 XQ + 音频 + LUT/CDL/护照） | 178.0 秒 (1.35 fps) | **2.99 秒 (80.4 fps)**（含 `--hw-encode`） | **59.5× 端到端** |

### 架构总览

```mermaid
flowchart LR
    In["AI 8-bit 4:2:0 视频 / 静帧"] --> Inspect["inspect 信号体检"]
    In --> Decode["FFmpeg 原始平面直读"]
    Decode --> GPU{"Apple Metal GPU (--backend auto)"}
    GPU -- "Apple Silicon" --> Metal["kernels.metal + metal_engine.mm (首次运行按需编译缓存)\nWGIF -> 去色带 -> TV-L1光流NLM -> ACES 2.1 -> 蓝噪声抖动"]
    GPU -- "自动回退" --> CPU["NumPy / SciPy 浮点管线"]
    Metal --> Enc["专业封装\nProRes 4444/XQ (VideoToolbox) / DNxHR / HEVC10 / EXR16f / DPX / TIFF16"]
    CPU --> Enc
    Enc --> Sidecar["自动交付四件套\n.cube 还原LUT + .cdl + .amf + _passport.json"]
```

### 快速安装与上手（30 秒）

前置要求：Python 3.9+（`numpy`、`scipy`、`Pillow`）与系统 `ffmpeg` / `ffprobe`（macOS：`brew install ffmpeg`）。在 Apple Silicon macOS 上启用 Metal GPU 加速需已安装 Xcode Command Line Tools（`xcode-select --install`），首次运行时将自动从源码即时编译并缓存至用户缓存目录。

```bash
# 1. 本地安装（注册 jioru-ai2di 命令）
pip install -e .

# 或免安装直接运行：
python3 -m jioru_ai2di --help

# 2. 环境与硬件加速自检
jioru-ai2di doctor

# 3. 对 AI 素材做信号体检（含 16 帧突发闪烁与位深审计）
jioru-ai2di inspect ./ai_shot.mp4

# 4. 单条转换为 12-bit ProRes 4444 XQ 达芬奇通用母版（全功能 + 智能 CDL + Metal + 硬件 ProRes）
jioru-ai2di convert ./ai_shot.mp4 \
  --preset dwg-di --codec prores4444xq --deflicker --auto-cdl --hw-encode \
  -o ./masters/ai_shot_dwg.mov

# 5. 批量清洗整个文件夹的 AI 视频
jioru-ai2di batch ./ai_raw_clips/ -o ./di_masters/ \
  --preset dwg-di --codec prores4444 --deflicker --hw-encode --skip-existing
```

### CLI 完整调用菜单（9 大子命令）

| 分类 | 命令 | 说明 |
| :--- | :--- | :--- |
| **环境与查阅** | `jioru-ai2di doctor [--json]` | 自检 Python 依赖、FFmpeg、Apple Metal GPU 与 VideoToolbox 硬件 ProRes |
| | `jioru-ai2di presets [--json]` | 查看 15 输入配置 / 23 目标预设 / 25 色域 / 33 曲线 / 12 编码器 |
| | `jioru-ai2di guide [topic]` | 终端内置速查手册（`quickstart` / `workflows` / `davinci` / `presets` / `hdr` / `metal`） |
| **体检与转换** | `jioru-ai2di inspect <file> [--json]` | 信号体检（位深、4:2:0、NCLC、裁切、黑位压死、色带、闪烁与推荐参数） |
| | `jioru-ai2di convert <in> -o <out>` | 单条视频/静帧全功能转换（支持 6 大参数分组与 `--json`） |
| | `jioru-ai2di batch <in_dir> -o <out_dir>` | 批量清洗转换整个文件夹（支持 `--glob`、`--skip-existing`、`--continue-on-error`） |
| **LUT 与基准** | `jioru-ai2di lut --preset <id> -o <out.cube>` | 独立生成正向转换或监看还原 3D `.cube` LUT |
| | `jioru-ai2di verify-lut <file.cube>` | 校验 `.cube` LUT 数值范围、NaN 与中性灰轴单调性 |
| | `jioru-ai2di benchmark [--deflicker]` | 本机实测 CPU vs Apple Metal GPU 纯计算加速比 |

### 高频实战配方

```bash
# A. 进达芬奇通用广色域调色（12-bit 4:4:4 DWG/DI + 光流去闪烁 + 硬件编码）
jioru-ai2di convert shot.mp4 --preset dwg-di --codec prores4444xq --deflicker --hw-encode -o shot_dwg.mov

# B. 与实拍摄影机混剪（ARRI LogC4 / Sony S-Log3 / Apple Log 2）
jioru-ai2di convert shot.mp4 --preset arri-logc4 --codec prores4444 --hw-encode -o shot_logc4.mov
jioru-ai2di convert shot.mp4 --preset apple-log2 --codec prores4444 --hw-encode -o shot_applelog2.mov

# C. 原生 ACES 2.1 工作流（DaVinci Resolve 20 / Nuke 16，自动输出 .amf）
jioru-ai2di convert shot.mp4 --preset acescct-prores --tone-map aces21 --hw-encode -o shot_acescct.mov
jioru-ai2di convert shot.mp4 --preset acescg-exr --tone-map aces21 -o ./exr_acescg/

# D. HDR10 (1000 nit PQ) 与 BT.2100 HLG 交付（自动统计 MaxCLL/MaxFALL 并写 ST 2086 元数据）
jioru-ai2di convert shot.mp4 --preset hdr10-pq --codec hevc10 -o shot_hdr10.mp4
jioru-ai2di convert shot.mp4 --preset bt2020-hlg --codec prores422hq --hw-encode -o shot_hlg.mov

# E. 广电 Rec.709 (1-1-1) / macOS QuickTime 一致性母版 (Rec.709-A)
jioru-ai2di convert shot.mp4 --preset rec709 --codec prores422hq --hw-encode -o shot_rec709.mov
jioru-ai2di convert shot.mp4 --preset rec709-a --codec prores422hq --hw-encode -o shot_rec709a.mov

# F. 平面/剧照/印刷 16-bit 无损广色域母版（Photoshop / Lightroom）
jioru-ai2di convert still.png --input-profile srgb --preset adobe-rgb --codec tiff16 -o still_adobergb.tif

# G. 任意自由组合 25 色域 × 33 传递函数
jioru-ai2di convert shot.mp4 --target-gamut P3_D65 --target-transfer GAMMA_22 --codec prores4444 -o shot_p3.mov
```

### 默认参数速览

仅执行 `jioru-ai2di convert input.mp4 -o output.mov` 时的默认行为：

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `--input-profile` | `rec709` | ITU-R BT.709 Scene OETF（含暗部线性趾部，保护暗部细节） |
| `--preset` | `arri-logc4` | 默认 12-bit ProRes 4444；通用调色推荐 `--preset dwg-di` |
| `--backend` / `--hw-encode` | `auto` / `False` | Apple Silicon 自动用 Metal GPU；追加 `--hw-encode` 启用硬件 ProRes |
| `--chroma-mode` | `auto` (`wgif`) | 4:2:0 自动启用 WGIF；可选 `guided_rgb` 三通道协方差引导消除等亮度红蓝串色 |
| `--deband-mode` | `multi_radius` | 暗部自适应保护（`I < 0.12` 最低 `0.25×`）+ 跨通道共享偏移三半径去色带 |
| `--deflicker` | `False` | 闪烁明显时开启三层金字塔双向 TV-L1 光流 + 遮挡感知暗部保护时域 NLM |
| `--tone-map` / `--sat-preserve` | `rational` / `0.5` | 可逆保色相有理 DRT；可选 `--tone-map aces21`（单遍 CAM16 JMh SSTS） |
| `--gamut-compress` | `aces21`（子集 SDR 自动 `none`） | ACES 2.1 JMh 感知等色相色域压缩；子集 SDR→SDR 自动跳过实现零偏色 |
| `--rolloff` | `aces_roll_white` | SDR→SDR 自动为 `none` 保持 1:1 忠实度 |
| 抖动与 Sidecar | 单次蓝噪声 TPDF + LUT/CDL/护照 | 直通 TV Range YCbCr 抖动，可选 `--auto-cdl`（`JzAzBz`），ACES 自动输出 `.amf` |

### 安全、合规、测试与联系

- **纯本地确定性管线**：无联网行为、无外部 API 调用、无随机生成模型，所有变换严格基于公开国际标准与同行评审论文。
- **第三方商标、公开标准与许可说明**：本工具支持的各类色彩空间与编码定义（Rec.709、BT.2020、Display P3、Adobe RGB、ProPhoto RGB、ARRI LogC3/C4、Sony S-Log3、RED Log3G10、Canon Log 2、Apple Log / Log 2、DaVinci Wide Gamut / Intermediate、ASWF ACES 2.1、ASC CDL、OpenEXR、SMPTE DPX 等）均依据国际公开标准与厂商公开发布的技术白皮书实现互操作；相关商标分属各自权利人，本项目与上述厂商无隶属或官方背书关系。详细标准出处与外部工具（FFmpeg 等）边界请见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
- **开源协议**：本项目采用 [MIT License](./LICENSE) 开源；安全披露请见 [SECURITY.md](./SECURITY.md)，贡献指引请见 [CONTRIBUTING.md](./CONTRIBUTING.md)。
- **更多研究与联系**：更多相关研究在 **[jioru.com](https://jioru.com)**，欢迎联系 **[cto@jioru.com](mailto:cto@jioru.com)**。

```bash
# 运行全套自动化单元测试（21 项测试：8 大刚性保护红线锁、ACES 2.1、二进制容器原子校验与 CPU/Metal 等价）
python3 -m unittest discover -s tests -v
```
