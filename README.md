# JIORU AI-to-DI (`jioru-ai2di`)

**Industrial-Grade Pre-DI Sanitization & Cinema Color Pipeline CLI for AI-Generated Video & Stills**  
**面向商业电影 DI 调色、VFX 合成与 HDR 交付的 AI 生成素材工业级预处理 CLI**

[English](#english) · [简体中文](#简体中文) · [Full Chinese Manual / 完整中文手册](./docs/MANUAL.md) · [AI Agent Skill](./SKILL.md)

> **More related research / 更多相关研究**：[jioru.com](https://jioru.com)  
> **Contact / 欢迎联系**：[cto@jioru.com](mailto:cto@jioru.com)

---

## English

Convert consumer AI-generated videos and stills (8-bit 4:2:0 MP4, PNG, WebP from generators such as Sora, Veo, Kling, Wan, Runway, Muse, etc.) through a **100% local, offline, deterministic, hallucination-free signal finishing and color-science pipeline** built on **open international cinema standards (ASWF ACES 2.1 / CIE / ITU-R / SMPTE)** into 10/12/16-bit grading-ready intermediate masters (ARRI, RED, Sony, Apple Log 2, DaVinci Wide Gamut, ACES), natively accelerated by **Apple Silicon Metal GPU (100×–120×)** and **Apple VideoToolbox hardware ProRes**.

### Core Features

- **100% Local Offline, Zero Cloud Cost, Zero Uploads**: Makes no network requests and never uploads unreleased commercial footage.
- **Pre-DI Signal Sanitization for 8-bit 4:2:0 AI Footage**:
  - **True 4:2:0 → 4:4:4 Weighted Guided Image Filtering (WGIF) Chroma Reconstruction**: Reads raw un-upsampled Y/Cb/Cr planes directly to suppress chroma bleeding and keying stair-stepping.
  - **Shadow-Protected Multi-Radius Symmetric 4-Point Debanding**: Breaks up 8-bit banding in skies and gradients while tightening smoothing thresholds in deep shadows to preserve subtle subject contours.
  - **Bidirectional TV-L1 Proxy Optical Flow + Multi-Hop Temporal NLM Deflicker (`--deflicker`)**: Suppresses frame-to-frame diffusion luminance/chroma flicker and improves effective bit depth in smooth regions.
  - **128×128 Periodic Blue-Noise TPDF Dithering**: Cleanly locks floating-point tonal reconstruction into 10/12-bit delivery containers.
- **Native ACES 2.1 Open Standard Support**:
  - Defaults to **ACES 2.1 Hellwig 2022 / CAM16 `JMh` 360° Hue-Preserving Gamut Compression (`aces21`)**, preventing blue-to-purple skew while remaining analytically invertible.
  - Dual tone-mapping engines: `--tone-map rational` (default, closed-form invertible with zero round-trip drift) and `--tone-map aces21` (ACES 2.1 SSTS single-stage tone scale).
  - Includes **Apple Wide Gamut / Apple Log 2 (`apple-log2`)** preset and automatic **ACES 2.1 AMF v2.0 (`.amf`)** metadata sidecar output.
- **23 Presets × 25 Gamuts × 33 Transfer Curves × 12 Codecs**:
  - Broadcast SDR (Rec.709 / Rec.709-A / BT.2020 / Display P3 / DCI-P3), 16-bit Print/Photo (Adobe RGB / ProPhoto RGB), HDR (HDR10 1000/4000 nit PQ / P3 PQ / BT.2100 HLG), major cinema camera Logs, and linear ACEScg / ACES 2065-1 OpenEXR.
- **Apple Silicon Metal GPU 100×+ Native Acceleration**:
  - On-chip SRAM 2D fused box filters, Function-Constant specialized Mega-Kernels, zero-blit GPU ring pool, and double-buffered async execution.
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

# 3. Inspect AI footage signal health
jioru-ai2di inspect ./ai_shot.mp4

# 4. Convert a single clip to 12-bit ProRes 4444 XQ DaVinci Wide Gamut master
jioru-ai2di convert ./ai_shot.mp4 \
  --preset dwg-di --codec prores4444xq --deflicker --hw-encode \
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
| `--chroma-mode` | `auto` (`wgif`) | Automatically enables WGIF luma-guided chroma reconstruction for 4:2:0 sources |
| `--deband-mode` | `multi_radius` | Shadow-protected 3-radius symmetric 4-point debanding (enabled by default) |
| `--deflicker` | `False` | Enable `--deflicker` when temporal flicker is detected |
| `--tone-map` | `rational` | Analytically invertible rational curve; optional `--tone-map aces21` (ACES 2.1 SSTS) |
| `--gamut-compress` | `aces21` (`none` for `rec709`) | ACES 2.1 JMh hue-preserving gamut compression; optional `aces13` / `rational` / `none` |
| `--rolloff` | `aces_roll_white` | Automatically `none` for SDR→SDR to preserve 1:1 fidelity |
| Dither & Sidecars | Blue-Noise TPDF + LUT/CDL/Passport | Auto-outputs `.amf` for ACES presets and `--tone-map aces21` |

### Security, Compliance, Testing & Contact

- **Pure Local Deterministic Pipeline**: Zero networking, zero external APIs, zero generative hallucination; all transforms are strictly implemented from published open standards and peer-reviewed papers.
- **Third-Party Trademarks & Open Standards**: All supported color spaces, transfer curves, and container formats are implemented for interoperability based on open international standards and publicly published manufacturer white papers. All trademarks belong to their respective owners; this project has no affiliation with or endorsement from those vendors. See [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md).
- **License & Governance**: Released under the [MIT License](./LICENSE). See [SECURITY.md](./SECURITY.md) and [CONTRIBUTING.md](./CONTRIBUTING.md).
- **Research & Contact**: More related research is published at **[jioru.com](https://jioru.com)**. For technical collaboration, research inquiries, or commercial workflow questions, feel free to reach out at **[cto@jioru.com](mailto:cto@jioru.com)**.

```bash
# Run the full automated unit test suite (ACES 2.1, 138 preset round-trips, CPU/Metal GPU equivalence)
python3 -m unittest discover -s tests -v
```

---

## 简体中文

将消费级 AI 生成视频与静帧（如 Sora / Veo / Kling / Wan / Runway / Muse 导出的 8-bit 4:2:0 MP4、PNG、WebP），经由 **100% 纯本地离线、确定性、零画面幻觉、基于公开国际电影标准（ASWF ACES 2.1 / CIE / ITU-R / SMPTE）** 的信号精修与色彩科学管线，一键转化为可与 ARRI / RED / Sony / Apple Log 2 / ACES 实拍无缝混剪的 10/12/16-bit 专业中间母版，并原生支持 **Apple Silicon Metal GPU 100×~120× 加速** 与 **VideoToolbox 硬件 ProRes 编码**。

> 完整使用手册请见 [docs/MANUAL.md](./docs/MANUAL.md) · AI Agent 技能规范请见 [SKILL.md](./SKILL.md)  
> 更多相关研究在 **[jioru.com](https://jioru.com)**，欢迎联系 **[cto@jioru.com](mailto:cto@jioru.com)**。

### 核心特性

- **100% 本地离线、零费用、零云端上传**：不发起任何网络请求，不消耗云端 API 额度，保护商业项目未公开素材机密。
- **面向 8-bit 4:2:0 AI 视频的入库前信号清洗（Pre-DI Sanitization）**：
  - **真 4:2:0 → 4:4:4 亮度引导色度重建（WGIF）**：直读未上采样原始 Y/Cb/Cr 平面，消除彩边渗色与抠像锯齿；
  - **暗部自适应保护 + 三半径对称四点去色带**：打散天空/墙面 8-bit 断层，同时保护极暗部人物轮廓不被抹平；
  - **双向 TV-L1 代理光流 + 多跳时域 NLM 去闪烁（`--deflicker`）**：抑制扩散模型帧间亮度/色度闪烁并提升平滑区域有效位深；
  - **128×128 周期蓝噪声 TPDF 抖动量化**：将浮点重构后的细腻灰阶无损锁入 10/12-bit 工业母版。
- **全面接入最新 ACES 2.1 开源体系**：
  - 默认启用 **ACES 2.1 Hellwig 2022 / CAM16 `JMh` 360° 感知等色相色域压缩（`aces21`）**，高饱和蓝/红不偏色、严格可逆；
  - 支持双色调映射引擎：`--tone-map rational`（默认，严格闭式 0 误差可逆）与 `--tone-map aces21`（ACES 2.1 SSTS 单级阶调曲线）；
  - 新增 ACES 2.1 **Apple Wide Gamut / Apple Log 2（`apple-log2`）** 预设与标准 **AMF v2.0（`.amf`）** 元数据 Sidecar。
- **全能覆盖 23 套预设 × 25 色域 × 33 曲线 × 12 封装**：
  - 广电 SDR（Rec.709 / Rec.709-A / BT.2020 / Display P3 / DCI-P3）、平面印刷 16-bit（Adobe RGB / ProPhoto RGB）、HDR（HDR10 1000/4000 nit PQ / P3 PQ / BT.2100 HLG）、各大摄影机 Log 与 ACEScg / ACES 2065-1 EXR。
- **Apple Silicon Metal GPU 100×+ 原生加速**：
  - 片上 SRAM 2D 融合盒滤波 + Function Constant 特化 Mega-Kernel + 零 Blit GPU 环形池 + 双缓冲异步流水线；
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

# 3. 对 AI 素材做信号体检
jioru-ai2di inspect ./ai_shot.mp4

# 4. 单条转换为 12-bit ProRes 4444 XQ 达芬奇通用母版（全功能 + Metal + 硬件 ProRes）
jioru-ai2di convert ./ai_shot.mp4 \
  --preset dwg-di --codec prores4444xq --deflicker --hw-encode \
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
| `--chroma-mode` | `auto` (`wgif`) | 4:2:0 自动启用 WGIF 亮度引导色度重建 |
| `--deband-mode` | `multi_radius` | 暗部自适应保护三半径对称四点去色带（默认开启） |
| `--deflicker` | `False` | 闪烁明显时手动开启 `--deflicker` |
| `--tone-map` | `rational` | 严格闭式可逆有理曲线；可选 `--tone-map aces21`（ACES 2.1 SSTS） |
| `--gamut-compress` | `aces21`（`rec709` 为 `none`） | ACES 2.1 JMh 感知等色相色域压缩；可选 `aces13` / `rational` / `none` |
| `--rolloff` | `aces_roll_white` | SDR→SDR 自动为 `none` 保持 1:1 忠实度 |
| 抖动与 Sidecar | 蓝噪声 TPDF + LUT/CDL/护照开启 | ACES 预设与 `--tone-map aces21` 自动输出 `.amf` |

### 安全、合规、测试与联系

- **纯本地确定性管线**：无联网行为、无外部 API 调用、无随机生成模型，所有变换严格基于公开国际标准与同行评审论文。
- **第三方商标、公开标准与许可说明**：本工具支持的各类色彩空间与编码定义（Rec.709、BT.2020、Display P3、Adobe RGB、ProPhoto RGB、ARRI LogC3/C4、Sony S-Log3、RED Log3G10、Canon Log 2、Apple Log / Log 2、DaVinci Wide Gamut / Intermediate、ASWF ACES 2.1、ASC CDL、OpenEXR、SMPTE DPX 等）均依据国际公开标准与厂商公开发布的技术白皮书实现互操作；相关商标分属各自权利人，本项目与上述厂商无隶属或官方背书关系。详细标准出处与外部工具（FFmpeg 等）边界请见 [THIRD_PARTY_NOTICES.md](./THIRD_PARTY_NOTICES.md)。
- **开源协议**：本项目采用 [MIT License](./LICENSE) 开源；安全披露请见 [SECURITY.md](./SECURITY.md)，贡献指引请见 [CONTRIBUTING.md](./CONTRIBUTING.md)。
- **更多研究与联系**：更多相关研究在 **[jioru.com](https://jioru.com)**，欢迎联系 **[cto@jioru.com](mailto:cto@jioru.com)**。

```bash
# 运行全套自动化单元测试（含 ACES 2.1、138 组预设往返、CPU/Metal GPU 数值等价校验）
python3 -m unittest discover -s tests -v
```
