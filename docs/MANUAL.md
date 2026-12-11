# JIORU AI-to-DI (`jioru-ai2di` v0.2.0) 完整中文用户手册

本手册面向影视调色师、DIT、后期剪辑师、VFX 合成师、独立创作者及研发/AI Agent 集成人员，系统介绍 `jioru-ai2di` 的安装自检、完整命令菜单、参数详解、主流后期软件（DaVinci Resolve / Nuke / Photoshop）实操工作流与常见问题排查。

---

## 目录

1. [产品定位与设计原则](#1-产品定位与设计原则)
2. [安装与环境自检 (`doctor`)](#2-安装与环境自检-doctor)
3. [命令菜单全览与分组参数详解](#3-命令菜单全览与分组参数详解)
4. [五大核心实战工作流](#4-五大核心实战工作流)
5. [算法机制与调参指南](#5-算法机制与调参指南)
6. [常见问题排查 (FAQ)](#6-常见问题排查-faq)

---

## 1. 产品定位与设计原则

消费级 AI 视频/图像模型导出的素材通常具备以下后期“暗雷”：
- **8-bit 量化色带**：天空、雾气、暗部背景一拉对比度或曝光即出现明显台阶断层；
- **4:2:0 色度子采样**：高饱和红/青边缘出现块状渗色，抠像与二级限定器边缘锯齿严重；
- **缺失或错误的 NCLC / Range 标签**：导入达芬奇、Premiere、macOS QuickTime 发生伽马漂移（发灰或死黑）；
- **高光硬裁切与扩散帧间闪烁**：高光直顶 `1.0` 无滚落空间，静态区域逐帧呼吸抖动。

`jioru-ai2di` 站在调色台前面半步，充当 **AI 素材工业入库清洗闸机（AI Ingest / Pre-DI Sanitizer）**：
- **纯数学确定性 & 100% 本地离线**：不做任何扩散重绘或 AI 脑补，绝不改变画面构图与细节真实性，零云端上传、零调用费用；
- **暗部轮廓刚性保护**：默认 `--input-profile rec709` 严格采用带线性趾部的 ITU-R BT.709 Scene OETF（`y < 0.081` 走 `y / 4.5`），视频容器即使被 Veo 等平台标记为 `iec61966-2-1` 也强制推荐 `rec709` 防暗部黑切；且去色带与 `--deflicker` 均内置 `I < 0.12` 暗部自适应门限收窄（最低 `0.25×`），强力消除天空断层的同时绝不抹平人物下颌线与深色衣褶；
- **严格可逆锚定**：所有转换围绕 18% 中灰精确锚定，自动生成工业标准 **65³ `.cube` 监看还原 LUT**（消除 33³ 网格在相机 Log 黑位趾部处的折线黑切）、ASC CDL（支持 `--auto-cdl`）、ACES 2.1 AMF 与 JSON 质检护照；
- **Apple Silicon 极速加速**：全部 25 色域 × 33 传递曲线、WGIF / `guided_rgb`、去色带、三层金字塔光流 NLM、CBM3D、高光重建及片上 `MaxCLL`/`MaxFALL` 归约均原生运行在 `float32` Metal GPU 管线上，提供 100×~120× 纯计算加速，配合 VideoToolbox 硬件 ProRes，240 帧全功能端到端仅需约 3 秒。

---

## 2. 安装与环境自检 (`doctor`)

### 2.1 系统要求
- **Python**：3.9 及以上（依赖 `numpy`、`scipy`、`Pillow`）
- **FFmpeg / FFprobe**：需在系统 `PATH` 中可用
  - macOS：`brew install ffmpeg`
  - Ubuntu/Debian：`sudo apt install ffmpeg`
- **硬件加速（可选）**：Apple Silicon（M1/M2/M3/M4）macOS 自动启用 Metal GPU 与可选 VideoToolbox 硬件 ProRes；Intel Mac / Linux / Windows 自动无缝回退到 NumPy CPU 后端。

### 2.2 安装与验证
```bash
# 本地可编辑安装（注册全局命令 jioru-ai2di）
pip install -e .

# 运行环境与硬件自检
jioru-ai2di doctor
```

自检正常时会输出系统平台、Python 依赖版本、FFmpeg 编码器清单（`prores_ks`、`prores_videotoolbox`、`libx265`）、Metal GPU 型号以及推荐加速参数（如 `--backend auto --hw-encode`）。

---

## 3. 命令菜单全览与分组参数详解

`jioru-ai2di` 提供 **9 个子命令**，所有子命令均支持 `--json` 输出供自动化脚本或 AI Agent 解析。

### 3.1 命令总表

| 命令 | 语法 | 核心用途 |
| :--- | :--- | :--- |
| `doctor` | `jioru-ai2di doctor [--json]` | 检查依赖、FFmpeg 编码器与 Apple Metal GPU 状态 |
| `guide` | `jioru-ai2di guide [topic]` | 终端查看速查手册（`quickstart`/`workflows`/`davinci`/`presets`/`hdr`/`metal`） |
| `presets` | `jioru-ai2di presets [--json]` | 列出全部 15 输入配置、23 目标预设、25 色域、33 曲线与 12 编码器 |
| `inspect` | `jioru-ai2di inspect <file> [--frames 8] [--json]` | 对视频/静帧做信号体检并输出推荐转换参数 |
| `convert` | `jioru-ai2di convert <in> -o <out> [选项]` | 单条视频或静帧全功能转换 |
| `batch` | `jioru-ai2di batch <in_dir> -o <out_dir> [选项]` | 批量清洗整个文件夹并汇总质检报告 |
| `lut` | `jioru-ai2di lut --preset <id> -o <file.cube>` | 独立生成正向转换或监看还原 3D `.cube` LUT |
| `verify-lut` | `jioru-ai2di verify-lut <file.cube> [--json]` | 检验 `.cube` LUT 范围、NaN 与灰轴单调性 |
| `benchmark` | `jioru-ai2di benchmark [--width 1920 --height 1080 --deflicker]` | 实测本机 CPU vs Apple Metal GPU 纯计算加速比 |

---

### 3.2 `convert` 与 `batch` 六大分组参数详解

运行 `jioru-ai2di convert --help` 可直接查看完整分组菜单：

#### 第 1 组：输入与目标色彩空间
- `--input-profile`（默认 `rec709`）：声明源素材色彩编码。
  - 所有 AI 导出的 MP4/MOV 视频（包括被 Veo 等平台打上 `iec61966-2-1` 标签的 8-bit `tv` 视频）一律保持默认 **`rec709`**（ITU-R BT.709 Scene OETF，带暗部线性趾部 `y < 0.081 -> y / 4.5`，严格对齐达芬奇默认解释，严禁用 `srgb` `y / 12.92` 压死暗部）；
  - 仅 AI 导出的 8/16-bit PNG / TIFF / WebP / JPG 静帧选 **`srgb`**（16-bit PNG/TIFF 与 `.exr`/`.dpx` 自动走高精度 16-bit/浮点读取）；
  - 若明确是纯 Gamma 2.4 / BT.1886 监视器输出选 `gamma24`；
  - 若反向把实拍 Log 或 HDR10 下变换成 SDR，可选 `dwg-di`、`arri-logc4`、`sony-slog3`、`apple-log2`、`hdr10-pq`、`bt2020-hlg`、`acescg` 等（相机 Log / HDR 输入完整保留超白 `>1.0` 与负线性趾部 `<0.0` 无损往返）。
- `--preset`（默认 `arri-logc4`）：选择 23 套内置目标预设之一（通用调色推荐 `dwg-di`，详见第 4 章）。
- `--target-gamut` / `--target-transfer`：自由组合覆盖任意 **25 种色域 × 33 种传递曲线**（Metal GPU 与 CPU 全量原生支持，含归一化 `[0, 1]` `STOPS`）。
- `--cat`（默认 `BRADFORD`）：跨白点色适应矩阵，支持 `BRADFORD`、`BRADFORD_NONLINEAR`、`CAT02`、`CAT16`、`VON_KRIES`、`SHARP`、`CMCCAT2000`、`BIANCO2010`、`XYZ_SCALING`。

#### 第 2 组：视觉精修与信号修复
- `--chroma-mode`（默认 `auto`）：4:2:0→4:4:4 色度重建模式。`auto` 在 4:2:0 输入时自动启用 **`wgif`**（亮度引导滤波），可选 `guided`（标准引导滤波）、**`guided_rgb`**（3×3 RGB 协方差引导，消除等亮度红/蓝边缘渗色）、`cosited`（3:1/1:3 定位上采样）、`direct`（由 FFmpeg 解码直通）。
- `--wgif-radius`（默认 `2`）/ `--wgif-eps`（默认 `1e-4`）：WGIF 窗口半径与边缘正则项。
- `--deband-mode`（默认 `multi_radius`）：去色带模式。`multi_radius` 采用跨通道共享空间采样偏移 `(dx, dy)` 执行 `(6, 12, 18)` 三半径对称四点去色带，配合单通道独立暗部自适应轮廓保护（`I < 0.12` 最低收窄至 `0.25×`），消除伪彩斑并保住暗部边缘；可选 `single_radius` 或 `none`（`--no-deband`）。
- `--deflicker`（默认关闭）：启用 `60p → 120p → 240p` **三层金字塔双向 TV-L1 光流 + `3×3` Patch SAD + 闭环遮挡抑制 + 暗部轮廓保护时域 NLM 去闪烁**。扩散模型生成的视频存在轻微画面抖动/闪烁时强烈建议开启。
- `--deflicker-radius`（默认 `1`）：单侧融合帧数（`1` = 前后共 3 帧窗口，`2` = 5 帧窗口；常量内存流式滑窗，不会随视频时长膨胀内存）。
- `--bm3d-sigma`（默认 `0.0`）：可选 **CBM3D 亮度共享协同去噪**（带 `Y > 0.4` 高光纹理保护，建议 `0.01~0.025`，**Metal GPU 与 CPU 双端原生支持**）。
- `--highlight-reconstruct`（默认关闭）：利用未裁切通道梯度恢复 AI 单通道过曝死白高光边缘细节。

#### 第 3 组：色调映射、色域压缩与高光控制
- `--tone-map`（默认 `rational`）：
  - `rational`：严格解析闭式可逆有理色调曲线，18% 中灰锚定，配合 `--sat-preserve`（默认 `0.5`，范围 `0..1`）实现可逆保色相高光向白点自然去饱和，并对超白输入执行物理极点安全锚定；
  - `aces21`：ASWF ACES 2.1 单遍 Hellwig CAM16 `JMh` 明度轴 $J$ SSTS 阶调曲线 + 焦点射线色域压缩，适合原生 ACES 2.0/2.1 工作流与电影级下变换。
- `--gamut-compress`（默认跟随预设启用 `aces21`；当子集色域 `sdr_to_sdr` 如 `srgb -> adobe-rgb`、`rec709 -> p3-d65` 转换矩阵无负元素时自动设为 `none` 实现 1:1 零偏色）：
  - `aces21`：ACES 2.1 Hellwig 2022 / CAM16 JMh 360° 感知等色相色域软压缩（零蓝变紫、严格可逆）；
  - `aces13`：AMPAS ACES 1.3 参考色域压缩；
  - `rational`：通用一阶 $C^1$ 有理软压缩；
  - `none`：关闭色域压缩。
- `--rolloff`（默认 `aces_roll_white`）：高光硬裁切柔化（SDR→SDR 时自动为 `none` 保持 1:1 忠实度；可选 `soft_knee` 或 `none`）。
- `--src-max-nits`：SDR 展宽为 Log/HDR 时的目标峰值亮度（默认 `1000.0`，HDR 母版可设 `4000.0`）。
- `--hdr-diffuse-nits`（默认 `100.0`）：PQ 参考白亮度（影院基准 `100.0`，广电 ITU-R BT.2408 可设 `203.0`）；HLG 自动执行可逆 ITU-R BT.2100 系统 OOTF。
- `--no-dither`：关闭 128×128 周期蓝噪声 TPDF 抖动（线性 EXR 和 16-bit TIFF/PNG 自动关闭）。

#### 第 4 组：封装编码与硬件加速
- `--codec`（默认跟随预设）：支持 12 种封装：
  - 视频母版：`prores4444` (12-bit 4:4:4)、`prores4444xq` (12-bit 4:4:4 XQ)、`prores422hq` (10-bit 4:2:2)、`dnxhr-444` (10-bit 4:4:4)、`dnxhr-hqx` (10-bit 4:2:2)、`hevc10` (10-bit HDR10 MP4)、`ffv1-12bit` (12-bit 无损 MKV)；
  - 图像序列：`exr16f` (16-bit Half-Float ZIP OpenEXR)、`dpx10` / `dpx16` (SMPTE ST 268 DPX 2.0)、`tiff16` / `png16` (16-bit 无损 RGB48)；
  - 4:4:4 编码直出 TV Range YCbCr 单次蓝噪声抖动码字（消除二次量化拍频）；4:2:2/4:2:0 采用 ITU-R `[1, 2, 1]/4` 抗混叠共址滤波（HDR10 `hevc10` 自动对齐 `topleft` 色度定位并注入 `x265` 实测 `max-cll` SEI）；`.mov`/`.mp4` 封装收尾按需精确注入二进制 `gama`（`rec709-a` 写 `1.961`），并仅对 HDR (`hdr_pq`/`hdr_hlg`) 母版注入 ST 2086 `mdcv` 与实测动态 `clli` 盒子（严禁污染相机 Log 或 SDR `.mov`）。
- `--backend`（默认 `auto`）：`auto` | `metal` | `cpu`（Apple Silicon 自动预编译缓存 `.metallib` 并复用 `MetalContextPool`）。
- `--hw-encode`：启用 Apple VideoToolbox 硬件 ProRes 媒体引擎（`prores_videotoolbox`，支持 `prores422hq` / `prores4444` / `prores4444xq`）。
- `--full-range` / `--video-range`：强制覆写输入 YUV 电平范围（默认自动探测）。
- `--timecode`（默认 `01:00:00:00`）/ `--no-audio`：SMPTE 起始时间码与源音频透传控制；在 `29.97` / `59.94` fps 下传入 `;` 分隔符（如 `01:00:00;00`）自动启用 SMPTE ST 12-1 丢帧时间码跳帧与 DPX/EXR `drop_frame` 标志。

#### 第 5 组：配套交付件 (Sidecars) 与质检
- 自动生成：**`*_viewing_restore.cube`**（65³ 高精度监看还原 LUT）、**`*.cdl`**（ASC CDL v1.2 XML）、**`*_passport.json`**（含元数据、往返 MAE、色带指数前后对比与片上实测 HDR MaxCLL/MaxFALL）；
- `--auto-cdl`：基于 `JzAzBz` 恒定亮度空间自动测算源素材黑位底偏与中灰曝光偏移写入 `.cdl` Sidecar（不改动母版像素）；
- 对 ACES 类别预设或 `--tone-map aces21` 时自动生成 **`*.amf`**（ACES 2.1 AMF v2.0 XML），也可用 `--emit-amf` / `--no-amf` 强制开关；`.cdl` 与 `.amf` 自动对文件名/镜头名执行 XML 实体转义（支持含 `&` 等特殊字符路径）。

#### 第 6 组：批量与输出控制
- `batch` 专属选项：
  - `--glob "*.mp4"`：仅处理匹配通配符的文件；
  - `--skip-existing`：跳过已生成的母版，支持大规模批量任务断点续跑；
  - `--continue-on-error`：单个损坏文件报错时不中断整批任务，最终在汇总报告里列出失败项。
- `--max-frames N`：仅处理前 N 帧快速试样；`-q/--quiet` 静默进度；`--json` 输出机器可读 JSON。

---

## 4. 五大核心实战工作流

### 工作流 1：进 DaVinci Resolve 通用宽色域调色（最推荐）

1. **生成母版**：
   ```bash
   jioru-ai2di convert ./ai_shot.mp4 \
     --preset dwg-di \
     --codec prores4444xq \
     --deflicker \
     --hw-encode \
     -o ./di_masters/ai_shot_dwg.mov
   ```
2. **达芬奇色彩管理设置（二选一）**：
   - **色彩管理工程（DaVinci YRGB Color Managed）**：Timeline 设为 `DaVinci Wide Gamut / Intermediate`，右键素材 → `Input Color Space` 选 **`DaVinci WG / Intermediate`**，即可直接获得宽容度平顺、色轮手感与实拍一致的调色底子。
   - **非色彩管理工程（DaVinci YRGB）**：在最后一个节点加载同目录自动生成的 `ai_shot_dwg_viewing_restore.cube` 即可 1:1 还原原画，在前面的节点自由做一级/二级调色。

### 工作流 2：原生 ACES 2.1 管线（DaVinci Resolve 20 / Nuke 16 / OCIO 2.6）

```bash
# 剪辑/调色母版 (ACEScct 12-bit ProRes 4444 + AMF v2.0)
jioru-ai2di convert ./ai_shot.mp4 \
  --preset acescct-prores --tone-map aces21 --deflicker --hw-encode \
  -o ./aces_masters/ai_shot_acescct.mov

# VFX 合成线性序列 (ACEScg 16-bit Half-Float OpenEXR ZIP + AMF v2.0)
jioru-ai2di convert ./ai_shot.mp4 \
  --preset acescg-exr --tone-map aces21 \
  -o ./aces_masters/ai_shot_acescg_exr/
```
导入 ACES 2.0/2.1 项目后，读取配套 `.amf` 或直接指定 Input Color Space 为 `ACEScct` / `ACEScg` 即可，无需额外转换节点。

### 工作流 3：与实拍摄影机素材无缝混剪

根据剧组主力机位选择对应目标预设，使 AI 镜头直接套用同一套 Show LUT：
- ARRI Alexa 35 → `--preset arri-logc4 --codec prores4444 --hw-encode`
- ARRI Alexa Mini / LF → `--preset arri-logc3 --codec prores4444 --hw-encode`
- Sony VENICE / FX6 / FX3 → `--preset sony-slog3 --codec prores422hq --hw-encode`
- RED V-RAPTOR / KOMODO → `--preset red-log3g10 --codec prores4444 --hw-encode`
- iPhone ProRes Apple Log 2 → `--preset apple-log2 --codec prores4444 --hw-encode`

### 工作流 4：HDR10 (PQ) 与 BT.2100 HLG 交付

```bash
# 流媒体 HDR10 MP4（10-bit HEVC Main10 + 9-16-9 + 动态 MaxCLL/MaxFALL + ST 2086）
jioru-ai2di convert ./ai_shot.mp4 \
  --preset hdr10-pq --codec hevc10 --tone-map aces21 \
  -o ./hdr_delivery/ai_shot_hdr10.mp4

# 广电 BT.2100 HLG 母版（10-bit ProRes 422 HQ + 9-18-9）
jioru-ai2di convert ./ai_shot.mp4 \
  --preset bt2020-hlg --codec prores422hq --hw-encode \
  -o ./hdr_delivery/ai_shot_hlg.mov
```

### 工作流 5：平面剧照 / 印刷广色域 16-bit 母版 & 文件夹批量入库

```bash
# 静帧转 16-bit 无损 Adobe RGB (1998) TIFF（Photoshop / Lightroom）
jioru-ai2di convert ./ai_poster.png \
  --input-profile srgb --preset adobe-rgb --codec tiff16 \
  -o ./print/ai_poster_adobergb.tif

# 批量处理整个 AI 生成目录（断点续跑 + JSON 汇总报告）
jioru-ai2di batch ./ai_raw_folder/ \
  -o ./di_ready_folder/ \
  --preset dwg-di --codec prores4444 --deflicker --hw-encode \
  --skip-existing --continue-on-error
```

---

## 5. 算法机制与调参指南

### 5.1 为什么 8-bit AI 视频转换后依然能更好调色？
数学转换无法凭空无中生有地“猜出”已经被原编码器彻底压成纯黑或纯白裁切掉的真实纹理，但它能实打实带来 4 项后期红利：
1. **彻底消除 8-bit 级联运算断层**：升至 12-bit/16f 容器并经 WGIF + 暗部保护去色带 + 蓝噪声 TPDF 抖动后，在达芬奇里叠加 5~8 个调色节点做大幅拉曲线、推暗部、提饱和度时不再崩出色带；
2. **修复 4:2:0 彩边**：WGIF 恢复锐利色度边缘后，HSL 限定器抠肤色、抠天空、做 Power Window 羽化不再出现难看的彩色锯齿；
3. **统一实拍工作空间与色轮手感**：映射到 `DWG/DI` / `ARRI LogC4` / `ACEScct` 后，Lift/Gamma/Gain、Log 轮与实拍素材响应完全一致，一套 Show LUT 管全片；
4. **抑制 AI 闪烁**：`--deflicker` 跨帧对齐平均，实质提升静态和缓动区域的信噪比与有效位深。

### 5.2 什么时候选 `--tone-map rational` vs `--tone-map aces21`？
- **优先 1:1 无损忠实还原原画**（如导演已定稿 AI 画面，只需无损进达芬奇微调）：用默认 **`--tone-map rational`**，配合自动生成的 `.cube` 还原 LUT 往返误差几乎为零；
- **原生 ACES 2.0/2.1 项目或宽色域下变换交付 SDR/HDR**：选 **`--tone-map aces21`**，高光过渡和饱和度滚落更贴近电影胶片观感。

### 5.3 暗部细节保护
- 默认 `--input-profile rec709` 采用带暗部线性趾部的 ITU-R BT.709 Scene OETF（而非无趾部纯 Gamma 2.4），配合去色带 `shadow_protect=True`（极暗区自动收紧平滑门限），可最大程度保住暗部人物下颌线、衣褶等弱对比纹理。

---

## 6. 常见问题排查 (FAQ)

- **Q1：生成的 Rec.709 视频在 macOS QuickTime 播放显得发灰？**
  - macOS ColorSync 默认以 Gamma `1.961` 解读 1-1-1 标签。专门面向 macOS / 网页审片请使用 `--preset rec709-a`（自动写入 QuickTime `gama=1.961` 原子）。
- **Q2：怎么快速验证母版是否是真 12-bit 4:4:4 以及色彩标签是否正确？**
  - 运行：
    ```bash
    ffprobe -v error -show_entries stream=codec_name,profile,pix_fmt,bits_per_raw_sample,color_primaries,color_transfer,color_space,color_range -of default=noprint_wrappers=1 output.mov
    ```
- **Q3：在无 GPU 服务器或 Linux 上运行会报错吗？**
  - 不会。默认 `--backend auto` 会自动检测 Metal GPU，不可用时无缝回退到 NumPy CPU；如需强制指定可传 `--backend cpu` 或 `--backend metal`。
- **Q4：超长视频开启 `--deflicker` 会不会爆内存？**
  - 不会。CPU 与 Metal 后端均采用常量内存 $O(R)$ 流式环形滑动窗口（仅驻留 $2R+1$ 帧），几千帧长视频内存占用也恒定在百 MB 级别。
