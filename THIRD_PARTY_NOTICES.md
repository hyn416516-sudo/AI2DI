# 第三方公开标准、学术出处与商标声明（Third-Party Notices）

`jioru-ai2di` 为 100% 原创实现的开源软件，采用 [MIT License](./LICENSE) 发布。本项目不内置任何第三方闭源库、私有 SDK 或预编译二进制编解码器；所有色彩科学、视觉精修与封装格式互操作逻辑均严格依据以下公开国际标准、学术文献与厂商公开发布的技术白皮书实现。

---

## 1. 公开国际标准与开放规范

- **ASWF / AMPAS ACES**（Academy Color Encoding System，BSD-3-Clause 开放规范）：
  - ACES 2.0 / 2.1（`aces-core`）：简化 Hellwig 2022 / CAM16 `JMh` 感知外观模型、明度轴 $J$ 单遍 SSTS（Michaelis-Menten）阶调曲线与焦点射线尖点色域软压缩、AMF v2.0 XML（`urn:ampas:aces:amf:v2.0`）
  - ACES 1.3 参考色域压缩（AMPAS Reference Gamut Compression）
  - SMPTE ST 2065-1（ACES 2065-1 AP0）、ST 2065-4（OpenEXR ACES 容器标志）、ACEScg / ACEScc（S-2014-003）/ ACEScct（S-2016-001）
- **ITU-R / IEC / ISO / CIE**：
  - ITU-R BT.709-6、BT.601、BT.2020-2、BT.2100（PQ / HLG OETF 与可逆系统 OOTF）、BT.2408（HDR 参考白衔接）
  - IEC 61966-2-1（sRGB）、ISO 22028-2（ROMM / ProPhoto RGB）
  - CIE 1931 XYZ、CIE 1976 L\*a\*b\*、CIECAM02 / CAM16 / 线性与非线性 Bradford / Von Kries / Sharp / CMCCAT2000 色适应变换
- **SMPTE / ISO / ASC / 文件格式标准**：
  - SMPTE ST 2084（PQ EOTF）、ST 2086（Mastering Display Color Volume `mdcv`）、CTA-861.3 / ISO/IEC 14496-12（`clli` Content Light Level Info、QuickTime `gama` / `colr` 盒子）、ST 12-1（NDF / Drop-Frame 丢帧 BCD 时间码）、ST 268（DPX 2.0 `SDPX`）、ST 377 / MXF CDCI 描述符
  - ASC CDL v1.2（American Society of Cinematographers Color Decision List）
  - OpenEXR 2.0 扫描线格式（ASWF 公开文件格式规范）
  - `.cube` 3D LUT 文本格式规范

## 2. 公开学术论文参考

- **引导滤波与加权引导滤波（GIF / Color-GIF / WGIF）**：He et al., *Guided Image Filtering*, IEEE TPAMI 2013；Li et al., *Weighted Guided Image Filtering*, IEEE TIP 2015
- **BM3D / CBM3D 亮度-色度共享协同滤波**：Dabov et al., *Image Denoising by Sparse 3-D Transform-Domain Collaborative Filtering*, IEEE TIP 2007；Dabov et al., *Color Image Denoising via Sparse 3D Collaborative Filtering with Grouping Constraint in Luminance-Chrominance Space*, IEEE ICIP 2007
- **由粗到细多尺度金字塔 TV-L1 光流求解**：Zach, Pock, Bischof, *A Duality Based Approach for Realtime TV-L1 Optical Flow*, DAGM 2007
- **感知色彩空间 JzAzBz**：Safdar et al., *Perceptually uniform color space for image signals including high dynamic range and wide gamut*, Optics Express 2017
- **6-Simplex 四面体 3D LUT 插值**：Kasson et al., *Performing color space conversions with three-dimensional linear interpolation*, J. Electronic Imaging 1995
- **TPDF 抖动与蓝噪声频谱整形**：通用数字信号处理与计算机图形学公开算法

## 3. 厂商公开技术白皮书与商标免责声明

为实现与影视后期及摄影机工作流的互操作，本项目依据各厂商公开发布的技术白皮书实现了对应公开数学色域原色与传递曲线，包括但不限于：

- **ARRI**：ARRI Wide Gamut 3/4、LogC3 / LogC4（依据 ARRI 公开技术规范）
- **Blackmagic Design**：DaVinci Wide Gamut / DaVinci Intermediate、Blackmagic Wide Gamut / Film Gen 5（依据 Blackmagic Design 公开色彩科学白皮书）
- **Sony**：S-Gamut / S-Gamut3 / S-Gamut3.Cine、S-Log / S-Log2 / S-Log3（依据 Sony 公开技术摘要）
- **RED Digital Cinema**：REDWideGamutRGB / Log3G10（依据 RED 公开白皮书）
- **Canon**：Canon Cinema Gamut / Canon Log / Log 2 / Log 3（依据 Canon 公开白皮书）
- **Apple**：Display P3 / Apple Wide Gamut / Apple Log / Apple Log 2 / QuickTime ColorSync `1-1-1`（依据 Apple 公开开发者白皮书）；macOS Metal 与 VideoToolbox 通过系统公开框架调用
- **Adobe**：Adobe RGB (1998)（依据 Adobe 公开色彩编码规范）
- **Panasonic / Fujifilm / Nikon / DJI / Kodak**：V-Gamut / V-Log、F-Gamut / F-Log / F-Log2、N-Log、D-Gamut、Cineon（依据各自公开数据手册与白皮书）

> **免责声明**：上述所有品牌、产品与格式名称（包括但不限于 DaVinci Resolve、ARRI、RED、Sony、Canon、Apple、ProRes、Blackmagic、Adobe、Photoshop、Premiere、Nuke、Panasonic、Fujifilm、Nikon、DJI、Kodak、Sora、Veo、Kling、Wan、Runway 等）均为其各自所有者的注册商标或商标。本项目为独立开源项目，仅出于技术互操作与事实描述目的引用相关名称，与上述任何公司或组织无隶属、合作、赞助或官方背书关系。

## 4. 运行时依赖与外部 CLI 工具许可边界

- **Python 运行时依赖**（通过 `pip` 独立安装）：
  - `numpy`（BSD-3-Clause）
  - `scipy`（BSD-3-Clause）
  - `Pillow`（MIT-CMU / HPND）
- **外部系统 CLI 工具**（由用户在宿主机独立安装并通过标准子进程调用）：
  - `ffmpeg` / `ffprobe`（及其宿主机配置中包含的编码器，如 `prores_ks`、`libx265`、`prores_videotoolbox` 等）。
  - 本项目**不随源码或发行包分发、不静态/动态链接任何 FFmpeg 或 GPL 编码器二进制**。用户在使用外部编解码器（例如 HEVC/H.265 或 Apple ProRes）进行商业分发时，应自行遵循宿主机所安装 FFmpeg 构建版本的许可协议及所在司法辖区的相关标准专利政策。
