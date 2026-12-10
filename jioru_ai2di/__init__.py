"""
JIORU AI-to-DI — 电影级 AI 生成素材可调色化与专业交付预处理套件。

纯本地确定性数学管线（零云端推理、零画面幻觉），涵盖:
- 信号体检与 NCLC / Range / 高光裁切 / 色带 / 闪烁诊断
- 4:2:0 -> 4:4:4 3:1/1:3 色度定位上采样 + WGIF 亮度引导色度重建
- 随机多半径对称四点去色带 + 可选 BM3D / TV-L1 多跳光流时域 NLM 去闪烁
- 高光柔化膝点滚落 + 解析有理/ACES 2.1 SSTS 精确正逆色调映射
- 25+ 专业色域矩阵 / 9 种 CAT / ACES 2.1 JMh 感知等色相色域压缩 & ACES 1.3 参考色域压缩
- 33 种相机/工作 Log 与显示传递曲线（含 Apple Log 2）+ 周期蓝噪声 TPDF 抖动量化
- Apple Silicon Metal GPU 原生计算加速（100x+）与 VideoToolbox 硬件 ProRes 编码
- 10/12-bit ProRes 4444 / DNxHR / 16-bit Half-Float OpenEXR / DPX 2.0 专业封装
- 配套监看还原 .cube 3D LUT、ASC CDL XML、ACES 2.1 AMF XML 与 JSON 色彩护照
"""

from __future__ import annotations

__version__ = "0.2.0"

from . import (
    color_mapping,
    color_spaces,
    finishing,
    transfer_functions,
    vision_compute,
)

__all__ = [
    "__version__",
    "color_mapping",
    "color_spaces",
    "finishing",
    "transfer_functions",
    "vision_compute",
]
