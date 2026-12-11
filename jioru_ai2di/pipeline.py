"""
JIORU AI-to-DI 端到端 32-bit/64-bit 浮点全色彩编码转换与可调色化管线:
- 支持任意方向色彩域互转:
  1) SDR -> 电影 Log / ACES / HDR10 PQ / BT.2100 HLG (解析有理或 ACES 2.1 SSTS 精确逆色调映射展宽)
  2) SDR -> Rec.709 / Rec.709-A / BT.2020 SDR / P3-D65 / DCI-P3 / Adobe RGB / ProPhoto RGB (1:1 精准色域标定 + 10/12/16-bit 升位深)
  3) HDR / Log -> SDR (解析有理或 ACES 2.1 SSTS 正向色调映射下变换)
  4) Log / HDR / ACES 之间无损场景线性互转
- 支持 --target-gamut 与 --target-transfer 任意自定义组合（25 色域 × 33 传递函数，含 Apple Log 2）
- 集成全套专业精修与交付能力: WGIF 4:2:0->4:4:4、暗部保护多半径去色带 + TPDF 蓝噪声抖动、ACES 2.1 JMh 感知等色相色域压缩、高光膝点滚落、专业封装与 AMF/CDL/LUT 元数据写入
"""

from __future__ import annotations

import subprocess
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any, Callable, Iterator, List, Optional, Tuple
import numpy as np
from PIL import Image

from . import color_mapping as cm
from . import color_spaces as cs
from . import finishing as fin
from . import metal_backend as mb
from . import transfer_functions as tf
from . import vision_compute as vc
from .inspect import (
    MediaProbeInfo,
    decode_still_image_float,
    estimate_banding_index,
    probe_media,
)
from .presets import (
    INPUT_PROFILES,
    SUPPORTED_CODECS,
    TARGET_PRESETS,
    InputProfile,
    TargetPreset,
    resolve_default_gamut_compress,
)
from .writers import (
    FFmpegMasterWriter,
    inject_qt_video_sample_atoms,
    is_prores_videotoolbox_available,
    write_aces_amf_xml,
    write_asc_cdl_xml,
    write_cube_lut,
    write_dpx2,
    write_exr_half,
    write_json_passport,
    write_rgb16_image,
)
import threading


@dataclass
class PipelineConfig:
    input_profile: str = "rec709"
    target_preset: str = "arri-logc4"
    target_gamut_override: Optional[str] = None     # 自定义覆盖 25 种色域
    target_transfer_override: Optional[str] = None  # 自定义覆盖 33 种传递函数
    codec: Optional[str] = None
    chroma_mode: str = "auto"         # "auto" | "wgif" | "guided" | "guided_rgb" | "cosited" | "direct"
    wgif_radius: int = 2
    wgif_eps: float = 1e-4
    deband: bool = True
    deband_mode: str = "multi_radius"  # "multi_radius" | "single_radius" | "none"
    deflicker: bool = False
    deflicker_radius: int = 1
    bm3d_sigma: float = 0.0
    highlight_reconstruct: bool = False    # V-5: 未饱和通道梯度引导过曝高光重建
    rolloff_mode: str = "aces_roll_white"  # "aces_roll_white" | "soft_knee" | "none"
    tone_map: str = "rational"             # "rational" | "aces21"
    sat_preserve: float = 0.5              # C-3: 有理色调映射可逆保色相高光去饱和混合 [0, 1]
    src_max_nits: Optional[float] = None   # HDR/Log 峰值 nit（默认沿用 preset）
    hdr_diffuse_nits: float = 100.0        # PQ/HLG 参考白亮度（100.0 影院基准，或 203.0 BT.2408 广电基准）
    gamut_compress: Optional[str] = None   # "aces21" | "aces13" | "rational" | "none"
    cat_method: str = "BRADFORD"           # 含 BRADFORD_NONLINEAR (C-8)
    dither: bool = True
    dither_bit_depth: Optional[int] = None
    full_range_input: Optional[bool] = None
    timecode: str = "01:00:00:00"          # 支持 HH:MM:SS:FF 与 SMPTE ST 12-1 丢帧 HH:MM:SS;FF
    keep_audio: bool = True
    emit_lut: bool = True
    lut_size: int = 65
    emit_cdl: bool = True
    auto_cdl: bool = False                 # C-8: 基于 JzAzBz 自动测算初始黑位/曝光写入 .cdl
    emit_amf: Optional[bool] = None        # None=ACES 预设或 --tone-map aces21 自动输出 .amf
    emit_passport: bool = True
    verify_roundtrip: bool = True
    max_frames: Optional[int] = None
    backend: str = "auto"  # "auto" | "metal" | "cpu"
    hw_encode: bool = False  # Apple Silicon VideoToolbox 硬件 ProRes 编码


def _parse_timecode(tc: str) -> Tuple[Tuple[int, int, int, int], bool]:
    """M-6: 解析 SMPTE 时间码并返回 ((HH, MM, SS, FF), is_drop_frame)。"""
    is_df = ";" in tc
    parts = tc.replace(";", ":").split(":")
    if len(parts) != 4:
        return (1, 0, 0, 0), False
    return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3])), is_df


def _increment_timecode(
    base: Tuple[int, int, int, int],
    frame_offset: int,
    fps: float,
    drop_frame: bool = False,
) -> Tuple[int, int, int, int]:
    """
    M-6: SMPTE ST 12-1 帧递增时间码计算:
    - 非丢帧 (NDF): 标准模 nominal_fps 进位；
    - 丢帧 (DF, 29.97 / 59.94 fps): 每分钟起始（除整 10 分钟 00/10/20/30/40/50 外）跳过前 2 帧（29.97）或 4 帧（59.94）。
    """
    fps_nom = max(1, int(round(fps)))
    h, m, s, f = base
    if drop_frame and fps_nom in (30, 60):
        drop_n = 2 if fps_nom == 30 else 4
        fps_min = fps_nom * 60 - drop_n
        fps_10m = fps_min * 10 + drop_n
        total_minutes = 60 * h + m
        base_frames = (
            fps_nom * 3600 * h
            + fps_nom * 60 * m
            + fps_nom * s
            + f
            - drop_n * (total_minutes - total_minutes // 10)
        )
        cur = max(0, base_frames + frame_offset)
        d = cur // fps_10m
        mod = cur % fps_10m
        if mod < drop_n:
            cur_adj = cur + drop_n * 9 * d
        else:
            cur_adj = cur + drop_n * 9 * d + drop_n * ((mod - drop_n) // fps_min)
        ff = cur_adj % fps_nom
        cur_adj //= fps_nom
        ss = cur_adj % 60
        cur_adj //= 60
        mm = cur_adj % 60
        hh = (cur_adj // 60) % 24
        return (hh, mm, ss, ff)

    total = (((h * 60 + m) * 60 + s) * fps_nom) + f + frame_offset
    ff = total % fps_nom
    total //= fps_nom
    ss = total % 60
    total //= 60
    mm = total % 60
    hh = (total // 60) % 24
    return (hh, mm, ss, ff)


def _infer_encoding_kind(transfer: str) -> str:
    t = transfer.upper()
    if t == "LINEAR":
        return "linear"
    if t.startswith("PQ_ST2084"):
        return "hdr_pq"
    if t == "HLG":
        return "hdr_hlg"
    if t in (
        "REC709",
        "BT2020",
        "REC709_APPLE",
        "SRGB",
        "ADOBE_RGB",
        "PROPHOTO_RGB",
        "GAMMA_22",
        "GAMMA_24",
        "GAMMA_26",
    ):
        return "display_sdr"
    return "log"


def resolve_effective_preset(cfg: PipelineConfig) -> TargetPreset:
    """根据 target_preset 与可选自定义 --target-gamut / --target-transfer 生成最终生效的目标规格。"""
    if cfg.target_preset not in TARGET_PRESETS:
        raise ValueError(f"未知 target_preset: {cfg.target_preset}")
    preset = TARGET_PRESETS[cfg.target_preset]
    if not cfg.target_gamut_override and not cfg.target_transfer_override:
        return preset

    gamut = (cfg.target_gamut_override or preset.target_gamut).upper()
    transfer = (cfg.target_transfer_override or preset.target_transfer).upper()
    if gamut not in cs.COLOR_SPACES:
        raise ValueError(f"未知 target_gamut: {gamut}")
    if transfer not in tf.TRANSFER_REGISTRY:
        raise ValueError(f"未知 target_transfer: {transfer}")

    kind = _infer_encoding_kind(transfer)
    prim_code = 1 if gamut == "REC709" else (9 if gamut == "REC2020" else (12 if gamut == "P3_D65" else (11 if gamut == "P3_DCI" else 2)))
    trc_code = (
        16
        if kind == "hdr_pq"
        else (18 if kind == "hdr_hlg" else (14 if transfer == "BT2020" else (13 if transfer == "SRGB" else (1 if transfer in ("REC709", "GAMMA_24", "REC709_APPLE") else 2))))
    )
    mat_code = 9 if gamut == "REC2020" else 1

    return replace(
        preset,
        id=f"custom-{gamut.lower()}-{transfer.lower()}",
        label=f"Custom {cs.COLOR_SPACES[gamut].name} / {transfer}",
        target_gamut=gamut,
        target_transfer=transfer,
        encoding_kind=kind,
        is_linear_scene=(kind == "linear"),
        default_src_max_nits=100.0 if kind == "display_sdr" else max(preset.default_src_max_nits, 1000.0),
        is_aces_ap0=(gamut == "ACES_AP0" and kind == "linear"),
        nclc_hint=(prim_code, trc_code, mat_code),
    )


class ColorTransformCore:
    """
    通用全向可逆色彩变换核，自动识别 4 种物理转换模式:
    - sdr_to_scene  : Display SDR -> Camera Log / ACES / HDR10 PQ / BT.2100 HLG
    - sdr_to_sdr    : Display SDR -> Rec.709 / BT.2020 SDR / P3 / Adobe RGB / ProPhoto RGB (C-1 子集色域零压缩 1:1 忠实)
    - scene_to_sdr  : Camera Log / HDR / Linear -> Display SDR
    - scene_to_scene: Log / HDR / ACES 之间场景线性直接互转
    """

    def __init__(
        self,
        inp: InputProfile,
        preset: TargetPreset,
        *,
        src_max_nits: float | None = None,
        hdr_diffuse_nits: float = 100.0,
        rolloff_mode: Optional[str] = None,
        tone_map: str = "rational",
        sat_preserve: float = 0.5,
        gamut_compress: Optional[str] = None,
        cat_method: str = "BRADFORD",
    ) -> None:
        self.inp = inp
        self.preset = preset
        self.hdr_diffuse_nits = float(hdr_diffuse_nits)
        if tone_map not in ("rational", "aces21"):
            raise ValueError(f"不支持的 tone_map: {tone_map}（可选 rational | aces21）")
        self.tone_map = tone_map
        self.sat_preserve = float(np.clip(sat_preserve, 0.0, 1.0))
        self.cat_method = cat_method

        src_is_sdr = inp.encoding_kind == "display_sdr"
        dst_is_sdr = preset.encoding_kind == "display_sdr"
        if src_is_sdr and dst_is_sdr:
            self.direction_mode = "sdr_to_sdr"
            self.peak_nits = 100.0
        elif src_is_sdr and not dst_is_sdr:
            self.direction_mode = "sdr_to_scene"
            self.peak_nits = float(src_max_nits or preset.default_src_max_nits or 1000.0)
        elif not src_is_sdr and dst_is_sdr:
            self.direction_mode = "scene_to_sdr"
            self.peak_nits = float(src_max_nits or inp.peak_nits or 1000.0)
        else:
            self.direction_mode = "scene_to_scene"
            self.peak_nits = float(src_max_nits or preset.default_src_max_nits or 1000.0)

        self.rolloff_mode = (
            ("none" if self.direction_mode == "sdr_to_sdr" else "aces_roll_white")
            if rolloff_mode is None
            else rolloff_mode
        )

        self.m_src_to_dst = cs.rgb_to_rgb_matrix(
            inp.gamut, preset.target_gamut, cat_method=cat_method
        )
        self.m_dst_to_src = np.linalg.inv(self.m_src_to_dst)

        # C-1: sdr_to_sdr 子集色域（3x3 矩阵无负元素）且用户未显式强制时自动设 gamut_compress = "none"
        self.gamut_compress = (
            resolve_default_gamut_compress(preset, self.direction_mode, self.m_src_to_dst)
            if gamut_compress is None
            else gamut_compress
        )

        self.hlg_peak_nits = max(self.peak_nits, self.hdr_diffuse_nits, 100.0)
        self.inp_peak_nits = max(float(inp.peak_nits or 1000.0), self.hdr_diffuse_nits, 100.0)
        self.hlg_peak_scale = max(self.peak_nits / 100.0, 1.0)

        self.drt_params = cm.solve_rational_drt_params(
            src_max_nits=max(self.peak_nits, 200.0),
            dst_max_nits=100.0,
            mid_in=0.18,
            mid_out=0.18,
            contrast=1.0,
            sat_preserve=self.sat_preserve,
        )
        self.aces21_ts_params = cm.solve_aces21_tonescale_params(
            peak_nits=max(self.peak_nits, 100.0),
            mid_gray_in=0.18,
            mid_gray_out=0.18,
        )

        self.aces21_gc_scale = (
            1.0 if self.direction_mode == "sdr_to_sdr" else max(self.peak_nits / 100.0, 1.0)
        )
        self.cam_fwd, self.cam_inv = cm.get_rgb_to_cam16_matrices(preset.target_gamut)
        self.cusp_lut = cm.build_aces21_cusp_table(preset.target_gamut)

    def _transform_gamut_fwd(self, rgb: np.ndarray) -> np.ndarray:
        return cs.transform_rgb_gamut(
            rgb,
            self.inp.gamut,
            self.preset.target_gamut,
            cat_method=self.cat_method,
            precomputed_matrix=self.m_src_to_dst,
        )

    def _transform_gamut_inv(self, rgb: np.ndarray) -> np.ndarray:
        return cs.transform_rgb_gamut(
            rgb,
            self.preset.target_gamut,
            self.inp.gamut,
            cat_method=self.cat_method,
            precomputed_matrix=self.m_dst_to_src,
        )

    def _apply_rolloff_fwd(self, lin: np.ndarray) -> np.ndarray:
        if self.rolloff_mode == "aces_roll_white":
            return fin.aces_roll_white_fwd(lin, new_wht=0.96, width=0.25)
        if self.rolloff_mode == "soft_knee":
            return fin.soft_clip_knee_rolloff(
                lin, knee=0.88, ceiling=0.995, preserve_hue_mix=0.0
            )
        if self.rolloff_mode == "none":
            return lin
        raise ValueError(f"不支持的 rolloff_mode: {self.rolloff_mode}")

    def _apply_rolloff_rev(self, lin: np.ndarray) -> np.ndarray:
        if self.rolloff_mode == "aces_roll_white":
            return fin.aces_roll_white_rev(lin, new_wht=0.96, width=0.25)
        if self.rolloff_mode == "soft_knee":
            return fin.soft_clip_knee_rolloff_inv_scalar(lin, knee=0.88, ceiling=0.995)
        return lin

    def _apply_gc(self, rgb: np.ndarray, invert: bool) -> np.ndarray:
        if self.gamut_compress == "aces21":
            return cm.aces21_jmh_gamut_compress(
                rgb,
                self.preset.target_gamut,
                peak_scale=self.aces21_gc_scale,
                invert=invert,
            )
        if self.gamut_compress == "aces13":
            return cm.aces13_gamut_compress(rgb, invert=invert)
        if self.gamut_compress == "rational":
            return cm.apply_rational_gamut_compress(rgb, knee=0.82, limit=1.0, invert=invert)
        if self.gamut_compress == "none":
            return rgb
        raise ValueError(f"不支持的 gamut_compress: {self.gamut_compress}")

    def _decode_input(self, rgb_in: np.ndarray) -> np.ndarray:
        """C-4 & C-5: 保留相机 Log 与 YCbCr Video Range 超白/超黑裕量，支持 BT.2100 HLG 系统 OOTF。"""
        kind = self.inp.encoding_kind
        if kind == "linear":
            arr = np.asarray(rgb_in)
            return arr.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)
        if kind == "hdr_pq":
            ref_w = 203.0 if self.inp.transfer.upper() == "PQ_ST2084_203" else self.hdr_diffuse_nits
            return tf.pq_decode(rgb_in, ref_white_nits=ref_w)
        if kind == "hdr_hlg":
            return tf.hlg_display_decode(
                rgb_in, peak_nits=self.inp_peak_nits, ref_white_nits=self.hdr_diffuse_nits
            )
        # display_sdr 与 log 均不做 [0, 1] 预截断（C-4）
        return tf.decode(self.inp.transfer, rgb_in)

    def _encode_input(self, lin_src: np.ndarray) -> np.ndarray:
        """C-4 & C-5: 相机 Log 往返保留完整动态范围与负线性趾部，不误截断至 [0, 1]。"""
        kind = self.inp.encoding_kind
        if kind == "linear":
            return lin_src
        if kind == "hdr_pq":
            ref_w = 203.0 if self.inp.transfer.upper() == "PQ_ST2084_203" else self.hdr_diffuse_nits
            return tf.pq_encode(np.maximum(lin_src, 0.0), ref_white_nits=ref_w)
        if kind == "hdr_hlg":
            return tf.hlg_display_encode(
                lin_src, peak_nits=self.inp_peak_nits, ref_white_nits=self.hdr_diffuse_nits
            )
        if kind == "display_sdr":
            return tf.encode(self.inp.transfer, np.clip(lin_src, 0.0, 1.0))
        return tf.encode(self.inp.transfer, lin_src)

    def _encode_target(self, lin_dst: np.ndarray) -> np.ndarray:
        kind = self.preset.encoding_kind
        if kind == "linear":
            return lin_dst
        if kind == "hdr_pq":
            ref_w = 203.0 if self.preset.target_transfer.upper() == "PQ_ST2084_203" else self.hdr_diffuse_nits
            return tf.pq_encode(np.maximum(lin_dst, 0.0), ref_white_nits=ref_w)
        if kind == "hdr_hlg":
            return tf.hlg_display_encode(
                lin_dst, peak_nits=self.hlg_peak_nits, ref_white_nits=self.hdr_diffuse_nits
            )
        if kind == "display_sdr":
            return tf.encode(self.preset.target_transfer, np.clip(lin_dst, 0.0, 1.0))
        return tf.encode(self.preset.target_transfer, lin_dst)

    def _decode_target(self, rgb_di: np.ndarray) -> np.ndarray:
        kind = self.preset.encoding_kind
        if kind == "linear":
            arr = np.asarray(rgb_di)
            return arr.astype(np.float32 if arr.dtype == np.float32 else np.float64, copy=False)
        if kind == "hdr_pq":
            ref_w = 203.0 if self.preset.target_transfer.upper() == "PQ_ST2084_203" else self.hdr_diffuse_nits
            return tf.pq_decode(rgb_di, ref_white_nits=ref_w)
        if kind == "hdr_hlg":
            return tf.hlg_display_decode(
                rgb_di, peak_nits=self.hlg_peak_nits, ref_white_nits=self.hdr_diffuse_nits
            )
        return tf.decode(self.preset.target_transfer, rgb_di)

    def forward_to_target_linear(self, rgb_in: np.ndarray) -> np.ndarray:
        """输入信号 -> 目标色域线性光（集成 C-2 单遍 JMh ACES 2.1 与 C-3 保色相有理 DRT）。"""
        lin_src = self._decode_input(rgb_in)

        if self.direction_mode == "sdr_to_scene":
            lin_src = self._apply_rolloff_fwd(lin_src)
            if self.tone_map == "aces21":
                pre_dst = self._transform_gamut_fwd(lin_src)
                lin_dst = cm.aces21_jmh_tonescale_and_compress(
                    pre_dst,
                    self.preset.target_gamut,
                    self.aces21_ts_params,
                    apply_gamut_compress=False,
                    inverse_to_scene=True,
                )
                return self._apply_gc(lin_dst, invert=False)
            lin_scene_src = cm.invert_rational_drt_rgb(lin_src, self.drt_params)
            lin_dst = self._transform_gamut_fwd(lin_scene_src)
            return self._apply_gc(lin_dst, invert=False)

        if self.direction_mode == "sdr_to_sdr":
            lin_src = self._apply_rolloff_fwd(lin_src)
            lin_dst = self._transform_gamut_fwd(lin_src)
            lin_dst = self._apply_gc(lin_dst, invert=False)
            return np.clip(lin_dst, 0.0, 1.0)

        if self.direction_mode == "scene_to_sdr":
            lin_dst = self._transform_gamut_fwd(lin_src)
            if self.tone_map == "aces21":
                if self.gamut_compress in ("aces13", "rational"):
                    lin_dst = self._apply_gc(lin_dst, invert=False)
                lin_disp = cm.aces21_jmh_tonescale_and_compress(
                    lin_dst,
                    self.preset.target_gamut,
                    self.aces21_ts_params,
                    apply_gamut_compress=(self.gamut_compress == "aces21"),
                    inverse_to_scene=False,
                )
            else:
                lin_dst = self._apply_gc(lin_dst, invert=False)
                lin_disp = cm.apply_rational_drt_rgb(lin_dst, self.drt_params)
            return np.clip(self._apply_rolloff_fwd(lin_disp), 0.0, 1.0)

        # scene_to_scene
        lin_dst = self._transform_gamut_fwd(lin_src)
        return self._apply_gc(lin_dst, invert=False)

    def forward_display_to_di(self, rgb_in: np.ndarray) -> np.ndarray:
        """输入信号 -> 目标编码信号（兼容旧接口名）。"""
        lin_dst = self.forward_to_target_linear(rgb_in)
        return self._encode_target(lin_dst)

    def inverse_di_to_display(self, rgb_di: np.ndarray) -> np.ndarray:
        """目标编码信号 -> 源信号精确闭式逆变换（供监看还原 .cube LUT 与往返精度检验）。"""
        lin_dst = self._decode_target(rgb_di)

        if self.direction_mode == "sdr_to_scene":
            # sdr_to_scene 的有效正向场景线性恒 >= 0；对 .cube 网格中低于相机 Log 黑位的负线性节点或 DCT 振铃做非负保护，防止负值进入逆色域矩阵/CAM16 产生伪色度抬黑
            lin_dst = np.maximum(lin_dst, 0.0)
            lin_dst = self._apply_gc(lin_dst, invert=True)
            if self.tone_map == "aces21":
                pre_dst = cm.aces21_jmh_tonescale_and_compress_inverse(
                    lin_dst,
                    self.preset.target_gamut,
                    self.aces21_ts_params,
                    apply_gamut_compress=False,
                    from_scene_master=True,
                )
                lin_disp = self._transform_gamut_inv(pre_dst)
            else:
                lin_scene_src = self._transform_gamut_inv(lin_dst)
                lin_disp = cm.apply_rational_drt_rgb(lin_scene_src, self.drt_params)
            lin_disp = self._apply_rolloff_rev(lin_disp)
            return self._encode_input(lin_disp)

        if self.direction_mode == "sdr_to_sdr":
            lin_dst = self._apply_gc(lin_dst, invert=True)
            lin_src = self._transform_gamut_inv(lin_dst)
            lin_src = self._apply_rolloff_rev(lin_src)
            return self._encode_input(lin_src)

        if self.direction_mode == "scene_to_sdr":
            lin_disp = self._apply_rolloff_rev(lin_dst)
            if self.tone_map == "aces21":
                lin_scene_dst = cm.aces21_jmh_tonescale_and_compress_inverse(
                    lin_disp,
                    self.preset.target_gamut,
                    self.aces21_ts_params,
                    apply_gamut_compress=(self.gamut_compress == "aces21"),
                    from_scene_master=False,
                )
                if self.gamut_compress in ("aces13", "rational"):
                    lin_scene_dst = self._apply_gc(lin_scene_dst, invert=True)
            else:
                lin_scene_dst = cm.invert_rational_drt_rgb(lin_disp, self.drt_params)
                lin_scene_dst = self._apply_gc(lin_scene_dst, invert=True)
            lin_src = self._transform_gamut_inv(lin_scene_dst)
            return self._encode_input(lin_src)

        # scene_to_scene
        lin_dst = self._apply_gc(lin_dst, invert=True)
        lin_src = self._transform_gamut_inv(lin_dst)
        return self._encode_input(lin_src)


def _resolve_input_yuv_params(
    info: MediaProbeInfo, inp: InputProfile, full_range_override: Optional[bool]
) -> Tuple[bool, str]:
    if full_range_override is not None:
        is_full_range = full_range_override
    elif info.color_range in ("pc", "jpeg", "full"):
        is_full_range = True
    elif info.color_range in ("tv", "mpeg", "limited"):
        is_full_range = False
    else:
        is_full_range = inp.default_full_range

    ycbcr_mat = inp.ycbcr_matrix
    if info.color_space in ("bt470bg", "smpte170m"):
        ycbcr_mat = "BT601"
    elif info.color_space in ("bt2020nc", "bt2020c"):
        ycbcr_mat = "BT2020"
    return is_full_range, ycbcr_mat


def _read_exact_into(stream, mv: memoryview) -> int:
    """P-3: 循环填满目标 memoryview，返回实际读取字节数（零临时 bytes 分配）。"""
    total = 0
    n = len(mv)
    while total < n:
        got = stream.readinto(mv[total:])
        if not got:
            break
        total += got
    return total


def _spawn_ffmpeg_reader(cmd: List[str]) -> Tuple[subprocess.Popen, threading.Thread, List[bytes]]:
    """M-5: 启动 FFmpeg 读取子进程并挂载后台守护线程实时排空 stderr。"""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    chunks: List[bytes] = []

    def _drain() -> None:
        if proc.stderr is None:
            return
        try:
            while True:
                b = proc.stderr.read(4096)
                if not b:
                    break
                chunks.append(b)
        except Exception:
            pass

    t = threading.Thread(target=_drain, daemon=True)
    t.start()
    return proc, t, chunks


def _close_ffmpeg_reader(
    proc: subprocess.Popen,
    err_thread: threading.Thread,
    err_chunks: List[bytes],
    *,
    truncated: bool,
) -> None:
    """M-5: 安全回收 FFmpeg 读取子进程；若非主动截断 (--max-frames) 则严格校验 returncode == 0。"""
    if proc.stdout:
        proc.stdout.close()
    if truncated and proc.poll() is None:
        proc.terminate()
    ret = proc.wait()
    err_thread.join(timeout=3.0)
    if proc.stderr:
        proc.stderr.close()
    if not truncated and ret != 0:
        err_txt = b"".join(err_chunks).decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"FFmpeg 输入解码异常中断 (exit {ret}): {err_txt}")


def _iter_raw_frames_for_metal(
    info: MediaProbeInfo,
    inp: InputProfile,
    *,
    chroma_mode: str,
    full_range_override: Optional[bool],
    max_frames: Optional[int],
    gpu: Optional[mb.MetalGPUContext] = None,
    slot_mod: int = 2,
) -> Iterator[Tuple[str, object, int, bool, str]]:
    """
    面向 Apple Metal GPU 的零拷贝流式读取器 (M-3, M-5, P-3):
    当提供 gpu 上下文时，直接通过 proc.stdout.readinto 写入 MTLResourceStorageModeShared 统一内存槽位，
    彻底省去 Python bytes -> np.frombuffer -> C++ memcpy 三重内存搬运。
    """
    is_full_range, ycbcr_mat = _resolve_input_yuv_params(info, inp, full_range_override)
    if info.is_image:
        f32 = decode_still_image_float(info, dtype=np.float32)
        u16 = np.rint(np.clip(f32, 0.0, 1.0) * 65535.0).astype("<u2")
        if gpu is not None:
            sh = gpu.get_shared_rgb16_array(0)
            np.copyto(sh, u16)
            yield ("rgb16", None, 16, True, ycbcr_mat)
        else:
            yield ("rgb16", u16, 16, True, ycbcr_mat)
        return

    use_raw_420 = (info.subsampling == "420") and (
        chroma_mode in ("auto", "wgif", "guided", "guided_rgb", "cosited")
    )
    H, W = info.height, info.width
    if use_raw_420:
        is_10bit = info.bit_depth >= 10
        out_pix = "yuv420p10le" if is_10bit else "yuv420p"
        dtype = np.dtype("<u2") if is_10bit else np.dtype("u1")
        src_bits = 10 if is_10bit else 8
        ch, cw = (H + 1) // 2, (W + 1) // 2
        y_count = H * W
        c_count = ch * cw
        bps = 2 if is_10bit else 1
        y_bytes = y_count * bps
        c_bytes = c_count * bps
        frame_bytes = y_bytes + 2 * c_bytes

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            info.path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            out_pix,
            "pipe:1",
        ]
        proc, err_t, err_chunks = _spawn_ffmpeg_reader(cmd)
        assert proc.stdout is not None
        count = 0
        truncated = False
        try:
            while True:
                if max_frames is not None and count >= max_frames:
                    truncated = True
                    break
                if gpu is not None:
                    slot = count % slot_mod
                    y_sh, cb_sh, cr_sh = gpu.get_shared_420_arrays(slot, src_bits)
                    got_y = _read_exact_into(proc.stdout, memoryview(y_sh).cast("B"))
                    if got_y == 0:
                        break
                    got_cb = _read_exact_into(proc.stdout, memoryview(cb_sh).cast("B"))
                    got_cr = _read_exact_into(proc.stdout, memoryview(cr_sh).cast("B"))
                    if got_y < y_bytes or got_cb < c_bytes or got_cr < c_bytes:
                        break
                    yield ("420", (y_sh, cb_sh, cr_sh), src_bits, is_full_range, ycbcr_mat)
                else:
                    raw = proc.stdout.read(frame_bytes)
                    if len(raw) < frame_bytes:
                        break
                    buf = np.frombuffer(raw, dtype=dtype)
                    y_raw = buf[:y_count].reshape((H, W))
                    cb_raw = buf[y_count : y_count + c_count].reshape((ch, cw))
                    cr_raw = buf[y_count + c_count :].reshape((ch, cw))
                    yield ("420", (y_raw, cb_raw, cr_raw), src_bits, is_full_range, ycbcr_mat)
                count += 1
        except BaseException:
            truncated = True
            raise
        finally:
            _close_ffmpeg_reader(proc, err_t, err_chunks, truncated=truncated)
        return

    frame_bytes = H * W * 3 * 2
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        info.path,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "pipe:1",
    ]
    proc, err_t, err_chunks = _spawn_ffmpeg_reader(cmd)
    assert proc.stdout is not None
    count = 0
    truncated = False
    try:
        while True:
            if max_frames is not None and count >= max_frames:
                truncated = True
                break
            if gpu is not None:
                slot = count % slot_mod
                rgb_sh = gpu.get_shared_rgb16_array(slot)
                got = _read_exact_into(proc.stdout, memoryview(rgb_sh).cast("B"))
                if got < frame_bytes:
                    break
                yield ("rgb16", rgb_sh, 16, True, ycbcr_mat)
            else:
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                u16 = np.frombuffer(raw, dtype="<u2").reshape((H, W, 3))
                yield ("rgb16", u16, 16, True, ycbcr_mat)
            count += 1
    except BaseException:
        truncated = True
        raise
    finally:
        _close_ffmpeg_reader(proc, err_t, err_chunks, truncated=truncated)


def _iter_input_frames_rgb(
    info: MediaProbeInfo,
    inp: InputProfile,
    *,
    chroma_mode: str,
    wgif_radius: int,
    wgif_eps: float,
    full_range_override: Optional[bool],
    max_frames: Optional[int],
) -> Iterator[np.ndarray]:
    """M-3, M-5 & P-5: 全流式 float32 输入解码器（静帧真 16-bit/float 解码 + 视频异步 stderr 排空）。"""
    if info.is_image:
        yield decode_still_image_float(info, dtype=np.float32)
        return

    use_raw_420 = (info.subsampling == "420") and (
        chroma_mode in ("auto", "wgif", "guided", "guided_rgb", "cosited")
    )
    is_full_range, ycbcr_mat = _resolve_input_yuv_params(info, inp, full_range_override)

    if use_raw_420:
        is_10bit = info.bit_depth >= 10
        out_pix = "yuv420p10le" if is_10bit else "yuv420p"
        dtype = np.dtype("<u2") if is_10bit else np.dtype("u1")
        src_bits = 10 if is_10bit else 8
        H, W = info.height, info.width
        ch, cw = (H + 1) // 2, (W + 1) // 2
        y_count = H * W
        c_count = ch * cw
        bytes_per_sample = 2 if is_10bit else 1
        frame_bytes = (y_count + 2 * c_count) * bytes_per_sample
        frame_buf = bytearray(frame_bytes)
        frame_mv = memoryview(frame_buf)

        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            info.path,
            "-f",
            "rawvideo",
            "-pix_fmt",
            out_pix,
            "pipe:1",
        ]
        proc, err_t, err_chunks = _spawn_ffmpeg_reader(cmd)
        assert proc.stdout is not None
        count = 0
        truncated = False
        try:
            while True:
                if max_frames is not None and count >= max_frames:
                    truncated = True
                    break
                got = _read_exact_into(proc.stdout, frame_mv)
                if got < frame_bytes:
                    break
                buf = np.frombuffer(frame_mv, dtype=dtype)
                y_raw = buf[:y_count].reshape((H, W))
                cb_raw = buf[y_count : y_count + c_count].reshape((ch, cw))
                cr_raw = buf[y_count + c_count :].reshape((ch, cw))
                Y, Cb_h, Cr_h = fin.normalize_yuv_planes(
                    y_raw,
                    cb_raw,
                    cr_raw,
                    bit_depth=src_bits,
                    full_range=is_full_range,
                    dtype=np.float32,
                )
                if chroma_mode == "cosited":
                    Y_f, Cb_f, Cr_f = fin.unpack_yuv420_to_444_cosited(Y, Cb_h, Cr_h)
                else:
                    use_wgif = chroma_mode in ("auto", "wgif")
                    Y_f, Cb_f, Cr_f = fin.reconstruct_420_to_444_guided(
                        Y,
                        Cb_h,
                        Cr_h,
                        radius=wgif_radius,
                        eps=wgif_eps,
                        use_wgif=use_wgif,
                        chroma_mode=chroma_mode,
                        ycbcr_matrix=ycbcr_mat,
                    )
                yield fin.ycbcr_to_rgb(Y_f, Cb_f, Cr_f, matrix=ycbcr_mat)
                count += 1
        except BaseException:
            truncated = True
            raise
        finally:
            _close_ffmpeg_reader(proc, err_t, err_chunks, truncated=truncated)
        return

    H, W = info.height, info.width
    frame_bytes = H * W * 3 * 2
    frame_buf = bytearray(frame_bytes)
    frame_mv = memoryview(frame_buf)
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        info.path,
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb48le",
        "pipe:1",
    ]
    proc, err_t, err_chunks = _spawn_ffmpeg_reader(cmd)
    assert proc.stdout is not None
    count = 0
    truncated = False
    inv_u16 = np.float32(1.0 / 65535.0)
    try:
        while True:
            if max_frames is not None and count >= max_frames:
                truncated = True
                break
            got = _read_exact_into(proc.stdout, frame_mv)
            if got < frame_bytes:
                break
            arr = (
                np.frombuffer(frame_mv, dtype="<u2").reshape((H, W, 3)).astype(np.float32)
                * inv_u16
            )
            yield arr
            count += 1
    except BaseException:
        truncated = True
        raise
    finally:
        _close_ffmpeg_reader(proc, err_t, err_chunks, truncated=truncated)


def _apply_spatial_prep(
    rgb: np.ndarray, config: PipelineConfig, frame_idx: int
) -> np.ndarray:
    out = rgb
    if config.deband and config.deband_mode != "none":
        if config.deband_mode == "single_radius":
            out = fin.single_radius_deband(
                out, edge_thr=0.015, radius=8, seed=1 + frame_idx * 13
            )
        else:
            out = fin.multi_radius_stochastic_deband(
                out,
                radii=(6, 12, 18),
                thresholds=(0.010, 0.015, 0.020),
                seed=1234 + frame_idx * 31,
            )
    if config.bm3d_sigma > 0.0:
        out = vc.bm3d_denoise(out, sigma=config.bm3d_sigma)
    if config.highlight_reconstruct:
        out = fin.reconstruct_clipped_highlights(out)
    return out


def _iter_temporally_enhanced_frames(
    frame_iter: Iterator[np.ndarray], config: PipelineConfig, ycbcr_matrix: str
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """
    常量内存 O(R) 流式滑动窗口时域增强 (V-1 & V-2):
    在 Y < 0.12 暗部自动收窄时域门限保住下颌线/衣褶轮廓，结合 3x3 Patch SAD 与双向光流遮挡掩码。
    """
    if not config.deflicker:
        for idx, raw_rgb in enumerate(frame_iter):
            yield idx, raw_rgb, _apply_spatial_prep(raw_rgb, config, idx)
        return

    R = max(1, int(config.deflicker_radius))
    win_raw: deque[Tuple[int, np.ndarray]] = deque()
    win_yuv: deque[Tuple[int, np.ndarray]] = deque()
    flow_cache: dict[Tuple[int, int], np.ndarray] = {}

    def _ensure_pair_flows(i_prev: int, yuv_prev: np.ndarray, i_next: int, yuv_next: np.ndarray) -> None:
        if (i_prev, i_next) not in flow_cache:
            y0 = yuv_prev[..., 0]
            y1 = yuv_next[..., 0]
            flow_cache[(i_prev, i_next)] = vc.tvl1_optical_flow_proxy(
                y0, y1, max_dim=240, warps=3, iters=20
            ).astype(np.float32)
            flow_cache[(i_next, i_prev)] = vc.tvl1_optical_flow_proxy(
                y1, y0, max_dim=240, warps=3, iters=20
            ).astype(np.float32)

    def _emit_center(center_pos: int) -> Tuple[int, np.ndarray, np.ndarray]:
        c_idx, c_raw = win_raw[center_pos]
        sub_yuv = [item[1] for item in win_yuv]
        sub_indices = [item[0] for item in win_yuv]
        m = len(sub_yuv)
        sub_fwd: List[Optional[np.ndarray]] = [None] * m
        sub_bwd: List[Optional[np.ndarray]] = [None] * m
        for k in range(m - 1):
            a_i, b_i = sub_indices[k], sub_indices[k + 1]
            sub_fwd[k] = flow_cache.get((a_i, b_i))
            sub_bwd[k + 1] = flow_cache.get((b_i, a_i))
        fused_yuv = vc.temporal_nlm_denoise(
            sub_yuv,
            center_idx=center_pos,
            flows_fwd=sub_fwd,
            flows_bwd=sub_bwd,
            luma_thr=0.035,
            chroma_thr=0.05,
            temporal_decay=0.85,
            accel_penalty=5.0,
            shadow_protect=True,
        )
        fused_rgb = fin.ycbcr_to_rgb(
            fused_yuv[..., 0], fused_yuv[..., 1], fused_yuv[..., 2], matrix=ycbcr_matrix
        )
        return c_idx, c_raw, fused_rgb

    def _prune_flows(min_keep_idx: int) -> None:
        stale = [k for k in flow_cache if k[0] < min_keep_idx or k[1] < min_keep_idx]
        for k in stale:
            del flow_cache[k]

    next_emit_idx = 0
    for idx, raw_rgb in enumerate(frame_iter):
        sp = _apply_spatial_prep(raw_rgb, config, idx)
        yuv = fin.rgb_to_ycbcr(sp, matrix=ycbcr_matrix).astype(np.float32)
        if win_yuv:
            _ensure_pair_flows(win_yuv[-1][0], win_yuv[-1][1], idx, yuv)
        win_raw.append((idx, raw_rgb.astype(np.float32, copy=False)))
        win_yuv.append((idx, yuv))

        while win_raw and idx >= next_emit_idx + R:
            center_pos = next_emit_idx - win_raw[0][0]
            yield _emit_center(center_pos)
            next_emit_idx += 1
            while win_raw and win_raw[0][0] < next_emit_idx - R:
                win_raw.popleft()
                win_yuv.popleft()
            if win_raw:
                _prune_flows(win_raw[0][0])

    while win_raw and next_emit_idx <= win_raw[-1][0]:
        center_pos = next_emit_idx - win_raw[0][0]
        yield _emit_center(center_pos)
        next_emit_idx += 1
        while win_raw and win_raw[0][0] < next_emit_idx - R:
            win_raw.popleft()
            win_yuv.popleft()
        if win_raw:
            _prune_flows(win_raw[0][0])


def _format_x265_master_display(cdef: cs.ColorSpaceDef, max_nits: float, min_nits: float = 0.005) -> str:
    s5 = lambda v: int(round(v * 50000.0))
    s4 = lambda v: int(round(v * 10000.0))
    return (
        f"G({s5(cdef.gx)},{s5(cdef.gy)})"
        f"B({s5(cdef.bx)},{s5(cdef.by)})"
        f"R({s5(cdef.rx)},{s5(cdef.ry)})"
        f"WP({s5(cdef.wx)},{s5(cdef.wy)})"
        f"L({s4(max_nits)},{s4(min_nits)})"
    )


def convert_ai_to_di(
    input_path: str | Path,
    output_path: str | Path,
    config: PipelineConfig | None = None,
    progress_cb: Optional[Callable[[int, int], None]] = None,
    metal_pool: Optional[mb.MetalContextPool] = None,
) -> dict:
    """执行完整的全色彩编码转换任务（支持 Rec.709 / BT.2020 / Adobe RGB / P3 / HDR10 PQ / HLG / Camera Log / ACES）。"""
    cfg = config or PipelineConfig()
    if cfg.input_profile not in INPUT_PROFILES:
        raise ValueError(f"未知 input_profile: {cfg.input_profile}")

    inp = INPUT_PROFILES[cfg.input_profile]
    preset = resolve_effective_preset(cfg)
    codec = cfg.codec or preset.default_codec
    if codec not in SUPPORTED_CODECS:
        raise ValueError(f"不支持的编码器 codec: {codec}")
    codec_info = SUPPORTED_CODECS[codec]
    is_seq = bool(codec_info["is_sequence"])

    info = probe_media(input_path)
    out_path = Path(output_path)
    if is_seq:
        ext_map = {"exr16f": ".exr", "dpx10": ".dpx", "dpx16": ".dpx", "tiff16": ".tif", "png16": ".png"}
        if info.is_image and out_path.suffix.lower() in (".exr", ".dpx", ".tif", ".tiff", ".png"):
            seq_dir = out_path.parent
            single_file_path: Optional[Path] = out_path
        else:
            seq_dir = out_path
            seq_dir.mkdir(parents=True, exist_ok=True)
            single_file_path = None
        sidecar_base = (
            out_path.with_suffix("")
            if single_file_path is not None
            else seq_dir / f"{Path(input_path).stem}_{preset.id}"
        )
        seq_ext = ext_map[codec]
    else:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        seq_dir = out_path.parent
        single_file_path = None
        sidecar_base = out_path.with_suffix("")
        seq_ext = ""

    effective_rolloff = (
        "none"
        if (inp.encoding_kind == "display_sdr" and preset.encoding_kind == "display_sdr" and cfg.rolloff_mode == "aces_roll_white")
        else cfg.rolloff_mode
    )
    transform = ColorTransformCore(
        inp,
        preset,
        src_max_nits=cfg.src_max_nits,
        hdr_diffuse_nits=cfg.hdr_diffuse_nits,
        rolloff_mode=effective_rolloff,
        tone_map=cfg.tone_map,
        sat_preserve=cfg.sat_preserve,
        gamut_compress=cfg.gamut_compress,
        cat_method=cfg.cat_method,
    )

    target_bit_depth = cfg.dither_bit_depth or int(codec_info["bit_depth"])
    apply_dither = (
        cfg.dither
        and (not preset.is_linear_scene)
        and (codec not in ("exr16f", "tiff16", "png16"))
    )
    blue_tile = fin.get_cached_blue_noise_tile(128, 2025) if apply_dither else None
    tc_base, tc_is_df = _parse_timecode(cfg.timecode)
    is_drop_frame = tc_is_df and (int(round(info.fps)) in (30, 60))
    tc_sep = ";" if is_drop_frame else ":"
    ff_timecode = f"{tc_base[0]:02d}:{tc_base[1]:02d}:{tc_base[2]:02d}{tc_sep}{tc_base[3]:02d}"
    primaries8 = cs.primaries_tuple8(preset.target_gamut)

    mastering_display_key = (
        "REC2020"
        if preset.target_gamut == "REC2020"
        else ("REC709" if preset.target_gamut == "REC709" else "P3_D65")
    )
    mdef = cs.COLOR_SPACES[mastering_display_key]
    hdr_master_x265 = (
        _format_x265_master_display(mdef, transform.peak_nits)
        if (codec == "hevc10" and preset.encoding_kind == "hdr_pq")
        else None
    )

    frame_count = 0
    banding_before_sum = 0.0
    banding_after_sum = 0.0
    banding_samples = 0
    roundtrip_mae_sum = 0.0
    roundtrip_max_err = 0.0
    roundtrip_samples = 0
    out_min_val = float("inf")
    out_max_val = float("-inf")
    measured_max_cll_nits = 0.0
    measured_max_fall_nits = 0.0
    written_files: List[str] = []
    last_exr_meta: Optional[dict] = None
    auto_cdl_sample_lin: Optional[np.ndarray] = None

    src_cs_def = cs.COLOR_SPACES[inp.gamut]
    dst_cs_def = cs.COLOR_SPACES[preset.target_gamut]
    cross_wp = (src_cs_def.wx, src_cs_def.wy) != (dst_cs_def.wx, dst_cs_def.wy)
    is_exr_still = info.is_image and Path(info.path).suffix.lower() == ".exr"

    backend_req = (cfg.backend or "auto").lower()
    if backend_req not in ("auto", "metal", "cpu"):
        raise ValueError(f"不支持的 backend: {cfg.backend}（可选 auto | metal | cpu）")
    metal_ok, metal_reason = mb.metal_supports_pipeline(
        input_transfer=inp.transfer,
        target_transfer=preset.target_transfer,
        bm3d_sigma=cfg.bm3d_sigma,
        deband_mode=cfg.deband_mode if cfg.deband else "none",
        deflicker=cfg.deflicker,
        deflicker_radius=cfg.deflicker_radius,
        chroma_mode=cfg.chroma_mode if cfg.chroma_mode != "direct" else "cosited",
        cat_method=cfg.cat_method,
        cross_whitepoint=cross_wp,
    )
    if is_exr_still and backend_req == "auto":
        metal_ok = False
        metal_reason = "EXR 高动态静帧优先走 CPU 原生浮点解码保留 >1.0 超白"
    if backend_req == "metal" and not metal_ok:
        raise RuntimeError(f"已指定 --backend metal，但当前环境或配置不可用: {metal_reason}")
    use_metal = (backend_req == "metal") or (backend_req == "auto" and metal_ok)
    compute_backend_label = (
        f"metal ({mb.metal_device_name() or 'Apple Silicon'})"
        if use_metal
        else "cpu (NumPy)"
    )

    t_start = time.perf_counter()

    # M-1 & M-2: 软件编码器一律走 TV Range YCbCr 单次蓝噪声量化直通；
    # 对不支持真实 VideoToolbox 会话的环境（如 macOS VM）自动平滑回退 prores_ks；
    # 对 HDR10 hevc10 使用临时平面文件先汇总精确全片实测 MaxCLL/MaxFALL 再启动 x265 SEI 编码
    effective_hw_encode = bool(
        cfg.hw_encode
        and codec in ("prores4444", "prores4444xq", "prores422hq")
        and is_prores_videotoolbox_available()
    )
    use_direct_yuv = (not is_seq) and (not effective_hw_encode)
    chroma_siting = (
        "topleft"
        if (codec == "hevc10" and preset.target_gamut == "REC2020")
        else "mpeg2"
    )
    out_ycbcr_mat = "BT2020" if preset.nclc_hint[2] == 9 else "BT709"
    defer_hdr_hevc = (
        not is_seq
        and use_direct_yuv
        and codec == "hevc10"
        and preset.encoding_kind in ("hdr_pq", "hdr_hlg")
    )
    tmp_hdr_yuv_path: Optional[Path] = None
    tmp_hdr_yuv_fp = None

    ffmpeg_writer: Optional[FFmpegMasterWriter] = None
    if not is_seq and not defer_hdr_hevc:
        ffmpeg_writer = FFmpegMasterWriter(
            output_path=out_path,
            width=info.width,
            height=info.height,
            fps=info.fps,
            codec=codec,
            nclc=preset.nclc_hint,
            timecode=ff_timecode,
            audio_source=input_path if (cfg.keep_audio and info.has_audio) else None,
            hdr_master_display_x265=hdr_master_x265,
            hdr_max_cll_x265=None,
            hw_encode=effective_hw_encode,
            direct_yuv=use_direct_yuv,
            chroma_siting=chroma_siting,
        )
    elif defer_hdr_hevc:
        tmp_hdr_yuv_path = out_path.with_name(f".{out_path.name}.{int(time.time()*1000)}.yuv.tmp")
        tmp_hdr_yuv_fp = open(tmp_hdr_yuv_path, "wb")

    def _emit_video_planes(y_p: np.ndarray, cb_p: np.ndarray, cr_p: np.ndarray) -> None:
        if tmp_hdr_yuv_fp is not None:
            tmp_hdr_yuv_fp.write(memoryview(np.ascontiguousarray(y_p, dtype="<u2")))
            tmp_hdr_yuv_fp.write(memoryview(np.ascontiguousarray(cb_p, dtype="<u2")))
            tmp_hdr_yuv_fp.write(memoryview(np.ascontiguousarray(cr_p, dtype="<u2")))
        else:
            assert ffmpeg_writer is not None
            ffmpeg_writer.write_yuv_planes(y_p, cb_p, cr_p)

    def _write_seq_frame(idx: int, di_arr: np.ndarray) -> None:
        nonlocal last_exr_meta
        tc_cur = _increment_timecode(tc_base, idx, info.fps, drop_frame=is_drop_frame)
        frame_file = (
            single_file_path
            if single_file_path is not None
            else seq_dir / f"{Path(input_path).stem}_{idx:06d}{seq_ext}"
        )
        if codec == "exr16f":
            last_exr_meta = write_exr_half(
                frame_file,
                di_arr,
                primaries_8=primaries8,
                fps_num=info.fps_num,
                fps_den=info.fps_den,
                timecode_hmsf=tc_cur,
                drop_frame=is_drop_frame,
                is_aces_ap0=preset.is_aces_ap0,
                compression="ZIP",
            )
        elif codec in ("dpx10", "dpx16"):
            write_dpx2(
                frame_file,
                di_arr,
                bit_depth=10 if codec == "dpx10" else 16,
                transfer_code=preset.dpx_transfer_code,
                colorimetric_code=preset.dpx_colorimetric_code,
                fps=info.fps,
                timecode_hmsf=tc_cur,
                drop_frame=is_drop_frame,
            )
        elif codec == "tiff16":
            write_rgb16_image(frame_file, di_arr, fmt="tiff")
        elif codec == "png16":
            write_rgb16_image(frame_file, di_arr, fmt="png")
        written_files.append(str(frame_file))

    try:
        if use_metal:
            subsampling_str = str(codec_info["subsampling"])
            if is_seq:
                output_mode = 1
                metal_dither = apply_dither
            elif use_direct_yuv and subsampling_str == "444":
                output_mode = 2
                metal_dither = apply_dither
            elif use_direct_yuv:
                output_mode = 1
                metal_dither = False
            else:
                output_mode = 0
                metal_dither = False

            enable_deband = cfg.deband and (cfg.deband_mode != "none")
            df_radius = max(1, int(cfg.deflicker_radius)) if cfg.deflicker else 0
            total_expected = cfg.max_frames or info.nb_frames
            eff_chroma_mode = cfg.chroma_mode if cfg.chroma_mode != "direct" else "cosited"

            owns_gpu = metal_pool is None
            gpu = (
                metal_pool.acquire(
                    info.width, info.height, deflicker_radius=df_radius, blue_tile=blue_tile
                )
                if metal_pool is not None
                else mb.MetalGPUContext(
                    info.width, info.height, deflicker_radius=df_radius, blue_tile=blue_tile
                )
            )
            try:
                gpu.set_cusp_lut(transform.cusp_lut)

                def _make_cp(frame_idx: int) -> mb.ColorTransformParamsC:
                    return gpu.build_color_params(
                        direction_mode=transform.direction_mode,
                        input_transfer=inp.transfer,
                        target_transfer=preset.target_transfer,
                        rolloff_mode=transform.rolloff_mode,
                        gamut_compress=transform.gamut_compress,
                        apply_dither=metal_dither,
                        dither_bits=target_bit_depth,
                        frame_idx=frame_idx,
                        output_mode=output_mode,
                        out_ycbcr_matrix=out_ycbcr_mat,
                        drt_c1=transform.drt_params.c1,
                        drt_c2=transform.drt_params.c2,
                        drt_c3=transform.drt_params.c3,
                        drt_contrast=transform.drt_params.contrast,
                        drt_sat_preserve=transform.drt_params.sat_preserve,
                        drt_dst_max=transform.drt_params.dst_max,
                        hdr_diffuse_nits=transform.hdr_diffuse_nits,
                        hlg_peak_nits=transform.hlg_peak_nits,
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

                def _handle_metal_output(
                    out_idx: int,
                    out_arr: np.ndarray,
                    sample_raw_rgb: Optional[np.ndarray],
                ) -> None:
                    nonlocal frame_count, out_min_val, out_max_val, auto_cdl_sample_lin
                    nonlocal measured_max_cll_nits, measured_max_fall_nits
                    nonlocal banding_before_sum, banding_after_sum, banding_samples
                    nonlocal roundtrip_mae_sum, roundtrip_max_err, roundtrip_samples

                    # P-2: 直接读取 GPU 片上 Threadgroup 归约得到的全帧统计量
                    fs = gpu.last_frame_stats
                    out_min_val = min(out_min_val, float(fs.min_val))
                    out_max_val = max(out_max_val, float(fs.max_val))
                    if preset.encoding_kind in ("hdr_pq", "hdr_hlg"):
                        measured_max_cll_nits = max(measured_max_cll_nits, float(fs.max_cll_nits))
                        measured_max_fall_nits = max(measured_max_fall_nits, float(fs.max_fall_nits))

                    if cfg.auto_cdl and auto_cdl_sample_lin is None and sample_raw_rgb is not None:
                        auto_cdl_sample_lin = transform._decode_input(sample_raw_rgb)

                    is_sample = (out_idx == 0) or (out_idx % 60 == 0)
                    if is_sample:
                        if output_mode == 2:
                            shift = max(target_bit_depth - 8, 2)
                            Y_n, Cb_n, Cr_n = fin.normalize_yuv_planes(
                                out_arr[0], out_arr[1], out_arr[2],
                                bit_depth=8 + shift, full_range=False, dtype=np.float64,
                            )
                            di_f64 = fin.ycbcr_to_rgb(Y_n, Cb_n, Cr_n, matrix=out_ycbcr_mat)
                        elif output_mode == 0:
                            di_f64 = out_arr.astype(np.float64) / 65535.0
                        else:
                            di_f64 = out_arr.astype(np.float64)

                        restored = transform.inverse_di_to_display(di_f64)
                        banding_after_sum += estimate_banding_index(np.clip(restored, 0.0, 1.0))
                        if sample_raw_rgb is not None:
                            banding_before_sum += estimate_banding_index(np.clip(sample_raw_rgb, 0.0, 1.0))
                            if cfg.verify_roundtrip and not enable_deband and not cfg.deflicker:
                                valid_mask = (sample_raw_rgb >= 0.01) & (sample_raw_rgb <= 0.98)
                                if np.any(valid_mask):
                                    diff = np.abs(restored[valid_mask] - sample_raw_rgb[valid_mask])
                                    roundtrip_mae_sum += float(np.mean(diff))
                                    roundtrip_max_err = max(roundtrip_max_err, float(np.max(diff)))
                                    roundtrip_samples += 1
                            elif cfg.verify_roundtrip:
                                re_di = transform.forward_display_to_di(np.clip(restored, 0.0, 1.0))
                                diff = np.abs(re_di - di_f64)
                                roundtrip_mae_sum += float(np.mean(diff))
                                roundtrip_max_err = max(roundtrip_max_err, float(np.max(diff)))
                                roundtrip_samples += 1
                        else:
                            banding_before_sum += estimate_banding_index(np.clip(restored, 0.0, 1.0))
                        banding_samples += 1

                    if is_seq:
                        _write_seq_frame(out_idx, out_arr)
                    elif output_mode == 2:
                        assert ffmpeg_writer is not None
                        ffmpeg_writer.write_yuv444_planar_u16(out_arr)
                    elif use_direct_yuv:
                        y_p, cb_p, cr_p = fin.quantize_rgb_to_tv_ycbcr_planes(
                            out_arr,
                            matrix=out_ycbcr_mat,
                            bit_depth=target_bit_depth,
                            subsampling=subsampling_str,
                            chroma_siting=chroma_siting,
                            apply_dither=apply_dither,
                            tile=blue_tile,
                            temporal_frame_idx=out_idx,
                        )
                        _emit_video_planes(y_p, cb_p, cr_p)
                    else:
                        assert ffmpeg_writer is not None
                        ffmpeg_writer.write_frame_u16(out_arr)

                    frame_count += 1
                    if progress_cb:
                        progress_cb(frame_count, total_expected)

                def _decode_sample_raw_rgb(
                    kind: str, payload: Any, slot: int, src_bits: int, is_full: bool, ymat: str
                ) -> np.ndarray:
                    if kind == "420":
                        planes: Tuple[np.ndarray, np.ndarray, np.ndarray] = (
                            payload if payload is not None else gpu.get_shared_420_arrays(slot, src_bits)
                        )
                        y_raw, cb_raw, cr_raw = planes
                        Yf, Cbh, Crh = fin.normalize_yuv_planes(
                            y_raw, cb_raw, cr_raw, bit_depth=src_bits, full_range=is_full
                        )
                        Y4, Cb4, Cr4 = fin.unpack_yuv420_to_444_cosited(Yf, Cbh, Crh)
                        return fin.ycbcr_to_rgb(Y4, Cb4, Cr4, matrix=ymat)
                    arr16 = payload if payload is not None else gpu.get_shared_rgb16_array(slot)
                    return np.asarray(arr16, dtype=np.float64) / 65535.0

                slot_mod = (2 * df_radius + 1) if cfg.deflicker else 2
                raw_metal_iter = _iter_raw_frames_for_metal(
                    info,
                    inp,
                    chroma_mode=eff_chroma_mode,
                    full_range_override=cfg.full_range_input,
                    max_frames=cfg.max_frames,
                    gpu=gpu,
                    slot_mod=slot_mod,
                )

                if not cfg.deflicker:
                    pending: Optional[Tuple[int, int, Optional[np.ndarray]]] = None
                    for idx, (kind, payload, src_bits, is_full, ymat) in enumerate(raw_metal_iter):
                        bank = idx & 1
                        sample_rgb = (
                            _decode_sample_raw_rgb(kind, payload, bank, src_bits, is_full, ymat)
                            if (idx == 0 or idx % 60 == 0)
                            else None
                        )
                        cp = _make_cp(idx)
                        if kind == "420":
                            gpu.submit_420_async(
                                bank,
                                None,
                                None,
                                None,
                                src_bits=src_bits,
                                full_range=is_full,
                                chroma_mode=eff_chroma_mode,
                                wgif_radius=cfg.wgif_radius,
                                wgif_eps=cfg.wgif_eps,
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                deband_mode=cfg.deband_mode,
                                bm3d_sigma=cfg.bm3d_sigma,
                                highlight_reconstruct=cfg.highlight_reconstruct,
                                color_params=cp,
                            )
                        else:
                            gpu.submit_rgb16_async(
                                bank,
                                None,
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                deband_mode=cfg.deband_mode,
                                bm3d_sigma=cfg.bm3d_sigma,
                                highlight_reconstruct=cfg.highlight_reconstruct,
                                color_params=cp,
                            )
                        if pending is not None:
                            p_idx, p_bank, p_sample = pending
                            out_arr = gpu.collect_async(p_bank, output_mode)
                            _handle_metal_output(p_idx, out_arr, p_sample)
                        pending = (idx, bank, sample_rgb)
                    if pending is not None:
                        p_idx, p_bank, p_sample = pending
                        out_arr = gpu.collect_async(p_bank, output_mode)
                        _handle_metal_output(p_idx, out_arr, p_sample)
                else:
                    R = df_radius
                    max_win = 2 * R + 1
                    win_entries: deque[Tuple[int, int, Optional[np.ndarray], str]] = deque()
                    next_emit_idx = 0
                    pending_df: Optional[Tuple[int, int, Optional[np.ndarray]]] = None

                    def _emit_df_async(
                        c_idx: int,
                        c_sample: Optional[np.ndarray],
                        c_ymat: str,
                        active_slots: list[int],
                        center_pos: int,
                    ) -> None:
                        nonlocal pending_df
                        bank = c_idx & 1
                        gpu.deflicker_emit_async(
                            bank,
                            active_slots,
                            center_pos,
                            ycbcr_matrix=c_ymat,
                            color_params=_make_cp(c_idx),
                        )
                        if pending_df is not None:
                            p_idx, p_bank, p_sample = pending_df
                            out_arr = gpu.collect_async(p_bank, output_mode)
                            _handle_metal_output(p_idx, out_arr, p_sample)
                        pending_df = (c_idx, bank, c_sample)

                    for idx, (kind, payload, src_bits, is_full, ymat) in enumerate(raw_metal_iter):
                        slot = idx % max_win
                        prev_slot = win_entries[-1][1] if win_entries else -1
                        sample_rgb = (
                            _decode_sample_raw_rgb(kind, payload, slot, src_bits, is_full, ymat)
                            if (idx == 0 or idx % 60 == 0)
                            else None
                        )
                        if kind == "420":
                            gpu.deflicker_push_420(
                                slot,
                                prev_slot,
                                None,
                                None,
                                None,
                                src_bits=src_bits,
                                full_range=is_full,
                                chroma_mode=eff_chroma_mode,
                                wgif_radius=cfg.wgif_radius,
                                wgif_eps=cfg.wgif_eps,
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                deband_mode=cfg.deband_mode,
                                bm3d_sigma=cfg.bm3d_sigma,
                                highlight_reconstruct=cfg.highlight_reconstruct,
                                frame_idx=idx,
                            )
                        else:
                            gpu.deflicker_push_rgb16(
                                slot,
                                prev_slot,
                                None,
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                deband_mode=cfg.deband_mode,
                                bm3d_sigma=cfg.bm3d_sigma,
                                highlight_reconstruct=cfg.highlight_reconstruct,
                                frame_idx=idx,
                            )
                        win_entries.append((idx, slot, sample_rgb, ymat))

                        while win_entries and idx >= next_emit_idx + R:
                            center_pos = next_emit_idx - win_entries[0][0]
                            c_idx, _, c_sample_rgb, c_ymat = win_entries[center_pos]
                            active_slots = [e[1] for e in win_entries]
                            _emit_df_async(c_idx, c_sample_rgb, c_ymat, active_slots, center_pos)
                            next_emit_idx += 1
                            while win_entries and win_entries[0][0] < next_emit_idx - R:
                                win_entries.popleft()

                    while win_entries and next_emit_idx <= win_entries[-1][0]:
                        center_pos = next_emit_idx - win_entries[0][0]
                        c_idx, _, c_sample_rgb, c_ymat = win_entries[center_pos]
                        active_slots = [e[1] for e in win_entries]
                        _emit_df_async(c_idx, c_sample_rgb, c_ymat, active_slots, center_pos)
                        next_emit_idx += 1
                        while win_entries and win_entries[0][0] < next_emit_idx - R:
                            win_entries.popleft()

                    if pending_df is not None:
                        p_idx, p_bank, p_sample = pending_df
                        out_arr = gpu.collect_async(p_bank, output_mode)
                        _handle_metal_output(p_idx, out_arr, p_sample)
            finally:
                if owns_gpu:
                    gpu.close()
        else:
            _, resolved_ymat = _resolve_input_yuv_params(info, inp, cfg.full_range_input)
            raw_iter = _iter_input_frames_rgb(
                info,
                inp,
                chroma_mode=cfg.chroma_mode,
                wgif_radius=cfg.wgif_radius,
                wgif_eps=cfg.wgif_eps,
                full_range_override=cfg.full_range_input,
                max_frames=cfg.max_frames,
            )
            # V-1: 传入自动检测的 resolved_ymat (BT709/BT601/BT2020)
            frame_stream = _iter_temporally_enhanced_frames(raw_iter, cfg, resolved_ymat)

            for idx, raw_rgb, prepped_rgb in frame_stream:
                if cfg.auto_cdl and auto_cdl_sample_lin is None:
                    auto_cdl_sample_lin = transform._decode_input(prepped_rgb)

                lin_dst = transform.forward_to_target_linear(prepped_rgb)
                if preset.encoding_kind in ("hdr_pq", "hdr_hlg"):
                    nits_scale = (
                        203.0
                        if preset.target_transfer.upper() == "PQ_ST2084_203"
                        else transform.hdr_diffuse_nits
                    )
                    nits_rgb = np.clip(np.maximum(lin_dst, 0.0) * nits_scale, 0.0, 10000.0)
                    frame_max_c = np.max(nits_rgb, axis=-1)
                    measured_max_cll_nits = max(
                        measured_max_cll_nits, float(np.max(frame_max_c))
                    )
                    measured_max_fall_nits = max(
                        measured_max_fall_nits, float(np.mean(frame_max_c, dtype=np.float64))
                    )

                di_rgb = transform._encode_target(lin_dst)
                # M-1: 视频直通路径不在 RGB 层提前抖动，而是在 TV Range YCbCr 码字层单次抖动
                if is_seq and apply_dither:
                    di_out = fin.apply_tpdf_blue_noise_dither(
                        di_rgb,
                        bit_depth=target_bit_depth,
                        tile=blue_tile,
                        temporal_frame_idx=idx,
                    )
                else:
                    di_out = di_rgb

                out_min_val = min(out_min_val, float(np.min(di_out)))
                out_max_val = max(out_max_val, float(np.max(di_out)))

                if idx < 4 or idx % 10 == 0:
                    banding_before_sum += estimate_banding_index(np.clip(raw_rgb, 0.0, 1.0))
                    banding_after_sum += estimate_banding_index(
                        np.clip(prepped_rgb, 0.0, 1.0)
                    )
                    banding_samples += 1
                    if cfg.verify_roundtrip:
                        restored = transform.inverse_di_to_display(di_out)
                        valid_mask = (prepped_rgb >= 0.01) & (prepped_rgb <= 0.98)
                        if np.any(valid_mask):
                            diff = np.abs(restored[valid_mask] - prepped_rgb[valid_mask])
                            roundtrip_mae_sum += float(np.mean(diff))
                            roundtrip_max_err = max(
                                roundtrip_max_err, float(np.max(diff))
                            )
                            roundtrip_samples += 1

                if is_seq:
                    _write_seq_frame(idx, di_out)
                elif use_direct_yuv:
                    y_p, cb_p, cr_p = fin.quantize_rgb_to_tv_ycbcr_planes(
                        di_out,
                        matrix=out_ycbcr_mat,
                        bit_depth=target_bit_depth,
                        subsampling=str(codec_info["subsampling"]),
                        chroma_siting=chroma_siting,
                        apply_dither=apply_dither,
                        tile=blue_tile,
                        temporal_frame_idx=idx,
                    )
                    _emit_video_planes(y_p, cb_p, cr_p)
                else:
                    assert ffmpeg_writer is not None
                    ffmpeg_writer.write_frame(di_out)

                frame_count += 1
                if progress_cb:
                    progress_cb(frame_count, cfg.max_frames or info.nb_frames)
    finally:
        if tmp_hdr_yuv_fp is not None:
            tmp_hdr_yuv_fp.close()
        if ffmpeg_writer is not None:
            ffmpeg_writer.close()

    # M-2: 对 HDR10 hevc10 用全片真实测算的 MaxCLL,MaxFALL 启动 x265 编码器写入标准 SEI
    if defer_hdr_hevc and tmp_hdr_yuv_path is not None:
        try:
            if frame_count > 0 and tmp_hdr_yuv_path.exists():
                cll_int = max(1, int(round(measured_max_cll_nits)))
                fall_int = max(1, int(round(measured_max_fall_nits)))
                ffmpeg_writer = FFmpegMasterWriter(
                    output_path=out_path,
                    width=info.width,
                    height=info.height,
                    fps=info.fps,
                    codec=codec,
                    nclc=preset.nclc_hint,
                    timecode=ff_timecode,
                    audio_source=input_path if (cfg.keep_audio and info.has_audio) else None,
                    hdr_master_display_x265=hdr_master_x265,
                    hdr_max_cll_x265=f"{cll_int},{fall_int}",
                    hw_encode=effective_hw_encode,
                    direct_yuv=True,
                    chroma_siting=chroma_siting,
                )
                try:
                    assert ffmpeg_writer._proc is not None and ffmpeg_writer._proc.stdin is not None
                    with open(tmp_hdr_yuv_path, "rb") as rf:
                        while True:
                            chunk = rf.read(4 * 1024 * 1024)
                            if not chunk:
                                break
                            ffmpeg_writer._proc.stdin.write(chunk)
                finally:
                    ffmpeg_writer.close()
        finally:
            try:
                if tmp_hdr_yuv_path.exists():
                    tmp_hdr_yuv_path.unlink()
            except OSError:
                pass

    # M-2: 将二进制 gama 与（仅限 HDR 母版的）SMPTE ST 2086 mdcv / 实测动态 clli 原子直接注入 .mov / .mp4 视频样本描述表 (stsd)
    is_hdr_master = preset.encoding_kind in ("hdr_pq", "hdr_hlg")
    mdcv_atom_bytes = (
        fin.build_qt_mdcv_atom(
            mdef.rx,
            mdef.ry,
            mdef.gx,
            mdef.gy,
            mdef.bx,
            mdef.by,
            mdef.wx,
            mdef.wy,
            max_nits=transform.peak_nits,
            min_nits=0.005,
        )
        if is_hdr_master
        else None
    )
    gama_atom_bytes = (
        fin.build_qt_gama_atom(preset.qt_gamma_atom)
        if preset.qt_gamma_atom is not None
        else None
    )
    clli_atom_bytes = (
        fin.build_qt_clli_atom(
            int(round(measured_max_cll_nits)), int(round(measured_max_fall_nits))
        )
        if is_hdr_master
        else None
    )
    qt_atoms_injected = False
    if not is_seq and out_path.suffix.lower() in (".mov", ".mp4", ".m4v"):
        atoms_to_inject: List[bytes] = []
        if gama_atom_bytes is not None:
            atoms_to_inject.append(gama_atom_bytes)
        if mdcv_atom_bytes is not None:
            atoms_to_inject.append(mdcv_atom_bytes)
        if clli_atom_bytes is not None:
            atoms_to_inject.append(clli_atom_bytes)
        if atoms_to_inject:
            qt_atoms_injected = inject_qt_video_sample_atoms(out_path, atoms_to_inject)

    elapsed_sec = time.perf_counter() - t_start
    video_encoder_used = (
        ffmpeg_writer.encoder_used if ffmpeg_writer is not None else codec
    )

    if not is_seq:
        written_files.append(str(out_path))

    # 精确中灰 0.18 往返锚定校验
    mid_in_sig = transform._encode_input(np.array([[[0.18, 0.18, 0.18]]]))
    mid_di = transform.forward_display_to_di(mid_in_sig)
    mid_back = transform.inverse_di_to_display(mid_di)
    midgray_roundtrip_err = float(np.max(np.abs(mid_back - mid_in_sig)))

    # 配套 Sidecar 1: 监看还原 .cube 3D LUT（默认 65^3 保证相机 Log 极暗部波形平滑无折线黑切）
    lut_path_str: Optional[str] = None
    lut_tetra_mae: Optional[float] = None
    lut_neutral_mae: Optional[float] = None
    if cfg.emit_lut and not preset.is_linear_scene:
        lut_path = Path(f"{sidecar_base}_viewing_restore.cube")
        lut_arr = write_cube_lut(
            lut_path,
            transform.inverse_di_to_display,
            title=f"JIORU {preset.id} to {inp.id} Viewing Restore",
            size=cfg.lut_size,
        )
        lut_path_str = str(lut_path)
        gray = np.linspace(0.005, 0.95, 48)[:, None].repeat(3, axis=1)[None, :, :]
        gray_di = transform.forward_display_to_di(gray)
        gray_via_lut = cm.apply_tetrahedral_lut3d(gray_di, lut_arr)
        lut_neutral_mae = float(np.mean(np.abs(gray_via_lut - gray)))

        probes = np.linspace(0.02, 0.90, 10)
        rr, gg, bb = np.meshgrid(probes, probes, probes, indexing="ij")
        sample_disp = np.stack([rr, gg, bb], axis=-1)
        sample_di = transform.forward_display_to_di(sample_disp)
        via_lut = cm.apply_tetrahedral_lut3d(sample_di, lut_arr)
        lut_tetra_mae = float(np.mean(np.abs(via_lut - sample_disp)))

    cdl_path_str: Optional[str] = None
    cdl_sop_values: Optional[dict] = None
    if cfg.emit_cdl:
        cdl_path = Path(f"{sidecar_base}.cdl")
        if cfg.auto_cdl and auto_cdl_sample_lin is not None:
            slope_v, offset_v, power_v, sat_v = cs.estimate_auto_cdl_jzazbz(
                auto_cdl_sample_lin, gamut_key=inp.gamut
            )
            desc_cdl = f"JIORU AI-to-DI Auto-Estimated JzAzBz CDL ({preset.label})"
        else:
            slope_v, offset_v, power_v, sat_v = (
                (1.0, 1.0, 1.0),
                (0.0, 0.0, 0.0),
                (1.0, 1.0, 1.0),
                1.0,
            )
            desc_cdl = f"JIORU AI-to-DI Base CDL ({preset.label})"
        write_asc_cdl_xml(
            cdl_path,
            shot_id=Path(input_path).stem,
            slope=slope_v,
            offset=offset_v,
            power=power_v,
            saturation=sat_v,
            description=desc_cdl,
        )
        cdl_path_str = str(cdl_path)
        cdl_sop_values = {
            "auto_estimated": bool(cfg.auto_cdl),
            "slope": list(slope_v),
            "offset": list(offset_v),
            "power": list(power_v),
            "saturation": sat_v,
        }

    should_emit_amf = (
        cfg.emit_amf
        if cfg.emit_amf is not None
        else (preset.category == "aces" or transform.tone_map == "aces21")
    )
    amf_path_str: Optional[str] = None
    if should_emit_amf:
        amf_path = Path(f"{sidecar_base}.amf")
        in_tid = f"urn:ampas:aces:transformId:v2.0:Input.Generic.{inp.id}.a2.v1"
        gc_tid = (
            "urn:ampas:aces:transformId:v2.0:LMT.Academy.GamutCompress_JMh.a2.v1"
            if transform.gamut_compress == "aces21"
            else (
                "urn:ampas:aces:transformId:v1.5:LMT.Academy.ReferenceGamutCompress.a1.v1"
                if transform.gamut_compress == "aces13"
                else f"urn:jioru:ai2di:gamutCompress:{transform.gamut_compress}"
            )
        )
        out_tid = f"urn:ampas:aces:transformId:v2.0:Output.Academy.{preset.id}.a2.v1"
        write_aces_amf_xml(
            amf_path,
            shot_id=Path(input_path).stem,
            input_transform_id=in_tid,
            gamut_compress_id=gc_tid,
            output_transform_id=out_tid,
            aces_version="2.1.0",
            description=f"JIORU AI-to-DI ACES 2.1 AMF ({preset.label})",
        )
        amf_path_str = str(amf_path)

    qt_atoms: dict = {
        "colr_nclc": fin.build_qt_colr_atom(
            *preset.nclc_hint, is_mp4_nclx=(codec == "hevc10")
        ).hex(),
        "pasp": fin.build_qt_pasp_atom(1, 1).hex(),
    }
    if mdcv_atom_bytes is not None:
        qt_atoms["mdcv_st2086"] = mdcv_atom_bytes.hex()
    if gama_atom_bytes is not None:
        qt_atoms["gama"] = gama_atom_bytes.hex()
    if clli_atom_bytes is not None:
        qt_atoms["clli"] = clli_atom_bytes.hex()

    mxf_transfer_key = (
        "PQ_ST2084"
        if preset.encoding_kind == "hdr_pq"
        else ("HLG" if preset.encoding_kind == "hdr_hlg" else ("LINEAR" if preset.is_linear_scene else "REC709"))
    )
    mxf_desc = fin.build_mxf_picture_descriptor(
        width=info.width,
        height=info.height,
        bit_depth=min(target_bit_depth, 12),
        subsampling=str(codec_info["subsampling"]),
        is_full_range=False,
        primaries_key=mastering_display_key,
        transfer_key=mxf_transfer_key,
        matrix_key="REC2020" if mastering_display_key == "REC2020" else "REC709",
        mastering_primaries_rgb=(
            (mdef.rx, mdef.ry),
            (mdef.gx, mdef.gy),
            (mdef.bx, mdef.by),
        ),
        mastering_wp=(mdef.wx, mdef.wy),
        max_nits=transform.peak_nits,
    )

    n_b_samples = max(1, banding_samples)
    n_rt_samples = max(1, roundtrip_samples)
    if out_min_val == float("inf"):
        out_min_val, out_max_val = 0.0, 0.0

    passport = {
        "schema": "jioru.ai2di.passport.v1",
        "source": asdict(info),
        "pipeline": {
            "compute_backend": compute_backend_label,
            "video_encoder": video_encoder_used,
            "hw_encode": bool(cfg.hw_encode and video_encoder_used == "prores_videotoolbox"),
            "direct_yuv_single_dither": use_direct_yuv,
            "elapsed_sec": round(elapsed_sec, 3),
            "effective_fps": round(frame_count / max(elapsed_sec, 1e-6), 2),
            "direction_mode": transform.direction_mode,
            "input_profile": inp.id,
            "target_preset": preset.id,
            "target_category": preset.category,
            "target_label": preset.label,
            "target_gamut": preset.target_gamut,
            "target_transfer": preset.target_transfer,
            "encoding_kind": preset.encoding_kind,
            "codec": codec,
            "bit_depth": target_bit_depth,
            "subsampling": codec_info["subsampling"],
            "chroma_reconstruction": (
                cfg.chroma_mode if info.subsampling == "420" else "direct"
            ),
            "deband": cfg.deband_mode if cfg.deband else "none",
            "deflicker": cfg.deflicker,
            "bm3d_sigma": cfg.bm3d_sigma,
            "highlight_reconstruct": cfg.highlight_reconstruct,
            "rolloff_mode": effective_rolloff,
            "tone_map": transform.tone_map,
            "sat_preserve": transform.sat_preserve,
            "aces_standard_version": "2.1.0",
            "peak_nits": transform.peak_nits,
            "hdr_diffuse_nits": transform.hdr_diffuse_nits,
            "gamut_compression": transform.gamut_compress,
            "cat_method": cfg.cat_method,
            "tpdf_blue_noise_dither": apply_dither,
            "timecode_start": ff_timecode,
            "drop_frame_timecode": is_drop_frame,
        },
        "outputs": {
            "primary_path": str(out_path),
            "frames_written": frame_count,
            "files_sample": written_files[:5],
            "viewing_restore_lut": lut_path_str,
            "asc_cdl": cdl_path_str,
            "asc_cdl_params": cdl_sop_values,
            "aces_amf": amf_path_str,
        },
        "verification": {
            "mid_gray_018_encoded_value": [round(float(v), 6) for v in mid_di[0, 0]],
            "mid_gray_roundtrip_error": round(midgray_roundtrip_err, 9),
            "frame_roundtrip_mae": round(roundtrip_mae_sum / n_rt_samples, 6)
            if cfg.verify_roundtrip
            else None,
            "frame_roundtrip_max_error": round(roundtrip_max_err, 6)
            if cfg.verify_roundtrip
            else None,
            "lut_3d_neutral_ramp_mae": round(lut_neutral_mae, 6)
            if lut_neutral_mae is not None
            else None,
            "lut_3d_tetrahedral_mae": round(lut_tetra_mae, 6)
            if lut_tetra_mae is not None
            else None,
            "banding_index_before": round(banding_before_sum / n_b_samples, 4),
            "banding_index_after": round(banding_after_sum / n_b_samples, 4),
            "output_value_range": [round(out_min_val, 6), round(out_max_val, 6)],
            "hdr_measured_max_cll_nits": round(measured_max_cll_nits, 2)
            if preset.encoding_kind in ("hdr_pq", "hdr_hlg")
            else None,
            "hdr_measured_max_fall_nits": round(measured_max_fall_nits, 2)
            if preset.encoding_kind in ("hdr_pq", "hdr_hlg")
            else None,
        },
        "professional_metadata": {
            "nclc_cicp": list(preset.nclc_hint),
            "quicktime_atoms_injected": qt_atoms_injected,
            "quicktime_atoms_hex": qt_atoms,
            "mxf_cdci_descriptor": mxf_desc,
            "exr_attributes": last_exr_meta
            or fin.build_exr_metadata_dict(
                primaries_8=primaries8,
                fps_num=info.fps_num,
                fps_den=info.fps_den,
                timecode_hmsf=tc_base,
                drop_frame=is_drop_frame,
                is_aces_ap0=preset.is_aces_ap0,
            ),
        },
    }

    if cfg.emit_passport:
        passport_path = Path(f"{sidecar_base}_passport.json")
        write_json_passport(passport_path, passport)
        passport["outputs"]["color_passport"] = str(passport_path)

    return passport

