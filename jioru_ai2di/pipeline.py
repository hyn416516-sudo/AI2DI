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
from typing import Callable, Iterator, List, Optional, Tuple
import numpy as np
from PIL import Image

from . import color_mapping as cm
from . import color_spaces as cs
from . import finishing as fin
from . import metal_backend as mb
from . import transfer_functions as tf
from . import vision_compute as vc
from .inspect import MediaProbeInfo, estimate_banding_index, probe_media
from .presets import (
    INPUT_PROFILES,
    SUPPORTED_CODECS,
    TARGET_PRESETS,
    InputProfile,
    TargetPreset,
)
from .writers import (
    FFmpegMasterWriter,
    write_aces_amf_xml,
    write_asc_cdl_xml,
    write_cube_lut,
    write_dpx2,
    write_exr_half,
    write_json_passport,
    write_rgb16_image,
)


@dataclass
class PipelineConfig:
    input_profile: str = "rec709"
    target_preset: str = "arri-logc4"
    target_gamut_override: Optional[str] = None     # 自定义覆盖 25 种色域
    target_transfer_override: Optional[str] = None  # 自定义覆盖 33 种传递函数
    codec: Optional[str] = None
    chroma_mode: str = "auto"         # "auto" | "wgif" | "guided" | "cosited" | "direct"
    wgif_radius: int = 2
    wgif_eps: float = 1e-4
    deband: bool = True
    deband_mode: str = "multi_radius"  # "multi_radius" | "single_radius" | "none"
    deflicker: bool = False
    deflicker_radius: int = 1
    bm3d_sigma: float = 0.0
    rolloff_mode: str = "aces_roll_white"  # "aces_roll_white" | "soft_knee" | "none"
    tone_map: str = "rational"             # "rational" | "aces21"
    src_max_nits: Optional[float] = None   # HDR/Log 峰值 nit（默认沿用 preset）
    hdr_diffuse_nits: float = 100.0        # PQ 参考白亮度（100.0 影院基准，或 203.0 BT.2408 广电基准）
    gamut_compress: Optional[str] = None   # "aces21" | "aces13" | "rational" | "none"
    cat_method: str = "BRADFORD"
    dither: bool = True
    dither_bit_depth: Optional[int] = None
    full_range_input: Optional[bool] = None
    timecode: str = "01:00:00:00"
    keep_audio: bool = True
    emit_lut: bool = True
    lut_size: int = 33
    emit_cdl: bool = True
    emit_amf: Optional[bool] = None        # None=ACES 预设或 --tone-map aces21 自动输出 .amf
    emit_passport: bool = True
    verify_roundtrip: bool = True
    max_frames: Optional[int] = None
    backend: str = "auto"  # "auto" | "metal" | "cpu"
    hw_encode: bool = False  # Apple Silicon VideoToolbox 硬件 ProRes 编码


def _parse_timecode(tc: str) -> Tuple[int, int, int, int]:
    parts = tc.replace(";", ":").split(":")
    if len(parts) != 4:
        return (1, 0, 0, 0)
    return (int(parts[0]), int(parts[1]), int(parts[2]), int(parts[3]))


def _increment_timecode(
    base: Tuple[int, int, int, int], frame_offset: int, fps: float
) -> Tuple[int, int, int, int]:
    fps_i = max(1, int(round(fps)))
    h, m, s, f = base
    total = (((h * 60 + m) * 60 + s) * fps_i) + f + frame_offset
    ff = total % fps_i
    total //= fps_i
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
    # 推导合理的 NCLC 提示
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
    - sdr_to_scene  : Display SDR -> Camera Log / ACES / HDR10 PQ / BT.2100 HLG (解析有理或 ACES 2.1 SSTS 逆展宽)
    - sdr_to_sdr    : Display SDR -> Rec.709 / BT.2020 SDR / P3 / Adobe RGB / ProPhoto RGB (1:1 亮度保持)
    - scene_to_sdr  : Camera Log / HDR / Linear -> Display SDR (解析有理或 ACES 2.1 SSTS 正向色调映射)
    - scene_to_scene: Log / HDR / ACES 之间场景线性直接互转
    """

    def __init__(
        self,
        inp: InputProfile,
        preset: TargetPreset,
        *,
        src_max_nits: float | None = None,
        hdr_diffuse_nits: float = 100.0,
        rolloff_mode: str = "aces_roll_white",
        tone_map: str = "rational",
        gamut_compress: Optional[str] = None,
        cat_method: str = "BRADFORD",
    ) -> None:
        self.inp = inp
        self.preset = preset
        self.hdr_diffuse_nits = float(hdr_diffuse_nits)
        self.rolloff_mode = rolloff_mode
        if tone_map not in ("rational", "aces21"):
            raise ValueError(f"不支持的 tone_map: {tone_map}（可选 rational | aces21）")
        self.tone_map = tone_map
        self.gamut_compress = (
            preset.gamut_compress if gamut_compress is None else gamut_compress
        )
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

        self.hlg_peak_scale = max(self.peak_nits / 100.0, 1.0)
        self.drt_params = cm.solve_rational_drt_params(
            src_max_nits=max(self.peak_nits, 200.0),
            dst_max_nits=100.0,
            mid_in=0.18,
            mid_out=0.18,
            contrast=1.0,
            sat_preserve=0.0,
        )
        self.aces21_ts_params = cm.solve_aces21_tonescale_params(
            peak_nits=max(self.peak_nits, 100.0),
            mid_gray_in=0.18,
            mid_gray_out=0.18,
        )
        self.m_src_to_dst = cs.rgb_to_rgb_matrix(
            inp.gamut, preset.target_gamut, cat_method=cat_method
        )
        self.m_dst_to_src = np.linalg.inv(self.m_src_to_dst)

        # ACES 2.1 JMh 色域压缩参数（目标色域 360° 尖点表与 CAM16 矩阵）
        self.aces21_gc_scale = (
            1.0 if self.direction_mode == "sdr_to_sdr" else max(self.peak_nits / 100.0, 1.0)
        )
        self.cam_fwd, self.cam_inv = cm.get_rgb_to_cam16_matrices(preset.target_gamut)
        self.cusp_lut = cm.build_aces21_cusp_table(preset.target_gamut)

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

    def _apply_tm_fwd(self, lin: np.ndarray) -> np.ndarray:
        if self.tone_map == "aces21":
            return cm.aces21_tonescale_fwd(lin, self.aces21_ts_params)
        return cm.apply_rational_drt_scalar(lin, self.drt_params)

    def _apply_tm_inv(self, lin: np.ndarray) -> np.ndarray:
        if self.tone_map == "aces21":
            return cm.aces21_tonescale_inv(lin, self.aces21_ts_params)
        return cm.invert_rational_drt_scalar(lin, self.drt_params)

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
        kind = self.inp.encoding_kind
        if kind == "linear":
            return np.asarray(rgb_in, dtype=np.float64)
        if kind == "hdr_pq":
            return tf.pq_decode(rgb_in, ref_white_nits=self.hdr_diffuse_nits)
        if kind == "hdr_hlg":
            return tf.hlg_oetf_inv(np.clip(rgb_in, 0.0, 1.0)) * (self.inp.peak_nits / 100.0)
        return tf.decode(self.inp.transfer, np.clip(rgb_in, 0.0, 1.0))

    def _encode_input(self, lin_src: np.ndarray) -> np.ndarray:
        kind = self.inp.encoding_kind
        if kind == "linear":
            return lin_src
        if kind == "hdr_pq":
            return tf.pq_encode(lin_src, ref_white_nits=self.hdr_diffuse_nits)
        if kind == "hdr_hlg":
            return tf.hlg_oetf(np.clip(lin_src / (self.inp.peak_nits / 100.0), 0.0, 1.0))
        return tf.encode(self.inp.transfer, np.clip(lin_src, 0.0, 1.0))

    def _encode_target(self, lin_dst: np.ndarray) -> np.ndarray:
        kind = self.preset.encoding_kind
        if kind == "linear":
            return lin_dst
        if kind == "hdr_pq":
            return tf.pq_encode(np.maximum(lin_dst, 0.0), ref_white_nits=self.hdr_diffuse_nits)
        if kind == "hdr_hlg":
            return tf.hlg_oetf(np.clip(lin_dst / self.hlg_peak_scale, 0.0, 1.0))
        if kind == "display_sdr":
            return tf.encode(self.preset.target_transfer, np.clip(lin_dst, 0.0, 1.0))
        return tf.encode(self.preset.target_transfer, lin_dst)

    def _decode_target(self, rgb_di: np.ndarray) -> np.ndarray:
        kind = self.preset.encoding_kind
        if kind == "linear":
            return np.asarray(rgb_di, dtype=np.float64)
        if kind == "hdr_pq":
            return tf.pq_decode(rgb_di, ref_white_nits=self.hdr_diffuse_nits)
        if kind == "hdr_hlg":
            return tf.hlg_oetf_inv(np.clip(rgb_di, 0.0, 1.0)) * self.hlg_peak_scale
        return tf.decode(self.preset.target_transfer, rgb_di)

    def forward_to_target_linear(self, rgb_in: np.ndarray) -> np.ndarray:
        """输入信号 -> 目标色域线性光（供 HDR MaxCLL/MaxFALL 亮度统计及最终编码）。"""
        lin_src = self._decode_input(rgb_in)

        if self.direction_mode == "sdr_to_scene":
            lin_src = self._apply_rolloff_fwd(lin_src)
            lin_scene_src = self._apply_tm_inv(lin_src)
            lin_dst = cs.apply_matrix3x3(lin_scene_src, self.m_src_to_dst)
            return self._apply_gc(lin_dst, invert=False)

        if self.direction_mode == "sdr_to_sdr":
            lin_src = self._apply_rolloff_fwd(lin_src)
            lin_dst = cs.apply_matrix3x3(lin_src, self.m_src_to_dst)
            return self._apply_gc(lin_dst, invert=False)

        if self.direction_mode == "scene_to_sdr":
            lin_dst = cs.apply_matrix3x3(lin_src, self.m_src_to_dst)
            lin_dst = self._apply_gc(lin_dst, invert=False)
            lin_disp = self._apply_tm_fwd(lin_dst)
            return self._apply_rolloff_fwd(lin_disp)

        # scene_to_scene
        lin_dst = cs.apply_matrix3x3(lin_src, self.m_src_to_dst)
        return self._apply_gc(lin_dst, invert=False)

    def forward_display_to_di(self, rgb_in: np.ndarray) -> np.ndarray:
        """输入信号 -> 目标编码信号（兼容旧接口名）。"""
        lin_dst = self.forward_to_target_linear(rgb_in)
        return self._encode_target(lin_dst)

    def inverse_di_to_display(self, rgb_di: np.ndarray) -> np.ndarray:
        """目标编码信号 -> 源信号精确逆变换（供监看还原 .cube LUT 与往返精度检验）。"""
        lin_dst = self._decode_target(rgb_di)

        if self.direction_mode == "sdr_to_scene":
            lin_dst = self._apply_gc(lin_dst, invert=True)
            lin_scene_src = cs.apply_matrix3x3(lin_dst, self.m_dst_to_src)
            lin_disp = self._apply_tm_fwd(lin_scene_src)
            lin_disp = self._apply_rolloff_rev(lin_disp)
            return self._encode_input(lin_disp)

        if self.direction_mode == "sdr_to_sdr":
            lin_dst = self._apply_gc(lin_dst, invert=True)
            lin_src = cs.apply_matrix3x3(lin_dst, self.m_dst_to_src)
            lin_src = self._apply_rolloff_rev(lin_src)
            return self._encode_input(lin_src)

        if self.direction_mode == "scene_to_sdr":
            lin_disp = self._apply_rolloff_rev(lin_dst)
            lin_scene_dst = self._apply_tm_inv(lin_disp)
            lin_scene_dst = self._apply_gc(lin_scene_dst, invert=True)
            lin_src = cs.apply_matrix3x3(lin_scene_dst, self.m_dst_to_src)
            return self._encode_input(lin_src)

        # scene_to_scene
        lin_dst = self._apply_gc(lin_dst, invert=True)
        lin_src = cs.apply_matrix3x3(lin_dst, self.m_dst_to_src)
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


def _iter_raw_frames_for_metal(
    info: MediaProbeInfo,
    inp: InputProfile,
    *,
    chroma_mode: str,
    full_range_override: Optional[bool],
    max_frames: Optional[int],
) -> Iterator[Tuple[str, object, int, bool, str]]:
    """
    面向 Apple Metal GPU 的零浮点解码流:
    直接吐出原生 4:2:0 整数平面 (uint8/uint16) 或 rgb48le (uint16)，
    由 GPU 在统一内存中一次性完成解包、WGIF、去色带、光流与色彩变换。
    """
    is_full_range, ycbcr_mat = _resolve_input_yuv_params(info, inp, full_range_override)
    if info.is_image:
        with Image.open(info.path) as im:
            u8 = np.asarray(im.convert("RGB"), dtype=np.uint16)
            u16 = (u8 * 257).astype("<u2")
        yield ("rgb16", u16, 16, True, ycbcr_mat)
        return

    use_raw_420 = (info.subsampling == "420") and (
        chroma_mode in ("auto", "wgif", "guided", "cosited")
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
        bytes_per_sample = 2 if is_10bit else 1
        frame_bytes = (y_count + 2 * c_count) * bytes_per_sample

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
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        count = 0
        try:
            while True:
                if max_frames is not None and count >= max_frames:
                    break
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                buf = np.frombuffer(raw, dtype=dtype)
                y_raw = buf[:y_count].reshape((H, W))
                cb_raw = buf[y_count : y_count + c_count].reshape((ch, cw))
                cr_raw = buf[y_count + c_count :].reshape((ch, cw))
                yield ("420", (y_raw, cb_raw, cr_raw), src_bits, is_full_range, ycbcr_mat)
                count += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    count = 0
    try:
        while True:
            if max_frames is not None and count >= max_frames:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            u16 = np.frombuffer(raw, dtype="<u2").reshape((H, W, 3))
            yield ("rgb16", u16, 16, True, ycbcr_mat)
            count += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()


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
    if info.is_image:
        with Image.open(info.path) as im:
            arr = np.asarray(im.convert("RGB"), dtype=np.float64) / 255.0
        yield arr
        return

    use_raw_420 = (info.subsampling == "420") and (
        chroma_mode in ("auto", "wgif", "guided", "cosited")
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
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        assert proc.stdout is not None
        count = 0
        try:
            while True:
                if max_frames is not None and count >= max_frames:
                    break
                raw = proc.stdout.read(frame_bytes)
                if len(raw) < frame_bytes:
                    break
                buf = np.frombuffer(raw, dtype=dtype)
                y_raw = buf[:y_count].reshape((H, W))
                cb_raw = buf[y_count : y_count + c_count].reshape((ch, cw))
                cr_raw = buf[y_count + c_count :].reshape((ch, cw))
                Y, Cb_h, Cr_h = fin.normalize_yuv_planes(
                    y_raw, cb_raw, cr_raw, bit_depth=src_bits, full_range=is_full_range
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
                    )
                yield fin.ycbcr_to_rgb(Y_f, Cb_f, Cr_f, matrix=ycbcr_mat)
                count += 1
        finally:
            if proc.stdout:
                proc.stdout.close()
            if proc.stderr:
                proc.stderr.close()
            if proc.poll() is None:
                proc.terminate()
            proc.wait()
        return

    H, W = info.height, info.width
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
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdout is not None
    count = 0
    try:
        while True:
            if max_frames is not None and count >= max_frames:
                break
            raw = proc.stdout.read(frame_bytes)
            if len(raw) < frame_bytes:
                break
            arr = (
                np.frombuffer(raw, dtype="<u2").reshape((H, W, 3)).astype(np.float64)
                / 65535.0
            )
            yield arr
            count += 1
    finally:
        if proc.stdout:
            proc.stdout.close()
        if proc.stderr:
            proc.stderr.close()
        if proc.poll() is None:
            proc.terminate()
        proc.wait()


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
    return out


def _iter_temporally_enhanced_frames(
    frame_iter: Iterator[np.ndarray], config: PipelineConfig, ycbcr_matrix: str
) -> Iterator[Tuple[int, np.ndarray, np.ndarray]]:
    """
    常量内存 O(R) 流式滑动窗口时域增强:
    仅在内存中保留 [idx-R, idx+R] 共 2R+1 帧及其相邻光流（float32），
    彻底避免长视频开启 --deflicker 时的内存膨胀，并实现逐帧即时流式输出。
    """
    if not config.deflicker:
        for idx, raw_rgb in enumerate(frame_iter):
            yield idx, raw_rgb, _apply_spatial_prep(raw_rgb, config, idx)
        return

    R = max(1, int(config.deflicker_radius))
    # 滑窗缓存: frames_raw/yuv 存 (frame_idx, array)
    win_raw: deque[Tuple[int, np.ndarray]] = deque()
    win_yuv: deque[Tuple[int, np.ndarray]] = deque()
    # 相邻光流表: key=(t, t+1) 存 fwd flow (float32), key=(t+1, t) 存 bwd flow (float32)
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
        win_raw.append((idx, raw_rgb.astype(np.float32)))
        win_yuv.append((idx, yuv))

        # 当已读入到 next_emit_idx + R 时，立即输出 next_emit_idx 并滑动释放旧帧
        while win_raw and idx >= next_emit_idx + R:
            center_pos = next_emit_idx - win_raw[0][0]
            yield _emit_center(center_pos)
            next_emit_idx += 1
            while win_raw and win_raw[0][0] < next_emit_idx - R:
                win_raw.popleft()
                win_yuv.popleft()
            if win_raw:
                _prune_flows(win_raw[0][0])

    # 刷出末尾不足 R 帧的剩余帧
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

    # SDR->SDR 若用户未强制 rolloff，默认保持 1:1 无额外滚落以保证 Rec.709/AdobeRGB/BT.2020 忠实度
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
    tc_base = _parse_timecode(cfg.timecode)
    primaries8 = cs.primaries_tuple8(preset.target_gamut)

    # 物理监看显示器原色（用于 ST 2086 mdcv 与 x265 HDR10 SEI）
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
    hdr_cll_x265 = (
        f"{int(round(transform.peak_nits))},{int(round(min(transform.peak_nits * 0.4, 400.0)))}"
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

    # 计算后端决策: auto / metal / cpu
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
    )
    if backend_req == "metal" and not metal_ok:
        raise RuntimeError(f"已指定 --backend metal，但当前环境或配置不可用: {metal_reason}")
    use_metal = (backend_req == "metal") or (backend_req == "auto" and metal_ok)
    compute_backend_label = (
        f"metal ({mb.metal_device_name() or 'Apple Silicon'})"
        if use_metal
        else "cpu (NumPy)"
    )

    t_start = time.perf_counter()

    ffmpeg_writer: Optional[FFmpegMasterWriter] = None
    if not is_seq:
        ffmpeg_writer = FFmpegMasterWriter(
            output_path=out_path,
            width=info.width,
            height=info.height,
            fps=info.fps,
            codec=codec,
            nclc=preset.nclc_hint,
            timecode=cfg.timecode,
            audio_source=input_path if (cfg.keep_audio and info.has_audio) else None,
            hdr_master_display_x265=hdr_master_x265,
            hdr_max_cll_x265=hdr_cll_x265,
            hw_encode=cfg.hw_encode,
        )

    def _write_seq_frame(idx: int, di_arr: np.ndarray) -> None:
        nonlocal last_exr_meta
        tc_cur = _increment_timecode(tc_base, idx, info.fps)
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
            )
        elif codec == "tiff16":
            write_rgb16_image(frame_file, di_arr, fmt="tiff")
        elif codec == "png16":
            write_rgb16_image(frame_file, di_arr, fmt="png")
        written_files.append(str(frame_file))

    try:
        if use_metal:
            output_mode = 1 if is_seq else 0
            enable_deband = cfg.deband and (cfg.deband_mode != "none")
            df_radius = max(1, int(cfg.deflicker_radius)) if cfg.deflicker else 0
            inp_peak_scale = max(inp.peak_nits / 100.0, 1.0)
            total_expected = cfg.max_frames or info.nb_frames

            def _make_cp(frame_idx: int) -> mb.ColorTransformParamsC:
                return gpu.build_color_params(
                    direction_mode=transform.direction_mode,
                    input_transfer=inp.transfer,
                    target_transfer=preset.target_transfer,
                    rolloff_mode=transform.rolloff_mode,
                    gamut_compress=transform.gamut_compress,
                    apply_dither=apply_dither,
                    dither_bits=target_bit_depth,
                    frame_idx=frame_idx,
                    output_mode=output_mode,
                    drt_c1=transform.drt_params.c1,
                    drt_c2=transform.drt_params.c2,
                    drt_c3=transform.drt_params.c3,
                    drt_contrast=transform.drt_params.contrast,
                    hdr_diffuse_nits=transform.hdr_diffuse_nits,
                    hlg_peak_scale=transform.hlg_peak_scale,
                    inp_peak_scale=inp_peak_scale,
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
                nonlocal frame_count, out_min_val, out_max_val
                nonlocal measured_max_cll_nits, measured_max_fall_nits
                nonlocal banding_before_sum, banding_after_sum, banding_samples
                nonlocal roundtrip_mae_sum, roundtrip_max_err, roundtrip_samples

                if output_mode == 0:
                    vmin = int(out_arr.min()) / 65535.0
                    vmax = int(out_arr.max()) / 65535.0
                else:
                    vmin = float(out_arr.min())
                    vmax = float(out_arr.max())
                out_min_val = min(out_min_val, vmin)
                out_max_val = max(out_max_val, vmax)

                is_sample = (out_idx == 0) or (out_idx % 60 == 0)
                if is_sample or (
                    preset.encoding_kind in ("hdr_pq", "hdr_hlg")
                    and (out_idx < 4 or out_idx % 10 == 0)
                ):
                    di_f64 = (
                        out_arr.astype(np.float64) / 65535.0
                        if output_mode == 0
                        else out_arr.astype(np.float64)
                    )
                    if preset.encoding_kind in ("hdr_pq", "hdr_hlg"):
                        lin_dst = transform._decode_target(di_f64)
                        nits_rgb = np.maximum(lin_dst, 0.0) * transform.hdr_diffuse_nits
                        frame_max_c = np.max(nits_rgb, axis=-1)
                        measured_max_cll_nits = max(
                            measured_max_cll_nits, float(np.max(frame_max_c))
                        )
                        measured_max_fall_nits = max(
                            measured_max_fall_nits, float(np.mean(frame_max_c))
                        )
                    if is_sample:
                        restored = transform.inverse_di_to_display(di_f64)
                        banding_after_sum += estimate_banding_index(
                            np.clip(restored, 0.0, 1.0)
                        )
                        if sample_raw_rgb is not None:
                            banding_before_sum += estimate_banding_index(
                                np.clip(sample_raw_rgb, 0.0, 1.0)
                            )
                            if cfg.verify_roundtrip and not enable_deband and not cfg.deflicker:
                                valid_mask = (sample_raw_rgb >= 0.01) & (
                                    sample_raw_rgb <= 0.98
                                )
                                if np.any(valid_mask):
                                    diff = np.abs(
                                        restored[valid_mask] - sample_raw_rgb[valid_mask]
                                    )
                                    roundtrip_mae_sum += float(np.mean(diff))
                                    roundtrip_max_err = max(
                                        roundtrip_max_err, float(np.max(diff))
                                    )
                                    roundtrip_samples += 1
                            elif cfg.verify_roundtrip:
                                # 对开启 deband/deflicker 的帧验证编码器本身往返一致性
                                re_di = transform.forward_display_to_di(
                                    np.clip(restored, 0.0, 1.0)
                                )
                                diff = np.abs(re_di - di_f64)
                                roundtrip_mae_sum += float(np.mean(diff))
                                roundtrip_max_err = max(
                                    roundtrip_max_err, float(np.max(diff))
                                )
                                roundtrip_samples += 1
                        else:
                            banding_before_sum += estimate_banding_index(
                                np.clip(restored, 0.0, 1.0)
                            )
                            if cfg.verify_roundtrip:
                                re_di = transform.forward_display_to_di(
                                    np.clip(restored, 0.0, 1.0)
                                )
                                diff = np.abs(re_di - di_f64)
                                roundtrip_mae_sum += float(np.mean(diff))
                                roundtrip_max_err = max(
                                    roundtrip_max_err, float(np.max(diff))
                                )
                                roundtrip_samples += 1
                        banding_samples += 1

                if is_seq:
                    _write_seq_frame(out_idx, out_arr)
                else:
                    assert ffmpeg_writer is not None
                    ffmpeg_writer.write_frame_u16(out_arr)

                frame_count += 1
                if progress_cb:
                    progress_cb(frame_count, total_expected)

            def _decode_sample_raw_rgb(
                kind: str, payload: object, src_bits: int, is_full: bool, ymat: str
            ) -> np.ndarray:
                if kind == "420":
                    y_raw, cb_raw, cr_raw = payload  # type: ignore[misc]
                    Yf, Cbh, Crh = fin.normalize_yuv_planes(
                        y_raw, cb_raw, cr_raw, bit_depth=src_bits, full_range=is_full
                    )
                    Y4, Cb4, Cr4 = fin.unpack_yuv420_to_444_cosited(Yf, Cbh, Crh)
                    return fin.ycbcr_to_rgb(Y4, Cb4, Cr4, matrix=ymat)
                return np.asarray(payload, dtype=np.float64) / 65535.0

            raw_metal_iter = _iter_raw_frames_for_metal(
                info,
                inp,
                chroma_mode=cfg.chroma_mode,
                full_range_override=cfg.full_range_input,
                max_frames=cfg.max_frames,
            )

            with mb.MetalGPUContext(
                info.width,
                info.height,
                deflicker_radius=df_radius,
                blue_tile=blue_tile,
            ) as gpu:
                gpu.set_cusp_lut(transform.cusp_lut)
                if not cfg.deflicker:
                    # 双缓冲异步流水线：提交第 i 帧到 GPU 时同时回收并写出第 i-1 帧
                    pending: Optional[Tuple[int, int, Optional[np.ndarray]]] = None
                    for idx, (kind, payload, src_bits, is_full, ymat) in enumerate(
                        raw_metal_iter
                    ):
                        bank = idx & 1
                        sample_rgb = (
                            _decode_sample_raw_rgb(kind, payload, src_bits, is_full, ymat)
                            if (idx == 0 or idx % 60 == 0)
                            else None
                        )
                        cp = _make_cp(idx)
                        if kind == "420":
                            y_raw, cb_raw, cr_raw = payload  # type: ignore[misc]
                            gpu.submit_420_async(
                                bank,
                                y_raw,
                                cb_raw,
                                cr_raw,
                                src_bits=src_bits,
                                full_range=is_full,
                                chroma_mode=cfg.chroma_mode,
                                wgif_radius=cfg.wgif_radius,
                                wgif_eps=cfg.wgif_eps,
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                color_params=cp,
                            )
                        else:
                            gpu.submit_rgb16_async(
                                bank,
                                payload,  # type: ignore[arg-type]
                                enable_deband=enable_deband,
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

                    for idx, (kind, payload, src_bits, is_full, ymat) in enumerate(
                        raw_metal_iter
                    ):
                        slot = idx % max_win
                        prev_slot = win_entries[-1][1] if win_entries else -1
                        sample_rgb = (
                            _decode_sample_raw_rgb(kind, payload, src_bits, is_full, ymat)
                            if (idx == 0 or idx % 60 == 0)
                            else None
                        )
                        if kind == "420":
                            y_raw, cb_raw, cr_raw = payload  # type: ignore[misc]
                            gpu.deflicker_push_420(
                                slot,
                                prev_slot,
                                y_raw,
                                cb_raw,
                                cr_raw,
                                src_bits=src_bits,
                                full_range=is_full,
                                chroma_mode=cfg.chroma_mode,
                                wgif_radius=cfg.wgif_radius,
                                wgif_eps=cfg.wgif_eps,
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                frame_idx=idx,
                            )
                        else:
                            gpu.deflicker_push_rgb16(
                                slot,
                                prev_slot,
                                payload,  # type: ignore[arg-type]
                                ycbcr_matrix=ymat,
                                enable_deband=enable_deband,
                                frame_idx=idx,
                            )
                        win_entries.append((idx, slot, sample_rgb, ymat))

                        while win_entries and idx >= next_emit_idx + R:
                            center_pos = next_emit_idx - win_entries[0][0]
                            c_idx, _, c_sample_rgb, c_ymat = win_entries[center_pos]
                            active_slots = [e[1] for e in win_entries]
                            _emit_df_async(
                                c_idx, c_sample_rgb, c_ymat, active_slots, center_pos
                            )
                            next_emit_idx += 1
                            while win_entries and win_entries[0][0] < next_emit_idx - R:
                                win_entries.popleft()

                    while win_entries and next_emit_idx <= win_entries[-1][0]:
                        center_pos = next_emit_idx - win_entries[0][0]
                        c_idx, _, c_sample_rgb, c_ymat = win_entries[center_pos]
                        active_slots = [e[1] for e in win_entries]
                        _emit_df_async(
                            c_idx, c_sample_rgb, c_ymat, active_slots, center_pos
                        )
                        next_emit_idx += 1
                        while win_entries and win_entries[0][0] < next_emit_idx - R:
                            win_entries.popleft()

                    if pending_df is not None:
                        p_idx, p_bank, p_sample = pending_df
                        out_arr = gpu.collect_async(p_bank, output_mode)
                        _handle_metal_output(p_idx, out_arr, p_sample)
        else:
            raw_iter = _iter_input_frames_rgb(
                info,
                inp,
                chroma_mode=cfg.chroma_mode,
                wgif_radius=cfg.wgif_radius,
                wgif_eps=cfg.wgif_eps,
                full_range_override=cfg.full_range_input,
                max_frames=cfg.max_frames,
            )
            frame_stream = _iter_temporally_enhanced_frames(raw_iter, cfg, inp.ycbcr_matrix)

            for idx, raw_rgb, prepped_rgb in frame_stream:
                lin_dst = transform.forward_to_target_linear(prepped_rgb)
                # 对 HDR 目标实时计算符合 CTA-861.3 标准的 MaxCLL 与 MaxFALL (cd/m^2)
                if preset.encoding_kind in ("hdr_pq", "hdr_hlg"):
                    nits_rgb = np.maximum(lin_dst, 0.0) * transform.hdr_diffuse_nits
                    frame_max_c = np.max(nits_rgb, axis=-1)
                    measured_max_cll_nits = max(
                        measured_max_cll_nits, float(np.max(frame_max_c))
                    )
                    measured_max_fall_nits = max(
                        measured_max_fall_nits, float(np.mean(frame_max_c))
                    )

                di_rgb = transform._encode_target(lin_dst)
                if apply_dither:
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
                else:
                    assert ffmpeg_writer is not None
                    ffmpeg_writer.write_frame(di_out)

                frame_count += 1
                if progress_cb:
                    progress_cb(frame_count, cfg.max_frames or info.nb_frames)
    finally:
        if ffmpeg_writer is not None:
            ffmpeg_writer.close()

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

    # 配套 Sidecar 1: 监看还原 .cube 3D LUT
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
        gray = np.linspace(0.05, 0.95, 32)[:, None].repeat(3, axis=1)[None, :, :]
        gray_di = transform.forward_display_to_di(gray)
        gray_via_lut = cm.apply_tetrahedral_lut3d(gray_di, lut_arr)
        lut_neutral_mae = float(np.mean(np.abs(gray_via_lut - gray)))

        probes = np.linspace(0.08, 0.90, 10)
        rr, gg, bb = np.meshgrid(probes, probes, probes, indexing="ij")
        sample_disp = np.stack([rr, gg, bb], axis=-1)
        sample_di = transform.forward_display_to_di(sample_disp)
        via_lut = cm.apply_tetrahedral_lut3d(sample_di, lut_arr)
        lut_tetra_mae = float(np.mean(np.abs(via_lut - sample_disp)))

    cdl_path_str: Optional[str] = None
    if cfg.emit_cdl:
        cdl_path = Path(f"{sidecar_base}.cdl")
        write_asc_cdl_xml(
            cdl_path,
            shot_id=Path(input_path).stem,
            description=f"JIORU AI-to-DI Base CDL ({preset.label})",
        )
        cdl_path_str = str(cdl_path)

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
        "mdcv_st2086": fin.build_qt_mdcv_atom(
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
        ).hex(),
    }
    if preset.qt_gamma_atom is not None:
        qt_atoms["gama"] = fin.build_qt_gama_atom(preset.qt_gamma_atom).hex()
    if preset.encoding_kind in ("hdr_pq", "hdr_hlg"):
        qt_atoms["clli"] = fin.build_qt_clli_atom(
            int(round(measured_max_cll_nits)), int(round(measured_max_fall_nits))
        ).hex()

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
    passport = {
        "schema": "jioru.ai2di.passport.v1",
        "source": asdict(info),
        "pipeline": {
            "compute_backend": compute_backend_label,
            "video_encoder": video_encoder_used,
            "hw_encode": bool(cfg.hw_encode and video_encoder_used == "prores_videotoolbox"),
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
            "rolloff_mode": effective_rolloff,
            "tone_map": transform.tone_map,
            "aces_standard_version": "2.1.0",
            "peak_nits": transform.peak_nits,
            "hdr_diffuse_nits": transform.hdr_diffuse_nits,
            "gamut_compression": transform.gamut_compress,
            "cat_method": cfg.cat_method,
            "tpdf_blue_noise_dither": apply_dither,
            "timecode_start": cfg.timecode,
        },
        "outputs": {
            "primary_path": str(out_path),
            "frames_written": frame_count,
            "files_sample": written_files[:5],
            "viewing_restore_lut": lut_path_str,
            "asc_cdl": cdl_path_str,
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
            "quicktime_atoms_hex": qt_atoms,
            "mxf_cdci_descriptor": mxf_desc,
            "exr_attributes": last_exr_meta
            or fin.build_exr_metadata_dict(
                primaries_8=primaries8,
                fps_num=info.fps_num,
                fps_den=info.fps_den,
                timecode_hmsf=tc_base,
                is_aces_ap0=preset.is_aces_ap0,
            ),
        },
    }

    if cfg.emit_passport:
        passport_path = Path(f"{sidecar_base}_passport.json")
        write_json_passport(passport_path, passport)
        passport["outputs"]["color_passport"] = str(passport_path)

    return passport
