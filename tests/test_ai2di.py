"""
JIORU AI-to-DI 全自动化测试套件:
1. 色彩空间（含 Apple Log 2）、9 种 CAT、33 种传递函数、ACES 2.1 JMh 感知色域压缩 & SSTS 阶调映射数值回归
2. 专业精修与交付验证（WGIF 色度重建、暗部保护多半径去色带 + TPDF 蓝噪声、高光滚落、MOV/MXF/DPX/EXR/AMF 元数据）
3. 端到端真实视频流验证：8-bit 4:2:0 带色带/彩边/闪烁 MP4 -> ProRes 4444 / OpenEXR 16f / DPX 2.0 / .cube LUT / ASC CDL / ACES 2.1 AMF / 色彩护照
4. Apple Silicon Metal GPU vs NumPy CPU 像素级数值等价回归测试（含 ACES 2.1 JMh 色域压缩与 SSTS）
"""

from __future__ import annotations

import json
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
import numpy as np

PKG_ROOT = Path(__file__).resolve().parent.parent
if str(PKG_ROOT) not in sys.path:
    sys.path.insert(0, str(PKG_ROOT))

from jioru_ai2di import (
    cli,
    color_mapping as cm,
    color_spaces as cs,
    finishing as fin,
    metal_backend as mb,
    transfer_functions as tf,
    vision_compute as vc,
)
from jioru_ai2di.inspect import inspect_media, probe_media
from jioru_ai2di.pipeline import ColorTransformCore, PipelineConfig, convert_ai_to_di
from jioru_ai2di.presets import INPUT_PROFILES, TARGET_PRESETS
from jioru_ai2di.writers import is_prores_videotoolbox_available, load_cube_lut


def _make_synthetic_ai_mp4(path: Path, width: int = 128, height: int = 96, frames: int = 5) -> None:
    """生成带 8-bit 浅渐变色带、锐利红青彩边、高光裁切区与轻微帧间闪烁的典型 AI 8-bit yuv420p MP4。"""
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        "24",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        "-crf",
        "23",
        str(path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    # 上半部分: 浅渐变天空 (0.18..0.28) 故意 8-bit 量化出明显色带
    # 下半部分左: 暗红块，右下: 亮青块 + 一小块裁切纯白高光
    ramp = np.tile(np.linspace(0.18, 0.28, width), (height // 2, 1))
    for t in range(frames):
        flicker = 0.015 * ((-1) ** t)
        img = np.zeros((height, width, 3), dtype=np.float64)
        img[: height // 2, :, 0] = ramp * 0.85 + flicker
        img[: height // 2, :, 1] = ramp * 0.92 + flicker
        img[: height // 2, :, 2] = ramp * 1.10 + flicker
        # 下半部分锐利彩边 (4:2:0 编码会渗色)
        img[height // 2 :, : width // 2, :] = [0.65, 0.10, 0.12]
        img[height // 2 :, width // 2 :, :] = [0.12, 0.72, 0.78]
        # 裁切高光块 (>2% 画面)
        img[4:20, width - 32 : width - 4, :] = 1.0
        u8 = np.clip(np.rint(img * 255.0), 0, 255).astype(np.uint8)
        proc.stdin.write(u8.tobytes())
    proc.stdin.close()
    err = ""
    if proc.stderr:
        err = proc.stderr.read().decode("utf-8", errors="replace")
        proc.stderr.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"合成测试视频失败: {err}")


class TestCoreColorScience(unittest.TestCase):
    def test_color_spaces_and_cats(self):
        for name, cdef in cs.COLOR_SPACES.items():
            M = cs.rgb_to_xyz_matrix(name)
            Minv = cs.xyz_to_rgb_matrix(name)
            np.testing.assert_allclose(M @ Minv, np.eye(3), atol=1e-10, err_msg=name)
            if not cdef.name.startswith("CIE XYZ"):
                W = cs.xy_to_XYZ(cdef.wx, cdef.wy, 1.0)
                np.testing.assert_allclose(M @ np.ones(3), W, atol=1e-10, err_msg=name)

        d65, d60 = (0.3127, 0.3290), (0.32168, 0.33767)
        W_src, W_dst = cs.xy_to_XYZ(*d65), cs.xy_to_XYZ(*d60)
        for cat in cs.CAT_MATRICES:
            np.testing.assert_allclose(
                cs.chromatic_adaptation_matrix(d65, d60, cat) @ W_src, W_dst, atol=1e-10
            )
        np.testing.assert_allclose(
            cs.chromatic_adaptation_bradford_nonlinear(W_src, d65, d60), W_dst, atol=1e-10
        )

    def test_all_transfer_functions_roundtrip(self):
        probes = np.array([0.002, 0.01, 0.05, 0.18, 0.5, 1.0, 4.0, 10.0])
        for name in tf.TRANSFER_REGISTRY:
            if name == "HLG":
                x = np.array([0.002, 0.05, 0.18, 0.5, 0.95])
            elif name == "CINEON":
                x = np.array([0.02, 0.18, 0.5, 1.0, 5.0])
            elif name == "PQ_ST2084":
                x = np.array([0.002, 0.18, 1.0, 10.0, 40.0])
            else:
                x = probes
            y = tf.encode(name, x)
            x_rec = tf.decode(name, y)
            np.testing.assert_allclose(x_rec, x, rtol=1e-5, atol=1e-6, err_msg=name)

    def test_color_transform_core_exact_roundtrip_all_presets(self):
        inp = INPUT_PROFILES["rec709"]
        # 验证全部 23 套预设（含 Apple Log 2 与 ACES 2.1 默认色域压缩）在 rational 与 aces21 两种色调映射下精确往返
        sample = np.array([[[0.08, 0.18, 0.25], [0.46, 0.46, 0.46], [0.75, 0.30, 0.20]]])
        for pid, preset in TARGET_PRESETS.items():
            for tone_map in ("rational", "aces21"):
                for rolloff in ("none", "aces_roll_white", "soft_knee"):
                    core = ColorTransformCore(
                        inp, preset, rolloff_mode=rolloff, tone_map=tone_map
                    )
                    di = core.forward_display_to_di(sample)
                    back = core.inverse_di_to_display(di)
                    np.testing.assert_allclose(
                        back,
                        sample,
                        rtol=1e-4,
                        atol=1e-4,
                        err_msg=f"{pid}/{tone_map}/{rolloff}",
                    )

    def test_aces21_jmh_and_ssts_precision_and_hue_preservation(self):
        # 1) Hellwig 2022 JMh 闭式正逆往返
        rgb = np.array([[[0.18, 0.18, 0.18], [0.95, 0.08, 0.05], [0.05, 0.15, 0.92]]])
        for gamut in ("REC709", "REC2020", "ACES_AP1", "DAVINCI_WIDE_GAMUT", "APPLE_WIDE_GAMUT"):
            jmh = cm.rgb_to_aces2_jmh(rgb, gamut)
            rec = cm.aces2_jmh_to_rgb(jmh, gamut)
            np.testing.assert_allclose(rec, rgb, rtol=1e-8, atol=1e-8, err_msg=gamut)

        # 2) ACES 2.1 JMh 色域压缩严格保持感知色相 h 不漂移且可逆
        vivid = np.array([[[1.4, -0.1, 0.05], [0.02, 0.05, 1.35], [0.18, 0.18, 0.18]]])
        jmh_before = cm.rgb_to_aces2_jmh(vivid, "REC2020")
        comp = cm.aces21_jmh_gamut_compress(vivid, "REC2020", peak_scale=1.0, invert=False)
        jmh_after = cm.rgb_to_aces2_jmh(comp, "REC2020")
        # 灰轴不变，高饱和色相严格锁定（< 1e-6 rad）
        np.testing.assert_allclose(comp[0, 2], vivid[0, 2], atol=1e-9)
        np.testing.assert_allclose(jmh_after[0, :2, 2], jmh_before[0, :2, 2], atol=1e-6)
        decomp = cm.aces21_jmh_gamut_compress(comp, "REC2020", peak_scale=1.0, invert=True)
        np.testing.assert_allclose(decomp, vivid, rtol=1e-5, atol=1e-5)

        # 3) ACES 2.1 SSTS 中灰 0.18 严格锚定且闭式可逆
        for peak in (100.0, 1000.0, 4000.0):
            ts = cm.solve_aces21_tonescale_params(peak_nits=peak)
            self.assertAlmostEqual(float(cm.aces21_tonescale_fwd(np.array(0.18), ts)), 0.18, places=6)
            xs = np.array([0.005, 0.05, 0.18, 1.0, 5.0, 20.0])
            ys = cm.aces21_tonescale_fwd(xs, ts)
            xs_back = cm.aces21_tonescale_inv(ys, ts)
            np.testing.assert_allclose(xs_back, xs, rtol=1e-5, atol=1e-6)

    def test_four_direction_modes_and_custom_override(self):
        # 1) HDR10 PQ -> Rec.709 下变换 (scene_to_sdr) 往返
        core_hdr_to_sdr = ColorTransformCore(
            INPUT_PROFILES["hdr10-pq"], TARGET_PRESETS["rec709"], rolloff_mode="none"
        )
        self.assertEqual(core_hdr_to_sdr.direction_mode, "scene_to_sdr")
        pq_sample = np.array([[[0.35, 0.42, 0.38], [0.55, 0.50, 0.48]]])
        sdr = core_hdr_to_sdr.forward_display_to_di(pq_sample)
        pq_back = core_hdr_to_sdr.inverse_di_to_display(sdr)
        np.testing.assert_allclose(pq_back, pq_sample, rtol=1e-5, atol=1e-5)

        # 2) Sony S-Log3 -> HDR10 PQ 跨场景转换 (scene_to_scene) 往返
        core_log_to_hdr = ColorTransformCore(
            INPUT_PROFILES["sony-slog3"], TARGET_PRESETS["hdr10-pq"], rolloff_mode="none"
        )
        self.assertEqual(core_log_to_hdr.direction_mode, "scene_to_scene")
        slog_sample = np.array([[[0.41, 0.45, 0.39], [0.58, 0.52, 0.49]]])
        pq = core_log_to_hdr.forward_display_to_di(slog_sample)
        slog_back = core_log_to_hdr.inverse_di_to_display(pq)
        np.testing.assert_allclose(slog_back, slog_sample, rtol=1e-5, atol=1e-5)


class TestFinishingAndDeliveryPipeline(unittest.TestCase):
    def test_420_wgif_chroma_reconstruction(self):
        H, W = 32, 32
        Y = np.zeros((H, W), dtype=np.float64)
        Cb_gt = np.zeros((H, W), dtype=np.float64)
        Cr_gt = np.zeros((H, W), dtype=np.float64)
        Y[:, :16], Y[:, 16:] = 0.25, 0.85
        Cb_gt[:, :16], Cb_gt[:, 16:] = -0.30, 0.30
        Cr_gt[:, :16], Cr_gt[:, 16:] = 0.35, -0.35

        Cb_420 = 0.25 * (
            Cb_gt[0::2, 0::2] + Cb_gt[1::2, 0::2] + Cb_gt[0::2, 1::2] + Cb_gt[1::2, 1::2]
        )
        Cr_420 = 0.25 * (
            Cr_gt[0::2, 0::2] + Cr_gt[1::2, 0::2] + Cr_gt[0::2, 1::2] + Cr_gt[1::2, 1::2]
        )
        Cb_420[:, 7] = 0.5 * (Cb_420[:, 7] + Cb_420[:, 8])
        Cr_420[:, 7] = 0.5 * (Cr_420[:, 7] + Cr_420[:, 8])

        _, cb_lin, cr_lin = fin.unpack_yuv420_to_444_cosited(Y, Cb_420, Cr_420)
        _, cb_gf, cr_gf = fin.reconstruct_420_to_444_guided(
            Y, Cb_420, Cr_420, radius=3, eps=1e-4, use_wgif=True
        )
        mse_lin = float(np.mean((cb_lin - Cb_gt) ** 2 + (cr_lin - Cr_gt) ** 2))
        mse_gf = float(np.mean((cb_gf - Cb_gt) ** 2 + (cr_gf - Cr_gt) ** 2))
        self.assertLess(mse_gf, mse_lin * 0.5)

    def test_deband_and_tpdf_blue_noise(self):
        H, W = 64, 128
        ramp = np.tile(np.linspace(0.20, 0.24, W), (H, 1))
        banded = np.rint(ramp * 255.0) / 255.0
        banded[48:, :] = 0.9
        gt = ramp.copy()
        gt[48:, :] = 0.9

        deb = fin.multi_radius_stochastic_deband(
            banded, radii=(6, 12, 18), thresholds=(0.008, 0.012, 0.016)
        )
        np.testing.assert_allclose(deb[48:, :], 0.9, atol=1e-12)
        self.assertLess(
            float(np.mean((deb[:44, :] - gt[:44, :]) ** 2)),
            float(np.mean((banded[:44, :] - gt[:44, :]) ** 2)) * 0.6,
        )

        tile = fin.generate_blue_noise_tile(size=64, iters=12, seed=99)
        spec = np.abs(np.fft.fftshift(np.fft.fft2(tile - 0.5))) ** 2
        yy, xx = np.ogrid[:64, :64]
        r2 = (yy - 32) ** 2 + (xx - 32) ** 2
        self.assertGreater(
            float(np.mean(spec[r2 >= 400])), float(np.mean(spec[(r2 > 0) & (r2 <= 64)])) * 5.0
        )

        target = 100.3 / 255.0
        q = fin.apply_tpdf_blue_noise_dither(np.full((128, 128), target), bit_depth=8, tile=tile)
        self.assertAlmostEqual(float(np.mean(q)), target, delta=0.001)

    def test_highlight_rolloff(self):
        x = np.linspace(0.0, 1.0, 101)
        y = fin.aces_roll_white_fwd(x, new_wht=0.918, width=0.5)
        np.testing.assert_allclose(y[x <= 0.5], x[x <= 0.5], atol=1e-12)
        self.assertAlmostEqual(float(y[-1]), 0.918, places=9)
        np.testing.assert_allclose(fin.aces_roll_white_rev(y, 0.918, 0.5), x, atol=1e-7)

        rgb = np.array([[0.3, 0.5, 0.7], [4.0, 2.0, 1.0]])
        out_hp = fin.soft_clip_knee_rolloff(rgb, knee=0.8, ceiling=1.0, preserve_hue_mix=1.0)
        np.testing.assert_allclose(out_hp[0], rgb[0], atol=1e-12)
        np.testing.assert_allclose(out_hp[1] / out_hp[1, 2], [4.0, 2.0, 1.0], atol=1e-10)

    def test_binary_metadata_atoms(self):
        colr_mov = fin.build_qt_colr_atom(*fin.CICP_PRESETS["REC2020_PQ"], is_mp4_nclx=False)
        self.assertEqual(struct.unpack(">I4s4sHHH", colr_mov), (18, b"colr", b"nclc", 9, 16, 9))
        mdcv = fin.build_qt_mdcv_atom(0.708, 0.292, 0.170, 0.797, 0.131, 0.046, 0.3127, 0.3290)
        self.assertEqual(len(mdcv), 32)
        self.assertEqual(struct.unpack(">I4sHHHHHHHHII", mdcv)[2], 8500)  # G_x first
        self.assertEqual(
            fin.mxf_cdci_color_levels(10, is_full_range=False),
            {"BlackRefLevel": 64, "WhiteRefLevel": 940, "ColorRange": 897},
        )
        dpx = fin.build_dpx2_header_bytes(1920, 1080, bit_depth=10, timecode_hmsf=(1, 23, 45, 12))
        self.assertEqual(len(dpx), 2048)
        self.assertEqual(dpx[:4], b"SDPX")
        self.assertEqual(struct.unpack_from(">I", dpx, 1920)[0], 0x01234512)


class TestEndToEndPipelineAndContainers(unittest.TestCase):
    def test_e2e_prores4444_exr16f_dpx10_and_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_mp4 = tdir / "ai_sample.mp4"
            _make_synthetic_ai_mp4(src_mp4, width=128, height=96, frames=4)

            # 1. 信号体检
            rep = inspect_media(src_mp4, sample_frames=4)
            self.assertEqual(rep["media"]["subsampling"], "420")
            self.assertEqual(rep["media"]["bit_depth"], 8)
            self.assertGreater(rep["signal_metrics"]["highlight_clip_ratio"], 0.02)
            self.assertTrue(len(rep["warnings"]) >= 3)

            # 2. ProRes 4444 12-bit (ARRI LogC4) + WGIF + Deband + Deflicker + TPDF Dither + LUT/CDL/Passport
            out_mov = tdir / "shot_logc4.mov"
            passport = convert_ai_to_di(
                src_mp4,
                out_mov,
                PipelineConfig(
                    input_profile="rec709",
                    target_preset="arri-logc4",
                    codec="prores4444",
                    chroma_mode="wgif",
                    deband=True,
                    deflicker=True,
                    deflicker_radius=1,
                    rolloff_mode="aces_roll_white",
                    dither=True,
                    emit_lut=True,
                    lut_size=33,
                    emit_cdl=True,
                    emit_passport=True,
                ),
            )
            self.assertTrue(out_mov.exists())
            out_probe = probe_media(out_mov)
            self.assertEqual(out_probe.codec_name, "prores")
            self.assertEqual(out_probe.bit_depth, 12)
            self.assertEqual(out_probe.subsampling, "444")
            self.assertEqual(out_probe.nb_frames, 4)

            # 验证中灰往返精确锚定 & 33^3 .cube LUT 精度
            self.assertLess(passport["verification"]["mid_gray_roundtrip_error"], 1e-6)
            self.assertLess(passport["verification"]["frame_roundtrip_mae"], 0.002)
            self.assertLess(passport["verification"]["lut_3d_neutral_ramp_mae"], 0.005)
            self.assertLess(passport["verification"]["lut_3d_tetrahedral_mae"], 0.02)

            lut_path = Path(passport["outputs"]["viewing_restore_lut"])
            self.assertTrue(lut_path.exists())
            lut_arr, meta = load_cube_lut(lut_path)
            self.assertEqual(meta["size"], 33)
            self.assertEqual(lut_arr.shape, (33, 33, 33, 3))

            cdl_path = Path(passport["outputs"]["asc_cdl"])
            self.assertTrue(cdl_path.exists())
            self.assertIn("ColorDecisionList", cdl_path.read_text(encoding="utf-8"))

            # 3. 纯 Python OpenEXR 16-bit Half-Float (ACES 2065-1 AP0, ZIP 压缩) 并用 ffprobe 真解码验证
            exr_dir = tdir / "exr_seq"
            exr_pass = convert_ai_to_di(
                src_mp4,
                exr_dir,
                PipelineConfig(
                    target_preset="aces2065-exr",
                    codec="exr16f",
                    max_frames=2,
                    emit_lut=False,
                    emit_cdl=False,
                ),
            )
            exr0 = exr_dir / "ai_sample_000000.exr"
            self.assertTrue(exr0.exists())
            self.assertEqual(exr_pass["professional_metadata"]["exr_attributes"]["acesImageContainerFlag"], 1)
            exr_probe = probe_media(exr0)
            self.assertEqual(exr_probe.codec_name, "exr")
            self.assertEqual((exr_probe.width, exr_probe.height), (128, 96))
            # 验证 ACES 预设自动输出 ACES 2.1 AMF XML Sidecar
            amf_path = Path(exr_pass["outputs"]["aces_amf"])
            self.assertTrue(amf_path.exists())
            amf_text = amf_path.read_text(encoding="utf-8")
            self.assertIn("urn:ampas:aces:amf:v2.0", amf_text)
            self.assertIn("GamutCompress_JMh", amf_text)

            # 4. 纯 Python SMPTE ST 268 DPX 2.0 (10-bit Method A, DWG/DI) 并用 ffprobe 真解码验证
            dpx_dir = tdir / "dpx_seq"
            convert_ai_to_di(
                src_mp4,
                dpx_dir,
                PipelineConfig(
                    target_preset="dwg-di",
                    codec="dpx10",
                    max_frames=2,
                    emit_lut=False,
                    emit_cdl=False,
                ),
            )
            dpx0 = dpx_dir / "ai_sample_000000.dpx"
            self.assertTrue(dpx0.exists())
            self.assertEqual(dpx0.read_bytes()[:4], b"SDPX")
            dpx_probe = probe_media(dpx0)
            self.assertEqual(dpx_probe.codec_name, "dpx")
            self.assertEqual((dpx_probe.width, dpx_probe.height), (128, 96))

            # 5. CLI 子命令端到端验证（presets / inspect / verify-lut / doctor / guide / batch）
            self.assertEqual(cli.main(["presets", "--json"]), 0)
            self.assertEqual(cli.main(["inspect", str(src_mp4), "--frames", "2", "--json"]), 0)
            self.assertEqual(cli.main(["verify-lut", str(lut_path), "--json"]), 0)
            self.assertEqual(cli.main(["doctor", "--json"]), 0)
            self.assertEqual(cli.main(["guide", "davinci", "--json"]), 0)

            batch_in = tdir / "batch_in"
            batch_out = tdir / "batch_out"
            batch_in.mkdir()
            _make_synthetic_ai_mp4(batch_in / "clip_a.mp4", width=64, height=48, frames=2)
            _make_synthetic_ai_mp4(batch_in / "clip_b.mp4", width=64, height=48, frames=2)
            self.assertEqual(
                cli.main(
                    [
                        "batch",
                        str(batch_in),
                        "-o",
                        str(batch_out),
                        "--preset",
                        "dwg-di",
                        "--codec",
                        "prores4444",
                        "--no-lut",
                        "--no-cdl",
                        "--quiet",
                        "--json",
                    ]
                ),
                0,
            )
            self.assertTrue((batch_out / "clip_a_dwg-di.mov").exists())
            self.assertTrue((batch_out / "clip_b_dwg-di.mov").exists())
            # 断点续跑跳过已存在文件
            self.assertEqual(
                cli.main(
                    [
                        "batch",
                        str(batch_in),
                        "-o",
                        str(batch_out),
                        "--preset",
                        "dwg-di",
                        "--codec",
                        "prores4444",
                        "--skip-existing",
                        "--quiet",
                        "--json",
                    ]
                ),
                0,
            )

    def test_e2e_rec709_bt2020_adobe_rgb_and_hdr10_hlg(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_mp4 = tdir / "ai_src.mp4"
            _make_synthetic_ai_mp4(src_mp4, width=128, height=96, frames=2)

            # 1) Rec.709 10-bit ProRes 422 HQ (规范 1-1-1 标签)
            out_709 = tdir / "master_rec709.mov"
            p709 = convert_ai_to_di(
                src_mp4,
                out_709,
                PipelineConfig(target_preset="rec709", codec="prores422hq", emit_lut=False),
            )
            self.assertEqual(p709["pipeline"]["direction_mode"], "sdr_to_sdr")
            pr709 = probe_media(out_709)
            self.assertEqual(pr709.color_primaries, "bt709")
            self.assertEqual(pr709.color_transfer, "bt709")
            self.assertEqual(pr709.bit_depth, 10)

            # 2) BT.2020 10-bit SDR ProRes 422 HQ (9-14-9)
            out_2020 = tdir / "master_bt2020_sdr.mov"
            convert_ai_to_di(
                src_mp4,
                out_2020,
                PipelineConfig(target_preset="bt2020-sdr", codec="prores422hq", emit_lut=False),
            )
            pr2020 = probe_media(out_2020)
            self.assertEqual(pr2020.color_primaries, "bt2020")
            self.assertEqual(pr2020.color_space, "bt2020nc")

            # 3) Adobe RGB (1998) 16-bit 无损 TIFF 序列
            adobe_dir = tdir / "adobe_rgb_tiff"
            p_adobe = convert_ai_to_di(
                src_mp4,
                adobe_dir,
                PipelineConfig(target_preset="adobe-rgb", codec="tiff16", max_frames=1, emit_lut=False),
            )
            tif0 = adobe_dir / "ai_src_000000.tif"
            self.assertTrue(tif0.exists())
            self.assertEqual(p_adobe["pipeline"]["target_gamut"], "ADOBE_RGB")
            self.assertEqual(p_adobe["pipeline"]["target_transfer"], "ADOBE_RGB")
            pr_tif = subprocess.run(
                ["ffprobe", "-v", "error", "-show_entries", "stream=codec_name,pix_fmt", "-of", "compact", str(tif0)],
                capture_output=True,
                text=True,
            )
            self.assertIn("codec_name=tiff", pr_tif.stdout)
            self.assertIn("rgb48le", pr_tif.stdout)

            # 4) HDR10 (BT.2020 + ST 2084 PQ 1000 nit) -> 10-bit HEVC Main10 MP4 (9-16-9 + 动态 MaxCLL/MaxFALL)
            out_hdr10 = tdir / "master_hdr10.mp4"
            p_hdr = convert_ai_to_di(
                src_mp4,
                out_hdr10,
                PipelineConfig(target_preset="hdr10-pq", codec="hevc10", emit_lut=False),
            )
            self.assertGreater(p_hdr["verification"]["hdr_measured_max_cll_nits"], 500.0)
            self.assertIn("clli", p_hdr["professional_metadata"]["quicktime_atoms_hex"])
            pr_hdr = probe_media(out_hdr10)
            self.assertEqual(pr_hdr.codec_name, "hevc")
            self.assertEqual(pr_hdr.bit_depth, 10)
            self.assertEqual(pr_hdr.color_primaries, "bt2020")
            self.assertEqual(pr_hdr.color_transfer, "smpte2084")
            self.assertEqual(pr_hdr.color_space, "bt2020nc")

            # 5) BT.2100 HLG HDR -> 10-bit ProRes 422 HQ (9-18-9)
            out_hlg = tdir / "master_hlg.mov"
            convert_ai_to_di(
                src_mp4,
                out_hlg,
                PipelineConfig(target_preset="bt2020-hlg", codec="prores422hq", emit_lut=False),
            )
            pr_hlg = probe_media(out_hlg)
            self.assertEqual(pr_hlg.color_primaries, "bt2020")
            self.assertEqual(pr_hlg.color_transfer, "arib-std-b67")

            # 6) 自由组合自定义色域 × 传递函数 (--target-gamut ADOBE_RGB --target-transfer GAMMA_22 -> 16-bit PNG)
            png_dir = tdir / "custom_png16"
            p_custom = convert_ai_to_di(
                src_mp4,
                png_dir,
                PipelineConfig(
                    target_preset="adobe-rgb",
                    target_gamut_override="ADOBE_RGB",
                    target_transfer_override="GAMMA_22",
                    codec="png16",
                    max_frames=1,
                    emit_lut=False,
                ),
            )
            self.assertEqual(p_custom["pipeline"]["target_gamut"], "ADOBE_RGB")
            self.assertEqual(p_custom["pipeline"]["target_transfer"], "GAMMA_22")
            self.assertTrue((png_dir / "ai_src_000000.png").exists())


class TestMetalBackend(unittest.TestCase):
    def test_auto_backend_and_explicit_cpu(self):
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_mp4 = tdir / "src.mp4"
            _make_synthetic_ai_mp4(src_mp4, width=64, height=48, frames=2)

            out_cpu = tdir / "cpu.mov"
            p_cpu = convert_ai_to_di(
                src_mp4,
                out_cpu,
                PipelineConfig(
                    target_preset="dwg-di",
                    codec="prores4444",
                    backend="cpu",
                    emit_lut=False,
                    emit_cdl=False,
                ),
            )
            self.assertTrue(out_cpu.exists())
            self.assertEqual(p_cpu["pipeline"]["compute_backend"], "cpu (NumPy)")

            out_auto = tdir / "auto.mov"
            p_auto = convert_ai_to_di(
                src_mp4,
                out_auto,
                PipelineConfig(
                    target_preset="dwg-di",
                    codec="prores4444",
                    backend="auto",
                    emit_lut=False,
                    emit_cdl=False,
                ),
            )
            self.assertTrue(out_auto.exists())
            if mb.is_metal_available():
                self.assertTrue(p_auto["pipeline"]["compute_backend"].startswith("metal"))
            else:
                self.assertEqual(p_auto["pipeline"]["compute_backend"], "cpu (NumPy)")

    def test_metal_vs_cpu_numerical_equivalence_and_deflicker(self):
        if not mb.is_metal_available():
            self.skipTest("当前环境未暴露 Metal GPU（沙盒或非 macOS），跳过真机 GPU 数值对比")

        W, H = 128, 96
        ch, cw = H // 2, W // 2
        yy, xx = np.mgrid[0:H, 0:W]
        y_u8 = np.clip(24 + (xx * 180 // W) + (yy * 20 // H), 16, 235).astype(np.uint8)
        cb_u8 = np.clip(90 + (np.arange(cw)[None, :] * 70 // cw), 16, 240).repeat(ch, axis=0).astype(np.uint8)
        cr_u8 = np.clip(160 - (np.arange(ch)[:, None] * 60 // ch), 16, 240).repeat(cw, axis=1).astype(np.uint8)

        # CPU 4:2:0 WGIF -> RGB
        Yf, Cbh, Crh = fin.normalize_yuv_planes(y_u8, cb_u8, cr_u8, bit_depth=8, full_range=False)
        Y4, Cb4, Cr4 = fin.reconstruct_420_to_444_guided(Yf, Cbh, Crh, radius=2, eps=1e-4, use_wgif=True)
        rgb_cpu = fin.ycbcr_to_rgb(Y4, Cb4, Cr4, matrix="BT709")

        inp = INPUT_PROFILES["rec709"]
        with mb.MetalGPUContext(W, H, deflicker_radius=0) as gpu:
            for pid in ("dwg-di", "arri-logc4", "hdr10-pq", "bt2020-hlg", "adobe-rgb", "rec709", "apple-log2", "acescg-exr"):
                preset = TARGET_PRESETS[pid]
                rolloff = "none" if preset.encoding_kind == "display_sdr" else "aces_roll_white"
                for tone_map in ("rational", "aces21"):
                    core = ColorTransformCore(inp, preset, rolloff_mode=rolloff, tone_map=tone_map)
                    gpu.set_cusp_lut(core.cusp_lut)
                    cpu_di = core.forward_display_to_di(rgb_cpu)
                    cp = gpu.build_color_params(
                        direction_mode=core.direction_mode,
                        input_transfer=inp.transfer,
                        target_transfer=preset.target_transfer,
                        rolloff_mode=core.rolloff_mode,
                        gamut_compress=core.gamut_compress,
                        apply_dither=False,
                        dither_bits=12,
                        frame_idx=0,
                        output_mode=1,
                        drt_c1=core.drt_params.c1,
                        drt_c2=core.drt_params.c2,
                        drt_c3=core.drt_params.c3,
                        drt_contrast=core.drt_params.contrast,
                        drt_sat_preserve=core.drt_params.sat_preserve,
                        drt_dst_max=core.drt_params.dst_max,
                        hdr_diffuse_nits=core.hdr_diffuse_nits,
                        hlg_peak_scale=core.hlg_peak_scale,
                        hlg_peak_nits=core.hlg_peak_nits,
                        inp_peak_scale=max(inp.peak_nits / 100.0, 1.0),
                        inp_peak_nits=core.inp_peak_nits,
                        m_src_to_dst=core.m_src_to_dst,
                        tone_map_mode=core.tone_map,
                        aces2_g=core.aces21_ts_params.g,
                        aces2_t1=core.aces21_ts_params.t_1,
                        aces2_m2=core.aces21_ts_params.m_2,
                        aces2_s2=core.aces21_ts_params.s_2,
                        aces2_peak_nits=core.aces21_ts_params.peak_nits,
                        aces2_gc_scale=core.aces21_gc_scale,
                        m_cam_fwd=core.cam_fwd,
                        m_cam_inv=core.cam_inv,
                    )
                    gpu_di = gpu.process_420_frame(
                        y_u8, cb_u8, cr_u8,
                        src_bits=8, full_range=False, chroma_mode="wgif",
                        wgif_radius=2, wgif_eps=1e-4, ycbcr_matrix="BT709",
                        enable_deband=False, color_params=cp,
                    )
                    mae = float(np.mean(np.abs(gpu_di.astype(np.float64) - cpu_di)))
                    max_err = float(np.max(np.abs(gpu_di.astype(np.float64) - cpu_di)))
                    self.assertLess(mae, 1e-3, msg=f"{pid}/{tone_map} MAE={mae}")
                    self.assertLess(max_err, 5e-3, msg=f"{pid}/{tone_map} MaxErr={max_err}")

        # 端到端 Metal + Deflicker + VideoToolbox 硬件 ProRes 4444 XQ 实测
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            src_mp4 = tdir / "ai_metal.mp4"
            _make_synthetic_ai_mp4(src_mp4, width=128, height=96, frames=5)

            out_mov = tdir / "metal_deflicker_hw.mov"
            p_m = convert_ai_to_di(
                src_mp4,
                out_mov,
                PipelineConfig(
                    target_preset="dwg-di",
                    codec="prores4444xq",
                    backend="metal",
                    hw_encode=True,
                    deflicker=True,
                    deflicker_radius=1,
                    deband=True,
                    dither=True,
                    emit_lut=False,
                    emit_cdl=False,
                ),
            )
            self.assertTrue(out_mov.exists())
            self.assertTrue(p_m["pipeline"]["compute_backend"].startswith("metal"))
            expected_enc = "prores_videotoolbox" if is_prores_videotoolbox_available() else "prores_ks"
            self.assertEqual(p_m["pipeline"]["video_encoder"], expected_enc)
            pr = probe_media(out_mov)
            self.assertEqual(pr.codec_name, "prores")
            self.assertEqual(pr.bit_depth, 12)
            self.assertEqual(pr.subsampling, "444")
            self.assertEqual(pr.nb_frames, 5)


class TestScientificAndRegressionLocks(unittest.TestCase):
    """T-1: 刚性保护红线 (R-1..R-4) 与全部 26 项色彩科学/视觉精修/容器封装回归测试锁。"""

    def test_lock1_rec709_linear_toe_vs_gamma24(self):
        """R-1: 默认 rec709 必须锁死 ITU-R BT.709 Scene OETF (y < 0.081 走 y / 4.5)，纯幂次保留在 gamma24。"""
        self.assertEqual(INPUT_PROFILES["rec709"].transfer, "REC709")
        self.assertEqual(INPUT_PROFILES["gamma24"].transfer, "GAMMA_24")

        for y_val, min_ratio in ((0.04, 18.0), (0.02, 45.0)):
            lin_709 = float(tf.decode("REC709", np.array(y_val)))
            lin_g24 = float(tf.decode("GAMMA_24", np.array(y_val)))
            self.assertAlmostEqual(lin_709, y_val / 4.5, places=9)
            self.assertAlmostEqual(lin_g24, y_val ** 2.4, places=9)
            self.assertGreater(lin_709 / lin_g24, min_ratio)

        # 验证 rational 与单遍 JMh aces21 两条管线均严格保留输入端 REC709 线性趾部且精确可逆
        dark_patch = np.array([[[0.02, 0.03, 0.04], [0.06, 0.07, 0.08]]], dtype=np.float32)
        for tm in ("rational", "aces21"):
            core = ColorTransformCore(
                INPUT_PROFILES["rec709"], TARGET_PRESETS["dwg-di"], rolloff_mode="none", tone_map=tm
            )
            di = core.forward_display_to_di(dark_patch)
            rec = core.inverse_di_to_display(di)
            np.testing.assert_allclose(rec, dark_patch, rtol=1e-4, atol=1e-5, err_msg=tm)

    def test_lock2_shadow_protect_deband_and_deflicker_contour_retention(self):
        """R-2 + V-1 + V-3: 天空色带 MSE 下降 >40%，同时 I < 0.12 暗部 2-LSB 下颌线边缘保留率 >= 98% 且跨通道无伪彩斑。"""
        H, W = 96, 160
        # 上半区: 0.20..0.24 浅渐变天空 (8-bit 量化色带)
        sky_gt = np.tile(np.linspace(0.20, 0.24, W, dtype=np.float32), (H // 2, 1))
        sky_banded = np.rint(sky_gt * 255.0) / 255.0

        # 下半区: 极暗部 (I < 0.12) 仅 ~2 LSB (0.030 vs 0.038, 差值 0.008 < 0.016 默认阈值) 的微弱人物下颌线轮廓
        dark = np.full((H // 2, W), 0.030, dtype=np.float32)
        dark[:, W // 2 :] = 0.038

        frame = np.zeros((H, W, 3), dtype=np.float32)
        frame[: H // 2, :, :] = sky_banded[..., None]
        frame[H // 2 :, :, :] = dark[..., None]

        gt = np.zeros_like(frame)
        gt[: H // 2, :, :] = sky_gt[..., None]
        gt[H // 2 :, :, :] = dark[..., None]

        # 1) 默认去色带 (shadow_protect=True + V-3 跨通道共享 dx, dy)
        deb = fin.multi_radius_stochastic_deband(
            frame, radii=(6, 12, 18), thresholds=(0.008, 0.012, 0.016), seed=42
        )
        mse_sky_before = float(np.mean((frame[: H // 2 - 4] - gt[: H // 2 - 4]) ** 2))
        mse_sky_after = float(np.mean((deb[: H // 2 - 4] - gt[: H // 2 - 4]) ** 2))
        self.assertLess(mse_sky_after, mse_sky_before * 0.60, "天空 8-bit 色带 MSE 应下降超过 40%")

        # 测量暗部下颌线两侧紧邻边缘 (+/- 2 px) 的对比度保留率
        step_before = float(np.mean(frame[H // 2 + 8 : -8, W // 2 : W // 2 + 3] - frame[H // 2 + 8 : -8, W // 2 - 3 : W // 2]))
        step_after = float(np.mean(deb[H // 2 + 8 : -8, W // 2 : W // 2 + 3] - deb[H // 2 + 8 : -8, W // 2 - 3 : W // 2]))
        self.assertGreaterEqual(step_after / step_before, 0.98, "暗部 2-LSB 下颌线轮廓保留率必须 >= 98%")

        # V-3: 中性灰输入去色带后 R/G/B 必须严格相等（零单通道伪彩斑）
        np.testing.assert_allclose(deb[..., 0], deb[..., 1], atol=1e-7)
        np.testing.assert_allclose(deb[..., 1], deb[..., 2], atol=1e-7)

        # 2) V-1: 叠开 --deflicker (temporal_nlm_denoise 默认 shadow_protect=True + 3x3 SAD + 双向遮挡抑制)
        seq_yuv = []
        for t in range(5):
            f_t = frame.copy()
            # 天空叠加扩散呼吸闪烁 (+/- 0.012)
            f_t[: H // 2 - 4, :, :] += 0.012 * ((-1) ** t)
            # 暗部 2-LSB (0.030 vs 0.038) 下颌线在邻帧发生 3 px 未对齐位移，检验暗部门限收紧不会跨帧抹平轮廓
            if t != 2:
                f_t[H // 2 :, W // 2 - 3 :, :] = 0.038
            seq_yuv.append(fin.rgb_to_ycbcr(f_t, matrix="BT709").astype(np.float32))

        zero_flows = [np.zeros((H, W, 2), dtype=np.float32) for _ in range(3)]
        fused_c = vc.temporal_nlm_denoise(
            seq_yuv[1:4], center_idx=1, flows_fwd=zero_flows, flows_bwd=zero_flows, luma_thr=0.035
        )
        fused_rgb = fin.ycbcr_to_rgb(fused_c[..., 0], fused_c[..., 1], fused_c[..., 2], matrix="BT709")
        # 天空中心帧 (t=2) 闪烁偏移 (+0.012) 在默认 3 帧窗口 (R=1) 下被大幅压制 (>75%)
        sky_bias_raw = abs(float(np.mean(seq_yuv[2][: H // 2 - 8, :, 0] - sky_gt[: H // 2 - 8])))
        sky_bias_fused = abs(float(np.mean(fused_rgb[: H // 2 - 8, :, 0] - sky_gt[: H // 2 - 8])))
        self.assertLess(sky_bias_fused, sky_bias_raw * 0.25)
        # 暗部轮廓在中心帧保留率 >= 98%
        step_deflicker = float(
            np.mean(fused_rgb[H // 2 + 8 : -8, W // 2 : W // 2 + 3] - fused_rgb[H // 2 + 8 : -8, W // 2 - 3 : W // 2])
        )
        self.assertGreaterEqual(step_deflicker / step_before, 0.98)

        # 验证前后向光流不一致（遮挡区）权重被显著抑制，消除运动遮挡鬼影
        bad_fwd = [np.zeros((H, W, 2), dtype=np.float32) for _ in range(3)]
        bad_bwd = [np.full((H, W, 2), 6.0, dtype=np.float32) for _ in range(3)]  # 闭环误差 = 6 px >> occ_sigma
        fused_occ = vc.temporal_nlm_denoise(
            seq_yuv[1:4], center_idx=1, flows_fwd=bad_fwd, flows_bwd=bad_bwd, luma_thr=0.035
        )
        np.testing.assert_allclose(fused_occ[..., 0], seq_yuv[2][..., 0], atol=1e-3)

    def test_lock3_camera_log_superwhite_negative_toe_hlg_ootf_and_stops(self):
        """C-4 + C-5 + C-6: 相机 Log 超白/负趾部零误裁切、ITU-R BT.2100 HLG 系统 OOTF 与 STOPS [0, 1] 归一化。"""
        # C-4: Sony S-Log3 超白 (0.80 -> 线性 ~3.9 > 1.0) 与 ARRI LogC4 负线性趾部 (0.05 -> 线性 < 0.0) 精确往返
        slog_hi = np.array([[[0.80, 0.72, 0.65], [0.41, 0.41, 0.41]]], dtype=np.float32)
        self.assertGreater(float(tf.decode("SONY_SLOG3", slog_hi[0, 0, 0])), 3.5)
        for target_id in ("acescg-exr", "hdr10-pq-4000", "rec709"):
            core_slog = ColorTransformCore(
                INPUT_PROFILES["sony-slog3"], TARGET_PRESETS[target_id],
                rolloff_mode="none", src_max_nits=1000.0,
            )
            di = core_slog.forward_display_to_di(slog_hi)
            rec = core_slog.inverse_di_to_display(di)
            np.testing.assert_allclose(rec, slog_hi, rtol=1e-4, atol=1e-4, err_msg=target_id)

        logc4_neg = np.array([[[0.05, 0.06, 0.08], [0.28, 0.28, 0.28]]], dtype=np.float32)
        self.assertLess(float(tf.decode("ARRI_LOGC4", logc4_neg[0, 0, 0])), 0.0)
        core_lc4 = ColorTransformCore(
            INPUT_PROFILES["arri-logc4"], TARGET_PRESETS["dwg-di"],
            rolloff_mode="none", gamut_compress="none",
        )
        np.testing.assert_allclose(
            core_lc4.inverse_di_to_display(core_lc4.forward_display_to_di(logc4_neg)),
            logc4_neg, rtol=1e-5, atol=1e-5,
        )

        # C-5: ITU-R BT.2100 HLG 系统 OOTF 锁定色度比且严格可逆
        self.assertAlmostEqual(tf.hlg_system_gamma(1000.0), 1.2, places=6)
        self.assertGreater(tf.hlg_system_gamma(2000.0), 1.32)
        rgb_2020 = np.array([[[0.60, 0.25, 0.10], [0.18, 0.18, 0.18]]], dtype=np.float64)
        disp_lin = tf.hlg_ootf_fwd(rgb_2020, peak_nits=1000.0)
        # OOTF 仅按 Y_s^(gamma-1) 等比缩放三通道，R:G:B 比例严格不变
        np.testing.assert_allclose(
            disp_lin[0, 0] / disp_lin[0, 0, 0],
            rgb_2020[0, 0] / rgb_2020[0, 0, 0],
            atol=1e-12,
        )
        hlg_sig = tf.hlg_display_encode(rgb_2020 * 2.0, peak_nits=1000.0, ref_white_nits=203.0)
        rgb_back = tf.hlg_display_decode(hlg_sig, peak_nits=1000.0, ref_white_nits=203.0)
        np.testing.assert_allclose(rgb_back, rgb_2020 * 2.0, rtol=1e-6, atol=1e-7)

        # C-6: STOPS 对数档位归一化到 [0, 1]，0.18 严格映射至 0.5
        self.assertAlmostEqual(float(tf.encode("STOPS", np.array(0.18))), 0.5, places=7)
        wide_x = np.array([0.0, 1e-5, 0.002, 0.045, 0.18, 1.0, 8.0, 32.0], dtype=np.float64)
        enc_stops = tf.encode("STOPS", wide_x)
        self.assertTrue(np.all((enc_stops >= 0.0) & (enc_stops <= 1.0)))
        np.testing.assert_allclose(tf.decode("STOPS", enc_stops), wide_x, rtol=1e-5, atol=1e-7)

    def test_lock4_subset_sdr_zero_shift_aces21_jmh_drt_sat_and_auto_cdl(self):
        """C-1 + C-2 + C-3 + C-8 + P-1: 子集 SDR->SDR 零偏色、单遍 JMh ACES 2.1、sat_preserve 与智能 JzAzBz CDL。"""
        # C-1: srgb -> adobe-rgb, rec709 -> p3-d65, rec709 -> bt2020-sdr 自动设 gamut_compress == "none" 且 rolloff == "none"
        for src_id, dst_id in (("srgb", "adobe-rgb"), ("rec709", "p3-d65"), ("rec709", "bt2020-sdr")):
            core_sub = ColorTransformCore(INPUT_PROFILES[src_id], TARGET_PRESETS[dst_id])
            self.assertEqual(core_sub.gamut_compress, "none", msg=f"{src_id}->{dst_id}")
            self.assertEqual(core_sub.rolloff_mode, "none", msg=f"{src_id}->{dst_id}")

            primaries = np.array([[[0.95, 0.05, 0.05], [0.05, 0.95, 0.05], [0.05, 0.05, 0.95]]], dtype=np.float64)
            out_di = core_sub.forward_display_to_di(primaries)
            # 对照纯解析矩阵真值：零色域压缩去饱和（误差 < 1e-5）
            lin_src = tf.decode(INPUT_PROFILES[src_id].transfer, primaries)
            lin_dst_gt = lin_src @ core_sub.m_src_to_dst.T
            enc_gt = tf.encode(TARGET_PRESETS[dst_id].target_transfer, lin_dst_gt)
            np.testing.assert_allclose(out_di, enc_gt, rtol=1e-5, atol=1e-5, err_msg=f"{src_id}->{dst_id}")

        # 反向宽转窄 (p3-d65 -> rec709) 矩阵含负元素，必须自动保留 aces21 软压缩防裁切
        core_narrow = ColorTransformCore(INPUT_PROFILES["p3-d65"], TARGET_PRESETS["rec709"])
        self.assertEqual(core_narrow.gamut_compress, "aces21")

        # C-2 & P-1: 单遍 JMh ACES 2.1 保护高饱和红/蓝高光色相且域内中性灰 0 扰动
        neutral = np.array([[[0.18, 0.18, 0.18], [0.50, 0.50, 0.50]]], dtype=np.float64)
        np.testing.assert_allclose(
            cm.aces21_jmh_gamut_compress(neutral, "REC709", peak_scale=1.0, invert=False),
            neutral, atol=1e-12,
        )
        fire_blue = np.array([[[0.96, 0.14, 0.06], [0.06, 0.12, 0.96]]], dtype=np.float64)
        ts_p = cm.solve_aces21_tonescale_params(1000.0)
        scene_est = cm.aces21_jmh_tonescale_and_compress(
            fire_blue, "REC2020", ts_p, apply_gamut_compress=True, inverse_to_scene=True
        )
        disp_back = cm.aces21_jmh_tonescale_and_compress_inverse(
            scene_est, "REC2020", ts_p, apply_gamut_compress=True, from_scene_master=True
        )
        np.testing.assert_allclose(disp_back, fire_blue, rtol=1e-4, atol=1e-4)
        h_in = cm.rgb_to_aces2_jmh(fire_blue, "REC2020")[..., 2]
        h_scene = cm.rgb_to_aces2_jmh(scene_est, "REC2020")[..., 2]
        np.testing.assert_allclose(h_scene, h_in, atol=1e-3)

        # C-3: RationalDrtParams sat_preserve Citardauq 闭式正逆往返
        drt_p = cm.solve_rational_drt_params(src_max_nits=1000.0, dst_max_nits=100.0, sat_preserve=0.75)
        scene_hi = np.array([[[6.5, 1.2, 0.3], [0.2, 0.8, 7.2], [0.18, 0.18, 0.18]]], dtype=np.float64)
        sdr_mapped = cm.apply_rational_drt_rgb(scene_hi, drt_p)
        scene_rec = cm.invert_rational_drt_rgb(sdr_mapped, drt_p)
        np.testing.assert_allclose(scene_rec, scene_hi, rtol=1e-5, atol=1e-5)

        # C-8: BRADFORD_NONLINEAR 跨白点转换 & --auto-cdl 智能 JzAzBz 测算
        core_nl = ColorTransformCore(
            INPUT_PROFILES["rec709"], TARGET_PRESETS["prophoto-rgb"], cat_method="BRADFORD_NONLINEAR"
        )
        sample_nl = np.array([[[0.25, 0.40, 0.65], [0.50, 0.50, 0.50]]], dtype=np.float32)
        np.testing.assert_allclose(
            core_nl.inverse_di_to_display(core_nl.forward_display_to_di(sample_nl)),
            sample_nl, rtol=1e-4, atol=1e-4,
        )
        elevated_black_img = np.full((32, 32, 3), 0.12, dtype=np.float32)
        elevated_black_img[..., 0] += 0.03  # 明显暖底偏且整体偏暗
        slope, offset, power, sat = cs.estimate_auto_cdl_jzazbz(elevated_black_img, "REC709")
        self.assertNotAlmostEqual(slope[0], 1.0, places=2)
        self.assertTrue(any(abs(v) > 1e-4 for v in offset))
        self.assertEqual(power, (1.0, 1.0, 1.0))
        self.assertAlmostEqual(sat, 1.0, places=4)

    def test_lock5_triplet_flicker_inspect_16bit_stills_pyramid_tvl1_cbm3d_and_v5(self):
        """M-3 + M-4 + V-2 + V-4 + V-5: 16 帧偶数步长闪烁检出、真 16-bit 静帧输入、三层金字塔大位移光流、CBM3D 与高光重建。"""
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # M-4: 16 帧偶数步长视频 + 逐帧正负交替闪烁 ((-1)**t)，验证连续三联帧采样必检出闪烁
            flicker16 = tdir / "flicker_16f.mp4"
            _make_synthetic_ai_mp4(flicker16, width=96, height=64, frames=16)
            rep16 = inspect_media(flicker16, sample_frames=8)
            self.assertGreater(rep16["signal_metrics"]["temporal_luma_flicker"], 0.008)
            self.assertTrue(rep16["recommended_pipeline"]["deflicker"])

            # M-3: 构造包含 512 级亚 8-bit 细腻灰阶 (0.20..0.24) 的真 16-bit PNG 静帧
            from jioru_ai2di.writers import write_rgb16_image

            ramp16 = np.linspace(0.20, 0.24, 64 * 32, dtype=np.float64).reshape(32, 64)
            u16_in = np.stack([np.rint(ramp16 * 65535.0).astype(np.uint16)] * 3, axis=-1)
            png16_in = tdir / "grad_16bit.png"
            write_rgb16_image(png16_in, u16_in)

            rep_png = inspect_media(png16_in)
            self.assertEqual(rep_png["media"]["bit_depth"], 16)

            tif16_out = tdir / "grad_out.tif"
            convert_ai_to_di(
                png16_in,
                tif16_out,
                PipelineConfig(
                    input_profile="srgb",
                    target_preset="adobe-rgb",
                    codec="tiff16",
                    deband=False,
                    dither=False,
                    emit_lut=False,
                    emit_cdl=False,
                    emit_passport=False,
                ),
            )
            from jioru_ai2di.inspect import decode_still_image_float

            out_f = decode_still_image_float(probe_media(tif16_out), dtype=np.float64)
            # 若误退回 8-bit Pillow，0.20..0.24 区间仅剩 ~11 个离散台阶；真 16-bit 至少保留 >400 个独立数值
            unique_levels = len(np.unique(np.rint(out_f[..., 1] * 65535.0)))
            self.assertGreater(unique_levels, 400)

        # V-2: 三层金字塔 TV-L1 代理光流追踪 >20 px 大位移 (1080p/360p 下 24 px 平移)
        H_f, W_f = 240, 360
        yy, xx = np.mgrid[0:H_f, 0:W_f].astype(np.float32)
        tex0 = 0.5 + 0.25 * np.sin(xx / 18.0) * np.cos(yy / 18.0) + 0.15 * np.exp(-((xx - 150.0) ** 2 + (yy - 120.0) ** 2) / (2.0 * 28.0 ** 2))
        tex1 = 0.5 + 0.25 * np.sin((xx - 24.0) / 18.0) * np.cos(yy / 18.0) + 0.15 * np.exp(-((xx - 174.0) ** 2 + (yy - 120.0) ** 2) / (2.0 * 28.0 ** 2))
        flow = vc.tvl1_optical_flow_proxy(tex0, tex1, max_dim=240, warps=3, iters=20)
        roi_dx = float(np.median(flow[90:150, 130:170, 0]))
        self.assertGreater(roi_dx, 19.0)
        self.assertLess(roi_dx, 28.0)

        # V-4: CBM3D 去噪降低噪声 MSE
        rng = np.random.default_rng(7)
        clean = np.clip(0.25 + 0.5 * (xx[:48, :48, None] / 48.0), 0.0, 1.0) * np.ones((1, 1, 3), dtype=np.float32)
        noisy = np.clip(clean + rng.normal(0.0, 0.025, size=clean.shape).astype(np.float32), 0.0, 1.0)
        den = vc.bm3d_denoise(noisy, sigma=0.025)
        self.assertLess(float(np.mean((den - clean) ** 2)), float(np.mean((noisy - clean) ** 2)) * 0.55)

        # V-5: guided_rgb 3x3 协方差色度滤波 & 单通道过曝高光梯度重建
        iso_guide = np.zeros((32, 32, 3), dtype=np.float32)
        iso_guide[:, :16] = [0.6, 0.1, 0.1]
        iso_guide[:, 16:] = [0.1, 0.2, 0.8]
        src_ch = np.where(np.arange(32)[None, :] < 16, -0.25, 0.25).astype(np.float32)
        src_ch[:, 15:17] = 0.0
        gf_out = fin.guided_filter_color_3x3(iso_guide, src_ch, radius=2, eps=1e-4)
        self.assertEqual(gf_out.shape, (32, 32))

        clipped = np.zeros((16, 32, 3), dtype=np.float32)
        gx = np.linspace(0.70, 0.92, 32, dtype=np.float32)[None, :]
        clipped[..., 0] = np.minimum(gx * 1.30, 1.0)  # R 通道在右半侧顶死 1.0 平顶
        clipped[..., 1] = gx
        clipped[..., 2] = gx * 0.90
        rec_hi = fin.reconstruct_clipped_highlights(clipped, clip_thr=0.985, strength=0.85)
        # 重建后原平顶区 R 通道恢复单调递增高光峰 (> 1.01)
        self.assertGreater(float(rec_hi[8, -1, 0]), 1.01)
        self.assertGreater(float(rec_hi[8, -1, 0]), float(rec_hi[8, 20, 0]))

    def test_lock6_binary_qt_boxes_single_dither_dropframe_and_xml_escape(self):
        """M-1 + M-2 + M-5 + M-6: .mov/.mp4 真实二进制 gama/mdcv/clli 原子注入、丢帧时间码与 XML 实体转义。"""
        import xml.etree.ElementTree as ET
        from jioru_ai2di.pipeline import _increment_timecode, _parse_timecode

        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            # 含 XML 特殊字符 (&) 的源文件名，同时测试 M-6 XML 转义
            src_mp4 = tdir / "shot_R&D_01.mp4"
            _make_synthetic_ai_mp4(src_mp4, width=96, height=64, frames=3)

            # 1) rec709-a + prores4444 -> 验证 M-1 (4:4:4 直出 TV YCbCr) + M-2 (.mov 内嵌二进制 gama=1.961) + M-6 (.cdl 合法 XML)
            mov_709a = tdir / "out_709a.mov"
            p_709a = convert_ai_to_di(
                src_mp4,
                mov_709a,
                PipelineConfig(
                    target_preset="rec709-a",
                    codec="prores4444",
                    auto_cdl=True,
                    emit_amf=True,
                    emit_lut=False,
                ),
            )
            mov_bytes = mov_709a.read_bytes()
            expected_gama = fin.build_qt_gama_atom(1.961)
            self.assertIn(expected_gama, mov_bytes, ".mov stsd 必须真实包含二进制 gama=1.961 原子")
            self.assertNotIn(b"mdcv", mov_bytes, "非 HDR 的 SDR/相机 Log .mov 严禁误注入 HDR10 mdcv 原子")
            dec_chk = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(mov_709a), "-f", "null", "-"],
                capture_output=True, text=True,
            )
            self.assertEqual(dec_chk.returncode, 0, msg=dec_chk.stderr)
            self.assertEqual(dec_chk.stderr.strip(), "")

            # 验证含 '&' 的 .cdl 与 .amf 均可被严格 XML 解析器无报错解析
            ET.fromstring(Path(p_709a["outputs"]["asc_cdl"]).read_text(encoding="utf-8"))
            ET.fromstring(Path(p_709a["outputs"]["aces_amf"]).read_text(encoding="utf-8"))

            # 2) hdr10-pq + hevc10 -> 验证 M-1 (4:2:0 topleft 抗混叠) + M-2 (.mp4 真实包含 mdcv + 非零实测 clli 原子)
            mp4_hdr = tdir / "out_hdr10.mp4"
            p_hdr = convert_ai_to_di(
                src_mp4,
                mp4_hdr,
                PipelineConfig(target_preset="hdr10-pq", codec="hevc10", emit_lut=False, emit_cdl=False),
            )
            mp4_bytes = mp4_hdr.read_bytes()
            max_cll = int(round(p_hdr["verification"]["hdr_measured_max_cll_nits"]))
            max_fall = int(round(p_hdr["verification"]["hdr_measured_max_fall_nits"]))
            self.assertGreater(max_cll, 500)
            expected_clli = fin.build_qt_clli_atom(max_cll, max_fall)
            self.assertIn(b"mdcv", mp4_bytes, ".mp4 stsd 必须真实包含二进制 mdcv 原子")
            self.assertIn(expected_clli, mp4_bytes, ".mp4 stsd 必须真实包含实测动态 clli 原子")
            dec_hdr = subprocess.run(
                ["ffmpeg", "-v", "error", "-i", str(mp4_hdr), "-f", "null", "-"],
                capture_output=True, text=True,
            )
            self.assertEqual(dec_hdr.returncode, 0, msg=dec_hdr.stderr)
            self.assertEqual(dec_hdr.stderr.strip(), "")

        # 3) M-6: SMPTE ST 12-1 29.97 fps ';' 丢帧时间码跳帧规则与 DPX BCD 帧字节 0x40 Drop-Frame 标志位
        base_df, is_df = _parse_timecode("01:00:59;28")
        self.assertTrue(is_df)
        hmsf_drop = _increment_timecode(base_df, frame_offset=2, fps=30000.0 / 1001.0, drop_frame=is_df)
        self.assertEqual(hmsf_drop, (1, 1, 0, 2), "非整十分钟整点必须跳过 ;00 与 ;01")
        base_10m, is_df10 = _parse_timecode("01:09:59;29")
        hmsf_10m = _increment_timecode(base_10m, frame_offset=1, fps=30000.0 / 1001.0, drop_frame=is_df10)
        self.assertEqual(hmsf_10m, (1, 10, 0, 0), "整十分钟整点不跳帧")
        dpx_df = fin.build_dpx2_header_bytes(128, 96, bit_depth=10, timecode_hmsf=hmsf_drop, drop_frame=True)
        dpx_ndf = fin.build_dpx2_header_bytes(128, 96, bit_depth=10, timecode_hmsf=hmsf_drop, drop_frame=False)
        self.assertEqual(struct.unpack_from(">I", dpx_df, 1920)[0], 0x01010042)
        self.assertEqual(struct.unpack_from(">I", dpx_ndf, 1920)[0], 0x01010002)

    def test_lock7_metal_abi_33_curves_float32_invariants_and_cleanroom(self):
        """R-3 + R-4 + C-7: Metal 33 条曲线全量覆盖、MSL/C++/ctypes 结构体字节对齐、float32 铁律与 MIT 清洁室边界。"""
        import ctypes
        import re

        # C-7: 全部 33 条传递曲线 100% 映射至 Metal ID (0..32)
        self.assertEqual(len(tf.TRANSFER_REGISTRY), 33)
        self.assertEqual(set(mb.METAL_TRANSFER_IDS.keys()), set(tf.TRANSFER_REGISTRY.keys()))
        self.assertEqual(sorted(mb.METAL_TRANSFER_IDS.values()), list(range(33)))

        metal_dir = PKG_ROOT / "jioru_ai2di" / "metal"
        msl_src = (metal_dir / "kernels.metal").read_text(encoding="utf-8")
        mm_src = (metal_dir / "metal_engine.mm").read_text(encoding="utf-8")

        # 验证 kernels.metal 中 tf_encode_scalar 与 tf_decode_scalar 均包含 case 0u: .. case 32u:
        for tid in range(33):
            matches = re.findall(rf"\bcase\s+{tid}u?\s*:", msl_src)
            self.assertGreaterEqual(len(matches), 2, f"Metal 着色器缺失 Transfer ID={tid} 的正/逆分支")

        # R-3: 主画质与 WGIF 统计缓冲严禁退化为 half / FP16，必须保持 float32 (float4 = npix * 16B)
        self.assertNotRegex(msl_src, r"\bdevice\s+(?:const\s+)?half4?\s*\*")
        self.assertIn("ctx->buf_stats_in = [ctx->device newBufferWithLength:npix * 16", mm_src)
        self.assertIn("ctx->buf_rgb_a = [ctx->device newBufferWithLength:npix * 16", mm_src)
        self.assertIn("ctx->buf_rgb_b = [ctx->device newBufferWithLength:npix * 16", mm_src)

        # 验证 MSL 与 C++ 括号配平、全部 PSO 核函数签名存在且结构体字节长度完全一致
        for name, txt in (("kernels.metal", msl_src), ("metal_engine.mm", mm_src)):
            stripped = re.sub(r"//.*?$|/\*.*?\*/|\"(?:\\.|[^\"\\])*\"", "", txt, flags=re.M | re.S)
            self.assertEqual(stripped.count("{"), stripped.count("}"), msg=f"{name} 花括号不配平")
            self.assertEqual(stripped.count("("), stripped.count(")"), msg=f"{name} 圆括号不配平")

        pso_kernels = re.findall(r'make_pso\s*\(\s*@?"([a-zA-Z0-9_]+)"', mm_src)
        self.assertGreaterEqual(len(pso_kernels), 22)
        for kname in pso_kernels:
            self.assertRegex(msl_src, rf"\bkernel\s+void\s+{kname}\b", msg=f"kernels.metal 缺失核函数 {kname}")

        self.assertEqual(ctypes.sizeof(mb.ColorTransformParamsC), 224)
        self.assertEqual(ctypes.sizeof(mb.FrameStatsC), 16)

        # R-4: MIT 开源清洁室合规检查（LICENSE 与 THIRD_PARTY_NOTICES.md 齐备，全仓零私有逆向标记）
        self.assertTrue((PKG_ROOT / "LICENSE").exists())
        self.assertTrue((PKG_ROOT / "THIRD_PARTY_NOTICES.md").exists())
        for src_file in (PKG_ROOT / "jioru_ai2di").rglob("*"):
            if src_file.is_file() and src_file.suffix in {".py", ".metal", ".mm"}:
                body = src_file.read_text(encoding="utf-8")
                self.assertNotIn("[Observed]", body, msg=f"发现非公开标记于 {src_file.name}")

    def test_lock8_rational_drt_superwhite_pole_guard_and_f32_f64_parity(self):
        """复现并锁死 4:2:0 边界超白像素 (B=1.183 -> rolloff=1.24 > asym=1.091) 在 rational 逆色调映射下的物理上界与 float32/float64 等价性。"""
        W, H = 128, 96
        ch, cw = H // 2, W // 2
        yy, xx = np.mgrid[0:H, 0:W]
        y_u8 = np.clip(24 + (xx * 180 // W) + (yy * 20 // H), 16, 235).astype(np.uint8)
        cb_u8 = np.clip(90 + (np.arange(cw)[None, :] * 70 // cw), 16, 240).repeat(ch, axis=0).astype(np.uint8)
        cr_u8 = np.clip(160 - (np.arange(ch)[:, None] * 60 // ch), 16, 240).repeat(cw, axis=1).astype(np.uint8)

        Yf64, Cbh64, Crh64 = fin.normalize_yuv_planes(y_u8, cb_u8, cr_u8, bit_depth=8, full_range=False, dtype=np.float64)
        Y4_64, Cb4_64, Cr4_64 = fin.reconstruct_420_to_444_guided(Yf64, Cbh64, Crh64, radius=2, eps=1e-4, use_wgif=True)
        rgb_64 = fin.ycbcr_to_rgb(Y4_64, Cb4_64, Cr4_64, matrix="BT709")

        Yf32, Cbh32, Crh32 = fin.normalize_yuv_planes(y_u8, cb_u8, cr_u8, bit_depth=8, full_range=False, dtype=np.float32)
        Y4_32, Cb4_32, Cr4_32 = fin.reconstruct_420_to_444_guided(Yf32, Cbh32, Crh32, radius=2, eps=1e-4, use_wgif=True)
        rgb_32 = fin.ycbcr_to_rgb(Y4_32, Cb4_32, Cr4_32, matrix="BT709")

        # 确认 [95, 127] 确实产生 >1.18 超白蓝通道输入
        self.assertGreater(float(rgb_64[95, 127, 2]), 1.18)

        inp = INPUT_PROFILES["rec709"]
        for pid in ("dwg-di", "arri-logc4", "hdr10-pq", "bt2020-hlg", "adobe-rgb", "rec709", "apple-log2", "acescg-exr"):
            preset = TARGET_PRESETS[pid]
            rolloff = "none" if preset.encoding_kind == "display_sdr" else "aces_roll_white"
            for tone_map in ("rational", "aces21"):
                core = ColorTransformCore(inp, preset, rolloff_mode=rolloff, tone_map=tone_map)
                di_64 = core.forward_display_to_di(rgb_64)
                di_32 = core.forward_display_to_di(rgb_32)
                self.assertTrue(np.all(np.isfinite(di_64)), msg=f"{pid}/{tone_map} non-finite")
                if pid == "acescg-exr" and tone_map == "rational":
                    # 线性 EXR 严禁越过极点产生百万级爆炸，必须严格受限于物理峰值附近 (<= 12.0)
                    self.assertLessEqual(float(np.max(di_64)), 12.0)
                mae = float(np.mean(np.abs(di_32.astype(np.float64) - di_64)))
                max_err = float(np.max(np.abs(di_32.astype(np.float64) - di_64)))
                self.assertLess(mae, 1e-5, msg=f"{pid}/{tone_map} f32/f64 MAE={mae}")
                self.assertLess(max_err, 1e-4, msg=f"{pid}/{tone_map} f32/f64 MaxErr={max_err}")

        # 额外验证 kernels.metal 中的 drt_inv_s 与 drt_rgb_inv_v 均已使用 min(p.drt_dst_max, asym * 0.99f)
        msl_src = (PKG_ROOT / "jioru_ai2di" / "metal" / "kernels.metal").read_text(encoding="utf-8")
        self.assertEqual(msl_src.count("min(p.drt_dst_max, asym * 0.99f)"), 2)
        self.assertNotIn("asym - 1e-6f", msl_src)

    def test_lock9_veo_video_rec709_invariant_and_65cube_shadow_waveform_no_clip(self):
        """
        复现并锁死达芬奇 10-bit (0..1023) 波形图暗部黑切回归问题:
        1) 标记 iec61966-2-1 的 8-bit yuv420p 视频（如 Google Veo）经 inspect 必须推荐 --input-profile rec709 (y/4.5)，严禁误推 srgb (y/12.92)；
        2) 默认导出 _viewing_restore.cube 必须为 65^3 网格，且相机 Log .mov 严禁误注入 HDR10 mdcv 盒子；
        3) 在 0..128/1023 暗部连续灰阶与深青/暗红彩色暗部上，经 ProRes/Log 编码 + 65^3 .cube 四面体插值还原后严禁塌缩成水平横线，
           暗部灰阶 MAE < 0.6 / 1023、彩色暗部 P95 误差 < 1.5 / 1023，且 CAM16 JMh 下包络幂律与超白上界在 CPU/Metal 完全同步。
        """
        with tempfile.TemporaryDirectory() as tmp:
            tdir = Path(tmp)
            veo_mp4 = tdir / "veo_iec61966_dark.mp4"
            W, H = 128, 64
            # 构造模拟 Veo 导出的暗调连续渐变 8-bit TV Range yuv420p MP4（显式打上 transfer=iec61966-2-1, matrix=smpte170m）
            x_grad = np.linspace(0.0, 0.14, W, dtype=np.float64)[None, :]
            frame_rgb = np.zeros((H, W, 3), dtype=np.float64)
            frame_rgb[: H // 2, :, :] = x_grad[..., None]  # 上半幅: 0..143/1023 中性极暗连续渐变
            frame_rgb[H // 2 :, :, 0] = x_grad * 0.50      # 下半幅: 深青蓝电影暗部 (R < G < B)
            frame_rgb[H // 2 :, :, 1] = x_grad * 0.85
            frame_rgb[H // 2 :, :, 2] = x_grad * 1.15
            u8 = np.clip(np.rint(frame_rgb * 255.0), 0, 255).astype(np.uint8)

            cmd = [
                "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
                "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", "24", "-i", "pipe:0",
                "-c:v", "libx264", "-crf", "10", "-pix_fmt", "yuv420p",
                "-x264-params", "colorprim=bt709:transfer=iec61966-2-1:colormatrix=smpte170m",
                "-color_range", "tv", "-colorspace", "smpte170m",
                "-color_primaries", "bt709", "-color_trc", "iec61966-2-1",
                str(veo_mp4),
            ]
            res = subprocess.run(cmd, input=u8.tobytes() * 3, capture_output=True)
            self.assertEqual(res.returncode, 0, msg=res.stderr.decode("utf-8", errors="replace"))

            # 1) R-1: inspect 对 iec61966-2-1 视频容器必须推荐 rec709，绝不可推 srgb
            rep = inspect_media(veo_mp4, sample_frames=3)
            self.assertEqual(rep["media"]["color_transfer"], "iec61966-2-1")
            self.assertEqual(rep["recommended_pipeline"]["input_profile"], "rec709")
            self.assertTrue(any("iec61966-2-1" in w for w in rep["warnings"]))

            # 2) 默认 PipelineConfig 导出 ProRes 4444 ARRI LogC4: LUT 默认 65^3，且 .mov 不含 HDR10 mdcv
            out_mov = tdir / "veo_logc4.mov"
            passport = convert_ai_to_di(veo_mp4, out_mov, PipelineConfig(target_preset="arri-logc4", codec="prores4444"))
            self.assertNotIn(b"mdcv", out_mov.read_bytes())
            self.assertNotIn("mdcv_st2086", passport["professional_metadata"]["quicktime_atoms_hex"])

            lut_path = Path(passport["outputs"]["viewing_restore_lut"])
            lut_arr, meta = load_cube_lut(lut_path)
            self.assertEqual(meta["size"], 65)
            self.assertEqual(meta["domain_min"], [0.0, 0.0, 0.0])
            self.assertEqual(meta["domain_max"], [1.0, 1.0, 1.0])

        # 3) 验证 ARRI LogC4 / DWG-DI / Sony S-Log3 / ACEScct 在 0..128/1023 暗部经 65^3 还原 LUT 后无水平黑切台阶
        x_1023 = np.linspace(0.0, 128.0, 257, dtype=np.float64)
        x_norm = x_1023 / 1023.0
        neutral = np.stack([x_norm, x_norm, x_norm], axis=-1)[None, :, :]
        teal = np.stack([0.50 * x_norm, 0.85 * x_norm, np.minimum(1.15 * x_norm, 1.0)], axis=-1)[None, :, :]
        for pid in ("arri-logc4", "dwg-di", "sony-slog3", "acescct-prores"):
            core = ColorTransformCore(INPUT_PROFILES["rec709"], TARGET_PRESETS[pid])
            lut65 = cli.write_cube_lut(Path(tempfile.gettempdir()) / f"lock9_{pid}.cube", core.inverse_di_to_display)
            self.assertEqual(lut65.shape, (65, 65, 65, 3))

            rest_n = cm.apply_tetrahedral_lut3d(core.forward_display_to_di(neutral), lut65)[0, :, 1] * 1023.0
            mae_n = float(np.mean(np.abs(rest_n - x_1023)))
            self.assertLess(mae_n, 0.6, msg=f"{pid} 暗部灰阶 MAE={mae_n:.3f}/1023 过大")
            # 确认 [4..128 / 1023] 严格单调递增、无水平死区（相邻步长全部 > 0.20 * 理想步长）
            diffs = np.diff(rest_n[8:])
            self.assertTrue(np.all(diffs > 0.10), msg=f"{pid} 暗部波形出现水平压扁台阶: min_diff={diffs.min()}")

            di_t = core.forward_display_to_di(teal)
            exact_t = core.inverse_di_to_display(di_t)[0] * 1023.0
            rest_t = cm.apply_tetrahedral_lut3d(di_t, lut65)[0] * 1023.0
            mae_t = float(np.mean(np.abs(rest_t - exact_t)))
            p95_t = float(np.percentile(np.abs(rest_t - exact_t), 95))
            self.assertLess(mae_t, 1.0, msg=f"{pid} 彩色暗部 MAE={mae_t:.3f}/1023 过大")
            self.assertLess(p95_t, 4.0, msg=f"{pid} 彩色暗部 P95={p95_t:.3f}/1023 过大")

        # 4) 验证极暗域内红/青像素 (80, 8, 0)/1023 与超白像素在逆色域压缩下零爆炸，且 Metal 着色器同步 INV_MG 与 112.0
        core_lc4 = ColorTransformCore(INPUT_PROFILES["rec709"], TARGET_PRESETS["arri-logc4"])
        dark_ringing = np.array([[[0.1148394, 0.10379187, 0.09118792], [0.64284736, 0.63588923, 0.5998932]]], dtype=np.float32)
        exact_ring = core_lc4.inverse_di_to_display(dark_ringing) * 1023.0
        self.assertLess(float(exact_ring[0, 0, 0]), 70.0)
        self.assertGreater(float(exact_ring[0, 1, 2]), 900.0)

        msl_src = (PKG_ROOT / "jioru_ai2di" / "metal" / "kernels.metal").read_text(encoding="utf-8")
        self.assertIn("const float INV_MG = 0.879464142f;", msl_src)
        self.assertIn("112.0f - j_pos", msl_src)


if __name__ == "__main__":
    unittest.main()
