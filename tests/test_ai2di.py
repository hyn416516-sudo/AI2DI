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
from jioru_ai2di.writers import load_cube_lut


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
                        hdr_diffuse_nits=core.hdr_diffuse_nits,
                        hlg_peak_scale=core.hlg_peak_scale,
                        inp_peak_scale=max(inp.peak_nits / 100.0, 1.0),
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
            self.assertEqual(p_m["pipeline"]["video_encoder"], "prores_videotoolbox")
            pr = probe_media(out_mov)
            self.assertEqual(pr.codec_name, "prores")
            self.assertEqual(pr.bit_depth, 12)
            self.assertEqual(pr.subsampling, "444")
            self.assertEqual(pr.nb_frames, 5)


if __name__ == "__main__":
    unittest.main()
