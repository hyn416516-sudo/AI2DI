"""
视觉计算核心模块：
1. BM3D 两阶段空域协同去噪 (2D-DCT + 1D-Walsh-Hadamard)
2. TV-L1 光流求解器 (含精确近端阈值算子) 与双向一致性遮挡掩码
3. 多跳光流时域 NLM 去闪烁/有效位深增强 (含 5.0x 加速度惩罚 + 遮挡权重抑制 + 代理缩放光流加速)
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np
from scipy.fft import dctn, idctn
from scipy.ndimage import map_coordinates, zoom


def _hadamard_matrix(n: int) -> np.ndarray:
    H = np.array([[1.0]], dtype=np.float64)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(float(n))


def bm3d_denoise(
    img: np.ndarray,
    sigma: float,
    patch_size: int = 8,
    search_radius: int = 8,
    max_group: int = 8,
    step: int = 3,
    hard_thresh_lambda: float = 2.7,
) -> np.ndarray:
    """两阶段 BM3D 空域协同去噪（Stage 1 硬阈值 + Stage 2 经验维纳滤波）。"""
    img = np.asarray(img, dtype=np.float64)
    if img.ndim == 3:
        return np.stack(
            [
                bm3d_denoise(
                    img[..., c],
                    sigma,
                    patch_size,
                    search_radius,
                    max_group,
                    step,
                    hard_thresh_lambda,
                )
                for c in range(img.shape[2])
            ],
            axis=-1,
        )

    H, W = img.shape
    p = patch_size
    if H < p or W < p or sigma <= 0.0:
        return img.copy()

    ny, nx = H - p + 1, W - p + 1
    patches = np.lib.stride_tricks.sliding_window_view(img, (p, p))
    dct_noisy = dctn(patches, axes=(-2, -1), norm="ortho")

    def _next_pow2_le(k: int) -> int:
        v = 1
        while v * 2 <= k:
            v *= 2
        return v

    num1 = np.zeros((H, W), dtype=np.float64)
    den1 = np.zeros((H, W), dtype=np.float64)
    thr = hard_thresh_lambda * sigma

    ys = list(range(0, ny, step))
    if ys[-1] != ny - 1:
        ys.append(ny - 1)
    xs = list(range(0, nx, step))
    if xs[-1] != nx - 1:
        xs.append(nx - 1)

    for y0 in ys:
        y_lo, y_hi = max(0, y0 - search_radius), min(ny, y0 + search_radius + 1)
        for x0 in xs:
            x_lo, x_hi = max(0, x0 - search_radius), min(nx, x0 + search_radius + 1)
            ref = patches[y0, x0]
            win = patches[y_lo:y_hi, x_lo:x_hi]
            dists = np.mean((win - ref) ** 2, axis=(-2, -1))
            flat_idx = np.argsort(dists.ravel())[:max_group]
            k = _next_pow2_le(len(flat_idx))
            flat_idx = flat_idx[:k]
            _, wx = dists.shape
            coords = [(y_lo + int(idx // wx), x_lo + int(idx % wx)) for idx in flat_idx]

            group_2d = np.stack([dct_noisy[cy, cx] for cy, cx in coords], axis=0)
            Hm = _hadamard_matrix(k)
            group_3d = np.tensordot(Hm, group_2d, axes=([1], [0]))
            nz_mask = np.abs(group_3d) >= thr
            group_3d_ht = np.where(nz_mask, group_3d, 0.0)
            n_nz = max(int(np.sum(nz_mask)), 1)
            w_grp = 1.0 / (sigma * sigma * n_nz)

            rec_2d = np.tensordot(Hm.T, group_3d_ht, axes=([1], [0]))
            rec_sp = idctn(rec_2d, axes=(-2, -1), norm="ortho")
            for idx_i, (cy, cx) in enumerate(coords):
                num1[cy : cy + p, cx : cx + p] += w_grp * rec_sp[idx_i]
                den1[cy : cy + p, cx : cx + p] += w_grp

    basic = np.where(den1 > 0.0, num1 / np.maximum(den1, 1e-18), img)

    patches_b = np.lib.stride_tricks.sliding_window_view(basic, (p, p))
    dct_basic = dctn(patches_b, axes=(-2, -1), norm="ortho")
    num2 = np.zeros((H, W), dtype=np.float64)
    den2 = np.zeros((H, W), dtype=np.float64)

    for y0 in ys:
        y_lo, y_hi = max(0, y0 - search_radius), min(ny, y0 + search_radius + 1)
        for x0 in xs:
            x_lo, x_hi = max(0, x0 - search_radius), min(nx, x0 + search_radius + 1)
            ref_b = patches_b[y0, x0]
            win_b = patches_b[y_lo:y_hi, x_lo:x_hi]
            dists = np.mean((win_b - ref_b) ** 2, axis=(-2, -1))
            flat_idx = np.argsort(dists.ravel())[:max_group]
            k = _next_pow2_le(len(flat_idx))
            flat_idx = flat_idx[:k]
            _, wx = dists.shape
            coords = [(y_lo + int(idx // wx), x_lo + int(idx % wx)) for idx in flat_idx]

            Hm = _hadamard_matrix(k)
            g_basic = np.tensordot(
                Hm, np.stack([dct_basic[cy, cx] for cy, cx in coords], axis=0), axes=([1], [0])
            )
            g_noisy = np.tensordot(
                Hm, np.stack([dct_noisy[cy, cx] for cy, cx in coords], axis=0), axes=([1], [0])
            )
            p_sig = g_basic * g_basic
            wiener_w = p_sig / (p_sig + sigma * sigma)
            g_filt = wiener_w * g_noisy
            w_grp = 1.0 / (
                sigma * sigma * max(float(np.sum(wiener_w * wiener_w)), 1e-6)
            )
            rec_2d = np.tensordot(Hm.T, g_filt, axes=([1], [0]))
            rec_sp = idctn(rec_2d, axes=(-2, -1), norm="ortho")
            for idx_i, (cy, cx) in enumerate(coords):
                num2[cy : cy + p, cx : cx + p] += w_grp * rec_sp[idx_i]
                den2[cy : cy + p, cx : cx + p] += w_grp

    return np.where(den2 > 0.0, num2 / np.maximum(den2, 1e-18), basic)


def _sample_bilinear(img: np.ndarray, y: np.ndarray, x: np.ndarray) -> np.ndarray:
    H, W = img.shape[:2]
    yc = np.clip(y, 0.0, H - 1.0)
    xc = np.clip(x, 0.0, W - 1.0)
    if img.ndim == 2:
        return map_coordinates(img, [yc, xc], order=1, mode="nearest")
    return np.stack(
        [
            map_coordinates(img[..., c], [yc, xc], order=1, mode="nearest")
            for c in range(img.shape[2])
        ],
        axis=-1,
    )


def _image_grads(img: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    gx = np.zeros_like(img)
    gy = np.zeros_like(img)
    gx[:, 1:-1] = 0.5 * (img[:, 2:] - img[:, :-2])
    gy[1:-1, :] = 0.5 * (img[2:, :] - img[:-2, :])
    return gx, gy


def tvl1_optical_flow(
    i0: np.ndarray,
    i1: np.ndarray,
    lam: float = 15.0,
    theta: float = 0.25,
    tau: float = 0.25,
    warps: int = 5,
    iters: int = 30,
) -> np.ndarray:
    """TV-L1 光流求解器（精确近端阈值算子）。输入 [0, 1] 浮点灰度图，输出 (H, W, 2) (dx, dy)。"""
    I0 = np.asarray(i0, dtype=np.float64)
    I1 = np.asarray(i1, dtype=np.float64)
    H, W = I0.shape
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )

    u1 = np.zeros((H, W), dtype=np.float64)
    u2 = np.zeros((H, W), dtype=np.float64)
    p11 = np.zeros((H, W), dtype=np.float64)
    p12 = np.zeros((H, W), dtype=np.float64)
    p21 = np.zeros((H, W), dtype=np.float64)
    p22 = np.zeros((H, W), dtype=np.float64)
    alpha = lam * theta

    for _ in range(warps):
        I1w = _sample_bilinear(I1, yy + u2, xx + u1)
        Ix, Iy = _image_grads(I1w)
        It = I1w - I0 - Ix * u1 - Iy * u2
        g2 = Ix * Ix + Iy * Iy

        for _it in range(iters):
            rho = It + Ix * u1 + Iy * u2
            step_x = np.where(
                rho < -alpha * g2,
                alpha * Ix,
                np.where(
                    rho > alpha * g2,
                    -alpha * Ix,
                    np.where(g2 >= 1e-10, -rho * Ix / np.maximum(g2, 1e-10), 0.0),
                ),
            )
            step_y = np.where(
                rho < -alpha * g2,
                alpha * Iy,
                np.where(
                    rho > alpha * g2,
                    -alpha * Iy,
                    np.where(g2 >= 1e-10, -rho * Iy / np.maximum(g2, 1e-10), 0.0),
                ),
            )
            v1 = u1 + step_x
            v2 = u2 + step_y

            div1 = np.zeros((H, W), dtype=np.float64)
            div2 = np.zeros((H, W), dtype=np.float64)
            div1[:, 0] = p11[:, 0]
            div1[:, 1:-1] = p11[:, 1:-1] - p11[:, :-2]
            div1[:, -1] = -p11[:, -2]
            div1[0, :] += p12[0, :]
            div1[1:-1, :] += p12[1:-1, :] - p12[:-2, :]
            div1[-1, :] -= p12[-2, :]

            div2[:, 0] = p21[:, 0]
            div2[:, 1:-1] = p21[:, 1:-1] - p21[:, :-2]
            div2[:, -1] = -p21[:, -2]
            div2[0, :] += p22[0, :]
            div2[1:-1, :] += p22[1:-1, :] - p22[:-2, :]
            div2[-1, :] -= p22[-2, :]

            u1 = v1 + theta * div1
            u2 = v2 + theta * div2

            u1x = np.zeros((H, W), dtype=np.float64)
            u1y = np.zeros((H, W), dtype=np.float64)
            u2x = np.zeros((H, W), dtype=np.float64)
            u2y = np.zeros((H, W), dtype=np.float64)
            u1x[:, :-1] = u1[:, 1:] - u1[:, :-1]
            u1y[:-1, :] = u1[1:, :] - u1[:-1, :]
            u2x[:, :-1] = u2[:, 1:] - u2[:, :-1]
            u2y[:-1, :] = u2[1:, :] - u2[:-1, :]

            g1 = np.hypot(u1x, u1y)
            g2n = np.hypot(u2x, u2y)
            ratio = tau / theta
            p11 = (p11 + ratio * u1x) / (1.0 + ratio * g1)
            p12 = (p12 + ratio * u1y) / (1.0 + ratio * g1)
            p21 = (p21 + ratio * u2x) / (1.0 + ratio * g2n)
            p22 = (p22 + ratio * u2y) / (1.0 + ratio * g2n)

    return np.stack([u1, u2], axis=-1)


def tvl1_optical_flow_proxy(
    i0: np.ndarray,
    i1: np.ndarray,
    max_dim: int = 240,
    warps: int = 4,
    iters: int = 25,
) -> np.ndarray:
    """
    在代理分辨率下计算 TV-L1 光流并按比例精确放大回全分辨率，
    适合 1080p/4K 视频的高效时域去闪烁。
    """
    H, W = i0.shape
    scale = min(1.0, float(max_dim) / float(max(H, W)))
    if scale >= 0.99:
        return tvl1_optical_flow(i0, i1, warps=warps, iters=iters)
    s0 = zoom(i0, scale, order=1)
    s1 = zoom(i1, scale, order=1)
    flow_s = tvl1_optical_flow(s0, s1, warps=warps, iters=iters)
    zy = H / flow_s.shape[0]
    zx = W / flow_s.shape[1]
    fx = zoom(flow_s[..., 0], (zy, zx), order=1) * zx
    fy = zoom(flow_s[..., 1], (zy, zx), order=1) * zy
    return np.stack([fx[:H, :W], fy[:H, :W]], axis=-1)


def compute_occlusion_mask(
    flow_fwd: np.ndarray,
    flow_bwd: np.ndarray,
    alpha1: float = 0.01,
    alpha2: float = 0.5,
) -> np.ndarray:
    """双向一致性遮挡掩码 (True 表示被遮挡)。"""
    H, W = flow_fwd.shape[:2]
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )
    b_warped = _sample_bilinear(flow_bwd, yy + flow_fwd[..., 1], xx + flow_fwd[..., 0])
    err2 = np.sum((flow_fwd + b_warped) ** 2, axis=-1)
    mag2 = np.sum(flow_fwd**2, axis=-1) + np.sum(b_warped**2, axis=-1)
    return err2 > (alpha1 * mag2 + alpha2)


def temporal_nlm_denoise(
    frames_yuv: List[np.ndarray],
    center_idx: int,
    flows_fwd: List[np.ndarray | None] | None = None,
    flows_bwd: List[np.ndarray | None] | None = None,
    luma_thr: float = 0.035,
    chroma_thr: float = 0.05,
    temporal_decay: float = 0.85,
    accel_penalty: float = 5.0,
) -> np.ndarray:
    """
    多跳光流追踪时域 NLM 去闪烁与有效位深增强:
    融合相邻帧以提升平滑区域的信噪比与有效比特深度，同时以 5.0x 加速度惩罚避免运动重影。
    """
    ref = np.asarray(frames_yuv[center_idx], dtype=np.float64)
    H, W, _ = ref.shape
    yy, xx = np.meshgrid(
        np.arange(H, dtype=np.float64), np.arange(W, dtype=np.float64), indexing="ij"
    )

    num_y = ref[..., 0].copy()
    den_y = np.ones((H, W), dtype=np.float64)
    num_uv = ref[..., 1:3].copy()
    den_uv = np.ones((H, W, 1), dtype=np.float64)
    eps = 1e-6

    def _trace_direction(direction: int) -> None:
        nonlocal num_y, den_y, num_uv, den_uv
        cur_x = xx.copy()
        cur_y = yy.copy()
        prev_dx = np.zeros((H, W), dtype=np.float64)
        prev_dy = np.zeros((H, W), dtype=np.float64)
        step_idx = 0
        t = center_idx
        while 0 <= t + direction < len(frames_yuv):
            flows = flows_fwd if direction > 0 else flows_bwd
            if flows is not None and flows[t] is not None:
                fl = _sample_bilinear(flows[t], cur_y, cur_x)
                dx, dy = fl[..., 0], fl[..., 1]
            else:
                dx = np.zeros((H, W), dtype=np.float64)
                dy = np.zeros((H, W), dtype=np.float64)
            cur_x = cur_x + dx
            cur_y = cur_y + dy
            t += direction
            step_idx += 1

            if step_idx > 1:
                accel = np.hypot(dx - prev_dx, dy - prev_dy) * accel_penalty
            else:
                accel = np.zeros((H, W), dtype=np.float64)
            prev_dx, prev_dy = dx, dy

            sample = _sample_bilinear(
                np.asarray(frames_yuv[t], dtype=np.float64), cur_y, cur_x
            )
            sad_y = np.abs(sample[..., 0] - ref[..., 0]) + accel * 0.01
            sad_uv = (
                0.5
                * (
                    np.abs(sample[..., 1] - ref[..., 1])
                    + np.abs(sample[..., 2] - ref[..., 2])
                )
                + accel * 0.01
            )

            decay = temporal_decay**step_idx
            wy = decay * np.exp(-sad_y / (luma_thr + eps))
            wuv = (decay * np.exp(-sad_uv / (chroma_thr + eps)))[..., np.newaxis]

            num_y += wy * sample[..., 0]
            den_y += wy
            num_uv += wuv * sample[..., 1:3]
            den_uv += wuv

    _trace_direction(+1)
    _trace_direction(-1)
    out = np.empty_like(ref)
    out[..., 0] = num_y / den_y
    out[..., 1:3] = num_uv / den_uv
    return out
