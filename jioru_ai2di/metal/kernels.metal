#include <metal_stdlib>
using namespace metal;

// =============================================================================
// 通用参数结构 (与 Objective-C++ / Python ctypes 严格字节对齐)
// =============================================================================
struct UnpackParams {
    uint width;
    uint height;
    uint cw;
    uint ch;
    uint bit_depth;
    uint full_range;
};

struct BoxParams {
    uint width;
    uint height;
    int radius;
    float eps;
    float delta;
    float norm_factor;
    uint use_wgif;
    uint ycbcr_matrix; // 0=BT709, 1=BT601, 2=BT2020
};

struct DebandParams {
    uint width;
    uint height;
    int radius;
    float threshold;
    uint seed;
    uint shadow_protect;
};

struct FlowParams {
    uint width;
    uint height;
    float lam;
    float theta;
    float tau;
    float scale_x;
    float scale_y;
    uint dst_width;
    uint dst_height;
};

struct TemporalParams {
    uint width;
    uint height;
    uint num_frames;
    uint center_idx;
    float luma_thr;
    float chroma_thr;
    float temporal_decay;
    float accel_penalty;
    uint ycbcr_matrix;
    uint shadow_protect;
    uint slot_map[8];
};

struct Bm3dParams {
    uint width;
    uint height;
    float sigma;
    uint ycbcr_matrix;
    uint highlight_protect;
};

struct HighlightRecParams {
    uint width;
    uint height;
    float clip_thr;
    float strength;
};

struct ColorTransformParams {
    uint width;
    uint height;
    uint direction_mode;    // 0=sdr_to_scene, 1=sdr_to_sdr, 2=scene_to_sdr, 3=scene_to_scene
    uint input_tf;          // Transfer ID (0..32, 全部 33 条曲线)
    uint target_tf;         // Transfer ID (0..32, 全部 33 条曲线)
    uint rolloff_mode;      // 0=none, 1=aces_roll_white, 2=soft_knee
    uint gamut_compress;    // 0=none, 1=aces13, 2=rational, 3=aces21
    uint apply_dither;      // 0/1
    uint dither_bits;       // 10, 12, 16
    uint tile_size;         // 128
    uint frame_idx;
    uint output_mode;       // 0=uint16_rgb48, 1=float32_rgb, 2=uint16_yuv444_planar_tv
    uint tone_map_mode;     // 0=rational, 1=aces21
    uint out_ycbcr_matrix;  // 0=BT709, 1=BT601, 2=BT2020 (用于 output_mode==2)
    float drt_c1;
    float drt_c2;
    float drt_c3;
    float drt_contrast;
    float drt_sat_preserve; // C-3: 可逆保色相高光去饱和 [0, 1]
    float drt_dst_max;      // C-3: 显示归一化上限 (1.0)
    float hdr_diffuse_nits;
    float hlg_peak_nits;    // C-5: 目标 HLG 峰值亮度 L_W
    float inp_peak_nits;    // C-5: 输入 HLG 峰值亮度 L_W
    float m00, m01, m02;
    float m10, m11, m12;
    float m20, m21, m22;
    float aces2_g;
    float aces2_t1;
    float aces2_m2;
    float aces2_s2;
    float aces2_peak_nits;
    float aces2_gc_scale;
    float cam_f00, cam_f01, cam_f02;
    float cam_f10, cam_f11, cam_f12;
    float cam_f20, cam_f21, cam_f22;
    float cam_i00, cam_i01, cam_i02;
    float cam_i10, cam_i11, cam_i12;
    float cam_i20, cam_i21, cam_i22;
};

struct FrameStats {
    float min_val;
    float max_val;
    float max_cll_nits;
    float max_fall_nits;
};

// =============================================================================
// 1. 4:2:0 -> 4:4:4 MPEG-2 色度定位上采样 + 电平归一化
// =============================================================================
inline float norm_y(float raw, uint bits, uint full_range) {
    if (full_range != 0u) {
        return raw / float((1u << bits) - 1u);
    }
    float shift = float(1u << (bits - 8u));
    return (raw - 16.0f * shift) / (219.0f * shift);
}

inline float norm_c(float raw, uint bits, uint full_range) {
    if (full_range != 0u) {
        float scale = float((1u << bits) - 1u);
        float mid = float(1u << (bits - 1u));
        return (raw - mid) / scale;
    }
    float shift = float(1u << (bits - 8u));
    return (raw - 128.0f * shift) / (224.0f * shift);
}

kernel void unpack_420_cosited_u8(
    device const uchar* y_in  [[buffer(0)]],
    device const uchar* cb_in [[buffer(1)]],
    device const uchar* cr_in [[buffer(2)]],
    device float4* stats_out  [[buffer(3)]], // (Y, Y*Y, Cb, Cr)
    device float2* ip_out     [[buffer(4)]], // (Y*Cb, Y*Cr)
    constant UnpackParams& p  [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float yv = norm_y(float(y_in[idx]), p.bit_depth, p.full_range);

    uint r = min(gid.y >> 1, p.ch - 1u);
    uint c = min(gid.x >> 1, p.cw - 1u);
    uint r_adj = ((gid.y & 1u) == 0u) ? (r > 0u ? r - 1u : 0u) : min(r + 1u, p.ch - 1u);
    uint c_next = min(c + 1u, p.cw - 1u);

    float cb_v0 = 0.75f * float(cb_in[r * p.cw + c]) + 0.25f * float(cb_in[r_adj * p.cw + c]);
    float cr_v0 = 0.75f * float(cr_in[r * p.cw + c]) + 0.25f * float(cr_in[r_adj * p.cw + c]);

    float cb_val = cb_v0;
    float cr_val = cr_v0;
    if ((gid.x & 1u) != 0u) {
        float cb_v1 = 0.75f * float(cb_in[r * p.cw + c_next]) + 0.25f * float(cb_in[r_adj * p.cw + c_next]);
        float cr_v1 = 0.75f * float(cr_in[r * p.cw + c_next]) + 0.25f * float(cr_in[r_adj * p.cw + c_next]);
        cb_val = 0.5f * (cb_v0 + cb_v1);
        cr_val = 0.5f * (cr_v0 + cr_v1);
    }
    float cb = norm_c(cb_val, p.bit_depth, p.full_range);
    float cr = norm_c(cr_val, p.bit_depth, p.full_range);
    stats_out[idx] = float4(yv, yv * yv, cb, cr);
    ip_out[idx] = float2(yv * cb, yv * cr);
}

kernel void unpack_420_cosited_u16(
    device const ushort* y_in  [[buffer(0)]],
    device const ushort* cb_in [[buffer(1)]],
    device const ushort* cr_in [[buffer(2)]],
    device float4* stats_out   [[buffer(3)]], // (Y, Y*Y, Cb, Cr)
    device float2* ip_out      [[buffer(4)]], // (Y*Cb, Y*Cr)
    constant UnpackParams& p   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float yv = norm_y(float(y_in[idx]), p.bit_depth, p.full_range);

    uint r = min(gid.y >> 1, p.ch - 1u);
    uint c = min(gid.x >> 1, p.cw - 1u);
    uint r_adj = ((gid.y & 1u) == 0u) ? (r > 0u ? r - 1u : 0u) : min(r + 1u, p.ch - 1u);
    uint c_next = min(c + 1u, p.cw - 1u);

    float cb_v0 = 0.75f * float(cb_in[r * p.cw + c]) + 0.25f * float(cb_in[r_adj * p.cw + c]);
    float cr_v0 = 0.75f * float(cr_in[r * p.cw + c]) + 0.25f * float(cr_in[r_adj * p.cw + c]);

    float cb_val = cb_v0;
    float cr_val = cr_v0;
    if ((gid.x & 1u) != 0u) {
        float cb_v1 = 0.75f * float(cb_in[r * p.cw + c_next]) + 0.25f * float(cb_in[r_adj * p.cw + c_next]);
        float cr_v1 = 0.75f * float(cr_in[r * p.cw + c_next]) + 0.25f * float(cr_in[r_adj * p.cw + c_next]);
        cb_val = 0.5f * (cb_v0 + cb_v1);
        cr_val = 0.5f * (cr_v0 + cr_v1);
    }
    float cb = norm_c(cb_val, p.bit_depth, p.full_range);
    float cr = norm_c(cr_val, p.bit_depth, p.full_range);
    stats_out[idx] = float4(yv, yv * yv, cb, cr);
    ip_out[idx] = float2(yv * cb, yv * cr);
}

// =============================================================================
// 2. WGIF 向量化亮度引导滤波色度重建 (float4 + float2 融合，显存流量降低 65%)
// =============================================================================
inline float3 ycbcr_to_rgb_vec(float Y, float Cb, float Cr, uint matrix_id);
inline float3 rgb_to_ycbcr_vec(float3 rgb, uint matrix_id);

inline int reflect_idx(int i, int n) {
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i - 1;
        if (i >= n) i = 2 * n - i - 1;
    }
    return i;
}

kernel void box_filter_h_f4(
    device const float4* src [[buffer(0)]],
    device float4* dst       [[buffer(1)]],
    constant BoxParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    int W = int(p.width);
    int r = p.radius;
    float inv = 1.0f / float(2 * r + 1);
    uint row = gid.y * p.width;
    float4 acc = float4(0.0f);
    for (int dx = -r; dx <= r; ++dx) {
        acc += src[row + uint(reflect_idx(int(gid.x) + dx, W))];
    }
    dst[row + gid.x] = acc * inv;
}

kernel void box_filter_v_f4(
    device const float4* src [[buffer(0)]],
    device float4* dst       [[buffer(1)]],
    constant BoxParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    int H = int(p.height);
    int r = p.radius;
    float inv = 1.0f / float(2 * r + 1);
    float4 acc = float4(0.0f);
    for (int dy = -r; dy <= r; ++dy) {
        acc += src[uint(reflect_idx(int(gid.y) + dy, H)) * p.width + gid.x];
    }
    dst[gid.y * p.width + gid.x] = acc * inv;
}

kernel void box_filter_h_f2(
    device const float2* src [[buffer(0)]],
    device float2* dst       [[buffer(1)]],
    constant BoxParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    int W = int(p.width);
    int r = p.radius;
    float inv = 1.0f / float(2 * r + 1);
    uint row = gid.y * p.width;
    float2 acc = float2(0.0f);
    for (int dx = -r; dx <= r; ++dx) {
        acc += src[row + uint(reflect_idx(int(gid.x) + dx, W))];
    }
    dst[row + gid.x] = acc * inv;
}

kernel void box_filter_v_f2(
    device const float2* src [[buffer(0)]],
    device float2* dst       [[buffer(1)]],
    constant BoxParams& p    [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    int H = int(p.height);
    int r = p.radius;
    float inv = 1.0f / float(2 * r + 1);
    float2 acc = float2(0.0f);
    for (int dy = -r; dy <= r; ++dy) {
        acc += src[uint(reflect_idx(int(gid.y) + dy, H)) * p.width + gid.x];
    }
    dst[gid.y * p.width + gid.x] = acc * inv;
}

// 2D 片上共享内存融合盒滤波 (radius <= 4, 16x16 线程组, 零纵列 cache miss, 显存带宽减半)
kernel void box_filter_2d_f4_tg(
    device const float4* src [[buffer(0)]],
    device float4* dst       [[buffer(1)]],
    constant BoxParams& p    [[buffer(2)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float4 tile[24][24];
    threadgroup float4 htmp[24][16];
    const int r = p.radius;
    const int tw = 16 + 2 * r;
    const int bx = int(tgid.x) * 16 - r;
    const int by = int(tgid.y) * 16 - r;
    const int W = int(p.width);
    const int H = int(p.height);

    // 协作加载 (16+2r) x (16+2r) 到片上 SRAM
    for (int ly = int(tid.y); ly < tw; ly += 16) {
        int sy = reflect_idx(by + ly, H);
        uint row = uint(sy) * p.width;
        for (int lx = int(tid.x); lx < tw; lx += 16) {
            int sx = reflect_idx(bx + lx, W);
            tile[ly][lx] = src[row + uint(sx)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = 1.0f / float(2 * r + 1);
    // 水平求和写入 htmp[ly][tid.x]
    for (int ly = int(tid.y); ly < tw; ly += 16) {
        float4 acc = float4(0.0f);
        int cx = int(tid.x) + r;
        for (int dx = -r; dx <= r; ++dx) {
            acc += tile[ly][cx + dx];
        }
        htmp[ly][tid.x] = acc * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gx = tgid.x * 16u + tid.x;
    uint gy = tgid.y * 16u + tid.y;
    if (gx < p.width && gy < p.height) {
        float4 acc = float4(0.0f);
        int cy = int(tid.y) + r;
        for (int dy = -r; dy <= r; ++dy) {
            acc += htmp[cy + dy][tid.x];
        }
        dst[gy * p.width + gx] = acc * inv;
    }
}

kernel void box_filter_2d_f2_tg(
    device const float2* src [[buffer(0)]],
    device float2* dst       [[buffer(1)]],
    constant BoxParams& p    [[buffer(2)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float2 tile[24][24];
    threadgroup float2 htmp[24][16];
    const int r = p.radius;
    const int tw = 16 + 2 * r;
    const int bx = int(tgid.x) * 16 - r;
    const int by = int(tgid.y) * 16 - r;
    const int W = int(p.width);
    const int H = int(p.height);

    for (int ly = int(tid.y); ly < tw; ly += 16) {
        int sy = reflect_idx(by + ly, H);
        uint row = uint(sy) * p.width;
        for (int lx = int(tid.x); lx < tw; lx += 16) {
            int sx = reflect_idx(bx + lx, W);
            tile[ly][lx] = src[row + uint(sx)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = 1.0f / float(2 * r + 1);
    for (int ly = int(tid.y); ly < tw; ly += 16) {
        float2 acc = float2(0.0f);
        int cx = int(tid.x) + r;
        for (int dx = -r; dx <= r; ++dx) {
            acc += tile[ly][cx + dx];
        }
        htmp[ly][tid.x] = acc * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gx = tgid.x * 16u + tid.x;
    uint gy = tgid.y * 16u + tid.y;
    if (gx < p.width && gy < p.height) {
        float2 acc = float2(0.0f);
        int cy = int(tid.y) + r;
        for (int dy = -r; dy <= r; ++dy) {
            acc += htmp[cy + dy][tid.x];
        }
        dst[gy * p.width + gx] = acc * inv;
    }
}

// 片上 SRAM 融合: 对 ab_f4 做 2D 盒滤波的同时直接乘 Y 并转 RGB，省去 mab 全图显存读写！
kernel void wgif_box_finish_f4_tg(
    device const float4* ab_in     [[buffer(0)]],
    device const float4* stats_in  [[buffer(1)]],
    device float4* rgb_out         [[buffer(2)]],
    constant BoxParams& p          [[buffer(3)]],
    uint2 tid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float4 tile[24][24];
    threadgroup float4 htmp[24][16];
    const int r = p.radius;
    const int tw = 16 + 2 * r;
    const int bx = int(tgid.x) * 16 - r;
    const int by = int(tgid.y) * 16 - r;
    const int W = int(p.width);
    const int H = int(p.height);

    for (int ly = int(tid.y); ly < tw; ly += 16) {
        int sy = reflect_idx(by + ly, H);
        uint row = uint(sy) * p.width;
        for (int lx = int(tid.x); lx < tw; lx += 16) {
            int sx = reflect_idx(bx + lx, W);
            tile[ly][lx] = ab_in[row + uint(sx)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float inv = 1.0f / float(2 * r + 1);
    for (int ly = int(tid.y); ly < tw; ly += 16) {
        float4 acc = float4(0.0f);
        int cx = int(tid.x) + r;
        for (int dx = -r; dx <= r; ++dx) {
            acc += tile[ly][cx + dx];
        }
        htmp[ly][tid.x] = acc * inv;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint gx = tgid.x * 16u + tid.x;
    uint gy = tgid.y * 16u + tid.y;
    if (gx < p.width && gy < p.height) {
        float4 acc = float4(0.0f);
        int cy = int(tid.y) + r;
        for (int dy = -r; dy <= r; ++dy) {
            acc += htmp[cy + dy][tid.x];
        }
        float4 mab = acc * inv;
        uint idx = gy * p.width + gx;
        float Y = stats_in[idx].x;
        float Cb = mab.x * Y + mab.y;
        float Cr = mab.z * Y + mab.w;
        rgb_out[idx] = float4(ycbcr_to_rgb_vec(Y, Cb, Cr, p.ycbcr_matrix), 0.0f);
    }
}

kernel void compute_var_and_reduce_f4(
    device const float4* mean_stats [[buffer(0)]], // (mean_I, mean_II, mean_Cb, mean_Cr)
    device float* var_out           [[buffer(1)]],
    device float* partial_sums      [[buffer(2)]],
    constant BoxParams& p           [[buffer(3)]],
    uint gid [[thread_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tg_size [[threads_per_threadgroup]])
{
    threadgroup float sdata[256];
    uint total = p.width * p.height;
    float v = 0.0f;
    if (gid < total) {
        float4 ms = mean_stats[gid];
        float var_i = max(0.0f, ms.y - ms.x * ms.x);
        var_out[gid] = var_i;
        v = var_i + p.delta;
    }
    sdata[tid] = v;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = tg_size >> 1; s > 0u; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        partial_sums[tgid] = sdata[0];
    }
}

kernel void finalize_norm_factor(
    device const float* partial_sums [[buffer(0)]],
    device float* norm_out           [[buffer(1)]],
    constant uint& num_groups        [[buffer(2)]],
    constant uint& total_pixels      [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    if (tid > 0u) return;
    float sum = 0.0f;
    for (uint i = 0u; i < num_groups; ++i) {
        sum += partial_sums[i];
    }
    norm_out[0] = sum / float(max(total_pixels, 1u));
}

kernel void wgif_compute_ab_f4(
    device const float4* mean_stats [[buffer(0)]], // (mean_I, mean_II, mean_Cb, mean_Cr)
    device const float2* mean_ip    [[buffer(1)]], // (mean_ICb, mean_ICr)
    device const float* var_I       [[buffer(2)]],
    device const float* norm_buf    [[buffer(3)]],
    device float4* ab_out           [[buffer(4)]], // (a_cb, b_cb, a_cr, b_cr)
    constant BoxParams& p           [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float4 ms = mean_stats[idx];
    float2 mip = mean_ip[idx];
    float mi = ms.x;
    float vi = var_I[idx];
    float2 cov = mip - mi * ms.zw;

    float denom;
    if (p.use_wgif != 0u) {
        float nf = norm_buf[0];
        float eps_eff = (vi < 1e-7f) ? p.eps : (p.eps * nf / (vi + p.delta));
        denom = max(vi + eps_eff, 1e-12f);
    } else {
        denom = max(0.0001f, vi + p.eps);
    }
    float2 a = cov / denom;
    float2 b = ms.zw - a * mi;
    ab_out[idx] = float4(a.x, b.x, a.y, b.y);
}

inline float3 ycbcr_to_rgb_vec(float Y, float Cb, float Cr, uint matrix_id) {
    float kr = 0.2126f, kb = 0.0722f;
    if (matrix_id == 1u) { kr = 0.2990f; kb = 0.1140f; }
    else if (matrix_id == 2u) { kr = 0.2627f; kb = 0.0593f; }
    float kg = 1.0f - kr - kb;
    float r = Y + 2.0f * (1.0f - kr) * Cr;
    float b = Y + 2.0f * (1.0f - kb) * Cb;
    float g = Y - (2.0f * kb * (1.0f - kb) / kg) * Cb - (2.0f * kr * (1.0f - kr) / kg) * Cr;
    return float3(r, g, b);
}

inline float3 rgb_to_ycbcr_vec(float3 rgb, uint matrix_id) {
    float kr = 0.2126f, kb = 0.0722f;
    if (matrix_id == 1u) { kr = 0.2990f; kb = 0.1140f; }
    else if (matrix_id == 2u) { kr = 0.2627f; kb = 0.0593f; }
    float kg = 1.0f - kr - kb;
    float y = kr * rgb.r + kg * rgb.g + kb * rgb.b;
    float cb = (rgb.b - y) / (2.0f * (1.0f - kb));
    float cr = (rgb.r - y) / (2.0f * (1.0f - kr));
    return float3(y, cb, cr);
}

kernel void wgif_finish_f4_to_rgb(
    device const float4* stats_in  [[buffer(0)]], // (Y, Y*Y, Cb, Cr)
    device const float4* mab_in    [[buffer(1)]], // (ma_cb, mb_cb, ma_cr, mb_cr)
    device float4* rgb_out         [[buffer(2)]],
    constant BoxParams& p          [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float Y = stats_in[idx].x;
    float4 mab = mab_in[idx];
    float Cb = mab.x * Y + mab.y;
    float Cr = mab.z * Y + mab.w;
    rgb_out[idx] = float4(ycbcr_to_rgb_vec(Y, Cb, Cr, p.ycbcr_matrix), 0.0f);
}

kernel void yuv_direct_f4_to_rgb(
    device const float4* stats_in  [[buffer(0)]], // (Y, Y*Y, Cb, Cr)
    device float4* rgb_out         [[buffer(1)]],
    constant BoxParams& p          [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float4 s = stats_in[idx];
    rgb_out[idx] = float4(ycbcr_to_rgb_vec(s.x, s.z, s.w, p.ycbcr_matrix), 0.0f);
}

// V-5: 3x3 彩色协方差引导色度重建核 (消除等亮度红/蓝边缘渗色)
kernel void guided_rgb_chroma_f4(
    device const float4* stats_in [[buffer(0)]],
    device float4* rgb_out        [[buffer(1)]],
    constant BoxParams& p         [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    int W = int(p.width), H = int(p.height);
    int r = clamp(p.radius, 1, 4);
    float inv_n = 1.0f / float((2 * r + 1) * (2 * r + 1));

    float3 m_rgb = float3(0.0f);
    float2 m_c = float2(0.0f);
    float s00 = 0.0f, s11 = 0.0f, s22 = 0.0f, s01 = 0.0f, s02 = 0.0f, s12 = 0.0f;
    float2 cov_r = float2(0.0f), cov_g = float2(0.0f), cov_b = float2(0.0f);

    for (int dy = -r; dy <= r; ++dy) {
        int sy = reflect_idx(int(gid.y) + dy, H);
        uint row = uint(sy) * p.width;
        for (int dx = -r; dx <= r; ++dx) {
            int sx = reflect_idx(int(gid.x) + dx, W);
            float4 st = stats_in[row + uint(sx)];
            float3 g = ycbcr_to_rgb_vec(st.x, st.z, st.w, p.ycbcr_matrix);
            float2 ch = st.zw;
            m_rgb += g; m_c += ch;
            s00 += g.x * g.x; s11 += g.y * g.y; s22 += g.z * g.z;
            s01 += g.x * g.y; s02 += g.x * g.z; s12 += g.y * g.z;
            cov_r += g.x * ch; cov_g += g.y * ch; cov_b += g.z * ch;
        }
    }
    m_rgb *= inv_n; m_c *= inv_n;
    float eps_v = max(p.eps, 1e-4f);
    s00 = max(0.0f, s00 * inv_n - m_rgb.x * m_rgb.x) + eps_v;
    s11 = max(0.0f, s11 * inv_n - m_rgb.y * m_rgb.y) + eps_v;
    s22 = max(0.0f, s22 * inv_n - m_rgb.z * m_rgb.z) + eps_v;
    s01 = s01 * inv_n - m_rgb.x * m_rgb.y;
    s02 = s02 * inv_n - m_rgb.x * m_rgb.z;
    s12 = s12 * inv_n - m_rgb.y * m_rgb.z;
    cov_r = cov_r * inv_n - m_rgb.x * m_c;
    cov_g = cov_g * inv_n - m_rgb.y * m_c;
    cov_b = cov_b * inv_n - m_rgb.z * m_c;

    float c00 = s11 * s22 - s12 * s12;
    float c01 = s02 * s12 - s01 * s22;
    float c02 = s01 * s12 - s02 * s11;
    float c11 = s00 * s22 - s02 * s02;
    float c12 = s01 * s02 - s00 * s12;
    float c22 = s00 * s11 - s01 * s01;
    float det = s00 * c00 + s01 * c01 + s02 * c02;
    float inv_det = (fabs(det) < 1e-7f) ? ((det < 0.0f ? -1.0f : 1.0f) * 1e7f) : (1.0f / det);

    float2 ar = inv_det * (cov_r * c00 + cov_g * c01 + cov_b * c02);
    float2 ag = inv_det * (cov_r * c01 + cov_g * c11 + cov_b * c12);
    float2 ab = inv_det * (cov_r * c02 + cov_g * c12 + cov_b * c22);
    float2 bias = m_c - ar * m_rgb.x - ag * m_rgb.y - ab * m_rgb.z;

    uint idx = gid.y * p.width + gid.x;
    float4 cur_st = stats_in[idx];
    float3 cur_g = ycbcr_to_rgb_vec(cur_st.x, cur_st.z, cur_st.w, p.ycbcr_matrix);
    float2 out_c = ar * cur_g.x + ag * cur_g.y + ab * cur_g.z + bias;
    rgb_out[idx] = float4(ycbcr_to_rgb_vec(cur_st.x, out_c.x, out_c.y, p.ycbcr_matrix), 0.0f);
}

kernel void rgb16_to_f4(
    device const ushort* rgb_in [[buffer(0)]],
    device float4* rgb_out      [[buffer(1)]],
    constant uint2& dims        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= dims.x || gid.y >= dims.y) return;
    uint idx = gid.y * dims.x + gid.x;
    uint b = idx * 3u;
    const float inv = 1.0f / 65535.0f;
    rgb_out[idx] = float4(float(rgb_in[b]) * inv, float(rgb_in[b + 1u]) * inv, float(rgb_in[b + 2u]) * inv, 0.0f);
}

// =============================================================================
// 3. 随机多半径对称四点去色带 (R-2 暗部保护锁死 + V-3 三通道共享空间偏移)
// =============================================================================
inline uint pcg_hash(uint v) {
    uint state = v * 747796405u + 2891336453u;
    uint word = ((state >> ((state >> 28u) + 4u)) ^ state) * 277803737u;
    return (word >> 22u) ^ word;
}

kernel void deband_multi_radius_pass(
    device const float4* src  [[buffer(0)]],
    device float4* dst        [[buffer(1)]],
    constant DebandParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    int W = int(p.width);
    int H = int(p.height);
    int x = int(gid.x);
    int y = int(gid.y);
    uint idx = gid.y * p.width + gid.x;
    float3 res = src[idx].rgb;
    uint r_u = uint(max(p.radius, 1));

    // V-3: 同一像素的 R/G/B 共享同一对空间对称采样坐标 (dx, dy)
    uint h1 = pcg_hash(idx + p.seed * 2654435761u);
    uint h2 = pcg_hash(h1 ^ 0x9E3779B9u);
    int dx = min(int((h1 % r_u) + 1u), min(x, W - 1 - x));
    int dy = min(int((h2 % r_u) + 1u), min(y, H - 1 - y));

    float3 p1 = src[uint(y + dy) * p.width + uint(x + dx)].rgb;
    float3 p2 = src[uint(y - dy) * p.width + uint(x - dx)].rgb;
    float3 p3 = src[uint(y - dy) * p.width + uint(x + dx)].rgb;
    float3 p4 = src[uint(y + dy) * p.width + uint(x - dx)].rgb;

    float3 avg = 0.25f * (p1 + p2 + p3 + p4);
    float3 max_diff = max(max(fabs(res - p1), fabs(res - p2)), max(fabs(res - p3), fabs(res - p4)));

    // R-2: 逐通道独立暗部保护门限
    for (uint c = 0u; c < 3u; ++c) {
        float eff_thr = p.threshold;
        if (p.shadow_protect != 0u) {
            eff_thr *= clamp(fabs(res[c]) / 0.12f, 0.25f, 1.0f);
        }
        if (fabs(res[c] - avg[c]) < eff_thr && max_diff[c] < 1.5f * eff_thr) {
            res[c] = avg[c];
        }
    }
    dst[idx] = float4(res, 0.0f);
}

// V-4: CBM3D 彩色共享亮度块匹配空域协同滤波 + Y>0.4 高光微纹理保护
kernel void cbm3d_denoise_f4(
    device const float4* rgb_in [[buffer(0)]],
    device float4* rgb_out      [[buffer(1)]],
    constant Bm3dParams& bp     [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= bp.width || gid.y >= bp.height) return;
    int W = int(bp.width), H = int(bp.height);
    int cx = int(gid.x), cy = int(gid.y);
    uint idx = gid.y * bp.width + gid.x;
    float3 center_rgb = rgb_in[idx].rgb;
    if (bp.sigma <= 0.0f) {
        rgb_out[idx] = float4(center_rgb, 0.0f);
        return;
    }

    float3 center_yuv = rgb_to_ycbcr_vec(center_rgb, bp.ycbcr_matrix);
    float sig2 = max(bp.sigma * bp.sigma, 1e-8f);
    float inv_h2 = 1.0f / (2.2f * sig2);
    float3 acc_yuv = center_yuv;
    float w_sum = 1.0f;

    for (int oy = -5; oy <= 5; ++oy) {
        for (int ox = -5; ox <= 5; ++ox) {
            if (ox == 0 && oy == 0) continue;
            int nx = clamp(cx + ox, 0, W - 1);
            int ny = clamp(cy + oy, 0, H - 1);
            float patch_d2 = 0.0f;
            for (int py = -1; py <= 1; ++py) {
                uint r0 = uint(clamp(cy + py, 0, H - 1)) * bp.width;
                uint r1 = uint(clamp(ny + py, 0, H - 1)) * bp.width;
                for (int px = -1; px <= 1; ++px) {
                    float y0 = rgb_to_ycbcr_vec(rgb_in[r0 + uint(clamp(cx + px, 0, W - 1))].rgb, bp.ycbcr_matrix).x;
                    float y1 = rgb_to_ycbcr_vec(rgb_in[r1 + uint(clamp(nx + px, 0, W - 1))].rgb, bp.ycbcr_matrix).x;
                    float df = y0 - y1;
                    patch_d2 += df * df;
                }
            }
            patch_d2 *= (1.0f / 9.0f);
            float w = exp(-max(patch_d2 - sig2, 0.0f) * inv_h2);
            float3 n_yuv = rgb_to_ycbcr_vec(rgb_in[uint(ny) * bp.width + uint(nx)].rgb, bp.ycbcr_matrix);
            acc_yuv += w * n_yuv;
            w_sum += w;
        }
    }

    float3 den_yuv = acc_yuv / w_sum;
    float3 den_rgb = ycbcr_to_rgb_vec(den_yuv.x, den_yuv.y, den_yuv.z, bp.ycbcr_matrix);
    if (bp.highlight_protect != 0u) {
        float hl_atten = 1.0f - 0.35f * clamp((center_yuv.x - 0.4f) / 0.6f, 0.0f, 1.0f);
        den_rgb = mix(center_rgb, den_rgb, hl_atten);
    }
    rgb_out[idx] = float4(den_rgb, 0.0f);
}

// V-5: 未饱和通道梯度引导过曝高光重建
kernel void highlight_reconstruct_f4(
    device const float4* rgb_in      [[buffer(0)]],
    device float4* rgb_out           [[buffer(1)]],
    constant HighlightRecParams& hp  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= hp.width || gid.y >= hp.height) return;
    uint idx = gid.y * hp.width + gid.x;
    float3 c = rgb_in[idx].rgb;
    float knee = hp.clip_thr - 0.05f;
    float cmax = max(c.r, max(c.g, c.b));
    float cmin = min(c.r, min(c.g, c.b));
    if (hp.strength <= 0.0f || cmax <= knee || cmin >= hp.clip_thr) {
        rgb_out[idx] = float4(c, 0.0f);
        return;
    }
    int W = int(hp.width), H = int(hp.height);
    float3 low = float3(0.0f);
    for (int dy = -4; dy <= 4; ++dy) {
        uint row = uint(reflect_idx(int(gid.y) + dy, H)) * hp.width;
        for (int dx = -4; dx <= 4; ++dx) {
            low += rgb_in[row + uint(reflect_idx(int(gid.x) + dx, W))].rgb;
        }
    }
    low *= (1.0f / 81.0f);
    float3 detail = c - low;
    float3 unsat_w = clamp((hp.clip_thr - c) / 0.15f, 0.0f, 1.0f);
    float w_sum = unsat_w.x + unsat_w.y + unsat_w.z;
    if (w_sum <= 0.05f) {
        rgb_out[idx] = float4(c, 0.0f);
        return;
    }
    float ref_detail = dot(unsat_w, detail) / max(w_sum, 1e-6f);
    float3 sat_ramp = clamp((c - knee) / max(1.0f - knee, 1e-4f), 0.0f, 1.0f);
    sat_ramp *= sat_ramp;
    float boost = clamp(max(ref_detail, 0.0f) * 1.35f, 0.0f, 0.25f);
    rgb_out[idx] = float4(c + sat_ramp * (boost * hp.strength), 0.0f);
}

// =============================================================================
// 4. TV-L1 代理光流 + 多跳光流时域 NLM 去闪烁 (全 GPU 驻留无回拷)
// =============================================================================
kernel void rgb_to_ycbcr_f4(
    device const float4* rgb_in [[buffer(0)]],
    device float4* yuv_out      [[buffer(1)]],
    constant BoxParams& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    yuv_out[idx] = float4(rgb_to_ycbcr_vec(rgb_in[idx].rgb, p.ycbcr_matrix), 0.0f);
}

inline float sample_bilinear_f1(device const float* img, uint W, uint H, float x, float y) {
    float xc = clamp(x, 0.0f, float(W - 1u));
    float yc = clamp(y, 0.0f, float(H - 1u));
    uint x0 = uint(floor(xc));
    uint y0 = uint(floor(yc));
    uint x1 = min(x0 + 1u, W - 1u);
    uint y1 = min(y0 + 1u, H - 1u);
    float fx = xc - float(x0);
    float fy = yc - float(y0);
    float v00 = img[y0 * W + x0];
    float v10 = img[y0 * W + x1];
    float v01 = img[y1 * W + x0];
    float v11 = img[y1 * W + x1];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

inline float2 sample_bilinear_f2(device const float2* img, uint W, uint H, float x, float y) {
    float xc = clamp(x, 0.0f, float(W - 1u));
    float yc = clamp(y, 0.0f, float(H - 1u));
    uint x0 = uint(floor(xc));
    uint y0 = uint(floor(yc));
    uint x1 = min(x0 + 1u, W - 1u);
    uint y1 = min(y0 + 1u, H - 1u);
    float fx = xc - float(x0);
    float fy = yc - float(y0);
    float2 v00 = img[y0 * W + x0];
    float2 v10 = img[y0 * W + x1];
    float2 v01 = img[y1 * W + x0];
    float2 v11 = img[y1 * W + x1];
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

inline float3 sample_bilinear_f4_xyz(device const float4* img, uint W, uint H, float x, float y) {
    float xc = clamp(x, 0.0f, float(W - 1u));
    float yc = clamp(y, 0.0f, float(H - 1u));
    uint x0 = uint(floor(xc));
    uint y0 = uint(floor(yc));
    uint x1 = min(x0 + 1u, W - 1u);
    uint y1 = min(y0 + 1u, H - 1u);
    float fx = xc - float(x0);
    float fy = yc - float(y0);
    float3 v00 = img[y0 * W + x0].xyz;
    float3 v10 = img[y0 * W + x1].xyz;
    float3 v01 = img[y1 * W + x0].xyz;
    float3 v11 = img[y1 * W + x1].xyz;
    return mix(mix(v00, v10, fx), mix(v01, v11, fx), fy);
}

kernel void downsample_luma_f4(
    device const float4* yuv_in [[buffer(0)]],
    device float* luma_out      [[buffer(1)]],
    constant FlowParams& p      [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.dst_width || gid.y >= p.dst_height) return;
    float sx = float(gid.x) * p.scale_x;
    float sy = float(gid.y) * p.scale_y;
    luma_out[gid.y * p.dst_width + gid.x] = sample_bilinear_f4_xyz(yuv_in, p.width, p.height, sx, sy).x;
}

kernel void tvl1_bi_zero_state(
    device float2* u_bi       [[buffer(0)]],
    device float4* p_dual_bi  [[buffer(1)]],
    constant FlowParams& fp   [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.width || gid.y >= fp.height || gid.z >= 2u) return;
    uint pstride = fp.width * fp.height;
    uint idx = gid.z * pstride + gid.y * fp.width + gid.x;
    u_bi[idx] = float2(0.0f);
    p_dual_bi[idx] = float4(0.0f);
}

// V-2: 金字塔层间双向光流上采样传递与对偶状态清零 (60p -> 120p -> 240p)
kernel void tvl1_bi_upscale_pyramid_step(
    device const float2* u_prev_bi [[buffer(0)]],
    device float2* u_next_bi       [[buffer(1)]],
    device float4* p_dual_next_bi  [[buffer(2)]],
    constant FlowParams& fp        [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.dst_width || gid.y >= fp.dst_height || gid.z >= 2u) return;
    uint src_stride = fp.width * fp.height;
    uint dst_stride = fp.dst_width * fp.dst_height;
    float sx = float(gid.x) / fp.scale_x;
    float sy = float(gid.y) / fp.scale_y;
    float2 fl = sample_bilinear_f2(u_prev_bi + gid.z * src_stride, fp.width, fp.height, sx, sy);
    uint out_idx = gid.z * dst_stride + gid.y * fp.dst_width + gid.x;
    u_next_bi[out_idx] = float2(fl.x * fp.scale_x, fl.y * fp.scale_y);
    p_dual_next_bi[out_idx] = float4(0.0f);
}

kernel void tvl1_bi_warp_frame(
    device const float* luma_a [[buffer(0)]],
    device const float* luma_b [[buffer(1)]],
    device const float2* u_bi  [[buffer(2)]],
    device float* i1w_bi       [[buffer(3)]],
    constant FlowParams& fp    [[buffer(4)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.width || gid.y >= fp.height || gid.z >= 2u) return;
    uint pstride = fp.width * fp.height;
    uint idx = gid.z * pstride + gid.y * fp.width + gid.x;
    device const float* target_img = (gid.z == 0u) ? luma_b : luma_a;
    float2 fl = u_bi[idx];
    i1w_bi[idx] = sample_bilinear_f1(target_img, fp.width, fp.height, float(gid.x) + fl.x, float(gid.y) + fl.y);
}

kernel void tvl1_bi_grads_and_it(
    device const float* luma_a [[buffer(0)]],
    device const float* luma_b [[buffer(1)]],
    device const float* i1w_bi [[buffer(2)]],
    device const float2* u_bi  [[buffer(3)]],
    device float4* grad_it_bi  [[buffer(4)]],
    constant FlowParams& fp    [[buffer(5)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.width || gid.y >= fp.height || gid.z >= 2u) return;
    uint W = fp.width, H = fp.height;
    uint pstride = W * H;
    uint base = gid.z * pstride;
    uint local = gid.y * W + gid.x;
    uint idx = base + local;
    device const float* ref_img = (gid.z == 0u) ? luma_a : luma_b;
    float ix = (gid.x > 0u && gid.x + 1u < W) ? 0.5f * (i1w_bi[idx + 1u] - i1w_bi[idx - 1u]) : 0.0f;
    float iy = (gid.y > 0u && gid.y + 1u < H) ? 0.5f * (i1w_bi[idx + W] - i1w_bi[idx - W]) : 0.0f;
    float2 fl = u_bi[idx];
    float it = i1w_bi[idx] - ref_img[local] - ix * fl.x - iy * fl.y;
    grad_it_bi[idx] = float4(ix, iy, it, ix * ix + iy * iy);
}

kernel void tvl1_bi_primal_step(
    device const float4* grad_it_bi [[buffer(0)]],
    device const float4* p_dual_bi  [[buffer(1)]],
    device float2* u_bi             [[buffer(2)]],
    constant FlowParams& fp         [[buffer(3)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.width || gid.y >= fp.height || gid.z >= 2u) return;
    uint W = fp.width, H = fp.height;
    uint idx = gid.z * (W * H) + gid.y * W + gid.x;
    float4 g = grad_it_bi[idx];
    float2 fl = u_bi[idx];
    float alpha = fp.lam * fp.theta;
    float rho = g.z + g.x * fl.x + g.y * fl.y;
    float ag2 = alpha * g.w;

    float2 step_v;
    if (rho < -ag2) {
        step_v = alpha * g.xy;
    } else if (rho > ag2) {
        step_v = -alpha * g.xy;
    } else if (g.w >= 1e-10f) {
        step_v = (-rho / g.w) * g.xy;
    } else {
        step_v = float2(0.0f);
    }
    float2 v = fl + step_v;

    float4 pc = p_dual_bi[idx];
    float d1x = (gid.x == 0u) ? pc.x : ((gid.x + 1u == W) ? -p_dual_bi[idx - 1u].x : (pc.x - p_dual_bi[idx - 1u].x));
    float d1y = (gid.y == 0u) ? pc.y : ((gid.y + 1u == H) ? -p_dual_bi[idx - W].y : (pc.y - p_dual_bi[idx - W].y));
    float d2x = (gid.x == 0u) ? pc.z : ((gid.x + 1u == W) ? -p_dual_bi[idx - 1u].z : (pc.z - p_dual_bi[idx - 1u].z));
    float d2y = (gid.y == 0u) ? pc.w : ((gid.y + 1u == H) ? -p_dual_bi[idx - W].w : (pc.w - p_dual_bi[idx - W].w));

    u_bi[idx] = v + fp.theta * float2(d1x + d1y, d2x + d2y);
}

kernel void tvl1_bi_dual_step(
    device const float2* u_bi  [[buffer(0)]],
    device float4* p_dual_bi   [[buffer(1)]],
    constant FlowParams& fp    [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.width || gid.y >= fp.height || gid.z >= 2u) return;
    uint W = fp.width, H = fp.height;
    uint idx = gid.z * (W * H) + gid.y * W + gid.x;
    float2 uc = u_bi[idx];
    float2 ux = (gid.x + 1u < W) ? (u_bi[idx + 1u] - uc) : float2(0.0f);
    float2 uy = (gid.y + 1u < H) ? (u_bi[idx + W] - uc) : float2(0.0f);

    float g1 = length(float2(ux.x, uy.x));
    float g2 = length(float2(ux.y, uy.y));
    float ratio = fp.tau / fp.theta;
    float4 pc = p_dual_bi[idx];
    float p11 = (pc.x + ratio * ux.x) / (1.0f + ratio * g1);
    float p12 = (pc.y + ratio * uy.x) / (1.0f + ratio * g1);
    float p21 = (pc.z + ratio * ux.y) / (1.0f + ratio * g2);
    float p22 = (pc.w + ratio * uy.y) / (1.0f + ratio * g2);
    p_dual_bi[idx] = float4(p11, p12, p21, p22);
}

kernel void upscale_bi_flow_f2(
    device const float2* flow_small_bi [[buffer(0)]],
    device float2* flow_fwd_dst        [[buffer(1)]],
    device float2* flow_bwd_dst        [[buffer(2)]],
    constant FlowParams& fp            [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.dst_width || gid.y >= fp.dst_height) return;
    uint pstride = fp.width * fp.height;
    float sx = float(gid.x) / fp.scale_x;
    float sy = float(gid.y) / fp.scale_y;
    uint out_idx = gid.y * fp.dst_width + gid.x;
    float2 fl0 = sample_bilinear_f2(flow_small_bi, fp.width, fp.height, sx, sy);
    float2 fl1 = sample_bilinear_f2(flow_small_bi + pstride, fp.width, fp.height, sx, sy);
    flow_fwd_dst[out_idx] = float2(fl0.x * fp.scale_x, fl0.y * fp.scale_y);
    flow_bwd_dst[out_idx] = float2(fl1.x * fp.scale_x, fl1.y * fp.scale_y);
}

// V-1: 零 Blit 多跳时域 NLM (Y<0.12 暗部轮廓保护 + 3x3 Patch SAD + 双向光流闭环遮挡抑制)
kernel void temporal_nlm_deflicker(
    device const float4* ring_yuv_pool [[buffer(0)]],
    device const float2* ring_fwd_pool [[buffer(1)]],
    device const float2* ring_bwd_pool [[buffer(2)]],
    device float4* rgb_out             [[buffer(3)]],
    constant TemporalParams& tp        [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= tp.width || gid.y >= tp.height) return;
    uint W = tp.width, H = tp.height;
    uint stride = W * H;
    uint idx = gid.y * W + gid.x;
    uint c_slot = tp.slot_map[tp.center_idx];
    device const float4* ref_frame = ring_yuv_pool + c_slot * stride;
    float3 ref = ref_frame[idx].xyz;

    float eff_luma_thr = tp.luma_thr;
    if (tp.shadow_protect != 0u) {
        eff_luma_thr *= clamp(fabs(ref.x) / 0.12f, 0.25f, 1.0f);
    }

    float num_y = ref.x;
    float den_y = 1.0f;
    float2 num_uv = ref.yz;
    float den_uv = 1.0f;
    const float eps = 1e-6f;

    for (int dir = -1; dir <= 1; dir += 2) {
        float cx = float(gid.x);
        float cy = float(gid.y);
        float2 prev_v = float2(0.0f);
        float cum_occ = 1.0f;
        uint step_idx = 0u;
        int t = int(tp.center_idx);
        while (t + dir >= 0 && t + dir < int(tp.num_frames)) {
            uint t_slot = tp.slot_map[uint(t)];
            uint nxt_slot = tp.slot_map[uint(t + dir)];
            device const float2* fl_base = (dir > 0)
                ? (ring_fwd_pool + t_slot * stride)
                : (ring_bwd_pool + t_slot * stride);
            device const float2* rev_base = (dir > 0)
                ? (ring_bwd_pool + nxt_slot * stride)
                : (ring_fwd_pool + nxt_slot * stride);

            float2 v = sample_bilinear_f2(fl_base, W, H, cx, cy);
            float nx = cx + v.x;
            float ny = cy + v.y;

            float2 rev_v = sample_bilinear_f2(rev_base, W, H, nx, ny);
            float2 fb_sum = v + rev_v;
            float err2 = dot(fb_sum, fb_sum);
            float mag2 = dot(v, v) + dot(rev_v, rev_v);
            cum_occ *= exp(-1.5f * max(err2 - (0.01f * mag2 + 0.5f), 0.0f));

            cx = nx;
            cy = ny;
            t += dir;
            step_idx += 1u;

            float accel = (step_idx > 1u) ? (length(v - prev_v) * tp.accel_penalty) : 0.0f;
            prev_v = v;

            device const float4* samp_frame = ring_yuv_pool + nxt_slot * stride;
            float3 samp_center = sample_bilinear_f4_xyz(samp_frame, W, H, cx, cy);
            float patch_y = 0.0f;
            float patch_uv = 0.0f;
            for (int py = -1; py <= 1; ++py) {
                uint ry = uint(clamp(int(gid.y) + py, 0, int(H) - 1)) * W;
                for (int px = -1; px <= 1; ++px) {
                    float3 r_nb = ref_frame[ry + uint(clamp(int(gid.x) + px, 0, int(W) - 1))].xyz;
                    float3 s_nb = sample_bilinear_f4_xyz(samp_frame, W, H, cx + float(px), cy + float(py));
                    patch_y += fabs(s_nb.x - r_nb.x);
                    patch_uv += 0.5f * (fabs(s_nb.y - r_nb.y) + fabs(s_nb.z - r_nb.z));
                }
            }
            float center_dy = fabs(samp_center.x - ref.x);
            float center_duv = 0.5f * (fabs(samp_center.y - ref.y) + fabs(samp_center.z - ref.z));
            float sad_y = max(patch_y * (1.0f / 9.0f), center_dy) + accel * 0.01f;
            float sad_uv = max(patch_uv * (1.0f / 9.0f), center_duv) + accel * 0.01f;

            float decay = pow(tp.temporal_decay, float(step_idx)) * cum_occ;
            float ry = sad_y / (eff_luma_thr + eps);
            float wy = decay * exp(-(ry * ry));
            if (tp.shadow_protect != 0u && fabs(ref.x) < 0.12f && sad_y >= 0.50f * eff_luma_thr) {
                wy = 0.0f;
            }
            float ruv = sad_uv / (tp.chroma_thr + eps);
            float wuv = decay * exp(-(ruv * ruv));

            num_y += wy * samp_center.x;
            den_y += wy;
            num_uv += wuv * samp_center.yz;
            den_uv += wuv;
        }
    }

    float Y = num_y / den_y;
    float2 uv = num_uv / den_uv;
    rgb_out[idx] = float4(ycbcr_to_rgb_vec(Y, uv.x, uv.y, tp.ycbcr_matrix), 0.0f);
}

// =============================================================================
// 5. 融合色彩科学 Mega-Kernel (全部 33 种曲线 + HLG OOTF + 单遍 JMh ACES 2.1 + 蓝噪声抖动)
// =============================================================================
inline float spow(float x, float p) {
    return (x < 0.0f ? -1.0f : 1.0f) * pow(fabs(x), p);
}

inline float sony_10bit_scale_s(float s) {
    return (s * (940.0f - 64.0f) + 64.0f) / 1023.0f;
}

inline float sony_10bit_unscale_s(float y) {
    return (y * 1023.0f - 64.0f) / (940.0f - 64.0f);
}

inline float decode_tf_scalar(uint tf_id, float y, float hdr_diffuse_nits) {
    switch (tf_id) {
        case 0u: return y; // LINEAR
        case 1u: { // REC709 (R-1: 标准暗部线性趾部 ay < 0.081 -> ay / 4.5)
            float ay = fabs(y);
            float r = (ay < 0.081f) ? (ay / 4.5f) : pow(max((ay + 0.099f) / 1.099f, 0.0f), 1.0f / 0.45f);
            return (y < 0.0f) ? -r : r;
        }
        case 2u: { // SRGB
            float ay = fabs(y);
            float r = (ay <= 0.04045f) ? (ay / 12.92f) : pow(max((ay + 0.055f) / 1.055f, 0.0f), 2.4f);
            return (y < 0.0f) ? -r : r;
        }
        case 3u: return spow(y, 2.2f);            // GAMMA_22
        case 4u: return spow(y, 2.4f);            // GAMMA_24
        case 5u: return spow(y, 2.6f);            // GAMMA_26
        case 6u: return spow(y, 1.961f);          // REC709_APPLE
        case 7u: { // BT2020
            const float a = 1.0992968268f, b = 0.0180539685f;
            float ay = fabs(y);
            float r = (ay < 4.5f * b) ? (ay / 4.5f) : pow(max((ay + a - 1.0f) / a, 0.0f), 1.0f / 0.45f);
            return (y < 0.0f) ? -r : r;
        }
        case 8u: return spow(y, 563.0f / 256.0f); // ADOBE_RGB
        case 9u: { // PROPHOTO_RGB
            const float et = 1.0f / 512.0f;
            float ay = fabs(y);
            float r = (ay < 16.0f * et) ? (ay / 16.0f) : pow(max(ay, 0.0f), 1.8f);
            return (y < 0.0f) ? -r : r;
        }
        case 10u: { // DAVINCI_INTERMEDIATE
            return (y <= 0.02740668f) ? (y / 10.44426855f) : (exp2(clamp((y / 0.07329248f) - 7.0f, -40.0f, 40.0f)) - 0.0075f);
        }
        case 11u: { // ARRI_LOGC3
            const float ecut = 5.367655f * 0.010591f + 0.092809f;
            return (y > ecut) ? ((pow(10.0f, clamp((y - 0.385537f) / 0.247190f, -25.0f, 25.0f)) - 0.052272f) / 5.555556f) : ((y - 0.092809f) / 5.367655f);
        }
        case 12u: { // ARRI_LOGC4
            const float a = 2231.8263090676883f;
            const float b = 928.0f / 1023.0f;
            const float c = 95.0f / 1023.0f;
            const float s = (7.0f * log(2.0f) * exp2(7.0f - 14.0f * c / b)) / (a * b);
            const float t = (exp2(14.0f * (-c / b) + 6.0f) - 64.0f) / a;
            return (y >= 0.0f) ? ((exp2(clamp(14.0f * ((y - c) / b) + 6.0f, -40.0f, 40.0f)) - 64.0f) / a) : (y * s + t);
        }
        case 13u: { // SONY_SLOG3
            return (y >= 171.2102946929f / 1023.0f)
                ? (pow(10.0f, clamp((y * 1023.0f - 420.0f) / 261.5f, -25.0f, 25.0f)) * 0.19f - 0.01f)
                : ((y * 1023.0f - 95.0f) * 0.01125f / (171.2102946929f - 95.0f));
        }
        case 14u: { // RED_LOG3G10
            return (y < 0.0f) ? (y / 15.1927f - 0.01f) : ((pow(10.0f, clamp(y / 0.224282f, -25.0f, 25.0f)) - 1.0f) / 155.975327f - 0.01f);
        }
        case 15u: { // CANON_LOG2
            float x = (y < 0.092864125f)
                ? (-(pow(10.0f, clamp((0.092864125f - y) / 0.24136077f, -25.0f, 25.0f)) - 1.0f) / 87.09937546f)
                : ((pow(10.0f, clamp((y - 0.092864125f) / 0.24136077f, -25.0f, 25.0f)) - 1.0f) / 87.09937546f);
            return x * 0.9f;
        }
        case 16u: { // BMD_FILM_GEN5
            const float lcut = 8.2836059324f * 0.005f + 0.0924657534f;
            return (y < lcut) ? ((y - 0.0924657534f) / 8.2836059324f) : (exp(clamp((y - 0.5300133392f) / 0.0869287607f, -35.0f, 35.0f)) - 0.0054940724f);
        }
        case 17u: { // APPLE_LOG
            const float r0 = -0.05641088f, c = 47.28711236f;
            const float pt = c * (0.01f - r0) * (0.01f - r0);
            if (y < 0.0f) return r0;
            if (y < pt) return sqrt(max(y / c, 0.0f)) + r0;
            return exp2(clamp((y - 0.69336945f) / 0.08550479f, -40.0f, 40.0f)) - 0.00964052f;
        }
        case 18u: { // ACESCCT
            return (y <= 0.15525114155f) ? ((y - 0.0729055342f) / 10.5402377417f) : exp2(clamp(y * 17.52f - 9.72f, -50.0f, 50.0f));
        }
        case 19u: // PQ_ST2084
        case 31u: { // PQ_ST2084_203
            const float m1 = 2610.0f / 16384.0f, m2 = 2523.0f / 32.0f;
            const float c1 = 3424.0f / 4096.0f, c2 = 2413.0f / 128.0f, c3 = 2392.0f / 128.0f;
            float ref_w = (tf_id == 31u) ? 203.0f : hdr_diffuse_nits;
            float N = clamp(y, 0.0f, 1.0f);
            float Np = pow(N, 1.0f / m2);
            float num = max(Np - c1, 0.0f);
            float den = max(c2 - c3 * Np, 1e-12f);
            return pow(num / den, 1.0f / m1) * (10000.0f / max(ref_w, 1e-3f));
        }
        case 20u: { // HLG OETF^-1
            const float a = 0.17883277f;
            const float b = 1.0f - 4.0f * a;
            const float c = 0.5f - a * log(4.0f * a);
            float ep = max(y, 0.0f);
            return (ep <= 0.5f) ? ((ep * ep) / 3.0f) : ((exp(clamp((ep - c) / a, -35.0f, 35.0f)) + b) / 12.0f);
        }
        case 21u: { // ACESCC
            const float cut_log = (9.72f - 15.0f) / 17.52f;
            float e = exp2(clamp(y * 17.52f - 9.72f, -50.0f, 50.0f));
            return (y <= cut_log) ? ((e - exp2(-16.0f)) * 2.0f) : e;
        }
        case 22u: { // SONY_SLOG1
            float s = sony_10bit_unscale_s(y);
            const float cut = 0.03000122285f;
            float xs = (s > cut)
                ? (pow(10.0f, clamp((s - 0.646596f) / 0.432699f, -25.0f, 25.0f)) - 0.037584f)
                : ((s - cut) / 5.0f);
            return xs * 0.9f;
        }
        case 23u: { // SONY_SLOG2
            float s = sony_10bit_unscale_s(y);
            const float cut = 0.03000122285f;
            float xs = (s > cut)
                ? ((pow(10.0f, clamp((s - 0.646596f) / 0.432699f, -25.0f, 25.0f)) - 0.037584f) * (219.0f / 155.0f))
                : ((s - cut) / 3.538812785f);
            return xs * 0.9f;
        }
        case 24u: { // CANON_LOG
            float x = (y < 0.0730597f)
                ? (-(pow(10.0f, clamp((0.0730597f - y) / 0.529136f, -25.0f, 25.0f)) - 1.0f) / 10.1596f)
                : ((pow(10.0f, clamp((y - 0.0730597f) / 0.529136f, -25.0f, 25.0f)) - 1.0f) / 10.1596f);
            return x * 0.9f;
        }
        case 25u: { // CANON_LOG3
            float x;
            if (y < 0.097465473f) {
                x = -(pow(10.0f, clamp((0.12783901f - y) / 0.36726845f, -25.0f, 25.0f)) - 1.0f) / 14.98325f;
            } else if (y <= 0.15277891f) {
                x = (y - 0.12512219f) / 1.9754798f;
            } else {
                x = (pow(10.0f, clamp((y - 0.12240537f) / 0.36726845f, -25.0f, 25.0f)) - 1.0f) / 14.98325f;
            }
            return x * 0.9f;
        }
        case 26u: { // PANASONIC_VLOG
            return (y < 0.181f) ? ((y - 0.125f) / 5.6f) : (pow(10.0f, clamp((y - 0.598206f) / 0.241514f, -25.0f, 25.0f)) - 0.00873f);
        }
        case 27u: { // FUJI_FLOG
            return (y < 0.100537775f) ? ((y - 0.092864f) / 8.735631f) : ((pow(10.0f, clamp((y - 0.790453f) / 0.344676f, -25.0f, 25.0f)) - 0.009468f) / 0.555556f);
        }
        case 28u: { // FUJI_FLOG2
            return (y < 0.100686685f) ? ((y - 0.092864f) / 8.799461f) : ((pow(10.0f, clamp((y - 0.384316f) / 0.245281f, -25.0f, 25.0f)) - 0.064829f) / 5.555556f);
        }
        case 29u: { // NIKON_NLOG
            if (y < 452.0f / 1023.0f) {
                float v = max(y * 1023.0f / 650.0f, 0.0f);
                return v * v * v - 0.0075f;
            }
            return exp(clamp((y * 1023.0f - 619.0f) / 150.0f, -35.0f, 35.0f));
        }
        case 30u: { // CINEON
            const float gain = 1.01091766f;
            const float offset = 0.01091766f;
            return gain * pow(10.0f, clamp((y * 1023.0f - 685.0f) / 300.0f, -25.0f, 25.0f)) - offset;
        }
        case 32u: { // STOPS (C-6: 0.18 -> 0.5, span=20.0, toe_ev=-8.0)
            const float mg = 0.18f, span = 20.0f;
            const float x_cut = mg * 0.00390625f; // 2^-8
            const float y_cut = 0.1f;             // -8 / 20 + 0.5
            const float slope = 1.0f / (span * log(2.0f) * x_cut);
            return (y < y_cut) ? ((y - y_cut) / slope + x_cut) : (mg * exp2(clamp(span * (y - 0.5f), -50.0f, 50.0f)));
        }
        default: return y;
    }
}

inline float encode_tf_scalar(uint tf_id, float x, float hdr_diffuse_nits) {
    switch (tf_id) {
        case 0u: return x; // LINEAR
        case 1u: { // REC709
            float ax = fabs(x);
            float r = (ax < 0.018f) ? (4.5f * ax) : (1.099f * pow(max(ax, 1e-12f), 0.45f) - 0.099f);
            return (x < 0.0f) ? -r : r;
        }
        case 2u: { // SRGB
            float ax = fabs(x);
            float r = (ax <= 0.0031308f) ? (12.92f * ax) : (1.055f * pow(max(ax, 1e-12f), 1.0f / 2.4f) - 0.055f);
            return (x < 0.0f) ? -r : r;
        }
        case 3u: return spow(x, 1.0f / 2.2f);
        case 4u: return spow(x, 1.0f / 2.4f);
        case 5u: return spow(x, 1.0f / 2.6f);
        case 6u: return spow(x, 1.0f / 1.961f);
        case 7u: { // BT2020
            const float a = 1.0992968268f, b = 0.0180539685f;
            float ax = fabs(x);
            float r = (ax < b) ? (4.5f * ax) : (a * pow(max(ax, 1e-12f), 0.45f) - (a - 1.0f));
            return (x < 0.0f) ? -r : r;
        }
        case 8u: return spow(x, 256.0f / 563.0f); // ADOBE_RGB
        case 9u: { // PROPHOTO_RGB
            const float et = 1.0f / 512.0f;
            float ax = fabs(x);
            float r = (ax < et) ? (16.0f * ax) : pow(max(ax, 1e-12f), 1.0f / 1.8f);
            return (x < 0.0f) ? -r : r;
        }
        case 10u: { // DAVINCI_INTERMEDIATE
            return (x <= 0.00262409f) ? (x * 10.44426855f) : ((log2(max(x + 0.0075f, 1e-12f)) + 7.0f) * 0.07329248f);
        }
        case 11u: { // ARRI_LOGC3
            return (x > 0.010591f) ? (0.247190f * log10(max(5.555556f * x + 0.052272f, 1e-12f)) + 0.385537f) : (5.367655f * x + 0.092809f);
        }
        case 12u: { // ARRI_LOGC4
            const float a = 2231.8263090676883f;
            const float b = 928.0f / 1023.0f;
            const float c = 95.0f / 1023.0f;
            const float s = (7.0f * log(2.0f) * exp2(7.0f - 14.0f * c / b)) / (a * b);
            const float t = (exp2(14.0f * (-c / b) + 6.0f) - 64.0f) / a;
            return (x >= t) ? (((log2(max(a * x + 64.0f, 1e-12f)) - 6.0f) / 14.0f) * b + c) : ((x - t) / s);
        }
        case 13u: { // SONY_SLOG3
            return (x >= 0.01125f)
                ? ((420.0f + log10(max((x + 0.01f) / 0.19f, 1e-12f)) * 261.5f) / 1023.0f)
                : ((x * (171.2102946929f - 95.0f) / 0.01125f + 95.0f) / 1023.0f);
        }
        case 14u: { // RED_LOG3G10
            float xs = x + 0.01f;
            return (xs < 0.0f) ? (xs * 15.1927f) : (0.224282f * log10(max(xs * 155.975327f + 1.0f, 1e-12f)));
        }
        case 15u: { // CANON_LOG2
            float xs = x / 0.9f;
            return (xs < 0.0f)
                ? (-0.24136077f * log10(max(-87.09937546f * xs + 1.0f, 1e-12f)) + 0.092864125f)
                : (0.24136077f * log10(max(87.09937546f * xs + 1.0f, 1e-12f)) + 0.092864125f);
        }
        case 16u: { // BMD_FILM_GEN5
            return (x < 0.005f) ? (8.2836059324f * x + 0.0924657534f) : (0.0869287607f * log(max(x + 0.0054940724f, 1e-12f)) + 0.5300133392f);
        }
        case 17u: { // APPLE_LOG
            const float r0 = -0.05641088f;
            if (x < r0) return 0.0f;
            if (x < 0.01f) return 47.28711236f * (x - r0) * (x - r0);
            return 0.08550479f * log2(max(x + 0.00964052f, 1e-12f)) + 0.69336945f;
        }
        case 18u: { // ACESCCT
            return (x <= 0.0078125f) ? (10.5402377417f * x + 0.0729055342f) : ((log2(max(x, 1e-12f)) + 9.72f) / 17.52f);
        }
        case 19u: // PQ_ST2084
        case 31u: { // PQ_ST2084_203
            const float m1 = 2610.0f / 16384.0f, m2 = 2523.0f / 32.0f;
            const float c1 = 3424.0f / 4096.0f, c2 = 2413.0f / 128.0f, c3 = 2392.0f / 128.0f;
            float ref_w = (tf_id == 31u) ? 203.0f : hdr_diffuse_nits;
            float L = max(x * (ref_w / 10000.0f), 0.0f);
            float Lm = pow(L, m1);
            return pow((c1 + c2 * Lm) / (1.0f + c3 * Lm), m2);
        }
        case 20u: { // HLG OETF
            const float a = 0.17883277f;
            const float b = 1.0f - 4.0f * a;
            const float c = 0.5f - a * log(4.0f * a);
            float e = max(x, 0.0f);
            return (e <= (1.0f / 12.0f)) ? sqrt(3.0f * e) : (a * log(max(12.0f * e - b, 1e-12f)) + c);
        }
        case 21u: { // ACESCC
            const float min_v = (-16.0f + 9.72f) / 17.52f;
            const float cut_lin = exp2(-15.0f);
            if (x <= 0.0f) return min_v;
            if (x < cut_lin) return (log2(max(exp2(-16.0f) + x * 0.5f, 1e-12f)) + 9.72f) / 17.52f;
            return (log2(max(x, 1e-12f)) + 9.72f) / 17.52f;
        }
        case 22u: { // SONY_SLOG1
            float xs = x / 0.9f;
            float s = (xs > 0.0f) ? (0.432699f * log10(max(xs + 0.037584f, 1e-12f)) + 0.646596f) : (5.0f * xs + 0.03000122285f);
            return sony_10bit_scale_s(s);
        }
        case 23u: { // SONY_SLOG2
            float xs = x / 0.9f;
            float s = (xs > 0.0f) ? (0.432699f * log10(max(155.0f * xs / 219.0f + 0.037584f, 1e-12f)) + 0.646596f) : (3.538812785f * xs + 0.03000122285f);
            return sony_10bit_scale_s(s);
        }
        case 24u: { // CANON_LOG
            float xs = x / 0.9f;
            return (xs < 0.0f)
                ? (-0.529136f * log10(max(-10.1596f * xs + 1.0f, 1e-12f)) + 0.0730597f)
                : (0.529136f * log10(max(10.1596f * xs + 1.0f, 1e-12f)) + 0.0730597f);
        }
        case 25u: { // CANON_LOG3
            float xs = x / 0.9f;
            if (xs < -0.014f) return -0.36726845f * log10(max(-14.98325f * xs + 1.0f, 1e-12f)) + 0.12783901f;
            if (xs <= 0.014f) return 1.9754798f * xs + 0.12512219f;
            return 0.36726845f * log10(max(14.98325f * xs + 1.0f, 1e-12f)) + 0.12240537f;
        }
        case 26u: { // PANASONIC_VLOG
            return (x < 0.01f) ? (5.6f * x + 0.125f) : (0.241514f * log10(max(x + 0.00873f, 1e-12f)) + 0.598206f);
        }
        case 27u: { // FUJI_FLOG
            return (x < 0.00089f) ? (8.735631f * x + 0.092864f) : (0.344676f * log10(max(0.555556f * x + 0.009468f, 1e-12f)) + 0.790453f);
        }
        case 28u: { // FUJI_FLOG2
            return (x < 0.000889f) ? (8.799461f * x + 0.092864f) : (0.245281f * log10(max(5.555556f * x + 0.064829f, 1e-12f)) + 0.384316f);
        }
        case 29u: { // NIKON_NLOG
            return (x < 0.328f)
                ? ((650.0f * pow(max(x + 0.0075f, 0.0f), 1.0f / 3.0f)) / 1023.0f)
                : ((150.0f * log(max(x, 1e-12f)) + 619.0f) / 1023.0f);
        }
        case 30u: { // CINEON
            const float gain = 1.01091766f;
            const float offset = 0.01091766f;
            return clamp((685.0f + 300.0f * log10(max((x + offset) / gain, 1e-12f))) / 1023.0f, 0.0f, 1.0f);
        }
        case 32u: { // STOPS (C-6)
            const float mg = 0.18f, span = 20.0f;
            const float x_cut = mg * 0.00390625f;
            const float y_cut = 0.1f;
            const float slope = 1.0f / (span * log(2.0f) * x_cut);
            return (x < x_cut) ? (slope * (x - x_cut) + y_cut) : (log2(max(x / mg, 1e-12f)) / span + 0.5f);
        }
        default: return x;
    }
}

// C-4 & C-5: 保留相机 Log / YCbCr 超白超黑动态范围，并在 HLG 路径执行 BT.2100 三通道系统 OOTF
inline float3 decode_input_vec(uint tf_id, float3 x_in, constant ColorTransformParams& p) {
    float3 e = float3(
        decode_tf_scalar(tf_id, x_in.r, p.hdr_diffuse_nits),
        decode_tf_scalar(tf_id, x_in.g, p.hdr_diffuse_nits),
        decode_tf_scalar(tf_id, x_in.b, p.hdr_diffuse_nits)
    );
    if (tf_id == 20u && p.inp_peak_nits > 0.0f) {
        float peak = max(p.inp_peak_nits, max(p.hdr_diffuse_nits, 100.0f));
        float gamma = 1.2f + 0.42f * log10(peak / 1000.0f);
        float ys = max(0.2627f * e.r + 0.6780f * e.g + 0.0593f * e.b, 0.0f);
        float gain = (ys > 1e-12f) ? pow(ys, gamma - 1.0f) : 0.0f;
        e = (e * gain) * (peak / max(p.hdr_diffuse_nits, 1e-3f));
    }
    return e;
}

inline float3 encode_target_vec(uint tf_id, float3 lin_dst, constant ColorTransformParams& p) {
    if (tf_id == 20u && p.hlg_peak_nits > 0.0f) {
        float peak = max(p.hlg_peak_nits, max(p.hdr_diffuse_nits, 100.0f));
        float gamma = 1.2f + 0.42f * log10(peak / 1000.0f);
        float inv_g = 1.0f / gamma;
        float3 d = max(lin_dst, 0.0f) * (p.hdr_diffuse_nits / peak);
        float yd = max(0.2627f * d.r + 0.6780f * d.g + 0.0593f * d.b, 0.0f);
        float gain = (yd > 1e-12f) ? pow(yd, inv_g - 1.0f) : 0.0f;
        float3 e_scene = d * gain;
        return float3(
            encode_tf_scalar(20u, e_scene.r, p.hdr_diffuse_nits),
            encode_tf_scalar(20u, e_scene.g, p.hdr_diffuse_nits),
            encode_tf_scalar(20u, e_scene.b, p.hdr_diffuse_nits)
        );
    }
    if (tf_id == 19u || tf_id == 31u) {
        lin_dst = max(lin_dst, 0.0f);
    }
    return float3(
        encode_tf_scalar(tf_id, lin_dst.r, p.hdr_diffuse_nits),
        encode_tf_scalar(tf_id, lin_dst.g, p.hdr_diffuse_nits),
        encode_tf_scalar(tf_id, lin_dst.b, p.hdr_diffuse_nits)
    );
}

inline float aces_roll_white_fwd_s(float val, float new_wht, float width) {
    float x0 = -1.0f, x1 = x0 + width, y0 = -new_wht, y1 = x1, m1 = width;
    float a = y0 - y1 + m1;
    float b = 2.0f * (y1 - y0) - m1;
    float c = y0;
    float t = (-val - x0) / width;
    if (t < 0.0f) return -(t * b + c);
    if (t > 1.0f) return val;
    return -((t * a + b) * t + c);
}

inline float soft_knee_s(float v, float knee, float ceil_v) {
    if (v <= knee) return v;
    float d = max(ceil_v - knee, 1e-6f);
    return knee + d * tanh(max(v - knee, 0.0f) / d);
}

inline float3 apply_rolloff_v(float3 v, uint mode) {
    if (mode == 1u) {
        return float3(
            aces_roll_white_fwd_s(v.r, 0.96f, 0.25f),
            aces_roll_white_fwd_s(v.g, 0.96f, 0.25f),
            aces_roll_white_fwd_s(v.b, 0.96f, 0.25f)
        );
    }
    if (mode == 2u) {
        return float3(
            soft_knee_s(v.r, 0.88f, 0.995f),
            soft_knee_s(v.g, 0.88f, 0.995f),
            soft_knee_s(v.b, 0.88f, 0.995f)
        );
    }
    return v;
}

inline float drt_fwd_s(float x, constant ColorTransformParams& p) {
    float xp = pow(max(x, 0.0f), p.drt_contrast);
    return (p.drt_c1 * xp) / max(p.drt_c2 * xp + p.drt_c3, 1e-12f);
}

inline float drt_inv_s(float y, constant ColorTransformParams& p) {
    float asym = p.drt_c1 / max(p.drt_c2, 1e-12f);
    float y_cap = min(p.drt_dst_max, asym * 0.99f);
    float ys = clamp(y, 0.0f, y_cap);
    float xp = (p.drt_c3 * ys) / max(p.drt_c1 - p.drt_c2 * ys, 1e-12f);
    return pow(max(xp, 0.0f), 1.0f / p.drt_contrast);
}

// C-3: 可逆保色相高光白点去饱和有理 DRT (与 color_mapping.py Citardauq 解析闭式完全一致)
inline float3 drt_rgb_fwd_v(float3 rgb, constant ColorTransformParams& p) {
    float alpha = clamp(p.drt_sat_preserve, 0.0f, 1.0f);
    float3 x_pos = max(rgb, 0.0f);
    float3 per_ch = float3(drt_fwd_s(x_pos.r, p), drt_fwd_s(x_pos.g, p), drt_fwd_s(x_pos.b, p));
    if (alpha <= 1e-7f) return per_ch;
    float3 xp = (fabs(p.drt_contrast - 1.0f) < 1e-6f) ? x_pos : pow(x_pos, p.drt_contrast);
    float m_u = max(xp.r, max(xp.g, xp.b));
    float m_y = drt_fwd_s(max(x_pos.r, max(x_pos.g, x_pos.b)), p);
    float nr = clamp(m_y / max(p.drt_dst_max, 1e-6f), 0.0f, 1.0f);
    float alpha_eff = alpha * (1.0f - 0.35f * nr * nr);
    float3 hp = (m_u > 1e-12f) ? (xp * (m_y / m_u)) : float3(0.0f);
    return mix(per_ch, hp, alpha_eff);
}

inline float3 drt_rgb_inv_v(float3 rgb_disp, constant ColorTransformParams& p) {
    float alpha = clamp(p.drt_sat_preserve, 0.0f, 1.0f);
    if (alpha <= 1e-7f) {
        return float3(drt_inv_s(rgb_disp.r, p), drt_inv_s(rgb_disp.g, p), drt_inv_s(rgb_disp.b, p));
    }
    float asym = p.drt_c1 / max(p.drt_c2, 1e-12f);
    float y_cap = min(p.drt_dst_max, asym * 0.99f);
    float3 y_safe = clamp(rgb_disp, 0.0f, y_cap);
    float m_y = max(y_safe.r, max(y_safe.g, y_safe.b));
    float m_x = drt_inv_s(m_y, p);
    float m_u = (fabs(p.drt_contrast - 1.0f) < 1e-6f) ? m_x : pow(max(m_x, 0.0f), p.drt_contrast);
    float nr = clamp(m_y / max(p.drt_dst_max, 1e-6f), 0.0f, 1.0f);
    float alpha_eff = alpha * (1.0f - 0.35f * nr * nr);
    float k = (m_u > 1e-12f) ? (alpha_eff * (m_y / m_u)) : 0.0f;
    float Aq = k * p.drt_c2;
    float3 Bq = (1.0f - alpha_eff) * p.drt_c1 + k * p.drt_c3 - y_safe * p.drt_c2;
    float3 Cq = y_safe * p.drt_c3;
    float3 disc = sqrt(max(Bq * Bq + 4.0f * Aq * Cq, 0.0f));
    float3 u = (2.0f * Cq) / max(Bq + disc, 1e-12f);
    return (fabs(p.drt_contrast - 1.0f) < 1e-6f) ? u : pow(max(u, 0.0f), 1.0f / p.drt_contrast);
}

inline float aces21_ts_fwd_s(float x, constant ColorTransformParams& p) {
    float xp = max(x, 0.0f);
    float f = p.aces2_m2 * pow(xp / (xp + p.aces2_s2), p.aces2_g);
    float h = (f * f) / max(f + p.aces2_t1, 1e-12f);
    return (h * 100.0f) / p.aces2_peak_nits;
}

inline float aces21_ts_inv_s(float y, constant ColorTransformParams& p) {
    float yc = clamp(y, 0.0f, 0.999999f);
    float h = (yc * p.aces2_peak_nits) / 100.0f;
    float f = 0.5f * (h + sqrt(max(h * h + 4.0f * p.aces2_t1 * h, 0.0f)));
    float r = pow(max(f / max(p.aces2_m2, 1e-12f), 0.0f), 1.0f / p.aces2_g);
    r = min(r, 1.0f - 1e-6f);
    return (p.aces2_s2 * r) / (1.0f - r);
}

inline float cam16_pa_fwd(float x) {
    const float FL = 0.793700528f;
    float ax = fabs(x);
    float t = pow(max(FL * ax * 0.01f, 0.0f), 0.42f);
    float y = (400.0f * t) / (t + 27.13f);
    return (x < 0.0f) ? -y : y;
}

inline float cam16_pa_inv(float y) {
    const float FL = 0.793700528f;
    float ay = min(fabs(y), 399.9999f);
    float t = (27.13f * ay) / max(400.0f - ay, 1e-6f);
    float ax = (100.0f / FL) * pow(max(t, 0.0f), 1.0f / 0.42f);
    return (y < 0.0f) ? -ax : ax;
}

inline float smooth_focal_m_lim_s(float J, float j_cusp, float m_cusp) {
    const float INV_MG = 0.879464142f;
    float j_pos = max(J, 0.0f);
    float j_ratio = clamp(j_pos / max(j_cusp, 1e-3f), 0.0f, 1.0f);
    float lower_env = m_cusp * pow(j_ratio, INV_MG);
    float upper_env = m_cusp * clamp((112.0f - j_pos) / max(112.0f - j_cusp, 1e-3f), 0.0f, 1.0f);
    float k_smooth = 0.06f * m_cusp;
    float diff = lower_env - upper_env;
    float smin_env = 0.5f * (lower_env + upper_env - sqrt(diff * diff + k_smooth * k_smooth) + k_smooth);
    return max(smin_env + 0.012f * m_cusp, 2.0f);
}

// P-1: 代数精确化简的 ACES 2.1 JMh 色域压缩 (M <= thr 原样早退 + A_out = A + 向量比例缩放)
inline float3 apply_aces21_jmh_gc(
    float3 rgb,
    device const float2* cusp_lut,
    constant ColorTransformParams& p)
{
    const float MG = 1.137056021f;
    const float AW = 39.488992027f;
    const float TWO_PI = 6.28318530718f;

    float scale = max(p.aces2_gc_scale, 1.0f);
    float3 rn = rgb / scale;
    float3 lms = float3(
        rn.r * p.cam_f00 + rn.g * p.cam_f01 + rn.b * p.cam_f02,
        rn.r * p.cam_f10 + rn.g * p.cam_f11 + rn.b * p.cam_f12,
        rn.r * p.cam_f20 + rn.g * p.cam_f21 + rn.b * p.cam_f22
    );
    float3 ra = float3(cam16_pa_fwd(lms.x), cam16_pa_fwd(lms.y), cam16_pa_fwd(lms.z));

    float A = 2.0f * ra.x + ra.y + 0.05f * ra.z;
    float a = ra.x - (12.0f / 11.0f) * ra.y + (1.0f / 11.0f) * ra.z;
    float b = (1.0f / 9.0f) * (ra.x + ra.y - 2.0f * ra.z);

    float M = 43.0f * length(float2(a, b));
    if (M <= 1.5f) return rgb;

    float J = 100.0f * (A < 0.0f ? -1.0f : 1.0f) * pow(max(fabs(A) / AW, 0.0f), MG);
    float h = atan2(b, a);
    if (h < 0.0f) h += TWO_PI;

    float pos = (h / TWO_PI) * 360.0f;
    uint i0 = uint(floor(pos)) % 360u;
    uint i1 = (i0 + 1u) % 360u;
    float2 cusp = mix(cusp_lut[i0], cusp_lut[i1], pos - floor(pos));
    float m_lim = smooth_focal_m_lim_s(J, cusp.x, cusp.y);

    const float thr_ratio = 0.78f;
    float thr = thr_ratio * m_lim;
    if (M <= thr) return rgb; // P-1: 色域安全区内直接原样返回！

    float d = max((1.0f - thr_ratio) * m_lim, 1e-4f);
    float t = max(M - thr, 0.0f);
    float m_out = thr + d * (t / (t + d));
    float ratio = m_out / max(M, 1e-12f);
    float a_out = a * ratio;
    float b_out = b * ratio;

    float3 ra_o = float3(
        0.327868852f * A + 0.321454027f * a_out + 0.205274412f * b_out,
        0.327868852f * A - 0.635067712f * a_out - 0.186029936f * b_out,
        0.327868852f * A - 0.156806842f * a_out - 4.490377762f * b_out
    );
    float3 lms_o = float3(cam16_pa_inv(ra_o.x), cam16_pa_inv(ra_o.y), cam16_pa_inv(ra_o.z));
    float3 rgb_o = float3(
        lms_o.x * p.cam_i00 + lms_o.y * p.cam_i01 + lms_o.z * p.cam_i02,
        lms_o.x * p.cam_i10 + lms_o.y * p.cam_i11 + lms_o.z * p.cam_i12,
        lms_o.x * p.cam_i20 + lms_o.y * p.cam_i21 + lms_o.z * p.cam_i22
    );
    return rgb_o * scale;
}

// C-2: 单遍 Hellwig CAM16 JMh 明度轴 SSTS 阶调与焦点色域压缩
inline float3 apply_aces21_jmh_single_pass(
    float3 rgb,
    bool inverse_to_scene,
    bool do_gamut_compress,
    device const float2* cusp_lut,
    constant ColorTransformParams& p)
{
    const float MG = 1.137056021f;
    const float AW = 39.488992027f;
    const float TWO_PI = 6.28318530718f;

    float3 lms = float3(
        rgb.r * p.cam_f00 + rgb.g * p.cam_f01 + rgb.b * p.cam_f02,
        rgb.r * p.cam_f10 + rgb.g * p.cam_f11 + rgb.b * p.cam_f12,
        rgb.r * p.cam_f20 + rgb.g * p.cam_f21 + rgb.b * p.cam_f22
    );
    float3 ra = float3(cam16_pa_fwd(lms.x), cam16_pa_fwd(lms.y), cam16_pa_fwd(lms.z));
    float A = 2.0f * ra.x + ra.y + 0.05f * ra.z;
    float a = ra.x - (12.0f / 11.0f) * ra.y + (1.0f / 11.0f) * ra.z;
    float b = (1.0f / 9.0f) * (ra.x + ra.y - 2.0f * ra.z);

    float A_out = 0.0f, a_out = 0.0f, b_out = 0.0f;
    if (!inverse_to_scene) {
        if (A > 0.0f) {
            float y_eq = cam16_pa_inv(A / 3.05f) * 0.01f;
            float y_disp = aces21_ts_fwd_s(y_eq, p);
            float A_disp = 3.05f * cam16_pa_fwd(100.0f * y_disp);
            float s_tm = (A > 1e-7f) ? (A_disp / A) : 1.0f;
            float a1 = a * s_tm, b1 = b * s_tm;
            if (do_gamut_compress) {
                float M = 43.0f * length(float2(a1, b1));
                if (M > 1.5f) {
                    float J_disp = 100.0f * pow(max(A_disp / AW, 0.0f), MG);
                    float h = atan2(b1, a1);
                    if (h < 0.0f) h += TWO_PI;
                    float pos = (h / TWO_PI) * 360.0f;
                    uint i0 = uint(floor(pos)) % 360u;
                    float2 cusp = mix(cusp_lut[i0], cusp_lut[(i0 + 1u) % 360u], pos - floor(pos));
                    float m_lim = smooth_focal_m_lim_s(J_disp, cusp.x, cusp.y);
                    float thr = 0.78f * m_lim;
                    if (M > thr) {
                        float d = max(0.22f * m_lim, 1e-4f);
                        float t = M - thr;
                        float ratio = (thr + d * (t / (t + d))) / max(M, 1e-12f);
                        a1 *= ratio;
                        b1 *= ratio;
                    }
                }
            }
            A_out = A_disp; a_out = a1; b_out = b1;
        }
    } else {
        if (A > 0.0f) {
            float a1 = a, b1 = b;
            if (do_gamut_compress) {
                float M = 43.0f * length(float2(a1, b1));
                if (M > 1.5f) {
                    float J_disp = 100.0f * pow(max(A / AW, 0.0f), MG);
                    float h = atan2(b1, a1);
                    if (h < 0.0f) h += TWO_PI;
                    float pos = (h / TWO_PI) * 360.0f;
                    uint i0 = uint(floor(pos)) % 360u;
                    float2 cusp = mix(cusp_lut[i0], cusp_lut[(i0 + 1u) % 360u], pos - floor(pos));
                    float m_lim = smooth_focal_m_lim_s(J_disp, cusp.x, cusp.y);
                    float thr = 0.78f * m_lim;
                    if (M > thr) {
                        float d = max(0.22f * m_lim, 1e-4f);
                        float t = M - thr;
                        float ratio = (thr + d * (t / (t + d))) / max(M, 1e-12f);
                        a1 *= ratio;
                        b1 *= ratio;
                    }
                }
            }
            float y_disp = cam16_pa_inv(A / 3.05f) * 0.01f;
            float y_scene = aces21_ts_inv_s(y_disp, p);
            float A_scene = 3.05f * cam16_pa_fwd(100.0f * y_scene);
            float s_inv = (A > 1e-7f) ? (A_scene / A) : 1.0f;
            A_out = A_scene; a_out = a1 * s_inv; b_out = b1 * s_inv;
        }
    }

    float3 ra_o = float3(
        0.327868852f * A_out + 0.321454027f * a_out + 0.205274412f * b_out,
        0.327868852f * A_out - 0.635067712f * a_out - 0.186029936f * b_out,
        0.327868852f * A_out - 0.156806842f * a_out - 4.490377762f * b_out
    );
    float3 lms_o = float3(cam16_pa_inv(ra_o.x), cam16_pa_inv(ra_o.y), cam16_pa_inv(ra_o.z));
    return float3(
        lms_o.x * p.cam_i00 + lms_o.y * p.cam_i01 + lms_o.z * p.cam_i02,
        lms_o.x * p.cam_i10 + lms_o.y * p.cam_i11 + lms_o.z * p.cam_i12,
        lms_o.x * p.cam_i20 + lms_o.y * p.cam_i21 + lms_o.z * p.cam_i22
    );
}

inline float3 apply_gc_v(
    float3 rgb,
    uint mode,
    device const float2* cusp_lut,
    constant ColorTransformParams& p)
{
    if (mode == 0u) return rgb;
    if (mode == 3u) return apply_aces21_jmh_gc(rgb, cusp_lut, p);
    float ach = max(rgb.r, max(rgb.g, rgb.b));
    if (fabs(ach) <= 1e-12f) return rgb;
    float3 dist = (ach - rgb) / ach;
    if (mode == 1u) { // ACES 1.3 RGC
        const float3 thr = float3(0.815f, 0.803f, 0.880f);
        const float3 lim = float3(1.147f, 1.264f, 1.312f);
        const float pwr = 1.2f;
        float3 dlt = lim - thr;
        float3 s = dlt / pow(pow((1.0f - thr) / dlt, -pwr) - 1.0f, 1.0f / pwr);
        float3 t = max(dist - thr, 0.0f) / s;
        float3 comp = thr + s * (t / pow(1.0f + pow(t, pwr), 1.0f / pwr));
        float3 out_d = select(comp, dist, dist < thr);
        return ach - out_d * ach;
    } else { // Generic C1 rational (knee=0.82, limit=1.0)
        const float k = 0.82f;
        const float d = 1.0f - k;
        float3 t = max(dist - k, 0.0f);
        float3 comp = k + d * (t / (t + d));
        float3 out_d = select(comp, dist, dist <= k);
        return ach - out_d * ach;
    }
}

inline void eval_color_pipeline_core(
    float3 x_in,
    uint dir_mode,
    uint in_tf,
    uint out_tf,
    uint roll_mode,
    uint gc_mode,
    uint tm_mode,
    constant ColorTransformParams& p,
    device const float2* cusp_lut,
    thread float3& lin_dst_out,
    thread float3& out_rgb_out)
{
    float3 lin_src = decode_input_vec(in_tf, x_in, p);
    float3 lin_dst;

    if (dir_mode == 0u) { // sdr_to_scene
        lin_src = apply_rolloff_v(lin_src, roll_mode);
        if (tm_mode == 1u) {
            float3 pre_dst = float3(
                lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
                lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
                lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
            );
            lin_dst = apply_aces21_jmh_single_pass(pre_dst, true, false, cusp_lut, p);
            lin_dst = apply_gc_v(lin_dst, gc_mode, cusp_lut, p);
        } else {
            float3 scene_src = drt_rgb_inv_v(lin_src, p);
            lin_dst = float3(
                scene_src.r * p.m00 + scene_src.g * p.m01 + scene_src.b * p.m02,
                scene_src.r * p.m10 + scene_src.g * p.m11 + scene_src.b * p.m12,
                scene_src.r * p.m20 + scene_src.g * p.m21 + scene_src.b * p.m22
            );
            lin_dst = apply_gc_v(lin_dst, gc_mode, cusp_lut, p);
        }
    } else if (dir_mode == 1u) { // sdr_to_sdr
        lin_src = apply_rolloff_v(lin_src, roll_mode);
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, gc_mode, cusp_lut, p);
    } else if (dir_mode == 2u) { // scene_to_sdr
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        if (tm_mode == 1u) {
            lin_dst = apply_aces21_jmh_single_pass(lin_dst, false, (gc_mode != 0u), cusp_lut, p);
        } else {
            lin_dst = apply_gc_v(lin_dst, gc_mode, cusp_lut, p);
            lin_dst = drt_rgb_fwd_v(lin_dst, p);
        }
        lin_dst = apply_rolloff_v(lin_dst, roll_mode);
    } else { // scene_to_scene
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, gc_mode, cusp_lut, p);
    }

    // C-4: 仅显示态 SDR 目标做 [0, 1] 钳制，相机 Log / 线性 / HDR 保留完整超白与负趾部
    if (dir_mode == 1u || dir_mode == 2u) {
        lin_dst = clamp(lin_dst, 0.0f, 1.0f);
    }

    lin_dst_out = lin_dst;
    out_rgb_out = encode_target_vec(out_tf, lin_dst, p);
}

inline void write_color_output_pixel(
    uint2 gid,
    uint idx,
    uint npix,
    float3 out_rgb,
    uint apply_dither,
    uint out_mode,
    constant ColorTransformParams& p,
    device const float* blue_tile,
    device ushort* u16_out,
    device float* f32_out)
{
    uint S = p.tile_size;
    uint ox1 = (p.frame_idx * 37u) % S;
    uint oy1 = (p.frame_idx * 23u) % S;
    uint ox2 = (ox1 + (S >> 1)) % S;
    uint oy2 = (oy1 + (S >> 1)) % S;

    if (out_mode == 2u) {
        // M-1: 4:4:4 TV-Range YCbCr 平面直出，仅在目标码字上施加一次蓝噪声 TPDF 抖动
        float3 rgb_c = clamp(out_rgb, 0.0f, 1.0f);
        float3 yuv = rgb_to_ycbcr_vec(rgb_c, p.out_ycbcr_matrix);
        uint shift = (p.dither_bits >= 8u) ? (p.dither_bits - 8u) : 2u;
        float scale_sh = float(1u << shift);
        float y_code  = 16.0f  * scale_sh + 219.0f * scale_sh * yuv.x;
        float cb_code = 128.0f * scale_sh + 224.0f * scale_sh * yuv.y;
        float cr_code = 128.0f * scale_sh + 224.0f * scale_sh * yuv.z;
        if (apply_dither != 0u) {
            float ny1  = blue_tile[((gid.y + oy1) % S) * S + ((gid.x + ox1) % S)];
            float ny2  = blue_tile[((gid.y + oy2) % S) * S + ((gid.x + ox2) % S)];
            float ncb1 = blue_tile[((gid.y + oy1 + 19u) % S) * S + ((gid.x + ox1 + 19u) % S)];
            float ncb2 = blue_tile[((gid.y + oy2 + 19u) % S) * S + ((gid.x + ox2 + 19u) % S)];
            float ncr1 = blue_tile[((gid.y + oy1 + 38u) % S) * S + ((gid.x + ox1 + 38u) % S)];
            float ncr2 = blue_tile[((gid.y + oy2 + 38u) % S) * S + ((gid.x + ox2 + 38u) % S)];
            y_code  += (ny1 - ny2);
            cb_code += (ncb1 - ncb2);
            cr_code += (ncr1 - ncr2);
        }
        float y_min = 16.0f * scale_sh, y_max = 235.0f * scale_sh;
        float c_min = 16.0f * scale_sh, c_max = 240.0f * scale_sh;
        u16_out[idx]               = ushort(clamp(rint(y_code),  y_min, y_max));
        u16_out[npix + idx]        = ushort(clamp(rint(cb_code), c_min, c_max));
        u16_out[2u * npix + idx]   = ushort(clamp(rint(cr_code), c_min, c_max));
        return;
    }

    if (apply_dither != 0u) {
        float L = float((1u << p.dither_bits) - 1u);
        for (uint c = 0u; c < 3u; ++c) {
            uint cs = c * 19u;
            float n1 = blue_tile[((gid.y + oy1 + cs) % S) * S + ((gid.x + ox1 + cs) % S)];
            float n2 = blue_tile[((gid.y + oy2 + cs) % S) * S + ((gid.x + ox2 + cs) % S)];
            out_rgb[c] = clamp(rint(out_rgb[c] * L + (n1 - n2)), 0.0f, L) / L;
        }
    }

    uint b = idx * 3u;
    if (out_mode == 0u) {
        float3 q = clamp(out_rgb, 0.0f, 1.0f) * 65535.0f;
        u16_out[b]      = ushort(rint(q.r));
        u16_out[b + 1u] = ushort(rint(q.g));
        u16_out[b + 2u] = ushort(rint(q.b));
    } else {
        f32_out[b]      = out_rgb.r;
        f32_out[b + 1u] = out_rgb.g;
        f32_out[b + 2u] = out_rgb.b;
    }
}

// P-2: 片上 Threadgroup 统计归约 (min_val, max_val, MaxCLL, MaxFALL，全部基于进 YCbCr 前 RGB)
inline void reduce_tg_frame_stats(
    bool valid,
    float3 lin_dst,
    float3 out_rgb,
    uint out_tf,
    float hdr_diffuse_nits,
    uint tid_linear,
    uint group_linear,
    threadgroup float4* s_stats,
    device float4* partial_stats)
{
    float p_min = 1e30f;
    float p_max = -1e30f;
    float p_cll = 0.0f;
    float p_fall = 0.0f;
    if (valid) {
        p_min = min(out_rgb.r, min(out_rgb.g, out_rgb.b));
        p_max = max(out_rgb.r, max(out_rgb.g, out_rgb.b));
        float nits_scale = (out_tf == 31u) ? 203.0f : hdr_diffuse_nits;
        float pix_nits = clamp(max(lin_dst.r, max(lin_dst.g, lin_dst.b)) * nits_scale, 0.0f, 10000.0f);
        p_cll = pix_nits;
        p_fall = pix_nits;
    }
    s_stats[tid_linear] = float4(p_min, p_max, p_cll, p_fall);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid_linear < stride) {
            float4 a = s_stats[tid_linear];
            float4 b = s_stats[tid_linear + stride];
            s_stats[tid_linear] = float4(min(a.x, b.x), max(a.y, b.y), max(a.z, b.z), a.w + b.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid_linear == 0u) {
        partial_stats[group_linear] = s_stats[0];
    }
}

kernel void finalize_frame_stats(
    device const float4* partial_stats [[buffer(0)]],
    device FrameStats* out_stats       [[buffer(1)]],
    constant uint& num_groups          [[buffer(2)]],
    constant uint& total_pixels        [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float4 s_red[256];
    float g_min = 1e30f;
    float g_max = -1e30f;
    float g_cll = 0.0f;
    float g_fall = 0.0f;
    for (uint i = tid; i < num_groups; i += 256u) {
        float4 v = partial_stats[i];
        g_min = min(g_min, v.x);
        g_max = max(g_max, v.y);
        g_cll = max(g_cll, v.z);
        g_fall += v.w;
    }
    s_red[tid] = float4(g_min, g_max, g_cll, g_fall);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint stride = 128u; stride > 0u; stride >>= 1u) {
        if (tid < stride) {
            float4 a = s_red[tid];
            float4 b = s_red[tid + stride];
            s_red[tid] = float4(min(a.x, b.x), max(a.y, b.y), max(a.z, b.z), a.w + b.w);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (tid == 0u) {
        float4 res = s_red[0];
        FrameStats fs;
        fs.min_val = (res.x > 1e20f) ? 0.0f : res.x;
        fs.max_val = (res.y < -1e20f) ? 0.0f : res.y;
        fs.max_cll_nits = res.z;
        fs.max_fall_nits = res.w / max(float(total_pixels), 1.0f);
        out_stats[0] = fs;
    }
}

constant uint kDirMode     [[function_constant(0)]];
constant uint kInputTF     [[function_constant(1)]];
constant uint kTargetTF    [[function_constant(2)]];
constant uint kRolloffMode [[function_constant(3)]];
constant uint kGamutComp   [[function_constant(4)]];
constant uint kApplyDither [[function_constant(5)]];
constant uint kOutputMode  [[function_constant(6)]];
constant uint kToneMapMode [[function_constant(7)]];

kernel void color_transform_dither_spec(
    device const float4* rgb_in      [[buffer(0)]],
    device const float* blue_tile    [[buffer(1)]],
    device ushort* u16_out           [[buffer(2)]],
    device float* f32_out            [[buffer(3)]],
    constant ColorTransformParams& p [[buffer(4)]],
    device const float2* cusp_lut    [[buffer(5)]],
    device float4* partial_stats     [[buffer(6)]],
    uint2 gid  [[thread_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float4 s_stats[256];
    bool valid = (gid.x < p.width && gid.y < p.height);
    float3 lin_dst = float3(0.0f);
    float3 out_rgb = float3(0.0f);

    if (valid) {
        uint idx = gid.y * p.width + gid.x;
        uint npix = p.width * p.height;
        eval_color_pipeline_core(
            rgb_in[idx].rgb,
            kDirMode, kInputTF, kTargetTF, kRolloffMode, kGamutComp, kToneMapMode,
            p, cusp_lut, lin_dst, out_rgb
        );
        write_color_output_pixel(
            gid, idx, npix, out_rgb, kApplyDither, kOutputMode,
            p, blue_tile, u16_out, f32_out
        );
    }

    uint groups_x = (p.width + 15u) / 16u;
    uint group_linear = tgid.y * groups_x + tgid.x;
    uint tid_linear = lid.y * 16u + lid.x;
    reduce_tg_frame_stats(
        valid, lin_dst, out_rgb, kTargetTF, p.hdr_diffuse_nits,
        tid_linear, group_linear, s_stats, partial_stats
    );
}

kernel void color_transform_dither(
    device const float4* rgb_in      [[buffer(0)]],
    device const float* blue_tile    [[buffer(1)]],
    device ushort* u16_out           [[buffer(2)]],
    device float* f32_out            [[buffer(3)]],
    constant ColorTransformParams& p [[buffer(4)]],
    device const float2* cusp_lut    [[buffer(5)]],
    device float4* partial_stats     [[buffer(6)]],
    uint2 gid  [[thread_position_in_grid]],
    uint2 lid  [[thread_position_in_threadgroup]],
    uint2 tgid [[threadgroup_position_in_grid]])
{
    threadgroup float4 s_stats[256];
    bool valid = (gid.x < p.width && gid.y < p.height);
    float3 lin_dst = float3(0.0f);
    float3 out_rgb = float3(0.0f);

    if (valid) {
        uint idx = gid.y * p.width + gid.x;
        uint npix = p.width * p.height;
        eval_color_pipeline_core(
            rgb_in[idx].rgb,
            p.direction_mode, p.input_tf, p.target_tf, p.rolloff_mode, p.gamut_compress, p.tone_map_mode,
            p, cusp_lut, lin_dst, out_rgb
        );
        write_color_output_pixel(
            gid, idx, npix, out_rgb, p.apply_dither, p.output_mode,
            p, blue_tile, u16_out, f32_out
        );
    }

    uint groups_x = (p.width + 15u) / 16u;
    uint group_linear = tgid.y * groups_x + tgid.x;
    uint tid_linear = lid.y * 16u + lid.x;
    reduce_tg_frame_stats(
        valid, lin_dst, out_rgb, p.target_tf, p.hdr_diffuse_nits,
        tid_linear, group_linear, s_stats, partial_stats
    );
}

