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
    uint slot_map[8];
};

struct ColorTransformParams {
    uint width;
    uint height;
    uint direction_mode;   // 0=sdr_to_scene, 1=sdr_to_sdr, 2=scene_to_sdr, 3=scene_to_scene
    uint input_tf;         // Transfer ID
    uint target_tf;        // Transfer ID
    uint rolloff_mode;     // 0=none, 1=aces_roll_white, 2=soft_knee
    uint gamut_compress;   // 0=none, 1=aces13, 2=rational, 3=aces21
    uint apply_dither;     // 0/1
    uint dither_bits;      // 10 or 12
    uint tile_size;        // 128
    uint frame_idx;
    uint output_mode;      // 0=uint16_rgb48, 1=float32_rgb
    uint tone_map_mode;    // 0=rational, 1=aces21
    float drt_c1;
    float drt_c2;
    float drt_c3;
    float drt_contrast;
    float hdr_diffuse_nits;
    float hlg_peak_scale;
    float inp_peak_scale;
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
// 3. 随机多半径对称四点去色带 (带暗部轮廓自适应保护)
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
    float4 cur = src[idx];
    float3 res = cur.rgb;
    uint r_u = uint(max(p.radius, 1));

    for (uint c = 0u; c < 3u; ++c) {
        uint h1 = pcg_hash(idx * 3u + c + p.seed * 2654435761u);
        uint h2 = pcg_hash(h1 ^ 0x9E3779B9u);
        int dx = int((h1 % r_u) + 1u);
        int dy = int((h2 % r_u) + 1u);
        dx = min(dx, min(x, W - 1 - x));
        dy = min(dy, min(y, H - 1 - y));

        float v = res[c];
        float p1 = src[uint(y + dy) * p.width + uint(x + dx)][c];
        float p2 = src[uint(y - dy) * p.width + uint(x - dx)][c];
        float p3 = src[uint(y - dy) * p.width + uint(x + dx)][c];
        float p4 = src[uint(y + dy) * p.width + uint(x - dx)][c];

        float avg = 0.25f * (p1 + p2 + p3 + p4);
        float max_diff = max(max(fabs(v - p1), fabs(v - p2)), max(fabs(v - p3), fabs(v - p4)));
        float eff_thr = p.threshold;
        if (p.shadow_protect != 0u) {
            eff_thr *= clamp(fabs(v) / 0.12f, 0.25f, 1.0f);
        }
        if (fabs(v - avg) < eff_thr && max_diff < 1.5f * eff_thr) {
            res[c] = avg;
        }
    }
    dst[idx] = float4(res, 0.0f);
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
    device float2* u_bi       [[buffer(0)]], // 2 * pW * pH
    device float4* p_dual_bi  [[buffer(1)]], // 2 * pW * pH
    constant FlowParams& fp   [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    if (gid.x >= fp.width || gid.y >= fp.height || gid.z >= 2u) return;
    uint pstride = fp.width * fp.height;
    uint idx = gid.z * pstride + gid.y * fp.width + gid.x;
    u_bi[idx] = float2(0.0f);
    p_dual_bi[idx] = float4(0.0f);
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
    device float4* grad_it_bi  [[buffer(4)]], // (Ix, Iy, It, g2)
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

// 零 Blit 多跳时域 NLM：直接通过 slot_map[k] 间接索引 GPU 环形池，消灭每帧 ~90MB 搬运！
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
    float3 ref = ring_yuv_pool[c_slot * stride + idx].xyz;

    float num_y = ref.x;
    float den_y = 1.0f;
    float2 num_uv = ref.yz;
    float den_uv = 1.0f;
    const float eps = 1e-6f;

    for (int dir = -1; dir <= 1; dir += 2) {
        float cx = float(gid.x);
        float cy = float(gid.y);
        float2 prev_v = float2(0.0f);
        uint step_idx = 0u;
        int t = int(tp.center_idx);
        while (t + dir >= 0 && t + dir < int(tp.num_frames)) {
            uint t_slot = tp.slot_map[uint(t)];
            device const float2* fl_base = (dir > 0)
                ? (ring_fwd_pool + t_slot * stride)
                : (ring_bwd_pool + t_slot * stride);
            float2 v = sample_bilinear_f2(fl_base, W, H, cx, cy);
            cx += v.x;
            cy += v.y;
            t += dir;
            step_idx += 1u;

            float accel = (step_idx > 1u) ? (length(v - prev_v) * tp.accel_penalty) : 0.0f;
            prev_v = v;

            uint nxt_slot = tp.slot_map[uint(t)];
            float3 samp = sample_bilinear_f4_xyz(ring_yuv_pool + nxt_slot * stride, W, H, cx, cy);
            float sad_y = fabs(samp.x - ref.x) + accel * 0.01f;
            float sad_uv = 0.5f * (fabs(samp.y - ref.y) + fabs(samp.z - ref.z)) + accel * 0.01f;

            float decay = pow(tp.temporal_decay, float(step_idx));
            float wy = decay * exp(-sad_y / (tp.luma_thr + eps));
            float wuv = decay * exp(-sad_uv / (tp.chroma_thr + eps));

            num_y += wy * samp.x;
            den_y += wy;
            num_uv += wuv * samp.yz;
            den_uv += wuv;
        }
    }

    float Y = num_y / den_y;
    float2 uv = num_uv / den_uv;
    rgb_out[idx] = float4(ycbcr_to_rgb_vec(Y, uv.x, uv.y, tp.ycbcr_matrix), 0.0f);
}

// =============================================================================
// 5. 融合色彩科学 Mega-Kernel (21 种 GPU 核心曲线 + 逆/正 DRT + 3x3 矩阵 + 色域压缩 + TPDF 蓝噪声)
// =============================================================================
inline float spow(float x, float p) {
    return (x < 0.0f ? -1.0f : 1.0f) * pow(fabs(x), p);
}

inline float decode_tf_scalar(uint tf_id, float y, float hdr_diffuse_nits, float hlg_scale) {
    switch (tf_id) {
        case 0u: return y; // LINEAR
        case 1u: { // REC709
            float ay = fabs(y);
            float r = (ay < 0.081f) ? (ay / 4.5f) : pow(max((ay + 0.099f) / 1.099f, 0.0f), 1.0f / 0.45f);
            return (y < 0.0f) ? -r : r;
        }
        case 2u: { // SRGB
            float ay = fabs(y);
            float r = (ay <= 0.04045f) ? (ay / 12.92f) : pow(max((ay + 0.055f) / 1.055f, 0.0f), 2.4f);
            return (y < 0.0f) ? -r : r;
        }
        case 3u: return spow(y, 2.2f);          // GAMMA_22
        case 4u: return spow(y, 2.4f);          // GAMMA_24
        case 5u: return spow(y, 2.6f);          // GAMMA_26
        case 6u: return spow(y, 1.961f);        // REC709_APPLE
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
            float r = (ay < 16.0f * et) ? (ay / 16.0f) : pow(ay, 1.8f);
            return (y < 0.0f) ? -r : r;
        }
        case 10u: { // DAVINCI_INTERMEDIATE
            return (y <= 0.02740668f) ? (y / 10.44426855f) : (exp2((y / 0.07329248f) - 7.0f) - 0.0075f);
        }
        case 11u: { // ARRI_LOGC3
            const float ecut = 5.367655f * 0.010591f + 0.092809f;
            return (y > ecut) ? ((pow(10.0f, (y - 0.385537f) / 0.247190f) - 0.052272f) / 5.555556f) : ((y - 0.092809f) / 5.367655f);
        }
        case 12u: { // ARRI_LOGC4
            const float a = 2231.8263090676883f;
            const float b = 928.0f / 1023.0f;
            const float c = 95.0f / 1023.0f;
            const float s = (7.0f * log(2.0f) * exp2(7.0f - 14.0f * c / b)) / (a * b);
            const float t = (exp2(14.0f * (-c / b) + 6.0f) - 64.0f) / a;
            return (y >= 0.0f) ? ((exp2(14.0f * ((y - c) / b) + 6.0f) - 64.0f) / a) : (y * s + t);
        }
        case 13u: { // SONY_SLOG3
            return (y >= 171.2102946929f / 1023.0f)
                ? (pow(10.0f, (y * 1023.0f - 420.0f) / 261.5f) * 0.19f - 0.01f)
                : ((y * 1023.0f - 95.0f) * 0.01125f / (171.2102946929f - 95.0f));
        }
        case 14u: { // RED_LOG3G10
            return (y < 0.0f) ? (y / 15.1927f - 0.01f) : ((pow(10.0f, y / 0.224282f) - 1.0f) / 155.975327f - 0.01f);
        }
        case 15u: { // CANON_LOG2
            float x = (y < 0.092864125f)
                ? (-(pow(10.0f, (0.092864125f - y) / 0.24136077f) - 1.0f) / 87.09937546f)
                : ((pow(10.0f, (y - 0.092864125f) / 0.24136077f) - 1.0f) / 87.09937546f);
            return x * 0.9f;
        }
        case 16u: { // BMD_FILM_GEN5
            const float lcut = 8.2836059324f * 0.005f + 0.0924657534f;
            return (y < lcut) ? ((y - 0.0924657534f) / 8.2836059324f) : (exp((y - 0.5300133392f) / 0.0869287607f) - 0.0054940724f);
        }
        case 17u: { // APPLE_LOG
            const float r0 = -0.05641088f, c = 47.28711236f;
            const float pt = c * (0.01f - r0) * (0.01f - r0);
            if (y < 0.0f) return r0;
            if (y < pt) return sqrt(max(y / c, 0.0f)) + r0;
            return exp2((y - 0.69336945f) / 0.08550479f) - 0.00964052f;
        }
        case 18u: { // ACESCCT
            return (y <= 0.15525114155f) ? ((y - 0.0729055342f) / 10.5402377417f) : exp2(y * 17.52f - 9.72f);
        }
        case 19u: { // PQ_ST2084
            const float m1 = 2610.0f / 16384.0f, m2 = 2523.0f / 32.0f;
            const float c1 = 3424.0f / 4096.0f, c2 = 2413.0f / 128.0f, c3 = 2392.0f / 128.0f;
            float N = clamp(y, 0.0f, 1.0f);
            float Np = pow(N, 1.0f / m2);
            float num = max(Np - c1, 0.0f);
            float den = max(c2 - c3 * Np, 1e-12f);
            return pow(num / den, 1.0f / m1) * (10000.0f / hdr_diffuse_nits);
        }
        case 20u: { // HLG
            const float a = 0.17883277f;
            const float b = 1.0f - 4.0f * a;
            const float c = 0.5f - a * log(4.0f * a);
            float ep = clamp(y, 0.0f, 1.0f);
            float e = (ep <= 0.5f) ? ((ep * ep) / 3.0f) : ((exp((ep - c) / a) + b) / 12.0f);
            return e * hlg_scale;
        }
        default: return y;
    }
}

inline float encode_tf_scalar(uint tf_id, float x, float hdr_diffuse_nits, float hlg_scale) {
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
        case 19u: { // PQ_ST2084
            const float m1 = 2610.0f / 16384.0f, m2 = 2523.0f / 32.0f;
            const float c1 = 3424.0f / 4096.0f, c2 = 2413.0f / 128.0f, c3 = 2392.0f / 128.0f;
            float L = max(x * (hdr_diffuse_nits / 10000.0f), 0.0f);
            float Lm = pow(L, m1);
            return pow((c1 + c2 * Lm) / (1.0f + c3 * Lm), m2);
        }
        case 20u: { // HLG
            const float a = 0.17883277f;
            const float b = 1.0f - 4.0f * a;
            const float c = 0.5f - a * log(4.0f * a);
            float e = clamp(x / hlg_scale, 0.0f, 1.0f);
            return (e <= (1.0f / 12.0f)) ? sqrt(3.0f * e) : (a * log(max(12.0f * e - b, 1e-12f)) + c);
        }
        default: return x;
    }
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
    float ys = clamp(y, 0.0f, asym - 1e-6f);
    float xp = (p.drt_c3 * ys) / max(p.drt_c1 - p.drt_c2 * ys, 1e-12f);
    return pow(max(xp, 0.0f), 1.0f / p.drt_contrast);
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

inline float3 apply_tm_fwd_v(float3 v, uint tm_mode, constant ColorTransformParams& p) {
    if (tm_mode == 1u) {
        return float3(aces21_ts_fwd_s(v.r, p), aces21_ts_fwd_s(v.g, p), aces21_ts_fwd_s(v.b, p));
    }
    return float3(drt_fwd_s(v.r, p), drt_fwd_s(v.g, p), drt_fwd_s(v.b, p));
}

inline float3 apply_tm_inv_v(float3 v, uint tm_mode, constant ColorTransformParams& p) {
    if (tm_mode == 1u) {
        return float3(aces21_ts_inv_s(v.r, p), aces21_ts_inv_s(v.g, p), aces21_ts_inv_s(v.b, p));
    }
    return float3(drt_inv_s(v.r, p), drt_inv_s(v.g, p), drt_inv_s(v.b, p));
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

    float J = 100.0f * (A < 0.0f ? -1.0f : 1.0f) * pow(max(fabs(A) / AW, 0.0f), MG);
    float M = 43.0f * length(float2(a, b));
    float h = atan2(b, a);
    if (h < 0.0f) h += TWO_PI;

    float pos = (h / TWO_PI) * 360.0f;
    uint i0 = uint(floor(pos)) % 360u;
    uint i1 = (i0 + 1u) % 360u;
    float frac = pos - floor(pos);
    float2 cusp = mix(cusp_lut[i0], cusp_lut[i1], frac);
    float j_cusp = cusp.x;
    float m_cusp = cusp.y;

    float j_pos = max(J, 0.0f);
    float lower_env = m_cusp * clamp(j_pos / max(j_cusp, 1e-3f), 0.0f, 1.0f);
    float upper_env = m_cusp * clamp((100.0f - j_pos) / max(100.0f - j_cusp, 1e-3f), 0.0f, 1.0f);
    float env = (j_pos <= j_cusp) ? lower_env : upper_env;
    float m_lim = max(env + 0.012f * m_cusp, 2.0f);

    const float thr_ratio = 0.78f;
    float thr = thr_ratio * m_lim;
    float d = max((1.0f - thr_ratio) * m_lim, 1e-4f);
    float t = max(M - thr, 0.0f);
    float m_out = (M <= thr) ? M : (thr + d * (t / (t + d)));

    float A_out = AW * (J < 0.0f ? -1.0f : 1.0f) * pow(max(fabs(J) * 0.01f, 0.0f), 1.0f / MG);
    float r_out = m_out / 43.0f;
    float a_out = r_out * cos(h);
    float b_out = r_out * sin(h);

    float3 ra_o = float3(
        0.327868852f * A_out + 0.321454027f * a_out + 0.205274412f * b_out,
        0.327868852f * A_out - 0.635067712f * a_out - 0.186029936f * b_out,
        0.327868852f * A_out - 0.156806842f * a_out - 4.490377762f * b_out
    );
    float3 lms_o = float3(cam16_pa_inv(ra_o.x), cam16_pa_inv(ra_o.y), cam16_pa_inv(ra_o.z));
    float3 rgb_o = float3(
        lms_o.x * p.cam_i00 + lms_o.y * p.cam_i01 + lms_o.z * p.cam_i02,
        lms_o.x * p.cam_i10 + lms_o.y * p.cam_i11 + lms_o.z * p.cam_i12,
        lms_o.x * p.cam_i20 + lms_o.y * p.cam_i21 + lms_o.z * p.cam_i22
    );
    return rgb_o * scale;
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

constant uint kDirMode     [[function_constant(0)]];
constant uint kInputTF     [[function_constant(1)]];
constant uint kTargetTF    [[function_constant(2)]];
constant uint kRolloffMode [[function_constant(3)]];
constant uint kGamutComp   [[function_constant(4)]];
constant uint kApplyDither [[function_constant(5)]];
constant uint kOutputMode  [[function_constant(6)]];
constant uint kToneMapMode [[function_constant(7)]];

kernel void color_transform_dither_spec(
    device const float4* rgb_in   [[buffer(0)]],
    device const float* blue_tile [[buffer(1)]],
    device ushort* u16_out        [[buffer(2)]],
    device float* f32_out         [[buffer(3)]],
    constant ColorTransformParams& p [[buffer(4)]],
    device const float2* cusp_lut [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float3 x_in = rgb_in[idx].rgb;
    if (kInputTF != 0u) x_in = clamp(x_in, 0.0f, 1.0f);

    float3 lin_src = float3(
        decode_tf_scalar(kInputTF, x_in.r, p.hdr_diffuse_nits, p.inp_peak_scale),
        decode_tf_scalar(kInputTF, x_in.g, p.hdr_diffuse_nits, p.inp_peak_scale),
        decode_tf_scalar(kInputTF, x_in.b, p.hdr_diffuse_nits, p.inp_peak_scale)
    );

    float3 lin_dst;
    if (kDirMode == 0u) {
        lin_src = apply_rolloff_v(lin_src, kRolloffMode);
        float3 scene_src = apply_tm_inv_v(lin_src, kToneMapMode, p);
        lin_dst = float3(
            scene_src.r * p.m00 + scene_src.g * p.m01 + scene_src.b * p.m02,
            scene_src.r * p.m10 + scene_src.g * p.m11 + scene_src.b * p.m12,
            scene_src.r * p.m20 + scene_src.g * p.m21 + scene_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, kGamutComp, cusp_lut, p);
    } else if (kDirMode == 1u) {
        lin_src = apply_rolloff_v(lin_src, kRolloffMode);
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, kGamutComp, cusp_lut, p);
    } else if (kDirMode == 2u) {
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, kGamutComp, cusp_lut, p);
        lin_dst = apply_tm_fwd_v(lin_dst, kToneMapMode, p);
        lin_dst = apply_rolloff_v(lin_dst, kRolloffMode);
    } else {
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, kGamutComp, cusp_lut, p);
    }

    if (kDirMode == 1u || kDirMode == 2u) {
        lin_dst = clamp(lin_dst, 0.0f, 1.0f);
    }
    if (kTargetTF == 19u) {
        lin_dst = max(lin_dst, 0.0f);
    }

    float3 out_rgb = float3(
        encode_tf_scalar(kTargetTF, lin_dst.r, p.hdr_diffuse_nits, p.hlg_peak_scale),
        encode_tf_scalar(kTargetTF, lin_dst.g, p.hdr_diffuse_nits, p.hlg_peak_scale),
        encode_tf_scalar(kTargetTF, lin_dst.b, p.hdr_diffuse_nits, p.hlg_peak_scale)
    );

    if (kApplyDither != 0u) {
        uint S = p.tile_size;
        uint ox1 = (p.frame_idx * 37u) % S;
        uint oy1 = (p.frame_idx * 23u) % S;
        uint ox2 = (ox1 + (S >> 1)) % S;
        uint oy2 = (oy1 + (S >> 1)) % S;
        float L = float((1u << p.dither_bits) - 1u);
        for (uint c = 0u; c < 3u; ++c) {
            uint cs = c * 19u;
            float n1 = blue_tile[((gid.y + oy1 + cs) % S) * S + ((gid.x + ox1 + cs) % S)];
            float n2 = blue_tile[((gid.y + oy2 + cs) % S) * S + ((gid.x + ox2 + cs) % S)];
            out_rgb[c] = clamp(rint(out_rgb[c] * L + (n1 - n2)), 0.0f, L) / L;
        }
    }

    uint b = idx * 3u;
    if (kOutputMode == 0u) {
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

kernel void color_transform_dither(
    device const float4* rgb_in   [[buffer(0)]],
    device const float* blue_tile [[buffer(1)]],
    device ushort* u16_out        [[buffer(2)]],
    device float* f32_out         [[buffer(3)]],
    constant ColorTransformParams& p [[buffer(4)]],
    device const float2* cusp_lut [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    if (gid.x >= p.width || gid.y >= p.height) return;
    uint idx = gid.y * p.width + gid.x;
    float3 x_in = rgb_in[idx].rgb;
    if (p.input_tf != 0u) x_in = clamp(x_in, 0.0f, 1.0f);

    float3 lin_src = float3(
        decode_tf_scalar(p.input_tf, x_in.r, p.hdr_diffuse_nits, p.inp_peak_scale),
        decode_tf_scalar(p.input_tf, x_in.g, p.hdr_diffuse_nits, p.inp_peak_scale),
        decode_tf_scalar(p.input_tf, x_in.b, p.hdr_diffuse_nits, p.inp_peak_scale)
    );

    float3 lin_dst;
    if (p.direction_mode == 0u) { // sdr_to_scene
        lin_src = apply_rolloff_v(lin_src, p.rolloff_mode);
        float3 scene_src = apply_tm_inv_v(lin_src, p.tone_map_mode, p);
        lin_dst = float3(
            scene_src.r * p.m00 + scene_src.g * p.m01 + scene_src.b * p.m02,
            scene_src.r * p.m10 + scene_src.g * p.m11 + scene_src.b * p.m12,
            scene_src.r * p.m20 + scene_src.g * p.m21 + scene_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, p.gamut_compress, cusp_lut, p);
    } else if (p.direction_mode == 1u) { // sdr_to_sdr
        lin_src = apply_rolloff_v(lin_src, p.rolloff_mode);
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, p.gamut_compress, cusp_lut, p);
    } else if (p.direction_mode == 2u) { // scene_to_sdr
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, p.gamut_compress, cusp_lut, p);
        lin_dst = apply_tm_fwd_v(lin_dst, p.tone_map_mode, p);
        lin_dst = apply_rolloff_v(lin_dst, p.rolloff_mode);
    } else { // scene_to_scene
        lin_dst = float3(
            lin_src.r * p.m00 + lin_src.g * p.m01 + lin_src.b * p.m02,
            lin_src.r * p.m10 + lin_src.g * p.m11 + lin_src.b * p.m12,
            lin_src.r * p.m20 + lin_src.g * p.m21 + lin_src.b * p.m22
        );
        lin_dst = apply_gc_v(lin_dst, p.gamut_compress, cusp_lut, p);
    }

    if (p.direction_mode == 1u || p.direction_mode == 2u) {
        lin_dst = clamp(lin_dst, 0.0f, 1.0f);
    }
    if (p.target_tf == 19u) {
        lin_dst = max(lin_dst, 0.0f);
    }

    float3 out_rgb = float3(
        encode_tf_scalar(p.target_tf, lin_dst.r, p.hdr_diffuse_nits, p.hlg_peak_scale),
        encode_tf_scalar(p.target_tf, lin_dst.g, p.hdr_diffuse_nits, p.hlg_peak_scale),
        encode_tf_scalar(p.target_tf, lin_dst.b, p.hdr_diffuse_nits, p.hlg_peak_scale)
    );

    if (p.apply_dither != 0u) {
        uint S = p.tile_size;
        uint ox1 = (p.frame_idx * 37u) % S;
        uint oy1 = (p.frame_idx * 23u) % S;
        uint ox2 = (ox1 + (S >> 1)) % S;
        uint oy2 = (oy1 + (S >> 1)) % S;
        float L = float((1u << p.dither_bits) - 1u);
        for (uint c = 0u; c < 3u; ++c) {
            uint cs = c * 19u;
            float n1 = blue_tile[((gid.y + oy1 + cs) % S) * S + ((gid.x + ox1 + cs) % S)];
            float n2 = blue_tile[((gid.y + oy2 + cs) % S) * S + ((gid.x + ox2 + cs) % S)];
            out_rgb[c] = clamp(rint(out_rgb[c] * L + (n1 - n2)), 0.0f, L) / L;
        }
    }

    uint b = idx * 3u;
    if (p.output_mode == 0u) {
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
