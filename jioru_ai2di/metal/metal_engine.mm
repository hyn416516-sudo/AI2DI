#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

struct UnpackParams {
    uint32_t width;
    uint32_t height;
    uint32_t cw;
    uint32_t ch;
    uint32_t bit_depth;
    uint32_t full_range;
};

struct BoxParams {
    uint32_t width;
    uint32_t height;
    int32_t radius;
    float eps;
    float delta;
    float norm_factor;
    uint32_t use_wgif;
    uint32_t ycbcr_matrix;
};

struct DebandParams {
    uint32_t width;
    uint32_t height;
    int32_t radius;
    float threshold;
    uint32_t seed;
    uint32_t shadow_protect;
};

struct FlowParams {
    uint32_t width;
    uint32_t height;
    float lam;
    float theta;
    float tau;
    float scale_x;
    float scale_y;
    uint32_t dst_width;
    uint32_t dst_height;
};

struct TemporalParams {
    uint32_t width;
    uint32_t height;
    uint32_t num_frames;
    uint32_t center_idx;
    float luma_thr;
    float chroma_thr;
    float temporal_decay;
    float accel_penalty;
    uint32_t ycbcr_matrix;
    uint32_t shadow_protect;
    uint32_t slot_map[8];
};

struct Bm3dParams {
    uint32_t width;
    uint32_t height;
    float sigma;
    uint32_t ycbcr_matrix;
    uint32_t highlight_protect;
};

struct HighlightRecParams {
    uint32_t width;
    uint32_t height;
    float clip_thr;
    float strength;
};

struct ColorTransformParams {
    uint32_t width;
    uint32_t height;
    uint32_t direction_mode;
    uint32_t input_tf;
    uint32_t target_tf;
    uint32_t rolloff_mode;
    uint32_t gamut_compress;
    uint32_t apply_dither;
    uint32_t dither_bits;
    uint32_t tile_size;
    uint32_t frame_idx;
    uint32_t output_mode;
    uint32_t tone_map_mode;
    uint32_t out_ycbcr_matrix;
    float drt_c1;
    float drt_c2;
    float drt_c3;
    float drt_contrast;
    float drt_sat_preserve;
    float drt_dst_max;
    float hdr_diffuse_nits;
    float hlg_peak_nits;
    float inp_peak_nits;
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
static_assert(sizeof(ColorTransformParams) == 224, "ColorTransformParams layout mismatch");

struct FrameStats {
    float min_val;
    float max_val;
    float max_cll_nits;
    float max_fall_nits;
};
static_assert(sizeof(FrameStats) == 16, "FrameStats layout mismatch");

static inline void dispatch_2d(id<MTLComputeCommandEncoder> enc,
                               id<MTLComputePipelineState> pso,
                               uint32_t w, uint32_t h) {
    [enc setComputePipelineState:pso];
    MTLSize tg = MTLSizeMake(16, 16, 1);
    MTLSize grid = MTLSizeMake(w, h, 1);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

static inline void dispatch_2d_tg(id<MTLComputeCommandEncoder> enc,
                                  id<MTLComputePipelineState> pso,
                                  uint32_t w, uint32_t h) {
    [enc setComputePipelineState:pso];
    MTLSize tg = MTLSizeMake(16, 16, 1);
    MTLSize groups = MTLSizeMake((w + 15u) / 16u, (h + 15u) / 16u, 1);
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:tg];
}

static inline void dispatch_3d(id<MTLComputeCommandEncoder> enc,
                               id<MTLComputePipelineState> pso,
                               uint32_t w, uint32_t h, uint32_t d) {
    [enc setComputePipelineState:pso];
    MTLSize tg = MTLSizeMake(16, 16, 1);
    MTLSize grid = MTLSizeMake(w, h, d);
    [enc dispatchThreads:grid threadsPerThreadgroup:tg];
}

struct JioruMetalContext {
    id<MTLDevice> device = nil;
    id<MTLCommandQueue> queue = nil;
    id<MTLLibrary> library = nil;

    // Pipelines
    id<MTLComputePipelineState> pso_unpack_u8 = nil;
    id<MTLComputePipelineState> pso_unpack_u16 = nil;
    id<MTLComputePipelineState> pso_box_h_f4 = nil;
    id<MTLComputePipelineState> pso_box_v_f4 = nil;
    id<MTLComputePipelineState> pso_box_h_f2 = nil;
    id<MTLComputePipelineState> pso_box_v_f2 = nil;
    id<MTLComputePipelineState> pso_box_2d_f4_tg = nil;
    id<MTLComputePipelineState> pso_box_2d_f2_tg = nil;
    id<MTLComputePipelineState> pso_wgif_box_finish_tg = nil;
    id<MTLComputePipelineState> pso_var_reduce_f4 = nil;
    id<MTLComputePipelineState> pso_finalize_norm = nil;
    id<MTLComputePipelineState> pso_wgif_ab_f4 = nil;
    id<MTLComputePipelineState> pso_wgif_finish_f4 = nil;
    id<MTLComputePipelineState> pso_yuv_direct_f4 = nil;
    id<MTLComputePipelineState> pso_guided_rgb = nil;
    id<MTLComputePipelineState> pso_rgb16_to_f4 = nil;
    id<MTLComputePipelineState> pso_deband = nil;
    id<MTLComputePipelineState> pso_cbm3d = nil;
    id<MTLComputePipelineState> pso_highlight_rec = nil;
    id<MTLComputePipelineState> pso_rgb_to_yuv = nil;
    id<MTLComputePipelineState> pso_downsample_luma = nil;
    id<MTLComputePipelineState> pso_tvl1_bi_zero = nil;
    id<MTLComputePipelineState> pso_tvl1_bi_pyr_up = nil;
    id<MTLComputePipelineState> pso_tvl1_bi_warp = nil;
    id<MTLComputePipelineState> pso_tvl1_bi_grads = nil;
    id<MTLComputePipelineState> pso_tvl1_bi_primal = nil;
    id<MTLComputePipelineState> pso_tvl1_bi_dual = nil;
    id<MTLComputePipelineState> pso_upscale_bi_flow = nil;
    id<MTLComputePipelineState> pso_temporal_nlm = nil;
    id<MTLComputePipelineState> pso_color_dither = nil;
    id<MTLComputePipelineState> pso_finalize_frame_stats = nil;

    uint32_t width = 0;
    uint32_t height = 0;
    uint32_t cw = 0;
    uint32_t ch = 0;
    uint32_t proxy_w = 0;
    uint32_t proxy_h = 0;
    uint32_t num_reduce_groups = 0;
    uint32_t num_color_groups = 0;
    uint32_t max_window = 3;
    uint32_t tile_size = 128;

    // Shared host-visible I/O buffers (P-3: 支持 Python memoryview 直接零拷贝写入)
    std::vector<id<MTLBuffer>> ring_y_raw;
    std::vector<id<MTLBuffer>> ring_cb_raw;
    std::vector<id<MTLBuffer>> ring_cr_raw;
    std::vector<id<MTLBuffer>> ring_rgb16_raw;
    id<MTLBuffer> buf_blue_tile = nil;
    id<MTLBuffer> buf_cusp_lut = nil; // 360 * float2 ACES 2.1 JMh Cusp LUT
    id<MTLBuffer> buf_out_u16 = nil;
    id<MTLBuffer> buf_out_f32 = nil;
    id<MTLBuffer> buf_out_u16_b = nil;
    id<MTLBuffer> buf_out_f32_b = nil;
    id<MTLBuffer> buf_frame_stats[2] = {nil, nil};
    id<MTLCommandBuffer> inflight_cb[2] = {nil, nil};
    uint32_t inflight_mode[2] = {0, 0};

    std::unordered_map<uint64_t, id<MTLComputePipelineState>> spec_color_cache;

    // R-3: 主画质与 WGIF 统计中间缓冲严格锁定为 float32 (float4)，严禁降级为 half (FP16)
    id<MTLBuffer> buf_stats_in = nil;   // float4(Y, Y*Y, Cb, Cr) - float32
    id<MTLBuffer> buf_ip_in = nil;      // float2(Y*Cb, Y*Cr) - float32
    id<MTLBuffer> buf_tmp_f4 = nil;     // float4 scratch - float32
    id<MTLBuffer> buf_mean_stats = nil; // float4(mean_I, mean_II, mean_Cb, mean_Cr)
    id<MTLBuffer> buf_tmp_f2 = nil;     // float2 scratch
    id<MTLBuffer> buf_mean_ip = nil;    // float2(mean_ICb, mean_ICr)
    id<MTLBuffer> buf_var_I = nil;      // float
    id<MTLBuffer> buf_partial_sums = nil;
    id<MTLBuffer> buf_norm_factor = nil;
    id<MTLBuffer> buf_ab_f4 = nil;      // float4(a_cb, b_cb, a_cr, b_cr)
    id<MTLBuffer> buf_mab_f4 = nil;     // float4(ma_cb, mb_cb, ma_cr, mb_cr)
    id<MTLBuffer> buf_color_partial_stats = nil; // float4 per 16x16 group (P-2)

    id<MTLBuffer> buf_rgb_a = nil;      // float4 - float32 (R-3)
    id<MTLBuffer> buf_rgb_b = nil;      // float4 - float32 (R-3)

    // Zero-blit contiguous GPU-private ring pools for deflicker
    id<MTLBuffer> buf_ring_yuv_pool = nil; // max_window * npix * float4
    id<MTLBuffer> buf_ring_fwd_pool = nil; // max_window * npix * float2
    id<MTLBuffer> buf_ring_bwd_pool = nil; // max_window * npix * float2

    // Bidirectional 3-level pyramid TV-L1 proxy scratch buffers (2 * proxy_w * proxy_h)
    id<MTLBuffer> buf_luma0 = nil;
    id<MTLBuffer> buf_luma1 = nil;
    id<MTLBuffer> buf_i1w_bi = nil;
    id<MTLBuffer> buf_grad_it_bi = nil;
    id<MTLBuffer> buf_flow_u_bi = nil;
    id<MTLBuffer> buf_flow_u_bi_alt = nil;
    id<MTLBuffer> buf_flow_p_bi = nil;

    std::string last_error;

    id<MTLComputePipelineState> make_pso(NSString* name) {
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:name];
        if (!fn) {
            last_error = std::string("Missing Metal kernel: ") + name.UTF8String;
            return nil;
        }
        id<MTLComputePipelineState> pso = [device newComputePipelineStateWithFunction:fn error:&err];
        if (!pso) {
            last_error = std::string("PSO error for ") + name.UTF8String + ": " +
                         (err ? err.localizedDescription.UTF8String : "unknown");
            return nil;
        }
        return pso;
    }

    void encode_box_f4(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> src, id<MTLBuffer> tmp, id<MTLBuffer> dst,
                       const BoxParams& bp) {
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:tmp offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_2d(enc, pso_box_h_f4, width, height);

        [enc setBuffer:tmp offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_2d(enc, pso_box_v_f4, width, height);
    }

    void encode_box_f2(id<MTLComputeCommandEncoder> enc,
                       id<MTLBuffer> src, id<MTLBuffer> tmp, id<MTLBuffer> dst,
                       const BoxParams& bp) {
        [enc setBuffer:src offset:0 atIndex:0];
        [enc setBuffer:tmp offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_2d(enc, pso_box_h_f2, width, height);

        [enc setBuffer:tmp offset:0 atIndex:0];
        [enc setBuffer:dst offset:0 atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_2d(enc, pso_box_v_f2, width, height);
    }

    void encode_wgif_and_rgb(id<MTLComputeCommandEncoder> enc,
                             uint32_t chroma_mode,
                             int32_t radius, float eps, uint32_t ycbcr_matrix) {
        BoxParams bp{};
        bp.width = width;
        bp.height = height;
        bp.radius = radius;
        bp.eps = eps;
        bp.delta = 1e-6f;
        bp.norm_factor = 1.0f;
        bp.use_wgif = (chroma_mode == 0u) ? 1u : 0u;
        bp.ycbcr_matrix = ycbcr_matrix;

        if (chroma_mode == 2u) {
            [enc setBuffer:buf_stats_in offset:0 atIndex:0];
            [enc setBuffer:buf_rgb_a offset:0 atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_2d(enc, pso_yuv_direct_f4, width, height);
            return;
        }
        if (chroma_mode == 3u) { // V-5: guided_rgb 3x3 彩色协方差引导
            [enc setBuffer:buf_stats_in offset:0 atIndex:0];
            [enc setBuffer:buf_rgb_a offset:0 atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_2d(enc, pso_guided_rgb, width, height);
            return;
        }

        if (radius >= 0 && radius <= 4) {
            [enc setBuffer:buf_stats_in offset:0 atIndex:0];
            [enc setBuffer:buf_mean_stats offset:0 atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_2d_tg(enc, pso_box_2d_f4_tg, width, height);

            [enc setBuffer:buf_ip_in offset:0 atIndex:0];
            [enc setBuffer:buf_mean_ip offset:0 atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_2d_tg(enc, pso_box_2d_f2_tg, width, height);
        } else {
            encode_box_f4(enc, buf_stats_in, buf_tmp_f4, buf_mean_stats, bp);
            encode_box_f2(enc, buf_ip_in, buf_tmp_f2, buf_mean_ip, bp);
        }

        [enc setComputePipelineState:pso_var_reduce_f4];
        [enc setBuffer:buf_mean_stats offset:0 atIndex:0];
        [enc setBuffer:buf_var_I offset:0 atIndex:1];
        [enc setBuffer:buf_partial_sums offset:0 atIndex:2];
        [enc setBytes:&bp length:sizeof(bp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(num_reduce_groups, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        uint32_t total_px = width * height;
        [enc setComputePipelineState:pso_finalize_norm];
        [enc setBuffer:buf_partial_sums offset:0 atIndex:0];
        [enc setBuffer:buf_norm_factor offset:0 atIndex:1];
        [enc setBytes:&num_reduce_groups length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&total_px length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

        [enc setBuffer:buf_mean_stats offset:0 atIndex:0];
        [enc setBuffer:buf_mean_ip offset:0 atIndex:1];
        [enc setBuffer:buf_var_I offset:0 atIndex:2];
        [enc setBuffer:buf_norm_factor offset:0 atIndex:3];
        [enc setBuffer:buf_ab_f4 offset:0 atIndex:4];
        [enc setBytes:&bp length:sizeof(bp) atIndex:5];
        dispatch_2d(enc, pso_wgif_ab_f4, width, height);

        if (radius >= 0 && radius <= 4) {
            [enc setBuffer:buf_ab_f4 offset:0 atIndex:0];
            [enc setBuffer:buf_stats_in offset:0 atIndex:1];
            [enc setBuffer:buf_rgb_a offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            dispatch_2d_tg(enc, pso_wgif_box_finish_tg, width, height);
        } else {
            encode_box_f4(enc, buf_ab_f4, buf_tmp_f4, buf_mab_f4, bp);
            [enc setBuffer:buf_stats_in offset:0 atIndex:0];
            [enc setBuffer:buf_mab_f4 offset:0 atIndex:1];
            [enc setBuffer:buf_rgb_a offset:0 atIndex:2];
            [enc setBytes:&bp length:sizeof(bp) atIndex:3];
            dispatch_2d(enc, pso_wgif_finish_f4, width, height);
        }
    }

    // R-2 & V-3: 支持 multi_radius (1) 与 single_radius (2)，默认锁定 shadow_protect = 1u
    void encode_deband(id<MTLComputeCommandEncoder> enc,
                       uint32_t deband_mode, uint32_t frame_idx) {
        if (deband_mode == 0u) return;
        if (deband_mode == 2u) {
            DebandParams dp{};
            dp.width = width;
            dp.height = height;
            dp.radius = 8;
            dp.threshold = 0.015f;
            dp.seed = 1u + frame_idx * 13u;
            dp.shadow_protect = 1u;
            [enc setBuffer:buf_rgb_a offset:0 atIndex:0];
            [enc setBuffer:buf_rgb_b offset:0 atIndex:1];
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            dispatch_2d(enc, pso_deband, width, height);
            std::swap(buf_rgb_a, buf_rgb_b);
            return;
        }
        const int32_t radii[3] = {6, 12, 18};
        const float thrs[3] = {0.010f, 0.015f, 0.020f};
        id<MTLBuffer> cur_in = buf_rgb_a;
        id<MTLBuffer> cur_out = buf_rgb_b;
        for (int k = 0; k < 3; ++k) {
            DebandParams dp{};
            dp.width = width;
            dp.height = height;
            dp.radius = radii[k];
            dp.threshold = thrs[k];
            dp.seed = 1234u + frame_idx * 31u + uint32_t(k) * 997u;
            dp.shadow_protect = 1u;
            [enc setBuffer:cur_in offset:0 atIndex:0];
            [enc setBuffer:cur_out offset:0 atIndex:1];
            [enc setBytes:&dp length:sizeof(dp) atIndex:2];
            dispatch_2d(enc, pso_deband, width, height);
            std::swap(cur_in, cur_out);
        }
        if (cur_in == buf_rgb_b) {
            std::swap(buf_rgb_a, buf_rgb_b);
        }
    }

    // V-4 & V-5: CBM3D 彩色空域去噪 + 过曝高光重建
    void encode_spatial_extras(id<MTLComputeCommandEncoder> enc,
                               float bm3d_sigma, uint32_t ycbcr_matrix,
                               uint32_t highlight_reconstruct) {
        if (bm3d_sigma > 0.0f) {
            Bm3dParams bp{};
            bp.width = width;
            bp.height = height;
            bp.sigma = bm3d_sigma;
            bp.ycbcr_matrix = ycbcr_matrix;
            bp.highlight_protect = 1u;
            [enc setBuffer:buf_rgb_a offset:0 atIndex:0];
            [enc setBuffer:buf_rgb_b offset:0 atIndex:1];
            [enc setBytes:&bp length:sizeof(bp) atIndex:2];
            dispatch_2d(enc, pso_cbm3d, width, height);
            std::swap(buf_rgb_a, buf_rgb_b);
        }
        if (highlight_reconstruct != 0u) {
            HighlightRecParams hp{};
            hp.width = width;
            hp.height = height;
            hp.clip_thr = 0.985f;
            hp.strength = 1.0f;
            [enc setBuffer:buf_rgb_a offset:0 atIndex:0];
            [enc setBuffer:buf_rgb_b offset:0 atIndex:1];
            [enc setBytes:&hp length:sizeof(hp) atIndex:2];
            dispatch_2d(enc, pso_highlight_rec, width, height);
            std::swap(buf_rgb_a, buf_rgb_b);
        }
    }

    // V-2: 3 层由粗到细金字塔双向 TV-L1 代理光流 (60p -> 120p -> 240p)
    void encode_tvl1_bidirectional(id<MTLComputeCommandEncoder> enc,
                                   uint32_t prev_slot, uint32_t cur_slot) {
        size_t npix = size_t(width) * size_t(height);
        size_t yuv_bytes = npix * 16u;
        size_t fl_bytes = npix * 8u;

        uint32_t lw[3] = {
            std::max(8u, (proxy_w + 2u) / 4u),
            std::max(8u, (proxy_w + 1u) / 2u),
            proxy_w
        };
        uint32_t lh[3] = {
            std::max(8u, (proxy_h + 2u) / 4u),
            std::max(8u, (proxy_h + 1u) / 2u),
            proxy_h
        };
        const int warps_per_lvl[3] = {2, 2, 3};
        const int iters_per_lvl[3] = {12, 16, 20};

        for (int lv = 0; lv < 3; ++lv) {
            uint32_t cur_w = lw[lv];
            uint32_t cur_h = lh[lv];

            FlowParams ds{};
            ds.width = width;
            ds.height = height;
            ds.dst_width = cur_w;
            ds.dst_height = cur_h;
            ds.scale_x = float(width) / float(cur_w);
            ds.scale_y = float(height) / float(cur_h);

            [enc setBuffer:buf_ring_yuv_pool offset:prev_slot * yuv_bytes atIndex:0];
            [enc setBuffer:buf_luma0 offset:0 atIndex:1];
            [enc setBytes:&ds length:sizeof(ds) atIndex:2];
            dispatch_2d(enc, pso_downsample_luma, cur_w, cur_h);

            [enc setBuffer:buf_ring_yuv_pool offset:cur_slot * yuv_bytes atIndex:0];
            [enc setBuffer:buf_luma1 offset:0 atIndex:1];
            [enc setBytes:&ds length:sizeof(ds) atIndex:2];
            dispatch_2d(enc, pso_downsample_luma, cur_w, cur_h);

            if (lv == 0) {
                FlowParams zp{};
                zp.width = cur_w;
                zp.height = cur_h;
                [enc setBuffer:buf_flow_u_bi offset:0 atIndex:0];
                [enc setBuffer:buf_flow_p_bi offset:0 atIndex:1];
                [enc setBytes:&zp length:sizeof(zp) atIndex:2];
                dispatch_3d(enc, pso_tvl1_bi_zero, cur_w, cur_h, 2);
            } else {
                FlowParams up_p{};
                up_p.width = lw[lv - 1];
                up_p.height = lh[lv - 1];
                up_p.dst_width = cur_w;
                up_p.dst_height = cur_h;
                up_p.scale_x = float(cur_w) / float(lw[lv - 1]);
                up_p.scale_y = float(cur_h) / float(lh[lv - 1]);
                [enc setBuffer:buf_flow_u_bi offset:0 atIndex:0];
                [enc setBuffer:buf_flow_u_bi_alt offset:0 atIndex:1];
                [enc setBuffer:buf_flow_p_bi offset:0 atIndex:2];
                [enc setBytes:&up_p length:sizeof(up_p) atIndex:3];
                dispatch_3d(enc, pso_tvl1_bi_pyr_up, cur_w, cur_h, 2);
                std::swap(buf_flow_u_bi, buf_flow_u_bi_alt);
            }

            FlowParams fp{};
            fp.width = cur_w;
            fp.height = cur_h;
            fp.lam = 15.0f;
            fp.theta = 0.25f;
            fp.tau = 0.25f;
            fp.scale_x = float(width) / float(cur_w);
            fp.scale_y = float(height) / float(cur_h);
            fp.dst_width = width;
            fp.dst_height = height;

            for (int w = 0; w < warps_per_lvl[lv]; ++w) {
                [enc setBuffer:buf_luma0 offset:0 atIndex:0];
                [enc setBuffer:buf_luma1 offset:0 atIndex:1];
                [enc setBuffer:buf_flow_u_bi offset:0 atIndex:2];
                [enc setBuffer:buf_i1w_bi offset:0 atIndex:3];
                [enc setBytes:&fp length:sizeof(fp) atIndex:4];
                dispatch_3d(enc, pso_tvl1_bi_warp, cur_w, cur_h, 2);

                [enc setBuffer:buf_luma0 offset:0 atIndex:0];
                [enc setBuffer:buf_luma1 offset:0 atIndex:1];
                [enc setBuffer:buf_i1w_bi offset:0 atIndex:2];
                [enc setBuffer:buf_flow_u_bi offset:0 atIndex:3];
                [enc setBuffer:buf_grad_it_bi offset:0 atIndex:4];
                [enc setBytes:&fp length:sizeof(fp) atIndex:5];
                dispatch_3d(enc, pso_tvl1_bi_grads, cur_w, cur_h, 2);

                for (int it = 0; it < iters_per_lvl[lv]; ++it) {
                    [enc setBuffer:buf_grad_it_bi offset:0 atIndex:0];
                    [enc setBuffer:buf_flow_p_bi offset:0 atIndex:1];
                    [enc setBuffer:buf_flow_u_bi offset:0 atIndex:2];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:3];
                    dispatch_3d(enc, pso_tvl1_bi_primal, cur_w, cur_h, 2);

                    [enc setBuffer:buf_flow_u_bi offset:0 atIndex:0];
                    [enc setBuffer:buf_flow_p_bi offset:0 atIndex:1];
                    [enc setBytes:&fp length:sizeof(fp) atIndex:2];
                    dispatch_3d(enc, pso_tvl1_bi_dual, cur_w, cur_h, 2);
                }
            }
        }

        FlowParams out_fp{};
        out_fp.width = proxy_w;
        out_fp.height = proxy_h;
        out_fp.dst_width = width;
        out_fp.dst_height = height;
        out_fp.scale_x = float(width) / float(proxy_w);
        out_fp.scale_y = float(height) / float(proxy_h);

        [enc setBuffer:buf_flow_u_bi offset:0 atIndex:0];
        [enc setBuffer:buf_ring_fwd_pool offset:prev_slot * fl_bytes atIndex:1];
        [enc setBuffer:buf_ring_bwd_pool offset:cur_slot * fl_bytes atIndex:2];
        [enc setBytes:&out_fp length:sizeof(out_fp) atIndex:3];
        dispatch_2d(enc, pso_upscale_bi_flow, width, height);
    }

    id<MTLComputePipelineState> get_specialized_color_pso(const ColorTransformParams& cp) {
        uint64_t key = (uint64_t(cp.direction_mode) & 0xFu)
                     | ((uint64_t(cp.input_tf) & 0x3Fu) << 4)
                     | ((uint64_t(cp.target_tf) & 0x3Fu) << 10)
                     | ((uint64_t(cp.rolloff_mode) & 0xFu) << 16)
                     | ((uint64_t(cp.gamut_compress) & 0xFu) << 20)
                     | ((uint64_t(cp.apply_dither) & 0x1u) << 24)
                     | ((uint64_t(cp.output_mode) & 0x3u) << 25)
                     | ((uint64_t(cp.tone_map_mode) & 0x3u) << 27);
        auto it = spec_color_cache.find(key);
        if (it != spec_color_cache.end()) {
            return it->second;
        }
        MTLFunctionConstantValues* fcv = [[MTLFunctionConstantValues alloc] init];
        uint32_t c0 = cp.direction_mode, c1 = cp.input_tf, c2 = cp.target_tf;
        uint32_t c3 = cp.rolloff_mode, c4 = cp.gamut_compress, c5 = cp.apply_dither;
        uint32_t c6 = cp.output_mode, c7 = cp.tone_map_mode;
        [fcv setConstantValue:&c0 type:MTLDataTypeUInt atIndex:0];
        [fcv setConstantValue:&c1 type:MTLDataTypeUInt atIndex:1];
        [fcv setConstantValue:&c2 type:MTLDataTypeUInt atIndex:2];
        [fcv setConstantValue:&c3 type:MTLDataTypeUInt atIndex:3];
        [fcv setConstantValue:&c4 type:MTLDataTypeUInt atIndex:4];
        [fcv setConstantValue:&c5 type:MTLDataTypeUInt atIndex:5];
        [fcv setConstantValue:&c6 type:MTLDataTypeUInt atIndex:6];
        [fcv setConstantValue:&c7 type:MTLDataTypeUInt atIndex:7];
        NSError* err = nil;
        id<MTLFunction> fn = [library newFunctionWithName:@"color_transform_dither_spec" constantValues:fcv error:&err];
        id<MTLComputePipelineState> pso = fn ? [device newComputePipelineStateWithFunction:fn error:&err] : pso_color_dither;
        if (!pso) pso = pso_color_dither;
        spec_color_cache[key] = pso;
        return pso;
    }

    void encode_color_dither(id<MTLComputeCommandEncoder> enc,
                             id<MTLBuffer> rgb_src,
                             const ColorTransformParams& cp,
                             uint32_t out_bank = 0u) {
        uint32_t b = out_bank & 1u;
        id<MTLBuffer> out_u16 = (b == 0u) ? buf_out_u16 : buf_out_u16_b;
        id<MTLBuffer> out_f32 = (b == 0u) ? buf_out_f32 : buf_out_f32_b;
        [enc setBuffer:rgb_src offset:0 atIndex:0];
        [enc setBuffer:buf_blue_tile offset:0 atIndex:1];
        [enc setBuffer:out_u16 offset:0 atIndex:2];
        [enc setBuffer:out_f32 offset:0 atIndex:3];
        [enc setBytes:&cp length:sizeof(cp) atIndex:4];
        [enc setBuffer:buf_cusp_lut offset:0 atIndex:5];
        [enc setBuffer:buf_color_partial_stats offset:0 atIndex:6];
        dispatch_2d_tg(enc, get_specialized_color_pso(cp), width, height);

        uint32_t total_px = width * height;
        [enc setComputePipelineState:pso_finalize_frame_stats];
        [enc setBuffer:buf_color_partial_stats offset:0 atIndex:0];
        [enc setBuffer:buf_frame_stats[b] offset:0 atIndex:1];
        [enc setBytes:&num_color_groups length:sizeof(uint32_t) atIndex:2];
        [enc setBytes:&total_px length:sizeof(uint32_t) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }
};

extern "C" {

int jioru_metal_available(void) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        return dev ? 1 : 0;
    }
}

int jioru_metal_device_name(char* out_buf, int buf_len) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev || !out_buf || buf_len <= 0) return 0;
        snprintf(out_buf, (size_t)buf_len, "%s", dev.name.UTF8String);
        return 1;
    }
}

void* jioru_metal_create(const char* metal_source_path,
                         const char* metallib_path,
                         uint32_t width, uint32_t height,
                         uint32_t max_window,
                         const float* blue_tile, uint32_t tile_size,
                         char* err_buf, int err_len) {
    @autoreleasepool {
        auto* ctx = new JioruMetalContext();
        ctx->device = MTLCreateSystemDefaultDevice();
        if (!ctx->device) {
            if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "No Metal GPU device available");
            delete ctx;
            return nullptr;
        }
        ctx->queue = [ctx->device newCommandQueue];
        NSError* err = nil;

        // P-4: 优先直接加载预编译 .metallib 字节码（零即时编译耗时），失败时平滑回退源码编译
        if (metallib_path && metallib_path[0] != '\0') {
            NSString* libPathStr = [NSString stringWithUTF8String:metallib_path];
            if ([[NSFileManager defaultManager] fileExistsAtPath:libPathStr]) {
                NSURL* libURL = [NSURL fileURLWithPath:libPathStr];
                ctx->library = [ctx->device newLibraryWithURL:libURL error:&err];
            }
        }
        if (!ctx->library) {
            err = nil;
            NSString* pathStr = [NSString stringWithUTF8String:metal_source_path];
            NSString* src = [NSString stringWithContentsOfFile:pathStr encoding:NSUTF8StringEncoding error:&err];
            if (!src) {
                if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "Cannot read kernels.metal: %s", err ? err.localizedDescription.UTF8String : "unknown");
                delete ctx;
                return nullptr;
            }
            MTLCompileOptions* opts = [[MTLCompileOptions alloc] init];
            ctx->library = [ctx->device newLibraryWithSource:src options:opts error:&err];
            if (!ctx->library) {
                if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "Metal compile error: %s", err ? err.localizedDescription.UTF8String : "unknown");
                delete ctx;
                return nullptr;
            }
        }

        ctx->pso_unpack_u8 = ctx->make_pso(@"unpack_420_cosited_u8");
        ctx->pso_unpack_u16 = ctx->make_pso(@"unpack_420_cosited_u16");
        ctx->pso_box_h_f4 = ctx->make_pso(@"box_filter_h_f4");
        ctx->pso_box_v_f4 = ctx->make_pso(@"box_filter_v_f4");
        ctx->pso_box_h_f2 = ctx->make_pso(@"box_filter_h_f2");
        ctx->pso_box_v_f2 = ctx->make_pso(@"box_filter_v_f2");
        ctx->pso_box_2d_f4_tg = ctx->make_pso(@"box_filter_2d_f4_tg");
        ctx->pso_box_2d_f2_tg = ctx->make_pso(@"box_filter_2d_f2_tg");
        ctx->pso_wgif_box_finish_tg = ctx->make_pso(@"wgif_box_finish_f4_tg");
        ctx->pso_var_reduce_f4 = ctx->make_pso(@"compute_var_and_reduce_f4");
        ctx->pso_finalize_norm = ctx->make_pso(@"finalize_norm_factor");
        ctx->pso_wgif_ab_f4 = ctx->make_pso(@"wgif_compute_ab_f4");
        ctx->pso_wgif_finish_f4 = ctx->make_pso(@"wgif_finish_f4_to_rgb");
        ctx->pso_yuv_direct_f4 = ctx->make_pso(@"yuv_direct_f4_to_rgb");
        ctx->pso_guided_rgb = ctx->make_pso(@"guided_rgb_chroma_f4");
        ctx->pso_rgb16_to_f4 = ctx->make_pso(@"rgb16_to_f4");
        ctx->pso_deband = ctx->make_pso(@"deband_multi_radius_pass");
        ctx->pso_cbm3d = ctx->make_pso(@"cbm3d_denoise_f4");
        ctx->pso_highlight_rec = ctx->make_pso(@"highlight_reconstruct_f4");
        ctx->pso_rgb_to_yuv = ctx->make_pso(@"rgb_to_ycbcr_f4");
        ctx->pso_downsample_luma = ctx->make_pso(@"downsample_luma_f4");
        ctx->pso_tvl1_bi_zero = ctx->make_pso(@"tvl1_bi_zero_state");
        ctx->pso_tvl1_bi_pyr_up = ctx->make_pso(@"tvl1_bi_upscale_pyramid_step");
        ctx->pso_tvl1_bi_warp = ctx->make_pso(@"tvl1_bi_warp_frame");
        ctx->pso_tvl1_bi_grads = ctx->make_pso(@"tvl1_bi_grads_and_it");
        ctx->pso_tvl1_bi_primal = ctx->make_pso(@"tvl1_bi_primal_step");
        ctx->pso_tvl1_bi_dual = ctx->make_pso(@"tvl1_bi_dual_step");
        ctx->pso_upscale_bi_flow = ctx->make_pso(@"upscale_bi_flow_f2");
        ctx->pso_temporal_nlm = ctx->make_pso(@"temporal_nlm_deflicker");
        ctx->pso_color_dither = ctx->make_pso(@"color_transform_dither");
        ctx->pso_finalize_frame_stats = ctx->make_pso(@"finalize_frame_stats");
        if (!ctx->last_error.empty()) {
            if (err_buf && err_len > 0) snprintf(err_buf, (size_t)err_len, "%s", ctx->last_error.c_str());
            delete ctx;
            return nullptr;
        }

        ctx->width = width;
        ctx->height = height;
        ctx->cw = (width + 1u) / 2u;
        ctx->ch = (height + 1u) / 2u;
        float sc = std::min(1.0f, 240.0f / float(std::max(width, height)));
        ctx->proxy_w = std::max(8u, uint32_t(std::lround(width * sc)));
        ctx->proxy_h = std::max(8u, uint32_t(std::lround(height * sc)));
        ctx->max_window = std::max(1u, std::min(max_window, 5u));
        ctx->tile_size = tile_size;

        size_t npix = size_t(width) * size_t(height);
        size_t cpix = size_t(ctx->cw) * size_t(ctx->ch);
        size_t pnpix = size_t(ctx->proxy_w) * size_t(ctx->proxy_h);
        ctx->num_reduce_groups = uint32_t((npix + 255u) / 256u);
        ctx->num_color_groups = ((width + 15u) / 16u) * ((height + 15u) / 16u);

        MTLResourceOptions shared = MTLResourceStorageModeShared;
        MTLResourceOptions priv = MTLResourceStorageModePrivate;

        uint32_t n_in_slots = std::max(ctx->max_window, 2u);
        ctx->ring_y_raw.resize(n_in_slots);
        ctx->ring_cb_raw.resize(n_in_slots);
        ctx->ring_cr_raw.resize(n_in_slots);
        ctx->ring_rgb16_raw.resize(n_in_slots);
        for (uint32_t i = 0; i < n_in_slots; ++i) {
            ctx->ring_y_raw[i] = [ctx->device newBufferWithLength:npix * 2 options:shared];
            ctx->ring_cb_raw[i] = [ctx->device newBufferWithLength:cpix * 2 options:shared];
            ctx->ring_cr_raw[i] = [ctx->device newBufferWithLength:cpix * 2 options:shared];
            ctx->ring_rgb16_raw[i] = [ctx->device newBufferWithLength:npix * 6 options:shared];
        }

        // R-3: float32 主画质与统计缓冲
        ctx->buf_stats_in = [ctx->device newBufferWithLength:npix * 16 options:priv];
        ctx->buf_ip_in = [ctx->device newBufferWithLength:npix * 8 options:priv];
        ctx->buf_tmp_f4 = [ctx->device newBufferWithLength:npix * 16 options:priv];
        ctx->buf_mean_stats = [ctx->device newBufferWithLength:npix * 16 options:priv];
        ctx->buf_tmp_f2 = [ctx->device newBufferWithLength:npix * 8 options:priv];
        ctx->buf_mean_ip = [ctx->device newBufferWithLength:npix * 8 options:priv];
        ctx->buf_var_I = [ctx->device newBufferWithLength:npix * 4 options:priv];
        ctx->buf_partial_sums = [ctx->device newBufferWithLength:size_t(ctx->num_reduce_groups) * 4 options:priv];
        ctx->buf_norm_factor = [ctx->device newBufferWithLength:16 options:priv];
        ctx->buf_ab_f4 = [ctx->device newBufferWithLength:npix * 16 options:priv];
        ctx->buf_mab_f4 = [ctx->device newBufferWithLength:npix * 16 options:priv];
        ctx->buf_color_partial_stats = [ctx->device newBufferWithLength:size_t(ctx->num_color_groups) * 16 options:priv];

        ctx->buf_rgb_a = [ctx->device newBufferWithLength:npix * 16 options:priv];
        ctx->buf_rgb_b = [ctx->device newBufferWithLength:npix * 16 options:priv];

        ctx->buf_blue_tile = [ctx->device newBufferWithLength:size_t(tile_size) * size_t(tile_size) * 4 options:shared];
        if (blue_tile) {
            std::memcpy(ctx->buf_blue_tile.contents, blue_tile, size_t(tile_size) * size_t(tile_size) * 4);
        }
        ctx->buf_cusp_lut = [ctx->device newBufferWithLength:360u * 8u options:shared];
        std::memset(ctx->buf_cusp_lut.contents, 0, 360u * 8u);
        ctx->buf_out_u16 = [ctx->device newBufferWithLength:npix * 6 options:shared];
        ctx->buf_out_f32 = [ctx->device newBufferWithLength:npix * 12 options:shared];
        ctx->buf_out_u16_b = [ctx->device newBufferWithLength:npix * 6 options:shared];
        ctx->buf_out_f32_b = [ctx->device newBufferWithLength:npix * 12 options:shared];
        ctx->buf_frame_stats[0] = [ctx->device newBufferWithLength:sizeof(FrameStats) options:shared];
        ctx->buf_frame_stats[1] = [ctx->device newBufferWithLength:sizeof(FrameStats) options:shared];
        std::memset(ctx->buf_frame_stats[0].contents, 0, sizeof(FrameStats));
        std::memset(ctx->buf_frame_stats[1].contents, 0, sizeof(FrameStats));

        if (ctx->max_window > 1u) {
            ctx->buf_ring_yuv_pool = [ctx->device newBufferWithLength:size_t(ctx->max_window) * npix * 16 options:priv];
            ctx->buf_ring_fwd_pool = [ctx->device newBufferWithLength:size_t(ctx->max_window) * npix * 8 options:priv];
            ctx->buf_ring_bwd_pool = [ctx->device newBufferWithLength:size_t(ctx->max_window) * npix * 8 options:priv];
            ctx->buf_luma0 = [ctx->device newBufferWithLength:pnpix * 4 options:priv];
            ctx->buf_luma1 = [ctx->device newBufferWithLength:pnpix * 4 options:priv];
            ctx->buf_i1w_bi = [ctx->device newBufferWithLength:2u * pnpix * 4 options:priv];
            ctx->buf_grad_it_bi = [ctx->device newBufferWithLength:2u * pnpix * 16 options:priv];
            ctx->buf_flow_u_bi = [ctx->device newBufferWithLength:2u * pnpix * 8 options:priv];
            ctx->buf_flow_u_bi_alt = [ctx->device newBufferWithLength:2u * pnpix * 8 options:priv];
            ctx->buf_flow_p_bi = [ctx->device newBufferWithLength:2u * pnpix * 16 options:priv];
        }
        return ctx;
    }
}

void jioru_metal_destroy(void* handle) {
    @autoreleasepool {
        if (!handle) return;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        // P-5: 销毁前排空所有在途异步 CommandBuffer，杜绝异常中断时 use-after-free
        for (int b = 0; b < 2; ++b) {
            if (ctx->inflight_cb[b] != nil) {
                [ctx->inflight_cb[b] waitUntilCompleted];
                ctx->inflight_cb[b] = nil;
            }
        }
        delete ctx;
    }
}

int jioru_metal_set_cusp_lut(void* handle, const float* cusp_360x2) {
    if (!handle || !cusp_360x2) return -1;
    auto* ctx = static_cast<JioruMetalContext*>(handle);
    std::memcpy(ctx->buf_cusp_lut.contents, cusp_360x2, 360u * 8u);
    return 0;
}

// P-3: 暴露统一内存 Shared Slot 原始指针供 Python proc.stdout.readinto 直接零拷贝写入
int jioru_metal_get_input_420_ptrs(void* handle, uint32_t slot,
                                   void** y_out, void** cb_out, void** cr_out) {
    if (!handle || !y_out || !cb_out || !cr_out) return -1;
    auto* ctx = static_cast<JioruMetalContext*>(handle);
    if (slot >= ctx->ring_y_raw.size()) return -1;
    *y_out = ctx->ring_y_raw[slot].contents;
    *cb_out = ctx->ring_cb_raw[slot].contents;
    *cr_out = ctx->ring_cr_raw[slot].contents;
    return 0;
}

void* jioru_metal_get_input_rgb16_ptr(void* handle, uint32_t slot) {
    if (!handle) return nullptr;
    auto* ctx = static_cast<JioruMetalContext*>(handle);
    if (slot >= ctx->ring_rgb16_raw.size()) return nullptr;
    return ctx->ring_rgb16_raw[slot].contents;
}

void* jioru_metal_get_output_ptr(void* handle, uint32_t bank, uint32_t output_mode) {
    if (!handle) return nullptr;
    auto* ctx = static_cast<JioruMetalContext*>(handle);
    uint32_t b = bank & 1u;
    if (output_mode == 1u) {
        return (b == 0u) ? ctx->buf_out_f32.contents : ctx->buf_out_f32_b.contents;
    }
    return (b == 0u) ? ctx->buf_out_u16.contents : ctx->buf_out_u16_b.contents;
}

static inline void copy_420_if_external(JioruMetalContext* ctx, uint32_t slot,
                                        const void* y_ptr, const void* cb_ptr, const void* cr_ptr,
                                        uint32_t src_bits) {
    size_t bps = (src_bits > 8u) ? 2u : 1u;
    if (y_ptr && y_ptr != ctx->ring_y_raw[slot].contents) {
        std::memcpy(ctx->ring_y_raw[slot].contents, y_ptr, size_t(ctx->width) * size_t(ctx->height) * bps);
    }
    if (cb_ptr && cb_ptr != ctx->ring_cb_raw[slot].contents) {
        std::memcpy(ctx->ring_cb_raw[slot].contents, cb_ptr, size_t(ctx->cw) * size_t(ctx->ch) * bps);
    }
    if (cr_ptr && cr_ptr != ctx->ring_cr_raw[slot].contents) {
        std::memcpy(ctx->ring_cr_raw[slot].contents, cr_ptr, size_t(ctx->cw) * size_t(ctx->ch) * bps);
    }
}

static inline void copy_rgb16_if_external(JioruMetalContext* ctx, uint32_t slot,
                                          const uint16_t* rgb16_ptr) {
    if (rgb16_ptr && rgb16_ptr != ctx->ring_rgb16_raw[slot].contents) {
        std::memcpy(ctx->ring_rgb16_raw[slot].contents, rgb16_ptr,
                    size_t(ctx->width) * size_t(ctx->height) * 6u);
    }
}

static inline int finalize_cb_and_copy(JioruMetalContext* ctx, id<MTLCommandBuffer> cb,
                                       uint32_t bank, uint32_t output_mode,
                                       void* out_ptr, FrameStats* stats_out) {
    if ([cb status] == MTLCommandBufferStatusError) {
        return -2;
    }
    uint32_t b = bank & 1u;
    size_t npix = size_t(ctx->width) * size_t(ctx->height);
    if (out_ptr) {
        if (output_mode == 1u) {
            id<MTLBuffer> src = (b == 0u) ? ctx->buf_out_f32 : ctx->buf_out_f32_b;
            if (out_ptr != src.contents) std::memcpy(out_ptr, src.contents, npix * 12u);
        } else {
            id<MTLBuffer> src = (b == 0u) ? ctx->buf_out_u16 : ctx->buf_out_u16_b;
            if (out_ptr != src.contents) std::memcpy(out_ptr, src.contents, npix * 6u);
        }
    }
    if (stats_out) {
        std::memcpy(stats_out, ctx->buf_frame_stats[b].contents, sizeof(FrameStats));
    }
    return 0;
}

int jioru_metal_process_420_frame(
    void* handle,
    const void* y_ptr, const void* cb_ptr, const void* cr_ptr,
    uint32_t src_bits, uint32_t full_range,
    uint32_t chroma_mode, int32_t wgif_radius, float wgif_eps, uint32_t ycbcr_matrix,
    uint32_t deband_mode, float bm3d_sigma, uint32_t highlight_reconstruct,
    const ColorTransformParams* cp,
    void* out_ptr, FrameStats* stats_out)
{
    @autoreleasepool {
        if (!handle || !cp) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        copy_420_if_external(ctx, 0u, y_ptr, cb_ptr, cr_ptr, src_bits);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        UnpackParams up{ctx->width, ctx->height, ctx->cw, ctx->ch, src_bits, full_range};
        [enc setBuffer:ctx->ring_y_raw[0] offset:0 atIndex:0];
        [enc setBuffer:ctx->ring_cb_raw[0] offset:0 atIndex:1];
        [enc setBuffer:ctx->ring_cr_raw[0] offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_stats_in offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_ip_in offset:0 atIndex:4];
        [enc setBytes:&up length:sizeof(up) atIndex:5];
        dispatch_2d(enc, (src_bits > 8u) ? ctx->pso_unpack_u16 : ctx->pso_unpack_u8, ctx->width, ctx->height);

        ctx->encode_wgif_and_rgb(enc, chroma_mode, wgif_radius, wgif_eps, ycbcr_matrix);
        ctx->encode_deband(enc, deband_mode, cp->frame_idx);
        ctx->encode_spatial_extras(enc, bm3d_sigma, ycbcr_matrix, highlight_reconstruct);
        ctx->encode_color_dither(enc, ctx->buf_rgb_a, *cp, 0u);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return finalize_cb_and_copy(ctx, cb, 0u, cp->output_mode, out_ptr, stats_out);
    }
}

int jioru_metal_process_rgb16_frame(
    void* handle,
    const uint16_t* rgb16_ptr,
    uint32_t ycbcr_matrix,
    uint32_t deband_mode, float bm3d_sigma, uint32_t highlight_reconstruct,
    const ColorTransformParams* cp,
    void* out_ptr, FrameStats* stats_out)
{
    @autoreleasepool {
        if (!handle || !cp) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        copy_rgb16_if_external(ctx, 0u, rgb16_ptr);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t dims[2] = {ctx->width, ctx->height};
        [enc setBuffer:ctx->ring_rgb16_raw[0] offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        dispatch_2d(enc, ctx->pso_rgb16_to_f4, ctx->width, ctx->height);

        ctx->encode_deband(enc, deband_mode, cp->frame_idx);
        ctx->encode_spatial_extras(enc, bm3d_sigma, ycbcr_matrix, highlight_reconstruct);
        ctx->encode_color_dither(enc, ctx->buf_rgb_a, *cp, 0u);

        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return finalize_cb_and_copy(ctx, cb, 0u, cp->output_mode, out_ptr, stats_out);
    }
}

int jioru_metal_deflicker_push_420(
    void* handle,
    uint32_t slot, int32_t prev_slot,
    const void* y_ptr, const void* cb_ptr, const void* cr_ptr,
    uint32_t src_bits, uint32_t full_range,
    uint32_t chroma_mode, int32_t wgif_radius, float wgif_eps, uint32_t ycbcr_matrix,
    uint32_t deband_mode, float bm3d_sigma, uint32_t highlight_reconstruct,
    uint32_t frame_idx)
{
    @autoreleasepool {
        if (!handle) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        size_t npix = size_t(ctx->width) * size_t(ctx->height);
        copy_420_if_external(ctx, slot, y_ptr, cb_ptr, cr_ptr, src_bits);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        UnpackParams up{ctx->width, ctx->height, ctx->cw, ctx->ch, src_bits, full_range};
        [enc setBuffer:ctx->ring_y_raw[slot] offset:0 atIndex:0];
        [enc setBuffer:ctx->ring_cb_raw[slot] offset:0 atIndex:1];
        [enc setBuffer:ctx->ring_cr_raw[slot] offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_stats_in offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_ip_in offset:0 atIndex:4];
        [enc setBytes:&up length:sizeof(up) atIndex:5];
        dispatch_2d(enc, (src_bits > 8u) ? ctx->pso_unpack_u16 : ctx->pso_unpack_u8, ctx->width, ctx->height);

        ctx->encode_wgif_and_rgb(enc, chroma_mode, wgif_radius, wgif_eps, ycbcr_matrix);
        ctx->encode_deband(enc, deband_mode, frame_idx);
        ctx->encode_spatial_extras(enc, bm3d_sigma, ycbcr_matrix, highlight_reconstruct);

        BoxParams bp{};
        bp.width = ctx->width;
        bp.height = ctx->height;
        bp.ycbcr_matrix = ycbcr_matrix;
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_ring_yuv_pool offset:size_t(slot) * npix * 16u atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_2d(enc, ctx->pso_rgb_to_yuv, ctx->width, ctx->height);

        if (prev_slot >= 0) {
            ctx->encode_tvl1_bidirectional(enc, uint32_t(prev_slot), slot);
        }

        [enc endEncoding];
        [cb commit];
        return 0;
    }
}

int jioru_metal_deflicker_push_rgb16(
    void* handle,
    uint32_t slot, int32_t prev_slot,
    const uint16_t* rgb16_ptr,
    uint32_t ycbcr_matrix,
    uint32_t deband_mode, float bm3d_sigma, uint32_t highlight_reconstruct,
    uint32_t frame_idx)
{
    @autoreleasepool {
        if (!handle) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        size_t npix = size_t(ctx->width) * size_t(ctx->height);
        copy_rgb16_if_external(ctx, slot, rgb16_ptr);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t dims[2] = {ctx->width, ctx->height};
        [enc setBuffer:ctx->ring_rgb16_raw[slot] offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        dispatch_2d(enc, ctx->pso_rgb16_to_f4, ctx->width, ctx->height);

        ctx->encode_deband(enc, deband_mode, frame_idx);
        ctx->encode_spatial_extras(enc, bm3d_sigma, ycbcr_matrix, highlight_reconstruct);

        BoxParams bp{};
        bp.width = ctx->width;
        bp.height = ctx->height;
        bp.ycbcr_matrix = ycbcr_matrix;
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_ring_yuv_pool offset:size_t(slot) * npix * 16u atIndex:1];
        [enc setBytes:&bp length:sizeof(bp) atIndex:2];
        dispatch_2d(enc, ctx->pso_rgb_to_yuv, ctx->width, ctx->height);

        if (prev_slot >= 0) {
            ctx->encode_tvl1_bidirectional(enc, uint32_t(prev_slot), slot);
        }

        [enc endEncoding];
        [cb commit];
        return 0;
    }
}

int jioru_metal_deflicker_emit(
    void* handle,
    const uint32_t* active_slots, uint32_t num_frames, uint32_t center_pos,
    uint32_t ycbcr_matrix,
    const ColorTransformParams* cp,
    void* out_ptr, FrameStats* stats_out)
{
    @autoreleasepool {
        if (!handle || !cp) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        TemporalParams tp{};
        tp.width = ctx->width;
        tp.height = ctx->height;
        tp.num_frames = num_frames;
        tp.center_idx = center_pos;
        tp.luma_thr = 0.035f;
        tp.chroma_thr = 0.05f;
        tp.temporal_decay = 0.85f;
        tp.accel_penalty = 5.0f;
        tp.ycbcr_matrix = ycbcr_matrix;
        tp.shadow_protect = 1u; // V-1 & R-2: 时域去闪烁暗部轮廓自适应收窄保护默认开启
        for (uint32_t k = 0; k < 8u; ++k) {
            tp.slot_map[k] = (k < num_frames) ? active_slots[k] : 0u;
        }

        [enc setBuffer:ctx->buf_ring_yuv_pool offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_ring_fwd_pool offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_ring_bwd_pool offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        dispatch_2d(enc, ctx->pso_temporal_nlm, ctx->width, ctx->height);

        ctx->encode_color_dither(enc, ctx->buf_rgb_a, *cp, 0u);
        [enc endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        return finalize_cb_and_copy(ctx, cb, 0u, cp->output_mode, out_ptr, stats_out);
    }
}

// =============================================================================
// 双缓冲零空等异步流式接口 (bank = 0 或 1，CPU/GPU/ProRes 硬件编码三路重叠)
// =============================================================================
int jioru_metal_submit_420_async(
    void* handle, uint32_t bank,
    const void* y_ptr, const void* cb_ptr, const void* cr_ptr,
    uint32_t src_bits, uint32_t full_range,
    uint32_t chroma_mode, int32_t wgif_radius, float wgif_eps, uint32_t ycbcr_matrix,
    uint32_t deband_mode, float bm3d_sigma, uint32_t highlight_reconstruct,
    const ColorTransformParams* cp)
{
    @autoreleasepool {
        if (!handle || !cp) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        uint32_t b = bank & 1u;
        copy_420_if_external(ctx, b, y_ptr, cb_ptr, cr_ptr, src_bits);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        UnpackParams up{ctx->width, ctx->height, ctx->cw, ctx->ch, src_bits, full_range};
        [enc setBuffer:ctx->ring_y_raw[b] offset:0 atIndex:0];
        [enc setBuffer:ctx->ring_cb_raw[b] offset:0 atIndex:1];
        [enc setBuffer:ctx->ring_cr_raw[b] offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_stats_in offset:0 atIndex:3];
        [enc setBuffer:ctx->buf_ip_in offset:0 atIndex:4];
        [enc setBytes:&up length:sizeof(up) atIndex:5];
        dispatch_2d(enc, (src_bits > 8u) ? ctx->pso_unpack_u16 : ctx->pso_unpack_u8, ctx->width, ctx->height);

        ctx->encode_wgif_and_rgb(enc, chroma_mode, wgif_radius, wgif_eps, ycbcr_matrix);
        ctx->encode_deband(enc, deband_mode, cp->frame_idx);
        ctx->encode_spatial_extras(enc, bm3d_sigma, ycbcr_matrix, highlight_reconstruct);
        ctx->encode_color_dither(enc, ctx->buf_rgb_a, *cp, b);

        [enc endEncoding];
        [cb commit];
        ctx->inflight_cb[b] = cb;
        ctx->inflight_mode[b] = cp->output_mode;
        return 0;
    }
}

int jioru_metal_submit_rgb16_async(
    void* handle, uint32_t bank,
    const uint16_t* rgb16_ptr,
    uint32_t ycbcr_matrix,
    uint32_t deband_mode, float bm3d_sigma, uint32_t highlight_reconstruct,
    const ColorTransformParams* cp)
{
    @autoreleasepool {
        if (!handle || !cp) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        uint32_t b = bank & 1u;
        copy_rgb16_if_external(ctx, b, rgb16_ptr);

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        uint32_t dims[2] = {ctx->width, ctx->height};
        [enc setBuffer:ctx->ring_rgb16_raw[b] offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:1];
        [enc setBytes:dims length:sizeof(dims) atIndex:2];
        dispatch_2d(enc, ctx->pso_rgb16_to_f4, ctx->width, ctx->height);

        ctx->encode_deband(enc, deband_mode, cp->frame_idx);
        ctx->encode_spatial_extras(enc, bm3d_sigma, ycbcr_matrix, highlight_reconstruct);
        ctx->encode_color_dither(enc, ctx->buf_rgb_a, *cp, b);

        [enc endEncoding];
        [cb commit];
        ctx->inflight_cb[b] = cb;
        ctx->inflight_mode[b] = cp->output_mode;
        return 0;
    }
}

int jioru_metal_deflicker_emit_async(
    void* handle, uint32_t bank,
    const uint32_t* active_slots, uint32_t num_frames, uint32_t center_pos,
    uint32_t ycbcr_matrix,
    const ColorTransformParams* cp)
{
    @autoreleasepool {
        if (!handle || !cp) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        uint32_t b = bank & 1u;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];

        TemporalParams tp{};
        tp.width = ctx->width;
        tp.height = ctx->height;
        tp.num_frames = num_frames;
        tp.center_idx = center_pos;
        tp.luma_thr = 0.035f;
        tp.chroma_thr = 0.05f;
        tp.temporal_decay = 0.85f;
        tp.accel_penalty = 5.0f;
        tp.ycbcr_matrix = ycbcr_matrix;
        tp.shadow_protect = 1u; // V-1 & R-2
        for (uint32_t k = 0; k < 8u; ++k) {
            tp.slot_map[k] = (k < num_frames) ? active_slots[k] : 0u;
        }

        [enc setBuffer:ctx->buf_ring_yuv_pool offset:0 atIndex:0];
        [enc setBuffer:ctx->buf_ring_fwd_pool offset:0 atIndex:1];
        [enc setBuffer:ctx->buf_ring_bwd_pool offset:0 atIndex:2];
        [enc setBuffer:ctx->buf_rgb_a offset:0 atIndex:3];
        [enc setBytes:&tp length:sizeof(tp) atIndex:4];
        dispatch_2d(enc, ctx->pso_temporal_nlm, ctx->width, ctx->height);

        ctx->encode_color_dither(enc, ctx->buf_rgb_a, *cp, b);
        [enc endEncoding];
        [cb commit];
        ctx->inflight_cb[b] = cb;
        ctx->inflight_mode[b] = cp->output_mode;
        return 0;
    }
}

int jioru_metal_collect_async(void* handle, uint32_t bank, void* out_ptr, FrameStats* stats_out) {
    @autoreleasepool {
        if (!handle) return -1;
        auto* ctx = static_cast<JioruMetalContext*>(handle);
        uint32_t b = bank & 1u;
        id<MTLCommandBuffer> cb = ctx->inflight_cb[b];
        if (cb != nil) {
            [cb waitUntilCompleted];
            ctx->inflight_cb[b] = nil;
            if ([cb status] == MTLCommandBufferStatusError) {
                return -2;
            }
        }
        return finalize_cb_and_copy(ctx, cb, b, ctx->inflight_mode[b], out_ptr, stats_out);
    }
}

} // extern "C"

