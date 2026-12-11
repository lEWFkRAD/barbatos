#include "dflash2_common.cuh"

namespace {

using namespace barbatos_df2;

constexpr int kDf2Width = 2304;
constexpr int kDf2Block = kBlock;
constexpr int kDf2Heads = 32;
constexpr int kDf2KvHeads = 8;
constexpr int kDf2HeadDim = kHeadDim;
constexpr int kDf2ConvGroup = kConvGroup;
constexpr int kDf2ConvGroups = kDf2Width / kDf2ConvGroup; // 144
constexpr int kDf2Dyn = 4 * kDf2ConvGroups;               // 576
constexpr int kDf2BlocksPerRow = kDf2Width / 32;          // 72
constexpr int kDf2MaxBatch = 4;

// ---- 1. Precompute normed mask embedding vector ----
__global__ void __launch_bounds__(256) df2_make_mask_kernel(
    const uint16_t* __restrict__ emb,
    int32_t mask_id,
    const float* __restrict__ embed_norm,
    float eps,
    float* __restrict__ mask_out
) {
    if (mask_id < 0) return;
    __shared__ float red[8];
    const uint16_t* e = emb + (int64_t)mask_id * kDf2Width;
    float v[9];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        v[i] = bf16f(e[threadIdx.x + i * 256]);
        ss = fmaf(v[i], v[i], ss);
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + eps);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = threadIdx.x + i * 256;
        mask_out[c] = v[i] * inv * embed_norm[c];
    }
}

// ---- 2. Gather shortlist rows from BF16 output.weight -> 16B-aligned SoA Q8_0 [n_short, 2304] (2x smaller & faster!) ----
__global__ void __launch_bounds__(256) df2_gather_q8_soa_rows_kernel(
    const uint16_t* __restrict__ src_bf16,
    const int32_t* __restrict__ ids,
    uint8_t* __restrict__ dst_q8_soa,
    int32_t n_short,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= n_short) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = dim >> 5;
    const int32_t id = ids[r];
    int8_t* qs_dst = reinterpret_cast<int8_t*>(dst_q8_soa) + (int64_t)r * dim;
    uint16_t* ds_dst = reinterpret_cast<uint16_t*>(dst_q8_soa + (int64_t)n_short * dim) + (int64_t)r * n_blocks;
    if (id < 0) {
        for (int b = warp; b < n_blocks; b += 8) {
            qs_dst[b * 32 + lane] = 0;
            if (lane == 0) ds_dst[b] = 0;
        }
        return;
    }
    const uint16_t* srow = src_bf16 + (int64_t)id * dim;

    for (int b = warp; b < n_blocks; b += 8) {
        const float v = bf16f(srow[b * 32 + lane]);
        const float amax = warp_max(fabsf(v));
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int8_t q = (int8_t)max(-127, min(127, __float2int_rn(v * inv_d)));
        qs_dst[b * 32 + lane] = q;
        if (lane == 0) ds_dst[b] = __half_as_ushort(__float2half_rn(d));
    }
}

// ---- 3. Pack 4 target feature taps [4, tap_stride_rows, 2304] -> SmemQ8_1 [rows, 288] ----
__global__ void __launch_bounds__(256) df2_pack_taps_q8_1_kernel(
    const float* __restrict__ tap,
    int32_t tap_stride_rows,
    int32_t row0,
    SmemQ8_1* __restrict__ out_q8
) {
    constexpr int kTotalBlocks = 4 * kDf2BlocksPerRow; // 288
    const int r = blockIdx.x;
    const int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (b >= kTotalBlocks) return;
    const int lane = threadIdx.x & 31;
    const int slot = b / kDf2BlocksPerRow;
    const int sb = b - slot * kDf2BlocksPerRow;
    const int64_t tap_stride_floats = (int64_t)tap_stride_rows * kDf2Width;
    barbatos_pdl_wait();
    const float xi = tap[(int64_t)slot * tap_stride_floats + (int64_t)(row0 + r) * kDf2Width + sb * 32 + lane];
    warp_quantize_q8_1(xi, lane, &out_q8[(int64_t)r * kTotalBlocks + b]);
}

// ---- 4. Commit target context KV to one DFlash2 layer's FP16 ring buffer ----
__global__ void __launch_bounds__(kDf2HeadDim) df2_kv_commit_kernel(
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ k_norm,
    float eps,
    const __grid_constant__ RopeFreq rope,
    const int32_t* __restrict__ pos_dev,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int r = blockIdx.x;
    const int head = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    barbatos_pdl_wait();

    const float x = kb[((int64_t)r * kDf2KvHeads + head) * kDf2HeadDim + d];
    const float ws = warp_sum(x * x);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kDf2HeadDim) + eps);
    const float y = x * inv * k_norm[d];
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    const int32_t p = pos_dev[r];
    double ang = (double)p * rope.inv[pair];
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)ang, &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                               : (y_sh[pair] * sn + y_sh[pair + 64] * cs);

    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kDf2KvHeads + head) * kDf2HeadDim + d;
    k_ring[dst_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t)r * kDf2KvHeads + head) * kDf2HeadDim + d]));
}

// ---- 5. Batched Block inputs (row 0 = normed anchor embed, rows 1..7 = mask_vec per seq) + fused L0 attn_norm + Q8_1 ----
__global__ void __launch_bounds__(256) df2_block_inputs_norm_q8_kernel(
    const uint16_t* __restrict__ emb,
    const int32_t* __restrict__ meta,
    const float* __restrict__ embed_norm,
    float target_eps,
    const float* __restrict__ mask_vec,
    const float* __restrict__ l0_attn_norm,
    float df2_eps,
    float* __restrict__ x_out,
    float* __restrict__ xn_out,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kDf2Width];
    const int row = blockIdx.x;
    const int b = row >> 3;
    const int t = row & 7;
    const int tid = threadIdx.x;
    float* xr = x_out + (int64_t)row * kDf2Width;
    float* xnr = xn_out + (int64_t)row * kDf2Width;
    barbatos_pdl_wait();

    float xv[9];
    if (t == 0) {
        const int32_t anchor = meta[b * 3];
        if (anchor >= 0) {
            const uint16_t* e = emb + (int64_t)anchor * kDf2Width;
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                xv[i] = bf16f(e[tid + i * 256]);
                ss = fmaf(xv[i], xv[i], ss);
            }
            const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + target_eps);
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int c = tid + i * 256;
                xv[i] = xv[i] * inv * embed_norm[c];
                xr[c] = xv[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 9; ++i) {
                const int c = tid + i * 256;
                xv[i] = 0.0f;
                xr[c] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 9; ++i) {
            const int c = tid + i * 256;
            xv[i] = mask_vec[c];
            xr[c] = xv[i];
        }
    }

    // Fused Layer 0 attn_norm -> xn + Q8_1!
    float ss2 = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        ss2 = fmaf(xv[i], xv[i], ss2);
    }
    const float inv2 = rsqrtf(block_sum256(ss2, red) / (float)kDf2Width + df2_eps);
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv2 * l0_attn_norm[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kDf2BlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 6. Batched Dynamic 2-tap group-16 causal pre-conv + fused Q8_1 quantization ----
__global__ void __launch_bounds__(256) df2_conv2_pre_q8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float sh[kDf2Width];
    const int row = blockIdx.x;
    const int t = row & 7;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kDf2Dyn;
    const float* zr = z + (int64_t)row * kDf2Width;
    const float* zp = (t > 0) ? (zr - kDf2Width) : zr;
    barbatos_pdl_wait();

#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4; // / 16
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(base[kDf2Width + c] + dr[kDf2ConvGroups + g], zp[c], acc);
        sh[c] = acc;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kDf2BlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 7. Batched Dynamic 2-tap group-16 causal post-conv + residual add + optional fused RMSNorm + Q8_1 ----
__global__ void __launch_bounds__(256) df2_conv2_post_add_norm_q8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    float* __restrict__ xn_out,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kDf2Width];
    const int row = blockIdx.x;
    const int t = row & 7;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kDf2Dyn + 2 * kDf2ConvGroups;
    const float* b2 = base + 2 * kDf2Width;
    const float* zr = z + (int64_t)row * kDf2Width;
    const float* zp = (t > 0) ? (zr - kDf2Width) : zr;
    float* xr = x + (int64_t)row * kDf2Width;
    barbatos_pdl_wait();

    float xv[9];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(b2[kDf2Width + c] + dr[kDf2ConvGroups + g], zp[c], acc);
        const float v = xr[c] + acc;
        xr[c] = v;
        xv[i] = v;
        if (norm_w) ss = fmaf(v, v, ss);
    }

    if (!norm_w) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + eps);
    float* xnr = xn_out + (int64_t)row * kDf2Width;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kDf2BlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 8. Batched Block QK per-head RMSNorm + NeoX RoPE + per-slot ring KV write ----
__global__ void __launch_bounds__(kDf2HeadDim) df2_block_qk_prep_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float eps,
    const __grid_constant__ RopeFreq rope,
    const int32_t* __restrict__ meta,
    float* __restrict__ q_rot_out,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kDf2HeadDim];
    const int row = blockIdx.x;
    const int b = row >> 3;
    const int t = row & 7;
    const int h = blockIdx.y;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const bool is_q = h < kDf2Heads;
    const int head = is_q ? h : (h - kDf2Heads);
    barbatos_pdl_wait();

    const float xv = is_q ? q[((int64_t)row * kDf2Heads + head) * kDf2HeadDim + d]
                          : kb[((int64_t)row * kDf2KvHeads + head) * kDf2HeadDim + d];
    const float ws = warp_sum(xv * xv);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kDf2HeadDim) + eps);
    const float y = xv * inv * (is_q ? q_norm[d] : k_norm[d]);
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    const int32_t p = meta[b * 3 + 1] + t;
    double ang = (double)p * rope.inv[pair];
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)ang, &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                               : (y_sh[pair] * sn + y_sh[pair + 64] * cs);
    barbatos_pdl_launch_dependents();
    if (is_q) {
        q_rot_out[((int64_t)row * kDf2Heads + head) * kDf2HeadDim + d] = rot;
        return;
    }
    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kDf2KvHeads + head) * kDf2HeadDim + d;
    uint16_t* k_ring = reinterpret_cast<uint16_t*>(__ldg(k_rings_dev + b));
    uint16_t* v_ring = reinterpret_cast<uint16_t*>(__ldg(v_rings_dev + b));
    k_ring[dst_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t)row * kDf2KvHeads + head) * kDf2HeadDim + d]));
}

constexpr int kDf2AttnWarps = 16;

__device__ __forceinline__ float4 load_fp16x4_f32(const uint16_t* ptr) {
    const uint2 u = *reinterpret_cast<const uint2*>(ptr);
    const __half2 h0 = *reinterpret_cast<const __half2*>(&u.x);
    const __half2 h1 = *reinterpret_cast<const __half2*>(&u.y);
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

// ---- 9. Batched 16-Warp Split-K Non-causal sliding-window FlashAttention + uint2 FP16x4 + fused sub-warp Q8_1! ----
// Grid (32 Q heads, batch * 8 block rows) -> 100% slot-agnostic CUDA-Graph-capturable across B=1..4!
__global__ void __launch_bounds__(512) df2_block_attn_q8_kernel(
    const float* __restrict__ q_rot,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    const int32_t* __restrict__ meta,
    int32_t cap_mask,
    int32_t window,
    SmemQ8_1* __restrict__ out_q8
) {
    __shared__ float sm_m[kDf2AttnWarps];
    __shared__ float sm_l[kDf2AttnWarps];
    __shared__ float sm_acc[kDf2AttnWarps][kDf2HeadDim];

    const int head = blockIdx.x;
    const int row = blockIdx.y;
    const int b = row >> 3;
    const int t = row & 7;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int kv_head = head >> 2; // 32 Q / 8 KV = 4

    barbatos_pdl_wait();
    const uint16_t* k_ring = reinterpret_cast<const uint16_t*>(k_rings_dev[b]);
    const uint16_t* v_ring = reinterpret_cast<const uint16_t*>(v_rings_dev[b]);
    const int64_t pos0 = (int64_t)meta[b * 3 + 1];
    const int64_t lo = (int64_t)meta[b * 3 + 2];
    const bool block_win = (lo > 0 && (pos0 - lo) < (int64_t)window - 1);
    const int64_t raw_lo = pos0 + t - (int64_t)window + 1;
    const int64_t k_lo = block_win ? lo : (raw_lo > 0 ? raw_lo : 0);
    const int64_t k_hi = pos0 + kDf2Block; // exclusive: attends to ALL past + ALL 8 block rows!

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float4 qv_raw = *reinterpret_cast<const float4*>(
        q_rot + ((int64_t)row * kDf2Heads + head) * kDf2HeadDim + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t pk = k_lo + warp; pk < k_hi; pk += kDf2AttnWarps) {
        const int64_t cell = pk & (int64_t)cap_mask;
        const int64_t kv_off = (cell * kDf2KvHeads + kv_head) * kDf2HeadDim + lane * 4;
        const float4 kv = load_fp16x4_f32(k_ring + kv_off);
        const float4 vv = load_fp16x4_f32(v_ring + kv_off);

        float dot = fmaf(qv.x, kv.x, fmaf(qv.y, kv.y, fmaf(qv.z, kv.z, qv.w * kv.w)));
        dot = warp_sum(dot);

        if (dot <= m) {
            const float p = __expf(dot - m);
            l += p;
            a0 = fmaf(p, vv.x, a0);
            a1 = fmaf(p, vv.y, a1);
            a2 = fmaf(p, vv.z, a2);
            a3 = fmaf(p, vv.w, a3);
        } else {
            const float alpha = (l > 0.0f) ? __expf(m - dot) : 0.0f;
            m = dot;
            l = fmaf(l, alpha, 1.0f);
            a0 = fmaf(a0, alpha, vv.x);
            a1 = fmaf(a1, alpha, vv.y);
            a2 = fmaf(a2, alpha, vv.z);
            a3 = fmaf(a3, alpha, vv.w);
        }
    }

    if (lane == 0) {
        sm_m[warp] = m;
        sm_l[warp] = l;
    }
    *reinterpret_cast<float4*>(&sm_acc[warp][lane * 4]) = make_float4(a0, a1, a2, a3);
    __syncthreads();

    if (warp == 0) {
        float mg = -INFINITY;
#pragma unroll
        for (int w = 0; w < kDf2AttnWarps; ++w) {
            if (sm_l[w] > 0.0f) mg = fmaxf(mg, sm_m[w]);
        }
        float lg = 0.0f;
        float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
#pragma unroll
        for (int w = 0; w < kDf2AttnWarps; ++w) {
            if (sm_l[w] > 0.0f) {
                const float c = __expf(sm_m[w] - mg);
                lg += sm_l[w] * c;
                const float4 av = *reinterpret_cast<const float4*>(&sm_acc[w][lane * 4]);
                o0 = fmaf(c, av.x, o0);
                o1 = fmaf(c, av.y, o1);
                o2 = fmaf(c, av.z, o2);
                o3 = fmaf(c, av.w, o3);
            }
        }
        const float inv_l = lg > 0.0f ? (1.0f / lg) : 0.0f;
        const float y0 = o0 * inv_l;
        const float y1 = o1 * inv_l;
        const float y2 = o2 * inv_l;
        const float y3 = o3 * inv_l;

        // 8 consecutive lanes hold 32 dims = 1 exact Q8_1 block (3 shuffles total vs 20)!
        float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 4));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
        const float d = (amax > 1e-30f) ? (amax / 127.0f) : 0.0f;
        const float inv_d = (amax > 1e-30f) ? (127.0f / amax) : 0.0f;
        const int32_t q0 = max(-127, min(127, __float2int_rn(y0 * inv_d))) & 0xFF;
        const int32_t q1 = max(-127, min(127, __float2int_rn(y1 * inv_d))) & 0xFF;
        const int32_t q2 = max(-127, min(127, __float2int_rn(y2 * inv_d))) & 0xFF;
        const int32_t q3 = max(-127, min(127, __float2int_rn(y3 * inv_d))) & 0xFF;
        SmemQ8_1* dst = out_q8 + (int64_t)row * (kDf2Heads * 4) + head * 4 + (lane >> 3);
        const int sub = lane & 7;
        barbatos_pdl_launch_dependents();
        dst->qs[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        if (sub == 0) dst->d = d;
    }
}

// ---- 10. Batched Norm draft rows x[b*8 + 1..n_drafts] -> hd[b*n_drafts + d, 2304] + optional Q8_1 ----
__global__ void __launch_bounds__(256) df2_norm_draft_rows_kernel(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    int32_t n_drafts,
    float* __restrict__ hd_out,
    SmemQ8_1* __restrict__ hd_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kDf2Width];
    const int out_r = blockIdx.x;
    const int b = out_r / n_drafts;
    const int d = out_r - b * n_drafts;
    const int tid = threadIdx.x;
    const float* xr = x + (int64_t)(b * kDf2Block + 1 + d) * kDf2Width;
    float* hr = hd_out + (int64_t)out_r * kDf2Width;
    barbatos_pdl_wait();

    float xv[9];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        xv[i] = xr[tid + i * 256];
        ss = fmaf(xv[i], xv[i], ss);
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)kDf2Width + eps);
    if (!hd_q8_out) barbatos_pdl_launch_dependents();
#pragma unroll
    for (int i = 0; i < 9; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        hr[c] = y;
        if (hd_q8_out) sh[c] = y;
    }
    if (hd_q8_out) {
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        SmemQ8_1* qrow = hd_q8_out + (int64_t)out_r * kDf2BlocksPerRow;
        barbatos_pdl_launch_dependents();
        for (int blk = warp; blk < kDf2BlocksPerRow; blk += 8) {
            warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
        }
    }
}

} // namespace

extern "C" {

int32_t barbatos_dflash2_make_mask(
    const uint16_t* emb_bf16,
    int32_t mask_id,
    const float* embed_norm,
    float eps,
    float* mask_out,
    void* stream
) {
    if (mask_id < 0) return (int32_t)cudaErrorInvalidValue;
    df2_make_mask_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(emb_bf16, mask_id, embed_norm, eps, mask_out);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_dflash2_gather_q8_soa_rows(
    const uint16_t* src_bf16,
    const int32_t* ids,
    void* dst_q8_soa,
    int32_t n_short,
    int32_t dim,
    void* stream
) {
    if (n_short <= 0) return 0;
    df2_gather_q8_soa_rows_kernel<<<n_short, 256, 0, (cudaStream_t)stream>>>(
        src_bf16, ids, (uint8_t*)dst_q8_soa, n_short, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_dflash2_pack_taps_q8_1(
    const float* tap,
    int32_t tap_stride_rows,
    int32_t row0,
    int32_t rows,
    void* out_q8_1,
    void* stream
) {
    if (rows <= 0) return 0;
    dim3 grid(rows, 36); // 36 * 8 warps = 288 blocks
    return (int32_t)barbatos_launch_pdl(df2_pack_taps_q8_1_kernel, grid, dim3(256), 0, stream,
        tap, tap_stride_rows, row0, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_dflash2_kv_commit(
    const float* kb,
    const float* vb,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* pos_dev,
    int32_t rows,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kDf2Block) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(rows, kDf2KvHeads);
    return (int32_t)barbatos_launch_pdl(df2_kv_commit_kernel, grid, dim3(kDf2HeadDim), 0, stream,
        kb, vb, k_norm, eps, make_rope_freq(rope_base), pos_dev, k_ring, v_ring, cap - 1);
}

int32_t barbatos_dflash2_block_inputs_norm_q8(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* embed_norm,
    float target_eps,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    int32_t batch,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(df2_block_inputs_norm_q8_kernel, dim3(batch * kDf2Block), dim3(256), 0, stream,
        emb_bf16, meta_dev, embed_norm, target_eps, mask_vec, l0_attn_norm, df2_eps,
        x_out, xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_dflash2_conv2_pre_q8(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(df2_conv2_pre_q8_kernel, dim3(batch * kDf2Block), dim3(256), 0, stream,
        z, dyn, base, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_dflash2_conv2_post_add_norm_q8(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(df2_conv2_post_add_norm_q8_kernel, dim3(batch * kDf2Block), dim3(256), 0, stream,
        z, dyn, base, x, norm_w, eps, xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_dflash2_block_qk_prep(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    int32_t batch,
    float* q_rot_out,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t cap,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kDf2Block) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(batch * kDf2Block, kDf2Heads + kDf2KvHeads);
    return (int32_t)barbatos_launch_pdl(df2_block_qk_prep_kernel, grid, dim3(kDf2HeadDim), 0, stream,
        q, kb, vb, q_norm, k_norm, eps, make_rope_freq(rope_base), meta_dev,
        q_rot_out, k_rings_dev, v_rings_dev, cap - 1);
}

int32_t barbatos_dflash2_block_attn_q8(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch) return (int32_t)cudaErrorInvalidValue;
    if (window <= 0 || cap <= 0 || (cap & (cap - 1)) != 0 || cap < window + kDf2Block) return (int32_t)cudaErrorInvalidValue;
    dim3 grid(kDf2Heads, batch * kDf2Block);
    return (int32_t)barbatos_launch_pdl(df2_block_attn_q8_kernel, grid, dim3(kDf2AttnWarps * 32), 0, stream,
        q_rot, k_rings_dev, v_rings_dev, meta_dev, cap - 1, window, (SmemQ8_1*)out_q8);
}

int32_t barbatos_dflash2_norm_draft_rows(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch || n_drafts <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(df2_norm_draft_rows_kernel, dim3(batch * n_drafts), dim3(256), 0, stream,
        x, norm_w, eps, n_drafts, hd_out, (SmemQ8_1*)hd_q8_out);
}

int32_t barbatos_dflash2_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* col_map,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
) {
    return barbatos_df2::launch_top16(
        logits, n_drafts, n_vocab, n_cols, col_map, cap, scratch, cand_out, tail_lse_out, stream);
}

int32_t barbatos_dflash2_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
) {
    if (batch <= 0 || batch > kDf2MaxBatch || n_drafts <= 0) return 0;
    return barbatos_df2::launch_select(
        meta_dev, cand, tail_lse, g, pred, succ, batch, n_drafts, cap, ids_out, conf_out, stream);
}

} // extern "C"
