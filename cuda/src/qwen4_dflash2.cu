// barbatos/cuda/src/qwen4_dflash2.cu
// Native Blackwell SM 12.0 GPU Kernels for RadixArk/Qwen4-35B-A3B-Dflash2
// (5-layer Block-8 Diffusion Speculative Drafter: H=2048, 16 Q / 2 KV heads, D=128,
//  5 target hidden-state taps [19,23,27,31,35], 2-tap group-16 dynamic convs,
//  rank-256 top-16 bilinear candidate selector, sliding window 2048).

#include "dflash2_common.cuh"

namespace {

using namespace barbatos_df2;

constexpr int kQdfWidth = 2048;
constexpr int kQdfTaps = 5;
constexpr int kQdfBlock = kBlock;
constexpr int kQdfHeads = 16;
constexpr int kQdfKvHeads = 2;
constexpr int kQdfHeadDim = kHeadDim;
constexpr int kQdfConvGroup = kConvGroup;
constexpr int kQdfConvGroups = kQdfWidth / kQdfConvGroup; // 128
constexpr int kQdfDyn = 4 * kQdfConvGroups;               // 512
constexpr int kQdfRank = kRank;
constexpr int kQdfTopK = kTopK;
constexpr int kQdfTopChunk = kTopChunk;
constexpr int kQdfBlocksPerRow = kQdfWidth / 32;          // 64
constexpr int kQdfAttnWarps = 16;
constexpr int kQdfMaxBatch = 24;
// Preserve the reduction order through B=16; for B=17..24 use 1 split
// (0 extra static VRAM; 8*B = 136..192 CTAs already fills Blackwell's 188 SMs).
// This is the neural sub-batch, not necessarily the full verifier width.
constexpr int qdf_splits(int b) {
    return b == 1 ? 16 : (b <= 2 ? 8 : (b <= 4 ? 4 : (b <= 16 ? 2 : 1)));
}
// Tensor Core GQA-8 launches 1 CTA per (kv_head, b, sk) (4x fewer CTAs than scalar),
// so use up to kQdfMaxSplitSlots (32) split-K slots across B=2..16 to keep 64 CTAs active
// on Blackwell's 188 SMs with zero extra static VRAM.
constexpr int qdf_tc_splits(int b) {
    return b <= 2 ? 16 : (b <= 4 ? 8 : (b <= 8 ? 4 : (b <= 16 ? 2 : 1)));
}
constexpr int kQdfMaxSplitSlots = 32;
static_assert([] {
    for (int b = 1; b <= kQdfMaxBatch; ++b) {
        if (b * qdf_splits(b) > kQdfMaxSplitSlots) return false;
        if (b * qdf_tc_splits(b) > kQdfMaxSplitSlots) return false;
    }
    return true;
}(), "DFlash2 split-K workspace too small");

// Static device split-K partial staging for GQA-8 shared-KV DFlash2 block attention.
// Indexed as [b * split_k + sk][row][head] -> (m, l, acc[128]).
__device__ float g_qdf_part_m[kQdfMaxSplitSlots * kQdfBlock * kQdfHeads];
__device__ float g_qdf_part_l[kQdfMaxSplitSlots * kQdfBlock * kQdfHeads];
__device__ float g_qdf_part_acc[kQdfMaxSplitSlots * kQdfBlock * kQdfHeads * kQdfHeadDim];

// ---- 0. Fast GPU BF16 -> 16B-aligned SoA Q8_0 quantizer for drafter weights ----
__global__ void __launch_bounds__(256) qdf2_quantize_bf16_to_q8_soa_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_q8_soa,
    int32_t n_rows,
    int32_t dim
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int n_blocks = dim >> 5;
    const uint16_t* srow = src_bf16 + (int64_t)r * dim;
    int8_t* qs_dst = reinterpret_cast<int8_t*>(dst_q8_soa) + (int64_t)r * dim;
    uint16_t* ds_dst = reinterpret_cast<uint16_t*>(dst_q8_soa + (int64_t)n_rows * dim) + (int64_t)r * n_blocks;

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

// ---- 1. Precompute mask embedding vector [2048] (plain BF16 -> F32, Qwen4 has no embed_norm!) ----
__global__ void __launch_bounds__(256) qdf2_make_mask_kernel(
    const uint16_t* __restrict__ emb,
    int32_t mask_id,
    float* __restrict__ mask_out
) {
    if (mask_id < 0) return;
    const uint16_t* e = emb + (int64_t)mask_id * kQdfWidth;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = threadIdx.x + i * 256;
        mask_out[c] = bf16f(e[c]);
    }
}

// ---- 2. Pack 5 target feature taps [5, tap_stride_rows, 2048] -> SmemQ8_1 [rows, 320] ----
__global__ void __launch_bounds__(256) qdf2_pack_taps_q8_1_kernel(
    const float* __restrict__ tap,
    int32_t tap_stride_rows,
    int32_t row0,
    SmemQ8_1* __restrict__ out_q8
) {
    constexpr int kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    const int r = blockIdx.x;
    const int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (b >= kTotalBlocks) return;
    const int lane = threadIdx.x & 31;
    const int slot = b / kQdfBlocksPerRow;
    const int sb = b - slot * kQdfBlocksPerRow;
    const int64_t tap_stride_floats = (int64_t)tap_stride_rows * kQdfWidth;
    barbatos_pdl_wait();
    const float xi = tap[(int64_t)slot * tap_stride_floats + (int64_t)(row0 + r) * kQdfWidth + sb * 32 + lane];
    warp_quantize_q8_1(xi, lane, &out_q8[(int64_t)r * kTotalBlocks + b]);
}

// Indexed variant for batched multi-lane tap commits: commit_meta[r * 3 + 0] = src_row.
__global__ void __launch_bounds__(256) qdf2_pack_taps_q8_1_indexed_kernel(
    const float* __restrict__ tap,
    int32_t tap_stride_rows,
    const int32_t* __restrict__ commit_meta,
    SmemQ8_1* __restrict__ out_q8
) {
    constexpr int kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    const int r = blockIdx.x;
    const int b = blockIdx.y * 8 + (threadIdx.x >> 5);
    if (b >= kTotalBlocks) return;
    const int lane = threadIdx.x & 31;
    const int slot = b / kQdfBlocksPerRow;
    const int sb = b - slot * kQdfBlocksPerRow;
    const int64_t tap_stride_floats = (int64_t)tap_stride_rows * kQdfWidth;
    barbatos_pdl_wait();
    const int32_t src_row = commit_meta[r * 3];
    const float xi = tap[(int64_t)slot * tap_stride_floats + (int64_t)src_row * kQdfWidth + sb * 32 + lane];
    warp_quantize_q8_1(xi, lane, &out_q8[(int64_t)r * kTotalBlocks + b]);
}

// ---- 3. Commit target context KV to one Qwen4 DFlash2 layer's FP16 ring buffer (2 KV heads x 128) ----
__global__ void __launch_bounds__(kQdfHeadDim) qdf2_kv_commit_kernel(
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ k_norm,
    float eps,
    const __grid_constant__ RopeFreq rope,
    int32_t pos0,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kQdfHeadDim];
    const int r = blockIdx.x;
    const int head = blockIdx.y; // 0..1
    const int d = threadIdx.x;   // 0..127
    const int lane = d & 31;
    const int warp = d >> 5;
    barbatos_pdl_wait();

    const float x = kb[((int64_t)r * kQdfKvHeads + head) * kQdfHeadDim + d];
    const float ws = warp_sum(x * x);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kQdfHeadDim) + eps);
    const float y = x * inv * k_norm[d];
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    const int32_t p = pos0 + r;
    double ang = (double)p * rope.inv[pair];
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)ang, &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                               : (y_sh[pair] * sn + y_sh[pair + 64] * cs);

    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kQdfKvHeads + head) * kQdfHeadDim + d;
    k_ring[dst_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t)r * kQdfKvHeads + head) * kQdfHeadDim + d]));
}

// Fused all-layers, multi-lane KV commit: grid = (total_rows, n_layers * kQdfKvHeads), block = 128.
// kb/vb layout: [n_layers, total_rows, kQdfKvHeads, kQdfHeadDim].
// commit_meta[r * 3 + {0,1,2}] = {src_row, dst_pos, lane_idx}.
__global__ void __launch_bounds__(kQdfHeadDim) qdf2_kv_commit_all_layers_batch_kernel(
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const uint64_t* __restrict__ k_norm_ptrs,
    float eps,
    const __grid_constant__ RopeFreq rope,
    const int32_t* __restrict__ commit_meta,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    int32_t batch,
    int32_t total_rows,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kQdfHeadDim];
    const int r = blockIdx.x;
    const int lh = blockIdx.y;
    const int l = lh / kQdfKvHeads;
    const int head = lh - l * kQdfKvHeads;
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    barbatos_pdl_wait();

    const int64_t kv_off = (((int64_t)l * total_rows + r) * kQdfKvHeads + head) * kQdfHeadDim + d;
    const float* k_norm = reinterpret_cast<const float*>(k_norm_ptrs[l]);
    const float x = kb[kv_off];
    const float ws = warp_sum(x * x);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kQdfHeadDim) + eps);
    const float y = x * inv * k_norm[d];
    y_sh[d] = y;
    __syncthreads();

    const int pair = d & 63;
    const int32_t p = commit_meta[r * 3 + 1];
    const int32_t lane_idx = commit_meta[r * 3 + 2];
    double ang = (double)p * rope.inv[pair];
    ang -= 6.28318530717958647692 * rint(ang * 0.15915494309189533577);
    float sn = 0.0f, cs = 1.0f;
    sincosf((float)ang, &sn, &cs);
    const float rot = (d < 64) ? (y_sh[pair] * cs - y_sh[pair + 64] * sn)
                               : (y_sh[pair] * sn + y_sh[pair + 64] * cs);

    uint16_t* k_ring = reinterpret_cast<uint16_t*>(k_rings_dev[(int64_t)l * batch + lane_idx]);
    uint16_t* v_ring = reinterpret_cast<uint16_t*>(v_rings_dev[(int64_t)l * batch + lane_idx]);
    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kQdfKvHeads + head) * kQdfHeadDim + d;
    k_ring[dst_off] = __half_as_ushort(__float2half_rn(rot));
    v_ring[dst_off] = __half_as_ushort(__float2half_rn(vb[kv_off]));
}

// ---- 4. Block-8 inputs (row 0 = raw BF16 anchor embed, rows 1..7 = mask_vec) + fused L0 attn_norm + Q8_1 ----
// Supports both B=1 and batched B=1..16 (`row = b * 8 + t`, `meta[b * 3]`).
__global__ void __launch_bounds__(256) qdf2_block_inputs_norm_q8_kernel(
    const uint16_t* __restrict__ emb,
    const int32_t* __restrict__ meta, // [batch, 3]: [anchor_id, pos0, lo]
    const float* __restrict__ mask_vec,
    const float* __restrict__ l0_attn_norm,
    float df2_eps,
    float* __restrict__ x_out,
    float* __restrict__ xn_out,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kQdfWidth];
    const int row = blockIdx.x; // 0 .. batch*8 - 1
    const int b = row >> 3;
    const int t = row & 7;
    const int tid = threadIdx.x;
    float* xr = x_out + (int64_t)row * kQdfWidth;
    float* xnr = xn_out + (int64_t)row * kQdfWidth;
    barbatos_pdl_wait();

    float xv[8];
    if (t == 0) {
        const int32_t anchor = meta[b * 3];
        if (anchor >= 0) {
            const uint16_t* e = emb + (int64_t)anchor * kQdfWidth;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = tid + i * 256;
                xv[i] = bf16f(e[c]);
                xr[c] = xv[i];
            }
        } else {
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const int c = tid + i * 256;
                xv[i] = 0.0f;
                xr[c] = 0.0f;
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int c = tid + i * 256;
            xv[i] = mask_vec[c];
            xr[c] = xv[i];
        }
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) ss = fmaf(xv[i], xv[i], ss);
    const float inv = rsqrtf(block_sum256(ss, red) / (float)kQdfWidth + df2_eps);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * l0_attn_norm[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kQdfBlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kQdfBlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 5. Dynamic 2-tap group-16 causal pre-conv + fused Q8_1 quantization ----
__global__ void __launch_bounds__(256) qdf2_conv2_pre_q8_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float sh[kQdfWidth];
    const int row = blockIdx.x;
    const int t = row & 7;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kQdfDyn;
    const float* zr = z + (int64_t)row * kQdfWidth;
    const float* zp = (t > 0) ? (zr - kQdfWidth) : zr;
    barbatos_pdl_wait();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4; // / 16
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(base[kQdfWidth + c] + dr[kQdfConvGroups + g], zp[c], acc);
        sh[c] = acc;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kQdfBlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kQdfBlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 5b. Strided/pruned dynamic 2-tap group-16 causal pre-conv + fused Q8_1 (Layer-4 dead-row prune) ----
// Processes `batch * rows_per_blk` packed rows (`1 <= rows_per_blk <= 8`), bit-exact with
// `qdf2_conv2_pre_q8_kernel` on active rows `t = 0..rows_per_blk-1` of every lane `b`.
__global__ void __launch_bounds__(256) qdf2_conv2_pre_q8_strided_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    int32_t rows_per_blk,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float sh[kQdfWidth];
    const int row = blockIdx.x; // 0 .. batch * rows_per_blk - 1
    const int t = row % rows_per_blk;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kQdfDyn;
    const float* zr = z + (int64_t)row * kQdfWidth;
    const float* zp = (t > 0) ? (zr - kQdfWidth) : zr;
    barbatos_pdl_wait();

#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4;
        float acc = (base[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(base[kQdfWidth + c] + dr[kQdfConvGroups + g], zp[c], acc);
        sh[c] = acc;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kQdfBlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kQdfBlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 6. Dynamic 2-tap group-16 causal post-conv + residual add + optional fused RMSNorm + Q8_1 ----
__global__ void __launch_bounds__(256) qdf2_conv2_post_add_norm_q8_kernel(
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
    __shared__ float sh[kQdfWidth];
    const int row = blockIdx.x;
    const int t = row & 7;
    const int tid = threadIdx.x;
    const float* dr = dyn + (int64_t)row * kQdfDyn + 2 * kQdfConvGroups;
    const float* b2 = base + 2 * kQdfWidth;
    const float* zr = z + (int64_t)row * kQdfWidth;
    const float* zp = (t > 0) ? (zr - kQdfWidth) : zr;
    float* xr = x + (int64_t)row * kQdfWidth;
    barbatos_pdl_wait();

    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(b2[kQdfWidth + c] + dr[kQdfConvGroups + g], zp[c], acc);
        const float v = xr[c] + acc;
        xr[c] = v;
        xv[i] = v;
        if (norm_w) ss = fmaf(v, v, ss);
    }

    if (!norm_w) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const float inv = rsqrtf(block_sum256(ss, red) / (float)kQdfWidth + eps);
    float* xnr = xn_out + (int64_t)row * kQdfWidth;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kQdfBlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kQdfBlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 6b. Strided/pruned dynamic 2-tap causal post-conv + residual add into full-stride x + optional RMSNorm + Q8_1 ----
// `z`, `xn_out`, `act_q8_out` use packed stride `rows_per_blk`; `dyn` uses `dyn_stride_per_blk`
// (8 after pre-attn `conv_a`, or `rows_per_blk` after pruned `conv_f`); `x` always uses full
// `kQdfBlock = 8` stride so `qdf2_norm_draft_rows_kernel` reads `x[b*8 + 1..=n_drafts]` untouched.
__global__ void __launch_bounds__(256) qdf2_conv2_post_add_norm_q8_strided_kernel(
    const float* __restrict__ z,
    const float* __restrict__ dyn,
    const float* __restrict__ base,
    float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    int32_t rows_per_blk,
    int32_t dyn_stride_per_blk,
    float* __restrict__ xn_out,
    SmemQ8_1* __restrict__ act_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kQdfWidth];
    const int row = blockIdx.x; // 0 .. batch * rows_per_blk - 1
    const int b = row / rows_per_blk;
    const int t = row - b * rows_per_blk;
    const int tid = threadIdx.x;
    const int dyn_row = b * dyn_stride_per_blk + t;
    const int x_row = b * kQdfBlock + t;
    const float* dr = dyn + (int64_t)dyn_row * kQdfDyn + 2 * kQdfConvGroups;
    const float* b2 = base + 2 * kQdfWidth;
    const float* zr = z + (int64_t)row * kQdfWidth;
    const float* zp = (t > 0) ? (zr - kQdfWidth) : zr;
    float* xr = x + (int64_t)x_row * kQdfWidth;
    barbatos_pdl_wait();

    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const int g = c >> 4;
        float acc = (b2[c] + dr[g]) * zr[c];
        if (t > 0) acc = fmaf(b2[kQdfWidth + c] + dr[kQdfConvGroups + g], zp[c], acc);
        const float v = xr[c] + acc;
        xr[c] = v;
        xv[i] = v;
        if (norm_w) ss = fmaf(v, v, ss);
    }

    if (!norm_w) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const float inv = rsqrtf(block_sum256(ss, red) / (float)kQdfWidth + eps);
    float* xnr = xn_out + (int64_t)row * kQdfWidth;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        xnr[c] = y;
        sh[c] = y;
    }
    __syncthreads();

    const int warp = tid >> 5;
    const int lane = tid & 31;
    SmemQ8_1* qrow = act_q8_out + (int64_t)row * kQdfBlocksPerRow;
    barbatos_pdl_launch_dependents();
    for (int blk = warp; blk < kQdfBlocksPerRow; blk += 8) {
        warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
    }
}

// ---- 7. Block-8 QK per-head RMSNorm + NeoX RoPE + ring KV write (16 Q + 2 KV heads, B=1..12) ----
__global__ void __launch_bounds__(kQdfHeadDim) qdf2_block_qk_prep_kernel(
    const float* __restrict__ q,
    const float* __restrict__ kb,
    const float* __restrict__ vb,
    const float* __restrict__ q_norm,
    const float* __restrict__ k_norm,
    float eps,
    const __grid_constant__ RopeFreq rope,
    const int32_t* __restrict__ meta,
    float* __restrict__ q_rot_out,
    uint16_t* __restrict__ k_ring,
    uint16_t* __restrict__ v_ring,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    int32_t cap_mask
) {
    __shared__ float red[4];
    __shared__ float y_sh[kQdfHeadDim];
    const int row = blockIdx.x;
    const int b = row >> 3;
    const int t = row & 7;
    const int h = blockIdx.y; // 0..17
    const int d = threadIdx.x;
    const int lane = d & 31;
    const int warp = d >> 5;
    const bool is_q = h < kQdfHeads;
    const int head = is_q ? h : (h - kQdfHeads);
    barbatos_pdl_wait();

    const float xv = is_q ? q[((int64_t)row * kQdfHeads + head) * kQdfHeadDim + d]
                          : kb[((int64_t)row * kQdfKvHeads + head) * kQdfHeadDim + d];
    const float ws = warp_sum(xv * xv);
    if (lane == 0) red[warp] = ws;
    __syncthreads();
    const float inv = rsqrtf((red[0] + red[1] + red[2] + red[3]) * (1.0f / (float)kQdfHeadDim) + eps);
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
        q_rot_out[((int64_t)row * kQdfHeads + head) * kQdfHeadDim + d] = rot;
        return;
    }
    uint16_t* kr = k_rings_dev ? reinterpret_cast<uint16_t*>(k_rings_dev[b]) : k_ring;
    uint16_t* vr = v_rings_dev ? reinterpret_cast<uint16_t*>(v_rings_dev[b]) : v_ring;
    const int64_t cell = (int64_t)(p & cap_mask);
    const int64_t dst_off = (cell * kQdfKvHeads + head) * kQdfHeadDim + d;
    kr[dst_off] = __half_as_ushort(__float2half_rn(rot));
    vr[dst_off] = __half_as_ushort(__float2half_rn(vb[((int64_t)row * kQdfKvHeads + head) * kQdfHeadDim + d]));
}

// ---- 8. GQA-8 Shared-KV Split-K Non-Causal Sliding-Window FlashAttention + fused Q8_1 (B=1..12) ----
// 16 warps per CTA = 2 rows x 8 GQA Q-heads sharing every K/V tile loaded cooperatively into SMEM ->
// 16x fewer KV ring reads & FP16->FP32 unpacks!
// Grid: (kQdfKvHeads=2, 4 row-pairs, batch * split_k), Block: 512.
__global__ void __launch_bounds__(512) qdf2_block_attn_gqa8_part_kernel(
    const float* __restrict__ q_rot,
    const uint16_t* __restrict__ k_ring_single,
    const uint16_t* __restrict__ v_ring_single,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    const int32_t* __restrict__ meta,
    int32_t cap_mask,
    int32_t window,
    int32_t split_k
) {
    __shared__ float s_k[16][kQdfHeadDim]; // 8 KiB
    __shared__ float s_v[16][kQdfHeadDim]; // 8 KiB

    const int kv_head = blockIdx.x;         // 0..1
    const int rpair = blockIdx.y;           // 0..3 -> rows (2*rpair, 2*rpair+1)
    const int b_sk = blockIdx.z;
    const int b = b_sk / split_k;
    const int sk = b_sk % split_k;

    const int warp = threadIdx.x >> 5;      // 0..15 -> (local_r = warp>>3, qh = warp&7)
    const int lane = threadIdx.x & 31;
    const int local_r = warp >> 3;          // 0..1
    const int row_in_blk = rpair * 2 + local_r; // 0..7
    const int global_row = b * kQdfBlock + row_in_blk;
    const int head = kv_head * 8 + (warp & 7);  // 0..15

    barbatos_pdl_wait();
    const int64_t pos0 = (int64_t)meta[b * 3 + 1];
    const int64_t lo = (int64_t)meta[b * 3 + 2];
    const bool block_win = (lo > 0 && (pos0 - lo) < (int64_t)window - 1);
    const int64_t raw_lo0 = pos0 + (rpair * 2) - (int64_t)window + 1;
    const int64_t k_lo_pair = block_win ? lo : (raw_lo0 > 0 ? raw_lo0 : 0);
    const int64_t raw_lo_me = pos0 + row_in_blk - (int64_t)window + 1;
    const int64_t k_lo_me = block_win ? lo : (raw_lo_me > 0 ? raw_lo_me : 0);
    const int64_t k_hi = pos0 + kQdfBlock;

    const int64_t total_k = k_hi - k_lo_pair;
    const int64_t k_start = k_lo_pair + (total_k * sk) / split_k;
    const int64_t k_end = k_lo_pair + (total_k * (sk + 1)) / split_k;

    const int slot_idx = ((b_sk * kQdfBlock + row_in_blk) * kQdfHeads) + head;
    if (k_start >= k_end) {
        if (lane == 0) {
            g_qdf_part_m[slot_idx] = -INFINITY;
            g_qdf_part_l[slot_idx] = 0.0f;
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const uint16_t* kr = k_rings_dev ? reinterpret_cast<const uint16_t*>(k_rings_dev[b]) : k_ring_single;
    const uint16_t* vr = v_rings_dev ? reinterpret_cast<const uint16_t*>(v_rings_dev[b]) : v_ring_single;

    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float4 qv_raw = *reinterpret_cast<const float4*>(
        q_rot + ((int64_t)global_row * kQdfHeads + head) * kQdfHeadDim + lane * 4);
    const float4 qv = make_float4(qv_raw.x * scale, qv_raw.y * scale, qv_raw.z * scale, qv_raw.w * scale);

    float m = -INFINITY;
    float l = 0.0f;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    for (int64_t pk0 = k_start; pk0 < k_end; pk0 += 16) {
        const int n_t = (int)min((int64_t)16, k_end - pk0);
        // All 16 warps cooperatively load 16 K/V tokens into SMEM (each warp loads 1 token x 128 dims!)
        if (warp < n_t) {
            const int64_t cell = (pk0 + warp) & (int64_t)cap_mask;
            const int64_t kv_off = (cell * kQdfKvHeads + kv_head) * kQdfHeadDim + lane * 4;
            *reinterpret_cast<float4*>(&s_k[warp][lane * 4]) = load_fp16x4_f32(kr + kv_off);
            *reinterpret_cast<float4*>(&s_v[warp][lane * 4]) = load_fp16x4_f32(vr + kv_off);
        }
        __syncthreads();
        for (int u = 0; u < n_t; ++u) {
            if (pk0 + u < k_lo_me) continue;
            const float4 kv = *reinterpret_cast<const float4*>(&s_k[u][lane * 4]);
            const float4 vv = *reinterpret_cast<const float4*>(&s_v[u][lane * 4]);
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
        __syncthreads();
    }

    if (lane == 0) {
        g_qdf_part_m[slot_idx] = m;
        g_qdf_part_l[slot_idx] = l;
    }
    *reinterpret_cast<float4*>(g_qdf_part_acc + (size_t)slot_idx * kQdfHeadDim + lane * 4) =
        make_float4(a0, a1, a2, a3);
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ---- 8b. FP16 Tensor Core `m16n8k16` GQA-8 Shared-KV Split-K DFlash2 Block Attention ----
// 1 CTA per (kv_head, b, split_k), 4 warps (128 threads):
//   - Loads all 8 block rows x 8 GQA Q-heads = 64 Q vectors ONCE into warp registers (16 Q/warp)
//   - Streams FP16 K/V ring tiles (BK=16 or BK=32) ONCE with cp.async double-buffering + XOR-swizzled
//     bank-conflict-free SMEM -> 4x fewer KV ring reads than the scalar rpair-split kernel!
//   - Computes Q*K^T and P*V on Blackwell Tensor Cores (mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32)
//     with register-resident online softmax (zero SMEM round-trip for S/P!).
//   - Produces exact same g_qdf_part_{m,l,acc} layout for qdf2_block_attn_gqa8_merge_q8_kernel!
__device__ __forceinline__ void qdf2_cp_async_cg_16(void* smem_ptr, const void* gmem_ptr) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(gmem_ptr));
}

__device__ __forceinline__ void qdf2_mma_m16n8k16_f16(
    float& c0, float& c1, float& c2, float& c3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1
) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(c0), "+f"(c1), "+f"(c2), "+f"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)
    );
}

template <int BK>
__global__ void __launch_bounds__(128, BK == 16 ? 4 : 3) qdf2_block_attn_gqa8_tc_part_kernel(
    const float* __restrict__ q_rot,
    const uint16_t* __restrict__ k_ring_single,
    const uint16_t* __restrict__ v_ring_single,
    const uint64_t* __restrict__ k_rings_dev,
    const uint64_t* __restrict__ v_rings_dev,
    const int32_t* __restrict__ meta,
    int32_t cap_mask,
    int32_t window,
    int32_t split_k
) {
    static_assert(BK == 16 || BK == 32, "BK must be 16 or 32");
    constexpr int BK_NT = BK / 8;     // 2 (BK=16) or 4 (BK=32)
    constexpr int kChunks = BK * 16;  // 16 uint4 (128 FP16) per token

    // Double-buffered XOR-swizzled FP16 SMEM: chunk `c` of token `tok` stored at `c ^ (tok & 7)`.
    __shared__ __align__(16) uint4 s_k[2][BK][16];
    __shared__ __align__(16) uint4 s_v[2][BK][16];

    const int kv_head = blockIdx.x; // 0..1
    const int b_sk = blockIdx.y;    // 0 .. batch * split_k - 1
    const int b = b_sk / split_k;
    const int sk = b_sk - b * split_k;

    const int tid = threadIdx.x;    // 0..127
    const int warp = tid >> 5;      // 0..3 -> block rows (2*warp, 2*warp+1) x all 8 GQA Q-heads
    const int lane = tid & 31;      // 0..31
    const int grp = lane >> 2;      // 0..7 -> GQA Q-head offset within kv_head
    const int t4 = lane & 3;        // 0..3

    const int row0_in_blk = warp * 2;
    const int row1_in_blk = row0_in_blk + 1;
    const int head = kv_head * 8 + grp;
    const int slot0 = ((b_sk * kQdfBlock + row0_in_blk) * kQdfHeads) + head;
    const int slot1 = ((b_sk * kQdfBlock + row1_in_blk) * kQdfHeads) + head;

    barbatos_pdl_wait();
    const int64_t pos0 = (int64_t)meta[b * 3 + 1];
    const int64_t lo = (int64_t)meta[b * 3 + 2];
    const bool block_win = (lo > 0 && (pos0 - lo) < (int64_t)window - 1);
    const int64_t raw_lo_blk = pos0 - (int64_t)window + 1;
    const int64_t k_lo_blk = block_win ? lo : (raw_lo_blk > 0 ? raw_lo_blk : 0);
    const int64_t k_hi = pos0 + kQdfBlock;

    const int64_t total_k = k_hi - k_lo_blk;
    const int64_t k_start = k_lo_blk + (total_k * sk) / split_k;
    const int64_t k_end = k_lo_blk + (total_k * (sk + 1)) / split_k;

    if (k_start >= k_end) {
        if (t4 == 0) {
            g_qdf_part_m[slot0] = -INFINITY;
            g_qdf_part_l[slot0] = 0.0f;
            g_qdf_part_m[slot1] = -INFINITY;
            g_qdf_part_l[slot1] = 0.0f;
        }
        __syncthreads();
        barbatos_pdl_launch_dependents();
        return;
    }

    const int64_t raw_lo0 = pos0 + row0_in_blk - (int64_t)window + 1;
    const int64_t raw_lo1 = pos0 + row1_in_blk - (int64_t)window + 1;
    const int64_t k_lo0 = block_win ? lo : (raw_lo0 > 0 ? raw_lo0 : 0);
    const int64_t k_lo1 = block_win ? lo : (raw_lo1 > 0 ? raw_lo1 : 0);

    const uint16_t* kr = k_rings_dev ? reinterpret_cast<const uint16_t*>(k_rings_dev[b]) : k_ring_single;
    const uint16_t* vr = v_rings_dev ? reinterpret_cast<const uint16_t*>(v_rings_dev[b]) : v_ring_single;

    // Load all 16 Q vectors for this warp ONCE into FP16 MMA A-fragment registers (32 regs/thread).
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    const float* q_ptr0 = q_rot + ((int64_t)(b * kQdfBlock + row0_in_blk) * kQdfHeads + head) * kQdfHeadDim;
    const float* q_ptr1 = q_rot + ((int64_t)(b * kQdfBlock + row1_in_blk) * kQdfHeads + head) * kQdfHeadDim;
    uint32_t q_reg[8][4];
#pragma unroll
    for (int kd = 0; kd < 8; ++kd) {
        const int d0 = kd * 16 + t4 * 2;
        const float2 q00 = *reinterpret_cast<const float2*>(q_ptr0 + d0);
        const float2 q01 = *reinterpret_cast<const float2*>(q_ptr0 + d0 + 8);
        const float2 q10 = *reinterpret_cast<const float2*>(q_ptr1 + d0);
        const float2 q11 = *reinterpret_cast<const float2*>(q_ptr1 + d0 + 8);
        const __half2 h0 = __floats2half2_rn(q00.x * scale, q00.y * scale);
        const __half2 h1 = __floats2half2_rn(q10.x * scale, q10.y * scale);
        const __half2 h2 = __floats2half2_rn(q01.x * scale, q01.y * scale);
        const __half2 h3 = __floats2half2_rn(q11.x * scale, q11.y * scale);
        q_reg[kd][0] = *reinterpret_cast<const uint32_t*>(&h0);
        q_reg[kd][1] = *reinterpret_cast<const uint32_t*>(&h1);
        q_reg[kd][2] = *reinterpret_cast<const uint32_t*>(&h2);
        q_reg[kd][3] = *reinterpret_cast<const uint32_t*>(&h3);
    }

    float m0 = -INFINITY, l0 = 0.0f;
    float m1 = -INFINITY, l1 = 0.0f;
    float o_acc[16][4];
#pragma unroll
    for (int nd = 0; nd < 16; ++nd) {
        o_acc[nd][0] = 0.0f;
        o_acc[nd][1] = 0.0f;
        o_acc[nd][2] = 0.0f;
        o_acc[nd][3] = 0.0f;
    }

    auto issue_kv_tile = [&](int stage, int64_t pk0) {
        const int n_t = (int)min((int64_t)BK, k_end - pk0);
#pragma unroll
        for (int idx = tid; idx < kChunks; idx += 128) {
            const int tok = idx >> 4;
            const int c = idx & 15;
            const int c_swiz = c ^ (tok & 7);
            if (tok < n_t) {
                const int64_t cell = (pk0 + tok) & (int64_t)cap_mask;
                const int64_t kv_off = (cell * kQdfKvHeads + kv_head) * kQdfHeadDim + (c << 3);
                qdf2_cp_async_cg_16(&s_k[stage][tok][c_swiz], kr + kv_off);
                qdf2_cp_async_cg_16(&s_v[stage][tok][c_swiz], vr + kv_off);
            } else {
                s_k[stage][tok][c_swiz] = make_uint4(0u, 0u, 0u, 0u);
                s_v[stage][tok][c_swiz] = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        asm volatile("cp.async.commit_group;\n" ::: "memory");
    };

    const int n_tiles = (int)((k_end - k_start + BK - 1) / BK);
    issue_kv_tile(0, k_start);

    for (int tile = 0; tile < n_tiles; ++tile) {
        const int cur = tile & 1;
        const int nxt = cur ^ 1;
        const int64_t pk0 = k_start + (int64_t)tile * BK;
        if (tile + 1 < n_tiles) {
            issue_kv_tile(nxt, pk0 + BK);
            asm volatile("cp.async.wait_group 1;\n" ::: "memory");
        } else {
            asm volatile("cp.async.wait_group 0;\n" ::: "memory");
        }
        __syncthreads();

        // 1. S[16, BK] = Q[16, 128] @ K[BK, 128]^T
        float s_acc[BK_NT][4];
#pragma unroll
        for (int nt = 0; nt < BK_NT; ++nt) {
            s_acc[nt][0] = 0.0f; s_acc[nt][1] = 0.0f;
            s_acc[nt][2] = 0.0f; s_acc[nt][3] = 0.0f;
        }
#pragma unroll
        for (int kd = 0; kd < 8; ++kd) {
            const uint32_t a0 = q_reg[kd][0];
            const uint32_t a1 = q_reg[kd][1];
            const uint32_t a2 = q_reg[kd][2];
            const uint32_t a3 = q_reg[kd][3];
#pragma unroll
            for (int kpair = 0; kpair < BK_NT / 2; ++kpair) {
                const int k_tok = kpair * 16 + ((lane >> 4) << 3) + (lane & 7);
                const int c_col = kd * 2 + ((lane >> 3) & 1);
                const uint32_t smem_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_k[cur][k_tok][c_col ^ (k_tok & 7)]));
                uint32_t b00, b01, b10, b11;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                    : "r"(smem_addr)
                );
                const int nt0 = kpair * 2;
                const int nt1 = nt0 + 1;
                qdf2_mma_m16n8k16_f16(
                    s_acc[nt0][0], s_acc[nt0][1], s_acc[nt0][2], s_acc[nt0][3],
                    a0, a1, a2, a3, b00, b01);
                qdf2_mma_m16n8k16_f16(
                    s_acc[nt1][0], s_acc[nt1][1], s_acc[nt1][2], s_acc[nt1][3],
                    a0, a1, a2, a3, b10, b11);
            }
        }

        // 2. Exact sliding-window lower bound & split upper bound masking + register online softmax.
        const bool need_mask = (pk0 < k_lo1) || (pk0 + BK > k_end);
        if (need_mask) {
#pragma unroll
            for (int nt = 0; nt < BK_NT; ++nt) {
                const int64_t kc0 = pk0 + nt * 8 + t4 * 2;
                const int64_t kc1 = kc0 + 1;
                if (kc0 < k_lo0 || kc0 >= k_end) s_acc[nt][0] = -INFINITY;
                if (kc1 < k_lo0 || kc1 >= k_end) s_acc[nt][1] = -INFINITY;
                if (kc0 < k_lo1 || kc0 >= k_end) s_acc[nt][2] = -INFINITY;
                if (kc1 < k_lo1 || kc1 >= k_end) s_acc[nt][3] = -INFINITY;
            }
        }

        float tm0 = -INFINITY, tm1 = -INFINITY;
#pragma unroll
        for (int nt = 0; nt < BK_NT; ++nt) {
            tm0 = fmaxf(tm0, fmaxf(s_acc[nt][0], s_acc[nt][1]));
            tm1 = fmaxf(tm1, fmaxf(s_acc[nt][2], s_acc[nt][3]));
        }
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 1));
        tm0 = fmaxf(tm0, __shfl_xor_sync(0xffffffffu, tm0, 2));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 1));
        tm1 = fmaxf(tm1, __shfl_xor_sync(0xffffffffu, tm1, 2));

        const float new_m0 = fmaxf(m0, tm0);
        const float new_m1 = fmaxf(m1, tm1);
        const float alpha0 = (l0 > 0.0f && isfinite(new_m0)) ? __expf(m0 - new_m0) : 0.0f;
        const float alpha1 = (l1 > 0.0f && isfinite(new_m1)) ? __expf(m1 - new_m1) : 0.0f;
        l0 *= alpha0;
        l1 *= alpha1;
#pragma unroll
        for (int nd = 0; nd < 16; ++nd) {
            o_acc[nd][0] *= alpha0;
            o_acc[nd][1] *= alpha0;
            o_acc[nd][2] *= alpha1;
            o_acc[nd][3] *= alpha1;
        }
        m0 = new_m0;
        m1 = new_m1;

        float tl0 = 0.0f, tl1 = 0.0f;
        uint32_t p_reg[BK_NT / 2][4];
#pragma unroll
        for (int ks = 0; ks < BK_NT / 2; ++ks) {
            const int nt0 = ks * 2;
            const int nt1 = nt0 + 1;
            const float p00 = isfinite(s_acc[nt0][0]) ? __expf(s_acc[nt0][0] - m0) : 0.0f;
            const float p01 = isfinite(s_acc[nt0][1]) ? __expf(s_acc[nt0][1] - m0) : 0.0f;
            const float p02 = isfinite(s_acc[nt0][2]) ? __expf(s_acc[nt0][2] - m1) : 0.0f;
            const float p03 = isfinite(s_acc[nt0][3]) ? __expf(s_acc[nt0][3] - m1) : 0.0f;
            const float p10 = isfinite(s_acc[nt1][0]) ? __expf(s_acc[nt1][0] - m0) : 0.0f;
            const float p11 = isfinite(s_acc[nt1][1]) ? __expf(s_acc[nt1][1] - m0) : 0.0f;
            const float p12 = isfinite(s_acc[nt1][2]) ? __expf(s_acc[nt1][2] - m1) : 0.0f;
            const float p13 = isfinite(s_acc[nt1][3]) ? __expf(s_acc[nt1][3] - m1) : 0.0f;
            tl0 += (p00 + p01) + (p10 + p11);
            tl1 += (p02 + p03) + (p12 + p13);
            const __half2 h0 = __floats2half2_rn(p00, p01);
            const __half2 h1 = __floats2half2_rn(p02, p03);
            const __half2 h2 = __floats2half2_rn(p10, p11);
            const __half2 h3 = __floats2half2_rn(p12, p13);
            p_reg[ks][0] = *reinterpret_cast<const uint32_t*>(&h0);
            p_reg[ks][1] = *reinterpret_cast<const uint32_t*>(&h1);
            p_reg[ks][2] = *reinterpret_cast<const uint32_t*>(&h2);
            p_reg[ks][3] = *reinterpret_cast<const uint32_t*>(&h3);
        }
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 1);
        tl0 += __shfl_xor_sync(0xffffffffu, tl0, 2);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 1);
        tl1 += __shfl_xor_sync(0xffffffffu, tl1, 2);
        l0 += tl0;
        l1 += tl1;

        // 3. O[16, 128] += P[16, BK] @ V[BK, 128] via ldmatrix.x4.trans + m16n8k16
#pragma unroll
        for (int ks = 0; ks < BK_NT / 2; ++ks) {
            const uint32_t p0 = p_reg[ks][0];
            const uint32_t p1 = p_reg[ks][1];
            const uint32_t p2 = p_reg[ks][2];
            const uint32_t p3 = p_reg[ks][3];
#pragma unroll
            for (int dpair = 0; dpair < 8; ++dpair) {
                const int v_tok = ks * 16 + (((lane >> 3) & 1) << 3) + (lane & 7);
                const int c_col = dpair * 2 + (lane >> 4);
                const uint32_t smem_addr = static_cast<uint32_t>(
                    __cvta_generic_to_shared(&s_v[cur][v_tok][c_col ^ (v_tok & 7)]));
                uint32_t v00, v01, v10, v11;
                asm volatile(
                    "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                    : "=r"(v00), "=r"(v01), "=r"(v10), "=r"(v11)
                    : "r"(smem_addr)
                );
                const int nd0 = dpair * 2;
                const int nd1 = nd0 + 1;
                qdf2_mma_m16n8k16_f16(
                    o_acc[nd0][0], o_acc[nd0][1], o_acc[nd0][2], o_acc[nd0][3],
                    p0, p1, p2, p3, v00, v01);
                qdf2_mma_m16n8k16_f16(
                    o_acc[nd1][0], o_acc[nd1][1], o_acc[nd1][2], o_acc[nd1][3],
                    p0, p1, p2, p3, v10, v11);
            }
        }
        __syncthreads();
    }

    if (t4 == 0) {
        g_qdf_part_m[slot0] = m0;
        g_qdf_part_l[slot0] = l0;
        g_qdf_part_m[slot1] = m1;
        g_qdf_part_l[slot1] = l1;
    }
    float* dst0 = g_qdf_part_acc + (size_t)slot0 * kQdfHeadDim;
    float* dst1 = g_qdf_part_acc + (size_t)slot1 * kQdfHeadDim;
#pragma unroll
    for (int nd = 0; nd < 16; ++nd) {
        const int d = nd * 8 + t4 * 2;
        *reinterpret_cast<float2*>(dst0 + d) = make_float2(o_acc[nd][0], o_acc[nd][1]);
        *reinterpret_cast<float2*>(dst1 + d) = make_float2(o_acc[nd][2], o_acc[nd][3]);
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// Merge split-K partials + fused sub-warp Q8_1 quantization.
// Grid: (kQdfHeads=16, out_rows_per_blk (1..=8), batch), Block: 32 (1 warp per head/row/batch!)
__global__ void __launch_bounds__(32) qdf2_block_attn_gqa8_merge_q8_kernel(
    int32_t split_k,
    int32_t out_rows_per_blk,
    SmemQ8_1* __restrict__ out_q8
) {
    const int head = blockIdx.x;
    const int row_in_blk = blockIdx.y;
    const int b = blockIdx.z;
    const int lane = threadIdx.x;
    const int global_row = b * out_rows_per_blk + row_in_blk;

    barbatos_pdl_wait();
    float mg = -INFINITY;
    for (int sk = 0; sk < split_k; ++sk) {
        const int slot = (((b * split_k + sk) * kQdfBlock + row_in_blk) * kQdfHeads) + head;
        if (g_qdf_part_l[slot] > 0.0f) mg = fmaxf(mg, g_qdf_part_m[slot]);
    }
    float lg = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) {
        const int slot = (((b * split_k + sk) * kQdfBlock + row_in_blk) * kQdfHeads) + head;
        const float ls = g_qdf_part_l[slot];
        if (ls > 0.0f) {
            const float c = __expf(g_qdf_part_m[slot] - mg);
            lg += ls * c;
            const float4 av = *reinterpret_cast<const float4*>(
                g_qdf_part_acc + (size_t)slot * kQdfHeadDim + lane * 4);
            o0 = fmaf(c, av.x, o0);
            o1 = fmaf(c, av.y, o1);
            o2 = fmaf(c, av.z, o2);
            o3 = fmaf(c, av.w, o3);
        }
    }
    const float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;
    const float y0 = o0 * inv_l;
    const float y1 = o1 * inv_l;
    const float y2 = o2 * inv_l;
    const float y3 = o3 * inv_l;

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
    SmemQ8_1* dst = out_q8 + (int64_t)global_row * (kQdfHeads * 4) + head * 4 + (lane >> 3);
    const int sub = lane & 7;
    barbatos_pdl_launch_dependents();
    dst->qs[sub] = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
    if (sub == 0) dst->d = d;
}

// ---- 9. Final RMSNorm on draft rows x[b*8 + 1..=n_drafts] -> compact hd_out [batch*n_drafts, 2048] + Q8_1 ----
__global__ void __launch_bounds__(256) qdf2_norm_draft_rows_kernel(
    const float* __restrict__ x,
    const float* __restrict__ norm_w,
    float eps,
    int32_t n_drafts,
    float* __restrict__ hd_out,
    SmemQ8_1* __restrict__ hd_q8_out
) {
    __shared__ float red[8];
    __shared__ float sh[kQdfWidth];
    const int d_row = blockIdx.x; // 0..n_drafts-1
    const int b = blockIdx.y;     // 0..batch-1
    const int tid = threadIdx.x;
    const int64_t out_row = (int64_t)b * n_drafts + d_row;
    const float* xr = x + (int64_t)(b * kQdfBlock + 1 + d_row) * kQdfWidth;
    float* hr = hd_out + out_row * kQdfWidth;
    barbatos_pdl_wait();

    float xv[8];
    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        xv[i] = xr[tid + i * 256];
        ss = fmaf(xv[i], xv[i], ss);
    }
    const float inv = rsqrtf(block_sum256(ss, red) / (float)kQdfWidth + eps);
    if (!hd_q8_out) barbatos_pdl_launch_dependents();
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const int c = tid + i * 256;
        const float y = xv[i] * inv * norm_w[c];
        hr[c] = y;
        if (hd_q8_out) sh[c] = y;
    }
    if (hd_q8_out) {
        __syncthreads();
        const int warp = tid >> 5;
        const int lane = tid & 31;
        SmemQ8_1* qrow = hd_q8_out + out_row * kQdfBlocksPerRow;
        barbatos_pdl_launch_dependents();
        for (int blk = warp; blk < kQdfBlocksPerRow; blk += 8) {
            warp_quantize_q8_1(sh[blk * 32 + lane], lane, &qrow[blk]);
        }
    }
}

// ---- 10. Exact Top-16 + tail LSE over full 248,320 vocab (61 chunks of 4096 -> 976 <= 1024 slots!) ----
__global__ void __launch_bounds__(256) qdf2_top16_part_kernel(
    const float* __restrict__ logits,
    int32_t n_cols,
    float cap,
    float2* __restrict__ part,
    float2* __restrict__ part_lse
) {
    __shared__ float w_val[8 * kQdfTopK];
    __shared__ int w_id[8 * kQdfTopK];
    __shared__ float lse_sh[8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int chunk = blockIdx.y;
    const int c0 = chunk * kQdfTopChunk;
    const float* row = logits + (int64_t)r * n_cols;
    barbatos_pdl_wait();

    float vals[16];
    uint32_t alive = 0u;
    float tm = -INFINITY;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int col = c0 + j * 256 + tid;
        if (col < n_cols) {
            const float v = row[col];
            vals[j] = v;
            alive |= (1u << j);
            tm = fmaxf(tm, v);
        } else {
            vals[j] = -INFINITY;
        }
    }
    if (isfinite(tm)) tm = softcap_val(tm, cap);

    for (int k = 0; k < kQdfTopK; ++k) {
        float bv = -INFINITY;
        int bi = 0x7fffffff, bj = -1;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            if (alive & (1u << j)) {
                const int col = c0 + j * 256 + tid;
                if (better_cand(vals[j], col, bv, bi)) {
                    bv = vals[j];
                    bi = col;
                    bj = j;
                }
            }
        }
        int wl = lane, wj = bj;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            const int ol = __shfl_xor_sync(0xffffffffu, wl, o);
            const int oj = __shfl_xor_sync(0xffffffffu, wj, o);
            if (better_cand(ov, oi, bv, bi)) {
                bv = ov;
                bi = oi;
                wl = ol;
                wj = oj;
            }
        }
        if (lane == wl && wj >= 0 && wj < 16) alive &= ~(1u << wj);
        if (lane == 0) {
            w_val[warp * kQdfTopK + k] = bv;
            w_id[warp * kQdfTopK + k] = bi;
        }
    }
    {
        const float wm = warp_max(tm);
        if (lane == 0) lse_sh[warp] = wm;
    }
    __syncthreads();

    // Fast 16-step warp-parallel Top-16 selection over 128 warp candidates (replaces O(128^2) pairwise scan!)
    float2* dst = part + ((int64_t)r * gridDim.y + chunk) * kQdfTopK;
    __shared__ float sm_bv[4];
    __shared__ int sm_bi[4];
    __shared__ int sm_bs[4];
    for (int k = 0; k < kQdfTopK; ++k) {
        float lv = (tid < 128) ? w_val[tid] : -INFINITY;
        int li = (tid < 128) ? w_id[tid] : 0x7fffffff;
        int ls = tid;
        if (tid < 128) {
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, lv, o);
                const int oi = __shfl_xor_sync(0xffffffffu, li, o);
                const int os = __shfl_xor_sync(0xffffffffu, ls, o);
                if (better_cand(ov, oi, lv, li) || (ov == lv && oi == li && os < ls)) {
                    lv = ov; li = oi; ls = os;
                }
            }
            if (lane == 0) { sm_bv[warp] = lv; sm_bi[warp] = li; sm_bs[warp] = ls; }
        }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_bv[0]; int fi = sm_bi[0]; int fs = sm_bs[0];
#pragma unroll
            for (int w = 1; w < 4; ++w) {
                if (better_cand(sm_bv[w], sm_bi[w], fv, fi) || (sm_bv[w] == fv && sm_bi[w] == fi && sm_bs[w] < fs)) {
                    fv = sm_bv[w]; fi = sm_bi[w]; fs = sm_bs[w];
                }
            }
            dst[k] = make_float2(fv, __int_as_float(fi));
            if (fs >= 0 && fs < 128) { w_val[fs] = -INFINITY; w_id[fs] = 0x7fffffff; }
        }
        __syncthreads();
    }

    float cm = lse_sh[0];
#pragma unroll
    for (int w = 1; w < 8; ++w) cm = fmaxf(cm, lse_sh[w]);
    float tl = 0.0f;
    if (isfinite(cm)) {
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const int col = c0 + j * 256 + tid;
            if (col < n_cols) tl += __expf(softcap_val(vals[j], cap) - cm);
        }
    }
    const float wl = warp_sum(tl);
    __syncthreads();
    if (lane == 0) lse_sh[warp] = wl;
    __syncthreads();
    barbatos_pdl_launch_dependents();
    if (tid == 0) {
        float sl = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sl += lse_sh[w];
        part_lse[(int64_t)r * gridDim.y + chunk] = make_float2(cm, sl);
    }
}

__global__ void __launch_bounds__(512) qdf2_top16_merge_kernel(
    const float2* __restrict__ part,
    const float2* __restrict__ part_lse,
    int32_t chunks,
    int32_t n_vocab,
    int32_t n_cols,
    const int32_t* __restrict__ col_map,
    float cap,
    int32_t* __restrict__ cand_out,
    float* __restrict__ tail_lse_out
) {
    constexpr int kSlots = 64 * kQdfTopK; // 1024
    __shared__ float all_v[kSlots];
    __shared__ int all_id[kSlots];
    __shared__ float m_all_sh;
    __shared__ float l_all_sh;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r = blockIdx.x;
    const int n_cand = chunks * kQdfTopK;
    const float2* src = part + (int64_t)r * n_cand;
    barbatos_pdl_wait();

    for (int idx = tid; idx < kSlots; idx += 512) {
        float vo = -INFINITY;
        int io = 0x7fffffff;
        if (idx < n_cand) {
            const float2 p = src[idx];
            const int col = __float_as_int(p.y);
            const int id = col_map ? (col >= 0 && col < n_cols ? __ldg(col_map + col) : -1) : col;
            if (id >= 0 && id < n_vocab) {
                vo = p.x;
                io = id;
            }
        }
        all_v[idx] = vo;
        all_id[idx] = io;
    }

    if (warp == 15) {
        const float2* lr = part_lse + (int64_t)r * chunks;
        const int c0 = lane;
        const int c1 = lane + 32;
        const float2 p0 = c0 < chunks ? lr[c0] : make_float2(-INFINITY, 0.0f);
        const float2 p1 = c1 < chunks ? lr[c1] : make_float2(-INFINITY, 0.0f);
        const float m_all = warp_max(fmaxf(p0.x, p1.x));
        float l_loc = 0.0f;
        if (isfinite(m_all)) {
            if (c0 < chunks && isfinite(p0.x)) l_loc += p0.y * __expf(p0.x - m_all);
            if (c1 < chunks && isfinite(p1.x)) l_loc += p1.y * __expf(p1.x - m_all);
        }
        const float l_all = warp_sum(l_loc);
        if (lane == 0) {
            m_all_sh = m_all;
            l_all_sh = l_all;
        }
    }
    __syncthreads();

    // Fast 16-step parallel block-max Top-16 extraction (16 barriers instead of 55-barrier full bitonic sort!)
    __shared__ float sm_mv[16];
    __shared__ int sm_mi[16];
    __shared__ int sm_ms[16];
    __shared__ float top_v[kQdfTopK];
    __shared__ int top_id[kQdfTopK];
    for (int step = 0; step < kQdfTopK; ++step) {
        float lv = -INFINITY;
        int li = 0x7fffffff;
        int ls = -1;
        for (int idx = tid; idx < n_cand; idx += 512) {
            const float v = all_v[idx];
            const int id = all_id[idx];
            if (better_cand(v, id, lv, li)) { lv = v; li = id; ls = idx; }
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, lv, o);
            const int oi = __shfl_xor_sync(0xffffffffu, li, o);
            const int os = __shfl_xor_sync(0xffffffffu, ls, o);
            if (better_cand(ov, oi, lv, li)) { lv = ov; li = oi; ls = os; }
        }
        if (lane == 0) { sm_mv[warp] = lv; sm_mi[warp] = li; sm_ms[warp] = ls; }
        __syncthreads();
        if (tid == 0) {
            float fv = sm_mv[0]; int fi = sm_mi[0]; int fs = sm_ms[0];
#pragma unroll
            for (int w = 1; w < 16; ++w) {
                if (better_cand(sm_mv[w], sm_mi[w], fv, fi)) { fv = sm_mv[w]; fi = sm_mi[w]; fs = sm_ms[w]; }
            }
            top_v[step] = fv;
            top_id[step] = fi;
            if (fs >= 0 && fs < n_cand) { all_v[fs] = -INFINITY; all_id[fs] = 0x7fffffff; }
        }
        __syncthreads();
    }

    int32_t* out = cand_out + (int64_t)r * 2 * kQdfTopK;
    barbatos_pdl_launch_dependents();
    if (tid < kQdfTopK) {
        out[tid] = top_id[tid];
        out[kQdfTopK + tid] = __float_as_int(top_v[tid]);
    }
    if (warp == 0) {
        const float m_all = m_all_sh;
        const float u = (lane < kQdfTopK && top_id[lane] < n_vocab) ? top_v[lane] : -INFINITY;
        const float term = (isfinite(u) && isfinite(m_all)) ? __expf(softcap_val(u, cap) - m_all) : 0.0f;
        const float s16 = warp_sum(term);
        if (lane == 0) {
            tail_lse_out[2 * r] = m_all;
            tail_lse_out[2 * r + 1] = fmaxf(0.0f, l_all_sh - s16);
        }
    }
}

// ---- 11. 16-warp rank-256 bilinear candidate selector (shared by Qwen4 & Inkling DFlash2) ----
__global__ void __launch_bounds__(512) qdf2_select_kernel(
    const int32_t* __restrict__ meta,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail_lse,
    const float* __restrict__ g,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t n_drafts,
    float cap,
    int32_t* __restrict__ ids_out,
    float* __restrict__ conf_out
) {
    __shared__ __align__(16) float pg[kQdfRank];
    __shared__ float sc_sh[kQdfTopK];
    __shared__ int32_t prev_s;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t* cand_b = cand + (int64_t)(b * n_drafts) * 2 * kQdfTopK;
    const float* tail_b = tail_lse ? (tail_lse + (int64_t)(b * n_drafts) * 2) : nullptr;
    const float* g_b = g + (int64_t)(b * n_drafts) * kQdfRank;
    int32_t* ids_b = ids_out + (int64_t)(b * n_drafts);
    float* conf_b = conf_out + (int64_t)(b * n_drafts);
    barbatos_pdl_wait();
    const int32_t anchor = meta[b * 3];

    for (int d = 0; d < n_drafts; ++d) {
        const int32_t prev = (d == 0) ? anchor : prev_s;
        if (tid < kQdfRank) {
            pg[tid] = is_token_id(prev)
                ? bf16f(__ldg(pred + (int64_t)prev * kQdfRank + tid)) * g_b[(int64_t)d * kQdfRank + tid]
                : 0.0f;
        }
        __syncthreads();

        const int32_t id = cand_b[d * 2 * kQdfTopK + warp];
        float dot = 0.0f;
        if (is_token_id(id)) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t)id * kQdfRank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot = fmaf(p0.x, bf16f((uint16_t)(sv.x & 0xffffu)), dot);
            dot = fmaf(p0.y, bf16f((uint16_t)(sv.x >> 16)), dot);
            dot = fmaf(p0.z, bf16f((uint16_t)(sv.y & 0xffffu)), dot);
            dot = fmaf(p0.w, bf16f((uint16_t)(sv.y >> 16)), dot);
            dot = fmaf(p1.x, bf16f((uint16_t)(sv.z & 0xffffu)), dot);
            dot = fmaf(p1.y, bf16f((uint16_t)(sv.z >> 16)), dot);
            dot = fmaf(p1.z, bf16f((uint16_t)(sv.w & 0xffffu)), dot);
            dot = fmaf(p1.w, bf16f((uint16_t)(sv.w >> 16)), dot);
            dot = warp_sum(dot);
        }
        if (lane == 0) {
            sc_sh[warp] = __int_as_float(cand_b[d * 2 * kQdfTopK + kQdfTopK + warp]) + dot;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = lane < kQdfTopK ? sc_sh[lane] : -INFINITY;
            int32_t bi = lane < kQdfTopK ? cand_b[d * 2 * kQdfTopK + lane] : 0x7fffffff;
            const float my_sc = bv;
            const bool my_real = is_token_id(bi);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top;
            float tail_term = 0.0f;
            if (tail_b) {
                const float m_t = tail_b[2 * d];
                const float l_t = tail_b[2 * d + 1];
                if (isfinite(m_t) && l_t > 0.0f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float z16 = warp_sum(my_real ? __expf(softcap_val(my_sc, cap) - m_ref) : 0.0f);
            if (lane == 0) {
                ids_b[d] = bi;
                conf_b[d] = is_token_id(bi) ? (__expf(top - m_ref) / (z16 + tail_term)) : 0.0f;
                prev_s = bi;
            }
        }
        if (d + 1 < n_drafts) __syncthreads();
    }
}

__device__ __forceinline__ double qdf2_u01_from_u64(uint64_t seed) {
    uint64_t z = seed + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    z ^= (z >> 31);
    return (double)(z >> 11) * (1.0 / 9007199254740992.0);
}

// ---- 11b. Sampled 16-warp rank-256 bilinear candidate selector for exact speculative rejection ----
__global__ void __launch_bounds__(512) qdf2_select_sampled_kernel(
    const int32_t* __restrict__ meta,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail_lse,
    const float* __restrict__ g,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    const BarbatosTopKpParams* __restrict__ sample_params,
    int32_t n_drafts,
    float cap,
    int32_t* __restrict__ ids_out,
    float* __restrict__ conf_out,
    int32_t* __restrict__ draft_q_ids_out,
    float* __restrict__ draft_q_probs_out
) {
    __shared__ __align__(16) float pg[kQdfRank];
    __shared__ float sc_sh[kQdfTopK];
    __shared__ int32_t id_sh[kQdfTopK];
    __shared__ int32_t prev_s;

    const int b = blockIdx.x;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int32_t* cand_b = cand + (int64_t)(b * n_drafts) * 2 * kQdfTopK;
    const float* tail_b = tail_lse ? (tail_lse + (int64_t)(b * n_drafts) * 2) : nullptr;
    const float* g_b = g + (int64_t)(b * n_drafts) * kQdfRank;
    int32_t* ids_b = ids_out + (int64_t)(b * n_drafts);
    float* conf_b = conf_out + (int64_t)(b * n_drafts);
    int32_t* q_ids_b = draft_q_ids_out ? (draft_q_ids_out + (int64_t)(b * n_drafts) * kQdfTopK) : nullptr;
    float* q_probs_b = draft_q_probs_out ? (draft_q_probs_out + (int64_t)(b * n_drafts) * kQdfTopK) : nullptr;
    barbatos_pdl_wait();
    const int32_t anchor = meta[b * 3];

    const BarbatosTopKpParams* sp = sample_params
        ? ((sample_params[0].per_row != 0) ? (sample_params + b) : sample_params)
        : nullptr;
    const float inv_temp = sp ? sp->inv_temp : 0.0f;
    const float min_p = sp ? sp->min_p : 0.0f;
    const float top_p = sp ? sp->top_p : 1.0f;
    const int32_t top_k = sp ? sp->top_k : 0;
    const uint64_t lane_seed = sp ? sp->seed : 0ULL;

    for (int d = 0; d < n_drafts; ++d) {
        const int32_t prev = (d == 0) ? anchor : prev_s;
        if (tid < kQdfRank) {
            pg[tid] = is_token_id(prev)
                ? bf16f(__ldg(pred + (int64_t)prev * kQdfRank + tid)) * g_b[(int64_t)d * kQdfRank + tid]
                : 0.0f;
        }
        __syncthreads();

        const int32_t id = cand_b[d * 2 * kQdfTopK + warp];
        float dot = 0.0f;
        if (is_token_id(id)) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t)id * kQdfRank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot = fmaf(p0.x, bf16f((uint16_t)(sv.x & 0xffffu)), dot);
            dot = fmaf(p0.y, bf16f((uint16_t)(sv.x >> 16)), dot);
            dot = fmaf(p0.z, bf16f((uint16_t)(sv.y & 0xffffu)), dot);
            dot = fmaf(p0.w, bf16f((uint16_t)(sv.y >> 16)), dot);
            dot = fmaf(p1.x, bf16f((uint16_t)(sv.z & 0xffffu)), dot);
            dot = fmaf(p1.y, bf16f((uint16_t)(sv.z >> 16)), dot);
            dot = fmaf(p1.z, bf16f((uint16_t)(sv.w & 0xffffu)), dot);
            dot = fmaf(p1.w, bf16f((uint16_t)(sv.w >> 16)), dot);
            dot = warp_sum(dot);
        }
        if (lane == 0) {
            sc_sh[warp] = __int_as_float(cand_b[d * 2 * kQdfTopK + kQdfTopK + warp]) + dot;
            id_sh[warp] = id;
        }
        __syncthreads();

        if (warp == 0) {
            float bv = lane < kQdfTopK ? sc_sh[lane] : -INFINITY;
            int32_t bi = lane < kQdfTopK ? id_sh[lane] : 0x7fffffff;
            const float my_sc = bv;
            const bool my_real = is_token_id(bi);
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top;
            float tail_term = 0.0f;
            if (tail_b) {
                const float m_t = tail_b[2 * d];
                const float l_t = tail_b[2 * d + 1];
                if (isfinite(m_t) && l_t > 0.0f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float z16 = warp_sum(my_real ? __expf(softcap_val(my_sc, cap) - m_ref) : 0.0f);
            const float conf = is_token_id(bi) ? (__expf(top - m_ref) / (z16 + tail_term)) : 0.0f;

            if (inv_temp <= 0.0f) {
                if (lane == 0) {
                    ids_b[d] = bi;
                    conf_b[d] = conf;
                    prev_s = bi;
                }
                if (q_ids_b && q_probs_b && lane < kQdfTopK) {
                    q_ids_b[d * kQdfTopK + lane] = (lane == 0 && is_token_id(bi)) ? bi : -1;
                    q_probs_b[d * kQdfTopK + lane] = (lane == 0 && is_token_id(bi)) ? 1.0f : 0.0f;
                }
            } else if (lane == 0) {
                int32_t ids16[kQdfTopK];
                float log16[kQdfTopK];
                int m = 0;
                for (int w = 0; w < kQdfTopK; ++w) {
                    const int32_t cid = id_sh[w];
                    if (is_token_id(cid)) {
                        ids16[m] = cid;
                        log16[m] = softcap_val(sc_sh[w], cap);
                        ++m;
                    }
                }
                int32_t chosen_id = bi;
                int32_t n_keep = 0;
                float q_out[kQdfTopK];
                if (m > 0) {
                    // Insertion sort descending by (logit, -id).
                    for (int i = 1; i < m; ++i) {
                        const float kl = log16[i];
                        const int32_t ki = ids16[i];
                        int j = i - 1;
                        while (j >= 0 && better_cand(kl, ki, log16[j], ids16[j])) {
                            log16[j + 1] = log16[j];
                            ids16[j + 1] = ids16[j];
                            --j;
                        }
                        log16[j + 1] = kl;
                        ids16[j + 1] = ki;
                    }
                    const float max_l = log16[0];
                    const float min_p_thresh = (min_p >= 1.0f)
                        ? max_l
                        : ((min_p > 0.0f) ? (max_l + logf(min_p) / inv_temp) : -INFINITY);
                    const int k_cap = (top_k > 0 && top_k < m) ? top_k : m;
                    double w_arr[kQdfTopK];
                    double w_sum = 0.0;
                    int k_filt = 0;
                    for (int j = 0; j < k_cap; ++j) {
                        if (j > 0 && log16[j] < min_p_thresh) break;
                        const double wj = (log16[j] > -1e30f)
                            ? exp((double)(log16[j] - max_l) * (double)inv_temp)
                            : 0.0;
                        w_arr[j] = wj;
                        w_sum += wj;
                        k_filt = j + 1;
                    }
                    if (w_sum <= 0.0) {
                        chosen_id = ids16[0];
                        n_keep = 1;
                        q_out[0] = 1.0f;
                    } else {
                        n_keep = k_filt;
                        if (top_p > 0.0f && top_p < 1.0f) {
                            const double inv_s = 1.0 / w_sum;
                            double cum = 0.0;
                            n_keep = 1;
                            for (int j = 0; j < k_filt; ++j) {
                                cum += w_arr[j] * inv_s;
                                n_keep = j + 1;
                                if (cum >= (double)top_p) break;
                            }
                        }
                        double keep_sum = 0.0;
                        for (int j = 0; j < n_keep; ++j) keep_sum += w_arr[j];
                        const double inv_keep = (keep_sum > 0.0) ? (1.0 / keep_sum) : 0.0;
                        for (int j = 0; j < n_keep; ++j) {
                            q_out[j] = (float)(w_arr[j] * inv_keep);
                        }
                        const double u = qdf2_u01_from_u64(
                            lane_seed ^ ((uint64_t)(d + 1) * 0x9e3779b97f4a7c15ULL));
                        double acc = 0.0;
                        int chosen_j = n_keep - 1;
                        for (int j = 0; j < n_keep; ++j) {
                            acc += (double)q_out[j];
                            if (u < acc) {
                                chosen_j = j;
                                break;
                            }
                        }
                        chosen_id = ids16[chosen_j];
                    }
                }
                ids_b[d] = chosen_id;
                conf_b[d] = conf;
                prev_s = chosen_id;
                if (q_ids_b && q_probs_b) {
                    for (int j = 0; j < kQdfTopK; ++j) {
                        q_ids_b[d * kQdfTopK + j] = (j < n_keep) ? ids16[j] : -1;
                        q_probs_b[d * kQdfTopK + j] = (j < n_keep) ? q_out[j] : 0.0f;
                    }
                }
            }
        }
        if (d + 1 < n_drafts) __syncthreads();
    }
    barbatos_pdl_launch_dependents();
}

// ---- 11c. DDTree Zero-Extra-Forward-Pass Bilinear Beam Tree Selector (B=1, T<=24, L<=4, depth<=8) ----
static_assert(sizeof(BarbatosQwen4TreeMeta) == 768, "BarbatosQwen4TreeMeta must be 768 bytes");

struct Qdf2TreePoolCand {
    int32_t tok;
    float prob;
    float cum_logp;
    int8_t parent;
    int8_t depth;
    int8_t used;
    int8_t _pad;
};

__global__ void __launch_bounds__(512) qdf2_select_tree_kernel(
    const int32_t* __restrict__ meta_dev,
    const int32_t* __restrict__ cand,
    const float* __restrict__ tail_lse,
    const float* __restrict__ g,
    const uint16_t* __restrict__ pred,
    const uint16_t* __restrict__ succ,
    int32_t n_drafts,
    int32_t tree_nodes,
    int32_t max_branches,
    float cap,
    BarbatosQwen4TreeMeta* __restrict__ out_tree
) {
    constexpr int kPoolCap = 64;
    __shared__ __align__(16) float pg[kQdfRank];
    __shared__ float sc_sh[kQdfTopK];
    __shared__ int32_t id_sh[kQdfTopK];
    __shared__ float q_sh[kQdfTopK];
    __shared__ int32_t s_top_w[4];
    __shared__ int32_t s_top_n;
    __shared__ int32_t s_tok[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ int8_t s_parent[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ int8_t s_depth[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ int8_t s_has_child[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ float s_prob[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ float s_cum_logp[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ Qdf2TreePoolCand s_pool[kPoolCap];
    __shared__ int32_t s_pool_n;
    __shared__ int32_t s_n_nodes;
    __shared__ int32_t s_n_leaves;
    __shared__ int32_t s_spine_len;
    __shared__ int32_t s_cur_parent;
    __shared__ int32_t s_cur_prev_tok;
    __shared__ int32_t s_cur_d;
    __shared__ int32_t s_stop;
    __shared__ __align__(16) BarbatosQwen4TreeMeta s_out;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    barbatos_pdl_wait();

    const int32_t anchor = meta_dev[0];
    const bool use_bilinear = (pred != nullptr && succ != nullptr);

    // Scores all 16 candidates for (prev_tok, d) in parallel across 16 warps,
    // computes normalized q_sh[0..15] AND extracts top-`need_k` (<=4) unique indices in warp 0!
    auto score_and_top = [&](int32_t prev_tok, int d, int need_k) {
        if (tid < kQdfRank) {
            pg[tid] = (use_bilinear && is_token_id(prev_tok))
                ? bf16f(__ldg(pred + (int64_t)prev_tok * kQdfRank + tid)) * g[(int64_t)d * kQdfRank + tid]
                : 0.0f;
        }
        __syncthreads();

        const int32_t id = cand[d * 2 * kQdfTopK + warp];
        float dot = 0.0f;
        if (use_bilinear && is_token_id(id)) {
            const uint4 sv = __ldg(reinterpret_cast<const uint4*>(succ + (int64_t)id * kQdfRank) + lane);
            const float4 p0 = reinterpret_cast<const float4*>(pg)[2 * lane];
            const float4 p1 = reinterpret_cast<const float4*>(pg)[2 * lane + 1];
            dot = fmaf(p0.x, bf16f((uint16_t)(sv.x & 0xffffu)), dot);
            dot = fmaf(p0.y, bf16f((uint16_t)(sv.x >> 16)), dot);
            dot = fmaf(p0.z, bf16f((uint16_t)(sv.y & 0xffffu)), dot);
            dot = fmaf(p0.w, bf16f((uint16_t)(sv.y >> 16)), dot);
            dot = fmaf(p1.x, bf16f((uint16_t)(sv.z & 0xffffu)), dot);
            dot = fmaf(p1.y, bf16f((uint16_t)(sv.z >> 16)), dot);
            dot = fmaf(p1.z, bf16f((uint16_t)(sv.w & 0xffffu)), dot);
            dot = fmaf(p1.w, bf16f((uint16_t)(sv.w >> 16)), dot);
            dot = warp_sum(dot);
        }
        if (lane == 0) {
            sc_sh[warp] = __int_as_float(cand[d * 2 * kQdfTopK + kQdfTopK + warp]) + dot;
            id_sh[warp] = id;
        }
        __syncthreads();

        if (warp == 0) {
            float my_sc = (lane < kQdfTopK) ? sc_sh[lane] : -INFINITY;
            int32_t my_id = (lane < kQdfTopK) ? id_sh[lane] : 0x7fffffff;
            const bool my_real = is_token_id(my_id);
            float bv = my_sc;
            int32_t bi = my_id;
            int bw = lane;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
                const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
                const int ow = __shfl_xor_sync(0xffffffffu, bw, o);
                if (better_cand(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                    bw = ow;
                }
            }
            const float top = softcap_val(bv, cap);
            float m_ref = top;
            float tail_term = 0.0f;
            if (tail_lse != nullptr) {
                const float m_t = tail_lse[2 * d];
                const float l_t = tail_lse[2 * d + 1];
                if (isfinite(m_t) && l_t > 0.0f) {
                    m_ref = fmaxf(top, m_t);
                    tail_term = l_t * __expf(m_t - m_ref);
                }
            }
            const float my_e = my_real ? __expf(softcap_val(my_sc, cap) - m_ref) : 0.0f;
            const float z16 = warp_sum(my_e);
            const float denom = z16 + tail_term;
            if (lane < kQdfTopK) {
                q_sh[lane] = (my_real && denom > 0.0f) ? (my_e / denom) : 0.0f;
            }
            // Extract top `need_k` unique candidates via full-warp shuffle (all 32 lanes uniform!)
            bool alive = my_real;
            int found = 0;
            if (is_token_id(bi)) {
                if (lane == 0) s_top_w[0] = bw;
                found = 1;
                if (my_id == bi) alive = false;
            }
            for (int k = 1; k < need_k; ++k) {
                float kv = alive ? my_sc : -INFINITY;
                int32_t ki = alive ? my_id : 0x7fffffff;
                int kw = lane;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const float ov = __shfl_xor_sync(0xffffffffu, kv, o);
                    const int32_t oi = __shfl_xor_sync(0xffffffffu, ki, o);
                    const int ow = __shfl_xor_sync(0xffffffffu, kw, o);
                    if (better_cand(ov, oi, kv, ki)) {
                        kv = ov;
                        ki = oi;
                        kw = ow;
                    }
                }
                if (!is_token_id(ki)) break;
                if (lane == 0) s_top_w[found] = kw;
                ++found;
                if (my_id == ki) alive = false;
            }
            if (lane == 0) s_top_n = found;
        }
        __syncthreads();
    };

    auto push_pool = [&](int32_t tok, float prob, float cum_logp, int8_t parent, int8_t depth) {
        if (s_pool_n < kPoolCap) {
            s_pool[s_pool_n++] = Qdf2TreePoolCand{tok, prob, cum_logp, parent, depth, 0, 0};
            return;
        }
        int repl = -1;
        float worst_lp = cum_logp;
        for (int i = 0; i < kPoolCap; ++i) {
            if (s_pool[i].used != 0) {
                repl = i;
                break;
            }
            if (s_pool[i].cum_logp < worst_lp) {
                worst_lp = s_pool[i].cum_logp;
                repl = i;
            }
        }
        if (repl >= 0) {
            s_pool[repl] = Qdf2TreePoolCand{tok, prob, cum_logp, parent, depth, 0, 0};
        }
    };

    if (tid == 0) {
        s_tok[0] = anchor;
        s_parent[0] = -1;
        s_depth[0] = 0;
        s_has_child[0] = 0;
        s_prob[0] = 1.0f;
        s_cum_logp[0] = 0.0f;
        s_n_nodes = 1;
        s_n_leaves = 1;
        s_pool_n = 0;
        s_spine_len = min(tree_nodes, n_drafts + 1);
        s_cur_parent = 0;
        s_cur_prev_tok = anchor;
        s_cur_d = 0;
        s_stop = 0;
    }
    __syncthreads();

    // Unified single-site scoring loop:
    //   - Phase 1 (phase_step < spine_steps): builds exact greedy linear spine (Branch 0 = linear DFlash2!)
    //   - Phase 2 (best-first DDTree beam expansion up to `tree_nodes`, `<= max_branches` leaves)
    const int spine_steps = s_spine_len - 1;
    int phase_step = 0;
    while (true) {
        const bool in_spine = (phase_step < spine_steps);
        if (!in_spine) {
            if (s_n_nodes >= tree_nodes || max_branches <= 1) break;
            if (warp == 0) {
                const int pool_n = s_pool_n;
                const int n_leaves = s_n_leaves;
                int my_pi = -1;
                float my_lp = -INFINITY;
                int my_key = 0x7fffffff;
                int32_t my_tok = 0x7fffffff;
                for (int i = lane; i < pool_n; i += 32) {
                    const Qdf2TreePoolCand c = s_pool[i];
                    if (c.used != 0 || (int)c.depth > n_drafts) continue;
                    const bool starts_branch = (s_has_child[c.parent] != 0);
                    if (starts_branch && n_leaves >= max_branches) continue;
                    const int key = ((int)c.depth << 8) | (int)c.parent;
                    const bool better = (my_pi < 0)
                        || (c.cum_logp > my_lp)
                        || (c.cum_logp == my_lp && (key < my_key || (key == my_key && c.tok < my_tok)));
                    if (better) {
                        my_pi = i;
                        my_lp = c.cum_logp;
                        my_key = key;
                        my_tok = c.tok;
                    }
                }
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) {
                    const int opi = __shfl_xor_sync(0xffffffffu, my_pi, o);
                    const float olp = __shfl_xor_sync(0xffffffffu, my_lp, o);
                    const int okey = __shfl_xor_sync(0xffffffffu, my_key, o);
                    const int32_t otok = __shfl_xor_sync(0xffffffffu, my_tok, o);
                    const bool better = (opi >= 0) && (
                        my_pi < 0 || olp > my_lp
                        || (olp == my_lp && (okey < my_key || (okey == my_key && otok < my_tok))));
                    if (better) {
                        my_pi = opi;
                        my_lp = olp;
                        my_key = okey;
                        my_tok = otok;
                    }
                }
                if (lane == 0) {
                    if (my_pi < 0) {
                        s_stop = 1;
                    } else {
                        s_stop = 0;
                        const Qdf2TreePoolCand chosen = s_pool[my_pi];
                        s_pool[my_pi].used = 1;
                        const int u = s_n_nodes++;
                        s_tok[u] = chosen.tok;
                        s_parent[u] = chosen.parent;
                        s_depth[u] = chosen.depth;
                        s_prob[u] = chosen.prob;
                        s_cum_logp[u] = chosen.cum_logp;
                        if (s_has_child[chosen.parent] != 0) {
                            s_n_leaves++;
                        }
                        s_has_child[chosen.parent] = 1;
                        s_has_child[u] = 0;
                        s_cur_parent = u;
                        s_cur_prev_tok = chosen.tok;
                        s_cur_d = (int)chosen.depth;
                    }
                }
            }
            __syncthreads();
            if (s_stop != 0) break;
            if (s_cur_d >= n_drafts || s_n_nodes >= tree_nodes) {
                ++phase_step;
                continue;
            }
        }

        const int cur_d = in_spine ? phase_step : s_cur_d;
        const int32_t cur_prev = in_spine ? s_tok[phase_step] : s_cur_prev_tok;
        const int need_k = in_spine ? ((max_branches > 1) ? 4 : 1) : 2;
        score_and_top(cur_prev, cur_d, need_k);

        if (tid == 0) {
            if (in_spine) {
                if (s_top_n > 0) {
                    const int w0 = s_top_w[0];
                    const int u = s_n_nodes++;
                    s_tok[u] = id_sh[w0];
                    s_parent[u] = (int8_t)cur_d;
                    s_depth[u] = (int8_t)(cur_d + 1);
                    s_has_child[cur_d] = 1;
                    s_has_child[u] = 0;
                    const float p0 = q_sh[w0];
                    s_prob[u] = p0;
                    s_cum_logp[u] = s_cum_logp[cur_d] + __logf(fmaxf(p0, 1e-30f));
                    if (max_branches > 1) {
                        for (int r = 1; r < s_top_n; ++r) {
                            const int wr = s_top_w[r];
                            const float pr = q_sh[wr];
                            const float lp = s_cum_logp[cur_d] + __logf(fmaxf(pr, 1e-30f));
                            push_pool(id_sh[wr], pr, lp, (int8_t)cur_d, (int8_t)(cur_d + 1));
                        }
                    }
                }
            } else {
                const int u = s_cur_parent;
                for (int r = 0; r < s_top_n; ++r) {
                    const int wr = s_top_w[r];
                    const float pr = q_sh[wr];
                    const float lp = s_cum_logp[u] + __logf(fmaxf(pr, 1e-30f));
                    push_pool(id_sh[wr], pr, lp, (int8_t)u, (int8_t)(cur_d + 1));
                }
            }
        }
        __syncthreads();
        ++phase_step;
    }

    // Phase 3: Materialize exact `BarbatosQwen4TreeMeta` in SMEM (zero local stack!) then blast coalesced!
    __shared__ int8_t s_c_cnt[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ int8_t s_c_off[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ int8_t s_c_cur[BARBATOS_QWEN4_TREE_MAX_NODES];
    __shared__ int8_t s_leaves[BARBATOS_QWEN4_TREE_MAX_BRANCHES];
    __shared__ int8_t s_rev[BARBATOS_QWEN4_TREE_MAX_DEPTH];

    const int n_nodes = s_n_nodes;
    if (tid < BARBATOS_QWEN4_TREE_MAX_NODES) {
        s_c_cnt[tid] = 0;
        s_c_off[tid] = 0;
        s_c_cur[tid] = 0;
        s_out.children[tid] = -1;
        s_out.owner_branch[tid] = -1;
    }
    if (tid < BARBATOS_QWEN4_TREE_MAX_BRANCHES) {
        s_out.branch_lens[tid] = 0;
#pragma unroll
        for (int k = 0; k < BARBATOS_QWEN4_TREE_MAX_DEPTH; ++k) {
            s_out.branch_nodes[tid][k] = -1;
        }
    }
    __syncthreads();

    if (tid == 0) {
        s_out.n_nodes = n_nodes;
        s_out._pad = 0;
        for (int u = 1; u < n_nodes; ++u) {
            s_c_cnt[s_parent[u]]++;
        }
        int8_t acc_off = 0;
        for (int u = 0; u < n_nodes; ++u) {
            s_c_off[u] = acc_off;
            s_c_cur[u] = acc_off;
            acc_off += s_c_cnt[u];
        }
        for (int u = 1; u < n_nodes; ++u) {
            const int p = s_parent[u];
            s_out.children[s_c_cur[p]++] = (int8_t)u;
        }
        const int spine_tip = min(s_spine_len, n_nodes) - 1;
        int n_br = 0;
        s_leaves[n_br++] = (int8_t)spine_tip;
        for (int u = 0; u < n_nodes; ++u) {
            if (s_c_cnt[u] == 0 && u != spine_tip && n_br < max_branches) {
                s_leaves[n_br++] = (int8_t)u;
            }
        }
        s_out.n_branches = n_br;
        for (int b = 0; b < n_br; ++b) {
            int len = 0;
            int cur = (int)s_leaves[b];
            while (cur >= 0 && len < BARBATOS_QWEN4_TREE_MAX_DEPTH) {
                s_rev[len++] = (int8_t)cur;
                cur = (int)s_parent[cur];
            }
            s_out.branch_lens[b] = (int8_t)len;
            for (int i = 0; i < len; ++i) {
                const int8_t node = s_rev[len - 1 - i];
                s_out.branch_nodes[b][i] = node;
                if (s_out.owner_branch[node] < 0) {
                    s_out.owner_branch[node] = (int8_t)b;
                }
            }
        }
    }
    // Parallelize per-node mask, anc3, anc9, and CSR header writes across 24 threads (tid 0..23)!
    __syncthreads();
    if (tid < BARBATOS_QWEN4_TREE_MAX_NODES) {
        const int u = tid;
        s_out.child_offset[u] = s_c_off[u];
        s_out.child_count[u] = s_c_cnt[u];
        if (u < n_nodes) {
            s_out.tok_ids[u] = s_tok[u];
            s_out.parent[u] = s_parent[u];
            s_out.depth[u] = s_depth[u];
            s_out.node_prob[u] = s_prob[u];
            uint32_t mask = (1u << u);
            int cur = (int)s_parent[u];
            int8_t a9[9];
#pragma unroll
            for (int k = 8; k >= 0; --k) {
                if (cur >= 0) {
                    a9[k] = (int8_t)cur;
                    mask |= (1u << cur);
                    cur = (int)s_parent[cur];
                } else {
                    a9[k] = (int8_t)(cur);
                    cur--;
                }
            }
            s_out.tree_mask[u] = mask;
            s_out.anc3[u][0] = a9[6];
            s_out.anc3[u][1] = a9[7];
            s_out.anc3[u][2] = a9[8];
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                s_out.anc9[u][k] = a9[k];
            }
        } else {
            s_out.tok_ids[u] = anchor;
            s_out.parent[u] = -1;
            s_out.depth[u] = 0;
            s_out.tree_mask[u] = 1u;
            s_out.node_prob[u] = 0.0f;
            s_out.anc3[u][0] = -3;
            s_out.anc3[u][1] = -2;
            s_out.anc3[u][2] = -1;
#pragma unroll
            for (int k = 0; k < 9; ++k) {
                s_out.anc9[u][k] = (int8_t)(k - 9);
            }
        }
    }
    __syncthreads();
    if (tid < (int)(sizeof(BarbatosQwen4TreeMeta) / 4)) {
        reinterpret_cast<uint32_t*>(out_tree)[tid] = reinterpret_cast<const uint32_t*>(&s_out)[tid];
    }
    __syncthreads();
    barbatos_pdl_launch_dependents();
}

// ---- 12. Mapped Draft Logit Penalties for SPECIAL_MAP=1 (<=256 special columns in SMEM) ----
constexpr int kQdfMaxSpecialCols = 256;

__global__ void __launch_bounds__(256) qdf2_apply_penalties_mapped_f32_kernel(
    float* __restrict__ logits,
    int32_t n_cols,
    int32_t base_rows,
    const int32_t* __restrict__ special_tok_ids,
    const BarbatosLogitPenaltyDesc* __restrict__ descs,
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ token_counts
) {
    __shared__ int32_t s_spec_tok[kQdfMaxSpecialCols];
    __shared__ int32_t s_wmin[8];
    __shared__ int32_t s_wmax[8];
    __shared__ int32_t s_spec_min;
    __shared__ int32_t s_spec_max;

    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    if (!descs || !token_ids || !token_counts) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const BarbatosLogitPenaltyDesc d = descs[r];
    const int n = d.n_entries;
    if (n <= 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const float pp = d.presence_penalty;
    const float fp = d.frequency_penalty;
    const float rp = d.repetition_penalty;
    const bool has_rp = (rp > 0.0f && fabsf(rp - 1.0f) > 1e-6f);
    const bool has_bans = (d.pad0 != 0);
    if (pp == 0.0f && fp == 0.0f && !has_rp && !has_bans) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const int n_special = n_cols - base_rows;
    int32_t spec_min = 0x7fffffff;
    int32_t spec_max = -0x7fffffff - 1;
    if (n_special > 0) {
        int32_t tmin = 0x7fffffff;
        int32_t tmax = -0x7fffffff - 1;
        if (tid < n_special) {
            const int32_t st = __ldg(special_tok_ids + tid);
            s_spec_tok[tid] = st;
            tmin = st;
            tmax = st;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            tmin = min(tmin, __shfl_xor_sync(0xffffffffu, tmin, o));
            tmax = max(tmax, __shfl_xor_sync(0xffffffffu, tmax, o));
        }
        const int warp = tid >> 5;
        const int lane = tid & 31;
        if (lane == 0) {
            s_wmin[warp] = tmin;
            s_wmax[warp] = tmax;
        }
        __syncthreads();
        if (tid == 0) {
            int32_t mn = s_wmin[0];
            int32_t mx = s_wmax[0];
#pragma unroll
            for (int w = 1; w < 8; ++w) {
                mn = min(mn, s_wmin[w]);
                mx = max(mx, s_wmax[w]);
            }
            s_spec_min = mn;
            s_spec_max = mx;
        }
        __syncthreads();
        spec_min = s_spec_min;
        spec_max = s_spec_max;
    }

    float* row = logits + (size_t)r * (size_t)n_cols;
    const int off = d.entry_offset;
    for (int i = tid; i < n; i += blockDim.x) {
        const int32_t tok = token_ids[off + i];
        int32_t col = -1;
        if ((uint32_t)tok < (uint32_t)base_rows) {
            col = tok;
        } else if (n_special > 0 && tok >= spec_min && tok <= spec_max) {
            for (int j = 0; j < n_special; ++j) {
                if (s_spec_tok[j] == tok) {
                    col = base_rows + j;
                    break;
                }
            }
        }
        if (col >= 0) {
            const uint16_t cnt = token_counts[off + i];
            if (cnt == 0xFFFFu) {
                row[col] = -1e30f;
            } else if (cnt > 0) {
                float v = row[col];
                if (has_rp) {
                    v = (v > 0.0f) ? (v / rp) : (v * rp);
                }
                if (pp != 0.0f) {
                    v -= pp;
                }
                if (fp != 0.0f) {
                    v -= fp * (float)cnt;
                }
                row[col] = v;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// ---- 12b. General O(1) Inverse-Mapped Draft Logit Penalties (supports arbitrary frequency-ranked col_map) ----
__global__ void __launch_bounds__(256) qdf2_apply_penalties_invmap_f32_kernel(
    float* __restrict__ logits,
    int32_t n_cols,
    int32_t n_vocab,
    const int32_t* __restrict__ tok_to_col,
    const BarbatosLogitPenaltyDesc* __restrict__ descs,
    const int32_t* __restrict__ token_ids,
    const uint16_t* __restrict__ token_counts
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    barbatos_pdl_wait();
    if (!descs || !token_ids || !token_counts) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const BarbatosLogitPenaltyDesc d = descs[r];
    const int n = d.n_entries;
    if (n <= 0) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const float pp = d.presence_penalty;
    const float fp = d.frequency_penalty;
    const float rp = d.repetition_penalty;
    const bool has_rp = (rp > 0.0f && fabsf(rp - 1.0f) > 1e-6f);
    const bool has_bans = (d.pad0 != 0);
    if (pp == 0.0f && fp == 0.0f && !has_rp && !has_bans) {
        barbatos_pdl_launch_dependents();
        return;
    }

    float* row = logits + (size_t)r * (size_t)n_cols;
    const int off = d.entry_offset;
    for (int i = tid; i < n; i += blockDim.x) {
        const int32_t tok = token_ids[off + i];
        if ((uint32_t)tok < (uint32_t)n_vocab) {
            const int32_t col = __ldg(tok_to_col + tok);
            if ((uint32_t)col < (uint32_t)n_cols) {
                const uint16_t cnt = token_counts[off + i];
                if (cnt == 0xFFFFu) {
                    row[col] = -1e30f;
                } else if (cnt > 0) {
                    float v = row[col];
                    if (has_rp) {
                        v = (v > 0.0f) ? (v / rp) : (v * rp);
                    }
                    if (pp != 0.0f) {
                        v -= pp;
                    }
                    if (fp != 0.0f) {
                        v -= fp * (float)cnt;
                    }
                    row[col] = v;
                }
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

// ---- 13. Fast GPU Row Gather for Compact Draft LM Head (Q8_0 SoA & NVFP4) ----
__global__ void __launch_bounds__(256) qdf2_gather_q8_soa_rows_kernel(
    const uint8_t* __restrict__ src_q8_soa,
    int32_t src_rows,
    const int32_t* __restrict__ col_map,
    int32_t dst_rows,
    int32_t dim,
    uint8_t* __restrict__ dst_q8_soa
) {
    const int r = blockIdx.x;
    if (r >= dst_rows) return;
    const int tid = threadIdx.x;
    const int32_t src_r = col_map[r];
    if ((uint32_t)src_r >= (uint32_t)src_rows) return;

    const int n_blocks = dim >> 5;
    const size_t qs_u4 = (size_t)dim >> 4; // 16-byte chunks
    const uint4* src_qs = reinterpret_cast<const uint4*>(src_q8_soa + (size_t)src_r * (size_t)dim);
    uint4* dst_qs = reinterpret_cast<uint4*>(dst_q8_soa + (size_t)r * (size_t)dim);
    for (size_t i = tid; i < qs_u4; i += blockDim.x) {
        dst_qs[i] = src_qs[i];
    }

    const uint16_t* src_ds = reinterpret_cast<const uint16_t*>(
        src_q8_soa + (size_t)src_rows * (size_t)dim) + (size_t)src_r * (size_t)n_blocks;
    uint16_t* dst_ds = reinterpret_cast<uint16_t*>(
        dst_q8_soa + (size_t)dst_rows * (size_t)dim) + (size_t)r * (size_t)n_blocks;
    for (int i = tid; i < n_blocks; i += blockDim.x) {
        dst_ds[i] = src_ds[i];
    }
}

__global__ void __launch_bounds__(256) qdf2_gather_nvfp4_rows_kernel(
    const uint8_t* __restrict__ src_nvfp4,
    int32_t src_rows,
    const int32_t* __restrict__ col_map,
    int32_t dst_rows,
    int32_t row_bytes,
    uint8_t* __restrict__ dst_nvfp4
) {
    const int r = blockIdx.x;
    if (r >= dst_rows) return;
    const int tid = threadIdx.x;
    const int32_t src_r = col_map[r];
    if ((uint32_t)src_r >= (uint32_t)src_rows) return;

    const int n_u32 = row_bytes >> 2;
    const uint32_t* src = reinterpret_cast<const uint32_t*>(src_nvfp4 + (size_t)src_r * (size_t)row_bytes);
    uint32_t* dst = reinterpret_cast<uint32_t*>(dst_nvfp4 + (size_t)r * (size_t)row_bytes);
    for (int i = tid; i < n_u32; i += blockDim.x) {
        dst[i] = src[i];
    }
}

}  // namespace

namespace barbatos_df2 {

int32_t launch_top16(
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
    if (n_drafts <= 0 || n_cols <= 0) return 0;
    const int32_t chunks = (n_cols + kTopChunk - 1) / kTopChunk;
    if (chunks > 64) return (int32_t)cudaErrorInvalidValue;
    float2* part = (float2*)scratch;
    float2* part_lse = part + (int64_t)n_drafts * chunks * kTopK;
    dim3 grid((unsigned)n_drafts, (unsigned)chunks);
    cudaError_t err = barbatos_launch_pdl(
        qdf2_top16_part_kernel, grid, dim3(256), 0, stream,
        logits, n_cols, cap, part, part_lse);
    if (err != cudaSuccess) return (int32_t)err;
    return (int32_t)barbatos_launch_pdl(
        qdf2_top16_merge_kernel, dim3((unsigned)n_drafts), dim3(512), 0, stream,
        part, part_lse, chunks, n_vocab, n_cols, col_map, cap, cand_out, tail_lse_out);
}

int32_t launch_select(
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
    if (batch <= 0 || n_drafts <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(
        qdf2_select_kernel, dim3((unsigned)batch), dim3(512), 0, stream,
        meta_dev, cand, tail_lse, g, pred, succ, n_drafts, cap, ids_out, conf_out);
}

}  // namespace barbatos_df2

extern "C" {

int32_t barbatos_qdf2_quantize_bf16_to_q8_soa(
    const uint16_t* src_bf16,
    void* dst_q8_soa,
    int32_t n_rows,
    int32_t dim,
    void* stream
) {
    if (n_rows <= 0) return 0;
    qdf2_quantize_bf16_to_q8_soa_kernel<<<(unsigned)n_rows, 256, 0, (cudaStream_t)stream>>>(
        src_bf16, (uint8_t*)dst_q8_soa, n_rows, dim);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qdf2_make_mask(
    const uint16_t* emb_bf16,
    int32_t mask_id,
    float* mask_out,
    void* stream
) {
    if (mask_id < 0) return (int32_t)cudaErrorInvalidValue;
    qdf2_make_mask_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(emb_bf16, mask_id, mask_out);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qdf2_pack_taps_q8_1(
    const float* tap,
    int32_t tap_stride_rows,
    int32_t row0,
    int32_t rows,
    void* out_q8_1,
    void* stream
) {
    if (rows <= 0) return 0;
    constexpr int kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    dim3 grid((unsigned)rows, (unsigned)((kTotalBlocks + 7) / 8));
    return (int32_t)barbatos_launch_pdl(
        qdf2_pack_taps_q8_1_kernel, grid, dim3(256), 0, stream,
        tap, tap_stride_rows, row0, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_qdf2_kv_commit(
    const float* kb,
    const float* vb,
    const float* k_norm,
    float eps,
    float rope_base,
    int32_t pos0,
    int32_t rows,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
) {
    if (rows <= 0) return 0;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) return (int32_t)cudaErrorInvalidValue;
    const RopeFreq rope = make_rope_freq(rope_base);
    dim3 grid((unsigned)rows, kQdfKvHeads);
    return (int32_t)barbatos_launch_pdl(
        qdf2_kv_commit_kernel, grid, dim3(kQdfHeadDim), 0, stream,
        kb, vb, k_norm, eps, rope, pos0, k_ring, v_ring, cap - 1);
}

int32_t barbatos_qdf2_block_inputs_norm_q8_batch(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    int32_t batch,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qdf2_block_inputs_norm_q8_kernel, dim3((unsigned)(batch * kQdfBlock)), dim3(256), 0, stream,
        emb_bf16, meta_dev, mask_vec, l0_attn_norm, df2_eps, x_out, xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_qdf2_block_inputs_norm_q8(
    const uint16_t* emb_bf16,
    const int32_t* meta_dev,
    const float* mask_vec,
    const float* l0_attn_norm,
    float df2_eps,
    float* x_out,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    return barbatos_qdf2_block_inputs_norm_q8_batch(
        emb_bf16, meta_dev, mask_vec, l0_attn_norm, df2_eps, 1, x_out, xn_out, act_q8_out, stream);
}

int32_t barbatos_qdf2_conv2_pre_q8_batch(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qdf2_conv2_pre_q8_kernel, dim3((unsigned)(batch * kQdfBlock)), dim3(256), 0, stream,
        z, dyn, base, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_qdf2_conv2_pre_q8(
    const float* z,
    const float* dyn,
    const float* base,
    void* act_q8_out,
    void* stream
) {
    return barbatos_qdf2_conv2_pre_q8_batch(z, dyn, base, 1, act_q8_out, stream);
}

int32_t barbatos_qdf2_conv2_post_add_norm_q8_batch(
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
    if (batch <= 0 || batch > kQdfMaxBatch) return (int32_t)cudaErrorInvalidValue;
    return (int32_t)barbatos_launch_pdl(
        qdf2_conv2_post_add_norm_q8_kernel, dim3((unsigned)(batch * kQdfBlock)), dim3(256), 0, stream,
        z, dyn, base, x, norm_w, eps, xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_qdf2_conv2_post_add_norm_q8(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    return barbatos_qdf2_conv2_post_add_norm_q8_batch(
        z, dyn, base, x, norm_w, eps, 1, xn_out, act_q8_out, stream);
}

int32_t barbatos_qdf2_block_qk_prep_batch(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    float* q_rot_out,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t batch,
    int32_t cap,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const RopeFreq rope = make_rope_freq(rope_base);
    dim3 grid((unsigned)(batch * kQdfBlock), kQdfHeads + kQdfKvHeads);
    return (int32_t)barbatos_launch_pdl(
        qdf2_block_qk_prep_kernel, grid, dim3(kQdfHeadDim), 0, stream,
        q, kb, vb, q_norm, k_norm, eps, rope, meta_dev, q_rot_out,
        (uint16_t*)nullptr, (uint16_t*)nullptr, k_rings_dev, v_rings_dev, cap - 1);
}

int32_t barbatos_qdf2_block_qk_prep(
    const float* q,
    const float* kb,
    const float* vb,
    const float* q_norm,
    const float* k_norm,
    float eps,
    float rope_base,
    const int32_t* meta_dev,
    float* q_rot_out,
    uint16_t* k_ring,
    uint16_t* v_ring,
    int32_t cap,
    void* stream
) {
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) return (int32_t)cudaErrorInvalidValue;
    const RopeFreq rope = make_rope_freq(rope_base);
    dim3 grid(kQdfBlock, kQdfHeads + kQdfKvHeads);
    return (int32_t)barbatos_launch_pdl(
        qdf2_block_qk_prep_kernel, grid, dim3(kQdfHeadDim), 0, stream,
        q, kb, vb, q_norm, k_norm, eps, rope, meta_dev, q_rot_out,
        k_ring, v_ring, (const uint64_t*)nullptr, (const uint64_t*)nullptr, cap - 1);
}

static int32_t qdf2_block_attn_gqa8_impl(
    const float* q_rot,
    const uint16_t* k_ring_single,
    const uint16_t* v_ring_single,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    bool use_tc,
    void* out_q8,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || window <= 0 || cap <= 0 || (cap & (cap - 1)) != 0 ||
        cap < window + kQdfBlock || out_rows_per_blk <= 0 || out_rows_per_blk > kQdfBlock ||
        !q_rot || !meta_dev || !out_q8 ||
        (!k_rings_dev && !k_ring_single) || (!v_rings_dev && !v_ring_single)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t split_k = use_tc ? qdf_tc_splits(batch) : qdf_splits(batch);
    cudaError_t err;
    if (use_tc) {
        dim3 grid_part(kQdfKvHeads, (unsigned)(batch * split_k));
        err = barbatos_launch_pdl(
            qdf2_block_attn_gqa8_tc_part_kernel<32>, grid_part, dim3(128), 0, stream,
            q_rot, k_ring_single, v_ring_single, k_rings_dev, v_rings_dev, meta_dev,
            cap - 1, window, split_k);
    } else {
        dim3 grid_part(kQdfKvHeads, kQdfBlock / 2, (unsigned)(batch * split_k));
        err = barbatos_launch_pdl(
            qdf2_block_attn_gqa8_part_kernel, grid_part, dim3(512), 0, stream,
            q_rot, k_ring_single, v_ring_single, k_rings_dev, v_rings_dev, meta_dev,
            cap - 1, window, split_k);
    }
    if (err != cudaSuccess) return (int32_t)err;
    dim3 grid_merge(kQdfHeads, (unsigned)out_rows_per_blk, (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qdf2_block_attn_gqa8_merge_q8_kernel, grid_merge, dim3(32), 0, stream,
        split_k, out_rows_per_blk, (SmemQ8_1*)out_q8);
}

int32_t barbatos_qdf2_block_attn_q8_batch(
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
    return qdf2_block_attn_gqa8_impl(
        q_rot, nullptr, nullptr, k_rings_dev, v_rings_dev, meta_dev,
        batch, cap, window, kQdfBlock, false, out_q8, stream);
}

int32_t barbatos_qdf2_block_attn_q8(
    const float* q_rot,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* meta_dev,
    int32_t cap,
    int32_t window,
    void* out_q8,
    void* stream
) {
    return qdf2_block_attn_gqa8_impl(
        q_rot, k_ring, v_ring, nullptr, nullptr, meta_dev,
        1, cap, window, kQdfBlock, false, out_q8, stream);
}

int32_t barbatos_qdf2_block_attn_q8_batch_rows(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    void* out_q8,
    void* stream
) {
    return qdf2_block_attn_gqa8_impl(
        q_rot, nullptr, nullptr, k_rings_dev, v_rings_dev, meta_dev,
        batch, cap, window, out_rows_per_blk, false, out_q8, stream);
}

int32_t barbatos_qdf2_block_attn_q8_tc_batch(
    const float* q_rot,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    const int32_t* meta_dev,
    int32_t batch,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    void* out_q8,
    void* stream
) {
    return qdf2_block_attn_gqa8_impl(
        q_rot, nullptr, nullptr, k_rings_dev, v_rings_dev, meta_dev,
        batch, cap, window, out_rows_per_blk, true, out_q8, stream);
}

int32_t barbatos_qdf2_block_attn_q8_tc(
    const float* q_rot,
    const uint16_t* k_ring,
    const uint16_t* v_ring,
    const int32_t* meta_dev,
    int32_t cap,
    int32_t window,
    int32_t out_rows_per_blk,
    void* out_q8,
    void* stream
) {
    return qdf2_block_attn_gqa8_impl(
        q_rot, k_ring, v_ring, nullptr, nullptr, meta_dev,
        1, cap, window, out_rows_per_blk, true, out_q8, stream);
}

int32_t barbatos_qdf2_conv2_pre_q8_strided(
    const float* z,
    const float* dyn,
    const float* base,
    int32_t batch,
    int32_t rows_per_blk,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || rows_per_blk <= 0 || rows_per_blk > kQdfBlock ||
        !z || !dyn || !base || !act_q8_out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qdf2_conv2_pre_q8_strided_kernel,
        dim3((unsigned)(batch * rows_per_blk)), dim3(256), 0, stream,
        z, dyn, base, rows_per_blk, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_qdf2_conv2_post_add_norm_q8_strided(
    const float* z,
    const float* dyn,
    const float* base,
    float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t rows_per_blk,
    int32_t dyn_stride_per_blk,
    float* xn_out,
    void* act_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || rows_per_blk <= 0 || rows_per_blk > kQdfBlock ||
        dyn_stride_per_blk < rows_per_blk || dyn_stride_per_blk > kQdfBlock ||
        !z || !dyn || !base || !x || (norm_w && (!xn_out || !act_q8_out))) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qdf2_conv2_post_add_norm_q8_strided_kernel,
        dim3((unsigned)(batch * rows_per_blk)), dim3(256), 0, stream,
        z, dyn, base, x, norm_w, eps, rows_per_blk, dyn_stride_per_blk,
        xn_out, (SmemQ8_1*)act_q8_out);
}

int32_t barbatos_qdf2_apply_penalties_invmap_f32(
    float* logits,
    int32_t rows,
    int32_t n_cols,
    int32_t n_vocab,
    const int32_t* tok_to_col_dev,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
) {
    if (rows < 0 || n_cols <= 0 || n_vocab <= 0 || !tok_to_col_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (rows == 0) return 0;
    if (!logits) return (int32_t)cudaErrorInvalidValue;
    if (!descs_dev || !token_ids_dev || !token_counts_dev) return 0;
    return (int32_t)barbatos_launch_pdl(
        qdf2_apply_penalties_invmap_f32_kernel,
        dim3((unsigned)rows), dim3(256), 0, stream,
        logits, n_cols, n_vocab, tok_to_col_dev,
        (const BarbatosLogitPenaltyDesc*)descs_dev,
        token_ids_dev, token_counts_dev);
}

int32_t barbatos_qdf2_gather_q8_soa_rows(
    const void* src_q8_soa,
    int32_t src_rows,
    const int32_t* col_map_dev,
    int32_t dst_rows,
    int32_t dim,
    void* dst_q8_soa,
    void* stream
) {
    if (dst_rows < 0 || src_rows <= 0 || dim <= 0 || (dim & 31) != 0 ||
        !src_q8_soa || !col_map_dev || !dst_q8_soa) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (dst_rows == 0) return 0;
    qdf2_gather_q8_soa_rows_kernel<<<(unsigned)dst_rows, 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)src_q8_soa, src_rows, col_map_dev, dst_rows, dim, (uint8_t*)dst_q8_soa);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qdf2_gather_nvfp4_rows(
    const void* src_nvfp4,
    int32_t src_rows,
    const int32_t* col_map_dev,
    int32_t dst_rows,
    int32_t row_bytes,
    void* dst_nvfp4,
    void* stream
) {
    if (dst_rows < 0 || src_rows <= 0 || row_bytes <= 0 || (row_bytes & 3) != 0 ||
        !src_nvfp4 || !col_map_dev || !dst_nvfp4) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (dst_rows == 0) return 0;
    qdf2_gather_nvfp4_rows_kernel<<<(unsigned)dst_rows, 256, 0, (cudaStream_t)stream>>>(
        (const uint8_t*)src_nvfp4, src_rows, col_map_dev, dst_rows, row_bytes, (uint8_t*)dst_nvfp4);
    return (int32_t)cudaGetLastError();
}

int32_t barbatos_qdf2_norm_draft_rows_batch(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t batch,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
) {
    if (batch <= 0 || batch > kQdfMaxBatch || n_drafts <= 0 || n_drafts >= kQdfBlock) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)n_drafts, (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qdf2_norm_draft_rows_kernel, grid, dim3(256), 0, stream,
        x, norm_w, eps, n_drafts, hd_out, (SmemQ8_1*)hd_q8_out);
}

int32_t barbatos_qdf2_norm_draft_rows(
    const float* x,
    const float* norm_w,
    float eps,
    int32_t n_drafts,
    float* hd_out,
    void* hd_q8_out,
    void* stream
) {
    return barbatos_qdf2_norm_draft_rows_batch(x, norm_w, eps, 1, n_drafts, hd_out, hd_q8_out, stream);
}

int32_t barbatos_qdf2_top16(
    const float* logits,
    int32_t n_drafts,
    int32_t n_vocab,
    float cap,
    void* scratch,
    int32_t* cand_out,
    float* tail_lse_out,
    void* stream
) {
    return barbatos_df2::launch_top16(
        logits, n_drafts, n_vocab, n_vocab, nullptr, cap, scratch, cand_out, tail_lse_out, stream);
}

int32_t barbatos_qdf2_top16_mapped(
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

int32_t barbatos_qdf2_apply_penalties_mapped_f32(
    float* logits,
    int32_t rows,
    int32_t n_cols,
    int32_t base_rows,
    const int32_t* special_tok_ids_dev,
    const void* descs_dev,
    const int32_t* token_ids_dev,
    const uint16_t* token_counts_dev,
    void* stream
) {
    if (rows < 0 || n_cols <= 0 || base_rows < 0 || base_rows > n_cols) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t n_special = n_cols - base_rows;
    if (n_special > kQdfMaxSpecialCols || (n_special > 0 && special_tok_ids_dev == nullptr)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (rows == 0) return 0;
    if (logits == nullptr) return (int32_t)cudaErrorInvalidValue;
    if (!descs_dev || !token_ids_dev || !token_counts_dev) return 0;
    return (int32_t)barbatos_launch_pdl(
        qdf2_apply_penalties_mapped_f32_kernel,
        dim3((unsigned)rows), dim3(256), 0, stream,
        logits, n_cols, base_rows, special_tok_ids_dev,
        (const BarbatosLogitPenaltyDesc*)descs_dev,
        token_ids_dev, token_counts_dev);
}

int32_t barbatos_qdf2_pack_taps_q8_1_indexed(
    const float* tap,
    int32_t tap_stride_rows,
    const int32_t* commit_meta,
    int32_t total_rows,
    void* out_q8_1,
    void* stream
) {
    if (total_rows <= 0) return 0;
    constexpr int kTotalBlocks = kQdfTaps * kQdfBlocksPerRow; // 320
    dim3 grid((unsigned)total_rows, (unsigned)((kTotalBlocks + 7) / 8));
    return (int32_t)barbatos_launch_pdl(
        qdf2_pack_taps_q8_1_indexed_kernel, grid, dim3(256), 0, stream,
        tap, tap_stride_rows, commit_meta, (SmemQ8_1*)out_q8_1);
}

int32_t barbatos_qdf2_kv_commit_all_layers_batch(
    const float* kb,
    const float* vb,
    const uint64_t* k_norm_ptrs,
    float eps,
    float rope_base,
    const int32_t* commit_meta,
    const uint64_t* k_rings_dev,
    const uint64_t* v_rings_dev,
    int32_t n_layers,
    int32_t batch,
    int32_t total_rows,
    int32_t cap,
    void* stream
) {
    if (total_rows <= 0 || n_layers <= 0 || batch <= 0) return 0;
    if (cap <= 0 || (cap & (cap - 1)) != 0 || cap < kQdfBlock) return (int32_t)cudaErrorInvalidValue;
    const RopeFreq rope = make_rope_freq(rope_base);
    dim3 grid((unsigned)total_rows, (unsigned)(n_layers * kQdfKvHeads));
    return (int32_t)barbatos_launch_pdl(
        qdf2_kv_commit_all_layers_batch_kernel, grid, dim3(kQdfHeadDim), 0, stream,
        kb, vb, k_norm_ptrs, eps, rope, commit_meta, k_rings_dev, v_rings_dev,
        batch, total_rows, cap - 1);
}

int32_t barbatos_qdf2_select_batch(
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
    return barbatos_df2::launch_select(
        meta_dev, cand, tail_lse, g, pred, succ, batch, n_drafts, cap, ids_out, conf_out, stream);
}

int32_t barbatos_qdf2_select_sampled_batch(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    const void* sample_params_dev,
    int32_t batch,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    int32_t* draft_q_ids_out,
    float* draft_q_probs_out,
    void* stream
) {
    if (batch <= 0 || n_drafts <= 0 || !meta_dev || !cand || !g || !pred || !succ || !ids_out || !conf_out) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if ((draft_q_ids_out == nullptr) != (draft_q_probs_out == nullptr)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qdf2_select_sampled_kernel, dim3((unsigned)batch), dim3(512), 0, stream,
        meta_dev, cand, tail_lse, g, pred, succ,
        (const BarbatosTopKpParams*)sample_params_dev,
        n_drafts, cap, ids_out, conf_out, draft_q_ids_out, draft_q_probs_out);
}

int32_t barbatos_qdf2_select(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t n_drafts,
    float cap,
    int32_t* ids_out,
    float* conf_out,
    void* stream
) {
    return barbatos_df2::launch_select(
        meta_dev, cand, tail_lse, g, pred, succ, 1, n_drafts, cap, ids_out, conf_out, stream);
}

int32_t barbatos_qdf2_select_tree_f32(
    const int32_t* meta_dev,
    const int32_t* cand,
    const float* tail_lse,
    const float* g,
    const uint16_t* pred,
    const uint16_t* succ,
    int32_t n_drafts,
    int32_t tree_nodes,
    int32_t max_branches,
    float cap,
    BarbatosQwen4TreeMeta* out_tree,
    void* stream
) {
    if (n_drafts < 1 || n_drafts >= kQdfBlock
        || tree_nodes < 1 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES
        || max_branches < 1 || max_branches > BARBATOS_QWEN4_TREE_MAX_BRANCHES
        || !meta_dev || !cand || !g || !out_tree
        || ((pred == nullptr) != (succ == nullptr))) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(
        qdf2_select_tree_kernel, dim3(1), dim3(512), 0, stream,
        meta_dev, cand, tail_lse, g, pred, succ, n_drafts, tree_nodes, max_branches, cap, out_tree);
}

}  // extern "C"
