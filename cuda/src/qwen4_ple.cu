// barbatos/cuda/src/qwen4_ple.cu
// Qwen4-35B-A3B Per-Layer N-Gram Embedding (PLE) postops + dilated causal conv1d (k=4, d=3, history=9).
// Pitfall #3 enforced: conv1d consumes `grouped_norm(gated, ple_norm_conv)`, NOT raw `gated`!

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"
#include "barbatos_ptx_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>

namespace {

__device__ __forceinline__ float warp_sum_ple(float v) {
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) v += __shfl_xor_sync(0xffffffffu, v, m);
    return v;
}

__device__ __forceinline__ float sigmoid_ple(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// GPU-resident PLE table gather + dequantize (Q4_0: 72 B/row = 4 blocks x 18 B -> 128 f32).
// Bit-exact match to `BasaltContainer::read_ple_rows_q4_0` (low nibble -> 0..15, high -> 16..31).
// Grid: (n_rows), Block: (128). 100% CUDA-Graph capture safe.
__global__ void __launch_bounds__(128) qwen4_ple_gather_q4_0_kernel(
    const uint8_t* __restrict__ table,
    const uint64_t* __restrict__ row_ids,
    float* __restrict__ out,
    int32_t n_rows,
    uint64_t total_rows
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int d = threadIdx.x;  // 0..127
    const uint64_t rid = __ldg(row_ids + r);
    if (rid >= total_rows) {
        out[(size_t)r * 128 + d] = 0.0f;
        return;
    }
    const int blk = d >> 5;   // 0..3
    const int lane = d & 31;  // 0..31
    // 72 and 18 are both even, and `table` is 256-byte aligned -> `bptr` is guaranteed 2-byte aligned.
    const uint8_t* bptr = table + rid * 72ULL + (size_t)blk * 18ULL;
    const uint16_t d_bits = __ldg(reinterpret_cast<const uint16_t*>(bptr));
    const float scale = __half2float(__ushort_as_half(d_bits));
    const uint8_t byte = __ldg(bptr + 2 + (lane & 15));
    const int q = (lane < 16) ? ((int)(byte & 0x0fu) - 8) : ((int)(byte >> 4) - 8);
    out[(size_t)r * 128 + d] = (float)q * scale;
}

// GPU-resident PLE table gather + dequantize (Q8_0: 136 B/row = 4 blocks x 34 B -> 128 f32).
// Grid: (n_rows), Block: (128).
__global__ void __launch_bounds__(128) qwen4_ple_gather_q8_0_kernel(
    const uint8_t* __restrict__ table,
    const uint64_t* __restrict__ row_ids,
    float* __restrict__ out,
    int32_t n_rows,
    uint64_t total_rows
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int d = threadIdx.x;  // 0..127
    const uint64_t rid = __ldg(row_ids + r);
    if (rid >= total_rows) {
        out[(size_t)r * 128 + d] = 0.0f;
        return;
    }
    const int blk = d >> 5;   // 0..3
    const int lane = d & 31;  // 0..31
    const uint8_t* bptr = table + rid * 136ULL + (size_t)blk * 34ULL;
    const uint16_t d_bits = __ldg(reinterpret_cast<const uint16_t*>(bptr));
    const float scale = __half2float(__ushort_as_half(d_bits));
    const int8_t q = (int8_t)__ldg(bptr + 2 + lane);
    out[(size_t)r * 128 + d] = (float)q * scale;
}

// GPU-resident PLE table gather (BF16: 256 B/row = 128 x uint16 -> 128 f32, zero dequant).
// Grid: (n_rows), Block: (128). 100% CUDA-Graph capture safe.
__global__ void __launch_bounds__(128) qwen4_ple_gather_bf16_kernel(
    const uint8_t* __restrict__ table,
    const uint64_t* __restrict__ row_ids,
    float* __restrict__ out,
    int32_t n_rows,
    uint64_t total_rows
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int d = threadIdx.x;  // 0..127
    const uint64_t rid = __ldg(row_ids + r);
    if (rid >= total_rows) {
        out[(size_t)r * 128 + d] = 0.0f;
        return;
    }
    const uint16_t bf_bits = __ldg(reinterpret_cast<const uint16_t*>(table + rid * 256ULL) + d);
    out[(size_t)r * 128 + d] = __uint_as_float((uint32_t)bf_bits << 16);
}

// GPU-resident PLE table gather + dequantize (NVFP4: 72 B/row = 2 blocks x 36 B -> 128 f32).
// Each 36-byte NVFP4-64 block matches Barbatos's Blackwell dense/MoE convention:
//   bytes 0..3 : 4 x UE4M3 positive block-16 scales (codes 0..126; bit 7 masked)
//   bytes 4..35: 4 sub-blocks x 8 bytes of split-half packed E2M1 nibbles
//                (byte 4 + 8*s + j: low nibble -> elem 16*s + j, high nibble -> elem 16*s + j + 8).
// Direct UE4M3 scale (global_scale = 1.0) -> exact 72 B/row = 10.729 GiB for 160M rows.
// Grid: (n_rows), Block: (128). 100% CUDA-Graph capture safe.
__global__ void __launch_bounds__(128) qwen4_ple_gather_nvfp4_kernel(
    const uint8_t* __restrict__ table,
    const uint64_t* __restrict__ row_ids,
    float* __restrict__ out,
    int32_t n_rows,
    uint64_t total_rows
) {
    const int r = blockIdx.x;
    if (r >= n_rows) return;
    const int d = threadIdx.x;  // 0..127
    const uint64_t rid = __ldg(row_ids + r);
    if (rid >= total_rows) {
        out[(size_t)r * 128 + d] = 0.0f;
        return;
    }
    const int blk = d >> 6;        // 0..1 (64-element NVFP4 block)
    const int sub = (d >> 4) & 3;  // 0..3 (16-element sub-block)
    const int lane = d & 15;       // 0..15 within sub-block
    const uint8_t* bptr = table + rid * 72ULL + (size_t)blk * 36ULL;
    const uint8_t sc_code = __ldg(bptr + sub) & 0x7fu;
    const float scale = __low2float(barbatos_ptx::fp8x2_e4m3_to_half2((uint16_t)sc_code));
    const uint8_t code_byte = __ldg(bptr + 4 + sub * 8 + (lane & 7));
    const float2 f2 = __half22float2(barbatos_ptx::fp4x2_to_half2(code_byte));
    const float q = (lane < 8) ? f2.x : f2.y;
    out[(size_t)r * 128 + d] = q * scale;
}

// Compute gated_value[r, s, c] = sigmoid(sign(dot) * sqrt(max(|dot|, 1e-6))) * value[r, c]
// where dot = sum_c(norm_key(key)[r, s, c] * norm_query(H)[r, s, c]) / sqrt(h_dim).
// Grid: (rows * hc_count), Block: 256
__global__ void __launch_bounds__(256) qwen4_ple_gate_kernel(
    const float* __restrict__ key_normed,    // [rows, hc_count * h_dim]
    const float* __restrict__ query_normed,  // [rows, hc_count * h_dim]
    const float* __restrict__ value,         // [rows, h_dim]
    float* __restrict__ gated_out,           // [rows, hc_count * h_dim]
    int32_t h_dim,
    int32_t hc_count
) {
    const int rs = blockIdx.x;
    const int r = rs / hc_count;
    const float* k = key_normed + (size_t)rs * h_dim;
    const float* q = query_normed + (size_t)rs * h_dim;
    const float* v = value + (size_t)r * h_dim;
    float* dst = gated_out + (size_t)rs * h_dim;

    float dot = 0.0f;
    for (int c = threadIdx.x; c < h_dim; c += 256) {
        dot = fmaf(k[c], q[c], dot);
    }
    dot = warp_sum_ple(dot);
    __shared__ float s_red[8];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    if (lane == 0) s_red[warp] = dot;
    __syncthreads();
    if (warp == 0) {
        float tot = (lane < 8) ? s_red[lane] : 0.0f;
        tot = warp_sum_ple(tot);
        if (lane == 0) {
            const float d_scaled = tot * rsqrtf((float)h_dim);
            const float mag = sqrtf(fmaxf(fabsf(d_scaled), 1e-6f));
            const float signed_g = (d_scaled > 0.0f) ? mag : ((d_scaled < 0.0f) ? -mag : 0.0f);
            s_red[0] = sigmoid_ple(signed_g);
        }
    }
    __syncthreads();
    const float g = s_red[0];
    for (int c = threadIdx.x; c < h_dim; c += 256) {
        dst[c] = g * v[c];
    }
}

// Dilated causal conv1d (kernel=4, dilation=3 -> taps at t-9, t-6, t-3, t) over `gated_normed[rows, C]`
// with persistent 9-step history buffer `hist[C, 9]` (index 0 = t-9, ..., index 8 = t-1),
// weight `conv_w_f16[C, 4]` (F16), and residual add into `h_inout += gated_raw + conv_out`!
__global__ void qwen4_ple_dilated_conv_add_kernel(
    float* __restrict__ h_inout,               // [rows, C]
    const float* __restrict__ gated_raw,       // [rows, C]
    const float* __restrict__ gated_normed,    // [rows, C]
    const uint16_t* __restrict__ conv_w_f16,   // [C, 4] F16
    float* __restrict__ hist,                  // [C, 9] (in/out)
    const uint64_t* __restrict__ hist_ptr_dev, // optional 1-elem device ptr table for slot-agnostic graphs
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __half* hw = reinterpret_cast<const __half*>(conv_w_f16 + (size_t)c * 4);
    const float w0 = __half2float(hw[0]);
    const float w1 = __half2float(hw[1]);
    const float w2 = __half2float(hw[2]);
    const float w3 = __half2float(hw[3]);

    float* eff_hist = (hist_ptr_dev != nullptr) ? reinterpret_cast<float*>(*hist_ptr_dev) : hist;
    float* st = eff_hist + (size_t)c * 9;
    float hbuf[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) hbuf[i] = st[i];

    for (int r = 0; r < rows; ++r) {
        const size_t idx = (size_t)r * C + c;
        const float xn = gated_normed[idx];
        // Taps at t-9 (hbuf[0]), t-6 (hbuf[3]), t-3 (hbuf[6]), t (xn)
        const float conv_v = hbuf[0] * w0 + hbuf[3] * w1 + hbuf[6] * w2 + xn * w3;
        const float conv_silu = conv_v / (1.0f + __expf(-conv_v));
        h_inout[idx] += gated_raw[idx] + conv_silu;
#pragma unroll
        for (int i = 0; i < 8; ++i) hbuf[i] = hbuf[i + 1];
        hbuf[8] = xn;
    }

#pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = hbuf[i];
}

// Snapshot-capturing dilated causal conv1d + add for speculative block verify (rows <= 16).
// Writes intermediate post-step history `r < rows - 1` to `hist_snaps[r * C * 9 + c * 9 .. +9]`
// and final post-step history `r == rows - 1` directly into `hist`.
__global__ void qwen4_ple_dilated_conv_add_snap_kernel(
    float* __restrict__ h_inout,               // [rows, C]
    const float* __restrict__ gated_raw,       // [rows, C]
    const float* __restrict__ gated_normed,    // [rows, C]
    const uint16_t* __restrict__ conv_w_f16,   // [C, 4] F16
    float* __restrict__ hist,                  // [C, 9] (in/out)
    float* __restrict__ hist_snaps,            // [rows, C, 9] (out, steps 0..rows-2)
    int32_t rows,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    const __half* hw = reinterpret_cast<const __half*>(conv_w_f16 + (size_t)c * 4);
    const float w0 = __half2float(hw[0]);
    const float w1 = __half2float(hw[1]);
    const float w2 = __half2float(hw[2]);
    const float w3 = __half2float(hw[3]);

    float* st = hist + (size_t)c * 9;
    float hbuf[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) hbuf[i] = st[i];

    for (int r = 0; r < rows; ++r) {
        const size_t idx = (size_t)r * C + c;
        const float xn = gated_normed[idx];
        const float conv_v = hbuf[0] * w0 + hbuf[3] * w1 + hbuf[6] * w2 + xn * w3;
        const float conv_silu = conv_v / (1.0f + __expf(-conv_v));
        h_inout[idx] += gated_raw[idx] + conv_silu;
#pragma unroll
        for (int i = 0; i < 8; ++i) hbuf[i] = hbuf[i + 1];
        hbuf[8] = xn;
        if (hist_snaps != nullptr && r + 1 < rows) {
            float* sn = hist_snaps + ((size_t)r * C + c) * 9;
#pragma unroll
            for (int i = 0; i < 9; ++i) sn[i] = hbuf[i];
        }
    }

    #pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = hbuf[i];
}

// Batched 1-step dilated causal conv1d + residual add across B slots via device pointer table.
// Grid: ((C + 255) / 256, batch), Block: 256 -> 1 launch & slot-UID-independent CUDA Graphs!
__global__ void qwen4_ple_dilated_conv_add_batch_kernel(
    float* __restrict__ h_inout,               // [batch, C]
    const float* __restrict__ gated_raw,       // [batch, C]
    const float* __restrict__ gated_normed,    // [batch, C]
    const uint16_t* __restrict__ conv_w_f16,   // [C, 4] F16
    const uint64_t* __restrict__ hist_ptrs,    // [batch] device ptrs to [C, 9]
    int32_t batch,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int bi = blockIdx.y;
    if (c >= C || bi >= batch) return;

    const __half* hw = reinterpret_cast<const __half*>(conv_w_f16 + (size_t)c * 4);
    const float w0 = __half2float(hw[0]);
    const float w1 = __half2float(hw[1]);
    const float w2 = __half2float(hw[2]);
    const float w3 = __half2float(hw[3]);

    float* hist = reinterpret_cast<float*>(hist_ptrs[bi]);
    float* st = hist + (size_t)c * 9;
    float hbuf[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) hbuf[i] = st[i];

    const size_t idx = (size_t)bi * C + c;
    const float xn = gated_normed[idx];
    const float conv_v = hbuf[0] * w0 + hbuf[3] * w1 + hbuf[6] * w2 + xn * w3;
    const float conv_silu = conv_v / (1.0f + __expf(-conv_v));
    h_inout[idx] += gated_raw[idx] + conv_silu;
#pragma unroll
    for (int i = 0; i < 8; ++i) st[i] = hbuf[i + 1];
    st[8] = xn;
}

// Batched multi-step snapshot-capturing dilated causal conv1d + add for BatchSpec (B*K <= 32, K <= 4).
// Slot-UID-agnostic via `hist_ptrs[batch]`! Writes intermediate snapshots `0..k_steps-2` into
// `hist_snaps_all[bi * lane_snap_elems + r * C * 9 + c * 9 .. +9]`.
// Grid: ((C + 255) / 256, batch), Block: 256.
__global__ void qwen4_ple_dilated_conv_add_batch_snap_kernel(
    float* __restrict__ h_inout,               // [batch * k_steps, C]
    const float* __restrict__ gated_raw,       // [batch * k_steps, C]
    const float* __restrict__ gated_normed,    // [batch * k_steps, C]
    const uint16_t* __restrict__ conv_w_f16,   // [C, 4] F16
    const uint64_t* __restrict__ hist_ptrs,    // [batch] device ptrs to [C, 9]
    float* __restrict__ hist_snaps_all,        // [batch, max_snaps, C, 9]
    int32_t batch,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int bi = blockIdx.y;
    if (c >= C || bi >= batch) return;
    barbatos_pdl_wait();

    const __half* hw = reinterpret_cast<const __half*>(conv_w_f16 + (size_t)c * 4);
    const float w0 = __half2float(hw[0]);
    const float w1 = __half2float(hw[1]);
    const float w2 = __half2float(hw[2]);
    const float w3 = __half2float(hw[3]);

    float* hist = reinterpret_cast<float*>(hist_ptrs[bi]);
    float* st = hist + (size_t)c * 9;
    float hbuf[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) hbuf[i] = st[i];

    const size_t row_base = (size_t)bi * k_steps;
    float* lane_snaps = hist_snaps_all + (size_t)bi * (size_t)max_snaps * (size_t)C * 9;
    for (int r = 0; r < k_steps; ++r) {
        const size_t idx = (row_base + r) * C + c;
        const float xn = gated_normed[idx];
        const float conv_v = hbuf[0] * w0 + hbuf[3] * w1 + hbuf[6] * w2 + xn * w3;
        const float conv_silu = conv_v / (1.0f + __expf(-conv_v));
        h_inout[idx] += gated_raw[idx] + conv_silu;
#pragma unroll
        for (int i = 0; i < 8; ++i) hbuf[i] = hbuf[i + 1];
        hbuf[8] = xn;
        if (hist_snaps_all != nullptr && r + 1 < k_steps && r < max_snaps) {
            float* sn = lane_snaps + ((size_t)r * C + c) * 9;
#pragma unroll
            for (int i = 0; i < 9; ++i) sn[i] = hbuf[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = hbuf[i];
    barbatos_pdl_launch_dependents();
}

__device__ __forceinline__ int64_t ple_rem_euclid_i64(int64_t a, int64_t v) {
    if (v <= 0) return 0;
    int64_t r = a % v;
    return (r < 0) ? (r + v) : r;
}

// Zero-sync GPU Draft -> Verify bridge (1 warp per lane, <2 us):
// Reads DFlash2 GPU draft IDs (or CPU prompt-lookup drafts), populates verify `tok_ids_out`,
// computes bit-exact 16-head PLE n-gram `ple_row_ids_out` (matching Rust `compute_ple_row_ids`),
// and forwards top-16 draft distributions GPU->GPU for exact Leviathan rejection sampling.
__global__ void __launch_bounds__(32) qwen4_bridge_draft_to_verify_kernel(
    const BarbatosQwen4DraftBridgeMeta* __restrict__ meta,
    const int32_t* __restrict__ df2_ids,
    const int32_t* __restrict__ lkp_drafts,
    const int32_t* __restrict__ df2_q_ids,
    const float* __restrict__ df2_q_probs,
    int32_t* __restrict__ tok_ids_out,
    uint64_t* __restrict__ ple_row_ids_out,
    int32_t* __restrict__ reject_draft_ids_out,
    int32_t* __restrict__ reject_q_ids_out,
    float* __restrict__ reject_q_probs_out,
    BarbatosQwen4PleHashConst ple_const,
    int32_t batch,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t use_rejection
) {
    const int bi = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (bi >= batch) return;

    const int k_steps = 1 + n_drafts;
    const int total_hist = 2 + k_steps;  // <= 10 (k_steps <= 8)
    __shared__ int32_t s_hist[10];
    __shared__ int32_t s_seg[10];

    const BarbatosQwen4DraftBridgeMeta m = meta[bi];
    const int gpu_lane = m.gpu_lane_idx;
    barbatos_pdl_wait();

    if (tid == 0) {
        s_hist[0] = m.prev0;
        s_hist[1] = m.prev1;
        int32_t anch = m.anchor;
        if (anch < 0) anch = 0;
        if (anch >= n_vocab) anch = n_vocab - 1;
        s_hist[2] = anch;
        for (int d = 0; d < n_drafts; ++d) {
            int32_t raw = 0;
            if (gpu_lane >= 0) {
                raw = df2_ids[gpu_lane * n_drafts + d];
            } else if (lkp_drafts != nullptr) {
                raw = lkp_drafts[bi * n_drafts + d];
            }
            if (raw < 0) raw = 0;
            if (raw >= n_vocab) raw = n_vocab - 1;
            s_hist[3 + d] = raw;
        }
        int last_eos = -1;
        for (int i = 0; i < total_hist; ++i) {
            s_seg[i] = last_eos + 1;
            if (s_hist[i] == m.eos_id) {
                last_eos = i;
            }
        }
    }
    __syncwarp();

    // 1. Write flat verify token IDs [batch, k_steps]
    if (tid < k_steps) {
        tok_ids_out[bi * k_steps + tid] = s_hist[2 + tid];
    }

    // 2. Compute exact 16-head PLE n-gram row IDs [batch, k_steps, 16]
    if (ple_row_ids_out != nullptr && tid < 16) {
        const uint64_t m0 = (uint64_t)ple_const.multipliers[0];
        const uint64_t m1 = (uint64_t)ple_const.multipliers[1];
        const uint64_t m2 = (uint64_t)ple_const.multipliers[2];
        const int64_t v_sz = ple_const.vocab_sizes[tid];
        const int64_t off = ple_const.offsets[tid];
        const uint32_t eos_u = (uint32_t)m.eos_id;

        for (int r = 0; r < k_steps; ++r) {
            const int i = 2 + r;
            const int pos_in_seg = (i > s_seg[i]) ? (i - s_seg[i]) : 0;
            const uint64_t s0 = (uint64_t)(uint32_t)s_hist[i];
            const uint64_t s1 = (uint64_t)((pos_in_seg >= 1) ? (uint32_t)s_hist[i - 1] : eos_u);
            const uint64_t s2 = (uint64_t)((pos_in_seg >= 2) ? (uint32_t)s_hist[i - 2] : eos_u);
            const uint64_t h2_u = (s0 * m0) ^ (s1 * m1);
            const uint64_t h3_u = h2_u ^ (s2 * m2);
            const int64_t h = (tid < 8) ? (int64_t)h2_u : (int64_t)h3_u;
            const int64_t row_id = ple_rem_euclid_i64(h, v_sz) + off;
            ple_row_ids_out[((size_t)(bi * k_steps + r)) * 16 + (size_t)tid] = (uint64_t)row_id;
        }
    }

    // 3. Forward draft IDs & top-16 draft distributions for exact rejection sampling (zero CPU bounce!)
    if (use_rejection != 0 && tid < 16) {
        for (int d = 0; d < n_drafts; ++d) {
            const int dst_idx = bi * n_drafts + d;
            const int32_t tok = s_hist[3 + d];
            if (tid == 0) {
                reject_draft_ids_out[dst_idx] = tok;
            }
            if (gpu_lane >= 0 && df2_q_ids != nullptr && df2_q_probs != nullptr) {
                const int src_idx = gpu_lane * n_drafts + d;
                reject_q_ids_out[dst_idx * 16 + tid] = df2_q_ids[src_idx * 16 + tid];
                reject_q_probs_out[dst_idx * 16 + tid] = df2_q_probs[src_idx * 16 + tid];
            } else {
                reject_q_ids_out[dst_idx * 16 + tid] = (tid == 0) ? tok : -1;
                reject_q_probs_out[dst_idx * 16 + tid] = (tid == 0) ? 1.0f : 0.0f;
            }
        }
    }
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_ple_gather_f32(
    const uint8_t* table,
    const uint64_t* row_ids,
    float* out,
    int32_t n_rows,
    uint64_t total_rows,
    int32_t is_q8,
    void* stream
) {
    if (n_rows < 0 || is_q8 < 0 || is_q8 > 3) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (n_rows == 0) return 0;
    if (table == nullptr || row_ids == nullptr || out == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (is_q8 == 3) {
        return (int32_t)barbatos_launch_pdl(qwen4_ple_gather_nvfp4_kernel, dim3((unsigned)n_rows), dim3(128), 0, stream,
            table, row_ids, out, n_rows, total_rows);
    }
    if (is_q8 == 2) {
        return (int32_t)barbatos_launch_pdl(qwen4_ple_gather_bf16_kernel, dim3((unsigned)n_rows), dim3(128), 0, stream,
            table, row_ids, out, n_rows, total_rows);
    }
    if (is_q8 == 1) {
        return (int32_t)barbatos_launch_pdl(qwen4_ple_gather_q8_0_kernel, dim3((unsigned)n_rows), dim3(128), 0, stream,
            table, row_ids, out, n_rows, total_rows);
    }
    return (int32_t)barbatos_launch_pdl(qwen4_ple_gather_q4_0_kernel, dim3((unsigned)n_rows), dim3(128), 0, stream,
        table, row_ids, out, n_rows, total_rows);
}

int32_t barbatos_qwen4_ple_gather_q8_0_f32(
    const uint8_t* table,
    const uint64_t* row_ids,
    float* out,
    int32_t n_rows,
    uint64_t total_rows,
    void* stream
) {
    if (n_rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (n_rows == 0) return 0;
    if (table == nullptr || row_ids == nullptr || out == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(qwen4_ple_gather_q8_0_kernel, dim3((unsigned)n_rows), dim3(128), 0, stream,
        table, row_ids, out, n_rows, total_rows);
}

int32_t barbatos_qwen4_ple_gather_nvfp4_f32(
    const uint8_t* table,
    const uint64_t* row_ids,
    float* out,
    int32_t n_rows,
    uint64_t total_rows,
    void* stream
) {
    if (n_rows < 0) return (int32_t)cudaErrorInvalidValue;
    if (n_rows == 0) return 0;
    if (table == nullptr || row_ids == nullptr || out == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(qwen4_ple_gather_nvfp4_kernel, dim3((unsigned)n_rows), dim3(128), 0, stream,
        table, row_ids, out, n_rows, total_rows);
}

int32_t barbatos_qwen4_ple_gate_f32(
    const float* key_normed,
    const float* query_normed,
    const float* value,
    float* gated_out,
    int32_t rows,
    int32_t h_dim,
    int32_t hc_count,
    void* stream
) {
    if (rows <= 0 || h_dim <= 0 || hc_count <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(qwen4_ple_gate_kernel, dim3((unsigned)((int64_t)rows * hc_count)), dim3(256), 0, stream,
        key_normed, query_normed, value, gated_out, h_dim, hc_count);
}

int32_t barbatos_qwen4_ple_dilated_conv_add_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    float* hist,
    int32_t rows,
    int32_t C,
    void* stream
) {
    if (rows <= 0 || C <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(qwen4_ple_dilated_conv_add_kernel, dim3((unsigned)(((int64_t)C + 255) / 256)), dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, hist, (const uint64_t*)nullptr, rows, C);
}

int32_t barbatos_qwen4_ple_dilated_conv_add_indirect_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptr_dev,
    int32_t rows,
    int32_t C,
    void* stream
) {
    if (rows < 0 || C < 0) return (int32_t)cudaErrorInvalidValue;
    if (rows == 0 || C == 0) return 0;
    if (!h_inout || !gated_raw || !gated_normed || !conv_w_f16 || !hist_ptr_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    return (int32_t)barbatos_launch_pdl(qwen4_ple_dilated_conv_add_kernel, dim3((unsigned)(((int64_t)C + 255) / 256)), dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, (float*)nullptr, hist_ptr_dev, rows, C);
}

int32_t barbatos_qwen4_ple_dilated_conv_add_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    float* hist,
    float* hist_snaps,
    int32_t rows,
    int32_t C,
    void* stream
) {
    if (rows <= 0 || C <= 0) return 0;
    return (int32_t)barbatos_launch_pdl(qwen4_ple_dilated_conv_add_snap_kernel, dim3((unsigned)(((int64_t)C + 255) / 256)), dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, hist, hist_snaps, rows, C);
}

int32_t barbatos_qwen4_ple_dilated_conv_add_batch_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptrs,
    int32_t batch,
    int32_t C,
    void* stream
) {
    if (batch <= 0 || C <= 0) return 0;
    if (hist_ptrs == nullptr) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)(((int64_t)C + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(qwen4_ple_dilated_conv_add_batch_kernel, grid, dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, hist_ptrs, batch, C);
}

int32_t barbatos_qwen4_ple_dilated_conv_add_batch_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptrs,
    float* hist_snaps_all,
    int32_t batch,
    int32_t k_steps,
    int32_t max_snaps,
    int32_t C,
    void* stream
) {
    if (batch <= 0 || k_steps <= 0 || C <= 0) return 0;
    if (hist_ptrs == nullptr) return (int32_t)cudaErrorInvalidValue;
    dim3 grid((unsigned)(((int64_t)C + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(qwen4_ple_dilated_conv_add_batch_snap_kernel, grid, dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, hist_ptrs, hist_snaps_all, batch, k_steps, max_snaps, C);
}

int32_t barbatos_qwen4_bridge_draft_to_verify(
    const BarbatosQwen4DraftBridgeMeta* meta,
    const int32_t* df2_ids,
    const int32_t* lkp_drafts,
    const int32_t* df2_q_ids,
    const float* df2_q_probs,
    int32_t* tok_ids_out,
    uint64_t* ple_row_ids_out,
    int32_t* reject_draft_ids_out,
    int32_t* reject_q_ids_out,
    float* reject_q_probs_out,
    const BarbatosQwen4PleHashConst* ple_const,
    int32_t batch,
    int32_t n_drafts,
    int32_t n_vocab,
    int32_t use_rejection,
    void* stream
) {
    if (batch < 1 || batch > 24 || n_drafts < 1 || n_drafts > 7 || n_vocab <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (meta == nullptr || tok_ids_out == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (ple_row_ids_out != nullptr && ple_const == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (use_rejection != 0 &&
        (reject_draft_ids_out == nullptr || reject_q_ids_out == nullptr || reject_q_probs_out == nullptr)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    BarbatosQwen4PleHashConst pc{};
    if (ple_const != nullptr) {
        pc = *ple_const;
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_bridge_draft_to_verify_kernel,
        dim3((unsigned)batch),
        dim3(32),
        0,
        stream,
        meta,
        df2_ids,
        lkp_drafts,
        df2_q_ids,
        df2_q_probs,
        tok_ids_out,
        ple_row_ids_out,
        reject_draft_ids_out,
        reject_q_ids_out,
        reject_q_probs_out,
        pc,
        batch,
        n_drafts,
        n_vocab,
        use_rejection
    );
}

}  // extern "C"

#if defined(__linux__)
namespace {

__global__ void __launch_bounds__(256) qwen4_ple_dilated_conv_add_packed_snap_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ gated_raw,
    const float* __restrict__ gated_normed,
    const uint16_t* __restrict__ conv_w_f16,
    const uint64_t* __restrict__ hist_ptrs,
    float* __restrict__ hist_snaps_all,
    const BarbatosPackedLaneDesc* __restrict__ lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t max_snaps,
    int32_t C
) {
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    const int bi = blockIdx.y;
    if (c >= C || bi >= batch) return;
    barbatos_pdl_wait();

    const BarbatosPackedLaneDesc d = lane_descs[bi];
    if (d.row_start < 0 || d.row_len < 1 || d.row_len > 4 ||
        (int64_t)d.row_start + (int64_t)d.row_len > (int64_t)total_rows) {
        barbatos_pdl_launch_dependents();
        return;
    }

    const __half* hw = reinterpret_cast<const __half*>(conv_w_f16 + (size_t)c * 4);
    const float w0 = __half2float(hw[0]);
    const float w1 = __half2float(hw[1]);
    const float w2 = __half2float(hw[2]);
    const float w3 = __half2float(hw[3]);

    float* hist = reinterpret_cast<float*>(hist_ptrs[bi]);
    float* st = hist + (size_t)c * 9;
    float hbuf[9];
#pragma unroll
    for (int i = 0; i < 9; ++i) hbuf[i] = st[i];

    const size_t row_base = (size_t)d.row_start;
    const int row_len = d.row_len;
    float* lane_snaps = (hist_snaps_all != nullptr)
        ? hist_snaps_all + (size_t)bi * (size_t)max_snaps * (size_t)C * 9
        : nullptr;
    for (int r = 0; r < row_len; ++r) {
        const size_t idx = (row_base + (size_t)r) * (size_t)C + (size_t)c;
        const float xn = gated_normed[idx];
        const float conv_v = hbuf[0] * w0 + hbuf[3] * w1 + hbuf[6] * w2 + xn * w3;
        const float conv_silu = conv_v / (1.0f + __expf(-conv_v));
        h_inout[idx] += gated_raw[idx] + conv_silu;
#pragma unroll
        for (int i = 0; i < 8; ++i) hbuf[i] = hbuf[i + 1];
        hbuf[8] = xn;
        if (lane_snaps != nullptr && r + 1 < row_len && r < max_snaps) {
            float* sn = lane_snaps + ((size_t)r * (size_t)C + (size_t)c) * 9;
#pragma unroll
            for (int i = 0; i < 9; ++i) sn[i] = hbuf[i];
        }
    }
#pragma unroll
    for (int i = 0; i < 9; ++i) st[i] = hbuf[i];
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_ple_dilated_conv_add_packed_snap_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const uint64_t* hist_ptrs,
    float* hist_snaps_all,
    const BarbatosPackedLaneDesc* lane_descs,
    int32_t batch,
    int32_t total_rows,
    int32_t max_snaps,
    int32_t C,
    void* stream
) {
    if (batch < 1 || batch > 16 || total_rows < batch || total_rows > 24) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (max_snaps < 1 || max_snaps > 3 || C <= 0) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (h_inout == nullptr || gated_raw == nullptr || gated_normed == nullptr ||
        conv_w_f16 == nullptr || hist_ptrs == nullptr || lane_descs == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    if (total_rows > batch && hist_snaps_all == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(((int64_t)C + 255) / 256), (unsigned)batch);
    return (int32_t)barbatos_launch_pdl(
        qwen4_ple_dilated_conv_add_packed_snap_kernel, grid, dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, hist_ptrs, hist_snaps_all,
        lane_descs, batch, total_rows, max_snaps, C);
}

}  // extern "C"
#endif

// ---- DDTree + Twig Hybrid Tree PLE Kernels (B=1, T <= 24) ----
namespace {

__global__ void __launch_bounds__(32) qwen4_ple_tree_row_ids_kernel(
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    const int32_t* __restrict__ prev_ctx_dev,
    int32_t prev0_host,
    int32_t prev1_host,
    int32_t eos_id,
    BarbatosQwen4PleHashConst ple_const,
    int32_t tree_nodes,
    int32_t n_vocab,
    int32_t* __restrict__ tok_ids_out,
    uint64_t* __restrict__ ple_row_ids_out
) {
    const int u = (int)blockIdx.x;
    const int tid = (int)threadIdx.x;
    if (u >= tree_nodes) return;
    barbatos_pdl_wait();

    auto clamp_tok = [n_vocab](int32_t t) -> int32_t {
        if (t < 0) return 0;
        if (t >= n_vocab) return n_vocab - 1;
        return t;
    };

    const int32_t prev0 = (prev_ctx_dev != nullptr) ? prev_ctx_dev[0] : prev0_host;
    const int32_t prev1 = (prev_ctx_dev != nullptr) ? prev_ctx_dev[1] : prev1_host;
    const int32_t tok_cur = clamp_tok(tree_meta->tok_ids[u]);

    if (tok_ids_out != nullptr && tid == 0) {
        tok_ids_out[u] = tok_cur;
    }

    if (ple_row_ids_out != nullptr && tid < 16) {
        const int p1 = (int)tree_meta->parent[u];
        const int32_t tok_m1 = (p1 >= 0 && p1 < tree_nodes)
            ? clamp_tok(tree_meta->tok_ids[p1])
            : prev1;
        const int p2 = (p1 >= 0 && p1 < tree_nodes) ? (int)tree_meta->parent[p1] : -2;
        const int32_t tok_m2 = (p2 >= 0 && p2 < tree_nodes)
            ? clamp_tok(tree_meta->tok_ids[p2])
            : ((p1 >= 0 && p1 < tree_nodes) ? prev1 : prev0);

        const uint64_t s0 = (uint64_t)(uint32_t)tok_cur;
        const uint64_t s1 = (uint64_t)(uint32_t)tok_m1;
        const uint64_t s2 = (uint64_t)((tok_m1 == eos_id || tok_m2 == eos_id)
            ? (uint32_t)eos_id
            : (uint32_t)tok_m2);

        const uint64_t m0 = (uint64_t)ple_const.multipliers[0];
        const uint64_t m1 = (uint64_t)ple_const.multipliers[1];
        const uint64_t m2 = (uint64_t)ple_const.multipliers[2];
        const uint64_t h2_u = (s0 * m0) ^ (s1 * m1);
        const uint64_t h3_u = h2_u ^ (s2 * m2);
        const int64_t h = (tid < 8) ? (int64_t)h2_u : (int64_t)h3_u;
        const int64_t row_id = ple_rem_euclid_i64(h, ple_const.vocab_sizes[tid]) + ple_const.offsets[tid];
        ple_row_ids_out[(size_t)u * 16 + (size_t)tid] = (uint64_t)row_id;
    }
    barbatos_pdl_launch_dependents();
}

// Tree dilated causal conv1d (k=4, d=3, history=9) + residual add using `tree_meta->anc9[u][0..8]`.
// Keeps `hist` READ-ONLY and writes ALL post-node snapshots `hist_snaps[0..tree_nodes-1]`.
// Grid: dim3((C + 255) / 256, tree_nodes), Block: 256.
__global__ void __launch_bounds__(256) qwen4_ple_dilated_conv_add_tree_kernel(
    float* __restrict__ h_inout,
    const float* __restrict__ gated_raw,
    const float* __restrict__ gated_normed,
    const uint16_t* __restrict__ conv_w_f16,
    const float* __restrict__ hist,
    float* __restrict__ hist_snaps,
    const BarbatosQwen4TreeMeta* __restrict__ tree_meta,
    int32_t tree_nodes,
    int32_t C
) {
    const int c = blockIdx.x * 256 + threadIdx.x;
    const int u = (int)blockIdx.y;
    if (c >= C || u >= tree_nodes) return;
    barbatos_pdl_wait();

    const __half* hw = reinterpret_cast<const __half*>(conv_w_f16 + (size_t)c * 4);
    const float w0 = __half2float(hw[0]);
    const float w1 = __half2float(hw[1]);
    const float w2 = __half2float(hw[2]);
    const float w3 = __half2float(hw[3]);
    const float* st = hist + (size_t)c * 9;

    auto fetch_tap = [&](int8_t idx) -> float {
        return (idx < 0) ? st[9 + (int)idx] : gated_normed[(size_t)idx * (size_t)C + (size_t)c];
    };

    const size_t cur_idx = (size_t)u * (size_t)C + (size_t)c;
    const float xn = gated_normed[cur_idx];
    const float t9 = fetch_tap(tree_meta->anc9[u][0]);
    const float t6 = fetch_tap(tree_meta->anc9[u][3]);
    const float t3 = fetch_tap(tree_meta->anc9[u][6]);
    const float conv_v = t9 * w0 + t6 * w1 + t3 * w2 + xn * w3;
    const float conv_silu = conv_v / (1.0f + __expf(-conv_v));
    h_inout[cur_idx] += gated_raw[cur_idx] + conv_silu;

    if (hist_snaps != nullptr) {
        float* sn = hist_snaps + ((size_t)u * (size_t)C + (size_t)c) * 9;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            sn[k] = fetch_tap(tree_meta->anc9[u][k + 1]);
        }
        sn[8] = xn;
    }
    barbatos_pdl_launch_dependents();
}

// Single-launch post-accept PLE dilated conv history commit: copies `hist_snaps[accepted_nodes[keep_len-1]] -> hist`.
__global__ void __launch_bounds__(256) qwen4_ple_conv_commit_tree_kernel(
    float* __restrict__ hist,
    const float* __restrict__ hist_snaps,
    const int32_t* __restrict__ accepted_nodes_dev,
    const int32_t* __restrict__ keep_len_dev,
    int32_t keep_len_host,
    int32_t max_nodes,
    int32_t total_elems
) {
    const int idx = blockIdx.x * 256 + threadIdx.x;
    if (idx >= total_elems) return;
    barbatos_pdl_wait();
    const int eff_keep_len = (keep_len_dev != nullptr) ? keep_len_dev[0] : keep_len_host;
    if (eff_keep_len <= 0 || eff_keep_len > BARBATOS_QWEN4_TREE_MAX_DEPTH) {
        barbatos_pdl_launch_dependents();
        return;
    }
    const int win_node = accepted_nodes_dev[eff_keep_len - 1];
    if (win_node < 0 || win_node >= max_nodes) {
        barbatos_pdl_launch_dependents();
        return;
    }
    hist[idx] = hist_snaps[(size_t)win_node * (size_t)total_elems + (size_t)idx];
    barbatos_pdl_launch_dependents();
}

}  // namespace

extern "C" {

int32_t barbatos_qwen4_ple_tree_row_ids_u64(
    const BarbatosQwen4TreeMeta* tree_meta,
    const int32_t* prev_ctx_dev,
    int32_t prev0_host,
    int32_t prev1_host,
    int32_t eos_id,
    const BarbatosQwen4PleHashConst* ple_const,
    int32_t tree_nodes,
    int32_t n_vocab,
    int32_t* tok_ids_out,
    uint64_t* ple_row_ids_out,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES || n_vocab <= 0
        || !tree_meta || (!tok_ids_out && !ple_row_ids_out)
        || (ple_row_ids_out != nullptr && ple_const == nullptr)) {
        return (int32_t)cudaErrorInvalidValue;
    }
    BarbatosQwen4PleHashConst pc{};
    if (ple_const != nullptr) {
        pc = *ple_const;
    }
    return (int32_t)barbatos_launch_pdl(
        qwen4_ple_tree_row_ids_kernel, dim3((unsigned)tree_nodes), dim3(32), 0, stream,
        tree_meta, prev_ctx_dev, prev0_host, prev1_host, eos_id, pc,
        tree_nodes, n_vocab, tok_ids_out, ple_row_ids_out);
}

int32_t barbatos_qwen4_ple_dilated_conv_add_tree_f32(
    float* h_inout,
    const float* gated_raw,
    const float* gated_normed,
    const uint16_t* conv_w_f16,
    const float* hist,
    float* hist_snaps,
    const BarbatosQwen4TreeMeta* tree_meta,
    int32_t tree_nodes,
    int32_t C,
    void* stream
) {
    if (tree_nodes <= 0 || tree_nodes > BARBATOS_QWEN4_TREE_MAX_NODES || C <= 0
        || !h_inout || !gated_raw || !gated_normed || !conv_w_f16 || !hist || !tree_meta) {
        return (int32_t)cudaErrorInvalidValue;
    }
    dim3 grid((unsigned)(((int64_t)C + 255) / 256), (unsigned)tree_nodes);
    return (int32_t)barbatos_launch_pdl(
        qwen4_ple_dilated_conv_add_tree_kernel, grid, dim3(256), 0, stream,
        h_inout, gated_raw, gated_normed, conv_w_f16, hist, hist_snaps,
        tree_meta, tree_nodes, C);
}

int32_t barbatos_qwen4_ple_conv_commit_tree_f32(
    float* hist,
    const float* hist_snaps,
    const int32_t* accepted_nodes_dev,
    const int32_t* keep_len_dev,
    int32_t keep_len_host,
    int32_t max_nodes,
    int32_t C,
    void* stream
) {
    if (max_nodes <= 0 || max_nodes > BARBATOS_QWEN4_TREE_MAX_NODES || C <= 0
        || (keep_len_dev == nullptr && (keep_len_host <= 0 || keep_len_host > BARBATOS_QWEN4_TREE_MAX_DEPTH))
        || !hist || !hist_snaps || !accepted_nodes_dev) {
        return (int32_t)cudaErrorInvalidValue;
    }
    const int32_t total_elems = C * 9;
    return (int32_t)barbatos_launch_pdl(
        qwen4_ple_conv_commit_tree_kernel, dim3((unsigned)((total_elems + 255) / 256)), dim3(256), 0, stream,
        hist, hist_snaps, accepted_nodes_dev, keep_len_dev, keep_len_host, max_nodes, total_elems);
}

}  // extern "C"
