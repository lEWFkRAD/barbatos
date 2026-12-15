// barbatos/cuda/src/qwen4_ple.cu
// Qwen4-35B-A3B Per-Layer N-Gram Embedding (PLE) postops + dilated causal conv1d (k=4, d=3, history=9).
// Pitfall #3 enforced: conv1d consumes `grouped_norm(gated, ple_norm_conv)`, NOT raw `gated`!

#include "barbatos_cuda.h"
#include "barbatos_pdl.cuh"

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
    if (n_rows <= 0) return 0;
    if (table == nullptr || row_ids == nullptr || out == nullptr) {
        return (int32_t)cudaErrorInvalidValue;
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
        h_inout, gated_raw, gated_normed, conv_w_f16, hist, rows, C);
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
