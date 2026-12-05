// barbatos/tools/qwen4_quant_cuda.cu
// Blackwell SM 12.0 GPU quantizer for Qwen4-35B-A3B -> BASALTMF v2 (.basalt):
//   - fp4q_rows_packed: MSE-optimal NVFP4 (type 40, 36-byte 64-elem Basalt/Barbatos blocks)
//   - q8_0_rows:        GGML Q8_0 (type 8, 34-byte 32-elem blocks)
//   - q4_0_rows:        GGML Q4_0 (type 2, 18-byte 32-elem blocks, for offloaded PLE n-gram table)
//
// Build:
//   nvcc -O3 -fmad=false -arch=sm_120 --shared -Xcompiler -fPIC -o libqwen4_quant.so qwen4_quant_cuda.cu

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

namespace {

__constant__ float kUe[127];
__constant__ float kE2[16] = {
    0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f,
    -0.f, -.5f, -1.f, -1.5f, -2.f, -3.f, -4.f, -6.f
};
constexpr int kSteps = 25;

__host__ __device__ inline int step_off(int k) {
    if (k < 17) return (k & 1) ? -((k + 1) / 2) : k / 2;
    return k - 8;
}

__device__ inline int ue4m3_round(float x) {
    x = fminf(x, 448.0f);
    int lo = 0, hi = 127;
    while (lo < hi) {
        const int m = (lo + hi) >> 1;
        if (kUe[m] < x) lo = m + 1; else hi = m;
    }
    const int i = min(max(lo, 1), 126);
    const float l = kUe[i - 1], h = kUe[i];
    const bool up = (x - l > h - x) || ((x - l == h - x) && (i % 2 == 0));
    return up ? i : i - 1;
}

__device__ inline int e2m1_round(float x) {
    const float a = fabsf(x);
    const int c = (a > 0.25f) + (a >= 0.75f) + (a > 1.25f) + (a >= 1.75f)
                + (a > 2.5f)  + (a >= 3.5f)  + (a > 5.0f);
    return c | ((x < 0.0f && c > 0) ? 8 : 0);
}

// 1 thread per 64-element Basalt/Barbatos NVFP4 block (4 sub-blocks of 16 values -> 36 bytes):
//   out[0..3]:       4 UE4M3 sub-block scales
//   out[4 + s*8 + j]: low nibble = value (s*16 + j), high nibble = value (s*16 + j + 8), j in 0..7
__global__ void fp4q_packed_kernel(
    const uint16_t* __restrict__ w,
    int64_t n_blocks64,
    float gs,
    uint8_t* __restrict__ out
) {
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_blocks64) return;
    uint8_t* blk = out + bi * 36;
    const uint16_t* row = w + bi * 64;

    for (int s = 0; s < 4; ++s) {
        float g[16];
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            g[j] = __uint_as_float((uint32_t)row[s * 16 + j] << 16);
            amax = fmaxf(amax, fabsf(g[j]));
        }
        const int c0 = (gs > 0.0f) ? ue4m3_round(amax / (6.0f * gs)) : 0;
        float best_err = 0.0f;
        int best = 0;
        for (int k = 0; k < kSteps; ++k) {
            const int c = min(max(c0 + step_off(k), 0), 126);
            const float sd = kUe[c] * gs;
            const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
            float e[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const float d = kE2[e2m1_round(g[j] * inv)] * sd - g[j];
                e[j] = d * d;
            }
            float r[8];
#pragma unroll
            for (int j = 0; j < 8; ++j) r[j] = e[j] + e[j + 8];
            const float err = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
            if (k == 0 || err < best_err) { best_err = err; best = c; }
        }
        const float sd = kUe[best] * gs;
        const float inv = sd > 0.0f ? 1.0f / sd : 0.0f;
        blk[s] = (uint8_t)best;
        uint8_t* o = blk + 4 + s * 8;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int lo = e2m1_round(g[j] * inv);
            const int hi = e2m1_round(g[j + 8] * inv);
            o[j] = (uint8_t)(lo | (hi << 4));
        }
    }
}

// 1 thread per 32-element GGML Q8_0 block (34 bytes: f16 d + 32 int8 qs)
__global__ void q8_0_kernel(
    const uint16_t* __restrict__ w,
    int64_t n_blocks32,
    uint8_t* __restrict__ out
) {
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_blocks32) return;
    const uint16_t* src = w + bi * 32;
    float v[32];
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = __uint_as_float((uint32_t)src[j] << 16);
        amax = fmaxf(amax, fabsf(v[j]));
    }
    const float d = amax / 127.0f;
    const float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
    uint8_t* blk = out + bi * 34;
    const __half dh = __float2half_rn(d);
    const uint16_t dbits = __half_as_ushort(dh);
    *reinterpret_cast<uint16_t*>(blk) = dbits;
    int8_t* qs = reinterpret_cast<int8_t*>(blk + 2);
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        int q = __float2int_rn(v[j] * id);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        qs[j] = (int8_t)q;
    }
}

// 1 thread per 32-element GGML Q4_0 block (18 bytes: f16 d + 16 packed bytes, low=0..15, high=16..31)
__global__ void q4_0_kernel(
    const uint16_t* __restrict__ w,
    int64_t n_blocks32,
    uint8_t* __restrict__ out
) {
    const int64_t bi = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (bi >= n_blocks32) return;
    const uint16_t* src = w + bi * 32;
    float v[32];
    float amax = 0.0f;
    float max_signed = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        v[j] = __uint_as_float((uint32_t)src[j] << 16);
        const float av = fabsf(v[j]);
        if (av > amax) {
            amax = av;
            max_signed = v[j];
        }
    }
    const float d = max_signed / -8.0f;
    const float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
    uint8_t* blk = out + bi * 18;
    const __half dh = __float2half_rn(d);
    const uint16_t dbits = __half_as_ushort(dh);
    *reinterpret_cast<uint16_t*>(blk) = dbits;
    uint8_t* qs = blk + 2;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const float x0 = v[j] * id;
        const float x1 = v[j + 16] * id;
        int xi0 = (int)(x0 + 8.5f);
        int xi1 = (int)(x1 + 8.5f);
        xi0 = min(max(xi0, 0), 15);
        xi1 = min(max(xi1, 0), 15);
        qs[j] = (uint8_t)(xi0 | (xi1 << 4));
    }
}

uint16_t* d_in = nullptr;
uint8_t* d_out = nullptr;
size_t cap_in_bytes = 0;
size_t cap_out_bytes = 0;

int ensure_bufs(size_t in_bytes, size_t out_bytes) {
    if (in_bytes > cap_in_bytes) {
        cudaFree(d_in);
        d_in = nullptr;
        cap_in_bytes = 0;
        if (cudaMalloc(&d_in, in_bytes) != cudaSuccess) return 10;
        cap_in_bytes = in_bytes;
    }
    if (out_bytes > cap_out_bytes) {
        cudaFree(d_out);
        d_out = nullptr;
        cap_out_bytes = 0;
        if (cudaMalloc(&d_out, out_bytes) != cudaSuccess) return 11;
        cap_out_bytes = out_bytes;
    }
    return 0;
}

}  // namespace

extern "C" {

int qwen4_quant_init(const float* ue) {
    return cudaMemcpyToSymbol(kUe, ue, sizeof(float) * 127) == cudaSuccess ? 0 : 1;
}

void qwen4_quant_free() {
    cudaFree(d_in);
    cudaFree(d_out);
    d_in = nullptr;
    d_out = nullptr;
    cap_in_bytes = 0;
    cap_out_bytes = 0;
}

int fp4q_rows_packed(const uint16_t* w, int64_t rows, int64_t cols, float gs, uint8_t* out) {
    if (rows <= 0 || cols <= 0 || (cols % 64) != 0) return 2;
    const int64_t n = rows * cols;
    const int64_t nb = n / 64;
    const size_t in_b = (size_t)n * 2;
    const size_t out_b = (size_t)nb * 36;
    if (int rc = ensure_bufs(in_b, out_b)) return rc;
    if (cudaMemcpy(d_in, w, in_b, cudaMemcpyHostToDevice) != cudaSuccess) return 4;
    fp4q_packed_kernel<<<(unsigned)((nb + 255) / 256), 256>>>(d_in, nb, gs, d_out);
    if (cudaGetLastError() != cudaSuccess) return 5;
    if (cudaMemcpy(out, d_out, out_b, cudaMemcpyDeviceToHost) != cudaSuccess) return 6;
    return 0;
}

int q8_0_rows(const uint16_t* w, int64_t rows, int64_t cols, uint8_t* out) {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 2;
    const int64_t n = rows * cols;
    const int64_t nb = n / 32;
    const size_t in_b = (size_t)n * 2;
    const size_t out_b = (size_t)nb * 34;
    if (int rc = ensure_bufs(in_b, out_b)) return rc;
    if (cudaMemcpy(d_in, w, in_b, cudaMemcpyHostToDevice) != cudaSuccess) return 4;
    q8_0_kernel<<<(unsigned)((nb + 255) / 256), 256>>>(d_in, nb, d_out);
    if (cudaGetLastError() != cudaSuccess) return 5;
    if (cudaMemcpy(out, d_out, out_b, cudaMemcpyDeviceToHost) != cudaSuccess) return 6;
    return 0;
}

int q4_0_rows(const uint16_t* w, int64_t rows, int64_t cols, uint8_t* out) {
    if (rows <= 0 || cols <= 0 || (cols % 32) != 0) return 2;
    const int64_t n = rows * cols;
    const int64_t nb = n / 32;
    const size_t in_b = (size_t)n * 2;
    const size_t out_b = (size_t)nb * 18;
    if (int rc = ensure_bufs(in_b, out_b)) return rc;
    if (cudaMemcpy(d_in, w, in_b, cudaMemcpyHostToDevice) != cudaSuccess) return 4;
    q4_0_kernel<<<(unsigned)((nb + 255) / 256), 256>>>(d_in, nb, d_out);
    if (cudaGetLastError() != cudaSuccess) return 5;
    if (cudaMemcpy(out, d_out, out_b, cudaMemcpyDeviceToHost) != cudaSuccess) return 6;
    return 0;
}

}  // extern "C"
