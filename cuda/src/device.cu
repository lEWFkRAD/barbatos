#include "barbatos_cuda.h"

#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>

namespace {

thread_local char g_last_err[512] = {0};

int32_t set_err(cudaError_t err, const char* ctx) {
    if (err == cudaSuccess) {
        return 0;
    }
    std::snprintf(g_last_err, sizeof(g_last_err), "%s: %s (%d)", ctx, cudaGetErrorString(err), (int)err);
    return (int32_t)err;
}

__global__ void vec_add_f32_kernel(const float* __restrict__ a,
                                   const float* __restrict__ b,
                                   float* __restrict__ out,
                                   int32_t n) {
    int32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = a[idx] + b[idx];
    }
}

__global__ void argmax_f32_kernel(const float* __restrict__ logits,
                                  int32_t* __restrict__ out_ids,
                                  int32_t vocab) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }

    // Warp reduce
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = fi;
    }
}

struct __align__(16) GumbelSampleParams {
    float inv_temp;
    uint32_t _pad;
    uint64_t seed;
};

__global__ void sample_gumbel_f32_kernel(
    const float* __restrict__ logits,
    int32_t* __restrict__ out_ids,
    int32_t vocab,
    const GumbelSampleParams* __restrict__ params
) {
    const int r = blockIdx.x;
    const int tid = threadIdx.x;
    const float* row = logits + (size_t)r * vocab;

    const float inv_temp = params ? params->inv_temp : 0.0f;

    // Pass 1: find exact row max & greedy argmax
    float best_v = -INFINITY;
    int32_t best_i = 0;
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float v = row[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, m);
        if (ov > best_v || (ov == best_v && oi < best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    __shared__ float sm_v[8];
    __shared__ int32_t sm_i[8];
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = best_v;
        sm_i[tid >> 5] = best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        sm_v[0] = fv;
        sm_i[0] = fi;
        if (inv_temp <= 0.0f) {
            out_ids[r] = fi;
        }
    }
    __syncthreads();
    if (inv_temp <= 0.0f) return;

    // Pass 2: exact Gumbel-Max restricted to min_p = 0.05 plausible head (prob >= e^-3 * p_max)
    // Eliminates 200K-vocab tail garbage while staying 100% CUDA-Graph-capturable!
    const float row_max = sm_v[0];
    const float thresh = row_max - (3.0f / inv_temp);
    const uint64_t base_seed = params->seed ^ ((uint64_t)(r + 1) * 0x9e3779b97f4a7c15ULL);

    float s_best_v = -INFINITY;
    int32_t s_best_i = sm_i[0];
    for (int i = tid; i < vocab; i += blockDim.x) {
        const float lv = row[i];
        if (lv >= thresh) {
            uint64_t z = base_seed + (uint64_t)i * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
            z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
            z ^= (z >> 31);
            const float u = ((float)((uint32_t)(z >> 40)) + 0.5f) * (1.0f / 16777216.0f);
            const float g = -__logf(-__logf(u));
            const float v = fmaf(lv - row_max, inv_temp, g);
            if (v > s_best_v) {
                s_best_v = v;
                s_best_i = i;
            }
        }
    }

    for (int m = 16; m > 0; m >>= 1) {
        const float ov = __shfl_xor_sync(0xffffffffu, s_best_v, m);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, s_best_i, m);
        if (ov > s_best_v || (ov == s_best_v && oi < s_best_i)) {
            s_best_v = ov;
            s_best_i = oi;
        }
    }
    if ((tid & 31) == 0) {
        sm_v[tid >> 5] = s_best_v;
        sm_i[tid >> 5] = s_best_i;
    }
    __syncthreads();
    if (tid == 0) {
        float fv = sm_v[0];
        int32_t fi = sm_i[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) {
            if (sm_v[w] > fv || (sm_v[w] == fv && sm_i[w] < fi)) {
                fv = sm_v[w];
                fi = sm_i[w];
            }
        }
        out_ids[r] = fi;
    }
}

// Textbook Plausibility-Masked Contrastive Decoding (LoopCD):
// Restricts contrast strictly to V_head = { i : dst[i] >= max(dst) + log(0.1) }
// so implausible/EOS tokens can NEVER be boosted by subtracting negative early logits!
__global__ void contrastive_blend_f32_kernel(float* __restrict__ dst,
                                             const float* __restrict__ early,
                                             int32_t n,
                                             float alpha) {
    const int tid = threadIdx.x;
    float local_max = -INFINITY;
    for (int32_t i = tid; i < n; i += blockDim.x) {
        local_max = fmaxf(local_max, dst[i]);
    }
#pragma unroll
    for (int m = 16; m > 0; m >>= 1) {
        local_max = fmaxf(local_max, __shfl_xor_sync(0xffffffffu, local_max, m));
    }
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = local_max;
    __syncthreads();
    if (tid == 0) {
        float m = sm[0];
        for (int w = 1; w < (blockDim.x >> 5); ++w) m = fmaxf(m, sm[w]);
        sm[0] = m - 2.30258509f; // max_logit + ln(0.1)
    }
    __syncthreads();
    const float thresh = sm[0];
    for (int32_t i = tid; i < n; i += blockDim.x) {
        float v = dst[i];
        if (v >= thresh) {
            dst[i] = (1.0f + alpha) * v - alpha * early[i];
        } else {
            dst[i] = -1.0e9f;
        }
    }
}

} // namespace

extern "C" {

int32_t barbatos_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        set_err(err, "cudaGetDeviceCount");
        return -1;
    }
    return count;
}

int32_t barbatos_cuda_init(int32_t device_id, BarbatosGpuInfo* out_info) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return set_err(err, "cudaSetDevice");

    cudaDeviceProp prop{};
    err = cudaGetDeviceProperties(&prop, device_id);
    if (err != cudaSuccess) return set_err(err, "cudaGetDeviceProperties");

    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return set_err(err, "cudaMemGetInfo");

    if (out_info) {
        std::memset(out_info, 0, sizeof(*out_info));
        out_info->device_id = device_id;
        out_info->compute_major = prop.major;
        out_info->compute_minor = prop.minor;
        out_info->total_vram_bytes = (uint64_t)total_b;
        out_info->free_vram_bytes = (uint64_t)free_b;
        std::strncpy(out_info->name, prop.name, sizeof(out_info->name) - 1);
    }
    return 0;
}

int32_t barbatos_cuda_mem_info(int32_t device_id, uint64_t* out_free, uint64_t* out_total) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return set_err(err, "cudaSetDevice");
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return set_err(err, "cudaMemGetInfo");
    if (out_free) *out_free = (uint64_t)free_b;
    if (out_total) *out_total = (uint64_t)total_b;
    return 0;
}

int32_t barbatos_cuda_stream_create(void** out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return set_err(err, "cudaStreamCreateWithFlags");
    *out_stream = (void*)s;
    return 0;
}

int32_t barbatos_cuda_stream_destroy(void* stream) {
    if (!stream) return 0;
    return set_err(cudaStreamDestroy((cudaStream_t)stream), "cudaStreamDestroy");
}

int32_t barbatos_cuda_stream_sync(void* stream) {
    return set_err(cudaStreamSynchronize((cudaStream_t)stream), "cudaStreamSynchronize");
}

int32_t barbatos_cuda_malloc(void** out_ptr, size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes == 0 ? 16 : bytes);
    if (err != cudaSuccess) return set_err(err, "cudaMalloc");
    *out_ptr = p;
    return 0;
}

int32_t barbatos_cuda_free(void* ptr) {
    if (!ptr) return 0;
    return set_err(cudaFree(ptr), "cudaFree");
}

int32_t barbatos_cuda_malloc_pinned(void** out_ptr, size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMallocHost(&p, bytes == 0 ? 16 : bytes);
    if (err != cudaSuccess) return set_err(err, "cudaMallocHost");
    *out_ptr = p;
    return 0;
}

int32_t barbatos_cuda_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return set_err(cudaFreeHost(ptr), "cudaFreeHost");
}

int32_t barbatos_cuda_memset_async(void* ptr, int32_t value, size_t bytes, void* stream) {
    return set_err(cudaMemsetAsync(ptr, value, bytes, (cudaStream_t)stream), "cudaMemsetAsync");
}

int32_t barbatos_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream), "cudaMemcpyH2D");
}

int32_t barbatos_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream), "cudaMemcpyD2H");
}

int32_t barbatos_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream), "cudaMemcpyD2D");
}

const char* barbatos_cuda_last_error(void) {
    return g_last_err;
}

int32_t barbatos_cuda_vec_add_f32(const float* a, const float* b, float* out, int32_t n, void* stream) {
    if (n <= 0) return 0;
    int32_t threads = 256;
    int32_t blocks = (n + threads - 1) / threads;
    vec_add_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(a, b, out, n);
    return set_err(cudaGetLastError(), "vec_add_f32_kernel");
}

int32_t barbatos_argmax_f32(const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab, void* stream) {
    if (rows <= 0 || vocab <= 0) return 0;
    argmax_f32_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(logits, out_ids, vocab);
    return set_err(cudaGetLastError(), "argmax_f32_kernel");
}

int32_t barbatos_sample_gumbel_f32(
    const float* logits,
    int32_t* out_ids,
    int32_t rows,
    int32_t vocab,
    const void* sample_params_dev,
    void* stream
) {
    if (rows <= 0 || vocab <= 0) return 0;
    sample_gumbel_f32_kernel<<<rows, 256, 0, (cudaStream_t)stream>>>(
        logits, out_ids, vocab, (const GumbelSampleParams*)sample_params_dev);
    return set_err(cudaGetLastError(), "sample_gumbel_f32_kernel");
}

int32_t barbatos_graph_begin_capture(void* stream) {
    return set_err(cudaStreamBeginCapture((cudaStream_t)stream, cudaStreamCaptureModeThreadLocal), "cudaStreamBeginCapture");
}

int32_t barbatos_graph_end_capture(void* stream, void** out_exec) {
    cudaGraph_t graph = nullptr;
    cudaError_t err = cudaStreamEndCapture((cudaStream_t)stream, &graph);
    if (err != cudaSuccess) return set_err(err, "cudaStreamEndCapture");
    cudaGraphExec_t exec = nullptr;
    err = cudaGraphInstantiate(&exec, graph, 0);
    cudaGraphDestroy(graph);
    if (err != cudaSuccess) return set_err(err, "cudaGraphInstantiate");
    *out_exec = (void*)exec;
    return 0;
}

int32_t barbatos_graph_launch(void* exec, void* stream) {
    return set_err(cudaGraphLaunch((cudaGraphExec_t)exec, (cudaStream_t)stream), "cudaGraphLaunch");
}

int32_t barbatos_graph_destroy(void* exec) {
    if (!exec) return 0;
    return set_err(cudaGraphExecDestroy((cudaGraphExec_t)exec), "cudaGraphExecDestroy");
}

int32_t barbatos_cuda_event_create(void** out_event) {
    cudaEvent_t ev = nullptr;
    cudaError_t err = cudaEventCreate(&ev);
    if (err != cudaSuccess) return set_err(err, "cudaEventCreate");
    *out_event = (void*)ev;
    return 0;
}

int32_t barbatos_cuda_event_destroy(void* event) {
    if (!event) return 0;
    return set_err(cudaEventDestroy((cudaEvent_t)event), "cudaEventDestroy");
}

int32_t barbatos_cuda_event_record(void* event, void* stream) {
    return set_err(cudaEventRecord((cudaEvent_t)event, (cudaStream_t)stream), "cudaEventRecord");
}

int32_t barbatos_cuda_event_elapsed_ms(float* out_ms, void* start_event, void* end_event) {
    return set_err(cudaEventElapsedTime(out_ms, (cudaEvent_t)start_event, (cudaEvent_t)end_event), "cudaEventElapsedTime");
}

int32_t barbatos_contrastive_blend_f32(float* dst_logits, const float* early_logits, int32_t n, float alpha, void* stream) {
    if (n <= 0) return 0;
    contrastive_blend_f32_kernel<<<1, 256, 0, (cudaStream_t)stream>>>(dst_logits, early_logits, n, alpha);
    return set_err(cudaGetLastError(), "contrastive_blend_f32_kernel");
}

} // extern "C"
