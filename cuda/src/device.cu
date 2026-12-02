#include "kiln_cuda.h"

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

} // namespace

extern "C" {

int32_t kiln_cuda_device_count(void) {
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    if (err != cudaSuccess) {
        set_err(err, "cudaGetDeviceCount");
        return -1;
    }
    return count;
}

int32_t kiln_cuda_init(int32_t device_id, KilnGpuInfo* out_info) {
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

int32_t kiln_cuda_mem_info(int32_t device_id, uint64_t* out_free, uint64_t* out_total) {
    cudaError_t err = cudaSetDevice(device_id);
    if (err != cudaSuccess) return set_err(err, "cudaSetDevice");
    size_t free_b = 0, total_b = 0;
    err = cudaMemGetInfo(&free_b, &total_b);
    if (err != cudaSuccess) return set_err(err, "cudaMemGetInfo");
    if (out_free) *out_free = (uint64_t)free_b;
    if (out_total) *out_total = (uint64_t)total_b;
    return 0;
}

int32_t kiln_cuda_stream_create(void** out_stream) {
    cudaStream_t s = nullptr;
    cudaError_t err = cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking);
    if (err != cudaSuccess) return set_err(err, "cudaStreamCreateWithFlags");
    *out_stream = (void*)s;
    return 0;
}

int32_t kiln_cuda_stream_destroy(void* stream) {
    if (!stream) return 0;
    return set_err(cudaStreamDestroy((cudaStream_t)stream), "cudaStreamDestroy");
}

int32_t kiln_cuda_stream_sync(void* stream) {
    return set_err(cudaStreamSynchronize((cudaStream_t)stream), "cudaStreamSynchronize");
}

int32_t kiln_cuda_malloc(void** out_ptr, size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMalloc(&p, bytes == 0 ? 16 : bytes);
    if (err != cudaSuccess) return set_err(err, "cudaMalloc");
    *out_ptr = p;
    return 0;
}

int32_t kiln_cuda_free(void* ptr) {
    if (!ptr) return 0;
    return set_err(cudaFree(ptr), "cudaFree");
}

int32_t kiln_cuda_malloc_pinned(void** out_ptr, size_t bytes) {
    void* p = nullptr;
    cudaError_t err = cudaMallocHost(&p, bytes == 0 ? 16 : bytes);
    if (err != cudaSuccess) return set_err(err, "cudaMallocHost");
    *out_ptr = p;
    return 0;
}

int32_t kiln_cuda_free_pinned(void* ptr) {
    if (!ptr) return 0;
    return set_err(cudaFreeHost(ptr), "cudaFreeHost");
}

int32_t kiln_cuda_memset_async(void* ptr, int32_t value, size_t bytes, void* stream) {
    return set_err(cudaMemsetAsync(ptr, value, bytes, (cudaStream_t)stream), "cudaMemsetAsync");
}

int32_t kiln_cuda_memcpy_h2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, (cudaStream_t)stream), "cudaMemcpyH2D");
}

int32_t kiln_cuda_memcpy_d2h_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToHost, (cudaStream_t)stream), "cudaMemcpyD2H");
}

int32_t kiln_cuda_memcpy_d2d_async(void* dst, const void* src, size_t bytes, void* stream) {
    return set_err(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyDeviceToDevice, (cudaStream_t)stream), "cudaMemcpyD2D");
}

const char* kiln_cuda_last_error(void) {
    return g_last_err;
}

int32_t kiln_cuda_vec_add_f32(const float* a, const float* b, float* out, int32_t n, void* stream) {
    if (n <= 0) return 0;
    int32_t threads = 256;
    int32_t blocks = (n + threads - 1) / threads;
    vec_add_f32_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(a, b, out, n);
    return set_err(cudaGetLastError(), "vec_add_f32_kernel");
}

} // extern "C"
