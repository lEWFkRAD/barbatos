#pragma once

#include <cuda_runtime.h>
#include <cstdint>
#include <cstdlib>

// Blackwell SM 12.0 (Hopper/Blackwell SM >= 90) Programmatic Dependent Launch (PDL) helpers.
// Allows dependent kernels inside CUDA Graphs to launch early on free SMs and overlap weight/pointer
// preamble with the producer kernel's epilogue drain, then synchronize strictly via `griddepcontrol.wait`
// before reading any producer-written activation or metadata buffer.
//
// Runtime kill-switch for A/B benchmarking: `BARBATOS_DISABLE_PDL=1`.

#ifdef __CUDACC__

__device__ __forceinline__ void barbatos_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.wait;\n" ::: "memory");
#endif
}

// Fenced PDL wait: opaque runtime-zero 1-trip loop stops ptxas from sinking preceding
// independent weight/state loads below `griddepcontrol.wait` (verified in SM120a SASS!).
__device__ __forceinline__ void barbatos_pdl_wait_fenced(uint32_t zero) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    const uint32_t count = (zero == 0xffffffffu) ? 1u : (zero + 1u);
#pragma unroll 1
    for (uint32_t i = 0; i < count; ++i) {
        asm volatile("griddepcontrol.wait;\n" ::: "memory");
    }
#else
    (void)zero;
#endif
}

// Strip __restrict__ / read-only provenance so ptxas emits coherent loads after pdl_wait.
template <class T>
__device__ __forceinline__ T* barbatos_pdl_coherent(T* ptr) {
    asm("" : "+l"(ptr));
    return ptr;
}

// GPU-scope load ahead of pdl_wait for values written by an already-completed earlier grid
// (bypasses stale L1 lines from a previous layer).
__device__ __forceinline__ int32_t barbatos_pdl_load_settled_i32(const int32_t* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    int32_t v;
    asm volatile("ld.relaxed.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *p;
#endif
}

__device__ __forceinline__ uint4 barbatos_ld_stream_u4(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint4*>(p);
#endif
}

__device__ __forceinline__ uint32_t barbatos_ld_stream_u32(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t v;
    asm volatile("ld.global.nc.L1::no_allocate.L2::256B.u32 %0, [%1];" : "=r"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint32_t*>(p);
#endif
}

__device__ __forceinline__ uint16_t barbatos_ld_stream_u16(const void* p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    uint16_t v;
    asm volatile("ld.global.nc.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
#else
    return *reinterpret_cast<const uint16_t*>(p);
#endif
}

__device__ __forceinline__ uint4 barbatos_ld_dep_u4(const void* p) {
    uint4 v;
    asm volatile("ld.global.v4.u32 {%0,%1,%2,%3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
    return v;
}

__device__ __forceinline__ int32_t barbatos_ld_dep_i32(const int32_t* p) {
    int32_t v;
    asm volatile("ld.global.s32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ float barbatos_ld_dep_f32(const float* p) {
    float v;
    asm volatile("ld.global.f32 %0, [%1];" : "=f"(v) : "l"(p) : "memory");
    return v;
}

__device__ __forceinline__ void barbatos_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

static inline bool barbatos_pdl_enabled() {
    static const bool enabled = []() {
        const char* v = std::getenv("BARBATOS_DISABLE_PDL");
        const bool env_disabled = (v && v[0] != '\0' && v[0] != '0');
        if (env_disabled) return false;
        int dev = 0;
        if (cudaGetDevice(&dev) != cudaSuccess) return false;
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        return major >= 9;
    }();
    return enabled;
}

template <typename KernelFn, typename... Args>
static inline cudaError_t barbatos_launch_pdl(
    KernelFn kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    void* stream,
    Args... args
) {
    if (!barbatos_pdl_enabled()) {
        kernel<<<grid, block, smem_bytes, (cudaStream_t)stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;

    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = (cudaStream_t)stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;

    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

#endif
