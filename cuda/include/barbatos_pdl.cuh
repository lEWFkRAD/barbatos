#pragma once

#include <cuda_runtime.h>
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

__device__ __forceinline__ void barbatos_pdl_launch_dependents() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("griddepcontrol.launch_dependents;\n" ::: "memory");
#endif
}

static inline bool barbatos_pdl_enabled() {
    static const bool enabled = (std::getenv("BARBATOS_DISABLE_PDL") == nullptr);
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
