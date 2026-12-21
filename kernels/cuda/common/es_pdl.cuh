#pragma once
#include <cuda_runtime.h>
#include <atomic>

namespace es_internal {

extern std::atomic<int> g_es_pdl_enabled;

inline bool device_supports_pdl() {
    static std::atomic<int> cached[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return false;
    int v = cached[dev].load(std::memory_order_relaxed);
    if (v != 0) return v > 0;
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
    int res = (major >= 9) ? 1 : -1;
    cached[dev].store(res, std::memory_order_relaxed);
    return res > 0;
}

template <typename KernelFunc, typename... Args>
inline cudaError_t launch_kernel_pdl(
    KernelFunc kernel,
    dim3 grid,
    dim3 block,
    size_t smem_bytes,
    cudaStream_t stream,
    Args... args)
{
    if (!device_supports_pdl() || g_es_pdl_enabled.load(std::memory_order_relaxed) == 0) {
        kernel<<<grid, block, smem_bytes, stream>>>(args...);
        return cudaGetLastError();
    }
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cudaLaunchConfig_t cfg{};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem_bytes;
    cfg.stream = stream;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    return cudaLaunchKernelEx(&cfg, kernel, args...);
}

__device__ __forceinline__ void es_pdl_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    cudaGridDependencySynchronize();
#endif
}

__device__ __forceinline__ void es_pdl_trigger_block() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncthreads();
    if (threadIdx.x == 0 && threadIdx.y == 0 && threadIdx.z == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

__device__ __forceinline__ void es_pdl_trigger_warp() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    __syncwarp();
    if ((threadIdx.x & 31) == 0) {
        cudaTriggerProgrammaticLaunchCompletion();
    }
#endif
}

__device__ __forceinline__ void es_pdl_trigger() {
    es_pdl_trigger_block();
}

} // namespace es_internal
