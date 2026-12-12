#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>

extern "C" int es_memcpy_batch_async(
    void** dsts,
    const void** srcs,
    const uint64_t* sizes,
    int count,
    int kind,
    void* stream)
{
    if (count < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (count == 0) {
        return ES_OK;
    }
    if (!dsts || !srcs || !sizes) {
        return ES_ERR_INVALID_ARG;
    }

    cudaMemcpyKind cu_kind;
    switch (kind) {
        case 1: cu_kind = cudaMemcpyHostToDevice; break;
        case 2: cu_kind = cudaMemcpyDeviceToHost; break;
        case 3: cu_kind = cudaMemcpyDeviceToDevice; break;
        default: return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;

#if defined(CUDART_VERSION) && CUDART_VERSION >= 13000
    // cudaMemcpyBatchAsync requires a non-null stream in CUDA 13.x.
    if (cu_stream != nullptr && sizeof(unsigned long long) == sizeof(size_t)) {
        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attr.flags = cudaMemcpyFlagPreferOverlapWithCompute;
            if (kind == 1) {
                attr.srcLocHint.type = cudaMemLocationTypeHost;
                attr.srcLocHint.id = 0;
                attr.dstLocHint.type = cudaMemLocationTypeDevice;
                attr.dstLocHint.id = dev;
            } else if (kind == 2) {
                attr.srcLocHint.type = cudaMemLocationTypeDevice;
                attr.srcLocHint.id = dev;
                attr.dstLocHint.type = cudaMemLocationTypeHost;
                attr.dstLocHint.id = 0;
            } else {
                attr.srcLocHint.type = cudaMemLocationTypeDevice;
                attr.srcLocHint.id = dev;
                attr.dstLocHint.type = cudaMemLocationTypeDevice;
                attr.dstLocHint.id = dev;
            }
            size_t attr_idx = 0;
            cudaError_t berr = cudaMemcpyBatchAsync(
                dsts,
                srcs,
                reinterpret_cast<const size_t*>(sizes),
                (size_t)count,
                &attr,
                &attr_idx,
                1,
                cu_stream);
            if (berr == cudaSuccess) {
                return ES_OK;
            }
            // Clear sticky error and fall back to looped cudaMemcpyAsync if unsupported.
            (void)cudaGetLastError();
        }
    }
#endif

    for (int i = 0; i < count; ++i) {
        if (sizes[i] == 0ULL) continue;
        cudaError_t err = cudaMemcpyAsync(dsts[i], srcs[i], (size_t)sizes[i], cu_kind, cu_stream);
        if (err != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}
