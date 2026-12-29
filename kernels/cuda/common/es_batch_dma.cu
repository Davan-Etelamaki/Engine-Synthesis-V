#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <stddef.h>
#include <stdint.h>
#include <vector>

extern "C" int es_memcpy_batch_async(
    void** dsts,
    const void** srcs,
    const uint64_t* sizes,
    int count,
    int kind,
    es_stream_t stream)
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
    // cudaMemcpyBatchAsync requires an explicit non-default stream in CUDA 13.x.
    const bool valid_batch_stream =
        (cu_stream != nullptr) &&
        (cu_stream != cudaStreamLegacy) &&
        (cu_stream != cudaStreamPerThread);
    if (valid_batch_stream && sizeof(unsigned long long) == sizeof(size_t)) {
        constexpr uint64_t kOverlapMaxBytes = 128ULL * 1024ULL;
        bool all_small = true;
        bool needs_filter = false;
        int valid_count = 0;
        for (int i = 0; i < count; ++i) {
            if (sizes[i] == 0ULL || dsts[i] == nullptr || srcs[i] == nullptr) {
                needs_filter = true;
                continue;
            }
            if (sizes[i] > kOverlapMaxBytes) {
                all_small = false;
            }
            ++valid_count;
        }
        if (valid_count == 0) {
            return ES_OK;
        }

        int dev = 0;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            cudaMemcpyAttributes attr{};
            attr.srcAccessOrder = cudaMemcpySrcAccessOrderStream;
            attr.flags = all_small ? cudaMemcpyFlagPreferOverlapWithCompute : cudaMemcpyFlagDefault;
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

            void** batch_dsts = dsts;
            const void** batch_srcs = srcs;
            constexpr int kStackBatchCap = 64;
            size_t stack_sizes[kStackBatchCap];
            std::vector<void*> filt_dsts;
            std::vector<const void*> filt_srcs;
            std::vector<size_t> filt_sizes;
            const size_t* batch_sizes = nullptr;
            if (needs_filter) {
                filt_dsts.reserve((size_t)valid_count);
                filt_srcs.reserve((size_t)valid_count);
                filt_sizes.reserve((size_t)valid_count);
                for (int i = 0; i < count; ++i) {
                    if (sizes[i] == 0ULL || dsts[i] == nullptr || srcs[i] == nullptr) continue;
                    filt_dsts.push_back(dsts[i]);
                    filt_srcs.push_back(srcs[i]);
                    filt_sizes.push_back(static_cast<size_t>(sizes[i]));
                }
                batch_dsts = filt_dsts.data();
                batch_srcs = filt_srcs.data();
                batch_sizes = filt_sizes.data();
            } else if (count <= kStackBatchCap) {
                for (int i = 0; i < count; ++i) {
                    stack_sizes[i] = static_cast<size_t>(sizes[i]);
                }
                batch_sizes = stack_sizes;
            } else {
                filt_sizes.reserve((size_t)count);
                for (int i = 0; i < count; ++i) {
                    filt_sizes.push_back(static_cast<size_t>(sizes[i]));
                }
                batch_sizes = filt_sizes.data();
            }

            size_t attr_idx = 0;
            cudaError_t berr = cudaMemcpyBatchAsync(
                batch_dsts,
                batch_srcs,
                batch_sizes,
                (size_t)valid_count,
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
        if (sizes[i] == 0ULL || dsts[i] == nullptr || srcs[i] == nullptr) continue;
        cudaError_t err = cudaMemcpyAsync(dsts[i], srcs[i], (size_t)sizes[i], cu_kind, cu_stream);
        if (err != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    return ES_OK;
}
