#include "es_kernels/common.h"
#include <cuda_runtime.h>
#include <stddef.h>

extern "C" {

es_status_t es_host_alloc_mapped(
    void** host_ptr, void** dev_ptr, uint64_t bytes)
{
    if (!host_ptr || !dev_ptr) return ES_ERR_INVALID_ARG;
    *host_ptr = NULL;
    *dev_ptr = NULL;
    if (bytes == 0) return ES_OK;

    cudaError_t err = cudaHostAlloc(host_ptr, (size_t)bytes, cudaHostAllocMapped);
    if (err != cudaSuccess) {
        *host_ptr = NULL;
        return ES_ERR_CUDA;
    }
    err = cudaHostGetDevicePointer(dev_ptr, *host_ptr, 0);
    if (err != cudaSuccess) {
        cudaFreeHost(*host_ptr);
        *host_ptr = NULL;
        *dev_ptr = NULL;
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_host_free_mapped(void* host_ptr)
{
    if (!host_ptr) return ES_OK;
    return cudaFreeHost(host_ptr) == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
