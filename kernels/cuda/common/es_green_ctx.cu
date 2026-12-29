#include "es_kernels/common.h"

#include <cuda.h>
#include <cuda_runtime.h>

#include <dlfcn.h>
#include <mutex>
#include <vector>

namespace {

using pfn_cuDeviceGetDevResource =
    CUresult (*)(CUdevice, CUdevResource*, CUdevResourceType);
using pfn_cuDevSmResourceSplitByCount =
    CUresult (*)(CUdevResource*, unsigned int*, const CUdevResource*,
                 CUdevResource*, unsigned int, unsigned int);
using pfn_cuDevSmResourceSplit =
    CUresult (*)(CUdevResource*, unsigned int, const CUdevResource*,
                 CUdevResource*, unsigned int, CU_DEV_SM_RESOURCE_GROUP_PARAMS*);
using pfn_cuGetProcAddress =
    CUresult (*)(const char*, void**, int, cuuint64_t, CUdriverProcAddressQueryResult*);
using pfn_cuDevResourceGenerateDesc =
    CUresult (*)(CUdevResourceDesc*, CUdevResource*, unsigned int);
using pfn_cuGreenCtxCreate =
    CUresult (*)(CUgreenCtx*, CUdevResourceDesc, CUdevice, unsigned int);
using pfn_cuGreenCtxStreamCreate =
    CUresult (*)(CUstream*, CUgreenCtx, unsigned int, int);
using pfn_cuGreenCtxDestroy = CUresult (*)(CUgreenCtx);
using pfn_cuStreamDestroy = CUresult (*)(CUstream);

struct GreenCtxApi {
    bool initialized = false;
    bool available = false;
    void* libcuda = nullptr;
    pfn_cuDeviceGetDevResource get_dev_res = nullptr;
    pfn_cuDevSmResourceSplitByCount split_by_count = nullptr;
    pfn_cuDevSmResourceSplit split_structured = nullptr;
    pfn_cuGetProcAddress get_proc_addr = nullptr;
    pfn_cuDevResourceGenerateDesc gen_desc = nullptr;
    pfn_cuGreenCtxCreate green_ctx_create = nullptr;
    pfn_cuGreenCtxStreamCreate green_ctx_stream_create = nullptr;
    pfn_cuGreenCtxDestroy green_ctx_destroy = nullptr;
    pfn_cuStreamDestroy stream_destroy = nullptr;
};

struct GreenCtxPairRecord {
    void* decode_stream = nullptr;
    void* prefill_stream = nullptr;
    CUgreenCtx decode_gctx = nullptr;
    CUgreenCtx prefill_gctx = nullptr;
};

struct GreenCtxTrioRecord {
    void* compute_stream = nullptr;
    void* transfer_stream = nullptr;
    void* aux_stream = nullptr;
    CUgreenCtx compute_gctx = nullptr;
    CUgreenCtx transfer_gctx = nullptr;
    CUgreenCtx aux_gctx = nullptr;
};

std::mutex g_green_ctx_mu;
GreenCtxApi g_api;
std::vector<GreenCtxPairRecord> g_pairs;
std::vector<GreenCtxTrioRecord> g_trios;

void init_green_ctx_api_locked() {
    if (g_api.initialized) return;
    g_api.initialized = true;
    g_api.libcuda = dlopen("libcuda.so.1", RTLD_LAZY | RTLD_LOCAL);
    if (!g_api.libcuda) {
        g_api.available = false;
        return;
    }
    g_api.get_dev_res = reinterpret_cast<pfn_cuDeviceGetDevResource>(
        dlsym(g_api.libcuda, "cuDeviceGetDevResource"));
    g_api.split_by_count = reinterpret_cast<pfn_cuDevSmResourceSplitByCount>(
        dlsym(g_api.libcuda, "cuDevSmResourceSplitByCount"));
    g_api.get_proc_addr = reinterpret_cast<pfn_cuGetProcAddress>(
        dlsym(g_api.libcuda, "cuGetProcAddress_v2"));
    if (g_api.get_proc_addr) {
        void* pfn = nullptr;
        CUdriverProcAddressQueryResult status = CU_GET_PROC_ADDRESS_SYMBOL_NOT_FOUND;
        if (g_api.get_proc_addr("cuDevSmResourceSplit", &pfn, 13010, 0, &status) == CUDA_SUCCESS &&
            status == CU_GET_PROC_ADDRESS_SUCCESS && pfn != nullptr) {
            g_api.split_structured = reinterpret_cast<pfn_cuDevSmResourceSplit>(pfn);
        }
    }
    if (!g_api.split_structured) {
        g_api.split_structured = reinterpret_cast<pfn_cuDevSmResourceSplit>(
            dlsym(g_api.libcuda, "cuDevSmResourceSplit"));
    }
    g_api.gen_desc = reinterpret_cast<pfn_cuDevResourceGenerateDesc>(
        dlsym(g_api.libcuda, "cuDevResourceGenerateDesc"));
    g_api.green_ctx_create = reinterpret_cast<pfn_cuGreenCtxCreate>(
        dlsym(g_api.libcuda, "cuGreenCtxCreate"));
    g_api.green_ctx_stream_create = reinterpret_cast<pfn_cuGreenCtxStreamCreate>(
        dlsym(g_api.libcuda, "cuGreenCtxStreamCreate"));
    g_api.green_ctx_destroy = reinterpret_cast<pfn_cuGreenCtxDestroy>(
        dlsym(g_api.libcuda, "cuGreenCtxDestroy"));
    g_api.stream_destroy = reinterpret_cast<pfn_cuStreamDestroy>(
        dlsym(g_api.libcuda, "cuStreamDestroy_v2"));
    if (!g_api.stream_destroy) {
        g_api.stream_destroy = reinterpret_cast<pfn_cuStreamDestroy>(
            dlsym(g_api.libcuda, "cuStreamDestroy"));
    }

    g_api.available = (g_api.get_dev_res != nullptr &&
                       g_api.split_by_count != nullptr &&
                       g_api.gen_desc != nullptr &&
                       g_api.green_ctx_create != nullptr &&
                       g_api.green_ctx_stream_create != nullptr &&
                       g_api.green_ctx_destroy != nullptr &&
                       g_api.stream_destroy != nullptr);
}

static inline int align_down_8(int sms) {
    return (sms / 8) * 8;
}

}  // namespace

extern "C" {

int es_green_ctx_create_pair(
    int decode_sms,
    int prefill_sms,
    es_stream_t* out_decode_stream,
    es_stream_t* out_prefill_stream,
    int* out_active)
{
    if (!out_decode_stream || !out_prefill_stream) {
        return ES_ERR_INVALID_ARG;
    }
    *out_decode_stream = nullptr;
    *out_prefill_stream = nullptr;
    if (out_active) *out_active = 0;

    // Ensure primary CUDA context is active on the current device.
    cudaError_t cerr = cudaFree(nullptr);
    if (cerr != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    int sm_count = 0;
    int cc_major = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    // 8-SM partition ladder defaults when caller leaves counts unspecified.
    if (decode_sms < 0 || prefill_sms < 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (decode_sms == 0 && prefill_sms == 0) {
        if (sm_count == 188) {
            decode_sms = 160;
            prefill_sms = 28;
        } else if (sm_count == 170) {
            decode_sms = 72;
            prefill_sms = 98;
        } else {
            int d = align_down_8((sm_count * 3) / 4);
            if (d < 8) d = 8;
            if (d >= sm_count) d = align_down_8(sm_count - 8);
            decode_sms = d;
            prefill_sms = sm_count - d;
        }
    } else if (decode_sms == 0 || prefill_sms == 0) {
        return ES_ERR_INVALID_ARG;
    } else {
        if (sm_count <= 0 || (int64_t)decode_sms + (int64_t)prefill_sms > (int64_t)sm_count) {
            return ES_ERR_INVALID_ARG;
        }
        // Snap requested decode_sms onto the 8-SM partition ladder.
        int snapped = align_down_8(decode_sms);
        if (snapped < 8) snapped = 8;
        if (sm_count > 16 && snapped > sm_count - 8) {
            snapped = align_down_8(sm_count - 8);
        }
        if (snapped >= sm_count) {
            return ES_ERR_INVALID_ARG;
        }
        decode_sms = snapped;
    }

    bool green_ok = false;
    CUgreenCtx dec_gctx = nullptr;
    CUgreenCtx pre_gctx = nullptr;
    CUstream dec_cu_stream = nullptr;
    CUstream pre_cu_stream = nullptr;

    {
        std::lock_guard<std::mutex> lk(g_green_ctx_mu);
        init_green_ctx_api_locked();

        // Green Contexts SM partitioning requires Hopper/Blackwell (cc >= 9) and >= 16 SMs.
        if (g_api.available && cc_major >= 9 && sm_count >= 16 && decode_sms >= 8 && decode_sms < sm_count) {
            CUdevResource dev_res{};
            CUdevResource dec_res{};
            CUdevResource pre_res{};
            unsigned int nb_groups = 1;

            if (g_api.get_dev_res((CUdevice)dev, &dev_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS &&
                g_api.split_by_count(&dec_res, &nb_groups, &dev_res, &pre_res, 0u, (unsigned int)decode_sms) == CUDA_SUCCESS &&
                nb_groups >= 1 && pre_res.sm.smCount > 0) {

                CUdevResourceDesc dec_desc = nullptr;
                CUdevResourceDesc pre_desc = nullptr;
                if (g_api.gen_desc(&dec_desc, &dec_res, 1u) == CUDA_SUCCESS &&
                    g_api.gen_desc(&pre_desc, &pre_res, 1u) == CUDA_SUCCESS) {

                    if (g_api.green_ctx_create(&dec_gctx, dec_desc, (CUdevice)dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        g_api.green_ctx_create(&pre_gctx, pre_desc, (CUdevice)dev, CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        g_api.green_ctx_stream_create(&dec_cu_stream, dec_gctx, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                        g_api.green_ctx_stream_create(&pre_cu_stream, pre_gctx, CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS) {
                        green_ok = true;
                        g_pairs.push_back(GreenCtxPairRecord{
                            reinterpret_cast<void*>(dec_cu_stream),
                            reinterpret_cast<void*>(pre_cu_stream),
                            dec_gctx,
                            pre_gctx,
                        });
                    }
                }
            }

            if (!green_ok) {
                if (dec_cu_stream) g_api.stream_destroy(dec_cu_stream);
                if (pre_cu_stream) g_api.stream_destroy(pre_cu_stream);
                if (dec_gctx) g_api.green_ctx_destroy(dec_gctx);
                if (pre_gctx) g_api.green_ctx_destroy(pre_gctx);
            }
        }
    }

    if (green_ok) {
        *out_decode_stream = reinterpret_cast<es_stream_t>(dec_cu_stream);
        *out_prefill_stream = reinterpret_cast<es_stream_t>(pre_cu_stream);
        if (out_active) *out_active = 1;
        return ES_OK;
    }

    // Graceful fallback: regular non-blocking CUDA streams.
    cudaStream_t s_dec = nullptr;
    cudaStream_t s_pre = nullptr;
    if (cudaStreamCreateWithFlags(&s_dec, cudaStreamNonBlocking) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    if (cudaStreamCreateWithFlags(&s_pre, cudaStreamNonBlocking) != cudaSuccess) {
        cudaStreamDestroy(s_dec);
        return ES_ERR_CUDA;
    }
    *out_decode_stream = reinterpret_cast<es_stream_t>(s_dec);
    *out_prefill_stream = reinterpret_cast<es_stream_t>(s_pre);
    if (out_active) *out_active = 0;
    return ES_OK;
}

int es_green_ctx_destroy_pair(es_stream_t decode_stream, es_stream_t prefill_stream) {
    if (!decode_stream && !prefill_stream) {
        return ES_OK;
    }

    CUgreenCtx dec_gctx = nullptr;
    CUgreenCtx pre_gctx = nullptr;
    bool was_green = false;
    pfn_cuGreenCtxDestroy fn_destroy_gctx = nullptr;
    pfn_cuStreamDestroy fn_destroy_stream = nullptr;

    {
        std::lock_guard<std::mutex> lk(g_green_ctx_mu);
        fn_destroy_gctx = g_api.green_ctx_destroy;
        fn_destroy_stream = g_api.stream_destroy;
        for (auto it = g_pairs.begin(); it != g_pairs.end(); ++it) {
            if (it->decode_stream == reinterpret_cast<void*>(decode_stream) &&
                it->prefill_stream == reinterpret_cast<void*>(prefill_stream)) {
                dec_gctx = it->decode_gctx;
                pre_gctx = it->prefill_gctx;
                was_green = true;
                g_pairs.erase(it);
                break;
            }
        }
    }

    if (was_green) {
        if (decode_stream && fn_destroy_stream) {
            fn_destroy_stream(reinterpret_cast<CUstream>(decode_stream));
        }
        if (prefill_stream && fn_destroy_stream) {
            fn_destroy_stream(reinterpret_cast<CUstream>(prefill_stream));
        }
        if (dec_gctx && fn_destroy_gctx) {
            fn_destroy_gctx(dec_gctx);
        }
        if (pre_gctx && fn_destroy_gctx) {
            fn_destroy_gctx(pre_gctx);
        }
        return ES_OK;
    }

    cudaError_t e1 = cudaSuccess;
    cudaError_t e2 = cudaSuccess;
    if (decode_stream) {
        e1 = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(decode_stream));
    }
    if (prefill_stream) {
        e2 = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(prefill_stream));
    }
    return (e1 == cudaSuccess && e2 == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

static inline int align_down_n(int val, int align) {
    if (align <= 1) return val;
    return (val / align) * align;
}

es_status_t es_green_ctx_create_trio(
    int32_t transfer_sms,
    int32_t aux_sms,
    int32_t coscheduled_sm_count,
    es_stream_t* out_compute_stream,
    es_stream_t* out_transfer_stream,
    es_stream_t* out_aux_stream,
    int32_t* out_active,
    int32_t* out_compute_sms,
    int32_t* out_transfer_sms,
    int32_t* out_aux_sms)
{
    if (!out_compute_stream || !out_transfer_stream || !out_aux_stream) {
        return ES_ERR_INVALID_ARG;
    }
    if (transfer_sms < 0 || aux_sms < 0 || coscheduled_sm_count < 0) {
        return ES_ERR_INVALID_ARG;
    }
    *out_compute_stream = nullptr;
    *out_transfer_stream = nullptr;
    *out_aux_stream = nullptr;
    if (out_active) *out_active = 0;
    if (out_compute_sms) *out_compute_sms = 0;
    if (out_transfer_sms) *out_transfer_sms = 0;
    if (out_aux_sms) *out_aux_sms = 0;

    if (cudaFree(nullptr) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    int sm_count = 0;
    int cc_major = 0;
    if (cudaDeviceGetAttribute(&sm_count, cudaDevAttrMultiProcessorCount, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&cc_major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        return ES_ERR_CUDA;
    }

    // Default coscheduled_sm_count = 16 for cluster alignment preservation on Hopper/Blackwell.
    int req_cosched = (coscheduled_sm_count > 0) ? (int)coscheduled_sm_count : 16;
    if (req_cosched > 32) req_cosched = 32;
    if ((req_cosched & 1) != 0) req_cosched += 1;

    // Default transfer / aux allocations: modest slices leaving the majority for compute.
    int base_step = (cc_major >= 9) ? 8 : 2;
    int t_sms = (transfer_sms > 0) ? (int)transfer_sms : base_step;
    int a_sms = (aux_sms > 0) ? (int)aux_sms : base_step;
    t_sms = align_down_n(t_sms, 2);
    a_sms = align_down_n(a_sms, 2);
    if (t_sms < 2) t_sms = 2;
    if (a_sms < 2) a_sms = 2;

    int active_mode = 0;
    int got_comp_sms = 0;
    int got_xfer_sms = 0;
    int got_aux_sms = 0;

    CUgreenCtx comp_gctx = nullptr;
    CUgreenCtx xfer_gctx = nullptr;
    CUgreenCtx aux_gctx = nullptr;
    CUstream comp_stream = nullptr;
    CUstream xfer_stream = nullptr;
    CUstream aux_stream = nullptr;

    {
        std::lock_guard<std::mutex> lk(g_green_ctx_mu);
        init_green_ctx_api_locked();

        if (g_api.available && cc_major >= 9 && sm_count >= 24) {
            CUdevResource dev_res{};
            if (g_api.get_dev_res((CUdevice)dev, &dev_res, CU_DEV_RESOURCE_TYPE_SM) == CUDA_SUCCESS) {
                const int dev_sms = (int)dev_res.sm.smCount;
                const int dev_align = (dev_res.sm.smCoscheduledAlignment > 0u)
                                          ? (int)dev_res.sm.smCoscheduledAlignment
                                          : 8;

                // Snap transfer & aux to device co-scheduled alignment when possible,
                // guaranteeing compute keeps at least half the SMs (and >= dev_align).
                int t_aligned = align_down_n(t_sms, dev_align);
                if (t_aligned < dev_align) t_aligned = dev_align;
                int a_aligned = align_down_n(a_sms, dev_align);
                if (a_aligned < dev_align) a_aligned = dev_align;

                // Ensure we do not starve compute.
                int min_comp = (dev_sms / 2);
                if (min_comp < dev_align) min_comp = dev_align;
                if (t_aligned + a_aligned > dev_sms - min_comp) {
                    t_aligned = dev_align;
                    a_aligned = dev_align;
                }
                int comp_target = dev_sms - t_aligned - a_aligned;

                CUdevResource res_trio[3] = {};
                bool split_ok = false;

                // Path 1: CUDA 13.1+ structured 3-way cuDevSmResourceSplit with BACKFILL
                // and explicit result[0] compute placement + coscheduled_sm_count = 16.
                if (g_api.split_structured && comp_target >= dev_align &&
                    (t_aligned + a_aligned + comp_target) <= dev_sms) {
                    const int cosched_candidates[2] = { req_cosched, dev_align };
                    for (int ci = 0; ci < 2 && !split_ok; ++ci) {
                        int cs = cosched_candidates[ci];
                        if (cs > comp_target) cs = dev_align;
                        if (cs < 2) cs = 2;

                        CU_DEV_SM_RESOURCE_GROUP_PARAMS gp[3] = {};
                        // result[0] = compute: explicit placement with BACKFILL + cluster alignment
                        gp[0].smCount = (unsigned int)comp_target;
                        gp[0].coscheduledSmCount = (unsigned int)cs;
                        gp[0].preferredCoscheduledSmCount = (unsigned int)cs;
                        gp[0].flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;

                        // result[1] = transfer/comms
                        gp[1].smCount = (unsigned int)t_aligned;
                        gp[1].coscheduledSmCount = (unsigned int)dev_align;
                        gp[1].flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;

                        // result[2] = aux/background (0 + BACKFILL takes remaining >= a_aligned)
                        gp[2].smCount = (unsigned int)a_aligned;
                        gp[2].coscheduledSmCount = (unsigned int)dev_align;
                        gp[2].flags = CU_DEV_SM_RESOURCE_GROUP_BACKFILL;

                        CUdevResource rem{};
                        CUresult sr = g_api.split_structured(
                            res_trio, 3u, &dev_res, &rem, 0u, gp);
                        if (sr == CUDA_SUCCESS &&
                            res_trio[0].sm.smCount > 0u &&
                            res_trio[1].sm.smCount > 0u &&
                            res_trio[2].sm.smCount > 0u) {
                            split_ok = true;
                            active_mode = 2;
                        }
                    }
                }

                // Path 2: CUDA 13.0 cuDevSmResourceSplitByCount fallback with explicit
                // result[0] compute placement (never placing compute in remainder).
                if (!split_ok && comp_target >= dev_align) {
                    int comp_bycount = align_down_n(comp_target, dev_align);
                    if (comp_bycount >= dev_align && comp_bycount < dev_sms) {
                        CUdevResource rem1{};
                        unsigned int nb1 = 1u;
                        if (g_api.split_by_count(&res_trio[0], &nb1, &dev_res, &rem1, 0u,
                                                 (unsigned int)comp_bycount) == CUDA_SUCCESS &&
                            nb1 >= 1u && rem1.sm.smCount >= (unsigned int)(dev_align * 2)) {
                            unsigned int nb2 = 1u;
                            CUdevResource rem2{};
                            unsigned int xfer_req = (unsigned int)t_aligned;
                            if (xfer_req >= rem1.sm.smCount) {
                                xfer_req = (unsigned int)dev_align;
                            }
                            if (g_api.split_by_count(&res_trio[1], &nb2, &rem1, &rem2, 0u,
                                                     xfer_req) == CUDA_SUCCESS &&
                                nb2 >= 1u && rem2.sm.smCount > 0u) {
                                res_trio[2] = rem2;
                                split_ok = true;
                                active_mode = 1;
                            }
                        }
                    }
                }

                if (split_ok) {
                    CUdevResourceDesc desc[3] = { nullptr, nullptr, nullptr };
                    if (g_api.gen_desc(&desc[0], &res_trio[0], 1u) == CUDA_SUCCESS &&
                        g_api.gen_desc(&desc[1], &res_trio[1], 1u) == CUDA_SUCCESS &&
                        g_api.gen_desc(&desc[2], &res_trio[2], 1u) == CUDA_SUCCESS &&
                        g_api.green_ctx_create(&comp_gctx, desc[0], (CUdevice)dev,
                                               CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        g_api.green_ctx_create(&xfer_gctx, desc[1], (CUdevice)dev,
                                               CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        g_api.green_ctx_create(&aux_gctx, desc[2], (CUdevice)dev,
                                               CU_GREEN_CTX_DEFAULT_STREAM) == CUDA_SUCCESS &&
                        g_api.green_ctx_stream_create(&comp_stream, comp_gctx,
                                                      CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                        g_api.green_ctx_stream_create(&xfer_stream, xfer_gctx,
                                                      CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS &&
                        g_api.green_ctx_stream_create(&aux_stream, aux_gctx,
                                                      CU_STREAM_NON_BLOCKING, 0) == CUDA_SUCCESS) {
                        got_comp_sms = (int)res_trio[0].sm.smCount;
                        got_xfer_sms = (int)res_trio[1].sm.smCount;
                        got_aux_sms = (int)res_trio[2].sm.smCount;
                        g_trios.push_back(GreenCtxTrioRecord{
                            reinterpret_cast<void*>(comp_stream),
                            reinterpret_cast<void*>(xfer_stream),
                            reinterpret_cast<void*>(aux_stream),
                            comp_gctx,
                            xfer_gctx,
                            aux_gctx,
                        });
                    } else {
                        active_mode = 0;
                        if (comp_stream) g_api.stream_destroy(comp_stream);
                        if (xfer_stream) g_api.stream_destroy(xfer_stream);
                        if (aux_stream) g_api.stream_destroy(aux_stream);
                        if (comp_gctx) g_api.green_ctx_destroy(comp_gctx);
                        if (xfer_gctx) g_api.green_ctx_destroy(xfer_gctx);
                        if (aux_gctx) g_api.green_ctx_destroy(aux_gctx);
                    }
                }
            }
        }
    }

    if (active_mode > 0) {
        *out_compute_stream = reinterpret_cast<es_stream_t>(comp_stream);
        *out_transfer_stream = reinterpret_cast<es_stream_t>(xfer_stream);
        *out_aux_stream = reinterpret_cast<es_stream_t>(aux_stream);
        if (out_active) *out_active = active_mode;
        if (out_compute_sms) *out_compute_sms = got_comp_sms;
        if (out_transfer_sms) *out_transfer_sms = got_xfer_sms;
        if (out_aux_sms) *out_aux_sms = got_aux_sms;
        return ES_OK;
    }

    // Graceful fallback: 3 regular non-blocking CUDA streams.
    cudaStream_t s_comp = nullptr, s_xfer = nullptr, s_aux = nullptr;
    if (cudaStreamCreateWithFlags(&s_comp, cudaStreamNonBlocking) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    if (cudaStreamCreateWithFlags(&s_xfer, cudaStreamNonBlocking) != cudaSuccess) {
        cudaStreamDestroy(s_comp);
        return ES_ERR_CUDA;
    }
    if (cudaStreamCreateWithFlags(&s_aux, cudaStreamNonBlocking) != cudaSuccess) {
        cudaStreamDestroy(s_xfer);
        cudaStreamDestroy(s_comp);
        return ES_ERR_CUDA;
    }
    *out_compute_stream = reinterpret_cast<es_stream_t>(s_comp);
    *out_transfer_stream = reinterpret_cast<es_stream_t>(s_xfer);
    *out_aux_stream = reinterpret_cast<es_stream_t>(s_aux);
    if (out_active) *out_active = 0;
    if (out_compute_sms) *out_compute_sms = 0;
    if (out_transfer_sms) *out_transfer_sms = 0;
    if (out_aux_sms) *out_aux_sms = 0;
    return ES_OK;
}

es_status_t es_green_ctx_destroy_trio(
    es_stream_t compute_stream,
    es_stream_t transfer_stream,
    es_stream_t aux_stream)
{
    if (!compute_stream && !transfer_stream && !aux_stream) {
        return ES_OK;
    }

    CUgreenCtx comp_gctx = nullptr;
    CUgreenCtx xfer_gctx = nullptr;
    CUgreenCtx aux_gctx = nullptr;
    bool was_green = false;
    pfn_cuGreenCtxDestroy fn_destroy_gctx = nullptr;
    pfn_cuStreamDestroy fn_destroy_stream = nullptr;

    {
        std::lock_guard<std::mutex> lk(g_green_ctx_mu);
        fn_destroy_gctx = g_api.green_ctx_destroy;
        fn_destroy_stream = g_api.stream_destroy;
        for (auto it = g_trios.begin(); it != g_trios.end(); ++it) {
            if (it->compute_stream == reinterpret_cast<void*>(compute_stream) &&
                it->transfer_stream == reinterpret_cast<void*>(transfer_stream) &&
                it->aux_stream == reinterpret_cast<void*>(aux_stream)) {
                comp_gctx = it->compute_gctx;
                xfer_gctx = it->transfer_gctx;
                aux_gctx = it->aux_gctx;
                was_green = true;
                g_trios.erase(it);
                break;
            }
        }
    }

    if (was_green) {
        if (compute_stream && fn_destroy_stream) {
            fn_destroy_stream(reinterpret_cast<CUstream>(compute_stream));
        }
        if (transfer_stream && fn_destroy_stream) {
            fn_destroy_stream(reinterpret_cast<CUstream>(transfer_stream));
        }
        if (aux_stream && fn_destroy_stream) {
            fn_destroy_stream(reinterpret_cast<CUstream>(aux_stream));
        }
        if (comp_gctx && fn_destroy_gctx) fn_destroy_gctx(comp_gctx);
        if (xfer_gctx && fn_destroy_gctx) fn_destroy_gctx(xfer_gctx);
        if (aux_gctx && fn_destroy_gctx) fn_destroy_gctx(aux_gctx);
        return ES_OK;
    }

    cudaError_t e1 = cudaSuccess, e2 = cudaSuccess, e3 = cudaSuccess;
    if (compute_stream) e1 = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(compute_stream));
    if (transfer_stream) e2 = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(transfer_stream));
    if (aux_stream) e3 = cudaStreamDestroy(reinterpret_cast<cudaStream_t>(aux_stream));
    return (e1 == cudaSuccess && e2 == cudaSuccess && e3 == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
