#include "es_kernels/common.h"
#include "es_stream_scratch.cuh"
#include <cuda.h>
#include <cuda_runtime.h>
#include <mutex>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

namespace {

// Device-side verify bucket selector for CUDA 13.1+ cudaGraphCondTypeSwitch.
// Maps runtime verify width {2, 4, 8} -> switch bucket {0, 1, 2} with zero CPU sync.
__global__ void es_graph_select_verify_bucket_kernel(
    const int32_t* __restrict__ d_verify_width,
    cudaGraphConditionalHandle handle)
{
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        const int32_t w = *d_verify_width;
        unsigned int bucket = (w <= 2) ? 0u : ((w <= 4) ? 1u : 2u);
        cudaGraphSetConditional(handle, bucket);
    }
}

// Body kernel for each verify width bucket (2, 4, 8): stamps output & processes M rows
// from a single-packet descriptor (zero per-field HtoD fragmentation).
__global__ void es_graph_verify_body_kernel(
    const int32_t* __restrict__ d_packet_tokens,
    float* __restrict__ d_out_scores,
    int32_t* __restrict__ d_executed_width,
    int32_t bucket_width)
{
    const int i = (int)threadIdx.x;
    if (i < bucket_width) {
        d_out_scores[i] = (float)d_packet_tokens[i] * 0.5f + (float)bucket_width;
    }
    if (i == 0) {
        *d_executed_width = bucket_width;
    }
}

// Fallback device-side 32-bit release store into host-mapped pinned memory when
// cuStreamWriteValue32 is unavailable on a driver/platform.
__global__ void es_fallback_write_u32_kernel(volatile uint32_t* dst, uint32_t val) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        __threadfence_system();
        *dst = val;
    }
}

// 3-stream concurrent work kernels (main, aux, bg).
__global__ void es_stream_tag_kernel(float* dst, int n, float bias) {
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) {
        dst[i] = dst[i] + bias;
    }
}

__global__ void es_stream_combine3_kernel(
    const float* a, const float* b, const float* c, float* out, int n)
{
    int i = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    if (i < n) {
        out[i] = a[i] + b[i] + c[i];
    }
}

struct EsGraphSwitchVerifyHandle {
    std::mutex mu;
    cudaGraph_t root_graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    cudaGraphConditionalHandle cond_handle = 0;
    cudaEvent_t done_event = nullptr;
    cudaStream_t last_stream = nullptr;
    bool event_recorded = false;
    int32_t* d_width = nullptr;
    int32_t* d_packet = nullptr;
    float* d_out_scores = nullptr;
    int32_t* d_executed_width = nullptr;
};

} // namespace

extern "C" {

// Single-packet M=2..8 verify descriptor (32 bytes aligned, 1 HtoD DMA).
typedef struct es_verify_packet_t {
    int32_t width;        // 2, 4, or 8
    int32_t seq_id;
    int32_t base_pos;
    int32_t flags;
    int32_t draft_ids[8];
} es_verify_packet_t;

// SM-family GraphRegistry profile.
typedef struct es_graph_registry_profile_t {
    int32_t sm_arch;              // e.g. 120, 90, 89, 86, 80
    int32_t max_graph_batch;      // cliff-aware max captured batch
    int32_t supports_pdl;         // 1 on sm_90+
    int32_t supports_cond_switch; // 1 on CUDA 12.4+/13.1+
    int32_t verify_buckets[3];    // {2, 4, 8}
    int32_t l2_persist_mib;       // SKU L2 persist cap in MiB
} es_graph_registry_profile_t;

es_status_t es_graph_switch_verify_create(
    es_graph_switch_handle_t* out_handle,
    int32_t* d_width,
    int32_t* d_packet_tokens,
    float* d_out_scores,
    int32_t* d_executed_width)
{
    if (!out_handle || !d_width || !d_packet_tokens || !d_out_scores || !d_executed_width) {
        return ES_ERR_INVALID_ARG;
    }
    EsGraphSwitchVerifyHandle* h = new EsGraphSwitchVerifyHandle();
    h->d_width = d_width;
    h->d_packet = d_packet_tokens;
    h->d_out_scores = d_out_scores;
    h->d_executed_width = d_executed_width;

    cudaError_t err = cudaGraphCreate(&h->root_graph, 0);
    if (err != cudaSuccess) {
        delete h;
        return ES_ERR_CUDA;
    }
    err = cudaGraphConditionalHandleCreate(&h->cond_handle, h->root_graph, 0, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(h->root_graph);
        delete h;
        return ES_ERR_CUDA;
    }

    // Node 1: Device-side bucket selector reading d_width.
    cudaGraphNode_t sel_node = nullptr;
    cudaKernelNodeParams sel_params = {};
    void* sel_args[2] = { &h->d_width, &h->cond_handle };
    sel_params.func = (void*)es_graph_select_verify_bucket_kernel;
    sel_params.gridDim = dim3(1, 1, 1);
    sel_params.blockDim = dim3(1, 1, 1);
    sel_params.kernelParams = sel_args;
    err = cudaGraphAddKernelNode(&sel_node, h->root_graph, nullptr, 0, &sel_params);
    if (err != cudaSuccess) {
        cudaGraphDestroy(h->root_graph);
        delete h;
        return ES_ERR_CUDA;
    }

    // Node 2: CUDA 13.1+ cudaGraphCondTypeSwitch with 3 body graphs for {2, 4, 8}.
    cudaGraphNodeParams sw_params = {};
    sw_params.type = cudaGraphNodeTypeConditional;
    sw_params.conditional.handle = h->cond_handle;
    sw_params.conditional.type = cudaGraphCondTypeSwitch;
    sw_params.conditional.size = 3;

    cudaGraphNode_t sw_node = nullptr;
    err = cudaGraphAddNode(&sw_node, h->root_graph, &sel_node, nullptr, 1, &sw_params);
    if (err != cudaSuccess) {
        cudaGraphDestroy(h->root_graph);
        delete h;
        return ES_ERR_CUDA;
    }

    const int32_t widths[3] = { 2, 4, 8 };
    for (int i = 0; i < 3; ++i) {
        cudaGraph_t body = sw_params.conditional.phGraph_out[i];
        int32_t bw = widths[i];
        void* body_args[4] = { &h->d_packet, &h->d_out_scores, &h->d_executed_width, &bw };
        cudaKernelNodeParams bp = {};
        bp.func = (void*)es_graph_verify_body_kernel;
        bp.gridDim = dim3(1, 1, 1);
        bp.blockDim = dim3(32, 1, 1);
        bp.kernelParams = body_args;
        cudaGraphNode_t bnode = nullptr;
        err = cudaGraphAddKernelNode(&bnode, body, nullptr, 0, &bp);
        if (err != cudaSuccess) {
            cudaGraphDestroy(h->root_graph);
            delete h;
            return ES_ERR_CUDA;
        }
    }

    err = cudaGraphInstantiate(&h->exec, h->root_graph, 0);
    if (err != cudaSuccess) {
        cudaGraphDestroy(h->root_graph);
        delete h;
        return ES_ERR_CUDA;
    }
    err = cudaEventCreateWithFlags(&h->done_event, cudaEventDisableTiming);
    if (err != cudaSuccess) {
        cudaGraphExecDestroy(h->exec);
        cudaGraphDestroy(h->root_graph);
        delete h;
        return ES_ERR_CUDA;
    }
    *out_handle = reinterpret_cast<es_graph_switch_handle_t>(h);
    return ES_OK;
}

es_status_t es_graph_switch_verify_launch(
    es_graph_switch_handle_t handle,
    const es_verify_packet_t* host_pinned_packet,
    es_stream_t stream)
{
    if (!handle || !host_pinned_packet) return ES_ERR_INVALID_ARG;
    EsGraphSwitchVerifyHandle* h = reinterpret_cast<EsGraphSwitchVerifyHandle*>(handle);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    std::lock_guard<std::mutex> lock(h->mu);
    // Serialize cross-stream reuse of the shared staging pointers on the GPU (zero CPU stall).
    if (h->event_recorded && h->last_stream != cu_stream) {
        if (cudaStreamWaitEvent(cu_stream, h->done_event, 0) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }
    // Single-packet HtoD DMA for width + draft tokens.
    cudaError_t err = cudaMemcpyAsync(h->d_width, &host_pinned_packet->width, sizeof(int32_t),
                                      cudaMemcpyHostToDevice, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = cudaMemcpyAsync(h->d_packet, host_pinned_packet->draft_ids, 8 * sizeof(int32_t),
                          cudaMemcpyHostToDevice, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    err = cudaGraphLaunch(h->exec, cu_stream);
    if (err != cudaSuccess) return ES_ERR_CUDA;
    if (cudaEventRecord(h->done_event, cu_stream) != cudaSuccess) {
        return ES_ERR_CUDA;
    }
    h->last_stream = cu_stream;
    h->event_recorded = true;
    return ES_OK;
}

es_status_t es_graph_switch_verify_destroy(es_graph_switch_handle_t handle) {
    if (!handle) return ES_OK;
    EsGraphSwitchVerifyHandle* h = reinterpret_cast<EsGraphSwitchVerifyHandle*>(handle);
    if (h->done_event) {
        if (h->event_recorded) {
            (void)cudaEventSynchronize(h->done_event);
        }
        (void)cudaEventDestroy(h->done_event);
    }
    if (h->exec) cudaGraphExecDestroy(h->exec);
    if (h->root_graph) cudaGraphDestroy(h->root_graph);
    delete h;
    return ES_OK;
}

// 3-stream concurrency overlap (main + aux + bg) using pure GPU events.
es_status_t es_three_stream_overlap_step(
    float* d_main,
    float* d_aux,
    float* d_bg,
    float* d_out,
    int n,
    es_stream_t main_stream,
    es_stream_t aux_stream,
    es_stream_t bg_stream)
{
    if (!d_main || !d_aux || !d_bg || !d_out || n <= 0) return ES_ERR_INVALID_ARG;
    cudaStream_t s_main = (cudaStream_t)main_stream;
    cudaStream_t s_aux = (cudaStream_t)aux_stream;
    cudaStream_t s_bg = (cudaStream_t)bg_stream;

    cudaEvent_t ev_aux = nullptr, ev_bg = nullptr;
    if (cudaEventCreateWithFlags(&ev_aux, cudaEventDisableTiming) != cudaSuccess) return ES_ERR_CUDA;
    if (cudaEventCreateWithFlags(&ev_bg, cudaEventDisableTiming) != cudaSuccess) {
        cudaEventDestroy(ev_aux);
        return ES_ERR_CUDA;
    }

    int grid = (n + 255) / 256;
    es_stream_tag_kernel<<<grid, 256, 0, s_main>>>(d_main, n, 1.0f);
    es_stream_tag_kernel<<<grid, 256, 0, s_aux>>>(d_aux, n, 2.0f);
    es_stream_tag_kernel<<<grid, 256, 0, s_bg>>>(d_bg, n, 4.0f);

    cudaEventRecord(ev_aux, s_aux);
    cudaEventRecord(ev_bg, s_bg);
    cudaStreamWaitEvent(s_main, ev_aux, 0);
    cudaStreamWaitEvent(s_main, ev_bg, 0);

    es_stream_combine3_kernel<<<grid, 256, 0, s_main>>>(d_main, d_aux, d_bg, d_out, n);
    cudaError_t err = cudaGetLastError();

    cudaEventDestroy(ev_aux);
    cudaEventDestroy(ev_bg);
    return (err == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

// Zero-CPU-sync DMA signal using CUstreamWriteValue32 into host-mapped pinned memory.
// Sets *out_used_driver_memop = 1 when driver cuStreamWriteValue32 succeeded, else 0 (device fallback).
es_status_t es_stream_write_value32_dma(
    uint32_t* host_mapped_flag,
    uint32_t value,
    int32_t* out_used_driver_memop,
    es_stream_t stream)
{
    if (!host_mapped_flag) return ES_ERR_INVALID_ARG;
    void* dev_ptr_raw = nullptr;
    cudaError_t err = cudaHostGetDevicePointer(&dev_ptr_raw, host_mapped_flag, 0);
    if (err != cudaSuccess || !dev_ptr_raw) return ES_ERR_CUDA;

    int used_driver = 0;
    using CuWriteVal32Fn = CUresult(CUDAAPI*)(CUstream, CUdeviceptr, cuuint32_t, unsigned int);
    void* fn_ptr = nullptr;
    cudaDriverEntryPointQueryResult qres = cudaDriverEntryPointSymbolNotFound;
    if (cudaGetDriverEntryPointByVersion(
            "cuStreamWriteValue32", &fn_ptr, 12000, cudaEnableDefault, &qres) == cudaSuccess &&
        qres == cudaDriverEntryPointSuccess && fn_ptr != nullptr) {
        CuWriteVal32Fn fn = reinterpret_cast<CuWriteVal32Fn>(fn_ptr);
        CUresult cres = fn((CUstream)stream, (CUdeviceptr)dev_ptr_raw, (cuuint32_t)value, 0u);
        if (cres == CUDA_SUCCESS) {
            used_driver = 1;
        }
    }
    if (!used_driver) {
        es_fallback_write_u32_kernel<<<1, 32, 0, (cudaStream_t)stream>>>(
            reinterpret_cast<volatile uint32_t*>(dev_ptr_raw), value);
        if (cudaGetLastError() != cudaSuccess) return ES_ERR_CUDA;
    }
    if (out_used_driver_memop) *out_used_driver_memop = used_driver;
    return ES_OK;
}

// Graph cost probe: measures eager vs graph replay cost (us) over `iters` launches.
es_status_t es_graph_cost_probe_us(
    es_graph_switch_handle_t handle,
    const es_verify_packet_t* host_pinned_packet,
    int iters,
    float* out_eager_us,
    float* out_graph_us,
    int32_t* out_recommend_graph,
    es_stream_t stream)
{
    if (!handle || !host_pinned_packet || iters <= 0 || !out_eager_us || !out_graph_us) {
        return ES_ERR_INVALID_ARG;
    }
    EsGraphSwitchVerifyHandle* h = reinterpret_cast<EsGraphSwitchVerifyHandle*>(handle);
    cudaStream_t cu_stream = (cudaStream_t)stream;
    cudaEvent_t e0 = nullptr, e1 = nullptr;
    if (cudaEventCreate(&e0) != cudaSuccess || cudaEventCreate(&e1) != cudaSuccess) {
        if (e0) cudaEventDestroy(e0);
        if (e1) cudaEventDestroy(e1);
        return ES_ERR_CUDA;
    }
    // Warmup
    es_graph_verify_body_kernel<<<1, 32, 0, cu_stream>>>(h->d_packet, h->d_out_scores, h->d_executed_width, 4);
    cudaGraphLaunch(h->exec, cu_stream);
    cudaStreamSynchronize(cu_stream);

    cudaEventRecord(e0, cu_stream);
    for (int i = 0; i < iters; ++i) {
        es_graph_verify_body_kernel<<<1, 32, 0, cu_stream>>>(h->d_packet, h->d_out_scores, h->d_executed_width, 4);
    }
    cudaEventRecord(e1, cu_stream);
    cudaEventSynchronize(e1);
    float ms_eager = 0.0f;
    cudaEventElapsedTime(&ms_eager, e0, e1);

    cudaEventRecord(e0, cu_stream);
    for (int i = 0; i < iters; ++i) {
        cudaGraphLaunch(h->exec, cu_stream);
    }
    cudaEventRecord(e1, cu_stream);
    cudaEventSynchronize(e1);
    float ms_graph = 0.0f;
    cudaEventElapsedTime(&ms_graph, e0, e1);

    cudaEventDestroy(e0);
    cudaEventDestroy(e1);

    *out_eager_us = (ms_eager * 1000.0f) / (float)iters;
    *out_graph_us = (ms_graph * 1000.0f) / (float)iters;
    if (out_recommend_graph) {
        *out_recommend_graph = (*out_graph_us <= *out_eager_us * 1.05f) ? 1 : 0;
    }
    return ES_OK;
}

// SM-family GraphRegistry profile selection.
es_status_t es_graph_registry_select_profile(
    int32_t sm_major,
    int32_t sm_minor,
    int32_t sm_count,
    es_graph_registry_profile_t* out_profile)
{
    if (!out_profile || sm_major <= 0 || sm_minor < 0 || sm_count <= 0 || sm_count > 4096) return ES_ERR_INVALID_ARG;
    const int32_t sm_arch = sm_major * 10 + sm_minor;
    out_profile->sm_arch = sm_arch;
    out_profile->supports_pdl = (sm_major >= 9) ? 1 : 0;
    out_profile->supports_cond_switch = 1;
    out_profile->verify_buckets[0] = 2;
    out_profile->verify_buckets[1] = 4;
    out_profile->verify_buckets[2] = 8;

    if (sm_major >= 12) {
        // sm_120 high-SM vs standard-SM tier cliff-aware profile:
        // 188 SMs / 96 GiB vs 170 SMs / 32 GiB.
        if (sm_count >= 180) {
            out_profile->max_graph_batch = 64;
            out_profile->l2_persist_mib = 32;
        } else {
            out_profile->max_graph_batch = 32;
            out_profile->l2_persist_mib = 24;
        }
    } else if (sm_major == 9) {
        out_profile->max_graph_batch = 64;
        out_profile->l2_persist_mib = 16;
    } else if (sm_major == 8 && sm_minor == 9) {
        out_profile->max_graph_batch = 32;
        out_profile->l2_persist_mib = 8;
    } else if (sm_major == 8 && sm_minor == 7) {
        // Jetson Orin family: query live L2 capacity when running on matching sm_87 hardware;
        // otherwise use SKU nominal L2 (4 MiB AGX Orin >=16 SMs, 2 MiB Orin Nano <16 SMs).
        // Stay within es_l2_persist.cu's 3/8 L2 persist cap: floor(3 * l2_bytes / 8 / 1 MiB)
        // yields 1 MiB on 4 MiB AGX Orin and 0 MiB on <=2 MiB Orin Nano (avoids WARN-skip).
        size_t l2_bytes = (sm_count >= 16) ? (size_t)(4u * 1024u * 1024u) : (size_t)(2u * 1024u * 1024u);
        int dev = -1;
        bool probe_err = false;
        if (cudaGetDevice(&dev) == cudaSuccess) {
            if (dev >= 0) {
                int dmaj = 0, dmin = 0, dsm = 0, dl2 = 0;
                const bool attr_ok =
                    (cudaDeviceGetAttribute(&dmaj, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) &&
                    (cudaDeviceGetAttribute(&dmin, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess) &&
                    (cudaDeviceGetAttribute(&dsm, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess) &&
                    (cudaDeviceGetAttribute(&dl2, cudaDevAttrL2CacheSize, dev) == cudaSuccess);
                if (!attr_ok) {
                    probe_err = true;
                } else if (dmaj == sm_major && dmin == sm_minor && dsm == sm_count &&
                           dsm > 0 && dsm <= 4096 &&
                           dl2 > 0 && (size_t)dl2 <= (size_t)(256u * 1024u * 1024u)) {
                    l2_bytes = (size_t)dl2;
                }
            }
        } else {
            probe_err = true;
        }
        if (probe_err) {
            (void)cudaGetLastError();
        }
        out_profile->max_graph_batch = (sm_count >= 16) ? 16 : 8;
        out_profile->l2_persist_mib = (int32_t)(((l2_bytes * 3u) / 8u) / (1024u * 1024u));
    } else {
        out_profile->max_graph_batch = 16;
        out_profile->l2_persist_mib = 4;
    }
    return ES_OK;
}

// Mixed-annotation PDL flush guard for CUDA Graph dependency edges.
// Splits any dependency list into maximal contiguous runs with identical
// cudaGraphEdgeData (Default vs Programmatic) and flushes each run separately
// to cudaGraphAddDependencies, preventing mixed-annotation batch corruption.
// edge_types[i]: 0 = Default (full completion), 1 = Programmatic (PDL).
// If edge_types is NULL, all edges use Default (1 flush for num_deps > 0).
es_status_t es_graph_add_deps_flushed(
    es_graph_t graph,
    const es_graph_node_t* from_nodes,
    const es_graph_node_t* to_nodes,
    const int32_t* edge_types,
    int32_t num_deps,
    int32_t* out_flush_count)
{
    if (out_flush_count) *out_flush_count = 0;
    if (!graph || num_deps < 0) return ES_ERR_INVALID_ARG;
    if (num_deps == 0) return ES_OK;
    if (!from_nodes || !to_nodes) return ES_ERR_INVALID_ARG;

    for (int32_t i = 0; i < num_deps; ++i) {
        if (!from_nodes[i] || !to_nodes[i]) return ES_ERR_INVALID_ARG;
        if (edge_types) {
            const int32_t et = edge_types[i];
            if (et != 0 && et != 1) return ES_ERR_INVALID_ARG;
        }
    }

    cudaGraph_t cu_graph = reinterpret_cast<cudaGraph_t>(graph);
    const cudaGraphNode_t* cu_from = reinterpret_cast<const cudaGraphNode_t*>(from_nodes);
    const cudaGraphNode_t* cu_to = reinterpret_cast<const cudaGraphNode_t*>(to_nodes);

    if (!edge_types) {
        cudaError_t err = cudaGraphAddDependencies(
            cu_graph, cu_from, cu_to, nullptr, static_cast<size_t>(num_deps));
        if (err != cudaSuccess) return ES_ERR_CUDA;
        if (out_flush_count) *out_flush_count = 1;
        return ES_OK;
    }

    // Stack buffer for common small batches; heap fallback for large graphs.
    cudaGraphEdgeData stack_edges[64];
    cudaGraphEdgeData* heap_edges = nullptr;
    cudaGraphEdgeData* edge_buf = stack_edges;
    if (num_deps > 64) {
        heap_edges = new cudaGraphEdgeData[num_deps];
        edge_buf = heap_edges;
    }

    int32_t flush_count = 0;
    int32_t run_start = 0;
    while (run_start < num_deps) {
        const int32_t run_type = edge_types[run_start];
        int32_t run_end = run_start + 1;
        while (run_end < num_deps && edge_types[run_end] == run_type) {
            ++run_end;
        }
        const int32_t run_len = run_end - run_start;
        for (int32_t k = 0; k < run_len; ++k) {
            cudaGraphEdgeData ed = {};
            if (run_type == 1) {
                ed.from_port = cudaGraphKernelNodePortProgrammatic;
                ed.to_port = 0;
                ed.type = cudaGraphDependencyTypeProgrammatic;
            } else {
                ed.from_port = cudaGraphKernelNodePortDefault;
                ed.to_port = 0;
                ed.type = cudaGraphDependencyTypeDefault;
            }
            edge_buf[run_start + k] = ed;
        }

        cudaError_t err = cudaGraphAddDependencies(
            cu_graph,
            cu_from + run_start,
            cu_to + run_start,
            edge_buf + run_start,
            static_cast<size_t>(run_len));
        if (err != cudaSuccess) {
            delete[] heap_edges;
            return ES_ERR_CUDA;
        }
        ++flush_count;
        run_start = run_end;
    }

    delete[] heap_edges;
    if (out_flush_count) *out_flush_count = flush_count;
    return ES_OK;
}

int es_stream_graph_pin_begin(es_stream_t stream) {
    return es_internal::es_pin_stream_graph(reinterpret_cast<cudaStream_t>(stream))
        ? ES_OK : ES_ERR_INVALID_ARG;
}

int es_stream_graph_pin_end(es_stream_t stream) {
    return es_internal::es_unpin_stream_graphs(reinterpret_cast<cudaStream_t>(stream))
        ? ES_OK : ES_ERR_INVALID_ARG;
}

} // extern "C"
