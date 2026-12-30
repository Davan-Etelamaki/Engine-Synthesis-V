// Single-wave decode MoE router GEMV + fused top-k kernel.

#include "moe_route_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace es_internal_moe_route;

namespace {

struct OneWaveRouteScratch {
    alignas(256) float logits[8 * kTfRouteStride];
    unsigned int done[1];
};

// Capture-safe per-stream scratch pool. All slots are prewarmed on the first eager
// (non-capture) call so that a graph captured on a new stream takes an unassigned
// prewarmed slot instead of calling cudaMalloc during cudaStreamBeginCapture().
struct OneWaveRouteScratchSlot {
    bool assigned = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    OneWaveRouteScratch* ptr = nullptr;
};

struct OneWaveRouteScratchPool {
    bool ready = false;
    OneWaveRouteScratchSlot slots[es_internal::kEsMaxStreams];
};

static std::mutex s_1wave_route_mu;
static OneWaveRouteScratchPool s_1wave_route_pools[es_internal::kEsMaxDevices];

static void onewave_route_on_unpin(int dev, cudaStream_t s) {
    if (dev < 0 || dev >= es_internal::kEsMaxDevices) return;
    std::lock_guard<std::mutex> lock(s_1wave_route_mu);
    OneWaveRouteScratchPool& pool = s_1wave_route_pools[dev];
    if (!pool.ready) return;
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (pool.slots[i].assigned && pool.slots[i].stream == s) {
            pool.slots[i].pinned_by_graph = false;
        }
    }
}

static void onewave_route_on_release(int cur_dev, cudaStream_t s) {
    int32_t act[es_internal::kEsMaxDevices] = {};
    for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        act[dev] = es_internal::es_dev_active_captured_graphs(dev);
    }
    std::lock_guard<std::mutex> lock(s_1wave_route_mu);
    for (int dev = 0; dev < es_internal::kEsMaxDevices; ++dev) {
        if (s != nullptr && cur_dev >= 0 && dev != cur_dev) continue;
        OneWaveRouteScratchPool& pool = s_1wave_route_pools[dev];
        if (!pool.ready) continue;
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            if (pool.slots[i].assigned && pool.slots[i].stream == s) {
                if (pool.slots[i].pinned_by_graph || act[dev] > 0) continue;
                pool.slots[i].assigned = false;
                pool.slots[i].stream = nullptr;
            }
        }
    }
}

static OneWaveRouteScratch* get_1wave_route_scratch(cudaStream_t stream) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= es_internal::kEsMaxDevices) {
        (void)cudaGetLastError();
        return nullptr;
    }
    bool capturing = false;
    if (!es_internal::es_stream_capture_query(stream, &capturing)) return nullptr;
    es_internal::es_register_stream_graph_unpin_cb(&onewave_route_on_unpin);
    es_internal::es_register_stream_release_cb(&onewave_route_on_release);
    std::lock_guard<std::mutex> lock(s_1wave_route_mu);
    OneWaveRouteScratchPool& pool = s_1wave_route_pools[dev];
    if (!pool.ready) {
        if (capturing) {
            fprintf(stderr, "[moe_1wave_route] refusing route scratch prewarm during capture (dev=%d)\n", dev);
            return nullptr;
        }
        for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
            if (cudaMalloc(reinterpret_cast<void**>(&pool.slots[i].ptr),
                           sizeof(OneWaveRouteScratch)) != cudaSuccess || pool.slots[i].ptr == nullptr) {
                fprintf(stderr, "[moe_1wave_route] cudaMalloc(%zu) failed on dev=%d: %s\n",
                        sizeof(OneWaveRouteScratch), dev, cudaGetErrorString(cudaGetLastError()));
                for (int j = 0; j < i; ++j) {
                    (void)cudaFree(pool.slots[j].ptr);
                    pool.slots[j].ptr = nullptr;
                }
                return nullptr;
            }
            if (cudaMemset(pool.slots[i].ptr, 0, sizeof(OneWaveRouteScratch)) != cudaSuccess) {
                fprintf(stderr, "[moe_1wave_route] cudaMemset failed on dev=%d: %s\n",
                        dev, cudaGetErrorString(cudaGetLastError()));
                for (int j = 0; j <= i; ++j) {
                    (void)cudaFree(pool.slots[j].ptr);
                    pool.slots[j].ptr = nullptr;
                }
                return nullptr;
            }
        }
        if (cudaDeviceSynchronize() != cudaSuccess) {
            fprintf(stderr, "[moe_1wave_route] prewarm cudaDeviceSynchronize failed on dev=%d: %s\n",
                    dev, cudaGetErrorString(cudaGetLastError()));
            for (int j = 0; j < es_internal::kEsMaxStreams; ++j) {
                (void)cudaFree(pool.slots[j].ptr);
                pool.slots[j].ptr = nullptr;
            }
            return nullptr;
        }
        pool.ready = true;
    }
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (pool.slots[i].assigned && pool.slots[i].stream == stream) {
            if (capturing) pool.slots[i].pinned_by_graph = true;
            return pool.slots[i].ptr;
        }
    }
    for (int i = 0; i < es_internal::kEsMaxStreams; ++i) {
        if (!pool.slots[i].assigned) {
            pool.slots[i].assigned = true;
            pool.slots[i].pinned_by_graph = capturing;
            pool.slots[i].stream = stream;
            return pool.slots[i].ptr;
        }
    }
    fprintf(stderr, "[moe_1wave_route] no free scratch slot for stream %p (dev=%d)\n",
            static_cast<void*>(stream), dev);
    return nullptr;
}

// 1-wave fused router GEMV + last-arriver TopK for hidden_dim in {2048, 2560}, num_experts == 512, has_shared == 1, rows == 1.
// 128 CTAs * 4 experts/CTA = 512 (CTA 127 also computes the 513th shared gate), (HIDDEN_DIM/512) warps/CTA * 2 steps * 32 lanes = HIDDEN_DIM/8 uint4.
template <int HIDDEN_DIM, int MAX_R, bool NORM_TOPK, bool HAS_PRUNE>
__global__ __launch_bounds__(HIDDEN_DIM / 16) void moe_router_gemv_1wave_f16_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    int32_t rows,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    float conf_prune_thresh,
    int32_t lda_enabled,
    OneWaveRouteScratch* __restrict__ ws)
{
    constexpr int NUM_WARPS = HIDDEN_DIM / 512;
    constexpr int VEC_K = HIDDEN_DIM / 8;
    __shared__ float smem[NUM_WARPS][5][MAX_R];
    __shared__ uint64_t sh_cands[32];
    __shared__ uint32_t sh_wthresh[4];
    __shared__ int sh_wcnt[4];
    __shared__ uint64_t sh_wbest[4];
    __shared__ float sh_wsum[4];
    __shared__ float sh_max_l;
    __shared__ int sh_is_last;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e_base = (int)blockIdx.x * 4;
    const bool has_sg = (blockIdx.x == 127u);
    const int c0 = warp * 64 + lane;
    const int c1 = c0 + 32;

    const uint4* w0 = reinterpret_cast<const uint4*>(gate_w_f16 + (int64_t)e_base * HIDDEN_DIM);
    const uint4* w1 = reinterpret_cast<const uint4*>(gate_w_f16 + (int64_t)(e_base + 1) * HIDDEN_DIM);
    const uint4* w2 = reinterpret_cast<const uint4*>(gate_w_f16 + (int64_t)(e_base + 2) * HIDDEN_DIM);
    const uint4* w3 = reinterpret_cast<const uint4*>(gate_w_f16 + (int64_t)(e_base + 3) * HIDDEN_DIM);
    const uint4* w_sg = has_sg ? reinterpret_cast<const uint4*>(shared_gate_w_f16) : nullptr;

    // Preload K-step 0 weights before PDL wait.
    const uint4 wv0_0 = __ldcs(w0 + c0);
    const uint4 wv1_0 = __ldcs(w1 + c0);
    const uint4 wv2_0 = __ldcs(w2 + c0);
    const uint4 wv3_0 = __ldcs(w3 + c0);
    const uint4 wv_sg_0 = has_sg ? __ldcs(w_sg + c0) : make_uint4(0u, 0u, 0u, 0u);

    es_internal::es_pdl_wait();

    // Prefetch K-step 1 weights while computing K-step 0.
    const uint4 wv0_1 = __ldcs(w0 + c1);
    const uint4 wv1_1 = __ldcs(w1 + c1);
    const uint4 wv2_1 = __ldcs(w2 + c1);
    const uint4 wv3_1 = __ldcs(w3 + c1);
    const uint4 wv_sg_1 = has_sg ? __ldcs(w_sg + c1) : make_uint4(0u, 0u, 0u, 0u);

    const uint4* h4 = reinterpret_cast<const uint4*>(hidden_f16);

    float acc0[MAX_R];
    float acc1[MAX_R];
    float acc2[MAX_R];
    float acc3[MAX_R];
    float acc_sg[MAX_R];
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        acc0[r] = 0.0f;
        acc1[r] = 0.0f;
        acc2[r] = 0.0f;
        acc3[r] = 0.0f;
        acc_sg[r] = 0.0f;
    }

    auto dot8_f32 = [](uint4 hv, uint4 wv, float acc) -> float {
        const float2 h0 = __half22float2(*reinterpret_cast<const half2*>(&hv.x));
        const float2 wf0 = __half22float2(*reinterpret_cast<const half2*>(&wv.x));
        const float2 h1 = __half22float2(*reinterpret_cast<const half2*>(&hv.y));
        const float2 wf1 = __half22float2(*reinterpret_cast<const half2*>(&wv.y));
        const float2 h2 = __half22float2(*reinterpret_cast<const half2*>(&hv.z));
        const float2 wf2 = __half22float2(*reinterpret_cast<const half2*>(&wv.z));
        const float2 h3 = __half22float2(*reinterpret_cast<const half2*>(&hv.w));
        const float2 wf3 = __half22float2(*reinterpret_cast<const half2*>(&wv.w));
        acc = fmaf(h0.x, wf0.x, fmaf(h0.y, wf0.y, acc));
        acc = fmaf(h1.x, wf1.x, fmaf(h1.y, wf1.y, acc));
        acc = fmaf(h2.x, wf2.x, fmaf(h2.y, wf2.y, acc));
        acc = fmaf(h3.x, wf3.x, fmaf(h3.y, wf3.y, acc));
        return acc;
    };

    // K-step 0
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        if (r < rows) {
            const uint4 hv = h4[r * VEC_K + c0];
            acc0[r] = dot8_f32(hv, wv0_0, acc0[r]);
            acc1[r] = dot8_f32(hv, wv1_0, acc1[r]);
            acc2[r] = dot8_f32(hv, wv2_0, acc2[r]);
            acc3[r] = dot8_f32(hv, wv3_0, acc3[r]);
            if (has_sg) {
                acc_sg[r] = dot8_f32(hv, wv_sg_0, acc_sg[r]);
            }
        }
    }

    // K-step 1
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        if (r < rows) {
            const uint4 hv = h4[r * VEC_K + c1];
            acc0[r] = dot8_f32(hv, wv0_1, acc0[r]);
            acc1[r] = dot8_f32(hv, wv1_1, acc1[r]);
            acc2[r] = dot8_f32(hv, wv2_1, acc2[r]);
            acc3[r] = dot8_f32(hv, wv3_1, acc3[r]);
            if (has_sg) {
                acc_sg[r] = dot8_f32(hv, wv_sg_1, acc_sg[r]);
            }
        }
    }

    // 5-step warp reduction -> lane 0 writes SMEM[warp][e_local][r].
    #pragma unroll
    for (int r = 0; r < MAX_R; ++r) {
        if (r < rows) {
            float v0 = acc0[r];
            float v1 = acc1[r];
            float v2 = acc2[r];
            float v3 = acc3[r];
            float v_sg = acc_sg[r];
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                v0 += __shfl_xor_sync(0xFFFFFFFFu, v0, m);
                v1 += __shfl_xor_sync(0xFFFFFFFFu, v1, m);
                v2 += __shfl_xor_sync(0xFFFFFFFFu, v2, m);
                v3 += __shfl_xor_sync(0xFFFFFFFFu, v3, m);
                if (has_sg) {
                    v_sg += __shfl_xor_sync(0xFFFFFFFFu, v_sg, m);
                }
            }
            if (lane == 0) {
                smem[warp][0][r] = v0;
                smem[warp][1][r] = v1;
                smem[warp][2][r] = v2;
                smem[warp][3][r] = v3;
                if (has_sg) {
                    smem[warp][4][r] = v_sg;
                }
            }
        }
    }

    __syncthreads();

    if (warp == 0) {
        const int n_out = has_sg ? 5 : 4;
        if (lane < n_out * MAX_R) {
            const int e_local = lane / MAX_R;
            const int r = lane % MAX_R;
            if (r < rows) {
                float sum = smem[0][e_local][r];
                #pragma unroll
                for (int w = 1; w < NUM_WARPS; ++w) {
                    sum += smem[w][e_local][r];
                }
                ws->logits[r * kTfRouteStride + (e_base + e_local)] = sum;
            }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
            __threadfence();
#endif
        }
    }
    // CTA barrier ensures all warp-0 lanes' ws->logits writes happen-before the GPU-scope release atomic.
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned int prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                     : "=r"(prev) : "l"(&ws->done[0]), "r"(1u) : "memory");
#else
        __threadfence();
        unsigned int prev = atomicAdd(&ws->done[0], 1u);
#endif
        sh_is_last = (prev + 1u == gridDim.x) ? 1 : 0;
    }
    __syncthreads();
    if (!sh_is_last) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    // Last-arriver CTA: 4-warp (128-thread) parallel TopK + softmax + shared-gate sigmoid.
    const int r = 0;
    const float* row_logits = ws->logits + (int64_t)r * kTfRouteStride;
    const float4* p4 = reinterpret_cast<const float4*>(row_logits);
    int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
    float* wts_out = out_weights + (int64_t)r * out_stride;

    float sg_val = 0.0f;
    if (warp == 0 && lane == 0) {
        const float sg_dot = __ldcg(&row_logits[512]);
        sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
    }

    const bool active = (warp < 4);
    float vals[4];
    uint32_t alive_mask = 0xFu;
    float lane_best_v = -INFINITY;
    int lane_best_slot = -1;
    int lane_best_e = -1;
    uint64_t lane_best_key = 0ull;

    if (active) {
        const int base_e = tid * 4;
        const float4 v4 = __ldcg(&p4[tid]);
        vals[0] = isnan(v4.x) ? -INFINITY : v4.x;
        vals[1] = isnan(v4.y) ? -INFINITY : v4.y;
        vals[2] = isnan(v4.z) ? -INFINITY : v4.z;
        vals[3] = isnan(v4.w) ? -INFINITY : v4.w;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int e = base_e + s;
            if (lane_best_slot < 0 || vals[s] > lane_best_v || (vals[s] == lane_best_v && e < lane_best_e)) {
                lane_best_v = vals[s];
                lane_best_slot = s;
                lane_best_e = e;
            }
        }
        lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
    }

    float max_l = -INFINITY;
    int my_id = -1;
    float my_val = -INFINITY;
    bool used_bitonic = false;

    if (top_k <= 32) {
        if (active) {
            uint32_t sm = (lane_best_slot >= 0) ? (uint32_t)(lane_best_key >> 16) : 0u;
            #pragma unroll
            for (int bk = 2; bk <= 32; bk <<= 1) {
                const bool asc = (lane & bk) != 0;
                #pragma unroll
                for (int bj = bk >> 1; bj > 0; bj >>= 1) {
                    const uint32_t o = __shfl_xor_sync(0xFFFFFFFFu, sm, bj);
                    const bool take_max = (((lane & bj) == 0) != asc);
                    sm = take_max ? ((sm > o) ? sm : o) : ((sm < o) ? sm : o);
                }
            }
            const uint32_t w_thresh = __shfl_sync(0xFFFFFFFFu, sm, top_k - 1);
            if (lane == 0) {
                sh_wthresh[warp] = w_thresh;
            }
        }
        __syncthreads();

        uint32_t thresh = sh_wthresh[0];
        if (sh_wthresh[1] > thresh) thresh = sh_wthresh[1];
        if (sh_wthresh[2] > thresh) thresh = sh_wthresh[2];
        if (sh_wthresh[3] > thresh) thresh = sh_wthresh[3];

        if (active) {
            int w_cnt = 0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, moe_f32_to_ordered_u32(vals[i]) >= thresh);
                w_cnt += __popc(mask);
            }
            if (lane == 0) {
                sh_wcnt[warp] = w_cnt;
            }
        }
        __syncthreads();

        const int total_cands = sh_wcnt[0] + sh_wcnt[1] + sh_wcnt[2] + sh_wcnt[3];
        if (total_cands <= 32 && total_cands >= top_k) {
            if (active) {
                int w_off = 0;
                for (int w = 0; w < warp; ++w) {
                    w_off += sh_wcnt[w];
                }
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const bool hit = (moe_f32_to_ordered_u32(vals[i]) >= thresh);
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                    if (mask) {
                        if (hit) {
                            const int pos = w_off + __popc(mask & ((1u << lane) - 1u));
                            sh_cands[pos] = moe_pack_key(vals[i], tid * 4 + i);
                        }
                        w_off += __popc(mask);
                    }
                }
            }
            __syncthreads();

            if (warp == 0) {
                uint64_t v = (lane < total_cands) ? sh_cands[lane] : 0ull;
                #pragma unroll
                for (int bk = 2; bk <= 32; bk <<= 1) {
                    const bool asc = (lane & bk) != 0;
                    #pragma unroll
                    for (int bj = bk >> 1; bj > 0; bj >>= 1) {
                        const uint64_t o = __shfl_xor_sync(0xFFFFFFFFu, v, bj);
                        const bool take_max = (((lane & bj) == 0) != asc);
                        v = take_max ? ((v > o) ? v : o) : ((v < o) ? v : o);
                    }
                }
                const uint64_t top0 = __shfl_sync(0xFFFFFFFFu, v, 0);
                max_l = (top0 != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(top0 >> 16)) : -FLT_MAX;
                if (lane == 0) {
                    sh_max_l = max_l;
                }
                if (lane < top_k && v != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(v >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(v & 0xFFFFu));
                }
            }
            used_bitonic = true;
        }
    }

    if (!used_bitonic) {
        for (int k = 0; k < top_k; ++k) {
            if (active) {
                uint64_t best = lane_best_key;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    const uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, m);
                    best = (other > best) ? other : best;
                }
                if (lane == 0) {
                    sh_wbest[warp] = best;
                }
            }
            __syncthreads();

            uint64_t gbest = sh_wbest[0];
            if (sh_wbest[1] > gbest) gbest = sh_wbest[1];
            if (sh_wbest[2] > gbest) gbest = sh_wbest[2];
            if (sh_wbest[3] > gbest) gbest = sh_wbest[3];

            if (warp == 0) {
                if (k == 0) {
                    max_l = (gbest != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(gbest >> 16)) : -FLT_MAX;
                    if (lane == 0) {
                        sh_max_l = max_l;
                    }
                }
                if (lane == k && gbest != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(gbest >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(gbest & 0xFFFFu));
                }
            }
            if (active && lane_best_key == gbest && lane_best_slot >= 0) {
                alive_mask &= ~(1u << lane_best_slot);
                if (k + 1 < top_k) {
                    lane_best_v = -FLT_MAX;
                    lane_best_slot = -1;
                    lane_best_e = -1;
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) {
                        if ((alive_mask >> i) & 1u) {
                            const int e = tid * 4 + i;
                            const float v = vals[i];
                            if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && e < lane_best_e)) {
                                lane_best_v = v;
                                lane_best_slot = i;
                                lane_best_e = e;
                            }
                        }
                    }
                    lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
                }
            }
            __syncthreads();
        }
    }

    if constexpr (!NORM_TOPK) {
        __syncthreads();
        if (active) {
            const float ml = sh_max_l;
            float lsum = moe_ex2_approx((vals[0] - ml) * MOE_LOG2E)
                       + moe_ex2_approx((vals[1] - ml) * MOE_LOG2E)
                       + moe_ex2_approx((vals[2] - ml) * MOE_LOG2E)
                       + moe_ex2_approx((vals[3] - ml) * MOE_LOG2E);
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            if (lane == 0) {
                sh_wsum[warp] = lsum;
            }
        }
        __syncthreads();
    }

    if (warp == 0) {
        const float my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
        float sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
        }

        float denom = sum_e;
        if constexpr (!NORM_TOPK) {
            denom = (sh_wsum[0] + sh_wsum[1]) + (sh_wsum[2] + sh_wsum[3]);
        }

        const float inv_sum = __fdividef(1.0f, denom + 1e-20f);
        const float my_w = (lane < top_k && my_id >= 0) ? (my_ev * inv_sum) : 0.0f;

        if constexpr (HAS_PRUNE) {
            float tot_w = my_w;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                tot_w += __shfl_xor_sync(0xFFFFFFFFu, tot_w, m);
            }
            if (lane < top_k) {
                ids_out[lane] = my_id;
                wts_out[lane] = my_w;
            }
            __syncwarp();
            if (lane == 0) {
                moe_apply_conf_prune(ids_out, wts_out, top_k, tot_w, conf_prune_thresh, lda_enabled);
            }
        } else {
            if (lane < top_k) {
                ids_out[lane] = my_id;
                wts_out[lane] = my_w;
            }
        }

        if (lane == 0) {
            if (out_shared_gate != nullptr) {
                out_shared_gate[r] = sg_val;
            }
            if (append_shared) {
                ids_out[top_k] = 512;
                wts_out[top_k] = sg_val;
            }
            atomicExch(&ws->done[0], 0u);
        }
    }
    __syncthreads();
    es_internal::es_pdl_trigger_block();
}

}  // namespace

namespace es_internal_moe_route {

es_status_t launch_moe_route_1wave(
    const void* hidden_f16, const void* gate_w_f16, const void* shared_gate_w_f16,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t top_k, int32_t out_stride,
    int32_t append_shared, int32_t norm_topk_prob, float conf_prune_thresh,
    int32_t lda_enabled, cudaStream_t cu_stream)
{
    const half* sg_w = (const half*)shared_gate_w_f16;
    OneWaveRouteScratch* ws = get_1wave_route_scratch(cu_stream);
    if (!ws) return ES_ERR_CUDA;
    const bool has_prune = (conf_prune_thresh > 0.0f && conf_prune_thresh < 1.0f && top_k > 2);
    const unsigned int block_threads = (unsigned int)(hidden_dim / 16);
    auto launch_1wave_fused = [&](auto kfn) {
        return es_internal::launch_kernel_pdl(
            kfn, dim3(128u, 1u, 1u), dim3(block_threads, 1u, 1u), 0, cu_stream,
            (const half*)hidden_f16, (const half*)gate_w_f16, sg_w,
            out_expert_ids, out_weights, out_shared_gate,
            rows, top_k, out_stride, append_shared, conf_prune_thresh, lda_enabled, ws);
    };
    cudaError_t err;
    if (hidden_dim == 2048) {
        err = norm_topk_prob
            ? (has_prune ? launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2048, 1, true, true>)
                         : launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2048, 1, true, false>))
            : (has_prune ? launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2048, 1, false, true>)
                         : launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2048, 1, false, false>));
    } else {
        err = norm_topk_prob
            ? (has_prune ? launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2560, 1, true, true>)
                         : launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2560, 1, true, false>))
            : (has_prune ? launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2560, 1, false, true>)
                         : launch_1wave_fused(moe_router_gemv_1wave_f16_kernel<2560, 1, false, false>));
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // namespace es_internal_moe_route

namespace es_internal {

void release_moe_route_decode_stream(cudaStream_t s) {
    if (!s) return;
    int cur_dev = -1;
    const bool have_dev = es_internal::es_pin_cur_device(cur_dev);
    onewave_route_on_release(have_dev ? cur_dev : -1, s);
}

}  // namespace es_internal
