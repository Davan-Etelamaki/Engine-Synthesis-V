// Tensor-core fused and split-K=4/5 MoE router top-k kernels.

#include "moe_route_internal.cuh"
#include "common/es_stream_scratch.cuh"
#include <mutex>

using namespace es_internal_moe_route;

namespace {

static float* tf_route_get_logits_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_ret, s_mu, nullptr, 0u, (size_t)(8 * kTfRouteStride), false, stream);
}

static float* tf_route_get_partials_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<float>(
        s_slots, s_ret, s_mu, nullptr, 0u, (size_t)(5 * 8 * kTfRouteStride), false, stream);
}

static unsigned int* tf_route_get_done_stream(cudaStream_t stream) {
    static std::mutex s_mu;
    static es_internal::EsStreamBufSlot s_slots[es_internal::kEsMaxDevices][es_internal::kEsMaxStreams];
    static es_internal::EsRetiredBuf* s_ret[es_internal::kEsMaxDevices] = {};
    return es_internal::es_get_stream_buf_slot<unsigned int>(
        s_slots, s_ret, s_mu, nullptr, 0u, 1u, true, stream);
}

// Lane 56B: Single-kernel fused FP16 Tensor Core router + 1-warp-per-row parallel TopK (sm_90+ / sm_120a).
// Geometry: MT=8, EB=8, grid=(1, ceil((num_experts + has_shared) / 8), 1), block=256 (8 warps).
// Preloads W tile 0 (KC=512) via cp.async.cg before es_pdl_wait(), pipelines K-tiles in SMEM,
// writes FP32 logits to per-stream scratch route_logits[8 * kTfRouteStride], and runs
// 8-warp parallel TopK + softmax + optional prune + shared gate sigmoid on the last arriving CTA.
__device__ __forceinline__ void tf_cp_async_16z(void* smem_ptr, const void* gmem_ptr, bool pred) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    int src_size = pred ? 16 : 0;
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
        :: "r"(smem_addr), "l"(gmem_ptr), "r"(src_size) : "memory");
#else
    if (pred) {
        *reinterpret_cast<uint4*>(smem_ptr) = *reinterpret_cast<const uint4*>(gmem_ptr);
    } else {
        *reinterpret_cast<uint4*>(smem_ptr) = make_uint4(0u, 0u, 0u, 0u);
    }
#endif
}

__device__ __forceinline__ void tf_cp_async_commit() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

template <int N>
__device__ __forceinline__ void tf_cp_async_wait() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
#endif
}

__device__ __forceinline__ void tf_ldmatrix_x2(uint32_t (&r)[2], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x2.m8n8.shared.b16 {%0, %1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1]) : "r"(addr));
#else
    r[0] = 0u;
    r[1] = 0u;
#endif
}

__device__ __forceinline__ void tf_ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
#else
    r[0] = r[1] = r[2] = r[3] = 0u;
#endif
}

__device__ __forceinline__ void tf_mma_m16n8k16_f16(
    float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
#else
    (void)d;
    (void)a;
    (void)b0;
    (void)b1;
#endif
}

__device__ __forceinline__ float4 tf_ld_cg_f4(const float* p) {
    float4 r;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w) : "l"(p) : "memory");
    return r;
}

template <bool NORM_TOPK, bool HAS_PRUNE>
__global__ __launch_bounds__(256, 4) void moe_router_tf_v2_fused_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    unsigned int* __restrict__ done_counter,
    float* __restrict__ route_logits,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    constexpr int KC = 512;
    constexpr int MT = 8;
    constexpr int EB = 8;
    constexpr int PF = 4;
    constexpr int NT = 256;
    constexpr int LD_K = KC + 8;  // 520 halfs = 1040B (16B aligned, bank-conflict-free)

    __shared__ __align__(16) half ws[2][EB * LD_K];
    __shared__ __align__(16) half xs[MT * LD_K];
    __shared__ unsigned int sh_last;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int e0 = (int)blockIdx.y * EB;
    const int total_e = num_experts + (has_shared ? 1 : 0);
    const int chunks = (hidden_dim + KC - 1) / KC;

    auto issue_w_tile = [&](int buf, int k0) {
        if (k0 + KC <= hidden_dim) {
            constexpr int KN = KC / 8;  // 64
            #pragma unroll
            for (int v = tid; v < EB * KN; v += NT) {
                const int i = v >> 6;
                const int k_loc = (v & 63) << 3;
                const int r = e0 + i;
                const bool is_exp = (r < num_experts);
                const bool is_sh = (!is_exp && r == num_experts && has_shared && shared_gate_w_f16 != nullptr);
                const half* src = is_exp ? (gate_w_f16 + (int64_t)r * hidden_dim + k0 + k_loc)
                                : is_sh  ? (shared_gate_w_f16 + k0 + k_loc)
                                         : gate_w_f16;
                tf_cp_async_16z(&ws[buf][i * LD_K + k_loc], src, is_exp || is_sh);
            }
        } else {
            const int kn = (hidden_dim - k0) >> 3;
            for (int v = tid; v < EB * kn; v += NT) {
                const int i = v / kn;
                const int k_loc = (v - i * kn) << 3;
                const int r = e0 + i;
                const bool is_exp = (r < num_experts);
                const bool is_sh = (!is_exp && r == num_experts && has_shared && shared_gate_w_f16 != nullptr);
                const half* src = is_exp ? (gate_w_f16 + (int64_t)r * hidden_dim + k0 + k_loc)
                                : is_sh  ? (shared_gate_w_f16 + k0 + k_loc)
                                         : gate_w_f16;
                tf_cp_async_16z(&ws[buf][i * LD_K + k_loc], src, is_exp || is_sh);
            }
        }
        tf_cp_async_commit();
    };

    // Preload W tile 0 before es_pdl_wait() to overlap router weight load with gr_mix.
    issue_w_tile(0, 0);

    es_internal::es_pdl_wait();

    const half* Xp = hidden_f16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" : "+l"(Xp) :: "memory");
#endif

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int a_row_idx = (lane & 15) < rows ? (lane & 15) : (rows - 1);
    const half* arow_base = xs + a_row_idx * LD_K + ((lane >> 4) << 3);
    const int b_row_off = (lane & 7) * LD_K + (((lane >> 3) & 1) << 3);

    for (int c = 0; c < chunks; ++c) {
        const int k0 = c * KC;
        const int k_rem = hidden_dim - k0;
        const int k_tile = (k_rem < KC) ? k_rem : KC;
        const int kn = k_tile >> 3;

        // Stage X[0..rows-1] for tile c into xs.
        if (k_tile == KC) {
            constexpr int KN = KC / 8;  // 64
            for (int v = tid; v < rows * KN; v += NT) {
                const int r = v >> 6;
                const int k_loc = (v & 63) << 3;
                tf_cp_async_16z(&xs[r * LD_K + k_loc], Xp + (int64_t)r * hidden_dim + k0 + k_loc, true);
            }
        } else {
            for (int v = tid; v < rows * kn; v += NT) {
                const int r = v / kn;
                const int k_loc = (v - r * kn) << 3;
                tf_cp_async_16z(&xs[r * LD_K + k_loc], Xp + (int64_t)r * hidden_dim + k0 + k_loc, true);
            }
        }
        tf_cp_async_commit();

        if (c + 1 < chunks) {
            issue_w_tile((c + 1) & 1, k0 + KC);
            tf_cp_async_wait<1>();
        } else {
            tf_cp_async_wait<0>();
        }
        __syncthreads();

        const half* brow_base = ws[c & 1] + b_row_off;
        const int steps = k_tile >> 4;
        const int k_warp = warp * PF;
        if (steps == KC / 16) {
            uint32_t b[PF][2], a[PF][4];
            #pragma unroll
            for (int j = 0; j < PF; ++j) {
                tf_ldmatrix_x2(b[j], brow_base + (k_warp + j) * 16);
                tf_ldmatrix_x4(a[j], arow_base + (k_warp + j) * 16);
            }
            #pragma unroll
            for (int j = 0; j < PF; ++j) {
                tf_mma_m16n8k16_f16(acc, a[j], b[j][0], b[j][1]);
            }
        } else {
            const int kk_end = (k_warp + PF < steps) ? (k_warp + PF) : steps;
            for (int kk = k_warp; kk < kk_end; ++kk) {
                uint32_t b[2], a[4];
                tf_ldmatrix_x2(b, brow_base + kk * 16);
                tf_ldmatrix_x4(a, arow_base + kk * 16);
                tf_mma_m16n8k16_f16(acc, a, b[0], b[1]);
            }
        }

        if (c + 1 < chunks) {
            __syncthreads();
        }
    }

    // Overlay dead ws[chunks & 1] (8,320 B, 16B aligned) with 2,048 B [8 warps][8x8] FP32 reduction buffer.
    float2* sh_red2 = reinterpret_cast<float2*>(ws[chunks & 1]);
    sh_red2[tid] = make_float2(acc[0], acc[1]);
    __syncthreads();

    if (warp == 0) {
        float s0 = acc[0];
        float s1 = acc[1];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float2 p = sh_red2[w * 32 + lane];
            s0 += p.x;
            s1 += p.y;
        }
        const int g = lane >> 2;
        const int t = lane & 3;
        const int e = e0 + 2 * t;
        if (g < rows) {
            float* dst = route_logits + g * kTfRouteStride;
            if (e < total_e) dst[e] = s0;
            if (e + 1 < total_e) dst[e + 1] = s1;
        }
    }

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
    if (warp == 0) {
        __threadfence();
    }
#endif
    __syncthreads();
    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned int prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                     : "=r"(prev) : "l"(&done_counter[0]), "r"(1u) : "memory");
#else
        __threadfence();
        unsigned int prev = atomicAdd(&done_counter[0], 1u);
#endif
        bool is_last = (prev + 1u == gridDim.y);
        if (is_last) atomicExch(&done_counter[0], 0u);
        sh_last = is_last ? 1u : 0u;
    }
    __syncthreads();

    if (!sh_last) {
        es_internal::es_pdl_trigger();
        return;
    }

    // Last CTA: all 8 warps execute 1-warp-per-row parallel TopK + softmax + optional prune + shared gate.
    if (warp < rows) {
        const int r = warp;
        const float* row_logits = route_logits + r * kTfRouteStride;
        int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
        float* wts_out = out_weights + (int64_t)r * out_stride;

        float sg_val = 0.0f;
        if (lane == 0 && has_shared) {
            float sg_dot = __ldcg(row_logits + num_experts);
            sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
        }

        float vals[16];
        uint32_t alive_mask = 0u;
        float lane_best_v = -FLT_MAX;
        int lane_best_slot = -1;
        int lane_best_e = -1;
        const bool use_vec4 = ((num_experts & 3) == 0);
        const int n4 = num_experts >> 2;

        if (use_vec4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v_idx = j * 32 + lane;
                if (v_idx < n4) {
                    int base_e = v_idx << 2;
                    float4 v4 = tf_ld_cg_f4(row_logits + base_e);
                    float vv[4] = {
                        isnan(v4.x) ? -FLT_MAX : v4.x,
                        isnan(v4.y) ? -FLT_MAX : v4.y,
                        isnan(v4.z) ? -FLT_MAX : v4.z,
                        isnan(v4.w) ? -FLT_MAX : v4.w
                    };
                    alive_mask |= (0xFu << (j * 4));
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int slot = j * 4 + s;
                        int e = base_e + s;
                        vals[slot] = vv[s];
                        if (lane_best_slot < 0 || vv[s] > lane_best_v || (vv[s] == lane_best_v && e < lane_best_e)) {
                            lane_best_v = vv[s];
                            lane_best_slot = slot;
                            lane_best_e = e;
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + i * 32;
                if (e < num_experts) {
                    float v = __ldcg(row_logits + e);
                    if (isnan(v)) v = -FLT_MAX;
                    vals[i] = v;
                    alive_mask |= (1u << i);
                    if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && e < lane_best_e)) {
                        lane_best_v = v;
                        lane_best_slot = i;
                        lane_best_e = e;
                    }
                }
            }
        }

        float max_l = -FLT_MAX;
        int my_id = -1;
        float my_val = -FLT_MAX;
        uint64_t lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;

        bool used_bitonic = false;
        if (top_k <= 32) {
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
            const uint32_t thresh = __shfl_sync(0xFFFFFFFFu, sm, top_k - 1);
            uint64_t* sh_cands = reinterpret_cast<uint64_t*>(ws) + warp * 32;
            int total_cands = 0;
            bool overflow = false;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const bool alive = ((alive_mask >> i) & 1u) != 0u;
                const uint32_t ord = alive ? moe_f32_to_ordered_u32(vals[i]) : 0u;
                const bool hit = alive && (ord >= thresh);
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                if (mask) {
                    const int cnt = __popc(mask);
                    if (total_cands + cnt > 32) {
                        overflow = true;
                        break;
                    }
                    if (hit) {
                        const int e = use_vec4 ? (((i >> 2) * 32 + lane) * 4 + (i & 3)) : (lane + i * 32);
                        const int pos = total_cands + __popc(mask & ((1u << lane) - 1u));
                        sh_cands[pos] = moe_pack_key(vals[i], e);
                    }
                    total_cands += cnt;
                }
            }
            if (!overflow && total_cands >= top_k) {
                __syncwarp();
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
                if (lane < top_k && v != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(v >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(v & 0xFFFFu));
                }
                used_bitonic = true;
            }
        }
        if (!used_bitonic) {
            for (int k = 0; k < top_k; ++k) {
                uint64_t best = lane_best_key;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, m);
                    best = (other > best) ? other : best;
                }
                if (k == 0) {
                    max_l = (best != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(best >> 16)) : -FLT_MAX;
                }
                if (lane == k && best != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(best >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(best & 0xFFFFu));
                }
                if (lane_best_key == best && lane_best_slot >= 0) {
                    alive_mask &= ~(1u << lane_best_slot);
                    if (k + 1 < top_k) {
                        lane_best_v = -FLT_MAX;
                        lane_best_slot = -1;
                        lane_best_e = -1;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if ((alive_mask >> i) & 1u) {
                                int e = use_vec4 ? (((i >> 2) * 32 + lane) * 4 + (i & 3)) : (lane + i * 32);
                                float v = vals[i];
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
            }
        }

        float my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
        float sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
        }

        float denom = sum_e;
        if constexpr (!NORM_TOPK) {
            float lsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if ((alive_mask >> i) & 1u) {
                    lsum += moe_ex2_approx((vals[i] - max_l) * MOE_LOG2E);
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            denom = used_bitonic ? lsum : (lsum + sum_e);
        }

        float inv_sum = __fdividef(1.0f, denom + 1e-20f);
        float my_w = (lane < top_k && my_id >= 0) ? (my_ev * inv_sum) : 0.0f;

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
            if (has_shared && out_shared_gate != nullptr) {
                out_shared_gate[r] = sg_val;
            }
            if (append_shared) {
                if (has_shared) {
                    ids_out[top_k] = num_experts;
                    wts_out[top_k] = sg_val;
                } else {
                    ids_out[top_k] = -1;
                    wts_out[top_k] = 0.0f;
                }
            }
        }
    }

    es_internal::es_pdl_trigger();
}

template <int SPLIT_K, bool NORM_TOPK, bool HAS_PRUNE>
__global__ __launch_bounds__(256, 4) void moe_router_tf_v2_splitk5_fused_kernel(
    const half* __restrict__ hidden_f16,
    const half* __restrict__ gate_w_f16,
    const half* __restrict__ shared_gate_w_f16,
    int32_t* __restrict__ out_expert_ids,
    float* __restrict__ out_weights,
    float* __restrict__ out_shared_gate,
    unsigned int* __restrict__ done_counter,
    float* __restrict__ route_partials,
    int32_t rows,
    int32_t hidden_dim,
    int32_t num_experts,
    int32_t top_k,
    int32_t out_stride,
    int32_t append_shared,
    int32_t has_shared,
    float conf_prune_thresh,
    int32_t lda_enabled)
{
    constexpr int KC = 512;
    constexpr int MT = 8;
    constexpr int EB = 8;
    constexpr int PF = 4;
    constexpr int NT = 256;
    constexpr int LD_K = KC + 8;  // 520 halfs = 1040B (16B aligned, bank-conflict-free)

    __shared__ __align__(16) half ws[EB * LD_K];
    __shared__ __align__(16) half xs[MT * LD_K];
    __shared__ unsigned int sh_last;

    const int tid = (int)threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int sk = (int)blockIdx.x;
    const int k0 = sk * KC;
    const int e0 = (int)blockIdx.y * EB;
    const int total_e = num_experts + (has_shared ? 1 : 0);

    // Preload this CTA's single 8x512 W tile before es_pdl_wait() to overlap with gr_mix.
    {
        constexpr int KN = KC / 8;  // 64
        #pragma unroll
        for (int v = tid; v < EB * KN; v += NT) {
            const int i = v >> 6;
            const int k_loc = (v & 63) << 3;
            const int r = e0 + i;
            const bool is_exp = (r < num_experts);
            const bool is_sh = (!is_exp && r == num_experts && has_shared && shared_gate_w_f16 != nullptr);
            const half* src = is_exp ? (gate_w_f16 + (int64_t)r * hidden_dim + k0 + k_loc)
                            : is_sh  ? (shared_gate_w_f16 + k0 + k_loc)
                                     : gate_w_f16;
            tf_cp_async_16z(&ws[i * LD_K + k_loc], src, is_exp || is_sh);
        }
        tf_cp_async_commit();
    }

    es_internal::es_pdl_wait();

    const half* Xp = hidden_f16;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    asm volatile("" : "+l"(Xp) :: "memory");
#endif

    {
        constexpr int KN = KC / 8;  // 64
        for (int v = tid; v < rows * KN; v += NT) {
            const int r = v >> 6;
            const int k_loc = (v & 63) << 3;
            tf_cp_async_16z(&xs[r * LD_K + k_loc], Xp + (int64_t)r * hidden_dim + k0 + k_loc, true);
        }
        tf_cp_async_commit();
        tf_cp_async_wait<0>();
    }
    __syncthreads();

    float acc0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int a_row_idx = (lane & 15) < rows ? (lane & 15) : (rows - 1);
    const half* arow_base = xs + a_row_idx * LD_K + ((lane >> 4) << 3);
    const half* b0_base = ws + (lane & 7) * LD_K + (((lane >> 3) & 1) << 3);
    const int k_warp = warp * PF;

    uint32_t a[PF][4], b0[PF][2];
    #pragma unroll
    for (int j = 0; j < PF; ++j) {
        tf_ldmatrix_x4(a[j], arow_base + (k_warp + j) * 16);
        tf_ldmatrix_x2(b0[j], b0_base + (k_warp + j) * 16);
    }
    #pragma unroll
    for (int j = 0; j < PF; ++j) {
        tf_mma_m16n8k16_f16(acc0, a[j], b0[j][0], b0[j][1]);
    }

    // Overlay dead ws (8,320 B) with 2,048 B [8 warps][32 lanes] float2 reduction buffer.
    __syncthreads();
    float2* sh_red2 = reinterpret_cast<float2*>(ws);
    sh_red2[tid] = make_float2(acc0[0], acc0[1]);
    __syncthreads();

    if (warp == 0) {
        float s0 = acc0[0], s1 = acc0[1];
        #pragma unroll
        for (int w = 1; w < 8; ++w) {
            float2 p = sh_red2[w * 32 + lane];
            s0 += p.x;
            s1 += p.y;
        }
        const int g = lane >> 2;
        const int t = lane & 3;
        const int e_lo = e0 + 2 * t;
        if (g < rows) {
            float* dst = route_partials + (sk * 8 + g) * kTfRouteStride;
            if (e_lo < total_e) dst[e_lo] = s0;
            if (e_lo + 1 < total_e) dst[e_lo + 1] = s1;
        }
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ < 700
        __threadfence();
#endif
    }
    __syncthreads();

    if (tid == 0) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
        unsigned int prev;
        asm volatile("atom.add.acq_rel.gpu.u32 %0, [%1], %2;\n"
                     : "=r"(prev) : "l"(&done_counter[0]), "r"(1u) : "memory");
#else
        __threadfence();
        unsigned int prev = atomicAdd(&done_counter[0], 1u);
#endif
        sh_last = (prev + 1u == gridDim.x * gridDim.y) ? 1u : 0u;
    }
    __syncthreads();

    if (!sh_last) {
        es_internal::es_pdl_trigger_block();
        return;
    }

    // Last CTA: 2 warps per row for rows <= 4 (all 8 warps active at c=4); 1 warp per row for rows > 4.
    if (rows <= 4) {
        const int r = warp >> 1;
        const int sub_warp = warp & 1;
        const bool active = (r < rows);

        // Overlay dead ws (8,320 B, 16B aligned) with per-row candidate and cross-warp reduction buffers (1,200 B total).
        uint64_t* sh_cands = reinterpret_cast<uint64_t*>(ws);            // [4][32] = 1,024 B
        uint64_t* sh_wbest = sh_cands + 128;                             // [8]     = 64 B
        uint32_t* sh_wthresh = reinterpret_cast<uint32_t*>(sh_wbest + 8);// [8]     = 32 B
        int* sh_wcnt = reinterpret_cast<int*>(sh_wthresh + 8);           // [8]     = 32 B
        float* sh_max_l = reinterpret_cast<float*>(sh_wcnt + 8);         // [4]     = 16 B

        float sg_val = 0.0f;
        float vals[8];
        uint32_t alive_mask = 0u;
        [[maybe_unused]] uint32_t valid_mask = 0u;
        float lane_best_v = -FLT_MAX;
        int lane_best_slot = -1;
        int lane_best_e = -1;
        uint64_t lane_best_key = 0ull;
        const bool use_vec4 = ((num_experts & 3) == 0);
        const int n4 = num_experts >> 2;

        if (active) {
            if (sub_warp == 0 && lane == 0 && has_shared) {
                float sg_dot = route_partials[(0 * 8 + r) * kTfRouteStride + num_experts];
                #pragma unroll
                for (int s = 1; s < SPLIT_K; ++s) {
                    sg_dot += route_partials[(s * 8 + r) * kTfRouteStride + num_experts];
                }
                sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
            }

            if (use_vec4) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int v_idx = (sub_warp * 2 + j) * 32 + lane;
                    if (v_idx < n4) {
                        const int base_e = v_idx << 2;
                        float4 acc = reinterpret_cast<const float4*>(
                            route_partials + (0 * 8 + r) * kTfRouteStride)[v_idx];
                        #pragma unroll
                        for (int s = 1; s < SPLIT_K; ++s) {
                            const float4 a = reinterpret_cast<const float4*>(
                                route_partials + (s * 8 + r) * kTfRouteStride)[v_idx];
                            acc.x += a.x;
                            acc.y += a.y;
                            acc.z += a.z;
                            acc.w += a.w;
                        }
                        const float vv[4] = {
                            isnan(acc.x) ? -FLT_MAX : acc.x,
                            isnan(acc.y) ? -FLT_MAX : acc.y,
                            isnan(acc.z) ? -FLT_MAX : acc.z,
                            isnan(acc.w) ? -FLT_MAX : acc.w
                        };
                        alive_mask |= (0xFu << (j * 4));
                        #pragma unroll
                        for (int s = 0; s < 4; ++s) {
                            const int slot = j * 4 + s;
                            const int e = base_e + s;
                            vals[slot] = vv[s];
                            if (lane_best_slot < 0 || vv[s] > lane_best_v || (vv[s] == lane_best_v && e < lane_best_e)) {
                                lane_best_v = vv[s];
                                lane_best_slot = slot;
                                lane_best_e = e;
                            }
                        }
                    }
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const int e = (sub_warp * 8 + i) * 32 + lane;
                    if (e < num_experts) {
                        float v = route_partials[(0 * 8 + r) * kTfRouteStride + e];
                        #pragma unroll
                        for (int s = 1; s < SPLIT_K; ++s) {
                            v += route_partials[(s * 8 + r) * kTfRouteStride + e];
                        }
                        if (isnan(v)) v = -FLT_MAX;
                        vals[i] = v;
                        alive_mask |= (1u << i);
                        if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && e < lane_best_e)) {
                            lane_best_v = v;
                            lane_best_slot = i;
                            lane_best_e = e;
                        }
                    }
                }
            }
            if constexpr (!NORM_TOPK) {
                valid_mask = alive_mask;
            }
            lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;
        }

        float max_l = -FLT_MAX;
        int my_id = -1;
        float my_val = -FLT_MAX;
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

            uint32_t thresh = 0u;
            if (active) {
                const uint32_t t0 = sh_wthresh[r * 2];
                const uint32_t t1 = sh_wthresh[r * 2 + 1];
                thresh = (t0 > t1) ? t0 : t1;
                int w_cnt = 0;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    const bool alive = ((alive_mask >> i) & 1u) != 0u;
                    const uint32_t ord = alive ? moe_f32_to_ordered_u32(vals[i]) : 0u;
                    const uint32_t mask = __ballot_sync(0xFFFFFFFFu, alive && (ord >= thresh));
                    w_cnt += __popc(mask);
                }
                if (lane == 0) {
                    sh_wcnt[warp] = w_cnt;
                }
            }
            __syncthreads();

            int total_cands = 0;
            if (active) {
                const int c0 = sh_wcnt[r * 2];
                total_cands = c0 + sh_wcnt[r * 2 + 1];
                if (total_cands <= 32 && total_cands >= top_k) {
                    uint64_t* row_cands = sh_cands + r * 32;
                    int w_off = (sub_warp == 0) ? 0 : c0;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        const bool alive = ((alive_mask >> i) & 1u) != 0u;
                        const uint32_t ord = alive ? moe_f32_to_ordered_u32(vals[i]) : 0u;
                        const bool hit = alive && (ord >= thresh);
                        const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                        if (mask) {
                            if (hit) {
                                const int e = use_vec4
                                    ? (((sub_warp * 2 + (i >> 2)) * 32 + lane) * 4 + (i & 3))
                                    : ((sub_warp * 8 + i) * 32 + lane);
                                const int pos = w_off + __popc(mask & ((1u << lane) - 1u));
                                row_cands[pos] = moe_pack_key(vals[i], e);
                            }
                            w_off += __popc(mask);
                        }
                    }
                    used_bitonic = true;
                }
            }
            __syncthreads();

            if (active && used_bitonic && sub_warp == 0) {
                const uint64_t* row_cands = sh_cands + r * 32;
                uint64_t v = (lane < total_cands) ? row_cands[lane] : 0ull;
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
                    sh_max_l[r] = max_l;
                }
                if (lane < top_k && v != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(v >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(v & 0xFFFFu));
                }
            }
        }

        if (__syncthreads_or(active && !used_bitonic)) {
            for (int k = 0; k < top_k; ++k) {
                if (active && !used_bitonic) {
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

                if (active && !used_bitonic) {
                    const uint64_t b0 = sh_wbest[r * 2];
                    const uint64_t b1 = sh_wbest[r * 2 + 1];
                    const uint64_t gbest = (b0 > b1) ? b0 : b1;
                    if (sub_warp == 0) {
                        if (k == 0) {
                            max_l = (gbest != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(gbest >> 16)) : -FLT_MAX;
                            if (lane == 0) {
                                sh_max_l[r] = max_l;
                            }
                        }
                        if (lane == k && gbest != 0ull) {
                            my_val = moe_ordered_u32_to_f32((uint32_t)(gbest >> 16));
                            my_id = (int)(0xFFFFu - (uint32_t)(gbest & 0xFFFFu));
                        }
                    }
                    if (lane_best_key == gbest && lane_best_slot >= 0) {
                        alive_mask &= ~(1u << lane_best_slot);
                        if (k + 1 < top_k) {
                            lane_best_v = -FLT_MAX;
                            lane_best_slot = -1;
                            lane_best_e = -1;
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                if ((alive_mask >> i) & 1u) {
                                    const int e = use_vec4
                                        ? (((sub_warp * 2 + (i >> 2)) * 32 + lane) * 4 + (i & 3))
                                        : ((sub_warp * 8 + i) * 32 + lane);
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
                }
                __syncthreads();
            }
        }

        if constexpr (!NORM_TOPK) {
            float* sh_wsum = sh_max_l + 4;                               // [8]     = 32 B
            __syncthreads();
            if (active) {
                const float ml = sh_max_l[r];
                float lsum = 0.0f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    if ((valid_mask >> i) & 1u) {
                        lsum += moe_ex2_approx((vals[i] - ml) * MOE_LOG2E);
                    }
                }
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

        if (active && sub_warp == 0) {
            int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
            float* wts_out = out_weights + (int64_t)r * out_stride;

            const float my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
            float sum_e = my_ev;
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
            }

            float denom = sum_e;
            if constexpr (!NORM_TOPK) {
                const float* sh_wsum = sh_max_l + 4;
                denom = sh_wsum[r * 2] + sh_wsum[r * 2 + 1];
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
                if (has_shared && out_shared_gate != nullptr) {
                    out_shared_gate[r] = sg_val;
                }
                if (append_shared) {
                    if (has_shared) {
                        ids_out[top_k] = num_experts;
                        wts_out[top_k] = sg_val;
                    } else {
                        ids_out[top_k] = -1;
                        wts_out[top_k] = 0.0f;
                    }
                }
            }
        }
    } else if (warp < rows) {
        const int r = warp;
        int32_t* ids_out = out_expert_ids + (int64_t)r * out_stride;
        float* wts_out = out_weights + (int64_t)r * out_stride;

        float sg_val = 0.0f;
        if (lane == 0 && has_shared) {
            float sg_dot = route_partials[(0 * 8 + r) * kTfRouteStride + num_experts];
            #pragma unroll
            for (int s = 1; s < SPLIT_K; ++s) {
                sg_dot += route_partials[(s * 8 + r) * kTfRouteStride + num_experts];
            }
            sg_val = __fdividef(1.0f, 1.0f + moe_ex2_approx((-sg_dot) * MOE_LOG2E));
        }

        float vals[16];
        uint32_t alive_mask = 0u;
        float lane_best_v = -FLT_MAX;
        int lane_best_slot = -1;
        int lane_best_e = -1;
        const bool use_vec4 = ((num_experts & 3) == 0);
        const int n4 = num_experts >> 2;

        if (use_vec4) {
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v_idx = j * 32 + lane;
                if (v_idx < n4) {
                    int base_e = v_idx << 2;
                    float4 acc = reinterpret_cast<const float4*>(
                        route_partials + (0 * 8 + r) * kTfRouteStride)[v_idx];
                    #pragma unroll
                    for (int s = 1; s < SPLIT_K; ++s) {
                        float4 a = reinterpret_cast<const float4*>(
                            route_partials + (s * 8 + r) * kTfRouteStride)[v_idx];
                        acc.x += a.x;
                        acc.y += a.y;
                        acc.z += a.z;
                        acc.w += a.w;
                    }
                    float vv[4] = {
                        isnan(acc.x) ? -FLT_MAX : acc.x,
                        isnan(acc.y) ? -FLT_MAX : acc.y,
                        isnan(acc.z) ? -FLT_MAX : acc.z,
                        isnan(acc.w) ? -FLT_MAX : acc.w
                    };
                    alive_mask |= (0xFu << (j * 4));
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        int slot = j * 4 + s;
                        int e = base_e + s;
                        vals[slot] = vv[s];
                        if (lane_best_slot < 0 || vv[s] > lane_best_v || (vv[s] == lane_best_v && e < lane_best_e)) {
                            lane_best_v = vv[s];
                            lane_best_slot = slot;
                            lane_best_e = e;
                        }
                    }
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                int e = lane + i * 32;
                if (e < num_experts) {
                    float v = route_partials[(0 * 8 + r) * kTfRouteStride + e];
                    #pragma unroll
                    for (int s = 1; s < SPLIT_K; ++s) {
                        v += route_partials[(s * 8 + r) * kTfRouteStride + e];
                    }
                    if (isnan(v)) v = -FLT_MAX;
                    vals[i] = v;
                    alive_mask |= (1u << i);
                    if (lane_best_slot < 0 || v > lane_best_v || (v == lane_best_v && e < lane_best_e)) {
                        lane_best_v = v;
                        lane_best_slot = i;
                        lane_best_e = e;
                    }
                }
            }
        }

        float max_l = -FLT_MAX;
        int my_id = -1;
        float my_val = -FLT_MAX;
        uint64_t lane_best_key = (lane_best_slot >= 0) ? moe_pack_key(lane_best_v, lane_best_e) : 0ull;

        bool used_bitonic = false;
        if (top_k <= 32) {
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
            const uint32_t thresh = __shfl_sync(0xFFFFFFFFu, sm, top_k - 1);
            uint64_t* sh_cands = reinterpret_cast<uint64_t*>(ws) + warp * 32;
            int total_cands = 0;
            bool overflow = false;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                const bool alive = ((alive_mask >> i) & 1u) != 0u;
                const uint32_t ord = alive ? moe_f32_to_ordered_u32(vals[i]) : 0u;
                const bool hit = alive && (ord >= thresh);
                const uint32_t mask = __ballot_sync(0xFFFFFFFFu, hit);
                if (mask) {
                    const int cnt = __popc(mask);
                    if (total_cands + cnt > 32) {
                        overflow = true;
                        break;
                    }
                    if (hit) {
                        const int e = use_vec4 ? (((i >> 2) * 32 + lane) * 4 + (i & 3)) : (lane + i * 32);
                        const int pos = total_cands + __popc(mask & ((1u << lane) - 1u));
                        sh_cands[pos] = moe_pack_key(vals[i], e);
                    }
                    total_cands += cnt;
                }
            }
            if (!overflow && total_cands >= top_k) {
                __syncwarp();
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
                if (lane < top_k && v != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(v >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(v & 0xFFFFu));
                }
                used_bitonic = true;
            }
        }
        if (!used_bitonic) {
            for (int k = 0; k < top_k; ++k) {
                uint64_t best = lane_best_key;
                #pragma unroll
                for (int m = 16; m > 0; m >>= 1) {
                    uint64_t other = __shfl_xor_sync(0xFFFFFFFFu, best, m);
                    best = (other > best) ? other : best;
                }
                if (k == 0) {
                    max_l = (best != 0ull) ? moe_ordered_u32_to_f32((uint32_t)(best >> 16)) : -FLT_MAX;
                }
                if (lane == k && best != 0ull) {
                    my_val = moe_ordered_u32_to_f32((uint32_t)(best >> 16));
                    my_id = (int)(0xFFFFu - (uint32_t)(best & 0xFFFFu));
                }
                if (lane_best_key == best && lane_best_slot >= 0) {
                    alive_mask &= ~(1u << lane_best_slot);
                    if (k + 1 < top_k) {
                        lane_best_v = -FLT_MAX;
                        lane_best_slot = -1;
                        lane_best_e = -1;
                        #pragma unroll
                        for (int i = 0; i < 16; ++i) {
                            if ((alive_mask >> i) & 1u) {
                                int e = use_vec4 ? (((i >> 2) * 32 + lane) * 4 + (i & 3)) : (lane + i * 32);
                                float v = vals[i];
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
            }
        }

        float my_ev = (lane < top_k && my_id >= 0) ? moe_ex2_approx((my_val - max_l) * MOE_LOG2E) : 0.0f;
        float sum_e = my_ev;
        #pragma unroll
        for (int m = 16; m > 0; m >>= 1) {
            sum_e += __shfl_xor_sync(0xFFFFFFFFu, sum_e, m);
        }

        float denom = sum_e;
        if constexpr (!NORM_TOPK) {
            float lsum = 0.0f;
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                if ((alive_mask >> i) & 1u) {
                    lsum += moe_ex2_approx((vals[i] - max_l) * MOE_LOG2E);
                }
            }
            #pragma unroll
            for (int m = 16; m > 0; m >>= 1) {
                lsum += __shfl_xor_sync(0xFFFFFFFFu, lsum, m);
            }
            denom = used_bitonic ? lsum : (lsum + sum_e);
        }

        float inv_sum = __fdividef(1.0f, denom + 1e-20f);
        float my_w = (lane < top_k && my_id >= 0) ? (my_ev * inv_sum) : 0.0f;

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
            if (has_shared && out_shared_gate != nullptr) {
                out_shared_gate[r] = sg_val;
            }
            if (append_shared) {
                if (has_shared) {
                    ids_out[top_k] = num_experts;
                    wts_out[top_k] = sg_val;
                } else {
                    ids_out[top_k] = -1;
                    wts_out[top_k] = 0.0f;
                }
            }
        }
    }

    __syncthreads();
    if (tid == 0) {
        atomicExch(&done_counter[0], 0u);
    }
    es_internal::es_pdl_trigger_block();
}

}  // namespace

namespace es_internal_moe_route {

es_status_t launch_moe_route_tf_v2_splitk(
    const void* hidden_f16, const void* gate_w_f16, const half* sg_w,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t out_stride, int32_t append_shared, int32_t hs, int32_t norm_topk_prob,
    float conf_prune_thresh, int32_t lda_enabled, cudaStream_t cu_stream)
{
    const int32_t total_e = num_experts + hs;
    const bool has_prune = (conf_prune_thresh > 0.0f && conf_prune_thresh < 1.0f && top_k > 2);
    unsigned int* d_done = tf_route_get_done_stream(cu_stream);
    if (!d_done) return ES_ERR_CUDA;
    float* d_partials = tf_route_get_partials_stream(cu_stream);
    if (!d_partials) return ES_ERR_CUDA;
    const unsigned int split_k = (hidden_dim == 2048) ? 4u : 5u;
    dim3 grid_sk(split_k, (unsigned int)((total_e + 7) / 8), 1u);
    auto launch_sk_fused = [&](auto kfn) {
        return es_internal::launch_kernel_pdl(kfn, grid_sk, dim3(256u, 1u, 1u), 0, cu_stream,
            (const half*)hidden_f16, (const half*)gate_w_f16, sg_w,
            out_expert_ids, out_weights, out_shared_gate, d_done, d_partials,
            rows, hidden_dim, num_experts, top_k, out_stride,
            append_shared, hs, conf_prune_thresh, lda_enabled);
    };
    cudaError_t err;
    if (hidden_dim == 2048) {
        err = norm_topk_prob
            ? (has_prune ? launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<4, true, true>)
                         : launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<4, true, false>))
            : (has_prune ? launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<4, false, true>)
                         : launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<4, false, false>));
    } else {
        err = norm_topk_prob
            ? (has_prune ? launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<5, true, true>)
                         : launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<5, true, false>))
            : (has_prune ? launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<5, false, true>)
                         : launch_sk_fused(moe_router_tf_v2_splitk5_fused_kernel<5, false, false>));
    }
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

es_status_t launch_moe_route_tf_v2_fused(
    const void* hidden_f16, const void* gate_w_f16, const half* sg_w,
    int32_t* out_expert_ids, float* out_weights, float* out_shared_gate,
    int32_t rows, int32_t hidden_dim, int32_t num_experts, int32_t top_k,
    int32_t out_stride, int32_t append_shared, int32_t hs, int32_t norm_topk_prob,
    float conf_prune_thresh, int32_t lda_enabled, cudaStream_t cu_stream)
{
    const int32_t total_e = num_experts + hs;
    const bool has_prune = (conf_prune_thresh > 0.0f && conf_prune_thresh < 1.0f && top_k > 2);
    unsigned int* d_done = tf_route_get_done_stream(cu_stream);
    if (!d_done) return ES_ERR_CUDA;
    float* d_logits = tf_route_get_logits_stream(cu_stream);
    if (!d_logits) return ES_ERR_CUDA;
    dim3 grid(1u, (unsigned int)((total_e + 7) / 8), 1u);
    auto launch_tf_v2 = [&](auto kfn) {
        return es_internal::launch_kernel_pdl(kfn, grid, dim3(256u, 1u, 1u), 0, cu_stream,
            (const half*)hidden_f16, (const half*)gate_w_f16, sg_w,
            out_expert_ids, out_weights, out_shared_gate, d_done, d_logits,
            rows, hidden_dim, num_experts, top_k, out_stride,
            append_shared, hs, conf_prune_thresh, lda_enabled);
    };
    cudaError_t err = norm_topk_prob
        ? (has_prune ? launch_tf_v2(moe_router_tf_v2_fused_kernel<true, true>)
                     : launch_tf_v2(moe_router_tf_v2_fused_kernel<true, false>))
        : (has_prune ? launch_tf_v2(moe_router_tf_v2_fused_kernel<false, true>)
                     : launch_tf_v2(moe_router_tf_v2_fused_kernel<false, false>));
    return err == cudaSuccess ? ES_OK : ES_ERR_CUDA;
}

}  // namespace es_internal_moe_route
