#include "es_kernels/kv_cache.h"
#include "kv/index_photon/kv_cert_screen_internal.cuh"

#include <cuda_runtime.h>
#include <float.h>
#include <math.h>
#include <stdint.h>

namespace {

// ============================================================================
// Kernel 1: Ball + AABB Dual-Bound Branch-and-Bound KD-Tree Exact Top-K
// ============================================================================

static constexpr int kKdThreads = 128;
static constexpr int kKdWarps = kKdThreads / 32;
static constexpr int kKdMaxPending = 1024;
static constexpr int kKdMaxTopK = 256;
static constexpr int kKdSmemQueryDim = 512;

__device__ __forceinline__ bool best_is_worse(double score_a, int32_t id_a, double score_b, int32_t id_b) {
    return (score_a < score_b) || (score_a == score_b && id_a > id_b);
}

__device__ __forceinline__ void pending_push(
    double* s_ub,
    int32_t* s_node,
    int32_t& size,
    double ub,
    int32_t node)
{
    int32_t i = size++;
    s_ub[i] = ub;
    s_node[i] = node;
    while (i > 0) {
        const int32_t p = (i - 1) >> 1;
        if (s_ub[p] >= s_ub[i]) break;
        const double tub = s_ub[p];
        const int32_t tn = s_node[p];
        s_ub[p] = s_ub[i];
        s_node[p] = s_node[i];
        s_ub[i] = tub;
        s_node[i] = tn;
        i = p;
    }
}

__device__ __forceinline__ void pending_pop(
    double* s_ub,
    int32_t* s_node,
    int32_t& size,
    double& out_ub,
    int32_t& out_node)
{
    out_ub = s_ub[0];
    out_node = s_node[0];
    --size;
    if (size <= 0) return;
    s_ub[0] = s_ub[size];
    s_node[0] = s_node[size];
    int32_t i = 0;
    while (true) {
        const int32_t l = (i << 1) + 1;
        const int32_t r = l + 1;
        int32_t best = i;
        if (l < size && s_ub[l] > s_ub[best]) best = l;
        if (r < size && s_ub[r] > s_ub[best]) best = r;
        if (best == i) break;
        const double tub = s_ub[i];
        const int32_t tn = s_node[i];
        s_ub[i] = s_ub[best];
        s_node[i] = s_node[best];
        s_ub[best] = tub;
        s_node[best] = tn;
        i = best;
    }
}

__device__ __forceinline__ void best_insert(
    double* s_score,
    int32_t* s_id,
    int32_t& size,
    int32_t top_k,
    double score,
    int32_t id)
{
    if (size < top_k) {
        int32_t i = size++;
        s_score[i] = score;
        s_id[i] = id;
        // Min-heap: root is the worst element among top-K.
        while (i > 0) {
            const int32_t p = (i - 1) >> 1;
            if (best_is_worse(s_score[p], s_id[p], s_score[i], s_id[i])) break;
            const double ts = s_score[p];
            const int32_t ti = s_id[p];
            s_score[p] = s_score[i];
            s_id[p] = s_id[i];
            s_score[i] = ts;
            s_id[i] = ti;
            i = p;
        }
        return;
    }
    if (!best_is_worse(s_score[0], s_id[0], score, id)) {
        return;
    }
    s_score[0] = score;
    s_id[0] = id;
    int32_t i = 0;
    while (true) {
        const int32_t l = (i << 1) + 1;
        const int32_t r = l + 1;
        int32_t worst = i;
        if (l < size && best_is_worse(s_score[l], s_id[l], s_score[worst], s_id[worst])) worst = l;
        if (r < size && best_is_worse(s_score[r], s_id[r], s_score[worst], s_id[worst])) worst = r;
        if (worst == i) break;
        const double ts = s_score[i];
        const int32_t ti = s_id[i];
        s_score[i] = s_score[worst];
        s_id[i] = s_id[worst];
        s_score[worst] = ts;
        s_id[worst] = ti;
        i = worst;
    }
}

__device__ __forceinline__ double block_exact_dot_f64(
    const float* __restrict__ k_row,
    const float* __restrict__ q_ptr,
    const float* __restrict__ s_q,
    int32_t dim,
    double* s_red_a)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    double dot = 0.0;
    for (int32_t j = tid; j < dim; j += kKdThreads) {
        const double qj = static_cast<double>((dim <= kKdSmemQueryDim) ? s_q[j] : q_ptr[j]);
        dot += static_cast<double>(k_row[j]) * qj;
    }
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        dot += __shfl_down_sync(0xFFFFFFFFu, dot, offset);
    }
    if (lane == 0) {
        s_red_a[warp] = dot;
    }
    __syncthreads();
    double out = 0.0;
    if (tid == 0) {
        #pragma unroll
        for (int w = 0; w < kKdWarps; ++w) {
            out += s_red_a[w];
        }
    }
    return out;
}

// H68 fpcube 2-plane cum_and dual-bound screen (bit 0 = AABB, bit 1 = Ball).
// When has_tau is true, evaluates AABB first (tighter on axis-aligned KD splits);
// if strictly below tau under H58 directed rounding, early-prunes without reading
// centroid/radius. Trailing __syncthreads() eliminates SMEM WAR races across calls.
__device__ __forceinline__ double block_dual_bound(
    int32_t node_id,
    const float* __restrict__ node_centroids,
    const double* __restrict__ node_radii,
    const float* __restrict__ node_aabb_min,
    const float* __restrict__ node_aabb_max,
    const float* __restrict__ q_ptr,
    const float* __restrict__ s_q,
    int32_t dim,
    double q_norm,
    double gamma_leaf,
    double rad_rel_eps,
    bool has_tau,
    double tau,
    double* s_red_ball,
    double* s_red_box,
    double* s_red_ball_abs,
    double* s_red_box_abs,
    int32_t* s_stage_prune)
{
    const int tid = static_cast<int>(threadIdx.x);
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const size_t off = static_cast<size_t>(node_id) * dim;
    const float* cent = node_centroids + off;
    const float* bmin = node_aabb_min + off;
    const float* bmax = node_aabb_max + off;

    uint32_t cum_and = es_kv_cert::fpcube_init_plane_mask(2);

    if (has_tau) {
        // Plane 0 (AABB): check tighter axis-aligned box bound first.
        double box_ub = 0.0;
        double box_abs = 0.0;
        for (int32_t j = tid; j < dim; j += kKdThreads) {
            const double qj = static_cast<double>((dim <= kKdSmemQueryDim) ? s_q[j] : q_ptr[j]);
            const double lo = static_cast<double>(bmin[j]);
            const double hi = static_cast<double>(bmax[j]);
            const double corner = (qj >= 0.0) ? hi : lo;
            box_ub = __dadd_ru(box_ub, __dmul_ru(qj, corner));
            const double max_abs_b = (lo <= hi) ? fmax(fabs(lo), fabs(hi)) : INFINITY;
            box_abs = __dadd_ru(box_abs, __dmul_ru(max_abs_b, fabs(qj)));
        }
        box_ub = es_kv_cert::fpcube_reduce_sum_ru_warp(box_ub);
        box_abs = es_kv_cert::fpcube_reduce_sum_ru_warp(box_abs);
        if (lane == 0) {
            s_red_box[warp] = box_ub;
            s_red_box_abs[warp] = box_abs;
        }
        __syncthreads();

        double ub_box = INFINITY;
        if (tid == 0) {
            double box_sum = 0.0;
            double box_abs_sum = 0.0;
            #pragma unroll
            for (int w = 0; w < kKdWarps; ++w) {
                box_sum = __dadd_ru(box_sum, s_red_box[w]);
                box_abs_sum = __dadd_ru(box_abs_sum, s_red_box_abs[w]);
            }
            ub_box = es_kv_cert::fpcube_box_upper_bound_ru(
                box_sum, box_abs_sum, gamma_leaf);
            const uint32_t box_out = es_kv_cert::fpcube_is_strictly_outside(ub_box, tau)
                ? es_kv_cert::kFpcubeDualBoxBit
                : 0u;
            const uint32_t box_mask = es_kv_cert::fpcube_cum_and_step(cum_and, box_out);
            *s_stage_prune = (box_mask != 0u) ? 1 : 0;
        }
        __syncthreads();

        if (*s_stage_prune != 0) {
            return ub_box;
        }
        cum_and = es_kv_cert::fpcube_cum_and_step(cum_and, es_kv_cert::kFpcubeDualBallBit);

        // Plane 1 (Ball): only loaded when Plane 0 (AABB) did not separate the node.
        double dot_c = 0.0;
        double dot_c_abs = 0.0;
        for (int32_t j = tid; j < dim; j += kKdThreads) {
            const double qj = static_cast<double>((dim <= kKdSmemQueryDim) ? s_q[j] : q_ptr[j]);
            const double cj = static_cast<double>(cent[j]);
            dot_c = __dadd_ru(dot_c, __dmul_ru(cj, qj));
            dot_c_abs = __dadd_ru(dot_c_abs, __dmul_ru(fabs(cj), fabs(qj)));
        }
        dot_c = es_kv_cert::fpcube_reduce_sum_ru_warp(dot_c);
        dot_c_abs = es_kv_cert::fpcube_reduce_sum_ru_warp(dot_c_abs);
        if (lane == 0) {
            s_red_ball[warp] = dot_c;
            s_red_ball_abs[warp] = dot_c_abs;
        }
        __syncthreads();

        double out_ub = INFINITY;
        if (tid == 0) {
            double ball_sum = 0.0;
            double ball_abs_sum = 0.0;
            #pragma unroll
            for (int w = 0; w < kKdWarps; ++w) {
                ball_sum = __dadd_ru(ball_sum, s_red_ball[w]);
                ball_abs_sum = __dadd_ru(ball_abs_sum, s_red_ball_abs[w]);
            }
            const double ub_ball = es_kv_cert::fpcube_ball_upper_bound_ru(
                ball_sum, ball_abs_sum, node_radii[node_id], q_norm, gamma_leaf, rad_rel_eps);
            const uint32_t ball_out = es_kv_cert::fpcube_is_strictly_outside(ub_ball, tau)
                ? es_kv_cert::kFpcubeDualBallBit
                : 0u;
            cum_and = es_kv_cert::fpcube_cum_and_step(cum_and, ball_out);
            out_ub = (cum_and != 0u) ? ub_ball : fmin(ub_ball, ub_box);
        }
        __syncthreads();
        return out_ub;
    }

    // No active threshold yet (top-K heap still filling): fuse Ball + AABB in one sweep.
    double dot_c = 0.0;
    double box_ub = 0.0;
    double dot_c_abs = 0.0;
    double box_abs = 0.0;
    for (int32_t j = tid; j < dim; j += kKdThreads) {
        const double qj = static_cast<double>((dim <= kKdSmemQueryDim) ? s_q[j] : q_ptr[j]);
        const double cj = static_cast<double>(cent[j]);
        const double lo = static_cast<double>(bmin[j]);
        const double hi = static_cast<double>(bmax[j]);
        const double aq = fabs(qj);
        dot_c = __dadd_ru(dot_c, __dmul_ru(cj, qj));
        dot_c_abs = __dadd_ru(dot_c_abs, __dmul_ru(fabs(cj), aq));
        const double corner = (qj >= 0.0) ? hi : lo;
        box_ub = __dadd_ru(box_ub, __dmul_ru(qj, corner));
        const double max_abs_b = (lo <= hi) ? fmax(fabs(lo), fabs(hi)) : INFINITY;
        box_abs = __dadd_ru(box_abs, __dmul_ru(max_abs_b, aq));
    }
    dot_c = es_kv_cert::fpcube_reduce_sum_ru_warp(dot_c);
    box_ub = es_kv_cert::fpcube_reduce_sum_ru_warp(box_ub);
    dot_c_abs = es_kv_cert::fpcube_reduce_sum_ru_warp(dot_c_abs);
    box_abs = es_kv_cert::fpcube_reduce_sum_ru_warp(box_abs);
    if (lane == 0) {
        s_red_ball[warp] = dot_c;
        s_red_box[warp] = box_ub;
        s_red_ball_abs[warp] = dot_c_abs;
        s_red_box_abs[warp] = box_abs;
    }
    __syncthreads();

    double out_ub = INFINITY;
    if (tid == 0) {
        double ball_sum = 0.0;
        double box_sum = 0.0;
        double ball_abs_sum = 0.0;
        double box_abs_sum = 0.0;
        #pragma unroll
        for (int w = 0; w < kKdWarps; ++w) {
            ball_sum = __dadd_ru(ball_sum, s_red_ball[w]);
            box_sum = __dadd_ru(box_sum, s_red_box[w]);
            ball_abs_sum = __dadd_ru(ball_abs_sum, s_red_ball_abs[w]);
            box_abs_sum = __dadd_ru(box_abs_sum, s_red_box_abs[w]);
        }
        const double ub_ball = es_kv_cert::fpcube_ball_upper_bound_ru(
            ball_sum, ball_abs_sum, node_radii[node_id], q_norm, gamma_leaf, rad_rel_eps);
        const double ub_box = es_kv_cert::fpcube_box_upper_bound_ru(
            box_sum, box_abs_sum, gamma_leaf);
        out_ub = fmin(ub_ball, ub_box);
    }
    __syncthreads();
    return out_ub;
}

__global__ void kv_kdtree_dual_bound_prune_f32_kernel(
    const float* __restrict__ node_centroids,
    const double* __restrict__ node_radii,
    const float* __restrict__ node_aabb_min,
    const float* __restrict__ node_aabb_max,
    const int32_t* __restrict__ node_left,
    const int32_t* __restrict__ node_right,
    const int32_t* __restrict__ node_leaf_offset,
    const int32_t* __restrict__ node_leaf_count,
    const int32_t* __restrict__ leaf_row_ids,
    const float* __restrict__ keys,
    const float* __restrict__ queries,
    int32_t* __restrict__ out_topk_ids,
    float* __restrict__ out_topk_scores,
    int32_t* __restrict__ out_decoded_rows,
    int32_t* __restrict__ out_pruned_nodes,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim,
    int32_t top_k)
{
    const int32_t q_idx = static_cast<int32_t>(blockIdx.x);
    if (q_idx >= num_queries) return;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ double s_pending_ub[kKdMaxPending];
    __shared__ int32_t s_pending_node[kKdMaxPending];
    __shared__ double s_best_score[kKdMaxTopK];
    __shared__ int32_t s_best_id[kKdMaxTopK];
    __shared__ double s_red_a[kKdWarps];
    __shared__ double s_red_b[kKdWarps];
    __shared__ double s_red_c[kKdWarps];
    __shared__ double s_red_d[kKdWarps];
    __shared__ float s_q[kKdSmemQueryDim];

    __shared__ double s_q_norm;
    __shared__ double s_gamma_leaf;
    __shared__ double s_rad_rel_eps;
    __shared__ double s_tau;
    __shared__ int32_t s_pending_sz;
    __shared__ int32_t s_best_sz;
    __shared__ int32_t s_has_tau;
    __shared__ int32_t s_stage_prune;
    __shared__ int32_t s_cur_node;
    __shared__ int32_t s_done;
    __shared__ int32_t s_decoded;
    __shared__ int32_t s_pruned;
    __shared__ int32_t s_overflow;

    const float* q_ptr = queries + static_cast<size_t>(q_idx) * dim;

    // Load query and compute directed-rounding FP64 upper bound on ||q||_2.
    double q_sq = 0.0;
    for (int32_t j = tid; j < dim; j += kKdThreads) {
        const float qv = q_ptr[j];
        if (dim <= kKdSmemQueryDim) s_q[j] = qv;
        const double qd = static_cast<double>(qv);
        q_sq = __dadd_ru(q_sq, __dmul_ru(qd, qd));
    }
    q_sq = es_kv_cert::fpcube_reduce_sum_ru_warp(q_sq);
    if ((tid & 31) == 0) s_red_a[tid >> 5] = q_sq;
    __syncthreads();
    if (tid == 0) {
        double q_sq_sum = 0.0;
        #pragma unroll
        for (int w = 0; w < kKdWarps; ++w) {
            q_sq_sum = __dadd_ru(q_sq_sum, s_red_a[w]);
        }
        s_q_norm = __dsqrt_ru(q_sq_sum);
        const double u = 1.1102230246251565e-16;  // 2^-53 (IEEE-754 binary64 unit roundoff)
        const double nu = __dmul_ru(static_cast<double>(dim) + 8.0, u);
        s_gamma_leaf = (nu < 0.5) ? __ddiv_ru(nu, __dsub_rd(1.0, nu)) : INFINITY;
        s_rad_rel_eps = __dmul_ru(2.0 * (static_cast<double>(dim) + 4.0), u);
        s_pending_sz = 0;
        s_best_sz = 0;
        s_has_tau = 0;
        s_tau = -INFINITY;
        s_stage_prune = 0;
        s_done = 0;
        s_decoded = 0;
        s_pruned = 0;
        s_overflow = 0;
    }
    __syncthreads();

    // Seed root node (node 0).
    const double root_ub = block_dual_bound(
        0, node_centroids, node_radii, node_aabb_min, node_aabb_max,
        q_ptr, s_q, dim, s_q_norm, s_gamma_leaf, s_rad_rel_eps,
        false, -INFINITY,
        s_red_a, s_red_b, s_red_c, s_red_d, &s_stage_prune);
    if (tid == 0) {
        pending_push(s_pending_ub, s_pending_node, s_pending_sz, root_ub, 0);
    }
    __syncthreads();

    while (true) {
        if (tid == 0 && s_done == 0) {
            if (s_pending_sz <= 0) {
                s_done = 1;
            } else {
                double pop_ub = 0.0;
                int32_t pop_node = -1;
                pending_pop(s_pending_ub, s_pending_node, s_pending_sz, pop_ub, pop_node);
                if (s_best_sz == top_k && es_kv_cert::fpcube_is_strictly_outside(pop_ub, s_best_score[0])) {
                    // Best-first termination: all remaining nodes have UB <= pop_ub < best_min.
                    s_pruned += 1 + s_pending_sz;
                    s_pending_sz = 0;
                    s_done = 1;
                } else {
                    s_cur_node = pop_node;
                    s_has_tau = (s_best_sz == top_k && isfinite(s_best_score[0])) ? 1 : 0;
                    s_tau = (s_has_tau != 0) ? s_best_score[0] : -INFINITY;
                }
            }
        }
        __syncthreads();

        if (s_done != 0) break;

        const int32_t v = s_cur_node;
        const int32_t left = node_left[v];
        const int32_t right = node_right[v];

        if (left >= 0 && right >= 0) {
            const bool has_tau = (s_has_tau != 0);
            const double tau = s_tau;
            const double ub_l = block_dual_bound(
                left, node_centroids, node_radii, node_aabb_min, node_aabb_max,
                q_ptr, s_q, dim, s_q_norm, s_gamma_leaf, s_rad_rel_eps,
                has_tau, tau,
                s_red_a, s_red_b, s_red_c, s_red_d, &s_stage_prune);
            const double ub_r = block_dual_bound(
                right, node_centroids, node_radii, node_aabb_min, node_aabb_max,
                q_ptr, s_q, dim, s_q_norm, s_gamma_leaf, s_rad_rel_eps,
                has_tau, tau,
                s_red_a, s_red_b, s_red_c, s_red_d, &s_stage_prune);
            if (tid == 0) {
                if (s_best_sz == top_k && es_kv_cert::fpcube_is_strictly_outside(ub_l, s_best_score[0])) {
                    ++s_pruned;
                } else if (s_pending_sz < kKdMaxPending) {
                    pending_push(s_pending_ub, s_pending_node, s_pending_sz, ub_l, left);
                } else {
                    s_overflow = 1;
                    s_done = 1;
                }

                if (s_done == 0) {
                    if (s_best_sz == top_k && es_kv_cert::fpcube_is_strictly_outside(ub_r, s_best_score[0])) {
                        ++s_pruned;
                    } else if (s_pending_sz < kKdMaxPending) {
                        pending_push(s_pending_ub, s_pending_node, s_pending_sz, ub_r, right);
                    } else {
                        s_overflow = 1;
                        s_done = 1;
                    }
                }
            }
            __syncthreads();
        } else {
            // Leaf node: score all rows in this leaf exactly in FP64.
            const int32_t l_off = node_leaf_offset[v];
            const int32_t l_cnt = node_leaf_count[v];
            for (int32_t i = 0; i < l_cnt; ++i) {
                const int32_t row_id = leaf_row_ids[l_off + i];
                const float* k_row = keys + static_cast<size_t>(row_id) * dim;
                const double dot = block_exact_dot_f64(k_row, q_ptr, s_q, dim, s_red_a);
                if (tid == 0) {
                    best_insert(s_best_score, s_best_id, s_best_sz, top_k, dot, row_id);
                    ++s_decoded;
                }
                __syncthreads();
            }
        }
    }

    // Safety fallback if a pathological tree ever exceeded pending heap capacity.
    if (s_overflow != 0) {
        if (tid == 0) {
            s_best_sz = 0;
            s_decoded = 0;
            s_pruned = 0;
        }
        __syncthreads();
        for (int32_t row_id = 0; row_id < num_keys; ++row_id) {
            const float* k_row = keys + static_cast<size_t>(row_id) * dim;
            const double dot = block_exact_dot_f64(k_row, q_ptr, s_q, dim, s_red_a);
            if (tid == 0) {
                best_insert(s_best_score, s_best_id, s_best_sz, top_k, dot, row_id);
                ++s_decoded;
            }
            __syncthreads();
        }
    }

    // Sort top-K descending by (score, -row_id) and write outputs.
    if (tid == 0) {
        const int32_t cnt = s_best_sz;
        for (int32_t i = 0; i < cnt; ++i) {
            int32_t best_idx = i;
            for (int32_t j = i + 1; j < cnt; ++j) {
                if (best_is_worse(s_best_score[best_idx], s_best_id[best_idx],
                                  s_best_score[j], s_best_id[j])) {
                    best_idx = j;
                }
            }
            if (best_idx != i) {
                const double ts = s_best_score[i];
                const int32_t ti = s_best_id[i];
                s_best_score[i] = s_best_score[best_idx];
                s_best_id[i] = s_best_id[best_idx];
                s_best_score[best_idx] = ts;
                s_best_id[best_idx] = ti;
            }
        }
        int32_t* dst_ids = out_topk_ids + static_cast<size_t>(q_idx) * top_k;
        float* dst_scores = out_topk_scores + static_cast<size_t>(q_idx) * top_k;
        for (int32_t i = 0; i < top_k; ++i) {
            if (i < cnt) {
                dst_ids[i] = s_best_id[i];
                dst_scores[i] = static_cast<float>(s_best_score[i]);
            } else {
                dst_ids[i] = -1;
                dst_scores[i] = -FLT_MAX;
            }
        }
        if (out_decoded_rows != nullptr) out_decoded_rows[q_idx] = s_decoded;
        if (out_pruned_nodes != nullptr) out_pruned_nodes[q_idx] = s_pruned;
    }
}

// ============================================================================
// Kernel 2: Zero-Materialization 32-Column SMEM LUT Scoring for Affine8 Keys
//           with min(scale, 1.0f) FP32 Norm-Squaring Overflow Guard
// ============================================================================

static constexpr int kLutBlockCols = 32;
static constexpr int kLutThreads = 256;

__global__ void kv_affine8_lut32_score_f32_kernel(
    const uint8_t* __restrict__ codes,
    const float* __restrict__ scales,
    const float* __restrict__ precomputed_m,
    const float* __restrict__ queries,
    float* __restrict__ out_scores,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim)
{
    const int32_t row = static_cast<int32_t>(blockIdx.x) * kLutThreads + static_cast<int32_t>(threadIdx.x);
    const int32_t q_idx = static_cast<int32_t>(blockIdx.y);
    if (q_idx >= num_queries) return;

    const int tid = static_cast<int>(threadIdx.x);

    // 32 * 257 * 4 = 32896 B + 256 * 4 = 1024 B => 33920 B (< 48 KiB on sm_87/sm_89/sm_120a).
    __shared__ float s_lut[kLutBlockCols][257]; // +1 pad avoids 32-bank stride
    __shared__ float s_level[256];

    // Precompute affine8 quantization levels in shared memory once.
    s_level[tid] = (2.0f * static_cast<float>(tid)) * (1.0f / 255.0f) - 1.0f;
    __syncthreads();

    const float* q_ptr = queries + static_cast<size_t>(q_idx) * dim;
    const bool row_valid = (row < num_keys);
    const uint8_t* code_row = row_valid ? (codes + static_cast<size_t>(row) * dim) : nullptr;

    // Scale-cap overflow guard: min(scale, 1.0f) keeps FP32 norm-squaring finite even for scale=1e25f.
    float s_capped = 0.0f;
    if (row_valid && precomputed_m == nullptr) {
        const float raw_s = scales[row];
        if (raw_s > 0.0f) {
            s_capped = fminf(raw_s, 1.0f);
        }
    }

    float acc = 0.0f;
    float norm_sq = 0.0f;

    for (int32_t c0 = 0; c0 < dim; c0 += kLutBlockCols) {
        const int32_t bc = ((dim - c0) < kLutBlockCols) ? (dim - c0) : kLutBlockCols;
        const float lvl = s_level[tid];
        for (int32_t j = 0; j < bc; ++j) {
            s_lut[j][tid] = q_ptr[c0 + j] * lvl;
        }
        __syncthreads();

        if (row_valid) {
            const uint8_t* c_blk = code_row + c0;
            if (precomputed_m != nullptr) {
                for (int32_t j = 0; j < bc; ++j) {
                    acc += s_lut[j][c_blk[j]];
                }
            } else {
                for (int32_t j = 0; j < bc; ++j) {
                    const uint8_t code = c_blk[j];
                    acc += s_lut[j][code];
                    const float scaled_v = s_level[code] * s_capped;
                    norm_sq = fmaf(scaled_v, scaled_v, norm_sq);
                }
            }
        }
        __syncthreads();
    }

    if (row_valid) {
        float m_i = 0.0f;
        if (precomputed_m != nullptr) {
            m_i = precomputed_m[row];
        } else {
            const float denom = fmaxf(sqrtf(norm_sq), 1e-12f);
            m_i = s_capped / denom;
        }
        out_scores[static_cast<size_t>(q_idx) * num_keys + row] = acc * m_i;
    }
}

}  // namespace

extern "C" {

es_status_t es_kv_kdtree_dual_bound_prune_f32(
    const float* node_centroids,
    const double* node_radii,
    const float* node_aabb_min,
    const float* node_aabb_max,
    const int32_t* node_left,
    const int32_t* node_right,
    const int32_t* node_leaf_offset,
    const int32_t* node_leaf_count,
    const int32_t* leaf_row_ids,
    const float* keys,
    const float* queries,
    int32_t* out_topk_ids,
    float* out_topk_scores,
    int32_t* out_decoded_rows,
    int32_t* out_pruned_nodes,
    int32_t num_queries,
    int32_t num_keys,
    int32_t num_nodes,
    int32_t dim,
    int32_t top_k,
    es_stream_t stream)
{
    if (!node_centroids || !node_radii || !node_aabb_min || !node_aabb_max ||
        !node_left || !node_right || !node_leaf_offset || !node_leaf_count ||
        !leaf_row_ids || !keys || !queries || !out_topk_ids || !out_topk_scores) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_queries <= 0 || num_keys <= 0 || num_nodes <= 0 ||
        dim <= 0 || top_k <= 0 || top_k > num_keys || top_k > kKdMaxTopK) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    kv_kdtree_dual_bound_prune_f32_kernel<<<num_queries, kKdThreads, 0, cu_stream>>>(
        node_centroids, node_radii, node_aabb_min, node_aabb_max,
        node_left, node_right, node_leaf_offset, node_leaf_count,
        leaf_row_ids, keys, queries,
        out_topk_ids, out_topk_scores, out_decoded_rows, out_pruned_nodes,
        num_queries, num_keys, dim, top_k);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_kv_affine8_lut32_score_f32(
    const uint8_t* codes,
    const float* scales,
    const float* precomputed_m,
    const float* queries,
    float* out_scores,
    int32_t num_queries,
    int32_t num_keys,
    int32_t dim,
    es_stream_t stream)
{
    if (!codes || !queries || !out_scores) {
        return ES_ERR_INVALID_ARG;
    }
    if (precomputed_m == nullptr && scales == nullptr) {
        return ES_ERR_INVALID_ARG;
    }
    if (num_queries <= 0 || num_keys <= 0 || dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = reinterpret_cast<cudaStream_t>(stream);
    dim3 grid(static_cast<unsigned int>((num_keys + kLutThreads - 1) / kLutThreads),
              static_cast<unsigned int>(num_queries));
    kv_affine8_lut32_score_f32_kernel<<<grid, kLutThreads, 0, cu_stream>>>(
        codes, scales, precomputed_m, queries, out_scores,
        num_queries, num_keys, dim);

    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

}  // extern "C"
