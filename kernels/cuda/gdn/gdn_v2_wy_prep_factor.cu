#include "gdn_v2_wy_prep_common.cuh"

using namespace gdn_wy_prep_internal;

namespace {

__global__ void gdn_v2_all_conv_update_kernel(
    const half* __restrict__ qkv,
    half* __restrict__ dst_conv,
    const int32_t* __restrict__ d_slots,
    int32_t seqlen,
    int32_t width,
    int64_t conv_per_ls,
    int32_t slots, int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    int b = blockIdx.x;
    int col = blockIdx.y * blockDim.x + threadIdx.x;
    int slot = d_slots ? d_slots[b] : b;
    if (col < width && slot >= 0 && slot < slots) {
        int64_t ls = (int64_t)layer_idx * slots + slot;
        half* wdst = dst_conv + ls * conv_per_ls + (int64_t)col * GDN_K;
        int t_base = seqlen - GDN_K;
        #pragma unroll
        for (int p = 0; p < GDN_K; ++p) {
            int64_t tok = (int64_t)b * seqlen + (t_base + p);
            wdst[p] = qkv[tok * width + col];
        }
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// 2D-Parallel Halo-Split Conv1D+SiLU (half2/thread, zero __syncthreads()).
// ---------------------------------------------------------------------------
constexpr int kConvHaloMaxDevices = 16;
constexpr int kConvHaloMaxStreams = 32;

struct ConvHaloRetiredNode {
    void* ptr = nullptr;
    ConvHaloRetiredNode* next = nullptr;
};

struct ConvHaloStreamSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap = 0;
};

struct GdnConvHaloScratchTable {
    std::mutex mu;
    ConvHaloStreamSlot slots[kConvHaloMaxDevices][kConvHaloMaxStreams];
    ConvHaloRetiredNode* retired[kConvHaloMaxDevices] = {};
};

GdnConvHaloScratchTable& gdn_conv_halo_table() {
    static GdnConvHaloScratchTable s_tbl;
    return s_tbl;
}

void* gdn_ensure_conv_halo_scratch(size_t need_bytes, cudaStream_t cu_stream) {
    if (need_bytes == 0) return nullptr;
    int dev_id = 0;
    if (cudaGetDevice(&dev_id) != cudaSuccess || dev_id < 0 || dev_id >= kConvHaloMaxDevices) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing = (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
                               cap_status != cudaStreamCaptureStatusNone);
    GdnConvHaloScratchTable& tbl = gdn_conv_halo_table();
    std::lock_guard<std::mutex> lock(tbl.mu);

    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < kConvHaloMaxStreams; ++i) {
        if (tbl.slots[dev_id][i].valid) {
            if (tbl.slots[dev_id][i].stream == cu_stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }

    if (match >= 0) {
        ConvHaloStreamSlot& sl = tbl.slots[dev_id][match];
        if (sl.cap >= need_bytes && sl.ptr != nullptr) {
            if (is_capturing) sl.pinned_by_graph = true;
            return sl.ptr;
        }
        if (is_capturing) return nullptr;
        void* p = nullptr;
        if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
            (void)cudaGetLastError();
            return nullptr;
        }
        if (sl.ptr != nullptr) {
            if (cudaStreamSynchronize(cu_stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(p);
                return nullptr;
            }
            if (sl.pinned_by_graph) {
                tbl.retired[dev_id] = new ConvHaloRetiredNode{sl.ptr, tbl.retired[dev_id]};
            } else {
                (void)cudaFree(sl.ptr);
            }
        }
        sl.ptr = p;
        sl.cap = need_bytes;
        sl.pinned_by_graph = false;
        return sl.ptr;
    }

    if (free_idx < 0 || is_capturing) return nullptr;
    void* p = nullptr;
    if (cudaMalloc(&p, need_bytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    ConvHaloStreamSlot& sl = tbl.slots[dev_id][free_idx];
    sl.valid = true;
    sl.pinned_by_graph = false;
    sl.stream = cu_stream;
    sl.ptr = p;
    sl.cap = need_bytes;
    return sl.ptr;
}

__global__ __launch_bounds__(128)
void gdn_v2_conv1d_save_halo_kernel(
    const half* __restrict__ qkv,       // [bsz, total_seqlen, width]
    const half* __restrict__ src_conv,  // [layers * slots, width, GDN_K]
    const int32_t* __restrict__ d_slots,
    half* __restrict__ halo,            // [bsz, num_chunks + 1, 3, width]
    int32_t tok_offset,
    int32_t total_seqlen,
    int32_t num_chunks,
    int32_t width,
    int64_t conv_per_ls,
    int32_t slots,
    int32_t layer_idx,
    int32_t save_tail)
{
    es_internal::es_pdl_wait();
    const int c2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ch = blockIdx.y;  // 0..num_chunks
    const int b  = blockIdx.z;
    const int c  = c2 * 2;

    const int slot = d_slots ? d_slots[b] : b;
    if (c + 1 < width && slot >= 0 && slot < slots) {
        if (ch < num_chunks || save_tail) {
            const int64_t ls = (int64_t)layer_idx * slots + slot;
            const half* cs = src_conv + ls * conv_per_ls;
            const int base_t = (ch < num_chunks)
                ? (tok_offset + ch * GDN_WY_CHUNK - (GDN_K - 1))
                : (total_seqlen - (GDN_K - 1));
            const int64_t halo_ch_base = ((int64_t)b * (num_chunks + 1) + ch) * (GDN_K - 1);

            #pragma unroll
            for (int k = 0; k < GDN_K - 1; ++k) {
                const int src_t = base_t + k;
                half2 v2;
                if (src_t < 0) {
                    const half v0 = cs[(int64_t)(c + 0) * GDN_K + (GDN_K + src_t)];
                    const half v1 = cs[(int64_t)(c + 1) * GDN_K + (GDN_K + src_t)];
                    v2 = __halves2half2(v0, v1);
                } else {
                    const int64_t tok = (int64_t)b * total_seqlen + src_t;
                    v2 = *reinterpret_cast<const half2*>(qkv + tok * width + c);
                }
                *reinterpret_cast<half2*>(halo + (halo_ch_base + k) * width + c) = v2;
            }
        }
    }
    gdn_pdl_trigger();
}

__global__ __launch_bounds__(128)
void gdn_v2_conv1d_silu_par_kernel(
    const half* __restrict__ qkv,       // [bsz, total_seqlen, width]
    const half* __restrict__ src_conv,  // [layers * slots, width, GDN_K]
    const half* __restrict__ conv_w,    // [width, GDN_K]
    const half* __restrict__ conv_b,    // [width] (nullable)
    const half* __restrict__ halo,      // [bsz, num_chunks + 1, 3, width]
    const int32_t* __restrict__ d_slots,
    float* __restrict__ qk_f32,         // [bsz, seg_len, 2 * k_heads * k_dim]
    half* __restrict__ v_act,           // [bsz, v_heads, seg_len, v_dim]
    half* __restrict__ dst_conv,        // [layers * slots, width, GDN_K] (nullable)
    int32_t tok_offset,
    int32_t seg_len,
    int32_t total_seqlen,
    int32_t num_chunks,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int64_t conv_per_ls,
    int32_t slots,
    int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    const int c2 = blockIdx.x * blockDim.x + threadIdx.x;
    const int ch = blockIdx.y;  // 0..num_chunks - 1
    const int b  = blockIdx.z;
    const int c  = c2 * 2;

    const int qk_width = 2 * k_heads * k_dim;
    const int width = qk_width + v_heads * v_dim;
    const int slot = d_slots ? d_slots[b] : b;

    if (c + 1 < width && slot >= 0 && slot < slots) {
        const half* wr = conv_w + (int64_t)c * GDN_K;
        float2 w01_a, w23_a, w01_b, w23_b;
        if (((uintptr_t)wr & 15u) == 0u) {
            const uint4 w4 = *reinterpret_cast<const uint4*>(wr);
            const half2* wp = reinterpret_cast<const half2*>(&w4);
            w01_a = __half22float2(wp[0]);
            w23_a = __half22float2(wp[1]);
            w01_b = __half22float2(wp[2]);
            w23_b = __half22float2(wp[3]);
        } else {
            w01_a = make_float2(__half2float(wr[0]), __half2float(wr[1]));
            w23_a = make_float2(__half2float(wr[2]), __half2float(wr[3]));
            w01_b = make_float2(__half2float(wr[4]), __half2float(wr[5]));
            w23_b = make_float2(__half2float(wr[6]), __half2float(wr[7]));
        }

        float b_a = 0.0f, b_b = 0.0f;
        if (conv_b) {
            if (((uintptr_t)conv_b & 3u) == 0u) {
                const float2 bf = __half22float2(*reinterpret_cast<const half2*>(conv_b + c));
                b_a = bf.x;
                b_b = bf.y;
            } else {
                b_a = __half2float(conv_b[c]);
                b_b = __half2float(conv_b[c + 1]);
            }
        }

        const int64_t halo_ch_base = ((int64_t)b * (num_chunks + 1) + ch) * (GDN_K - 1);
        float2 h0 = __half22float2(*reinterpret_cast<const half2*>(halo + (halo_ch_base + 0) * width + c));
        float2 h1 = __half22float2(*reinterpret_cast<const half2*>(halo + (halo_ch_base + 1) * width + c));
        float2 h2 = __half22float2(*reinterpret_cast<const half2*>(halo + (halo_ch_base + 2) * width + c));

        const int t0 = ch * GDN_WY_CHUNK;
        int clen = seg_len - t0;
        if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

        if (c < qk_width) {
            float* qk_dst = qk_f32 + ((int64_t)b * seg_len + t0) * qk_width + c;
            for (int u = 0; u < clen; ++u) {
                const int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u);
                const float2 cur = __half22float2(*reinterpret_cast<const half2*>(qkv + tok * width + c));
                const float acc_a = ((h0.x * w01_a.x + h1.x * w01_a.y) + (h2.x * w23_a.x + cur.x * w23_a.y)) + b_a;
                const float acc_b = ((h0.y * w01_b.x + h1.y * w01_b.y) + (h2.y * w23_b.x + cur.y * w23_b.y)) + b_b;
                *reinterpret_cast<float2*>(qk_dst + (int64_t)u * qk_width) =
                    make_float2(silu_f(acc_a), silu_f(acc_b));
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
        } else {
            const int v_off = c - qk_width;
            const int vh = v_off / v_dim;
            const int vd = v_off - vh * v_dim;
            half* v_dst = v_act + (((int64_t)b * v_heads + vh) * seg_len + t0) * v_dim + vd;
            for (int u = 0; u < clen; ++u) {
                const int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u);
                const float2 cur = __half22float2(*reinterpret_cast<const half2*>(qkv + tok * width + c));
                const float acc_a = ((h0.x * w01_a.x + h1.x * w01_a.y) + (h2.x * w23_a.x + cur.x * w23_a.y)) + b_a;
                const float acc_b = ((h0.y * w01_b.x + h1.y * w01_b.y) + (h2.y * w23_b.x + cur.y * w23_b.y)) + b_b;
                *reinterpret_cast<half2*>(v_dst + (int64_t)u * v_dim) =
                    __floats2half2_rn(silu_f(acc_a), silu_f(acc_b));
                h0 = h1;
                h1 = h2;
                h2 = cur;
            }
        }

        if (ch == num_chunks - 1 && dst_conv != nullptr) {
            const int64_t ls = (int64_t)layer_idx * slots + slot;
            half* wdst_a = dst_conv + ls * conv_per_ls + (int64_t)(c + 0) * GDN_K;
            half* wdst_b = dst_conv + ls * conv_per_ls + (int64_t)(c + 1) * GDN_K;
            half2 t_m4;
            if (total_seqlen < GDN_K) {
                const half* cs = src_conv + ls * conv_per_ls;
                t_m4 = __halves2half2(
                    cs[(int64_t)(c + 0) * GDN_K + total_seqlen],
                    cs[(int64_t)(c + 1) * GDN_K + total_seqlen]);
            } else {
                const int64_t tok_m4 = (int64_t)b * total_seqlen + (total_seqlen - GDN_K);
                t_m4 = *reinterpret_cast<const half2*>(qkv + tok_m4 * width + c);
            }
            const int64_t tail_base = ((int64_t)b * (num_chunks + 1) + num_chunks) * (GDN_K - 1);
            const half2 t_m3 = *reinterpret_cast<const half2*>(halo + (tail_base + 0) * width + c);
            const half2 t_m2 = *reinterpret_cast<const half2*>(halo + (tail_base + 1) * width + c);
            const half2 t_m1 = *reinterpret_cast<const half2*>(halo + (tail_base + 2) * width + c);
            if (((uintptr_t)wdst_a & 3u) == 0u) {
                *reinterpret_cast<half2*>(wdst_a + 0) = __halves2half2(__low2half(t_m4), __low2half(t_m3));
                *reinterpret_cast<half2*>(wdst_a + 2) = __halves2half2(__low2half(t_m2), __low2half(t_m1));
                *reinterpret_cast<half2*>(wdst_b + 0) = __halves2half2(__high2half(t_m4), __high2half(t_m3));
                *reinterpret_cast<half2*>(wdst_b + 2) = __halves2half2(__high2half(t_m2), __high2half(t_m1));
            } else {
                wdst_a[0] = __low2half(t_m4);  wdst_a[1] = __low2half(t_m3);
                wdst_a[2] = __low2half(t_m2);  wdst_a[3] = __low2half(t_m1);
                wdst_b[0] = __high2half(t_m4); wdst_b[1] = __high2half(t_m3);
                wdst_b[2] = __high2half(t_m2); wdst_b[3] = __high2half(t_m1);
            }
        }
    }
    gdn_pdl_trigger();
}

__global__ __launch_bounds__(128)
void gdn_v2_wy_stage1_norm_gate_kernel(
    const float* __restrict__ qk_f32,   // [bsz, seg_len, 2 * k_heads * k_dim]
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ q_norm,          // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ k_norm,          // [bsz, k_heads, seg_len, k_dim] FP16
    float* __restrict__ g_cumsum,       // [bsz, v_heads, seg_len] FP32
    float* __restrict__ beta_out,       // [bsz, v_heads, seg_len] FP32
    int32_t tok_offset,
    int32_t seg_len,
    int32_t total_seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads,
    int32_t slots)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q2[2][4];
    __shared__ float sh_k2[2][4];
    __shared__ float sh_g_w0;

    const int c = blockIdx.x;
    const int by = blockIdx.y;
    const int b = blockIdx.z;
    const int tid = threadIdx.x;

    const int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    const int t0 = c * GDN_WY_CHUNK;
    int clen = seg_len - t0;
    if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

    if (by < k_heads) {
        const int kg = by;
        const int lane = tid & 31;
        const int warp_id = tid >> 5;
        const bool active = (tid < k_dim);
        const int qk_width = 2 * k_heads * k_dim;
        const int qci = q_col(kg, tid, k_heads, k_dim);
        const int kci = k_col(kg, tid, k_heads, k_dim);
        const float q_scale = rsqrtf((float)k_dim);
        const int64_t qk_base = (((int64_t)b * k_heads + kg) * seg_len + t0) * k_dim;
        const bool vec2_store = ((k_dim & 1) == 0) && (((uintptr_t)q_norm & 3u) == 0u) && (((uintptr_t)k_norm & 3u) == 0u);

        for (int u = 0; u < clen; ++u) {
            float qv = 0.0f, kv = 0.0f;
            if (active) {
                const float* row = qk_f32 + ((int64_t)b * seg_len + (t0 + u)) * qk_width;
                qv = row[qci];
                kv = row[kci];
            }
            float q2 = qv * qv;
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            }
            const int buf = u & 1;
            if (lane == 0) {
                sh_q2[buf][warp_id] = q2;
                sh_k2[buf][warp_id] = k2;
            }
            __syncthreads();

            float q_out = 0.0f, k_out = 0.0f;
            if (active) {
                const float qn = (sh_q2[buf][0] + sh_q2[buf][1]) + (sh_q2[buf][2] + sh_q2[buf][3]);
                const float kn = (sh_k2[buf][0] + sh_k2[buf][1]) + (sh_k2[buf][2] + sh_k2[buf][3]);
                q_out = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
                k_out = kv * rsqrtf(kn + 1e-6f);
            }
            if (vec2_store) {
                const float q_hi = __shfl_down_sync(0xFFFFFFFFu, q_out, 1);
                const float k_hi = __shfl_down_sync(0xFFFFFFFFu, k_out, 1);
                if (active && ((tid & 1) == 0)) {
                    const int64_t dst_off = qk_base + (int64_t)u * k_dim + tid;
                    *reinterpret_cast<half2*>(q_norm + dst_off) = __floats2half2_rn(q_out, q_hi);
                    *reinterpret_cast<half2*>(k_norm + dst_off) = __floats2half2_rn(k_out, k_hi);
                }
            } else if (active) {
                const int64_t dst_off = qk_base + (int64_t)u * k_dim + tid;
                q_norm[dst_off] = __float2half_rn(q_out);
                k_norm[dst_off] = __float2half_rn(k_out);
            }
        }
        gdn_pdl_trigger();
        return;
    }

    const int h = by - k_heads;
    float g_val = 0.0f;
    float b_val = 0.0f;
    if (tid < GDN_WY_CHUNK) {
        if (tid < clen) {
            const int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + tid);
            const float a_in = __half2float(a_proj[tok * v_heads + h]);
            const float b_in = __half2float(b_proj[tok * v_heads + h]);
            g_val = -gdn_wy_exp2_approx(A_log[h] * GDN_WY_LOG2E) * softplus_f(a_in + dt_bias[h]);
            b_val = sigmoid_f(b_in);
        }
        const int lane = tid & 31;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            const float prev = __shfl_up_sync(0xFFFFFFFFu, g_val, offset);
            if (lane >= offset) g_val += prev;
        }
        if (tid == 31) sh_g_w0 = g_val;
    }
    __syncthreads();
    if (tid < clen) {
        if (tid >= 32) g_val += sh_g_w0;
        const int64_t bh_t = ((int64_t)b * v_heads + h) * seg_len + (t0 + tid);
        g_cumsum[bh_t] = g_val;
        beta_out[bh_t] = b_val;
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// WY Stage 1 — Parallel Causal Conv1d + SiLU + L2-Norm + Gate/Beta Prep.
// grid = (num_chunks, num_k_heads + num_v_heads, bsz), block = 128 (4 warps).
//   blockIdx.y < num_k_heads: computes q_norm, k_norm for k-head kg.
//   blockIdx.y >= num_k_heads: computes v_act, per-chunk g_cumsum, beta_out
//     for v-head h = blockIdx.y - num_k_heads.
// src_conv is read-only here; gdn_v2_all_conv_update_kernel persists dst_conv.
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(128, 8)
void gdn_v2_wy_stage1_prep_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const half* __restrict__ src_conv,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    const int32_t* __restrict__ d_slots,
    half* __restrict__ q_norm,        // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ k_norm,        // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ v_act,         // [bsz, v_heads, seg_len, v_dim] FP16
    float* __restrict__ g_cumsum,     // [bsz, v_heads, seg_len] FP32
    float* __restrict__ beta_out,     // [bsz, v_heads, seg_len] FP32
    int32_t tok_offset,
    int32_t seg_len,
    int32_t total_seqlen,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int64_t conv_per_ls,
    int32_t slots, int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    __shared__ float sh_q2[2][4];
    __shared__ float sh_k2[2][4];
    __shared__ float sh_g_w0;

    int c = blockIdx.x;
    int by = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;

    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int t0 = c * GDN_WY_CHUNK;
    int clen = seg_len - t0;
    if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

    int width = 2 * k_heads * k_dim + v_heads * v_dim;
    int64_t ls = (int64_t)layer_idx * slots + slot;
    const half* cs = src_conv + ls * conv_per_ls;

    if (by < k_heads) {
        int kg = by;
        int lane = tid & 31;
        int warp_id = tid >> 5;
        bool active = (tid < k_dim);

        int qci = q_col(kg, tid, k_heads, k_dim);
        int kci = k_col(kg, tid, k_heads, k_dim);

        float cq[GDN_K] = {0, 0, 0, 0};
        float ck[GDN_K] = {0, 0, 0, 0};

        if (active) {
            #pragma unroll
            for (int p = 1; p < GDN_K; ++p) {
                int src_t = (tok_offset + t0) + p - GDN_K;
                if (src_t < 0) {
                    cq[p] = __half2float(cs[(int64_t)qci * GDN_K + (GDN_K + src_t)]);
                    ck[p] = __half2float(cs[(int64_t)kci * GDN_K + (GDN_K + src_t)]);
                } else {
                    int64_t tok = (int64_t)b * total_seqlen + src_t;
                    cq[p] = __half2float(qkv[tok * width + qci]);
                    ck[p] = __half2float(qkv[tok * width + kci]);
                }
            }
        }

        float q_scale = rsqrtf((float)k_dim);
        int64_t qk_base = (((int64_t)b * k_heads + kg) * seg_len + t0) * k_dim;
        bool vec2_store = ((k_dim & 1) == 0) && (((uintptr_t)q_norm & 3u) == 0u) && (((uintptr_t)k_norm & 3u) == 0u);

        for (int u = 0; u < clen; ++u) {
            float qv = 0.0f, kv = 0.0f;
            if (active) {
                int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u);
                const half* row = qkv + tok * width;
                cq[0] = cq[1]; cq[1] = cq[2]; cq[2] = cq[3]; cq[3] = __half2float(row[qci]);
                ck[0] = ck[1]; ck[1] = ck[2]; ck[2] = ck[3]; ck[3] = __half2float(row[kci]);
                const half* qwr = conv_w + (int64_t)qci * GDN_K;
                const half* kwr = conv_w + (int64_t)kci * GDN_K;
                float bq = conv_b ? __half2float(__ldg(&conv_b[qci])) : 0.0f;
                float bk = conv_b ? __half2float(__ldg(&conv_b[kci])) : 0.0f;
                float q_acc = bq, k_acc = bk;
                if ((((uintptr_t)qwr | (uintptr_t)kwr) & 7u) == 0u) {
                    uint2 qw = __ldg(reinterpret_cast<const uint2*>(qwr));
                    uint2 kw = __ldg(reinterpret_cast<const uint2*>(kwr));
                    float2 qf0 = __half22float2(*reinterpret_cast<const half2*>(&qw.x));
                    float2 qf1 = __half22float2(*reinterpret_cast<const half2*>(&qw.y));
                    float2 kf0 = __half22float2(*reinterpret_cast<const half2*>(&kw.x));
                    float2 kf1 = __half22float2(*reinterpret_cast<const half2*>(&kw.y));
                    q_acc += (cq[0]*qf0.x + cq[1]*qf0.y) + (cq[2]*qf1.x + cq[3]*qf1.y);
                    k_acc += (ck[0]*kf0.x + ck[1]*kf0.y) + (ck[2]*kf1.x + ck[3]*kf1.y);
                } else {
                    #pragma unroll
                    for (int p = 0; p < GDN_K; ++p) {
                        q_acc += cq[p] * __half2float(__ldg(&qwr[p]));
                        k_acc += ck[p] * __half2float(__ldg(&kwr[p]));
                    }
                }
                qv = silu_f(q_acc);
                kv = silu_f(k_acc);
            }

            float q2 = qv * qv;
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                q2 += __shfl_xor_sync(0xFFFFFFFFu, q2, mask);
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            }
            int buf = u & 1;
            if (lane == 0) {
                sh_q2[buf][warp_id] = q2;
                sh_k2[buf][warp_id] = k2;
            }
            __syncthreads();

            float q_out = 0.0f, k_out = 0.0f;
            if (active) {
                float qn = (sh_q2[buf][0] + sh_q2[buf][1]) + (sh_q2[buf][2] + sh_q2[buf][3]);
                float kn = (sh_k2[buf][0] + sh_k2[buf][1]) + (sh_k2[buf][2] + sh_k2[buf][3]);
                q_out = (qv * rsqrtf(qn + 1e-6f)) * q_scale;
                k_out = kv * rsqrtf(kn + 1e-6f);
            }
            if (vec2_store) {
                float q_hi = __shfl_down_sync(0xFFFFFFFFu, q_out, 1);
                float k_hi = __shfl_down_sync(0xFFFFFFFFu, k_out, 1);
                if (active && ((tid & 1) == 0)) {
                    int64_t dst_off = qk_base + (int64_t)u * k_dim + tid;
                    *reinterpret_cast<half2*>(q_norm + dst_off) = __floats2half2_rn(q_out, q_hi);
                    *reinterpret_cast<half2*>(k_norm + dst_off) = __floats2half2_rn(k_out, k_hi);
                }
            } else if (active) {
                int64_t dst_off = qk_base + (int64_t)u * k_dim + tid;
                q_norm[dst_off] = __float2half_rn(q_out);
                k_norm[dst_off] = __float2half_rn(k_out);
            }
        }
        gdn_pdl_trigger();
        return;
    }

    // V-head CTA: compute 64-wide g_cumsum + beta_out (warps 0..1) and v_act FP16 (all threads).
    int h = by - k_heads;
    float g_val = 0.0f;
    float b_val = 0.0f;
    if (tid < GDN_WY_CHUNK) {
        if (tid < clen) {
            int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + tid);
            float a_in = __half2float(a_proj[tok * v_heads + h]);
            float b_in = __half2float(b_proj[tok * v_heads + h]);
            g_val = -gdn_wy_exp2_approx(A_log[h] * GDN_WY_LOG2E) * softplus_f(a_in + dt_bias[h]);
            b_val = sigmoid_f(b_in);
        }
        int lane = tid & 31;
        #pragma unroll
        for (int offset = 1; offset < 32; offset <<= 1) {
            float prev = __shfl_up_sync(0xFFFFFFFFu, g_val, offset);
            if (lane >= offset) g_val += prev;
        }
        if (tid == 31) sh_g_w0 = g_val;
    }
    __syncthreads();
    if (tid < clen) {
        if (tid >= 32) g_val += sh_g_w0;
        int64_t bh_t = ((int64_t)b * v_heads + h) * seg_len + (t0 + tid);
        g_cumsum[bh_t] = g_val;
        beta_out[bh_t] = b_val;
    }

    bool v_active = (tid < v_dim);
    int cvc = v_active ? v_col(h, tid, k_heads, k_dim, v_dim) : 0;
    float cv[GDN_K] = {0, 0, 0, 0};

    if (v_active) {
        #pragma unroll
        for (int p = 1; p < GDN_K; ++p) {
            int src_t = (tok_offset + t0) + p - GDN_K;
            if (src_t < 0) {
                cv[p] = __half2float(cs[(int64_t)cvc * GDN_K + (GDN_K + src_t)]);
            } else {
                int64_t tok = (int64_t)b * total_seqlen + src_t;
                cv[p] = __half2float(qkv[tok * width + cvc]);
            }
        }
    }

    int64_t v_base = (((int64_t)b * v_heads + h) * seg_len + t0) * v_dim;
    bool vec2_v = ((v_dim & 1) == 0) && (((uintptr_t)v_act & 3u) == 0u);
    for (int u = 0; u < clen; ++u) {
        float vv = 0.0f;
        if (v_active) {
            int64_t tok = (int64_t)b * total_seqlen + (tok_offset + t0 + u);
            cv[0] = cv[1]; cv[1] = cv[2]; cv[2] = cv[3]; cv[3] = __half2float(qkv[tok * width + cvc]);
            const half* wr = conv_w + (int64_t)cvc * GDN_K;
            float wv0 = __half2float(__ldg(&wr[0])), wv1 = __half2float(__ldg(&wr[1]));
            float wv2 = __half2float(__ldg(&wr[2])), wv3 = __half2float(__ldg(&wr[3]));
            float bv = conv_b ? __half2float(__ldg(&conv_b[cvc])) : 0.0f;
            vv = silu_f(((cv[0]*wv0 + cv[1]*wv1) + (cv[2]*wv2 + cv[3]*wv3)) + bv);
        }
        if (vec2_v) {
            float vv_hi = __shfl_down_sync(0xFFFFFFFFu, vv, 1);
            if (v_active && ((tid & 1) == 0)) {
                *reinterpret_cast<half2*>(v_act + v_base + (int64_t)u * v_dim + tid) =
                    __floats2half2_rn(vv, vv_hi);
            }
        } else if (v_active) {
            v_act[v_base + (int64_t)u * v_dim + tid] = __float2half_rn(vv);
        }
    }
    gdn_pdl_trigger();
}

__global__ __launch_bounds__(256, 2)
void gdn_v2_wy_stage2_factor_kernel(
    const half* __restrict__ q_norm,      // [bsz, k_heads, seg_len, k_dim] FP16
    const half* __restrict__ k_norm,      // [bsz, k_heads, seg_len, k_dim] FP16
    half* __restrict__ v_u_inout,         // in: v_act, out: u_wy [bsz, v_heads, seg_len, v_dim] FP16
    const float* __restrict__ g_cumsum,   // [bsz, v_heads, seg_len] FP32
    const float* __restrict__ beta_in,    // [bsz, v_heads, seg_len] FP32
    half* __restrict__ w_wy,              // [bsz, v_heads, seg_len, k_dim] FP16
    half* __restrict__ m_qk,              // [bsz, v_heads, num_chunks, 64, 64] FP16 (nullable: Stage 3 computes on-the-fly)
    const int32_t* __restrict__ d_slots,
    int32_t seg_len,
    int32_t num_chunks,
    int32_t k_heads, int32_t k_dim,
    int32_t v_heads, int32_t v_dim,
    int32_t group_factor,
    int32_t slots)
{
    es_internal::es_pdl_wait();
    extern __shared__ char smem_raw[];
    GdnWyStage2Smem& sm = *reinterpret_cast<GdnWyStage2Smem*>(smem_raw);

    int c = blockIdx.x;
    int h = blockIdx.y;
    int b = blockIdx.z;
    int tid = threadIdx.x;
    int warp_id = tid >> 5;
    int lane = tid & 31;
    int group_id = lane >> 2;
    int t_in_grp = lane & 3;

    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) {
        gdn_pdl_trigger();
        return;
    }

    int kg = h / group_factor;
    int t0 = c * GDN_WY_CHUNK;
    int clen = seg_len - t0;
    if (clen > GDN_WY_CHUNK) clen = GDN_WY_CHUNK;

    // Async-load K_c [64, k_dim] into XOR-swizzled sm.sh_KV while loading sh_g/sh_beta/sh_beta_eg.
    int64_t qk_base = (((int64_t)b * k_heads + kg) * seg_len + t0) * k_dim;
    const bool k_vec8_ok = (k_dim == GDN_MAX_D) && (((uintptr_t)k_norm & 15u) == 0u);
    {
        int r_base = tid >> 4;        // 0..15
        int c_off = (tid & 15) << 3;  // 0, 8, ..., 120
        #pragma unroll
        for (int u = r_base; u < GDN_WY_CHUNK; u += 16) {
            int sw_c = gdn_swiz128_col(u, c_off);
            if (u < clen) {
                const half* k_row = k_norm + qk_base + (int64_t)u * k_dim;
                if (k_vec8_ok) {
                    gdn_cp_async_cg_16(&sm.sh_KV[u][sw_c], k_row + c_off);
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = c_off + e;
                        sm.sh_KV[u][sw_c + e] = (d < k_dim) ? k_row[d] : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_KV[u][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    int64_t bh_g_base = ((int64_t)b * v_heads + h) * seg_len + t0;
    if (tid < GDN_WY_CHUNK) {
        if (tid < clen) {
            float gv = g_cumsum[bh_g_base + tid] * GDN_WY_LOG2E;
            float bv = beta_in[bh_g_base + tid];
            sm.sh_g[tid] = gv;
            sm.sh_beta[tid] = bv;
            sm.sh_beta_eg[tid] = bv * gdn_wy_exp2_approx(fminf(gv, 0.0f));
        } else {
            sm.sh_g[tid] = 0.0f;
            sm.sh_beta[tid] = 0.0f;
            sm.sh_beta_eg[tid] = 0.0f;
        }
    }
    if (k_vec8_ok) gdn_cp_async_wait_all();
    __syncthreads();

    // Phase 1: Strictly lower-triangular A[i][j] = beta[i] * exp(g[i] - g[j]) * (k[i] . k[j])
    // via Tensor Core K[64, 128] @ K^T[128, 64] (4x2 warp grid, 4 m16n8 tiles per warp).
    const int warp_m = warp_id >> 1;    // 0..3
    const int warp_n = warp_id & 1;     // 0..1
    const int m_tile = warp_m * 16;
    const int n_warp_c = warp_n * 32;
    const int a_ld_row = m_tile + (lane & 15);
    const int a_ld_col_off = (lane >> 4) * 8;
    const int b_ld_col_off = ((lane >> 3) & 1) * 8;
    const int r0_p1 = m_tile + group_id;
    const int r1_p1 = r0_p1 + 8;
    const float beta_r0 = sm.sh_beta[r0_p1];
    const float beta_r1 = sm.sh_beta[r1_p1];
    const float g_r0 = sm.sh_g[r0_p1];
    const float g_r1 = sm.sh_g[r1_p1];

    #pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
        int n_tile = n_warp_c + nt * 8;
        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
        if (n_tile < m_tile + 16) {
            int b_ld_row = n_tile + (lane & 7);
            #pragma unroll
            for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                if (ks >= k_dim) break;
                uint32_t a0, a1, a2, a3, b0, b1;
                gdn_ldmatrix_x4(a0, a1, a2, a3,
                                gdn_smem_u32addr(&sm.sh_KV[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                gdn_ldmatrix_x2(b0, b1,
                                gdn_smem_u32addr(&sm.sh_KV[b_ld_row][gdn_swiz128_col(b_ld_row, ks + b_ld_col_off)]));
                gdn_mma_m16n8k16_f32_f16(c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3);
            }
        }
        int j0 = n_tile + (t_in_grp << 1);
        int j1 = j0 + 1;
        float g_j0 = sm.sh_g[j0];
        float g_j1 = sm.sh_g[j1];
        sm.sh_aux.A[r0_p1][gdn_swiz64f_col(r0_p1, j0)] = (r0_p1 < clen && j0 < r0_p1) ? (beta_r0 * gdn_wy_exp2_approx(fminf(g_r0 - g_j0, 0.0f)) * c0) : 0.0f;
        sm.sh_aux.A[r0_p1][gdn_swiz64f_col(r0_p1, j1)] = (r0_p1 < clen && j1 < r0_p1) ? (beta_r0 * gdn_wy_exp2_approx(fminf(g_r0 - g_j1, 0.0f)) * c1) : 0.0f;
        sm.sh_aux.A[r1_p1][gdn_swiz64f_col(r1_p1, j0)] = (r1_p1 < clen && j0 < r1_p1) ? (beta_r1 * gdn_wy_exp2_approx(fminf(g_r1 - g_j0, 0.0f)) * c2) : 0.0f;
        sm.sh_aux.A[r1_p1][gdn_swiz64f_col(r1_p1, j1)] = (r1_p1 < clen && j1 < r1_p1) ? (beta_r1 * gdn_wy_exp2_approx(fminf(g_r1 - g_j1, 0.0f)) * c3) : 0.0f;
    }

    // Initialize T = I while syncing A.
    for (int idx = tid; idx < GDN_WY_CHUNK * GDN_WY_CHUNK; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        sm.sh_T[r][gdn_swiz64f_col(r, col)] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Phase 2: Exact 64x64 FP32 lower-triangular inversion T = (I + A)^{-1}.
    // Step 2a: Warps 0..3 invert the four 16x16 diagonal blocks in parallel.
    if (warp_id < 4) {
        int blk_off = warp_id * 16;
        int j = lane;
        for (int r = 1; r < 16; ++r) {
            if (j < r) {
                float sum = 0.0f;
                int row_r = blk_off + r;
                int col_j = blk_off + j;
                for (int m = j; m < r; ++m) {
                    int row_m = blk_off + m;
                    sum = fmaf(sm.sh_aux.A[row_r][gdn_swiz64f_col(row_r, row_m)],
                               sm.sh_T[row_m][gdn_swiz64f_col(row_m, col_j)], sum);
                }
                sm.sh_T[row_r][gdn_swiz64f_col(row_r, col_j)] = -sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Step 2b: Off-diagonal 16x16 blocks T_10 = -T_11 * A_10 * T_00 and T_32 = -T_33 * A_32 * T_22.
    {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int off = (idx >> 8) * 32;
            int r = (idx >> 4) & 15;
            int col = idx & 15;
            int row_r = off + 16 + r;
            int col_c = off + col;
            float b_val = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m >= col) {
                    int row_m = off + m;
                    b_val = fmaf(sm.sh_aux.A[row_r][gdn_swiz64f_col(row_r, row_m)],
                                 sm.sh_T[row_m][gdn_swiz64f_col(row_m, col_c)], b_val);
                }
            }
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col_c)] = b_val;
        }
    }
    __syncthreads();
    {
        float tv[2];
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int off = (idx >> 8) * 32;
            int r = (idx >> 4) & 15;
            int col = idx & 15;
            int row_r = off + 16 + r;
            int col_c = off + col;
            float t_val = 0.0f;
            #pragma unroll
            for (int m = 0; m < 16; ++m) {
                if (m <= r) {
                    int row_m = off + 16 + m;
                    t_val = fmaf(sm.sh_T[row_r][gdn_swiz64f_col(row_r, row_m)],
                                 sm.sh_T[row_m][gdn_swiz64f_col(row_m, col_c)], t_val);
                }
            }
            tv[p] = -t_val;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int idx = tid + p * 256;
            int off = (idx >> 8) * 32;
            int r = (idx >> 4) & 15;
            int col = idx & 15;
            int row_r = off + 16 + r;
            int col_c = off + col;
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col_c)] = tv[p];
        }
    }
    __syncthreads();

    // Step 2c: Off-diagonal 32x32 quadrant T_bot_top = -T_bot * A_bot_top * T_top.
    {
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 5;
            int col = idx & 31;
            int row_r = 32 + r;
            float b_val = 0.0f;
            for (int m = col; m < 32; ++m) {
                b_val = fmaf(sm.sh_aux.A[row_r][gdn_swiz64f_col(row_r, m)],
                             sm.sh_T[m][gdn_swiz64f_col(m, col)], b_val);
            }
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col)] = b_val;
        }
    }
    __syncthreads();
    {
        float tv[4];
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 5;
            int col = idx & 31;
            int row_r = 32 + r;
            float t_val = 0.0f;
            for (int m = 0; m <= r; ++m) {
                int row_m = 32 + m;
                t_val = fmaf(sm.sh_T[row_r][gdn_swiz64f_col(row_r, row_m)],
                             sm.sh_T[row_m][gdn_swiz64f_col(row_m, col)], t_val);
            }
            tv[p] = -t_val;
        }
        __syncthreads();
        #pragma unroll
        for (int p = 0; p < 4; ++p) {
            int idx = tid + p * 256;
            int r = idx >> 5;
            int col = idx & 31;
            int row_r = 32 + r;
            sm.sh_T[row_r][gdn_swiz64f_col(row_r, col)] = tv[p];
        }
    }
    __syncthreads();

    // Phase 3: Prepare T_w[i, j] = T[i, j] * beta[j] * exp(g[j]) in sm.sh_aux.Th
    // and compute W[64, k_dim] = T_w @ K via Tensor Cores.
    for (int idx = tid; idx < GDN_WY_CHUNK * GDN_WY_CHUNK; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        float tw = (r < clen && col <= r) ? (sm.sh_T[r][gdn_swiz64f_col(r, col)] * sm.sh_beta_eg[col]) : 0.0f;
        sm.sh_aux.Th[r][col] = __float2half_rn(tw);
    }
    __syncthreads();

    const int n_warp_d = warp_n * 64;
    const int kv_ld_row_off = lane & 15;
    const int kv_ld_col_off = (lane >> 4) * 8;
    int64_t w_base = (((int64_t)b * v_heads + h) * seg_len + t0) * k_dim;
    const bool w_vec2_ok = ((k_dim & 1) == 0) && (((uintptr_t)w_wy & 3u) == 0u);
    if (m_tile < clen && n_warp_d < k_dim) {
        int r0 = m_tile + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int n_off = 0; n_off < 64; n_off += 16) {
            int col_base = n_warp_d + n_off;
            if (col_base >= k_dim) break;
            float w0_0 = 0.0f, w1_0 = 0.0f, w2_0 = 0.0f, w3_0 = 0.0f;
            float w0_1 = 0.0f, w1_1 = 0.0f, w2_1 = 0.0f, w3_1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
                if (ks > m_tile || ks >= clen) break;
                uint32_t ta0, ta1, ta2, ta3, kb0, kb1, kb2, kb3;
                gdn_ldmatrix_x4(ta0, ta1, ta2, ta3,
                                gdn_smem_u32addr(&sm.sh_aux.Th[a_ld_row][ks + a_ld_col_off]));
                int kvr = ks + kv_ld_row_off;
                gdn_ldmatrix_x4_trans(kb0, kb1, kb2, kb3,
                                      gdn_smem_u32addr(&sm.sh_KV[kvr][gdn_swiz128_col(kvr, col_base + kv_ld_col_off)]));
                gdn_mma_m16n8k16_f32_f16(w0_0, w1_0, w2_0, w3_0, ta0, ta1, ta2, ta3, kb0, kb1, w0_0, w1_0, w2_0, w3_0);
                gdn_mma_m16n8k16_f32_f16(w0_1, w1_1, w2_1, w3_1, ta0, ta1, ta2, ta3, kb2, kb3, w0_1, w1_1, w2_1, w3_1);
            }
            int d0 = col_base + (t_in_grp << 1);
            int d2 = d0 + 8;
            if (r0 < clen) {
                half* wr0 = w_wy + w_base + (int64_t)r0 * k_dim;
                if (w_vec2_ok && d2 + 1 < k_dim) {
                    *reinterpret_cast<half2*>(wr0 + d0) = __floats2half2_rn(w0_0, w1_0);
                    *reinterpret_cast<half2*>(wr0 + d2) = __floats2half2_rn(w0_1, w1_1);
                } else {
                    if (d0 < k_dim) wr0[d0] = __float2half_rn(w0_0);
                    if (d0 + 1 < k_dim) wr0[d0 + 1] = __float2half_rn(w1_0);
                    if (d2 < k_dim) wr0[d2] = __float2half_rn(w0_1);
                    if (d2 + 1 < k_dim) wr0[d2 + 1] = __float2half_rn(w1_1);
                }
            }
            if (r1 < clen) {
                half* wr1 = w_wy + w_base + (int64_t)r1 * k_dim;
                if (w_vec2_ok && d2 + 1 < k_dim) {
                    *reinterpret_cast<half2*>(wr1 + d0) = __floats2half2_rn(w2_0, w3_0);
                    *reinterpret_cast<half2*>(wr1 + d2) = __floats2half2_rn(w2_1, w3_1);
                } else {
                    if (d0 < k_dim) wr1[d0] = __float2half_rn(w2_0);
                    if (d0 + 1 < k_dim) wr1[d0 + 1] = __float2half_rn(w3_0);
                    if (d2 < k_dim) wr1[d2] = __float2half_rn(w2_1);
                    if (d2 + 1 < k_dim) wr1[d2 + 1] = __float2half_rn(w3_1);
                }
            }
        }
    }
    __syncthreads();

    // Phase 4: Only compute M_qk[64, 64] into DRAM if m_qk != nullptr (Stage 3 computes it on-the-fly otherwise).
    if (m_qk != nullptr) {
        const bool q_vec8_ok = (k_dim == GDN_MAX_D) && (((uintptr_t)q_norm & 15u) == 0u);
        {
            int r_base = tid >> 4;
            int c_off = (tid & 15) << 3;
            #pragma unroll
            for (int u = r_base; u < GDN_WY_CHUNK; u += 16) {
                int sw_c = gdn_swiz128_col(u, c_off);
                if (u < clen) {
                    const half* q_row = q_norm + qk_base + (int64_t)u * k_dim;
                    if (q_vec8_ok) {
                        gdn_cp_async_cg_16(&sm.sh_aux.Q[u][sw_c], q_row + c_off);
                    } else {
                        #pragma unroll
                        for (int e = 0; e < 8; ++e) {
                            int d = c_off + e;
                            sm.sh_aux.Q[u][sw_c + e] = (d < k_dim) ? q_row[d] : __float2half_rn(0.0f);
                        }
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sm.sh_aux.Q[u][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
                }
            }
        }
        if (q_vec8_ok) gdn_cp_async_wait_all();
        __syncthreads();

        int64_t m_base = (((int64_t)b * v_heads + h) * num_chunks + c) * (GDN_WY_CHUNK * GDN_WY_CHUNK);
        #pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            int n_tile = n_warp_c + nt * 8;
            float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
            if (n_tile < m_tile + 16) {
                int b_ld_row = n_tile + (lane & 7);
                #pragma unroll
                for (int ks = 0; ks < GDN_MAX_D; ks += 16) {
                    if (ks >= k_dim) break;
                    uint32_t a0, a1, a2, a3, b0, b1;
                    gdn_ldmatrix_x4(a0, a1, a2, a3,
                                    gdn_smem_u32addr(&sm.sh_aux.Q[a_ld_row][gdn_swiz128_col(a_ld_row, ks + a_ld_col_off)]));
                    gdn_ldmatrix_x2(b0, b1,
                                    gdn_smem_u32addr(&sm.sh_KV[b_ld_row][gdn_swiz128_col(b_ld_row, ks + b_ld_col_off)]));
                    gdn_mma_m16n8k16_f32_f16(m0, m1, m2, m3, a0, a1, a2, a3, b0, b1, m0, m1, m2, m3);
                }
            }
            int j0 = n_tile + (t_in_grp << 1);
            int j1 = j0 + 1;
            float g_j0 = sm.sh_g[j0];
            float g_j1 = sm.sh_g[j1];
            float v00 = (r0_p1 < clen && j0 <= r0_p1) ? (gdn_wy_exp2_approx(fminf(g_r0 - g_j0, 0.0f)) * m0) : 0.0f;
            float v01 = (r0_p1 < clen && j1 <= r0_p1) ? (gdn_wy_exp2_approx(fminf(g_r0 - g_j1, 0.0f)) * m1) : 0.0f;
            float v10 = (r1_p1 < clen && j0 <= r1_p1) ? (gdn_wy_exp2_approx(fminf(g_r1 - g_j0, 0.0f)) * m2) : 0.0f;
            float v11 = (r1_p1 < clen && j1 <= r1_p1) ? (gdn_wy_exp2_approx(fminf(g_r1 - g_j1, 0.0f)) * m3) : 0.0f;
            *reinterpret_cast<half2*>(m_qk + m_base + r0_p1 * GDN_WY_CHUNK + j0) = __floats2half2_rn(v00, v01);
            *reinterpret_cast<half2*>(m_qk + m_base + r1_p1 * GDN_WY_CHUNK + j0) = __floats2half2_rn(v10, v11);
        }
        __syncthreads();
    }

    // Phase 5: Load T into sm.sh_aux.Th and (beta * V_c) into XOR-swizzled sm.sh_KV (uint4), then U = T @ (beta * V_c).
    for (int idx = tid; idx < GDN_WY_CHUNK * GDN_WY_CHUNK; idx += 256) {
        int r = idx >> 6;
        int col = idx & 63;
        float t_val = (r < clen && col <= r) ? sm.sh_T[r][gdn_swiz64f_col(r, col)] : 0.0f;
        sm.sh_aux.Th[r][col] = __float2half_rn(t_val);
    }
    int64_t v_base = (((int64_t)b * v_heads + h) * seg_len + t0) * v_dim;
    const bool v_vec8_ok = (v_dim == GDN_MAX_D) && (((uintptr_t)v_u_inout & 15u) == 0u);
    {
        int r_base = tid >> 4;
        int c_off = (tid & 15) << 3;
        #pragma unroll
        for (int u = r_base; u < GDN_WY_CHUNK; u += 16) {
            int sw_c = gdn_swiz128_col(u, c_off);
            if (u < clen) {
                const half* v_row = v_u_inout + v_base + (int64_t)u * v_dim;
                float bu = sm.sh_beta[u];
                if (v_vec8_ok) {
                    uint4 pkt = *reinterpret_cast<const uint4*>(v_row + c_off);
                    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
                    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
                    float2 f2 = __half22float2(*reinterpret_cast<const half2*>(&pkt.z));
                    float2 f3 = __half22float2(*reinterpret_cast<const half2*>(&pkt.w));
                    half2 h0 = __floats2half2_rn(f0.x * bu, f0.y * bu);
                    half2 h1 = __floats2half2_rn(f1.x * bu, f1.y * bu);
                    half2 h2 = __floats2half2_rn(f2.x * bu, f2.y * bu);
                    half2 h3 = __floats2half2_rn(f3.x * bu, f3.y * bu);
                    uint4 out_pkt;
                    out_pkt.x = *reinterpret_cast<const uint32_t*>(&h0);
                    out_pkt.y = *reinterpret_cast<const uint32_t*>(&h1);
                    out_pkt.z = *reinterpret_cast<const uint32_t*>(&h2);
                    out_pkt.w = *reinterpret_cast<const uint32_t*>(&h3);
                    *reinterpret_cast<uint4*>(&sm.sh_KV[u][sw_c]) = out_pkt;
                } else {
                    #pragma unroll
                    for (int e = 0; e < 8; ++e) {
                        int d = c_off + e;
                        sm.sh_KV[u][sw_c + e] = (d < v_dim)
                            ? __float2half_rn(__half2float(v_row[d]) * bu)
                            : __float2half_rn(0.0f);
                    }
                }
            } else {
                *reinterpret_cast<uint4*>(&sm.sh_KV[u][sw_c]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    }
    __syncthreads();

    const bool u_vec2_ok = ((v_dim & 1) == 0) && (((uintptr_t)v_u_inout & 3u) == 0u);
    if (m_tile < clen && n_warp_d < v_dim) {
        int r0 = m_tile + group_id;
        int r1 = r0 + 8;
        #pragma unroll
        for (int n_off = 0; n_off < 64; n_off += 16) {
            int col_base = n_warp_d + n_off;
            if (col_base >= v_dim) break;
            float u0_0 = 0.0f, u1_0 = 0.0f, u2_0 = 0.0f, u3_0 = 0.0f;
            float u0_1 = 0.0f, u1_1 = 0.0f, u2_1 = 0.0f, u3_1 = 0.0f;
            #pragma unroll
            for (int ks = 0; ks < GDN_WY_CHUNK; ks += 16) {
                if (ks > m_tile || ks >= clen) break;
                uint32_t ta0, ta1, ta2, ta3, vb0, vb1, vb2, vb3;
                gdn_ldmatrix_x4(ta0, ta1, ta2, ta3,
                                gdn_smem_u32addr(&sm.sh_aux.Th[a_ld_row][ks + a_ld_col_off]));
                int kvr = ks + kv_ld_row_off;
                gdn_ldmatrix_x4_trans(vb0, vb1, vb2, vb3,
                                      gdn_smem_u32addr(&sm.sh_KV[kvr][gdn_swiz128_col(kvr, col_base + kv_ld_col_off)]));
                gdn_mma_m16n8k16_f32_f16(u0_0, u1_0, u2_0, u3_0, ta0, ta1, ta2, ta3, vb0, vb1, u0_0, u1_0, u2_0, u3_0);
                gdn_mma_m16n8k16_f32_f16(u0_1, u1_1, u2_1, u3_1, ta0, ta1, ta2, ta3, vb2, vb3, u0_1, u1_1, u2_1, u3_1);
            }
            int d0 = col_base + (t_in_grp << 1);
            int d2 = d0 + 8;
            if (r0 < clen) {
                half* ur0 = v_u_inout + v_base + (int64_t)r0 * v_dim;
                if (u_vec2_ok && d2 + 1 < v_dim) {
                    *reinterpret_cast<half2*>(ur0 + d0) = __floats2half2_rn(u0_0, u1_0);
                    *reinterpret_cast<half2*>(ur0 + d2) = __floats2half2_rn(u0_1, u1_1);
                } else {
                    if (d0 < v_dim) ur0[d0] = __float2half_rn(u0_0);
                    if (d0 + 1 < v_dim) ur0[d0 + 1] = __float2half_rn(u1_0);
                    if (d2 < v_dim) ur0[d2] = __float2half_rn(u0_1);
                    if (d2 + 1 < v_dim) ur0[d2 + 1] = __float2half_rn(u1_1);
                }
            }
            if (r1 < clen) {
                half* ur1 = v_u_inout + v_base + (int64_t)r1 * v_dim;
                if (u_vec2_ok && d2 + 1 < v_dim) {
                    *reinterpret_cast<half2*>(ur1 + d0) = __floats2half2_rn(u2_0, u3_0);
                    *reinterpret_cast<half2*>(ur1 + d2) = __floats2half2_rn(u2_1, u3_1);
                } else {
                    if (d0 < v_dim) ur1[d0] = __float2half_rn(u2_0);
                    if (d0 + 1 < v_dim) ur1[d0 + 1] = __float2half_rn(u3_0);
                    if (d2 < v_dim) ur1[d2] = __float2half_rn(u2_1);
                    if (d2 + 1 < v_dim) ur1[d2 + 1] = __float2half_rn(u3_1);
                }
            }
        }
    }
    gdn_pdl_trigger();
}


}  // namespace

es_status_t gdn_launch_wy_stage1_prep(
    const half* qkv, const half* conv_w, const half* conv_b,
    const half* src_conv, const half* a_proj, const half* b_proj,
    const float* A_log, const float* dt_bias, const int32_t* d_slots,
    half* d_q_norm, half* d_k_norm, half* d_vu, float* d_g_cumsum, float* d_beta_out,
    int32_t bsz, int32_t tok_offset, int32_t seg_len, int32_t seqlen, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    const char* tag, cudaStream_t cu_stream)
{
    const int32_t qk_width = 2 * num_k_heads * head_k_dim;
    const int32_t width = qk_width + num_v_heads * head_v_dim;
    const bool par_conv_ok = (seg_len >= GDN_WY_CHUNK) &&
                             ((width & 1) == 0) &&
                             ((head_k_dim & 1) == 0) &&
                             ((head_v_dim & 1) == 0) &&
                             (((uintptr_t)qkv & 3u) == 0u) &&
                             (((uintptr_t)d_vu & 3u) == 0u);
    if (par_conv_ok) {
        const size_t sz_halo = align256((size_t)bsz * (size_t)(num_chunks + 1) * (GDN_K - 1) * width * sizeof(half));
        const size_t sz_qk_f32 = align256((size_t)bsz * seg_len * qk_width * sizeof(float));
        void* halo_scratch = gdn_ensure_conv_halo_scratch(sz_halo + sz_qk_f32, cu_stream);
        if (halo_scratch != nullptr) {
            char* sc = static_cast<char*>(halo_scratch);
            half* d_halo = reinterpret_cast<half*>(sc);
            float* d_qk_f32 = reinterpret_cast<float*>(sc + sz_halo);
            const unsigned c2_blocks = (unsigned)(((width / 2) + 127) / 128);

            dim3 halo_grid(c2_blocks, (unsigned)(num_chunks + 1), (unsigned)bsz);
            const cudaError_t err_h = gdn_launch_kernel_pdl(
                gdn_v2_conv1d_save_halo_kernel, halo_grid, dim3(128, 1, 1), 0, cu_stream,
                qkv, src_conv, d_slots, d_halo,
                tok_offset, seqlen, num_chunks, width,
                conv_per_ls, slots, layer_idx, 0);
            if (err_h != cudaSuccess) {
                fprintf(stderr, "[%s:wy_s1_halo] launch failed: %s\n", tag, cudaGetErrorString(err_h));
                return ES_ERR_CUDA;
            }

            dim3 conv_grid(c2_blocks, (unsigned)num_chunks, (unsigned)bsz);
            const cudaError_t err_c = gdn_launch_kernel_pdl(
                gdn_v2_conv1d_silu_par_kernel, conv_grid, dim3(128, 1, 1), 0, cu_stream,
                qkv, src_conv, conv_w, conv_b, d_halo, d_slots,
                d_qk_f32, d_vu, (half*)nullptr,
                tok_offset, seg_len, seqlen, num_chunks,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                conv_per_ls, slots, layer_idx);
            if (err_c != cudaSuccess) {
                fprintf(stderr, "[%s:wy_s1_conv] launch failed: %s\n", tag, cudaGetErrorString(err_c));
                return ES_ERR_CUDA;
            }

            dim3 ng_grid((unsigned)num_chunks, (unsigned)(num_k_heads + num_v_heads), (unsigned)bsz);
            const cudaError_t err_ng = gdn_launch_kernel_pdl(
                gdn_v2_wy_stage1_norm_gate_kernel, ng_grid, dim3(128, 1, 1), 0, cu_stream,
                d_qk_f32, a_proj, b_proj, A_log, dt_bias, d_slots,
                d_q_norm, d_k_norm, d_g_cumsum, d_beta_out,
                tok_offset, seg_len, seqlen,
                num_k_heads, head_k_dim, num_v_heads, slots);
            if (err_ng != cudaSuccess) {
                fprintf(stderr, "[%s:wy_s1_ng] launch failed: %s\n", tag, cudaGetErrorString(err_ng));
                return ES_ERR_CUDA;
            }
            return ES_OK;
        }
    }

    dim3 s1_grid((unsigned)num_chunks, (unsigned)(num_k_heads + num_v_heads), (unsigned)bsz);
    const cudaError_t err1 = gdn_launch_kernel_pdl(
        gdn_v2_wy_stage1_prep_kernel, s1_grid, dim3(128, 1, 1), 0, cu_stream,
        qkv, conv_w, conv_b, src_conv, a_proj, b_proj,
        A_log, dt_bias, d_slots,
        d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
        tok_offset, seg_len, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        conv_per_ls, slots, layer_idx);
    if (err1 != cudaSuccess) {
        fprintf(stderr, "[%s:wy_s1] launch failed: %s\n", tag, cudaGetErrorString(err1));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t gdn_launch_wy_stage2_factor(
    const half* d_q_norm, const half* d_k_norm, half* d_vu,
    const float* d_g_cumsum, const float* d_beta_out,
    half* d_w_wy, half* d_m_qk, const int32_t* d_slots,
    int32_t bsz, int32_t seg_len, int32_t num_chunks,
    int32_t num_k_heads, int32_t head_k_dim, int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int32_t slots, const char* tag, cudaStream_t cu_stream)
{
    constexpr size_t s2_smem = sizeof(GdnWyStage2Smem);
    static std::atomic<int> s2_attr_ok[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return ES_ERR_CUDA;
    if (s2_attr_ok[dev].load(std::memory_order_relaxed) == 0) {
        if (cudaFuncSetAttribute(gdn_v2_wy_stage2_factor_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)s2_smem) != cudaSuccess) {
            return ES_ERR_CUDA;
        }
        s2_attr_ok[dev].store(1, std::memory_order_relaxed);
    }
    dim3 s2_grid((unsigned)num_chunks, (unsigned)num_v_heads, (unsigned)bsz);
    const cudaError_t err2 = gdn_launch_kernel_pdl(
        gdn_v2_wy_stage2_factor_kernel, s2_grid, dim3(256, 1, 1), s2_smem, cu_stream,
        d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
        d_w_wy, d_m_qk, d_slots,
        seg_len, num_chunks,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf, slots);
    if (err2 != cudaSuccess) {
        fprintf(stderr, "[%s:wy_s2] launch failed: %s\n", tag, cudaGetErrorString(err2));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t gdn_launch_all_conv_update(
    const half* qkv, half* dst_conv, const int32_t* d_slots,
    int32_t bsz, int32_t seqlen, int32_t width,
    int64_t conv_per_ls, int32_t slots, int32_t layer_idx,
    const char* tag, cudaStream_t cu_stream)
{
    dim3 conv_grid((unsigned)bsz, (unsigned)((width + 255) / 256), 1);
    const cudaError_t err_c = gdn_launch_kernel_pdl(
        gdn_v2_all_conv_update_kernel, conv_grid, dim3(256, 1, 1), 0, cu_stream,
        qkv, dst_conv, d_slots, seqlen, width,
        conv_per_ls, slots, layer_idx);
    if (err_c != cudaSuccess) {
        fprintf(stderr, "[%s:all_conv] launch failed: %s\n", tag, cudaGetErrorString(err_c));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}
