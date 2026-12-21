#include "gdn_common.cuh"
#include "../common/es_pdl.cuh"
#include <atomic>

extern "C" es_status_t es_gdn_prefill_kh_direct_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, int32_t state_is_f16, es_stream_t stream);

es_status_t gdn_launch_proj_replay_wy(
    const half* keep_qkv, const half* keep_a, const half* keep_b,
    const half* conv_hist_init, const half* conv_w, const half* conv_b,
    const float* A_log, const float* dt_bias,
    half* base_conv_state, void* base_ssm_state,
    const int32_t* d_slots, int32_t slot, int32_t keep,
    int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim,
    int32_t gf, int32_t slots, int32_t layer_idx, int32_t state_is_f16,
    void* scratch_base, cudaStream_t cu_stream);

es_status_t gdn_launch_step_proj_keep(
    const void* qkv, const void* conv_w, const void* conv_b,
    const half* src_conv, const void* src_ssm,
    half* dst_conv, void* dst_ssm,
    half* keep_qkv, half* keep_a, half* keep_b, half* conv_hist_init,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t gf,
    int64_t conv_per_ls, int64_t ssm_per_ls, int32_t slots, int32_t layer_idx,
    int32_t state_is_f16, cudaStream_t cu_stream);

GdnWyScratch& gdn_wy_scratch() {
    static GdnWyScratch s;
    return s;
}

namespace {

constexpr int kWyMaxDevices = 16;
constexpr int kWyMaxStreams = 32;

struct WyRetiredNode {
    void* ptr = nullptr;
    WyRetiredNode* next = nullptr;
};

struct WyStreamSlot {
    bool valid = false;
    bool pinned_by_graph = false;
    cudaStream_t stream = nullptr;
    void* ptr = nullptr;
    size_t cap_bytes = 0;
};

struct WyScratchTable {
    std::mutex mu;
    WyStreamSlot slots[kWyMaxDevices][kWyMaxStreams];
    WyRetiredNode* retired[kWyMaxDevices] = {};
};

static WyScratchTable& gdn_wy_table() {
    static WyScratchTable tbl;
    return tbl;
}

static void* gdn_ensure_wy_scratch(size_t need_bytes, cudaStream_t cu_stream, const char* tag) {
    if (need_bytes == 0) return nullptr;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kWyMaxDevices) {
        (void)cudaGetLastError();
        return nullptr;
    }
    cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
    const bool is_capturing = (cudaStreamIsCapturing(cu_stream, &cap_status) == cudaSuccess &&
                               cap_status != cudaStreamCaptureStatusNone);
    WyScratchTable& tbl = gdn_wy_table();
    std::lock_guard<std::mutex> lock(tbl.mu);

    int match = -1;
    int free_idx = -1;
    for (int i = 0; i < kWyMaxStreams; ++i) {
        if (tbl.slots[dev][i].valid) {
            if (tbl.slots[dev][i].stream == cu_stream) {
                match = i;
                break;
            }
        } else if (free_idx < 0) {
            free_idx = i;
        }
    }

    if (match >= 0) {
        WyStreamSlot& sl = tbl.slots[dev][match];
        if (sl.cap_bytes >= need_bytes && sl.ptr != nullptr) {
            if (is_capturing) sl.pinned_by_graph = true;
            return sl.ptr;
        }
        if (is_capturing) return nullptr;
        void* new_ptr = nullptr;
        cudaError_t err_m = cudaMalloc(&new_ptr, need_bytes);
        if (err_m != cudaSuccess) {
            fprintf(stderr, "[%s:wy_scratch] cudaMalloc(%zu) failed: %s\n",
                    tag, need_bytes, cudaGetErrorString(err_m));
            (void)cudaGetLastError();
            return nullptr;
        }
        if (sl.ptr != nullptr) {
            if (cudaStreamSynchronize(cu_stream) != cudaSuccess) {
                (void)cudaGetLastError();
                (void)cudaFree(new_ptr);
                return nullptr;
            }
            if (sl.pinned_by_graph) {
                tbl.retired[dev] = new WyRetiredNode{sl.ptr, tbl.retired[dev]};
            } else {
                (void)cudaFree(sl.ptr);
            }
        }
        sl.ptr = new_ptr;
        sl.cap_bytes = need_bytes;
        sl.pinned_by_graph = false;
        return sl.ptr;
    }

    if (free_idx < 0 || is_capturing) return nullptr;
    void* new_ptr = nullptr;
    cudaError_t err_m = cudaMalloc(&new_ptr, need_bytes);
    if (err_m != cudaSuccess) {
        fprintf(stderr, "[%s:wy_scratch] cudaMalloc(%zu) failed: %s\n",
                tag, need_bytes, cudaGetErrorString(err_m));
        (void)cudaGetLastError();
        return nullptr;
    }
    WyStreamSlot& sl = tbl.slots[dev][free_idx];
    sl.valid = true;
    sl.pinned_by_graph = false;
    sl.stream = cu_stream;
    sl.ptr = new_ptr;
    sl.cap_bytes = need_bytes;
    return sl.ptr;
}

static es_status_t es_gdn_step_v2_impl(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        step_conv_stride_elems < 0 || step_ssm_stride_elems < 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int64_t conv_per_ls = (int64_t)width * GDN_K;
    int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        return gdn_launch_commit_f32(
            (half*)base_conv_state, (float*)base_ssm_state,
            (const half*)stage_conv_state, (const float*)stage_ssm_state,
            d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream);
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const float* src_ssm = (staged_mode == 2) ? (const float*)stage_ssm_state : (const float*)base_ssm_state;
    half*  dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    float* dst_ssm  = (staged_mode != 0) ? (float*)stage_ssm_state : (float*)base_ssm_state;

    const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);

    // 1-wave SM-scaled K-head-aligned direct recurrent prefill scan for
    // NV=32, NK=16, D=128 (up to 512 tokens) and medium prefill lengths (< GDN_WY_CHUNK).
    if (!do_ckpt && head_k_dim == GDN_MAX_D &&
        ((num_v_heads == 32 && num_k_heads == 16 && seqlen >= 16 && seqlen <= 512) ||
         (seqlen >= 16 && seqlen < GDN_WY_CHUNK))) {
        return es_gdn_prefill_kh_direct_v2(
            qkv, conv_w, conv_b,
            base_conv_state, base_ssm_state,
            stage_conv_state, stage_ssm_state,
            a_proj, b_proj, A_log, dt_bias,
            d_slots, out,
            bsz, seqlen, num_k_heads, head_k_dim,
            num_v_heads, head_v_dim, num_gdn_layers,
            slots, gf, layer_idx, staged_mode, 0, stream);
    }

    if (!do_ckpt && seqlen >= GDN_WY_CHUNK) {
        int32_t seg_cap = (bsz > 1) ? ((GDN_WY_MAX_SEG / bsz) & ~(GDN_WY_CHUNK - 1)) : GDN_WY_MAX_SEG;
        if (seg_cap < GDN_WY_CHUNK) seg_cap = GDN_WY_CHUNK;
        int32_t max_seg = (seqlen < seg_cap) ? seqlen : seg_cap;

        size_t sz_q  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_k  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_vu = align256((size_t)bsz * num_v_heads * max_seg * head_v_dim * sizeof(half));
        size_t sz_w  = align256((size_t)bsz * num_v_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_g  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t sz_b  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t need_bytes = sz_q + sz_k + sz_vu + sz_w + sz_g + sz_b;

        void* scratch_base = gdn_ensure_wy_scratch(need_bytes, cu_stream, "es_gdn_step_v2");
        if (scratch_base) {
            char* base_c = static_cast<char*>(scratch_base);
            half*  d_q_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_q;
            half*  d_k_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_k;
            half*  d_vu       = reinterpret_cast<half*>(base_c);  base_c += sz_vu;
            half*  d_w_wy     = reinterpret_cast<half*>(base_c);  base_c += sz_w;
            half*  d_m_qk     = nullptr;  // computed on-the-fly in Stage 3 from SMEM Q/K
            float* d_g_cumsum = reinterpret_cast<float*>(base_c); base_c += sz_g;
            float* d_beta_out = reinterpret_cast<float*>(base_c);

            for (int32_t tok_offset = 0; tok_offset < seqlen; tok_offset += seg_cap) {
                int32_t seg_len = seqlen - tok_offset;
                if (seg_len > seg_cap) seg_len = seg_cap;
                int32_t num_chunks = (seg_len + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;
                const float* seg_src_ssm = (tok_offset == 0) ? src_ssm : dst_ssm;

                es_status_t st = gdn_launch_wy_stage1_prep(
                    (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                    src_conv, (const half*)a_proj, (const half*)b_proj,
                    (const float*)A_log, (const float*)dt_bias, d_slots,
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage2_factor(
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    d_w_wy, d_m_qk, d_slots,
                    bsz, seg_len, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, slots, "es_gdn_step_v2", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage3_recur_f32(
                    d_q_norm, d_k_norm, d_vu, d_w_wy, d_m_qk, d_g_cumsum,
                    seg_src_ssm, dst_ssm, d_slots, (half*)out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, ssm_per_ls, slots, layer_idx, cu_stream);
                if (st != ES_OK) return st;
            }

            if (dst_conv) {
                return gdn_launch_all_conv_update(
                    (const half*)qkv, dst_conv, d_slots, bsz, seqlen, width,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2", cu_stream);
            }
            return ES_OK;
        }
    }

    return gdn_launch_step_f32(
        qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
        a_proj, b_proj, A_log, dt_bias, d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx,
        step_conv_stride_elems, step_ssm_stride_elems, cu_stream);
}

static es_status_t es_gdn_step_v2_f16state_impl(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    if (num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        head_k_dim != head_v_dim ||
        slots <= 0 || num_gdn_layers <= 0 ||
        step_conv_stride_elems < 0 || step_ssm_stride_elems < 0 ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return ES_ERR_INVALID_ARG;
    }
    int gf = group_factor > 0 ? group_factor : (num_v_heads / num_k_heads);
    if (layer_idx < 0 || layer_idx >= num_gdn_layers) return ES_ERR_INVALID_ARG;
    if (bsz <= 0) return ES_OK;

    int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    int64_t conv_per_ls = (int64_t)width * GDN_K;
    int64_t ssm_per_ls  = (int64_t)num_v_heads * head_k_dim * head_v_dim;
    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (staged_mode == 3) {
        if (!base_conv_state || !base_ssm_state || !stage_conv_state || !stage_ssm_state) {
            return ES_ERR_INVALID_ARG;
        }
        return gdn_launch_commit_f16state(
            (half*)base_conv_state, (half*)base_ssm_state,
            (const half*)stage_conv_state, (const half*)stage_ssm_state,
            d_slots, bsz, slots, num_gdn_layers, conv_per_ls, ssm_per_ls, cu_stream);
    }

    if (!qkv || !conv_w || !out || !a_proj || !b_proj || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return ES_ERR_INVALID_ARG;
    }
    if (seqlen <= 0) return ES_OK;
    if ((staged_mode == 1 || staged_mode == 2) && (!stage_conv_state || !stage_ssm_state)) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (staged_mode == 2) ? (const half*)stage_conv_state : (const half*)base_conv_state;
    const half* src_ssm  = (staged_mode == 2) ? (const half*)stage_ssm_state  : (const half*)base_ssm_state;
    half* dst_conv = (staged_mode != 0) ? (half*)stage_conv_state : (half*)base_conv_state;
    half* dst_ssm  = (staged_mode != 0) ? (half*)stage_ssm_state  : (half*)base_ssm_state;

    const bool do_ckpt = (step_conv_stride_elems > 0) || (step_ssm_stride_elems > 0);

    // 1-wave SM-scaled K-head-aligned direct recurrent prefill scan for
    // NV=32, NK=16, D=128 (up to 512 tokens) and medium prefill lengths (< GDN_WY_CHUNK).
    if (!do_ckpt && head_k_dim == GDN_MAX_D &&
        ((num_v_heads == 32 && num_k_heads == 16 && seqlen >= 16 && seqlen <= 512) ||
         (seqlen >= 16 && seqlen < GDN_WY_CHUNK))) {
        return es_gdn_prefill_kh_direct_v2(
            qkv, conv_w, conv_b,
            base_conv_state, base_ssm_state,
            stage_conv_state, stage_ssm_state,
            a_proj, b_proj, A_log, dt_bias,
            d_slots, out,
            bsz, seqlen, num_k_heads, head_k_dim,
            num_v_heads, head_v_dim, num_gdn_layers,
            slots, gf, layer_idx, staged_mode, 1, stream);
    }

    if (!do_ckpt && seqlen >= GDN_WY_CHUNK) {
        int32_t seg_cap = (bsz > 1) ? ((GDN_WY_MAX_SEG / bsz) & ~(GDN_WY_CHUNK - 1)) : GDN_WY_MAX_SEG;
        if (seg_cap < GDN_WY_CHUNK) seg_cap = GDN_WY_CHUNK;
        int32_t max_seg = (seqlen < seg_cap) ? seqlen : seg_cap;

        size_t sz_q  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_k  = align256((size_t)bsz * num_k_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_vu = align256((size_t)bsz * num_v_heads * max_seg * head_v_dim * sizeof(half));
        size_t sz_w  = align256((size_t)bsz * num_v_heads * max_seg * head_k_dim * sizeof(half));
        size_t sz_g  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t sz_b  = align256((size_t)bsz * num_v_heads * max_seg * sizeof(float));
        size_t need_bytes = sz_q + sz_k + sz_vu + sz_w + sz_g + sz_b;

        void* scratch_base = gdn_ensure_wy_scratch(need_bytes, cu_stream, "es_gdn_step_v2_f16state");
        if (scratch_base) {
            char* base_c = static_cast<char*>(scratch_base);
            half*  d_q_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_q;
            half*  d_k_norm   = reinterpret_cast<half*>(base_c);  base_c += sz_k;
            half*  d_vu       = reinterpret_cast<half*>(base_c);  base_c += sz_vu;
            half*  d_w_wy     = reinterpret_cast<half*>(base_c);  base_c += sz_w;
            half*  d_m_qk     = nullptr;  // computed on-the-fly in Stage 3 from SMEM Q/K
            float* d_g_cumsum = reinterpret_cast<float*>(base_c); base_c += sz_g;
            float* d_beta_out = reinterpret_cast<float*>(base_c);

            for (int32_t tok_offset = 0; tok_offset < seqlen; tok_offset += seg_cap) {
                int32_t seg_len = seqlen - tok_offset;
                if (seg_len > seg_cap) seg_len = seg_cap;
                int32_t num_chunks = (seg_len + GDN_WY_CHUNK - 1) / GDN_WY_CHUNK;
                const half* seg_src_ssm = (tok_offset == 0) ? src_ssm : dst_ssm;

                es_status_t st = gdn_launch_wy_stage1_prep(
                    (const half*)qkv, (const half*)conv_w, (const half*)conv_b,
                    src_conv, (const half*)a_proj, (const half*)b_proj,
                    (const float*)A_log, (const float*)dt_bias, d_slots,
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2_f16state", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage2_factor(
                    d_q_norm, d_k_norm, d_vu, d_g_cumsum, d_beta_out,
                    d_w_wy, d_m_qk, d_slots,
                    bsz, seg_len, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, slots, "es_gdn_step_v2_f16state", cu_stream);
                if (st != ES_OK) return st;

                st = gdn_launch_wy_stage3_recur_f16(
                    d_q_norm, d_k_norm, d_vu, d_w_wy, d_m_qk, d_g_cumsum,
                    seg_src_ssm, dst_ssm, d_slots, (half*)out,
                    bsz, tok_offset, seg_len, seqlen, num_chunks,
                    num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                    gf, ssm_per_ls, slots, layer_idx, cu_stream);
                if (st != ES_OK) return st;
            }

            if (dst_conv) {
                return gdn_launch_all_conv_update(
                    (const half*)qkv, dst_conv, d_slots, bsz, seqlen, width,
                    conv_per_ls, slots, layer_idx, "es_gdn_step_v2_f16state", cu_stream);
            }
            return ES_OK;
        }
    }

    return gdn_launch_step_f16state(
        qkv, conv_w, conv_b, src_conv, src_ssm, dst_conv, dst_ssm,
        a_proj, b_proj, A_log, dt_bias, d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
        conv_per_ls, ssm_per_ls, slots, layer_idx,
        step_conv_stride_elems, step_ssm_stride_elems, cu_stream);
}

// ---------------------------------------------------------------------------
// Projection-keep capture + single-launch replay kernels
// ---------------------------------------------------------------------------

constexpr int PK_K_THREADS    = 32;
constexpr int PK_K_PER_THREAD = GDN_MAX_D / PK_K_THREADS;        // 4 k-rows/thread -> 16 floats/thread

__device__ __forceinline__ float pk_warp_sum4_hi(
    float v0, float v1, float v2, float v3, int lane, unsigned mask = 0xFFFFFFFFu)
{
    const bool upper16 = (lane & 16) != 0;
    const float pair0 = (upper16 ? v2 : v0) + __shfl_xor_sync(mask, upper16 ? v0 : v2, 16);
    const float pair1 = (upper16 ? v3 : v1) + __shfl_xor_sync(mask, upper16 ? v1 : v3, 16);
    const bool upper8 = (lane & 8) != 0;
    return (upper8 ? pair1 : pair0) + __shfl_xor_sync(mask, upper8 ? pair0 : pair1, 8);
}

template <int V_TILE>
__device__ __forceinline__ void pk_store_warp_red(
    float* sh_red, int warp_id, int tx, int ty, int lane,
    float v0, float v1, float v2, float v3)
{
    float s = pk_warp_sum4_hi(v0, v1, v2, v3, lane);
    if constexpr (V_TILE == 32) {
        sh_red[warp_id * 32 + (tx << 2) + (ty & 3)] = s;
    } else {
        s += __shfl_xor_sync(0xFFFFFFFFu, s, 4);
        if ((lane & 4) == 0) {
            sh_red[warp_id * 16 + (tx << 2) + (lane >> 3)] = s;
        }
    }
}

template <int NUM_WARPS>
__device__ __forceinline__ float pk_sum_warps(const float* base, int stride, int col) {
    if constexpr (NUM_WARPS == 8) {
        return ((base[0 * stride + col] + base[1 * stride + col])
              + (base[2 * stride + col] + base[3 * stride + col]))
             + ((base[4 * stride + col] + base[5 * stride + col])
              + (base[6 * stride + col] + base[7 * stride + col]));
    } else {
        return (base[0 * stride + col] + base[1 * stride + col])
             + (base[2 * stride + col] + base[3 * stride + col]);
    }
}

template <int NUM_WARPS>
__device__ __forceinline__ float4 pk_sum_warps4(const float* base, int stride, int col0) {
    const float4* b4 = reinterpret_cast<const float4*>(base + col0);
    const int s4 = stride >> 2;
    float4 a = b4[0];
    #pragma unroll
    for (int w = 1; w < NUM_WARPS; ++w) {
        const float4 r = b4[w * s4];
        a.x += r.x;
        a.y += r.y;
        a.z += r.z;
        a.w += r.w;
    }
    return a;
}

static int pk_num_sms() {
    static std::atomic<int> cached[16];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return 128;
    int sms = cached[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        int attr = 0;
        sms = (cudaDeviceGetAttribute(&attr, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess && attr > 0)
            ? attr : 128;
        cached[dev].store(sms, std::memory_order_relaxed);
    }
    return sms;
}

__device__ __forceinline__ void pk_load_conv4_h2(const half* ptr, half2& h0, half2& h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw = *reinterpret_cast<const uint2*>(ptr);
        h0 = *reinterpret_cast<const half2*>(&raw.x);
        h1 = *reinterpret_cast<const half2*>(&raw.y);
    } else {
        h0 = __halves2half2(ptr[0], ptr[1]);
        h1 = __halves2half2(ptr[2], ptr[3]);
    }
}

__device__ __forceinline__ void pk_store_conv4_h2(half* ptr, half2 h0, half2 h1) {
    if (((uintptr_t)ptr & 7u) == 0u) {
        uint2 raw;
        raw.x = *reinterpret_cast<const uint32_t*>(&h0);
        raw.y = *reinterpret_cast<const uint32_t*>(&h1);
        *reinterpret_cast<uint2*>(ptr) = raw;
    } else {
        ptr[0] = __low2half(h0);
        ptr[1] = __high2half(h0);
        ptr[2] = __low2half(h1);
        ptr[3] = __high2half(h1);
    }
}

__device__ __forceinline__ float pk_conv4_shift_dot_f32(
    half2& c0, half2& c1, half2 w0, half2 w1, half x_new, float bias)
{
    c0 = __halves2half2(__high2half(c0), __low2half(c1));
    c1 = __halves2half2(__high2half(c1), x_new);
    float2 fc0 = __half22float2(c0);
    float2 fc1 = __half22float2(c1);
    float2 fw0 = __half22float2(w0);
    float2 fw1 = __half22float2(w1);
    return ((fc0.x * fw0.x + fc0.y * fw0.y) + (fc1.x * fw1.x + fc1.y * fw1.y)) + bias;
}

__device__ __forceinline__ float pk_silu_f(float x) {
    return __fdividef(x, 1.0f + __expf(-x));
}

__device__ __forceinline__ float pk_sigmoid_f(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}

template <typename SsmT>
__device__ __forceinline__ void pk_load_ssm4(const SsmT* ptr, float out[4]);

template <>
__device__ __forceinline__ void pk_load_ssm4<float>(const float* ptr, float out[4]) {
    float4 v = __ldcs(reinterpret_cast<const float4*>(ptr));
    out[0] = v.x; out[1] = v.y; out[2] = v.z; out[3] = v.w;
}

template <>
__device__ __forceinline__ void pk_load_ssm4<half>(const half* ptr, float out[4]) {
    uint2 pkt = __ldcs(reinterpret_cast<const uint2*>(ptr));
    float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&pkt.x));
    float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&pkt.y));
    out[0] = f0.x; out[1] = f0.y; out[2] = f1.x; out[3] = f1.y;
}

template <typename SsmT>
__device__ __forceinline__ float pk_load_ssm1(const SsmT* ptr);

template <>
__device__ __forceinline__ float pk_load_ssm1<float>(const float* ptr) { return *ptr; }

template <>
__device__ __forceinline__ float pk_load_ssm1<half>(const half* ptr) { return __half2float(*ptr); }

template <typename SsmT>
__device__ __forceinline__ void pk_store_ssm4(SsmT* ptr, const float in[4]);

template <>
__device__ __forceinline__ void pk_store_ssm4<float>(float* ptr, const float in[4]) {
    asm volatile(
        "st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
        :: "l"(ptr), "f"(in[0]), "f"(in[1]), "f"(in[2]), "f"(in[3])
        : "memory");
}

template <>
__device__ __forceinline__ void pk_store_ssm4<half>(half* ptr, const float in[4]) {
    half2 h0 = __floats2half2_rn(in[0], in[1]);
    half2 h1 = __floats2half2_rn(in[2], in[3]);
    uint32_t x = *reinterpret_cast<const uint32_t*>(&h0);
    uint32_t y = *reinterpret_cast<const uint32_t*>(&h1);
    asm volatile(
        "st.global.cs.v2.u32 [%0], {%1, %2};"
        :: "l"(ptr), "r"(x), "r"(y)
        : "memory");
}

template <typename SsmT>
__device__ __forceinline__ void pk_store_ssm1(SsmT* ptr, float v);

template <>
__device__ __forceinline__ void pk_store_ssm1<float>(float* ptr, float v) { *ptr = v; }

template <>
__device__ __forceinline__ void pk_store_ssm1<half>(half* ptr, float v) { *ptr = __float2half_rn(v); }

__global__ __launch_bounds__(256) void gdn_proj_keep_capture_kernel(
    const half* __restrict__ qkv,
    const half* __restrict__ a_proj,
    const half* __restrict__ b_proj,
    const half* __restrict__ base_conv_state,
    half* __restrict__ keep_qkv,
    half* __restrict__ keep_a,
    half* __restrict__ keep_b,
    half* __restrict__ conv_hist_init,
    const int32_t* __restrict__ d_slots,
    int32_t slot_arg,
    int32_t bsz,
    int32_t seqlen,
    int32_t conv_dim,
    int32_t num_v_heads,
    int32_t slots,
    int32_t layer_idx)
{
    es_internal::es_pdl_wait();

    int64_t tid = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;

    int64_t total_rows = (int64_t)bsz * seqlen;
    int64_t qkv_bytes = total_rows * conv_dim * (int64_t)sizeof(half);
    int64_t ab_bytes  = total_rows * num_v_heads * (int64_t)sizeof(half);

    copy_bytes_grid_strided(keep_qkv, qkv, qkv_bytes, tid, stride);
    copy_bytes_grid_strided(keep_a, a_proj, ab_bytes, tid, stride);
    copy_bytes_grid_strided(keep_b, b_proj, ab_bytes, tid, stride);

    for (int b = 0; b < bsz; ++b) {
        int slot_b = d_slots ? d_slots[b] : (slot_arg + b);
        if (slot_b < 0 || slot_b >= slots) continue;
        int64_t ls = (int64_t)layer_idx * slots + slot_b;
        const half* src_c = base_conv_state + ls * ((int64_t)conv_dim * GDN_K);
        half* lane_hist = conv_hist_init + (int64_t)b * conv_dim * 3;
        if ((((uintptr_t)src_c) & 7u) == 0u) {
            const uint2* src_u2 = reinterpret_cast<const uint2*>(src_c);
            for (int64_t c = tid; c < conv_dim; c += stride) {
                uint2 raw = src_u2[c];
                half* dst = lane_hist + c * 3;
                dst[0] = __ushort_as_half((uint16_t)(raw.x >> 16));
                dst[1] = __ushort_as_half((uint16_t)(raw.y & 0xFFFFu));
                dst[2] = __ushort_as_half((uint16_t)(raw.y >> 16));
            }
        } else {
            for (int64_t c = tid; c < conv_dim; c += stride) {
                const half* s = src_c + c * GDN_K;
                half* dst = lane_hist + c * 3;
                dst[0] = s[1];
                dst[1] = s[2];
                dst[2] = s[3];
            }
        }
    }

    gdn_pdl_trigger();
}

// Single-launch graphable replay kernel:
// Replays `keep` accepted tokens from (keep_qkv, keep_a, keep_b, conv_hist_init)
// onto untouched base_ssm_state + base_conv_state in-place.
// grid = (num_v_heads, ceil(dv / V_TILE), 1), block = (V_TILE/4, 32, 1).
template <typename SsmT, int V_TILE = 32>
__global__ __launch_bounds__((V_TILE / 4) * PK_K_THREADS, 2) void gdn_proj_replay_kernel(
    const half* __restrict__ keep_qkv,
    const half* __restrict__ keep_a,
    const half* __restrict__ keep_b,
    const half* __restrict__ conv_hist_init,
    const half* __restrict__ conv_w,
    const half* __restrict__ conv_b,
    const float* __restrict__ A_log,
    const float* __restrict__ dt_bias,
    half* __restrict__ base_conv_state,
    SsmT* __restrict__ base_ssm_state,
    const int32_t* __restrict__ d_slots,
    int32_t slot_arg,
    int32_t keep,
    int32_t kh,
    int32_t dk,
    int32_t vh,
    int32_t dv,
    int32_t gf,
    int32_t slots,
    int32_t layer_idx)
{
    es_internal::es_pdl_wait();
    static_assert(V_TILE == 16 || V_TILE == 32, "V_TILE must be 16 or 32");
    constexpr int V_VEC4    = V_TILE / 4;
    constexpr int NUM_WARPS = (V_VEC4 * PK_K_THREADS) / 32;

    __shared__ alignas(16) float sh_k[GDN_MAX_D];
    __shared__ alignas(16) float sh_vv[2 * V_TILE];
    __shared__ alignas(16) float sh_red_v[NUM_WARPS * V_TILE];
    __shared__ float sh_warps[4];
    __shared__ float sh_scalar[2];

    const int h  = blockIdx.x;
    const int vt = blockIdx.y;
    const int kg = h / gf;
    const int tx = threadIdx.x;                 // 0..V_VEC4-1 (4 v-cols/thread)
    const int ty = threadIdx.y;                 // 0..31 (k-slice)
    const int tid = ty * V_VEC4 + tx;
    const int lane = tid & 31;
    const int warp_id = tid >> 5;
    const int j_base = vt * V_TILE + (tx << 2);
    const int j_conv = vt * V_TILE + tid;

    const bool v_any_active  = (j_base < dv);
    const bool v_full4       = (j_base + 3 < dv);
    const bool k_active      = (tid < dk);
    const bool v_conv_active = (tid < V_TILE) && (j_conv < dv);

    const int conv_dim = 2 * kh * dk + vh * dv;
    const int cvc = v_col(h, j_conv, kh, dk, dv);
    const int kci = k_col(kg, tid, kh, dk);

    // Load immutable model weights before PDL wait so fetches overlap prior kernel.
    half2 wv0 = __float2half2_rn(0.0f), wv1 = __float2half2_rn(0.0f);
    half2 wk0 = __float2half2_rn(0.0f), wk1 = __float2half2_rn(0.0f);
    float bv = 0.0f, bk = 0.0f;
    if (v_conv_active) {
        pk_load_conv4_h2(conv_w + (int64_t)cvc * GDN_K, wv0, wv1);
        if (conv_b) bv = __half2float(conv_b[cvc]);
    }
    if (k_active) {
        pk_load_conv4_h2(conv_w + (int64_t)kci * GDN_K, wk0, wk1);
        if (conv_b) bk = __half2float(conv_b[kci]);
    }
    float neg_exp_a_log = 0.0f;
    float dt_bias_h = 0.0f;
    if (tid == 0) {
        neg_exp_a_log = -exp2f(A_log[h] * 1.4426950408889634f);
        dt_bias_h = dt_bias[h];
    }

    gdn_pdl_wait();

    const int slot = d_slots ? d_slots[0] : slot_arg;
    if (slot < 0 || slot >= slots || keep <= 0) {
        gdn_pdl_trigger();
        return;
    }

    const int64_t conv_per_ls = (int64_t)conv_dim * GDN_K;
    const int64_t ssm_per_ls  = (int64_t)vh * dk * dv;
    const int64_t ls = (int64_t)layer_idx * slots + slot;

    half2 cv0 = __float2half2_rn(0.0f), cv1 = __float2half2_rn(0.0f);
    half2 ck0 = __float2half2_rn(0.0f), ck1 = __float2half2_rn(0.0f);
    if (v_conv_active) {
        const half* hv = conv_hist_init + (int64_t)cvc * 3;
        cv0 = __halves2half2(__float2half(0.0f), hv[0]);
        cv1 = __halves2half2(hv[1], hv[2]);
    }
    if (k_active) {
        const half* hk = conv_hist_init + (int64_t)kci * 3;
        ck0 = __halves2half2(__float2half(0.0f), hk[0]);
        ck1 = __halves2half2(hk[1], hk[2]);
    }

    SsmT* ss_head = base_ssm_state + ls * ssm_per_ls + (int64_t)h * dk * dv;
    constexpr uintptr_t align_mask = (sizeof(SsmT) == 4) ? 15u : 7u;
    const bool vec4_ok = v_any_active && v_full4 && ((dv & 3) == 0) &&
                         (((uintptr_t)ss_head & align_mask) == 0u);

    float s_reg[PK_K_PER_THREAD][4];
    #pragma unroll
    for (int m = 0; m < PK_K_PER_THREAD; ++m) {
        s_reg[m][0] = 0.0f;
        s_reg[m][1] = 0.0f;
        s_reg[m][2] = 0.0f;
        s_reg[m][3] = 0.0f;
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < PK_K_PER_THREAD; ++m) {
                int i = ty + m * PK_K_THREADS;
                if (i < dk) {
                    pk_load_ssm4<SsmT>(ss_head + (i * dv + j_base), s_reg[m]);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < PK_K_PER_THREAD; ++m) {
                int i = ty + m * PK_K_THREADS;
                if (i < dk) {
                    const SsmT* row_s = ss_head + i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            s_reg[m][c] = pk_load_ssm1<SsmT>(row_s + j_base + c);
                        }
                    }
                }
            }
        }
    }

    #pragma unroll 1
    for (int t = 0; t < keep; ++t) {
        const half* row = keep_qkv + (int64_t)t * conv_dim;
        float* sh_vv_t = sh_vv + (t & 1) * V_TILE;

        if (tid < V_TILE) {
            half xv = v_conv_active ? __ldcg(row + cvc) : __float2half(0.0f);
            float vv = v_conv_active
                ? pk_silu_f(pk_conv4_shift_dot_f32(cv0, cv1, wv0, wv1, xv, bv))
                : 0.0f;
            sh_vv_t[tid] = vv;
        }

        float kv = 0.0f;
        if (k_active) {
            kv = pk_silu_f(pk_conv4_shift_dot_f32(ck0, ck1, wk0, wk1, __ldcg(row + kci), bk));
        }

        if (warp_id < 4) {
            float k2 = kv * kv;
            #pragma unroll
            for (int mask = 16; mask > 0; mask >>= 1) {
                k2 += __shfl_xor_sync(0xFFFFFFFFu, k2, mask);
            }
            if (lane == 0) {
                sh_warps[warp_id] = k2;
            }
        }
        if (tid == 0) {
            float a_in = __half2float(__ldcg(keep_a + (int64_t)t * vh + h));
            float b_in = __half2float(__ldcg(keep_b + (int64_t)t * vh + h));
            float g = neg_exp_a_log * softplus_f(a_in + dt_bias_h);
            sh_scalar[0] = __expf(g);
            sh_scalar[1] = pk_sigmoid_f(b_in);
        }
        __syncthreads();

        if (k_active) {
            float kn = pk_sum_warps<4>(sh_warps, 1, 0);
            sh_k[tid] = kv * rsqrtf(kn + 1e-6f);
        }
        __syncthreads();

        const float decay = sh_scalar[0];
        const float beta  = sh_scalar[1];

        float vp0 = 0.0f, vp1 = 0.0f, vp2 = 0.0f, vp3 = 0.0f;
        float k_reg[PK_K_PER_THREAD];
        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < PK_K_PER_THREAD; ++m) {
                int i = ty + m * PK_K_THREADS;
                if (i < dk) {
                    float ki = sh_k[i];
                    k_reg[m] = ki;
                    s_reg[m][0] *= decay;
                    s_reg[m][1] *= decay;
                    s_reg[m][2] *= decay;
                    s_reg[m][3] *= decay;
                    vp0 = fmaf(s_reg[m][0], ki, vp0);
                    vp1 = fmaf(s_reg[m][1], ki, vp1);
                    vp2 = fmaf(s_reg[m][2], ki, vp2);
                    vp3 = fmaf(s_reg[m][3], ki, vp3);
                }
            }
        }
        pk_store_warp_red<V_TILE>(sh_red_v, warp_id, tx, ty, lane, vp0, vp1, vp2, vp3);
        __syncthreads();

        const int c0 = (tx << 2);
        const float4 p4 = pk_sum_warps4<NUM_WARPS>(sh_red_v, V_TILE, c0);
        const float4 vv4 = *reinterpret_cast<const float4*>(sh_vv_t + c0);
        const float delta0 = beta * (vv4.x - p4.x);
        const float delta1 = beta * (vv4.y - p4.y);
        const float delta2 = beta * (vv4.z - p4.z);
        const float delta3 = beta * (vv4.w - p4.w);

        if (v_any_active) {
            #pragma unroll
            for (int m = 0; m < PK_K_PER_THREAD; ++m) {
                int i = ty + m * PK_K_THREADS;
                if (i < dk) {
                    float ki = k_reg[m];
                    s_reg[m][0] = fmaf(ki, delta0, s_reg[m][0]);
                    s_reg[m][1] = fmaf(ki, delta1, s_reg[m][1]);
                    s_reg[m][2] = fmaf(ki, delta2, s_reg[m][2]);
                    s_reg[m][3] = fmaf(ki, delta3, s_reg[m][3]);
                }
            }
        }
    }

    if (v_any_active) {
        if (vec4_ok) {
            #pragma unroll
            for (int m = 0; m < PK_K_PER_THREAD; ++m) {
                int i = ty + m * PK_K_THREADS;
                if (i < dk) {
                    pk_store_ssm4<SsmT>(ss_head + (i * dv + j_base), s_reg[m]);
                }
            }
        } else {
            #pragma unroll
            for (int m = 0; m < PK_K_PER_THREAD; ++m) {
                int i = ty + m * PK_K_THREADS;
                if (i < dk) {
                    SsmT* row_d = ss_head + i * dv;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        if (j_base + c < dv) {
                            pk_store_ssm1<SsmT>(row_d + j_base + c, s_reg[m][c]);
                        }
                    }
                }
            }
        }
    }

    if (base_conv_state) {
        half* dst_c = base_conv_state + ls * conv_per_ls;
        if (v_conv_active) {
            pk_store_conv4_h2(dst_c + (int64_t)cvc * GDN_K, cv0, cv1);
        }
        if (vt == 0 && h == kg * gf && k_active) {
            pk_store_conv4_h2(dst_c + (int64_t)kci * GDN_K, ck0, ck1);

            const int qci = q_col(kg, tid, kh, dk);
            half nq[GDN_K];
            #pragma unroll
            for (int p = 0; p < GDN_K; ++p) {
                int src_idx = keep - GDN_K + p;
                if (src_idx < 0) {
                    nq[p] = conv_hist_init[(int64_t)qci * 3 + (3 + src_idx)];
                } else {
                    nq[p] = keep_qkv[(int64_t)src_idx * conv_dim + qci];
                }
            }
            pk_store_conv4_h2(
                dst_c + (int64_t)qci * GDN_K,
                __halves2half2(nq[0], nq[1]),
                __halves2half2(nq[2], nq[3]));
        }
    }

    gdn_pdl_trigger();
}

}  // namespace

extern "C" {

es_status_t es_gdn_step_v2(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream)
{
    return es_gdn_step_v2_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, 0, 0, stream);
}

es_status_t es_gdn_step_v2_ckpt(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    return es_gdn_step_v2_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream);
}

es_status_t es_gdn_step_v2_f16state(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode, es_stream_t stream)
{
    return es_gdn_step_v2_f16state_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, 0, 0, stream);
}

es_status_t es_gdn_step_v2_f16state_ckpt(
    const void* qkv, const void* conv_w, const void* conv_b,
    void* base_conv_state, void* base_ssm_state,
    void* stage_conv_state, void* stage_ssm_state,
    const void* a_proj, const void* b_proj, const void* A_log, const void* dt_bias,
    const int32_t* d_slots, void* out,
    int32_t bsz, int32_t seqlen, int32_t num_k_heads, int32_t head_k_dim,
    int32_t num_v_heads, int32_t head_v_dim, int32_t num_gdn_layers,
    int32_t slots, int32_t group_factor, int32_t layer_idx,
    int32_t staged_mode,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    es_stream_t stream)
{
    return es_gdn_step_v2_f16state_impl(
        qkv, conv_w, conv_b,
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        a_proj, b_proj, A_log, dt_bias,
        d_slots, out,
        bsz, seqlen, num_k_heads, head_k_dim,
        num_v_heads, head_v_dim, num_gdn_layers,
        slots, group_factor, layer_idx,
        staged_mode, step_conv_stride_elems, step_ssm_stride_elems, stream);
}

int es_gdn_proj_keep_capture_batch_v2(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* base_conv_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const int32_t* d_slots,
    int32_t slot,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t layer_idx,
    es_stream_t stream)
{
    if (bsz <= 0 || seqlen < 0 || num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        num_gdn_layers <= 0 || slots <= 0 ||
        layer_idx < 0 || layer_idx >= num_gdn_layers ||
        (!d_slots && (slot < 0 || slot + bsz > slots))) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (seqlen == 0) return (int)ES_OK;
    if (!qkv || !a_proj || !b_proj || !base_conv_state ||
        !keep_qkv || !keep_a || !keep_b || !conv_hist_init) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const int32_t conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
    const int64_t total_rows = (int64_t)bsz * seqlen;
    const int64_t qkv_vec = (total_rows * conv_dim * (int64_t)sizeof(half) + 15) >> 4;
    const int64_t work = qkv_vec > conv_dim ? qkv_vec : conv_dim;
    int blocks = (int)((work + 255) / 256);
    if (blocks < 1) blocks = 1;
    if (blocks > 512) blocks = 512;

    cudaError_t err = gdn_launch_kernel_pdl(
        gdn_proj_keep_capture_kernel,
        dim3((unsigned)blocks, 1, 1),
        dim3(256, 1, 1),
        0,
        (cudaStream_t)stream,
        (const half*)qkv,
        (const half*)a_proj,
        (const half*)b_proj,
        (const half*)base_conv_state,
        (half*)keep_qkv,
        (half*)keep_a,
        (half*)keep_b,
        (half*)conv_hist_init,
        d_slots,
        slot,
        bsz,
        seqlen,
        conv_dim,
        num_v_heads,
        slots,
        layer_idx);
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_proj_keep_capture_batch_v2] launch failed: %s\n", cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

int es_gdn_proj_keep_capture_v2(
    const void* qkv,
    const void* a_proj,
    const void* b_proj,
    const void* base_conv_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const int32_t* d_slots,
    int32_t slot,
    int32_t rows,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t layer_idx,
    es_stream_t stream)
{
    return es_gdn_proj_keep_capture_batch_v2(
        qkv, a_proj, b_proj, base_conv_state,
        keep_qkv, keep_a, keep_b, conv_hist_init,
        d_slots, slot, 1, rows,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_gdn_layers, slots, layer_idx, stream);
}

int es_gdn_step_proj_keep_batch_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    void* spare_conv_state,
    void* spare_ssm_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t bsz,
    int32_t seqlen,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream)
{
    if (bsz <= 0 || seqlen < 0 || !spare_conv_state || !spare_ssm_state) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (seqlen == 0) return (int)ES_OK;

    // Single-launch fused capture + staged step for verify windows (seqlen < 16).
    if (seqlen < 16 && base_conv_state != spare_conv_state) {
        if (!qkv || !conv_w || !base_conv_state || !base_ssm_state ||
            !keep_qkv || !keep_a || !keep_b || !conv_hist_init ||
            !a_proj || !b_proj || !A_log || !dt_bias || !out ||
            num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
            head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
            head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
            head_k_dim != head_v_dim ||
            num_gdn_layers <= 0 || slots <= 0 ||
            layer_idx < 0 || layer_idx >= num_gdn_layers ||
            (group_factor <= 0 && group_factor != -1) ||
            (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
            (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
            return (int)ES_ERR_INVALID_ARG;
        }
        const int32_t gf = (group_factor > 0) ? group_factor : (num_v_heads / num_k_heads);
        const int width = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim;
        const int64_t conv_per_ls = (int64_t)width * GDN_K;
        const int64_t ssm_per_ls = (int64_t)num_v_heads * head_k_dim * head_v_dim;
        return (int)gdn_launch_step_proj_keep(
            qkv, conv_w, conv_b,
            (const half*)base_conv_state, base_ssm_state,
            (half*)spare_conv_state, spare_ssm_state,
            (half*)keep_qkv, (half*)keep_a, (half*)keep_b, (half*)conv_hist_init,
            a_proj, b_proj, A_log, dt_bias,
            d_slots, out, bsz, seqlen,
            num_k_heads, head_k_dim, num_v_heads, head_v_dim, gf,
            conv_per_ls, ssm_per_ls, slots, layer_idx, state_is_f16, (cudaStream_t)stream);
    }

    int cap_st = es_gdn_proj_keep_capture_batch_v2(
        qkv, a_proj, b_proj, base_conv_state,
        keep_qkv, keep_a, keep_b, conv_hist_init,
        d_slots, 0, bsz, seqlen,
        num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_gdn_layers, slots, layer_idx, stream);
    if (cap_st != (int)ES_OK) return cap_st;

    // staged_mode = 1 reads base_{conv,ssm}_state read-only and writes end-of-window
    // state into spare_{conv,ssm}_state, leaving base untouched for O(1) swap or replay.
    es_status_t st = state_is_f16
        ? es_gdn_step_v2_f16state_impl(
              qkv, conv_w, conv_b,
              const_cast<void*>(base_conv_state), const_cast<void*>(base_ssm_state),
              spare_conv_state, spare_ssm_state,
              a_proj, b_proj, A_log, dt_bias,
              d_slots, out,
              bsz, seqlen, num_k_heads, head_k_dim,
              num_v_heads, head_v_dim, num_gdn_layers,
              slots, group_factor, layer_idx,
              1, 0, 0, stream)
        : es_gdn_step_v2_impl(
              qkv, conv_w, conv_b,
              const_cast<void*>(base_conv_state), const_cast<void*>(base_ssm_state),
              spare_conv_state, spare_ssm_state,
              a_proj, b_proj, A_log, dt_bias,
              d_slots, out,
              bsz, seqlen, num_k_heads, head_k_dim,
              num_v_heads, head_v_dim, num_gdn_layers,
              slots, group_factor, layer_idx,
              1, 0, 0, stream);
    return (int)st;
}

int es_gdn_step_proj_keep_v2(
    const void* qkv,
    const void* conv_w,
    const void* conv_b,
    const void* base_conv_state,
    const void* base_ssm_state,
    void* spare_conv_state,
    void* spare_ssm_state,
    void* keep_qkv,
    void* keep_a,
    void* keep_b,
    void* conv_hist_init,
    const void* a_proj,
    const void* b_proj,
    const void* A_log,
    const void* dt_bias,
    const int32_t* d_slots,
    void* out,
    int32_t rows,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream)
{
    return es_gdn_step_proj_keep_batch_v2(
        qkv, conv_w, conv_b, base_conv_state, base_ssm_state,
        spare_conv_state, spare_ssm_state,
        keep_qkv, keep_a, keep_b, conv_hist_init,
        a_proj, b_proj, A_log, dt_bias, d_slots, out,
        1, rows, num_k_heads, head_k_dim, num_v_heads, head_v_dim,
        num_gdn_layers, slots, group_factor, layer_idx, state_is_f16, stream);
}

int es_gdn_proj_replay_v2(
    const void* keep_qkv,
    const void* keep_a,
    const void* keep_b,
    const void* conv_hist_init,
    const void* conv_w,
    const void* conv_b,
    const void* A_log,
    const void* dt_bias,
    void* base_conv_state,
    void* base_ssm_state,
    const int32_t* d_slots,
    int32_t slot,
    int32_t keep,
    int32_t num_k_heads,
    int32_t head_k_dim,
    int32_t num_v_heads,
    int32_t head_v_dim,
    int32_t num_gdn_layers,
    int32_t slots,
    int32_t group_factor,
    int32_t layer_idx,
    int32_t state_is_f16,
    es_stream_t stream)
{
    if (keep < 0 || num_k_heads <= 0 || num_v_heads <= 0 || num_v_heads > GDN_MAX_V_HEADS ||
        head_k_dim <= 0 || head_k_dim > GDN_MAX_D ||
        head_v_dim <= 0 || head_v_dim > GDN_MAX_D ||
        num_gdn_layers <= 0 || slots <= 0 ||
        layer_idx < 0 || layer_idx >= num_gdn_layers ||
        (!d_slots && (slot < 0 || slot >= slots)) ||
        (group_factor <= 0 && group_factor != -1) ||
        (group_factor > 0 && num_k_heads * group_factor != num_v_heads) ||
        (group_factor == -1 && (num_v_heads % num_k_heads) != 0)) {
        return (int)ES_ERR_INVALID_ARG;
    }
    if (keep == 0) return (int)ES_OK;
    if (!keep_qkv || !keep_a || !keep_b || !conv_hist_init ||
        !conv_w || !A_log || !dt_bias ||
        !base_conv_state || !base_ssm_state) {
        return (int)ES_ERR_INVALID_ARG;
    }

    const int32_t gf = (group_factor > 0) ? group_factor : (num_v_heads / num_k_heads);
    cudaStream_t cu_stream = (cudaStream_t)stream;

    // Chunkwise WY state-only advancement for keep >= 32 (avoids 3*keep barriers).
    // Temporarily keep exact sequential replay until WY state-only prep parity is fixed.
    if (false && keep >= 32 && keep <= GDN_WY_MAX_SEG && head_k_dim == head_v_dim) {
        const size_t sz_k  = align256((size_t)num_k_heads * keep * head_k_dim * sizeof(half));
        const size_t sz_vu = align256((size_t)num_v_heads * keep * head_v_dim * sizeof(half));
        const size_t sz_w  = align256((size_t)num_v_heads * keep * head_k_dim * sizeof(half));
        const size_t sz_g  = align256((size_t)num_v_heads * keep * sizeof(float));
        const size_t sz_b  = align256((size_t)num_v_heads * keep * sizeof(float));
        const size_t need_bytes = sz_k + sz_vu + sz_w + sz_g + sz_b;

        void* scratch_base = gdn_ensure_wy_scratch(need_bytes, cu_stream, "es_gdn_proj_replay_v2");
        if (scratch_base) {
            return (int)gdn_launch_proj_replay_wy(
                (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
                (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
                (const float*)A_log, (const float*)dt_bias,
                (half*)base_conv_state, base_ssm_state,
                d_slots, slot, keep,
                num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                gf, slots, layer_idx, state_is_f16,
                scratch_base, cu_stream);
        }
    }

    const bool use_v16 = (int64_t)num_v_heads * ((head_v_dim + 31) / 32) < (int64_t)pk_num_sms();
    cudaError_t err;
    if (use_v16) {
        const int v_tiles = (head_v_dim + 15) / 16;
        dim3 grid((unsigned)num_v_heads, (unsigned)v_tiles, 1);
        dim3 block(4u, (unsigned)PK_K_THREADS, 1);
        err = state_is_f16
            ? gdn_launch_kernel_pdl(
                  gdn_proj_replay_kernel<half, 16>, grid, block, 0, cu_stream,
                  (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
                  (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
                  (const float*)A_log, (const float*)dt_bias,
                  (half*)base_conv_state, (half*)base_ssm_state,
                  d_slots, slot, keep,
                  num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                  gf, slots, layer_idx)
            : gdn_launch_kernel_pdl(
                  gdn_proj_replay_kernel<float, 16>, grid, block, 0, cu_stream,
                  (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
                  (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
                  (const float*)A_log, (const float*)dt_bias,
                  (half*)base_conv_state, (float*)base_ssm_state,
                  d_slots, slot, keep,
                  num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                  gf, slots, layer_idx);
    } else {
        const int v_tiles = (head_v_dim + 31) / 32;
        dim3 grid((unsigned)num_v_heads, (unsigned)v_tiles, 1);
        dim3 block(8u, (unsigned)PK_K_THREADS, 1);
        err = state_is_f16
            ? gdn_launch_kernel_pdl(
                  gdn_proj_replay_kernel<half, 32>, grid, block, 0, cu_stream,
                  (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
                  (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
                  (const float*)A_log, (const float*)dt_bias,
                  (half*)base_conv_state, (half*)base_ssm_state,
                  d_slots, slot, keep,
                  num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                  gf, slots, layer_idx)
            : gdn_launch_kernel_pdl(
                  gdn_proj_replay_kernel<float, 32>, grid, block, 0, cu_stream,
                  (const half*)keep_qkv, (const half*)keep_a, (const half*)keep_b,
                  (const half*)conv_hist_init, (const half*)conv_w, (const half*)conv_b,
                  (const float*)A_log, (const float*)dt_bias,
                  (half*)base_conv_state, (float*)base_ssm_state,
                  d_slots, slot, keep,
                  num_k_heads, head_k_dim, num_v_heads, head_v_dim,
                  gf, slots, layer_idx);
    }

    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_proj_replay_v2] launch failed: %s\n", cudaGetErrorString(err));
        return (int)ES_ERR_CUDA;
    }
    return (int)ES_OK;
}

}  // extern "C"
