#pragma once
// DSA indexer radix/top-k selection constants and device helpers.
// Caller must include common/es_stream_scratch.cuh at file scope before this header.

using es_nc_gdp_dsa::nc_align256;

constexpr int32_t NC_DSA_TOPK_DPOS_MAX_SCORES = 524288;
constexpr int32_t NC_DSA_RADIX_MAX_CTAS = 256;
constexpr int32_t NC_DSA_RADIX_BINS0 = 2048;  // bits [31:21]
constexpr int32_t NC_DSA_RADIX_BINS1 = 2048;  // bits [20:10]
constexpr int32_t NC_DSA_RADIX_BINS2 = 1024;  // bits [9:0]

struct alignas(256) NcDsaRadixState {
    uint32_t hist0[NC_DSA_RADIX_BINS0];
    uint32_t hist1[NC_DSA_RADIX_BINS1];
    uint32_t hist2[NC_DSA_RADIX_BINS2];
    uint32_t prefix;
    uint32_t prefix_mask;
    int32_t need_k;
    int32_t eq_total;
    int32_t gt_count;
    int32_t eq_needed;
    int32_t out_pos;
    int32_t eq_rem;
    int32_t cta_eq_cnt[NC_DSA_RADIX_MAX_CTAS];
    int32_t cta_eq_off[NC_DSA_RADIX_MAX_CTAS];
};

struct NcDsaTopkBuffers {
    float* scores = nullptr;
    NcDsaRadixState* states = nullptr;
    float* cand_scores = nullptr;
    int32_t* cand_idx = nullptr;
};

inline bool nc_dsa_ensure_topk_scratch(
    int32_t num_rows,
    int32_t score_stride,
    bool is_dpos,
    cudaStream_t cu_stream,
    NcDsaTopkBuffers* out) {
    if (!out || num_rows <= 0 || score_stride <= 0) {
        return false;
    }
    const int32_t alloc_rows = (is_dpos && num_rows < 8) ? 8 : num_rows;
    const size_t rows_sz = static_cast<size_t>(alloc_rows);
    const size_t stride_sz = static_cast<size_t>(score_stride);
    if (rows_sz > ((SIZE_MAX - 255u) / sizeof(float)) / stride_sz ||
        rows_sz > (SIZE_MAX - 255u) / sizeof(NcDsaRadixState) ||
        rows_sz > (SIZE_MAX - 255u) / (2048u * sizeof(float))) {
        return false;
    }
    const size_t scores_bytes = nc_align256(rows_sz * stride_sz * sizeof(float));
    const size_t states_bytes = nc_align256(rows_sz * sizeof(NcDsaRadixState));
    const size_t cand_scores_bytes = nc_align256(rows_sz * 2048u * sizeof(float));
    const size_t cand_idx_bytes = nc_align256(rows_sz * 2048u * sizeof(int32_t));
    if (scores_bytes > SIZE_MAX - states_bytes ||
        scores_bytes + states_bytes > SIZE_MAX - cand_scores_bytes ||
        scores_bytes + states_bytes + cand_scores_bytes > SIZE_MAX - cand_idx_bytes) {
        return false;
    }
    const size_t need_bytes = scores_bytes + states_bytes + cand_scores_bytes + cand_idx_bytes;

    static std::mutex s_mu[2];
    static es_internal::EsStreamBufSlot s_slots[2][es_internal::kEsMaxDevices][es_internal::kEsMaxStreams] = {};
    static es_internal::EsRetiredBuf* s_ret[2][es_internal::kEsMaxDevices] = {};
    const int bucket = is_dpos ? 1 : 0;
    uint8_t* base = es_internal::es_get_stream_buf_slot<uint8_t>(
        s_slots[bucket], s_ret[bucket], s_mu[bucket], nullptr, 0u, need_bytes, false, cu_stream);
    if (!base) {
        return false;
    }
    out->scores = reinterpret_cast<float*>(base);
    base += scores_bytes;
    out->states = reinterpret_cast<NcDsaRadixState*>(base);
    base += states_bytes;
    out->cand_scores = reinterpret_cast<float*>(base);
    base += cand_scores_bytes;
    out->cand_idx = reinterpret_cast<int32_t*>(base);
    return true;
}
