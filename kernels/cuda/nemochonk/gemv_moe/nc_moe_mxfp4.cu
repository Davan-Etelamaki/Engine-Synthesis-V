// Public C dispatchers for NemoChonk MXFP4 MoE W1, W2, and scratch prewarm entry points.
#include "es_kernels/nemochonk.h"
#include "nc_moe_mxfp4_common.cuh"

#include <cstdlib>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>

namespace {

constexpr int32_t kSortedActMinRows = 128;

bool moe_fp4tc_opt_in() {
    // Native sm_120a block-scale FP4 TC path: enabled by default, with the launch
    // helpers falling back to the WMMA tile path on devices without FP4 TC support.
    // ES_NC_MOE_FP4TC=0 opts out.
    static const bool enabled = []() {
        const char* v = std::getenv("ES_NC_MOE_FP4TC");
        return !(v != nullptr && v[0] == '0' && v[1] == '\0');
    }();
    return enabled;
}

struct NcMoeSortedActMeta {
    const void* act_ptr = nullptr;
    const int32_t* moe_ids = nullptr;
    int32_t total_rk = 0;
    int32_t num_experts = 0;
    int32_t moe_inter = 0;
    cudaStream_t stream = nullptr;
    bool valid = false;
};

std::mutex g_sorted_act_mu;
NcMoeSortedActMeta g_sorted_act_meta[16];

int32_t cur_dev_idx() {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 16) return -1;
    return dev;
}

void record_sorted_act(
    const void* act_ptr, const int32_t* moe_ids, int32_t total_rk,
    int32_t num_experts, int32_t moe_inter, cudaStream_t stream, bool enabled) {
    const int32_t dev = cur_dev_idx();
    if (dev < 0) return;
    std::lock_guard<std::mutex> lock(g_sorted_act_mu);
    NcMoeSortedActMeta& m = g_sorted_act_meta[dev];
    if (enabled) {
        m.act_ptr = act_ptr;
        m.moe_ids = moe_ids;
        m.total_rk = total_rk;
        m.num_experts = num_experts;
        m.moe_inter = moe_inter;
        m.stream = stream;
        m.valid = true;
    } else if (m.valid && m.act_ptr == act_ptr) {
        m.valid = false;
    }
}

bool consume_sorted_act(
    const void* act_ptr, const int32_t* moe_ids, int32_t total_rk,
    int32_t num_experts, int32_t moe_inter, cudaStream_t stream) {
    const int32_t dev = cur_dev_idx();
    if (dev < 0) return false;
    std::lock_guard<std::mutex> lock(g_sorted_act_mu);
    NcMoeSortedActMeta& m = g_sorted_act_meta[dev];
    const bool match = m.valid && m.act_ptr == act_ptr && m.moe_ids == moe_ids &&
                       m.total_rk == total_rk && m.num_experts == num_experts &&
                       m.moe_inter == moe_inter && m.stream == stream;
    if (m.valid && m.act_ptr == act_ptr) {
        m.valid = false;
    }
    return match;
}

}  // namespace

extern "C" {

es_status_t es_nc_moe_mxfp4_w1_act_f16(
    const void* latent_in_f16,
    const int32_t* moe_ids,
    void* const* w1_w_ptrs,
    void* const* w1_sc_ptrs,
    void* out_act_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t latent_dim,
    int32_t moe_inter,
    float clamp_scale,
    es_stream_t stream)
{
    if (!latent_in_f16 || !moe_ids || !w1_w_ptrs || !w1_sc_ptrs || !out_act_f16 ||
        rows < 0 || top_k <= 0 || num_experts <= 0 ||
        latent_dim <= 0 || (latent_dim & 31) != 0 ||
        moe_inter <= 0 || clamp_scale <= 0.0f) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    if (static_cast<size_t>(top_k) > es_nc_mxfp4::kMaxDetPartialsFloats / static_cast<size_t>(latent_dim)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (rows == 1) {
        record_sorted_act(out_act_f16, moe_ids, 0, num_experts, moe_inter, cu_stream, false);
        const int32_t num_groups = latent_dim >> 5;
        const int32_t rows_per_cta = (num_groups <= 32) ? 8 : 4;
        const int32_t use_smem = (latent_dim <= 24576) ? 1 : 0;
        const size_t smem_bytes = use_smem ? ((size_t)latent_dim * sizeof(half)) : 0u;
        dim3 grid((uint32_t)((moe_inter + rows_per_cta - 1) / rows_per_cta), (uint32_t)top_k);
        dim3 block(128u);
        es_nc_mxfp4::launch_w1_decode1(
            grid, block, smem_bytes, cu_stream, use_smem,
            static_cast<const half*>(latent_in_f16),
            moe_ids,
            w1_w_ptrs,
            w1_sc_ptrs,
            static_cast<half*>(out_act_f16),
            num_experts,
            latent_dim,
            moe_inter,
            clamp_scale);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    const int64_t total_rk64 = (int64_t)rows * (int64_t)top_k;
    if (total_rk64 <= 0 || total_rk64 > 0x7fffffffLL) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_rk = (int32_t)total_rk64;
    if (rows >= 16) {
        const int64_t grid_y64 = ((int64_t)moe_inter + 63) / 64;
        if (grid_y64 > 65535) {
            return ES_ERR_INVALID_ARG;
        }
    }
    const int32_t tile_m = es_nc_mxfp4::select_prefill_tile_m(rows, total_rk, num_experts);
    const int32_t tile_shift = es_nc_mxfp4::tile_m_to_shift(tile_m);
    const int32_t tile_mask = (1 << tile_shift) - 1;
    es_nc_mxfp4::NcMoeGroupView grp{};
    if (!es_nc_mxfp4::ensure_group(
            moe_ids, total_rk, num_experts, tile_m, rows >= 16, cu_stream, false,
            static_cast<half*>(out_act_f16), moe_inter, &grp)) {
        return ES_ERR_CUDA;
    }

    const float inv_clamp_scale = 1.0f / clamp_scale;
    if (rows >= 16) {
        const int32_t max_tiles_bound = ((total_rk + tile_mask) >> tile_shift) + num_experts;
        const int32_t max_tiles = (total_rk < max_tiles_bound) ? total_rk : max_tiles_bound;
        const int32_t grid_y = (moe_inter + 63) / 64;
        const int32_t swap_grid = (max_tiles <= 65535) ? 1 : 0;
        const bool can_det_w2 =
            static_cast<size_t>(total_rk) <= es_nc_mxfp4::kMaxDetPartialsFloats / static_cast<size_t>(latent_dim);
        const bool sorted_act = (rows >= kSortedActMinRows) && can_det_w2;
        dim3 grid = swap_grid
            ? dim3((uint32_t)grid_y, (uint32_t)max_tiles)
            : dim3((uint32_t)max_tiles, (uint32_t)grid_y);
        dim3 block((uint32_t)((tile_m >= 64) ? 256u : 128u));
        if (tile_m >= 64 && moe_fp4tc_opt_in()) {
            es_nc_mxfp4::launch_w1_fp4tc(
                grid, block, cu_stream, tile_m,
                static_cast<const half*>(latent_in_f16),
                grp,
                w1_w_ptrs,
                w1_sc_ptrs,
                static_cast<half*>(out_act_f16),
                top_k,
                latent_dim,
                moe_inter,
                clamp_scale,
                inv_clamp_scale,
                swap_grid,
                sorted_act);
        } else {
            es_nc_mxfp4::launch_w1_wmma_tile(
                grid, block, cu_stream, tile_m,
                static_cast<const half*>(latent_in_f16),
                grp,
                w1_w_ptrs,
                w1_sc_ptrs,
                static_cast<half*>(out_act_f16),
                top_k,
                latent_dim,
                moe_inter,
                clamp_scale,
                inv_clamp_scale,
                swap_grid,
                sorted_act);
        }
        if (cudaGetLastError() != cudaSuccess) {
            record_sorted_act(out_act_f16, moe_ids, total_rk, num_experts, moe_inter, cu_stream, false);
            return ES_ERR_CUDA;
        }
        record_sorted_act(out_act_f16, moe_ids, total_rk, num_experts, moe_inter, cu_stream, sorted_act);
        return ES_OK;
    }

    record_sorted_act(out_act_f16, moe_ids, total_rk, num_experts, moe_inter, cu_stream, false);

    const int32_t num_groups = latent_dim >> 5;
    const int32_t max_active = (total_rk < num_experts) ? total_rk : num_experts;
    dim3 block(128u);
    const bool half_warp = (num_groups <= 32);
    dim3 grid(
        (uint32_t)(half_warp ? ((moe_inter + 7) / 8) : ((moe_inter + 3) / 4)),
        (uint32_t)max_active);
    es_nc_mxfp4::launch_w1_grouped_decode(
        grid, block, cu_stream, half_warp,
        static_cast<const half*>(latent_in_f16),
        grp,
        w1_w_ptrs,
        w1_sc_ptrs,
        static_cast<half*>(out_act_f16),
        top_k,
        latent_dim,
        moe_inter,
        clamp_scale,
        inv_clamp_scale);
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_moe_mxfp4_w2_accum_f16(
    const void* act_in_f16,
    const int32_t* moe_ids,
    const float* moe_weights,
    void* const* w2_w_ptrs,
    void* const* w2_sc_ptrs,
    void* out_sum_f16,
    int32_t rows,
    int32_t top_k,
    int32_t num_experts,
    int32_t moe_inter,
    int32_t latent_dim,
    es_stream_t stream)
{
    if (!act_in_f16 || !moe_ids || !moe_weights || !w2_w_ptrs || !w2_sc_ptrs || !out_sum_f16 ||
        rows < 0 || top_k <= 0 || num_experts <= 0 ||
        moe_inter <= 0 || (moe_inter & 31) != 0 ||
        latent_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    if (rows == 0) return ES_OK;
    if (static_cast<size_t>(top_k) > es_nc_mxfp4::kMaxDetPartialsFloats / static_cast<size_t>(latent_dim)) {
        return ES_ERR_INVALID_ARG;
    }

    cudaStream_t cu_stream = (cudaStream_t)stream;

    if (rows == 1) {
        dim3 grid((uint32_t)latent_dim);
        dim3 block(128u);
        es_nc_mxfp4::launch_w2_decode1(
            grid, block, cu_stream,
            static_cast<const half*>(act_in_f16),
            moe_ids,
            moe_weights,
            w2_w_ptrs,
            w2_sc_ptrs,
            static_cast<half*>(out_sum_f16),
            top_k,
            num_experts,
            moe_inter,
            latent_dim);
        return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
    }

    const int64_t out_numel = (int64_t)rows * (int64_t)latent_dim;
    if (out_numel <= 0 || (size_t)out_numel > SIZE_MAX / sizeof(float)) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t total_rk64 = (int64_t)rows * (int64_t)top_k;
    if (total_rk64 <= 0 || total_rk64 > 0x7fffffffLL) {
        return ES_ERR_INVALID_ARG;
    }
    const int32_t total_rk = (int32_t)total_rk64;
    if (rows >= 16) {
        const int64_t grid_y64 = ((int64_t)latent_dim + 63) / 64;
        if (grid_y64 > 65535) {
            return ES_ERR_INVALID_ARG;
        }
    }
    const bool eager_pool = (rows >= 16);
    const int32_t tile_m = es_nc_mxfp4::select_prefill_tile_m(rows, total_rk, num_experts);
    const int32_t tile_shift = es_nc_mxfp4::tile_m_to_shift(tile_m);
    const int32_t tile_mask = (1 << tile_shift) - 1;
    const int32_t num_groups = moe_inter >> 5;

    // Precompute split_k and deterministic partials mode (P0-6: zero unordered cross-CTA atomics).
    int32_t split_k = 1;
    bool use_n128 = false;
    int32_t max_tiles = 0;
    int32_t grid_y = 0;
    const bool use_fp4tc = (tile_m >= 64) && moe_fp4tc_opt_in() && es_nc_mxfp4::cur_dev_has_sm120_fp4tc();
    if (rows >= 16) {
        const int32_t max_tiles_bound = ((total_rk + tile_mask) >> tile_shift) + num_experts;
        max_tiles = (total_rk < max_tiles_bound) ? total_rk : max_tiles_bound;
        const bool allow_n128 = (tile_m < 128) || use_fp4tc;
        use_n128 = allow_n128 && (rows >= kSortedActMinRows) && (latent_dim >= 128) &&
            (((int64_t)((latent_dim + 127) / 128) * max_tiles) >= 188);
        const int32_t n_tile = use_n128 ? 128 : 64;
        grid_y = (latent_dim + n_tile - 1) / n_tile;
        if ((int64_t)grid_y * max_tiles < 188 && num_groups >= 4) {
            split_k = (num_groups >= 8) ? 4 : 2;
        }
    } else {
        const int32_t grid_x = (latent_dim + 3) / 4;
        const int32_t max_active = (total_rk < num_experts) ? total_rk : num_experts;
        const int64_t base_ctas = (int64_t)grid_x * max_active;
        if (base_ctas < 752 && num_groups >= 64) {
            int32_t target = (int32_t)((752 + base_ctas - 1) / base_ctas);
            int32_t max_split = num_groups / 32;
            if (target > 4) target = 4;
            if (target > max_split) target = max_split;
            if (target > 1) split_k = target;
        }
    }

    size_t det_need = static_cast<size_t>(out_numel);
    bool det_partials = false;
    if (static_cast<size_t>(total_rk) <= es_nc_mxfp4::kMaxDetPartialsFloats / static_cast<size_t>(latent_dim)) {
        const size_t rk_lat = static_cast<size_t>(total_rk) * static_cast<size_t>(latent_dim);
        if (static_cast<size_t>(split_k) <= es_nc_mxfp4::kMaxDetPartialsFloats / rk_lat) {
            det_need = rk_lat * static_cast<size_t>(split_k);
            det_partials = true;
        } else if (rk_lat <= es_nc_mxfp4::kMaxDetPartialsFloats) {
            split_k = 1;
            det_need = rk_lat;
            det_partials = true;
        }
    }

    const bool sorted_act_flag = (rows >= kSortedActMinRows) &&
        consume_sorted_act(act_in_f16, moe_ids, total_rk, num_experts, moe_inter, cu_stream);
    if (!det_partials) {
        if (sorted_act_flag || rows <= 1) {
            return ES_ERR_INVALID_ARG;
        }
        const size_t rk_per_row = static_cast<size_t>(top_k) * static_cast<size_t>(latent_dim);
        const int32_t chunk_rows = static_cast<int32_t>(es_nc_mxfp4::kMaxDetPartialsFloats / rk_per_row);
        if (chunk_rows <= 0 || chunk_rows >= rows) {
            return ES_ERR_INVALID_ARG;
        }
        for (int32_t r_off = 0; r_off < rows; r_off += chunk_rows) {
            const int32_t cur_rows = (rows - r_off < chunk_rows) ? (rows - r_off) : chunk_rows;
            const es_status_t st = es_nc_moe_mxfp4_w2_accum_f16(
                static_cast<const half*>(act_in_f16) + (size_t)r_off * (size_t)top_k * (size_t)moe_inter,
                moe_ids + (size_t)r_off * (size_t)top_k,
                moe_weights + (size_t)r_off * (size_t)top_k,
                w2_w_ptrs, w2_sc_ptrs,
                static_cast<half*>(out_sum_f16) + (size_t)r_off * (size_t)latent_dim,
                cur_rows, top_k, num_experts, moe_inter, latent_dim, stream);
            if (st != ES_OK) return st;
        }
        return ES_OK;
    }

    float* scratch = es_nc_mxfp4::get_f32_scratch(det_need, eager_pool, cu_stream);
    if (!scratch) {
        return ES_ERR_CUDA;
    }

    es_nc_mxfp4::NcMoeGroupView grp{};
    if (!es_nc_mxfp4::ensure_group(
            moe_ids, total_rk, num_experts, tile_m, eager_pool, cu_stream, true, nullptr, 0, &grp)) {
        return ES_ERR_CUDA;
    }

    if (rows >= 16) {
        const int32_t n_tile = use_n128 ? 128 : 64;
        const int32_t swap_grid = (max_tiles <= 65535) ? 1 : 0;
        const bool sorted_act = sorted_act_flag;
        dim3 grid = swap_grid
            ? dim3((uint32_t)grid_y, (uint32_t)max_tiles, (uint32_t)split_k)
            : dim3((uint32_t)max_tiles, (uint32_t)grid_y, (uint32_t)split_k);
        dim3 block((uint32_t)((tile_m >= 64) ? ((tile_m >= 128 && use_n128) ? 512 : 256) : (n_tile * 2)));
        if (use_fp4tc) {
            es_nc_mxfp4::launch_w2_fp4tc(
                grid, block, cu_stream, tile_m,
                static_cast<const half*>(act_in_f16),
                grp,
                moe_weights,
                w2_w_ptrs,
                w2_sc_ptrs,
                scratch,
                top_k,
                moe_inter,
                latent_dim,
                split_k,
                swap_grid,
                sorted_act,
                use_n128,
                det_partials);
        } else {
            es_nc_mxfp4::launch_w2_wmma_tile(
                grid, block, cu_stream, tile_m,
                static_cast<const half*>(act_in_f16),
                grp,
                moe_weights,
                w2_w_ptrs,
                w2_sc_ptrs,
                scratch,
                top_k,
                moe_inter,
                latent_dim,
                split_k,
                swap_grid,
                sorted_act,
                use_n128,
                det_partials);
        }
        if (cudaGetLastError() != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    } else {
        const int32_t grid_x = (latent_dim + 3) / 4;
        const int32_t max_active = (total_rk < num_experts) ? total_rk : num_experts;
        dim3 grid((uint32_t)grid_x, (uint32_t)max_active, (uint32_t)split_k);
        dim3 block(128u);
        es_nc_mxfp4::launch_w2_grouped_decode(
            grid, block, cu_stream, det_partials,
            static_cast<const half*>(act_in_f16),
            grp,
            moe_weights,
            w2_w_ptrs,
            w2_sc_ptrs,
            scratch,
            top_k,
            moe_inter,
            latent_dim,
            split_k);
        if (cudaGetLastError() != cudaSuccess) {
            return ES_ERR_CUDA;
        }
    }

    if (det_partials) {
        es_nc_mxfp4::launch_w2_det_reduce_f32_to_f16(
            cu_stream, scratch, moe_ids, static_cast<half*>(out_sum_f16),
            rows, top_k, split_k, num_experts, latent_dim);
    } else {
        const uint32_t cast_block = 256u;
        const uint32_t cast_grid = (uint32_t)((out_numel + cast_block - 1) / cast_block);
        es_nc_mxfp4::launch_f32_to_f16(
            cast_grid, cast_block, cu_stream, scratch, static_cast<half*>(out_sum_f16), out_numel);
    }
    return (cudaGetLastError() == cudaSuccess) ? ES_OK : ES_ERR_CUDA;
}

es_status_t es_nc_moe_mxfp4_prewarm_scratch(
    int32_t max_rows,
    int32_t latent_dim,
    es_stream_t stream)
{
    if (max_rows <= 0 || latent_dim <= 0) {
        return ES_ERR_INVALID_ARG;
    }
    const int64_t rk64 = (int64_t)max_rows * 16;
    if (rk64 > 0x7fffffffLL) {
        return ES_ERR_INVALID_ARG;
    }
    if ((size_t)max_rows > (SIZE_MAX / sizeof(float)) / (size_t)latent_dim) {
        return ES_ERR_INVALID_ARG;
    }
    cudaStream_t cu_stream = (cudaStream_t)stream;
    if (!es_nc_mxfp4::prewarm_scratch(max_rows, latent_dim, cu_stream)) {
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
