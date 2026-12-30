#include "gdn/core/gdn_common.cuh"
#include "common/es_pdl.cuh"

namespace {

__global__ void gdn_v2_commit_kernel(
    half* __restrict__ base_conv, float* __restrict__ base_ssm,
    const half* __restrict__ stage_conv, const float* __restrict__ stage_ssm,
    const int32_t* __restrict__ d_slots,
    int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls)
{
    int b = blockIdx.y;
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) return;
    int64_t tid_global = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t conv_bytes = conv_per_ls * (int64_t)sizeof(half);
    int64_t ssm_bytes  = ssm_per_ls * (int64_t)sizeof(float);
    for (int L = 0; L < num_gdn_layers; ++L) {
        int64_t ls = (int64_t)L * slots + slot;
        copy_bytes_grid_strided(
            base_conv + ls * conv_per_ls,
            stage_conv + ls * conv_per_ls,
            conv_bytes, tid_global, stride);
        copy_bytes_grid_strided(
            base_ssm + ls * ssm_per_ls,
            stage_ssm + ls * ssm_per_ls,
            ssm_bytes, tid_global, stride);
    }
}

__global__ void gdn_v2_commit_f16state_kernel(
    half* __restrict__ base_conv, half* __restrict__ base_ssm,
    const half* __restrict__ stage_conv, const half* __restrict__ stage_ssm,
    const int32_t* __restrict__ d_slots,
    int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls)
{
    int b = blockIdx.y;
    int slot = d_slots ? d_slots[b] : b;
    if (slot < 0 || slot >= slots) return;
    int64_t tid_global = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t conv_bytes = conv_per_ls * (int64_t)sizeof(half);
    int64_t ssm_bytes  = ssm_per_ls * (int64_t)sizeof(half);
    for (int L = 0; L < num_gdn_layers; ++L) {
        int64_t ls = (int64_t)L * slots + slot;
        copy_bytes_grid_strided(
            base_conv + ls * conv_per_ls,
            stage_conv + ls * conv_per_ls,
            conv_bytes, tid_global, stride);
        copy_bytes_grid_strided(
            base_ssm + ls * ssm_per_ls,
            stage_ssm + ls * ssm_per_ls,
            ssm_bytes, tid_global, stride);
    }
}

// Single-launch vectorized 288-CTA commit copying ALL num_layers for a single target_slot
// from stage + step_idx * step_stride into base + (li * max_slots + target_slot) * elems_per_slot.
template <typename SsmT>
__global__ void gdn_v2_commit_step_all_kernel(
    half* __restrict__ base_conv, SsmT* __restrict__ base_ssm,
    const half* __restrict__ stage_conv_step, const SsmT* __restrict__ stage_ssm_step,
    int32_t target_slot, int32_t max_slots,
    int64_t conv_elems_per_slot, int64_t ssm_elems_per_slot,
    int32_t num_layers)
{
    es_internal::es_pdl_wait();
    int64_t tid_global = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    int64_t conv_bytes = conv_elems_per_slot * (int64_t)sizeof(half);
    int64_t ssm_bytes  = ssm_elems_per_slot * (int64_t)sizeof(SsmT);
    for (int li = 0; li < num_layers; ++li) {
        int64_t dst_ls = (int64_t)li * max_slots + target_slot;
        int64_t src_li = (int64_t)li;
        copy_bytes_grid_strided(
            base_conv + dst_ls * conv_elems_per_slot,
            stage_conv_step + src_li * conv_elems_per_slot,
            conv_bytes, tid_global, stride);
        copy_bytes_grid_strided(
            base_ssm + dst_ls * ssm_elems_per_slot,
            stage_ssm_step + src_li * ssm_elems_per_slot,
            ssm_bytes, tid_global, stride);
    }
    gdn_pdl_trigger();
}

// ---------------------------------------------------------------------------
// Post-recurrence q/k conv_state update: grid = (bsz, num_k_heads), block = 128.
// Updates dst_conv for q and k channels in O(1) time regardless of seqlen.
// When CHECKPOINT is true and step_conv_stride_elems > 0, persists the q/k
// conv window at the end of every token t = 0 .. seqlen - 1 to
// dst_conv + t * step_conv_stride_elems.
// Runs after the recurrence kernel on the same stream so src_conv == dst_conv
// is 100% race-free across all v_heads and v_tiles.

__global__ void gdn_state_pack_bf16_kernel(
    const float* __restrict__ ssm_f32,
    __nv_bfloat16* __restrict__ ssm_bf16,
    int64_t numel)
{
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
        ssm_bf16[i] = __float2bfloat16(ssm_f32[i]);
    }
}

__global__ void gdn_state_unpack_bf16_kernel(
    const __nv_bfloat16* __restrict__ ssm_bf16,
    float* __restrict__ ssm_f32,
    int64_t numel)
{
    int64_t stride = (int64_t)gridDim.x * blockDim.x;
    for (int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; i < numel; i += stride) {
        ssm_f32[i] = __bfloat162float(ssm_bf16[i]);
    }
}

}  // namespace

es_status_t gdn_launch_commit_f32(
    half* base_conv_state, float* base_ssm_state,
    const half* stage_conv_state, const float* stage_ssm_state,
    const int32_t* d_slots, int32_t bsz, int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls, cudaStream_t cu_stream)
{
    if (bsz <= 0 || bsz > 65535) return ES_ERR_INVALID_ARG;
    int commit_ctas = num_gdn_layers * 8;
    if (commit_ctas > 288) commit_ctas = 288;
    if (commit_ctas < 1) commit_ctas = 1;
    dim3 commit_grid((unsigned)commit_ctas, (unsigned)bsz, 1);
    gdn_v2_commit_kernel<<<commit_grid, 256, 0, cu_stream>>>(
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        d_slots, slots, num_gdn_layers, conv_per_ls, ssm_per_ls);
    const cudaError_t err_c = cudaGetLastError();
    if (err_c != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2:commit] launch failed: %s\n", cudaGetErrorString(err_c));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t gdn_launch_commit_f16state(
    half* base_conv_state, half* base_ssm_state,
    const half* stage_conv_state, const half* stage_ssm_state,
    const int32_t* d_slots, int32_t bsz, int32_t slots, int32_t num_gdn_layers,
    int64_t conv_per_ls, int64_t ssm_per_ls, cudaStream_t cu_stream)
{
    if (bsz <= 0 || bsz > 65535) return ES_ERR_INVALID_ARG;
    int commit_ctas = num_gdn_layers * 8;
    if (commit_ctas > 288) commit_ctas = 288;
    if (commit_ctas < 1) commit_ctas = 1;
    dim3 commit_grid((unsigned)commit_ctas, (unsigned)bsz, 1);
    gdn_v2_commit_f16state_kernel<<<commit_grid, 256, 0, cu_stream>>>(
        base_conv_state, base_ssm_state,
        stage_conv_state, stage_ssm_state,
        d_slots, slots, num_gdn_layers, conv_per_ls, ssm_per_ls);
    const cudaError_t err_c = cudaGetLastError();
    if (err_c != cudaSuccess) {
        fprintf(stderr, "[es_gdn_step_v2_f16state:commit] launch failed: %s\n", cudaGetErrorString(err_c));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

extern "C" {

es_status_t es_gdn_commit_step_all(
    void* base_conv, void* base_ssm,
    const void* stage_conv, const void* stage_ssm,
    int32_t step_idx, int32_t target_slot, int32_t max_slots,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    int64_t conv_elems_per_slot, int64_t ssm_elems_per_slot,
    int32_t num_layers, es_stream_t stream)
{
    if (!base_conv || !base_ssm || !stage_conv || !stage_ssm ||
        step_idx < 0 || target_slot < 0 || max_slots <= 0 || target_slot >= max_slots ||
        step_conv_stride_elems < 0 || step_ssm_stride_elems < 0 ||
        conv_elems_per_slot < 0 || ssm_elems_per_slot < 0 ||
        num_layers <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const half*  src_conv = (const half*)stage_conv + (int64_t)step_idx * step_conv_stride_elems;
    const float* src_ssm  = (const float*)stage_ssm + (int64_t)step_idx * step_ssm_stride_elems;
    const cudaError_t err_c = gdn_launch_kernel_pdl(
        gdn_v2_commit_step_all_kernel<float>, dim3(288, 1, 1), dim3(256, 1, 1), 0, (cudaStream_t)stream,
        (half*)base_conv, (float*)base_ssm,
        src_conv, src_ssm,
        target_slot, max_slots,
        conv_elems_per_slot, ssm_elems_per_slot, num_layers);
    if (err_c != cudaSuccess) {
        fprintf(stderr, "[es_gdn_commit_step_all] launch failed: %s\n", cudaGetErrorString(err_c));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_gdn_commit_step_all_f16state(
    void* base_conv, void* base_ssm,
    const void* stage_conv, const void* stage_ssm,
    int32_t step_idx, int32_t target_slot, int32_t max_slots,
    int64_t step_conv_stride_elems, int64_t step_ssm_stride_elems,
    int64_t conv_elems_per_slot, int64_t ssm_elems_per_slot,
    int32_t num_layers, es_stream_t stream)
{
    if (!base_conv || !base_ssm || !stage_conv || !stage_ssm ||
        step_idx < 0 || target_slot < 0 || max_slots <= 0 || target_slot >= max_slots ||
        step_conv_stride_elems < 0 || step_ssm_stride_elems < 0 ||
        conv_elems_per_slot < 0 || ssm_elems_per_slot < 0 ||
        num_layers <= 0) {
        return ES_ERR_INVALID_ARG;
    }

    const half* src_conv = (const half*)stage_conv + (int64_t)step_idx * step_conv_stride_elems;
    const half* src_ssm  = (const half*)stage_ssm  + (int64_t)step_idx * step_ssm_stride_elems;
    const cudaError_t err_c = gdn_launch_kernel_pdl(
        gdn_v2_commit_step_all_kernel<half>, dim3(288, 1, 1), dim3(256, 1, 1), 0, (cudaStream_t)stream,
        (half*)base_conv, (half*)base_ssm,
        src_conv, src_ssm,
        target_slot, max_slots,
        conv_elems_per_slot, ssm_elems_per_slot, num_layers);
    if (err_c != cudaSuccess) {
        fprintf(stderr, "[es_gdn_commit_step_all_f16state] launch failed: %s\n", cudaGetErrorString(err_c));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_gdn_state_pack_bf16(
    const void* ssm_f32, void* ssm_bf16, int64_t numel, es_stream_t stream)
{
    if (numel < 0) return ES_ERR_INVALID_ARG;
    if (numel == 0) return ES_OK;
    if (!ssm_f32 || !ssm_bf16) return ES_ERR_INVALID_ARG;

    constexpr int threads = 256;
    int64_t blocks64 = (numel + threads - 1) / threads;
    unsigned int blocks = (blocks64 > 65535) ? 65535u : (unsigned int)blocks64;
    gdn_state_pack_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const float*)ssm_f32, (__nv_bfloat16*)ssm_bf16, numel);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_state_pack_bf16] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

es_status_t es_gdn_state_unpack_bf16(
    const void* ssm_bf16, void* ssm_f32, int64_t numel, es_stream_t stream)
{
    if (numel < 0) return ES_ERR_INVALID_ARG;
    if (numel == 0) return ES_OK;
    if (!ssm_bf16 || !ssm_f32) return ES_ERR_INVALID_ARG;

    constexpr int threads = 256;
    int64_t blocks64 = (numel + threads - 1) / threads;
    unsigned int blocks = (blocks64 > 65535) ? 65535u : (unsigned int)blocks64;
    gdn_state_unpack_bf16_kernel<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        (const __nv_bfloat16*)ssm_bf16, (float*)ssm_f32, numel);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        fprintf(stderr, "[es_gdn_state_unpack_bf16] launch failed: %s\n", cudaGetErrorString(err));
        return ES_ERR_CUDA;
    }
    return ES_OK;
}

}  // extern "C"
