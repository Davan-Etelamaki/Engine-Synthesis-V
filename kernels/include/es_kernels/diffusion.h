#ifndef ES_KERNELS_DIFFUSION_H
#define ES_KERNELS_DIFFUSION_H

#include "types.h"

#ifdef __cplusplus
extern "C" {
#endif

/* ============================================================================
 * Diffusion Transformer, VAE, Non-Destructive LoRA, Sampler, and Conditioning
 * Preprocessor CUDA Kernels.
 * All BF16 kernels accumulate in FP32 and accept an explicit stream handle.
 * ============================================================================ */

/* GroupNorm (+ optional SiLU) over NCHW BF16 tensor [n, c, hw].
 * gamma and beta are optional BF16 [c] affine vectors (NULL => 1.0 / 0.0).
 * Normalizes each (n, group) slice across (c / num_groups) * hw elements.
 * Returns ES_ERR_INVALID_ARG on null x/out, bad dims, c % num_groups != 0, or eps <= 0. */
es_status_t es_diff_groupnorm_silu_bf16(
    const void* x,
    const void* gamma,
    const void* beta,
    void* out,
    int32_t n,
    int32_t c,
    int32_t hw,
    int32_t num_groups,
    float eps,
    int32_t apply_silu,
    es_stream_t stream);

/* Channel-wise RMSNorm (+ optional SiLU) over NCHW BF16 tensor [n, c, hw].
 * gamma: BF16 [c] (optional, NULL => 1.0), broadcast across (n, hw) to match
 *        spatial norm gamma shapes [C, 1, 1] and [C, 1, 1, 1].
 * For each (n_idx, p) with 0 <= p < hw:
 *   rms = sqrt(mean_c(x[n_idx, ch, p]^2) + eps)
 *   y = (x[n_idx, ch, p] / rms) * gamma[ch]
 *   if (apply_silu != 0) y = y / (1 + exp(-y))
 *   out[n_idx, ch, p] = bf16(y).
 * Returns ES_ERR_INVALID_ARG on null x/out, bad dims, or eps <= 0 / non-finite. */
es_status_t es_diff_rmsnorm_2d_gamma_bf16(
    const void* x,
    const void* gamma,
    void* out,
    int32_t n,
    int32_t c,
    int32_t hw,
    float eps,
    int32_t apply_silu,
    es_stream_t stream);

/* Direct NCHW 2D convolution in BF16 with FP32 accumulation and zero-padding.
 * x:      BF16 [n, c_in, h_in, w_in]
 * weight: BF16 [c_out, c_in, kh, kw]
 * bias:   optional BF16 [c_out] (NULL => 0.0)
 * out:    BF16 [n, c_out, h_out, w_out], h_out = (h_in + 2*pad_h - kh)/stride_h + 1. */
es_status_t es_diff_conv2d_bf16(
    const void* x,
    const void* weight,
    const void* bias,
    void* out,
    int32_t n,
    int32_t c_in,
    int32_t h_in,
    int32_t w_in,
    int32_t c_out,
    int32_t kh,
    int32_t kw,
    int32_t stride_h,
    int32_t stride_w,
    int32_t pad_h,
    int32_t pad_w,
    es_stream_t stream);

/* Nearest-neighbor 2D spatial upsampling on NCHW BF16 tensor.
 * x:   BF16 [n, c, h_in, w_in]
 * out: BF16 [n, c, h_in * scale, w_in * scale]. */
es_status_t es_diff_upsample2d_nearest_bf16(
    const void* x,
    void* out,
    int32_t n,
    int32_t c,
    int32_t h_in,
    int32_t w_in,
    int32_t scale,
    es_stream_t stream);

/* Qwen-Image 2.1 residual stage shortcut (T=1, first_chunk=True) in BF16.
 * mode == 0 (DupUp3D decoder): out[n, out_c, h_in*fs, w_in*fs] += DupUp3D(x_copy).
 *   Requires (out_c * factor_t * factor_s * factor_s) % in_c == 0.
 * mode == 1 (AvgDown3D encoder): out[n, out_c, h_in/fs, w_in/fs] += AvgDown3D(x_copy).
 *   Requires h_in % fs == 0, w_in % fs == 0, and (in_c * factor_t * factor_s * factor_s) % out_c == 0.
 * Accumulates in FP32 and writes BF16 in-place to out (x_copy must not alias out).
 * Returns ES_ERR_INVALID_ARG on null/alias pointers, bad mode/dims/factors, or non-divisible ratios. */
es_status_t es_diff_qwen21_res_shortcut_bf16(
    const void* x_copy,
    void* out,
    int32_t n,
    int32_t in_c,
    int32_t out_c,
    int32_t h_in,
    int32_t w_in,
    int32_t factor_t,
    int32_t factor_s,
    int32_t mode,
    es_stream_t stream);

/* Per-channel latent mean/std normalization (or inverse denormalization) in BF16.
 * x, out:    BF16 [n, c, hw]
 * mean, std: FP32 [c] (required non-NULL)
 * inverse == 0: out = (x - mean[ch]) / std[ch]
 * inverse != 0: out = x * std[ch] + mean[ch]. */
es_status_t es_diff_channel_norm_bf16(
    const void* x,
    const float* mean,
    const float* std,
    void* out,
    int32_t n,
    int32_t c,
    int32_t hw,
    int32_t inverse,
    es_stream_t stream);

/* Bias-free LayerNorm over dim followed by adaptive shift/scale modulation.
 * x, out:       BF16 [rows, dim]
 * shift, scale: optional BF16 [dim] broadcast across rows (NULL => 0.0)
 * out[r, d] = (1 + scale[d]) * norm(x[r, :])[d] + shift[d]. */
es_status_t es_diff_adaln_modulate_bf16(
    const void* x,
    const void* shift,
    const void* scale,
    void* out,
    int32_t rows,
    int32_t dim,
    float eps,
    es_stream_t stream);

/* Broadcast-gated residual addition in BF16 with FP32 arithmetic.
 * residual, x, out: BF16 [rows, dim]
 * gate:             BF16 [dim] broadcast across rows
 * out[r, d] = residual[r, d] + gate[d] * x[r, d]. */
es_status_t es_diff_gated_residual_bf16(
    const void* residual,
    const void* x,
    const void* gate,
    void* out,
    int32_t rows,
    int32_t dim,
    es_stream_t stream);

/* In-place 3D split-half rotary position embedding on BF16 tensor.
 * qk:     BF16 [seq_len, num_heads, head_dim]
 * pos_3d: int32 [seq_len, 3] containing (axis0, axis1, axis2) coordinates
 * dim0 + dim1 + dim2 == head_dim, each dimk >= 0 and even.
 * Within each section [offset, offset + dimk), pairs (i, i + dimk/2) rotate by
 * angle = pos_3d[s, k] * theta^(-2*i / dimk). */
es_status_t es_diff_mrope_3d_bf16(
    void* qk,
    const int32_t* pos_3d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    float theta,
    es_stream_t stream);

/* In-place 4D split-half rotary position embedding on BF16 tensor.
 * qk:     BF16 [seq_len, num_heads, head_dim]
 * pos_4d: int32 [seq_len, 4] containing (axis0, axis1, axis2, axis3) coordinates
 * dim0 + dim1 + dim2 + dim3 == head_dim, each dimk >= 0 and even.
 * Within each section [offset, offset + dimk), pairs (i, i + dimk/2) rotate by
 * angle = pos_4d[s, k] * theta^(-2*i / dimk). */
es_status_t es_diff_mrope_4d_bf16(
    void* qk,
    const int32_t* pos_4d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t dim3,
    float theta,
    es_stream_t stream);

/* In-place 3D interleaved rotary position embedding on BF16 tensor.
 * Same axis/frequency contract as es_diff_mrope_3d_bf16, except pairs are
 * adjacent (offset + 2*i, offset + 2*i + 1) matching Flux 3D RoPE. */
es_status_t es_diff_mrope_3d_interleaved_bf16(
    void* qk,
    const int32_t* pos_3d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    float theta,
    es_stream_t stream);

/* In-place 4D interleaved rotary position embedding on BF16 tensor.
 * Same axis/frequency contract as es_diff_mrope_4d_bf16, except pairs are
 * adjacent (offset + 2*i, offset + 2*i + 1) matching Flux 4D RoPE. */
es_status_t es_diff_mrope_4d_interleaved_bf16(
    void* qk,
    const int32_t* pos_4d,
    int32_t seq_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t dim0,
    int32_t dim1,
    int32_t dim2,
    int32_t dim3,
    float theta,
    es_stream_t stream);

/* Mixed-granularity scaled dot-product attention with FP32 online softmax.
 * q, out: BF16 [q_len, num_heads, head_dim]
 * k, v:   BF16 [kv_len, num_heads, head_dim] (requires kv_len >= q_len, head_dim <= 256)
 * Let q_offset = kv_len - q_len. For query global pos gp = q_offset + qi:
 *   - if gp < causal_prefix_len: attend keys kj in [0, min(gp + 1, kv_len))
 *   - else:                      attend all keys kj in [0, kv_len).
 * causal_prefix_len == 0 yields full bidirectional attention. */
es_status_t es_diff_causal_mmdit_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_heads,
    int32_t head_dim,
    int32_t causal_prefix_len,
    float sm_scale,
    es_stream_t stream);

/* Non-destructive low-rank adapter update: out += scale * (x @ A^T) @ B^T.
 * x:        BF16 [rows, in_dim]
 * out:      BF16 [rows, out_dim] (read-modify-write)
 * a_mat:    BF16 [rank, in_dim]
 * b_mat:    BF16 [out_dim, rank]
 * tmp_rank: caller-owned FP32 scratch [rows, rank] (zero global allocations).
 * Prefer es_diff_lora_apply_bf16_checked for explicit byte-size bounds validation. */
es_status_t es_diff_lora_apply_bf16(
    const void* x,
    void* out,
    const void* a_mat,
    const void* b_mat,
    float* tmp_rank,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t rank,
    float scale,
    es_stream_t stream);

/* Bounds-checked variant of es_diff_lora_apply_bf16 taking raw void* scratch
 * and explicit tmp_rank_bytes (must be >= rows * rank * sizeof(float)). */
es_status_t es_diff_lora_apply_bf16_checked(
    const void* x,
    void* out,
    const void* a_mat,
    const void* b_mat,
    void* tmp_rank,
    size_t tmp_rank_bytes,
    int32_t rows,
    int32_t in_dim,
    int32_t out_dim,
    int32_t rank,
    float scale,
    es_stream_t stream);

/* Classifier-free guidance combination with optional std-ratio rescaling in FP32.
 * cfg[i] = uncond[i] + guidance_scale * (cond[i] - uncond[i]).
 * When rescale_phi == 0.0f: out = cfg.
 * When 0.0f < rescale_phi <= 1.0f: computes population std(cond) and std(cfg)
 * cooperatively inside a single stream-isolated CTA with zero global mutable state;
 * ratio = (std_cfg > 1e-12f) ? (std_cond / std_cfg) : 1.0f;
 * out = cfg * (rescale_phi * ratio + (1.0f - rescale_phi)). */
es_status_t es_diff_cfg_combine_f32(
    const float* uncond,
    const float* cond,
    float* out,
    int64_t n,
    float guidance_scale,
    float rescale_phi,
    es_stream_t stream);

/* Flow-matching Euler integration step in FP32: out[i] = x[i] + dt * pred[i]. */
es_status_t es_diff_flow_euler_step_f32(
    const float* x,
    const float* pred,
    float* out,
    int64_t n,
    float dt,
    es_stream_t stream);

/* Second-order multistep solver update in FP32:
 * out[i] = c_x * x[i] + c_cur * d_cur[i] + c_prev * (d_prev ? d_prev[i] : 0.0f). */
es_status_t es_diff_dpmpp_2m_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float c_x,
    float c_cur,
    float c_prev,
    es_stream_t stream);

/* Counts non-finite (NaN / +Inf / -Inf) BF16 elements in x[0..n).
 * Clears caller-owned device scalar *d_nonfinite_count to 0 on stream, then writes count. */
es_status_t es_diff_check_finite_bf16(
    const void* x,
    int64_t n,
    int32_t* d_nonfinite_count,
    es_stream_t stream);

/* Accumulates non-finite (NaN / +Inf / -Inf) BF16 count from x[0..n) into
 * caller-owned device scalar *d_nonfinite_count via atomicAdd (no memset), enabling
 * a single D2H sync per pass instead of per tensor. */
es_status_t es_diff_check_finite_bf16_accum(
    const void* x,
    int64_t n,
    int32_t* d_nonfinite_count,
    es_stream_t stream);

/* Vectorized elementwise cast between BF16 and FP16.
 * dir == 0: BF16 -> FP16
 * dir == 1: FP16 -> BF16
 * Returns ES_ERR_INVALID_ARG on null src/dst, n <= 0, or dir not in {0, 1}. */
es_status_t es_diff_cast_bf16_f16(
    const void* src,
    void* dst,
    int64_t n,
    int32_t dir,
    es_stream_t stream);

/* Per-row power-of-2 prescaling cast from BF16 [rows, cols] to FP16 [rows, cols].
 * For each row with finite absmax > 8.0, computes exp_r = ceil(log2(absmax / 8.0))
 * (clamped to [0, 120]) so max(|dst_f16[r]|) <= 8.0 (leaving >8000x FP16 headroom
 * for downstream FP16 GEMM/Hadamard), stores exp_r in d_row_exp[r], and scales by
 * 2^(-exp_r) before rounding to FP16. Rows with absmax <= 8.0 or non-finite values
 * store exp_r = 0 and cast directly. */
es_status_t es_diff_bf16_to_f16_row_prescale(
    const void* src_bf16,
    void* dst_f16,
    int32_t* d_row_exp,
    int32_t rows,
    int32_t cols,
    es_stream_t stream);

/* Per-row power-of-2 unscaling cast from FP16 [rows, cols] to BF16 [rows, cols].
 * Multiplies each row r in FP32 by 2^(d_row_exp[r]) before rounding to BF16,
 * avoiding FP16 output overflow on large-activation encoders (e.g. T5-XXL). */
es_status_t es_diff_f16_to_bf16_row_unscale(
    const void* src_f16,
    void* dst_bf16,
    const int32_t* d_row_exp,
    int32_t rows,
    int32_t cols,
    es_stream_t stream);

/* Edge-detector conditioning preprocessor on interleaved RGB uint8 [h, w, 3].
 * Pipeline: BT.601 grayscale -> 5x5 Gaussian -> 3x3 Sobel mag/dir -> NMS + double
 * threshold -> 16-pass 8-neighbor hysteresis -> binary edge replicated to RGB.
 * scratch_f32: caller-owned FP32 buffer of at least 3 * h * w elements. */
es_status_t es_diff_preproc_canny_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    float* scratch_f32,
    int32_t h,
    int32_t w,
    float low_thresh,
    float high_thresh,
    es_stream_t stream);

/* Binary scribble conditioning preprocessor on interleaved RGB uint8 [h, w, 3].
 * Sobel magnitude on BT.601 grayscale thresholded at >= threshold, optional square
 * dilation with radius in [0, 16], optional invert (0 or 255 -> 255 or 0), RGB out. */
es_status_t es_diff_preproc_scribble_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    int32_t h,
    int32_t w,
    int32_t invert,
    int32_t dilate_radius,
    uint8_t threshold,
    es_stream_t stream);

/* Soft-edge / line-art conditioning preprocessor on interleaved RGB uint8 [h, w, 3].
 * mode_lineart == 0: Scharr gradient magnitude divided by 16, scaled by gain.
 * mode_lineart != 0: |Gauss3x3 - Gauss5x5| difference-of-Gaussians, scaled by gain.
 * Clamped to [0, 255], rounded to uint8, replicated to RGB. */
es_status_t es_diff_preproc_softedge_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    int32_t h,
    int32_t w,
    float gain,
    int32_t mode_lineart,
    es_stream_t stream);

/* Tile conditioning preprocessor on interleaved RGB uint8 [h, w, 3].
 * Independent RGB box blur with square radius in [0, 16] and clamp-to-edge borders.
 * blur_radius == 0 performs an exact RGB copy. */
es_status_t es_diff_preproc_tile_u8(
    const uint8_t* rgb_in,
    uint8_t* rgb_out,
    int32_t h,
    int32_t w,
    int32_t blur_radius,
    es_stream_t stream);

/* ============================================================================
 * Full-Graph BF16 Diffusion Transformer & Text-Encoder Kernels
 * ============================================================================ */

/* BF16 RMSNorm with learned [dim] gamma (weight, optional NULL => 1.0) and optional
 * fused residual addition. FP32 accumulation.
 * If add_residual != 0: r = x + residual_in; if residual_out != NULL: residual_out = r;
 *   out = rmsnorm(r) * weight.
 * If add_residual == 0: residual_in/residual_out are ignored; out = rmsnorm(x) * weight.
 * Returns ES_ERR_INVALID_ARG on null x/out, missing residual_in when add_residual != 0,
 * bad dims, or eps <= 0 / non-finite. */
es_status_t es_diff_rmsnorm_bf16(
    const void* x,
    const void* weight,
    const void* residual_in,
    void* residual_out,
    void* out,
    int32_t rows,
    int32_t dim,
    float eps,
    int32_t add_residual,
    es_stream_t stream);

/* In-place per-head QK RMSNorm in BF16 over [rows, num_heads, head_dim].
 * weight: optional BF16 [head_dim] gamma (NULL => 1.0). FP32 accumulation. */
es_status_t es_diff_rmsnorm_per_head_bf16(
    void* x,
    const void* weight,
    int32_t rows,
    int32_t num_heads,
    int32_t head_dim,
    float eps,
    es_stream_t stream);

/* Affine LayerNorm in BF16 over [rows, dim] with FP32 accumulation.
 * gamma, beta: optional BF16 [dim] (NULL => 1.0 / 0.0). Supports out == x aliasing. */
es_status_t es_diff_layernorm_bf16(
    const void* x,
    const void* gamma,
    const void* beta,
    void* out,
    int32_t rows,
    int32_t dim,
    float eps,
    es_stream_t stream);

/* Fused gated MLP activation in BF16 with FP32 arithmetic.
 * gate, up, out: BF16 [rows, inter_dim].
 * use_gelu == 0: out = silu(gate) * up.
 * use_gelu != 0: out = gelu_tanh(gate) * up. */
es_status_t es_diff_swiglu_bf16(
    const void* gate,
    const void* up,
    void* out,
    int32_t rows,
    int32_t inter_dim,
    int32_t use_gelu,
    es_stream_t stream);

/* Elementwise BF16 activation with FP32 arithmetic (supports x == out aliasing).
 * act_kind: 0 = SiLU, 1 = GELU_tanh, 2 = QuickGELU (x * sigmoid(1.702 * x)), 3 = ReLU.
 * Guarantees -Inf -> 0.0f (never NaN) across all kinds. */
es_status_t es_diff_act_bf16(
    const void* x,
    void* out,
    int64_t n,
    int32_t act_kind,
    es_stream_t stream);

/* Elementwise BF16 scaled add: out = a + scale_b * b with FP32 arithmetic.
 * When b_is_broadcast != 0, b has shape [dim] broadcast across rows.
 * a or b may alias out. */
es_status_t es_diff_add_bias_bf16(
    const void* a,
    const void* b,
    void* out,
    int32_t rows,
    int32_t dim,
    int32_t b_is_broadcast,
    float scale_b,
    es_stream_t stream);

/* Device-side sinusoidal timestep embedding in BF16 [dim] (dim must be positive even).
 * half = dim / 2, freqs[i] = exp(-log(max_period) * i / half),
 * args = t_val * scale * freqs[i].
 * flip_sin_to_cos != 0: [cos, sin]; otherwise [sin, cos]. */
es_status_t es_diff_sinusoidal_embed_bf16(
    float t_val,
    void* out,
    int32_t dim,
    float max_period,
    float scale,
    int32_t flip_sin_to_cos,
    es_stream_t stream);

/* Elementwise BF16 exact FP32 tanhf(x) (supports x == out aliasing). */
es_status_t es_diff_tanh_bf16(
    const void* x,
    void* out,
    int64_t n,
    es_stream_t stream);

/* Batched device-side sinusoidal timestep embedding in BF16 [batch, dim].
 * denom_minus_one == 0: denom = dim/2; != 0: denom = dim/2 - 1. */
es_status_t es_diff_sinusoidal_embed_ex_bf16(
    const float* timesteps,
    void* out,
    int32_t batch,
    int32_t dim,
    float max_period,
    int32_t flip_sin_to_cos,
    int32_t denom_minus_one,
    es_stream_t stream);

/* Device-side BF16 token embedding lookup.
 * d_token_ids: device int32 [seq_len]
 * embed_w:     device BF16 [vocab_size, hidden_dim]
 * out:         device BF16 [seq_len, hidden_dim]
 * Out-of-range token IDs (< 0 or >= vocab_size) emit zero rows (no OOB reads). */
es_status_t es_diff_embed_lookup_bf16(
    const int32_t* d_token_ids,
    const void* embed_w,
    void* out,
    int32_t seq_len,
    int32_t hidden_dim,
    int32_t vocab_size,
    es_stream_t stream);

/* Vectorized device-side BF16 <-> FP32 cast.
 * f32_to_bf16 == 0: BF16 -> FP32.
 * f32_to_bf16 == 1: FP32 -> BF16 (round-to-nearest-even). */
es_status_t es_diff_cast_bf16_f32(
    const void* src,
    void* dst,
    int64_t n,
    int32_t f32_to_bf16,
    es_stream_t stream);

/* Native BF16 dense linear projection via cuBLAS TensorCore GEMM (FP32 compute).
 * out[rows, n_dim] = x[rows, k_dim] @ w[n_dim, k_dim]^T + bias[n_dim].
 * bias is optional BF16 [n_dim] (NULL => no bias). */
es_status_t es_diff_linear_bf16(
    const void* x,
    const void* w,
    const void* bias,
    void* out,
    int32_t rows,
    int32_t k_dim,
    int32_t n_dim,
    es_stream_t stream);

/* Grouped-Query / Cross-Attention / Causal FlashAttention in BF16 (FP32 softmax).
 * q, out: BF16 [q_len, num_q_heads, head_dim]
 * k, v:   BF16 [kv_len, num_kv_heads, head_dim]
 * Requires num_q_heads % num_kv_heads == 0, 1 <= head_dim <= 256.
 * is_causal == 0: full bidirectional (supports arbitrary q_len and kv_len).
 * is_causal != 0: causal mask kj <= (kv_len - q_len) + qi (requires kv_len >= q_len). */
es_status_t es_diff_gqa_sdpa_bf16(
    const void* q,
    const void* k,
    const void* v,
    void* out,
    int32_t q_len,
    int32_t kv_len,
    int32_t num_q_heads,
    int32_t num_kv_heads,
    int32_t head_dim,
    int32_t is_causal,
    float sm_scale,
    es_stream_t stream);

/* ============================================================================
 * Multi-Arch FlashAttention-3 / SageAttention2, SVDQuant W4A4, FP8 E4M3 Linear,
 * and Extended Diffusion Sampler Kernels (sm_87, sm_89, sm_120a)
 * ============================================================================ */

/* 3-stage warp-specialized BF16 FlashAttention-3 over BSHD tensors.
 * q, out: BF16 [batch, q_len, n_q_heads, head_dim]
 * k, v:   BF16 [batch, kv_len, n_kv_heads, head_dim]
 * Requires head_dim in {64, 128}, n_q_heads % n_kv_heads == 0, scale > 0 finite. */
es_status_t es_diff_fa3_bf16(
    void* out,
    const void* q,
    const void* k,
    const void* v,
    int32_t batch,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float scale,
    int32_t is_causal,
    int32_t force_bf16_path,
    es_stream_t stream);

/* 3-stage warp-specialized FP8 E4M3 FlashAttention-3 over BSHD BF16 tensors.
 * Falls back to BF16 path when force_bf16_path != 0 or GPU lacks native FP8 MMA.
 * use_hadamard != 0 applies fast Walsh-Hadamard transform to reduce outliers. */
es_status_t es_diff_fa3_fp8(
    void* out,
    const void* q,
    const void* k,
    const void* v,
    int32_t batch,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float scale,
    int32_t is_causal,
    int32_t use_hadamard,
    int32_t force_bf16_path,
    es_stream_t stream);

/* 3-stage SageAttention2 (INT8 QK^T + FP8/BF16 P*V with Q/K/V smoothing).
 * Uses BF16 P*V when force_sm87_pv_bf16 != 0 or GPU lacks native FP8 MMA. */
es_status_t es_diff_sage_attn2_bf16(
    void* out,
    const void* q,
    const void* k,
    const void* v,
    int32_t batch,
    int32_t q_len,
    int32_t kv_len,
    int32_t n_q_heads,
    int32_t n_kv_heads,
    int32_t head_dim,
    float scale,
    int32_t is_causal,
    int32_t force_sm87_pv_bf16,
    es_stream_t stream);

/* Packs BF16 weights [n, k] into group-scaled INT4 nibbles with FP32 scales.
 * w_zero is optional (NULL => symmetric quantization).
 * Requires group_size > 0, (group_size & 31) == 0, k % group_size == 0. */
es_status_t es_diff_svdquant_pack_w4(
    const void* w_bf16,
    uint8_t* w_packed,
    float* w_scale,
    float* w_zero,
    int32_t n,
    int32_t k,
    int32_t group_size,
    es_stream_t stream);

/* Dynamically quantizes and packs BF16 activations [m, k] into group-scaled INT4.
 * x_zero is optional (NULL => symmetric quantization). */
es_status_t es_diff_svdquant_quant_act_w4(
    const void* x_bf16,
    uint8_t* x_packed,
    float* x_scale,
    float* x_zero,
    int32_t m,
    int32_t k,
    int32_t group_size,
    es_stream_t stream);

/* Fused SVDQuant W4A4 __dp4a GEMM with BF16 low-rank residual branch:
 * out = deq(Q4(x) @ Q4(w)^T) + (x @ l1) @ l2 + bias (optional NULL).
 * Caller supplies x_packed_scratch, x_scale_scratch, optional x_zero_scratch
 * (required when symmetric == 0), and optional tmp_lr_scratch [m, rank]. */
es_status_t es_diff_svdquant_w4a4_bf16(
    const void* x_bf16,
    const uint8_t* w_packed,
    const float* w_scale,
    const float* w_zero,
    const void* l1_bf16,
    const void* l2_bf16,
    const void* bias_bf16,
    void* out_bf16,
    uint8_t* x_packed_scratch,
    float* x_scale_scratch,
    float* x_zero_scratch,
    float* tmp_lr_scratch,
    int32_t m,
    int32_t n,
    int32_t k,
    int32_t group_size,
    int32_t rank,
    int32_t symmetric,
    es_stream_t stream);

/* FP8 E4M3 linear projection with dynamic per-token activation quantization.
 * Enforces non-null w_scale. Uses native m16n8k32 E4M3 MMA on sm_89/sm_120a,
 * or lossless E4M3->BF16 m16n8k16 fallback when force_sm87_path != 0 or < sm_89. */
es_status_t es_diff_linear_fp8_e4m3_bf16(
    const void* x_bf16,
    const uint8_t* w_fp8,
    const float* w_scale,
    const void* bias_bf16,
    void* out_bf16,
    uint8_t* x_fp8_scratch,
    float* x_scale_scratch,
    int32_t m,
    int32_t k,
    int32_t n,
    int32_t force_sm87_path,
    es_stream_t stream);

/* Heun second-order ODE step in FP32: out[i] = x[i] + 0.5 * dt * (d1[i] + d2[i]). */
es_status_t es_diff_heun_step_f32(
    const float* x,
    const float* d1,
    const float* d2,
    float* out,
    int64_t n,
    float dt,
    es_stream_t stream);

/* UniPC BH2 predictor/corrector step in half log-SNR space (FP32 tensors).
 * Requires positive finite alphas/sigmas and non-null d_prev when is_corrector != 0. */
es_status_t es_diff_unipc_bh2_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float alpha_prev,
    float sigma_prev,
    float alpha_cur,
    float sigma_cur,
    float h_prev,
    int32_t is_corrector,
    es_stream_t stream);

/* Ancestral Euler step in FP32 with deterministic Philox4x32-10 Gaussian noise. */
es_status_t es_diff_euler_a_step_f32(
    const float* x,
    const float* d,
    float* out,
    int64_t n,
    float sigma_from,
    float sigma_to,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream);

/* DPM++ 2M SDE step in FP32 with deterministic Philox4x32-10 Gaussian noise. */
es_status_t es_diff_dpmpp_2m_sde_step_f32(
    const float* x,
    const float* d_cur,
    const float* d_prev,
    float* out,
    int64_t n,
    float sigma_prev,
    float sigma_cur,
    float h_prev,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream);

/* DDIM step in FP32 with optional eta > 0 stochasticity via Philox4x32-10 RNG. */
es_status_t es_diff_ddim_step_f32(
    const float* x,
    const float* eps_pred,
    float* out,
    int64_t n,
    float alpha_bar_t,
    float alpha_bar_prev,
    float eta,
    uint64_t seed,
    uint32_t step_idx,
    es_stream_t stream);

/* Converts flow-matching velocity prediction to x0: out[i] = x[i] - sigma * v[i]. */
es_status_t es_diff_velocity_to_x0_f32(
    const float* x,
    const float* v,
    float* out,
    int64_t n,
    float sigma,
    es_stream_t stream);

/* Fused gated residual addition + AdaLN modulation in BF16 with FP32 Welford variance.
 * res = residual + gate * x (written to res_out if non-NULL).
 * norm_out = (1 + scale) * LN(res) + shift (shift/scale optional NULL => 0.0). */
es_status_t es_diff_gated_res_adaln_bf16(
    const void* residual,
    const void* x,
    const void* gate,
    const void* shift,
    const void* scale,
    void* res_out,
    void* norm_out,
    int32_t rows,
    int32_t dim,
    float eps,
    es_stream_t stream);

/* Exact FP8 E4M3FN -> BF16 conversion (all 254 finite values lossless; NaN/zero/subnormal safe). */
es_status_t es_diff_fp8_e4m3_to_bf16(
    const uint8_t* src_fp8,
    void* dst_bf16,
    int64_t n,
    es_stream_t stream);

/* Tiled bank-conflict-free 2D BF16 transpose [rows, cols] -> [cols, rows] (out-of-place). */
es_status_t es_diff_transpose_2d_bf16(
    const void* src,
    void* dst,
    int32_t rows,
    int32_t cols,
    es_stream_t stream);

/* Arbitrary patch_size >= 1 BF16 patchify: NCHW [n, c, h, w] -> tokens [n, (h/p)*(w/p), c*p*p]. */
es_status_t es_diff_patchify_bf16(
    const void* src,
    void* dst,
    int32_t n,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t patch_size,
    es_stream_t stream);

/* Arbitrary patch_size >= 1 BF16 unpatchify: tokens [n, (h/p)*(w/p), c*p*p] -> NCHW [n, c, h, w]. */
es_status_t es_diff_unpatchify_bf16(
    const void* src,
    void* dst,
    int32_t n,
    int32_t c,
    int32_t h,
    int32_t w,
    int32_t patch_size,
    es_stream_t stream);

/* Online numerically stable row softmax in BF16 with optional additive bias.
 * bias == NULL: pure softmax(scale * x).
 * bias != NULL: requires bias_rows > 0 && rows % bias_rows == 0; adds bias[row % bias_rows, col]. */
es_status_t es_diff_softmax_rows_bf16(
    const void* x,
    const void* bias,
    void* out,
    int32_t rows,
    int32_t cols,
    int32_t bias_rows,
    float scale,
    es_stream_t stream);

/* Converts model prediction to x0 in FP32.
 * pred_kind: 0 = eps ((x - sigma*pred)/alpha), 1 = v_prediction (alpha*x - sigma*pred),
 *            2 = flow (x - sigma*pred). */
es_status_t es_diff_eps_v_to_x0_f32(
    const float* x,
    const float* pred,
    float* out,
    int64_t n,
    float alpha,
    float sigma,
    int32_t pred_kind,
    es_stream_t stream);

/* EDM preconditioning combine in FP32: out[i] = c_skip * x[i] + c_out * model_out[i]. */
es_status_t es_diff_edm_precond_f32(
    const float* x,
    const float* model_out,
    float* out,
    int64_t n,
    float c_skip,
    float c_out,
    es_stream_t stream);

/* Zero-sigma-safe DDIM x0 -> eps conversion in FP32:
 * sigma != 0: out[i] = (x[i] - alpha * x0[i]) / sigma; sigma == 0: out[i] = 0.0f. */
es_status_t es_diff_ddim_x0_to_eps_f32(
    const float* x,
    const float* x0,
    float* out,
    int64_t n,
    float alpha,
    float sigma,
    es_stream_t stream);

/* Vectorized device constant fill for uint16_t buffers (e.g. BF16/FP16 init). */
es_status_t es_diff_fill_u16(
    uint16_t* dst,
    uint16_t value,
    int64_t n,
    es_stream_t stream);

/* Vectorized scalar-to-vector FP32 broadcast fill (e.g. FP8 row scales). */
es_status_t es_diff_broadcast_f32(
    float* dst,
    float value,
    int64_t n,
    es_stream_t stream);

/* Process-local diffusion workspace lifetime diagnostics (deterministic leak
 * oracle, unaffected by other processes sharing the GPU).
 * es_diff_live_workspace_bytes: device bytes currently owned by diffusion
 * per-stream workspaces (cublasLt workspaces, scratch pools, im2col scratch);
 * stream == NULL returns the total across all streams/devices.
 * es_diff_live_lt_handle_count: live cublasLt handles bound to stream
 * (stream == NULL => all). */
size_t es_diff_live_workspace_bytes(es_stream_t stream);
uint32_t es_diff_live_lt_handle_count(es_stream_t stream);

#ifdef __cplusplus
}
#endif

#include "es_kernels/diffusion_ops.h"

#endif /* ES_KERNELS_DIFFUSION_H */
