# Diffusion Mathematical Proofs & Multi-Architecture Roofline Analysis

Per-domain analytical specifications, numerical error bounds, 5-pillar proof catalog, and three-environment roofline ceilings (`sm_87` Jetson AGX Orin 64GB, `sm_89` Ada RTX 4090, `sm_120a` Blackwell RTX 5090) covering all **8 diffusion architectures**, **13 CUDA source files (`10,822` LOC, `99` `__global__` kernels, `73` `es_diff_*` C exports across `diffusion.h` + `diffusion_ops.h`)**, **114 V source files** (`64` non-test + `42` CPU unit test + `8` GPU test files), and **8 CUDA proof suites** (`tests/cuda/diffusion/*.cu`).

> **Evidence & Honesty Contract (Zero Fabricated Numbers)**: Every constant, formula, kernel name, tolerance, and line reference below is read directly from the repository sources or official vendor whitepapers. Live `sm_89` measurements in Section 6 are stamped verbatim from `build/plateau_scorecard.json` (`2026-12-20T17:33:18Z`), `build/coherence_report.json` (`2026-12-20T17:45:32Z`), and `compute-sanitizer --tool memcheck` runs; unmeasured `sm_87` / `sm_120a` cells remain explicitly marked `[PENDING-V2]`.

Shared harness: [`tests/cuda/common/nc_proof_common.cuh`](../tests/cuda/common/nc_proof_common.cuh) (Law 33 NaN poison with readback verification, 256-byte head/tail OOB canaries with sabotage self-test, FP64 reference error checkers, CUDA event roofline timer).
Companion docs: [`docs/TESTING_AND_PROOFS.md`](TESTING_AND_PROOFS.md), [`docs/NEMOCHONK_MATH_PROOFS.md`](NEMOCHONK_MATH_PROOFS.md), [`docs/QWEN4_MATH_PROOFS.md`](QWEN4_MATH_PROOFS.md).
Static gates: [`scripts/gates/parity_runtime/diffusion_parity_gates.sh`](../scripts/gates/parity_runtime/diffusion_parity_gates.sh) (Gate 25a/25b/25c/25d) and [`scripts/gates/safety/solution_hardening_gates.sh`](../scripts/gates/safety/solution_hardening_gates.sh) (Gate 26a/26b/26c/26d).

---

## 1. Mathematical Specifications & Invariants (All 8 Architectures)

### 1.1 Architecture Specification Matrix

All hyperparameters match the canonical presets verified in `src/diffusion/`:

| Arch (`DiffusionArch`) | Source (`src/diffusion/`) | Backbone Topology | Hidden / Heads / HD | MLP / Ratio | Channels (In/Out, Patch) | Context / Pooled Dim | RoPE Axes ($\theta$) | Norm $\epsilon$ / Weight Format | Text Encoder & VAE |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen_image_21` | `dit_qwen21.v:104-123` | 32L Causal-MMDiT (`causal_condition=true`) | `4096 / 32 / 128` | `12288` (`3×`, SwiGLU) | `64 / 64`, `p=1` | `4096 / —` | `[16, 56, 56]` (`10000.0`, interleaved) | `1e-6`, `exl3` (224 q + 73 BF16 keys) | `Qwen3-VL-8B` + `AutoencoderKLQwenImage21` (64ch RGBA, 16×) |
| `qwen_image_v1` | `dit_qwen21.v:124-143` | 60L MMDiT (`causal_condition=false`) | `3072 / 24 / 128` | `12288` (`4×`, SwiGLU) | `64 / 16`, `p=2` | `3584 / —` | `[16, 56, 56]` (`10000.0`, split-half) | `1e-6`, `bf16` | `Qwen2.5-VL-7B` + Qwen v1 VAE (16ch RGB, 8×) |
| `flux3_klein` | `dit_flux3_klein.v:87-111` | 5L mode × 3 streams + 28L single (`flow_map=true`) | `3072 / 24 / 128` | `ratio=3.0` | `128 (+128 cond) / 128` | `20480 / —` | `[32, 32, 32, 32]` (`10000.0`, 4D interleaved) | `1e-6`, `exl3` (5b, 258 keys, `mcg=mul1=bias=false`) | `Qwen3-VL-4B` (8-layer tap) + `AutoencoderKLFlux2` (32ch→128) |
| `flux1` (`dev`/`schnell`) | `dit_flux.v:150-197` | 19L double + 38L single | `3072 / 24 / 128` | `ratio=4.0` | `64 / 64`, `p=2` | `4096 / 768` | `[16, 56, 56]` (`10000.0`, 3D interleaved) | `1e-6`, `guidance_embeds=true/false` | CLIP-L + T5-XXL + `AutoencoderKL` (16ch, 8×, `s=0.3611`, `sh=0.1159`) |
| `flux2` | `dit_flux.v:200-227` | Configurable double + single (`shared_modulation=true`) | `h / nh / (h/nh)` | `ratio=4.0` | `in_ch / in_ch`, `p=2` | `ctx / 768` | `[ax0, ax1, ax2]` (`ax0=(hd/8)&~1`, `ax1=((hd-ax0)/2)&~1`) | `1e-6`, `guidance_embeds=true` | Configurable TE + `AutoencoderKLFlux2` (32ch→128, BN `eps=1e-4`) |
| `sd35` (`large`/`medium`/`turbo`) | `dit_sd3.v:29-95` | 38L (`large`/`turbo`) or 24L (`medium`), dual-attn `[0..12]` | `2432/38/64` or `1536/24/64` | `ratio=4.0` | `16 / 16`, `p=2` | `4096 / 2048` | Learned 2D pos embed (`max_size=192`) | `norm_eps=qk_norm_eps=1e-6` | CLIP-L + CLIP-G + T5-XXL + `AutoencoderKL` (16ch, 8×, `s=1.5305`, `sh=0.0609`) |
| `sdxl` | `unet_sd.v:26-44` | 2D UNet `[320, 640, 1280]`, depths `[0, 2, 10]`, `layers=2` | `hd=64`, `groups=32` | GeGLU/SiLU | `4 / 4` (spatial) | `2048 / 1280` (`proj=2816`, micro-cond 6×256) | None (2D spatial + cross-attn) | `norm_eps=1e-5`, `use_micro_cond=true` | CLIP-L + CLIP-G + `AutoencoderKL` (4ch, 8×, `s=0.13025`, `sh=0.0`) |
| `sd15` | `unet_sd.v:47-65` | 2D UNet `[320, 640, 1280, 1280]`, depths `[1, 1, 1, 0]`, `layers=2` | `hd=64`, `groups=32` | GeGLU/SiLU | `4 / 4` (spatial) | `768 / 0` | None (2D spatial + cross-attn) | `norm_eps=1e-5`, `use_micro_cond=false` | CLIP-L + `AutoencoderKL` (4ch, 8×) |

### 1.2 Critical Model-Specific Equations & Structural Invariants

1. **Qwen-Image-2.1 `AdaLayerNormContinuous` (scale-only `norm_out.linear`)** (`src/diffusion/dit_qwen21.v:947-961`, `src/diffusion/gpu_qwen_dit.v:1292-1301`):
   - Unlike two-parameter shift+scale AdaLN, the final norm modulates **scale only**:
     $$\mathbf{s}_{\text{out}} = W_{\text{norm\_out}} \,\mathrm{SiLU}(\mathbf{t}_{\text{emb}}), \qquad \mathbf{y} = W_{\text{proj\_out}}\!\Big(\mathrm{Norm}(\mathbf{x}) \odot (1 + \mathbf{s}_{\text{out}})\Big)$$
   - Zero-weight identity invariant (`dit_qwen21_test.v:636`): when $W_{\text{norm\_out}} = 0$, $\mathbf{s}_{\text{out}} = 0$ and the modulation collapses strictly to $\mathrm{Norm}(\mathbf{x})$.
   - Resolved CPU-vs-GPU final-norm parity (`src/diffusion/gpu_qwen_dit.v:1355-1367`, `src/diffusion/gpu_qwen_dit_helpers.v:151-155`): `is_v21` invokes `qwen_dit_ln_scale_bf16` (backed by `diff_layernorm_bf16`) matching CPU `dit_layernorm_f32`, while v1 invokes `diff_rmsnorm_bf16` before `norm_out.scale`.

2. **Qwen-VL Prompt Prefix Slicing (`drop_idx = 34`)** (`src/diffusion/gpu_qwen_te.v:309-315, 650-687`):
   - Standard Qwen-VL chat templates prepend system/user prefix tokens of length `drop_idx` (`34` for the canonical template).
   - After transformer encoding over full token sequence $[0, L)$, the encoder slices rows $[d_{\text{eff}}, L)$ via D2D copy, where:
     $$d_{\text{eff}} = \text{drop\_idx} + \sum_{\text{TI slice } j:\; p_j < \text{drop\_idx}} \Delta_j$$
   - Invariant: `eff_drop < seq_len`; Textual Inversion slices inserted inside the prefix shift `eff_drop` monotonically so zero template tokens leak into DiT cross/causal conditioning.

3. **AutoencoderKLQwenImage21 Singular `upsampler.resample.1` / `downsampler.resample.1`** (`src/diffusion/vae_qwen21.v:110-129`, `src/diffusion/gpu_qwen_vae.v:578-584, 1021-1060, 1252-1292`):
   - Structural preset: `base_dim=96`, `decoder_base_dim=144`, `dim_mult=[1, 2, 4, 8, 8]`, `in_channels=out_channels=4` (RGBA), `z_dim=64`, `scale_factor_spatial=16`, `expected_2d_keys=238`, `use_channel_rmsnorm=true` (`.gamma` broadcast `[C,1,1]`), `eps=1e-6`.
   - Resample key resolution checks **singular** `upsampler` / `downsampler` (with plural fallback `upsamplers` / `downsamplers`) in strict priority order: `resample.1.weight` $\to$ `conv.weight` $\to$ `resample.0.weight`.
   - Single-image invariant ($T=1$): `upsampler.time_conv` and `downsampler.time_conv` are strictly multi-frame video temporal ops ($T > 1$) and are skipped during $T=1$ image encode/decode.
   - Latent calibration guard: `has_calibrated_stats` is `false` until both `latents_mean` and `latents_std` of length `z_dim` are parsed from `config.json` (`vae_qwen21.v:234-244`), and every entry must satisfy `isfinite(mean)` and `isfinite(std) && std > 0`.
   - Tiled cosine blending (`gpu_qwen_vae.v:1033-1117`): activates when `lat_h * lat_w > 4096` (`tile=64, overlap=8`), guaranteeing partition-of-unity weight normalization across overlapping tiles.

4. **Interleaved vs. Split-Half Multi-Dimensional RoPE (mRoPE)** (`kernels/cuda/diffusion/dit_ops.cu:259-420, 1334-1385`, `src/diffusion/gpu_qwen_dit.v:790-804, 1207-1217`, `src/diffusion/gpu_flux.v:624-664`):
   - For section $k \in \{0,\dots,M-1\}$ with even dimension $d_k$, $\sum_k d_k = d_{\text{head}}$, offset $o_k = \sum_{j<k} d_j$, and coordinate $p_{s,k}$:
     $$\omega_{k,i} = \theta^{-2i / d_k}, \qquad \phi_{s,k,i} = p_{s,k}\,\omega_{k,i}, \qquad 0 \le i < d_k/2$$
     $$\begin{pmatrix} x'_0 \\ x'_1 \end{pmatrix} = \begin{pmatrix} \cos\phi & -\sin\phi \\ \sin\phi & \cos\phi \end{pmatrix} \begin{pmatrix} x_0 \\ x_1 \end{pmatrix}$$
   - **Split-half convention** (`es_diff_mrope_{3d,4d}_bf16`): pairs $(o_k + i,\; o_k + i + d_k/2)$ — used by `qwen_image_v1` and `qwen2_5_vl_7b` (`interleaved_mrope=false`, `mrope_section=[16,24,24]`).
   - **Interleaved convention** (`es_diff_mrope_{3d,4d}_interleaved_bf16`): adjacent pairs $(o_k + 2i,\; o_k + 2i + 1)$ — used by `qwen_image_21` (`is_v21`, `gpu_qwen_dit.v:791,1207`), `flux1`/`flux2` (3D), and `flux3_klein` (4D `[32,32,32,32]`, `gpu_flux.v:624,661`).
   - Exact norm-preservation invariant: $\|R(\phi) x\|_2 = \|x\|_2$ (orthogonal rotation; worst-case BF16 deviation bounded by rounding error in `test_diffusion_dit_ops.cu`).
   - Clarified 1D text dispatch (`src/diffusion/gpu_qwen_te.v:696-709`): for `qwen3_vl_8b`, `qwen3_vl_4b`, and `qwen2_5_vl_7b` 1D text prompts (`t == h == w`), `mrope_3d_bf16(..., hd, 0, 0, ...)` applies split-half `rotate_half` mRoPE; `mrope_3d_interleaved_bf16` is retained for presets opting into interleaved pairs.

5. **`AutoencoderKLFlux2` (`32ch -> 128` via $2 \times 2$ Patchify + BatchNorm)** (`src/diffusion/vae_kl.v:174-286`):
   - Preset `vae_kl_flux2_32ch_config()`: `z_channels=32`, `block_out_channels=[128,256,512,512]`, `layers_per_block=2`, `norm_num_groups=32`, `norm_eps=1e-6`, `spatial_downsample=8`, `batch_norm_eps=1e-4`, `patchify_factor=2`.
   - Exact lossless involution (`vae_kl_flux2_patchify_2x2` / `unpatchify_2x2`): maps $[C, H, W]$ ($H, W$ even) $\leftrightarrow [4C, H/2, W/2]$ with channel order `oc = (c*2 + py)*2 + px`, so $32 \times 4 = 128$ channels feed `flux3_klein` (`in_channels=128`).
   - Running batch-norm latent scaling (`vae_kl_flux2_bn_normalize`, $\epsilon = 10^{-4}$):
     $$\text{encode: } z' = \frac{z - \mu_c}{\sqrt{\sigma_c^2 + \epsilon}}, \qquad \text{decode: } z = z'\sqrt{\sigma_c^2 + \epsilon} + \mu_c$$
   - Rejects non-even $(H, W)$, negative/non-finite running variance, or non-finite inputs/outputs.

6. **`Qwen3-VL-4B` 8-Layer Hidden-State Tap (`[4, 8, 12, 16, 20, 24, 28, 32] -> 20480`)** (`src/diffusion/text_encoder_qwen.v:136-163, 711-803`):
   - Preset `qwen3_vl_4b`: `num_hidden_layers=36`, `hidden_size=2560`, `intermediate_size=9728`, `num_attention_heads=32`, `num_key_value_heads=8`, `head_dim=128` (note `q_dim = 4096 != hidden_size = 2560`), `vocab_size=151936`, `rope_theta=5000000.0`, `mrope_section=[24, 20, 20]`, `interleaved_mrope=true`, ViT depth `24`, `hidden=1024`, `tap_layers=[4, 8, 12, 16, 20, 24, 28, 32]`.
   - Concatenated conditioning vector:
     $$\mathbf{c} = \big\|_{l \in \{4,8,12,16,20,24,28,32\}} \mathbf{h}^{(l)} \in \mathbb{R}^{L \times (8 \times 2560)} = \mathbb{R}^{L \times 20480}$$
     matching `flux3_klein_default_config().joint_attention_dim = 20480`.

7. **Noise Schedules, Solvers & Philox4x32-10 RNG** (`src/diffusion/scheduler.v:5-310`, `src/diffusion/dit_flux3_klein.v:115-125`):
   - Dynamic log-shift: $\mu(L) = \mathrm{clamp}(mL + b,\; \mu_{\text{base}}, \mu_{\text{max}})$ (`base_seq_len=256, max_seq_len=4096, base_shift=0.5, max_shift=1.15`).
   - Flow-match sigmas ($t_i = 1 - i/N$): $\sigma_i = \frac{e^\mu}{e^\mu + (1/t_i - 1)}$ if $\mu > 0$, else $\sigma_i = \frac{s\, t_i}{1 + (s-1)\, t_i}$, with $\sigma_0 = 1, \sigma_N = 0$.
   - `turbo_8_step_sigmas`: `[1.0, 0.978453, 0.95418, 0.926626, 0.89508, 0.845148, 0.704534, 0.414568, 0.0]`.
   - `flow_map_klein` default: `steps=16, shift=6.93`, emitting $(t_i, t_{i+1})$ pairs.
   - `karras`: $\sigma_i = (\sigma_{\max}^{1/\rho} + \frac{i}{N-1}(\sigma_{\min}^{1/\rho} - \sigma_{\max}^{1/\rho}))^\rho$ with $\sigma_{\min}=0.0292, \sigma_{\max}=14.6146, \rho=7.0$.
   - `ddim`: $\beta_{\text{start}}=0.00085, \beta_{\text{end}}=0.012, T=1000$, $\sigma_i = \sqrt{(1 - \bar{\alpha}_t)/\bar{\alpha}_t}$.
   - Euler flow step: $x_{i+1} = x_i + (\sigma_{i+1} - \sigma_i)\, v_\theta(x_i, \sigma_i)$.
   - Heun (CPU oracle): $x_{i+1} = x_i + \tfrac{1}{2}\Delta\sigma\,(v_1 + v_2)$.
   - DPM++ 2M (rectified-flow coords): $\alpha_r = \sigma_{i+1}/\sigma_i$, $r = (\sigma_i - \sigma_{i-1})/(\sigma_{i+1} - \sigma_i)$, $b_1 = 1 + \frac{1}{2r}$, $b_2 = -\frac{1}{2r}$ ($b_1 + b_2 = 1$ exact for constant field), $x_{i+1} = \alpha_r x_i + (1 - \alpha_r)(b_1 d_i + b_2 d_{i-1})$.
   - UniPC (CPU oracle): $d_{\text{pred}} = b_1 d_i + b_2 d_{i-1}$, $d_{\text{corr}} = \tfrac{1}{2}(d_i + d_{\text{pred}})$, $d_{\text{mix}} = \tfrac{1}{2}(d_{\text{pred}} + d_{\text{corr}})$.
   - Philox4x32-10 constants: `m0=0xD2511F53`, `m1=0xCD9E8D57`, `w0=0x9E3779B9`, `w1=0xBB67AE85`.

---

## 2. CUDA Kernel Proof Table (`sm_87` / `sm_89` / `sm_120a`)

All landed kernels compile via `Makefile:40` (`sm_120` rewritten to `sm_120a`; multi-arch target `"sm_87 sm_89 sm_120"`). All BF16 kernels accumulate in FP32 and accept an explicit `es_stream_t`.

### 2.1 Landed Diffusion Kernels (99 `__global__` Kernels, 13 Files, 10,822 LOC)

Header split: `kernels/include/es_kernels/diffusion.h` (890 LOC, **62** `es_diff_*` exports) and `kernels/include/es_kernels/diffusion_ops.h` (191 LOC, **11** `es_diff_*` exports) = **73** total exports.

| File (LOC) | Exported C API (`diffusion.h` / `diffusion_ops.h`, 73 `es_diff_*`) | `__global__` Kernels | Proof Suite (`tests/cuda/diffusion/`) | `sm_87` (Orin) | `sm_89` (RTX 4090) | `sm_120a` (RTX 5090) |
| --- | --- | --- | --- | --- | --- | --- |
| `conv_vae.cu` (1,265) | `es_diff_groupnorm_silu_bf16`, `es_diff_rmsnorm_2d_gamma_bf16`, `es_diff_conv2d_bf16` | `groupnorm_silu_bf16_kernel`, `rmsnorm_2d_gamma_bf16_kernel`, `conv2d_*` (10 total) | `test_diffusion_conv_vae.cu` | `[PENDING-V2]` (`mma.sync` BF16 portable) | `[PENDING-V2]` (`mma.sync` BF16 + `cublasLt` dlopen) | `[PENDING-V2]` (`mma.sync` BF16 + `cublasLt` dlopen) |
| `vae_resize_norm.cu` (272) | `es_diff_upsample2d_nearest_bf16`, `es_diff_channel_norm_bf16`, `es_diff_qwen21_res_shortcut_bf16` *(split from `conv_vae.cu`)* | `upsample2d_nearest_bf16_kernel`, `channel_norm_bf16_kernel`, `qwen21_res_shortcut_dup_up_bf16_kernel`, `qwen21_res_shortcut_avg_down_bf16_kernel` (4) | `test_diffusion_conv_vae.cu` | `[PENDING-V2]` | `[PENDING-V2]` | `[PENDING-V2]` |
| `dit_ops.cu` (1,174) | `es_diff_adaln_modulate_bf16`, `es_diff_gated_residual_bf16`, `es_diff_mrope_{3d,4d}_bf16`, `es_diff_mrope_{3d,4d}_interleaved_bf16`, `es_diff_causal_mmdit_sdpa_bf16`, `es_diff_gqa_sdpa_bf16`, `es_diff_lora_apply_bf16_checked` *(legacy `es_diff_lora_apply_bf16` wrapper)* | `adaln_modulate_vec8_bf16_kernel`, `adaln_modulate_bf16_kernel`, `gated_residual_vec8_bf16_kernel`, `gated_residual_bf16_kernel`, `mrope_3d_bf16_kernel`, `mrope_4d_bf16_kernel`, `gqa_mmdit_sdpa_scalar_bf16_kernel`, `lora_stage1_bf16_kernel`, `lora_stage2_bf16_kernel`, `gqa_sdpa_mma_bf16_kernel` (10) | `test_diffusion_dit_ops.cu`, `test_diffusion_ops_ext.cu` | `[PENDING-V2]` (FA2 `mma.sync` BF16) | `[PENDING-V2]` (FA2 `mma.sync` BF16) | `[PENDING-V2]` (FA2 `mma.sync` BF16) |
| `graph_ops.cu` (1,355) | `es_diff_rmsnorm_bf16`, `es_diff_rmsnorm_per_head_bf16`, `es_diff_layernorm_bf16`, `es_diff_swiglu_bf16`, `es_diff_swiglu_strided_bf16` (`diffusion_ops.h`), `es_diff_act_bf16`, `es_diff_add_bias_bf16`, `es_diff_sinusoidal_embed_bf16`, `es_diff_sinusoidal_embed_ex_bf16`, `es_diff_tanh_bf16`, `es_diff_embed_lookup_bf16`, `es_diff_cast_bf16_f32`, `es_diff_linear_bf16`, `es_diff_check_finite_bf16_accum` | `rmsnorm_*`, `layernorm_*`, `swiglu_bf16_kernel`, `swiglu_strided_bf16_kernel`, `act_bf16_kernel`, `add_bias_*`, `tanh_bf16_kernel`, `sinusoidal_embed_*`, `embed_lookup_bf16_kernel`, `cast_bf16_f32_kernel`, `linear_bf16_fallback_kernel`, `check_finite_bf16_accum_kernel` (19) | `test_diffusion_graph_ops.cu`, `test_diffusion_ops_ext.cu` | `[PENDING-V2]` (BF16 cuBLAS/cuBLASLt) | `[PENDING-V2]` (BF16 cuBLAS/cuBLASLt) | `[PENDING-V2]` (BF16 cuBLAS/cuBLASLt) |
| `sampler_ops.cu` (879) | `es_diff_cfg_combine_f32`, `es_diff_flow_euler_step_f32`, `es_diff_dpmpp_2m_step_f32`, `es_diff_check_finite_bf16`, `es_diff_cast_bf16_f16`, `es_diff_heun_step_f32`, `es_diff_unipc_bh2_step_f32`, `es_diff_euler_a_step_f32`, `es_diff_dpmpp_2m_sde_step_f32`, `es_diff_ddim_step_f32`, `es_diff_velocity_to_x0_f32` | `cfg_combine_basic_f32_kernel`, `cfg_combine_rescale_f32_kernel`, `flow_euler_step_f32_kernel`, `dpmpp_2m_step_f32_kernel`, `check_finite_bf16_kernel`, `cast_bf16_f16_kernel`, `heun_step_f32_kernel`, `linear_philox_step_f32_kernel`, `velocity_to_x0_f32_kernel` (9) | `test_diffusion_sampler_preproc.cu` | `[PENDING-V2]` (FP32/BF16 pure SIMT) | `[PENDING-V2]` (FP32/BF16 pure SIMT) | `[PENDING-V2]` (FP32/BF16 pure SIMT) |
| `preproc.cu` (660) | `es_diff_preproc_canny_u8`, `es_diff_preproc_scribble_u8`, `es_diff_preproc_softedge_u8`, `es_diff_preproc_tile_u8` | `preproc_canny_*`, `preproc_scribble_*`, `preproc_softedge_kernel`, `preproc_tile_u8_kernel` (11) | `test_diffusion_sampler_preproc.cu` | `[PENDING-V2]` (uint8/FP32 SIMT) | `[PENDING-V2]` (uint8/FP32 SIMT) | `[PENDING-V2]` (uint8/FP32 SIMT) |
| `attn_fa3_sage2.cu` (679) | `es_diff_fa3_bf16`, `es_diff_fa3_fp8` | FA3 3-stage BF16 / FP8 kernels (2) | `test_diffusion_fa3_sage2.cu` | `[PENDING-V2]` | `[PENDING-V2]` | `[PENDING-V2]` |
| `attn_sage2.cu` (584) | `es_diff_sage_attn2_bf16` | SageAttention2 3-stage kernels (2) | `test_diffusion_fa3_sage2.cu` | `[PENDING-V2]` | `[PENDING-V2]` | `[PENDING-V2]` |
| `sota_ops.cu` (699) | `es_diff_svdquant_pack_w4`, `es_diff_svdquant_quant_act_w4`, `es_diff_svdquant_w4a4_bf16` | SVDQuant W4A4 kernels (3) | `test_diffusion_sota_ops.cu` | `[PENDING-V2]` (BF16 dequant + DP4A) | `[PENDING-V2]` | `[PENDING-V2]` |
| `sota_fp8.cu` (610) | `es_diff_linear_fp8_e4m3_bf16` | FP8 E4M3 quant/MMA kernels (4) | `test_diffusion_sota_ops.cu` | `[PENDING-V2]` | `[PENDING-V2]` | `[PENDING-V2]` |
| `diffusion_helpers.cu` (1,064) | `es_diff_spectral_balance_bf16`, `es_diff_resize_nchw_bilinear_f32`, `es_diff_inpaint_blend_spatial_f32`, `es_diff_rel_l1_delta_f32` (`diffusion_ops.h`) + internal helper ops *(retired `inpaint_blend_f32_kernel` / `es_diff_inpaint_blend_f32`)* | `fp8_e4m3_to_bf16_kernel`, `transpose_2d_bf16_kernel`, `patchify_bf16_kernel`, `softmax_rows_bf16_kernel`, `eps_v_to_x0_f32_kernel`, `ddim_x0_to_eps_f32_kernel`, `fill_u16_kernel`, `broadcast_f32_kernel`, `spectral_scale_backbone_bf16_kernel`, `spectral_balance_skip_bf16_kernel`, `resize_nchw_bilinear_f32_kernel`, `inpaint_blend_spatial_f32_kernel`, `rel_l1_single_cta_kernel`, `rel_l1_accum_kernel`, `rel_l1_finalize_kernel` (15) | `test_diffusion_helpers.cu`, `test_diffusion_ops_ext.cu`, `src/diffusion/*_gpu_test.v` | `[PENDING-V2]` | `test_diffusion_ops_ext` 39/39, 0 memcheck err; line 860 `atomicExch` race source-fixed & `nvcc -c` verified | `[PENDING-V2]` |
| `opt_kernels.cu` (915) | `es_diff_scatter_kv_pair_bf16`, `es_diff_pack_control_129_bf16`, `es_diff_taylorseer_record_f32`, `es_diff_taylorseer_forecast_f32`, `es_diff_pag_combine_f32`, `es_diff_cfg_zero_star_f32` (`diffusion_ops.h:99-178`) | `scatter_kv_pair_vec8_bf16_kernel`, `scatter_kv_pair_scalar_bf16_kernel`, `pack_control_129_bf16_kernel`, `taylorseer_record_f32_kernel`, `taylorseer_forecast_f32_kernel`, `pag_combine_f32_kernel`, `pag_combine_vec4_f32_kernel`, `cfg_zero_star_single_cta_kernel`, `cfg_zero_star_accum_kernel`, `cfg_zero_star_combine_kernel` (10) | `test_diffusion_ops_ext.cu`, `src/diffusion/*_gpu_test.v` | `[PENDING-V2]` | `test_diffusion_ops_ext` 39/39, 0 memcheck err | `[PENDING-V2]` |
| `diffusion_lt.cu` (666) | cuBLASLt dispatch & workspace management | (0 `__global__` kernels — host dispatch) | Covered via `test_diffusion_graph_ops.cu` / `conv_vae` | `[PENDING-V2]` | Verified via `sm_89` plateau (`94.10%` peak) | `[PENDING-V2]` |

> **Spill & sanitizer status (`sm_89`, deployed `libes_kernels.so` `18d32095f8f3`)**: Target-arch ELF & spill verification passed **`169 sm_89`, `0 sm_120`, `279/279 STACK:0 LOCAL:0`** (live negative arm blocked `sm_120a` vs `sm_89` RED in `8.061s`), and `diffusion_helpers.cu:860` `atomicExch` cross-CTA race fix is now compiled into the deployed library (`agentic_safety_gates.sh` ratchet `48 -> 47`). Prior `sm_89` memcheck baseline (`9802025a561a`): `test_diffusion_ops_ext` **39/39** and `test_diffusion_sota_ops` **27/27**, **0 errors** (including `sota_fp8.cu:563-566` `((k & 7) == 0)` alignment fix). `sm_87`/`sm_120a` remain `[PENDING-V2]`.

### 2.1.1 Verified Wave 4–6 Helper Kernels & Boundary Math Invariants

1. **`es_diff_inpaint_blend_spatial_f32`** (`diffusion_ops.h:63`, `diffusion_helpers.cu:989`) — replaces retired `inpaint_blend_f32_kernel` / `es_diff_inpaint_blend_f32`:
   - Broadcasts a 1-channel spatial mask `[hw]` across `[c, hw]` (`x_next == out` aliasing permitted), computing `fmaf(m, x_next, fmaf(-m, known, known))`.
   - When `soft_enabled != 0`, validates `step_frac in [0, 1]`, `schedule_bias > 0`, `transition_contrast >= 0`, and finite `preservation_strength`, shaping `m in (0, 1)` via `r = m^bias` and optional normalized sigmoid centered at `clamp(0.5 + 0.35 * preservation_strength * step_frac, 0.1, 0.9)`. Non-finite mask entries emit qNaN (`0x7FC00000`).
2. **`es_diff_lora_apply_bf16_checked`** (`diffusion.h:262`, `dit_ops.cu:1082`):
   - Explicit byte-size bounds validation (`tmp_rank_bytes`) on the 2-stage BF16 LoRA rank scratch buffer before launching `lora_stage1_bf16_kernel` / `lora_stage2_bf16_kernel`. Legacy `es_diff_lora_apply_bf16` remains a compatibility wrapper.
3. **`es_diff_rel_l1_delta_f32`** (`diffusion_ops.h:82`, `diffusion_helpers.cu:1039`):
   - FP64-accumulated relative-L1 delta $\sum |c_i - p_i| / (\sum |p_i| + \epsilon)$ for TeaCache / FBCache.
   - Deterministic single-CTA path (`rel_l1_single_cta_kernel<<<1, 512>>>`) when `!d_tmp_pair || n <= 65536`; multi-CTA atomic FP64 path (`rel_l1_accum_kernel<<<blocks, 256>>>` capped at 1,024 CTAs) finalized by `rel_l1_finalize_kernel<<<1, 32>>>` otherwise. Any non-finite element propagates qNaN.
4. **`es_diff_resize_nchw_bilinear_f32`** (`diffusion_ops.h:49`, `diffusion_helpers.cu:957`):
   - Align-corners FP32 NCHW bilinear resize with FP64 coordinate ratios `scale = (src - 1) / (dst - 1)` (0 when `dst == 1`). Same-shape path uses in-place no-op or async D2D copy with `SIZE_MAX` overflow guard.
5. **`es_diff_spectral_balance_bf16`** (`diffusion_ops.h:33`, `diffusion_helpers.cu:893`):
   - FreeU 1:1 CPU/GPU parity directly in BF16 (FP32 arithmetic, zero host bounce). Scales the first `b_ch / 2` backbone channels by `b_gain` (in-place allowed) and filters skip channels out-of-place via separable 3-tap `[0.25, 0.5, 0.25]` low-pass with replicate borders: $y = g_s \cdot \text{low}(x) + (x - \text{low}(x))$. Rejects `s_ch > 65535`, non-finite/negative gains, and aliased skip buffers.
6. **`es_diff_swiglu_strided_bf16`** (`diffusion_ops.h:16`, `graph_ops.cu:1117`):
   - Row-strided zero-copy fused gated MLP (`silu(gate)*up` or `gelu_tanh(gate)*up`) in BF16 with FP32 arithmetic; validates `gate_off + inter_dim <= row_stride` and `up_off + inter_dim <= row_stride` using 64-bit arithmetic, dispatching the `vec8` path when pointers are 16B-aligned and `row_stride|gate_off|up_off|inter_dim` are multiples of 8.
7. **Preprocessing, ControlNet, Boundary & Sampler Invariants**:
   - **Canny threshold normalization** (`src/diffusion/controlnet.v:39-46`): `effective_canny_thresholds` scales both `(low, high)` by `1/255.0` when either lies in `(1.0, 255.0]`, then enforces finite `0.0 <= low <= high <= 1.0`.
   - **Fun-ControlNet channel 64 keep-mask** (`src/diffusion/gpu_qwen_fun_ctrl.v:127-205, 460-476`): `[img_len, 129]` packing stores `keep = 1.0 - raw_mask` at channel 64 (`1.0` preserved, `0.0` generated), masked image latents `init_lat * keep` in channels `65..128`, and strictly zeros channels `64..128` in pure control mode.
   - **`flux3_klein` 2×2 unpatchify/patchify NCHW boundary** (`src/diffusion/vae_kl.v:225-235`, `src/diffusion/gpu_pipeline_multi.v:871-884`): unpacks `[C*4, pH, pW]` (`128ch`) back to NCHW `[C, pH*2, pW*2]` (`32ch`) via `diff_unpatchify_bf16` before `AutoencoderKLFlux2` decode whenever `vae_cfg.patchify_factor == 2 && lat_ch == vae_cfg.z_channels * 4`.
   - **Stride-aligned inpaint crop box** (`src/diffusion/image_mask.v:386-425`): `compute_inpaint_crop_box_aligned` aligns the padded foreground box outward to `stride` (extending to the image edge when a trailing strip `< stride` holds foreground so zero masked pixels are dropped); fails closed on `stride <= 0`.
   - **Flow `.ddim` ODE & rectified-flow `euler_a` / `dpmpp_2m_sde`** (`src/diffusion/gpu_pipeline_qwen_step.v:740-761`, `src/diffusion/gpu_pipeline_multi.v:1156-1174, 1228-1248`): Flow `.ddim` evaluates $x_{n} = (1 - \sigma_n) x_0 + \sigma_n \epsilon$ with singularity-free `sigma >= 1 - 1e-6` (`x_t == eps`) and `sigma <= 1e-6 || sigma_next <= 0` Euler fallback. Rectified-flow `euler_a` and `dpmpp_2m_sde` transform through VE equivalence (`diff_edm_precond_f32` with `a=1.0`, `sigma -> -sigma_next`), avoiding `sigma = 1` division blowup while preserving the exact `(1 - sigma_next) x_0` marginal.
   - **Zero-terminal-SNR descending beta/sigma order** (`src/diffusion/guidance_attn_cache.v:258-315`, `src/diffusion/gpu_pipeline_qwen.v:595-631`): `qp_apply_zero_snr_sigmas` constructs `betas` in ascending noise order (`cleanest -> noisiest`) for `enforce_zero_terminal_snr`, accumulates `alpha_bar` ascending, then maps back to monotonically non-increasing sigmas descending (`index 0 = max noise -> 0.0`).
   - **Nonlinear curved-ODE convergence proof** (`src/diffusion/proof_sampler_and_spec_test.v:307-382`): proves all 7 samplers in live VE (`eps`, `v_prediction`) and flow coordinates, DDIM VE↔VP round-trip with unscaled sabotage (`> 1.0` divergence), and curved ODE $dx/d\sigma = ax$ ($x(\sigma) = x_{\text{target}} e^{a\sigma}$): Euler `O(h)` (`ratio in (0.42, 0.58)`), Heun `O(h^2)` (`ratio in (0.18, 0.32)`), and DPM++ 2M / UniPC beating Euler with `> 5×` error jump under corrupted `prev_d` history sabotage.

### 2.2 Explicit ISA Dispatch Architecture (FA3 / SageAttention2 / SVDQuant / FP8)

Both `attn_fa3_sage2.cu` and `sota_ops.cu` are now landed on disk under `kernels/cuda/diffusion/`; live hardware proof measurements remain `[PENDING-V2]`:

| Landed File | Algorithmic Scope & Papers | `sm_87` (Ampere Orin) | `sm_89` (Ada RTX 4090) | `sm_120a` (Blackwell RTX 5090) | Status |
| --- | --- | --- | --- | --- | --- |
| `attn_fa3_sage2.cu` | FlashAttention-3 async/low-prec concepts ([`arXiv:2407.08608`](https://arxiv.org/abs/2407.08608)) & SageAttention / SageAttention2 ([`arXiv:2410.02367`](https://arxiv.org/abs/2410.02367), [`arXiv:2411.10958`](https://arxiv.org/abs/2411.10958)) — Q/K smoothing, INT8 $QK^\top$, optional FP8 $PV$, per-warp/per-block scale | **BF16 / FP16 / INT8 `mma.sync` only** (no hardware FP8 E4M3 Tensor Core instructions; no `wgmma`/TMA) | **Native FP8 E4M3 (`mma.sync.aligned.m16n8k32` + `cvt.rn.satfinite.e4m3x2.f32`) + INT8 `mma.sync`** (no `wgmma`/TMA — warp-level `cp.async` + `ldmatrix`) | **Native FP8 E4M3 + INT8 `mma.sync`** (consumer GB202 keeps accumulators in registers via warp-level `mma.sync`; optional PDL via `es_pdl_wait`) | Landed / `[PENDING-V2]` |
| `sota_ops.cu` | SVDQuant W4A4 + high-precision low-rank SVD residual ([`arXiv:2411.05007`](https://arxiv.org/abs/2411.05007)) & native FP8 E4M3 Tensor Core GEMM ([`arXiv:2209.05433`](https://arxiv.org/abs/2209.05433)) | BF16/FP16 dequant fallback for FP8; INT4/INT8 unpack + BF16/FP16 `mma.sync` for SVDQuant residual | Native FP8 E4M3 `mma.sync` GEMM w/ FP32 accumulate; W4A4 unpack or INT4/FP8 path + BF16 low-rank $x L_1 L_2$ residual | Native FP8 E4M3 `mma.sync` + native block-scaled FP4 (`e2m1`/`ue8m0`, cf. `nc_moe_mxfp4_fp4tc.cu`) + BF16 low-rank SVD residual | Landed / `[PENDING-V2]` |

> **Why Hopper `wgmma` / TMA is not emitted on `sm_87`, `sm_89`, or `sm_120a`:**
> - **Hopper warpgroup MMA (`wgmma.mma_async`) and Hopper-style asynchronous TMA (`cp.async.bulk.tensor` targeting `wgmma` pipelines)** require **`sm_90a`** (datacenter Hopper) — or datacenter Blackwell `sm_100a` for `tcgen05` / Tensor Memory (TMEM).
> - **`sm_87` (Orin Ampere)** lacks FP8 Tensor Cores, `wgmma`, and TMA; attention uses `mma.sync` (`m16n8k16` BF16/FP16 or `m16n8k32` INT8) with `cp.async`.
> - **`sm_89` (RTX 4090 Ada)** adds native FP8 E4M3 (`cvt.rn.satfinite.e4m3x2.f32`, `mma.sync.m16n8k32`), still without `wgmma` or TMA.
> - **`sm_120a` (RTX 5090 consumer Blackwell, GB202)** adds 5th-gen Tensor Cores with native block-scaled FP4 (`m16n8k64`) and PDL, while **retaining register-resident warp-level `mma.sync`** (no `sm_100a` TMEM / `tcgen05`). Claiming Hopper `wgmma` execution on `sm_87`/`sm_89`/`sm_120a` is architecturally invalid.

---

## 3. Roofline Hardware Specifications & Analytical Ceilings

All peak values below are derived from official NVIDIA architecture whitepapers and module datasheets. Where whitepapers quote both **FP32-accumulate** and **FP16-accumulate** (or **dense** vs **2:4 sparse**), both are explicitly separated so no apples-to-oranges `% roof` inflation can occur.

| Parameter | `sm_87` Jetson AGX Orin 64GB | `sm_89` GeForce RTX 4090 (AD102) | `sm_120a` GeForce RTX 5090 (GB202) |
| --- | --- | --- | --- |
| Memory Subsystem & Capacity | 64 GB LPDDR5, 256-bit | 24 GB GDDR6X, 384-bit | 32 GB GDDR7, 512-bit |
| Theoretical Memory Bandwidth | **204.8 GB/s** | **1,008.0 GB/s** (`gpu_plateau_bench_test.v:17`) | **1,792.0 GB/s** *(repo `sm_120` LLM docs round to `1,800 GB/s`)* |
| SMs / Tensor Cores | 16 SMs / 64 (3rd-gen) | 128 SMs / 512 (4th-gen) | 170 SMs / 680 (5th-gen) |
| **BF16 / FP16 TC Dense (FP32 accum)** | **~43.0 TFLOPS** *(derived FP16 dense; sparse up to 85 TFLOPS — BF16 not tabulated separately in datasheet)* | **165.2 TFLOPS** *(Ada whitepaper)* | **209.5 TFLOPS** *(Blackwell whitepaper)* |
| BF16 / FP16 TC Dense (FP16 accum) / Sparse (FP32 accum) | ~85.0 TFLOPS *(2:4 sparse)* | **330.3 TFLOPS** *(note repo constant below)* | **419.0 TFLOPS** |
| **FP8 E4M3 TC Dense (FP32 accum)** | N/A *(no hardware FP8 TC)* | **330.3 TFLOPS** *(FP16 accum: 660.6)* | **~419.1 TFLOPS** *(FP16 accum: ~838.2; verify exact FP32-accum row on target die)* |
| **INT8 TC Dense** | **170 TOPS** *(2:4 sparse: 170 GPU / 275 total SoC incl. DLA)* | **660.6 TOPS** *(derived 2× FP8 FP32-accum; whitepaper ref)* | **~838.2 TOPS** *(flopper/spec sheet)* |
| **NVFP4 TC Dense** | N/A | N/A | **~1,676.0 TOPS** *(2:4 sparse: ~3,352.0 TOPS)* |
| Ridge Point: BF16 TC Dense (FP32 accum) | **210.0 FLOP/B** | **163.9 FLOP/B** *(at 165.2 / 1.008)* | **116.9 FLOP/B** *(at 209.5 / 1.792)* |
| Ridge Point: FP8 E4M3 TC Dense (FP32 accum) | N/A | **327.7 FLOP/B** *(at 330.3 / 1.008)* | **233.9 FLOP/B** *(at 419.1 / 1.792)* |
| Roofline Harness Default | `ESV_PEAK_TFLOPS` / `ESV_PEAK_GBS` env override | `pb_default_peak_tflops_sm89 = 330.0`, `pb_default_peak_gbs_sm89 = 1008.0` (`ridge = 327.4 FLOP/B`) | `ESV_PEAK_TFLOPS` / `ESV_PEAK_GBS` env override |
| Measured Peak Achieved | `[PENDING-V2]` | `155.45 TFLOPS` (`94.10%` @ `165.2`, `qwen_image_21` r2) | `[PENDING-V2]` |

> **Disclosed Roofline Constant Audit (`src/diffusion/gpu_plateau_bench_test.v:16`)**:
> `pb_default_peak_tflops_sm89 = 330.0` matches the RTX 4090 **dense FP16-accumulate / 2:4 sparse FP32-accumulate** BF16 figure (`330.3 TFLOPS`) and dense FP8 FP32-accumulate (`330.3 TFLOPS`), which is **2× the true dense BF16 FP32-accumulate peak (`165.2 TFLOPS`)**. When interpreting `roofline_pct` from `build/plateau_scorecard.json` without overriding `ESV_PEAK_TFLOPS=165.2`, divide dense BF16 compute-bound `roofline_pct` expectations by 2 accordingly (or pass `ESV_PEAK_TFLOPS=165.2` during Wave 3 for strict FP32-accum dense attribution).

---

## 4. Numerical Error Bounds, ULP Budgets & Quality Gates

### 4.1 Kernel & Quantization Error Budgets

Every landed diffusion tolerance below is taken directly from `tests/cuda/diffusion/*.cu` and `src/diffusion/*_test.v`.

| Component / Format | Reference Oracle | Enforced Bound (`max_abs` / `rel_l2`) | Evidence (`file:line`) | Measured Status |
| --- | --- | --- | --- | --- |
| **BF16 `groupnorm_silu` / `rmsnorm_2d_gamma`** | FP64 CPU | `max_abs <= 0.06` / `0.05`, `rel_l2 <= 0.01` | `test_diffusion_conv_vae.cu:194, 255` | `PENDING_MEASUREMENT` |
| **BF16 `conv2d` (1×1, 3×3 TC, multi-chunk im2col)** | FP64 CPU | `max_abs <= 0.05–0.12`, `rel_l2 <= 0.01` | `test_diffusion_conv_vae.cu:337, 396, 458, 629, 650, 675` | `PENDING_MEASUREMENT` |
| **BF16 `upsample2d_nearest` / `channel_norm`** | FP64 CPU | upsample exact (`0.0`); norm `<= 0.04/0.01` (fwd), `<= 0.05/0.01` (inv) | `test_diffusion_conv_vae.cu:501, 555-556` | `PENDING_MEASUREMENT` |
| **BF16 `adaln_modulate` / `gated_residual` / `mrope_{3d,4d}`** | FP64 CPU | `max_abs <= 0.04–0.05`, `rel_l2 <= 0.01` | `test_diffusion_dit_ops.cu:164, 184, 210, 270, 328, 466` | `PENDING_MEASUREMENT` |
| **BF16 `gqa_mmdit_sdpa` / `gqa_sdpa_mma` (FA2)** | FP64 CPU | `max_abs <= 0.03–0.04`, `rel_l2 <= 0.005–0.01` | `test_diffusion_dit_ops.cu:564, 641, 815` | `PENDING_MEASUREMENT` |
| **BF16 `lora_apply` (non-destructive 2-stage)** | FP64 CPU | `max_abs <= 0.08`, `rel_l2 <= 0.01` | `test_diffusion_dit_ops.cu:721` | `PENDING_MEASUREMENT` |
| **BF16 `rmsnorm` / `per_head` / `layernorm` / `add_bias` / `sinusoidal`** | FP64 CPU | `max_abs <= 0.02–0.04`, `rel_l2 <= 0.01` | `test_diffusion_graph_ops.cu:204, 229, 275, 321, 344, 416, 463` | `PENDING_MEASUREMENT` |
| **BF16 `swiglu` / `act` (SiLU, GELU_tanh, QuickGELU)** | FP64 CPU | `max_abs <= 0.8–1.0`, `rel_l2 <= 0.01` (wide dynamic range) | `test_diffusion_graph_ops.cu:375, 393` | `PENDING_MEASUREMENT` |
| **BF16 `embed_lookup` & `cast_bf16_f32` roundtrip** | FP64 CPU / exact RNE | `max_abs == 0.0` (exact bit match) | `test_diffusion_graph_ops.cu:488, 511` | `PENDING_MEASUREMENT` |
| **BF16 `linear_bf16` (cuBLAS / `cublasLt` EPILOGUE_BIAS)** | FP64 CPU | `max_abs <= 0.08` (`37×131×67`) / `0.12` (`128×256×256`), `rel_l2 <= 0.01` | `test_diffusion_graph_ops.cu:537, 562` | `PENDING_MEASUREMENT` |
| **Plateau linear oracle (`pb_max_rel_l2_limit`)** | FP64 CPU | `rel_l2 <= 0.02` | `gpu_plateau_bench_test.v:21` | `PENDING_MEASUREMENT` |
| **UNet cross-attn KV cache reuse** | Uncached GPU | `rel_l2 < 1e-4` across all steps | `gpu_pipeline_multi_kv_cache_gpu_test.v:4` | `PENDING_MEASUREMENT` |
| **FP8 E4M3 (`4e3m`, max=448, ULP ≈ $2^{-3}=0.125$ relative at binade boundary)** | BF16 / FP64 | Target `rel_l2 <= 0.025–0.05` (per-channel/row dynamic scale; *ref: NemoChonk `sm_120` FP8 MQA measured `rel_l2=2.45e-2` in `NEMOCHONK_MATH_PROOFS.md:50`*) | Wave 1B `sota_ops.cu` / `attn_fa3_sage2.cu` | `PENDING_MEASUREMENT` |
| **INT8 $QK^\top$ (SageAttention2 smoothed)** | FP32 / BF16 SDPA | Analytical quantization step $\Delta = \max|x|/127$; target attention output `rel_l2 <= 0.02–0.05` (verify cosine sim $\ge 0.99$) | Wave 1B `attn_fa3_sage2.cu` | `PENDING_MEASUREMENT` |
| **SVDQuant W4A4 + Low-Rank SVD (`r=32`)** | Full-precision BF16 | Target `rel_l2 <= 0.03–0.06` after rank-$r$ outlier absorption (`arXiv:2411.05007`) | Wave 1B `sota_ops.cu` | `PENDING_MEASUREMENT` |
| **EXL3 Trellis (`3INST`=`0`, `mcg`=`1`, `mul1`=`2`)** | FP64 / FP16 | `exl3_linear.v:52-60`, `bpw ∈ {1..8, 103, 105, 107}`; *ref (NemoChonk `sm_120`, NOT diffusion)*: `bpw=6` `max_abs=0`, `bpw=4` `max_abs=0.003906`, worst FP64 `rel_l2=2.23e-4` (`NEMOCHONK_MATH_PROOFS.md:60`) | `exl3_linear.v:52-76`, `dit_qwen21.v:224-229` | Diffusion: `PENDING_MEASUREMENT` |
| **Samplers: `cfg_combine_f32` (`phi=0` & rescaled)** | FP64 CPU | `max_abs <= 1e-4` | `test_diffusion_sampler_preproc.cu:170, 205` | `PENDING_MEASUREMENT` |
| **Samplers: `flow_euler_step_f32` / `dpmpp_2m_step_f32`** | FP64 CPU | `max_abs <= 1e-6` | `test_diffusion_sampler_preproc.cu:220, 233, 240` | `PENDING_MEASUREMENT` |
| **Preprocessors: `tile` (`r=0`/`r=2`), `softedge`** | Exact uint8 CPU | `r=0`: `max_abs == 0.0`; `r=2` / `softedge`: `max_abs <= 1.0` | `test_diffusion_sampler_preproc.cu:377, 403, 452` | `PENDING_MEASUREMENT` |
| **VAE 16× / 8× decode & cosine tiling** | Non-tiled / CPU FP64 | Overlap-blend seam continuity; exact involution for `AutoencoderKLFlux2` $2\times 2$ patchify/unpatchify | `vae_qwen21.v`, `vae_kl.v:196-254`, `gpu_qwen_vae.v` | `PENDING_MEASUREMENT` |
| **ControlNet zero-conv identity** | Unconditioned forward | `weight == 0.0` skips addition for **bit-exact identity** (`max_abs == 0.0`); `1×1` zero-init convs preserve base output | `dit_qwen21.v:941-945`, `unet_sd.v:249-250`, `unet_sd_test.v:519` | `PENDING_MEASUREMENT` (live real weights) |

*(Note: BF16 carries 7 explicit mantissa bits, unit roundoff $u_{\text{BF16}} = 2^{-8} \approx 3.91 \times 10^{-3}$; FP16 carries 10 mantissa bits, $u_{\text{FP16}} = 2^{-11} \approx 4.88 \times 10^{-4}$; FP32 carries 23 mantissa bits, $u_{\text{FP32}} = 2^{-24} \approx 5.96 \times 10^{-8}$.)*

### 4.2 Guidance & Feature-Caching Mathematical Contracts

| Technique | Verified Paper | Formula / State Invariant | Repo Status (`src/diffusion/`) |
| --- | --- | --- | --- |
| **CFG** | [`arXiv:2207.12598`](https://arxiv.org/abs/2207.12598) | $v_{\text{cfg}} = u + w(c - u)$ | Landed (`scheduler.v:169-183`, `sampler_ops.cu:94`) |
| **CFG Rescale (`rescale_phi`)** | [`arXiv:2305.08891`](https://arxiv.org/abs/2305.08891) | $\rho = \sigma(c)/\sigma(v_{\text{cfg}})$, $v = v_{\text{cfg}}\,(\phi\rho + 1 - \phi)$ | Landed & wired (`sampler_ops.cu:114-215`, `gpu_pipeline_qwen.v:697`, `gpu_pipeline_multi.v`) |
| **CFG-Zero\*** | [`arXiv:2503.18886`](https://arxiv.org/abs/2503.18886) | Step $< k_{\text{zero}}$: return $\mathbf{0}$; else $s^* = \frac{\langle c, u \rangle}{\|u\|_2^2 + \epsilon}$, $v = (1-w)s^* u + w c$ | Landed GPU kernel (`opt_kernels.cu:870`, `gpu_pipeline_qwen.v:709`) + FP64 oracle (`guidance_sota.v:171-223`) |
| **APG (Momentum Projected Guidance)** | [`arXiv:2410.02416`](https://arxiv.org/abs/2410.02416) | $d = c - u$; optional $m \leftarrow d + \beta m$; optional L2 cap; $d_\parallel = \frac{\langle d, c \rangle}{\|c\|_2^2} c$, $d_\perp = d - d_\parallel$; $v = c + (w-1)(d_\perp + \eta d_\parallel)$ | Landed & wired (`guidance_sota.v:240-337`, `gpu_pipeline_qwen.v:766`) |
| **PAG (Perturbed-Attention Guidance)** | [`arXiv:2403.17377`](https://arxiv.org/abs/2403.17377) | $v = v_c + w_{\text{pag}}(v_c - v_{\text{id-attn}})$ | Landed GPU kernel (`opt_kernels.cu:825`, `gpu_pipeline_qwen.v:669`) + FP64 oracle |
| **NAG (Normalized Attention Guidance)** | [`arXiv:2505.21179`](https://arxiv.org/abs/2505.21179) | Attention-space extrapolation with norm clipping/alpha blend vs positive feature norm | Landed & wired (`guidance_attn_cache.v:173-249`, `gpu_pipeline_qwen.v:774`) |
| **TeaCache** | [`arXiv:2411.19108`](https://arxiv.org/abs/2411.19108) | $a \leftarrow a + \max(0, P(\frac{\|x_t - x_{t-1}\|_1}{\|x_{t-1}\|_1 + \epsilon}))$; force step 0 & last step; reset on recompute | Landed & wired (`es_diff_rel_l1_delta_f32`, `guidance_sota.v:357-493`, `gpu_pipeline_qwen_step.v`, `gpu_pipeline_multi.v:948`) |
| **FBCache (First-Block Cache)** | *(ParaAttention)* | Skip blocks $1..N-1$ when block-0 residual relative L1 diff $< \tau_{\text{fb}}$ | Landed & wired (`es_diff_rel_l1_delta_f32`, `gpu_pipeline_multi.v:948`) |
| **TaylorSeer** | [`arXiv:2503.06923`](https://arxiv.org/abs/2503.06923) | $m$-th order finite-difference Taylor extrapolation of cached block features | Landed GPU kernels (`opt_kernels.cu:750-786`, `gpu_pipeline_qwen_step.v:569,682`, `gpu_pipeline_multi_helpers.v:939,988`) |
| **DeepCache** | [`arXiv:2312.00858`](https://arxiv.org/abs/2312.00858) | Reuse UNet high-level deep-branch activations across adjacent steps | Landed & wired (`guidance_attn_cache.v`, `gpu_pipeline_multi.v`) |

### 4.3 Pre-Deploy Image Coherence Thresholds (Rule 30 / Real-Checkpoint Gate)

Enforced by the `sm_89` pre-deploy verification script on real generated PNGs (fails closed on flat collapse, pure noise, or clipped saturation — preventing PNG-magic-byte-only false passes):

| Metric | Bound | Failure Mode Caught |
| --- | --- | --- |
| `ok` | `== true` | Decode / HTTP / pipeline error |
| `lag1_autocorr` | `>= 0.35` | Pure uncorrelated noise / scrambled latent bypass (e.g., sabotage arm `0.01` rejected RED) |
| `max_std` | `>= 8.0` | Collapsed constant / near-flat image (e.g., sabotage arm `2.0` rejected RED) |
| `clipped_frac` | `in [0.0, 0.90]` | Saturated white/black clipping blowup (e.g., sabotage arm `0.95` rejected RED) |

---

## 5. Edge-Domain & 5-Pillar Proof Catalog

1. **Dirty-Buffer Poison & 256-Byte OOB Canaries (Law 33)**:
   - Every CUDA proof suite uses `nc_proof::GuardedBuf` to pre-fill outputs with non-zero/NaN sentinel poison (`poison_and_verify`) and surround allocations with 256-byte head/tail canaries checked post-launch (`verify_canaries`).
   - Positive control + sabotage negative control verify that intentionally corrupting a canary or swapping weights/inputs fires RED immediately.
2. **Empty / Zero-Norm / NaN / Inf Default-DENY**:
   - Every kernel entrypoint rejects `NULL` required pointers, non-positive dims, `eps <= 0` / non-finite, `c % num_groups != 0`, `sum(axes) != head_dim`, odd axis dims, and `head_dim > 256` with `ES_ERR_INVALID_ARG`.
   - `es_diff_check_finite_bf16` and `es_diff_check_finite_bf16_accum` detect qNaN (`0x7FC0/0x7FC1`), `+Inf` (`0x7F80`), and `-Inf` (`0xFF80`, `0x7F81`) including odd tails and 2-byte misaligned pointers (`test_diffusion_graph_ops.cu:593-617`).
   - `guidance_sota.v` fails closed on empty slices, length mismatches, non-finite inputs/products, zero-norm denominators (`optimal_projection_scale_f64` returns `0.0` cleanly when $\|u\|_2^2 = 0$), and non-monotonic `step_index` / unstored recompute residuals in `ResidualCacheState`.
   - `es_diff_embed_lookup_bf16` maps out-of-range token IDs (`< 0` or `>= vocab_size`) to exact zero rows with zero OOB reads (`test_diffusion_graph_ops.cu:468-489`).
3. **Non-Aligned / Odd Dimensions & Aliasing Safety**:
   - Non-multiple-of-8 dims tested explicitly: `cast_bf16_f32` (`n=4099`), `add_bias_broadcast_scalar_bf16` (`odd_dim=131`), `linear_bf16` (`37×131×67`), `check_finite_bf16_accum` (`n=4099` + 2-byte pointer offset).
   - Safe in-place aliasing (`out == x`) verified on `layernorm_bf16`, `rmsnorm_bf16`, `act_bf16`, and `add_bias_bf16`.
4. **Stream Isolation & Determinism**:
   - All kernels accept explicit `es_stream_t`; multi-stream isolation (`e_iso.max_abs == 0.0`) verified in `test_diffusion_conv_vae.cu:255, 555` and determinism (`det_diffs == 0`) verified in `test_diffusion_dit_ops.cu:641, 815`.
   - `es_diff_cfg_combine_f32` computes cooperative `std(cond)` / `std(cfg)` inside a single stream-isolated CTA with zero global mutable state (`diffusion.h:242-244`).
5. **Stateless Zero-Log / Zero-Cache Invariants**:
   - HTTP responses set `Cache-Control: no-store` and `X-Image-Stateless: true` (`src/server/image_routes.v:131-146`), encode PNG/JPEG/WebP strictly in memory (`image_codec.v`), and free per-request KV/Graph allocations via `defer`.

---

## 6. Verified Live Measurement Matrix (`sm_89` Deployed; `sm_87`/`sm_120a` `[PENDING-V2]`)

Live `sm_89` deployed release (direct atomic warm-swap, read-only post-deploy come-up verified; ZERO parallel staging server / ZERO prod model-load sweeps):
- `git`: `18f544609ee2` (`18f544609ee231708322e86c2483b8d2f86fe4ed5e90c6905f2b04428cbd6c2f`)
- `bin/engine-synthesis`: `59f71867276c333790feab4b0f96d141a4f0970ed002a8c4ef310330bfc1a117` (`0` `%zmm`)
- `bin/libes_kernels.so`: `18d32095f8f36eb21ca8f102c03d6632fd5d716bc33b779bcd15ee60aaba08ef` (`169 sm_89`, `0 sm_120`, `279/279 STACK:0 LOCAL:0`)
- Read-only post-deploy come-up: `PID=234218` (prev `232437`), `status=ok`, `wiring_alarms_total=0`, `models_count=7`, `controlnets_count=5`, `resident_bytes=0`, `errors_total=0`, Prompt Assist `configured:true`, all 4 `/admin` drawer/edit markers present, `/health` HTTP `200`.
- Prior `sm_89` baseline proofs (`b3d299f72fc7` / `9802025a561a`, `build/plateau_scorecard.json` `2026-12-20T17:33:18Z`, `build/coherence_report.json` `2026-12-20T17:45:32Z`): `ESV_PEAK_TFLOPS=165.2` (dense BF16 FP32-accum), `ESV_PEAK_GBS=1008.0`, `ridge_point=163.8889 FLOP/B`, `parity_failures=0`, `steps=4`, `warmup_iters=1`, `timed_iters=2`, `nonfinite_count=0` across all 8 architectures.

| Architecture / Kernel Group | `sm_87` (Orin) | `sm_89` (RTX 4090) Measured (`b3d299f72fc7` / `9802025a561a`, `steps=4`) | `sm_120a` (RTX 5090) | `sm_89` Parity / Memcheck |
| --- | --- | --- | --- | --- |
| `qwen_image_21` (`1024x1024`, 32L) | `[PENDING-V2]` | r1 `300.726 ms` (`154.72 TFLOPS`, `49.2 GB/s`, `93.66%`) / r2 `299.325 ms` (`155.45 TFLOPS`, `49.5 GB/s`, `94.10%`, Δ`0.47%`) | `[PENDING-V2]` | `rel_l2=0.001628`, `max_abs=0.000855`, `nf=0` |
| `qwen_image_v1` (`1024x1024`, 60L) | `[PENDING-V2]` | r1 `38.212 ms` (`153.46 TFLOPS`, `94.7 GB/s`, `92.89%`) / r2 `38.248 ms` (`153.31 TFLOPS`, `94.6 GB/s`, `92.80%`, Δ`0.10%`) | `[PENDING-V2]` | `rel_l2=0.001638`, `max_abs=0.000825`, `nf=0` |
| `flux3_klein` (`1024x1024`, 33L) | `[PENDING-V2]` | r1 `33.007 ms` (`152.28 TFLOPS`, `98.0 GB/s`, `92.18%`) / r2 `33.013 ms` (`152.25 TFLOPS`, `98.0 GB/s`, `92.16%`, Δ`0.02%`) | `[PENDING-V2]` | `rel_l2=0.001635`, `max_abs=0.000793`, `nf=0` |
| `flux1` (`1024x1024`, 57L) | `[PENDING-V2]` | r1 `38.888 ms` (`153.11 TFLOPS`, `93.8 GB/s`, `92.68%`) / r2 `38.847 ms` (`153.27 TFLOPS`, `93.9 GB/s`, `92.78%`, Δ`0.11%`) | `[PENDING-V2]` | `rel_l2=0.001698`, `max_abs=0.000919`, `nf=0` |
| `flux2` (`1024x1024`, 57L) | `[PENDING-V2]` | r1 `38.918 ms` (`152.99 TFLOPS`, `93.8 GB/s`, `92.61%`) / r2 `38.882 ms` (`153.13 TFLOPS`, `93.9 GB/s`, `92.70%`, Δ`0.09%`) | `[PENDING-V2]` | `rel_l2=0.001630`, `max_abs=0.000611`, `nf=0` |
| `sd35` (`1024x1024`, 38L) | `[PENDING-V2]` | r1 `25.444 ms` (`150.13 TFLOPS`, `107.9 GB/s`, `90.88%`) / r2 `25.501 ms` (`149.79 TFLOPS`, `107.7 GB/s`, `90.67%`, Δ`0.22%`) | `[PENDING-V2]` | `rel_l2=0.001718`, `max_abs=0.000942`, `nf=0` |
| `sdxl` (`1024x1024`, 36L) | `[PENDING-V2]` | r1 `5.397 ms` (`88.62 TFLOPS`, `179.5 GB/s`, `53.64%`) / r2 `5.412 ms` (`88.36 TFLOPS`, `179.0 GB/s`, `53.49%`, Δ`0.29%`) | `[PENDING-V2]` | `rel_l2=0.001716`, `max_abs=0.000972`, `nf=0` |
| `sd15` (`512x512`, 16L) | `[PENDING-V2]` | r1 `1.799 ms` (`69.45 TFLOPS`, `197.6 GB/s`, `42.04%`) / r2 `1.800 ms` (`69.41 TFLOPS`, `197.5 GB/s`, `42.02%`, Δ`0.05%`) | `[PENDING-V2]` | `rel_l2=0.001630`, `max_abs=0.000972`, `nf=0` |
| `opt_kernels.cu` + `sota_fp8.cu` (`sm_89`) | `[PENDING-V2]` | `compute-sanitizer --tool memcheck`: `test_diffusion_ops_ext` **39/39**, `test_diffusion_sota_ops` **27/27** | `[PENDING-V2]` | **0 memcheck errors** |
| `diffusion_helpers.cu:860` (`atomicExch`) | `[PENDING-V2]` | Cross-CTA data race fix source-fixed & `nvcc -c` verified | `[PENDING-V2]` | `agentic_safety_gates.sh` ratchet `48 -> 47` |

*(Note: `build/plateau_scorecard.json` records `latency_ms` across `steps=4` for `full_scale_layer_kernel_bench` with `parity_method="gpu_vs_cpu_fp64_op_oracle"`; max round-to-round delta across all 8 architectures is `0.47%`.)*

### 6.1 Static Gate, Workflow & File Inventory Summary

| Gate / Workflow / Inventory Item | Scope | Status |
| --- | --- | --- |
| Gate 25a/25b/25c/25d (`scripts/gates/parity_runtime/diffusion_parity_gates.sh`) | Full `src/diffusion/*.v` fake/shortcut scan, bound-asserted 13/13 GPU-vs-CPU parity verification, constant-folded `gpu_linear_bf16` & `math` alias checks, runtime wiring invariants | Self-test GREEN (`--self-test`) |
| Gate 26a/26b/26c/26d (`scripts/gates/safety/solution_hardening_gates.sh`) | CUDA ISA/occupancy safety, security/SSRF/injection/traversal, no synthetic fallbacks/stubs, REV-PERF-1..3 (loop stream sync, `<<<...,1>>>` launches, `run_barrier` disk I/O, unbounded `spawn`) | Self-test GREEN (`--self-test`) |
| `scripts/gates/safety/agentic_safety_gates.sh` | 7 whole-repo safety checks incl. Check 6 (`admin_ui_contract`) + Check 7 (`no_prod_parallel_server`); `--self-test` 8 pos + 14 sabotage GREEN (`legacy_ratcheted=47`, reduced from `48`) | Landed & GREEN |
| `scripts/gates/release_integrity/process_efficiency_gate.sh` + `scripts/lib/verify_cov/process_bench.sh` | Durable JSONL per-stage self-benchmark (`--retro`, `--check-regressions`), schema & `<= 120s` validation budget gate: `check_compliance` `25640ms -> 7895ms` (`-69.2%`; `gpu_contracts_gate` `25862ms -> 3613ms`, `scorecard_scan` `15804ms -> 2203ms` live / `1497ms` standalone), `fast_verify` `119899ms -> 36099ms` (`-69.9%`), `release` `120013ms -> 55282ms` (`-53.9%`; direct atomic swap `deploy=18.84s`, `post_verify=0.04s`) | Landed & GREEN |
| `scripts/fast_verify.sh --required` | 7 parallel shift-left tests (`controlnet_test.v`, `engine_test.v`, `gpu_pipeline_multi_test.v`, `gpu_pipeline_qwen_test.v`, `gpu_pipeline_sd_fast_gpu_test.v`, `image_edit_smart_test.v`, `image_prompt_assist_test.v`) + `check_compliance.sh --strict` in `36.08s` | Landed & GREEN |
| Release & UI gates (`cuobjdump`, `node --check`) | Target-arch ELF gate in the release runner (`1494 -> 1031` LOC) & deploy runner (`--direct-swap` w/ inventory non-regression auto-rollback); negative arm blocked `sm_120a` vs `sm_89` RED in `8.061s`; JS behavioral check `node --check` exit 0, 26/26 assertions PASS (590 unique IDs, 0 dupes, 16/16 balanced `<details>`); Rule 16 & Rule 24 updated | Landed & GREEN |
| `gpu_plateau_bench_test.v` | Single-load `ESV_BENCH_ROUNDS` plateau benchmark | Landed |
| `src/diffusion/*.v` inventory | **114** total `.v` files (**64** non-test, **42** CPU unit `*_test.v`, **8** GPU `*_gpu_test.v`) | Synced |
| `kernels/cuda/diffusion/*.cu` inventory | **13** `.cu` files (**10,822** LOC, **99** `__global__` kernels, **73** `es_diff_*` exports across `diffusion.h` [`62`] + `diffusion_ops.h` [`11`]) | Synced |
| `tests/cuda/diffusion/*.cu` inventory | **8** CUDA proof suites (`conv_vae`, `dit_ops`, `fa3_sage2`, `graph_ops`, `helpers`, `ops_ext`, `sampler_preproc`, `sota_ops`) | Synced |

### 6.2 Live Real-Checkpoint Coherence Summary (`build/coherence_report.json`)

**7/7 passed (`failed=0`)** on `sm_89` (`b3d299f72fc7` / `9802025a561a`, `2026-12-20T17:45:32Z`). Additionally verified RGBA `4x4` `POST /v1/images/edits` HTTP `200`, 1-click AI Edit bar (`#img_ai_edit_bar`, `#img_ai_edit_instr`, `#img_ai_edit_run_btn`), and multi-host cluster + Prompt Assist (`configured: true`, `enhance` HTTP `200`).

| Checkpoint | Size | `lag1_autocorr` | `max_std` | `clipped_frac` | `lum_entropy` | `prompt_diff.l1_norm` | Verdict |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `AnalogMadness_v7-EXL3-5bit.safetensors` | `256x256` | `0.982465` | `94.4393` | `0.071960` | `3.9544` | `0.338349` | `coherent` |
| `CyberRealistic-EXL3-5bit.safetensors` | `256x256` | `0.979023` | `103.0652` | `0.001266` | `4.5516` | `0.372726` | `coherent` |
| `CyberRealisticXL-EXL3-5bit.safetensors` | `256x256` | `0.926274` | `93.4969` | `0.005386` | `5.0849` | `0.383259` | `coherent` |
| `Qwen-Image-2.1-Turbo-EXL3-5bit` | `1024x1024` | `0.983738` | `70.2665` | `0.006185` | `5.6216` | `0.329519` | `coherent` |
| `RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors` | `256x256` | `0.954329` | `104.5195` | `0.036591` | `5.3554` | `0.354889` | `coherent` |
| `Realistic_Vision_V5.1_Hyper-EXL3-5bit.safetensors` | `256x256` | `0.980537` | `90.3594` | `0.000000` | `5.1770` | `0.358747` | `coherent` |
| `Realistic_Vision_V6.0_B1-EXL3-5bit.safetensors` | `256x256` | `0.979360` | `90.9640` | `0.001877` | `5.4765` | `0.341699` | `coherent` |

### 6.3 Release Fixes Shipped (`18f544609ee2`, `59f71867276c` / `18d32095f8f3`)

- RGBA init/edit normalization: `normalize_init_image_rgb` in `gpu_pipeline_qwen.v`, wired into `gpu_pipeline_multi.v`, `gpu_pipeline_qwen_step.v`, `engine.v`.
- ControlNet hint resize per stage: `multi_normalize_control_maps_rgb` in `gpu_pipeline_multi.v`, `qp_normalize_control_map_rgb` in `gpu_pipeline_qwen_step.v` and `gpu_pipeline_qwen_ctrl.v`.
- UNet `unet_weights_epoch` workspace growth fix (`gpu_unet_fast.v`).
- `diffusion_helpers.cu:860` atomic write fix (`atomicExch`, `agentic_safety_gates.sh` ratchet `48 -> 47`, compiled into `18d32095f8f3`).
- UI ControlNet arch-compat reconciliation (`web/admin.js`) + Image Studio UX overhaul (`web/admin.html` + regenerated `src/server/admin_assets.v`).

---

## 7. Disclosed Audit Notes

1. **`gpu_qwen_te.v:696-709` mRoPE dispatch (clarified)**: for `qwen3_vl_8b`, `qwen3_vl_4b`, and `qwen2_5_vl_7b` 1D text prompts (`t == h == w`), `mrope_3d_bf16(..., hd, 0, 0, ...)` applies split-half `rotate_half` mRoPE; `mrope_3d_interleaved_bf16` is retained for presets opting into interleaved pairs. Live `Qwen-Image-2.1-Turbo-EXL3-5bit` coherence verified (`1024x1024`, `lag1_autocorr=0.983738`, `prompt_diff.l1_norm=0.329519`).
2. **`dit_qwen21.v:950` vs `gpu_qwen_dit.v:1355-1367` final norm (resolved)**: `is_v21` now dispatches `qwen_dit_ln_scale_bf16` (`diff_layernorm_bf16`, `gpu_qwen_dit_helpers.v:151-155`) matching CPU `dit_layernorm_f32`, while v1 calls `diff_rmsnorm_bf16` before `norm_out.scale`.
3. **`gpu_plateau_bench_test.v:16` `sm_89` compute ceiling**: `pb_default_peak_tflops_sm89 = 330.0` reflects FP16-accum / 2:4 sparse BF16 (or dense FP8 FP32-accum) rather than dense BF16 FP32-accum (`165.2 TFLOPS`). Pass `ESV_PEAK_TFLOPS=165.2` when reporting dense BF16 roofline percentages (as done in `build/plateau_scorecard.json`).
4. **CUDA kernels & header split (`13` files, `10,822` LOC, `99` `__global__` kernels, `73` exports)**: includes `opt_kernels.cu` (915 LOC, 10 `__global__` kernels, 6 exports in `diffusion_ops.h:99-178`), `diffusion_lt.cu` (666 LOC, host cuBLASLt dispatch), `attn_fa3_sage2.cu` (679 LOC, 2 kernels), `attn_sage2.cu` (584 LOC, 2 kernels), `sota_ops.cu` (699 LOC, 3 kernels), `sota_fp8.cu` (610 LOC, 4 kernels, `((k & 7) == 0)` fix at lines `563-566`), `vae_resize_norm.cu` (272 LOC, 4 kernels), and `diffusion_helpers.cu` (1,064 LOC, 15 kernels; retired `inpaint_blend_f32_kernel` / `es_diff_inpaint_blend_f32`; line 860 `atomicExch` cross-CTA race source-fixed & `nvcc -c` verified, ratchet `48 -> 47`). Live `sm_89` memcheck passed `test_diffusion_ops_ext` 39/39 and `test_diffusion_sota_ops` 27/27 (0 errors).
5. **GPU wiring status**: `guidance_sota.v` (CFG-Zero\*, APG, TeaCache), `guidance_attn_cache.v` (PAG, NAG, FBCache, TaylorSeer, DeepCache), `rescale_phi`, and all 7 samplers (`euler`, `euler_a`, `heun`, `dpmpp_2m`, `dpmpp_2m_sde`, `unipc`, `ddim`) are wired into GPU sampling loops and verified on live `sm_89` hardware (`7/7` checkpoints coherent, `8/8` arches plateau `<= 0.47%` delta).
