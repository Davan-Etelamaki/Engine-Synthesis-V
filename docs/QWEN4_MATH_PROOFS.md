# Qwen4 Mathematical Proofs & Roofline Analysis

Per-domain analytical proofs, Law 33 NaN poison / 256-byte OOB canary guards (with sabotage self-tests), and `sm_120` (`1,800 GB/s` theoretical HBM roof) measurements across the Qwen4 CUDA kernel suites in `tests/cuda/{draft,gdn,gemv,kv,moe,ops}/`.

Shared harness: [`tests/cuda/common/test_common.cuh`](../tests/cuda/common/test_common.cuh) (`law33::GuardedBuf`, `law33::run_canary_self_test`, `law33::measure_roofline`, `law33::report_roofline`).

## 1. Symbol Coverage Summary

All **38/38** previously missing Qwen4 `es_*` symbols (`36` in `kernels/include/es_kernels/*.h` plus `2` in `kernels/include/es_kernels.h`: `es_dflash2_dynamic_conv_res_rmsnorm_bf16`, `es_gr_apply_down_up_int4_fwht_f16inj_decode_f32`) are now covered by real accuracy/boundary/poison tests, bringing mechanical `es_all_coverage` to **388/388 (`missing=0`)**.

| Domain Suite | Added `es_*` Coverage |
| --- | --- |
| `tests/cuda/draft/test_dflash2_kernels.cu` | `es_dflash2_kv_ring_append_multi_bf16`, `es_dflash2_prealloc_splitk_scratch`, `es_dflash2_dynamic_conv_res_rmsnorm_bf16` |
| `tests/cuda/draft/test_photon_qsa_loopcd.cu` | `es_loopcd_extrapolate_guarded_f32`, `es_loopcd_delta_norm_f16`, `es_loopcd_delta_norm_f32` |
| `tests/cuda/ops/test_pdl_and_moe_fused.cu` | `es_set_pdl_enabled` |
| `tests/cuda/ops/test_sampling_composition_proof.cu` | `es_apply_penalties_f32` (smem + gmem hash paths) |
| `tests/cuda/ops/test_fused_norm_lora_hull_trie.cu` | `es_ple_ngram_gather_f16`, `es_swiglu_ephemeral_patch_f16` |
| `tests/cuda/gemv/test_gemv_ops_hotpath.cu` | `es_gemv_dense_bf16_batched_kv_proj`, `es_quant_bf16_to_fp8_e4m3_rowwise`, `es_gemv_dense_bf16_fp8`, `es_gemv_dense_bf16_fp8_gate_up_swiglu`, `es_gemv_exl3_had_dual_ab` |
| `tests/cuda/kv/test_kv_hotpath.cu` | `es_aqua_kv_predict_f16`, `es_aqua_kv_quant_residual_2bit`, `es_aqua_kv_dequant_reconstruct_f16`, `es_aqua_kv_anchor_4bit_quant_f16`, `es_aqua_kv_anchor_4bit_dequant_f16`, `es_aqua_kv_fused_predict_dequant_f16`, `es_sgf_rerope_slots_f16`, `es_qsa_repool_nvfp4_f16`, `es_nvfp4_paged_attn_decode_mr_gated` |
| `tests/cuda/gdn/test_gdn_proj_replay.cu` | `es_gdn_proj_keep_capture_batch_v2`, `es_gdn_step_proj_keep_batch_v2` |
| `tests/cuda/gdn/test_gdn_kh_prefill_and_fp8s.cu` | `es_gdn_step_v2_f16state_ckpt_fused_norm_had`, `es_gdn_step_v2_int8state_fused_norm_had`, `es_gdn_step_v2_fp8s_state_fused_norm_had`, `es_gdn_deltalog_step_f16state_fused_norm_had` |
| `tests/cuda/gdn/test_gr_mix_fused_prefill.cu` | `es_embed_hc_expand_f32`, `es_ple_inject_verify_batch_f32`, `es_ple_commit_verify_offset_f32`, `es_quant_hc_int4_fwht128_down`, `es_quantize_gr_up_fwht64_repack_i4`, `es_gr_apply_down_up_int8_f16inj_batch_fast_f32`, `es_gr_apply_down_up_int4_fwht_f16inj_batch_fast_f32`, `es_gr_apply_down_up_int4_fwht_f16inj_decode_f32` |

## 2. Core Qwen4 Proof Suites (5-Pillar Upgrade)

All 3 core proof suites passed with `0` compiler warnings (`-Wall,-Wextra,-Werror`), `0` failures, Law 33 NaN poison readback verification, and 256-byte head/tail OOB canary sabotage proofs firing `[FAIL] law33_canary_sabotage_expected_red canary corrupted (head=1 tail=0)`.

- **`tests/cuda/gdn/test_math_proofs_gdn_ops.cu`**: `0 failed`. Proves zero-write pure decay, unit-key associative overwrite, WY chunk equivalence (`T=64, 128`), DeltaLog linear/tree folding, exact unwrite inversion, RoPE/RMSNorm/SwiGLU/sampler/EG2 laws, odd-dimension boundaries, and Law 33 real-dim roofline (`kh=16, vh=48, d=128`; `SwiGLU 16x6912`).
- **`tests/cuda/kv/test_math_proofs_kv_attn.cu`** (linked against freshly compiled `kernels/cuda/kv/qsa_fused_prepare.cu` with deadlock fix): `0 failed`. Proves attention partition-of-unity, key shift invariance, zero-scale mean, one-hot delta concentration, strict bit-exact causality (`memcmp == 0`), Hydragen LSE decomposition, async shift & alias guards, NVFP4 E2M1 round-trip & KVarN MSE dominance, QSA ring wrap / BM32 eviction / split-K poison isolation, and Law 33 real-dim roofline (`32q/4kv, hd=128`).
- **`tests/cuda/gemv/test_math_proofs_gemv_moe.cu`**: `0 failed`. Proves FWHT-128 Parseval & involution (CPU + GPU `bpw=4`), dense/dual/EXL3/NVFP4 linearity & zero-input / basis-impulse recovery, MoE routing & expert convex-combination/homogeneity/permutation laws, split-K finalize, MXFP8/swap-AB/prefetch boundaries, and Law 33 real-dim roofline (`2560x2560`).

## 3. `sm_120` Roofline Summary (`1,800 GB/s` HBM)

Measured via CUDA events (`>100%` reflects L2-cached residency below Blackwell L2 capacity):

| Suite | Proof / Kernel | Time (ms) | Eff. BW (GB/s) | % HBM Roof | Primary Shortfall Root Cause |
| --- | --- | ---: | ---: | ---: | --- |
| KV | `kv_nvfp4_decode_ctx2048_32q_4kv_hd128` | `0.0159` | `75.2` | `4.2%` | 4-KV-head split-KV L2-hot NVFP4 dequant overhead |
| GDN | `gdn_wy_prefill_T128_vh48_d128_roofline` | `0.0707` | `148.2` | `8.2%` | Chunked WY multi-stage scratch + 48-head state R/W |
| GDN | `swiglu_f16_16x6912_law33_roofline` | `0.0014` | `480.0` | `26.7%` | `663 KiB` L2-hot vec8 bandwidth kernel, launch floor |
| GEMV | `gemv_exl3_had_bpw4_r1_2560x2560` | `0.0056` | `590.8` | `32.8%` | `3.1 MiB` trellis L2-hot, FWHT-128 + launch floor |
| KV | `kv_prefill_flat_256_32q_4kv_hd128` | `0.0074` | `634.3` | `35.2%` | Compute-bound tiled FA2 L2-hot (`4.5 MiB` min traffic) |
| GDN | `gdn_decode_vh48_d128_law33_roofline` | `0.0054` | `1203.0` | `66.8%` | 48-head SSM state R/W L2-hot (`6.3 MiB`), 48 CTAs on 188 SMs |
| GEMV | `gemv_dense_f16_r64_2560x2560` | `0.0070` | `1976.5` | `109.8%` | Compute-bound GEMM over `12.5 MiB` L2-hot FP16 weight |
| GEMV | `gemv_dense_f16_r1_2560x2560` | `0.0040` | `3243.0` | `180.2%` | `12.5 MiB` weight stream L2-resident (> HBM peak) |

## 4. Disclosed Pre-Existing Issues (Not Modified)

1. **`tests/cuda/gdn/test_gr_mix_fused_prefill.cu`**: 6 pre-existing `H=2560` tolerance checks (`verify_int8_fused_r{4,8,15}_h2560`, `verify_int8_f16inj_r{4,8,15}_h2560`) fail `tol_int8 = 1e-4f` with measured `max_err = 1.221e-4 .. 2.450e-4` (`rel_l2 = 3.000e-6 .. 8.086e-5`).
2. **`tests/cuda/draft/test_dflash2_kernels.cu:2822,2832`**: Fixed pre-existing stale call signature to `es_gemv_exl3_had_banded` (added missing `x_is_bf16 = 0` argument matching `kernels/include/es_kernels/gemv.h:34`).
3. **`bin/libes_kernels.so` staleness**: `kernels/cuda/kv/qsa_fused_prepare.cu` deadlock fix is in source only; `test_math_proofs_kv_attn` was verified by linking freshly compiled `qsa_fused_prepare.o` ahead of `bin/libes_kernels.so`.
