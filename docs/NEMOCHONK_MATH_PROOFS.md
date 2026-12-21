# NemoChonk Mathematical Proofs & Roofline Analysis

Per-domain analytical proofs, invariants, adversarial guards, and `sm_120` (`1,800 GB/s` theoretical HBM roof) measurements covering **43/43 `es_nc_*` symbols** (`29/29 -> 39/39 -> 43/43`, `0` missing) across 6 modular CUDA proof suites in `tests/cuda/nemochonk/`.

Shared harness: [`tests/cuda/common/nc_proof_common.cuh`](../tests/cuda/common/nc_proof_common.cuh) (Law 33 NaN poison with readback verification, 256-byte head/tail OOB canaries with sabotage self-test, FP64/FP32 error-bound checkers, CUDA event roofline timer).

## 1. Complete Symbol Coverage Matrix (43/43 `es_nc_*`)

| Suite (`tests/cuda/nemochonk/`) | Kernel Source | Covered `es_nc_*` Symbols |
| --- | --- | --- |
| `test_nc_proofs_ops.cu` (15 pass + Wave 8A shortcut proof) | `nc_ops.cu`, `nc_ops_wide_res.cu` | `es_nc_wide_res_init_f16`, `es_nc_wide_res_read_rmsnorm_f16`, `es_nc_wide_res_write_f16`, `es_nc_wide_res_write_read_rmsnorm_f16`, `es_nc_wide_res_write_read_shortcut_rmsnorm_f16`, `es_nc_clamped_squared_relu_f16`, `es_nc_router_norm_sigmoid_topk_f32`, `es_nc_layernorm_bias_f16`, `es_nc_embed_lookup_int8_w32_f16`, `es_nc_gemv_int8_w32_f16` (10) |
| `test_nc_proofs_gemv_moe_exl3.cu` (7 pass, 0 fail; sabotage RED `rel_l2=0.206`) | `nc_gemv_mul24.cu`, `nc_moe.cu` | `es_nc_gemv_exl3_mul24_decode_f16`, `es_nc_moe_mul24_w1_act_f16`, `es_nc_moe_mul24_w2_accum_f16` (3) |
| `test_nc_proofs_moe_mxfp4.cu` (**13 pass, 0 fail**; sabotage RED `rel_l2=0.2099`) | `nc_moe_mxfp4.cu` | `es_nc_moe_mxfp4_w1_act_f16`, `es_nc_moe_mxfp4_w2_accum_f16`, `es_nc_moe_mxfp4_prewarm_scratch` (3) |
| `test_nc_proofs_gdp.cu` (**8 pass + Wave 8A GDP state proof**) | `nc_gdp.cu`, `nc_gdp_wy.cu`, `nc_gdp_state.cu` | `es_nc_gdp_step_f16`, `es_nc_gdp_step_batched_f16`, `es_nc_gdp_step_verify_dpos_f16`, `es_nc_gdp_commit_verify_slot`, `es_nc_gdp_zero_slot`, `es_nc_gdp_copy_slot` (6) |
| `test_nc_proofs_dsa.cu` (**29 pass, 0 fail**) | `nc_dsa_indexer.cu`, `nc_dsa_indexer_fp8.cu`, `nc_dsa_attn.cu`, `nc_dsa_attn_mqa.cu` | `es_nc_dsa_indexer_topk_f16`, `es_nc_dsa_sparse_attn_f16`, `es_nc_dsa_kv_append_batched_dpos_f16`, `es_nc_dsa_indexer_topk_batched_dpos_f16`, `es_nc_dsa_sparse_attn_batched_dpos_f16`, `es_nc_dsa_indexer_prewarm_scratch`, `es_nc_dsa_attn_prewarm_scratch`, `es_nc_dsa_attn_mqa_prewarm_scratch`, `es_nc_dsa_sparse_attn_fp8`, `es_nc_dsa_sparse_attn_batched_dpos_fp8`, `es_nc_dsa_kv_quant_append_fp8`, `es_nc_dsa_kv_append_batched_dpos_fp8`, `es_nc_dsa_indexer_fp8_prewarm_scratch`, `es_nc_dsa_indexer_topk_fp8`, `es_nc_dsa_indexer_topk_batched_dpos_fp8` (15) |
| `test_nc_proofs_gemv_4b6b.cu` (**74 pass, 0 fail**) | `nc_gemv_4b6b.cu`, `nc_gemm_4b6b.cu` | `es_nc_gemv_4b6b_prewarm_scratch`, `es_nc_gemv_4b6b_f16`, `es_nc_gemv_4b6b_fused_f16`, `es_nc_gemv_6b_lmhead_persistent_f16`, `es_nc_gemm_4b6b_prefill_f16`, `es_nc_gemv_dense_pair_f16` (6) |

> **Wave 7 verification summary**:
> - **Lane 1 (`test_nc_proofs_dsa.cu`, +8 symbols)**: **29/29 PASS**, `71/71` kernels `STACK:0 LOCAL:0` (`nc_dsa_attn.o` 13, `nc_dsa_attn_mqa.o` 18, `nc_dsa_indexer.o` 18, `nc_dsa_indexer_fp8.o` 22), `memcheck` **0 errors**, `0` warnings.
> - **Lane 2 (`test_nc_proofs_gemv_4b6b.cu`, +2 symbols)**: **74/74 PASS**, `44/44` kernels `STACK:0 LOCAL:0` (`35` gemv + `9` gemm), Gate 5 PDL fixed (**15/15 gates PASS**), `memcheck` **0 errors**, `0` warnings.
> - **Lane 3 (`test_nc_proofs_moe_mxfp4.cu` & `test_nc_proofs_gdp.cu`, +0 symbols)**: **13/13** and **8/8 PASS**, `25/25` funcs `STACK:0 LOCAL:0`, `memcheck` **0 errors**, `0` warnings.

## 2. Mathematical Specifications & Measured Error Bounds

### 2.1 Ops & Router (`nc_ops.cu`)
- **In-place `layernorm_bias`**: bit-exact vs out-of-place (`max_abs=0.0`), vs FP64 `max_abs=9.76e-4, rel_l2=2.08e-4`.
- **`wide_res_{read_rmsnorm,write,write_read_rmsnorm,write_read_shortcut_rmsnorm}`**: `w_s = 2*sig(wl[s])`, `r_s = 1 - max_forget*sig(-rl[s])`, `read = sig(rdl[s])`. Bounds `max_abs <= 5e-3, rel_l2 <= 2e-3`; measured: read `9.76e-4 / 2.09e-4` (plus raw/2048-single-pass/R=4 2B-misaligned), write `9.76e-4 / 2.04e-4` (plus 2B-misaligned & `grid_y>65535` guard), fused write+read `1.70e-3 / 2.54e-4` (2048 single-pass, 3072 multi-pass, 2B-misaligned). Wave 8A fused `shortcut_rmsnorm` (`nc_ops_wide_res.cu`): `r4096` `0.2072 ms`, `1,457.9 GB/s` (`81.0%` roof), `sep=0` on `vec8` fast path (bit-exact vs unfused), `max_abs <= 2.5e-3, rel_l2 <= 1e-3`, invalid-arg guards + sabotage negative control + 3x CUDA graph replay.
- **`embed_lookup_int8_w32` & `gemv_int8_w32`**: embed exact at rows `{0, 65535, 69999}` (`grid_y>65535` rejected); GEMV decode `1x3072x1024` `max_abs=7.27e-3, rel_l2=2.10e-4`, prefill `64x3072x1024` `1.31e-2 / 2.06e-4`, minimal `k=32,n=7` 1B/2B-misaligned `4.76e-4 / 1.84e-4`, invalid `k=30` & `grid_y>65535` rejected.
- **`clamped_squared_relu` & router**: `NaN` input -> `0.0`; `NaN` scale returns `ES_ERR_INVALID_ARG` with poison/canaries intact (`nc_ops.cu:1379`); router rejects `NaN` biases (`E=128` & fallback `E=63`) and isolates 4 concurrent streams bit-exactly.

### 2.2 EXL3 Mul24 GEMV & MoE (`nc_gemv_mul24.cu`, `nc_moe.cu`)
- **W1 (bpw=3, 24 words/tile) & GEMV**: orthonormal `FWHT128` + `decode_mul24` (`S_FIX = 4*887/131072`). 16x rotating-poison runs confirm `max_run_diff=0.0`; 4-stream `split_k=8` matches serial bit-for-bit; `NaN` input -> `0.0`.
- **W2 (bpw=3.5, 28 words/tile, `nc_dq8_half35_mul24`)**: decode `split_k=4` atomic FP32 accum `max_abs=3.04e-3, rel_l2=2.21e-4`; WMMA prefill (`rows=16`) `3.49e-3 / 3.62e-4`. Invalid `eid in {-1, E}` -> exact `0.0`; `moe_inter=100` -> `ES_ERR_INVALID_ARG`; `rows=0` -> `ES_OK` with poison intact.

### 2.3 Blackwell MXFP4 MoE (`nc_moe_mxfp4.cu`) — Wave 7B Lane 3
- **Decode (`half_warp=true` at `768x4096` & 8-exp `3072<->1024`)**: `ue8m0` `0x00`/`0xFF` and `NaN` input yield exact `0.0`; W1 `7.28e-3 / 2.08e-4` (`0.0079 ms`, `1,694.6 GB/s`, `94.1%` roof), W2 `1.16e-3 / 2.02e-4` (`0.0070 ms`, `1,908.3 GB/s`, `106.0%` roof) — zero decode regression.
- **Wave 7B prefill (`r=1024, k=10, E=512, 768<->4096`)**: W1 `1,018.7 GB/s (56.6%)`; W2 `1.81 -> 1.50 ms` (**1.21×**, `515 -> 628 GB/s`); W1+W2 `2.77 -> 2.43 ms` (**-12.1%**); at `r=4096` `3.96 -> 3.62 ms` (**-8.8%**).
- **Wave 7B prefill (`r=512, k=2, E=8, 3072<->1024`)**: W2 `0.0485 -> 0.0424 ms` (**1.14×**). Prior Wave 5C-2 W1 `0.0699 -> 0.0393 ms` (**1.78×**, `473.9 GB/s`, exact W4A16 `rel_l2=0.0002067`).
- **`prewarm_scratch` & graph safety**: `test_nc_proofs_moe_mxfp4.cu` **13/13 PASS**, `STACK:0 LOCAL:0`, `memcheck` **0 errors**, `0` warnings. Inline `cvt.rn.f16x2.e2m1x2` per `mma.sync.m16n8k16` keeps raw packed MXFP4 in smem.

### 2.4 GDP (`nc_gdp.cu`, `nc_gdp_wy.cu`, `nc_gdp_state.cu`) — Wave 7B Lane 3 & Wave 8A
- **Generic, Decode, Batched & Verify**: 2B-misaligned `N_HH=3` `9.69e-4 / 2.19e-4` (sabotage `rel_l2=0.1842`); `A_log=dt_bias=40` yields `0` non-finite outputs; 16-head decode `8.01e-4 / 2.05e-4`; batched `b=4` (`slots={3,0,-1,2}`) `8.16e-4 / 2.17e-4` with `sid=-1` poison intact; `verify_dpos` (`stride=4`) `0.0192 ms`, `max_ckpt_err=4.85e-8`, `stride=9` rejected.
- **Wave 8A batched state ops (`nc_gdp_state.cu`)**: `es_nc_gdp_commit_verify_slot` (`verify_*_ptrs[gidx][sid * 8 + t_idx]`), `es_nc_gdp_zero_slot`, and `es_nc_gdp_copy_slot` — `0.0134 ms`, `5.69 TB/s` L2-hot, `max_abs=0` (byte-exact), sabotage negative control + invalid-arg guards + 3x CUDA graph replay.
- **Wave 7B WY prefill (`nc_gdp_wy.cu`)**: `seq=1024, h_v=16` `0.1707 -> 0.1440 ms` (**1.18×**); `seq=1024, h_v=24` `0.2253 -> 0.2083 ms` (**1.08×**); `seq=4096, h_v=24` `1.2178 -> 1.1041 ms` (**1.10×**). Prior Wave 5B baseline: fused Stage 1+2 (`35.56 MiB` scratch), capture-safe `[2][16]` pool (`pinned_by_graph` + retired list), `max_abs=7.69477e-4, rel_l2=6.08435e-4` vs FP64 sequential, partial tails `{37,48,50,67}` pass (`cs_diff=0`). `test_nc_proofs_gdp.cu` **8/8 PASS**, `memcheck` **0 errors**, `0` warnings.

### 2.5 DSA Indexer, MQA & FP8 Sparse Attention (`nc_dsa_indexer.cu`, `nc_dsa_indexer_fp8.cu`, `nc_dsa_attn.cu`, `nc_dsa_attn_mqa.cu`) — Wave 7A Lane 1
- **FP16 Split-KV & TC prefill (`nc_dsa_attn.cu`)**: `dsa_sparse_attn_32h_topk2048_hd128` `0.0171 -> 0.0146 ms` (**1.17×**); `hd256` `0.0277 -> 0.0158 ms` (**1.75×**); `nc_dsa_sparse_attn_tc_prefill_1024_hd256` `0.2476 -> 0.1268 ms` (**135.6 TFLOP/s**). Wave 6A prewarm exports eliminate 1-CTA graph-capture fallback (`max_abs=0, rel_l2=0`, `b1=0.055 ms, b4=0.109 ms`/layer at `24K`).
- **Wave 7A MQA TC Attention (`nc_dsa_attn_mqa.cu`)**:
  - `w7a_mqa_tc_4k_pf_f16_q16_hd256`: `1.2909 ms` (`4991.7 GB/s` L2-hot, `max_abs=4.50e-5, rel_l2=6.43e-5`).
  - `w7a_mqa_tc_4k_pf_fp8_q16_hd256`: `1.8942 ms` (`1727.4 GB/s` L2-hot, `max_abs=1.05e-2, rel_l2=2.45e-2`).
  - `w7a_mqa_tc_dec_24k_f16/fp8`: `0.0158 / 0.0169 ms` (`rel_l2=5.89e-4 / 1.95e-2`); `384k`: `0.0157 / 0.0171 ms` (`rel_l2=1.65e-3 / 1.97e-2`).
- **Wave 7A FP8 Indexer (`nc_dsa_indexer_fp8.cu`)**:
  - `w7a_idx_fp8_4k_pf_rows_hi_tc`: `0.3782 ms` (`bad_pfx=0, bad_hi=0`); `h=16 TC==vec` PASS (`h=17` rejected).
  - `w7a_idx_fp8_24k_recall_roofline`: `0.0348 ms`, `recall@2048=0.9790 (2005/2048)`.
  - `w7a_idx_fp8_384k_recall_roofline`: `0.0744 ms` (`718.6 GB/s`, `recall@2048=0.9868 (2021/2048)`, `prof_idx2` vs FP16 `0.0756 ms` under live load).
- **Graph capture & suite health**: `w7a_fp8_graph_capture_24k_b4` bit-exact (`max_abs=0`). `test_nc_proofs_dsa.cu`: **29/29 PASS**, `71/71` kernels `STACK:0 LOCAL:0` (`nc_dsa_attn.o` 13, `nc_dsa_attn_mqa.o` 18, `nc_dsa_indexer.o` 18, `nc_dsa_indexer_fp8.o` 22), `memcheck` **0 errors**, `0` warnings.
- **FP16 Indexer guards (`nc_dsa_indexer.cu`)**: `N=393,216, topk=2048` `0.0648 ms` (`1,579.1 GB/s`, `87.7%` roof, `match=2048/2048`); `2x32K` batched dpos `0.0391 ms`; `NaN` rows, all-zero/all-`NaN` tie-breaks, `pos=-1`, `sid=-1`, and `kv_cap=0` guards all pass.

### 2.6 `cb=5` `4b`/`6b` EXL3 GEMV, Dense Pair & Prefill GEMM (`nc_gemv_4b6b.cu`, `nc_gemm_4b6b.cu`) — Wave 7B/7C Lane 2
- **Accuracy & safety**: exact `nc_decode_mul24_f32x2`, capture-safe `[2][16]` scratch (`pinned_by_graph` + retired list). `bpw=6` bit-exact (`max_abs=0`), `bpw=4` `max_abs=0.003906`; worst FP64 err across `params.json` shapes `rows={1,2,4,6,8}`: `max_abs=0.01517, rel_l2=0.0002227`. Swapped `suh`, poison overwrite, and `y` canary fire RED. Gate 5 PDL fixed (**15/15 gates PASS**).
- **Suite health**: `test_nc_proofs_gemv_4b6b.cu` **74/74 PASS**, `44/44` kernels `STACK:0 LOCAL:0` (`35` gemv + `9` gemm), `memcheck` **0 errors**, `0` warnings.
- **Wave 7B/7C `nc_gemv_4b6b.cu`**:
  - `Dense_w2_12288x3072_b4`: `r1: 0.0193 -> 0.0133 ms (1.45×, 1427.2 GB/s, 79.3%)`, `r4: 0.0392 -> 0.0192 ms (2.04×, 991.9 GB/s, 55.1%)`, `r6: 0.0640 -> 0.0273 ms (2.34×, 699.9 GB/s, 38.9%)`, `r8: 0.0750 -> 0.0306 ms (2.45×, 625.7 GB/s, 34.8%)`.
  - `Proj_3072x4608_b6`: `1.21–1.58×` (`0.0089 / 0.0113 / 0.0141 / 0.0158 ms`).
  - `LMHead_3072x262k_b6 preFWHT`: `r8 0.6381 -> 0.5323 ms` (**1.20×**).
  - `p5_4k_dual_stream_graph`: `r1/r4/r6 0.0248 / 0.0330 / 0.0422 ms` (**1.04–1.26×**).
- **New `es_nc_gemv_dense_pair_f16`**:
  - `GDP_decay_beta_3072x(24+72)`: `r1=0.0014 ms` (**3.11×**), `r4=0.0021 ms` (**7.32×**), `r6=0.0042 ms` (**3.61×**).
  - `DSA_idx_wkwp_3072x(128+4)`: `r1=0.0017 ms` (**2.66×**), `r4=0.0022 ms` (**7.89×**), `r6=0.0043 ms` (**2.61×**).
- **New `es_nc_gemm_4b6b_prefill_f16`** (`nc_gemm_4b6b.cu`):
  - `PF_w1 R=1024/4096`: `243–366 TFLOPS`; `PF_w2`: `187–280 TFLOPS`; `PF_proj`: `140–266 TFLOPS` (end-to-end vs 6-launch reconstruct+cuBLAS pending live Stage 4).

## 3. Roofline & Shortfall Ranking (`sm_120`, `1,800 GB/s` HBM)

Ranked worst-to-best by `% HBM roof` where measured (`>100%` reflects L2-cached residency below Blackwell L2 capacity):

| Proof / Kernel | Time (ms) | Eff. BW (GB/s) | % HBM Roof | Notes / Primary Shortfall Root Cause |
| --- | ---: | ---: | ---: | --- |
| `bug4_moe_mul24_syncwarp_k3072` | 0.0859 | 3.6 | 0.2% | 0.3 MiB trellis L2-hot; launch/occupancy bottleneck |
| `nc_dsa_kv_append_batched_dpos_f16_roofline` | 0.0014 | 6.5 | 0.4% | 9.2 KiB scatter-append, launch latency floor |
| `nc_moe_mul24_w2_accum_wmma_prefill_r16` | 0.0123 | 41.2 | 2.3% | 0.5 MiB bpw3.5; WMMA + expert-sort launch-bound |
| `bug5_layernorm_bias_inplace_bit_exact` | 0.0039 | 53.8 | 3.0% | 208 KiB L2-hot, 16-CTA launch-bound |
| `nc_moe_mul24_w2_accum_decode_splitk4` | 0.0084 | 56.1 | 3.1% | 0.5 MiB bpw3.5 L2-hot, `split_k=4` atomic FP32 accum |
| `bug3_gemv_mul24_syncwarp_k3072` | 0.0072 | 84.3 | 4.7% | 0.6 MiB trellis L2-hot, launch-bound |
| **`nc_gemv_int8_w32_prefill_64x3072x1024`** | **0.0380** | **101.8** | **5.7%** | Weight re-read per row (no WMMA / smem tiling) |
| `nc_gdp_step_verify_dpos_f16_roofline` | 0.0192 | 192.8 | 10.7% | Sequential `stride=4` verify + 4x SSM checkpoint writes (`max_ckpt_err=4.85e-8`) |
| `nc_wide_res_read_rmsnorm_f16_roofline` | 0.0019 | 208.6 | 11.6% | 368 KiB L2-hot, 16-CTA launch-bound |
| `gdp_step_decode_16h_dk128_dv64_roofline` | 0.0054 | 241.0 | 13.4% | 16 CTAs on 188 SMs, 1.2 MiB state+conv L2-hot |
| `nc_wide_res_write_read_rmsnorm_f16_roofline` | 0.0028 | 286.0 | 15.9% | 768 KiB L2-hot, 16-CTA launch-bound |
| `nc_wide_res_write_f16_roofline` | 0.0021 | 334.4 | 18.6% | 672 KiB L2-hot, 32-CTA launch-bound |
| `Dense_w2_12288x3072_b4` (`r8`, Wave 7B/7C) | 0.0306 | 625.7 | 34.8% | 2.45× vs 0.0750 ms; `r6=0.0273 ms (699.9 GB/s, 38.9%)` |
| `w7a_idx_fp8_384k_recall_roofline` (Wave 7A) | 0.0744 | 718.6 | 39.9% | `recall@2048=0.9868 (2021/2048)`, `prof_idx2` vs FP16 `0.0756 ms` under live load |
| `Dense_w2_12288x3072_b4` (`r4`, Wave 7B/7C) | 0.0192 | 991.9 | 55.1% | 2.04× vs 0.0392 ms |
| `MXFP4_W1_r1024_k10_E512_768x4096` (Wave 7B) | — | 1018.7 | 56.6% | Active-expert W1 prefill; W2 `1.50 ms` (`628 GB/s`) |
| `Dense_w2_12288x3072_b4` (`r1`, Wave 7B/7C) | 0.0133 | 1427.2 | 79.3% | 1.45× vs 0.0193 ms |
| `nc_dsa_indexer_topk_393216_parity_roofline` | 0.0648 | 1579.1 | 87.7% | FP16 indexer (`MAX_CTAS=256`, `float4` gather, 7.13× cum.) |
| `nc_wr_shortcut_r4096_h4096_roofline` (Wave 8A) | 0.2072 | 1457.9 | 81.0% | Fused wide-res write+read+shortcut RMSNorm (`sep=0` on `vec8`) |
| `moe_mxfp4_8exp_3072x1024_w1_roofline` | 0.0079 | 1694.6 | 94.1% | 12.8 MiB weights L2-hot; zero decode regression |
| `w7a_mqa_tc_4k_pf_fp8_q16_hd256` (Wave 7A) | 1.8942 | 1727.4 | 96.0% | L2-hot MQA FP8 prefill (`max_abs=1.05e-2, rel_l2=2.45e-2`) |
| `moe_mxfp4_8exp_1024x3072_w2_roofline` | 0.0070 | 1908.3 | 106.0% | 12.8 MiB weights L2-cached residency |
| `w7a_mqa_tc_4k_pf_f16_q16_hd256` (Wave 7A) | 1.2909 | 4991.7 | 277.3% | L2-hot MQA FP16 prefill (`max_abs=4.50e-5, rel_l2=6.43e-5`) |
| `nc_gdp_state` (`copy`/`zero`/`commit_verify`, Wave 8A) | 0.0134 | 5690.0 | 316.1% | `5.69 TB/s` L2-hot batched `uint4` slot ops (`max_abs=0`) |

## 4. Verified Wave 7 Before vs After Summary

| Kernel / Change | Before | After | Speedup / Delta | Correctness / Safety |
| --- | ---: | ---: | ---: | --- |
| `dsa_sparse_attn_32h_topk2048_hd128` (Wave 7A) | `0.0171 ms` | **`0.0146 ms`** | **1.17×** | `29/29 PASS`, `71/71 STACK:0 LOCAL:0`, `memcheck` 0 errors |
| `dsa_sparse_attn_32h_topk2048_hd256` (Wave 7A) | `0.0277 ms` | **`0.0158 ms`** | **1.75×** | `29/29 PASS`, `71/71 STACK:0 LOCAL:0`, `memcheck` 0 errors |
| `nc_dsa_sparse_attn_tc_prefill_1024_hd256` (Wave 7A) | `0.2476 ms` | **`0.1268 ms`** | **135.6 TFLOP/s** | `29/29 PASS`, `0` warnings |
| `w7a_idx_fp8_384k` (`prof_idx2` vs FP16, live load) | `0.0756 ms` | **`0.0744 ms`** (`718.6 GB/s`) | **recall@2048=0.9868** | `2021/2048`; `24K` `0.0348 ms` (`2005/2048=0.9790`); `b4` graph bit-exact |
| `Dense_w2_12288x3072_b4` (Wave 7B/7C `nc_gemv_4b6b`) | `r1/r4/r6/r8: 0.0193/0.0392/0.0640/0.0750 ms` | **`0.0133/0.0192/0.0273/0.0306 ms`** | **1.45× / 2.04× / 2.34× / 2.45×** | `74/74 PASS`, `44/44 STACK:0 LOCAL:0`, 15/15 gates, `memcheck` 0 errors |
| `Proj_3072x4608_b6` (Wave 7B/7C `nc_gemv_4b6b`) | baseline | **`0.0089/0.0113/0.0141/0.0158 ms`** | **1.21–1.58×** | `p5_4k_dual_stream_graph` `r1/r4/r6 0.0248/0.0330/0.0422 ms` (`1.04–1.26×`) |
| `LMHead_3072x262k_b6 preFWHT` `r8` (Wave 7B/7C) | `0.6381 ms` | **`0.5323 ms`** | **1.20×** | `74/74 PASS`, `0` warnings |
| `es_nc_gemv_dense_pair_f16` GDP / DSA (Wave 7B/7C) | separate GEMVs | **GDP `0.0014/0.0021/0.0042 ms`; DSA `0.0017/0.0022/0.0043 ms`** | **3.11–7.32×** / **2.61–7.89×** | `r1/r4/r6`; `74/74 PASS`, `memcheck` 0 errors |
| `es_nc_gemm_4b6b_prefill_f16` (Wave 7B/7C) | 6-launch reconstruct+cuBLAS | **PF_w1 `243–366`, PF_w2 `187–280`, PF_proj `140–266` TFLOPS** | E2E live Stage 4 pending | `R=1024/4096`; `74/74 PASS`, `44/44 STACK:0 LOCAL:0` |
| MXFP4 MoE W2 (`r=1024, k=10, E=512`, Wave 7B) | `1.81 ms` (`515 GB/s`) | **`1.50 ms`** (`628 GB/s`) | **1.21×** (W1+W2 `2.77->2.43 ms`, **-12.1%**) | `r=4096`: `3.96->3.62 ms` (**-8.8%**); `r=512,k=2,E=8` W2 `0.0485->0.0424 ms` (**1.14×**) |
| `nc_gdp_wy.cu` (`1024/16`, `1024/24`, `4096/24`, Wave 7B) | `0.1707 / 0.2253 / 1.2178 ms` | **`0.1440 / 0.2083 / 1.1041 ms`** | **1.18× / 1.08× / 1.10×** | `8/8 PASS`, `25/25 STACK:0 LOCAL:0`, `memcheck` 0 errors |
| `es_nc_gdp_{commit_verify,zero,copy}_slot` (Wave 8A) | host-loop D2D copies | **`0.0134 ms`** (`5.69 TB/s` L2-hot) | graph-safe batched | `max_abs=0`, guards + sabotage + 3x graph replay |
| `es_nc_wide_res_write_read_shortcut_rmsnorm_f16` (Wave 8A) | separate read + write+read | **`0.2072 ms`** (`1,457.9 GB/s`, `81.0%` roof) | `r4096` fused | `sep=0` on `vec8`, guards + sabotage + 3x graph replay |

> Note: End-to-end `es_nc_gemm_4b6b_prefill_f16` vs 6-launch reconstruct+cuBLAS comparison is pending live Stage 4 verification.
