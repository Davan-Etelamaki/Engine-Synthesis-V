# Testing, Mathematical Proofs, and Zero-Stub Contract

Binding contract for `engine-synthesis-v` (enforced by `scripts/check_gpu_contracts.sh` Gates 1–26 at `make build`).

## 1. Real Model Dimensions & Shapes
- Validate kernels, FFI wrappers, and end-to-end paths at actual deployed model dimensions, head counts, quantization layouts, and dtypes (e.g., BF16 vs FP16, `int8_w32`, real config headers such as `mistral5_params`).
- Toy shapes (e.g., `d_k=16` or synthetic-only configs) may supplement debugging but never satisfy parity, coverage, or readiness claims.

## 2. Dirty-Buffer Poison & OOB Canaries (Law 33)
- Pre-fill mutable/cached output and scratch buffers with NaN or non-zero sentinel poison before launch.
- Assert the poison actually landed before executing the kernel under test.
- Guard buffer boundaries with out-of-bounds canary sentinels and verify every canary remains intact post-launch.
- Reject any consumer that reads uninitialized cached storage or fails to clamp counts/indices at the kernel boundary.

## 3. Analytical Deviation-Bounded Mathematical Proofs
Every kernel and math routine must document and verify:
- **Exact invariants**: algebraic, shape, layout, conservation, monotonicity, or boundary properties the routine guarantees.
- **Worst-case error/deviation bounds**: explicit upper bounds (`ULP`, `rel_l2`, `max_abs`) against a double/FP64 or exact reference, checked on real shapes.
- **Edge & adversarial domains**: outliers, denormals/zero/empty inputs, cancellation regimes, max sequence length (`393,216`), and batch sizes `1..6`.
- **Roofline & performance shortfalls**: bytes moved vs HBM/compute roof, barrier/register/spill count (verified via `scripts/check_kernel_spills.sh` with `STACK == 0` on hot kernels), and concrete root cause for any remaining gap to the roof.

## 4. Positive Controls & Sabotage Proofs (Laws 5, 7b, 21)
- Every static gate, test harness, and zero-emitting check must include a positive control (asserting non-empty scan/input) and a negative sabotage proof demonstrating it fires RED on the defect class it guards.
- `scripts/check_gpu_contracts.sh --self-test` verifies clean positive controls and sabotaged negative controls for Gates 1–26.

## 5. Cross-Layer Differential & State-Machine Transition Proofs
Isolated kernel proofs and pre-seeded state checks miss host-side tokenization divergence and multi-step KV lifecycle desync (the root causes of the two live `:8888` failures). Every model stack must additionally satisfy:
- **Differential tokenizer proof**: test the real model artifact (`tekken.json` / `tokenizer.json`) `config.pattern` and direct byte-rank BPE equality against a Python `regex` reference across multi-digit hex (`0x04a7780b`, `0x3c6ef362`, `0x17156075`), plain words (`hello`, `verbatim`, `string`), code, Unicode, special-token injection (`allow_special: false`), and Qwen single-digit non-regression.
- **Multi-step state-machine transition proof**: verify the speculative/MTP KV lifecycle invariant `mtp_dsa_kv_lens[sid] == dsa_kv_lens[sid] - 1` across real transitions rather than pre-seeded state alone: `prefill -> decode step 1`, `0-draft decode -> decode`, `<=8-row verify accept/reject + hole-jump guard`, and `>8-row replay full/partial accept`.
- **Cross-parameter boundary checks**: exercise `max_slots < max_verify_stride` (`6 < 8` -> `meta_cap >= 8`), non-default config dimensions (`h_idx=16`), and forbid silent invariant-mismatch skips.

## 6. Live End-to-End Verification
Before claiming runtime readiness, verify on live server traffic (`scripts/e2e_verify.sh` + targeted probes):
- **Vision**: real RGB PNG inputs decoded and processed end-to-end.
- **Tool calls**: 4/4 pass across both streaming and non-streaming requests, including non-string arguments.
- **Decoding stability**: zero thinking loops; CUDA-graphed decode verified with `temperature > 0`.
- **KV capacity & admin**: full `6 × 393,216 = 2,359,296` KV allocation and `/admin/reallocate` returning HTTP `200`.
- **Health counters**: `/health` reports `wiring_alarms_total: 0` and `/metrics` reports `es_faulted_jobs_total == 0` (`faulted_jobs: 0`).

## 7. Zero Silent Failures, Dead Code, or Stubs
- No silent error swallowing (`_ = cuda.*`, `_ = nc_linear_proj(...)`).
- No silent no-op on nil required weights (`return 0` when required weight pointer is `nil`).
- No discarded computed outputs (e.g., `idx_topk_buf` must be produced and consumed by distinct `cuda.*` calls).
- No dead `__global__` kernels or dead `__device__` helpers.
- Zero stubs/placeholders in production source (`kernels/cuda/`, `src/`, excluding tests): no `TODO`, `FIXME`, `HACK`, `STUB`, `NotImplementedException`, `not implemented`, or `unimplemented` in executable code.

## 8. Static Gate Reference (`scripts/check_gpu_contracts.sh`)

| Gate | Requirement |
| --- | --- |
| 1 | BF16/FP16 FFI dtype isolation in `src/model/dflash_drafter.v` |
| 2 | Checkpoint weight-binding completeness (`validate_manifest_bindings` and conv weights) |
| 3 | Buffer-capacity & bidirectional conv size invariants (`tap_cap_rows`, `conv_dyn_buf`) |
| 4 | End-to-end GPU proof existence & reference check (`tests/cuda/draft/test_dflash2_e2e_gpu.cu`) |
| 5 | Static PDL wait completeness (`es_pdl_wait` / `cudaGridDependencySynchronize`) |
| 6 | Static PDL trigger safety (guarded, `__syncthreads()`, no `__device__`/post-trigger use) |
| 7 | Static PDL mutable-buffer `__ldg()` coherency |
| 8 | Zero dead `__global__` CUDA kernels |
| 9 | 100% GPU test coverage of model-invoked CUDA kernels |
| 10 | Zero dead `__device__` CUDA helpers |
| 11 | No silent CUDA / `nc_linear_proj` error swallowing in `src/model/nemochonk_*.v` |
| 12 | No silent nil no-op in `nc_linear_proj` & `validate_nemochonk_weights` call |
| 13 | Real config assertions (`mistral5_params`, `int8_w32`) & `idx_topk_buf` consumption |
| 14 | Zero stub/placeholder markers in production `kernels/cuda/` and `src/` (tests excluded) |
| 15 | Repository layout, banned filenames, and top-5-line test/proof docblocks (`docs/REPO_LAYOUT.md`) |
| 16 | Full-stack differential tokenizer & MTP lifecycle proof wiring + zero-new-monolith >1500 LOC ratchet |
| 17 | Whole-repo multi-stream CUDA `__device__` globals & `ws_ptrs` isolation |
| 18 | Whole-repo GPU-scope `__threadfence()` before GPU-scope atomics |
| 19 | Parallel/atomic/zero-bypass Makefile (`MAKEFLAGS -j`, `xargs -P`, `.tmp+mv`) |
| 20 | Whole-repo resizable CUDA scratch pins & retires graph-captured pointers |
| 21 | Whole-repo V `cuda.free_device()` guarded by graph invalidation |
| 22 | Independent oracle & anti-circular-test guard |
| 23 | Host static per-device CUDA/cuBLAS handle/desc/plan cache guard |
| 24 | Zero silent swallows & canonical `[THINK]`/`<think>` dialect guard |
| 25 | Zero fabricated/shortcut/deceptive diffusion GPU pipelines, runtime wiring/ptr-identity/git-sha invariants & 13/13 GPU-vs-CPU parity tests |
| 26 | Solution hardening (CUDA ISA/occupancy, security/SSRF/injection/traversal, no synthetic fallback/swallowed errors/media stubs, REV-PERF-1..3 perf/concurrency) |

Companion build/verify scripts: `scripts/check_kernel_spills.sh` (binary `STACK == 0` & PDL prefetch), `scripts/check_zero_unwired.sh` (unwired symbol ratchet), `scripts/e2e_verify.sh` (live HTTP/metrics verification).
Domain proof reports & roofline shortfall analysis: [`docs/NEMOCHONK_MATH_PROOFS.md`](NEMOCHONK_MATH_PROOFS.md), [`docs/QWEN4_MATH_PROOFS.md`](QWEN4_MATH_PROOFS.md).

Run without building:
```bash
bash scripts/check_gpu_contracts.sh --self-test
bash scripts/check_gpu_contracts.sh
```
