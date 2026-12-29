# Repository Layout & Naming Contract

Binding layout contract for `engine-synthesis-v` (enforced by `scripts/check_gpu_contracts.sh` Gate 15 at `make build`). Companion testing/proof rules live in [`docs/TESTING_AND_PROOFS.md`](TESTING_AND_PROOFS.md).

## 1. Canonical Directory Hierarchy

```text
kernels/cuda/
  common/       Shared device headers & utilities
  draft/        Speculative / DFlash draft kernels
  eg2/          EG2 kernels
  gdn/          Gated DeltaNet kernels
  gemv/         GEMV / EXL3 matvec & prefill kernels
  gr_mix/       GR-mix kernels
  kv/           KV cache & paged attention kernels
  moe/          MoE routing & expert kernels
  nemochonk/    Nemochonk architecture kernels
  ops/          General elementwise, norm, sampling & RoPE ops
  ple/          PLE kernels
  es_*_stub.c   C FFI bridge stubs

src/
  <package>/    V modules (cognition, config, contracts, cuda, diffusion, draft, kv,
                loader, media, model, multimodal, planner, recovery, scheduler,
                server, storage, substrate, tokenizer, truth, weight_reader)
                plus domain-named *_test.v / *_gpu_test.v files
  main.v        Server entrypoint

tests/cuda/
  common/       Shared test headers ONLY:
                  test_common.cuh
                  exl3_ref.cuh
                  nc_proof_common.cuh
  nemochonk/    Nemochonk kernel, config & math proof tests
  diffusion/    Diffusion, UNet & DiT CUDA tests
  vision/       Vision / multimodal CUDA tests
  gdn/          Gated DeltaNet & GR-mix CUDA tests
  kv/           KV cache, SealKV & attention CUDA tests
  moe/          MoE routing & expert CUDA tests
  gemv/         GEMV, EXL3 & quantization CUDA tests
  draft/        Drafting / speculative decode CUDA tests
  ops/          Elementwise, norm, sampling & general op CUDA tests

docs/           Short, human-readable engineering contracts & proof docs
scripts/        Mechanical gates, ratchets & verification helpers
  gates/        Modular static contract & hardening gate scripts
```

**Root-cleanliness rule:** Zero loose `test_*.cu` or `*.cuh` files are permitted directly under `tests/cuda/`. Every CUDA test belongs in `tests/cuda/<domain>/`; every shared test header belongs in `tests/cuda/common/`.

## 2. Banned Filename Patterns (`src/` and `tests/`)

Name files after the **domain, kernel, or invariant** they implement or verify — never after transient execution batches or grab-bag sweeps. The following glob patterns are banned under `src/` and `tests/`:

- `*wave[0-9]*`
- `*wave_nc*`
- `*wave_e[0-9]*`
- `*proof_audit*`
- `*_audit_proofs*`
- `*_full_coverage*`
- `test_hotpath_*_coverage*`

Prefer specific, durable names such as `tests/cuda/kv/test_sealkv_paged_tc_prefill.cu` or `src/integration/kv_radix_pagetable_test.v`.

## 3. Mandatory Header Docblock (Test & Proof Files)

Every test and proof file (`*_test.v`, `*_gpu_test.v`, `*.cu`, `*.cuh`) must start with a concise header docblock (`//` or `/*`) within the **top 5 lines** stating:

1. **Scope:** Subsystem or domain covered.
2. **Targets:** Specific kernels, FFI wrappers, or functions exercised.
3. **Invariants & Bounds:** Mathematical invariants, error bounds (`ULP` / `rel_l2` / `max_abs`), and Law 33 poison/canary checks.
4. **Roofline Formula:** Bytes/FLOPs roofline or latency/spill bound where applicable.

Example:

```cuda
// Scope: KV cache SealKV paged tensor-core prefill verification.
// Targets: sealkv_paged_tc_prefill_f16 (kernels/cuda/kv/).
// Bounds: max_abs <= 1e-3, rel_l2 <= 1e-4 vs FP64 ref; NaN poison + OOB canaries.
// Roofline: bytes = 2*(Q + K_page + V_page + O)*elem_size; STACK == 0.
```

## 4. Mechanical Enforcement (Gate 15)

`scripts/check_gpu_contracts.sh` **Gate 15** enforces this contract at `make build` (with `--self-test` positive controls and sabotage proofs for every rule):

- No loose `test_*.cu` or `*.cuh` files at `tests/cuda/` root.
- No files matching the banned patterns under `src/` or `tests/`.
- Every test/proof file carries a `//` or `/*` header docblock within its top 5 lines.

Run standalone:

```bash
bash scripts/check_gpu_contracts.sh --self-test
bash scripts/check_gpu_contracts.sh
```

## 5. Per-Round Compliance Scorecard

Run `scripts/check_compliance.sh` every round and report its scorecard output (wraps `scripts/check_gpu_contracts.sh` and tracks banned filenames, loose `tests/cuda/` root files, CUDA/V test docblocks, `es_nc_*`/`es_vision_*`/all `es_*` coverage, 5-pillar proof markers, stub drift, CUDA swallows, and files `> 1500` LOC):

```bash
bash scripts/check_compliance.sh --self-test
bash scripts/check_compliance.sh
bash scripts/check_compliance.sh --strict   # fails if any metric misses target
```
