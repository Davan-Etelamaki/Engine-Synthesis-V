# sm_87 (Jetson Orin Nano) — research baseline for R-2

Date: 2026-12-09 (~23:20 Eastern). Author: @Researcher. Status: research input for
R-2 (task:15538595-3dce-41c7-8136-79fcebeea92d). Build-matrix edits belong to
@Lead Engineer; the published doc row belongs to @Documentation Specialist —
this file is the measured-evidence base both draw on, not a competing copy.
Ledger home: `research/REQUIREMENTS-LAUNCH-20261209.md` row R-2.

## Measured today (tree at `a293e7d`, same facts at `8da0e1b`)

- `Makefile:4` — `CUDA_ARCH ?=` auto-detects via `nvidia-smi --query-gpu=compute_cap`,
  falling back to **`sm_89`** when no GPU/queried cap. No `sm_87` anywhere.
- `Makefile:5` — `CUDA_GENCODE := $(foreach arch,$(CUDA_ARCH),-gencode arch=compute_XX,code=sm_XX)`;
  the list is parameterized, so adding an arch is one token.
- `build-cuda-all` publishes only **`sm_89 sm_120`** (Makefile:22–23). `cuobjdump`
  fatbin verification per R-2 acceptance.
- Tree-wide grep `sm_87|compute_87|jetson|orin`: zero matches in `src/`, `kernels/`,
  `Makefile`, `scripts/`, `docs` surfaces (matches only in numeric-looking noise).
- Kernel guards (Blackwell-only fast paths) — `#if __CUDA_ARCH__ >= 1200 &&
  __CUDA_ARCH_FAMILY_SPECIFIC__` in `kernels/cuda/es_gemv.cu:11`,
  `es_kv_ops.cu:10`, `es_nvfp4_sealkv.cu:10/35`. `es_gemv.cu` has an `#else`
  branch (:19–:32), i.e. a non-Blackwell path exists in source; NVFP4 seal-KV and
  the Blackwell GEMV/KV fast paths compile out below sm_120.
- Config already exposes the affected features as knobs: `nvfp4_online`,
  `sealkv_enabled` (served in `/v1/models` metadata, `http.v:1094`). No
  capability-based gating found — gating today is operator configuration.

## Platform facts (Orin Nano, sm_87 = Ampere, verify before publishing)

- Ampere-class tensor cores: fp16 + tf32 mma; **bf16 mma present on sm_80+** but
  **no FP8** (that is Ada sm_89+/Hopper). Any FP8/NVFP4 path is compile-guarded
  above and additionally unsupported at runtime — fallbacks must be the tested
  default, not an accident.
- Unified LPDDR5 (8 GB on Nano), low clocks vs RTX parts: register spills and
  occupancy regressions are plausible when SASS is rebuilt for sm_87; R-2 says
  investigate-not-guess — measure with `cuobjdump -res-usage` against sm_89 output.
- No Orin node exists in the estate tonight: on-device burn-in is an explicitly
  dated follow-up (R-2 ruling), artifact + docs only.

## Minimal tonight-cut (consistent with R-2)

1. `CUDA_ARCH` default stays; `build-cuda-all` gains `sm_87` token.
2. Fatbin proof per artifact (`cuobjdump --list-elf` shows `compute_87` SASS).
3. Runtime gate: refuse `nvfp4_online`/`sealkv_enabled` on `major<12` with a
   truthful log line instead of silently mis-serving (one check at init).
4. Doc row: which features vanish on sm_87 (NVFP4 seal-KV, Blackwell GEMV path,
   any FP8), with the register/occupancy deltas measured in step 2's artifacts.

Everything beyond that (flash-attn availability matrix, deep-stream tuning) is
post-launch and should be logged, not silently dropped.
