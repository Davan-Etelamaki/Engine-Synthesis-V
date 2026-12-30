---
id: ADR-0001
type: deletion
title: Replace hand-maintained duplicate C link stubs with pure-V generator tools/gen_stubs
status: Proposed
supersedes: none
superseded_by: none
owner: Kernel-HAL-Lead
approver: Arch-Owner
decision_date: 2026-12-28
effective_date: 2026-12-28
review_cadence: 90d
expires_on: none
validated_against_standard_version: 1.0.1
affected_rules:
  - GEN-GOV-01
  - HAL-ABI-01
  - MOD-NS-01
affected_gates:
  - scripts/gates/cuda/kernel_include_boundary_gate.sh
  - scripts/check_compliance.sh
asr_links:
  - ASR-HAL-ABI-ISOLATION
debt_ids:
  - DEBT-HAL-003
  - DEBT-NS-010
decision_scores: "parity=5,maintenance=5,rollback=5,risk=1"
invalidation_triggers:
  - "tools/gen_stubs --check-parity reports any missing or mismatched es_* symbol"
  - "Any non-CUDA or ORIN_EMBED_ONLY build fails to link generated C11 units"
  - "Provenance manifest output SHA-256 drifts from generated C11 files"
---

# ADR-0001: Replace Hand-Maintained Duplicate C Link Stubs with `tools/gen_stubs`

## Classification (`GOV-BSL-02`)
- **Artifact class:** `duplicate` / `generated` replacement candidate (17 hand-maintained C link-fallback files relocated under `kernels/cuda/stubs/llm/` (9 files, 4,762 raw lines current; 4,756 at `0c555c1`) and `kernels/cuda/stubs/host/` (8 files, 6,193 raw lines current; 6,185 at `0c555c1`), totaling 10,955 raw lines current; zero runtime CUDA kernels or proof tests removed).
- **Debt status:** `DEBT-HAL-003` (duplicate manual C fallbacks) remains `OPEN`; `DEBT-NS-010` (flat `kernels/cuda/` file-count overrun) is `CLOSED` solely because the 17 files moved out of flat `kernels/cuda/` into `kernels/cuda/stubs/{llm,host}/`, **not** because they were deleted.

## Implementation Status (`2026-12-29`, `HEAD=8a80cfb` + dirty tree)
- **NOT YET IMPLEMENTED (remains `Proposed` / in-progress).**
- All 17 hand-maintained C stubs remain in the repository: 9 files in `kernels/cuda/stubs/llm/*.c` and 8 files in `kernels/cuda/stubs/host/*.c`.
- `Makefile:66` still links the 9 `kernels/cuda/stubs/llm/*.c` files into `C_EXTRA_OBJS` when `ORIN_EMBED_ONLY=1`.
- `Makefile:639` (`check-c`) still syntax-checks `kernels/cuda/stubs/*/*.c` (all 17 files).
- `tools/gen_stubs/main.v` (`v1.1.0`) exists and implements `--emit` and `--check-parity` (with unit tests in `tools/gen_stubs/gen_stubs_test.v`), but it is **not compiled** (`tools/gen_stubs/gen_stubs` binary absent) and **not wired** into `Makefile` or CI gates.
- `docs/architecture/generated_stubs.manifest` is **not yet generated** (absent on disk).
- `es_stub_drift` reported by `scripts/check_compliance.sh:889` (implemented at `scripts/lib/gate_helpers/compliance_scorecard_scan.sh:1206`) is currently a lexical scan only and does not invoke `tools/gen_stubs --check-parity`.

## Context & Problem
Maintaining 17 manual C fallback files duplicating 500+ `es_*` prototypes across `kernels/include/es_kernels/*.h` causes signature drift (e.g., `es_vision_*` and `es_graph_*` previously carried raw `void*` handle parameters while split headers migrated to opaque `es_stream_t`, `es_graph_t`, `es_graph_node_t`, and `es_graph_switch_handle_t`).

## Decision
Introduce a pure-V deterministic generator and parity checker at `tools/gen_stubs/main.v` supporting:
1. `--emit`: parses all non-`types.h` headers under `kernels/include/es_kernels/`, emits deterministic C11 fallback units (`es_gen_<header>.c`), and writes a `GEN-GOV-01` SHA-256 provenance manifest (`path | owner | generator_src | generator_version | input_hash | output_hash`).
2. `--check-parity`: verifies every `es_*` prototype declared in `kernels/include/es_kernels/*.h` has matching return type and parameter count in the target directory.

During the `PHASE-5A-1` transition, all 17 existing files remain relocated in `kernels/cuda/stubs/{llm,host}/` with updated split-header `#include` lines and opaque handle signatures so non-CUDA and `ORIN_EMBED_ONLY=1` builds remain link-compatible. Physical deletion of the hand-maintained files occurs only after the integrator compiles `tools/gen_stubs`, verifies `check-parity` GREEN, wires `Makefile` `C_EXTRA_OBJS` to the generated output, and promotes this ADR from `Proposed` to `Accepted`.

## Parity Proof & Remaining Callers
- **Split-header migration:** hand-maintained stubs live under `kernels/cuda/stubs/{llm,host}/` and are linked/syntax-checked as noted above.
- **Opaque handle parity:** handle/stream parameters in headers, `.cu` definitions, `stubs/{llm,host}/`, and `tests/cuda/` local declarations target opaque `es_stream_t`, `es_event_t`, `es_graph_t`, `es_graph_node_t`, and `es_graph_switch_handle_t`.
- **Outstanding build-step verification (not yet completed):** compile `tools/gen_stubs/main.v`, execute `gen_stubs --check-parity --headers-dir=kernels/include/es_kernels --stubs-dir=kernels/cuda/stubs`, wire `gen_stubs` into `Makefile` (replacing the `Makefile:66` hand-stub `C_EXTRA_OBJS` link and complementing the lexical `es_stub_drift` check in `scripts/check_compliance.sh:889`), generate `docs/architecture/generated_stubs.manifest`, remove the 17 superseded manual stub files, and only then promote this ADR from `Proposed` to `Accepted` and close `DEBT-HAL-003`.

## Regeneration & Rollback Command
- **Regenerate:** `gen_stubs --emit --headers-dir=kernels/include/es_kernels --out-dir=kernels/cuda/stubs/generated --manifest=docs/architecture/generated_stubs.manifest`
- **Verify parity:** `gen_stubs --check-parity --headers-dir=kernels/include/es_kernels --stubs-dir=kernels/cuda/stubs`
- **Rollback:** restore the relocated `kernels/cuda/stubs/{llm,host}/*.c` files from VCS history and revert the `Makefile` `C_EXTRA_OBJS` stanza to point at `kernels/cuda/stubs/llm/*.c`.
