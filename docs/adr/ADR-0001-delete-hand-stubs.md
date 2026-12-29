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
- **Artifact class:** `duplicate` / `generated` replacement candidate (17 hand-maintained C link-fallback files currently relocated under `kernels/cuda/stubs/llm/` (9 files, 4,756 raw lines) and `kernels/cuda/stubs/host/` (8 files, 6,185 raw lines); zero runtime CUDA kernels or proof tests removed).
- **Debt retired:** `DEBT-HAL-003` (duplicate manual C fallbacks), `DEBT-NS-010` (flat `kernels/cuda/` file-count overrun).

## Context & Problem
Maintaining 17 manual C fallback files duplicating 500+ `es_*` prototypes across `kernels/include/es_kernels/*.h` causes signature drift (e.g., `es_vision_*` and `es_graph_*` previously carried raw `void*` handle parameters while split headers migrated to opaque `es_stream_t`, `es_graph_t`, `es_graph_node_t`, and `es_graph_switch_handle_t`).

## Decision
Introduce a pure-V deterministic generator and parity checker at `tools/gen_stubs/main.v` supporting:
1. `--emit`: parses all non-`types.h` headers under `kernels/include/es_kernels/`, emits deterministic C11 fallback units (`es_gen_<header>.c`), and writes a `GEN-GOV-01` SHA-256 provenance manifest (`path | owner | generator_src | generator_version | input_hash | output_hash`).
2. `--check-parity`: verifies every `es_*` prototype declared in `kernels/include/es_kernels/*.h` has matching return type and parameter count in the target directory.

During the `PHASE-5A-1` transition, all 17 existing files remain relocated in `kernels/cuda/stubs/{llm,host}/` with updated split-header `#include` lines and opaque handle signatures so non-CUDA and `ORIN_EMBED_ONLY=1` builds remain link-compatible. Physical deletion of the hand-maintained files occurs only after the integrator compiles `tools/gen_stubs`, verifies `check-parity` GREEN, wires `Makefile` `C_EXTRA_OBJS` to the generated output, and promotes this ADR from `Proposed` to `Accepted`.

## Parity Proof & Remaining Callers
- **Zero remaining umbrella callers in `kernels/`, `tests/cuda/`, or `tools/micro/`:** all files include only minimal split `es_kernels/*.h` headers.
- **Opaque handle parity:** all handle/stream parameters in headers, `.cu` definitions, `stubs/{llm,host}/`, and `tests/cuda/` local declarations use opaque `es_stream_t`, `es_event_t`, `es_graph_t`, `es_graph_node_t`, and `es_graph_switch_handle_t`.
- **Outstanding build-step verification (post-`PHASE-5A-1` integration):** compile `tools/gen_stubs/main.v`, execute `gen_stubs --check-parity --headers-dir=kernels/include/es_kernels --stubs-dir=kernels/cuda/stubs`, confirm `es_stub_drift: 0` in `scripts/check_compliance.sh`, then emit generated files with provenance manifest and remove the superseded manual copies.

## Regeneration & Rollback Command
- **Regenerate:** `gen_stubs --emit --headers-dir=kernels/include/es_kernels --out-dir=kernels/cuda/stubs/generated --manifest=docs/architecture/generated_stubs.manifest`
- **Verify parity:** `gen_stubs --check-parity --headers-dir=kernels/include/es_kernels --stubs-dir=kernels/cuda/stubs`
- **Rollback:** restore the relocated `kernels/cuda/stubs/{llm,host}/*.c` files from VCS history and revert the `Makefile` `C_EXTRA_OBJS` stanza to point at `kernels/cuda/stubs/llm/*.c`.
