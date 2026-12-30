# Architecture Baseline Snapshot — `engine-synthesis-v`

Generated commit-stamped read-only measurement snapshot referenced by `docs/ARCHITECTURE_STANDARD.md` (`GLOBAL-ARCH-STD v1.0.0`, §0.7). Do not hand-edit metrics — regenerate from a clean/recorded revision.

## 1. Provenance & Pinned Toolchain Table

| Field | Value |
|---|---|
| `snapshot_state` | `PRE_COMMIT_DIRTY_TREE` (historical tables below from `0c555c18...`; post-refactor path notes updated `2026-12-29` against `HEAD=8a80cfb` dirty tree — MUST be fully regenerated cleanly on the first post-commit `PHASE-0` run before `GOV-BSL-01` tamper locking begins) |
| `commit_sha` | `0c555c18f4af1b6fbc9a88b8a26b94b3e9561abfd51499e0c8a41e94be97b9b7` (historical tables); current `HEAD` = `8a80cfb9e4bd6ff0bb00387ff03c0e5dafedd2021c26c0780f1e67fcaa3ddb21` (dirty working tree, pending commit) |
| `dirty_paths_count` | `28` (historical `0c555c18...` snapshot; dirty tree as of `2026-12-29`, pending commit) |
| `generated_at_utc` | `2026-12-28T17:02:26Z` (historical tables); path/status annotations synced `2026-12-29` |
| `v_toolchain` | `V 0.5.3 c2dc79d` (`v version`) |
| `nvcc_toolchain` | `Build cuda_13.5.r13.5/compiler.39514324_0` (`/usr/local/cuda/bin/nvcc --version \| tail -n 1`; not on default `PATH`) |
| `clang_toolchain` | `clang version 23.1.8` (`clang --version \| head -n 1`) |
| `docs_restrictions` | None in `check_gpu_contracts.sh`, `check_no_monoliths.sh`, `check_compliance.sh`. Only `scripts/gates/release_integrity/review_receipt_gate.sh:238` hashes `docs/`. |

*Repro commands:* `find <dir> -type f ... | sort | tr '\n' '\0' | xargs -0 wc -l`; programmatic `import` edge scan on `src/*/*.v` (excluding `*_test.v`); brace-depth struct field parser on `src/` prod `.v`; `grep -rn` scans listed per section below.

---

## 2. Top-Level Totals (`raw_lines` via `wc -l`, historical `0c555c18...` baseline with `2026-12-29` path notes)

| Set | Files | Raw LOC | NCSS / Notes |
|---|---:|---:|---|
| `src_prod_v` (`src/**/*.v`, `! *_test.v`) | 484 | 353,444 | NCSS = **326,649** (historical `0c555c18...`) |
| `src_test_v` (`src/**/*_test.v`) | 504 | 255,766 | Historical `0c555c18...`; 4 `*_test.v` remain at `src/` root, `145` top-level in `src/integration/` |
| `kernels_cuda_all` (`*.cu/*.cuh/*.c/*.h`) | 262 | 184,294 | Includes 17 hand stubs relocated to `kernels/cuda/stubs/{llm,host}/` (**10,941**L historical; **10,955**L current: 4,762 llm + 6,193 host) |
| `kernels_cpu_all` | 8 | 3,407 | |
| `kernels_include_all` | 24 | 8,196 | |
| `kernels_all` | 294 | 195,897 | |
| `tests_all` (`tests/**`) | 120 | 90,635 | |
| `tools_all` (`tools/**`) | 281 | 92,386 | Historical `0c555c18...`; includes 5 ELF binaries (`tools/admin-ui/admin.ts` deleted in `aea426c` per `ADR-0002`, migrated to `web/admin/js/*` + `tools/admin-ui/gen_assets.sh`) |
| `scripts_all` (`scripts/**`) | 114 | 65,522 | Includes 10 `scripts/gates/**/*.v` files |
| `web_all` (`web/**`) | 2 | 32,959 | Historical `0c555c18...`; current modular layout: `web/admin.html` = **726**L, `web/admin.js` = **5**L ES-module shim, `web/admin/` = **39** files / **33,064**L (bundled via `tools/admin-ui/gen_assets.sh` into `src/server/admin/admin_assets.v`, 373L) |
| `root_build_files` (`Makefile`, `v.mod`) | 2 | 899 | Historical `Makefile` = **892**, `v.mod` = **7** |

---

## 3. Flat Directories Over `16` Prod Files OR `12,000` Prod LOC (`maxdepth 1`)

### `src/` (9 over ceiling; 11 compliant + root `src` = 5 / 5,118)
- Over: `src/diffusion` (89 / 72,204), `src/server` (80 / 69,022), `src/model` (63 / 47,718), `src/cognition` (36 / 26,269), `src/scheduler` (27 / 15,041), `src/draft` (26 / 17,280), `src/kv` (25 / 19,835), `src/loader` (25 / 19,395), `src/cuda` (22 / 6,587).
- Compliant: `src/storage` (14 / 11,601), `src/tokenizer` (14 / 10,881), `src/multimodal` (12 / 10,829), `src/substrate` (14 / 5,537; removed/migrated to `src/sys`), `src/weight_reader` (7 / 3,924), `src/truth` (6 / 3,615; migrated to `src/integration/truth`), `src/planner` (7 / 2,593), `src/config` (3 / 2,121), `src/recovery` (3 / 1,714), `src/contracts` (5 / 1,085), `src/media` (1 / 1,075).

### Non-`.v` Directories (18 over ceiling, excl. `*_test.*` and `test_*`)
- `kernels/`: `kernels/cuda` (17 / 10,941 — 17 `*stub*.c`), `kernels/cuda/diffusion` (20 / 14,733), `kernels/cuda/gdn` (31 / 20,318), `kernels/cuda/gemv` (41 / 27,951), `kernels/cuda/gr_mix` (19 / 13,783), `kernels/cuda/kv` (33 / 24,214), `kernels/cuda/moe` (29 / 22,587), `kernels/cuda/nemochonk` (27 / 23,354), `kernels/cuda/ops` (23 / 16,188), `kernels/include/es_kernels` (19 / 7,859).
- `scripts/`: `scripts/gates` (47 / 24,651), `scripts/lib` (27 / 16,862).
- `tools/`: `tools` (24 / 26,404), `tools/gate_scan` (18 / 11,470), `tools/solution_graph` (20 / 12,805), `tools/goldens/tap_trace/expected` (46 / 772, fixtures), `tools/goldens/trace_receipt` (34 / 290, fixtures).
- `web/`: `web` (2 / 32,959).

---

## 4. Files Over `1,500` `raw_lines` & Near-Ceiling Watch

- **Code/markup/source (0 active from original 3 after modularization/deletion):** `web/admin.js` (now **5**L ES-module shim; was 25,193L), `web/admin.html` (now **726**L; was 7,766L), and `tools/admin-ui/admin.ts` (**deleted** in `aea426c` per `ADR-0002`, migrated to `web/admin/js/*` + `web/admin/{css,partials}/*` + `tools/admin-ui/gen_assets.sh`; was 4,135L).
- **Non-code data/ELF binaries (7, excluded from code ceiling):** `src/loader/exlr8_vectors/EXPECTED_F32.bin` (34,206), `src/loader/exlr8_vectors/EXPECTED.json` (10,125), `tools/arms_grade` (5,160 ELF), `tools/image_coherence_check` (3,413 ELF), `tools/evidence_db` (3,387 ELF), `tools/gen_vision_fixtures` (2,421 ELF), `tools/boot_pair` (1,794 ELF).
- **Near-ceiling watch (current `2026-12-30` line counts at migrated paths):** `src/kv/core/pagetable.v` (972; was `src/kv/pagetable.v` 1,498), `src/main_cli_env.v` (1,486; was 1,470), `src/scheduler/core/scheduler.v` (1,488; was `src/scheduler/scheduler.v` 1,459), `src/model/qwen4/qwen4_forward.v` (1,468; was `src/model/qwen4_forward.v` 1,457).
- **`tools/admin-ui/`:** `gen_assets.sh` (195L; generates `src/server/admin/admin_assets.v`), `build.sh` (7L retired ADR-0002 stub exiting 1 and directing callers to `./tools/admin-ui/gen_assets.sh`).

---

## 5. Programmatic `src/` Prod Package Edges (historical `0c555c18...`: 72 unique, 0 DFS cycles, **25** non-compliant)

All 25 pre-refactor non-compliant edges below are recorded as historical `0c555c18...` entries (marked `CLOSED` in `debt_register.tsv`). Pre-refactor file paths have been annotated with their migrated or deleted status as of `2026-12-29`:

- **Upward (7):** `config -> cuda` (`src/config/runtime_config.v`), `config -> substrate` (`src/config/runtime_config.v`; `src/substrate/` removed), `model -> scheduler` (migrated to `src/model/qwen4/qwen4_forward.v`), `multimodal -> diffusion` (`src/multimodal/vision_encoder.v`), `recovery -> draft` (`src/recovery/recovery.v`), `weight_reader -> loader` (`src/weight_reader/cli.v`), `weight_reader -> multimodal` (`src/weight_reader/http_bench.v`).
- **Sideways (5):** `draft -> cognition` (migrated to `src/draft/control/drafter_registry.v`), `multimodal -> loader` (`src/multimodal/vision.v`), `recovery -> storage` (`src/recovery/intent_journal.v`), `substrate -> cuda` (`src/substrate/gpu_health.v` **deleted** in `aea426c`; OS/resource guards moved to `src/sys/`), `weight_reader -> substrate` (`src/weight_reader/cli.v`; `src/substrate/` removed).
- **Forbidden skip/leak (3):** `kv -> config` (migrated to `src/kv/core/pagetable.v`), `model -> cognition` (migrated to `src/model/dflash/dflash_drafter.v`, `src/model/qwen4/qwen4_forward.v`), `model -> storage` (migrated to `src/model/cpu/cpu_backend.v`).
- **`truth` in prod (10):** `truth -> {cognition, config, draft, kv, loader, model, scheduler, server, storage, tokenizer}` (migrated out of prod to `src/integration/truth/truth.v` and `src/integration/truth/admin_surface.v`).
- *Historical note:* at `0c555c18...`, `src/config/runtime_config.v` imported `cuda`, `math`, `os`, `strconv`, `substrate`, `sync`.

---

## 6. Key Structural Debt Counters

| Metric | Exact Measured Count | Breakdown / Sample |
|---|---:|---|
| Structs `> 25` fields (`src/` prod) | 100 | `> 40` fields = **54**; `26–40` warning band = **46** (all enumerated/tracked in `debt_register.tsv`) |
| High-method-count receivers (`OBJ-OPS-01`) | 4 audited | `Qwen4ExpModel` **312m / 45f**, `Handler` **222m / 41f / 106 `handle_*`**, `PageTable` **119m / 4f**, `Scheduler` **92m / 10f** |
| Top 12 structs + `Handler` | — | `NemoChonkRuntimeState` 196, `RuntimeConfig` 181, `Qwen4ExpModel` 157, `DFlashDrafter` 136, `LayerRuntimeWeights` 129, `Scheduler` 116, `ModelConfig` 84, `KvRuntimeBuffers` 83, `RankedScanKdTreeArgs` 82, `JobForwardState` 81, `WeightReaderModel` 76, `PageTable` 73 (`Handler` = **61**, migrated to `src/server/http/http.v:433`) |
| Mutable global singletons (`src/` prod) | 35 | `__global` = 0; `const g_*` = 8; `const <lower> = (&\|unsafe{\|sync.\|chan \|new_*(...))` = 35 (`server` 26, `cuda` 2, `cognition` 2, `main.v` 1, `media` 1, `model` 1, `multimodal` 1, `tokenizer` 1) |
| `thread_local`/`__thread`/`pthread_key_t` | 0 | 14 grep hits across `src/`+`kernels/` are all comments asserting zero use |
| `os.getenv` (`src/` prod) | 106 | `main*.v` 13; `config` 5; other 88 (`model` 27, `server` 25, `multimodal` 16, `substrate` 8, `scheduler` 6, `loader` 2, `truth` 1, `storage` 1, `diffusion` 1, `cognition` 1) |
| `fn C.*` outside `src/cuda/` | 156 prod (172 all) | `storage` 31, `loader` 29, `multimodal` 19, `server` 16, `diffusion` 13, `model` 10, `kv` 10, `substrate` 9, `scheduler` 5, `recovery` 4, `planner` 4, `config` 3, `media` 2, `main_bootstrap.v` 1 |
| `es_kernels.h` in `src/cuda/*.v` | 17 / 22 | Historical `0c555c18...`: 17 prod `.v` files (`src/cuda/` now has **12** non-test `.v` files) |
| `void* stream` in `kernels/include/` | 29 exact | 35 incl. `const void* stream` / `void* *stream*`; `kernels/include/es_kernels/types.h:12` defines `typedef void* es_stream_t;` |
| Duplicate `*stub*.c` in `kernels/cuda/stubs/` | 17 files / 10,955 LOC | Relocated (not deleted) from flat `kernels/cuda/` to `kernels/cuda/stubs/llm/` (9 files, 4,762L; linked at `Makefile:66` when `ORIN_EMBED_ONLY=1`) and `kernels/cuda/stubs/host/` (8 files, 6,193L); historical total was 10,941L. `tools/gen_stubs/main.v` is unwired and `docs/architecture/generated_stubs.manifest` is not yet generated. |
| Raw `cuda.*alloc/free` (`model`+`diffusion`) | 1,343 device | `malloc_device` 330, `free_device` 1,013; pinned host 36/71; mapped host 3/5 |
| `#flag` directives in L0 | 0 | `contracts`, `config`, `media`, `tokenizer` |
| `.tap_dir`/`.prof` (`src/model/` prod) | 181 lines | Inline profiler/tap hooks |
| `cancel_check`/`progress_cb` (`src/diffusion/`) | 76 lines | Request-scoped ctx lift target |
| `match *.arch` / `arch ==` (`diffusion`+`server`) | 71 lines | Regex approx; replace with behavior-carrying registry |

---

## 7. Complete 54-File `src/` Root Disposition (`PHASE-1`: `54 - 49 - 1 = 4` `main*.v`, `0` tests)

| Disposition | Count | Files |
|---|---:|---|
| Keep at `src/` root (`MAIN`) | 4 | `main.v` (1300L), `main_bootstrap.v` (1259L), `main_cli_env.v` (1470L), `main_contracts_cli.v` (188L) |
| Move offline CLI out of `src/` root | 1 | `main_kernel_selftest_cli.v` (901L) |
| Single-pkg `*_test.v` -> owning pkg | 4 | `main_kernel_selftest_cli_gpu_test.v` -> `src/cuda/`; `proof_kv_gdsf_kvlinc_test.v` -> `src/kv/`; `proof_margin_qualify_telemetry_test.v` -> `src/cognition/`; `truth_conformance_test.v` -> `src/truth/` (moves with `truth` -> `src/integration/`) |
| No-local-import `*_test.v` -> `src/integration/` | 1 | `cli_docs_contract_test.v` |
| Multi-pkg `*_test.v` -> `src/integration/` | 44 | `burst_coalesce_test.v`, `cognition_tokenizer_cli_coverage_test.v`, `config_knobs_test.v`, `dflash_quant_gate_trim_test.v`, `draft_replay_bandit_sticky_test.v`, `draft_replay_test.v`, `host_fastpath_test.v`, `infra_runtime_test.v`, `infra_telemetry_security_test.v`, `kv_radix_pagetable_test.v`, `kv_radix_tier_consensus_test.v`, `main_bootstrap_auth_gate_test.v`, `main_contracts_cli_test.v`, `main_modes_test.v`, `math_proofs_engine_test.v`, `nemochonk_config_tokenizer_test.v`, `perf_regression_test.v`, `proof_bpe_grammar_trie_test.v`, `proof_bpe_simd_holdback_test.v`, `proof_cognition_draft_test.v`, `proof_cognition_grammar_store_test.v`, `proof_cross_component_contracts_test.v`, `proof_csr_ple_value_index_test.v`, `proof_dflash2_batch_spec_test.v`, `proof_hier_kv_recgen_test.v`, `proof_kv_storage_config_test.v`, `proof_kv_tier_composition_test.v`, `proof_ledger_parser_splade_test.v`, `proof_linucb_cohort_ctrl_test.v`, `proof_live_wiring_zero_dead_code_test.v`, `proof_loader_vision_substrate_test.v`, `proof_loop_bidir_swa_test.v`, `proof_math_invariants_test.v`, `proof_p0_runtime_invariants_test.v`, `proof_sched_riccati_mtp_test.v`, `proof_scheduler_server_test.v`, `proof_server_composition_test.v`, `proof_substrate_preload_test.v`, `proof_vmm_sparse_rejection_test.v`, `proof_vmm_tx_shm_trigger_test.v`, `sched_torture_ta_test.v`, `server_api_test.v`, `server_protocol_security_test.v`, `unmodified_defaults_contract_test.v` |

> **Post-refactor `PHASE-1` integration note (`2026-12-30`):** The historical table above records the initial `0c555c18...` plan. In the current tree (`HEAD=8a80cfb` + dirty tree), `main_kernel_selftest_cli.v` moved to `src/model/qwen4/infra/kernel_selftest_cli.v`, and `main_kernel_selftest_cli_gpu_test.v` moved to `src/integration/kernel_selftest_cli_gpu_test.v`. Four `package main` tests remain at `src/` root (`cognition_tokenizer_cli_coverage_test.v`, `main_bootstrap_auth_gate_test.v`, `main_contracts_cli_test.v`, `main_modes_test.v`) alongside the 4 `main*.v` files (`src/main.v` 1,470L, `src/main_bootstrap.v` 1,475L, `src/main_cli_env.v` 1,486L, `src/main_contracts_cli.v` 357L). `src/integration/` contains **145** top-level `*_test.v` files (plus `src/integration/truth/`).

---

## 8. Existing Gate Inventory (`scripts/check_*.sh`, `scripts/gates/**/*.{sh,v}`; post-`5C` subdirs)

- **Top-level `scripts/check_*.sh` (9; all have `--self-test`):** `check_compliance.sh` (cc/fv/mk), `check_full_coverage_gate.sh` (cc/fv/mk), `check_gpu_contracts.sh` (cc/mk), `check_kernel_spills.sh` (fv/mk), `check_line_coverage.sh` (cc/fv), `check_no_monoliths.sh` (cc/mk), `check_public_hygiene.sh` (cc/mk), `check_symbol_coverage.sh` (cc/fv/mk — lexical only), `check_zero_unwired.sh` (cc/mk).
- **`scripts/gates/**/*.sh` invoked by `check_compliance.sh` (17; all have `--self-test`):** `parity_runtime/admin_ui_runtime_gate.sh` (fv/mk), `safety/agentic_safety_gates.sh`, `safety/anti_facade_gate.sh`, `cuda/check_lifetime_and_handles.sh`, `parity_runtime/diffusion_parity_gates.sh`, `release_integrity/escape_rca_gates.sh` (sources `release_integrity/escape_rca_gates_part2.sh`), `parity_runtime/fitq_exlr8_format_gate.sh`, `cuda/kernel_include_boundary_gate.sh`, `cuda/make_autodep_gate.sh`, `release_integrity/mutation_gate.sh` (fv), `release_integrity/process_efficiency_gate.sh`, `parity_runtime/runtime_behavioral_gate.sh` (fv), `safety/security_and_tool_gates.sh`, `release_integrity/solution_graph_gate.sh`, `cuda/static_tools_gate.sh`, `parity_runtime/test_integrity_gate.sh`, `release_integrity/test_manifest_partition_gate.sh`.
- **Self-test only in `check_compliance.sh --self-test` (3):** `parity_runtime/verify_live_models_gate.sh`, `parity_runtime/check_plateau_scorecard.sh`, `release_integrity/review_receipt_gate.sh`.
- **Other `scripts/gates/**/*.sh`:** `cuda/ccache_cuda_canary.sh` (st), `cuda/cuda_host_syntax_gate.sh` (st), `cuda/cuda_sanitizer_sweep.sh` (st), `release_integrity/escape_rca_gates_ext.sh` (st; invoked by `release_integrity/release_risk_gate.sh`), `release_integrity/release_risk_gate.sh` (st), `parity_runtime/runtime_safety_self_test.sh`, `release_integrity/self_test.sh` (st), `safety/anti_facade_ratchet.sh`, plus `check_gpu_contracts.sh`-sourced modules (`release_integrity/common.sh`, `cuda/cuda_coverage_gates.sh`, `cuda/dflash_gates.sh`, `parity_runtime/diffusion_parity_gate25b.sh`, `safety/hygiene_layout_gates.sh`, `cuda/nemochonk_wiring_gates.sh`, `cuda/pdl_gates.sh`, `parity_runtime/runtime_safety_gates.sh`, `safety/solution_hardening_gates.sh`, `safety/solution_hardening_selftest.sh`).
- **`scripts/gates/**/*.v` (10; no standalone `--self-test`):** `safety/anti_facade_scan{,_c15,_checks,_cuda,_extra_checks,_lex}.v`, `release_integrity/escape_rca_scan.v`, `parity_runtime/fitq_exlr8_format_gate.v`, `parity_runtime/test_integrity_scan{,_checks}.v`.
- **Hardcoded internal path lines (`(src|kernels|tests|web)/...<ext>`):** **1,592** total (**1,308** in `scripts/` + **284** in `tools/gate_scan/`).
- **`Makefile` gate lines (historical `0c555c18...`):** `218–220`, `297–298`, `621`, `640–648`, `755`, `834–835`.
