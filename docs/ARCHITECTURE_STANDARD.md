# Architecture Standard — `engine-synthesis-v`

## Subordination & Governance Front Matter (`GOV-SUB-01`)

| Field | Value |
|---|---|
| `global_standard_id` | `GLOBAL-ARCH-STD` |
| `global_standard_version` | `1.0.0` |
| `repo_contract_version` | `1.0.1` |
| `status` | `Binding` |
| `owner` | `Arch-Owner` (Engine-Synthesis-V Maintainer) |
| `approver` | Repository Owner (distinct from change author for waivers/security/breaking changes) |
| `effective_date` | `2026-12-28` |
| `review_cadence` | `90d` (or on any major toolchain upgrade or Sev-1 architectural escape) |
| `next_review_date` | `2027-03-28` |
| `supersedes` | `docs/ARCHITECTURE_STANDARD.md` (`1.0.0`, 2026-12-28) |
| `change_log` | `1.0.1 (2026-12-28)`: Closed independent-audit findings 1–10 and 13–15 (exact Mermaid/table bijection, explicit 64-rule Enforcement Map, `GOV-NW-01` predicate fix, `es_stream_t` opaque-struct requirement, 11 `diffusion` subpkgs, `fn C.*` HAL/`sys` split, `median + p95`, `CON-OWN-01` API guarantee, precedence hierarchy, adjudicator alignment, timeless rule prose, `evidence_receipt_path`, and `debt_register.meta.json`). `1.0.0 (2026-12-28)`: Initial subordinate binding edition aligned to `GLOBAL-ARCH-STD v1.0.0`. |

Companion contracts: `docs/REPO_LAYOUT.md`, `docs/TESTING_AND_PROOFS.md`, `docs/architecture/baseline_snapshot.md`, `docs/architecture/debt_register.tsv`, `docs/architecture/debt_register.meta.json`, and `AGENTS.md`.

### Precedence Hierarchy (highest wins on conflict; stricter wins on overlap)
1. **Owner Global Policy, Repo Policy & Safety Rules** (`GEMINI.md`, `AGENTS.md`, owner vetoes, non-waivable integrity/security rules).
2. **`GLOBAL-ARCH-STD v1.0.0`** (`status: Binding` — floor that this document cannot weaken).
3. **Approved, Unexpired Time-Boxed Waiver ADR** (`docs/adr/ADR-NNNN-<slug>.md`, scoped to one `rule_id`, narrow path/symbol scope, and one `gate_id`).
4. **This Document (`docs/ARCHITECTURE_STANDARD.md`) & Companion Contracts (`docs/REPO_LAYOUT.md`, `docs/TESTING_AND_PROOFS.md`)** — strictly **subordinate** to 1–3; may **only** (a) map generic rules to concrete repo paths/packages, (b) add stricter numeric ceilings/scopes, or (c) register approved shrink-only legacy baselines.
5. **Local Package Guides & Generated Reports** (e.g., `docs/architecture/baseline_snapshot.md`) — informational only; never override 1–4.

### Machine-Checkable No-Weakening Rule (`GOV-NW-01`)
Any edit to this contract, a baseline, or a gate **weakens** `GLOBAL-ARCH-STD v1.0.0` (and MUST fail conformance unless covered by an unexpired Waiver ADR for a waivable rule) if any condition holds:
1. **Numeric relaxation:** `repo.upper_limit > global.upper_limit`, `repo.lower_floor < global.lower_floor`, or softened comparator (`==` -> `<=`, hard-fail -> warn).
2. **Scope narrowing:** any language extension, directory class, artifact type, or required lifecycle state is dropped (`global.scope_set ⊄ repo.scope_set`, i.e., `repo.scope_set` MUST be a superset of `global.scope_set`).
3. **Denominator/definition drift:** any canonical §1 definition ID is redefined or measured with a different meter/hash.
4. **Prohibition expansion:** any forbidden edge, global class, raw handle, or bypass flag is allowlisted without a valid linked Waiver ADR.
5. **Silent omission:** any `mandatory: true` global `rule_id` applicable under §2 is absent from the §13 Enforcement Map.
6. **Enforcement downgrade:** blocking gate turned advisory/manual-only, or stripped of positive/sabotage self-tests.

*Adjudication:* The **Global Architecture Owner** rules on disputed interpretations of `GLOBAL-ARCH-STD`; **`Arch-Owner`** rules on repo-local specializations that do not weaken the global floor. Default pending ruling is **stricter rule applies / fail closed**.

### ADR Lifecycle, Waivers & Non-Waivable Floor (`GOV-ADR-01`, `GOV-WAV-01`)
- All boundary exceptions, layer-skips, toolchain constant revalidations, schema deprecations, generated/duplicate deletions, and waivers live under `docs/adr/ADR-NNNN-<slug>.md` with full `GLOBAL-ARCH-STD §0.4` front matter (`id`, `type`, `title`, `status`, `supersedes`/`superseded_by`, distinct `owner` & `approver`, `decision_date`, `effective_date`, `review_cadence`, `expires_on`, `validated_against_standard_version`, `affected_rules[]`, `affected_gates[]`, `asr_links[]`, `debt_ids[]`, `decision_scores`, and `>= 1` testable `invalidation_triggers[]`).
- **Allowed transitions:** `Proposed -> Accepted | Declined | Withdrawn`; `Accepted -> Deprecated | Superseded | Expired` (expired ADRs require a **new** renewal ADR).
- **Waivers:** `<= 90d` standard (`<= 30d` security/correctness), single `rule_id`, narrow path/symbol scope, linked `debt_register.tsv` ID + compensating control; 2nd+ renewal escalates one authority tier.
- **Non-waivable floor:** trust-boundary AuthN/Z, secret non-leakage, anti-facade / zero-silent-swallow / fail-closed gate integrity, baseline tamper protection, and public hygiene.

### Baselines, Toolchain Separation & Deletion Carve-Out (`GOV-BSL-01`, `GOV-BSL-02`)
- **Baselines** are tool-generated, commit-SHA-stamped, and never hand-edited (`baseline_id | snapshot_state | commit_sha | generated_at_utc | tool_version | rule_set_version | scanned_count | entries_sha256`, see `docs/architecture/debt_register.meta.json`). Any revision fails unless: (1) zero new unlisted keys, (2) `new.value <= old.value` for every surviving item, (3) removed items measure `0` with denominator guard against unexplained drops in scanned files/LOC, and (4) hashes match computed output. Past `max_baseline_age_days`, `tool_version` mismatch, or overdue `target_date` fails closed as `STALE_BASELINE`. Stage baseline updates separately from feature commits.
- **Mutable counts & toolchain versions** live strictly in commit-stamped `docs/architecture/baseline_snapshot.md`, `docs/architecture/debt_register.tsv`, and `docs/architecture/debt_register.meta.json` — never hardcoded as timeless constants inside binding clauses. Major/minor toolchain upgrades trigger a `type: toolchain` ADR revalidating compiler-cliff and cache thresholds.
- **Deletion carve-out (`type: deletion` ADR):** Removing *generated artifacts* or *superseded duplicates* (e.g., manual duplicate C stubs replaced by a generator, stale `tools/admin-ui/admin.ts`) is permitted **only** when a `deletion` ADR verifies: (a) classification (`generated` or `duplicate`), (b) parity proof of replacement/generator, (c) zero remaining callers, and (d) regeneration/rollback command. Live feature and proof code is never deleted to silence gates.

---

## §1. Normative Definitions (`DEF-01` — mirrors `GLOBAL-ARCH-STD v1.0.0 §1`)

Non-normative labels (`P1/P2`, `"Milestone 2"`, `"a few files"`, `"fast"`, `"thin"`, `"clean"`) are banned inside binding clauses; use explicit IDs (`PHASE-0`..`PHASE-5`) and integers below.

| Term | Canonical Repo Definition & Measurement Rule |
|---|---|
| `LOC` (`NCSS` vs `raw_lines`) | Physical newline-delimited lines excluding blank/whitespace-only and pure comment-only lines after rejecting horizontal compaction (`>= 3` statements/line). Legacy tools counting `wc -l` report `raw_lines`; enforcing `raw_lines <= 1,500` implies `NCSS <= 1,500`. |
| `prod_file` | Hand-authored checked-in file compiled, linked, executed, or shipped in runtime, UI, or build/gate tooling across **all** languages (`src/`, `kernels/`, `tools/`, `scripts/`, `web/`, `Makefile`, `v.mod`, headers). Excludes classified `test_file`, `generated_file`, `vendored_file`, and binary/data fixtures. |
| `test_file` | Exclusively tests/proofs/benchmarks/fixtures (`*_test.*`, `tests/**`, `tools/goldens/**`). Co-located `*_test.v` files are excluded from `prod_file` counts and prod import DAG, **included** in `MOD-FILE-01` (`<= 1,500` lines) and `test_integrity_gate.sh`. |
| `generated_file` | Deterministically emitted by a checked-in generator registered in a provenance manifest (`path \| owner \| generator_src \| generator_version \| input_hash \| output_hash`). Reverts to `prod_file` on hash drift or manual edit. |
| `vendored_file` | Unmodified third-party file under a declared vendor path with manifest (`upstream_url \| version/commit \| license \| sha256 \| local_patches: none`). Local patches revert it to `prod_file`. |
| `flat_namespace` | One single directory level (`maxdepth 1`) across **all** scanned languages (non-recursive). Subpackages are distinct namespaces. Never restricted to `.v` or `src/`. |
| `operation` | One callable entry point in a public contract (exported fn/method on a port/interface, RPC, HTTP method+route, or CLI subcommand), counted per distinct signature. Events/properties counted separately. |
| `field` | One declared named data member on a struct/record definition (embedded structs count as `1`; flattened leaf count is secondary diagnostic). Methods excluded. |
| `layer_skip` | Direct static edge `A -> B` with `layer(A) - layer(B) > 1` whose exact `(pkg(A), pkg(B))` pair is absent from the single-source §4 allowed-edges table. Range grants (`"layers 0..N"`) are forbidden. |
| `package_cycle` | SCC of size `>= 2` in the directed **package/module** static-import graph. Same-package file-to-file references are legal in V (receiver-method co-location). |
| `hotspot` | File/cluster with `>= 1` structural anti-pattern (*unstable interface, modularity violation, unhealthy inheritance, file clique, package cycle, crossing*) AND top-decile defect-fix + co-change churn over a `180–365d` VCS window. |
| `thin_root` | `src/` root restricted strictly to `src/main*.v` composition-root/CLI dispatch (flags/env parsing, adapter construction, wiring, lifecycle, shutdown) — zero domain logic, zero business loops, zero `*_test.v` files post-`PHASE-1`. |
| `hot_path` | Any code path executing per-request, per-step/token, per-frame, per-batch, or inside a loop scaling with runtime workload size per the declared workload manifest. |
| `warm_run` / `non_build` / `full_build` | **`warm_run`:** zero-source-diff cache-hit run of `bash scripts/fast_verify.sh --required --build` on the declared reference hardware profile manifest (`baseline_snapshot.md` / `PHASE-0` workload manifest), measuring **`median + p95`** (`<= 2s`). **`non_build`:** fresh-binary/no-compile run (`<= 30s`). **`full_build`:** run compiling runtime source/native objects (**`<= 30s` strict hard ceiling end-to-end from agent dispatch to response**, zero 60s exception, zero retries; hitting 30s = broken and done; explicit `--max-sec > 30` remains fail-closed). |
| `small_change_set` | Commit/PR touching `<= 5` `prod_file`s (excluding atomic rename/re-export splits scoped by a phase plan), verified incrementally before the next change set. |
| `valid_hash_bound_receipt` | Immutable JSON attestations `.reviews/latest_{review,verify,e2e}_receipt.json` binding `receipt_type`, `source_tree_sha256`, `artifact_sha256`, `command`, `exit_code`, `toolchain_manifest_sha256`, `environment_id`, `timestamp_utc`, `issuer`, `findings_count == 0` / test counts, and `digest` — verified fail-closed by `scripts/gates/review_receipt_gate.sh`. Invalid on 1-byte drift, expiry, missing field, or bypass flag. |

---

## §2. Applicability Matrix (`GOV-APP-01`)

| Pillar / Domain | Engine Service (`src/server`, `scheduler`, `model`, `diffusion`) | Lib/Core Pkgs (`L0–L2`) | CLI (`src/main*.v`, `weight_reader`) | CUDA/C Kernels (`kernels/`) | UI (`web/`) | Schemas/Wire (`contracts`, JSON/ABI) | Build/Gates (`Makefile`, `scripts/`, `tools/`) |
|---|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| §0 Governance / ADR / Baselines | M | M | M | M | M | M | M |
| §3 Bounded Namespaces & File Ceilings | M | M | M | M | M | M | M |
| §4 Closed Acyclic Layering | M | M | M | M | M | C | C |
| §5 Anti-God-Object & No Globals | M | M | M | M | M | C | N/A (`build`) |
| §6 Registries, Infra & Config | M | M | M | C | M | N/A (`schema`) | C |
| §7 Concurrency, Ownership & Backpressure | M | M | C | M | C | N/A (`schema`) | C |
| §8 Security, Trust Boundaries & Privacy | M | M | M | M | M | M | M |
| §9 Dual-Info HAL, CQRS, Modes & Dynamics | M | C | C | M | C | N/A (`schema`) | N/A (`build`) |
| §10 Evolution, Supply Chain & Gen/Vendor | M | M | M | M | M | M | M |
| §11 Observability & Operational Delivery | M | C | C | C | C | N/A (`schema`) | M |
| §12 Modular UI, Harness & 4-Tier Ziggurat | M (UI) | T1–T3 | T1–T3 | T1–T4 | M | T1/T3 | T3 |
| §13 Fitness Functions & Expand/Contract | M | M | M | M | M | M | M |

*Legend:* `M` Mandatory | `C` Conditional | `N/A (reason)` explicitly logged in §13.

---

## §3. Pillar 1 — Volatility-Based Modular Monolith & Bounded Namespaces (`MOD-*`)
- **`MOD-DEPLOY-01`:** Single deployable binary (`bin/engine-synthesis`) + shared kernel lib (`bin/libes_kernels.so`) for zero-IPC latency; split processes only for genuine fault, security, scaling, or independent-release boundaries.
- **`MOD-VOL-01`:** Partition by volatility (Bounded Contexts / architectural quanta) — never flat technical layers or arbitrary LOC splits inside one namespace.
- **`MOD-FILE-01`:** Every hand-authored file **`<= 1,500` `raw_lines`** (implies `NCSS <= 1,500`) across **ALL** directories & languages: `src/`, `kernels/`, `tests/`, `tools/`, `scripts/`, **`web/`**, root build files (`Makefile`, `v.mod`), and explicit headers (`*.h`, `*.cuh`). Live legacy violations are tracked in `docs/architecture/debt_register.tsv`.
- **`MOD-NS-01`:** Every flat directory across **ALL** languages and directories **`<= 16` `prod_file`s AND `<= 12,000` prod LOC**. Legacy violations (counts recorded in `docs/architecture/baseline_snapshot.md#3` and `debt_register.tsv`) are governed exclusively by shrink-only baselines.
- **`MOD-ROOT-01`:** `src/` root holds strictly `thin_root` `src/main*.v` files (**0** `*_test.v` files post-`PHASE-1`). Relocate single-pkg tests to owning `src/<pkg>/`, multi-pkg proofs to `src/integration/`, and offline tools/selftests (`src/main_kernel_selftest_cli.v`, FITQ inspect, abliteration, KLD) outside `src/` root. Keep pure-V leaf packages free of native/C flags so incremental compiler caches and parallel AST passes stay enabled (pinned toolchain & compiler-cliff diagnostics live in `baseline_snapshot.md`).

---

## §4. Pillar 2 — Closed Acyclic Layering (ADP) & Hexagonal Architecture (`LAY-*`)

**Single-source authority:** The table below enumerates **every** explicitly allowed static package-to-package dependency edge (`range` grants are forbidden). Any edge not listed is forbidden unless covered by a `type: layer-skip` Waiver ADR. Same-package file-to-file references are legal in V; **package cycles (`SCC >= 2`) are strictly forbidden**. Compiled production layers contain zero test/conformance harnesses (`truth` moves out of prod into `src/integration/`); co-located `*_test.v` files are excluded from production builds and DAG edges.

### Target Allowed-Edge Matrix (Exact Authority — Zero Range Grants)

Live acyclic DAG snapshot: **`75` production packages, `436` exact single-edge grants, `0` SCC cycles** (bijection with `scripts/gates/data/allowed_edges.manifest`; all legacy `substrate` entries and `TEMP_PRESPLIT_COMPAT` sections retired).

| Layer | Package / Subpackage | Explicitly Allowed Imports (exact list) |
|---:|---|---|
| **5** | `main` *(src/main*.v composition root)* | `cognition/parser`, `cognition/policy`, `config`, `contracts`, `cuda`, `diffusion/engine`, `draft/control`, `draft/store`, `kv/codecs`, `kv/core`, `loader/exlr8`, `loader/fitq`, `loader/manifest`, `loader/ple`, `loader/runtime`, `media`, `model/adapters`, `model/cpu`, `model/dflash`, `model/embed`, `model/qwen4`, `model/qwen4/infra`, `multimodal`, `planner`, `scheduler/core`, `scheduler/policy`, `server/admin`, `server/http`, `server/image_agent`, `server/image_routes`, `server/infra`, `server/prompt_assist`, `server/security`, `storage`, `storage/csr_graph`, `sys`, `sys/telemetry`, `tokenizer`, `weight_reader` |
| **5** | `server/admin` | `config`, `contracts`, `diffusion/engine`, `scheduler`, `server/image_routes`, `server/infra`, `sys`, `sys/telemetry`, `tokenizer` |
| **5** | `server/http` | `cognition/consensus`, `config`, `contracts`, `diffusion/core`, `diffusion/engine`, `kv/codecs`, `scheduler`, `server/admin`, `server/image_agent`, `server/image_routes`, `server/infra`, `server/prompt_assist`, `server/protocols/anthropic`, `server/protocols/mcp`, `server/protocols/ollama`, `server/protocols/openai`, `server/security`, `server/web_tools`, `server/wire`, `sys`, `sys/telemetry`, `tokenizer` |
| **5** | `server/image_agent` | `contracts`, `diffusion/core`, `diffusion/engine`, `diffusion/imaging`, `diffusion/ops`, `diffusion/preproc`, `media`, `server/image_agent/critic`, `server/infra`, `server/prompt_assist`, `server/web_tools`, `server/wire`, `sys` |
| **5** | `server/image_agent/critic` | `contracts`, `diffusion/core`, `diffusion/imaging`, `server/infra`, `server/prompt_assist`, `server/web_tools`, `server/wire`, `sys` |
| **5** | `server/image_routes` | `diffusion/core`, `diffusion/engine`, `diffusion/imaging`, `diffusion/ops`, `diffusion/preproc`, `media`, `server/image_agent`, `server/infra`, `server/prompt_assist`, `server/wire` |
| **5** | `server/infra` | `config`, `contracts`, `server/security`, `server/wire`, `sys`, `sys/telemetry`, `tokenizer` |
| **5** | `server/prompt_assist` | `diffusion/core`, `diffusion/ops`, `diffusion/preproc`, `server/infra`, `server/wire` |
| **5** | `server/protocols/anthropic` | `config`, `contracts`, `server/infra`, `server/protocols/shared`, `server/security`, `server/wire`, `tokenizer` |
| **5** | `server/protocols/mcp` | `contracts`, `server/security`, `server/wire` |
| **5** | `server/protocols/ollama` | Standard library **only** *(0 internal package imports)* |
| **5** | `server/protocols/openai` | `config`, `contracts`, `server/infra`, `server/protocols/shared`, `server/security`, `server/wire`, `sys`, `tokenizer` |
| **5** | `server/protocols/shared` | `contracts`, `server/infra`, `server/wire`, `tokenizer` |
| **5** | `server/security` | `config`, `contracts`, `server/wire` |
| **5** | `server/web_tools` | `config`, `contracts`, `scheduler`, `server/infra`, `server/protocols/openai`, `server/protocols/shared`, `server/security`, `server/wire`, `sys`, `tokenizer` |
| **5** | `server/wire` | Standard library **only** *(0 internal package imports)* |
| **4** | `scheduler` | `cognition/consensus`, `cognition/dfa`, `cognition/grammar`, `cognition/jinja`, `cognition/parser`, `cognition/policy`, `config`, `contracts`, `cuda`, `draft/store`, `draft/template`, `kv/codecs`, `kv/core`, `model/adapters`, `model/dflash`, `model/qwen4`, `model/qwen4/infra`, `model/qwen4/runtime`, `multimodal`, `scheduler/core`, `scheduler/infra`, `scheduler/policy`, `tokenizer` |
| **4** | `scheduler/core` | `cognition/policy`, `config`, `contracts`, `cuda`, `draft/control`, `draft/methods`, `draft/replay`, `draft/store`, `draft/template`, `kv/alloc`, `kv/core`, `kv/gdn`, `multimodal`, `recovery`, `scheduler/infra`, `scheduler/policy`, `sys` |
| **4** | `scheduler/infra` | `config`, `contracts`, `cuda`, `kv/core`, `model/adapters`, `model/qwen4`, `scheduler/policy`, `sys` |
| **4** | `scheduler/policy` | `cuda`, `multimodal`, `sys` |
| **3** | `diffusion/core` | `contracts`, `cuda`, `media` |
| **3** | `diffusion/cpu_arch` | `diffusion/core`, `diffusion/cpu_arch_te`, `diffusion/guidance`, `diffusion/imaging` |
| **3** | `diffusion/cpu_arch_te` | `diffusion/core`, `diffusion/preproc`, `tokenizer` |
| **3** | `diffusion/engine` | `cuda`, `diffusion/core`, `diffusion/cpu_arch`, `diffusion/cpu_arch_te`, `diffusion/gpu_pipeline`, `diffusion/gpu_qwen`, `diffusion/gpu_sd_flux`, `diffusion/gpu_weights`, `diffusion/guidance`, `diffusion/imaging`, `diffusion/ops`, `diffusion/preproc`, `media`, `tokenizer` |
| **3** | `diffusion/gpu_pipeline` | `cuda`, `diffusion/core`, `diffusion/cpu_arch`, `diffusion/cpu_arch_te`, `diffusion/gpu_qwen`, `diffusion/gpu_sd_flux`, `diffusion/gpu_weights`, `diffusion/guidance`, `diffusion/imaging`, `tokenizer` |
| **3** | `diffusion/gpu_qwen` | `cuda`, `diffusion/core`, `diffusion/cpu_arch`, `diffusion/cpu_arch_te`, `diffusion/gpu_weights`, `tokenizer` |
| **3** | `diffusion/gpu_sd_flux` | `cuda`, `diffusion/core`, `diffusion/cpu_arch`, `diffusion/cpu_arch_te`, `diffusion/gpu_weights`, `diffusion/guidance` |
| **3** | `diffusion/gpu_weights` | `cuda`, `diffusion/core`, `diffusion/cpu_arch_te` |
| **3** | `diffusion/guidance` | `diffusion/core` |
| **3** | `diffusion/imaging` | `diffusion/core` |
| **3** | `diffusion/ops` | `cuda`, `diffusion/core`, `diffusion/guidance`, `diffusion/imaging`, `sys/cpu_ops` |
| **3** | `diffusion/preproc` | `cuda`, `diffusion/core`, `diffusion/imaging`, `media`, `sys/cpu_ops` |
| **3** | `model/adapters` | `contracts`, `cuda`, `kv/gdn`, `loader/manifest`, `loader/runtime` |
| **3** | `model/cpu` | `cuda`, `kv/alloc`, `kv/codecs`, `kv/gdn`, `loader/manifest`, `model/adapters`, `sys/cpu_ops`, `tokenizer`, `weight_reader` |
| **3** | `model/dflash` | `contracts`, `cuda`, `draft/control`, `draft/methods`, `loader/exlr8`, `loader/fitq`, `loader/manifest`, `loader/runtime`, `sys` |
| **3** | `model/embed` | `contracts`, `cuda`, `loader/manifest`, `loader/runtime`, `model/adapters`, `model/qwen4/infra`, `tokenizer` |
| **3** | `model/nemochonk` | `config`, `contracts`, `cuda`, `loader/exlr8`, `loader/fitq`, `loader/manifest`, `loader/runtime`, `model/adapters`, `model/qwen4/infra`, `model/qwen4/runtime`, `multimodal`, `sys` |
| **3** | `model/qwen4` | `config`, `contracts`, `cuda`, `draft/control`, `kv/alloc`, `kv/codecs`, `kv/core`, `loader/exlr8`, `loader/manifest`, `loader/ple`, `loader/runtime`, `model/adapters`, `model/dflash`, `model/nemochonk`, `model/qwen4/dispatch`, `model/qwen4/infra`, `model/qwen4/runtime`, `multimodal`, `sys` |
| **3** | `model/qwen4/dispatch` | `config`, `cuda`, `model/adapters`, `model/qwen4/infra` |
| **3** | `model/qwen4/infra` | `contracts`, `cuda`, `kv/core`, `loader/exlr8`, `loader/fitq`, `loader/manifest`, `loader/runtime`, `model/adapters`, `model/cpu`, `sys`, `weight_reader` |
| **3** | `model/qwen4/runtime` | `config`, `cuda`, `draft/control`, `draft/methods`, `kv/alloc`, `kv/codecs`, `loader/exlr8`, `loader/fitq`, `loader/manifest`, `loader/ple`, `loader/runtime`, `model/adapters`, `model/dflash`, `model/qwen4/infra`, `multimodal`, `sys` |
| **3** | `planner` | `config`, `kv/codecs`, `loader/manifest`, `loader/runtime`, `sys` |
| **2** | `cognition/consensus` | `cognition/parser`, `contracts` |
| **2** | `cognition/dfa` | Standard library **only** *(0 internal package imports)* |
| **2** | `cognition/grammar` | `cognition/dfa`, `cognition/parser`, `contracts`, `tokenizer` |
| **2** | `cognition/jinja` | `cognition/parser`, `contracts`, `tokenizer` |
| **2** | `cognition/parser` | `cognition/dfa`, `contracts`, `tokenizer` |
| **2** | `cognition/policy` | `cognition/consensus`, `cognition/grammar`, `cognition/parser`, `contracts`, `tokenizer` |
| **2** | `draft/control` | `contracts`, `draft/methods`, `draft/replay`, `draft/store`, `draft/template` |
| **2** | `draft/methods` | Standard library **only** *(0 internal package imports)* |
| **2** | `draft/replay` | `contracts`, `draft/store` |
| **2** | `draft/store` | `contracts`, `sys` |
| **2** | `draft/template` | `contracts`, `draft/replay` |
| **2** | `kv/alloc` | `contracts`, `cuda`, `kv/codecs`, `sys` |
| **2** | `kv/codecs` | `contracts`, `cuda`, `storage`, `sys` |
| **2** | `kv/core` | `contracts`, `cuda`, `kv/alloc`, `kv/codecs`, `kv/gdn`, `storage` |
| **2** | `kv/gdn` | `contracts`, `kv/codecs`, `storage`, `sys` |
| **2** | `loader/exlr8` | `cuda`, `loader/fitq`, `loader/manifest` |
| **2** | `loader/fitq` | Standard library **only** *(0 internal package imports)* |
| **2** | `loader/manifest` | `contracts`, `loader/fitq` |
| **2** | `loader/ple` | `cuda`, `loader/fitq`, `loader/manifest`, `sys` |
| **2** | `loader/runtime` | `contracts`, `cuda`, `loader/exlr8`, `loader/fitq`, `loader/manifest`, `loader/ple`, `sys`, `weight_reader` |
| **2** | `multimodal` | `contracts`, `cuda`, `sys` |
| **1** | `cuda` | `contracts`, `sys` |
| **1** | `recovery` | `contracts`, `sys` |
| **1** | `storage` | `contracts`, `sys` |
| **1** | `storage/csr_graph` | `contracts`, `sys` |
| **1** | `sys` | Standard library **only** *(0 internal package imports)* |
| **1** | `sys/cpu_ops` | Standard library **only** *(0 internal package imports)* |
| **1** | `sys/telemetry` | `sys` |
| **1** | `weight_reader` | `contracts`, `sys` |
| **0** | `config` | `contracts` |
| **0** | `contracts` | Standard library **only** *(0 internal package imports)* |
| **0** | `media` | `sys` |
| **0** | `tokenizer` | Standard library **only** *(0 internal package imports)* |
| **Non-prod** | `src/integration/` | Any `L0–L5` package (tests/conformance only; never imported by `L0–L5` prod) |
| **Tooling** | `tools/gate_scan/`, `tools/solution_graph/` | Standalone CLI gate packages (never imported by `src/` prod) |

```mermaid
flowchart TD
  p_main["L5: main"]
  p_server_admin["L5: server/admin"]
  p_server_http["L5: server/http"]
  p_server_image_agent["L5: server/image_agent"]
  p_server_image_agent_critic["L5: server/image_agent/critic"]
  p_server_image_routes["L5: server/image_routes"]
  p_server_infra["L5: server/infra"]
  p_server_prompt_assist["L5: server/prompt_assist"]
  p_server_protocols_anthropic["L5: server/protocols/anthropic"]
  p_server_protocols_mcp["L5: server/protocols/mcp"]
  p_server_protocols_ollama["L5: server/protocols/ollama"]
  p_server_protocols_openai["L5: server/protocols/openai"]
  p_server_protocols_shared["L5: server/protocols/shared"]
  p_server_security["L5: server/security"]
  p_server_web_tools["L5: server/web_tools"]
  p_server_wire["L5: server/wire"]
  p_scheduler["L4: scheduler"]
  p_scheduler_core["L4: scheduler/core"]
  p_scheduler_infra["L4: scheduler/infra"]
  p_scheduler_policy["L4: scheduler/policy"]
  p_diffusion_core["L3: diffusion/core"]
  p_diffusion_cpu_arch["L3: diffusion/cpu_arch"]
  p_diffusion_cpu_arch_te["L3: diffusion/cpu_arch_te"]
  p_diffusion_engine["L3: diffusion/engine"]
  p_diffusion_gpu_pipeline["L3: diffusion/gpu_pipeline"]
  p_diffusion_gpu_qwen["L3: diffusion/gpu_qwen"]
  p_diffusion_gpu_sd_flux["L3: diffusion/gpu_sd_flux"]
  p_diffusion_gpu_weights["L3: diffusion/gpu_weights"]
  p_diffusion_guidance["L3: diffusion/guidance"]
  p_diffusion_imaging["L3: diffusion/imaging"]
  p_diffusion_ops["L3: diffusion/ops"]
  p_diffusion_preproc["L3: diffusion/preproc"]
  p_model_adapters["L3: model/adapters"]
  p_model_cpu["L3: model/cpu"]
  p_model_dflash["L3: model/dflash"]
  p_model_embed["L3: model/embed"]
  p_model_nemochonk["L3: model/nemochonk"]
  p_model_qwen4["L3: model/qwen4"]
  p_model_qwen4_dispatch["L3: model/qwen4/dispatch"]
  p_model_qwen4_infra["L3: model/qwen4/infra"]
  p_model_qwen4_runtime["L3: model/qwen4/runtime"]
  p_planner["L3: planner"]
  p_cognition_consensus["L2: cognition/consensus"]
  p_cognition_dfa["L2: cognition/dfa"]
  p_cognition_grammar["L2: cognition/grammar"]
  p_cognition_jinja["L2: cognition/jinja"]
  p_cognition_parser["L2: cognition/parser"]
  p_cognition_policy["L2: cognition/policy"]
  p_draft_control["L2: draft/control"]
  p_draft_methods["L2: draft/methods"]
  p_draft_replay["L2: draft/replay"]
  p_draft_store["L2: draft/store"]
  p_draft_template["L2: draft/template"]
  p_kv_alloc["L2: kv/alloc"]
  p_kv_codecs["L2: kv/codecs"]
  p_kv_core["L2: kv/core"]
  p_kv_gdn["L2: kv/gdn"]
  p_loader_exlr8["L2: loader/exlr8"]
  p_loader_fitq["L2: loader/fitq"]
  p_loader_manifest["L2: loader/manifest"]
  p_loader_ple["L2: loader/ple"]
  p_loader_runtime["L2: loader/runtime"]
  p_multimodal["L2: multimodal"]
  p_cuda["L1: cuda"]
  p_recovery["L1: recovery"]
  p_storage["L1: storage"]
  p_storage_csr_graph["L1: storage/csr_graph"]
  p_sys["L1: sys"]
  p_sys_cpu_ops["L1: sys/cpu_ops"]
  p_sys_telemetry["L1: sys/telemetry"]
  p_weight_reader["L1: weight_reader"]
  p_config["L0: config"]
  p_contracts["L0: contracts"]
  p_media["L0: media"]
  p_tokenizer["L0: tokenizer"]
  p_main --> p_cognition_parser & p_cognition_policy & p_config & p_contracts & p_cuda & p_diffusion_engine & p_draft_control & p_draft_store & p_kv_codecs & p_kv_core & p_loader_exlr8 & p_loader_fitq & p_loader_manifest & p_loader_ple & p_loader_runtime & p_media & p_model_adapters & p_model_cpu & p_model_dflash & p_model_embed & p_model_qwen4 & p_model_qwen4_infra & p_multimodal & p_planner & p_scheduler_core & p_scheduler_policy & p_server_admin & p_server_http & p_server_image_agent & p_server_image_routes & p_server_infra & p_server_prompt_assist & p_server_security & p_storage & p_storage_csr_graph & p_sys & p_sys_telemetry & p_tokenizer & p_weight_reader
  p_server_admin --> p_config & p_contracts & p_diffusion_engine & p_scheduler & p_server_image_routes & p_server_infra & p_sys & p_sys_telemetry & p_tokenizer
  p_server_http --> p_cognition_consensus & p_config & p_contracts & p_diffusion_core & p_diffusion_engine & p_kv_codecs & p_scheduler & p_server_admin & p_server_image_agent & p_server_image_routes & p_server_infra & p_server_prompt_assist & p_server_protocols_anthropic & p_server_protocols_mcp & p_server_protocols_ollama & p_server_protocols_openai & p_server_security & p_server_web_tools & p_server_wire & p_sys & p_sys_telemetry & p_tokenizer
  p_server_image_agent --> p_contracts & p_diffusion_core & p_diffusion_engine & p_diffusion_imaging & p_diffusion_ops & p_diffusion_preproc & p_media & p_server_image_agent_critic & p_server_infra & p_server_prompt_assist & p_server_web_tools & p_server_wire & p_sys
  p_server_image_agent_critic --> p_contracts & p_diffusion_core & p_diffusion_imaging & p_server_infra & p_server_prompt_assist & p_server_web_tools & p_server_wire & p_sys
  p_server_image_routes --> p_diffusion_core & p_diffusion_engine & p_diffusion_imaging & p_diffusion_ops & p_diffusion_preproc & p_media & p_server_image_agent & p_server_infra & p_server_prompt_assist & p_server_wire
  p_server_infra --> p_config & p_contracts & p_server_security & p_server_wire & p_sys & p_sys_telemetry & p_tokenizer
  p_server_prompt_assist --> p_diffusion_core & p_diffusion_ops & p_diffusion_preproc & p_server_infra & p_server_wire
  p_server_protocols_anthropic --> p_config & p_contracts & p_server_infra & p_server_protocols_shared & p_server_security & p_server_wire & p_tokenizer
  p_server_protocols_mcp --> p_contracts & p_server_security & p_server_wire
  p_server_protocols_openai --> p_config & p_contracts & p_server_infra & p_server_protocols_shared & p_server_security & p_server_wire & p_sys & p_tokenizer
  p_server_protocols_shared --> p_contracts & p_server_infra & p_server_wire & p_tokenizer
  p_server_security --> p_config & p_contracts & p_server_wire
  p_server_web_tools --> p_config & p_contracts & p_scheduler & p_server_infra & p_server_protocols_openai & p_server_protocols_shared & p_server_security & p_server_wire & p_sys & p_tokenizer
  p_scheduler --> p_cognition_consensus & p_cognition_dfa & p_cognition_grammar & p_cognition_jinja & p_cognition_parser & p_cognition_policy & p_config & p_contracts & p_cuda & p_draft_store & p_draft_template & p_kv_codecs & p_kv_core & p_model_adapters & p_model_dflash & p_model_qwen4 & p_model_qwen4_infra & p_model_qwen4_runtime & p_multimodal & p_scheduler_core & p_scheduler_infra & p_scheduler_policy & p_tokenizer
  p_scheduler_core --> p_cognition_policy & p_config & p_contracts & p_cuda & p_draft_control & p_draft_methods & p_draft_replay & p_draft_store & p_draft_template & p_kv_alloc & p_kv_core & p_kv_gdn & p_multimodal & p_recovery & p_scheduler_infra & p_scheduler_policy & p_sys
  p_scheduler_infra --> p_config & p_contracts & p_cuda & p_kv_core & p_model_adapters & p_model_qwen4 & p_scheduler_policy & p_sys
  p_scheduler_policy --> p_cuda & p_multimodal & p_sys
  p_diffusion_core --> p_contracts & p_cuda & p_media
  p_diffusion_cpu_arch --> p_diffusion_core & p_diffusion_cpu_arch_te & p_diffusion_guidance & p_diffusion_imaging
  p_diffusion_cpu_arch_te --> p_diffusion_core & p_diffusion_preproc & p_tokenizer
  p_diffusion_engine --> p_cuda & p_diffusion_core & p_diffusion_cpu_arch & p_diffusion_cpu_arch_te & p_diffusion_gpu_pipeline & p_diffusion_gpu_qwen & p_diffusion_gpu_sd_flux & p_diffusion_gpu_weights & p_diffusion_guidance & p_diffusion_imaging & p_diffusion_ops & p_diffusion_preproc & p_media & p_tokenizer
  p_diffusion_gpu_pipeline --> p_cuda & p_diffusion_core & p_diffusion_cpu_arch & p_diffusion_cpu_arch_te & p_diffusion_gpu_qwen & p_diffusion_gpu_sd_flux & p_diffusion_gpu_weights & p_diffusion_guidance & p_diffusion_imaging & p_tokenizer
  p_diffusion_gpu_qwen --> p_cuda & p_diffusion_core & p_diffusion_cpu_arch & p_diffusion_cpu_arch_te & p_diffusion_gpu_weights & p_tokenizer
  p_diffusion_gpu_sd_flux --> p_cuda & p_diffusion_core & p_diffusion_cpu_arch & p_diffusion_cpu_arch_te & p_diffusion_gpu_weights & p_diffusion_guidance
  p_diffusion_gpu_weights --> p_cuda & p_diffusion_core & p_diffusion_cpu_arch_te
  p_diffusion_guidance --> p_diffusion_core
  p_diffusion_imaging --> p_diffusion_core
  p_diffusion_ops --> p_cuda & p_diffusion_core & p_diffusion_guidance & p_diffusion_imaging & p_sys_cpu_ops
  p_diffusion_preproc --> p_cuda & p_diffusion_core & p_diffusion_imaging & p_media & p_sys_cpu_ops
  p_model_adapters --> p_contracts & p_cuda & p_kv_gdn & p_loader_manifest & p_loader_runtime
  p_model_cpu --> p_cuda & p_kv_alloc & p_kv_codecs & p_kv_gdn & p_loader_manifest & p_model_adapters & p_sys_cpu_ops & p_tokenizer & p_weight_reader
  p_model_dflash --> p_contracts & p_cuda & p_draft_control & p_draft_methods & p_loader_exlr8 & p_loader_fitq & p_loader_manifest & p_loader_runtime & p_sys
  p_model_embed --> p_contracts & p_cuda & p_loader_manifest & p_loader_runtime & p_model_adapters & p_model_qwen4_infra & p_tokenizer
  p_model_nemochonk --> p_config & p_contracts & p_cuda & p_loader_exlr8 & p_loader_fitq & p_loader_manifest & p_loader_runtime & p_model_adapters & p_model_qwen4_infra & p_model_qwen4_runtime & p_multimodal & p_sys
  p_model_qwen4 --> p_config & p_contracts & p_cuda & p_draft_control & p_kv_alloc & p_kv_codecs & p_kv_core & p_loader_exlr8 & p_loader_manifest & p_loader_ple & p_loader_runtime & p_model_adapters & p_model_dflash & p_model_nemochonk & p_model_qwen4_dispatch & p_model_qwen4_infra & p_model_qwen4_runtime & p_multimodal & p_sys
  p_model_qwen4_dispatch --> p_config & p_cuda & p_model_adapters & p_model_qwen4_infra
  p_model_qwen4_infra --> p_contracts & p_cuda & p_kv_core & p_loader_exlr8 & p_loader_fitq & p_loader_manifest & p_loader_runtime & p_model_adapters & p_model_cpu & p_sys & p_weight_reader
  p_model_qwen4_runtime --> p_config & p_cuda & p_draft_control & p_draft_methods & p_kv_alloc & p_kv_codecs & p_loader_exlr8 & p_loader_fitq & p_loader_manifest & p_loader_ple & p_loader_runtime & p_model_adapters & p_model_dflash & p_model_qwen4_infra & p_multimodal & p_sys
  p_planner --> p_config & p_kv_codecs & p_loader_manifest & p_loader_runtime & p_sys
  p_cognition_consensus --> p_cognition_parser & p_contracts
  p_cognition_grammar --> p_cognition_dfa & p_cognition_parser & p_contracts & p_tokenizer
  p_cognition_jinja --> p_cognition_parser & p_contracts & p_tokenizer
  p_cognition_parser --> p_cognition_dfa & p_contracts & p_tokenizer
  p_cognition_policy --> p_cognition_consensus & p_cognition_grammar & p_cognition_parser & p_contracts & p_tokenizer
  p_draft_control --> p_contracts & p_draft_methods & p_draft_replay & p_draft_store & p_draft_template
  p_draft_replay --> p_contracts & p_draft_store
  p_draft_store --> p_contracts & p_sys
  p_draft_template --> p_contracts & p_draft_replay
  p_kv_alloc --> p_contracts & p_cuda & p_kv_codecs & p_sys
  p_kv_codecs --> p_contracts & p_cuda & p_storage & p_sys
  p_kv_core --> p_contracts & p_cuda & p_kv_alloc & p_kv_codecs & p_kv_gdn & p_storage
  p_kv_gdn --> p_contracts & p_kv_codecs & p_storage & p_sys
  p_loader_exlr8 --> p_cuda & p_loader_fitq & p_loader_manifest
  p_loader_manifest --> p_contracts & p_loader_fitq
  p_loader_ple --> p_cuda & p_loader_fitq & p_loader_manifest & p_sys
  p_loader_runtime --> p_contracts & p_cuda & p_loader_exlr8 & p_loader_fitq & p_loader_manifest & p_loader_ple & p_sys & p_weight_reader
  p_multimodal --> p_contracts & p_cuda & p_sys
  p_cuda --> p_contracts & p_sys
  p_recovery --> p_contracts & p_sys
  p_storage --> p_contracts & p_sys
  p_storage_csr_graph --> p_contracts & p_sys
  p_sys_telemetry --> p_sys
  p_weight_reader --> p_contracts & p_sys
  p_config --> p_contracts
  p_media --> p_sys
```

*Bijection invariants (every arrow above matches the Allowed-Edge Matrix and `scripts/gates/data/allowed_edges.manifest` verbatim):*
- **Zero forbidden coupling:** `kv -> config`, `kv -> recovery`, `model -> cognition`, `model -> storage`, `draft -> cognition`, `server/* -> {model/*, kv/*, draft/*, cognition/*, cuda, multimodal, storage}`, `* -> substrate`, and `prod -> integration` are all absent (`edge_denylist.baseline` has `0` entries).
- **Zero package cycles:** iterative Tarjan SCC count across all `75` production packages is `0`.
- **Retired legacy package:** `src/substrate` is removed and all `TEMP_PRESPLIT_COMPAT` grants are retired.
- **Current live boundary notes (tracked truthfully, zero unlisted edges):** `config -> contracts` (L0-to-L0 DTO types in `src/config/runtime_config*.v`), `media -> sys` (L0-to-L1 POSIX open-flag constants in `src/media/residency.v:5`), and `cuda -> sys` (L1-to-L1 forwarding shim in `src/cuda/hardware_resource_guard.v:7`) remain present in `src/` until their respective leaf-purity extractions land.
- **Domain hexagonal purity (`LAY-HEX-01`):** `L0`, `L2` domain logic, and `L3` engines import zero transport frameworks, SQL/HTTP clients, third-party SDK types, or OS/GUI globals.

## §5. Pillar 3 — Anti-God-Object, Narrow Contracts, Aggregates & Zero Globals (`OBJ-*`)
- **`OBJ-FIELD-01`:** `<= 25` fields = PASS; `26–40` = Warning/ADR band; `> 40` = **Hard FAIL** (legacy over-ceiling structs tracked verbatim in `docs/architecture/debt_register.tsv`).
- **`OBJ-OPS-01`:** `3–5` operations = PASS; `6–11` = Warning; `>= 12` = **Hard FAIL**. No method smear across dozens of files on one receiver (legacy receivers tracked in `debt_register.tsv`).
- **`OBJ-AGG-01`:** Small transactional aggregates referencing siblings strictly via **typed IDs/handles** (never untyped opaque integers/raw pointers or shared mutable graphs).
- **`OBJ-GLOB-01`:** **Ban all new mutable process-global singletons and `thread_local` mutable state** (existing candidates tracked in `debt_register.tsv`). Narrow carve-outs only: (a) deeply immutable startup-frozen constants, (b) atomic publish-pointer slots governed by `CON-RCL-01` safe reclamation, and (c) init-once registration tables frozen before traffic.
- **`OBJ-ACL-01`:** Open-Host Service + Anti-Corruption Layer around OpenAI/Anthropic/Ollama/MCP protocols and GGUF/Safetensors/EXL3/FITQ checkpoint formats.

---

## §6. Pillar 4 — Registries, Per-Runtime Infra & Config (`OCP-*`, `DRY-*`, `CFG-*`, `XCUT-*`)
- **`OCP-REG-01`:** Typed strategy/dispatch tables carrying **real executable behavior** (never metadata-only registries leaving branch sprawl behind) for diffusion architectures, samplers, preprocessors, tools, editor ops, model families, and loaders.
- **`DRY-INFRA-01`:** Exactly **one** canonical implementation **per language/runtime** (V / C / CUDA / JS) for FP16/BF16 scalar conversion, Safetensors parser/writer, JSON lib (`json2`) + escaper, `C.mmap` wrapper, arena/pool allocator, HTTP/1.1 client, and SSE framer — aligned cross-runtime via Published Language contracts + differential parity tests.
- **`DRY-ANTI-01`:** Keep Qwen4, NemoChonk, SD, Flux, and Qwen-Image internals isolated in their own subpackages (no brittle `Generic*` uber-abstractions).
- **`CFG-ROOT-01`:** **`os.getenv` and CLI parsing live exclusively in `src/main*.v` (composition root)**, applying explicit defaults and validating **fail-closed at startup** before passing an immutable typed `RuntimeConfig` into pure `L0` `config` schemas and lower layers. Zero `getenv` calls inside `src/config/`, engines, handlers, or hot loops (legacy calls tracked in `debt_register.tsv`).
- **`XCUT-MW-01`:** Auth, CIDR/SSRF policy, rate limiting, retries, circuit breakers, tracing/tap hooks, and request-scoped cancel/progress contexts belong in composable middleware, explicit context structs, or observers — never duplicated per endpoint or spliced inline into hot forward loops.

---

## §7. Pillar 5 — Concurrency, Ownership, Visibility, Reclamation & Backpressure (`CON-*`)
- **`CON-OWN-01`:** Single-owner default; locks/guarded fields private; getters never leak raw mutable references; **document every concurrent API's guarantee**; transactional operations (no split check-then-act).
- **`CON-RAII-01`:** One owner releasing every heap/device/file/lock on normal and error paths; same-boundary allocator/deleter across C/FFI via opaque handle + `destroy`.
- **`CON-ORD-01`:** Default to locks/`seq_cst`; weaken to `release`/`acquire` only with written happens-before proof. Paired `release` store / `acquire` load on same atomic (never `sleep()` or one-sided barriers). Guard lock-free CAS against ABA; verify with TSAN. GPU: warp-multiple blocks, overflow-checked grids, launch error checks, matching-scope `__threadfence*` / stream events.
- **`CON-LOCK-01`:** Zero blocking waits, I/O, syscalls, formatting, or callbacks under lock; check flags *before* locking; documented global lock order; audit async channels for cyclic waits; priority inheritance across tiers; monitor hot-lock acquire latency.
- **`CON-RCL-01`:** Every lock-free snapshot (e.g., `ImageCatalogSnapshot`) declares one contract: (a) global quiescent safe-point / non-relocating blocks, (b) atomic intrusive refcounted snapshots, (c) epoch/QSBR grace-period retirement, or (d) hazard pointers. Bound retired bytes/count with leak alarms; never realloc in place under lock-free readers.
- **`CON-BP-01`:** Zero unbounded queues/pools on request paths; explicit overload policy (backpressure/throttle or deterministic load-shedding counter); finite timeouts (distinct from errors); watchdogs (zero busy-poll); cooperative idempotent `cancel()` propagating to child streams/kernels before arena reclamation; queue depth (instant/avg/p99/max/drops) + offered load metrics.

---

## §8. Pillar 6 — Security Architecture, Trust Boundaries & Privacy (`SEC-*`, `PRV-*`)
- **`SEC-ZT-01`:** Zero-trust hop authentication (mTLS + API auth on sensitive hops); continuous STRIDE + Attack Tree modeling whenever a change crosses a trust boundary.
- **`SEC-AUTH-01`:** Default-deny AuthN/Z on **every** HTTP, RPC, **CLI, IPC/local socket, and internal hop** (least-privilege RBAC/ABAC, HTTP verb allowlist, CSRF guard, 2FA/four-eyes on privileged actions, emergency revoke, login backoff, tamper-resistant audit trail).
- **`SEC-KEY-01`:** Zero secrets in source/configs/scripts/DBs/logs; KMS/secrets manager with CSPRNG entropy, zero default creds, automated + compromise rotation; **fail-closed boot validation** of secrets/TLS/auth policy before listener bind; sanitized error responses only.
- **`SEC-INP-01`:** Canonical input validation, output encoding, artifact integrity checks, rate limits/quotas, **canonical path confinement** (`validate_adapter_rel_path`), **checked integer arithmetic & narrow-cast guards**, **parser/decompression bomb caps**, and **deny-by-default egress/SSRF** (allowlist, DNS+IP pinning blocking loopback/link-local/metadata/private ranges, redirect re-validation, timeouts, response caps).
- **`PRV-DATA-01`:** Single System of Record with classification (`Public | Internal | Confidential | Restricted/PII`), TLS in transit, AES/TDE at rest, encrypted immutable backups, verifiable retention/deletion across stores/caches/logs/backups/indices, multi-tenant isolation.
- **`PRV-LOG-01`:** Zero raw prompts, system instructions, tool outputs, base64/media, completions, PII, or secrets in logs/caches/CI artifacts (`AGENTS.md` Rule 43); allowlisted structured codes + pseudonymized IDs only.
- **`SEC-AI-01`:** Adversarial input/extraction/drift defenses, ACL-filtered RAG, typed caller-scoped parameterized agent tools, strict separation of untrusted data from control tokens, deterministic host-side policy checks.

---

## §9. Pillar 7 — Dual-Info HAL, CQRS, Modes & Bounded Dynamics (`PERF-*`, `HAL-*`, `CQRS-*`, `REL-*`, `DYN-*`)
- **`PERF-DUAL-01`:** *Minimum Information* (provider hides layout/ABI) + *Maximum Information* (caller passes contiguous batch spans, typed views, stream/arena contexts) strictly at **per-step / per-stage / per-layer** seams — zero per-token virtual dispatch.
- **`HAL-ABI-01`:** Split domain headers (`kernels/include/es_kernels/*.h`, retiring umbrella `es_kernels.h`), auto-generated C/Orin stubs (with `type: deletion` ADR), centralized externs (**CUDA/GPU `fn C.*` -> `src/cuda/`; OS/`mmap`/PSI/signal `fn C.*` -> `L1 sys`**, zero `fn C.*` outside HAL/`sys`), **typed opaque handle structs banning ALL raw untyped `void*`/`voidptr` handles AND streams** (including converting `typedef void* es_stream_t;` in `kernels/include/es_kernels/types.h:12` to an opaque struct pointer), OS/PSI/disk probes moved to `L1 sys`, and bounded reusable GPU arenas with retire-on-grow lifetimes.
- **`CQRS-SNAP-01`:** Read-only catalog/metadata/tokenize/prompt-assist routes serve immutable `release`/`acquire` snapshots reclaimed under `CON-RCL-01` — never blocking on active inference mutexes or formatting under write locks.
- **`REL-BLK-01`:** Workload-isolated bulkheads (pools/queues/lanes) + explicit, exhaustively validated state machines covering **`startup`, `ready`, `degraded`, `draining`, `faulted`, `rollback`**, and multi-step **sagas** (allocate+validate replacement before freeing old) — zero ad-hoc flag soup.
- **`DYN-ACCT-01`:** On a single monotonic clock per declared workload manifest (hardware, DVFS, driver/OS, compiler flags, input digest, load, warmup, window, percentiles):
  `sum(named_phases_incl_waits) + t_other + t_dropped == T_end - T_start ± epsilon_clock`
  Enforce **`t_dropped == 0%`**, **`t_other <= 5%`**, and **semantic invariance** (identical deterministic outputs/state). Default always-on overhead budget: **paired A/B** (`>= 10` interleaved pairs, disabled-path check before locks/allocs, separate-TU harness) with upper bound of **95% CI `<= 1.0%`** CPU/latency delta and **`<= 1.0%`** RAM/storage delta, raw trial data attached to receipt. Heavy tracing (`> 1%`) is offline-only and disabled by default.

---

## §10. Pillar 8 — Evolution, Supply Chain & Generated/Vendored Code (`EVO-*`, `SCM-*`, `GEN-*`)
- **`EVO-VER-01` / `EVO-TOL-01` / `EVO-MIG-01`:** Canonical `Version Identifier` (SemVer `MAJOR` / SchemaVer `MODEL`), Tolerant Reader on additive optional fields, fail-closed reject on incompatible major version before mutation, additive Expand/Contract (`Two in Production`, max 2 active versions), stability tiers + `deprecated` marker + HTTP `Sunset` header, and checked-in **`N-1` / `N` golden round-trip fixtures**.
- **`SCM-PIN-01`:** Immutable SHA-256 digests + lockfiles (zero floating tags), private audited mirrors, 5-gate dep screening behind narrow adapters, build-time **SPDX 2.3 SBOM** (`NOASSERTION` flagged), protected branches + signed commits + peer review + secret scanning, continuous CVE scanning against SBOM, license allowlist, EoL tracking, CVSS SLAs (Critical `7d`, High `30d`, Medium `90d`).
- **`GEN-GOV-01`:** Provenance manifest for every generated (`path | owner | generator_src | generator_version | input_hash | output_hash`, byte-identical + regeneration drift gate) and vendored file (`upstream_url | version/commit | license | sha256 | local_patches`). Hash drift or local patches revert status to `prod_file`.

---

## §11. Pillar 9 — Observability & Operational Delivery (`OBS-*`, `OPS-*`)
- **`OBS-LOG-01` / `OBS-SLO-01`:** Structured logs (`timestamp`, `service`, `severity`, `message`, `context` incl. correlation ID), separated troubleshooting vs regulated audit logs with TTL/rotation, distributed trace propagation, bounded-cardinality label allowlists, system/app (rate/error/latency/saturation)/business/DORA metrics, customer-centric SLIs/SLOs (**never 100%**), 7-part Error Budget Policy, out-of-band absence-of-data monitoring, and actionable SLO burn-rate alerts with runbooks.
- **`OPS-HLTH-01` / `OPS-REL-01` / `OPS-CAP-01`:** `startup`/`readiness`/`liveness` probes + outside-in synthetic checks; ordered `SIGTERM` drain (unready -> bounded wait -> flush -> release -> exit `0`); immutable versioned artifacts, atomic warm-swap (`scripts/promote_prod.sh`) + auto-rollback (state-compatibility checked), expiring non-reused feature flags; isolated load/stress/spike/soak tests, encrypted redundant backups, numeric **RPO/RTO** targets, and periodic from-scratch DR restore drills.

---

## §12. Pillar 10 — Modular UI, Declarative Harness & 4-Tier Ziggurat (`UI-*`, `HAR-*`, `TEST-*`, `BLD-*`)
- **`UI-MOD-01`:** `web/` obeys `<= 1,500` `raw_lines`/file. Externalize `web/admin.html` inline `<style>`, split `web/admin.js` into feature-scoped ES modules (separating Image Studio from telemetry), delete stale `tools/admin-ui/admin.ts` only via `type: deletion` ADR, route multi-component state through a **unidirectional shared state store** (Views -> Actions -> Dispatcher -> Store -> Views), and confine DOM access to narrow view/locator adapters.
- **`UI-A11Y-01`:** WCAG 2.1 AA (keyboard-only, visible focus, deterministic tab order, modal trap/restore, semantic HTML + targeted ARIA, `>= 4.5:1` / `>= 3:1` contrast, no color-only status, `prefers-reduced-motion`, 200% zoom reflow) verified by automated CI (axe/contrast) + manual walkthrough.
- **`UI-I18N-01`:** End-to-end UTF-8, text-expansion/BiDi layouts (`dir` + logical CSS), locale-aware formatting, externalized message catalogs *(single-locale internal admin UI may file explicit `N/A` waiver via `GOV-WAV-01` if single-locale only)*.
- **`HAR-DEC-01`:** Thin shell wrappers orchestrate execution; **gate decision logic** lives in typed tool packages (`tools/gate_scan/`, `tools/solution_graph/`, consolidating `scripts/gates/*.v`). Replace hardcoded internal paths in gate code and bash-array scraping with declarative manifests (missing/empty manifests fail closed) and shared self-test helpers.
- **`TEST-ZIG-01` (4-Tier Ziggurat):**
  - **T1 (Unit + Property/HVAT + ACL + Mutation):** fast zero-I/O tests in owning contexts (boundary values, decision tables, pairwise, property invariants, valid/missing/malformed/unknown-version ACL, port doubles, `scripts/mutation_campaign.sh`).
  - **T2 (Narrow Integration + Independent Oracle):** versioned seeds, non-zero inputs, independently authored reference oracles, NaN/Inf poison pre-fill, OOB canaries, and post-mutation/D2H state readback.
  - **T3 (Consumer-Driven Contracts & Fitness):** wire/schema/enum/DOM/ABI compatibility + tolerant-reader matrix, cross-surface single-source parity, and automated architecture fitness tests.
  - **T4 (Minimal Live E2E + Load/Plateau Scorecards):** un-mocked critical-path stack + negative assertions, load/stress/spike/soak, declared-hardware latency/SLA & roofline plateau scorecards (`check_plateau_scorecard.sh`), and automated+manual UI a11y/i18n smoke.
- **`BLD-FAST-01`:** Single canonical verification entrypoint: **`bash scripts/fast_verify.sh --required --build`** (`<= 2s` `warm_run` `median + p95`, **`<= 30s` strict hard ceiling end-to-end from agent dispatch to response** for both `non_build` and `full_build`, zero 60s exception, zero retries; hitting 30s = broken and done; strictly `< 50%` host CPU, `<= 6` workers; zero extra pre-validations, batches, subsets, or cache-warming).

---

## §13. Pillar 11 — Complete Enforcement Map (`FIT-MAP-01`), V Co-Location & Ratchet Baselines

> **Rule:** A gate without **both** a checked-in positive PASS proof and a sabotage RED proof (`--self-test`) does **not** count as enforcement. `scripts/check_symbol_coverage.sh` is **lexical only** and NEVER substitutes for real line/branch coverage (`check_line_coverage.sh` / `check_full_coverage_gate.sh` / `mutation_gate.sh`). All 64 `GLOBAL-ARCH-STD v1.0.0` rules are listed individually below; single verification entrypoint is **`bash scripts/fast_verify.sh --required --build`**.

| `rule_id` | `scope` | `ff_category` | `metric_and_meter` | `constraint` | `gate_cmd` | `runs_in` | `baseline_ref` | `pass_proof` | `sabotage_red_proof` | `status` | `owner` |
|---|---|---|---|---|---|---|---|---|---|---|---|
| `GOV-SUB-01` | Repo contract | Static/Doc | Front-matter key presence | All 10 required keys | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | none | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `GOV-NW-01` | Contract/gate/baseline | Static/Doc | 6-cond diff vs global manifest | 0 weakenings | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | none | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `GOV-ADR-01` | `docs/adr/` | Static/Doc | ADR schema & trigger check | Valid status/triggers | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | none | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `GOV-WAV-01` | Waiver ADRs | Static/Doc | Expiry & single-rule scope | `<=90d`/`<=30d` sec | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | none | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `GOV-BSL-01` | All baselines | Static/Hash | SHA-256 + shrink-only diff | `new<=old`, not stale | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | `debt_register.meta.json` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Infra-Harness-Lead` |
| `GOV-BSL-02` | PR/commit diff | Process | Baseline isolated from feat | Separate commit | `MANUAL:quarterly_review` | PR review | none | `manual` | `manual` | `MANUAL-DEBT` | `Arch-Owner` |
| `GOV-APP-01` | Enforcement Map | Static/Doc | `N/A` reason coverage | 0 silent omissions | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | none | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `DEF-01` | Standard & gates | Static/Doc | Canonical meter alignment | 0 undefined terms | `MANUAL:quarterly_review` | `90d` review | none | `manual` | `manual` | `MANUAL-DEBT` | `Arch-Owner` |
| `MOD-DEPLOY-01` | Release artifacts | Build/Layout | Binary/SO artifact count | 1 server + 1 kernel SO | `scripts/promote_prod.sh` | release | none | `release` | `release` | `MANUAL-DEBT` | `Arch-Owner` |
| `MOD-VOL-01` | `src/` subpackages | Design Review | Bounded-context cohesion | 0 flat util/handler dumps | `MANUAL:quarterly_review` | PR/phase review | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Arch-Owner` |
| `MOD-FILE-01` | All langs/dirs/headers/`web/`/`Makefile` | Static/LOC | `raw_lines` (`wc -l`) | `<= 1500` | `scripts/check_no_monoliths.sh` | `cc --strict`, `mk` | `debt_register.tsv` | `--self-test` | `--self-test` | `ACTIVE` (widen `PHASE-0`) | `Infra-Harness-Lead` |
| `MOD-NS-01` | All flat dirs/langs | Static/LOC | `prod_files` & `prod_loc` | `<=16` & `<=12000` | `scripts/check_no_monoliths.sh` Check 6 | `cc --strict`, `mk` | `scripts/gates/namespace_size.baseline` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Infra-Harness-Lead` |
| `MOD-ROOT-01` | `src/` root | Static/Layout | Non-`main*.v` count | `0` post-`PHASE-1` | `scripts/check_gpu_contracts.sh` (Gate 15) | `cc --strict`, `mk` | `debt_register.tsv` | `--self-test` | `--self-test` | `ACTIVE` | `Arch-Owner` |
| `LAY-DAG-01` | `src/` prod pkgs | Static/Graph | Exact allowed-edge manifest | 0 unlisted edges | `scripts/gates/solution_graph_gate.sh` | `cc --strict` | `scripts/gates/edge_denylist.baseline` | `--self-test` | `--self-test` | `ACTIVE` (manifest `PHASE-0`) | `Arch-Owner` |
| `LAY-NO-SKIP-01` | `src/` prod pkgs | Static/Graph | Upward/sideways/SCC/skip | 0 violations | `scripts/gates/solution_graph_gate.sh` | `cc --strict` | `scripts/gates/edge_denylist.baseline` | `--self-test` | `--self-test` | `ACTIVE` (manifest `PHASE-0`) | `Arch-Owner` |
| `LAY-HEX-01` | `L0`, `L2`, `L3` prod | Static/Graph | Transport/harness imports | 0 violations | `scripts/gates/solution_graph_gate.sh` | `cc --strict` | `scripts/gates/edge_denylist.baseline` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-2`) | `Arch-Owner` |
| `LAY-LEAF-01` | `L0` pkgs | Static/AST | `#flag`/FFI/OS I/O count | `== 0` | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | `debt_register.tsv` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `OBJ-FIELD-01` | `src/` prod structs | Static/AST | Declared field count | `<=25` ok / `26–40` ADR / `>40` fail | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | `debt_register.tsv` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `OBJ-OPS-01` | Public ports/receivers | Static/AST | Signature/method count | `3–5` ok / `6–11` warn / `>=12` fail | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | `debt_register.tsv` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `OBJ-AGG-01` | Cross-context refs | Static/Review | Typed ID/handle refs | 0 untyped opaque graphs | `MANUAL:quarterly_review` | PR/phase review | none | `manual` | `manual` | `MANUAL-DEBT` | `Arch-Owner` |
| `OBJ-GLOB-01` | `src/`+`kernels/` prod | Static/AST | Mutable globals/`thread_local` | `0` new | `PHASE-0:tools/gate_scan` + Gate 17 | `cc --strict` | `debt_register.tsv` | `PHASE-0` | `PHASE-0` | `PARTIAL` (`PHASE-0`) | `Arch-Owner` |
| `OBJ-ACL-01` | External protocols/formats | Contract Test | ACL translation & reject | 100% external seams | `scripts/gates/fitq_exlr8_format_gate.sh` | `cc --strict` | none | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-3`) | `Arch-Owner` |
| `OCP-REG-01` | Model/diff/tool dispatch | Static/AST | Behavior-carrying registry | 0 dup switch cascades | `scripts/gates/anti_facade_gate.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-4`) | `Diffusion-Lead` |
| `DRY-INFRA-01` | Per-runtime plumbing | Static/Review | Canonical impl per runtime | 1 per lang + parity | `MANUAL:quarterly_review` | `PHASE-2` review | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Arch-Owner` |
| `DRY-ANTI-01` | Model/kernel families | Design Review | Isolated subpackages | 0 brittle `Generic*` | `MANUAL:quarterly_review` | PR review | none | `manual` | `manual` | `MANUAL-DEBT` | `Arch-Owner` |
| `CFG-ROOT-01` | `src/` prod outside `main*` | Static/AST | `os.getenv` call count | `== 0` outside `main*.v` | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | `debt_register.tsv` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `XCUT-MW-01` | Hot loops/endpoints | Static/AST | Inline tap/prof/cancel/auth | 0 inline hot hooks | `PHASE-0:tools/gate_scan` + `escape_rca_gates.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-4`) | `Arch-Owner` |
| `CON-OWN-01` | Shared mutable APIs | Static/Review | Private locks + API guarantee | 0 raw ref leaks | `scripts/gates/check_lifetime_and_handles.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`MANUAL-DEBT`) | `Runtime-Lead` |
| `CON-RAII-01` | Heap/GPU/FD/FFI owners | Static/Memcheck | Matched alloc/destroy | 0 leaks/mismatched free | `scripts/gates/check_lifetime_and_handles.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `ACTIVE` | `Kernel-HAL-Lead` |
| `CON-ORD-01` | Atomics/CAS/GPU fences | Static/Dynamic | Gate 18 + TSAN/memcheck | 0 races / fence gaps | `scripts/check_gpu_contracts.sh` (Gate 18) | `cc --strict`, `mk` | zero-tolerance | `--self-test` | `--self-test` | `PARTIAL` (TSAN `PHASE-3`) | `Runtime-Lead` |
| `CON-LOCK-01` | Mutex/channel paths | Review/Test | Global order & hold time | 0 blocking under lock | `MANUAL:quarterly_review` | `PHASE-3` review | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Runtime-Lead` |
| `CON-RCL-01` | Lock-free snapshots | Static/Review | Declared RCL contract | 0 in-place realloc | `scripts/gates/check_lifetime_and_handles.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`MANUAL-DEBT`) | `Runtime-Lead` |
| `CON-BP-01` | Queues/pools/waits | Runtime/Test | Bounds, timeouts, cancel | 0 unbounded queues | `scripts/gates/runtime_behavioral_gate.sh` | `cc --strict`, `fv` | none | `--self-test` | `--self-test` | `PARTIAL` (`MANUAL-DEBT`) | `Runtime-Lead` |
| `SEC-ZT-01` | Trust boundaries | Review/Doc | STRIDE + Attack Tree log | Updated per boundary PR | `MANUAL:quarterly_review` | boundary PR | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Security-Lead` |
| `SEC-AUTH-01` | HTTP/RPC/CLI/IPC/internal | Static/Dynamic | Default-deny AuthN/Z | 0 unauth mutating paths | `scripts/gates/security_and_tool_gates.sh` | `cc --strict` | zero-tolerance | `--self-test` | `--self-test` | `ACTIVE` | `Security-Lead` |
| `SEC-KEY-01` | Secrets/TLS/boot | Static/Boot | Secret scan + boot fail-fast | 0 plaintext secrets | `scripts/check_public_hygiene.sh` + Gate 26b | `cc --strict`, `mk` | zero-tolerance | `--self-test` | `--self-test` | `ACTIVE` (`MANUAL-DEBT`: KMS) | `Security-Lead` |
| `SEC-INP-01` | Parsers/FS/egress/SSRF | Static/Dynamic | Path/arith/bomb/IP-pin | 0 unguarded inputs | `scripts/check_gpu_contracts.sh` (Gate 26b) | `cc --strict`, `mk` | zero-tolerance | `--self-test` | `--self-test` | `ACTIVE` | `Security-Lead` |
| `PRV-DATA-01` | Stores/backups/tenants | Policy/Review | Classification/enc/delete | Verified per store | `MANUAL:quarterly_review` | `90d` review | none | `manual` | `manual` | `MANUAL-DEBT` | `Security-Lead` |
| `PRV-LOG-01` | Logs/caches/CI artifacts | Static/Dynamic | Rule 43 zero raw payload | 0 prompts/PII/b64 | `scripts/gates/escape_rca_gates.sh` | `cc --strict` | zero-tolerance | `--self-test` | `--self-test` | `ACTIVE` | `Security-Lead` |
| `SEC-AI-01` | Agent/RAG/tool boundary | Static/Dynamic | Injection/tool scope | 0 untrusted ctrl leaks | `scripts/gates/agentic_safety_gates.sh` | `cc --strict` | zero-tolerance | `--self-test` | `--self-test` | `ACTIVE` | `Security-Lead` |
| `PERF-DUAL-01` | Hot seams | Design/Bench | Per-step/stage/layer views | 0 per-token vdispatch | `MANUAL:quarterly_review` | PR/bench review | none | `manual` | `manual` | `MANUAL-DEBT` | `Runtime-Lead` |
| `HAL-ABI-01` | `kernels/`, `src/cuda/` | Static/ELF | Split headers, typed handles, `fn C.*` | 0 raw `void*`/extern leaks | `scripts/gates/kernel_include_boundary_gate.sh` + `check_kernel_spills.sh` + `cuda_host_syntax_gate.sh` | `cc --strict`, `fv`, `mk` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-5`) | `Kernel-HAL-Lead` |
| `CQRS-SNAP-01` | Catalog/metadata routes | Dynamic/Static | Lock-free snapshot reads | 0 inference-lock blocks | `scripts/gates/runtime_behavioral_gate.sh` | `cc --strict`, `fv` | none | `--self-test` | `--self-test` | `PARTIAL` *(no dedicated `ImageCatalogSnapshot` lock-free check inside `runtime_behavioral_gate.sh`; `MANUAL-DEBT`)* | `Server-Lead` |
| `REL-BLK-01` | Pools & lifecycle | Dynamic/Review | Bulkheads + 6-state machine | 0 flag-soup transitions | `scripts/gates/runtime_behavioral_gate.sh` | `cc --strict`, `fv` | none | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-4`) | `Server-Lead` |
| `DYN-ACCT-01` | Workload manifests | Dynamic/Bench | `t_dropped`, `t_other`, A/B CI | `0%`, `<=5%`, `<=1.0%` | `scripts/gates/check_plateau_scorecard.sh` | `cc --self-test` only; release/bench | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`MANUAL-DEBT`: A/B) | `Runtime-Lead` |
| `EVO-VER-01` | APIs/wire/checkpoints | Static/Contract | Canonical Version ID | Fail-closed major bump | `scripts/gates/fitq_exlr8_format_gate.sh` | `cc --strict` | none | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-3`) | `Arch-Owner` |
| `EVO-TOL-01` | Wire/file readers | Contract Test | Tolerant reader + reject | Unknown minor ok; major err | `scripts/gates/fitq_exlr8_format_gate.sh` | `cc --strict` | none | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-3`) | `Arch-Owner` |
| `EVO-MIG-01` | Migrations/fixtures | Contract Test | `N-1`/`N` golden fixtures | Round-trip parity | `scripts/gates/fitq_exlr8_format_gate.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `MANUAL-DEBT` | `Arch-Owner` |
| `SCM-PIN-01` | Deps/SBOM/CVE/license | Supply Chain | Digest pin, SPDX 2.3, SLA | 0 floating tags/untracked CVEs | `MANUAL:quarterly_review` | `PHASE-5` / release | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Infra-Harness-Lead` |
| `GEN-GOV-01` | Generated/vendored files | Static/Hash | Provenance manifest + drift | Byte-identical regen | `scripts/gates/static_tools_gate.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-5`) | `Infra-Harness-Lead` |
| `OBS-LOG-01` | Logs/traces/metrics | Dynamic/Review | Structured fields/cardinality | Allowlisted labels only | `MANUAL:quarterly_review` | release/e2e | none | `manual` | `manual` | `MANUAL-DEBT` | `Server-Lead` |
| `OBS-SLO-01` | SLIs/SLOs/EBP/alerts | Policy/Ops | 7-part EBP & <100% SLO | Checked in + absence alert | `MANUAL:quarterly_review` | release/ops | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Server-Lead` |
| `OPS-HLTH-01` | Probes & `SIGTERM` drain | Dynamic/E2E | Startup/ready/live + drain | Exit `0` within timeout | `scripts/gates/verify_live_models_gate.sh` + `e2e_verify.sh` *(checks `/health` readiness; `SIGTERM` drain `MANUAL-DEBT`)* | `cc --self-test`; post-deploy | none | `--self-test` | `--self-test` | `PARTIAL` (`SIGTERM` drain `PHASE-4`) | `Server-Lead` |
| `OPS-REL-01` | Rollout/rollback/flags | Deploy/Script | Atomic swap + auto-rollback | State-compat + flag expiry | `scripts/promote_prod.sh` | release | none | `release` | `release` | `ACTIVE` (`MANUAL-DEBT`: flags) | `Server-Lead` |
| `OPS-CAP-01` | Capacity/RPO/RTO/DR | Ops/Drill | Load/soak + DR drill log | Targets met & drilled | `MANUAL:quarterly_review` | quarterly | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `Server-Lead` |
| `UI-MOD-01` | `web/` | Static/DOM | `<=1500`L + ES modules + store | 0 global DOM leaks | `scripts/gates/admin_ui_runtime_gate.sh` + `check_no_monoliths.sh` | `cc --strict`, `fv`, `mk` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-5`) | `UI-Lead` |
| `UI-A11Y-01` | `web/` | Dynamic/Manual | WCAG 2.1 AA (axe + manual) | 0 AA violations | `scripts/gates/admin_ui_runtime_gate.sh` (`PHASE-5`) | `fv`, `PHASE-5` | `debt_register.tsv` | `PHASE-5` | `PHASE-5` | `MANUAL-DEBT` | `UI-Lead` |
| `UI-I18N-01` | `web/` | Static/Manual | UTF-8/BiDi/catalog or waiver | Pass or accepted ADR | `MANUAL:quarterly_review` | `PHASE-5` | `debt_register.tsv` | `manual` | `manual` | `MANUAL-DEBT` | `UI-Lead` |
| `HAR-DEC-01` | `scripts/`, `tools/gate_scan/` | Static/Layout | Typed gate logic + manifests | 0 hardcoded paths/scraping | `scripts/gates/test_manifest_partition_gate.sh` + `make_autodep_gate.sh` | `cc --strict` | `debt_register.tsv` | `--self-test` | `--self-test` | `PARTIAL` (`PHASE-5`) | `Infra-Harness-Lead` |
| `TEST-ZIG-01` | All `*_test.*`, `tests/` | Dynamic/Cov/Mut | `gcov`, full cov, mutation, anti-weak, anti-facade, unwired, parity | 0 weak/skipped/unwired | `check_line_coverage.sh`, `check_full_coverage_gate.sh`, `mutation_gate.sh`, `test_integrity_gate.sh`, `anti_facade_gate.sh`, `check_zero_unwired.sh`, `diffusion_parity_gates.sh` | `cc --strict`, `fv`, `mk` | zero-tolerance | `--self-test` | `--self-test` | `ACTIVE` *(lexical `check_symbol_coverage.sh` != coverage)* | `Arch-Owner` |
| `TEST-ZIG-01` *(compiler notices)* | All V/C/CUDA builds | Build/Static | `warning:` / `notice:` regex | `0` warnings/notices | `scripts/check_compliance.sh` (`zero_compiler_warnings_gate`) | `cc --strict`, `fv`, `mk` | zero-tolerance | `--self-test` (Sabotage 11) | `--self-test` (Sabotage 11) | `ACTIVE` | `Infra-Harness-Lead` |
| `BLD-FAST-01` | Single verify entrypoint | Dynamic/Perf | `warm`/`non_build`/`full_build` | `<=2s`/`<=30s`/`<=30s`, `<50%` CPU | `scripts/gates/process_efficiency_gate.sh` + `fast_verify.sh --required --build` | `cc --strict`, `fv` | `AGENTS.md` Rule 20 | `--self-test` | `--self-test` | `ACTIVE` | `Infra-Harness-Lead` |
| `FIT-MAP-01` | This §13 table | Static/Doc | Every rule has PASS+RED | 0 unproven gates | `PHASE-0:tools/gate_scan` | `PHASE-0` (`cc --strict`) | none | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `FIT-DEBT-01` | `docs/architecture/debt_register.tsv` | Static/Hash | 20-col, unique ID, due/ceiling | 0 schema/growth/stale errs | `PHASE-0:tools/gate_scan` *(debt validator)* | `PHASE-0` (`cc --strict`) | `debt_register.meta.json` | `PHASE-0` | `PHASE-0` | `PHASE-0` | `Arch-Owner` |
| `FIT-EC-01` | `PHASE-0`..`PHASE-5` | Process/Receipt | Phase exits & receipts | All exit checks green | `scripts/gates/review_receipt_gate.sh` | `cc --self-test`; release/`promote_prod.sh` | `.reviews/latest_*.json` | `--self-test` | `--self-test` | `ACTIVE` | `Arch-Owner` |

### V Receiver-Method Co-Location Constraint
In V, every receiver method (`fn (x &T) foo()`) MUST reside in the same package directory as `struct T`. Legal decomposition patterns (non-exhaustive; **zero `pub -> private` downgrades**):
1. **Re-home onto true owner struct** (e.g., `nemochonk_*.v` -> `NemoChonkRuntimeState`; split `pagetable_tiers.v` by receiver).
2. **Convert stateless dispatch to free functions** in their cohesive subpackage (e.g., `qwen4_*_dispatch.v`).
3. **Compose cohesive sub-structs** owned by subpackages (e.g., `Handler` -> `llm`, `image_routes`, `admin`, `http` sub-handlers; `DFlashDrafter` CUDA-graph group structs).
*Package-move migration checklist:* update imports in callers + `tests/`, update `mega_bundle.v`/`scan_arch_health.v`, preserve `pub` APIs, check method-smear counts in `debt_register.tsv`, run `fast_verify.sh --required --build`.

### Shrink-Only Baseline & Ratchet Contract (`GOV-BSL-01`)
- **Files:** `scripts/gates/namespace_size.baseline` (all directories/languages) and `scripts/gates/edge_denylist.baseline` (all non-compliant edges in `debt_register.tsv`).
- **Schema (TSV, tool-generated):** `path_or_edge | prod_files | prod_loc | owner | target_phase | target_date | commit_sha | tool_version | entries_sha256`
- **Rules:** Enforced inside `scripts/check_compliance.sh --strict` and `make build` (`PHASE-0`). Fails on: new unlisted entries, `new > old`, removed entry with non-zero count or unexplained denominator drop, hash/commit/`tool_version` mismatch, or overdue `target_date` (`STALE_BASELINE`). Stage baseline updates in separate commits from feature work.

---

## §14. Dated Expand/Contract Remediation Phases (`PHASE-0`–`PHASE-5`)

Every phase executes in `small_change_set` commits (`<= 5` `prod_file`s) and exits **only** with: `bash scripts/fast_verify.sh --required --build` GREEN (full CPU + local `-d cuda` GPU suite, `0` compiler notices via `zero_compiler_warnings_gate`, `0` unwired symbols, real `gcov` line coverage + targeted mutation kills), independent read-only antagonistic review (`FINDINGS: 0`), and valid tree-bound `.reviews/latest_review_receipt.json` + `.reviews/latest_verify_receipt.json` via `scripts/gates/review_receipt_gate.sh`.

| Phase | Owner | Target Date | Depends On | Exact Scope | Measurable Exit Gate Commands & Thresholds | Rollback Plan | Evidence Receipt Path |
|---|---|---|---|---|---|---|---|
| **`PHASE-0`** Guardrails First | `Infra-Harness-Lead` | `2027-01-10` | — | Widen depth-1 scanners (`check_gpu_contracts.sh`, `runtime_safety_gates.sh`, `check_zero_unwired.sh`, `check_no_monoliths.sh`) recursively across all languages incl. `web/`, `tools/`, headers, root build files; land `namespace_size.baseline` + `edge_denylist.baseline` + `debt_register.tsv` validator + `ADR` validator + `getenv` / `>40`-field / global-singleton AST checks; regenerate clean-commit `baseline_snapshot.md` & `debt_register.meta.json`. | `check_compliance.sh --strict` exit `0`; `check_no_monoliths.sh --self-test` + `solution_graph_gate.sh --self-test` PASS+RED; `0` unlisted violations beyond baseline. | Revert baseline/gate commits independently (zero runtime code touched). | `.reviews/phase0_receipt.json` + `.reviews/latest_{review,verify}_receipt.json` |
| **`PHASE-1`** Composition Root Cleanup | `Arch-Owner` | `2027-01-24` | `PHASE-0` | Update `mega_bundle.v` & `scan_arch_health.v`; move all root `src/*_test.v` (single-pkg -> `cuda`/`kv`/`cognition`/`truth`; multi-pkg/no-local -> `src/integration/`, splitting `cognition_tokenizer_cli_coverage_test.v`); move `src/main_kernel_selftest_cli.v` + offline tools out of `src/` root (`baseline_snapshot.md#7`). | `find src -maxdepth 1 -name '*_test.v' \| wc -l == 0`; `find src -maxdepth 1 -name '*.v' \| wc -l == 4`; full `fast_verify.sh --required --build` GREEN; `0` dropped tests vs `baseline_snapshot.md#7`. | Atomic revert per move commit; verify test file count invariant. | `.reviews/phase1_receipt.json` + `.reviews/latest_{review,verify}_receipt.json` |
| **`PHASE-2`** Break Illegal Edges & Unify L0/L1 | `Arch-Owner` | `2027-02-07` | `PHASE-1` | Eliminate every edge in `edge_denylist.baseline` (`DEBT-EDGE-*` in `debt_register.tsv`: upward, sideways, skip/leak, and `truth -> *` by moving `src/truth` to `src/integration/`). Extract `L1 sys` + `L0 sys_contracts`; split `substrate` per §4; unify per-runtime FP16/BF16, Safetensors, `json2` escaper, `C.mmap`, HTTP client, SSE framer; move `os.getenv` into `src/main*.v`. | `solution_graph_gate.sh` reports **`0` illegal edges**, **`0` package cycles**; `edge_denylist.baseline` empty; `#flag` in `L0 == 0`; `os.getenv` outside `src/main*.v == 0`; differential parity tests green. | Keep expand shims until all callers migrate; contract only post-parity. | `.reviews/phase2_receipt.json` + `.reviews/latest_{review,verify}_receipt.json` |
| **`PHASE-3`** Decompose `cognition`, `scheduler`, `draft`, `kv`, `loader` | `Runtime-Lead` | `2027-02-21` | `PHASE-2` | Split `draft`, `cognition` (6 subpkgs), `kv` (split `pagetable_tiers.v`), `scheduler` (`core`/`infra`/`policy`), and `loader` (extract `PleTable` from `safetensors.v` to break intra-package struct/file coupling — not a DFS package cycle). | All 5 namespaces **`<= 16` prod files AND `<= 12,000` prod LOC**; `namespace_size.baseline` entries removed; `bsz>=2` + oracle parity + `fast_verify.sh --required --build` GREEN. | Revert per subpackage extraction commit; keep re-export bridges until callers switch. | `.reviews/phase3_receipt.json` + `.reviews/latest_{review,verify}_receipt.json` |
| **`PHASE-4`** Decompose `diffusion`, `model`, `server` & God Structs | `Diffusion-Lead`, `Runtime-Lead`, `Server-Lead` | `2027-03-14` | `PHASE-3` | Split `diffusion` (**11** subpkgs matching §4 + behavior-carrying arch strategy table + request-scoped cancel ctx), `model` (6 subpkgs + re-home `nemochonk_*` + free-fn `qwen4_*_dispatch` + lift inline `.tap_dir`/`.prof` hooks), `server` (`security`/`infra`/`protocols`/`image_agent`/`prompt_assist` + decomposed `Handler` + middleware + 6-state `OperationalMode` + remove globals tracked in `debt_register.tsv`). | All 3 namespaces **`<= 16` prod files AND `<= 12,000` prod LOC**; `0` structs `> 40` fields (or time-boxed Waiver ADR); `0` unauthorized globals; `warm_run <= 2s` / `full_build <= 30s`; GPU parity + live E2E green. | Expand/Contract per Bounded Context; keep old route/facade adapter until parity passes. | `.reviews/phase4_receipt.json` + `.reviews/latest_{review,verify}_receipt.json` |
| **`PHASE-5`** CUDA HAL, Modular UI & Declarative Harness | `Kernel-HAL-Lead`, `UI-Lead`, `Infra-Harness-Lead` | `2027-03-28` | `PHASE-4` | Auto-generate C/Orin stubs (`type: deletion` ADR retiring dup `*stub*.c` in `DEBT-HAL-003`), retire umbrella `es_kernels.h`, convert `es_stream_t` (`types.h:12`) and all raw `void*` handles/streams to opaque struct pointers, centralize CUDA/GPU `fn C.*` into `src/cuda/` and OS/`mmap`/PSI/signal `fn C.*` into `L1 sys` (`count==0 outside HAL/sys`), move raw device alloc churn to bounded arenas; split `web/admin.{html,js}` (`<= 1,500`L/file, CSS + ES modules + state store + DOM adapters + WCAG 2.1 AA + i18n/waiver), delete stale `tools/admin-ui/admin.ts` (`type: deletion` ADR); move `scripts/gates/*.v` into `tools/gate_scan/` over declarative manifests (`DEBT-HAR-001`). | Every file repo-wide **`<= 1,500` `raw_lines`**; all non-`.v` dirs **`<= 16` files / `<= 12,000` LOC** (or proven `generated_file`/fixture manifest); `0` raw `void*` handles/streams; `0` `fn C.*` outside HAL/`sys`; `admin_ui_runtime_gate.sh` + a11y + `cuobjdump STACK:0 LOCAL:0` + `fast_verify.sh --required --build` GREEN. | Retain checked-in generator rollback cmd + previous `admin` bundle until live UI/ABI parity verifies clean. | `.reviews/phase5_receipt.json` + `.reviews/latest_{review,verify}_receipt.json` |
