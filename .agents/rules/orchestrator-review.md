---
trigger: always_on
---
# Whole-Project Orchestrator Diff-Review Checklist

Mandatory line-by-line review of every subagent diff across all `engine-synthesis-v` subsystems before acceptance, receipt stamp, build, or deploy. Zero blind trust of smaller-model subagents; `AGENTS.md` Rules 34, 40, and 41 remain binding.

**ZERO performance shortcuts:** NEVER sacrifice performance for a quick implementation — never land single-threaded CPU scalar loops for heavy neural/tensor/compute work where GPU CUDA (and multi-threaded SIMD fallback) is required.

**ZERO handcrafted/synthetic-only proofs:** NEVER use handcrafted or synthetic fixtures/JSON/mocks as validation for any subsystem unless they guarantee 100% coverage of all possible scenarios for the code being tested — otherwise require real live inference/runtime behavioral verification before accepting or deploying.

## 1. Diff, File Integrity & Public Hygiene (All Files)
- Read exact changed hunks line-by-line (`git diff` or full new file); never accept summary-only claims.
- Verify `wc -l <= 1500` on every touched source, test, and script file (plus `v fmt` monolith ratchet); confirm zero unexpected deletions, truncations, or out-of-scope edits.
- Scan every added/edited comment, log, doc, and test string for internal hostnames, IPs, credentials, or personal/local filesystem paths (`check_public_hygiene.sh` clean).
- Reject `TODO`, `FIXME`, `HACK`, `STUB`, `SKIP_*` bypass flags, `sleep <num>`, banned wave/audit filenames, missing top-5-line test docblocks, semicolon cramming (`>=3`), or repo `.py`/`.js`/`.rb`/`.pl`/`.lua` scripts.
- Verify portable ISA flags (no `-march=native`/`-mtune=native`; zero `%zmm` in `x86_64` host binary) and rebuild any `tools/` binary older than its `tools/*.v` source.
- Check V-specific footguns: zero `mut_param = mut_param` struct reassignment and zero raw struct-pointer `==`/`!=` comparisons (always cast with `voidptr(...)` and test two distinct fresh instances).
- Check V visibility and test-helper placement: reject new `pub fn` declarations without non-test callers (use package-private `fn` for intra-module helpers) and reject `*_for_test` helpers in non-`_test.v` files (move into `*_test.v` to avoid unused-function build notices).
- **ANTI-FACADE-AND-PROPER-WIRING (Rule 53, highest priority):** Reject any fake reachability / facade wiring (`wire_*_integrations`, `new_*_wiring_state`, disconnected `shadow_*` wiring structs, `unsafe { nil }` CUDA dummy calls, synthetic temp-dir/`0xCAFEBABE` server route handlers, or discarded-return `_ = fn(...)` call stuffing) added to satisfy `check_zero_unwired.sh` or any compliance gate (`scripts/gates/anti_facade_gate.sh` in `scripts/check_compliance.sh`). **NEVER delete real feature code, CUDA kernels, or proof tests EVER** to silence `check_zero_unwired.sh` or any gate — always properly implement and wire them into real production code paths.

## 2. CUDA Kernels, Graphs, Streams & GPU Memory
- Enforce bounded reusable GPU arenas (`blocks []GpuArenaBlock`, `cur_idx = 0` on `reset()`, `gpu_buf_arena_max_chunk`); zero per-step `cudaMalloc` leaks/OOMs or `O(N^2)` retired-graveyard growth.
- Verify retire-on-grow or sync-before-free for deferred/captured/cached buffers; owning handle structs must be pointer/ref-backed (`&Gpu...`), never by-value fields or containers.
- Bind mutable library handles and scratch to exact stream/execution context (never `thread_local`/`__thread`/`_Thread_local`/`pthread_key_t`).
- Audit warp-sync, PDL (`es_pdl_wait`/`cudaGridDependencySynchronize`, `__syncthreads()` before triggers, no `__ldg()` on mutable/scratch buffers), `__threadfence()`, and zero non-atomic writes to `atomicAdd` targets.
- Forbid 32-bit truncation (`int`/`u32`/`uint`/`i32`) of 64-bit GPU pointers (`d_*`/`*_ptr`/`*_mat`/`dev_ptr`), including nested casts.
- Require complete CUDA Graph / replay keys, target-arch ELF verification (`cuobjdump` matching `CUDA_ARCH`, `STACK:0 LOCAL:0`), zero dead `__global__`/`__device__`, and NaN poison + OOB canary proofs proven landed.
- Forbid pure-V single-threaded CPU neural Conv2d/GEMM loops in prod GPU pipelines: neural preprocessors (`depth`, `normal`, `openpose`, `seg`) MUST dispatch heavy Conv2d/ConvTranspose2d/Linear ops to GPU CUDA (`$if cuda ?`) with portable multi-threaded C/OpenMP fallback and argmax-before-upscale (never upscaling `[150, H, W]` FP32 logits).

## 3. LLM, Hybrid GDN, MoE, Quantization & Loaders
- Call the single canonical scalar state/boundary helper from batched/coalesced/fast paths (zero duplicated math) with `bsz=1` vs `bsz>=2` differential parity.
- Verify BF16/FP16 FFI dtype isolation (`dflash_drafter.v`), GDN/delta-net recurrent state, and EXL3 (`0x00DCD12D` `mul24` + `exl3_validate_suh_svh_meta`), FP8, NVFP4, GGUF, and safetensors loaders against real checkpoint `config.json`/`tokenizer.json`.
- Enforce exact approved quantization specs: never substitute another format (e.g., MXFP4) or partial overlay when a standalone quant spec (`bits`, `head_bits`, `vision_bits`, `mtp_bits`, `codebook`, calibration) was approved; verify output tensor sizes and `quant_report`, and get approval before deleting base weights.
- Reject fabricated weights, dummy shapes, single-layer shortcuts, silent `return 0` on nil weights, or discarded CUDA/projection calls (`_ = cuda.*`, `_ = nc_linear_proj(...)`).
- Assert real-config parsing (`mistral5_params`, `int8_w32`), `validate_nemochonk_weights` wiring, consumed multi-stage outputs (`idx_topk_buf`), and finite/NaN/Inf/subnormal/overflow/negative-index guards.
- Enforce full-scale plateau scorecards (`>=2` rounds, `last <= prev * 1.02`, `<2.0%` delta or `roofline_pct` `[70, 100]`, `max_rel_l2 <= 0.02`, `max_abs <= 0.25`).

## 4. Scheduler, KV Cache, Prefix Cache & Speculative Decoding
- Verify every cache, memo, and prefix-cache key includes all inputs, config/format flags, slot/resource identities, and collision-resistant hashes affecting output.
- Verify multi-slot/multi-entity mutations, swaps, and reallocs are transactional (allocate+validate before freeing old, isolate sibling failures, commit exact validated prefixes only).
- Enforce cross-parameter bounds (`max_slots < max_verify_stride`, `tap_cap_rows`/`conv_dyn_buf`) and keep state-tracking invariants synced independently of live-toggle feature flags.
- Require output + internal-state equivalence vs naive sequential oracle across partial/full accept, reject, skip, DFlash2 e2e, and cache-hit transitions.
- Never pair unmeasured constant cost fields (e.g. `mtp_draft_cost_ms`) with live total wall-clock timers inside EMA latency/width controllers (`observe_latency`), and always run root-level `src/perf_regression_test.v` whenever editing `src/scheduler/` or `src/draft/`.

## 5. HTTP, OpenAI/Anthropic/Responses API, SSE, Auth & Security
- Default-DENY absent handlers, hooks, and unknown mutating operations; enforce explicit auth scope on every external HTTP/RPC/CLI/IPC boundary.
- Verify SSE streaming, tool-call parsing, canonical thinking-tag dialect, and structured-output wire contracts with zero swallowed errors or synthetic fallback responses.
- Enforce deny-by-default egress/SSRF pinning with response caps, `SSLConnectConfig{ validate: true }`, canonical path confinement (`validate_adapter_rel_path`), checked integer arithmetic, decompression/body caps, and atomic `.tmp+fsync+rename` persistence.
- Separate untrusted user/model data strictly from control/protocol tokens; confirm `wiring_alarms_total == 0` and `es_faulted_jobs_total == 0` on error paths.
- Never log raw prompts, user feedback, base64 images, or raw LLM response snippets (`head=`/`tail=`/`raw=`/`label=`) even in live/debug logs; surface only structured, allowlisted error codes/types (e.g., upstream `error.code`) on non-2xx responses.

## 6. Tokenizers, Multimodal Vision/Audio & VLM/LLM Prompt Assist
- Verify tokenizer differential parity vs upstream specs, UTF-8 safe truncation, and interleaved multimodal placeholder ordering (explicit inline `Image ${img_num}` labels before `image_url`).
- Pin live GPU vision/adapter/projector tensors in `ShardLoader.device_ptrs` in their kernel's native dtype (e.g., native BF16 for Pixtral vs FP16 for Qwen3-VL) with explicit dtype guards and non-owned pointer safety in `close()`; never silently read model shards from disk per uncached multimodal request.
- Preserve `"reasoning_effort":"none"` and zero `"response_format"` in `build_prompt_assist_upstream_body_ex`, with fail-closed `trim_space().len == 0`, `finish_reason == 'length'`, and `reasoning_content` diagnostics.
- Require minified single-line JSON in `prompt_assist_edit_rules` and compact `strict_retry`, required schema defaults intact, balanced extraction + sanitization + stack-based `repair_truncated_llm_json_object` (with `parse_error`), no prompt/`ref_1` parroting, and `[0,0,1,1]` pruning when localized regions exist.
- Verify multi-turn `chat_history` / `user_feedback` / `workflow_plan` parity and `review_edit` defaulting `satisfied = false` while passes or planned steps remain.
- Never treat `ok: true` alone as passing on a VLM behavioral probe — verify the model actually emits non-empty `editor_ops`, `skip_diffusion: true` on deterministic edits, and exact `L0..Ln` layer IDs from `LIVE LAYER STACK:`, and verify `Cache-Control: no-cache` on `/admin` and `/admin/app.js`.

## 7. Diffusion, ControlNet, Preprocessors & Admin UI
- Verify explicit per-arch parity across `sd15`, `sdxl`, `sd35`, `flux`, and `qwen_image`: `use_penult := rt.arch == .sdxl || rt.arch == .sd35` (`final_layer_norm` on SD1.5 skipped states), `...req.base` forwarding on Qwen edits, and no `cfg.num_layers` KV-slab blowup.
- Enforce `stride_px == 64` (`sd15`/`sdxl`) and `16` (DiT) across server, UI fallback, and `engine_assets.v`, plus `maybe_crop_upsample_*` odd-latent UNet alignment and `target_w x target_h` resize before `inpaint_full_res` cropping.
- Verify neural preprocessor readiness (`all_preprocessors`, `needs_neural_weights`, `ready_neural_preprocessors` for `openpose`/`seg`, universal CN exemption `union`/`fun`/`promax`, reversed `[up[3], up[2], up[1], up[0]]` concat).
- Verify cross-surface V↔JS↔HTML enum/wire parity (`fill_blur`, `nag`, `EditResizeMode`, `maxPasses >= 20`, `payload.strength`), regenerate `src/server/admin_assets.v` via `gen_assets.sh` (never `tools/admin-ui/build.sh`), and keep zero duplicate HTML IDs / balanced `<details>`.
- Enforce single normalized `[0..1]` coordinates, crop-local `src_region` remap without mutating stored ops, base-alias `dst_region` defaults, `fullUri`/region pairing, scaled `drawImage(tmp, 0, 0, w, h)`, single mask inversion (`invert: false`), and single-feather `mask_feather=0`.
- Verify reload hydration (`active_model`, `m.loaded`), clean `imgStudioClearAiEdits` / no canvas auto-overwrite, multi-row `<textarea id="img_ai_edit_input">`, and server+client fail-closed SVG sanitizer parity (only inert namespace + local `url(#id)`; block XSS/SSRF/XXE/SMIL).
- Forbid `st.mu` locking on read-only HTTP catalog/metadata/tokenize/prompt-assist routes: serve from lock-free `ImageCatalogSnapshot` so metadata never blocks behind active inference or preprocessing.
- Enforce end-to-end interrupt and cancel: every GPU denoising loop (Qwen + Multi-Arch), tiled upscale, and neural preprocessor MUST check `cancel_check` and report `progress_cb`; queued waiters MUST check atomic `interrupt_epoch`; UI Interrupt + Clear AI Edits MUST abort active `fetch()` via `AbortController` and guard `pollImgProgress` re-entrancy (`imgProgressInFlight`).

## 8. Review Execution, Coverage & Atomic Release Protocol
- Dispatch parallel subagents on disjoint files on Turn 1 BEFORE serial orchestrator reading/probing; read code only to review completed diffs line-by-line.
- Send concrete fix lists via `send_message` and re-review updated diffs until `FINDINGS: 0`; never stamp `.reviews/latest_review_receipt.json` before `FINDINGS: 0` and passing local real `-d cuda` GPU tests.
- Wire every new/touched unit, GPU (`*_gpu_test.v` compiled `-P jobs`, run `-P 1` with `LD_PRELOAD` matching `build/lib/<local_arch>/libes_kernels.so`), and cross-surface wire-contract test into `scripts/fast_verify.sh` (zero orphaned tests, 100% V `pub fn` and CUDA `es_*` coverage).
- Require every code-editing subagent to run `check_zero_unwired.sh`, `check_symbol_coverage.sh`, and `check_public_hygiene.sh` before reporting done (never wait for deploy to discover unwired `pub fn`s or hygiene misses).
- Run `escape_rca_gates.sh` (incl. `escape_rca_gates_ext.sh`), `check_compliance.sh --strict`, and `process_efficiency_gate.sh` (positive + sabotage RED proofs for every new gate).
- Deploy via a single-invocation `<= 120s` atomic release (overlapping build + verify, reusing hash-bound `.reviews/latest_verify_receipt.json`, zero parallel staging servers on prod), followed by read-only POST-deploy health, stress, UI, and IoU verification with auto-rollback.
- Launch target-arch builds (`sm_89`, `sm_120`, etc.) in parallel immediately once a diff passes review (never wait for go-ahead to build; only live swap/restart waits for approval). Compare warm-swap non-regression against real loadable models (`arch != "unknown"`, excluding `preprocessors`/helper dirs), never polluted catalog counts.
- `ZERO-UNAPPROVED-PROD-DOWNTIME`: NEVER stop, kill, or take down a live prod service or `weight-keeper` for quantization, calibration, benchmarking, or any multi-minute/multi-hour job without explicit owner approval naming that exact downtime window; never stop a live service to prepare a replacement model — only perform a validated warm-swap once the replacement artifact is built and verified on disk.
- `NO-AGENT-OWNED-SERVICE-TASKS`: NEVER hold, run, or supervise `engine-synthesis`, `weight-keeper`, or any service/daemon as an agent-owned task (`IsDaemon: true`, un-detached `&`, foreground shell, or session-bound process group). When managed `systemd` units exist, start/restart via `systemctl` (never bypass them); otherwise detach via `setsid nohup ... </dev/null >>"$LOG" 2>&1 &` + `disown` and verify `SID == PID` / `PPID == 1` or `systemd` supervision.
- `VERIFY-TARGET-SERVICE-AND-PRE-DEPLOY-CHECK`: Before restarting or promoting any service, inspect `/health` (`image_engine.enabled`, `served_name`, capabilities) to confirm the target host actually runs the subsystem being updated (never assume a local LLM host runs image generation or the Admin UI). Use only the sanctioned external remote deploy wrapper — never invent ad-hoc `ssh ... systemctl restart` commands and NEVER commit remote deploy scripts, SSH/SCP targets, internal IPs, or secrets into the repo. Run full `scripts/fast_verify.sh --required` + antagonistic diff review BEFORE any prod deploy, never after.
- `NEW-SURFACE-CONTRACT-AND-STRESS-TEST`: Every new interactive surface (SSE stream, tool/agent endpoint, UI action dispatcher) MUST ship with: (1) a cross-surface wire + DOM contract test/gate wired into `fast_verify.sh` / `escape_rca_gates_ext.sh` proving backend event/response fields (e.g., `kind`, `error_detail`) match client handlers AND every `getElementById(...)` target inside UI action dispatchers exists verbatim in `web/admin.html`; (2) adversarial & stress assertions before first deploy (capacity/compaction beyond limits, empty/degenerate inputs, concurrent/duplicate requests, non-idempotent retries, and dimension-change state resets); and (3) zero opaque bare error codes — always propagate sanitized failure details in tool/action results.

## 9. Test, Proof & Gate Integrity (Rule 49)
- Reject silent early-return skips in `*_gpu_test.v` / `*_gpu_integration_test.v`; require fail-closed `assert cuda.is_cuda_enabled() && cuda.device_count() > 0` (or package-local equivalent).
- Reject all-zero or no-D2H smoke tests claiming `"numerical parity"` in their top-10-line docblock; require non-zero inputs, NaN/OOB poison+canary checks, `device_to_host` readbacks, and directional/analytical oracles (not bare `diff > 0` or `== 0`).
- Reject `GCOV_EXCL`/`LCOV_EXCL` markers in `src/` or `kernels/`, any `SKIP_*` bypasses, and hardcoded op/tool/route lists in coverage gates (derive dynamically from production single-source definitions + live execution-trace receipts emitted strictly *after* assertions).
- Reject `|| true` swallowing `git status`/`awk`/`grep` failures in `scripts/gates/*.sh` and `scripts/check_*.sh` (require explicit `rc=0/1/>=2` handling).
- Require `bash scripts/gates/test_integrity_gate.sh --self-test` (positive GREEN + sabotage RED for every check) and mutation-sabotage proofs on new tests/gates before accepting.
