---
trigger: glob
globs: "**/src/model/**"
---
# Model Wiring
Ref: `docs/TESTING_AND_PROOFS.md`.
- Gate 11: no `_ = cuda.*` or `_ = nc_linear_proj(...)` in `src/model/nemochonk_*.v`.
- Gate 12: no silent `return 0` on nil weights in `nc_linear_proj`; call `validate_nemochonk_weights` from `load_nemochonk_weights`.
- Gate 13: assert real configs (`mistral5_params`, `int8_w32`); consume computed outputs across distinct `cuda.*` calls (`idx_topk_buf`).
- Alarms (Gate 24): no `mode==0` no-op dispatchers, silent model/server swallows, or KV/slot mismatch skips; enforce canonical thinking-tag dialect; emit `wiring_alarms_total`.
- Gate 16: keep `src/tokenizer/tekken_encode_test.v` (hex, words, `allow_special`), MTP invariant `mtp_dsa_kv_lens[sid] == dsa_kv_lens[sid] - 1` across real transitions, boundaries (`max_slots < max_verify_stride`, `h_idx=16`).
- Qwen: zero regressions when tuning NemoChonk/shared paths.
- Gate 14: zero `TODO`/`FIXME`/`HACK`/`STUB`/`NotImplementedException`/`not implemented`/`unimplemented` in prod `src/model/`.
- **PARALLEL-FAST & ZERO-DOWNTIME-DEPLOY (Rules 20–21, Gate 19):** bounded `< 50%` host CPU via `scripts/lib/cpu_budget.sh` (`esv_max_cpu_jobs`, `nice -n 15 ionice -c 3`), `ccache`, parallel runners (no raw unbounded fan-out); atomic `.tmp` + `mv -f` link; never stop/degrade prod — promote/warm-swap (`weight-keeper`) ONLY via `scripts/promote_prod.sh` post-gate.
- **STATE-ISO-LIFETIME (Rule 22, Gate 21):** context/slot-keyed mutable state with full-scope ordering; state-tracking invariants (KV lengths, caches, pending buffers) stay synchronized independently of live-toggle feature flags; never free live deferred/captured buffers (retire-on-grow or sync+invalidate all captured graphs/consumers first).
- **DEFAULT-DENY-HANDOFF (Rule 23):** every cross-component capability/cache/state handoff default-DENYs when a handler/hook/family is absent (never `ok=true`); fail-fast entry parity & finiteness assertions (`pos==len`, version/epoch/length match, zero NaN/Inf from vision/adapters/projections); any new/tightened boundary guard requires auditing and test-executing every caller (startup, warmup, CLI, fallback) before promotion.
- **PROD-MATRIX-GATE (Rule 24):** fresh matching `make build` (`VERDICT: GREEN`, `STACK:0 LOCAL:0`) + offline execution of all lifecycle/startup/warmup/CLI entrypoints against the real contract before touching live prod (immediate auto-rollback on failed swap) + full real-workload matrix covering every `/health`-advertised capability (cold + multi-turn cache hit, short + long scale, live PNG vision w/ zero `<unk>` collapse, live knob toggles, tools, streaming + concurrent batch, all fast-path/spec/fallback/skip transitions, coherence/non-loop, `0` alarms/faults/errors).
- **ORACLE-EQUIV (Rule 25, Gate 22):** fast paths, graph paths, spec-verify/commit/rollback, and cache/prefix reuse prove output+internal-state equivalence vs naive sequential reference across partial/full accept, reject, skip, and cache hit (independent oracle only).
- **NO-BYPASS-GATES (Rule 26, Gates 21, 22, 24):** whole-repo hard-zero scan (zero legacy debt baseline grandfathering; zero new violations); zero `SKIP_*` bypasses or inline dynamic interpreters in repo scripts; prod warm-swap ONLY via `scripts/promote_prod.sh`.
- **SINGLE-SOURCE-CONTRACT (Rule 27):** batched, coalesced, speculative, and fast-path dispatchers call the single canonical state-transition/boundary helper of the scalar path (zero duplicated chunking/offset/sync math) and prove differential parity (`bsz=1` vs `bsz>=2`, coalesced vs sequential) before promotion.
- **VRAM-PINNED-MULTIMODAL-WEIGHTS:** pin vision/adapter/projector tensors used by live GPU inference in `ShardLoader.device_ptrs` in their kernel's native dtype (e.g., native BF16 for Pixtral vs FP16 for Qwen3-VL) with explicit dtype guards and non-owned pointer safety in `close()` — never silently read model shards from disk per uncached multimodal request.
- **EXACT-APPROVED-QUANT-SPEC:** never substitute a different quantization format (e.g., MXFP4) or partial overlay when a standalone quant spec (`bits`, `head_bits`, `vision_bits`, `mtp_bits`, `codebook`, calibration) was approved; verify output tensor sizes and `quant_report`, and confirm approval before deleting base weights.
