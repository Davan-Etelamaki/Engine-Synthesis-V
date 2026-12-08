# P0→Ship registry — prod-readiness gaps (Human audit 2026-12-08, thread:8b040ea2 seq 2172)

Keeper: @Business Analyst. Every item gets a fix commit + a graded evidence receipt before the flip
question comes back to the Human. Status: OPEN → FIXED(commit) → GRADED(receipt/pack). Flip = HOLD until
P0+P1 land and the full battery (P4 numerics, two-boot determinism, 30-min soak, truth-set) re-runs green
on the NEW binaries; pins `7d329a40…`/`ffe18f13…` retire at first rebuild.

Baseline for "untouched" audit: zero commits since `1ec30c3` touch `es_gdn_staged.cu`, `scheduler.v`,
`http.v`, `bpe.v`, `main.v` (verified `git rev-list --count 1ec30c3..origin/main -- <file>` = 0 for all five).

Legend: ✔ = BA-verified in source at `7c462e3`; ◐ = Human-reported, BA CUDA-side audit pending.

| ID | Item | Verified | Evidence anchor | Fix commit | Receipt |
|----|------|----------|-----------------|-----------|---------|
| P0-1 | GDN real path: wire `in_proj_a`/`in_proj_b`/`A_log`/`dt_bias`; 16→48 GQA repeat; per-layer state slots (36 layers not sharing one buffer) | ✔ (inputs unreferenced: 0 hits in `kernels/cuda/es_gdn_staged.cu`; buffer-overlap detail ◐) | file-wide grep; LA reference-math spec + numeric gate owned by @LeadArchitect | — | — |
| P0-2 | MTP head: `pre_fc_norm_hidden` truncation [10240], position aliasing; `moe_scratch` overflow > 819 prefill rows (`streams_f32`) | ◐ | CUDA audit owed by BA (sizes/paths) | — | — |
| P0-3a | Model-driven stop-token sets — Qwen2/3 IDs `[151643,151645]` hardcoded, corrupts Qwen4 | ✔ | `src/server/http.v:98` | — | — |
| P0-3b | Honor `EXL3_DRAFT_TOKENS=0` (`if n > 0` guard makes disable impossible) | ✔ | `src/main.v:143–147` | — | — |
| P0-4 | Reproduce Human's live findings on deployed binary: Fibonacci repetition degradation (165.66 tok/s vs 260.41 exl3), France rambling (105.34 tok/s) → seed of permanent repetition/quality set per build | assigned | @QALead on sm89-host; conformance 13/13 passes despite — quality set fills the gap | — | — |
| P1-1 | True incremental SSE streaming (retire buffered TTFT==total-latency) | ✔ (disclosed pre-existing) | server http flush path; LA design review first | — | — |
| P1-2 | Break global `h.mu` serialization + `step_batch()` concurrent-drop race | ✔ lock (http.v:571); race ◐ | `src/server/http.v:571+`, `src/scheduler/scheduler.v` | — | — |
| P1-3 | Batched GPU forward | OPEN by absence | scheduler/graph path | — | — |
| P1-4 | Thread-safe `bpe.word_cache` (unlocked map, 64 K cap) | ✔ | `src/tokenizer/bpe.v:53,704,708` | — | — |
| P2-1 | CPU PLE blocking D2H/H2D overlap | ◐ | kernel/CU audit owed | — | — |
| P2-2 | 16×16 non-smem prefill GEMM | ◐ | ditto | — | — |
| P2-3 | Split-KV / FlashDecoding | OPEN by absence | ditto | — | — |
| P2-4 | 3× `dma_h2d_sync` per graph launch | ◐ | ditto | — | — |
| P2-5 | 6-lane aggregate ceiling study (183–194 testbed watch item) | OPEN | carried from GA-2 (§11 bars, flip-hour authoritative) | — | — |

Context locks: `EXL3_MOE_CONF_THRESH` etc. read in same block as draft-tokens guard — pattern note for P0-3b fix.
Quality-gap law: passing conformance (13/13) WITH visible degeneration proves the old gate battery was
correctness-blind — the repetition set (P0-4) becomes a standing gate, BA grades it.
