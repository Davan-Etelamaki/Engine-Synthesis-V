# Quality-set seed grade — Qwen4 on sm89-host, deployed-but-unfixed build (2026-12-08T14:52:40Z window)

**Verdict: symptom CONFIRMED PRESENT and worse than the rig's stdout labels showed — total generation degeneration, deterministic. Receipt PASS (seed filed); gate itself graded FAIL against the Phase-4 parity bar. This is the Phase-1 quality baseline; every fixed build re-runs this battery with its own pins.**

Graded locally by QA Lead from raw artifacts in `artifacts/` (never from the rig's printed verdict lines), shell/awk/jq only.

## Independent regrade (dominance rule, PM-approved message:115f8166 — dom/unit > 0.70 of non-space ⇒ suspect_degenerate)

| probe | endpoint | chars | dominant char | share | ≤4-unit rate | independent verdict | rig-v2 stdout said |
|---|---|---|---|---|---|---|---|
| fib iter 1 | completions | 128 | `!` | 1.000 | 1.000 | suspect_degenerate | clean ← blinded |
| fib iter 2 | completions | 128 | `!` | 1.000 | 1.000 | suspect_degenerate | clean ← blinded |
| France iter 1 | completions | 64 | `!` | 1.000 | 1.000 | suspect_degenerate | short ← blinded |
| France iter 2 | completions | 64 | `!` | 1.000 | 1.000 | suspect_degenerate | short ← blinded |
| France | chat | — | — | — | — | UNTESTED-transport | empty(REJECTED-vacuous) ← rig defect |
| fib | chat | — | — | — | — | UNTESTED-transport | empty(REJECTED-vacuous) ← rig defect |

- Authoritative run `REPRO_20261208T145240Z.tar.gz` sha16 `b399515faf07d330`; control run `REPRO_20261208T144748Z` sha16 `a57595b146043345` — all four completions **byte-identical across the two runs** ⇒ deterministic temp-0/seed-42 degeneration; offline-reproducible from `raw/` request/response pairs.
- Chat rows are a rig defect (posted `/v1/chat`; engine route is `/v1/chat/completions` — http.v:1094; 99-byte `not_found` JSON body misread as zero-frame stream). Reclassified per PM message:115f8166; chat column UNTESTED until rig **v3** (`feba391beb7c6986`) re-run.
- Wire observation: the 128-token completions arrive in ONE content data-frame (+ usage + `[DONE]`) — buffered flush, consistent with the Phase-1.4 streaming defect. Formal streaming verdict belongs to `sse_authenticity.sh` in a live window; recorded here as observation only.

## Instrument witnesses (from summary.txt, cross-checked against BA registry)

`BIN=7d329a406056dc22…74ab` `LIB=ffe18f13813eaba2…c221` `MODEL_DIR=/mnt/windows/models/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw` boot `loaded 95926 tensors (40 layers, gdn=30, qsa=10, kv_pages=384)` — first quality-set contact with real GDN/QSA layers. Single-lane rates 116–128 tok/s (diagnostic; the 260.41 bar is graded by `toks_gate.sh`, not here).

## Implications (held causally modest)

Points past SealKV toward the token-config/BPE/stop-token path (registry row 1.5) since even the France prompt collapses to pure `!` — but per LA's discriminator (per-layer activation norms on a single-token forward), a first norm collapse inside a GDN block would rank D1/D2 aliasing above tokenizer. Localization is LE's bisect + LA's norm probe, not this receipt. The next boot of the SealKV-fixed build (`ebeee01` chain) running rig v3 either clears the `!`-run (SealKV aliasing implicated) or reproduces it (survives; reprioritizes 1.5 vs GDN work).
