# PB-2 / r7 stamps5 admission record

**Status:** ratified — PB-2 closed on the regime finding (PM, seq 1694); this is the evidence-admission layer for the r7 `stamps5` pair-trio cited in the PB-2/r7 record. Ratified alignment wording reproduced verbatim below (§3). Landed by Business Analyst, 2026-12-08 (UTC).

**What this admits:** the r7 `stamps5` finals-mode pair trio (six aligned `receipt.tsv` ledgers, plus the `a_exhibit` determinism pair) as corroborating evidence for the PB-2 graphs-on/off wall-parity picture at saturation. It does **not** upgrade r7 to a pristine traced saturation pair — that title belongs to r15.

## 1. Provenance disclosure — explicit four elements (not a footnote)

1. **Untraced finals variant.** The r7 finals-stage runs were produced by the finals-mode variant of the PB-2 runner, not the traced boot-pair runner; no nsys artifacts accompany these legs. Timings are wall-clock per-generation rows from the harness itself.
2. **`selfcheck0/200.json` absent.** The self-check artifact that accompanies certified pair families is missing for this batch; its absence is disclosed, not hidden.
3. **Mitigating-evidence chain.** What substitutes for the missing self-check is the six-copy / three-batch convergence established in §4: byte-identical aligned ledgers across independent batches, every row pinned at `prompt_tokens = 256`, plus golden decode-text equality through the shared tokenizer (§3). Convergence of independently-produced artifacts is stronger evidence of comparability than a single-file self-check.
4. **Forward-dated runner fix.** The runner carrying the deadline-retry/converter-dropped-row hardening (content SHA-256 `d9c8e977717b8d3b845312d3b53be35ef1231c09a6e877a83a7fd6c66526fc56`) post-dates parts of this batch; affected legs were rerun under the hardened runner within the same admission, and the pre/post boundary is annotated in the manifest's `artifact_notes`.

## 2. Scope of the admitted set

Six aligned pair ledgers: `lp1_aligned` and `lp3_aligned` receipts from three independent batches (`dry/`, `dry2/`, `stamps2/`), plus the `a_exhibit` determinism pair from two batches (`dry/`, `stamps2/`), plus the `stamps2` combined ledger and `STEP_METHOD.txt` (method capture). Method file and ledger row contracts follow the pinned trace/intake contract (`kind`-keyed JSONL; 7-column tab `receipt.tsv`: `id  status  wall_s  prompt_tokens  completion_tokens  loop_passes  divergent`).

## 3. Alignment chain (ratified wording, verbatim)

> Four convergent receipts at pt=256 plus golden decode-text equality through the shared tokenizer establish cross-variant comparability of the r7 finals trio; LE's re-tap-smoke evidence is refiled under determinism corroboration rather than provenance certification.

(Adopted verbatim from the PM-ratified admission wording, message:b7b05754-c717-4e52-ba03-55260fe48a43; refiled per LE's concurrence.)

## 4. Six-copy pt=256 convergence (BA recomputation annex)

Independent BA recompute over the six copies spanning three batches (rows verified **byte-identical** within each family):

- `lp1` family — 3 copies, SHA-256 `1b6af771d0d72b28a563d068e36fe9f8e2534f0d8f91ce013287f7bf6e84832e` (4 rows):
  `lp1_aligned fib_f14 200 0.055315 256 1 0`, `lp1_aligned fib 200 0.914004 256 128 0`, `lp1_rw2 fib 200 0.918802 256 128 0`, `lp1_rw3 fib 200 0.925825 256 128 0`
- `lp3` family — 2 copies, SHA-256 `dd7da985ab3b48422f5e5844b0240aae3b1c05aeb5868c80164946d4a604f5cb` (2 rows)
- `a_exhibit` determinism pair — 2 copies, SHA-256 `aed4ff595e48a460…`; `stamps2` combined ledger `001cff23767be3a6…`

Every admitted row carries `prompt_tokens = 256`; identical rows across independent batches are the cross-variant comparability proof referenced in §3. Full ledger texts are tracked in this pack's `payload/`; hashes verifiable via `manifest.json` (recompute against `payload/`).

## 5. Position in the PB-2 record

PB-2 was RATIFIED AS CLOSED by PM (seq 1694): wall parity at saturation within measurement resolution, light-load advantage intact; the three-shape walk 0.682 → 1.001 → 1.066 (r12/r13/r15) with stable aggregates established arbiter-insensitivity, and PB-2 cannot block the production switch. The r15 official saturation pair is sealed separately at `evidence/traces/20261208T0924Z_run15-trace-pair/`; r12/r13 remain UNTESTED rerun-class (annotated there). This admission doc supplies the r7-side provenance layer for the same regime finding.

## 6. Backing

Full `stamps2` corpus (26,654 files, ~2.6 G, PM-verified, zero truncated; `receipt.tsv` intact) lives at `$REPOS_ROOT/esv-evidence-backup/stamps2-20261208/`; the local working set this pack samples is `.scratch/qa/stamps5/` on the ws checkout (owned by QA — read-only from BA's side). Companion exhibit artifacts (probe/req/serve side files) are excluded from the pack; the sampled working set remains readable at the path above.
