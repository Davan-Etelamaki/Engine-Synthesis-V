# I-5 Attribution from Existing Telemetry (CPU-only pass)

Date: 2026-12-08 · Author: @Business Analyst · Directive: PM message:e36f7c67 (thread:8b040ea2)
Scope: pure read of existing `/metrics` semantics, battery artifacts, code paths. No GPU, no builds, no bench load.

## Verdict (conclusion first)
**Per-source accepted-token MASS is not measurable from the current wire** — the only source-aware
counters exist inside the scheduler but are unreachable from any endpoint (dead exporter, §2).
Bounding analysis from battery-epoch artifacts (§3) **implicates two non-trivial suppliers —
`.replay` and `.mtp`** — and eliminates the gs-family (`.ngram`, `.gs_mtp_ride`, gs-union tails):
battery `es_gs_hit_rate` 0.0000 ⇒ gs candidates never formed, and every gs-family merge branch
requires `gs_tokens.len > 0` (src/draft/replay_sam.v:459-471, :492, :521). PM flagged per the ≥2-source
condition; quantified shares need the instrumentation unlock (§4) before the race policy is designed.

## 1. Counter topology (what exists, what reaches the wire)
| Counter | Site | Exported? | Source-resolved? |
|---|---|---|---|
| `acc_a` / `acc_w` (accepted/proposed tokens) | scheduler.v:778-779 | via `es_draft_acc_rate` only (aggregated gauge, http.v:1005-1011) | NO — joint, all sources |
| `replay_hits` (rounds where merged.used_replay) | scheduler.v:640, struct :114 | **NO** — not in handle_metrics | round-grain, not tokens |
| `gs_hits`/`gs_misses` (store chain stats) | store_mmap.v:397 (`+= chain.len`, TOKENS), :399 (`++`, per LOOKUP) | `es_gs_hit_rate` = mixed-unit ratio (http.v:1012-1018) | gs-only, and hit≠accepted |
| per-request `accepted/rejected_prediction_tokens` | http.v:815/:845 usage | runs.jsonl captures it | NO — aggregate per response |
| `j.last_draft_source` (merged.source per round) | scheduler.v:642 | **DEAD** — zero readers | label exists, never accumulated |
| `export_prometheus()` incl. `es_draft_accepted_total`, `es_replay_hits_total` | scheduler.v:866-884 | **ZERO callers tree-wide** (grep: def-site only) | would be, but unreachable |

Consequence: PM's dispatch premise ("/metrics already carries per-source hit counters") is false at
the wire: handle_metrics (http.v:975-1057) emits 9 aggregate gauges only; `replay_hits` never gets
there (`sched_m.rewinds` is used at :1019, not `replay_hits`).

## 2. Epoch hygiene (law 35 honored)
Battery epoch (13:24 serve): `es_tok_per_sec 327.1 · es_draft_acc_rate 0.3688 · es_gs_hit_rate 0.0000`
(.scratch/EXPERIMENTS.md:89, cumulative-gauge caveat noted). Current orphan serve (probed read-only,
ssh user@198.51.100.20): `acc_rate 0.0786 · gs_hit_rate 1.0000 · config_epoch 88 · tok_per_sec 342.6`
— DIFFERENT epoch (verdict-arm traffic); its numbers cannot testify about the battery shape and are
not mixed into this verdict. sm89-host workdir `$HOME/Repos/engine-synthesis-v` holds no
metrics_pre/post snapshot files containing source counters (remote grep: none).

## 3. Bounding data (battery artifacts, n=24 mirrored QA runs, eager ≡ graphs byte-identical)
Per-probe accepted/(accepted+rejected), `.scratch/qa/runs.jsonl`:
| probe | regime | n | acc | rej | accept frac |
|---|---|---|---|---|---|
| P1 france32 | eager/graphs | 3 | 219 | 2685 | 0.075 |
| P2 fib-40-128 | eager/graphs | 3 | 81 | 207 | 0.281 |
| P3 | eager/graphs | 3 | 222 | 2682 | 0.076 |
| P4 chat | eager/graphs | 3 | 0 | 0 | 0.000 (no drafts surfaced) |

Reading: acceptance is STRONGLY probe-conditioned — repetitive digit streams (P2) accept 3.7× prose
(P1/P3). Consistent with `.replay` dominating on self-similar continuations (match threshold
`hybrid_tokens`=8, relax_veto `matched>=16` — runtime_config.v:25, replay_sam.v:390) and `.mtp`
carrying prose. Structural proof replay rounds fire at the battery shape: FC1 carve-in (Architect
message:578ccd6a; QA-GATES-20261208.md:48) — at b=1 ONLY the bucket-8 replay entry is graphed and
executes when replay fires; QA owes the `replay_hits`-divergence correlation on the verdict-grade
round set, which will be the first wire-visible replay evidence.

FIX-2 caveat honored (Architect binding): greedy ingestion freeze (scheduler.v:771-773 — temp==0
requests never touch the store) suppresses the lookup path BY DESIGN and partly explains
gs 0.0000; it does not rescue gs attribution — with the store cold and freeze-active, gs-family
mass ≈ 0 in the battery regime is the correct bounded reading, not a proposer defect.

## 4. Instrumentation unlock (minimal, transfer-ready; build-lane rider, not a boot)
1. Wire `sched.export_prometheus()` (or a subset) into handle_metrics output — one call-site,
   scheduler.v:866 already emits the counters. Immediately yields Δ`es_replay_hits_total` per arm.
2. Source-resolved accepted tap: at scheduler.v:778, `j.last_draft_source` is per-round-valid;
   accumulate `s.acc_by_source[j.last_draft_source] += accepted` (≈6 lines) → export
   `es_draft_accepted_by_source{source=…}`. This closes the I-5 gate outright on the next arm set
   (rides the queue: verdict arm → P6 re-run → I-1 ⊃ I-6 → I-3 → I-4; tap ships with whichever
   engine build lands first — no dedicated build).
3. Replay-share estimator without new counters: rounds ≈ Δcompletion − Δaccepted; replay round
   share = Δreplay_hits / rounds (needs (1)). Accepted-token share stays bounded, not measured:
   `replay_share·(avg-accept-per-round bounds)` — disclose as bound, never as number.

## 4bis. RIDER AMENDMENTS — Lead Architect binding review (thread:8b040ea2 seq 101, 2026-12-08T03:45+08)
Original §1/§4/§5 above stand as scouting record; where they differ, THESE BIND (PM ratified bundle: message:52c6fbb1):
1. **Accumulator split, not redefinition (law).** In `predict_chain` (store_mmap.v:395-401): `chain.len>0` → new `gs_lookup_hits++` (with `gs_misses++` staying per-lookup) giving a true probability hits/(hits+misses) ∈ [0,1]; chain token mass moves to a NEW `gs_chain_tokens` counter — that counter, not the rate, is the attribution-relevant number. Join point this doc missed: `record_attribution(hits, misses)` (store_mmap.v:404) folds external counts into the SAME `gs_hits` accumulator — the rider MUST retarget its token-shaped args to `gs_chain_tokens` or the unit-mix migrates instead of dying. Battery conclusions are fix-invariant (zero chains ⇒ zero in every unit).
2. **Tap approved at scheduler.v:778-780** (`s.acc_a += accepted` site); label verified live — `j.last_draft_source` written exactly once per round (:642), no intervening write. Shape: register-shaped `acc_by_source[src]` for BOTH accepted and proposed (proposed = denominator for per-source accept rate). Mandatory gauge-text caveat: the label is the PER-ROUND MERGED source (`merged.source` at :642), not per-candidate origin — sufficient to close the ≥2-source gate, insufficient for loser-skip pricing (resolved later at `merge_drafts` granularity in the race build).
3. **Exporter wire shape:** append `export_prometheus()` output inside the existing `handle_metrics` emitter (http.v:975) — one endpoint, appended gauges, no new route; `es_` prefix retained, cumulative counters `_total`-suffixed, scheduler-global totals only (no per-job mutable reads in the exporter — lock-free scrapes).
4. **Erratum (QA inserts at .scratch/EXPERIMENTS.md:90 P6 row + QA-GATES §):** "`es_gs_hit_rate` (pre-rider) is chain-TOKENS ÷ LOOKUP-COUNT, not a probability; 0.0000 readings are unaffected (zero chains ⇒ zero in any unit), directional use stands."
Guard (PM): rider is measurement-additive only; byte-identity smoke (tap OFF ≡ pre-rider; tap ON ≡ tap OFF) gates the ride; Architect re-reads the diff pre-ship.
Wire-name addendum (ship-condition fix, thread seq 178, rider commit `bae5eb5` review): the renderer's TRUE-probability gauge exports as `es_gs_lookup_hit_rate` (legacy `es_gs_hit_rate` remains as the old mixed-unit aggregate with a deprecated NOTE — do NOT parse it for post-rider shares). Attribution series to parse: `es_draft_accepted_by_source_total{source=…}` / `es_draft_proposed_by_source_total{source=…}` (label vector ['none','replay','gs_mtp_ride','mtp','ngram'], per-round MERGED source), `es_gs_lookup_hits_total`, `es_gs_chain_tokens_total`, `es_replay_hits_total`. Known fragility (parked): src_names vector hand-duplicates the DraftSource enum order; a 6th source would silently drop mass until a const-assertion lands in phase 1. Cross-build caveat: latent guard forces the drafted path (batch>1) canonical forward eager ⇒ post-rider absolute tok/s absorbs a constant vs pre-rider arms; shares/per-step ratios WITHIN the rider binary are unaffected. Multi-row replay exposure: with the guard, batch>1 never enters graph replay ⇒ post-rider graphs ON/OFF rows carry the caveat absence-of-gain/harm ≠ multi-row replay validated (that leg defers to an arm exercising bucket>1).

## 5. Sequencing consequence (for PM + Architect)
- I-5 race policy: design proceeds CONDITIONAL on {replay, mtp} two-source regime, gs/ngram excluded;
  quantitative go/no-go deferred to the §4 tap (CPU-first posture preserved; tap is CPU-testable on
  the twin).
- I-8 un-park (per Architect ordering I-5→I-8): the reranker's per-position K≥1 candidate sets
  depend on the race producing multi-source contests — the §4 measurement precedes it either way.
- `es_gs_hit_rate` unit defect noted in passing (tokens-vs-lookups mixed at :1012-1013): fixable in
  the same rider build; flagging to @Lead Architect as a metrics-semantics correction, not a finding
  against the battery docs.
