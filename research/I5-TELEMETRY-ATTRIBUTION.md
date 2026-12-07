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

## 7. FORMAL ARM-SET FINDINGS — post-rider pull `d2e5ac7` (ratified 2026-12-08; thread:8b040ea2 seq 269/281)
Data: `proofs/post_rider_arm/runs.jsonl`, 72 rows (seq draft=0 × spec draft=4 × V1–V6 × 6 reps), single boot,
meta-pinned engine `4b58c3ca6cce` / kernels `2eddd6b635de`; law-35-clean truth set on every row; boot-side
caveat inherited on all rows: graphs ON whole boot, drafted path eager (bucket>1 never graph-replayed) ⇒
absence-of-gain/harm ≠ multi-row replay validated.

1. **Source shares (I-5 ≥2-source gate): FAIL — decisive single-source.** Pooled deltas:
   replay accepted 1,632 / proposed 13,440 (acc_rate 0.1214) = **100.0%** of acceptance;
   `gs_mtp_ride`/`mtp`/`ngram`/`none` all 0/0. GS lookup path never executed: hits AND misses Δ0
   — dormant, not starved (§6 distinction resolved the hard way). Consequence (Architect-endorsed):
   I-5 race scoped to ROUND-POLICY ONLY; I-8 stays parked. Legacy and new gs series agree at 0 —
   §6 unit-mix stays structural.
2. **Draft-knob identity ⇒ two UNTESTED levers, not failed.** Per-arm counters identical
   (proposed 6,720 / accepted 816 each; 36/36 (variant,round) pairs seq≡spec byte-identical, QA-certified):
   `draft_tokens=0` did not disable drafting. Per-variant speedup (spec/seq median tok/s):
   V1 1.001 · V2 0.999 · V3 1.001 · V4 1.000 · V5 1.001 · V6 0.999; pooled ratio 1.000 (supporting grade,
   n=36/arm, no CI). Grades UNTESTED alongside the graphs bar — boot #2 legs (gate default-OFF byte-identity,
   rewind-budget, graphs-OFF leg) are what can price these.
3. **Acceptance stratification (pricing input, QA cross-checked):** all accepted mass in fib-family —
   V1 270 acc (rate 0.402), V2 546 (0.090); V3–V6 (prose-class) exactly 0 accepted on both arms.
   Replay acceptance is corpus-contingent, ≈0 on prose ⇒ any round-policy race must score on fib-heavy
   corpora or it races noise.
4. **Step pricing (spec arm):** 1.458 proposed/completion-token; 8.24 proposed/accepted; avg accepted
   chain 0.12 tok/round; estimator Δreplay_hits/(Δcompletion−Δaccepted)=0.032 (hits +240 over boot);
   rewinds +11,808 vs decode tokens +9,216 (1.28/token, Architect) — roll-back traffic consumes the
   acceptance win; mtp_skipped_steps +96. Roofline position unchanged: ~290 tok/s ≈ 11–16% of the
   three-point ceilings — overhead-bound, BW-invariant.
5. **Parser lesson (both analyzers hit it independently):** first-pass single-series reads collapsed
   by-source proposed onto accepted (my 1,632 vs correct 13,440; same fault QA disclosed). The
   by-source-sum ≡ global-counter tripwire is load-bearing — mandatory in the boot-#2 scoring harness.

## 8. I-5 ROUND-POLICY THRESHOLD PRE-REGISTRATION — fixed 2026-12-08 21:26Z, BEFORE boot-#2 data
Scope (ratified): round-policy only — expected-t/s selection, loser-skip, rewind-budget arms —
single-source regime (replay owns 100% accepted mass, §7). Governs the go/no-go for designing
and shipping a round-policy change; applies to boot #2 legs (b)/(d) and any successor legs.

- **T0 — Contrast existence (G7 mirror; engagement indicator is LEVER-SPECIFIC — clarification
  2026-12-08 21:40Z, thresholds unchanged, no exploratory demotion):** a pair scores only if its
  treatment shows nonzero engagement in the knob's own telemetry — graphs pair:
  `es_last_graph_bucket` activation in ON-arm rows (a pure-timing lever legitimately matches
  draft counters/output text; applying the counters screen there would void a real win);
  gate/round-policy and draft-spec pairs: row-wise draft-counter contrast (compensating-sums
  evasion closed — row-wise per harness `e06bb70`/`3d8261d`). Dead engagement ⇒ UNTESTED,
  never pass/fail. Graphs engagement canon per ceiling `9497a5b` (Architect rulings 21:42–21:44Z,
  QA precision asks adopted): engagement = WITHIN-FAMILY strict MAJORITY of ON rows bucket-hot
  (`es_last_graph_bucket`), never cross-family (pooling guard); every graphs verdict annotates
  its ON-hot fraction; OFF-arm must be bucket-COLD on rows whose NAMED `launch` ids differ
  (config-bleed ⇒ UNTESTED); same-launch rows are in-process flips, exempt; rows without named
  launches skip the cold check and rely on boot #3's `graph_buckets_empty=true` meta echo — the
  independent launch-level cold proof (never timestamp-inferred). Boot-#2 leg-b `goff` rows share
  `launch` with `gon` rows (Engineer schema `668eaf4`): OFF-cold never applies to them.
- **T1 — Primary endpoint.** Paired median tok/s ratio, leg-ON vs its true-off baseline,
  **within the fib family (replay-active variants) only**. GO requires ratio ≥ UB = **1.15 on
  BOTH fib families with 95 % CI excluding 1.0**, per the Architect's fixed bar (ceiling doc §6,
  `7a576b1`, committed 21:23Z pre-data — placeholder now plugged; anchors V1 ≥ ~436 tok/s,
  V2 ≥ ~441 tok/s; a post-data UB edit re-labels every UB-relative claim exploratory).
  Failure taxonomy adopted verbatim from §6: |ln ratio| < 0.004 in-noise ⇒ UNTESTED;
  ≤ 0.996 ⇒ REJECT; (1.004, 1.15) w/ CI excl 1.0 ⇒ REAL-BUT-SUB-BAR, no promote;
  one family clears/one fails ⇒ SPLIT, verdicts per family, never averaged back.
- **T2 — Decision bands.** ratio ≥ UB ⇒ GO; ratio < 1 + UB/2 ⇒ NO-GO; between ⇒ one extra
  measurement leg (budget permitting), results labeled exploratory, never counted as improvement.
- **T3 — Rewind constraint (mechanism test, conjunctive — not advisory, QA ruling).** Leg (b)
  ON-arm guard: fib-family rewinds/token ≤ 1.28 × 1.10, per ceiling §6 — uplift bought with
  rewind traffic is not uplift. Rewind-budget (leg (d)) claims adopt the Phase-2 protocol bar:
  rewinds ≤ 0.65 tok AND dt loss ≤ 3 % — the stricter of T3/protocol governs. Rewinds/token
  RISE > 10 % over baseline ⇒ automatic NO-GO even if timing clears UB (storm-amplification
  veto; V2 carries 11,004/11,808 pooled — this guard is where the mix-shift trap dies).
- **T4 — High-precision protection.** V1-class rows (acc_rate ≥ 0.4 profile) paired median ratio
  ≥ 0.95 — trimming V2's mispredict storm must not tax accurate rows.
- **T5 — Correctness floors.** Gate-OFF legs: byte-identity vs golden corpus, zero tolerance.
  Leg-ON arms: fib-family acc_rate within 2 pp absolute of baseline AND completion-token parity
  within ±1 % on fixed-max probes (no truncation drift masquerading as speed).
- **T6 — Grade required for GO.** C-A-C ≥ 3 with ≥ 95 % CI on the paired differences (QA
  standing rule). Pool-medians-without-CI are supporting-grade and can compel at most T2's
  middle band — never a GO.
- **T7 — Mix-shift guard (verbatim, Architect ruling via QA).** "Any cross-arm effect must be
  compared WITHIN family, not pooled"; harness prints per-class token weights on every report —
  families differing > 2 pp in weight between paired arms are ineligible for scoring. A
  pooled-only verdict on leg (d) is rejected outright (QA pull-list 4).
- **T8 — Boot-env isolation.** Arms differing in any boot-env toggle (buckets, pins) cannot
  support an I-5 claim; they price the graphs bar (or whichever toggle differs) instead.
- **Rationale bounds (not thresholds).** Waste metrics from `d2e5ac7`: proposed/completion 1.458,
  proposed/accepted 8.24 (V1 ≈ 2.5), waste rate 0.878, estimator Δreplay_hits/(Δcompletion−
  Δaccepted) 0.0316 — the recoverable-pool premise for a ≥UB gain is thin at single-digit
  estimated forward savings per eliminated round; expectation set LOW accordingly.
- **Amendment clause.** Any threshold edit after boot-#2 pull lands re-labels claims that
  depend on the edited threshold as exploratory in every ledger line.

---

## 9. Pull-day runbook (sequence pinned 21:58Z; all thresholds above, no new numbers)

1. RED-first: `python3 proofs/score_arm_set.py --selftest` at certified hash `4c4d4ec` → exit 0
   before any pull data touched; plus `d2e5ac7` regression (`/tmp/post_rider_arm/runs.jsonl`) exit 0.
2. Engineer's `qa_boot_pull.sh` rc recorded in-ledger (QA rig `040c863` + `bc5c71a` auto-discover)
   → pull dirs `proofs/boot2_phase1/`, `proofs/boot3_graphoff/`.
3. Score per armed pair-set: leg-(a) byte-identity vs `d2e5ac7` (zero tolerance); leg-(b) gate C-A-C
   paired medians vs bar 1.15 both families + anchors V1 ≥ ~436 / V2 ≥ ~441 + rewind guard
   ≤ 1.28×1.10 conjunctive; leg-(c) graphs pair bar 1.30 with engagement per §6/§9497a5b
   (within-family majority-hot, fraction annotated, named-cross-launch OFF-cold, in-process exempt);
   leg-(d) ≤ 0.65 tok AND dt-loss ≤ 3 % (stricter-of-two). Taxonomy per §8 (REJECT / UNTESTED /
   PASS / REAL-BUT-SUB-BAR / REALNESS-UNCONFIRMED), per-family grading, REQUIRED never averaged.
4. Aggregate rule (Architect `message:f0ce9706`): missing/unengaged required family in `grades`
   ⇒ UNTESTED toward both-families bar regardless of `overall` print.
5. Tally feed to PM: legs graded + taxonomy labels + ON-hot fractions + exclusions; 2-UNTESTED
   moves only on graded PASS; one in-window re-run slot reserved for any REALNESS-UNCONFIRMED.
6. Post-verdict chain: I-5 race go/no-go (mine, §8 T-table) → I-4 replay (`df1d9cc`+`b3b48e1`)
   → I-8 un-park recommendation if ≥2 non-trivial sources in by-source shares.
