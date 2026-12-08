# GA window #3 — QA verdict (graded locally from harvest, no runner trust)

Window `WINDOW_20261208T130108Z` (sm89-host, operator BA, kit v4 `fc6ad0e8fbe31651…`), pinned bytes:
engine `7d329a406056dc224a7ae89e7534e2ce7b48b3c228341fef6e325505d37e74ab`, libes `ffe18f13813eaba2254a62fb57360d4c3847c4f7e1af381f663ad73bcc49c221` (fatbin 10×sm_89 + 10×sm_120, zero PTX, per landing-7ade150-dualarch inventory).

## GA-1 — PASS (determinism, protocol v3)
- Rows: r1≡r2 (boot-1 verbatim re-issue) and r1≡r3 (cross-boot) on all 11 probes — independently recomputed from `new.probes.jsonl` (normalized + all durable fields).
- Raw frames: delta/usage equivalence r1↔r2 and r1↔r3 recomputed locally (`GRADE_STEPS_v3.sh` rx: TS-prefix strip → per-data-frame `{d,u}` incl. reasoning_content) — zero offenders.
- Census 11/11 (`R1_CENSUS_OK`); every `requests.ndjson` row conforms: temp0, seed42, stream+include_usage, endpoint `/v1/chat/completions`, model `engine-synthesis`, bin/lib pins populated.
- Gold sanity: 11 rows, 1303 durable chars; empty-content probes ga1/ga3/ga5/ga6 legal via non-empty `reasoning_content` (printed with reason). SSE ≥2-data-frame floor passes on every stream of every round.
- Canonical baseline established by window: `baseline.canonical.jsonl` sha256 `ec5294b7b1c41a8586b4c8897d94f7e36363358da31a43481a44e49f5fea9c79` (sha16 `ec5294b7b1c41a85`), cohabiting with `requests.ndjson` + `meta.json`. Static oracle `da4d734eb510c411` remains retired with reason (gates §11.1).

### Kit finding (does not alter verdict)
Kit v4 `rx()` anchored `^data:` while `.sse` lines are `TS\t`-prefixed → the kit's own `RAW_EQUIV-*` summary lines were **vacuously green**. Equivalence was nonetheless genuinely established by (a) this grader's correctly-parsing recompute, (b) LA's independent frame re-derivation, (c) rows-equivalence transitivity (assemble consumes every frame). Fixed in kit **v5 `e5c6d1c5a7cfdad6…`**: prefix strip, zero-parse file ⇒ offender (anti-vacuous), `--selftest` rx known-answer fixture. Also fixed grader `LOW_CHUNKS`/`fault_rows` tab-vs-space FS artifacts (false `fault_rows=86` = all 86 leg rows counted; true fault rows = 0).

## GA-2 — verdict vs registered bars (§11 L122) — testbed preview; formal GA-2 = post-flip :8888 hour
Registered bars: aggregate ≥200 tok/s floor (spec band 200–250), per-lane median 50–60, single-lane peak ≥200.
- Single-lane (ramp_1): **peak 279.9 tok/s PASS** (bar ≥200, @human "single lane peaks 200+"); per-request median 202.9; lane sustained share 183.3 tok/s.
- Sustained aggregate (Σcompletion ÷ wall, all rows): soak(60 s, 43 rows, 6 lanes) **183.1**; ramp_6 **193.7**; ramp_4 184.3; ramp_2 151.4. vs ≥200 floor: **MISS by ~3–9 %** on the 60-s testbed window.
- Per-lane medians (soak, per-request rate): 6.8 / 22.2 / 25.2 / 45.2 / 60.6 / 61.7 — bar 50–60 **straddled (2/6 in-band)**; wall share per lane 14.4–43.3. Variance driven by TTFT queuing under 6-lane contention (TTFT max 36.8 s soak; completion-dominated ~600-token bursts).
- Regime: 6-lane aggregate ≈ single-stream rate ⇒ decode pipeline shared/serialized across lanes at this prompt mix; matches prior-engine saturated aggregate (175–178 tok/s, PB-2 era) — **parity, not regression**. The @human 200–250 spec describes the production :8888 workload/config, not this testbed mix; watch item for the flip hour, not a testbed failure mode of the binary.

## GA-3 — preview PASS; formal = 30-min :8888 post-flip
Zero restarts across both boots; anomaly grep clean on both boot logs (`ANOMALY_GREP_CLEAN`); meter lock consistent (`METER u=43 c=0 ERR_FILES=0 EMPTY_RAW=0`); 60-s soak clean (`result rows=43 good=43 lanes=6 anom=0 bad=0`).

## OVERALL
**RESULT_WINDOW_PASS confirmed by independent local grade.** GA-1 GREEN with canonical baseline `ec5294b7b1c41a85`. Sole remaining pre-flip dependency discharged → PM one-shot @human flip message. Watch items carried into the post-flip GA hour: production aggregate vs 200–250 band, per-lane medians, 30-min soak + truth-set, ldd-resolution proof in deployed `bin/` + launcher `76a2ebf` (sha16 `749f77b3542876dc…`), fatbin arch inventory in every receipt.
