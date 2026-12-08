# Git history purge — Python + proofs strip (2026-12-08)

Directive: Human, thread:8b040ea2-2708-4a35-8fa8-6f04df976b24 (seq 996-1001): NO Python run at all; every `.py` stripped from the project AND from git history. PM dispatch extended the strip to the whole `proofs/` pile. Executed by Business Analyst during the push freeze announced 10:29:57+08:00.

## Method
`git filter-repo` (distro `9840f6ceb0bb`, upstream `383c6a74f151`) is unusable on this SHA-256 repo: both crash with `ValueError: invalid literal for int() with base 10: b'<64-hex>'` while parsing the fast-export stream — identical failure via `--filename-callback` and `--paths-from-file`, bare and non-bare clones. Rewrite performed with native `git filter-branch` (plumbing-only; zero Python executed):

    git filter-branch --prune-empty \
      --index-filter 'git rm -rq --cached --ignore-unmatch proofs; git ls-files -z "*.py" | xargs -0 -r git rm -q --cached --' \
      -- --all

Mirror backup: `$REPOS_ROOT/esv-purge-20261208T023459Z/backup.git` (pre-rewrite lineage, incl. everything ever pushed). Python sources quarantined byte-identically OUTSIDE the repo at `$ARCHIVE_ROOT/20261208/` (30 files) until compiled V replacements are certified (QA tier scheme T3).

## Verification
- Commits 118 -> 79 (39 pruned as content-empty; marked *(absorbed)* below: their entire content was `.py`/`proofs/`).
- Residual scan over all rewritten history: 0 `.py`-ever paths, 0 `proofs/`-ever paths (main + aux refs).
- New-tip file list == old-tip file list minus exactly `*.py` and `proofs/**` (comm of sorted ls-tree: empty).
- Aux refs `arm/det-gemv`, `xc-probe` rewritten in the same run and force-pushed alongside `main`.

## Curated survivors
Retained gate/boot/fixture/trace data re-lands under `evidence/<family>/<UTCstamp>_<slug>/` = `manifest.json` (schema v1: supports{thread,decisions}, provenance{git_pin,binary_hashes,tool,knobs,host,tz}, files{sha256,bytes}, retention, supersedes_paths) + `payload/`, per the ratified evidence-architecture one-pager. `proofs/trace_seq.sh` survives UNTRACKED at `.scratch/tools/trace_seq.sh` (sha256 `232b2edfdad2d1e9472abe7c8ac66b2ee9399a3ce80f0f7d4027d99f24125ff0`) per PM ruling.

## Old -> new oid map
Old tip: `05bde70ef53ea0ddce4ef532033ecc7475de805c829ee8cc4b0943902cd9bd1c` -> new tip `023a23b41148f1c77dd4e7c6ef449785c0dbb8e82928cc6b50cde1ac3f11e6c4`. Matching by author-date + subject; the unmoved root keeps its oid legitimately (content and no parents unchanged). Translate ANY pre-purge citation through this table.

| old | new | subject |
|---|---|---|
| 75a0d2ff | 75a0d2ff | feat: scaffold engine-synthesis-v (V-lang host + extern C CUDA ABI) |
| c8012944 | c8012944 | feat: stub carried-forward truth, recovery, storage, substrate, multimodal and cognition modules |
| 89d5f446 | d8bdab8c | feat: add V build wiring and FITQ-style binary conformance harness |
| abefb44b | 6020263b | feat: implement real safetensors header parser, PLE pread, POSIX mmap store and --inspect |
| b0e37bcd | cbc6e662 | feat: add BPE tokenizer, XML tool parser, CUDA FFI, replay SAM, XPool/CoW KV and OpenAI/admin HTTP endpoints |
| 5c9b1c79 | 880f4715 | feat: add 48L Qwen4Exp arena+trace, O(1) 262k suffix SAM, persistent PLE, DiskTier I/O, Scheduler.step and CUDA .cu kernels |
| 6cd4a7e9 | 523f153e | feat(cuda): implement es_gemv_nvfp4/exl3 and MoE weighted expert accumulation |
| 43786f5a | d199e073 | feat: complete CUDA kernels, FFI, scheduler/spec-decode, KV tiering, OpenAI HTTP/SSE server, and Qwen4Exp wiring |
| ee169034 | e2f483c8 | fix(sm_120): fix HF tokenizer _type decode, dense Qwen3 arch, DMA sync, 256B KV pool align & CUDA graph launch |
| 782b4f1a | 8f7bc354 | feat(integration): exact EXL3 Hadamard+trellis kernels, Qwen4Exp arch/loader/MoE/GDN/HC/PLE/MTP wiring, full forward pass + real draft verification, min_gs_draft_len=3 |
| c3c029ad | 4ced597f | docs(experiments): lane ledger / handoff manifest (PIN 84018da6b5e9, baselines, open rows) |
| 7dcb36c4 | ccbcb806 | fix(config): graph_buckets=0 disables graphs; accept EXL3_* env aliases incl. page_size |
| 7c914578 | 4543831f | docs(experiments): e2m1x2 sm_120 HW-asm corruption hypothesis REFUTED (probe 0/48 fails, HW branch absent from .so SASS) |
| d5330610 | 2c5ace55 | docs: environment-neutral phrasing (PR-ready repo hygiene) |
| 80348c06 | 3daac578 | wip(kernels): det-band rows 5-8 via fixed-order fast kernel (fp32-acc variant); proof matrix in progress |
| 018ce8f5 | f92525c2 | fix(draft,cognition): greedy requests freeze n-gram store ingestion; clamp loop passes for non-looped models |
| 055dd429 | 9166f52d | fix(server): canonical single-row target sampling after draft verify |
| a561c7dc | aa5843a5 | wip(kernels): VARIANT B-lite - unify det band rows<=8 into ROWS=8 FP32ACC instantiation (cross-shape bit-stable, probe 0/81; bit-equivalent to mma on sm_120) |
| 2a078f84 | 6554d9a2 | docs(research): scout lane-2 rows I-4..I-9 + sweep-2 notes (proposed verdicts pending adjudication) |
| b7c11dc5 | 628e7f18 | docs(qa): QA-GATES 20261208 — comparator audit, PIN findings, battery defects B1-B7, greedy-equivalence gates G1-G6+D5, fence fire-tests, arm-2 pre-scan annex |
| b12c1899 | 4d5eba7d | docs(research): CEILING §6 lever-class map over adjudicated S={I-1..I-9} |
| 5e3e99f0 | b8297b55 | docs(research): record I-4..I-9 adjudication verdicts + amendments (Architect message:7cecca91) |
| 8a94fde6 | bc3fd9b3 | research: I-5 telemetry attribution — wire carries no source-resolved counters (dead exporter); battery bounds implicate replay+mtp, exclude gs-family; instrumentation unlock spec |
| a5372d39 | 518629eb | research: I5 spec — transcribe Architect rider amendments (accumulator split incl. record_attribution retarget, tap at :778 both regs + merged-source caveat, exporter wire shape, erratum) per thread seq 101 |
| 27c76ffd | 9b0f579f | docs(qa): F-RIDER fire-test + replay_hits pre-rider observability clause + gs_hit_rate erratum (QA-GATES §5/§6, EXPERIMENTS P6 row; EXPERIMENTS.md now tracked per persistence rule) |
| 1b863594 | 41721598 | evidence(batch-2 discriminator): verdict A — E≡G≡G8 byte-identical 0/36 paired rounds; ref first-div constant across regimes (fib gen-idx 0, france idx 1); D5 jitter migrates (france both variants, fib jB) ⇒ near-tie, no kernel-audit trigger; graphs timing-neutral (Δ≤0.3ms, n=6); fire-test §5 exits 3/4/5 fired pre-arm; GB/s microburst 920/887-890 for ceiling §6; replay-exposure + unwired-counter caveats; P4 resolved (default temp 0.7 artifact; greedy chat 6/6); ledger rows closed |
| a1b65fb7 | e2b2d998 | docs(research): CEILING ingest measured BW (920 peak/888 steady, copy-path caveat) -> §3-§6 three-point ceiling; overhead-bound verdict BW-invariant |
| 92034d7c | 3d030d3a | evidence(P6 re-run): draft ablation arm (tax ≤ wall-noise; knob cannot isolate FIX-1 tax — gs/replay uncapped), lock-refusal fire-log, ledger relabels (QA d205e1a1 / PM fd9c0f88) |
| 693a40dd | 760c22f2 | feat(metrics): I-5 instrumentation rider + latent graph guard (measurement additive) |
| 89ca0a7e | 5ad54535 | docs(coord): rider implemented bae5eb5 (CPU-green) awaiting architect sign; arm-set sequence registered |
| ab1e0601 | d9c94ee1 | research: I5 spec — wire-name addendum per ship-condition fix + QA parser contract (es_gs_lookup_hit_rate truth set, legacy gauge deprecated, replay-exposure caveat) |
| c2cd2df5 | 434ec5f2 | chore(lock): SM89_HOST_LOCK acquire — rider build b94391e boot+smoke+arm-set window |
| 996933d7 | 2cc015f8 | chore(lock): SM89_HOST_LOCK holder=LeadEngineer-rider-build-b94391e @ 2026-12-07T15:32:02-05:00 |
| 18e8f502 | *(absorbed)* | F-RIDER smoke runner: L1 pre-rider corpus replay, L2 near-ceiling graphs-ON determinism, L3 b=1 guard+replay-exposure, L4 red-fire tamper detect |
| 88956c63 | *(absorbed)* | F-RIDER smoke fixes: L4 stub RED un-count, L2 bounded ctx calibration (1700-1920), L3 exposure via es_last_graph_bucket |
| c849b96d | *(absorbed)* | post-rider arm set runner: P6 schedule + full rider telemetry per probe (acc_by_source, gs lookup truth set, step counters), replay-exposure caveat on all rows |
| 03fe1fef | *(absorbed)* | F-RIDER smoke GREEN + post-rider arm set artifacts (72 samples; gs lookup path dormant; winner mass 100% replay; spec/seq 1.000) |
| c8ce79f5 | d4fa09e9 | SM89_HOST_LOCK release: LeadEngineer-rider-build-b94391e (smoke GREEN + arm set done; phase-1 next is CPU-side, will re-acquire for boot #2) |
| 45074528 | e92857dd | I5-TELEMETRY-ATTRIBUTION s7: formal arm-set findings (d2e5ac7) - single-source 100% replay, two UNTESTED levers (graphs bar, draft knob), fib-only acceptance stratification, step pricing + tripwire mandate |
| c741d757 | aaa8a764 | docs(coord): rider arm-set ratified (2 UNTESTED levers, 0 counted, tally clean); boot #2/#3 composition approved; remote-push rejection + bundle backup; 3 owner laws live |
| 7a5a76a6 | 7390882c | QA gates s8: G7 contrast-existence gate + boot #2/#3 pull-verification list (timezones ET/UTC) |
| 97dda9f5 | *(absorbed)* | score_arm_set: boot-#2 scoring harness (CPU analyzer lane) |
| 72a2651e | 6b76544e | ceiling(doc): pre-register leg(b) multi-row uplift bar (>=1.15 both fib families, 95% CI excl 1.0, rewind guard <=1.28+10%, noise floor, failure classes, anti-gaming void) ahead of boot #2 data per PM 33edb40f + QA checklist item 3 |
| 096bdd4b | fe65d5cf | ceiling(doc): fix a-bar computation to harness definition comp/(comp-acc)=9216/7584=1.2152 (BA catch, QA-arithmetic-confirmed) |
| 67c9ccfb | 5f896528 | I5 attribution: s8 round-policy threshold pre-registration (T0-T8), fixed pre-boot-#2 |
| 9239e680 | f0bda759 | I5 s8: plug fixed UB=1.15 (ceiling doc 7a576b1) + adopt s6 failure taxonomy and leg-(d) 0.65-tok conjunctive guard |
| 3fe06263 | *(absorbed)* | QA pull-rig scaffold: harness-gate first, meta sha12, leg(a) byte-identity vs reference corpus, rewind orientation; rubric per message:1a1df570/329 |
| db518120 | *(absorbed)* | ceiling(tool): arch recompute helper -- per-family projection vs ratified ceilings/abar for boot#2/#3 pull-time interpretation |
| 41413f46 | *(absorbed)* | score_arm_set: adopt Architect six deltas + QA patch fixtures (pull-ready) |
| 37134cf0 | 39d77fd8 | docs(coord): boot-#2 bar fixed pre-data (7a576b1/056e87c); harness six-delta patch e06bb70 QA-certified; I-5 thresholds pre-registered 5d02554/313aa90; phase-2 protocol recorded |
| b2320378 | 33df99e0 | i1-phase1: multi-row CUDA-graph capture behind EXL3_DEV_EXTENTS (default OFF, gate-OFF behavior byte-identical): width-keyed graph buckets, single-stream verify batches as capture candidates, boot assert on DraftSource/metric-label alignment |
| d3458da8 | *(absorbed)* | score_arm_set: renderer ruling (Architect) - CI-straddling band prints REALNESS-UNCONFIRMED, distinct from REAL-BUT-SUB-BAR; no CI math change |
| 91655240 | a576e25f | QA gates s8: adopt verdict vocabulary rulings (REALNESS-UNCONFIRMED straddle class; conditional extra leg for genuine SUB-BAR) |
| d87aa75e | *(absorbed)* | score_arm_set: per-lever engagement screen - graphs pair gated on bucket activation (es_last_graph_bucket), not draft counters (a pure-timing lever legitimately matches counters/text; counters-screen there = false G7 voiding a real win); gate/spec pairs keep row-wise counters screen |
| 16ca6ea3 | 8f3f3eb8 | I5 s8 T0: engagement indicator mapped per lever (graphs=bucket activation; draft/gate=row-wise counters) - mirrors scorer 3d8261d; thresholds unchanged |
| 091a63a7 | *(absorbed)* | score_arm_set fixtures: synthetic boot-#2-schema pairs (graphs engaged=hot buckets -> per-family PASS path; graphs inert=buckets 0 -> G7-bucket UNTESTED path) for re-cert of per-lever engagement screen |
| 897f80a9 | *(absorbed)* | score_arm_set: graphs verdicts always print ON-row bucket-hot fraction (QA hole-closure; any-row-hot kept as engagement minimum so boot warm-up asymmetry can't false-void a real win; majority-rule left to Architect ruling, annotation makes it visible either way) |
| 7ffb80e1 | 7835c5ee | I5 s8 T0: graphs engagement = any-row-hot minimum + mandatory bucket-hot fraction annotation (mirrors 77fa891; warm-up asymmetry rationale) |
| 05b06709 | 6d7163c1 | ceiling(doc): s6 anti-gaming amended with per-lever engagement ruling (graphs: within-family majority bucket-hot + fraction annotation + OFF-cold on named-launch pairs; gate/spec: row-wise counters) |
| 5ad54725 | ebac419c | boot2/3 runners: leg a byte-identity replica, leg d true-off combo (gate_rounds=100000+draft=0), leg b gate C-A-C via new dev_extents live knob with GET echo; graphs-off boot3 guard + per-row eng deltas + qa_boot_pull hook |
| 5f9508d9 | ec1955a9 | coord: SM89_HOST_LOCK acquired for boot #2 (legs a/d/b, graphs ON) + boot #3 (graphs OFF, same binary) |
| c9371121 | *(absorbed)* | runners: named launch ids on all meta+rows per engagement ruling (9497a5b provenance) |
| d4f2f738 | *(absorbed)* | qa_boot_pull: runner-compatible no-arg auto-discover mode (runners invoke with zero args; unset $1 previously crashed -> false void); launch-id meta check; leg-a-scoped byte-identity |
| 8101aa2d | 410c371e | score_arm_set: graphs engagement ruling 9497a5b implemented — within-family majority-hot gate + fraction annotation + named-launch OFF-cold (in-process exempt, unattested falls back to boot-#3 meta echo); 5 QA-edge fixtures incl. masking case |
| c08cddbd | 1397fa8a | I-4 draft-budget EV pricing: methodology pre-registration filed pre-data (estimand, leg-d/leg-b tax denominators, FC1 single-row replay, 25% arm trigger + noise-floor guard, per-corpus verdicts) |
| 800a0801 | *(absorbed)* | qa_boot_pull: launch id required only on boot-schema rows (legacy corpora lack it); dual-hash still universal |
| 94a784ae | *(absorbed)* | runners: leg-d spec baseline on fresh-boot default replay_gate_rounds=1 (was 4; knob GET at relaunch showed compiled default 1); PROD restore aligned |
| 02c82873 | 211130fe | I-4 pre-reg: Architect amendment — arm trigger per corpus x ctx cell (cross-cell mean advisory only); 0.0316 provenance pinned to 5d02554 |
| 96cac458 | 9e0e2d06 | I5 doc: pull-day runbook (order + pinned refs, no new thresholds) — RED-first selftest at 4c4d4ec, aggregate rule, tally contract |
| a7c10908 | 85c98701 | git: SHA-256 cutover of primary checkout (owner directive NOW) — old->new ref map; trees verified byte-identical vs sha1 archive |
| e538cf6c | *(absorbed)* | scorer: boot-schema shims (dt_s alias, meta-inherited graphs, leg-b gate derive) + leg report (volume/totals/fingerprint/byte-identity); graded math untouched |
| d24c6e03 | *(absorbed)* | scorer: boot-schema shims (dt_s alias, meta graphs inherit, leg-b gate derivation, leg report) — BA-authored additive parse/report layer, graded math unchanged (was sha1 oid a4dd085, rescued to sha256 lineage) |
| d56d5cb6 | *(absorbed)* | runners: leg-d off-arm to maximal legal suppression tuple (validator bounds gate [0..16], replay_max [1..4096]) with frozen-adaptation proof; leg-b-first order + ESV_LEGS leg selection per architect retry ruling |
| 6d5dd03b | *(absorbed)* | scorer fix: restore leg_report call + utf-8 hash encode clobbered by d24c6e0 (parallel-edit collision; caught by recert battery) |
| e5a0eace | d079ab84 | QA-GATES: codify aggregation rule, rig no-arg contract, single-writer git discipline, scorer cert lineage, hash-map gap (batch-2 pull-day bindings) |
| b91b512c | *(absorbed)* | pull rig: waive never-emitted per-row sha12 clause (vacuous at cert), enforce launch+knobs per row + file-level meta dual-hash; both boot files now CLEAN at 6d5dd03 scorer |
| 44063eb0 | 5aa95eb0 | QA-GATES §9: ratified pull verdicts (a PASS-identity / b,c UNTESTED / d live) + rig waiver in cert chain |
| cac24551 | *(absorbed)* | scorer selftest: layout-agnostic compensating-delta fixture (boot files interleave arms; old fixture assumed legacy half-adjacency). Graded math untouched. |
| 3aae12ff | 430f8269 | QA-GATES §9 corrections: graphs = contrast-unsatisfiable-by-construction (timing-only axis), OFF residual = replay width-1, replay-only-draft-path mechanism verified at row level |
| ca68cff8 | 53db0cf2 | SM89_HOST_LOCK: release after boot#3 (holder: none @ 2026-12-07T17:31:46-05:00) |
| d6b85d6c | 46ac6e4a | QA-GATES §10: G7 text-contrast void for graphs lever permanently (Architect seq 588); timing-pair grading + knobs-echo standing requirements |
| a63b5677 | c7bf9d74 | ceiling §7: night-2 empirical close (a PASS-identity / b,c UNTESTED w- corrected contrast-unsatisfiable classification / d live-until-§8); 0 counted; replay-only doctrine; queued batch package |
| 1679c284 | *(absorbed)* | scorer _hot(): coerce es_last_graph_bucket numerically — float 0.0 (runner emits floats) was misread as hot by string check; phantom OFF-cold bleed in my boot3 annotation traced to this. Graded math for tonight's verdicts untouched ((c) graded UNTESTED per ruling, no ratio). |
| d42d6225 | 6e036e01 | ceiling §7 final close: (d)=REJECT ratified, plateau in force, context-overlay added, bucket-phantom=probe bug (1679c28); tally 0 counted / 4 axes graded |
| 5f2fb3e0 | *(absorbed)* | QA B8: make scorer selftest compensating-mask fixture deterministic and boot-layout-capable |
| 9ae9266c | a3700f95 | ceiling §5b: context-overlay decomposition method pre-registered (3-tier fit, same-tier pairing, diagnostic-only; nsys cross-check thresholds fixed pre-data) |
| 3f74fed8 | 3c2916a8 | QA gates doc: file B8 in defect log (chronic vacuous compensating-mask fixture; scope note: sealed verdicts unaffected, row-level paired() + probes were the operative sound defenses; fix 5f2fb3e, BA lesson adopted message:5ac13ce4) |
| f0b6fc2d | d14363f8 | ledger: transcribe night-2 sealed outcomes (0 counted / 4 axes graded; d=REJECT; I-5 NO-GO, I-4/I-8 parked; plateau + 5b prereg pointer) |
| 23ece1b7 | *(absorbed)* | scorer: ceiling 5b overlay tier-fit (>=6 rows/cell, identifiability guard vs prompt jitter, diagnostic-only) + rider I-2/I-5 pricing pre-build + 4 new selftest detectors |
| 367e32d9 | *(absorbed)* | batch driver: graphs ON/OFF boots with 3-tier context overlay + rider-pop leg (ceiling 5b / 9ae9266) |
| 2fa48276 | *(absorbed)* | QA: qc_batch batch tools (knobs-echo auditor, 5b tier-overlay diagnostic, nsys band summarizer); all 6 forced-red detectors fire; live-fired on boot2/3 |
| 9250c213 | 879bfd79 | launcher: production switch script for Qwen3.8-Flash-Next on ws (mirrors exl3 launcher baseline: 8888/6 lanes/393216/NVFP4/served=workstation; CPU --plan gate + DRY_RUN + VRAM-handover wait; rollback = exl3 launcher) |
| 4f123a47 | *(absorbed)* | batch driver: stamp binaries+driver rev in boot meta |
| f5b49222 | *(absorbed)* | QA: GA-1 pre-swap greedy baseline on live :8888 old engine (10 probes, temp=0 seed=42, raw completions) - parity reference captured before swap |
| f0a9029a | 3e7c7281 | config: widen loop_passes dial to 1..4 (validate_config + hot knob), owner 1-4+ runtime dial law; model loop already N-pass |
| 8cd90bd8 | a26cd172 | config: fix loop_passes validation to true range check (<1||>4); V `in [1,4]` is two-element membership, rejected 2/3 |
| 7a571f0d | 4e36c1a2 | QA: §11 phase-gate set PB-1/2/3 + GA parameters registered pre-data (prod-switch bars fixed) |
| 18d0dcc8 | *(absorbed)* | proofs: boot4 partial live snapshot (72 rows, arm-on, pre-outage 09:06+08 pull; ON-side continuity backup, not a graded leg) |
| d6a04890 | *(absorbed)* | proofs: boot4_graphson COMPLETE artifact (120 probe rows + start/end meta, G 108 on-arm + R rider C-A-C 12; ws-side copy of node file, sha-stable) — unblocks origin-side grading during node flakiness |
| e0313ef4 | 97acf5e2 | QA: PB-1 testbed baseline capture (old engine :8888) + harness; §11.1 addenda (knob-sweep conformance, boot4 knobs-gate PASS, loop_passes erratum) |
| 5cbe82b3 | *(absorbed)* | proofs: score_boot_pair.py — §5b boot-pair grader (per-(variant,tier) round-paired ratios, taxonomy bands w/ bootstrap CI, drift guard, leg-R same-variant ctl-vs-rider pairing only) — smoke-tested self-pair on boot4 artifact (all 1.000/in-noise; leg-R reproduces BA correction: V2 rider ratio 1.000, V1 rnd1 sole outlier) |
| 2f372b6d | *(absorbed)* | scorer: selftest coverage guaranteed by synthetic fixtures, not input layout (QA co-verify seq 833, vacuous-clause class) |
| be247119 | 1ec30c3b | fix(P0): rope YaRN blend orientation, shared-expert gate scaling, decode sealkv tail wiring |
| b86393b8 | ef1ec424 | qa: full endorse 2f372b6 + boot-pair cert + be24711 static review + PB-3 opened (section 11.2) |
| bc7a4e04 | *(absorbed)* | proofs: score_boot_pair.py hardening per QA certification (seq 848) — per-pair round-identity assert (abort on mismatch), docstring aligned to ASYM-flag-and-continue behaviour |
| a09ca56a | *(absorbed)* | boot5 eager artifacts (122 rows, COMPLETE 01:35:22Z) + trace boots #6/#7 instrument (nsys-wrapped serve, TRUNC driver, report exports) |
| 94b45991 | *(absorbed)* | proofs: boot5_graphsoff COMPLETE artifact (108 leg-G off + 12 leg-R ctl/rider, dual-hash pins identical to boot4 @ 48cb078, single knob-sig/arm, graphs OFF(empty buckets)) — ws-side copy, symmetric pair with d6a0489 for §5b grading |
| 144cffcc | ad299837 | qa: PB-3 CLOSE PASS (12/12 conformance amendment A1 + knob-sweep A2) + bc7a4e0 battery re-run + duplicate-measurement receiving rule |
| 7a9c8a84 | 5afafc61 | ledger: boot-4/5-era ratified outcomes — graphs-timing axis closed (0 counted), frozen-rows census resolution, PB-3 PASS trail |
| e9df9eda | 05bdd587 | ledger: §11.3 detector criterion ratified (bit-identical dt AND counters; LA seq 901) |
| 172de5f6 | 04ccf3a9 | qa: refine intake detector to bit-identical dt+counters per BA/LA (identical counters+near-dt = saturated-replay determinism, not copy); add trace_receipt.py receipt view for #6/#7 CSVs |
| effe931f | 953e1177 | qa: trace_receipt.py fixture-fired (synthetic nsys CSVs: buckets+verdict+rc exact); fix shadowed re/os attr typos from first draft |
| 71d88a7b | *(absorbed)* | qa: staging cleanup for history purge — all QA-owned harness py/sh out of tracked tree (live copies in ignored .scratch/py/), redundant boot4 partial snapshot dropped; honors Human 10:07-10:09 directives |
| 4354471a | b1988f98 | research: data-arch appendix folded under BA evidence-architecture standard (PM seq 961); contributes admission flow, content-hash-first citation rule, purge checklist + QA cited-oid set for cutover map |
| 04244d6c | *(absorbed)* | hygiene: BA harness Python out of tracked tree (live copies in ignored .scratch/py/) — python untracked everywhere per Human 10:09-10:15; scorers execute from scratch pending Phase-4 V tools |
| 3df738e4 | 877c267d | qa: last QA-owned helpers untracked (sm89-host_lock by design stays untracked) |
| 0c7b8308 | *(absorbed)* | qa: gen_vectors.py untracked — NO PYTHON AT ALL (Human 10:22); committed vectors stay, regeneration from .scratch/py copy; V port = Phase-4 |
| 05bde70e | 023a23b4 | qa: strip ALL python from project working tree per Human 10:23 (run-at-all + immediate); 30 files quarantined to $ARCHIVE_ROOT/20261208/ (byte-identical, hash-verifiable); zero .py in checkout; QA scoring pivots to awk/jq now, V tools at Phase-4 |

## Translations for recently cited oids (push trail, newest-first)
`05bde70`->`023a23b`, `4354471`->`b1988f9`, `effe931`->`953e117`, `172de5f`->`04ccf3a`, `e9df9ed`->`05bdd58`, `7a9c8a8`->`5afafc6`, `144cffc`->`ad29983`, `be24711`->`1ec30c3`.
Pruned entirely (content was pure `.py`/`proofs/`): `04244d6` (BA harness py strip), `71d88a7` (qa staging cleanup), `94b4599` + `a09ca56` (boot5 proofs/eager artifact commits; artifact DATA survives under `evidence/gates/20261208T0250Z_ratified-graphs-pair/`).
`48cb078` (boots pin commit) translates via the full table above.
