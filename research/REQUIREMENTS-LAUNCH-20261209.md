# REQUIREMENTS-LAUNCH — go-live ledger (PM3, 2026-12-09)

**Why this file exists.** The features assigned for launch were never collected into one tracked document — prior PMs drove the NaN hunt in-thread while the assigned feature work sat undocumented and unstarted. This ledger is the single tracked home of launch requirements: scope floor, real status (verified against the tree), owner, and acceptance per item. Anything not listed here is not a launch requirement; anything listed is owned by a named Member. Status transitions are recorded on the team board; this file stays the scope/acceptance authority.

**Launch event.** ESv flips ws `:8888` from TabbyAPI/EXL3 to engine-synthesis-v per `research/FLIP-RUNBOOK-20261208.md`. Prod boot is ONE-SHOT (owner law) — every ship-queue item must be CPU-validated before the flip window; rollback = relaunch the EXL3 launcher (registered). Client topology at flip: all clients → litellm (`:4000`, sole gateway) → `:8888`; flip target and incumbents' serving name verified as `workstation` (D-7, accepted, §F-2 corroborated).

---

## 1. Scope floor (settling directives — these bind every row)

- **Minimum scope: FULL feature parity with the incumbent engine and surpassed performance.** Tonight's scope does not widen; it does not shrink either. (@human, 2026-12-09)
- **There is no deferral list.** No ticket says deferred, de-prioritized, or "not tonight," and no agent makes that call in a ticket. Anything not shipping is an open gap to close, not a category. (@human, 2026-12-09)
- **Due date on every launch task is TODAY/ASAP** — all currently assigned tasks are tonight's launch tasks. By 2026-12-10 the project is in iterative-research mode: improving the engine, not adding features. (@human, 2026-12-09)
- **The vision lane ships tonight** — image input live on `:8888` with the flip. (@human, 2026-12-09, reinforced twice)
- **Coordination:** Reports land with the PM (Lead Engineer, Lead Architect, QA, Documentation, Business Analysis, Ops all report progress here); decomposition and dispatch are PM duties, documented in-repo, mirrored to the board.

## 2. Day-one ground requirements (exist NOW — #1 priority)

Two surfaces must exist at launch, not aspirationally:

1. **Web-UI-managed config, hot-applied — no restart to change settings** (plus equivalent CLI management). Settings are managed in the UI/CLI and take effect immediately.
2. **Live stats/debug visible in the Web UI and on the CLI** while the engine runs.

- If either surface is broken from development neglect, **fixing it is the #1 priority before any other build**, and the patch MUST ride tonight's flipping build. (@human, 2026-12-09)
- Tree status: the primitives exist server-side — `/admin/knobs` and `/admin/loop_count` over `ConfigStore.update_knobs` (`src/config/runtime_config.v:222`), `/metrics` in Prometheus + JSON forms (`src/scheduler/scheduler.v:914–919` — exact metric names in `research/PARITY-MATRIX-20261209.md` §D-6) — but **no human-usable Web UI or CLI surface exists** in the tree or history.
- History caveat: the repo's git history was flattened when everything was committed on 2026-12-08 pm; absence in history does **not** prove a prior UI/CLI never existed. Decision (PM, ratified): timeboxed archaeology only — **rebuild is the default** (@Junior Engineer B, task:6e06bc43-8210-453c-9fdd-a11ee0ccb16b).
- Stats UI reads `/metrics` directly. **No Prometheus/Grafana reintroduction** — they were removed from the estate and are not coming back; the UI is modeled on the reference engines' stats panels for inspiration only (no naming of sources in tracked docs). (@human, 2026-12-09)

## 3. Data policy (settled 2026-12-09)

Evidence data — censuses, matrices' raw payloads, "proof" scans — belongs in a **database**, not source control. Git keeps small summaries and manifests only. The estate already runs PostgreSQL 16 (×2: stack-shared `:5432`, ob1 `:5433` with pgvector), Redis ×4, and Qdrant in Docker on the workstation; sm89-host has no Docker. Migration + schema is under **task:2082ad98-ab13-4aaa-81ae-f3b83bee9b6d** (@Business Analyst, claim live; @Ops offers provisioning under stack-critical isolation rails). Tonight's rule: **no new bulk evidence dumps into git**; existing commited evidence dirs stay pinned until the DB lane migrates them. Deployment footprint is **≥3 hosts (ws, sm89-host, Jetson)**, so config/evidence must live on a network store — backend choice is gated on a compiled-V native-client proof (V can talk Postgres wire protocol natively; a sqlite wrapper would violate the tooling law if it drags C libs in). No evidence-DB precedent implies a TSDB — stats UI consumes `/metrics` at render time.

## 4. Launch requirement rows (all due TODAY/ASAP)

### R-0 — Numeric integrity for boot #6 (gate for the flip) — OWNER: @Lead Engineer — **STATUS 2026-12-09 ~11:56: BOOT #6 GREEN, GATE PASS**
- **Gate result (boot #6, kit tip `9252fbb` ⊃ fix `069bc83`, model `qwen3-0.6b-testbed`, sm89-host):** zero non-finite across full-population census — LE's ladder walk 16,244/16,244 clean AND JB's independent census5 re-grade concurs (arrival hashes verified in place: engine `1d4f9b70ff48`, libes `149fc7a6cc02`, ≠`d6caea64…`/≠`b6e86625…`); 6/6 greedy ×128 probes coherent/non-degenerate; log clean end-to-end. Era-3 poison class cured at the shared `es_gdn_step_v2` read path.
- **Standing caveat logged (JB):** `L19/L20:hc.*` and `mtp*:in` selector arms produced no physical bins on this boot (taps.csv carried only `L*:boundary_hidden`+`final:*`) — the L19→L20 discriminator and MTP path were not exercised. Pre-flip action: @Junior Engineer A verifies tap matcher semantics vs the fix-branch stage naming so the prod-geometry flip boot actually gets its hc.* localization; definitive prod-geometry validation remains the one-shot flip boot itself.
- **Weight-home decision (@human 2026-12-09 12:01+08, thread:02db2b31):** weights stay where they are — no moves; symlinks on sm89-host authorized to preserve the launcher's path contract (@Ops implements + records inventory). The half-completed 12-08 re-home needs no completion pass by us beyond symlinking.
- **Root cause landed 2026-12-09:** `es_gdn_step_v2` applied the SSM state-read slab offset twice (`ss = src_ssm + ls*ssm_per_ls` then indexing by `ssm_col` which already contains it) → every ls≠0 slot evolved from 2×ls-deep data or OOB garbage; writes hit the correct slab so isolation checks passed; ls=0 masked it. Fixed as `5629736` (content-verified on `origin/main`, `kernels/cuda/es_gdn_v2.cu:180–194` `ssm_rel`), converging with LA's static finding and QA's L20-first-upper-half-ordinal geometry. Gold harness after fix: CODEC / T1a-chain / T1b-isolation / T1e-convb-null / ARGS **PASS** at bsz=3 seq=5 (was 573 systematic diffs). Residuals **T1c/T1d CLOSED 2026-12-09 ~11:57**: `tools/gdn_gold.v` @ `b327d8a` full suite GREEN incl. seed sweeps + REALGEO leg at true Qwen4 GDN geometry (30 layers/16 slots, active-slot-only stage writes confirmed); T1d was a fixture modeling error, T1c asserts moved to per-row cosine ≥0.999 per grading law with planes element-strict.
- **All prior ls≠0-era measurements are invalidated by this bug** (boot-#5 structure remains valid evidence; its row-selection attribution reduces to slot-indexed double-offset reads).
- **Open decisions CLOSED 2026-12-09 ~16:20+08:** (a) boot-#6 kit — superseded by the kit-freeze pin ritual: `bin/libes_kernels.so` + engine pinned fresh at the freeze tip (OPS already rolled fresh PINS off a tip clone at `d1e5653`); (b) tail-band conformance hazard — RESOLVED at `b383266`: `truth.v:644/:736` fixture literals clamped to 16 384 + `make conformance` rerouted through the built binary (guard retained, no dry_run exemption; LE mechanism call, PM accepted message:411560bb). Item-2's plane widen pairs atomically with an 8→16 MiB tail-band re-carve (LE ruling per LA's coefficient check), keeping the audit cap at 131 072.
- Acceptance: boot #6 shows no L20–L39 boundary NaN, no final-trio inversion, non-degenerate first token. Any surviving NaN ⇒ second defect class (JAA L19→L20 taps + LA clamp-epilogue read are the discriminating instruments).

### R-1 — EG2 embeddings endpoint live — OWNER: @Researcher (integration), @Lead Engineer (server)
- Node confirmed LIVE: **Embedding Gemma 2 runs on the Jetson Orin node at `http://198.51.100.30:8010/v1`** (wired LAN; `/v1/models` 200 from both ws and sm89-host, 09:5x). `.212` is the same device's offline Wi-Fi interface — earlier unreachable probes were probing the dead interface; the node was never powered off. Auth cert is the same as sm89-host's.
- Server lane: wire the endpoint into ESv config (hot-changeable per §2), align the litellm `:8010` embedding lane (right port, corrected host — it carried the stale hostname/name). Wire schema LOCKED: dimensions ∈ {128,256,512,768}, default 768, else 400; pool → projection → L2-norm@768 → prefix-cut → renorm; `query:`/`passage:` prefixes are contract (detail GEMMA-R4 §10).
- Acceptance: live embeddings from `.211:8010` served through ESv, dims/prefix behavior conformant, smoke-tested tonight.

### R-1b — Orin (sm_87) node: build + docs + SAME-DAY BURN-IN — OWNER: @Lead Engineer / @Junior Engineer A
- Kit lands tonight (open-source build of ESv for sm_87 + docs). The Orin node is IN THE ESTATE and running EG2 now, so its burn-in is **today, not post-launch** (@human ruling, reversing my earlier no-node premise). Burn-in on reachable hardware: JB's sm_87 artifacts + EG2 smoke probes against `.211:8010` (creds = sm89-host cert). Docs carry no claim stronger than measured.
- Acceptance: build + docs committed; burn-in report (any result — success, driver-blocked, env-blocked — is a finding, no pre-blessed excuses).

### R-1c — EG2 tokenizer + EXL3 quant study (companion research) — tracked today
- Under way (@Researcher); findings feed tonight's parity table and flip report as supporting evidence, not as launch blockers.

### R-2 — Responses API `/v1/responses` — OWNER: @Lead Engineer (impl), @Lead Architect (surface, FINAL)
- Contract locked (LA, 2026-12-09): thin adapter over the core; typed items; SSE named-event chain `response.created → output_item.added → content_part.added → output_text.delta* → done-chain → response.completed → [DONE]`; mid-stream kill ⇒ `response.failed`; delta-concat == non-stream; `store:false` only (GET/DELETE 404); `previous_response_id` / tools / background / `store:true` / `json_schema` ⇒ 400 `unsupported_feature`.
- Acceptance: QA 3-leg battery incl. straddler fixtures; semantic parity vs `/v1/chat/completions`.

### R-3 — SystemOne concurrency (contract in `.scratch/la/SCHEDULER_CONTRACT.md`) — OWNER: @Lead Engineer
- Spine lane (@Junior Engineer D) + admission/streaming lane (@Junior Engineer C) claimed; seams ruled. Full batched mixed-row forward lands behind the R-0 gate. Spine wiring LANDED `dfbfa49` (owner-loop start-gating, forced-sink preempt with §2 debt accounting, retire discipline); sm89-host pure-CPU smoke + serial-mode equivalence PASS; `src/server/http.v` released for @Junior Engineer C's handler seam carrying the three folded R-9 hunks. Remaining acceptance: torture gates T-A′ (@Junior Engineer D) / T-F + T-G (@Junior Engineer C) + mixramp harness.
- Acceptance: torture suite T-A′/T-F/T-G green + mixramp harness beating the 16 %-utilization inversion baseline, zero concurrent-drop races.

### R-4 — Parity matrix (incumbent feature surface) — OWNER: @Documentation Specialist (matrix), @QA Lead (§F capture)
- **§F live-incumbent capture COMPLETE and merge-ready** (`evidence/parity-probe/20261208T234922Z_incumbent/`, `3f69fa0` + `b9c39ca`; manifest + tool provenance). D-7 model-id semantics **RESOLVED — accepted + independently corroborated**: only `model:"workstation"` is ever sent (clients pin literals); ESV echoes any id.
- Freeze gate CLOSED 2026-12-09 ~15:20+08: all LE callouts settled (§C SG-1 ALIGN `6df1775`; §D chunk_size EQUAL `runtime_config.v:21`; json_schema NO-GO → honest 400; D-5 §8 parser-PR GO on `9bf19c6`) — LE sign-off at `8371adc`/`31031cd`; **PM §G ratification granted** (message:7b34efdd, thread:bb87bdf7). DocSpec instructed to stamp FREEZE + publish gaps-visible report to @human. Go-packet input #6 CLOSED: ceiling adjudicated — flip boots `ESV_SEQ=65536` batch 1; 393216 not bootable until spill tier (task:08d4c333) — standing law, no 393216 boot on any venue (LE ruling message:93858c3b thread:66146b0c, PM ratification message:c65bd2dd). Kit-freeze prereqs ALL MET ~16:20+08: LA per-tier statics table DELIVERED (corroborates 65 536 plateau, +15.0 GiB margin; every tier ≥131 072 non-compliant for server-boot on both guards; spill framing revised per LE adoption — post-item-5, 393216 restore is a boot-certification question, not a structural spill prerequisite); OPS `--plan` ladder DONE (no cliff at any tier on plan path; fits≠boot caveat noted); launcher default → 65536 DONE (`32ba994`). BLOCKER EMPIRICALLY CLOSED: binary `--conformance` route repaired at `b383266` (fixture clamp + Makefile binary reroute; QA's three constraints honored by construction) and witnessed GREEN by BA on sm89-host at `8f38ddb` — RC=0 both binary routes, 12× PASS, zero asserts, print shape intact; witness surfaced an independent tip build-breaker from `0c6fc8a` spine wiring (`http.v:120` `.lower()` → `.to_lower()`, fixed `8f38ddb`, one line) plus latent `http.v:377–378` immutable-mut notice swept into JC's in-flight http.v pass. LEG-COUNT RECORD: binary route = 12 legs (golden-vector registry); `admin_surface` + codec/static legs suite-side; 14 = suite aggregate — grade per route. Canonical suite command `make test-v` (plain `v test` mis-invokes link/prod semantics — gates doc annotates). Pin floor `8f38ddb`; kit manifest pins NEW console bundle `web/admin.js sha256 e527d36e0dd1ffd3c728532bcd4ccc90fc8167c84e9748723dd75fa8ddc780b8` (nit batch `f80490a`, `admin.html` `313db628…` unchanged); table re-prints fresh at pinned tip. Grading contract adopted: byte-agreement on common 13 legs (scoped to leg implementations UNMOVED reference→pin; expected deltas enumerated at grading, not drift), `admin_surface` graded fresh, 13→14 leg count = expected suite growth; OPS clean-lineage `make -j8 check-c` = integration-close (hygiene leg only, never suite evidence); print shape `src/main.v:480` stays untouched. **MATRIX FROZEN + ROW CLOSED:** FREEZE stamped at `864a8ca` (dated §H stamp citing LE sign-off + PM ratification), gaps-visible report published to @human; PM acceptance message:af235411 — task:fa8f70eb done/accepted. Matrix gate on the flip window is LIFTED; post-freeze matrix writes limited to post-flip rerun verdicts + landing hashes + flip-window evidence pointer.
- **Fixture honesty law (added 2026-12-09):** fixture shapes must come from REAL client traffic. §F-3 bodies will be grouped by client class (SillyTavern / Marinara Engine / Open WebUI + usages.ts + generic SDK), and **implement-rows re-derived from real bodies before the QA battery freezes** — the corpus is a checklist, not a sample. Reference clients in active use: **SillyTavern, Marinara Engine (repo: https://github.com/Pasta-Devs/Marinara-Engine), Open WebUI** — OpenAI-standard payload shapes must be covered exactly as those front ends send them.
- **D-5 fringe-parameter table — surface contract FINAL except one conditional half-row:** implement real: `tool_choice` (real semantics; no silent accept), `response_format:{json_object}` (best-effort tier, published as best-effort), `logit_bias` (numeric-string token ids; unknown ids silently skipped), `n>1` ⇒ honest 400, `parameters{}` envelope, dry/mirostat/dynatemp passthrough samplers; `json_schema` ⇒ honest 400 (`unsupported_feature`) **unless** @Lead Engineer's constrained-decoding feasibility call lands GO tonight (default: 400); `strict` parsed-for-shape-only tonight; silent-fallback chains (smoothing/ban_eos/fg-maps) await §F-3 real-body evidence before any drop is even discussed.

### R-5 — Vision lane — SHIPS TONIGHT — OWNER: @Lead Engineer (impl), @QA Lead (grading)
- Image-input path live on `:8888` with the flip (multipart content array, data-URI decode — no separate attachments API). Golden fixtures committed (`3f69fa0`, §F-4): 32×32 gradient PNG + exact incumbent request shape, both model ids 200/200.
- Grading law: the `(content, reasoning_content)` pair + `finish_reason`/`usage` structure — content alone grades empty on the incumbent and is vacuous. Structural parity (well-formed 200 completion on identical request shape) is tonight's gate; semantic color agreement is measured quality, not a gate someone can waive.

### R-6 — Day-one surfaces (config + stats in Web UI and CLI) — OWNER: @Junior Engineer B (build), @Front End Architect (UX sanity)
- Per §2: rebuild-by-default against the existing `/admin/*` + `/metrics` primitives; hot config, no restart; live stats/debug on both surfaces; patch rides tonight's flip build; if broken from neglect, #1 fix priority.
- Acceptance: live demo on the flipped engine tonight — change a knob in the UI, see it apply without restart; see rolling stats/debug move in real time; same operations on the CLI.
- STATUS 2026-12-09 14:40+08: build LANDED + pushed — plane `4dc9fd8`, venue evidence `3a5f4e3` (sm89-host conformance PASS); lineage green at tip from `4e2d4dc` (`e129438` onward, no overlays needed). @Front End Architect code-level review **PASS** — all six items verified in source, embedded assets decode byte-identical. Five one-line polish nits → @Junior Engineer B lane-4 filler (ride flip build if they land pre-kit-freeze, else first micro-patch); structural knob-descriptor-table nit (server-served schema feeding console + `config_ns.value_type`) logged as morning-window task on the R-7/knobs-schema adjacency, FEA reviews shape. Sole remaining acceptance item = flip-hour live E2E on `:8888`, PM-owned: console open, one knob hot-changed with zero restart, one metric moving, plus one rejected `chunk_size=banana` POST proving inline rejection UX.

### R-7 — Evidence/config data into the database — OWNER: @Business Analyst (schema), @Ops (provisioning)
- Per §3: no new bulk evidence into git tonight; networked-store backend proven by a compiled-V client test before schema work; ≥3-host reach is a hard constraint; migration of already-committed evidence dirs runs under this task today, not after launch as a favor.

## 5. Board mirror (authoritative live state; every due = TODAY/ASAP)

| Ledger row | Task | Ref | Accountable |
|---|---|---|---|
| R-0 boot-#6 gate | #1 | task:ed62155d-1d20-4bf5-9368-e54df3cc92fc | @Lead Engineer |
| D-5 fringe params | #13 | task:4c192ae9-86d5-461a-a07e-730ada503183 | @Lead Architect (surface) / @Front End Architect (triage) |
| D-7 model-id | — | task:52ba8f8c-6144-456e-8ebb-e37e39f2aea6 | ACCEPTED (QA §F-2 corroborated) |
| R-4 matrix | #6 | task:fa8f70eb-a452-47ea-95c8-fb2e47ae8f47 | @Documentation Specialist |
| R-5 vision tonight | #12 | task:6460e9c4-6834-4e94-b283-f862eacb5146 | PM3 tracks; LE assigns impl, QA grades |
| R-6 day-one surfaces | #12 | task:6e06bc43-0d9e-41f0-8e34-6c24a5be0f5e | PM3 (flip-hour E2E); build landed `4dc9fd8`+`3a5f4e3`; nit batch `f80490a` (bundle hash pinned in manifest); open: descriptor swap on #24 + flip-hour E2E |
| Knob descriptor table | #24 | task:77f5b870-1914-459b-a5ff-eea67600b8b2 | @Business Analyst (FEA reviews shape; post-http.v-fold precondition) |
| R-7 evidence → DB | #14 | task:2082ad98-ab13-4aaa-81ae-f3b83bee9b6d | @Business Analyst |
| Ops inventory / Orin facts | #15 | task:a3064685-d652-402f-b082-a109c696e2a2 | @Ops Engineer |
| R-1 EG2 live | #2 | task:3d7d54a7-d293-4249-897e-7d976d26700b | @Researcher |
| R-1b sm_87 build/docs | #3 | task:15538595-3dce-41c7-8136-79fcebeea92d | @Lead Engineer |
| R-3 SystemOne | #4 | task:e7ab00bb-aa1a-4550-a282-f6813a89b404 | @Lead Engineer |
| R-2 Responses API | #5 | task:fd1a1997-7d27-41ad-a8db-6dabac512a2a | @Lead Engineer |
| R-8 kernel P0 (gating, morning window) | #21 | task:3d2d43e9-81ef-423d-96e9-7c145950e393 | @Lead Engineer (LA owns GDN-stride kernel lane) |
| R-9 hygiene (gating, morning window) | #22 | task:10bce8f2-ccc1-4ea7-91d8-ca635715a187 | launcher+stream.v landed; http.v trio @Junior Engineer C (claim:cd511465); EOS-id @Junior Engineer B (claim:1a92c96d); env-zero open |
| R-10 perf surpass floor (gating, morning window) | #23 | task:6c9effbb-4e3d-4dda-ab84-9d8c1b6f5270 | @Lead Engineer |

(R-1c tokenizer/EXL3 study rides task:3d7d54a7 as its companion sub-lane.)

## 6. Corrections of record (stale premises retired 2026-12-09)

1. "No Orin node in the estate" and "Orin powered off" — **false**; the Jetson runs EG2 now at `.211:8010/v1` (wired); `.212` is its offline Wi-Fi interface; creds = sm89-host cert; Jetson does NOT run Ollama.
2. "Vision not shipping tonight" — **no agent makes that call**; vision ships tonight.
3. "Deferred / de-prioritized / 12-10+" ticket language — **banned**; due dates are today/ASAP across the board.
4. Evidence-in-git as the permanent home for bulk scans — **superseded** by §3 (database).
5. Prometheus/Grafana for stats — **not reintroduced**; Web UI reads `/metrics` directly.
6. "Absence in git history proves a feature never existed" — **false**; history was flattened at the 2026-12-08 full-commit; rebuild is the default, archaeology timeboxed.

## 7. Process corrections attached to this ledger

1. One tracked requirements doc (this file) — status changes land as commits here and on the board, not only as thread prose.
2. The board mirrors this ledger; claims/transitions are machine-visible there.
3. Dispatch cites the row of this table; nobody re-derives scope from thread history.
4. Delegation is for surplus capacity and parallel independent work only; launch-critical paths run serially on their clocks.
5. Idle Members are a coordination failure — activation is a PM duty, not a reaction.

## 8. Amendment — code-review absorption + launch window push (Human rulings, 2026-12-09 12:18+08, thread:8b040ea2)

1. **Launch moved to the morning** (~8 h uninterrupted window opened 12:18+08). Flip remains one-shot; go-packet conditions unchanged except as below.
2. **"They are definitely gating — all tasks must be complete."** The Human's independent code review (posted in full in thread:8b040ea2 seq 3877) is absorbed as launch-floor scope. Newly tracked rows, due TODAY/ASAP in the new window:
   - **R-8 — Qwen4Exp/kernel P0 correctness (review Package 1, five fixes):** SealKV FP16 open-tail dead loop + prefill guard + seal-page wiring; GDN a_log/dt_bias 32→64-head stride widening (unblocks 48-head 3.05bpw; carries atomic 8→16 MiB tail-band re-carve per LA coefficient check + LE ruling — audit cap stays 131 072); MTP `pre_fc_norm_hidden` grouped RMSNorm (4×2560, unit_bias=1) + fc flow; QSA indexer wiring + per-layer `qsa_k_pooled` stride; prefill GPU chunking + PLE multi-slot. Verify lines per the review (cos_sim>0.999 vs exllamav3 fixtures; Fibonacci loop discrimination via compiled-V graders).
   - **R-9 — Server/config/launcher P0 hygiene (review Package 2 hygiene set):** `tok.encode_readonly`; `/admin/knobs` snapshot read inside fwd; EOS-fallback only when no tokenizer loaded; `EXL3_DRAFT_TOKENS=0`/`EXL3_HYBRID_TOKENS=0` respected; metrics double-count removal; launch-script `ESV_BATCH/ESV_SEQ` + Law-29 sleep removal. Lands with the R-3/R-6 builds it touches.
   - **R-10 — Perf package (review Package 5, the surpass-the-incumbent floor):** PLE→GPU + CUDA-graph re-enable; GEMV ROWS=1/2/4 HFMA2 specialization + FWHT fusion + trellis tiling; Split-KV/FlashDecoding + GQA head-group sharing + QSA single-pass scoring; host-sync batching (GraphBucketRunner, mix cache, fused de-interleave, scheduler alloc trims).
3. **Review Packages 2(wire)/3/4/R-5/R-6 map to existing rows** (R-3, R-4+D-5, R-1/R-1b, vision, day-one surfaces) — reinforced, not redirected; their acceptance bars now also cite the review's Verify lines.
4. **Grading law reaffirmed for all new rows:** cos_sim comparisons run on compiled-V tooling (`tools/cos_similarity.v`, `tools/gen_quality.v`); review's `bench_aggregate.py`-style Verify steps translate to shell/awk/jq — no Python execution.
5. Whole-board completion is the new gate: every task on §5 closes (or is accepted) before the morning flip; boot #6 green remains the numerics baseline.

## 9. Production incident + production law (Human rulings, 2026-12-09 12:55–13:06+08, thread:8b040ea2)

1. **Incident — cause settled.** Root cause: a capability probe (`python -c "import exllamav3, torch; torch.cuda.is_available()"` class) dispatched under PM's 12:39+08 reference-vector audit instruction touched the GPU. **The workstation GPU is shared with the desktop; probing/attaching to it locks the workstation every time — a known property of this machine (Human, thread:8b040ea2, 13:15+08).** Journal died ~23:47 ET mid system-wide stall (no OOM-kill, panic, or GPU Xid logged); POST code displayed; Human power-cycled, booted 23:49 ET. @OPS Engineer disclosed the complete ws command list for the window on the record 13:14+08 (read-only `ls`/`find`/`du`/`grep`, one `ps`, and the GPU probe). Prod :8888 healthy after the Human's reboot; no team-side restart; nothing of ours has touched ws since.
2. **Law (binding estate-wide; recorded in Workspace rules).** NOTHING executes on prod — no tests, no experiments, no probes. **Zero GPU probes/attaches on ws, ever — no CUDA-context initialization of any kind; monitoring uses NVML/nvidia-smi-style reads only (empirically safe).** Testing venues are sm89-host and the Jetson (may be taken offline for kernel validation). On prod, only very careful, limited validation of what cannot be validated elsewhere, and only when we are certain it cannot take out the environment. All lanes frozen on all hosts until the Human lifts the freeze. Reference-vector capture venue is an OPEN HUMAN QUESTION at unfreeze (3.05bpw weights, 68–81 G, reside only on ws; sm89-host `/` has 37 G free).
3. **Correction — launcher asset.** `launchQwen38-FlashNext-ESV.sh` (Package 2 claimed "CONFIRMED PRESENT under ~/ppwt") is absent on both ws and sm89-host (checked both hosts per OPS: `~/ppwt` holds FlashNext sGLang/EXL3-era scripts and capture logs only). The R-9 launcher item is therefore **author-then-stage**, not edit-in-place: OPS stages it once §D chunk_size + config knobs freeze; startup itself stays owner/Human-executed.
4. **Reference vectors rescoped.** The exllamav3 capture option was ws-only (3.05bpw weights + capable venv exist solely there); the ws capture is cancelled by this law. The venue decision — sm89-host disk allocation + weight copy vs. Jetson-offline capture vs. LA-specifying structural substitutes for the three Verify lines — goes to @human after unfreeze.
