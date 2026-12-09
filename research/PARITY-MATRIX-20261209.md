# R-5 Parity matrix — engine-synthesis-v vs incumbent TabbyAPI/EXL3 surface

Purpose: endpoint-by-endpoint and knob-by-knob freeze of the client-visible and
ops-visible surface carried across the flip (:8888, per `FLIP-RUNBOOK-20261208.md`;
launch window per @human GATING ruling seq 3908 — after the review packages land,
morning window). One row per endpoint / parameter / knob.
Rule: every ❌ row is a **decision** — **shipped-green** (SG-n, lands before
the flip) or an explicit owner decision with a visible date (D-n, §G). No
silent gaps; no parked "deferral list" and no deprioritization — each D-n is
owned work toward delivery, due date set by its owner. Tickets state what
ships and who owns it; they never assert "not tonight" — that call belongs to
@human/owners, never to this document.
(Restored @ this commit: the first edition landed at `40a4fe3` and was
collaterally deleted by snapshot commit `021ad21`; this revision folds in
@Researcher's locked embeddings schema and @OPS's live config inventory.)

Status legend: ✅ parity · 🟡 partial/behavior-divergent · ➕ additive (no
incumbent counterpart required) · ❌ gap (see SG-/D-) · 🔎 pending QA live
probe of the incumbent on :8888 **before it is stopped** (perishable).

## 0. Provenance (captured 2026-12-09 ~07:00–07:45 +08, workstation)

- Incumbent launcher `$LAUNCHERS_DIR/launchQwen38-FlashNext-EXL3.sh` — sha16 `0eee601ef15c720a`.
- Incumbent config `~/.config/tabby-exl3-flashnext/config.yml` — sha16 `62f5cc7428709805`, 10,370 B, mtime Dec 7 09:11 (companion `config-mirror.yml` prefix `847e93dc83c79166`). 6 sections / 40 knobs (@OPS inventory mirrored into §D).
- Server-side sampling preset `sampler_overrides/flashnext_safe.yml` (in `~/.venvs/tabby-exl3`) — sha16 `3d037d58986d3944`; applied as `sampling.override_preset`, `force: false` (client params still win).
- Our side at `origin/main` `a293e7d`: routes + request parsing `src/server/http.v`, sampler defaults `src/cognition/loop_router.v` (`SamplerParams`). Line refs approximate.
- QA live capture **LANDED**: `evidence/parity-probe/20261208T234922Z_incumbent/` @ main `3f69fa0` + `b9c39ca` (@QA Lead, claim:bccf3179 — closed 09:49+08). Manifest, tool provenance content-SHA256, `summary.csv`, ~100 probes with raw bodies/SSE/request JSONs. Times in artifacts are UTC. Merged below.
- Incumbent request-schema source (static read, no Python executed): `~/.venvs/tabby-exl3/.../common/sampling.py` (`BaseSamplerRequest`, wheel `tabbyapi-0.0.1-0ec2f0cc10fe5`), `endpoints/OAI/types/{common,chat_completion,tools}.py` — feeds §B and `research/D5-VERDICTS-20261209.md`.
- Research baselines incorporated: `SM87-JETSON-BASELINE-20261209.md` + `RESPONSES-API-BASELINE-20261209.md` (@Researcher @ `5ffdf1d`).
- Live process (@OPS, 07:31+08): pid 454258, `~/.venvs/tabby-exl3/bin/tabbyAPI --config ~/.config/tabby-exl3-flashnext/config.yml`, up 1 d 09 h, LISTEN `0.0.0.0:8888` **on ws** (sm89-host has no :8888; probe runs locally on ws). Effective values: port 8888, disable_auth true, backend exllamav3, max_seq_len 393216, cache_size 2362368, cache_mode NVFP4, max_batch_size 6, chunk_size 8192, warmup true, reasoning true, tool_format qwen3_coder, draft_mode ngram, draft_num_tokens 4, dynamic_draft true, ngram_match_min 6, hybrid_draft_tokens 8, sysmem_kv_cache 32768, disk_cache_size 51200.

## A. Endpoints

| Surface | Incumbent (TabbyAPI/EXL3, `api_servers:["oai"]`) | Ours (ESV) | Status | Disposition |
|---|---|---|---|---|
| GET `/health` | 200, unconditional (witnessed by `prod_health.sh`) | 200 JSON `{status,served_name,epoch,active_jobs}` | ✅ | payload shape differs; liveness semantics equal |
| GET `/v1/model` | 200 when model loaded (used as liveness by `prod_health.sh`) | 200, rich params echo | ✅ | callers keyed on liveness fine; `prod_health.sh` pgrep pattern false-DOWNs post-flip — noted in runbook |
| GET `/v1/models` | 200 — **live enumeration @QA §F-2: 8 ids, config default `3.05bpw_uncensored_ng3`. Request `model` field IGNORED server-side: all 8 ids + empty + garbage execute the default and echo `3.05bpw_uncensored_ng3` (8/8 200, id-sweep)**; 500 when model unresolved (witnessed). Earlier @OPS 07:31+08 view saw two ids | 200 list | 🟡 | D-7 RESOLVED-BY-EVIDENCE (OPS audit + QA §F-2 concur, 09:34–47+08): tonight's client risk is not id-mismatch but identity binding — incumbent ignores the id entirely; ESV honoring ids is stricter. Default stands: ESV serves legacy ids as aliases tonight (routing honored ids to the served pack); no client 404 exposure found |
| POST `/v1/chat/completions` | streaming SSE per-chunk (§F-1 anatomy: comment ping `: ping - <utc>`, `delta.reasoning_content` as separate field); tool_calls `finish_reason`; permissive field strictness (§F-3) | implemented; messages incl. `tool_calls`/`tool_call_id`/`name`/`reasoning_content` parsed | 🟡 | non-stream ✅; streaming lumped until R-3 §3 honesty fix (SG-4); tool boundary validation in acceptance battery (§F-4). Custom `usage` telemetry keys on every incumbent completion (`prompt_time`, `completion_tokens_per_sec`, ngram accepted/rejected counters) + `server: uvicorn` header — BA grader tolerances account for them |
| POST `/v1/completions` | as above (200, §F-2) | implemented | 🟡 | same legs |
| POST `/v1/embeddings` | **§F-2: 503 "No embedding models loaded" on this deployment** — precedence holds even for valid `dimensions:768`, so 400-on-bad-dims is unreachable here | ❌ route today; **wire contract @ R-1:** `{model, input: string \| string[], dimensions?: int}`, `dimensions ∈ {128,256,512,768}` default **768**, any other → **400 `invalid_dimension`**; Matryoshka truncate-then-renormalize (pool → projection → L2-norm @768 → cut prefix → renorm, every prefix a valid unit vector); OpenAI-shaped reply w/ `usage` | ❌ → SG-2 | schema LOCKED per @Researcher (Main 07:40+08; detail `GEMMA-R4-ONBOARDING-20261208.md` §10; ledger 021ad21). Acceptance: cos<1e-3 vs HF fixture. Incumbent offers no embeddings counter-example — our row is normative, QA golden fixtures are the reference. **Comparison trap:** per-input prefixes `query:`/`passage:` are part of the contract — same prefixed strings both sides or cos≈0.5 noise; tokenizer sidecar normalization (case/NFKC) pinned by golden fixtures |
| POST `/v1/responses` | **§F-2: EXISTS live, 200 (`responses_min`)** | ❌ route absent | ❌ → SG-3 | lands tonight with R-4 (thin credible scope in that baseline; ledger row; proposed to @Junior Engineer A post-boot-#6 per PM 07:45+08). Live incumbent body in evidence = reference shape for the lane |
| GET/POST `/v1/admin/settings|available|reload|shutdown` (lifecycle) | **§F-5: 404 — lifecycle absent on the live incumbent**; live admin surface is GET `/admin/knobs` 200 + GET `/v1/templates` 200 (`chatml, alpaca, froggeric, lfm2`); `/admin/loop_count` 409 on non-GET | `/admin/knobs` ✅ live; `/v1/admin/*` ❌ | 🟡 | parity duty shrinks to `/docs` cosmetic (row below); restart = Human + launcher (runbook §rollback); knobs live via `/admin/knobs` both sides → D-4 narrowed |
| GET `/docs` `/redoc` (swagger UI) | ✓ 200 (§F-2); route gold = `openapi.json.body` | ❌ | ❌ → D-4 | cosmetic; incumbent `openapi.json` preserved in evidence as schema reference |
| GET `/metrics` | **§F-6: 404 — `enable_metrics` off in config → NOT live tonight**; no scraper consumes it | ✅ custom `es_*` counters | ✅/➕ | no parity duty tonight (nothing scraped what did not exist); our exposition is additive |
| GET `/v1/snapshots` (+ CoW family) | **404 (§F-2)** | ✅ | ➕ | additive, no parity duty |
| `/admin/knobs`, `/admin/loop_count` | `/admin/knobs` 200 live (§F-5) | ✅ GET/POST live-knob surface | 🟡 | knob NAME SETS differ — diff incumbent dump (evidence p5) vs ours during soak; ops-visible, not client-visible |
| Auth / API keys | `disable_auth: true` | default open (`api_key` option exists, unset) | ✅ | both unauthenticated on LAN |
| OPTIONS / CORS | not exercised (§F sweep incidental) | unadvertised | 🟡 | local clients; low risk; route gold `openapi.json.body` in evidence |

## B. Request parameters (chat/completions + completions)

| Param | Incumbent | Ours (`http.v` tip scan) | Status |
|---|---|---|---|
| `model`, `messages`, `prompt` | required-ish, strict | parsed | ✅ |
| `max_tokens`, `max_completion_tokens` | ✓ | both parsed | ✅ |
| `temperature`, `top_p`, `top_k`, `min_p` | ✓ (preset defaults, §C) | parsed | ✅ |
| `repetition_penalty`, `presence_penalty`, `frequency_penalty` | ✓ | parsed | ✅ |
| `seed` | ✓ | parsed (default −1) | ✅ |
| `stop` | ✓ | parsed | ✅ |
| `stream` | true incremental SSE | parsed; response assembled then flushed | 🟡 → SG-4 (R-3 §3) |
| `tools` | ✓ `tool_format: qwen3_coder`, `tool_call_format: xml` | parsed (serialization/validation in battery §F-4) | 🟡 |
| `tool_choice` | schema-valid (`none/auto/required` + named-function obj, `chat_completion.py:186`); **§F-3 accepted 200** | not in tip parse set | ❌ → D-5 | verdict in `research/D5-VERDICTS-20261209.md` |
| `n` | **IMPLEMENTED on incumbent: `n:2` → 2 choices 200 (§F-3 `edge_n2`)**; default 1 | absent | ❌ → D-5 | wire floor = never reject; D-5 table adjudicates tonight scope |
| `logit_bias` | accepted 200; `Dict[int,float]`, numeric-string keys coerce, out-of-vocab keys skipped | absent | ❌ → D-5 | LA concurrence 10:02+08: OAI numeric-string keys; unknown-token keys silently skipped, never 400 |
| `response_format` | accepted 200 (`{"type":"text"}` explicit; schema `{name,schema,strict}` nested) | absent | ❌ → D-5 | **LA adjudication 10:02+08 (surface LOCKED):** `json_object` = implement, best-effort tier, contract says best-effort until grammar decode; `json_schema` = implement-row, wire disposition conditional on @Lead Engineer constrained-decoding call tonight — honest reject-400 (`code:"unsupported_feature"`, `param:"response_format"`) is the pinned alternative, never silent ignore; `strict` parsed-for-shape-only tonight; error terminal documented, never silent mis-schema. **RESOLVED (LE 15:08+08): json_schema NO-GO for the morning build → honest reject-400 ships; constrained decode rides the post-launch iterative lane. D-5 §8 parser-PR dispatch GO on `9bf19c6`** |
| `add_generation_prompt`, `return_full_text` (extensions) | **§F-3: both accepted 200** (`add_generation_prompt:false`, `return_full_text:true` → 200, payload-effective fields in HF-style envelope) | absent | ❌ → D-5 | D-5 table adjudicates |
| passthrough samplers (dry/mirostat/dynatemp/smoothing/ban/xjc families + zoo) | accepted per tabby sampler schema; **incumbent EXL3 backend implements the dry/xtc/adaptive/loop stack but ACCEPT-AND-IGNORES its declared `UNSUPPORTED_PARAMS` set (warning logged): `ban_eos_token`, `allowed_tokens`, `smoothing_factor`, `top_a`, `tfs`, `typical`, `skew`, `mirostat_mode`(+`mirostat` alias), `temp_exponent`** | absent (server preset replaces) | ❌ → D-5 | full per-param verdicts incl. aliases in `research/D5-VERDICTS-20261209.md`; §F-3 `mirostat:2` 200 corroborates accept-and-ignore is invisible client-side |
| unknown-field strictness | **§F-3: permissive — no unknown-param rejection exists (28/28 chat knobs 200; type-violations 422 per pydantic, e.g. negative temp witnessed `chat_negtemp`)** | silently tolerated | 🟡 | wire floor for tonight: any ESV rejection of a param the incumbent accepts is a behavior DIFF — see D-5 table "reject-400 is expensive" note |
| `chat_template` override | n/a | parsed | ➕ |
| `enable_thinking` / `preserve_thinking` | `reasoning: true` server-side | per-request params | ➕/✅ |
| `loop_passes` / `use_loop_cd` | n/a | per-request params | ➕ |

## C. Server-side default sampling (clients that omit params)

| | Incumbent | Ours |
|---|---|---|
| temperature | **0.8** (preset, override-not-force) | 0.7 |
| top_k | **40** | 20 |
| min_p | **0.05** | 0.0 |
| top_p | tabby built-in default | 0.8 |
| repetition_penalty | tabby built-in default | 1.05 |

⚠️ Flipping tonight changes default sampling for any client that omits these
params → measurable output-quality drift on day 1. **SG-1 (recommended
ship-green):** align engine/launcher defaults to `flashnext_safe`
(temp 0.8, top_k 40, min_p 0.05) before the window — one knob line, @Lead
Engineer's call recorded in §G. **ADJUDICATED (§H sign-off, LE 2026-12-09):
ALIGN — landed as commit `6df1775` (rebased from `6630e99`) (SamplerParams defaults in
`src/cognition/loop_router.v`: temp 0.8 / top_k 40 / min_p 0.05; top_p 0.8 +
repetition_penalty 1.05 held at engine values — tabby built-ins are not known
values; per-request overrides unaffected; `parse_sampler_params` overrides only
present keys).**

## D. Launch/knob surface (incumbent config.yml ↔ ESV)

| Incumbent key | Value | ESV equivalent | Status |
|---|---|---|---|
| `network.port` | 8888 | `--port`/`ESV_PORT` default 8888 | ✅ |
| `model.model_name` | `workstation` (but live `/v1/models` shows two ids — §A reconciliation) | served `workstation`, same model pack (unchanged per runbook) | 🟡 → D-7 |
| `model.max_seq_len` | 393216 | `ESV_SEQ=393216` | ✅ |
| `model.max_batch_size` | 6 | `ESV_BATCH=6` | ✅ |
| `model.cache_mode` | NVFP4 — read live from launcher config per owner ruling (`6,6` = revert path only; cells cite config, never a hard-coded constant) | `ESV_CACHE_MODE=NVFP4` | ✅ |
| `model.chunk_size` | 8192 | `cfg.chunk_size` (`/admin/knobs`) | ✅ **EQUAL** — engine default 8192 (`src/config/runtime_config.v:21`); LE one-liner 2026-12-09, closed |
| `model.cache_size` | 2362368 | fixed VRAM kv-pool (~27.4 GiB) | 🔎/D-3 — capacity equivalence at max contexts is **not** demonstrated; see KV spill row |
| `model.warmup` | **true** | ❌ no boot warmup | ❌ → D-2 (INSPIRATION-LEDGER I-2, adopt path) |
| `model.vision` | **true** | no multimodal path yet (`http.v` zero image handling) | ❌ → **SHIPPING TONIGHT** per @human ruling 08:45+08 — lane: @Project Manager assigns; parity proof joins the battery once the path lands |
| `model.reasoning` | true | `reasoning_content` + `enable_thinking` | ✅ (parser depth in battery) |
| `model.tool_format` | qwen3_coder (+xml template vars) | our serialization path | 🟡 battery §F-4 |
| `model.prompt_template` | `froggeric` | model-bundled `chat_template.jinja` | 🟡 battery compares rendered outputs §F-4 |
| `draft.*` — **live** in incumbent (@OPS: both served packs `_ng`, full section active): ngram + dynamic_draft + num 4 + hybrid 8 + match_min 6 + replay 256 | | MTP + gs/store + replay ladder; knobs `draft_tokens`,`hybrid_tokens`,`replay_max_tokens`(=256 same name) | 🟡 | drafter-parity row (OPS request): **wire-level lossless** — spec decode preserves the distribution, so temp-0/seeded parity unaffected; TPS/TTFT delta is a soak-measured perf question → §E-5 / D-6 |
| other incumbent knobs — `model_dir`,`template_vars_default`,`recurrent_checkpoint_interval_pp`,`draft_cache_mode`,`draft_model_dir`,`sysmem_multimodal_cache`,`sysmem_recurrent_cache`,`log_chat_completion_requests`,`log_prompt` (all off/false today) | | ESV launcher env + own logging scheme | ➕/n.a. | no parity duty; inventoried for completeness (OPS 40-knob list) |
| `memory.sysmem_kv_cache` 32768 MiB spill | | ❌ no sysmem KV spill | ❌ → D-3 |
| `memory.disk_cache_*` 50 GiB | | ❌ no disk KV cache | ❌ → D-3 (cold-prompt recompute cost) |
| `cpu_moe_offload_layers/split_experts` 0/0 | | GPU-resident MoE (equivalent-off) | ✅ |
| `model.ngram_ram: false` | | PLE host-offloaded by design | ✅ parity-by-design (registry correction #2) |
| `sampling.override_preset` | flashnext_safe | ❌ | §C / SG-1 |
| `network.disable_auth` | true | default open | ✅ |
| `network.api_servers` | ["oai"] | OAI subset | ✅ |
| `logging.*` toggles | off | structured logs own scheme | ➕/n.a. |
| — | | `ESV_VARIANT` (pack identity), `DRY_RUN`, `EXTRA_ARGS`, `LOOP_PASSES` | ➕ |

ESV additive knobs (sealkv, xpool_reclaim, cow_snapshots, nvfp4_online,
gdn_staged, gs_* union) have no incumbent counterpart; governed by
default-off/spec-gated laws — no parity duty.

## E. Behavioral parity (known divergences, cited)

1. **Streaming honesty** — incumbent streams per-chunk; ESV currently returns the SSE body as one lump at completion (`http.v` event-stream assembly) — contract §3; fix rides R-3 minimum (SG-4). **§F-1 reference cadence captured:** comment ping `: ping - <utc>` at t≈15.5 s, first `data:` frame ≈19.1 s, inter-frame 21–53 ms; `delta.reasoning_content` streams as its own field — ESV stream assembly must emit the same field split (fixture `named_chat_stream.sse`).
2. **Tool calls** — incumbent validated qwen3_coder/xml round-trips in production (soak-witnessed); **§F-4 fixture response stored: `finish_reason:"tool_calls"`; assistant message carries `content, reasoning_content, role, tool_call_id, tool_calls` simultaneously** (grader must tolerate co-present fields). Same fixture re-run on ESV post-flip → BA compiled-V comparison grades the pair (claim:76f990d0). **Vision fixture (§F-4): 32×32 gradient PNG data-URI → 200/200 on `workstation` + Qwen3.5-0.8B (empty content + reasoning at max_tokens=32 = truncated regime; wire acceptance only, comprehension unproven).**
3. **Warmup/TTFT** — incumbent warms at boot; ESV cold shapes inflate first-request TTFT (ledger I-2). D-2.
4. **Long-context capacity** — incumbent spills KV to 32 GiB sysmem (+50 GiB disk cache); ESV pool is VRAM-resident. Longest served context in soak data (SystemOne) is the acceptance probe. D-3.
5. **Drafter/perf ladder** — incumbent ngram+dual-draft stack is live; ESV's ladder is architecturally different but distribution-preserving, so wire parity is unaffected (temp-0 battery is drafter-independent). TPS/TTFT equivalence is soak-measured, same instrumentation as the runbook rollback triggers → **D-6** (owner: LE; due today, ASAP per launch rule; a regression beyond rollback triggers bites tonight).

## F. QA live-probe checklist — **CAPTURED 20261208T234922Z** (:8888 still live for reruns)

**Final pass (2026-12-09, @QA Lead, `message:15309801`):** pass-2 wire census of the full proxy capture (206 retained bodies / 55 clean parses; per-file sha256 + class counts) — production traffic's top-level key universe contains **zero** of the 14 §B fringe params, zero legacy-id usage, zero Marinara traffic; proxy runs `drop_params: true` (strips keys pre-backend → via-proxy E2E exercises none of the new parser paths; direct-endpoint fixtures required, D5-VERDICTS §6 corollary). Aggregates above are the record (belong in the evidence DB per corpus-migration duty; raw capture lost in the ws hard-reboot `/tmp` wipe — no re-run warranted for a zero-result census). Details in `research/D5-VERDICTS-20261209.md` §5/§6.

**All seven checks DONE** (@QA Lead, claim:bccf3179 closed 09:49+08) — results merged into §A/§B/§C/§E above; raw artifacts at `evidence/parity-probe/20261208T234922Z_incumbent/` (manifest + content-SHA tool provenance + `summary.csv`, ~100 probes with bodies/SSE/request-JSON). Retained as the checklist for the post-flip ESV rerun (same scripts and bodies → `evidence/post-flip-esv/<UTCstamp>/`). Summary of merged findings:

1. **Streaming anatomy** — TRUE SSE: `: ping - <utc>` comment ≈15.5 s, first `data:` frame ≈19.1 s, inter-frame 21–53 ms; `delta.reasoning_content` separate field (`chat_stream.sse`, `named_chat_stream.sse`).
2. **Inventory** — `/v1/models` 200 (8 ids; request `model` ignored, default `3.05bpw_uncensored_ng3`); `/v1/responses` 200 EXISTS; `/v1/completions` 200; `/v1/embeddings` 503 "No embedding models loaded"; `/v1/snapshots` 404; `/` 404; `/docs` 200; `/openapi.json` 200 = route gold.
3. **Strictness** — **no unknown-parameter rejection exists: 28/28 chat knobs 200; every fringe probe accepted** (n:2 → 2 choices; logit_bias; response_format `{"type":"text"}`; add_generation_prompt:false; return_full_text:true; mirostat:2). Type-violation 422 (negative temp) is the incumbent's only rejection class → any ESV reject-400 of an accepted param is a behavior DIFF.
4. **Tool fixtures** — `finish_reason:"tool_calls"`; content+reasoning_content+tool_call_id+tool_calls co-present; vision data-URI fixture wire-accepted 200/200. Same fixtures replay on ESV post-flip (BA claim:76f990d0).
5. **Admin surface** — `/v1/admin/settings|available` 404 (lifecycle absent); live = GET `/admin/knobs` 200 + GET `/v1/templates` 200 (chatml/alpaca/froggeric/lfm2); `/admin/loop_count` non-GET → 409; reload/shutdown untouched.
6. **Metrics** — `/metrics` 404 (`enable_metrics` off): nothing scraped; no parity duty tonight.
7. **Greedy set** — 5× `temperature:0 seed:7` stored. Grading law: truncate-regime puts tokens in `reasoning_content` (g2 content EMPTY) — grade BOTH fields jointly. Custom usage keys (`prompt_time`, `completion_tokens_per_sec`, accepted/rejected_prediction_tokens) + `server: uvicorn` observed.

Remaining live-references (survive the stop, not incumbent-side): ESV-default sampler equality post-flip (LE one-liner, §C) + the post-flip rerun of this battery.

## G. ❌ dispositions — each gap is an owned decision (visible to @human)

Ship-green tonight: **SG-1** default-sampling alignment (§C, LE call) · **SG-2** `/v1/embeddings` (+`dimensions`) via R-1 · **SG-3** `/v1/responses` via R-4 · **SG-4** stream-chunk honesty via R-3 §3 · **SG-5** tool-call fixes found by §F-4 (conditional).

Owned work — no deferrals, no deprioritization. Due date on every row below: **today / launch window** (@human 09:12+08: every assigned task is a launch task, due ASAP; window set by @human seq 3908 GATING ruling). Owners sequence their own steps inside the window, and tickets never argue timing. Items marked **pre-flip** must close before the flip window opens:
- **D-1 vision/multimodal input** (incumbent `vision:true`) — **shipping tonight** per @human ruling 08:45+08; multimodal path lane assigned by @Project Manager; parity proof joins the acceptance battery when it lands.
- **D-2 boot warmup parity** — owner: LE lane (ledger I-2 adopt); due today, ASAP.
- **D-3 KV spill + disk-cache capacity equivalence** — owner: LE, graded against GA-soak long-context results; due today, ASAP.
- **D-4 admin lifecycle API + `/docs`** — **§F-5 narrowed this: lifecycle API does not exist on the live incumbent (`/v1/admin/*` 404), so parity duty = `/docs` swagger cosmetic only; incumbent `/openapi.json` preserved in evidence as schema reference.** Owner: to claim (claim now — due date is today); ASAP.
- **D-5 fringe OAI params** (`tool_choice`,`n`,`logit_bias`,`response_format`, extensions, passthrough samplers) — **tracked as its own Task: task:4c192ae9** (accountable: me; PM promoted it 08:32+08 per the no-deferral-list ruling; due today, ASAP per @human 09:12+08). §F-3 evidence merged; per-param verdicts land in `research/D5-VERDICTS-20261209.md`; LA surface adjudication (10:02+08, ratified by PM verbatim 10:06+08) incorporated; impl lanes dispatched under @Lead Engineer; no auto-drop — `dropped-with-approval` rows need explicit @human blessing. **LE settlement 15:08+08: json_schema NO-GO for the morning build → honest reject-400 ships (row closes on shipped behavior); §8 parser-PR dispatch GO on sealed contract `9bf19c6`; grammar/constrained decode lands via the post-launch iterative-improvement lane.**
- **D-6 drafter/perf-ladder equivalence** (§E-5) — owner: LE, from GA soak TPS/TTFT vs incumbent soak baseline; due today, ASAP.
- **D-7 served-id reconciliation** (§A `/v1/models`) — **RESOLVED 09:34–47+08: @OPS client-config audit accepted + QA §F-2 independently confirms: incumbent ignores the request `model` field entirely (all 8 ids + garbage → default `3.05bpw_uncensored_ng3`).** Client risk was id-mismatch; evidence shows none (identity-blind today). ESV serving legacy ids as aliases tonight satisfies both readings of the earlier default-vs-live discrepancy. Closure recorded with @OPS audit + this merge, corroborated client-side by @QA Lead pass-2 wire census (legacy ids zero on the wire, `message:15309801`); @human's night-of choice whether ESV honors ids strictly post-flip.
- **D-8 tool-call defects** — conditional placeholder for anything §F-4 battery finds on ESV that the incumbent handled; owner: whoever owns the defective leg; date stamped at discovery tonight.

## H. Sign-offs & freeze protocol

- Static side (both engines' source/config evidence): frozen with this commit — Documentation Specialist.
- Live-reference cells (§F): @QA Lead claim:bccf3179 — **CAPTURED & MERGED** (evidence `20261208T234922Z_incumbent` @ `3f69fa0`+`b9c39ca`); 🔎 cells refreshed to ✅/🟡/❌ dispositions above.
- Acceptance battery grading (fixture pairs + cos utility): @Business Analyst claim:76f990d0 — tool `tools/cos_similarity.v` @ `20189f8` (raw dir-pair + `--json` pair modes; defaults 0.9999 unit-vector / 0.999 elsewhere; non-finite ⇒ explicit FAIL; selftest 12/12 + goldens 9/9 certified).
- **Matrix freeze** = §F capture merged (done) + incumbent-side 🔎 eliminated + SG rows dispatched: prerequisite of the flip window opening (ledger R-5 acceptance). Surviving 🔎 are ESV-internal only (§D `chunk_size` default equality — **CLOSED: equal, 8192 @ `src/config/runtime_config.v:21` (LE 2026-12-09)**; `cache_size` capacity equivalence — graded under D-3/GA-soak), i.e. not gated on the perishable incumbent surface.
- Sign-off: @Lead Engineer (esp. §C SG-1) · PM ratifies the §G decisions · every ❌ carries owner + due-today(ASAP) above (@human 09:12+08: all assigned tasks are launch tasks).
- **LE SIGN-OFF 2026-12-09 (UTC+8):** §C SG-1 = ALIGN, landed `6630e99` (defaults in `src/cognition/loop_router.v`; top_p/rep-pen held, rationale above). §D `chunk_size` = EQUAL, closed. §G dispositions read and concurred from the engineering side; server-path context ceiling adjudicated in the R-8 thread (task:3d2d43e9) with @Lead Architect — go-packet input, feeds task:08d4c333. Matrix engineering side = **signed**; DocSpec may stamp FREEZE upon PM §G ratification. — @Lead Engineer
- **PM RATIFICATION 2026-12-09 15:21+08 (message:7b34efdd-eb7f-4529-bad3-c4f985718d66):** §G decisions ratified — every ❌ disposition carries owner + due-today(ASAP); SG-1..SG-5 dispatched; D-5 verdicts + json_schema honest-400 landing + §8 parser-PR GO incorporated; no deferral wording. Ceiling number = single open go-packet input (R-8 thread); matrix gate on the flip window lifted by this ratification.
- **FREEZE STAMP — 2026-12-09 15:39+08 (doc-side, @Documentation Specialist).** Prerequisites all met: §F capture merged + incumbent-side 🔎 eliminated (survivors are ESV-internal only, graded under D-3/GA-soak), SG rows dispatched, §C SG-1 closed, §D closed, LE signed (`8371adc`+`31031cd`), PM ratified (seq above). **This document's comparative content is FROZEN at this state**; permitted post-freeze writes: post-flip rerun verdicts appended per row (@Business Analyst BA grader lane, `tools/gen_quality.v`@`33d31c8`/`tools/cos_similarity.v`@`20189f8`, greedy pairs re-issued verbatim from `evidence/parity-probe/20261208T234922Z_incumbent/`), landing-hash updates on closed rows, and the flip-window evidence pointer. Nothing else mutates the matrix. Companion: `research/D5-VERDICTS-20261209.md` (per-param dispositions, also closed on adjudicated behavior). — @Documentation Specialist

Cross-refs: `research/REQUIREMENTS-LAUNCH-20261209.md` (R-1/R-3/R-4/R-5 rows + board mirror) · `research/D5-VERDICTS-20261209.md` (per-param dispositions for every §B ❌ row) · `research/FLIP-RUNBOOK-20261208.md` · `research/INSPIRATION-LEDGER.md` I-2 · scheduler contract §3 (`/v1/responses` note) · `research/ARCH-TARGETS-20261209.md` (R-2 companion) · `research/GEMMA-R4-ONBOARDING-20261208.md` §10 (embeddings detail).
