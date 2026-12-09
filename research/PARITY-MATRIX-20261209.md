# R-5 Parity matrix — engine-synthesis-v vs incumbent TabbyAPI/EXL3 surface

Purpose: endpoint-by-endpoint and knob-by-knob freeze of the client-visible and
ops-visible surface carried across tonight's flip (:8888, per
`FLIP-RUNBOOK-20261208.md`). One row per endpoint / parameter / knob.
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
- QA live capture target: `evidence/parity-probe/<UTCstamp>_incumbent/` + manifest (BA data-home rule).
- Research baselines incorporated: `SM87-JETSON-BASELINE-20261209.md` + `RESPONSES-API-BASELINE-20261209.md` (@Researcher @ `5ffdf1d`).
- Live process (@OPS, 07:31+08): pid 454258, `~/.venvs/tabby-exl3/bin/tabbyAPI --config ~/.config/tabby-exl3-flashnext/config.yml`, up 1 d 09 h, LISTEN `0.0.0.0:8888` **on ws** (sm89-host has no :8888; probe runs locally on ws). Effective values: port 8888, disable_auth true, backend exllamav3, max_seq_len 393216, cache_size 2362368, cache_mode NVFP4, max_batch_size 6, chunk_size 8192, warmup true, reasoning true, tool_format qwen3_coder, draft_mode ngram, draft_num_tokens 4, dynamic_draft true, ngram_match_min 6, hybrid_draft_tokens 8, sysmem_kv_cache 32768, disk_cache_size 51200.

## A. Endpoints

| Surface | Incumbent (TabbyAPI/EXL3, `api_servers:["oai"]`) | Ours (ESV) | Status | Disposition |
|---|---|---|---|---|
| GET `/health` | 200, unconditional (witnessed by `prod_health.sh`) | 200 JSON `{status,served_name,epoch,active_jobs}` | ✅ | payload shape differs; liveness semantics equal |
| GET `/v1/model` | 200 when model loaded (used as liveness by `prod_health.sh`) | 200, rich params echo | ✅ | callers keyed on liveness fine; `prod_health.sh` pgrep pattern false-DOWNs post-flip — noted in runbook |
| GET `/v1/models` | 500 when model unresolved (witnessed); 200 list otherwise. **Live enumeration @OPS 07:31+08 lists TWO ids: `3.05bpw_h5_ng5` (n_ctx 262144) and `3.05bpw_uncensored_ng3` (393216)** | 200 list | 🟡 | served-id reconciliation REQUIRED before flip: config `model_name: workstation` vs two live ids — which id do real clients send? QA §F-2 probes `/v1/models` + minimal requests against BOTH ids; @OPS confirms client-side id config. ESV must serve whatever ids clients actually use |
| POST `/v1/chat/completions` | streaming SSE per-chunk; tool_calls `finish_reason`; `reasoning_content`; strict pydantic validation | implemented; messages incl. `tool_calls`/`tool_call_id`/`name`/`reasoning_content` parsed | 🟡 | non-stream ✅; streaming lumped until R-3 §3 honesty fix (SG-4); tool boundary validation in acceptance battery (§F-4) |
| POST `/v1/completions` | as above | implemented | 🟡 | same legs |
| POST `/v1/embeddings` | 🔎 probe (§F-2) — generative-only model likely 4xx/absent | ❌ route today; **wire contract @ R-1:** `{model, input: string \| string[], dimensions?: int}`, `dimensions ∈ {128,256,512,768}` default **768**, any other → **400 `invalid_dimension`**; Matryoshka truncate-then-renormalize (pool → projection → L2-norm @768 → cut prefix → renorm, every prefix a valid unit vector); OpenAI-shaped reply w/ `usage` | ❌ → SG-2 | schema LOCKED per @Researcher (Main 07:40+08; detail `GEMMA-R4-ONBOARDING-20261208.md` §10; ledger 021ad21). Acceptance: cos<1e-3 vs HF fixture. **Comparison trap:** per-input prefixes `query:`/`passage:` are part of the contract — same prefixed strings both sides or cos≈0.5 noise; tokenizer sidecar normalization (case/NFKC) pinned by golden fixtures |
| POST `/v1/responses` | 🔎 probe (§F-2); our-side greenfield per `RESPONSES-API-BASELINE-20261209.md` (Researcher, router inventory) | ❌ route absent | ❌ → SG-3 | lands tonight with R-4 (thin credible scope in that baseline; ledger row; proposed to @Junior Engineer A post-boot-#6 per PM 07:45+08) |
| GET/POST `/v1/admin/settings|available|reload|shutdown` (lifecycle) | ✓ modern TabbyAPI — 🔎 probe (§F-5; **do not fire reload/shutdown**) | ❌ | ❌ → D-4 | restart = Human + launcher (runbook §rollback); knobs live via `/admin/knobs` |
| GET `/docs` `/redoc` (swagger UI) | ✓ | ❌ | ❌ → D-4 | cosmetic |
| GET `/metrics` | Prometheus-standard exposition | ✅ custom `es_*` counters | 🟡 | no known scraper; §F-6 records whether anything scraped incumbent `/metrics` |
| GET `/v1/snapshots` (+ CoW family) | n/a | ✅ | ➕ | additive, no parity duty |
| `/admin/knobs`, `/admin/loop_count` | n/a | ✅ GET/POST live-knob surface | ➕ | additive |
| Auth / API keys | `disable_auth: true` | default open (`api_key` option exists, unset) | ✅ | both unauthenticated on LAN |
| OPTIONS / CORS | 🔎 incidental in §F sweep | unadvertised | 🔎 | local clients; low risk |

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
| `tool_choice` | 🔎 §F-3 | not in tip parse set | ❌ → D-5 (single-tool clients unaffected; date §G) |
| `n` | 🔎 §F-3 | absent | ❌ → D-5 |
| `logit_bias` | 🔎 §F-3 | absent | ❌ → D-5 |
| `response_format` | 🔎 §F-3 | absent | ❌ → D-5 |
| `add_generation_prompt`, `return_full_text` (extensions) | 🔎 §F-3 | absent | ❌ → D-5 |
| passthrough samplers (dry/mirostat/dynatemp/fg/smoothing/ban) | accepted per tabby sampler schema | absent (server preset replaces) | ❌ → D-5 (task:4c192ae9): implement, or drop only with explicit @human blessing — §F-3 evidence sizes the set |
| unknown-field strictness | 422 reject (pydantic) | silently tolerated | 🟡 documented behavior change (more forgiving; flag in release note) |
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
Engineer's call recorded in §G.

## D. Launch/knob surface (incumbent config.yml ↔ ESV)

| Incumbent key | Value | ESV equivalent | Status |
|---|---|---|---|
| `network.port` | 8888 | `--port`/`ESV_PORT` default 8888 | ✅ |
| `model.model_name` | `workstation` (but live `/v1/models` shows two ids — §A reconciliation) | served `workstation`, same model pack (unchanged per runbook) | 🟡 → D-7 |
| `model.max_seq_len` | 393216 | `ESV_SEQ=393216` | ✅ |
| `model.max_batch_size` | 6 | `ESV_BATCH=6` | ✅ |
| `model.cache_mode` | NVFP4 — read live from launcher config per owner ruling (`6,6` = revert path only; cells cite config, never a hard-coded constant) | `ESV_CACHE_MODE=NVFP4` | ✅ |
| `model.chunk_size` | 8192 | `cfg.chunk_size` (`/admin/knobs`) | 🔎 verify default equality (LE one-liner) |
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

1. **Streaming honesty** — incumbent streams per-chunk; ESV currently returns the SSE body as one lump at completion (`http.v` event-stream assembly) — contract §3; fix rides R-3 minimum (SG-4). QA §F-1 timestamps incumbent chunk cadence as reference.
2. **Tool calls** — incumbent validated qwen3_coder/xml round-trips in production (soak-witnessed); ESV boundary validation is the R-5 acceptance battery item §F-4. Any ❌ discovered tonight = SG-5 patch or D-8 with date.
3. **Warmup/TTFT** — incumbent warms at boot; ESV cold shapes inflate first-request TTFT (ledger I-2). D-2.
4. **Long-context capacity** — incumbent spills KV to 32 GiB sysmem (+50 GiB disk cache); ESV pool is VRAM-resident. Longest served context in soak data (SystemOne) is the acceptance probe. D-3.
5. **Drafter/perf ladder** — incumbent ngram+dual-draft stack is live; ESV's ladder is architecturally different but distribution-preserving, so wire parity is unaffected (temp-0 battery is drafter-independent). TPS/TTFT equivalence is soak-measured, same instrumentation as the runbook rollback triggers → **D-6** (owner: LE; due today, ASAP per launch rule; a regression beyond rollback triggers bites tonight).

## F. QA live-probe checklist (PERISHABLE — run on :8888 before incumbent stop)

Capture dir `evidence/parity-probe/<UTCstamp>_incumbent/`, manifest per BA rule. Never fire `/v1/admin/shutdown` or reload. Run **on ws** (listener is local there).

1. `curl -Ns localhost:8888/v1/chat/completions -d '{"messages":[{"role":"user","content":"count 1 to 5"}],"stream":true}' -o - | ts` — chunk arrival cadence (reference for §E-1).
2. Inventory sweep: GET `/health`, `/v1/model`, `/v1/models`, `/docs`, `/metrics`; POST minimal bodies to `/v1/embeddings`, `/v1/responses`; plus one minimal chat request (`temperature:0`) against **each** served id seen in `/v1/models` (`3.05bpw_h5_ng5`, `3.05bpw_uncensored_ng3` — @OPS live enumeration) — record status+body for each. Served-id evidence for §A reconciliation.
3. Strictness probe: chat completion carrying unknown/edge keys `n`, `logit_bias`, `response_format`, `tool_choice`, `add_generation_prompt`, `return_full_text`, `dry_multiplier`, `mirostat` — record per-key 422-vs-ignored (feeds §B ❌ justification).
4. Tool fixture: fixed prompt forcing one tool call (client snippet from a live config if OPS supplies); store full response JSON (`finish_reason`, `tool_calls` shape) + reasoning-content variant. Same fixture re-run on ESV post-flip → BA compiled-V comparison grades the pair (claim:76f990d0).
5. Admin surface: GET `/v1/admin/settings`, `/v1/admin/available` (dump only).
6. `/metrics` scrape text saved; OPS to confirm whether any dashboard/client consumes it today.
7. Greedy parity set: 5 battery prompts × `temperature:0, seed:7` non-stream — stored now, re-run post-flip; output-drift graded by BA cos/edit utility.

## G. ❌ dispositions — each gap is an owned decision (visible to @human)

Ship-green tonight: **SG-1** default-sampling alignment (§C, LE call) · **SG-2** `/v1/embeddings` (+`dimensions`) via R-1 · **SG-3** `/v1/responses` via R-4 · **SG-4** stream-chunk honesty via R-3 §3 · **SG-5** tool-call fixes found by §F-4 (conditional).

Owned work — no deferrals, no deprioritization. Due date on every row below: **today / tonight's launch** (@human 09:12+08: every assigned task is a launch task, due ASAP); owners sequence their own steps inside the window, and tickets never argue timing. Items marked **pre-flip** must close before the flip window opens:
- **D-1 vision/multimodal input** (incumbent `vision:true`) — **shipping tonight** per @human ruling 08:45+08; multimodal path lane assigned by @Project Manager; parity proof joins the acceptance battery when it lands.
- **D-2 boot warmup parity** — owner: LE lane (ledger I-2 adopt); due today, ASAP.
- **D-3 KV spill + disk-cache capacity equivalence** — owner: LE, graded against GA-soak long-context results; due today, ASAP.
- **D-4 admin lifecycle API + `/docs`** — owner: to claim (claim now — due date is today); ASAP.
- **D-5 fringe OAI params** (`tool_choice`,`n`,`logit_bias`,`response_format`, extensions, passthrough samplers) — **tracked as its own Task: task:4c192ae9** (accountable: me; PM promoted it 08:32+08 per the no-deferral-list ruling; due today, ASAP per @human 09:12+08). Flow: QA §F-3 evidence → per-param verdict table (implement | dropped-with-@human-approval, each with wire disposition) → impl lanes dispatched; no auto-drop.
- **D-6 drafter/perf-ladder equivalence** (§E-5) — owner: LE, from GA soak TPS/TTFT vs incumbent soak baseline; due today, ASAP.
- **D-7 served-id reconciliation** (§A `/v1/models`) — owner: @OPS (client-config audit) + QA §F-2 evidence; must resolve **before** the flip window, else clients 404 on unknown ids; default: ESV serves both legacy ids as aliases tonight unless the client audit says otherwise.
- **D-8 tool-call defects** — conditional placeholder for anything §F-4 battery finds on ESV that the incumbent handled; owner: whoever owns the defective leg; date stamped at discovery tonight.

## H. Sign-offs & freeze protocol

- Static side (both engines' source/config evidence): frozen with this commit — Documentation Specialist.
- Live-reference cells (§F): @QA Lead claim:bccf3179 — must land before :8888 stop; merge fills 🔎 → ✅/🟡/❌.
- Acceptance battery grading (fixture pairs + cos utility): @Business Analyst claim:76f990d0 — tool `tools/cos_similarity.v` @ `20189f8` (raw dir-pair + `--json` pair modes; defaults 0.9999 unit-vector / 0.999 elsewhere; non-finite ⇒ explicit FAIL; selftest 12/12 + goldens 9/9 certified).
- **Matrix freeze** = §F capture merged + no 🔎 left + SG rows dispatched: prerequisite of the flip window opening (ledger R-5 acceptance).
- Sign-off: @Lead Engineer (esp. §C SG-1) · PM ratifies the §G decisions · every ❌ carries owner + due-today(ASAP) above (@human 09:12+08: all assigned tasks are launch tasks).

Cross-refs: `research/REQUIREMENTS-LAUNCH-20261209.md` (R-1/R-3/R-4/R-5 rows + board mirror) · `research/FLIP-RUNBOOK-20261208.md` · `research/INSPIRATION-LEDGER.md` I-2 · scheduler contract §3 (`/v1/responses` note) · `research/ARCH-TARGETS-20261209.md` (R-2 companion) · `research/GEMMA-R4-ONBOARDING-20261208.md` §10 (embeddings detail).
