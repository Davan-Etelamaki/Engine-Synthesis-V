# P0→Ship registry — keyed to Human roadmap Phases 1–4 (msgs 22:22/22:16 +08, 2026-12-08)

Keeper: @Business Analyst. Rows keyed to the Human's Phase/item numbers verbatim so nothing silently
falls off. Lifecycle: OPEN → FIXED(commit) → GRADED(receipt/pack). Cutover only after Phase 4 green on
FINAL binaries. Legacy pins `7d329a40…`/`ffe18f13…` and GA baseline `ec5294b7b1c41a85` are RETIRED for
forward grading (LA ruling seq 2193: baseline bound to current engine hash — re-forge per P0 landing,
never reuse). Two-boot determinism window re-runs on kit v5 (`e5c6d1c5a7cfdad6`) per landing batch —
3-minute operator cost, BA lane.

Structural scope finding (LA, verified on GA boot logs): every testbed boot printed
`loaded 705 tensors (28 layers, gdn=0, qsa=28)` — 0.6B testbed has ZERO GDN/QSA/PLE layers, so the
passed campaign never exercised prod subsystems. All prior receipts inherit this scope; per-subsystem
reference gates (Phase 4) replace whole-model parity as the correctness instrument.

Legend: ✔ = BA-verified in source @ `7c462e3`; ◐ = asserted (Human/LA), audit pending; ★ = LA-refined.

## Course corrections (Human seq 2200/2204, 22:27–22:29 +08) — BINDING
1. **0.6B testbed is a kernel-code-writing tool only.** Non-kernel work — correctness, quality, perf,
   feature verification — runs on the **Qwen4 35B model on sm89-host**, which HAS GDN layers, a PLE table,
   and the full prod architecture. Framing whole-campaign validation around 0.6B coverage was drift
   back toward a previously-banned pattern; QA suites and Phase-4 gates target 35B on sm89-host except
   kernel-unit work.
2. **The PLE table is ALWAYS host-offloaded — never in VRAM.** Any plan that sizes or places the PLE
   table in VRAM is wrong by definition. Phase 3.1 scope is therefore GPU-side COMPUTE for PLE
   projections/norms/conv1d fed from the offloaded table (overlap, batching) — table residency stays
   on host. VRAM-budget checks must keep the table out of the footprint.
3. **EXL3 only — we never run BF16** (Human law, PM seq 2214; BF16 debris deleted off sm89-host by Human).
   CORRECTED PATH (Human seq 2233–2237, PM seq 2239, BA live verify ~14:42Z): the canonical Qwen4-35B
   EXL3 has always been ON sm89-host — `/mnt/windows/models/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw` (55 G, three
   safetensors shards, mounted partition, 315 G free). No cross-machine transfer exists or is needed;
   earlier home-disk-only searches produced a false "absent" claim, retracted. ENFORCEMENT: every gate
   manifest names the model path — a run on the wrong instrument is detectable from the artifact alone.
   Home-disk figures (8.0 G free; `~/Repos` 12 G, `~/.cache` 11 G with `~/.cache/v` regenerable) govern
   scratch growth only, not model location.

## Phase 1 — P0 correctness
| ID | Item | Status | Verified / anchor | Fix commit | Receipt |
|----|------|--------|-------------------|-----------|---------|
| 1.1 | SealKV FP16 cross-layer aliasing *(PM/LE dispatch alias: "row 1.2")* — `sealkv_fp16_sink_tail` allocated 1 layer (missing `* num_kv_layers`); un-strided `kv_bufs.sealkv_fp16` base in `qwen4_exp.v` → every layer attends layer N-1's K/V; wire fp16 sink/tail into `nvfp4_paged_prefill_kernel`; `es_sealkv_seal_page` interleaved `[slot*2+0/1]` layout | FIXED ✔ (grading pending) | repro landed (row 1.6 + evidence section); fix verified on remote main | `ebeee01` — "SealKV FP16 sink/tail arenas strided per KV layer", 2026-12-08T15:10:32Z, 7 files (`es_nvfp4_sealkv.cu`, `es_stub.c`, `es_kernels.h`, `ffi.v`, `gpu_loader.v`, `safetensors.v`, `qwen4_exp.v`) | grade = boot receipt ✅ (fresh pins engine `6fb875f70168` / libes `d534278fddac`, `gdn=30, qsa=10`, clean boot, kit env serial) — `!`-run SURVIVES fix ⇒ KV-tail aliasing exonerated as degeneration source (row 1.6); determinism re-forge on new pins pending (window stage 3) |
| 1.2 | Real GDN kernel — `es_gdn_staged.cu` placeholder (mean(Z) beta/decay; no in_proj_a/b, A_log, dt_bias, 16→48 GQA repeat, per-head RMSNorm); per-layer×slot state stride across 36 GDN layers; stop dt_bias aliasing into gdn_conv_b | OPEN ✔ | 0 refs to gating inputs in file (BA grep); LA confirms staging-only, no delta-rule recurrence | — | — |
<!-- spec LANDED: `.scratch/la/GDN_REFERENCE_SPEC.md` sha16 `42c788c9d835c1ba` (normative source transformers v4.57 modeling_qwen3_next.py); G-T3 two-layer aliasing test instrument = Qwen4/sm89-host or ≥2-GDN-layer excerpt, never 0.6B (gdn=0 by construction) -->
| 1.3 | MTP head + scratch — grouped RMSNorm 4×2560 (unit_bias=1) on full `streams_f32` not truncated [10240]; `d_positions`/`d_seqlens` advance per draft step s≥1; `streams_f32`(+320MiB) overflows `moe_scratch`(+352MiB) >819 prefill rows — size from max_prefill_chunk | CHECKED ✔ (2 pass / 2 fail; fixes unlanded) | LA check on `ebeee01`-era source: grouped RMSNorm width PASS (full 4-stream width, collapse-then-norm order ok); no trunk-aliasing PASS (bands disjoint; bsz=1 head buffers generous; if I4 batches MTP: logits ≤19 rows, streams ≤102); **MTP-P1 FAIL** = draft-loop cache-position staleness — `forward_mtp_draft` uploads only `cur_toks` per step, `d_positions`/`d_seqlens` never advanced → each draft step RoPEs at trunk row-0 position and overwrites the same KV base_pos; cross-step conditioning broken (affects draft acceptance only — trunk re-verify keeps emits correct); **band FAIL** = trunk `streams_f32` fixed 32 MiB → 819-row capacity at prod dims vs `chunk_size` 8192 (pure-prefill ≥820 rows writes past b+352 into moe bands; ≥3355 breaks 16 MiB hidden band) — LONG-PROMPT defect, not fired by short repro prompts; fix = clamp `take` to band capacity + boot assert, or derive bands from max(bucket, chunk_size); fold into Phase-1 server batch (`next_prefill_batch` seam, with :669 rewind story) | — | LA verdicts seq 2318; defects split to rows 1.3a/1.3b |
| 1.3a | **MTP-P1** draft-loop cache-position staleness — `forward_mtp_draft` builds one `EsGraphDesc` with `d_cache_seqlens=m.kv_bufs.d_seqlens` (`qwen4_exp.v:2117–2130`), loop `s=0..num_drafts-1` uploads only `cur_toks` (:2153); `d_positions`/`d_seqlens` never advanced, no kernel writes them (`es_kv_ops.cu` reads `base_pos` :45,:85, `prev_seqlen` :147) → each draft step RoPEs at trunk row-0 position and overwrites prior step's KV slot; cross-step conditioning broken | OPEN (new) | severity: draft acceptance loss — emitted tokens stay correct (trunk re-verify; consistent w/ P4 lossless-verify). Fix: bump `d_positions=[last_pos+s+1]`, `d_seqlens=[parent_len+s+1]` per step (4-byte H2D each) or device-side bump in append kernel; folds into Phase-1 MTP batch | — | LA seq 2318 |
| 1.3b | **PREFILL-STREAMS-OVERFLOW** — trunk `hc_slots.streams_f32` fixed 32 MiB band (`gpu_loader.v:85`, bands hard-coded `qwen4_exp.v:505–564`) = 819 rows @ prod dims (40 KiB/row; 1024 @ Qwen4) while `next_prefill_batch` caps `take` at `chunk_size`=8192 (`scheduler.v:332–335`, only clamped while generating); pure-prefill ≥820 rows writes past b+352 into moe/expert bands; ≥3355 rows breaks 16 MiB hidden band | OPEN (new) | severity P1: long-context production exposure at 400k ctx (8k chunks routine); DORMANT at tonight's short repro prompts. Fix: clamp `take` to streams-band row capacity + boot-time assert (illegal chunk/arena combos fail loud), or derive bands from max(bucket, chunk_size); folds into Phase-1 server batch — one seam with :669 + `max_tokens` rewind items | — | LA seq 2318 |
| 1.4 | Scheduler/server/concurrency — continuous batching (prefill+decode one forward); true incremental SSE + dedicated scheduler loop feeding per-job channels; global `h.mu` serialization ✔ http.v:571 + concurrent-drop `if !found { break }` race ✔ http.v:669; spec-decode KV/GDN rewind + CoW checkpoint restore + initial_seq==tokens.len re-prefill fix; ★ `max_tokens` truncate at http.v:770–773 trims emitted tokens WITHOUT rewinding their KV/GDN advances — one transactional rewind story with the spec triple | OPEN ✔ (locks/race) | scheduler contract LANDED + normative: `.scratch/la/SCHEDULER_CONTRACT.md` sha16 `e92405274ff2b7d7` (single scheduler-owner thread mutates scheduler/KV/GDN/store; handlers inbox+per-job channels; one batched mixed prefill+decode forward; CoW preemption; row-descriptor ABI §2/I4); ★ boot-hardening (LE): bare default env (`MAX_SEQ=393216`) plans 51.4 GiB arena on 24 GiB card, dies at bare `cudaMalloc rc=2` — boot assert must cover TOTAL-ARENA-vs-CARD with named-region error, not only chunk bands; observed single-frame buffering on real Qwen4 streams (I6 context for this lane, not tonight's fix list); QA concurrent torture test = done-criterion | — | — |
| 1.5 | Stop tokens / BPE / config / ReplaySAM / DiskTier — ★ remove unconditional [151643,151645] seeding (http.v:98; :97–113 already merges tokenizer stops — defect is foreign-vocab seeding; fallback only when tokenizer silent); `encode_readonly`/locked `word_cache` ✔ bpe.v:53,704,708; `EXL3_DRAFT_TOKENS=0`/`HYBRID=0` honored ✔ guard main.v:143–147 + no mtp_draft_tokens overwrite; `/admin/knobs` snapshot read in fwd; replay_sam prev_pos + DiskTier fsync | OPEN ✔ | mixed ✔/◐ per sub-item | — | — |
| 1.6 | Degenerate generation on Qwen4: pure `!`-run completions, byte-deterministic across two boots × 4 probes at temp 0/seed 42 (both prompts) — localize via one-token forward + per-layer activation norms (LA discriminator: first GDN-block norm collapse ⇒ 1.1/1.2 D1/D2 aliasing/fabricated decay outranks 1.5 tokenizer path) | REPRODUCED ✔ GRADED ✔ (BA raw regrade + QA independent regrade agree: 4/4 `suspect_degenerate`, dominance share 1.000) | offline repro = raw req/resp pairs in repro tars, no GPU needed; QA seed pack filed @ `e713e98` (rig v3 dominance classifier + transport-error verdict; ga_window v6 defaults I8 serial) | — | repro `REPRO_20261208T145240Z` sha16 `b399515faf07d330`; QA grade batch `e713e98` — SURVIVES `ebeee01` (identical shape on new pins, share 1.000) ⇒ narrowed to token-config/BPE/stop path vs GDN fabricated-decay (LA D1/D2); LE activation-norm discriminator + V1 packing probe in flight |

### Phase 1 repro evidence — Qwen4, sm89-host, 2026-12-08 (BA-operated; rig = QA `repro_quality.sh`)
- Authoritative run: rig v2 sha16 `f0f59e4f1f9b349f`, `REPRO_20261208T145240Z.tar.gz` sha16 `b399515faf07d330` (sm89-host `~/.scratch_qa/ga_out/`, mirrored workstation); control run v1 `d92c9e1ebeaf3f6d`, `REPRO_20261208T144748Z` sha16 `a57595b146043345` — verdicts agree.
- Instrument witnesses (in-tar summary): `BIN=7d329a406056…` `LIB=ffe18f13813e…` `MODEL_DIR=/mnt/windows/models/Qwen4-35B-A3B-SAGE-REXL3-3.27bpw`; boot log `loaded 95926 tensors (40 layers, gdn=30, qsa=10, kv_pages=384)` — quality set exercised real GDN/QSA layers for the first time.
- RAW REGRADE (BA, awk over tar `raw/`, pre-registered classifiers insufficient): all 4 completions across both runs = continuous `!`-run, dominant-char share **1.00** (128/128, 64/64 non-space) — deterministic total generation degeneration on Qwen4 at temp 0 / seed 42, both prompts. stdout labels `clean`/`short` masked it → dominance criterion approved (PM seq 2287): `suspect_degenerate` ⇔ one char or ≤4-char unit >70 % of non-space chars. Points at 1.5 token-config/BPE/stop-token path in addition to 1.1.
- Chat-probe emptiness = rig defect, NOT engine: SSE bodies are `Unknown endpoint /v1/chat` not_found (rig posts `/v1/$ep`; engine route is `/v1/chat/completions`, http.v:1094). Rig v3 one-line fix = QA lane; chat column currently carries no engine evidence.
- Environment law compliance: 0.6B copy deleted from sm89-host `~/models/exl3` (only `_incoming/` remains); sm89-host gates run Qwen4 only; both windows torn down (final teardown 14:52:54Z, GPU idle 29 MiB witness).
- Grading sealed: QA independent regrade agrees (4/4 `suspect_degenerate`, share 1.000, locked before BA post); seed pack `evidence/repro/20261208T145240Z_p0-4-seed/` @ `e713e98` (manifest names model path, pins, rig v2 provenance, both tar sha16s). Instruments since: rig v3 `feba391beb7c6986` (chat route fixed, dominance classifier baked, transport-error vacuous-reject), `ga_window.sh` v6 `e7ad9c02e733bea8` (defaults `EXL3_SCHED_MODE=serial`, names mode — I8), `toks_gate.sh` v1 `746f6b1ec64c6aae` (lanes throughput, usage-meter authoritative). Symptom SURVIVES fix `ebeee01` (see row 1.6) — baseline `b399515faf07d330` remains the pre-fix comparator.

## Phase 2 — P1 feature & launcher parity
| ID | Item | Status | Fix commit | Receipt |
|----|------|--------|-----------|---------|
| 2.1 | QSA indexer + sparse attention wired (qsa_stage_and_pool/topk consumed in paged attention) | OPEN | — | — |
| 2.2 | Multi-slot PLE + spec-decode rewind (drop slot0 hardcoding; rewind()/stash()) | OPEN | — | — |
| 2.3 | Device-backed PageTable/DiskTier + preemption/recovery; draft merger GS+MTP continuation; record_veto() | OPEN | — | — |
| 2.4 | Launcher/API parity — EXL3_LOOPED_QWEN_OVERLAY wiring, --api-key/api_tokens.yml, LAUNCHER_DUMP_ENV, remove `sleep 5` (ESV.sh:43), OpenAI/TabbyAPI gaps (live stop seqs, enable_thinking, array content, typed tool args, X-API-Key+CORS, incremental UTF-8) | OPEN | — | — |

## Phase 3 — P2 performance
| ID | Item | Status | Fix commit | Receipt |
|----|------|--------|-----------|---------|
| 3.1 | PLE CPU→GPU (projections/norms/conv1d); re-enable CUDA graphs with PLE (qwen4_exp.v:1673) | OPEN | — | — |
| 3.2 | GEMV/GEMM: ROWS=1/2/4 HFMA2 specialization, svh FWHT-128 epilogue fusion, tiled smem/cp.async prefill GEMM (replace 16×16 non-smem, es_gemv.cu:1346–1377) | OPEN | — | — |
| 3.3 | Split-KV/FlashDecoding 10k+ decode; FA tiling prefill; single-pass es_qsa_topk scoring | OPEN | — | — |
| 3.4 | Sync/overhead hygiene: batch 3× dma_h2d_sync (GraphBucketRunner.update_and_launch ffi.v), tap_stage guards (m.tap_dir.len>0, qwen4_exp.v:1533/1585/1587/1628/2224/2235), rmr cache in es_gr_mix_f32, fused QSA de-interleave (24×rows D2D), drop per-step tokens.clone()/double sam.ingest() | OPEN | LE opportunistic | — |
| 3.5 | 6-lane aggregate ceiling (183–194 testbed watch → prod authoritative) | OPEN | LA sm89-host profiling tonight | — |

## Phase 4 — verification gates (BA grades; QA runs)
| ID | Gate | Instrument |
|----|------|-----------|
| 4.1 | Clean greedy parity: France + 128-tok Fibonacci NO LOOP; true SSE probe; tok/s > 260.41 (exl3 baseline) — behavioral/quality judgment on **Qwen4/sm89-host per model law** (0.6B = workstation kernel-validation scaffold only, never a quality instrument; deleted from sm89-host) | QA suite |
| 4.2 | Single-layer 3.05bpw_uncensored_ng3 cos_sim >0.999 vs exllamav3 per layer kind — per-subsystem matrix (GDN recurrence, QSA top-k, PLE, MTP head; LA design) | NEW primary instrument |
| 4.3 | make check-c; build CUDA_ARCH="sm_89 sm_120"; build-cpu; 13/13 conformance BOTH models | CI |
| 4.4 | Re-forged determinism: two-boot window kit v5 per P0 landing batch, **runs/re-forges only under `EXL3_SCHED_MODE=serial`** (I8: continuous-mode gates grade semantically — classifiers + cos-sim, never canonical-hash equality; every manifest names the mode); baseline re-forge, never reuse | BA op |
| 4.5 | sm_120 workstation cert (tabby stopped, supervised ~1–2h window, Human) — only after Phases 1–3 green on sm89-host | scheduled later |

Gate law (I6): with spec-decode, SSE frames arrive as accepted-token bursts at STEP boundaries — frame gates assert monotonic per-job step indices; per-token-cadence assertions are void. Classifier law: `suspect_degenerate` ⇔ one char or ≤4-char unit >70 % of non-space chars (PM-approved after `!`-run escaped fence/dup-line rules).

Method: `git rev-list --count 1ec30c3..origin/main -- <file>` = 0 across five named files at registry
creation; anchors spot-checked each registry update. Quality law: conformance 13/13 passing alongside
visible degeneration → repetition/quality set is a PERMANENT graded gate (BA grades beside numerics).
