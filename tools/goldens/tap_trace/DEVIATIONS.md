# Pinned deviations (six-item list, verbatim from golden5 MANIFEST)

Source: `golden/MANIFEST.md` of the golden5 drop, sha256 `9b87f68d181ac317…`
(re-hashed byte-identical on both hosts; §Method states speculation zeroed and the
plain-`Qwen3ForCausalLM` testbed). Local copy verified `sha256sum -c` green on the
workstation at battery-authoring time. Per LE ruling + PM ratification, this six-item
list is the contract context for every Mode T grade emitted by `tap_trace --golden`.

## Pinned deviations (owner-blessed contract edges + capture-side facts)
1. **moe_out skip-list for this binary** — cause, verbatim (QA, contract pin): "seam emits zero
   moe_out sites in this binary; restore with next natural rebuild (Finding A/B)". Symmetric golden
   side: driver emits exactly the 84-class universe, any golden-extra stage would be dropped.
2. **rewind_event basis** — verbatim capture basis (thread seq 1352): lp1 `trace_seed.jsonl` writes
   `leg_meta` + 2× `{"kind":"rewind_event","forced":true}` receipt-derived (banked fib_rw2/rw3 are
   identical-prompt back-to-back forces by construction). Blessed by contract owner with amendment
   (thread seq 1378): rows may be derived from serve-log markers **or** from the banked-receipt
   structure; whichever basis is used must be named verbatim in the manifest. Receipt-derived is
   the named basis for the engine legs this golden is graded against.
3. **Reference prefill covers pt−1 tokens** — `exllamav3/generator/job.py` `prefill()`:
   `prefill_end = min(prefill_end, len(seq.sequence_ids) - 1)`. Golden step 1 emits 255 rows
   (prompt positions 0–254); step 2 is a single-row decode feeding prompt token 255; steps 3..129
   feed output tokens 1..127. Mode T's "rows==256 event each side" anchor therefore has no golden
   counterpart event; proposed amended anchor (for @QALead to pin): golden anchor = step-1 rows
   (ordinals 0–254) ⊕ step-2 row (ordinal 255) → exactly 256 rows, joining engine prefill rows
   0–255 1:1 by position. Golden decode pool then spans output-token ordinals 1..127.
4. **Eager execution** — `EXL3_FWD_GRAPH=0` forced for capture (see Method); replayed-graph forwards
   would mutate no Python-visible taps and duplicate warmup forwards.
5. **Natural greedy divergence (PB-2 intelligence)** — unconstrained g0 audit diverges from the
   banked ES completion at token 1 (common prefix 0/625). Reference and engine legitimately disagree
   argmax in tie-heavy loop regions on this testbed quant; P4 acceptance on the real model must not
   be naively extrapolated from flip-free behavior of the teacher-forced legs.
6. **Reference is plain Qwen3 semantics, not the adapted graph** — weight-level ruling by
   @LeadEngineer (2026-12-08, thread seq 1517/1522 ask): the golden `model.safetensors` header
   (parsed Python-free, JSON header via dd+jq) lists exactly 705 keys — the same archive and
   tensor count the engine boots ("705 tensors, 28 layers, gdn=0, qsa=28") — with plain Qwen3
   module names (`embed_tokens`; per-layer `self_attn.{q,k,v,o}_proj` + `q_norm`/`k_norm`;
   `mlp.{gate,up,down}_proj` as EXL3 `suh/svh/trellis` quant packs; final norm; `lm_head`) and
   ZERO adapted-branch tensors (case-insensitive name grep `qsa|index|ple|shared|expert|ngram|
   mtp|seal` → 0 matches). exllamav3's `Qwen3ForCausalLM` therefore evaluates the shared vanilla
   weight set under vanilla graph semantics, while engine-synthesis runs adapted-graph semantics
   (QSA wiring, YaRN blend, shared-expert/PLE graph-level handling) over the same tensors; the
   quant format is identical on both sides, so the Mode T divergence is graph-semantics-driven,
   not weight-set- or quant-driven. Consequence (PM framing ratified, QA relabel agreed):
   Mode T min-cos>0.999 measured engine-vs-vanilla — a legitimate sanity gradient (bit-identical
   L0 = plumbing proof; smooth mid-stack trough, late-stack/logit convergence) but NOT the PB-2
   numerics-equivalence axis, which remains Mode S self/symmetric traces + output-level
   equivalence. No dedicated root-cause pass is implied by the Mode T magnitudes pre part-2.
