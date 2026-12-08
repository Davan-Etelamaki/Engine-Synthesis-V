# EmbeddingGemma-2 onboarding brief + exl3-fast-quant fitness (R4 groundwork)

Date: 2026-12-08 (UTC) · S0 tensor-survey addendum 2026-12-09 (UTC) · Author: @Researcher · GPU: none required (pure web/code research + header-only range reads; all facts fetched/verified this pass)
**Scope lock (Human, 2026-12-08): target is `google/embeddinggemma-2` ONLY** — not Gemma 2/3/4 LMs, not embeddinggemma-300m. Family facts below appear only where they change an EG2 decision.

## 1. Verdict

Onboarding EG2 = integrating a **prefill-only, bidirectional, small transformer encoder** — not a generative model. No decode loop, no sampling, no MTP/speculative, no Markov/PLE-hot-row vocab machinery, KV never read across steps. That removes most of the engine's complexity from the critical path and puts three deltas in front instead:

1. **bf16 numerics** — hard requirement (model card: fp16 yields NaN or silent degradation). Engine computes fp16 end-to-end today; loaders recognize BF16 only as a stored dtype. This is the single biggest architectural delta.
2. **Bidirectional + windowed attention** — paged kernels are strictly causal; a non-causal/windowed single-pass variant is needed. Easy-relative-to-what-we-have because there is no incremental decode.
3. **SentencePiece unigram tokenizer + new endpoint** — BBPE-only today (`src/tokenizer/bpe.v`); `/v1/embeddings` does not exist in `src/server/http.v`.

exl3 fitness (§8): **decode side good** (kernels exist; every EG2 matrix dim is power-of-two aligned; small matrices make trellis search *fast*), **produce side unproven** (no exl3 EG2 asset exists in the wild; accuracy margin vs Google's QAT habit is the open empirical question). The quant study itself needs **zero engine GPU work** — one vendor-tool quant + a CPU reference battery decides it.

Three decisions owed before build (see §9): bf16 kernel-surface investment, tokenizer native-port vs offline transcode, vendor-appliance quant pilot acceptance.

## 2. The model

| | |
|---|---|
| Repo | `google/embeddinggemma-2` — `model_type: embedding_gemma2`, arch `EmbeddingGemma2Model`, **apache-2.0** (ungated), HF-created 2026-09-14, 362k dl |
| Weights | single `model.safetensors`, 1,488,915,288 B, **bf16** (no index file — tree API verified); ST modules `1_Pooling/` `2_Normalize/` on top |
| Backbone | `embedding_gemma2_text`, built on **Gemma 4 family** weights, **bidirectional**, paper arxiv:2610.37364 (v2 html read: arch + method §) |
| Params | 744M total; text-only 271M (backbone + per-layer PLE); + vision 167M → 439M; + audio 305M → 577M; **encoders selectively loadable** (paper) — **S0 confirmed**: the single shard is namespaced `language_model.*` 271.0M/413 tensors (516.9 MB bf16), `vision_tower.*` 167.4M, `audio_tower.*` 304.8M, adapters `embed_vision/embed_audio.embedding_projection` 512×768 / 512×1536. Text-only load consumes **~35 % of the file** (seek-over the rest). |

Text-config (exact, from config.json): 24 layers, hidden 512, intermediate 2048, global heads **4 Q / 2 KV, head_dim 256**; `per_layer_config` overrides layers **{5,11,17,23}: head_dim 512, num_kv_heads 1 (MQA)**; `layer_types` = 5 sliding : 1 full repeating; `sliding_window` **512**; `rope_parameters` **per layer kind** — full_attention θ=1e6, sliding_attention θ=1e4 (plain, no YaRN); `hidden_activation: gelu_pytorch_tanh`; `rms_norm_eps` 1e-6; `embedding_dim` **768**; `hidden_size_per_layer_input` 512; `max_position_embeddings` / vocab **262144**; **no softcap fields in the text config** (audio tower alone carries `attention_logit_cap 50.0` + `use_clipped_linears true` — out of text-only scope).

**Heterogeneous geometry is structural**: every 6th layer changes head_dim (256→512) and KV count (2→1). Any engine assumption of uniform head geometry across layers (page layout, tile widths, `num_kv_heads` as a global ABI arg) breaks; it must become per-layer state.

PLE (paper §, simplified vs Gemma 3n — **no separate vocabulary table**) — **tensor-real (S0)**: one global input projector `language_model.ple.per_layer_model_projection.weight` **12288×512** (= 24×512 rows: one GEMM on embed_tokens produces all per-layer PLE inputs, sliced by layer) + `per_layer_projection_norm`(512); per layer `ple_block.per_layer_input_gate` + `ple_block.per_layer_projection` (both **512×512**) + `ple_block.post_per_layer_input_norm`(512). Total ≈18.9M params. Exact equation mapping (which 512×512 is gate vs out; where the global slice feeds) — confirm against modeling source at S1: `P = RMSNorm(p_l(T_in))`, gate `G = GELU(gl(h))` elementwise-multiply, then `RMSNorm(u_l(·))` added to the residual stream. Paper ablations: injecting the full-depth summed signal **early** was unstable (they diagnosed by reversing injection order); a full PLE vocab table was counterproductive at this scale. Consequence for us: the engine's existing independent-table/hot-row PLE design (`ple_hot_rows 16384`) does not apply — EG2 needs the lightweight per-layer dense-projection variant, and its 18.9M params are a prime quant target (§8).

Encode contract (card + paper §2.2): input = `<bos> ⊕ segments ⊕ <eos>`; asymmetric prefixes `"task: search result | query: "` for queries, `"title: {title} | text: {content}"` for passages; final hidden state → **masked mean-pool → linear f(512→768) → L2-normalize**; **MRL** truncatable dims 128/256/512/768 (truncate then renormalize); operational context 8192 tested (runtime allows 262K). **Dtype warning verbatim from the card: bf16 or fp32 required — fp16 produces NaN or silent degradation.**

Special-token ids (tokenizer_config): bos 2, eos 1, pad 0; Gemma-4-generation specials: `boi 255999`, `boa 256000`-ish, image/audio/video/eoi/eoa in 258880–258884, `<|turn>`/`<channel|>`/`<|think|>`/tool tokens, escape_token `<|"|>`.

## 3. Loader deltas (vs the Qwen path)

Verified against `src/loader/safetensors.v` (1047 ln) and `src/model/qwen4_exp.v` (2348 ln):

| Gap | Evidence | Work |
|---|---|---|
| model_type gate: `is_dense := … model_type in ['qwen3','qwen2','llama']` | safetensors.v :109, :137 | Add `embedding_gemma2` (+`embedding_gemma2_text`) branch; parse nested `text_config`, `per_layer_config`, `layer_types`, per-kind `rope_parameters`, `embedding_dim`, `hidden_size_per_layer_input`; tolerate absent capping fields |
| No standard-transformer LayerKind — only `{qsa_full_attention, gated_delta_net}` | qwen4_exp.v :10, :402 | New kind: `std_attention` with sliding/full variant; no HC/GDN/MTP wiring in the EG2 graph |
| Weight bases hardcoded Qwen names (`${p}.self_attn.{q,k,v,o}_proj`, `q_norm/k_norm`, `${p}.mlp.*`, MoE aliases) | qwen4_exp.v :737–:851 | EG2 name bases (**S0-verified**): `language_model.layers.N.self_attn.{q,k,v,o}_proj` + `q_norm`/`k_norm` (dim = head_dim: 256 normal / 512 MQA layers), four norms (actual: `input_layernorm`, `post_attention_layernorm`, `pre_feedforward_layernorm`, `post_feedforward_layernorm` — Gemma-standard), `mlp.{gate,up,down}_proj`, `ple_block.*` (§2), plus **`layer_scalar`** (rank-0, one per layer — residual-mix scalar, semantics confirm at S1); RMSNorm **weight-plus-one** convention — engine ABI already affords it via `unit_offset` on `C.es_rmsnorm_f16`, ffi.kernels.h — semantics check is a no-GPU grep of the kernel |
| Single global rope theta (`C.es_rope_yarn_f16(…, base_theta, yarn_scale, …)`) | ffi.v / es_kernels.h | Pass per-layer-kind theta (1e4 sliding / 1e6 full); no YaRN scalars for EG2 |
| bf16 recognized only at load (`match w.meta.dtype { 'BF16' { QuantFormat.bf16 } … }` — safetensors.v :582, :596; also gpu_loader.v, es_gemv.cu store/load sites); compute is fp16 everywhere | §5 | see §5 |
| Tied embeddings, **no lm_head** — vocab-logits path never runs; `C.es_embed_lookup_f16` exists, no pooling kernel | ffi.v | New pooling+projection+L2 epilogue; embedding table lookup stays bf16 |

No config/arch dimension in `src/config/runtime_config.v` (env knobs only) — EG2 shape facts ride the loader, as today. Graph buckets [8,32,64] unaffected (batch axis); `page_size 256` irrelevant for encode-only (§4).

**Tensor inventory — S0 DONE (2026-12-09, header-only range read; no full download)**: 1376 tensors, **single dtype BF16, 744,371,992 params / 1419.8 MB**, header 171,296 B, `format: pt`, no metadata beyond format. Namespaces: `language_model.*` 413 tensors (text-only set, 516.9 MB), `vision_tower.encoder.*` 16 std-attn layers + patch_embedder, `audio_tower.layers.*` 12 conformer-style layers (relative_k_proj, per_dim_scale, lconv1d depthwise+gated, dual FFN, **clipped linears with baked `input_min/max`,`output_min/max`** — the `use_clipped_linears` family, audio-only), `embed_{vision,audio}.embedding_projection`, `language_model.{embed_tokens(262144×512), embedding_projection(768×512 = the pooler head f — there is no separate pooler.dense), norm, ple.*}`, `language_model.layers.N.layer_scalar`. **No biases anywhere in the text set** (only audio output_proj has one); no lm_head tensors (encoder-only confirmed structurally). Loader implication: text-only boot selects the `language_model.*` namespace and seeks past 63 % of the file.

## 4. Compute deltas (kernels)

* **Attention**: `es_nvfp4_paged_attn_decode/prefill` + companion fp16 kernels are strictly causal, no window/mask/cap params (es_kernels.h ABI). EG2 needs **non-causal single-pass** attention; per sequence padding mask; local layers window-512. Because KV is never reused across steps in an encoder, paged-KV/SealKV is **optional** for R4: a dense batched-attention kernel is sufficient first, window-paging is a later memory win (window layers only ever need a 512-token live span — SealkV's window-local scheme fits it naturally when paging is wanted).
* **Activation**: `C.es_swiglu_f16` is SiLU(gate)·up; EG2 wants `gelu_pytorch_tanh`. Small dedicated kernel (or switch arg on the fused path).
* **Softcap**: none on the EG2 text path — no attention-score tanh cap, no logits cap (absence verified in config; family lore only: Gemma 2 = tanh(x/50)·50 pre-softmax + logits cap 30, `_supports_sdpa=False`; Gemma 3 HF configs carry both caps **null** — verified on two independent mirrors incl. mlx-community/gemma-3-1b-it-4bit). Kernel ABI needs no cap param for R4; record for any future Gemma-2-class onboarding.
* **Pooling**: masked mean over valid tokens ÷ length, ×W_f(**`language_model.embedding_projection.weight`, 768×512 — S0-verified; no `pooler.dense` exists**), L2-normalize — one small kernel + gather; MRL = slice-then-renormalize on the host side.
* **Numerics surface** the study needs: rmsnorm (eps 1e-6, unit-offset), rope dual-theta, attention softmax scale per kind (1/√256, 1/√512 — fp32 accum), geglu-tanh, pooling. All CPU-verifiable against HF reference embeddings (cosine drift target <1e-3) before any GPU slot.

## 5. bf16 — the hard requirement (decide first)

Card-level warning (§2) matches observed Gemma-family behaviour: activations/logit magnitudes overflow fp16's 65504 range; 24 layers of fp16 accumulate compound. Engine today: BF16 detected at load, everything else fp16. Options, cheapest-safe-first:

1. **Minimum viable**: bf16 *storage* fidelity (round-to-nearest, no fp16 pre-cast) + fp32 accumulators in rmsnorm/attention/geglu epilogues — kills the overflow-NaN class at low kernel-edit cost.
2. **Proper**: native bf16 variants of the ~6 hot kernels listed §4 (the encode path touches a **much smaller** kernel surface than the generative path — no sampler/MTP/markov/KV-cache churn). Enumerate → LE effort estimate.
3. fp16-with-guardrails: rejected — card says silent degradation, i.e. unrecoverable quality risk for a retrieval product.

fp32 compute is the fallback correctness oracle for tests (matches card's allowed dtypes).

## 6. Tokenizer (plan-grade)

`tokenizer_class: GemmaTokenizer` = **SentencePiece unigram** (`tokenizer.model` proto 4.68 MB; `tokenizer.json` 32 MB is a serialization of the same unigram). Engine has BBPE only (`src/tokenizer/bpe.v`, 1014 ln). Unigram encode = Viterbi DP over piece log-probs + `SPIECE_UNDERLINE` word-piece rules + byte fallback `<0xNN>` via escape conventions — deterministic, ~day-scale to port natively in V, unit-testable offline: expected outputs derivable from HF tokenizer for a fixture corpus (no GPU, no Python-in-repo: fixtures land as data).
**Do not lossy-convert unigram→BBPE ranks** (different segmentation semantics; garbage-prefix risk on multilingual/CJK retrieval traffic). Proto parse (protobuf wire is tractable by hand) or consume the 32 MB tokenizer.json unigram arrays directly — the latter avoids a protobuf reader entirely. Recommend: read `tokenizer.json` unigram vocab+scores at load-time once, build own scored table; specials/prefix pass-through per §2 contract; **no automatic BOS** in the serve path (caller composes BOS…EOS per paper).

## 7. Serving surface

`src/server/http.v` today: `/health`, `/v1/model(s)`, `/v1/chat/completions`, `/v1/completions`, `/v1/snapshots`. Add **`POST /v1/embeddings`** (OpenAI-shaped: `input[]`, `model`, optional `dimensions` for MRL; response `data[i].embedding` sorted by index). Scheduler treats an embedding request as a **prefill-only job**: compose → tokenize → single forward → pool → respond; no generation slots, no draft ladder. Throughput profile is favourable to us: batched prefill (wide batches, GEMM regime) of a 271M model — the same graph lanes generalize; report tokens/sec + embeddings/sec. **Mixed-workload sizing (owner, 2026-12-09, thread:8b040ea2; folded by PM into row 1.4 / Phase-1 scheduler batch):** embedding traffic is many *short, dynamic-context* calls ("some may only want a 1k context") — admission sized on actual KV watermark + RAM-offload pressure per call, not fixed lane count; encode lanes expect dozens concurrent, queuing only at genuine KV exhaustion.

## 8. exl3(-fast-quant) fitness for embeddinggemma-2

Our consumption side is ready: `QuantFormat.exl3` parsed by the loader; decode kernels exist (`es_gemv_exl3`, `es_gemv_exl3_had` trellis+Hadamard, `es_moe_experts_exl3`). **Production side has no in-repo quantizer** (tools/ = graders/traces; verified) — exl3 assets are produced externally today (TabbyAPI/EXL3 prod stack).

* **Upstream precedent**: ExLlamaV3 (v1.7) arch table — Gemma 3 ✓, **Gemma 4 ✓** (E2B/E4B lite variants unsupported), **Gemma 2 ✗**, EG2 architecture itself ✗. Bridge: EG2's text backbone ≈ Gemma-4-module map + PLE projections + pooling head → quantizable via the Gemma-4 recipe with a custom module map; pooling head + norms stay bf16.
* **Ecosystem reality**: EG2 quants in the wild are GGUF (ggml-org, unsloth, +7), int8 ONNX/CoreML/MLX, NVFP4-GGUF, OpenVINO int4 — **no exl3 build exists**. We would mint the first; nothing to crib, but nothing blocks either.
* **Geometry fit: good, with two named exceptions (S0-corrected).** Backbone + PLE GEMMIs are 512/1024/2048-wide — clean power-of-two Hadamard/group alignment (hidden 512, inter 2048, normal q 1024×512 / k-v 512×512, MQA-layer q 2048×512 / k-v 512×512, o 512×(1024|2048), PLE per-layer 512×512). Two non-power-of-two faces: pooler head `embedding_projection` **768×512** (768=3·256) and global PLE projection **12288×512** (=24·512) — both divisible by 512 but not powers of two; keep both bf16/untrellised (§8 param-economics already keeps f-projection bf16). Small matrices make trellis/optimal-quant search cheap ⇒ "fast-quant" is credible **here** in a way it is not on 8B-class models.
* **Param economics**: word-embed table 262144×512 ≈ 268 MB bf16 ≈ **54 %** of text-only footprint and disproportionately quality-critical for retrieval → keep embeddings high-bpw/near-lossless; quantize backbone (3–4 bpw first, then probe lower) + PLE projections; keep f-projection + norms bf16.
* **Measurement discipline**: perplexity is the wrong metric for an encoder. Grade on **retrieval deltas**: MTEB-en subset / MIRB-style nDCG@10 vs the bf16 reference + embedding cosine-drift distribution (mean/max), on a small battery runnable on **workstation CPU** with fp32 torch-equivalence replaced by our own engine once S2 lands — but the *accuracy* study can precede engine integration entirely (vendor-tool quant → compare vs HF bf16 reference vectors).
* **Calibration**: corpus must be the embedded distribution (queries + passages of the target domain), not chat prose; eval-mix proximity matters more for embedding quant than LM quant (training used MCR² dynamic-batch contrastive objectives + joint contrastive distillation incl. synthetic text↔non-text pairs; LoRA merged before distillation — i.e. final weights are post-distillation, tighter minima, often PTQ-friendlier than raw pretrained).
* **The open question — QAT shadow**: Google's habit on this family is shipping **QAT-trained low-bit checkpoints** (precedent: embeddinggemma-300m OctoQuant line; litert variants exist for EG2). Untied PTQ (exl3) accuracy margin vs those is the crux of the exl3-for-EG2 pitch. Mitigation ladder: (1) one vendor-tool int4 exl3 pilot + battery; (2) if margin fails at low bpw, run at 4 bpw where margins usually collapse to <0.5 % nDCG; (3) fallback: straight integer dequant path for QAT assets (new small format branch) rather than trellis.
* **No-Python compliance**: exllamav3's quantizer is Python → classify as **external vendor appliance** (runs on a GPU host, exactly as today's EXL3 assets arrive from TabbyAPI-world), outputs checked as data/artifacts, nothing Python tracked or executed *in-project*; engine-side ingest and grading stay Python-free. Medium-term: own compiled-V exl3 encoder (scale-init + fast trellis) is the R4+ "fast-quant" build — EG2's small dims are the ideal proving ground.

## 9. Staged onboarding (proposal)

* **S0** asset recon: **DONE 2026-12-09** — header-only range-read executed (171 KB header via HTTP Range; no full download); inventory recorded in §3; §10 items 1–2 closed.
* **S1** loader branch + config parse (nested/per-layer/dual-rope/tolerant-softcap) + text-only forward correctness rig (tiny fp32 reference graph or CPU parity vs HF vectors).
* **S2** kernels: non-causal ± window attention single-pass, geglu-tanh, rmsnorm unit-offset parity, pooling+f+L2; `/v1/embeddings`. bf16 storage-fidelity + fp32-accum minimum (§5 opt-1) lands here.
* **S3** tokenizer unigram port + fixture suite; prefixes/BOS/EOS contract.
* **S4** quant study (vendor-appliance exl3 int4 + retrieval battery) → go/no-go for exl3 assets + bpw table.
* **S5** perf: batched-encode lanes, windowed-paging KV win, MRL `dimensions`. Full bf16 kernel set (§5 opt-2) justified only if opt-1 measurement says quality insufficient.
* Vision/audio towers **explicitly out of R4** (AxialROPE, conformer chunking, clipped-linears — separate brief if R5).

## 10. Open items

1. ~~`sliding_window 512` vs "context 1024"~~ — CLOSED at S0: config `sliding_window: 512` is normative; the card's larger "tested context 8192" is the full-attention-layer receptive span, orthogonal to the per-window local layers. No conflict.
2. ~~Exact per-layer tensor names + global MQA k/v 512×512~~ — CLOSED at S0: full inventory in §3. Confirmed — MQA layers {5,11,17,23}: q_proj **2048×512**, q_norm/k_norm dim **512**, k/v_proj **512×512** (1 KV head × 512), o_proj **512×2048**; normal layers: q_proj 1024×512, q_norm/k_norm dim 256, k/v_proj 512×512 (2 KV heads × 256), o_proj 512×1024. MLP 2048×512 throughout.
3. `rope_parameters` per-kind override exact semantics in transformers (plain theta assumed) — S1 source read.
4. rmsnorm `unit_offset` kernel semantics confirmation (grep-level, no GPU).
5. Gemma-4-module ↔ EG2-backbone module correspondence for the vendor quant map — S4.
6. bf16 kernel-surface effort estimate once §5 opt-1 measured — LE call. **Infra update (2026-12-09, `a3e8efe`):** `es_gemv_dense` landed dtype-parametric (f16 leg live; dtype=1 native-BF16 reserved → UNSUPPORTED) — the native-bf16 carve for EG2 extends this ABI without touching call sites; kernel-side surface still gated on opt-1.
7. **NEW (S0)** `language_model.layers.N.layer_scalar` (rank-0 BF16, one per layer) — residual-scaling semantics not in config.json; confirm exact placement (pre-residual-add scale) against modeling source at S1. Global PLE-slice ordering (which 512-row block of `per_layer_model_projection` maps to which layer) likewise — row-major by layer index assumed, verify S1.

## Sources (fetched 2026-12-08)

HF `google/embeddinggemma-2`: config.json, tokenizer(_config), model-card README, repo tree (file sizes); arxiv:2610.37364v2 (html: architecture, PLE ablation, method §§); HF transformers `modeling_gemma.py`/`modeling_gemma2.py`/`configuration_gemma3.py` (softcap formula placement, cap defaults); configs for family contrast: `unsloth/gemma-2-2b-it`, `unsloth/gemma-3-4b-it` (gated-google mirrors), `mlx-community/gemma-3-1b-it-4bit` (caps-null confirmation); ExLlamaV3 master README (arch table, exl3=QTIP-descendant quant, v1.7 releases); HF API variant search for `embeddinggemma-2` (GGUF/int8/NVFP4 ecosystem scan). Engine claims: `src/loader/safetensors.v`, `src/model/qwen4_exp.v`, `src/cuda/ffi.v` + `kernels/include/es_kernels.h`, `src/server/http.v`, `src/tokenizer/bpe.v`, `src/config/runtime_config.v`, `tools/` inventory — line refs in situ.
