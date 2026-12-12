# Academic & Research References

> **Clean-Room Implementation Notice:** All implementations in this repository are clean-room native CUDA C++20 and V implementations inspired by the algorithms and ideas in the following published papers. No third-party source code is copied or vendored.

---

## Implemented Format & Specification Compatibility

The following formats, codecs, and wire specifications are supported via clean-room native V and CUDA C++20 implementations:

- **EXL3 / ExLlamaV3** — Trellis weight and quantization format compatibility.
- **exlr8** — EXL3 pair-codebook (`pmcgx` / `pmul1x`) and row-trellis Per-Layer Embedding (PLE) format compatibility.
- **Safetensors & GGUF** — Direct `mmap` Safetensors live GPU weight loading (EXL3, NVFP4, FP8, FP16/BF16) and GGUF v3 header/manifest parsing.
- **HuggingFace** — `config.json` and `tokenizer.json` formats.
- **OpenAI & Anthropic Wire APIs** — OpenAI Chat Completions, Completions, Responses, and Embeddings APIs; Anthropic Messages API.

---

## 1. Speculative Decoding & Tree Verification

- **Fast Inference from Transformers via Speculative Decoding** — Yaniv Leviathan, Matan Kalman, Yossi Matias.
  - *Inspiration:* Exact, distribution-preserving stochastic rejection sampling (`temperature > 0`) and multi-token verification with residual-distribution bonus token sampling.
- **FactorSpec** (`arXiv:2611.02297`)
  - *Inspiration:* Factorized relational constraints for structured speculative drafting (`src/cognition/factorspec_draft.v`, `src/cognition/response_template.v`).
- **MoE-Spec** (`arXiv:2602.16052`)
  - *Inspiration:* Verification-time expert budgeting for Mixture-of-Experts speculative decoding (`kernels/cuda/moe/moe_route_topk.cu`).
- **TreeWY** (`arXiv:2608.20961`)
  - *Inspiration:* Tree-structured WY-form speculative verification, paged decode attention, KV compaction, and tree commit paths.
- **Floodgates LoRA** (`arXiv:2611.33896`)
  - *Inspiration:* Self-speculative decoding for looped and depth-skip transformers with zero draft KV cache overhead.
- **FlashMap: Flow Map Speculative Decoding** (`arXiv:2610.24365`)
  - *Inspiration:* Flow-map block and tree drafting concepts for lossless speculative decoding on hybrid attention + linear-attention models.
- **DFlash — Block-Diffusion Speculative Drafting (`DFlash2DraftModel` compatibility)**
  - *Inspiration:* Bidirectional sliding-window block-diffusion drafting with multi-layer hidden-state taps, grouped dynamic depthwise convolution, shared LM head, and rank-reduced predecessor/successor candidate selection (`kernels/cuda/draft/dflash2_kernels.cu`, `src/model/dflash_drafter.v`).
- **SparseSpec / PillarAttn** (`arXiv:2512.01278`)
  - *Inspiration:* Verification-score EMA accumulation and top-k pillar page selection for sparse speculative attention (`kernels/cuda/kv/photon.cu`).

---

## 2. Attention, Prefill Acceleration & KV Cache Management

- **FlashAttention & FlashAttention-2** — Tri Dao et al.
  - *Inspiration:* IO-aware tiled attention with online softmax and warp-level work partitioning.
- **Hydragen: High-Throughput LLM Inference with Shared Prefixes** (`arXiv:2402.05099`)
  - *Inspiration:* Batched shared-prefix attention decomposition with exact log-sum-exp (LSE) reduction across prefix and suffix segments.
- **RadixAttention** — Prefix-Tree KV Cache Sharing.
  - *Inspiration:* Radix-tree prefix indexing for zero-copy KV page sharing across concurrent and multi-turn requests (`src/kv/radix_tree.v`).
- **TriangleMix** (`arXiv:2507.21526`)
  - *Inspiration:* Sparse prefill attention acceleration for long-context attention layers.
- **UniPrefill** (`arXiv:2605.06221`)
  - *Inspiration:* Unified prefill KV compaction.
- **Async Attention** (`arXiv:2612.13771v1`)
  - *Inspiration:* Shared-KV multi-row decode, bounded split-K attention, shifted prefill attention, and overlapped auxiliary attention scoring.
- **FastKV** (`arXiv:2502.01068`, ACL Findings 2026)
  - *Inspiration:* Decoupling context reduction (Token-Selective Propagation of hidden states) from KV cache eviction for joint prefill and decode acceleration.
- **SlimInfer** (`arXiv:2508.06447`)
  - *Inspiration:* Dynamic block-wise token pruning across intermediate layers, predictor-free asynchronous CPU–GPU KV cache management, and hidden-state restoration caching.
- **RelaxKV** (`arXiv:2609.33503`)
  - *Inspiration:* Delta-RoPE rotation for position-independent KV chunk reuse (`kernels/cuda/kv/kv_ops.cu`).
- **SpeCache** (`arXiv:2503.16163`)
  - *Inspiration:* 2-bit asymmetric quantized summary keys for fast page-level KV retrieval (`kernels/cuda/kv/specache_proxy.cu`).
- **PHOTON — Hierarchical Semigroup KV Compression**
  - *Inspiration:* Multi-tier coarse-to-fine KV chunk compression with norm-weighted convex-hull clamping and second-order variance cumulants (`kernels/cuda/kv/photon.cu`, `src/kv/photon_hierarchy.v`).
- **Greedy-Dual-Size-Frequency (GDSF)**
  - *Inspiration:* Cost-, size-, and frequency-aware cache eviction for tiered VRAM / RAM / NVMe KV cache management.

---

## 3. Linear Attention & Gated DeltaNet (GDN)

- **Gated DeltaNet**
  - *Inspiration:* Linear-time recurrent delta-rule attention with gated exponential decay, short depthwise convolution, and chunkwise WY-form parallelization.
- **DeltaLog** (`arXiv:2608.15533`)
  - *Inspiration:* Deferred Gated DeltaNet recurrent state materialization and delta-log replay for speculative verification (`kernels/cuda/gdn/gdn_v2_deltalog.cu`).
- **SuffixReplay** (`arXiv:2609.33477`)
  - *Inspiration:* Fused suffix replay for recurrent state advancement (`kernels/cuda/gdn/gdn_suffix_replay.cu`).
- **INT8+EF4 Recurrent State Quantization** (`arXiv:2611.38968`)
  - *Inspiration:* Error-feedback INT8 quantization of GDN recurrent state matrices with exact FP16 layer-0 retention (`src/model/qwen4_slot_state.v`).
- **Unwrite** (`arXiv:2612.04321`)
  - *Inspiration:* Low-rank excision (`S <- S + U * V^T`) for exact in-place rollback of rejected speculative tokens in recurrent state (`kernels/cuda/gdn/gdn_unwrite.cu`).
- **KronLSTM: Kronecker Delta Rule for Long Context Linear Attention** (`arXiv:2610.26834`)
  - *Inspiration:* Rank-1 Kronecker key recurrence with decoupled erase/write gates and per-dimension forget gates.

---

## 4. Quantization & Low-Precision Arithmetic

- **Hadamard-Rotated & Trellis-Coded Weight Quantization (QuIP# / QTIP / QuaRot)**
  - *Inspiration:* Fast Walsh-Hadamard Transform (FWHT) incoherence processing and trellis-coded low-bit weight dequantization (EXL3 format).
- **Blackwell Native NVFP4 Block-Scaled Matrix Multiplication** (`arXiv:2609.26333`)
  - *Inspiration:* Two-level FP4 block-scaled tensor core prefill kernels on Blackwell GPUs.
- **Four Over Six (4/6) Adaptive NVFP4 Block Scaling** (`arXiv:2512.02010`)
  - *Inspiration:* Adaptive 4/6 block scale selection to minimize FP4 quantization RMSE (`kernels/cuda/common/es_nvfp4_4over6.cuh`).
- **Schur Replay Curvature-Aware NVFP4 Block Scale Selection** (`arXiv:2609.36654`)
  - *Inspiration:* Curvature-aware block-scale selection for low-bit FP4 quantization.
- **TurboQuant / Beta Lloyd-Max & 1-bit QJL KV Quantization**
  - *Inspiration:* Asymmetric low-bit KV cache quantization combining scalar quantizers with 1-bit quantized Johnson-Lindenstrauss projections.

---

## 5. Mixture of Experts (MoE) Routing

- **LDA Dynamic Top-K MoE Routing** (`arXiv:2609.09241`)
  - *Inspiration:* Dynamic expert selection with RMS-preserving weight renormalization (`kernels/cuda/moe/moe_route_topk.cu`).

---

## 6. Constrained & Structured Decoding

- **XGrammar-2** (`arXiv:2601.04426`)
  - *Inspiration:* Cross-grammar token mask caching and tag dispatching for low-overhead JSON/grammar-constrained generation (`src/cognition/xgrammar_cache.v`).

---

## 7. Looped Transformers, Adaptive Compute & Multiscale Modeling

- **LoopCD** (`arXiv:2610.02185`)
  - *Inspiration:* Teacher-unrolled early-exit heads and depth-exit credit metering for looped transformers (`src/cognition/loop_router.v`).
- **Recurloop Transformer** (`arXiv:2612.03907`)
  - *Inspiration:* Vertical core looping combined with horizontal token-to-token gated feedback across passes.
- **Token-Anchored Latent Attention (TALA)** (`arXiv:2611.39694v2`)
  - *Inspiration:* Globally shared token-derived Base latent paired with compact per-recursion Stage latents (`src/kv/gdn_state.v`).
- **Next-Concept Modeling (NCM)** (`arXiv:2610.14162v1`)
  - *Inspiration:* Multiscale Residual VQ-VAE coarse-to-fine concept modeling (`src/draft/ncm_concept.v`).

---

## 8. Online Control & Adaptive Speculation Bandits

- **LinUCB** — Lihong Li, Wei Chu, John Langford, Robert E. Schapire.
  - *Inspiration:* Contextual linear upper-confidence-bound bandit (Sherman-Morrison updates) for online draft-proposer and width selection.
- **ADWIN (Adaptive Windowing)** — Albert Bifet, Ricard Gavaldà.
  - *Inspiration:* Online regime-shift detection for adapting speculation control when prompt distributions change.

---

## 9. Embeddings & Representation Learning

- **EmbeddingGemma-2** (`arXiv:2610.37364`)
  - *Inspiration:* Bidirectional text encoder architecture with heterogeneous per-layer attention geometry, per-layer projections, and pooled L2-normalized embeddings.
- **Matryoshka Representation Learning (MRL)**
  - *Inspiration:* Nested multi-dimensional embedding prefix truncation (`128 / 256 / 512 / 768`) followed by L2 renormalization.
