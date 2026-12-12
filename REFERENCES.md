# Academic & Research References

> **Clean-Room Implementation Notice:** All implementations in this repository are clean-room native CUDA C++20 and V implementations inspired by the algorithms and ideas in the published papers below. No third-party source code is copied or vendored.

---

## Format & Specification Attribution

The following formats, quantization specifications, and wire protocols are supported via clean-room native V and CUDA C++20 implementations:

- **ExLlamaV3 / EXL3** — Trellis-coded weight container, Hadamard-rotated low-bit quantization, pair-codebook (`pmcgx` / `pmul1x`), and row-trellis Per-Layer Embedding (PLE) format compatibility.
- **Safetensors & GGUF** — Direct `mmap` Safetensors live GPU weight loading (EXL3, NVFP4, FP8, FP16/BF16) and GGUF v3 header/manifest parsing.
- **HuggingFace** — `config.json` model metadata and `tokenizer.json` (BPE / SentencePiece Unigram) formats.
- **OpenAI & Anthropic Wire APIs** — OpenAI Chat Completions, Completions, Responses (HTTP SSE & WebSocket), and Embeddings APIs; Anthropic Messages API.

---

## 1. Speculative Decoding, Block Diffusion & Suffix Replay

- **Fast Inference from Transformers via Speculative Decoding** — Yaniv Leviathan, Matan Kalman, Yossi Matias (`arXiv:2211.17192`, <https://arxiv.org/abs/2211.17192>)
  - *Inspired by:* Exact, distribution-preserving stochastic rejection sampling (`temperature > 0`) and multi-token verification with residual-distribution bonus token sampling.
- **Suffix Automaton & Prompt-Lookup Replay** — Anselm Blumer et al. (1985), *The Smallest Automaton Recognizing the Subwords of a Text*; Esko Ukkonen (1995), *On-line Construction of Suffix Trees*.
  - *Inspired by:* Linear-time Suffix Automaton (SAM) longest-match continuation and wide full-chunk 256-token replay drafting (`src/draft/`).
- **DFlash — Block-Diffusion Speculative Drafting** (`DFlash2DraftModel` compatibility)
  - *Inspired by:* Bidirectional sliding-window block-diffusion speculative drafting with multi-layer hidden-state taps, grouped dynamic depthwise convolution, shared LM head, and rank-reduced candidate selection (`kernels/cuda/draft/dflash2_kernels.cu`, `src/model/dflash_drafter.v`).
- **FactorSpec** (`arXiv:2611.02297`, <https://arxiv.org/abs/2611.02297>)
  - *Inspired by:* Factorized relational constraints for structured speculative drafting (`src/cognition/factorspec_draft.v`, `src/cognition/response_template.v`).
- **MoE-Spec** (`arXiv:2602.16052`, <https://arxiv.org/abs/2602.16052>)
  - *Inspired by:* Verification-time expert budgeting for Mixture-of-Experts speculative decoding (`kernels/cuda/moe/moe_route_topk.cu`).
- **TreeWY** (`arXiv:2608.20961`, <https://arxiv.org/abs/2608.20961>)
  - *Inspired by:* Tree-structured WY-form speculative verification, paged decode attention, KV compaction, and tree commit paths.
- **Floodgates LoRA** (`arXiv:2611.33896`, <https://arxiv.org/abs/2611.33896>)
  - *Inspired by:* Self-speculative decoding for looped and depth-skip transformers with zero draft KV cache overhead.
- **FlashMap: Flow Map Speculative Decoding** (`arXiv:2610.24365`, <https://arxiv.org/abs/2610.24365>)
  - *Inspired by:* Flow-map block and tree drafting concepts for lossless speculative decoding on hybrid attention + linear-attention models.
- **SparseSpec / PillarAttn** (`arXiv:2512.01278`, <https://arxiv.org/abs/2512.01278>)
  - *Inspired by:* Verification-score EMA accumulation and top-k pillar page selection for sparse speculative attention (`kernels/cuda/kv/photon.cu`).

---

## 2. Attention, Paged/Prefix KV & Prefill Acceleration

- **FlashAttention: Fast and Memory-Efficient Exact Attention with IO-Awareness** — Tri Dao, Daniel Y. Fu, Stefano Ermon, Atri Rudra, Christopher Ré (`arXiv:2205.14135`, <https://arxiv.org/abs/2205.14135>)
- **FlashAttention-2: Faster Attention with Better Parallelism and Work Partitioning** — Tri Dao (`arXiv:2307.08691`, <https://arxiv.org/abs/2307.08691>)
  - *Inspired by:* IO-aware tiled exact attention with online softmax and warp-level work partitioning.
- **PagedAttention (Efficient Memory Management for Large Language Model Serving)** — Woosuk Kwon, Zhuohan Li, Siyuan Zhuang, Ying Sheng, Lianmin Zheng, Cody Hao Yu, Joseph E. Gonzalez, Hao Zhang, Ion Stoica (`arXiv:2309.06180`, <https://arxiv.org/abs/2309.06180>)
  - *Inspired by:* Block-paged virtualized KV cache memory management with non-contiguous physical pages and copy-on-write sharing.
- **RadixAttention (Efficient Execution of Structured Language Model Programs)** — Lianmin Zheng, Liangsheng Yin, Zhiqiang Xie, Chuyue Sun, Jeff Huang, Cody Hao Yu, Shiyi Cao, Christos Kozyrakis, Ion Stoica, Joseph E. Gonzalez, Clark Barrett, Ying Sheng (`arXiv:2312.07104`, <https://arxiv.org/abs/2312.07104>)
  - *Inspired by:* Radix-tree prefix indexing for zero-copy KV page sharing across concurrent and multi-turn requests (`src/kv/radix_tree.v`).
- **Hydragen: High-Throughput LLM Inference with Shared Prefixes** — Jordan Juravsky, Bradley Brown, Ryan Ehrlich, Daniel Y. Fu, Christopher Ré, Azalia Mirhoseini (`arXiv:2402.05099`, <https://arxiv.org/abs/2402.05099>)
  - *Inspired by:* Batched shared-prefix attention decomposition with exact log-sum-exp (LSE) reduction across prefix and suffix segments.
- **TriangleMix** (`arXiv:2507.21526`, <https://arxiv.org/abs/2507.21526>)
  - *Inspired by:* Sparse prefill attention acceleration for long-context attention layers.
- **UniPrefill** (`arXiv:2605.06221`, <https://arxiv.org/abs/2605.06221>)
  - *Inspired by:* Unified prefill KV compaction.
- **Async Attention** (`arXiv:2612.13771v1`, <https://arxiv.org/abs/2612.13771v1>)
  - *Inspired by:* Shared-KV multi-row decode, bounded split-K attention, shifted prefill attention, and overlapped auxiliary attention scoring.
- **FastKV** (`arXiv:2502.01068`, <https://arxiv.org/abs/2502.01068>)
  - *Inspired by:* Decoupling context reduction (Token-Selective Propagation of hidden states) from KV cache eviction for joint prefill and decode acceleration.
- **SlimInfer** (`arXiv:2508.06447`, <https://arxiv.org/abs/2508.06447>)
  - *Inspired by:* Dynamic block-wise token pruning across intermediate layers, predictor-free asynchronous CPU–GPU KV cache management, and hidden-state restoration caching.
- **RelaxKV** (`arXiv:2609.33503`, <https://arxiv.org/abs/2609.33503>)
  - *Inspired by:* Delta-RoPE rotation for position-independent KV chunk reuse (`kernels/cuda/kv/kv_ops.cu`).
- **SpeCache** (`arXiv:2503.16163`, <https://arxiv.org/abs/2503.16163>)
  - *Inspired by:* 2-bit asymmetric quantized summary keys for fast page-level KV retrieval (`kernels/cuda/kv/specache_proxy.cu`).
- **PHOTON — Hierarchical Semigroup KV Compression**
  - *Inspired by:* Multi-tier coarse-to-fine KV chunk compression with norm-weighted convex-hull clamping and second-order variance cumulants (`kernels/cuda/kv/photon.cu`, `src/kv/photon_hierarchy.v`).
- **Greedy-Dual-Size-Frequency (GDSF)** — Ludmila Cherkasova (1998)
  - *Inspired by:* Cost-, size-, and frequency-aware cache eviction for tiered VRAM / RAM / NVMe KV cache management.

---

## 3. Linear Attention & Gated DeltaNet (GDN)

- **Gated Delta Networks: Improving Mamba2 with Delta Rule** — Songlin Yang, Jan Kautz, Ali Hatamizadeh (`arXiv:2412.06464`, <https://arxiv.org/abs/2412.06464>)
  - *Inspired by:* Linear-time recurrent delta-rule attention with gated exponential decay, short depthwise convolution, and chunkwise WY-form parallelization.
- **DeltaLog** (`arXiv:2608.15533`, <https://arxiv.org/abs/2608.15533>)
  - *Inspired by:* Deferred Gated DeltaNet recurrent state materialization and delta-log replay for speculative verification (`kernels/cuda/gdn/gdn_v2_deltalog.cu`).
- **SuffixReplay** (`arXiv:2609.33477`, <https://arxiv.org/abs/2609.33477>)
  - *Inspired by:* Fused suffix replay for recurrent state advancement (`kernels/cuda/gdn/gdn_suffix_replay.cu`).
- **INT8+EF4 Recurrent State Quantization** (`arXiv:2611.38968`, <https://arxiv.org/abs/2611.38968>)
  - *Inspired by:* Error-feedback INT8 quantization of GDN recurrent state matrices with exact FP16 layer-0 retention (`src/model/qwen4_slot_state.v`).
- **Unwrite** (`arXiv:2612.04321`, <https://arxiv.org/abs/2612.04321>)
  - *Inspired by:* Low-rank excision (`S <- S + U * V^T`) for exact in-place rollback of rejected speculative tokens in recurrent state (`kernels/cuda/gdn/gdn_unwrite.cu`).
- **KronLSTM: Kronecker Delta Rule for Long Context Linear Attention** (`arXiv:2610.26834`, <https://arxiv.org/abs/2610.26834>)
  - *Inspired by:* Rank-1 Kronecker key recurrence with decoupled erase/write gates and per-dimension forget gates.

---

## 4. Quantization & Low-Precision Arithmetic

- **QuIP#: Even Better LLM Quantization with Hadamard Incoherence and Lattice Codebooks** — Albert Tseng, Jerry Chee, Qingyao Sun, Volodymyr Kuleshov, Christopher De Sa (`arXiv:2402.04396`, <https://arxiv.org/abs/2402.04396>)
- **QTIP: Quantization with Trellises and Incoherence Processing** — Albert Tseng, Qingyao Sun, David Hou, Christopher De Sa (`arXiv:2406.11235`, <https://arxiv.org/abs/2406.11235>)
- **QuaRot: Outlier-Free 4-Bit Inference in Rotated LLMs** — Saleh Ashkboos, Amirkeivan Mohtashami, Maximilian L. Croci, Bo Li, Pashmina Cameron, Martin Jaggi, Dan Alistarh, Torsten Hoefler, James Hensman (`arXiv:2404.00456`, <https://arxiv.org/abs/2404.00456>)
  - *Inspired by:* Fast Walsh-Hadamard Transform (FWHT) incoherence processing and trellis-coded low-bit weight dequantization (EXL3 format).
- **FP8 Formats for Deep Learning** — Paulius Micikevicius, Dusan Stosic, Neil Burgess, Marius Cornea, Pradeep Dubey, Richard Grisenthwaite, Sangwon Ha, Alexander Heinecke, Patrick Judd, John Kamalu, Naveen Mellempudi, Stuart Oberman, Mohammad Shoeybi, Michael Siu, Hao Wu (`arXiv:2209.05433`, <https://arxiv.org/abs/2209.05433>)
  - *Inspired by:* E4M3 / E5M2 FP8 weight, activation, and KV cache quantization kernels.
- **Blackwell Native NVFP4 Block-Scaled Matrix Multiplication** (`arXiv:2609.26333`, <https://arxiv.org/abs/2609.26333>)
  - *Inspired by:* Two-level FP4 block-scaled tensor core prefill kernels on Blackwell GPUs.
- **Four Over Six (4/6) Adaptive NVFP4 Block Scaling** (`arXiv:2512.02010`, <https://arxiv.org/abs/2512.02010>)
  - *Inspired by:* Adaptive 4/6 block scale selection to minimize FP4 quantization RMSE (`kernels/cuda/common/es_nvfp4_4over6.cuh`).
- **Schur Replay Curvature-Aware NVFP4 Block Scale Selection** (`arXiv:2609.36654`, <https://arxiv.org/abs/2609.36654>)
  - *Inspired by:* Curvature-aware block-scale selection for low-bit FP4 quantization.
- **TurboQuant / Beta Lloyd-Max & 1-bit QJL KV Quantization**
  - *Inspired by:* Asymmetric low-bit KV cache quantization combining scalar quantizers with 1-bit quantized Johnson-Lindenstrauss projections.

---

## 5. Mixture of Experts (MoE) Routing

- **LDA Dynamic Top-K MoE Routing** (`arXiv:2609.09241`, <https://arxiv.org/abs/2609.09241>)
  - *Inspired by:* Dynamic expert selection with RMS-preserving weight renormalization (`kernels/cuda/moe/moe_route_topk.cu`).

---

## 6. Constrained & Structured Decoding

- **XGrammar-2** (`arXiv:2601.04426`, <https://arxiv.org/abs/2601.04426>)
  - *Inspired by:* Cross-grammar token mask caching and tag dispatching for low-overhead JSON/grammar-constrained generation (`src/cognition/xgrammar_cache.v`).

---

## 7. Looped Transformers, Adaptive Compute & Multiscale Modeling

- **LoopCD** (`arXiv:2610.02185`, <https://arxiv.org/abs/2610.02185>)
  - *Inspired by:* Teacher-unrolled early-exit heads and depth-exit credit metering for looped transformers (`src/cognition/loop_router.v`).
- **Recurloop Transformer** (`arXiv:2612.03907`, <https://arxiv.org/abs/2612.03907>)
  - *Inspired by:* Vertical core looping combined with horizontal token-to-token gated feedback across passes.
- **Token-Anchored Latent Attention (TALA)** (`arXiv:2611.39694v2`, <https://arxiv.org/abs/2611.39694v2>)
  - *Inspired by:* Globally shared token-derived Base latent paired with compact per-recursion Stage latents (`src/kv/gdn_state.v`).
- **Next-Concept Modeling (NCM)** (`arXiv:2610.14162v1`, <https://arxiv.org/abs/2610.14162v1>)
  - *Inspired by:* Multiscale Residual VQ-VAE coarse-to-fine concept modeling (`src/draft/ncm_concept.v`).

---

## 8. Online Control & Adaptive Speculation Bandits

- **A Contextual-Bandit Approach to Personalized News Article Recommendation (LinUCB)** — Lihong Li, Wei Chu, John Langford, Robert E. Schapire (`arXiv:1003.0146`, <https://arxiv.org/abs/1003.0146>)
  - *Inspired by:* Contextual linear upper-confidence-bound bandit (Sherman-Morrison updates) for online draft-proposer and width selection.
- **Learning from Time-Changing Data with Adaptive Windowing (ADWIN)** — Albert Bifet, Ricard Gavaldà (SDM 2007)
  - *Inspired by:* Online regime-shift detection for adapting speculation control when prompt distributions change.

---

## 9. Embeddings & Representation Learning

- **EmbeddingGemma-2** (`arXiv:2610.37364`, <https://arxiv.org/abs/2610.37364>)
  - *Inspired by:* Bidirectional text encoder architecture with heterogeneous per-layer attention geometry, per-layer projections, and pooled L2-normalized embeddings.
- **Matryoshka Representation Learning (MRL)** — Aditya Kusupati, Gantavya Bhatt, Aniket Rege, Matthew Wallingford, Aditya Sinha, Vivek Ramanujan, William Howard-Snyder, Kaifeng Chen, Sham Kakade, Prateek Jain, Ali Farhadi (`arXiv:2205.13147`, <https://arxiv.org/abs/2205.13147>)
  - *Inspired by:* Nested multi-dimensional embedding prefix truncation (`128 / 256 / 512 / 768`) followed by L2 renormalization.
