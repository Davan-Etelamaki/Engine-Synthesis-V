# engine-synthesis-v

A clean-room, bare-metal LLM and multimodal inference engine written in **V** (host control plane, tiered memory manager, continuous-batching scheduler, constrained decoding, and HTTP/WebSocket server) driving **native `extern "C"` CUDA C++20 / PTX kernels**. Zero Python, zero PyTorch runtime overhead.

---

## Architecture Overview

`engine-synthesis-v` separates host orchestration from GPU compute across a strict, pure-C11 ABI (`kernels/include/es_kernels.h`):

- **`kernels/include/es_kernels.h` & `kernels/cuda/`** — Pure C11 ABI (`extern "C"`) over raw device pointers, shapes/strides, and `cudaStream_t`, backed by native CUDA C++20 / PTX kernels (GEMV/GEMM, MoE routing & fused expert execution, Gated DeltaNet recurrences, paged & hierarchical KV attention, NVFP4/FP8/EXL3 dequantization, ViT vision encoder, and embedding kernels).
- **`src/cuda/ffi.v`** — V FFI bindings to `libes_kernels.so` and `libcudart` (streams, events, CUDA Graphs, Green Contexts).
- **`src/loader/`** — Direct `mmap` Safetensors weight loader and GGUF v3 header/manifest parser, two-tier VRAM-hot / NVMe-streamed Per-Layer Embedding (PLE) row tables, and predictive prefetching.
- **`src/kv/`** — SealKV (`fp16_sink` / `fp16_tail` / `nvfp4_sealed` + `k_mean`), Radix prefix tree, 3-tier VRAM ↔ RAM ↔ NVMe `DiskTier` with GDSF eviction, hierarchical KV compression (PHOTON), and Base+Stage speculative GDN state (`gdn_state.v`).
- **`src/draft/`** — Crash-safe `mmap` open-addressed n-gram store (`GSMMAP01`), suffix replay SAM, MTP / hybrid / replay merger, multiscale concept modeling, and adaptive speculation control.
- **`src/scheduler/`** — Continuous batching, dynamic per-request KV context budgeting, CUDA Graph bucket selection, roofline-aware chunking, and single-owner non-blocking scheduling.
- **`src/cognition/`** — Per-request looped-transformer routing (`T=1`/`T=2`, LoopCD gating), XGrammar-2 cross-grammar mask caching, GBNF / JSON FSM constrained decoding, FactorSpec relational drafting, and XML tool-call boundary validation.
- **`src/multimodal/`** — Native GPU Vision Transformer (ViT), 3D M-RoPE, GPU resize/patchify, image/video preprocessing, and multimodal embedding cache.
- **`src/config/runtime_config.v`** — Lock-free atomic `RuntimeConfig` with epoch counters for hot `/admin/knobs` updates without restarts.
- **`src/planner/planner.v`** — CPU-only pre-flight memory and roofline planner (`--plan`).
- **`src/server/`** — Pure-V HTTP/1.1 + RFC 6455 WebSocket server, embedded Admin Web UI (`web/admin.html`, `web/admin.js`), OpenAI & Anthropic API compatibility, HMAC-signed compaction, and Prometheus/JSON metrics.
- **`src/truth/` & `src/recovery/`** — Conformance vector verification, build identity stamps, per-job fault containment, corrupt-store quarantine, and graph reset recovery.

---

## Supported Targets, Model Families & Formats

### GPU Architectures
- **Blackwell (`sm_120a`)** — Full kernel set including native block-scaled NVFP4 prefill, 4/6 adaptive block scaling, Cluster DSMEM decode, Programmatic Dependent Launch (PDL), and Green Contexts.
- **Ada Lovelace (`sm_89`)** — Full inference, speculative decoding, FP8/FP16 prefill, EXL3 decode, and vision/embedding kernel suites.
- **Jetson Orin / Ampere (`sm_87`)** — Full CUDA kernel build or lightweight embedding-only build (`ORIN_EMBED_ONLY=1 CUDA_ARCH=sm_87`) for edge deployment.

### Model Families
- **Hybrid Linear-Attention + Attention MoE** (e.g., Qwen3.5 / Qwen3-Next / Qwen4-Exp with Gated DeltaNet + full attention + Multi-Token Prediction + Per-Layer Embeddings).
- **Dense & Looped Transformers** (standard decoder-only models and looped-depth architectures with per-request pass routing and LoopCD early exit).
- **Multimodal Vision / Video** (ViT encoders with 3D M-RoPE and image/video content parts).
- **Bidirectional Embedding Encoders** (e.g., EmbeddingGemma-2 with heterogeneous per-layer attention geometry and Matryoshka Representation Learning truncation).

### Weight & KV Formats
- **Weights:** Safetensors (EXL3 FWHT + trellis-coded 2–8 bpw, NVFP4, FP8, FP16/BF16) for live GPU weight loading, plus GGUF v3 header/manifest parsing.
- **KV Cache:** FP16, FP8, K8V4, Turbo4, and SealKV (`fp16` sink/tail + `nvfp4` sealed interior pages).

---

## Core Capabilities

- **3-Tier KV Cache & Prefix Sharing:** Zero-redundancy VRAM ↔ host RAM ↔ `O_DIRECT` NVMe `DiskTier` (`ESDTIDX4` with CRC32C integrity), Radix prefix tree sharing, CoW prefix snapshots, and GDSF cost-aware eviction.
- **Hierarchical & Sparse KV Compression:** Multi-tier semigroup KV compression (PHOTON), delta-RoPE chunk reuse (RelaxKV), 2-bit summary proxy keys (SpeCache), and shared-prefix Hydragen attention merging.
- **Lossless Speculative Decoding:** Exact unbiased stochastic rejection sampling (`temperature > 0`) paired with Multi-Token Prediction (MTP), suffix-tree replay, persistent `mmap` n-gram lookup, tree-structured WY-form verification, and GDN DeltaLog / SuffixReplay / Unwrite rollback.
- **Adaptive Compute & Constrained Generation:** Looped-transformer pass routing with LoopCD early-exit gating, XGrammar-2 cross-grammar mask caching, GBNF / JSON schema enforcement, and XML tool-call validation.
- **Low-Latency Execution:** Whole-step CUDA Graph capture with device-resident extents, Green Contexts, Programmatic Dependent Launch (PDL) overlap, and lock-free hot knob reconfiguration.
- **APIs & Tooling:**
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (HTTP SSE + RFC 6455 WebSocket multiplex + `/compact` + `/input_tokens`), `/v1/embeddings`, and `/v1/models`.
  - Anthropic-compatible `/v1/messages` and `/v1/messages/count_tokens`.
  - Admin & observability: embedded Web UI (`/admin`), `/admin/knobs`, `/admin/loop_count`, `/v1/snapshots`, `/metrics`, `/health`, and CLI companion (`bin/esctl`).
- **Verification & Mathematical Proof Suites:** Dedicated CUDA C++20 and V first-principles mathematical proof suites, GPU model integration tests, microbenchmark regression gates, 100% exported `es_*` symbol coverage checks, and public-hygiene verification.

---

## Quickstart: Build, Test & Launch

### Prerequisites
- **CUDA Toolkit** (`nvcc`, `cublas`, `cublasLt`) with C++20 support.
- **V Compiler** (<https://vlang.io>) and a C11 compiler (`gcc` / `clang`).

### Build
```bash
# Auto-detect local GPU architecture and build libes_kernels.so + bin/engine-synthesis
make -j$(nproc) build

# Build the CLI management tool
make esctl

# Cross-arch fatbin build (sm_87, sm_89, sm_120a)
make build-cuda-all

# Lightweight Jetson Orin embedding-only build
make build-orin-eg2

# CPU-only host build (for planning and host unit tests)
make build-cpu
```

### Verify & Test
```bash
# Verify pure-C11 kernel ABI syntax
make check-c

# Run script syntax, symbol coverage, and public-hygiene checks
make check-scripts

# Run V unit & mathematical proof suites
make test-v

# Run CUDA kernel unit & mathematical proof suites on GPU
make test-cuda

# Run full verification suite (C ABI, scripts, V tests, conformance, CUDA tests, GPU model tests, microbench gates)
make test-all
```

### Plan & Launch
```bash
# Dry-run CPU-only VRAM/roofline pre-flight plan
LD_LIBRARY_PATH=$PWD/bin ./bin/engine-synthesis --plan \
  --model-dir /path/to/model

# Start the OpenAI/Anthropic-compatible HTTP & WebSocket server
LD_LIBRARY_PATH=$PWD/bin ./bin/engine-synthesis --serve \
  --model-dir /path/to/model \
  --host 127.0.0.1 \
  --port 8888

# Inspect health and live configuration
curl -s http://127.0.0.1:8888/health
./bin/esctl --url http://127.0.0.1:8888 status
```

---

## Implemented Format & Specification Compatibility

All format loaders, quantization codecs, and wire protocols in this repository are **clean-room native V and CUDA C++20 implementations** built for compatibility with the following formats and specifications:

- **EXL3 / ExLlamaV3** — Trellis-coded weight container and Hadamard-rotated quantization format compatibility.
- **exlr8** — EXL3 pair-codebook (`pmcgx` / `pmul1x`) and row-trellis Per-Layer Embedding (PLE) format compatibility.
- **Safetensors & GGUF** — Direct `mmap` Safetensors live GPU weight loading (EXL3, NVFP4, FP8, FP16/BF16) and GGUF v3 header/manifest parsing.
- **HuggingFace** — `config.json` model metadata and `tokenizer.json` (BPE / SentencePiece Unigram) formats.
- **OpenAI & Anthropic Wire APIs** — OpenAI Chat Completions, Completions, Responses (HTTP SSE & WebSocket), and Embeddings APIs; Anthropic Messages API.

---

## Academic Papers & Inspiration

All implementations in this repository are **clean-room native CUDA C++20 and V implementations** inspired by the algorithms and ideas in the following published papers (see [REFERENCES.md](REFERENCES.md) for the complete categorized bibliography):

- **Speculative Decoding & Tree Verification:**
  - *Fast Inference from Transformers via Speculative Decoding* — Leviathan, Kalman, Matias (exact unbiased stochastic rejection sampling).
  - *MoE-Spec* (`arXiv:2602.16052`) — Verification-time expert budgeting for MoE speculative decoding.
  - *TreeWY* (`arXiv:2608.20961`) — Tree-structured WY-form speculative verification and paged decode attention.
  - *FactorSpec* (`arXiv:2611.02297`) — Relational constraints for structured speculative drafting.
  - *Floodgates LoRA* (`arXiv:2611.33896`) — Zero-KV self-speculative decoding for looped and depth-skip transformers.
  - *FlashMap: Flow Map Speculative Decoding* (`arXiv:2610.24365`) — Flow-map block/tree drafting.
  - *DFlash* — Bidirectional block-diffusion speculative drafting (`DFlash2DraftModel` format compatibility) with sliding-window attention and rank-reduced candidate selection.
  - *SparseSpec / PillarAttn* (`arXiv:2512.01278`) — Verification-score EMA and top-k pillar page selection.
- **Attention, Prefill & KV Compression:**
  - *FlashAttention / FlashAttention-2* — Tri Dao et al. (IO-aware tiled exact attention).
  - *Hydragen* (`arXiv:2402.05099`) — Shared-prefix attention with exact LSE merging.
  - *RadixAttention* — Prefix-tree KV cache sharing and GDSF eviction.
  - *FastKV* (`arXiv:2502.01068`, ACL Findings 2026) — Token-selective propagation decoupled from KV eviction.
  - *SlimInfer* (`arXiv:2508.06447`) — Dynamic block-wise token pruning and asynchronous CPU–GPU KV management.
  - *TriangleMix* (`arXiv:2507.21526`) & *UniPrefill* (`arXiv:2605.06221`) — Sparse prefill and unified KV compaction.
  - *Async Attention* (`arXiv:2612.13771v1`) — Shared-KV multi-row decode and overlapped attention.
  - *RelaxKV* (`arXiv:2609.33503`) — Delta-RoPE rotation for position-independent chunk reuse.
  - *SpeCache* (`arXiv:2503.16163`) — 2-bit asymmetric summary proxy keys.
  - *PHOTON* — Hierarchical semigroup KV compression with convex-hull clamping and variance cumulants.
- **Linear Attention & Gated DeltaNet:**
  - *Gated DeltaNet* — Linear-time gated delta-rule recurrence with WY-form chunkwise parallelization.
  - *DeltaLog* (`arXiv:2608.15533`), *SuffixReplay* (`arXiv:2609.33477`), *INT8+EF4 State Quantization* (`arXiv:2611.38968`), and *Unwrite* (`arXiv:2612.04321`).
  - *KronLSTM: Kronecker Delta Rule for Long Context Linear Attention* (`arXiv:2610.26834`).
- **Quantization & MoE Routing:**
  - *QuIP# / QTIP / QuaRot* — Fast Walsh-Hadamard Transform incoherence processing and trellis quantization.
  - *Blackwell NVFP4 Block-Scaled Prefill* (`arXiv:2609.26333`), *Four Over Six (4/6) Adaptive NVFP4 Block Scaling* (`arXiv:2512.02010`), and *Schur Replay Curvature-Aware NVFP4 Block Scale Selection* (`arXiv:2609.36654`).
  - *LDA Dynamic Top-K MoE Routing* (`arXiv:2609.09241`).
- **Constrained Decoding, Looped Compute, Control & Embeddings:**
  - *XGrammar-2* (`arXiv:2601.04426`) — Cross-grammar mask caching and tag dispatching.
  - *LoopCD* (`arXiv:2610.02185`), *Recurloop Transformer* (`arXiv:2612.03907`), *Token-Anchored Latent Attention (TALA)* (`arXiv:2611.39694v2`), and *Next-Concept Modeling (NCM)* (`arXiv:2610.14162v1`).
  - *LinUCB* (Li et al.) and *ADWIN* (Bifet & Gavaldà) — Contextual bandits and drift detection for speculation control.
  - *EmbeddingGemma-2* (`arXiv:2610.37364`) and *Matryoshka Representation Learning (MRL)*.

Full categorized citations and subsystem mappings are maintained in **[REFERENCES.md](REFERENCES.md)**.
