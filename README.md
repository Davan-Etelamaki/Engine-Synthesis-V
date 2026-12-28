# engine-synthesis-v

A clean-room, bare-metal LLM and multimodal inference engine written in **V** (host control plane, tiered memory manager, continuous-batching scheduler, constrained decoding, and HTTP/WebSocket server) driving **native `extern "C"` CUDA C++20 / PTX kernels**. Zero Python, zero PyTorch runtime overhead.

---

## Architecture Overview

`engine-synthesis-v` separates host orchestration from GPU compute across a strict pure-C11 ABI (`kernels/include/es_kernels.h`):

- **`kernels/include/es_kernels.h` & `kernels/cuda/`** — Pure C11 ABI (`extern "C"`) over raw device pointers, shapes/strides, and `cudaStream_t`, backed by custom CUDA C++20 / PTX kernels: EXL3 FWHT + trellis GEMV/GEMM, NVFP4 / FP8 prefill, MoE routing & fused expert execution, Gated DeltaNet (GDN) hybrid state-space recurrences, paged & hierarchical KV attention (SealKV / NVFP4 KV), DFlash2 block-diffusion drafting, ViT vision encoder, and embedding kernels.
- **`src/cuda/ffi.v`** — V FFI bindings to `libes_kernels.so` and `libcudart` (streams, events, CUDA Graphs, Green Contexts).
- **`src/loader/`** — Direct `mmap` Safetensors weight loader and GGUF v3 header/manifest parser, two-tier VRAM-hot / NVMe-streamed Per-Layer Embedding (PLE) row tables, and predictive prefetching.
- **`src/kv/`** — SealKV (`fp16_sink` / `fp16_tail` / `nvfp4_sealed` + `k_mean`), Radix prefix tree, 3-tier VRAM ↔ RAM ↔ `O_DIRECT` NVMe `DiskTier` (`ESDTIDX4` with CRC32C integrity and GDSF eviction), hierarchical KV compression (PHOTON), and Base+Stage speculative GDN state (`gdn_state.v`).
- **`src/draft/`** — Wide full-chunk 256-token suffix/SAM replay, crash-safe `mmap` open-addressed n-gram store (`GSMMAP01`), DFlash2 block-diffusion drafter, MTP / hybrid / replay merger, multiscale concept modeling, and adaptive speculation control.
- **`src/scheduler/`** — Continuous batching, dynamic per-request KV context budgeting, CUDA Graph bucket selection, roofline-aware chunking, and single-owner non-blocking scheduling.
- **`src/cognition/`** — Per-request looped-transformer routing (`T=1`/`T=2`, LoopCD gating), XGrammar-2 cross-grammar mask caching, GBNF / JSON FSM constrained decoding, FactorSpec relational drafting, and XML tool-call boundary validation.
- **`src/multimodal/`** — Native GPU Vision Transformer (ViT), 3D M-RoPE, GPU resize/patchify, image/video preprocessing, and multimodal embedding cache.
- **`src/contracts/`** — Native V formal verification (`requires`/`ensures` contracts checked by the Z3 SMT solver via `make verify-v`) and compile-time invariant enforcement (`$comptime` / `@[comptime]`).
- **`src/config/runtime_config.v`** — Lock-free atomic `RuntimeConfig` with epoch counters for hot `/admin/knobs` updates without restarts.
- **`src/planner/planner.v`** — CPU-only pre-flight memory and roofline planner (`--plan`).
- **`src/server/`** — Pure-V HTTP/1.1 + RFC 6455 WebSocket server, embedded Admin Web UI (`web/admin.html`, `web/admin.js`), OpenAI Chat/Completions/Responses + Anthropic Messages SSE streaming (including thinking/reasoning deltas and tool calls), HMAC-signed compaction, and Prometheus/JSON metrics.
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

- **3-Tier Prefix Cache:** Zero-redundancy VRAM ↔ host RAM ↔ `O_DIRECT` NVMe `DiskTier` (`ESDTIDX4` with CRC32C), Radix prefix tree sharing, CoW prefix snapshots, and GDSF cost-aware eviction.
- **Lossless Speculative Decoding:** Exact unbiased stochastic rejection sampling (`temperature > 0`) paired with DFlash2 block-diffusion drafting, wide full-chunk 256-token suffix/SAM replay, MTP, persistent `mmap` n-gram lookup, tree-structured WY-form verification, and GDN DeltaLog / SuffixReplay / Unwrite rollback.
- **Formal Verification & Comptime Safety:** Critical replay-width, KV page-index, and chunk-bound invariants are formally proved with V's native `requires`/`ensures` contract verifier backed by Z3 (`make verify-v`) alongside compile-time table and layout checks (`$comptime` / `@[comptime]`).
- **Low-Latency Execution:** Whole-step CUDA Graph capture with device-resident extents, Green Contexts, PDL overlap, and lock-free hot knob reconfiguration.
- **APIs & Streaming:**
  - OpenAI-compatible `/v1/chat/completions`, `/v1/completions`, `/v1/responses` (HTTP SSE + RFC 6455 WebSocket multiplex + `/compact` + `/input_tokens`), `/v1/embeddings`, and `/v1/models` with reasoning/thinking and tool-call streaming.
  - Anthropic-compatible `/v1/messages` (SSE with thinking and tool-use blocks) and `/v1/messages/count_tokens`.
  - Admin & observability: embedded Web UI (`/admin`), `/admin/knobs`, `/admin/loop_count`, `/v1/snapshots`, `/metrics`, `/health`, and CLI companion (`bin/esctl`).

---

## Quickstart: Build, Verify, Test & Launch

### Prerequisites
- **CUDA Toolkit** (`nvcc`, `cublas`, `cublasLt`) with C++20 support.
- **V Compiler** (<https://vlang.io>) and a C11 compiler (`gcc` / `clang`).
- **Z3 SMT Solver** (for `make verify-v` formal contract proofs).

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
# Run native V formal verification (requires/ensures contracts via Z3)
make verify-v

# Verify pure-C11 kernel ABI syntax
make check-c

# Run script syntax, symbol coverage, and public-hygiene checks
make check-scripts

# Run V unit & mathematical proof suites in parallel across cores
make test-v

# Run CUDA kernel unit & mathematical proof suites on GPU
make test-cuda

# Run full verification suite (C ABI, scripts, formal verify, V tests, conformance, CUDA tests, GPU model tests, microbench gates)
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
./bin/esctl --url http://127.0.0.1:8888 knobs get
```

---

## Attribution & Academic Inspiration

All kernels, loaders, codecs, and runtime components in this repository are **clean-room native V and CUDA C++20 implementations**.

- **ExLlamaV3 / EXL3 Format Attribution:** EXL3 trellis-coded weight quantization, Hadamard-rotated weight containers, pair-codebook formats, and row-trellis Per-Layer Embedding (PLE) layout compatibility are implemented for compatibility with the **ExLlamaV3 / EXL3** format specification.
- **Standard Formats & Wire APIs:** Safetensors, GGUF v3, HuggingFace `config.json`/`tokenizer.json`, OpenAI APIs, and Anthropic Messages API.
- **ArXiv Research Inspirations:** Algorithmic designs across attention, speculative decoding, Gated DeltaNet, quantization, KV compression, and constrained decoding are inspired by published ArXiv papers — see **[REFERENCES.md](REFERENCES.md)** for the full categorized bibliography with ArXiv IDs, authors, and subsystem notes.
