# engine-synthesis-v

Bare-metal inference engine written in **V-lang** (host control plane, memory tiering, scheduler, HTTP server) driving **`extern "C"` CUDA C++ / PTX kernels**, scoped for the Qwen architecture family (`Qwen3`, `Qwen3.8-Flash-Next` / `Qwen4Exp`, `LoopedQwen4`). Zero Python, zero PyTorch runtime overhead.

## Architecture

- **`kernels/include/es_kernels.h`** — Pure C11 ABI (`extern "C"`) over raw device pointers, shapes/strides, and `cudaStream_t` (`EsStream`).
- **`src/cuda/ffi.v`** — V FFI bindings to `es_kernels.h` and `libcudart` (streams, events, `cudaGraphLaunch`).
- **`src/loader/safetensors.v`** — Direct `mmap` safetensors header parser + two-tier VRAM-hot / NVMe-streamed PLE row table + predictive Markov prefetch.
- **`src/kv/pagetable.v`** — SealKV (`fp16_sink` / `fp16_tail` / `nvfp4_sealed` + `k_mean`), XPool zero-redundancy VRAM↔RAM↔NVMe tiering, and CoW prefix snapshots.
- **`src/kv/gdn_state.v`** — TALA Base+Stage speculative GDN state (`stage_begin`, `stage_commit`, `stage_discard`).
- **`src/draft/store_mmap.v`** — Crash-safe `mmap` open-addressed n-gram store (`GSMMAP01`), C/V replay SAM, and MTP/hybrid/replay merger.
- **`src/scheduler/scheduler.v`** — Continuous batching, MFlashKV bucket selection (`8, 32, 64`), roofline dynamic replay/chunk sizing, and single-job prefill rotation.
- **`src/config/runtime_config.v`** — RSInfer-style atomic `RuntimeConfig` + epoch counter for live `/admin/knobs` updates.
- **`src/planner/planner.v`** — CPU-only pre-flight planner (`--plan`: VRAM, 2 MiB arena offsets, graph buckets, HBM roofline tok/s).
- **`src/server/http.v`** — OpenAI-compatible HTTP server (`/v1/chat/completions`, `/v1/models`, `/v1/snapshots`, `/admin/knobs`, `/admin/loop_count`).
- **`src/truth/truth.v`** — Conformance vector verification, build identity stamps, and telemetry invariants.
- **`src/recovery/recovery.v`** — Per-job fault containment, corrupt-store quarantine, and graph reset recovery.
- **`src/storage/disk_tier.v`** — L3 NVMe `DiskTier` segment index, flush-on-unload, and XPool sync callbacks.
- **`src/substrate/substrate.v`** — Host GPU/RAM/NVMe capabilities and volume-readiness checks.
- **`src/multimodal/vision.v`** — Qwen vision patch config and multimodal embedding cache interface.
- **`src/cognition/loop_router.v`** — Per-request `T=1`/`T=2` loop routing, LoopCD gating, and XML tool-call boundary validation.

## Build & Check

```bash
make check-c   # Verify pure-C11 kernel ABI & CPU stub
make build     # Requires V compiler (https://vlang.io)
```
