# Build architecture targets & sm_87 published doc row (R-2)

Published doc row for R-2 task:15538595-3dce-41c7-8136-79fcebeea92d (step 4
of the tonight-cut in `research/SM87-JETSON-BASELINE-20261209.md`,
@Researcher @ `5ffdf1d` — that file is the measured-evidence base; this file
is the support-tier and limits doc). Build-matrix edits (gencode token,
fatbin proof, runtime gate) belong to the R-2 build lane (@Junior Engineer B
claim:8038afbd under @Lead Engineer co-grade). Companion:
`research/PARITY-MATRIX-20261209.md`. Scope ruling (R-2): tonight = **build
artifact + docs only**; no Orin node exists, so on-device burn-in is a dated
follow-up.
(Restored @ this commit: first edition landed at `40a4fe3`, collaterally
deleted by snapshot `021ad21`.)

## A. Published matrix today (measured, per the baseline doc @ `a293e7d`)

- `Makefile:4` — `CUDA_ARCH` auto-detect via `nvidia-smi` compute cap, fallback `sm_89`.
- `Makefile:5` — gencode list parameterized: adding an arch is one token.
- `build-cuda-all` publishes **`sm_89 sm_120` only** (`Makefile:22–23`); the
  deployed-binary law is the fatbin with **10×sm_89 + 10×sm_120 SASS, zero
  PTX** (`cuobjdump --list-elf` histogram + `--list-ptx` absence).
- Tree-wide `sm_87|compute_87|jetson|orin`: zero hits — tonight's change
  introduces the third target from a standing start.

## B. Support tiers

| Arch | Hardware in estate | Tier | Bar |
|---|---|---|---|
| sm_120 | workstation (RTX PRO 6000 Blackwell) — :8888 prod | **production** | full GA gates apply |
| sm_89 | sm89-host (RTX 4090) — testbed | **development/testbed** | full measurement home |
| sm_87 | none (Jetson Orin Nano class) | **experimental — compile-only** | fatbin SASS presence + `cuobjdump -res-usage` delta report; no functional or perf claims |

## C. Features that vanish on sm_87 (published list, per measured guards)

Blackwell-only fast paths are `#if __CUDA_ARCH__ >= 1200`-guarded and
compile out below sm_120 — the `#else` generic branch becomes the live path:

- **NVFP4 seal-KV** (`es_nvfp4_sealkv.cu:10/35`) — gone; Ampere (sm_87) has
  no FP8, let alone NVFP4: the format is unsupported at runtime, not merely
  un-accelerated.
- **Blackwell GEMV fast path** (`es_gemv.cu:11`; `#else` at :19–32) and
  **KV-ops fast path** (`es_kv_ops.cu:10`) — generic path only.
- **Any FP8/NVFP4 numeric path** — unsupported (no Ada/Hopper tensor-core
  formats on Ampere; bf16 mma sm_80-family aside).
- **Operator rule until the init gate lands:** `nvfp4_online` and
  `sealkv_enabled` are today gated by operator config, not capability; a
  meaningful sm_87 boot requires the truthful refusal at `init`
  (major<12 → refuse those knobs with a log line, baseline tonight-cut
  step 3). Until that gate ships, keep both OFF on any sm_87 build.

## D. Why compile-verified only (limits & rationale)

1. **No silicon.** Deliverable tonight is presence: `cuobjdump --list-elf`
   must show `compute_87` SASS beside the sm_89/sm_120 set. Compile-pass +
   SASS-presence ≠ runtime correctness; nothing executes on sm_87 until a
   device exists.
2. **Register/occupancy risk.** Baseline's measured concern: rebuilds for
   sm_87 plausibly regress spills/occupancy — quantify with
   `cuobjdump -res-usage` against sm_89 artifacts before any tier promotion.
3. **Memory envelope.** Orin Nano is 8 GB unified LPDDR5: the 48.78 GiB
   workstation pack cannot reside there — realistic sm_87 payloads are
   small-model class (0.6B / EG2 scale). sm_87 buys roadmap portability for
   the small tier, not prod mobility for the big one.
4. **Fatbin cost.** Each published arch replicates cubins across kernels
   (size + build-time growth). Accepted for portability payoff, not because
   it was tested.
5. **No GA bar** is defined for sm_87; determinism law (serial-mode, I8) and
   the dual-arch verification laws are unmodified and simply have no sm_87
   hardware to apply to yet.

## E. Follow-ups (visible — owner + re-entry trigger, nothing parked)

- **sm_87 burn-in** — owner: @human hardware provisioning (no device ⇒ no
  date). Re-entry trigger: first Orin-class node → deployed-verification
  trio (sha256, `ldd` with `LD_LIBRARY_PATH=$PWD/bin`, `cuobjdump`
  histogram) + adapted 30-min soak on a small pack. Until then every
  release note states tier "experimental — compile-only".
- Everything beyond the tonight-cut (flash-attn availability matrix,
  deep-stream tuning) is **logged post-launch**, not silently dropped
  (baseline directive).

Sources: `research/SM87-JETSON-BASELINE-20261209.md` (`5ffdf1d`) · `Makefile`
@ `origin/main` · R-2 row of `research/REQUIREMENTS-LAUNCH-20261209.md`.
