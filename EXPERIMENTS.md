# EXPERIMENTS.md — Lane Ledger / Handoff Manifest

## PIN

| item | value |
|---|---|
| engine | sha12 `d0e8316e541e` (integration checkpoint, branch main) |
| binaries | `bin/engine-synthesis` 10:45, built-from-tree |
| kernels | `libes_kernels.so` sm_89 + sm_120 |
| V | 0.5.3 `e59da74` |
| primary-rig | GPU RTX PRO 6000 sm_120 |
| secondary-rig | RTX 4090 |

## CEILING

TBD — price time-to-answer ceiling for 0.6B testbed from bytes/token once first arm runs.

| ceiling | value |
|---|---|
| time-to-answer, 0.6B testbed | TBD (placeholder — awaiting first arm) |

## BASELINE (regime-labelled)

- **primary-rig prod reference-server** `<port>` healthy, serving 3.05bpw Qwen3.8-Flash-Next; GPU ~15.9GiB free of 97.9GiB, 74% util = **loaded-host regime**.
- **exllamav3 reference** 0.6B greedy 128tok: **260.41 tok/s** (recorded prior session).
- **engine-synthesis** 0.6B: 219.19 tok/s pre-fused-GEMV → 310.12 tok/s post (steps log) — **WITH token-0/45 divergence: invalid until correctness gate passes**.
- **Conformance**: 13/13 PASS (prior-run).
- **Prompt paths**: chat-templated france prompt correct (`'\n\nThe capital of France is Paris.'`); **raw completions BROKEN**.

## OPEN ROWS

| change | arms | medians | verdict | reason |
|---|---|---|---|---|
| `EXL3_GRAPH_BUCKETS=0` | nograph vs graph | — | FAILED | config parser rejects "0" as `graph_buckets must not be empty`; nograph arm rc=2, never ran |
| raw-completions token-0 defect | raw vs chat, FP16 + NVFP4 ref caches | — | OPEN | raw emits `' 1,000,0000 km². The capital'` vs ref `[12095] ' Paris'`; chat path OK → raw prefill suspect: BOS/positions/extra_tokens packing; e2m1-HW-asm theory REFUTED 2026-12-07 (row below) → suspect remains rows 5–15 `es_gemv.cu` prefill dispatch |
| sm_120 e2m1x2 HW-asm corruption (num-probe hypothesis) | `/tmp/es_probe/rt.cu` sm_120a probe (12 e2m1 pairs × {hw,sw}-pack × {hw,sw}-decode) + cuobjdump SASS forensics on `bin/libes_kernels.so` | 0 failures | REFUTED | (1) HW asm roundtrips PERFECTLY on sm_120a: all 12 pairs × 4 combos pass; HW pack bytes bit-identical to SW (`(0.5,1.0)→0x21`, `(6.0,-6.0)→0xf7`, 0/12 diffs) — no nibble-order swap needed, nothing to fix. (2) The HW branch is not even in the shipped `.so`: Makefile targets sm_89+sm_120 (no `a` suffix) ⇒ `__CUDA_ARCH_FAMILY_SPECIFIC__` undefined ⇒ both sites compile to the SW prmt fallback; SASS = 0 E2M1 CVT, 19203 PRMT. primary-rig runs the same software path as secondary-rig ⇒ these sites cannot produce a primary-rig-only pt=5 corruption. No patch applied, no .so/engine rebuild; num-probe instrumentation in `qwen4_exp.v` reverted to HEAD |
| fib token-45 divergence | engine vs ref greedy 128tok | 45/128 prefix match | OPEN | `fib(n-21)` then ``` repeat loop — suspect bucket/graph replay transition at ctx growth, sealkv open-tail, or nvfp4 page sealing (e2m1 HW-asm theory refuted 2026-12-07: sealed-plane math runs identical SW prmt path on both archs) |
| `CACHE_MODE=FP16` / `EXL3_NVFP4_ONLINE=0` / `EXL3_SEALKV=0` | env-toggle arms | — | NO-OP | `qwen4_exp.v:1259-1278` always nvfp4 paged attn; toggles not honored |
| exllamav3 reference import crash on primary-rig | primary-rig ref env | — | BLOCKED | `hyperconnections.py:12 from .attention_fn.smem import NoFittingCode` — wrong/stale checkout or missing module; secondary-rig reference env works |

## LEVERS TRIED

None judged via C-A-C yet.
