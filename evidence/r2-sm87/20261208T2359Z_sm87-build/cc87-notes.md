# sm_87 build-matrix notes — R-2 (claim:8038afbd, task:15538595)

Stamp 2026-12-08T23:59Z (= 2026-12-09 07:59+08 team clock). Built on workstation x86 Linux; sources = HEAD `3a5356e` + single Makefile hunk (line 23 `build-cuda-all` → `CUDA_ARCH="sm_87 sm_89 sm_120"`). CUDA kernels in HEAD unmodified (worktree `kernels/**` clean).

## What was already true before this commit (disclosed)
- The shared-checkout worktree already carried the same one-line Makefile edit (unstaged, authorship not attributable in a multi-editor checkout) and `bin/libes_kernels.so` rebuilt from it already contained sm_87 sections — but **nothing was in git**: `origin/main` Makefile still built `sm_89 sm_120` only. This commit puts the change + verification under version control; hunk provenance stated in the commit message.

## Artifact verification (commands in manifest)
- `make build-cuda-all` exit 0, 0 error/warning lines in `build.log`; artifact `bin/libes_kernels.so` → SHA-256 `b6e866252ffa76f169481372971f7d61457840beb14a134ad74c7b616d4d201b` (pre-rebuild backup: `55923f7dc02d787ff6d059c124b22cf1dc7403693dcff6480b1cbb6c43fe514b`).
- `cuobjdump bin/libes_kernels.so`: 33 `arch = sm_*` ELF fatbin sections = 11 kernel modules × {sm_87, sm_89, sm_120}; **sm_87 native SASS present in all 11/11 modules** (gencode emits `code=sm_87`, no PTX-fallback reliance). Acceptance "SASS in every artifact" — the CUDA build produces exactly one artifact (`libes_kernels.so`); `bin/engine-synthesis` is host-side C, architecture-neutral, intentionally not rebuilt.

## Register / occupancy regression — measured, not guessed
Method: `cuobjdump -res-usage` on the 3-arch fatbin → 160 kernel symbols × 3 archs parsed to `res-usage.tsv`; full per-kernel table in `res-usage-delta-sm87-vs-sm89.txt`.
- Max REG: sm_87 = 115, sm_89 = 115 (sm_120 = 118). sm_87 vs sm_89: 132/160 kernels bit-identical allocation; 28 differ, max |Δ| = 17 registers; no systematic increase.
- Spill proxy: static STACK frames identical between sm_87 and sm_89 — 28 kernels nonzero (max 512 B, the `gdn*_step` family), same set, same sizes. `LOCAL:0` everywhere. No new spilling introduced by the sm_87 target.
- Static shared memory max 29,696 B — under both archs' default 48 KB carve-out; sm_87 additionally offers 164 KB/SM (vs 100 KB on sm_89), i.e. strictly more headroom, no portability risk.
- Documented CC 8.7 residency limits (CUDA Programming Guide v13.5, §5.1 tables; per-CC columns for 8.6/8.7/8.9 merged as an equal-value group): **65,536 32-bit registers/SM; 48 resident warps = 1,536 threads/SM; 164 KB shared/SM**. Register-impoverished occupancy floor is therefore identical to sm_89: worst-case kernel (115 regs) caps at ⌊65536/(115·32)⌋ = 17 warps/SM on both; kernels ≤42 regs reach the full 48-warp residency on both. **No register- or occupancy-class regression from adding sm_87.**

## Scope caveats (deferred, dated follow-ups)
- This is a COMPILE-TIME + STATIC-RESOURCE gate. Orin-runtime dimensions — unified-memory DRAM bandwidth pressure, L2 persistence, power-mode clock ceilings, on-device kernel timing — require an Orin node; none exists tonight. Burn-in on Jetson hardware recorded as a dated follow-up on the R-2 card (artifact + docs only for launch night, per REQUIREMENTS-LAUNCH snapshot).
- Cross-compiled from x86 host via `-gencode arch=compute_87,code=sm_87` (standard); first on-device load will additionally exercise driver JIT-free execution since SASS is shipped native.
