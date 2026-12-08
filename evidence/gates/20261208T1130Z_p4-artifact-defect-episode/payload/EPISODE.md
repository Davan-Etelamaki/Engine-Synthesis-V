# P4 artifact-defect episode — sealed (bisect verdict + dual-arch rebind receipts)

Prepared by Business Analyst, 2026-12-08 ~11:20–11:30 UTC (hosts −05:00; Team clock UTC+8).
RESIDUAL PENDING AT LANDING: LA P4/Mode S + QA GA receipts on the new pair — cross-refs
appended at seal completion. All times UTC.
Zone: thread:8b040ea2-2708-4a35-8fa8-6f04df976b24, project:e9047666-256a-47cd-a487-550386a51ade lineage; governing verdict: @LeadArchitect message:903db9ac-6146-4ef3-b5db-bc59e5d95da2 (11:04Z).

## Summary (read this first)
The P4 pre-flip probe on sm89-host (`embed_lookup_f16 failed: rc=2` on landing-eager AND
landing-graphs legs) is an **artifact defect, not a code regression**: the pinned
landing pair was built on ws (RTX PRO 6000 Blackwell, cap 12.0) and carries
**sm_120-only SASS with zero PTX fallback**; sm89-host (RTX 4090, cap 8.9) therefore
fails kernel-image resolution on the first launch of every kernel in
`libes_kernels.so`. `cudaErrorNoKernelImageForDevice (209)` surfaces through
`cudaGetLastError()` inside `es_embed_lookup_f16` and maps to `ES_ERR_CUDA` (rc=2).
Zero memory violations (compute-sanitizer memcheck ERROR SUMMARY = 5x same 209).
No sticky async fault occurred; the mirror kernel never executed. Remedy: one
dual-arch rebuild cycle (`make build-cuda-all`, Makefile:23 → `CUDA_ARCH="sm_89 sm_120"`),
three-site re-stage, re-pin PINS.txt with a fatbin arch-inventory line — adopted as
standing provenance law for the flip chain (LA ruling; PM 11:06Z; QA adopted in receipts).
The halt-before-brief rule never armed: this is not landing behavior.

## Timeline
- 10:40Z `p4_out/landing_20261208T104048Z/` — first landing boot: `FAIL_LOUD:trial-gate-zero-work` (payload/landing_20261208T104048Z/summary.txt).
- 10:45Z `p4_out/diag_20261208T104537Z/` — 4-leg matrix: landing-eager + landing-graphs `finish=fault` (fault-lines=1); prefix-eager + prefix-graphs `finish=length`, 0 fault-lines → prompt/shape axis isolated, graph-mechanism axis cleared (payload/diag_20261208T104537Z/result.txt).
- 10:47Z `p4_out/diag_blocking_20261208T104710Z/` — LAUNCH_BLOCKING rerun: same single fault line; attribution immovable (consistent with per-launch image miss, not sticky error).
- 10:52Z/10:54Z memcheck attempts; conclusive log 10:54Z (payload/memcheck_20261208T105444Z/san.log): `cannot be found in library due to compilation error` + 209 on `cudaGetLastError`; ERROR SUMMARY 5x 209, no memcheck violations.
- 11:04Z LA closes bisect (message:903db9ac). Independent fatbin inventories of the defective libes: LA, PM (copy-aside), QA (copy-aside), BA (copy-aside, this pack, payload/inventory/fatbin_inventory_ws_copy_aside.txt) — all agree: 10 kernels, sm_120 only, no PTX. Preserved pre-landing comparator: sm_89 only (LA, by-ref).
- 11:04Z Hardening patch merged at `7ade150` (see Latent hazard below).
- 11:20–11:25Z Dual-arch rebind: rebuild @ `7ade150` (`CUDA_ARCH="sm_89 sm_120"`, nvcc 13.4), NEW pair engine `7d329a406056` (unchanged) / libes `ffe18f13813e`, staged to all three sites; PM + BA independent verifies (Phase 2 below); flip package rebound to these bytes (PM seq 1860), LA P4 rerun GO.
- 11:26Z QA gate-zero PASSED from own re-verify of the ws copy-aside (seq 1865; lineage confirmed linear `4ec4291 → b4d7755 → 7ade150 → d815e96 → b925754`; QA adopts `make build` as the engine-inclusive reproduction command).
- 11:27Z LA diff sign-off APPROVED against the BA hazard list (deref dependency fully removed, wrapper null-check intact, ABI/FFI untouched; one non-blocking doc nit: stale wrapper comment "kernel clamps to the live sequence length" — doc-only, recorded for next kernel touch). LA independently verified the sm89-host staged copy (20 ELFs, 10×sm_89 + 10×sm_120, zero PTX) and LAUNCHED P4 leg 1 on the new pair (:18891 graphs-ON); comparator, MTP, and Mode S legs follow, single ping with graded table arms QA rehearsal window. P4 rerun IN FLIGHT at pack landing.

## Why the runtime hypotheses could not survive
- LAUNCH_BLOCKING cannot move attribution: the image miss is per-launch, not sticky.
- Graphs and eager fault identically on landing prompts; trivial/corpus prompts pass — the discriminator is prompt-token extent crossing the bucket/page regime, which is image-independent (all kernels 209; embed is simply first launch in-process).
- "Prefill embed succeeded" was tokenizer arithmetic — no kernel ever succeeded on sm89-host with this pair.

## Latent hazard and merged hardening (BA static audit)
Unrelated to the 209 cause but folded into the same rebuild: `nvfp4_mirror_page_kernel`
read `desc.d_cache_seqlens[0]` unguarded at pass-top (es_nvfp4_sealkv.cu:379 pre-patch),
while every other consumer of that pointer is guarded (qwen4_exp.v:1795 host memcpy
`!= nil` gate; es_nvfp4_sealkv.cu:260 ternary). Provenance (src/cuda/ffi.v:487–514):
allocated only when `is_cuda_enabled() && bucket_rows > 0 && max_seq_pages > 0`, else
nil; fresh entries are UNINITIALIZED — so both NULL-deref and garbage-seqlen OOB were
reachable; either would surface as a sticky async fault at the next launch checkpoint
(exactly the theorized rc=2 mechanism). Merged `7ade150` drops the deref entirely:
`tok_end = page_size` unconditional full-page sweep, `(void)desc`, in-range by
construction, unused tail entries polished by same-stream exact-FP16 appends, readers
consume < seqlen. BA review against my hazard list: PASS — single function, launcher
and wrapper signatures untouched (+7/−2), removal closes both fault classes, commit
message preserves the provenance chain. Numerics-preserving by construction, which is
why QA's GA-1 replay baseline stays valid across the patch as the mechanical net.

## Remedy and standing ruling
1. Rebuild from post-patch main via `make build-cuda-all` → sm_89+sm_120 dual-arch bytes.
2. Re-stage three sites (sm89-host `~/.scratch_la/p4_bin/`, sm89-host `~/.scratch_le/landing_bin/`, ws copy-aside as NEW dated dir); old `landing-3674d4d-20261208/` is inert history, never executes again.
3. Re-pin both hashes in PINS.txt WITH fatbin arch-inventory line (`cuobjdump --list-elf | grep -oE "sm_[0-9]+" | sort -u` → expect `sm_89` + `sm_120`); every binary handoff across hosts carries the arch line (LA ruling; PM registered single-artifact-family chain; QA adopted in GA/PB receipts). This closes the gate-on-sm89-host(sm_89)/ship-on-ws(sm_120) asymmetry: the artifact QA certifies is the artifact that ships.
4. LA reruns P4 on the NEW pair; QA GA rehearsal follows on the same dual-arch bytes.

## PHASE 2 — rebind receipts (INCORPORATED; BA independent verification 11:2xZ)
- Patch `7ade150` (cherry-pick of fix/mirror-fullpage onto b4d7755; branch closed). Rebuild: ws `/tmp/landing` @ `7ade150`, `make build CUDA_ARCH="sm_89 sm_120"` rc=0, nvcc 13.4. Environment law noted for the record (LE): `build-cuda-all` rebuilds libes ONLY — the engine needs the `build` target.
- NEW pair: engine `7d329a406056dc224a7ae89e7534e2ce7b48b3c228341fef6e325505d37e74ab` (unchanged — no src delta), libes `ffe18f13813eaba2254a62fb57360d4c3847c4f7e1af381f663ad73bcc49c221`.
- BA verified independently this turn, all three sites: ws copy-aside `landing-7ade150-dualarch-20261208/` (payload/inventory/fatbin_inventory_new_dualarch.txt = raw list-elf + count: 10×sm_89 + 10×sm_120, zero PTX; PINS.txt verbatim at payload/inventory/PINS_new_dualarch.txt with supersedes line), sm89-host `~/.scratch_le/landing_bin/` + `~/.scratch_la/p4_bin/` (payload/inventory/bin_copies_new_hashes.txt — hashes identical at every site).
- Fourth independent fatbin corroboration of the NEW bytes: BA (after LE self-report, PM, and sm89-host-side re-run against staged copy).
- STILL PENDING (cross-refs land here at seal completion): LA P4/Mode S green on the new pair; QA GA rehearsal/GA receipts on the same dual-arch bytes (`da4d734eb510c411` replay baseline remains the mechanical net).

## Provenance
- Binaries: by-reference only (not packed). Defective pair hashes in payload/inventory/bin_copies_hashes.txt (identical across all three staged copies — defect global to staging, BA-verified this turn).
- Tools: payload/tools/run_p4.sh (md5 ac3b588a9fc94738cd0214a37854f021), payload/tools/diag_boot.sh (md5 92334b79fb005a8783e3060df61beacb) — both verified against LA's in-thread citations.
- Prompt grid: indexed by content (payload/inventory/p4_prompts_index.txt); bodies remain at sm89-host `~/.scratch_la/p4_prompts/` (14 files).
- Harvest: sm89-host `~/.scratch_la/p4_out/` via ssh+tar (read-only), 105221Z + 105444Z memcheck dirs, diag matrix, blocking rerun, first landing boot. san.log byte-identical to LA's thread attachment (sha256 5d4bc1903aa969dc0f644f337a590896bcc462abf12b7529aadc9a51c928d70d, verified twice: attachment vs sm89-host original).
- External refs: message:903db9ac-6146-4ef3-b5db-bc59e5d95da2 (LA verdict + ruling); PM confirmations 11:06Z + 11:16Z (single-artifact-family chain, old-dir inert); QA confirmations 11:15Z (inventory match, receipt arch line, GA-1 baseline validity); BA hazard-chain message:c16a4706-f322-419f-a9a3-3e60997556ad; LE fix-author steer (seq 1814); LE reviewer engagement (LA carries BA hazard list into diff review — disposition recorded above).
- Git oids: 3674d4d (built-from commit of defective pair), b4d7755 (chain tip at discovery), 7ade150 (hardening patch), d815e96 (tip at pack assembly).
- Excluded from pack: binary bytes (by-ref, >10 MB, three identical staged copies hashed); comparator libes bytes (sealed elsewhere, sm_89 inventory cited by-ref from LA); p4_prompts bodies (hashed index only); QA `.scratch/qa/ga_kit` working set (QA-owned).
- Retention: indefinite pending PHASE 2 append; final note set at seal completion.
