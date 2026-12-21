---
trigger: glob
globs: "**/*_test.v, **/*_gpu_test.v, **/tests/cuda/**"
---
# Test Layout
Ref: `docs/REPO_LAYOUT.md` (Gate 15, `check_compliance.sh`).
- Dirs: CUDA tests under `tests/cuda/{nemochonk,vision,gdn,kv,moe,gemv,draft,ops}/`; shared headers ONLY in `tests/cuda/common/` (`test_common.cuh`, `exl3_ref.cuh`, `nc_proof_common.cuh`). Zero loose `test_*.cu`/`*.cuh` at `tests/cuda/` root.
- Banned globs (`src/`, `tests/`): `*wave[0-9]*`, `*wave_nc*`, `*wave_e[0-9]*`, `*proof_audit*`, `*_audit_proofs*`, `*_full_coverage*`, `test_hotpath_*_coverage*`.
- Docblock (top 5 lines of `*_test.v`, `*_gpu_test.v`, `*.cu`, `*.cuh`): `//` or `/*` stating Scope, Targets, Invariants & Bounds (+ Law 33), Roofline.
- Size: `wc -l <= 1500` (Gate 16 ratchet).
