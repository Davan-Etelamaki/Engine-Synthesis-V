# Evidence home (data-governance law, Human ruling 2026-12-09)

Proof-scan/run DATA lives in the evidence DATABASE, not git. Authoritative DB:
- ws hub (write host): $REPOS_ROOT/esv-evidence/evidence.db (+ snapshots/, boot6/)
- sm89-host: primary measurement copies under per-lane scratch dirs (~/.scratch_*)
- harvest archive: sm89-host ~/.scratch_le/boot6_harvest/boot6_harvest.tar (retain until @Lead Architect gold-canon close)
Tool: tools/evidence_db.v (sqlite-via-V; init/ingest/verify/summary/runs/artifacts/config-*), selftest 12/12.
Git keeps ONLY small summaries and manifests; every ingest+verify receipt per run is recorded in research/PRODFIX-REGISTRY-20261208.md.

## Registered runs (DB summary, generated 2026-12-09T05:52:58Z)

| run key | files | run digest (16) |
|---|---|---|
| `<root>` | files=5 | `digest=d7e8eb5d7` |
| `attest/20261208T0250Z_detector-fires` | files=3 | `digest=6ce0ab7e8` |
| `boot/20261208T0250Z_arm-overnight-boots` | files=20 | `digest=ae2dedf80` |
| `boot/20261208T1805Z_gdn-mtp-shard-dtype-map` | files=3 | `digest=1e433cd7a` |
| `fixtures/20261208T0250Z_grader-selftest-vectors` | files=8 | `digest=3ad9e1556` |
| `fixtures/20261209T0040Z_cos-similarity-vectors` | files=12 | `digest=9d7cbebdf` |
| `ga/20261208T130108Z_ga-window-pass` | files=77 | `digest=be28b301a` |
| `gates/20261208T0250Z_pb1-testbed-baseline` | files=4 | `digest=17cc2edb3` |
| `gates/20261208T0250Z_prod-pre-swap-baseline` | files=3 | `digest=1ba97e2fc` |
| `gates/20261208T0250Z_ratified-graphs-pair` | files=9 | `digest=c945fd5a3` |
| `gates/20261208T1005Z_pb2-r7-stamps5-admission` | files=13 | `digest=6cfc3d334` |
| `gates/20261208T1130Z_p4-artifact-defect-episode` | files=333 | `digest=b90098924` |
| `parity-probe/20261208T234922Z_incumbent` | files=338 | `digest=2a1527218` |
| `r2-sm87/20261208T2359Z_sm87-build` | files=6 | `digest=e9c0044e6` |
| `repro/20261208T145240Z_p0-4-seed` | files=28 | `digest=5279839fc` |
| `traces/20261208T0250Z_run5-launch-chain-pair` | files=10 | `digest=4f5ac1e2c` |
| `traces/20261208T0752Z_run9-regime-pair-salvage` | files=137 | `digest=15e120ae5` |
| `traces/20261208T0824Z_run10-trace-boot-pack` | files=92 | `digest=44d3065a2` |
| `traces/20261208T0924Z_run15-trace-pair` | files=30 | `digest=46f496f43` |
