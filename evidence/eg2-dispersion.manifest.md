# EG2 appliance dispersion-floor capture (R-1 corroboration rung)

Venue: Orin .211:8010 (embeddinggemma-2-UD-Q4_K_XL) via HTTP POST /v1/embeddings, model field set; two identical runs per probe input (a/b), 2026-12-09 ~10:31 ET.

Grader: tools/cos_similarity (compiled V) `--json --key embedding`; full 768-dim f32 vectors.

**Server determinism dispersion floor = cos 1.000000e+00 (bit-identical reproduced embeddings, exact JSON bytes).** Cross-input sanity spread 0.83-0.89 confirms probes are semantically distinct. Appliance-rung bar: 1 - eps with margin over this exact-match floor (LA grade, message:4f391433); no invented constant.
Raw probe JSONs (untracked, ws-local under evidence/eg2-dispersion/):

3c8f671dfe02dae0a6d732250b095833  evidence/eg2-dispersion/p_code.a.json
3c8f671dfe02dae0a6d732250b095833  evidence/eg2-dispersion/p_code.b.json
e0bb274265b924558cc3d1b9d396f9aa  evidence/eg2-dispersion/p_hi.a.json
e0bb274265b924558cc3d1b9d396f9aa  evidence/eg2-dispersion/p_hi.b.json
6c11dbf8e3623f56c7446e0c0fd2ad25  evidence/eg2-dispersion/p_long.a.json
6c11dbf8e3623f56c7446e0c0fd2ad25  evidence/eg2-dispersion/p_long.b.json
