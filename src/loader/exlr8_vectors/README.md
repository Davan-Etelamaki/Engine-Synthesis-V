# EXLR8 golden fixtures

Static synthetic EXLR8 v4/v2 fixtures and a precomputed oracle for the loader
and codec tests. The repository test is pure V (`../exlr8_vectors_test.v`) and
reads only the files in this directory; it never runs Python or any other
interpreter and never downloads model weights.

## Oracle provenance

- Reference implementation: EXLR8 v4 specification (`FORMAT.md`), precomputed
  at development time only.
- Expected tensors/checksums were precomputed **offline during development**
  by driving the upstream Python reference (`torch 2.11.0+cu130`, `xxhash
  4.0.1`) on fixed synthetic inputs.
- `EXPECTED.json` (format `exlr8-golden/1`, ~222 KiB) stores:
  - `provenance`, `fixture_widths`, and the upstream FORMAT.md tile SHA-256
    vectors and codebook state vectors (`codec`),
  - per-file SHA-256 digests and first-16 fp32 bit patterns for decoded
    tensors (`dense`, `experts`, `layers`),
  - decoded `f32_ref` ranges into `EXPECTED_F32.bin` for tensors that pass
    through Hadamard reconstruction (full fp32 reference values),
  - sizes/digests of all release files (`files`, `negative_files`) and of
    `EXPECTED_F32.bin` itself.
- `EXPECTED_F32.bin` (~10.98 MiB) holds little-endian fp32 reference values
  in the order recorded by each `f32_ref` (`{off,count,bytes}`).
- No binary fixture is generated at test runtime.

## Fixture layout

Synthetic dimensions for all fixtures: `H=128`, `I=128`, routed experts `E=2`,
shared expert `U=1` (so a grouped gate/up unit is `128x128` and an item128 down
unit is `128x128`; matrix shapes stay small while exercising multiple tiles).

### `valid_release/` — complete release

- `dense/exlr8-dense-000.safetensors`: 21 matrices covering every dense
  format: trellis (`q_proj`, `o_proj`, `m_mcg_f16`, `m_mul1_f16`,
  `m_pmcgx_f16`, `m_pmul1x_f16`, `m_q7x`), row-trellis (`m_row`), int4 g32
  (`m_int4_in`, `m_int4_out`), int8 g16/g32/g64/g128 in/out, mxfp8
  (`m_mxfp8`), fp8 b128 (`m_fp8_b128`), fp8 b32 in/out (`m_fp8_b32_in`,
  `m_fp8_b32_out`), fp8 row (`m_fp8_row`), bf16 (`m_bf16`), and fp32
  (`m_fp32`), with in/out sides exercised where applicable.
- `dense/exlr8-vocab.safetensors` (`embed_tokens`, `lm_head`) and
  `dense/exlr8-extra-legacy.safetensors` (`legacy`, legacy record metadata
  without a `matrices` map).
- `experts/exlr8-layer-000.index.safetensors`: layer-000 expert index
  (grouped gate/up layout, item128 down layout, `signs.in`/`signs.out` and
  `su_block`, `sv_block`, `svh`, `suh` side vectors, per-unit checksums).
- `experts/exlr8-layer-000.{k0p5,k0p75,k1,k1p25,k1p5,k2,k2p5,k3,k3p5,k4,k4p5,k5,k5p5,k6}.safetensors`:
  14 trellis widths across the supported codebooks:
  `0.5 pmcgx`, `0.75 q7x`, `1 mul1`, `1.25 q7x`, `1.5 pmul1x`, `2 mcg`,
  `2.5 pmcgx`, `3 mul1`, `3.5 pmul1x`, `4 mcg`, `4.5 pmcgx`, `5 pmul1x`,
  `5.5 pmcgx-f16`, `6 mcg-f16`.
- `experts/exlr8-layer-000.mxfp4.safetensors` (routed native mxfp4 store) and
  `experts/exlr8-layer-000.fp8b32.safetensors` (shared native fp8b32 store),
  both with E8M0 block scales and xxhash64 unit checksums.
- `manifests/exlr8-manifest-golden.json` and
  `exlr8-manifest-allwidths.json` (JSON manifests; no safetensors manifests in
  these fixtures).
- `hashes/`: sidecars for every release artifact, following FORMAT.md:
  `hashes/<expert-file>.sha256` (expert files without the `experts/`
  prefix), `hashes/dense/<file>.sha256`, and
  `hashes/manifests/<file>.sha256`.

### `mixed_release/` — mixed codebook and width

- `experts/exlr8-layer-003.index.safetensors`, `exlr8-layer-003.k4p5.safetensors`
  (same K=4.5 width with two codebook ids: `0=pmcgx`, `1=pmcgx-f16`; the
  checksum trailer appends that codebook id byte), dense
  `exlr8-dense-003.safetensors`, manifest `exlr8-manifest-mixed.json`, and
  `hashes/` sidecars.

### `negative/` — tamper / fail-closed fixtures

- `bad_dense_checksum.safetensors` (dense xxhash checksum byte flip)
- `bad_expert_checksum_index.safetensors` (expert xxhash checksum byte flip;
  index loads structurally, unit checksum verification must fail)
- `bad_hash.sha256` (wrong digest/byte count) and malformed hash line checked
  in-test
- `bad_version_dense.safetensors`, `bad_scheme_dense.safetensors`,
  `bad_shape_dense.safetensors`
- `bad_codebook_text.k2.safetensors`, `bad_codebook_mult.k4p5.safetensors`
  (metadata codebook text mismatch / missing pmcgx multiplier)
- `bad_width_k6_mcg.safetensors` (illegal width/codebook combination)
- `manifests/manifest_malformed.json`, `manifest_bad_version.json`,
  `manifest_missing_requires.json`, `manifest_bad_requires_store.json`,
  `manifest_bad_requires_width.json`, `manifest_bad_requires_codebook.json`,
  `manifest_bad_requires_mixing.json`, `manifest_bad_dense_width.json`,
  `manifest_bad_layer_width.json`

## Test coverage and tolerance policy (`../exlr8_vectors_test.v`)

Exact SHA-256 comparisons are used for direct decodes and upstream fixed
vectors:

- FORMAT.md tile SHA-256 vectors (39) and codebook state vectors,
- width/codebook legality and format-name parsing,
- dense int4/int8/mxfp8/fp8/bf16/fp32/vector/legacy matrices,
- native mxfp4 and fp8b32 splits/decodes (including raw slice SHA-256),
- release file SHA-256 sidecars, manifest JSON, and xxhash checksums.

Reconstruction paths that apply the Hadamard transform (dense trellis,
row-trellis, and expert trellis units) are compared elementwise against the
full fp32 reference in `EXPECTED_F32.bin` with thresholds:

- `max_abs <= 1e-5`
- `rel_l2 <= 1e-5`

Reason: upstream uses a BLAS matmul for the transform while the V core uses
an f32 FWHT; the summation order differs by a few ULP (for example a first
value `0x3f94169d` vs `0x3f94169c`), so a bit-identical fp32 SHA-256 is not
portable across devices/libraries. Upstream only claims value-for-value parity
on the same device. The tolerance is tight enough to catch wrong codebooks,
widths, signs, layouts, scales and permutations while accepting ULP-level
transform differences. `EXPECTED_F32.bin` is checksummed against
`EXPECTED.json` at test start so a stale/truncated reference fails closed.

Native fixture bytes are kept finite: E4M3 NaN codes (`0x7f`/`0xff`) and the
E8M0 NaN scale (`0xff`) are replaced with `0x7e`/`0xfe`, because exact native
hash comparison would otherwise depend on NaN payload/sign conventions. The
dense negative tests separately cover invalid E8M0 `0xff` scale rejection.

## Spec ambiguities / fixture decisions

1. **Packed vs 64K-aligned safetensors.** FORMAT.md mentions 64 KiB alignment
   in some places, while the loader accepts compact packed safetensors headers
   (the small fixtures use compact packed headers to keep the repository small).
2. **Hash sidecar paths for expert files.** FORMAT.md line 68 specifies
   `hashes/<path>.sha256` with expert files stored without the `experts/`
   prefix (`hashes/exlr8-layer-000.k4p5.safetensors.sha256`), which differs
   from a naive `hashes/experts/...` mirror. Fixtures follow the former and
   include sidecars for every artifact, including prefix-stripped expert files
   and manifests.
3. **Extra codebook-id byte in mixed expert checksums.** For mixed-codebook
   width files the unit checksum appends a trailing codebook id byte
   (`0=pmcgx`, `1=pmcgx-f16`); the fixture/oracle encodes this and the tests
   verify it. FORMAT.md's compact checksum description is easy to read as
   omitting this trailer for non-mixed files.
4. **Native NaN encodings.** FORMAT.md permits arbitrary byte patterns for
   native codes/scales; upstream `float8_e4m3fn` and E8M0 have NaN/Inf
   encodings whose exact fp32 NaN payload/sign is library-dependent. The
   fixtures avoid those bytes for exact native hashes; explicit rejection of
   E8M0 `0xff` scales is covered by dense negative tests instead.
5. **Native-only release metadata.** No separate "native-stores-only" release
   fixture is included; native stores (`mxfp4` routed, `fp8b32` shared) are
   exercised inside the layer-000 release because the metadata schema does not
   unambiguously describe a release with zero trellis width files.
6. **Row-trellis side/unit selection.** The synthetic `m_row` matrix and down
   unit fixture use full `H=I=128` matrices; record-level orientation/side
   metadata is corroborated against upstream `loader/exlr8.py` only for the
   forms exercised here. This fixture does not claim to cover asymmetric
   non-square row-trellis records.
7. **Index metadata `codebook`.** Synthetic index files omit a redundant
   index-level `codebook` entry; width files carry their own metadata and the
   manifest drives selection. `requires.trellis` lists are emitted sorted so
   manifest comparison is deterministic.
8. **Hadamard summation order.** The transform is defined mathematically, not
   by fp32 accumulation order (see tolerance policy above).

## Regenerating (development only)

The generator is not committed to the repository. At development time, with
the upstream clone at `/tmp/exlr8-upstream` and an offline Python environment
containing torch + xxhash, the generator drives `loader/exlr8.py` to rebuild
the static files here. Regeneration must be followed by running:

```
v -path "src:@vlib:@vmodules" test src/loader/exlr8_vectors_test.v
```

No Python, interpreter, or network access is required by the repository test.
