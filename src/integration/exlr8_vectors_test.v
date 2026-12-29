module integration

// Independent EXLR8 golden fixtures/oracle.
//
// The fixtures under exlr8_vectors/ are static synthetic releases generated
// offline from the EXLR8 v4 specification reference. EXPECTED.json holds precomputed sha256 digests of the
// decoded fp32 little-endian tensors plus the first 16 fp32 bit patterns, so
// this test never invokes Python or any interpreter at runtime. Direct
// decodes (tiles, int4/int8/fp8/bf16/fp32, native stores) are checked with
// exact sha256; tensors that pass through the Hadamard rotation/reconstruct
// (dense trellis/row-trellis, expert trellis units) are checked against a
// full fp32 reference with max_abs <= 1e-5 and rel_l2 <= 1e-5 because the
// reference BLAS matmul and an f32 FWHT differ in accumulation order by a
// few ULP (FORMAT.md fixes the transform, not fp32 summation order).
//
// Coverage:
// - upstream FORMAT.md tile SHA-256 vectors for every codebook and width
//   (mcg/mul1/pmcgx/pmul1x/q7x and all -f16 variants, K0.5..K6, half/quad),
// - codebook state vectors and E4M3/f16 semantics,
// - width names/legality (K0.5..K6, quarter widths, invalid combos),
// - dense formats: trellis kK, row-trellis kK, int4 g32, int8 gG, mxfp8,
//   fp8 b128/b32/row, bf16, fp32, legacy records without `matrices`,
// - expert trellis units (grouped gate/up, item128 down), signs.in/out +
//   su_block/svh/suh, mixed widths, mixed codebooks, native mxfp4/fp8b32,
// - release manifests, requires, dense multi-width selection, hash files,
// - negative tamper fixtures (checksum/xxhash/manifest/version/codebook/
//   width/requires/shape).

import crypto.sha256
import json2
import loader.exlr8
import loader.fitq
import loader.manifest
import loader.runtime
import math
import os

struct Exlr8TestWidthPair {
	k4 int
	cb string
}

struct Exlr8TestFmtCase {
	text  string
	kind  exlr8.Exlr8DenseKind
	value int
}

fn exlr8_test_vectors_dir() string {
	// Resolve against the test file's absolute directory so the static
	// fixtures are found regardless of the caller's cwd (fast_verify runs
	// tests via relative paths inside the repo root).
	return os.join_path(os.abs_path(os.dir(@FILE)), '..', 'loader', 'exlr8_vectors')
}

fn exlr8_test_root() string {
	dir := exlr8_test_vectors_dir()
	exp_txt := os.read_file(os.join_path(dir, 'EXPECTED.json')) or {
		panic('EXLR8 golden EXPECTED.json missing: ${err}')
	}
	m := json2.decode[json2.Any](exp_txt) or { panic('EXLR8 EXPECTED.json invalid: ${err}') }
	root := m.as_map()
	assert exlr8_test_jget(root, 'format').str() == 'exlr8-golden/1'
	return exp_txt
}

fn exlr8_test_jget(m map[string]json2.Any, key string) json2.Any {
	return m[key] or { panic('EXLR8 golden EXPECTED.json missing key ${key}') }
}

fn exlr8_test_hex_val(c u8) u8 {
	if c >= `0` && c <= `9` {
		return u8(c - `0`)
	}
	if c >= `a` && c <= `f` {
		return u8(c - `a` + 10)
	}
	if c >= `A` && c <= `F` {
		return u8(c - `A` + 10)
	}
	panic('EXLR8 fixture: invalid hex digit ${c}')
}

fn exlr8_test_hex_bytes(s string) []u8 {
	assert s.len % 2 == 0, 'hex string length ${s.len} must be even'
	mut out := []u8{cap: s.len / 2}
	for i := 0; i < s.len; i += 2 {
		hi := exlr8_test_hex_val(s[i])
		lo := exlr8_test_hex_val(s[i + 1])
		out << u8((int(hi) << 4) | int(lo))
	}
	return out
}

fn exlr8_test_hex_u32(s string) u32 {
	bs := exlr8_test_hex_bytes(s)
	assert bs.len == 4, 'expected 4 hex bytes, got ${bs.len}'
	return (u32(bs[0]) << 24) | (u32(bs[1]) << 16) | (u32(bs[2]) << 8) | u32(bs[3])
}

fn exlr8_test_u32_hex(v u32) string {
	hex := '0123456789abcdef'
	mut out := ''
	for shift in [28, 24, 20, 16, 12, 8, 4, 0] {
		n := int((v >> u32(shift)) & 0xf)
		out += hex[n..n + 1]
	}
	return out
}

fn exlr8_test_f32_le(vals []f32) []u8 {
	mut out := []u8{cap: vals.len * 4}
	for v in vals {
		b := math.f32_bits(v)
		out << u8(b & 0xff)
		out << u8((b >> 8) & 0xff)
		out << u8((b >> 16) & 0xff)
		out << u8((b >> 24) & 0xff)
	}
	return out
}

fn exlr8_test_shape_elems(shape []json2.Any) int {
	mut n := 1
	for d in shape {
		n *= int(d.int())
	}
	return n
}

fn exlr8_test_check_sig(vals []f32, ent map[string]json2.Any, label string) {
	raw := exlr8_test_f32_le(vals)
	assert sha256.sum(raw).hex() == exlr8_test_jget(ent, 'sha256_f32le').str(),
		'${label}: decoded fp32 sha256 mismatch'
	shape := exlr8_test_jget(ent, 'shape').as_array()
	assert vals.len == exlr8_test_shape_elems(shape),
		'${label}: element count ${vals.len} != shape ${shape}'
	first := exlr8_test_jget(ent, 'first16_f32_hex').as_array()
	assert vals.len >= first.len
	for i in 0 .. first.len {
		want := exlr8_test_hex_u32(first[i].str())
		got := math.f32_bits(vals[i])
		assert got == want, '${label}[${i}]: f32 bits ${exlr8_test_u32_hex(got)} != ${first[i].str()}'
	}
}


fn exlr8_test_f32_bin() ![]u8 {
	dir := exlr8_test_vectors_dir()
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	meta := exlr8_test_jget(root, 'f32_bin').as_map()
	raw := os.read_file(os.join_path(dir, exlr8_test_jget(meta, 'file').str()))!
	data := raw.bytes()
	assert data.len == int(exlr8_test_jget(meta, 'bytes').int()),
		'EXLR8 EXPECTED_F32.bin size mismatch'
	assert sha256.sum(data).hex() == exlr8_test_jget(meta, 'sha256').str(),
		'EXLR8 EXPECTED_F32.bin sha256 mismatch'
	return data
}

fn exlr8_test_check_sig_ref(vals []f32, ent map[string]json2.Any, label string, f32bin []u8) {
	// Rotated trellis tensors use a Hadamard transform whose fp32 summation
	// order differs between the reference BLAS matmul and an in-place FWHT.
	// Compare every element against the full fp32 oracle with max_abs and
	// rel_l2 <= 1e-5 (exact sha256 is reserved for direct decodes).
	ref := exlr8_test_jget(ent, 'f32_ref').as_map()
	off := int(exlr8_test_jget(ref, 'off').int())
	count := int(exlr8_test_jget(ref, 'count').int())
	assert vals.len == count, '${label}: element count ${vals.len} != f32_ref ${count}'
	assert off >= 0 && off + count * 4 <= f32bin.len,
		'${label}: f32_ref out of range'
	mut max_abs := f32(0)
	mut sum_sq_diff := f64(0)
	mut sum_sq_ref := f64(0)
	for i in 0 .. count {
		o := off + 4 * i
		bits := u32(f32bin[o]) | (u32(f32bin[o + 1]) << 8) | (u32(f32bin[o + 2]) << 16)
			| (u32(f32bin[o + 3]) << 24)
		want := math.f32_from_bits(bits)
		got := vals[i]
		d := math.abs(got - want)
		if d > max_abs {
			max_abs = d
		}
		g64 := f64(got)
		w64 := f64(want)
		sum_sq_diff += (g64 - w64) * (g64 - w64)
		sum_sq_ref += w64 * w64
	}
	rel_l2 := if sum_sq_ref > 0 { f32(math.sqrt(sum_sq_diff / sum_sq_ref)) } else { f32(math.sqrt(sum_sq_diff)) }
	assert max_abs <= f32(1e-5), '${label}: max_abs ${max_abs} > 1e-5'
	assert rel_l2 <= f32(1e-5), '${label}: rel_l2 ${rel_l2} > 1e-5'
	shape := exlr8_test_jget(ent, 'shape').as_array()
	assert count == exlr8_test_shape_elems(shape),
		'${label}: f32_ref count ${count} != shape ${shape}'
}

fn exlr8_test_k4(k f64) int {
	return int(math.round(k * 4.0))
}

fn exlr8_test_expect_error(ok bool, label string) {
	assert !ok, '${label}: expected fail-closed error but operation succeeded'
}

fn test_exlr8_upstream_tile_sha256_vectors() {
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	codec := exlr8_test_jget(root, 'codec').as_map()
	tvs := exlr8_test_jget(codec, 'tile_vectors').as_array()
	assert tvs.len == 39, 'expected 39 upstream FORMAT.md tile vectors, got ${tvs.len}'
	mut seen := map[string]bool{}
	for tv in tvs {
		m := tv.as_map()
		cb_name := exlr8_test_jget(m, 'codebook').str()
		k := exlr8_test_jget(m, 'k').f64()
		k4 := exlr8_test_k4(k)
		label := '${cb_name} K${k}'
		seen['${cb_name}:${k4}'] = true
		cb := exlr8.exlr8_codebook_from_name(cb_name)!
		raw := exlr8_test_hex_bytes(exlr8_test_jget(m, 'raw_hex').str())
		assert raw.len == int(exlr8_test_jget(m, 'tile_bytes').int())
		// Single-tile decode is the FORMAT.md tile vector: stream -> states ->
		// codebook/rounding -> placement, row-major (input, output).
		got := exlr8.exlr8_decode_tile(raw, k4, cb)!
		assert got.len == 256
		sha := sha256.sum(exlr8_test_f32_le(got)).hex()
		assert sha == exlr8_test_jget(m, 'sha256_f32le').str(), '${label}: tile sha256 mismatch'
		assert sha[..16] == exlr8_test_jget(m, 'format_first16_hex').str(),
			'${label}: FORMAL.md first16 ${sha[..16]} != vector'
		first := exlr8_test_jget(m, 'first16_f32_hex').as_array()
		for i in 0 .. first.len {
			bits := math.f32_bits(got[i])
			assert bits == exlr8_test_hex_u32(first[i].str()),
				'${label}: first16[${i}] mismatch'
		}
	}
	// Every codebook / width family from FORMAT.md "Test values" must be present.
	for cb in ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x', 'mcg-f16', 'mul1-f16', 'pmcgx-f16',
		'pmul1x-f16'] {
		mut count := 0
		for key, _ in seen {
			if key.starts_with(cb + ':') {
				count++
			}
		}
		assert count > 0, 'missing tile vectors for codebook ${cb}'
	}
	// Boundary widths exercised by the vectors.
	for key in ['mcg:4', 'mcg-f16:24', 'pmcgx:2', 'pmcgx:20', 'pmcgx-f16:24', 'pmul1x:2',
		'pmul1x:20', 'pmul1x-f16:24', 'q7x:3', 'q7x:4', 'q7x:5'] {
		assert key in seen, 'missing tile vector ${key}'
	}
}

fn test_exlr8_codebook_state_vectors() {
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	codec := exlr8_test_jget(root, 'codec').as_map()
	states := exlr8_test_jget(codec, 'state_vectors').as_map()
	mut total := 0
	for cb_name in ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x'] {
		cb := exlr8.exlr8_codebook_from_name(cb_name)!
		arr := exlr8_test_jget(states, cb_name).as_array()
		for sv in arr {
			m := sv.as_map()
			total++
			state := u32(exlr8_test_jget(m, 'state').int())
			vals := exlr8.exlr8_codebook_values(state, cb)
			exp := exlr8_test_jget(m, 'e4m3_hex').as_array()
			assert vals.len == exp.len, '${cb_name} state ${state}: value count'
			for i in 0 .. exp.len {
				want := exlr8.exlr8_e4m3_bits_to_f32(exlr8_test_hex_bytes(exp[i].str())[0])
				got := vals[i]
				assert math.f32_bits(got) == math.f32_bits(want),
					'${cb_name} state ${state}[${i}]: ${got} != E4M3 ${exp[i].str()}'
			}
			// fp16 variants: mcg-f16/pmcgx-f16 decode to the unrounded fp16
			// value; mul1-f16/pmul1x-f16 decode to (byte sum - 510) * c.
			if cb_name in ['mcg', 'pmcgx'] {
				f16 := exlr8.exlr8_codebook_from_name(cb_name + '-f16')!
				fvals := exlr8.exlr8_codebook_values(state, f16)
				fv := exlr8_test_jget(m, 'f16_variant').as_map()
				fexp := exlr8_test_jget(fv, 'f16_hex').as_array()
				assert fvals.len == fexp.len
				for i in 0 .. fexp.len {
					bits := u16((int(exlr8_test_hex_bytes(fexp[i].str())[0]) << 8) |
						int(exlr8_test_hex_bytes(fexp[i].str())[1]))
					want := fitq.fitq_f16_to_f32(bits)
					assert fvals[i] == want,
						'${cb_name}-f16 state ${state}[${i}]: ${fvals[i]} != ${want}'
				}
			} else if cb_name == 'mul1' {
				f16 := exlr8.exlr8_codebook_from_name('mul1-f16')!
				got := exlr8.exlr8_codebook_values(state, f16)
				integer := exlr8_test_jget(m, 'mul1_f16_integer').int()
				assert got.len == 1
				assert got[0] == f32(integer) * f32(0.00676727294921875),
					'mul1-f16 state ${state}: byte-sum integer path mismatch'
			} else if cb_name == 'pmul1x' {
				f16 := exlr8.exlr8_codebook_from_name('pmul1x-f16')!
				got := exlr8.exlr8_codebook_values(state, f16)
				ints := exlr8_test_jget(m, 'pmul1x_f16_integers').as_array()
				assert got.len == 2
				for i in 0 .. 2 {
					assert got[i] == f32(ints[i].int()) * f32(0.00676727294921875),
						'pmul1x-f16 state ${state}[${i}]: byte-sum integer path mismatch'
				}
			}
			if cb_name == 'mul1' {
				f16 := exlr8.exlr8_codebook_from_name('mul1-f16')!
				_ = exlr8.exlr8_codebook_values(state, f16)
			}
		}
	}
	assert total == 35, 'expected 35 codebook state vectors, got ${total}'
	// Table hashes are recorded in EXPECTED.json as provenance; the runtime
	// test checks the compact state/tile vectors above rather than iterating
	// 2^20 states x 4 pair codebooks in V.
	tbl := exlr8_test_jget(codec, 'table_sha256').as_map()
	mcg_tbl := exlr8_test_jget(tbl, 'mcg').as_map()
	assert exlr8_test_jget(mcg_tbl, 'f16_table').str() ==
		'95383563929baa9d1ae5de0be22490284382673620bdd85929feea7bdbef04a9'
	q7x_tbl := exlr8_test_jget(tbl, 'q7x').as_map()
	assert exlr8_test_jget(q7x_tbl, 'i8_values').str() ==
		'816e8f1d64a391250e3c851e8af9579e02607a8a2b84ef29c7b735d3e36a25f8'
}

fn test_exlr8_widths_and_formats() {
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	codec := exlr8_test_jget(root, 'codec').as_map()
	widths := exlr8_test_jget(codec, 'widths').as_map()
	all_codebooks := ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x', 'mcg-f16', 'mul1-f16',
		'pmcgx-f16', 'pmul1x-f16']
	for cb in all_codebooks {
		assert exlr8.exlr8_is_known_codebook(cb), '${cb} must be known'
		arr := exlr8_test_jget(widths, cb).as_array()
		for wk in arr {
			k := wk.f64()
			k4 := exlr8_test_k4(k)
			wname := exlr8.exlr8_width_name(k4)
			exlr8.exlr8_check_width(k4, cb)!
			assert exlr8.exlr8_name_width(wname)! == k4, '${cb} K${k}: width name ${wname}'
		}
	}
	// K0.5, K0.75, K1.25, half widths and K6 names/legacy fields.
	assert exlr8.exlr8_width_name(2) == 'k0p5'
	assert exlr8.exlr8_width_name(3) == 'k0p75'
	assert exlr8.exlr8_width_name(16) == 'k4'
	assert exlr8.exlr8_width_name(18) == 'k4p5'
	assert exlr8.exlr8_width_name(22) == 'k5p5'
	assert exlr8.exlr8_width_name(24) == 'k6'
	assert exlr8.exlr8_legacy_width(18) == -9
	assert exlr8.exlr8_legacy_width(3) == 0
	assert exlr8.exlr8_legacy_width(24) == 6
	// Legality matrix per FORMAT.md "Widths".
	exlr8.exlr8_check_width(2, 'pmcgx')!
	exlr8.exlr8_check_width(24, 'mcg-f16')!
	exlr8.exlr8_check_width(3, 'q7x')!
	exlr8.exlr8_check_width(5, 'q7x')!
	mut bad_count := 0
	for pair in [
		Exlr8TestWidthPair{2, 'mcg'},
		Exlr8TestWidthPair{3, 'mcg'},
		Exlr8TestWidthPair{24, 'mcg'},
		Exlr8TestWidthPair{16, 'q7x'},
		Exlr8TestWidthPair{22, 'mcg-f16'},
		Exlr8TestWidthPair{24, 'pmul1x'},
		Exlr8TestWidthPair{5, 'pmcgx'},
		Exlr8TestWidthPair{3, 'pmcgx'},
		Exlr8TestWidthPair{20, 'q7x'},
	] {
		mut refuted := false
		exlr8.exlr8_check_width(pair.k4, pair.cb) or { refuted = true }
		exlr8_test_expect_error(!refuted, 'width K${f64(pair.k4) / 4.0} with ${pair.cb}')
		bad_count++
	}
	assert bad_count == 9
	// Dense format strings parse (FORMAT.md "Format strings").
	for item in [
		Exlr8TestFmtCase{'trellis k4', .trellis, 16},
		Exlr8TestFmtCase{'trellis k0p75', .trellis, 3},
		Exlr8TestFmtCase{'row-trellis k4p5', .row_trellis, 18},
		Exlr8TestFmtCase{'int4 g32', .int4_g32, 0},
		Exlr8TestFmtCase{'int8 g16', .int8_g, 16},
		Exlr8TestFmtCase{'int8 g128', .int8_g, 128},
		Exlr8TestFmtCase{'mxfp8', .mxfp8, 0},
		Exlr8TestFmtCase{'fp8 b128', .fp8_b128, 0},
		Exlr8TestFmtCase{'fp8 b32', .fp8_b32, 0},
		Exlr8TestFmtCase{'fp8 row', .fp8_row, 0},
		Exlr8TestFmtCase{'bf16', .bf16, 0},
		Exlr8TestFmtCase{'fp32', .fp32, 0},
	] {
		fmt := exlr8.exlr8_parse_dense_format(item.text)!
		assert fmt.kind == item.kind, '${item.text}: kind'
		if item.kind in [.trellis, .row_trellis] {
			assert fmt.width_k4 == item.value, '${item.text}: width k4'
		} else if item.kind == .int8_g {
			assert fmt.group == item.value, '${item.text}: int8 group'
		}
	}
	for bad in ['int8 g48', 'int8 g256', 'trellis', 'trellis k0.75', 'trellis k04', 'fp8 block',
		'int4 g64', ''] {
		mut failed := false
		exlr8.exlr8_parse_dense_format(bad) or { failed = true }
		exlr8_test_expect_error(!failed, 'format ${bad}')
	}
}

fn exlr8_test_dense_file_expected(
	path string,
	selected_name string,
	selected_width string,
	all_expected bool,
) ! {
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	dense := exlr8_test_jget(root, 'dense').as_map()
	ent := exlr8_test_jget(dense, selected_name).as_map()
	f := exlr8.exlr8_dense_file_load(path)!
	f32bin := exlr8_test_f32_bin()!
	// Every single-width matrix verifies its stored U64 xxhash64 blocks.
	exlr8.exlr8_dense_file_verify_checksums(f)!
	mut widths := map[string]string{}
	if selected_width.len > 0 {
		widths['q_proj'] = selected_width
	}
	mut selected := map[string]exlr8.Exlr8DenseMatrix{}
	if selected_width.len > 0 {
		selected = exlr8.exlr8_dense_select(f, widths)!
	}
	mats := exlr8_test_jget(ent, 'matrices').as_map()
	mut checked := 0
	for name, ev in mats {
		mut m := exlr8.Exlr8DenseMatrix{}
		if name == 'q_proj' && selected_width.len > 0 {
			m = selected['q_proj'] or { panic('EXLR8 dense: selected q_proj missing') }
		} else {
			m = f.matrices[name] or { panic('EXLR8 dense ${selected_name}: matrix ${name} missing') }
		}
		exlr8.exlr8_dense_verify_matrix_checksum(f, &m)!
		got := exlr8.exlr8_dense_decode(f, &m)!
		if m.format.kind in [.trellis, .row_trellis] {
			exlr8_test_check_sig_ref(got, ev.as_map(), '${selected_name}:${name}', f32bin)
		} else {
			exlr8_test_check_sig(got, ev.as_map(), '${selected_name}:${name}')
		}
		checked++
	}
	assert checked == mats.len, '${selected_name}: checked ${checked} != ${mats.len}'
	if all_expected {
		// Vectors are stored as-is; compare against the upstream reference
		// signature by decoding F16/F32 tensor bytes.
		vecs := exlr8_test_jget(ent, 'vectors').as_map()
		for name in f.vectors {
			vev := vecs[name] or { panic('EXLR8 dense ${selected_name}: unexpected vector ${name}') }
			raw := exlr8.exlr8_read_tensor_bytes(&f.header, name)!
			meta := f.header.tensors[name] or { panic('missing tensor ${name}') }
			mut vals := []f32{}
			if meta.dtype == 'F32' {
				for i := 0; i < raw.len; i += 4 {
					bits := u32(raw[i]) | (u32(raw[i + 1]) << 8) | (u32(raw[i + 2]) << 16) |
						(u32(raw[i + 3]) << 24)
					vals << math.f32_from_bits(bits)
				}
			} else if meta.dtype == 'F16' {
				for i := 0; i < raw.len; i += 2 {
					bits := u16(raw[i]) | (u16(raw[i + 1]) << 8)
					vals << fitq.fitq_f16_to_f32(bits)
				}
			} else {
				panic('unexpected vector dtype ${meta.dtype} for ${name}')
			}
			exlr8_test_check_sig(vals, vev.as_map(), '${selected_name}:vector:${name}')
		}
	}
}

fn test_exlr8_dense_formats_all() {
	base := os.join_path(exlr8_test_vectors_dir(), 'valid_release', 'dense')
	exlr8_test_dense_file_expected(os.join_path(base, 'exlr8-dense-000.safetensors'),
		'exlr8-dense-000.safetensors', 'k3', true)!
	exlr8_test_dense_file_expected(os.join_path(base, 'exlr8-vocab.safetensors'),
		'exlr8-vocab.safetensors', '', true)!
	// Legacy v4 dense file with no `matrices` metadata: records alone describe
	// the trellis matrix; headers must be accepted and decode matches oracle.
	exlr8_test_dense_file_expected(os.join_path(base, 'exlr8-extra-legacy.safetensors'),
		'exlr8-extra-legacy.safetensors', '', true)!
	// Multi-width selection is strict: omitted or unknown picks fail closed.
	f := exlr8.exlr8_dense_file_load(os.join_path(base, 'exlr8-dense-000.safetensors'))!
	mut no_pick := map[string]string{}
	mut failed := false
	exlr8.exlr8_dense_select(f, no_pick) or { failed = true }
	assert failed, 'dense multi-width with no manifest pick must fail closed'
	exlr8_test_expect_error(!failed, 'dense multi-width with no manifest pick')
	mut bad_pick := map[string]string{}
	bad_pick['q_proj'] = 'k4'
	mut failed2 := false
	exlr8.exlr8_dense_select(f, bad_pick) or { failed2 = true }
	assert failed2, 'dense multi-width with unknown pick must fail closed'
	exlr8_test_expect_error(!failed2, 'dense multi-width with unknown pick')
}

fn test_exlr8_manifest_valid_and_negative() {
	dir := exlr8_test_vectors_dir()
	valid_root := os.join_path(dir, 'valid_release')
	golden := exlr8.exlr8_manifest_load(valid_root, 'golden')!
	assert golden.format == 'exlr8-v4-manifest'
	assert golden.name == 'golden'
	assert golden.layers.len == 1
	plan := exlr8.exlr8_manifest_layer(&golden, 0) or { panic('golden layer 0 missing') }
	assert plan.gate.len == 2 && plan.gate[0][0] == 'k0p5' && plan.gate[1][0] == 'k1p25'
	assert plan.down == ['mxfp4', 'k5p5']
	assert plan.shared_down == 'fp8b32'
	assert golden.requires.mixing == 'width'
	assert golden.requires.stores == ['fp8b32', 'mxfp4']
	assert golden.requires.trellis.contains('k6 mcg-f16')
	assert golden.requires.trellis.contains('k0p75 q7x')
	assert golden.requires.trellis.contains('k1p5 pmul1x')
	dwidths := exlr8.exlr8_manifest_dense_widths(&golden, 0)
	assert dwidths['q_proj'] == 'k3'
	exlr8.exlr8_manifest_validate_requires(&golden)!

	allw := exlr8.exlr8_manifest_load(valid_root, 'allwidths')!
	assert allw.requires.stores.len == 0
	assert allw.requires.mixing == 'width'
	assert exlr8.exlr8_manifest_dense_widths(&allw, 0)['q_proj'] == 'k2'
	for item in allw.requires.trellis {
		exlr8.exlr8_validate_trellis_requirement(item)!
	}

	mixed_root := os.join_path(dir, 'mixed_release')
	mixed := exlr8.exlr8_manifest_load(mixed_root, 'mixed')!
	assert mixed.format == 'exlr8-v4-manifest'
	assert mixed.requires.mixing == 'expert'
	assert mixed.requires.trellis == ['k4p5 pmcgx', 'k4p5 pmcgx-f16']
	mplan := exlr8.exlr8_manifest_layer(&mixed, 3) or { panic('mixed layer 3 missing') }
	assert mplan.gate[0][0] == 'k4p5' && mplan.down == ['k4p5', 'k4p5']

	// Negative manifests: malformed JSON / version / requires / widths.
	neg := os.join_path(dir, 'negative')
	bad_files := [
		'manifest_malformed.json', 'manifest_bad_version.json', 'manifest_missing_requires.json',
		'manifest_bad_requires_store.json', 'manifest_bad_requires_width.json',
		'manifest_bad_requires_codebook.json', 'manifest_bad_requires_mixing.json',
		'manifest_bad_layer_width.json', 'manifest_bad_dense_width.json',
	]
	mut rejected := 0
	for fname in bad_files {
		text := os.read_file(os.join_path(neg, fname))!
		mut ok := true
		m := exlr8.exlr8_manifest_parse_json(text, fname) or {
			ok = false
			exlr8.Exlr8Manifest{}
		}
		if ok {
			exlr8.exlr8_manifest_validate_requires(&m) or { ok = false }
		}
		if ok && fname == 'manifest_bad_dense_width.json' {
			// Bad dense pick is caught by dense selection against the file.
			dw := exlr8.exlr8_manifest_dense_widths(&m, 0)
			file_f := exlr8.exlr8_dense_file_load(os.join_path(valid_root, 'dense',
				'exlr8-dense-000.safetensors'))!
			exlr8.exlr8_dense_select(file_f, dw) or { ok = false }
		}
		exlr8_test_expect_error(ok, fname)
		rejected++
	}
	assert rejected == bad_files.len
}

fn test_exlr8_negative_dense_and_hash() {
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	neg_dir := os.join_path(exlr8_test_vectors_dir(), 'negative')
	// Version / scheme / codebook / width / shape must be refused by the
	// dense header loader; checksum tamper must be refused by verification.
	for fname in ['bad_version_dense.safetensors', 'bad_scheme_dense.safetensors',
		'bad_width_k6_mcg.safetensors', 'bad_shape_dense.safetensors'] {
		path := os.join_path(neg_dir, fname)
		mut failed := false
		exlr8.exlr8_dense_file_load(path) or { failed = true }
		exlr8_test_expect_error(!failed, 'dense ${fname}')
	}
	path := os.join_path(neg_dir, 'bad_dense_checksum.safetensors')
	f := exlr8.exlr8_dense_file_load(path)!
	mut checksum_failed := false
	exlr8.exlr8_dense_file_verify_checksums(f) or { checksum_failed = true }
	exlr8_test_expect_error(!checksum_failed, 'dense bad checksum')
	// The bad hash fixture must fail parse/verify once release helpers are
	// exercised; here assert the fixture lines are intentionally wrong.
	bad_hash := os.read_file(os.join_path(neg_dir, 'bad_hash.sha256'))!
	assert bad_hash.starts_with('0000000000000000000000000000000000000000000000000000000000000000')
	// Verify all fixture file hashes recorded in EXPECTED.json (static oracle).
	files := exlr8_test_jget(root, 'files').as_map()
	for rel, ent in files {
		path2 := os.join_path(exlr8_test_vectors_dir(), rel)
		raw := os.read_file(path2)!.bytes()
		em := ent.as_map()
		assert sha256.sum(raw).hex() == exlr8_test_jget(em, 'sha256').str(),
			'fixture ${rel}: file sha256 mismatch'
		assert raw.len == int(exlr8_test_jget(em, 'bytes').int()),
			'fixture ${rel}: byte count mismatch'
	}
}

fn exlr8_test_expert_oracle(
	case_name string,
	root string,
	index_path string,
	expected_units []json2.Any,
	f32bin []u8,
) ! {
	idx := exlr8.exlr8_expert_index_load(index_path)!
	assert idx.layer == if case_name == 'layer000' { 0 } else { 3 }
	assert idx.hidden_size == 128
	assert idx.intermediate_size == 128
	assert idx.n_routed_experts == 2
	assert idx.units == 1
	if case_name == 'layer000' {
		assert idx.widths.len == 14
		assert idx.shared_widths.len == 14
		assert idx.stores == ['mxfp4']
		assert idx.shared_stores == ['fp8b32']
	} else {
		assert idx.widths == ['k4p5']
		assert idx.shared_widths == ['k4p5']
		assert idx.stores.len == 0
		assert idx.shared_stores.len == 0
	}
	for token in idx.widths {
		b := idx.blocks[token] or { panic('EXLR8 ${case_name}: missing routed block ${token}') }
		assert b.entries == 2
		assert b.index.len == 12
		assert b.checksums.len == 6
		sb := idx.blocks['shared.${token}'] or { panic('EXLR8 ${case_name}: missing shared block ${token}') }
		assert sb.entries == 1
		assert sb.index.len == 6
		assert sb.checksums.len == 3
	}
	mut matched := 0
	for u in expected_units {
		um := u.as_map()
		k := exlr8_test_jget(um, 'k').f64()
		token := exlr8.exlr8_width_name(exlr8_test_k4(k))
		cb_name := exlr8_test_jget(um, 'codebook').str()
		proj := exlr8_test_jget(um, 'proj').str()
		uunit := int(exlr8_test_jget(um, 'unit').int())
		e_any := exlr8_test_jget(um, 'expert')
		mut shared := false
		mut e := 0
		match e_any {
			string { shared = true; e = -1 }
			else { e = int(e_any.int()) }
		}
		j := if shared { 0 } else { e }
		block_key := if shared { 'shared.${token}' } else { token }
		b := idx.blocks[block_key] or { panic('EXLR8 ${case_name}: missing block ${block_key}') }
		proj_i := match proj {
			'gate' { 0 }
			'up' { 1 }
			'down' { 2 }
			else { panic('EXLR8: bad projection ${proj}') }
		}
		off, ulen := exlr8.exlr8_expert_block_entry(&b, e, proj_i, uunit)!
		layer_tag := if case_name == 'layer000' { 'layer-000' } else { 'layer-003' }
		file_name := 'exlr8-${layer_tag}.${token}.safetensors'
		wpath := os.join_path(root, 'experts', file_name)
		wbytes := os.read_file(wpath)!.bytes()
		assert off >= 0 && ulen > 0 && int(off + ulen) <= wbytes.len,
			'EXLR8 ${case_name}: unit ${token}/${e}/${proj}/${uunit} out of range'
		raw := wbytes[int(off)..int(off + ulen)]
		// Stored checksum must equal core xxhash64 over raw + channel values +
		// block scales (re-encoded to fp16 by the helper).
		mut chan := []f32{}
		mut blk := []f32{}
		mut suh := []f32{len: idx.hidden_size}
		mut svh := []f32{len: if proj == 'down' { idx.hidden_size } else { 128 }}
		if proj == 'down' {
			chan = b.down_suh[j * idx.intermediate_size + 128 * uunit .. j * idx.intermediate_size + 128 * uunit + 128]
			blk = b.down_sv_block[j .. j + 1]
			for i in 0 .. idx.hidden_size {
				svh[i] = f32(idx.signs_out[i]) * blk[0]
			}
			suh = chan.clone()
		} else if proj == 'up' {
			chan = b.up_svh[j * idx.intermediate_size + 128 * uunit .. j * idx.intermediate_size + 128 * uunit + 128]
			blk = b.up_su_block[j .. j + 1]
			for i in 0 .. idx.hidden_size {
				suh[i] = f32(idx.signs_in[i]) * blk[0]
			}
			svh = chan.clone()
		} else {
			chan = b.gate_svh[j * idx.intermediate_size + 128 * uunit .. j * idx.intermediate_size + 128 * uunit + 128]
			blk = b.gate_su_block[j .. j + 1]
			for i in 0 .. idx.hidden_size {
				suh[i] = f32(idx.signs_in[i]) * blk[0]
			}
			svh = chan.clone()
		}
		mut extra := []u8{}
		if case_name != 'layer000' {
			// Mixed files bind the expert's codebook id byte into the hash:
			// id 0 = pmcgx, id 1 = pmcgx-f16 (fixture codebooks order).
			extra = [if cb_name == 'pmcgx-f16' { u8(1) } else { u8(0) }]
		}
		want_cks := exlr8.exlr8_expert_block_checksum(&b, e, proj_i, uunit)!
		got_cks := exlr8.exlr8_expert_checksum_xxh64(raw, chan, blk, extra)
		assert got_cks == want_cks, 'EXLR8 ${case_name}: checksum ${token}/${e}/${proj}/${uunit}'
		// Decode the unit with core codec + reconstruct and compare to the
		// upstream oracle with a tight tolerance (FWHT vs BLAS order).
		k4 := exlr8_test_k4(k)
		cb := exlr8.exlr8_codebook_from_name(cb_name)!
		dec := if proj == 'down' {
			t := exlr8.exlr8_tiles_in_major(raw, k4, idx.hidden_size, cb)!
			exlr8.exlr8_reconstruct_f32(t, 128, idx.hidden_size, suh, svh)!
		} else {
			t := exlr8.exlr8_tiles_out_major(raw, k4, idx.hidden_size, 128, cb)!
			exlr8.exlr8_reconstruct_f32(t, idx.hidden_size, 128, suh, svh)!
		}
		exlr8_test_check_sig_ref(dec, u.as_map(), '${case_name}:${token}:${e}:${proj}', f32bin)
		matched++
	}
	assert matched == expected_units.len, '${case_name}: matched ${matched} != ${expected_units.len}'
}

fn test_exlr8_expert_units_and_native() {
	dir := exlr8_test_vectors_dir()
	valid_root := os.join_path(dir, 'valid_release')
	mixed_root := os.join_path(dir, 'mixed_release')
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	experts := exlr8_test_jget(root, 'experts').as_map()
	f32bin := exlr8_test_f32_bin()!
	layer000 := exlr8_test_jget(experts, 'layer000').as_map()
	units000 := exlr8_test_jget(layer000, 'units').as_array()
	assert units000.len == 126
	exlr8_test_expert_oracle('layer000', valid_root,
		os.join_path(valid_root, 'experts', 'exlr8-layer-000.index.safetensors'), units000, f32bin)!
	mixed := exlr8_test_jget(experts, 'layer003_mixed').as_map()
	units003 := exlr8_test_jget(mixed, 'units').as_array()
	assert units003.len == 9
	exlr8_test_expert_oracle('layer003', mixed_root,
		os.join_path(mixed_root, 'experts', 'exlr8-layer-003.index.safetensors'), units003, f32bin)!

	// Native store units: raw bytes match the oracle sha256 and decoded
	// (mxfp4 E2M1/E8M0, fp8b32 E4M3/E8M0) values match exactly.
	idx000 := exlr8.exlr8_expert_index_load(os.join_path(valid_root, 'experts',
		'exlr8-layer-000.index.safetensors'))!
	native := exlr8_test_jget(layer000, 'native').as_array()
	assert native.len == 9
	for ent in native {
		m := ent.as_map()
		store := exlr8_test_jget(m, 'store').str()
		proj := exlr8_test_jget(m, 'proj').str()
		uunit := int(exlr8_test_jget(m, 'unit').int())
		e_any := exlr8_test_jget(m, 'expert')
		mut shared := false
		mut e := 0
		match e_any {
			string { shared = true; e = -1 }
			else { e = int(e_any.int()) }
		}
		key := if shared { 'shared.${store}' } else { store }
		b := idx000.blocks[key] or { panic('EXLR8 native: missing block ${key}') }
		proj_i := match proj {
			'gate' { 0 }
			'up' { 1 }
			'down' { 2 }
			else { panic('EXLR8: bad projection ${proj}') }
		}
		off, ulen := exlr8.exlr8_expert_block_entry(&b, e, proj_i, uunit)!
		fname := if store == 'mxfp4' {
			'exlr8-layer-000.mxfp4.safetensors'
		} else {
			'exlr8-layer-000.fp8b32.safetensors'
		}
		raw_file := os.read_file(os.join_path(valid_root, 'experts', fname))!.bytes()
		raw := raw_file[int(off)..int(off + ulen)]
		assert sha256.sum(raw).hex() == exlr8_test_jget(m, 'raw_sha256').str(),
			'EXLR8 native: raw sha256 ${store}/${e}/${proj}'
		want_cks := exlr8.exlr8_expert_block_checksum(&b, e, proj_i, uunit)!
		got_cks := exlr8.exlr8_expert_checksum_xxh64(raw, []f32{}, []f32{}, []u8{})
		assert got_cks == want_cks, 'EXLR8 native: checksum ${store}/${e}/${proj}'
		dec := exlr8.exlr8_decode_native_unit(raw, store, proj, idx000.hidden_size)!
		exlr8_test_check_sig(dec, m, 'native:${store}:${e}:${proj}')
	}
}

fn test_exlr8_release_discovery_and_hashes() {
	dir := exlr8_test_vectors_dir()
	valid_root := os.join_path(dir, 'valid_release')
	mixed_root := os.join_path(dir, 'mixed_release')
	assert exlr8.exlr8_dir_is_release(valid_root)
	assert exlr8.exlr8_dir_is_release(mixed_root)
	rel := exlr8.exlr8_release_discover(valid_root)!
	assert rel.dense_files.len == 3
	assert rel.expert_index_files.len >= 1
	assert rel.manifest_json.len == 2
	assert rel.manifest_safetensors.len == 0
	mrel := exlr8.exlr8_release_discover(mixed_root)!
	assert mrel.expert_index_files.len == 1
	assert mrel.manifest_json.len == 1
	// Every hashed file in EXPECTED.json has a valid .sha256 sidecar.
	root := json2.decode[json2.Any](exlr8_test_root())!.as_map()
	files := exlr8_test_jget(root, 'files').as_map()
	mut verified := 0
	mut data_files := 0
	for relpath, _ in files {
		rel2 := if relpath.starts_with('valid_release/') {
			relpath['valid_release/'.len..]
		} else {
			assert relpath.starts_with('mixed_release/')
			relpath['mixed_release/'.len..]
		}
		if rel2.starts_with('hashes/') {
			// Sidecars themselves are data for file-hash checks, not hashed
			// release artifacts.
			continue
		}
		data_files++
		if relpath.starts_with('valid_release/') {
			exlr8.exlr8_release_verify_hash(valid_root, rel2)!
		} else {
			exlr8.exlr8_release_verify_hash(mixed_root, rel2)!
		}
		verified++
	}
	assert verified == data_files && verified > 0
	// Malformed/incorrect hash fixtures are rejected.
	neg := os.join_path(dir, 'negative')
	bad_text := os.read_file(os.join_path(neg, 'bad_hash.sha256'))!
	parsed := exlr8.exlr8_release_hash_parse(bad_text, 'bad_hash.sha256')!
	assert parsed.sha256 == '0'.repeat(64)
	assert parsed.bytes == u64(123)
	mut failed := false
	exlr8.exlr8_release_hash_parse('not-a-hash\n', 'bad_hash.sha256') or { failed = true }
	exlr8_test_expect_error(!failed, 'malformed hash line')
	// Tampered expert index checksum: the index still loads structurally, but
	// verifying one unit's stored checksum against the real width-file bytes
	// must fail (fail-closed).
	bad_idx := exlr8.exlr8_expert_index_load(os.join_path(neg,
		'bad_expert_checksum_index.safetensors'))!
	bad_b := bad_idx.blocks['k4p5'] or { panic('bad index missing k4p5') }
	off, ulen := exlr8.exlr8_expert_block_entry(&bad_b, 0, 0, 0)!
	wbytes := os.read_file(os.join_path(valid_root, 'experts',
		'exlr8-layer-000.k4p5.safetensors'))!.bytes()
	raw := wbytes[int(off)..int(off + ulen)]
	chan := bad_b.gate_svh[0..128]
	blk := bad_b.gate_su_block[0..1]
	want := exlr8.exlr8_expert_block_checksum(&bad_b, 0, 0, 0)!
	mut cks_failed := false
	exlr8.exlr8_expert_checksum_verify(raw, chan, blk, []u8{}, want) or { cks_failed = true }
	exlr8_test_expect_error(!cks_failed, 'bad expert checksum index')
	// Codebook metadata tamper: the width file tensor names imply mcg (k2)
	// and pmcgx (k4p5); the metadata text either names the wrong codebook or
	// omits pmcgx's second multiplier. exlr8_check_codebook_text must reject
	// both when checked against the tensor-derived codebook name.
	for item in [['bad_codebook_text.k2.safetensors', 'mcg'],
		['bad_codebook_mult.k4p5.safetensors', 'pmcgx']] {
		bad_name := item[0]
		cb_expected := item[1]
		hdr := manifest.open_safetensors_header(os.join_path(neg, bad_name))!
		txt := hdr.metadata['codebook'] or { '' }
		mut rejected := false
		exlr8.exlr8_check_codebook_text(cb_expected, txt) or { rejected = true }
		exlr8_test_expect_error(!rejected, 'expert bad codebook ${bad_name}')
	}
}

// ---- Native mxfp4/fp8b32 gate/up expert orientation oracle ----
// Synthetic hidden_size=256 / intermediate_size=384 (3 units) all-native
// release with mixed per-unit mxfp4/fp8b32 widths. A regression in native
// gate/up unit orientation (returning HF (out,in) units into the (in,out)
// assembly) silently scrambles every unit when H != 128; the independent
// test-side oracle below decodes the raw store bytes directly from the
// format layout and assembles the HF weights itself.

struct EngNrTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn eng_nr_esc(s string) string {
	mut out := ''
	for c in s {
		if c == u8(`"`) {
			out += '\\"'
		} else if c == u8(`\\`) {
			out += '\\\\'
		} else if c == u8(`\n`) {
			out += '\\n'
		} else {
			out += c.ascii_str()
		}
	}
	return out
}

fn eng_nr_write_st(path string, meta map[string]string, tensors []EngNrTensor) ! {
	mut ts := tensors.clone()
	ts.sort(a.name < b.name)
	mut off := u64(0)
	mut ent := []string{}
	for t in ts {
		mut sh := []string{}
		for d in t.shape {
			sh << '${d}'
		}
		ent << '"${t.name}":{"dtype":"${t.dtype}","shape":[${sh.join(',')}],"data_offsets":[${off},${off + u64(t.data.len)}]}'
		off += u64(t.data.len)
	}
	mut me := []string{}
	mut keys := meta.keys()
	keys.sort()
	for k in keys {
		me << '"${k}":"${eng_nr_esc(meta[k])}"'
	}
	mut h := '{'
	if me.len > 0 {
		h += '"__metadata__":{' + me.join(',') + '},'
	}
	h += ent.join(',') + '}'
	mut out := []u8{len: 8}
	hl := u64(h.bytes().len)
	for i in 0 .. 8 {
		out[i] = u8((hl >> u64(i * 8)) & 0xff)
	}
	out << h.bytes()
	for t in ts {
		out << t.data
	}
	os.write_file(path, out.bytestr())!
}

fn eng_nr_u64le(vals []u64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		for b in 0 .. 8 {
			out[i * 8 + b] = u8((v >> u64(b * 8)) & 0xff)
		}
	}
	return out
}

fn eng_nr_i64le(vals []i64) []u8 {
	mut out := []u8{len: vals.len * 8}
	for i, v in vals {
		u := u64(v)
		for b in 0 .. 8 {
			out[i * 8 + b] = u8((u >> u64(b * 8)) & 0xff)
		}
	}
	return out
}

fn eng_nr_hash(root string, rel string) ! {
	raw := os.read_file(os.join_path(root, rel))!
	side_rel := if rel.starts_with('experts/') { 'hashes/${rel[8..]}.sha256' } else { 'hashes/${rel}.sha256' }
	side := os.join_path(root, side_rel)
	os.mkdir_all(os.dir(side))!
	os.write_file(side, '${sha256.sum(raw.bytes()).hex()} ${raw.len}\n')!
}

fn eng_nr_raw(store int, proj int, hidden int, salt int) []u8 {
	per_byte := if store == 0 { 2 } else { 1 }
	out_dim := if proj == 2 { hidden } else { 128 }
	in_dim := if proj == 2 { 128 } else { hidden }
	code_cols := in_dim / per_byte
	scale_block_rows := if store == 0 { 1 } else { 32 }
	scale_cols := in_dim / 32
	codes_len := out_dim * code_cols
	scales_len := (out_dim / scale_block_rows) * scale_cols
	mut raw := []u8{len: codes_len + scales_len}
	for i in 0 .. codes_len {
		mut b := u8((i * 37 + salt * 11 + 5) & 0xff)
		if store == 1 && (b == u8(0x7f) || b == u8(0xff)) {
			b = u8(0x7e)
		}
		raw[i] = b
	}
	for i in 0 .. scales_len {
		raw[codes_len + i] = u8(((i * 13 + salt * 7) % 100) + 100)
	}
	if scales_len >= 4 {
		raw[codes_len] = 0
		raw[codes_len + 1] = 128
		raw[codes_len + 2] = 135
		raw[codes_len + 3] = 1
	}
	return raw
}

fn eng_nr_plan_token(e int, proj int, u int) string {
	if e < 0 {
		if proj == 0 {
			return ['fp8b32', 'mxfp4', 'fp8b32'][u]
		}
		if proj == 1 {
			return ['mxfp4', 'fp8b32', 'mxfp4'][u]
		}
		return 'mxfp4'
	}
	if e == 0 {
		if proj == 0 {
			return ['mxfp4', 'fp8b32', 'mxfp4'][u]
		}
		if proj == 1 {
			return ['fp8b32', 'mxfp4', 'fp8b32'][u]
		}
		return 'mxfp4'
	}
	if proj == 0 {
		return ['fp8b32', 'fp8b32', 'mxfp4'][u]
	}
	if proj == 1 {
		return ['mxfp4', 'fp8b32', 'mxfp4'][u]
	}
	return 'fp8b32'
}

fn eng_nr_build_fixture(tag string) !string {
	root := os.join_path(os.temp_dir(), 'es_exlr8_nr_${tag}_${os.getpid()}')
	os.rmdir_all(root) or {}
	os.mkdir_all(root)!
	// Reuse the static release dense shards (their shapes are not part of
	// the expert layout under test).
	src_dense := os.join_path(exlr8_test_vectors_dir(), 'valid_release', 'dense')
	os.mkdir_all(os.join_path(root, 'dense'))!
	for name in os.ls(src_dense)! {
		os.write_file(os.join_path(root, 'dense', name), os.read_file(os.join_path(src_dense, name))!)!
		eng_nr_hash(root, 'dense/${name}')!
	}
	cfg := '{"architectures":["Qwen4ExpForCausalLM"],"model_type":"qwen4_exp","num_hidden_layers":1,"num_attention_heads":2,"num_key_value_heads":1,"head_dim":64,"rotary_dim":64,"hidden_size":256,"intermediate_size":384,"moe_intermediate_size":384,"shared_expert_intermediate_size":384,"num_experts":2,"num_experts_per_tok":1,"full_attention_interval":1,"linear_num_key_heads":0,"linear_num_value_heads":0,"vocab_size":128,"eos_token_id":127,"max_position_embeddings":128,"original_max_position_embeddings":128,"rms_norm_eps":1e-6,"rope_theta":10000.0,"hc_count":0,"hc_lowrank":0,"ple_layer_ids":[],"mtp_num_hidden_layers":0,"layer_types":["full_attention"]}'
	os.write_file(os.join_path(root, 'config.json'), cfg)!
	os.write_file(os.join_path(root, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(root, 'tokenizer_config.json'), '{}')!
	os.mkdir_all(os.join_path(root, 'experts'))!
	os.mkdir_all(os.join_path(root, 'manifests'))!
	os.mkdir_all(os.join_path(root, 'hashes'))!
	hidden := 256
	units := 3
	experts := 2
	tokens := ['mxfp4', 'fp8b32']
	for si, tok in tokens {
		ub := if si == 0 { hidden * 68 } else { hidden * 128 + hidden / 8 }
		mut tensors := []EngNrTensor{}
		for proj in 0 .. 3 {
			pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
			mut rdata := []u8{len: experts * units * ub}
			for e in 0 .. experts {
				for u in 0 .. units {
					seg := eng_nr_raw(si, proj, hidden, e * 41 + proj * 17 + u * 7 + si * 3 + 1)
					assert seg.len == ub
					for i in 0 .. ub {
						rdata[(e * units + u) * ub + i] = seg[i]
					}
				}
			}
			tensors << EngNrTensor{
				name:  '${tok}.${pname}'
				dtype: 'U8'
				shape: [i64(experts * units * ub)]
				data:  rdata
			}
			mut sdata := []u8{len: units * ub}
			for u in 0 .. units {
				seg := eng_nr_raw(si, proj, hidden, 900 + proj * 17 + u * 7 + si * 3)
				for i in 0 .. ub {
					sdata[u * ub + i] = seg[i]
				}
			}
			tensors << EngNrTensor{
				name:  'shared.${tok}.${pname}'
				dtype: 'U8'
				shape: [i64(units * ub)]
				data:  sdata
			}
		}
		meta := {
			'format':         'exlr8-v4'
			'scheme':         'exlr8-trellis-v4'
			'layer':          '0'
			'store':          tok
			'gate_up_order':  'grouped'
			'down_order':     'item128'
			'index_file':     'exlr8-layer-000.index.safetensors'
		}
		spath := os.join_path(root, 'experts', 'exlr8-layer-000.${tok}.safetensors')
		eng_nr_write_st(spath, meta, tensors)!
		eng_nr_hash(root, 'experts/exlr8-layer-000.${tok}.safetensors')!
	}
	mut idx_tensors := []EngNrTensor{}
	for si, tok in tokens {
		ub := if si == 0 { hidden * 68 } else { hidden * 128 + hidden / 8 }
		spath := os.join_path(root, 'experts', 'exlr8-layer-000.${tok}.safetensors')
		hdr := manifest.open_safetensors_header(spath)!
		mut ridx := []i64{len: experts * 3 * units * 2}
		mut rck := []u64{len: experts * 3 * units}
		for e in 0 .. experts {
			for proj in 0 .. 3 {
				pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
				tmeta := hdr.tensors['${tok}.${pname}'] or { return error('missing store tensor') }
				tstart := int(hdr.data_offset + tmeta.offset)
				for u in 0 .. units {
					seg := eng_nr_raw(si, proj, hidden, e * 41 + proj * 17 + u * 7 + si * 3 + 1)
					pos := ((e * 3 + proj) * units + u) * 2
					ridx[pos] = i64(tstart + (e * units + u) * ub)
					ridx[pos + 1] = i64(ub)
					rck[(e * 3 + proj) * units + u] = exlr8.exlr8_expert_checksum_xxh64(seg, []f32{}, []f32{},
						[]u8{})
				}
			}
		}
		idx_tensors << EngNrTensor{
			name:  '${tok}.index'
			dtype: 'I64'
			shape: [i64(experts), 3, i64(units), 2]
			data:  eng_nr_i64le(ridx)
		}
		idx_tensors << EngNrTensor{
			name:  '${tok}.checksum'
			dtype: 'U64'
			shape: [i64(experts), 3, i64(units)]
			data:  eng_nr_u64le(rck)
		}
		mut sidx := []i64{len: 3 * units * 2}
		mut sck := []u64{len: 3 * units}
		for proj in 0 .. 3 {
			pname := if proj == 0 { 'gate' } else if proj == 1 { 'up' } else { 'down' }
			tmeta := hdr.tensors['shared.${tok}.${pname}'] or { return error('missing shared store tensor') }
			tstart := int(hdr.data_offset + tmeta.offset)
			for u in 0 .. units {
				seg := eng_nr_raw(si, proj, hidden, 900 + proj * 17 + u * 7 + si * 3)
				pos := (proj * units + u) * 2
				sidx[pos] = i64(tstart + u * ub)
				sidx[pos + 1] = i64(ub)
				sck[proj * units + u] = exlr8.exlr8_expert_checksum_xxh64(seg, []f32{}, []f32{}, []u8{})
			}
		}
		idx_tensors << EngNrTensor{
			name:  'shared.${tok}.index'
			dtype: 'I64'
			shape: [1, 3, i64(units), 2]
			data:  eng_nr_i64le(sidx)
		}
		idx_tensors << EngNrTensor{
			name:  'shared.${tok}.checksum'
			dtype: 'U64'
			shape: [1, 3, i64(units)]
			data:  eng_nr_u64le(sck)
		}
	}
	idx_meta := {
		'format':                 'exlr8-v4'
		'scheme':                 'exlr8-trellis-v4'
		'layer':                  '0'
		'widths':                 ''
		'shared_widths':          ''
		'stores':                 'mxfp4,fp8b32'
		'shared_stores':          'mxfp4,fp8b32'
		'trellis_files':          ''
		'store_files':            'exlr8-layer-000.mxfp4.safetensors,exlr8-layer-000.fp8b32.safetensors'
		'hidden_size':            '256'
		'moe_intermediate_size':  '384'
		'n_routed_experts':       '2'
		'model':                  'SyntheticExlr8ForCausalLM'
		'num_hidden_layers':      '1'
		'first_moe_layer':        '0'
		'rotation':               'hadamard128'
		'sign_seed':              '0'
		'sharding':               'tp'
		'checksum':               'xxhash64'
		'encoder_commit':         'synthetic'
		'writer_commit':          'synthetic'
		'exllamav3_version':      '0.0.43'
	}
	eng_nr_write_st(os.join_path(root, 'experts', 'exlr8-layer-000.index.safetensors'), idx_meta,
		idx_tensors)!
	eng_nr_hash(root, 'experts/exlr8-layer-000.index.safetensors')!
	man := '{"format":"exlr8-v4-manifest","name":"nativegate","version":"1.0","set_id":"synthetic-set-1","layers":{"0":{"gate":[["mxfp4","fp8b32","mxfp4"],["fp8b32","fp8b32","mxfp4"]],"up":[["fp8b32","mxfp4","fp8b32"],["mxfp4","fp8b32","mxfp4"]],"down":["mxfp4","fp8b32"],"shared":{"gate":["fp8b32","mxfp4","fp8b32"],"up":["mxfp4","fp8b32","mxfp4"],"down":"mxfp4"}}},"dense":{"0":{"q_proj":3}},"requires":{"trellis":[],"stores":["mxfp4","fp8b32"],"mixing":"width"}}'
	os.write_file(os.join_path(root, 'manifests', 'exlr8-manifest-nativegate.json'), man)!
	eng_nr_hash(root, 'manifests/exlr8-manifest-nativegate.json')!
	return root
}

fn eng_nr_e2m1(nib u8) f32 {
	mag := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0][int(nib & 7)]
	return if (nib & 8) != 0 { -mag } else { mag }
}

fn eng_nr_e8m0(b u8) f32 {
	if b == 0xff {
		return math.f32_from_bits(0x7fc00000)
	}
	if b == 0 {
		return math.f32_from_bits(0x00400000)
	}
	return math.f32_from_bits(u32(b) << 23)
}

fn eng_nr_e4m3(b u8) f32 {
	sign := if (b & 0x80) != 0 { f32(-1.0) } else { f32(1.0) }
	exp := int((b >> 3) & 0x0f)
	mant := int(b & 0x07)
	if exp == 15 && mant == 7 {
		return math.f32_from_bits(if sign < 0 { 0xffc00000 } else { 0x7fc00000 })
	}
	if exp == 0 {
		return sign * f32(f64(mant) * math.pow(2.0, -9.0))
	}
	return sign * f32((1.0 + f64(mant) / 8.0) * math.pow(2.0, f64(exp - 7)))
}

fn eng_nr_f32_to_f16_bits(x f32) u16 {
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff)
	mant := u & 0x007fffff
	if exp == 0xff {
		if mant != 0 {
			return sign | u16(0x7e00)
		}
		return sign | u16(0x7c00)
	}
	mut e := exp - 127 + 15
	if e >= 31 {
		return sign | u16(0x7c00)
	}
	if e <= 0 {
		shift := 14 - e
		if shift >= 32 {
			return sign
		}
		m := mant | 0x00800000
		mut h := m >> u32(shift)
		rem := m & ((u32(1) << u32(shift)) - 1)
		half_way := u32(1) << u32(shift - 1)
		if rem > half_way || (rem == half_way && (h & 1) == 1) {
			h++
		}
		if h >= 0x400 {
			return sign | u16(0x0400)
		}
		return sign | u16(h)
	}
	mut h := mant >> 13
	rem := mant & 0x1fff
	if rem > 0x1000 || (rem == 0x1000 && (h & 1) == 1) {
		h++
	}
	if h >= 0x400 {
		h = 0
		e++
	}
	if e >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(u32(e) << 10) | u16(h)
}

fn eng_nr_is_nan_bits(b u16) bool {
	return (b & 0x7fff) > 0x7c00
}

fn eng_nr_check_f16_bits(got []u16, want []u16, label string) {
	assert got.len == want.len, '${label}: len ${got.len} != ${want.len}'
	for i in 0 .. got.len {
		if eng_nr_is_nan_bits(want[i]) {
			assert eng_nr_is_nan_bits(got[i]),
				'${label}[${i}]: expected NaN got 0x${got[i]:04x}'
		} else {
			assert got[i] == want[i],
				'${label}[${i}]: got 0x${got[i]:04x} want 0x${want[i]:04x}'
		}
	}
}

// Independent native unit oracle: 32-channel E8M0 scale blocks, out block 1
// for mxfp4 and 32 for fp8b32, gate/up (128,H) and down (H,128).
fn eng_nr_unit_bits(raw []u8, store int, proj int, hidden int) []u16 {
	per_byte := if store == 0 { 2 } else { 1 }
	out_dim := if proj == 2 { hidden } else { 128 }
	in_dim := if proj == 2 { 128 } else { hidden }
	code_cols := in_dim / per_byte
	scale_block_rows := if store == 0 { 1 } else { 32 }
	scale_cols := in_dim / 32
	codes_len := out_dim * code_cols
	scales_len := (out_dim / scale_block_rows) * scale_cols
	assert raw.len == codes_len + scales_len
	mut out := []u16{len: out_dim * in_dim}
	for r in 0 .. out_dim {
		for c in 0 .. in_dim {
			v := if store == 0 {
				b := raw[r * code_cols + c / 2]
				nib := if (c & 1) == 0 { b & 0x0f } else { (b >> 4) & 0x0f }
				eng_nr_e2m1(nib)
			} else {
				eng_nr_e4m3(raw[r * code_cols + c])
			}
			sc := raw[codes_len + (r / scale_block_rows) * scale_cols + c / 32]
			out[r * in_dim + c] = eng_nr_f32_to_f16_bits(v * eng_nr_e8m0(sc))
		}
	}
	return out
}

// Assemble the HF (out,in) projection from independent per-unit decodes.
fn eng_nr_projection_bits(idx &exlr8.Exlr8ExpertIndex, root string, e int, proj int) ![]u16 {
	hidden := idx.hidden_size
	inter := idx.intermediate_size
	mut expected := []u16{len: if proj == 2 { hidden * inter } else { inter * hidden }}
	mut files := map[string][]u8{}
	for u in 0 .. idx.units {
		tok := eng_nr_plan_token(e, proj, u)
		block_key := if e < 0 { 'shared.${tok}' } else { tok }
		b := idx.blocks[block_key] or { return error('missing block ${block_key}') }
		off, ulen := exlr8.exlr8_expert_block_entry(&b, e, proj, u)!
		fname := os.join_path(root, 'experts', 'exlr8-layer-000.${tok}.safetensors')
		mut fbytes := []u8{}
		if fname in files {
			fbytes = files[fname]
		} else {
			fbytes = os.read_file(fname)!.bytes()
			files[fname] = fbytes
		}
		raw := fbytes[int(off)..int(off + ulen)].clone()
		si := if tok == 'mxfp4' { 0 } else { 1 }
		unit := eng_nr_unit_bits(raw, si, proj, hidden)
		if proj == 2 {
			for h in 0 .. hidden {
				for r in 0 .. 128 {
					expected[h * inter + u * 128 + r] = unit[h * 128 + r]
				}
			}
		} else {
			for r in 0 .. 128 {
				for c in 0 .. hidden {
					expected[(u * 128 + r) * hidden + c] = unit[r * hidden + c]
				}
			}
		}
	}
	return expected
}

fn test_exlr8_native_gate_up_expert_cpu_orientation_oracle() ! {
	root := eng_nr_build_fixture('cpu')!
	defer {
		os.rmdir_all(root) or {}
	}
	mm := runtime.load_model_manifest(root)!
	mut s := exlr8.exlr8_decode_session_open(root, &mm)!
	idx := s.expert_idx[0]
	assert idx.hidden_size == 256, 'fixture hidden ${idx.hidden_size}'
	assert idx.intermediate_size == 384
	assert idx.units == 3
	// Confirm the manifest really mixes mxfp4/fp8b32 per unit.
	assert eng_nr_plan_token(0, 0, 0) != eng_nr_plan_token(0, 0, 1)
	assert eng_nr_plan_token(0, 1, 0) != eng_nr_plan_token(0, 1, 1)
	experts := [-1, 0, 1]
	prefixes := ['model.layers.0.mlp.shared_experts', 'model.layers.0.mlp.experts.0',
		'model.layers.0.mlp.experts.1']
	mut checked := 0
	for ei, e in experts {
		for proj, pname in ['gate', 'up', 'down'] {
			name := '${prefixes[ei]}.${pname}_proj.weight'
			want := eng_nr_projection_bits(&idx, root, e, proj)!
			got := s.decode_f16_bits(name)!
			eng_nr_check_f16_bits(got, want, 'cpu ${name}')
			// decode_f32 exposes the same orientation; its f16 rounding must
			// equal decode_f16_bits exactly.
			vals := s.decode_f32(name)!
			assert vals.len == want.len, 'cpu ${name}: f32 len ${vals.len} != ${want.len}'
			mut rounded := []u16{len: vals.len}
			for i in 0 .. vals.len {
				rounded[i] = eng_nr_f32_to_f16_bits(vals[i])
			}
			eng_nr_check_f16_bits(rounded, want, 'cpu f32 ${name}')
			checked++
		}
	}
	assert checked == 9
}
