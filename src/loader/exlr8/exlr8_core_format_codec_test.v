// EXLR8 core format/codec unit, negative, and fuzz tests (FORMAT.md).
// Scope: exlr8_core_format.v (metadata/format/scheme/width/codebook/side/
// solve/mixing validation) and exlr8_core_codec.v (E4M3/E2M1 edges, tile
// packing/ring/permutation, side signs, native split/decode, E8M0).
// Targets: V 0.5.3 module exlr8; pure compute over caller-supplied bytes.
// Invariants: malformed/missing metadata, bad widths, unknown codebooks/sides/
// solves, malformed raw lengths, and OOB/edge encodings fail closed.
module exlr8

import math

fn efc_expect_error(ok bool, label string) {
	assert !ok, '${label}: expected fail-closed error but operation succeeded'
}

fn efc_is_nan_bits(bits u32) bool {
	return (bits & u32(0x7f800000)) == u32(0x7f800000) && (bits & u32(0x007fffff)) != 0
}

struct EfcWidthCase {
	text string
	k4   int
}

struct EfcE4Case {
	v    f32
	bits u8
}

struct EfcWidthOk {
	cb string
	ks []int
}

struct EfcWidthKOk {
	cb string
	ks []f64
}

fn efc_bytes(vals []int) []u8 {
	mut out := []u8{cap: vals.len}
	for v in vals {
		out << u8(v)
	}
	return out
}

fn efc_mk(n int) []u8 {
	mut raw := []u8{len: n}
	for i in 0 .. n {
		raw[i] = u8((i * 7 + 3) & 0xff)
	}
	return raw
}

fn test_exlr8_format_metadata_validation() {
	// exlr8_is_format_name / exlr8_is_exlr8_metadata content detection.
	assert exlr8_is_format_name('exlr8-v2')
	assert exlr8_is_format_name('exlr8-v4')
	assert !exlr8_is_format_name('')
	assert !exlr8_is_format_name('exlr8')
	assert !exlr8_is_format_name('exlr8-v3')
	assert !exlr8_is_format_name('EXLR8-V4')
	assert exlr8_is_exlr8_metadata({'format': 'exlr8-v2'})
	assert exlr8_is_exlr8_metadata({'format': 'exlr8-v4'})
	assert !exlr8_is_exlr8_metadata({})
	assert !exlr8_is_exlr8_metadata({'format': ''})
	assert !exlr8_is_exlr8_metadata({'format': 'gguf'})

	// exlr8_format_from_metadata accepts only the two format names.
	assert exlr8_format_from_metadata({'format': 'exlr8-v2'})! == 'exlr8-v2'
	assert exlr8_format_from_metadata({'format': 'exlr8-v4'})! == 'exlr8-v4'
	mut missing_format := false
	exlr8_format_from_metadata({}) or { missing_format = true }
	efc_expect_error(!missing_format, 'metadata without format')
	for bad in ['', 'exlr8-v1', 'exlr8-v3', 'EXLR8-V2', 'exlr8-v2 '] {
		mut bad_fmt := false
		exlr8_format_from_metadata({'format': bad}) or { bad_fmt = true }
		efc_expect_error(!bad_fmt, 'metadata format ${bad}')
	}

	// exlr8_scheme_from_metadata: v2 predates scheme, v4 requires it.
	assert exlr8_scheme_from_metadata({'format': 'exlr8-v2'})! == ''
	assert exlr8_scheme_from_metadata({'format': 'exlr8-v2', 'scheme': 'exlr8-trellis-v4'})! == 'exlr8-trellis-v4'
	assert exlr8_scheme_from_metadata({'format': 'exlr8-v4', 'scheme': 'exlr8-trellis-v4'})! == 'exlr8-trellis-v4'
	assert exlr8_scheme_from_metadata({'format': 'exlr8-v4', 'scheme': 'exlr8-native-v4'})! == 'exlr8-native-v4'
	mut v4_no_scheme := false
	exlr8_scheme_from_metadata({'format': 'exlr8-v4'}) or { v4_no_scheme = true }
	efc_expect_error(!v4_no_scheme, 'v4 without scheme')
	mut v4_empty_scheme := false
	exlr8_scheme_from_metadata({'format': 'exlr8-v4', 'scheme': ''}) or { v4_empty_scheme = true }
	efc_expect_error(!v4_empty_scheme, 'v4 empty scheme')
	for bad in ['exlr8-trellis-v3', 'exlr8-native', 'TRELLIS', 'exlr8-trellis-v4 '] {
		mut bad_scheme := false
		exlr8_scheme_from_metadata({'format': 'exlr8-v4', 'scheme': bad}) or { bad_scheme = true }
		efc_expect_error(!bad_scheme, 'v4 scheme ${bad}')
		mut bad_v2_scheme := false
		exlr8_scheme_from_metadata({'format': 'exlr8-v2', 'scheme': bad}) or { bad_v2_scheme = true }
		efc_expect_error(!bad_v2_scheme, 'v2 scheme ${bad}')
	}
	// scheme lookup goes through format validation first.
	mut no_fmt_scheme := false
	exlr8_scheme_from_metadata({'scheme': 'exlr8-trellis-v4'}) or { no_fmt_scheme = true }
	efc_expect_error(!no_fmt_scheme, 'scheme without format')

	// exlr8_check_manifest_format
	exlr8_check_manifest_format('exlr8-v2-manifest')!
	exlr8_check_manifest_format('exlr8-v4-manifest')!
	for bad in ['', 'exlr8-v2', 'exlr8-v4', 'exlr8-v3-manifest', 'exlr8-v4-manifest '] {
		mut bad_manifest := false
		exlr8_check_manifest_format(bad) or { bad_manifest = true }
		efc_expect_error(!bad_manifest, 'manifest format ${bad}')
	}
}

fn test_exlr8_width_parsing_and_validators() {
	// exlr8_parse_width: quarter-bit units only.
	widths := [
		EfcWidthCase{'1', 4},
		EfcWidthCase{'4', 16},
		EfcWidthCase{'0.25', 1},
		EfcWidthCase{'0.5', 2},
		EfcWidthCase{'0.75', 3},
		EfcWidthCase{'1.0', 4},
		EfcWidthCase{'1.00', 4},
		EfcWidthCase{'1.25', 5},
		EfcWidthCase{'1.5', 6},
		EfcWidthCase{'1.50', 6},
		EfcWidthCase{'1.75', 7},
		EfcWidthCase{'2.25', 9},
		EfcWidthCase{'4.5', 18},
		EfcWidthCase{'6', 24},
		EfcWidthCase{'1024', 4096},
		EfcWidthCase{' 4 ', 16},
		EfcWidthCase{'\t2.75\t', 11},
	]
	for item in widths {
		got := exlr8_parse_width(item.text)!
		assert got == item.k4, 'parse_width(${item.text}) = ${got}, want ${item.k4}'
	}
	for bad in ['', ' ', '.', '1.', '.5', '1.2.3', '1.25.0', 'abc', '-1', '+1', '1 2',
		'1.125', '1.3', '1.33', '1.05', '0', '0.0', '0.00', '1025', '99999', '1..5',
		'1,5'] {
		mut failed := false
		exlr8_parse_width(bad) or { failed = true }
		efc_expect_error(!failed, 'parse_width bad "${bad}"')
	}

	// exlr8_width_name / exlr8_name_width round-trips and canonical naming.
	assert exlr8_width_name(0) == ''
	assert exlr8_width_name(-4) == ''
	assert exlr8_width_name(1) == 'k0p25'
	assert exlr8_width_name(2) == 'k0p5'
	assert exlr8_width_name(3) == 'k0p75'
	assert exlr8_width_name(4) == 'k1'
	assert exlr8_width_name(5) == 'k1p25'
	assert exlr8_width_name(24) == 'k6'
	assert exlr8_width_name(4096) == 'k1024'
	for k4 in 1 .. 129 {
		name := exlr8_width_name(k4)
		got := exlr8_name_width(name)!
		assert got == k4, 'width name roundtrip ${k4} -> ${name} -> ${got}'
	}
	for bad in ['', 'k', 'p1', 'k1p', 'k1p2', 'k1p25p', 'k1p0', 'k01', 'k1.5', 'K1', 'k1p50',
		'k0', 'k0p0', 'k1p', 'k-1', 'k1p25x', 'k1p'] {
		mut failed := false
		exlr8_name_width(bad) or { failed = true }
		efc_expect_error(!failed, 'name_width bad "${bad}"')
	}

	// exlr8_parse_width_list
	assert exlr8_parse_width_list('4')! == [16]
	assert exlr8_parse_width_list('0.5, 1, 1.25')! == [2, 4, 5]
	assert exlr8_parse_width_list(' 2 ,4.5,6 ')! == [8, 18, 24]
	for bad in ['', ' ', '4,', ',4', '4,,5', '4, x', '4.1', ',', '4;5'] {
		mut failed := false
		exlr8_parse_width_list(bad) or { failed = true }
		efc_expect_error(!failed, 'parse_width_list bad "${bad}"')
	}

	// exlr8_check_width: codebook families and legal boundaries.
	for c in [
		EfcWidthOk{'mcg', [4, 8, 12, 16, 20]},
		EfcWidthOk{'mcg-f16', [4, 8, 12, 16, 20, 24]},
		EfcWidthOk{'pmcgx', [2, 4, 6, 8, 10, 12, 14, 16, 18, 20]},
		EfcWidthOk{'pmcgx-f16', [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]},
		EfcWidthOk{'pmul1x', [2, 20]},
		EfcWidthOk{'pmul1x-f16', [2, 24]},
		EfcWidthOk{'mul1', [4, 20]},
		EfcWidthOk{'mul1-f16', [4, 24]},
		EfcWidthOk{'q7x', [3, 4, 5]},
	] {
		for k4 in c.ks {
			exlr8_check_width(k4, c.cb)!
		}
	}
	mut q_bad := 0
	for k4 in [-4, 0, 1, 2, 6, 7, 8, 20] {
		mut failed := false
		exlr8_check_width(k4, 'q7x') or { failed = true }
		if failed {
			q_bad++
		}
	}
	assert q_bad == 8
	mut mcg_bad := 0
	for k4 in [0, 2, 3, 6, 10, 22, 24, 28] {
		mut failed := false
		exlr8_check_width(k4, 'mcg') or { failed = true }
		if failed {
			mcg_bad++
		}
	}
	assert mcg_bad == 8
	mut pair_bad := 0
	for k4 in [0, 1, 3, 5, 21, 22, 23, 25] {
		mut failed := false
		exlr8_check_width(k4, 'pmcgx') or { failed = true }
		if failed {
			pair_bad++
		}
	}
	assert pair_bad == 8
	// Explicitly exercise k4 == 0 (< step, % step == 0) and k4 == top + step (> top, % step == 0).
	for bad_k in [0, 28] {
		mut failed := false
		exlr8_check_width(bad_k, 'mcg-f16') or { failed = true }
		efc_expect_error(!failed, 'check_width mcg-f16 boundary k4=${bad_k}')
	}
	for bad_k in [0, 26] {
		mut failed := false
		exlr8_check_width(bad_k, 'pmul1x-f16') or { failed = true }
		efc_expect_error(!failed, 'check_width pmul1x-f16 boundary k4=${bad_k}')
	}
	for bad_cb in ['mcg-f32', 'q7x-f16', 'Q7X', '', 'pmcgx '] {
		mut failed := false
		exlr8_check_width(4, bad_cb) or { failed = true }
		efc_expect_error(!failed, 'check_width bad codebook ${bad_cb}')
	}

	// exlr8_check_width_k delegates to exact quarter-bit k4 validation.
	for c in [
		EfcWidthKOk{'mcg', [1.0, 2.0, 5.0]},
		EfcWidthKOk{'mcg-f16', [1.0, 6.0]},
		EfcWidthKOk{'pmcgx', [0.5, 5.0]},
		EfcWidthKOk{'pmcgx-f16', [0.5, 6.0]},
		EfcWidthKOk{'q7x', [0.75, 1.0, 1.25]},
	] {
		for k in c.ks {
			exlr8_check_width_k(f32(k), c.cb)!
		}
	}
	nan_v := math.f32_from_bits(u32(0x7fc00000))
	inf_v := math.f32_from_bits(u32(0x7f800000))
	ninf_v := math.f32_from_bits(u32(0xff800000))
	for k in [nan_v, inf_v, ninf_v, f32(0.0), f32(-1.0), f32(0.1), f32(1.125), f32(4.125),
		f32(6.5), f32(1e30), f32(-1e30), f32(1e20)] {
		mut failed := false
		exlr8_check_width_k(k, 'mcg') or { failed = true }
		efc_expect_error(!failed, 'check_width_k bad k=${k}')
	}
	mut q_k_bad := false
	exlr8_check_width_k(f32(0.5), 'q7x') or { q_k_bad = true }
	efc_expect_error(!q_k_bad, 'q7x width 0.5')
	mut ng_cb := false
	exlr8_check_width_k(f32(1.0), 'nope') or { ng_cb = true }
	efc_expect_error(!ng_cb, 'check_width_k unknown codebook')

	// Exact lower range boundary scaled == -1e9 passes range check and hits codebook width error.
	mut boundary_err := ''
	exlr8_check_width_k(f32(-2.5e8), 'mcg') or { boundary_err = err.msg() }
	assert boundary_err.contains('has no width') && !boundary_err.contains('out of range'), 'expected width error at scaled==-1e9, got: ${boundary_err}'
	mut below_err := ''
	exlr8_check_width_k(f32(-3.0e8), 'mcg') or { below_err = err.msg() }
	assert below_err.contains('out of range'), 'expected out-of-range error below -1e9, got: ${below_err}'
}

fn test_exlr8_codebook_and_side_solve_vocab() {
	assert exlr8_codebook_base('mcg-f16') == 'mcg'
	assert exlr8_codebook_base('mcg') == 'mcg'
	assert exlr8_codebook_base('pmul1x-f16') == 'pmul1x'
	assert exlr8_codebook_base('-f16') == ''
	assert exlr8_codebook_base('mcg-f16x') == 'mcg-f16x'

	for cb in ['mcg', 'mul1', 'pmcgx', 'pmul1x', 'q7x', 'mcg-f16', 'mul1-f16', 'pmcgx-f16', 'pmul1x-f16'] {
		assert exlr8_codebook_known(cb), 'known codebook ${cb}'
		assert exlr8_is_known_codebook(cb)
	}
	for bad in ['', 'mcg-f32', 'q7x-f16', 'mcg-f16-f16', '-f16', 'MCG', 'pmcgx '] {
		assert !exlr8_codebook_known(bad), 'unknown codebook ${bad}'
		assert !exlr8_is_known_codebook(bad)
	}
	for cb in ['pmcgx', 'pmul1x', 'pmcgx-f16', 'pmul1x-f16'] {
		assert exlr8_is_pair_codebook(cb), 'pair ${cb}'
	}
	for cb in ['mcg', 'mul1', 'q7x', 'mcg-f16', 'mul1-f16', 'q7x-f16', ''] {
		assert !exlr8_is_pair_codebook(cb), 'not pair ${cb}'
	}
	assert exlr8_is_quad_codebook('q7x')
	for cb in ['q7x-f16', 'pmcgx', 'mcg', ''] {
		assert !exlr8_is_quad_codebook(cb), 'not quad ${cb}'
	}

	assert exlr8_is_native_store('mxfp4')
	assert exlr8_is_native_store('fp8b32')
	for bad in ['', 'mxfp4 ', 'fp8', 'FP8B32', 'mxfp8'] {
		assert !exlr8_is_native_store(bad)
		assert !exlr8_native_store_known(bad)
	}
	assert exlr8_native_store_known('mxfp4')
	assert exlr8_native_store_known('fp8b32')

	// sides: only replicated/out/in.
	assert exlr8_parse_side('replicated')! == Exlr8Side.replicated
	assert exlr8_parse_side('out')! == Exlr8Side.output
	assert exlr8_parse_side('in')! == Exlr8Side.input
	for bad in ['', 'output', 'input', 'OUT', 'IN', ' repl ', 'rep'] {
		mut failed := false
		exlr8_parse_side(bad) or { failed = true }
		efc_expect_error(!failed, 'parse_side bad "${bad}"')
	}
	// solves: copy/rtn/hessian.
	assert exlr8_parse_solve('copy')! == Exlr8Solve.rtn
	assert exlr8_parse_solve('rtn')! == Exlr8Solve.rtn
	assert exlr8_parse_solve('hessian')! == Exlr8Solve.hessian
	for bad in ['', 'HESSIAN', 'RTN', 'hess', 'hessian '] {
		mut failed := false
		exlr8_parse_solve(bad) or { failed = true }
		efc_expect_error(!failed, 'parse_solve bad "${bad}"')
	}

	// mixing levels.
	for ok in ['none', 'width', 'expert'] {
		assert exlr8_is_mixing_level(ok), 'mixing ${ok}'
	}
	for bad in ['', 'NONE', 'scale', 'width ', 'expert,width'] {
		assert !exlr8_is_mixing_level(bad), 'not mixing ${bad}'
	}

	// dense kind codes: every kind has stable numeric code.
	kinds := [
		Exlr8DenseKind.trellis,
		Exlr8DenseKind.int4_g32,
		Exlr8DenseKind.mxfp8,
		Exlr8DenseKind.fp8_b128,
		Exlr8DenseKind.fp8_row,
		Exlr8DenseKind.bf16,
		Exlr8DenseKind.fp32,
		Exlr8DenseKind.fp8_b32,
		Exlr8DenseKind.row_trellis,
		Exlr8DenseKind.int8_g,
	]
	for i, k in kinds {
		assert exlr8_dense_kind_code(k) == i + 1, 'dense_kind_code ${k}'
	}
	assert exlr8_dense_legacy_code(.int8_g) == 0

	// codebook list metadata parser.
	assert exlr8_parse_codebook_list('mcg 0xcbac1fed')! == ['mcg']
	got_list := exlr8_parse_codebook_list('pmcgx 0xcbac1fed, 0xbca14c51; q7x 0x13755ec1 0xf8d9b559;')!
	assert got_list == ['pmcgx', 'q7x']
	for bad in ['', '  ;  ', 'mcg', 'mcg 0x00000000', 'nope 0xcbac1fed',
		'mcg 0xcbac1fed; ; bad 0x1'] {
		mut failed := false
		exlr8_parse_codebook_list(bad) or { failed = true }
		efc_expect_error(!failed, 'parse_codebook_list bad "${bad}"')
	}
}

fn test_exlr8_e4m3_edges_and_roundtrip() {
	// Known E4M3FN encodings (1 sign, 4 exp bias 7, 3 mantissa; 0x7f/0xff NaN).
	assert exlr8_e4m3_bits_to_f32(0x00) == f32(0.0)
	assert math.f32_bits(exlr8_e4m3_bits_to_f32(0x80)) == u32(0x80000000)
	assert exlr8_e4m3_bits_to_f32(0x01) == f32(1.0 / 512.0)
	assert exlr8_e4m3_bits_to_f32(0x07) == f32(7.0 / 512.0)
	assert exlr8_e4m3_bits_to_f32(0x08) == f32(1.0 / 64.0)
	assert exlr8_e4m3_bits_to_f32(0x38) == f32(1.0)
	assert exlr8_e4m3_bits_to_f32(0x7e) == f32(448.0)
	assert exlr8_e4m3_bits_to_f32(0xfe) == f32(-448.0)
	assert efc_is_nan_bits(math.f32_bits(exlr8_e4m3_bits_to_f32(0x7f)))
	assert efc_is_nan_bits(math.f32_bits(exlr8_e4m3_bits_to_f32(0xff)))
	// Negative NaN preserves the sign bit.
	assert math.f32_bits(exlr8_e4m3_bits_to_f32(0xff)) == u32(0xffc00000)

	// f32 -> E4M3 bits: normal, tie-to-even, subnormal, saturation, NaN/Inf.
	bits_cases := [
		EfcE4Case{f32(0.0), u8(0x00)},
		EfcE4Case{f32(-0.0), u8(0x80)},
		EfcE4Case{f32(1.0), u8(0x38)},
		EfcE4Case{f32(-1.0), u8(0xb8)},
		EfcE4Case{f32(1.0625), u8(0x38)},
		EfcE4Case{f32(1.1875), u8(0x3a)},
		EfcE4Case{f32(1.3125), u8(0x3a)},
		EfcE4Case{f32(1.375), u8(0x3b)},
		EfcE4Case{f32(1.0 / 512.0), u8(0x01)},
		EfcE4Case{f32(-1.0 / 512.0), u8(0x81)},
		EfcE4Case{f32(0.5 / 512.0), u8(0x00)},
		EfcE4Case{f32(0.75 / 512.0), u8(0x01)},
		EfcE4Case{f32(4.5 / 512.0), u8(0x04)},
		EfcE4Case{f32(5.5 / 512.0), u8(0x06)},
		EfcE4Case{f32(7.5 / 512.0), u8(0x08)},
		EfcE4Case{f32(448.0), u8(0x7e)},
		EfcE4Case{f32(449.0), u8(0x7e)},
		EfcE4Case{f32(1e30), u8(0x7e)},
		EfcE4Case{f32(-1e30), u8(0xfe)},
		EfcE4Case{f32(-448.0), u8(0xfe)},
	]
	for c in bits_cases {
		got := exlr8_f32_to_e4m3_bits(c.v)
		assert got == c.bits, 'f32_to_e4m3(${c.v}) = 0x${got:02x}, want 0x${c.bits:02x}'
	}
	assert exlr8_f32_to_e4m3_bits(math.f32_from_bits(u32(0x7f800000))) == u8(0x7e) // +inf
	assert exlr8_f32_to_e4m3_bits(math.f32_from_bits(u32(0xff800000))) == u8(0xfe) // -inf
	assert exlr8_f32_to_e4m3_bits(math.f32_from_bits(u32(0x7fc00000))) == u8(0x7f)
	assert exlr8_f32_to_e4m3_bits(math.f32_from_bits(u32(0xffc00000))) == u8(0xff)

	// Every one of the 256 byte encodings round-trips through f32.
	for i in 0 .. 256 {
		b := u8(i)
		v := exlr8_e4m3_bits_to_f32(b)
		got := exlr8_f32_to_e4m3_bits(v)
		if efc_is_nan_bits(math.f32_bits(v)) {
			assert got == b, 'NaN 0x${b:02x} roundtrip 0x${got:02x}'
		} else {
			assert got == b, '0x${b:02x} roundtrip 0x${got:02x}'
		}
	}
	// exlr8_e4m3_round_f32 agrees with the bit-level path and saturates.
	assert exlr8_e4m3_round_f32(f32(449.0)) == f32(448.0)
	assert exlr8_e4m3_round_f32(f32(-449.0)) == f32(-448.0)
	assert exlr8_e4m3_round_f32(f32(1.1875)) == f32(1.25)
	assert exlr8_e4m3_round_f32(f32(1.0625)) == f32(1.0)
	assert exlr8_e4m3_round_f32(f32(1.0 / 512.0)) == f32(1.0 / 512.0)
	assert math.f32_bits(exlr8_e4m3_round_f32(f32(-0.0))) == u32(0x80000000)
	for i in 0 .. 256 {
		b := u8(i)
		v := exlr8_e4m3_bits_to_f32(b)
		got := exlr8_e4m3_round_f32(v)
		if efc_is_nan_bits(math.f32_bits(v)) {
			assert efc_is_nan_bits(math.f32_bits(got)), 'round NaN 0x${b:02x}'
		} else {
			assert math.f32_bits(got) == math.f32_bits(v), 'round 0x${b:02x}'
		}
	}
	// Deterministic fuzz: arbitrary f32 inputs never yield a NaN unless input NaN.
	mut seed := u32(0x12345678)
	for _ in 0 .. 512 {
		seed = seed * u32(1664525) + u32(1013904223)
		v := math.f32_from_bits(seed)
		b := exlr8_f32_to_e4m3_bits(v)
		r := exlr8_e4m3_round_f32(v)
		rb := math.f32_bits(r)
		if efc_is_nan_bits(seed) {
			assert b == u8(0x7f) || b == u8(0xff), 'NaN input 0x${seed:08x}'
		} else {
			assert !efc_is_nan_bits(rb), 'finite input 0x${seed:08x} produced NaN'
			assert exlr8_f32_to_e4m3_bits(r) == b, 'roundtrip bits 0x${seed:08x}'
		}
	}
}

fn test_exlr8_tile_bits_ring_perm_and_side_signs() {
	// tile_bits: each u32 little-endian word emits its high 16-bit half first,
	// both halves MSB-first.
	raw := efc_bytes([0x12, 0x34, 0x56, 0x78])
	got_bits := exlr8_tile_bits(raw)!
	assert got_bits.len == 32
	w0 := u16(raw[0]) | (u16(raw[1]) << 8)
	w1 := u16(raw[2]) | (u16(raw[3]) << 8)
	mut expect_bits := []u8{cap: 32}
	for b in 0 .. 16 {
		expect_bits << u8((w1 >> u16(15 - b)) & 1)
	}
	for b in 0 .. 16 {
		expect_bits << u8((w0 >> u16(15 - b)) & 1)
	}
	assert got_bits == expect_bits
	for v in got_bits {
		assert v == 0 || v == 1
	}
	for bad_len in [0, 1, 3, 5] {
		bad := []u8{len: bad_len}
		mut failed := false
		exlr8_tile_bits(bad) or { failed = true }
		efc_expect_error(!failed, 'tile_bits bad len ${bad_len}')
	}
	// 8-byte tile -> 64 bits.
	assert exlr8_tile_bits([]u8{len: 8})!.len == 64

	// ring_state: width-bit ring state ending at stream bit end-1.
	ring := efc_bytes([1, 0, 1, 1, 0, 0, 0, 1])
	assert exlr8_ring_state(ring, 2, 4)! == u32(0b0110)
	assert exlr8_ring_state(ring, 0, 4)! == u32(0b0001)
	assert exlr8_ring_state(ring, 10, 4)! == u32(0b0110) // wrap-around end
	assert exlr8_ring_state(ring, 8, 8)! == u32(0xb1)
	assert exlr8_ring_state(ring, 0, 1)! == u32(1)
	assert exlr8_ring_state(ring, 8, 32)! == u32(0xb1b1b1b1)
	mut ring_bad := 0
	exlr8_ring_state([]u8{}, 1, 4) or { ring_bad = ring_bad + 1 }
	exlr8_ring_state(ring, 1, 0) or { ring_bad = ring_bad + 1 }
	exlr8_ring_state(ring, 1, -1) or { ring_bad = ring_bad + 1 }
	exlr8_ring_state(ring, 1, 33) or { ring_bad = ring_bad + 1 }
	assert ring_bad == 4

	// tile_perm_index is a bijection of 0..255 matching the TF32 16x16 layout.
	mut seen := []bool{len: 256}
	for j in 0 .. 256 {
		p := exlr8_tile_perm_index(j)
		assert p >= 0 && p < 256, 'perm OOB ${j} -> ${p}'
		assert !seen[p], 'perm duplicate${p}'
		seen[p] = true
	}
	assert exlr8_tile_perm_index(0) == 0
	assert exlr8_tile_perm_index(1) == 16
	assert exlr8_tile_perm_index(2) == 128
	assert exlr8_tile_perm_index(3) == 144
	assert exlr8_tile_perm_index(4) == 8
	assert exlr8_tile_perm_index(8) == 32
	assert exlr8_tile_perm_index(32) == 1
	assert exlr8_tile_perm_index(255) == 255
	// Independent formula check: row = 16*row + col from lane layout.
	for j in 0 .. 256 {
		t := j / 8
		i := j % 8
		row_off := match i % 4 {
			0 { 0 }
			1 { 1 }
			2 { 8 }
			else { 9 }
		}
		row := 2 * (t % 4) + row_off
		col := t / 4 + (if i >= 4 { 8 } else { 0 })
		assert exlr8_tile_perm_index(j) == row * 16 + col, 'perm ${j}'
	}

	// side_signs_block
	mut s128 := []i8{len: 128, init: i8(1)}
	mut vals := exlr8_side_signs_block(s128, [f32(2.0)], 128)!
	assert vals.len == 128 && vals[0] == f32(2.0) && vals[127] == f32(2.0)
	s128[3] = i8(-1)
	vals = exlr8_side_signs_block(s128, [f32(2.0)], 128)!
	assert vals[3] == f32(-2.0)
	mut s256 := []i8{len: 256, init: i8(1)}
	s256[0] = i8(-1)
	s256[128] = i8(-1)
	vals = exlr8_side_signs_block(s256, [f32(2.0), f32(3.0)], 256)!
	assert vals.len == 256
	assert vals[0] == f32(-2.0) && vals[1] == f32(2.0)
	assert vals[128] == f32(-3.0) && vals[129] == f32(3.0)
	mut side_bad := 0
	exlr8_side_signs_block([]i8{}, [f32(1.0)], 0) or { side_bad = side_bad + 1 }
	exlr8_side_signs_block([]i8{}, [f32(1.0)], -128) or { side_bad = side_bad + 1 }
	exlr8_side_signs_block([]i8{len: 64}, [f32(1.0)], 64) or { side_bad = side_bad + 1 }
	s128 = []i8{len: 127, init: i8(1)}
	exlr8_side_signs_block(s128, [f32(1.0)], 128) or { side_bad = side_bad + 1 }
	s128 = []i8{len: 129, init: i8(1)}
	exlr8_side_signs_block(s128, [f32(1.0)], 128) or { side_bad = side_bad + 1 }
	s128 = []i8{len: 128, init: i8(1)}
	exlr8_side_signs_block(s128, []f32{}, 128) or { side_bad = side_bad + 1 }
	exlr8_side_signs_block(s128, [f32(1.0), f32(1.0)], 128) or { side_bad = side_bad + 1 }
	s128[0] = i8(0)
	exlr8_side_signs_block(s128, [f32(1.0)], 128) or { side_bad = side_bad + 1 }
	s128[0] = i8(2)
	exlr8_side_signs_block(s128, [f32(1.0)], 128) or { side_bad = side_bad + 1 }
	s128[0] = i8(-2)
	exlr8_side_signs_block(s128, [f32(1.0)], 128) or { side_bad = side_bad + 1 }
	assert side_bad == 10
}

fn test_exlr8_native_split_decode_and_e8m0() {
	// E8M0: 0 -> 2^-127 subnormal, 1..254 -> 2^(e-127), 255 -> NaN.
	for b in 0 .. 256 {
		v := exlr8_e8m0_to_f32(u8(b))
		bits := math.f32_bits(v)
		if b == 255 {
			assert efc_is_nan_bits(bits), 'e8m0(255) must be NaN'
		} else if b == 0 {
			assert bits == u32(0x00400000), 'e8m0(0) bits 0x${bits:08x}'
		} else {
			assert bits == (u32(b) << 23), 'e8m0(${b}) bits 0x${bits:08x}'
		}
	}

	// split_native dimensions and slices.
	raw_mx_gate := efc_mk(68 * 128)
	mut sp := exlr8_split_native(raw_mx_gate, 'mxfp4', 'gate', 128)!
	assert sp.code_rows == 128 && sp.code_cols == 64
	assert sp.scale_rows == 128 && sp.scale_cols == 4
	assert sp.codes.len == 8192 && sp.scales.len == 512
	assert sp.codes[0] == raw_mx_gate[0] && sp.codes[8191] == raw_mx_gate[8191]
	assert sp.scales[0] == raw_mx_gate[8192] && sp.scales[511] == raw_mx_gate[8703]
	sp = exlr8_split_native(efc_mk(68 * 128), 'mxfp4', 'down', 128)!
	assert sp.code_rows == 128 && sp.code_cols == 64
	assert sp.scale_rows == 128 && sp.scale_cols == 4
	sp = exlr8_split_native(efc_mk(68 * 256), 'mxfp4', 'up', 256)!
	assert sp.code_rows == 128 && sp.code_cols == 128
	assert sp.scale_rows == 128 && sp.scale_cols == 8
	sp = exlr8_split_native(efc_mk(68 * 256), 'mxfp4', 'down', 256)!
	assert sp.code_rows == 256 && sp.code_cols == 64
	assert sp.scale_rows == 256 && sp.scale_cols == 4
	sp = exlr8_split_native(efc_mk(16400), 'fp8b32', 'gate', 128)!
	assert sp.code_rows == 128 && sp.code_cols == 128
	assert sp.scale_rows == 4 && sp.scale_cols == 4
	assert sp.codes.len == 16384 && sp.scales.len == 16
	sp = exlr8_split_native(efc_mk(16400), 'fp8b32', 'down', 128)!
	assert sp.code_rows == 128 && sp.code_cols == 128
	assert sp.scale_rows == 4 && sp.scale_cols == 4
	sp = exlr8_split_native(efc_mk(32800), 'fp8b32', 'up', 256)!
	assert sp.code_rows == 128 && sp.code_cols == 256
	assert sp.scale_rows == 4 && sp.scale_cols == 8
	sp = exlr8_split_native(efc_mk(32800), 'fp8b32', 'down', 256)!
	assert sp.code_rows == 256 && sp.code_cols == 128
	assert sp.scale_rows == 8 && sp.scale_cols == 4

	mut split_bad := 0
	exlr8_split_native([], 'mxfp4', 'gate', 0) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128), 'mxfp4', 'gate', -128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128), 'mxfp4', 'gate', 64) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128), 'mxfp4', 'gate', 192) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128), 'mxfp4', 'x', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128), 'mxfp4', 'GATE', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128), 'unknown', 'gate', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128 - 1), 'mxfp4', 'gate', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(68 * 128 + 1), 'mxfp4', 'gate', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(16400 - 1), 'fp8b32', 'gate', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native(efc_mk(16400 + 1), 'fp8b32', 'down', 128) or { split_bad = split_bad + 1 }
	exlr8_split_native([], 'fp8b32', 'down', 128) or { split_bad = split_bad + 1 }
	assert split_bad == 12

	// decode_native_unit: mxfp4 nibbles/E8M0.
	mut mx_raw := efc_mk(68 * 128)
	for i in 0 .. 128 * 64 {
		mx_raw[i] = u8(0x22) // two +1.0 nibbles
	}
	for i in 0 .. 128 * 4 {
		mx_raw[128 * 64 + i] = u8(127) // scale 1.0
	}
	mut dec := exlr8_decode_native_unit(mx_raw, 'mxfp4', 'gate', 128)!
	assert dec.len == 128 * 128
	for v in dec {
		assert v == f32(1.0), 'mxfp4 identity ${v}'
	}
	// Low nibble -6.0, high nibble +1.0; scale 2.0 on the first 32-channel block.
	mx_raw[0] = u8(0x2f)
	mx_raw[128 * 64] = u8(128)
	dec = exlr8_decode_native_unit(mx_raw, 'mxfp4', 'gate', 128)!
	assert dec[0] == f32(-12.0), 'mxfp4 nibble/scale ${dec[0]}'
	assert dec[1] == f32(2.0)
	assert dec[31] == f32(2.0)
	assert dec[32] == f32(1.0)
	assert dec[128] == f32(1.0)
	// down orientation: rows=h, cols=128, same E2M1/E8M0 semantics.
	mut mx_down := efc_mk(68 * 128)
	for i in 0 .. 128 * 64 {
		mx_down[i] = u8(0x22)
	}
	for i in 0 .. 128 * 4 {
		mx_down[128 * 64 + i] = u8(127)
	}
	mx_down[0] = u8(0x2f)
	dec = exlr8_decode_native_unit(mx_down, 'mxfp4', 'down', 128)!
	assert dec.len == 128 * 128
	assert dec[0] == f32(-6.0) && dec[1] == f32(1.0)

	// decode_native_unit: fp8b32 E4M3/E8M0 + special encodings.
	mut fp_raw := efc_mk(16400)
	for i in 0 .. 128 * 128 {
		fp_raw[i] = u8(0x38) // 1.0
	}
	for i in 0 .. 16 {
		fp_raw[128 * 128 + i] = u8(127)
	}
	dec = exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 128)!
	assert dec.len == 128 * 128
	assert dec[0] == f32(1.0) && dec[16383] == f32(1.0)
	fp_raw[0] = u8(0x7e) // 448
	fp_raw[1] = u8(0x38) // 1.0
	fp_raw[2] = u8(0x01) // 2^-9
	fp_raw[3] = u8(0x80) // -0.0
	dec = exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 128)!
	assert dec[0] == f32(448.0)
	assert dec[1] == f32(1.0)
	assert dec[2] == f32(1.0 / 512.0)
	assert math.f32_bits(dec[3]) == u32(0x80000000), 'fp8b32 -0'
	// E4M3 0x7f / 0xff NaN codes must fail closed.
	fp_raw[1] = u8(0x7f)
	mut e4m3_nan_err := false
	exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 128) or { e4m3_nan_err = true }
	assert e4m3_nan_err, 'fp8b32 0x7f NaN code must be rejected'
	fp_raw[1] = u8(0xff)
	e4m3_nan_err = false
	exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 128) or { e4m3_nan_err = true }
	assert e4m3_nan_err, 'fp8b32 0xff NaN code must be rejected'
	fp_raw[1] = u8(0x38)
	// E8M0 128 is 2.0; E8M0 255 (0xff NaN scale) must fail closed.
	fp_raw[0] = u8(0x38)
	fp_raw[128 * 128] = u8(128)
	dec = exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 128)!
	assert dec[0] == f32(2.0)
	assert dec[32] == f32(1.0)
	fp_raw[128 * 128] = u8(255)
	mut e8m0_nan_err := false
	exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 128) or { e8m0_nan_err = true }
	assert e8m0_nan_err, 'e8m0 0xff scale must be rejected'
	// fp8b32 down orientation.
	mut fp_down := efc_mk(16400)
	for i in 0 .. 128 * 128 {
		fp_down[i] = u8(0x38)
	}
	for i in 0 .. 16 {
		fp_down[128 * 128 + i] = u8(127)
	}
	fp_down[0] = u8(0x7e)
	dec = exlr8_decode_native_unit(fp_down, 'fp8b32', 'down', 128)!
	assert dec.len == 128 * 128
	assert dec[0] == f32(448.0) && dec[1] == f32(1.0)

	mut dec_bad := 0
	exlr8_decode_native_unit([], 'mxfp4', 'gate', 128) or { dec_bad = dec_bad + 1 }
	exlr8_decode_native_unit(mx_raw[..mx_raw.len - 1], 'mxfp4', 'gate', 128) or { dec_bad = dec_bad + 1 }
	exlr8_decode_native_unit(fp_raw, 'fp8b32', 'gate', 64) or { dec_bad = dec_bad + 1 }
	exlr8_decode_native_unit(fp_raw, 'bad', 'gate', 128) or { dec_bad = dec_bad + 1 }
	exlr8_decode_native_unit(fp_raw, 'fp8b32', 'side', 128) or { dec_bad = dec_bad + 1 }
	assert dec_bad == 5
}

fn test_exlr8_decode_tiles_errors_and_shape() {
	// k4=4 mcg: 32 bytes per tile.
	mut raw := []u8{len: 32}
	for i in 0 .. 32 {
		raw[i] = u8((i * 37 + 11) & 0xff)
	}
	one := exlr8_decode_tiles(raw, 4, .mcg)!
	assert one.len == 256
	stream := exlr8_decode_tiles_stream(raw, 4, .mcg)!
	assert stream.len == 256
	// decode_tile applies the placement permutation.
	placed := exlr8_decode_tile(raw, 4, .mcg)!
	for j in 0 .. 256 {
		assert placed[exlr8_tile_perm_index(j)] == stream[j]
	}
	// Two identical tiles produce 512 values with both halves equal.
	mut two_raw := raw.clone()
	two_raw << raw
	two := exlr8_decode_tiles(two_raw, 4, .mcg)!
	assert two.len == 512
	for i in 0 .. 256 {
		assert two[i] == two[256 + i], 'tile repeat ${i}'
	}
	// Empty tile runs are malformed and must fail closed (matching GPU path).
	mut errs := 0
	exlr8_decode_tiles([]u8{}, 4, .mcg) or { errs = errs + 1 }
	exlr8_decode_tiles_stream([]u8{}, 4, .mcg) or { errs = errs + 1 }
	exlr8_decode_tile_stream([]u8{}, 4, .mcg) or { errs = errs + 1 }
	exlr8_tile_bits([]u8{}) or { errs = errs + 1 }
	assert errs == 4
	// Non-multiple / short / over-long tile runs.
	for bad_len in [1, 4, 16, 31, 33, 63, 65] {
		mut failed := false
		mut bad := []u8{len: bad_len}
		exlr8_decode_tiles(bad, 4, .mcg) or { failed = true }
		efc_expect_error(!failed, 'decode_tiles len ${bad_len}')
		mut failed2 := false
		exlr8_decode_tiles_stream(bad, 4, .mcg) or { failed2 = true }
		efc_expect_error(!failed2, 'decode_tiles_stream len ${bad_len}')
	}
	// Width validation runs before length checks.
	mut w_err := 0
	exlr8_decode_tiles(raw, 0, .mcg) or { w_err = w_err + 1 }
	exlr8_decode_tiles(raw, 2, .mcg) or { w_err = w_err + 1 }
	exlr8_decode_tiles(raw, 24, .mcg) or { w_err = w_err + 1 }
	exlr8_decode_tiles(raw, 2, .q7x) or { w_err = w_err + 1 }
	exlr8_decode_tiles_stream(raw, 16, .mcg) or { w_err = w_err + 1 }
	assert w_err == 5
	// Valid alternate codebooks at k4=4 (32 bytes per tile).
	assert exlr8_decode_tiles(raw, 4, .pmcgx)!.len == 256
	assert exlr8_decode_tiles(raw, 4, .pmul1x)!.len == 256
	assert exlr8_decode_tiles(raw, 4, .q7x)!.len == 256
	assert exlr8_decode_tiles(raw, 4, .mcg_f16)!.len == 256
	assert exlr8_decode_tiles(raw, 4, .pmcgx_f16)!.len == 256
	// tile_bytes == 8*k4 for all three state kinds.
	assert exlr8_tile_bytes(4) == 32
	assert exlr8_tile_bytes(24) == 192
	assert exlr8_tile_bytes(3) == 24

	// tiles_out_major: one 16x16 tile equals decode_tile.
	out16 := exlr8_tiles_out_major(raw, 4, 16, 16, .mcg)!
	assert out16.len == 256
	assert out16 == placed
	mut out_bad := 0
	exlr8_tiles_out_major(raw, 4, 0, 16, .mcg) or { out_bad = out_bad + 1 }
	exlr8_tiles_out_major(raw, 4, 16, 0, .mcg) or { out_bad = out_bad + 1 }
	exlr8_tiles_out_major(raw, 4, 15, 16, .mcg) or { out_bad = out_bad + 1 }
	exlr8_tiles_out_major(raw, 4, 16, 20, .mcg) or { out_bad = out_bad + 1 }
	exlr8_tiles_out_major(raw, 4, 32, 32, .mcg) or { out_bad = out_bad + 1 }
	exlr8_tiles_out_major([]u8{}, 4, 16, 16, .mcg) or { out_bad = out_bad + 1 }
	assert out_bad == 6
	// 2 tiles along cols: 16 rows x 32 cols.
	mut raw2 := raw.clone()
	raw2 << raw
	// each col-tile is 16 cols x 16 rows; rows=16, cols=32 -> 1*2 tiles.
	out32 := exlr8_tiles_out_major(raw2, 4, 16, 32, .mcg)!
	assert out32.len == 16 * 32
	for r in 0 .. 16 {
		for c in 0 .. 16 {
			assert out32[r * 32 + c] == placed[r * 16 + c]
			assert out32[r * 32 + 16 + c] == placed[r * 16 + c]
		}
	}
	// tiles_in_major: cols must be a positive multiple of 128; 64 tiles per block.
	mut block_raw := []u8{len: 64 * 32}
	for i in 0 .. block_raw.len {
		block_raw[i] = raw[i % 32]
	}
	in128 := exlr8_tiles_in_major(block_raw, 4, 128, .mcg)!
	assert in128.len == 128 * 128
	for r in 0 .. 16 {
		for c in 0 .. 16 {
			assert in128[r * 128 + c] == placed[r * 16 + c]
		}
	}
	mut in_bad := 0
	exlr8_tiles_in_major(block_raw, 4, 0, .mcg) or { in_bad = in_bad + 1 }
	exlr8_tiles_in_major(block_raw, 4, 64, .mcg) or { in_bad = in_bad + 1 }
	exlr8_tiles_in_major(block_raw, 4, 256, .mcg) or { in_bad = in_bad + 1 }
	exlr8_tiles_in_major(raw, 4, 128, .mcg) or { in_bad = in_bad + 1 }
	exlr8_tiles_in_major([]u8{}, 4, 128, .mcg) or { in_bad = in_bad + 1 }
	assert in_bad == 5
}

fn test_exlr8_codec_fuzz_negative() {
	// Deterministic fuzz: random short width strings never crash and either
	// parse to a positive k4 or fail closed.
	mut seed := u32(0x9e3779b9)
	alphabet := ['0', '1', '2', '5', '9', '.', '-', '+', ' ', 'x', ',']
	for _ in 0 .. 400 {
		seed = seed * u32(1664525) + u32(1013904223)
		n := int(seed % 9)
		mut s := ''
		mut st := seed
		for _ in 0 .. n {
			st = st * u32(1103515245) + u32(12345)
			s += alphabet[int((st >> 8) % u32(alphabet.len))]
		}
		k4 := exlr8_parse_width(s) or { 0 }
		if k4 != 0 {
			assert k4 > 0 && k4 <= 4096, 'fuzz width "${s}" -> ${k4}'
			assert exlr8_width_name(k4).len > 0
		}
	}
	// Random tile bit streams: ring_state stays within the width mask.
	mut rseed := u32(0x13579bdf)
	for _ in 0 .. 64 {
		rseed = rseed * u32(1664525) + u32(1013904223)
		nbits := 8 * (1 + int(rseed % 16))
		mut bits := []u8{len: nbits}
		for i in 0 .. nbits {
			bits[i] = u8((rseed >> u32(i % 16)) & 1)
		}
		width := 1 + int((rseed >> 5) % 32)
		end := int(rseed % u32(nbits * 3)) - nbits
		v := exlr8_ring_state(bits, end, width)!
		if width < 32 {
			assert v < (u32(1) << u32(width)), 'ring value exceeds width ${width}'
		}
	}
	// Random raw lengths for decode_tiles fail closed except exact multiples.
	for cb in [Exlr8Codebook.mcg, .pmcgx, .q7x] {
		for len in 0 .. 100 {
			mut raw := []u8{len: len}
			for i in 0 .. len {
				raw[i] = u8((i * 53 + 17) & 0xff)
			}
			mut ok := false
			if len > 0 && len % 32 == 0 {
				vals := exlr8_decode_tiles(raw, 4, cb) or { panic(err) }
				assert vals.len == (len / 32) * 256
				ok = true
			}
			if !ok {
				mut failed := false
				exlr8_decode_tiles(raw, 4, cb) or { failed = true }
				efc_expect_error(!failed, 'decode_tiles cb=${cb} len=${len}')
			}
		}
	}
}

// Independent checks for codebook f16 classification and E2M1 nibble table.
fn test_exlr8_codebook_is_f16_and_e2m1_table_edges() {
	assert exlr8_codebook_is_f16(.mcg_f16)
	assert exlr8_codebook_is_f16(.mul1_f16)
	assert exlr8_codebook_is_f16(.pmcgx_f16)
	assert exlr8_codebook_is_f16(.pmul1x_f16)
	assert !exlr8_codebook_is_f16(.mcg)
	assert !exlr8_codebook_is_f16(.mul1)
	assert !exlr8_codebook_is_f16(.pmcgx)
	assert !exlr8_codebook_is_f16(.pmul1x)
	assert !exlr8_codebook_is_f16(.q7x)
	want := [f32(0.0), 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
	for nib in 0 .. 16 {
		mag := if (nib & 8) != 0 { -want[nib & 7] } else { want[nib & 7] }
		got := exlr8_e2m1_to_f32(u8(nib))
		assert math.f32_bits(got) == math.f32_bits(mag),
			'e2m1[${nib}] got 0x${math.f32_bits(got):08x} want 0x${math.f32_bits(mag):08x}'
	}
}

fn test_exlr8_manifest_from_safetensors_and_bundled_slices_guards() {
	req := Exlr8Requires{
		mixing: 'none'
	}
	ok_cases := [
		Exlr8Manifest{
			path:             'a.json'
			format:           exlr8_manifest_v2_format
			from_safetensors: false
			bundled_slices:   false
		},
		Exlr8Manifest{
			path:             'b.json'
			format:           exlr8_manifest_v4_format
			requires:         req
			from_safetensors: false
			bundled_slices:   false
		},
		Exlr8Manifest{
			path:             'c.safetensors'
			format:           exlr8_manifest_v4_format
			requires:         req
			from_safetensors: true
			bundled_slices:   false
		},
		Exlr8Manifest{
			path:             'd.safetensors'
			format:           exlr8_manifest_v4_format
			requires:         req
			from_safetensors: true
			bundled_slices:   true
		},
	]
	for m in ok_cases {
		exlr8_manifest_validate_requires(&m) or { panic('expected ok for ${m.path}: ${err}') }
	}
	bad_cases := [
		Exlr8Manifest{
			path:             'bad_bundle.json'
			format:           exlr8_manifest_v4_format
			requires:         req
			from_safetensors: false
			bundled_slices:   true
		},
		Exlr8Manifest{
			path:             'bad_v2.safetensors'
			format:           exlr8_manifest_v2_format
			from_safetensors: true
			bundled_slices:   false
		},
		Exlr8Manifest{
			path:             'bad_v2_bundle.safetensors'
			format:           exlr8_manifest_v2_format
			from_safetensors: true
			bundled_slices:   true
		},
	]
	for m in bad_cases {
		mut failed := false
		exlr8_manifest_validate_requires(&m) or { failed = true }
		assert failed, 'expected validation failure for ${m.path}'
	}
}

fn test_exlr8_expert_block_stats_validation_edges() {
	empty_b := Exlr8ExpertBlock{
		entries: 2
	}
	exlr8_validate_expert_block_stats(&empty_b, 't.safetensors', 3) or { panic(err) }

	good_b := Exlr8ExpertBlock{
		entries:        2
		err_gate:       [f32(0.0), 0.1, 0.2, 0.3, 0.4, 0.5]
		err_up:         [f32(0.0), 0.01, 0.02, 0.03, 0.04, 0.05]
		err_down:       [f32(0.0), 0.25]
		heldout_tokens: [i32(0), 128]
	}
	exlr8_validate_expert_block_stats(&good_b, 't.safetensors', 3) or { panic(err) }

	bad_blocks := [
		Exlr8ExpertBlock{
			entries:  2
			err_gate: [f32(0.1), 0.2]
		},
		Exlr8ExpertBlock{
			entries: 2
			err_up:  [f32(0.1)]
		},
		Exlr8ExpertBlock{
			entries:  2
			err_down: [f32(0.1)]
		},
		Exlr8ExpertBlock{
			entries:        2
			heldout_tokens: [i32(1)]
		},
		Exlr8ExpertBlock{
			entries:  2
			err_gate: [f32(-0.01), 0.0, 0.0, 0.0, 0.0, 0.0]
		},
		Exlr8ExpertBlock{
			entries:  2
			err_gate: [f32(math.nan()), 0.0, 0.0, 0.0, 0.0, 0.0]
		},
		Exlr8ExpertBlock{
			entries:  2
			err_gate: [f32(math.inf(1)), 0.0, 0.0, 0.0, 0.0, 0.0]
		},
		Exlr8ExpertBlock{
			entries: 2
			err_up:  [f32(0.0), 0.0, 0.0, 0.0, 0.0, -1.0]
		},
		Exlr8ExpertBlock{
			entries:  2
			err_down: [f32(0.0), -0.5]
		},
		Exlr8ExpertBlock{
			entries:        2
			heldout_tokens: [i32(10), -1]
		},
	]
	for i, bb in bad_blocks {
		mut failed := false
		exlr8_validate_expert_block_stats(&bb, 't.safetensors', 3) or { failed = true }
		assert failed, 'expected expert stats failure for bad_blocks[${i}]'
	}
}
