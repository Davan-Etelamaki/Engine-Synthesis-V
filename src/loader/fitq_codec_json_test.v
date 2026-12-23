// FITQ codec helper and strict JSON reader unit/negative/fuzz tests.
// Scope: fitq_codec.v (code specs, exact dtype decode, fp8/f16/bf16 helpers,
// sign bits, packed weights) and fitq_json.v (strict parser, u64/i64
// conversion, obj_get bounds, duplicate keys, overflow, malformed input).
// Targets: V 0.5.3 module loader; pure compute over caller-supplied bytes.
// Invariants: malformed dtypes/lengths/JSON fail closed; integer overflow and
// OOB object indices are rejected; parsing untrusted text never panics.
module loader

import math

fn fq_expect_error(ok bool, label string) {
	assert !ok, '${label}: expected fail-closed error but operation succeeded'
}

fn fq_bytes(vals []int) []u8 {
	mut out := []u8{cap: vals.len}
	for v in vals {
		out << u8(v)
	}
	return out
}

fn fq_u64_accepts(text string) bool {
	d := fitq_json_parse(text) or { return false }
	_ := fitq_json_u64(d.node(d.root)) or { return false }
	return true
}

fn fq_i64_accepts(text string) bool {
	d := fitq_json_parse(text) or { return false }
	_ := fitq_json_i64(d.node(d.root)) or { return false }
	return true
}

fn fq_json_rejects(text string) bool {
	fitq_json_parse(text) or { return true }
	return false
}

struct FqDtypeLen {
	dtype string
	n     int
}

fn fq_obj_absent(d &FitqJsonDoc, idx int, key string) bool {
	if _ := d.obj_get(idx, key) {
		return false
	}
	return true
}

fn test_fitq_code_spec_helpers() {
	codes := [
		FitqCode.t2,
		FitqCode.t2p5,
		FitqCode.t3,
		FitqCode.t3p5,
		FitqCode.t4,
		FitqCode.t5,
		FitqCode.t6,
	]
	names := ['t2', 't2p5', 't3', 't3p5', 't4', 't5', 't6']
	ks := [8, 10, 12, 14, 16, 20, 24]
	ws := [16, 20, 24, 28, 32, 40, 48]
	centres := [32347.0 / 256.0, 32347.0 / 256.0, 32347.0 / 256.0, 21.0, 28.5,
		114.5, 112.5]
	for i, code in codes {
		spec := fitq_code_spec(code)
		assert fitq_code_name(code) == names[i], 'code_name ${code}'
		assert spec.name == names[i]
		assert spec.v == 4, 'code ${names[i]} v'
		assert fitq_code_ks(code) == ks[i], 'ks ${names[i]}'
		assert fitq_code_w(code) == ws[i], 'w ${names[i]}'
		assert spec.ks == ks[i]
		assert spec.w == ws[i]
		assert fitq_code_centre(code) == centres[i], 'centre ${names[i]} = ${fitq_code_centre(code)}'
		assert fitq_code_from_name(names[i])! == code
	}
	mut unknown_code := false
	fitq_code_from_name('t7') or { unknown_code = true }
	fq_expect_error(!unknown_code, 'code from name t7')
	mut empty_code := false
	fitq_code_from_name('') or { empty_code = true }
	fq_expect_error(!empty_code, 'code from name empty')
	// t3p5/t4/t5/t6 carry explicit coarse/fine layout fields.
	assert fitq_code_spec(.t3p5).is_q2
	assert fitq_code_spec(.t3p5).f_bits == 2
	assert fitq_code_spec(.t3p5).ks_c == 6
	assert fitq_code_spec(.t3p5).sc == 1
	assert fitq_code_spec(.t3p5).delta == 4
	assert fitq_code_spec(.t4).f_bits == 2
	assert fitq_code_spec(.t4).delta == 4
	assert fitq_code_spec(.t5).f_bits == 3
	assert fitq_code_spec(.t5).sc == 4
	assert fitq_code_spec(.t5).delta == 7
	assert fitq_code_spec(.t6).f_bits == 4
	assert fitq_code_spec(.t6).sc == 4
	assert fitq_code_spec(.t6).delta == 3
	// kind names round-trip.
	kinds := [FitqKind.packed, FitqKind.plain8, FitqKind.int8row, FitqKind.packedrow,
		FitqKind.exact, FitqKind.signs]
	kind_names := ['packed', 'plain8', 'int8row', 'packedrow', 'exact', 'signs']
	for i, k in kinds {
		assert fitq_kind_name(k) == kind_names[i]
		assert fitq_kind_from_name(kind_names[i])! == k
	}
	mut unknown_kind := false
	fitq_kind_from_name('dense') or { unknown_kind = true }
	fq_expect_error(!unknown_kind, 'kind from name dense')
	// u8_to_weight: fl32(fl32(scale) * fl32(u - 128)).
	assert fitq_u8_to_weight(u8(128), f32(1.0)) == f32(0.0)
	assert fitq_u8_to_weight(u8(0), f32(1.0)) == f32(-128.0)
	assert fitq_u8_to_weight(u8(255), f32(1.0)) == f32(127.0)
	assert fitq_u8_to_weight(u8(129), f32(1.0)) == f32(1.0)
	assert fitq_u8_to_weight(u8(0), f32(-0.5)) == f32(64.0)
	assert fitq_u8_to_weight(u8(255), f32(0.0)) == f32(0.0)
	mut neg_zero_bits := math.f32_bits(fitq_u8_to_weight(u8(128), f32(-1.0)))
	assert neg_zero_bits == u32(0x80000000)
}

fn test_fitq_exact_to_f32_all_dtypes_and_errors() {
	// BOOL / U8 / I8.
	assert fitq_exact_to_f32('BOOL', fq_bytes([0, 1, 255]))! == [f32(0.0), f32(1.0), f32(255.0)]
	assert fitq_exact_to_f32('U8', fq_bytes([0, 1, 128, 255]))! == [f32(0.0), f32(1.0), f32(128.0),
		f32(255.0)]
	assert fitq_exact_to_f32('I8', fq_bytes([0x80, 0xff, 0x00, 0x7f]))! == [f32(-128.0),
		f32(-1.0), f32(0.0), f32(127.0)]
	// F8_E4M3: 1.0, 448, 2^-9, NaN, -0.0.
	e4 := fitq_exact_to_f32('F8_E4M3', fq_bytes([0x38, 0x7e, 0x01, 0xff, 0x80]))!
	assert e4.len == 5
	assert e4[0] == f32(1.0)
	assert e4[1] == f32(448.0)
	assert e4[2] == f32(1.0 / 512.0)
	assert math.is_nan(f64(e4[3]))
	assert math.f32_bits(e4[4]) == u32(0x80000000)
	// F8_E5M2: 1.0, +inf, -inf, NaN, 2^-16, -0.0.
	e5 := fitq_exact_to_f32('F8_E5M2', fq_bytes([0x3c, 0x7c, 0xfc, 0x7d, 0x01, 0x80]))!
	assert e5.len == 6
	assert e5[0] == f32(1.0)
	assert math.is_inf(f64(e5[1]), 1)
	assert math.is_inf(f64(e5[2]), -1)
	assert math.is_nan(f64(e5[3]))
	assert e5[4] == f32(1.0 / 65536.0)
	assert math.f32_bits(e5[5]) == u32(0x80000000)
	// F16: 1.0, -1.0, 2^-24, +inf, -inf, NaN, -0.0.
	f16 := fitq_exact_to_f32('F16', fq_bytes([0x00, 0x3c, 0x00, 0xbc, 0x01, 0x00, 0x00, 0x7c,
		0x00, 0xfc, 0x01, 0x7e, 0x00, 0x80]))!
	assert f16.len == 7
	assert f16[0] == f32(1.0)
	assert f16[1] == f32(-1.0)
	assert f16[2] == f32(1.0 / 16777216.0)
	assert math.is_inf(f64(f16[3]), 1)
	assert math.is_inf(f64(f16[4]), -1)
	assert math.is_nan(f64(f16[5]))
	assert math.f32_bits(f16[6]) == u32(0x80000000)
	// BF16: 1.0, -2.0, +inf, -inf, NaN.
	bf := fitq_exact_to_f32('BF16', fq_bytes([0x80, 0x3f, 0x00, 0xc0, 0x80, 0x7f, 0x80, 0xff,
		0xc0, 0x7f]))!
	assert bf.len == 5
	assert bf[0] == f32(1.0)
	assert bf[1] == f32(-2.0)
	assert math.is_inf(f64(bf[2]), 1)
	assert math.is_inf(f64(bf[3]), -1)
	assert math.is_nan(f64(bf[4]))
	// U16 / I16.
	assert fitq_exact_to_f32('U16', fq_bytes([0xff, 0xff, 0x00, 0x00]))! == [f32(65535.0),
		f32(0.0)]
	assert fitq_exact_to_f32('I16', fq_bytes([0x00, 0x80, 0xff, 0x7f]))! == [f32(-32768.0),
		f32(32767.0)]
	// F32.
	f32v := fitq_exact_to_f32('F32', fq_bytes([0x00, 0x00, 0x80, 0x3f, 0x00, 0x00, 0x00, 0x80]))!
	assert f32v.len == 2
	assert f32v[0] == f32(1.0)
	assert math.f32_bits(f32v[1]) == u32(0x80000000)
	// U32 / I32.
	u32v := fitq_exact_to_f32('U32', fq_bytes([0xff, 0xff, 0xff, 0xff]))!
	assert u32v[0] == f32(u32(0xffffffff))
	i32v := fitq_exact_to_f32('I32', fq_bytes([0x00, 0x00, 0x00, 0x80]))!
	assert i32v[0] == f32(-2147483648)
	// F64 (-0.25) / U64 (max) / I64 (-2).
	f64v := fitq_exact_to_f32('F64', fq_bytes([0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0xd0, 0xbf]))!
	assert f64v[0] == f32(-0.25)
	u64v := fitq_exact_to_f32('U64', fq_bytes([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]))!
	assert u64v[0] == f32(u64(0xffffffffffffffff))
	i64v := fitq_exact_to_f32('I64', fq_bytes([0xfe, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff]))!
	assert i64v[0] == f32(-2.0)
	// Empty raw decodes to empty output for every dtype.
	for dtype in ['BOOL', 'U8', 'I8', 'F8_E4M3', 'F8_E5M2', 'F16', 'BF16', 'U16', 'I16', 'F32',
		'U32', 'I32', 'F64', 'U64', 'I64'] {
		assert fitq_exact_to_f32(dtype, []u8{})!.len == 0, 'empty ${dtype}'
	}
	// Unknown dtype rejects.
	mut unk := false
	fitq_exact_to_f32('F128', []u8{}) or { unk = true }
	fq_expect_error(!unk, 'exact F128')
	// Malformed raw lengths must fail closed (item size multiple).
	mut bad_len := 0
	for cl in [FqDtypeLen{'F16', 1}, FqDtypeLen{'F16', 3}, FqDtypeLen{'BF16', 1},
		FqDtypeLen{'U16', 1}, FqDtypeLen{'I16', 1}, FqDtypeLen{'F32', 1},
		FqDtypeLen{'F32', 2}, FqDtypeLen{'F32', 3}, FqDtypeLen{'F32', 5},
		FqDtypeLen{'U32', 3}, FqDtypeLen{'I32', 3}, FqDtypeLen{'F64', 4},
		FqDtypeLen{'F64', 7}, FqDtypeLen{'U64', 7}, FqDtypeLen{'I64', 7}] {
		raw := []u8{len: cl.n}
		mut failed := false
		fitq_exact_to_f32(cl.dtype, raw) or { failed = true }
		if failed {
			bad_len++
		}
	}
	assert bad_len == 15
}

fn test_fitq_sign_bits_and_fp16_helpers() {
	// sign_bits bit order: bit i mod 32 of little-endian u32 word i/32.
	assert fitq_sign_bits([]u8{}, 0)!.len == 0
	assert fitq_sign_bits(fq_bytes([0x05, 0x00, 0x00, 0x00]), 3)! == [u8(1), u8(0), u8(1)]
	bits33 := fitq_sign_bits(fq_bytes([0x05, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00]), 33)!
	assert bits33.len == 33
	assert bits33[0] == 1 && bits33[1] == 0 && bits33[2] == 1 && bits33[3] == 0
	assert bits33[31] == 0 && bits33[32] == 1
	all_ones := []u8{len: 8, init: u8(0xff)}
	ones := fitq_sign_bits(all_ones, 64)!
	assert ones.len == 64
	for b in ones {
		assert b == 1
	}
	mut sign_bad := 0
	fitq_sign_bits([], -1) or { sign_bad = sign_bad + 1 }
	fitq_sign_bits(fq_bytes([0x01, 0x00, 0x00, 0x00]), 33) or { sign_bad = sign_bad + 1 }
	fitq_sign_bits(fq_bytes([0x01, 0x00, 0x00, 0x00]), 0) or { sign_bad = sign_bad + 1 }
	fitq_sign_bits([], 1) or { sign_bad = sign_bad + 1 }
	fitq_sign_bits(fq_bytes([0x01, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00]), 65) or {
		sign_bad = sign_bad + 1
	}
	assert sign_bad == 5
	// f16 round-trip edges around the codec helpers.
	assert fitq_f16_to_f32(u16(0x0000)) == f32(0.0)
	assert math.f32_bits(fitq_f16_to_f32(u16(0x8000))) == u32(0x80000000)
	assert fitq_f16_to_f32(u16(0x3c00)) == f32(1.0)
	assert fitq_f16_to_f32(u16(0x0001)) == f32(1.0 / 16777216.0)
	assert math.is_inf(f64(fitq_f16_to_f32(u16(0x7c00))), 1)
	assert math.is_nan(f64(fitq_f16_to_f32(u16(0x7e00))))
	assert fitq_f32_to_f16_bits(f32(1.0)) == u16(0x3c00)
	assert fitq_f32_to_f16_bits(f32(-1.0)) == u16(0xbc00)
	assert fitq_f32_to_f16_bits(f32(1.0 / 16777216.0)) == u16(0x0001)
	assert fitq_f32_to_f16_bits(math.f32_from_bits(u32(0x7f800000))) == u16(0x7c00)
	assert fitq_f32_to_f16_bits(math.f32_from_bits(u32(0x7fc00000))) == u16(0x7e00)
	// A value between 0 and half the smallest subnormal rounds to zero; ties-to-even.
	assert fitq_f32_to_f16_bits(f32(1.0 / 33554432.0)) == u16(0x0000)
	assert fitq_f32_to_f16_bits(f32(3.0 / 33554432.0)) == u16(0x0002)
}

fn test_fitq_json_u64_obj_get_edges() {
	// fitq_json_u64 accepts non-negative integers in range.
	assert fq_u64_accepts('0')
	assert fq_u64_accepts('1')
	assert fq_u64_accepts('42')
	assert fq_u64_accepts('18446744073709551615')
	assert fitq_json_u64(fitq_json_parse('18446744073709551615')!.node(
		fitq_json_parse('18446744073709551615')!.root))! == u64(0xffffffffffffffff)
	assert fitq_json_u64(fitq_json_parse('0')!.node(fitq_json_parse('0')!.root))! == u64(0)
	// Overflow and negative values reject.
	for bad in ['-1', '-0', '18446744073709551616', '18446744073709551617',
		'999999999999999999999999999999999999999999', '1.5', '1e3', 'true', 'false', 'null',
		'"1"', '[]', '[1]', '{}', '{"a":1}', '01', '+1', ' 1', '1 '] {
		assert !fq_u64_accepts(bad), 'u64 must reject "${bad}"'
	}
	// fitq_json_i64 accepts negative and boundary values, rejects overflow.
	for bad in ['9223372036854775808', '-9223372036854775809', '99999999999999999999',
		'-99999999999999999999', '1.5', 'true', '"1"', 'null'] {
		assert !fq_i64_accepts(bad), 'i64 must reject "${bad}"'
	}
	for good in ['-9223372036854775808', '9223372036854775807', '-0', '-1', '0'] {
		assert fq_i64_accepts(good), 'i64 must accept "${good}"'
	}
	dneg := fitq_json_parse('-0')!
	assert fitq_json_i64(dneg.node(dneg.root))! == i64(0)
	dmin := fitq_json_parse('-9223372036854775808')!
	assert fitq_json_i64(dmin.node(dmin.root))! == i64(-9223372036854775807 - 1)

	// obj_get: nested lookups, missing keys, wrong kinds, OOB indices.
	doc := fitq_json_parse('{"a":1,"b":2,"c":{"d":3},"arr":[1,2]}')!
	assert doc.root >= 0 && doc.root < doc.nodes.len
	ia := doc.obj_get(doc.root, 'a') or { panic('missing a') }
	na := doc.node(ia)
	assert na.kind == .intv
	assert fitq_json_u64(na)! == 1
	ib := doc.obj_get(doc.root, 'b') or { panic('missing b') }
	assert fitq_json_u64(doc.node(ib))! == 2
	assert fq_obj_absent(&doc, doc.root, 'missing')
	assert fq_obj_absent(&doc, doc.root, 'A')
	assert fq_obj_absent(&doc, doc.root, '')
	ic := doc.obj_get(doc.root, 'c') or { panic('missing c') }
	assert doc.node(ic).kind == .objv
	id := doc.obj_get(ic, 'd') or { panic('missing d') }
	assert fitq_json_u64(doc.node(id))! == 3
	iarr := doc.obj_get(doc.root, 'arr') or { panic('missing arr') }
	assert doc.node(iarr).kind == .arrv
	// OOB object indices must return none, never panic.
	assert fq_obj_absent(&doc, -1, 'a')
	assert fq_obj_absent(&doc, -1000, 'a')
	assert fq_obj_absent(&doc, doc.nodes.len, 'a')
	assert fq_obj_absent(&doc, doc.nodes.len + 50, 'a')
	assert fq_obj_absent(&doc, 1 << 30, 'a')
	// obj_get on non-object nodes returns none.
	darr := fitq_json_parse('[1,2]')!
	assert fq_obj_absent(&darr, darr.root, '0')
	dint := fitq_json_parse('1')!
	assert fq_obj_absent(&dint, dint.root, 'x')
	dstr := fitq_json_parse('"x"')!
	assert fq_obj_absent(&dstr, dstr.root, 'x')
	// Node spans cover the original text.
	assert na.start == 5 && na.end == 6
}

fn test_fitq_json_fuzz_and_negative() {
	// Malformed documents rejected fail-closed.
	bad_docs := ['', ' ', '\t', '{} ', ' {}', '{"a":1,}', '{"a":1 "b":2}', '{"a":1}{}',
		'{"a":1,"a":2}', '{"a":1,"b":{"a":2,"a":3}}', '01', '-', '1.', '1e', '1e+', '1e-',
		'1.2.3', '"unterminated', '"\\x"', '"\\u12"', '"\\uD800"', '"\\uDC00"',
		'"\\uD800\\u0041"', 'truex', 'nul', 'tru', 'fals', '{"a":+1}', '[1,]', '{"a":1',
		'[1', '[', '{', '}', ']', '{"a"}', '{"a":}', '[,]', '{"a":1,,"b":2}', '"a\nb"',
		'{"a":1,"b":2,}']
	for text in bad_docs {
		mut rejected := false
		fitq_json_parse(text) or { rejected = true }
		fq_expect_error(!rejected, 'json must reject "${text}"')
	}
	// Non-printable / non-ASCII bytes rejected at the byte scan.
	for raw in [fq_bytes([0x22, 0x01, 0x22]), fq_bytes([0x22, 0x7f, 0x22]),
		fq_bytes([0x22, 0xc3, 0xa9, 0x22])] {
		mut rejected := false
		fitq_json_parse(raw.bytestr()) or { rejected = true }
		fq_expect_error(!rejected, 'json non-printable bytes')
	}
	// Valid edge documents accepted.
	good_docs := ['{}', '[]', 'null', 'true', 'false', '0', '-0', '1e3', '1.5', '"x"',
		'{"":1}', '{"a":1,"b":[1,2,3],"c":{"d":null}}', '[[]]', '[[[]]]']
	for text in good_docs {
		mut accepted := false
		if _ := fitq_json_parse(text) {
			accepted = true
		}
		assert accepted, 'json must accept "${text}"'
	}
	// String escapes decode to UTF-8 / control bytes.
	de := fitq_json_parse('"a\\\"b\\\\c\\/d\\b\\f\\n\\r\\t"')!
	s := de.node(de.root).s
	assert s.bytes() == fq_bytes([0x61, 0x22, 0x62, 0x5c, 0x63, 0x2f, 0x64, 0x08, 0x0c, 0x0a, 0x0d,
		0x09])
	du := fitq_json_parse('"\\u0041\\u00e9\\u20ac\\uD83D\\uDE00"')!
	assert du.node(du.root).s.bytes() == fq_bytes([0x41, 0xc3, 0xa9, 0xe2, 0x82, 0xac, 0xf0, 0x9f,
		0x98, 0x80])
	// Depth > 256 rejects.
	mut deep := ''
	for _ in 0 .. 300 {
		deep += '['
	}
	for _ in 0 .. 300 {
		deep += ']'
	}
	mut deep_rejected := false
	fitq_json_parse(deep) or { deep_rejected = true }
	fq_expect_error(!deep_rejected, 'json depth > 256')

	// Deterministic fuzz over an adversarial ASCII alphabet: parser and integer
	// converters must never panic.
	alphabet := ['{', '}', '[', ']', '"', ':', ',', '-', '+', '.', '0', '1', '9', 'e', 'E',
		't', 'r', 'u', 'f', 'n', 'a', 'l', 's', '\\', '/', ' ', 'x']
	mut seed := u32(0x2468ace1)
	for _ in 0 .. 800 {
		seed = seed * u32(1664525) + u32(1013904223)
		n := int(seed % 24)
		mut text := ''
		mut st := seed
		for _ in 0 .. n {
			st = st * u32(1103515245) + u32(12345)
			text += alphabet[int((st >> 8) % u32(alphabet.len))]
		}
		doc := fitq_json_parse(text) or { continue }
		assert doc.nodes.len > 0
		assert doc.root >= 0 && doc.root < doc.nodes.len
		root := doc.node(doc.root)
		_ = fitq_json_u64(root) or { u64(0) }
		_ = fitq_json_i64(root) or { i64(0) }
		_ = doc.obj_get(-1, 'a')
		_ = doc.obj_get(doc.nodes.len, 'a')
	}
	// Fuzz integer strings around the u64/i64 boundaries.
	for digits in 1 .. 32 {
		mut digs := ''
		for i in 0 .. digits {
			digs += if i == 0 { '9' } else { '0' }
		}
		accepted := fq_u64_accepts(digs)
		assert accepted == (digits <= 19), 'u64 digit length ${digits}'
	}
}
