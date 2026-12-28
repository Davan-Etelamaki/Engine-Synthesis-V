module main

import os
import math
import strconv

// cos_similarity.v — R-5 numeric-parity acceptance tool (BA, 2026-12-09).
// Paired vector/tensor dumps -> per-row cosine similarity, threshold gating.
// Discipline: non-finite input words COUNT and FORCE FAIL (boot-#5 lesson:
// never NaN-silence); empty payload = FAIL (empty-taps guard); rc = number of
// failing pairs (0 clean), 2 usage/malformed, 1 selftest-red.

struct VecResult {
	mut:
	name      string
	rows      int
	min_cos   f64
	sum_cos   f64
	good_rows int // finite rows counted in min/mean
	below     int // finite rows with cos < threshold
	bad       int // rows with non-finite element on either side
	pass      bool
	cos_eq    bool
}

@[noreturn]
fn die(msg string) {
	eprintln('cos_similarity: ERROR: ${msg}')
	exit(2)
}

@[inline] fn h16_to_f64(h u16) f64 {
	sign := f64((h >> 15) & 1)
	exp := u16((h >> 10) & 0x1F)
	mant := u16(h & 0x3FF)
	s := 1.0 - 2.0 * sign
	if exp == 31 {
		if mant == 0 {
			return s * math.inf(1)
		}
		return math.nan()
	}
	if exp == 0 {
		return s * f64(mant) * 5.960464477539063e-8 // 2^-24
	}
	return s * (1.0 + f64(mant) / 1024.0) * pow2i(int(exp) - 15)
}

@[inline] fn f32_to_f64(b u32) f64 {
	sign := f64((b >> 31) & 1)
	exp := u32((b >> 23) & 0xFF)
	mant := b & 0x7FFFFF
	s := 1.0 - 2.0 * sign
	if exp == 255 {
		if mant == 0 {
			return s * math.inf(1)
		}
		return math.nan()
	}
	if exp == 0 {
		return s * f64(mant) * 1.1754943508222875e-38 // 2^-126
	}
	return s * (1.0 + f64(mant) / 8388608.0) * pow2i(int(exp) - 127)
}

fn pow2i(e int) f64 {
	// exact power of two for |e| within f64 normal range; simple and portable
	mut r := 1.0
	mut ee := e
	for ee > 0 {
		r *= 2.0
		ee--
	}
	for ee < 0 {
		r /= 2.0
		ee++
	}
	return r
}

fn decode_words(bb []u8, dtype string) []f64 {
	if dtype == 'f16' {
		if bb.len % 2 != 0 {
			die('file size ${bb.len} not divisible by 2 for dtype f16')
		}
		n := bb.len / 2
		mut o := []f64{len: n}
		mut i := 0
		for i < n {
			w := u16(bb[2 * i]) | u16(bb[2 * i + 1]) << 8 // little-endian
			o[i] = h16_to_f64(w)
			i++
		}
		return o
	} else if dtype == 'f32' {
		if bb.len % 4 != 0 {
			die('file size ${bb.len} not divisible by 4 for dtype f32')
		}
		n := bb.len / 4
		mut o := []f64{len: n}
		mut i := 0
		for i < n {
			w := u32(bb[4 * i]) | u32(bb[4 * i + 1]) << 8 | u32(bb[4 * i + 2]) << 16 | u32(bb[4 * i + 3]) << 24
			o[i] = f32_to_f64(w)
			i++
		}
		return o
	}
	die('unknown dtype `${dtype}` (f16|f32)')
	return []f64{}
}

fn row_stats(ref []f64, cand []f64, dim int, thr f64, name string) VecResult {
	if ref.len != cand.len {
		die('pair `${name}` length mismatch: ref=${ref.len} cand=${cand.len} words')
	}
	if dim <= 0 || ref.len % dim != 0 {
		die('pair `${name}`: ${ref.len} words not divisible by dim=${dim}')
	}
	mut res := VecResult{
		name: name
	}
	res.min_cos = 2.0
	res.sum_cos = 0.0
	nrows := ref.len / dim
	mut r := 0
	for r < nrows {
		mut dot := 0.0
		mut nr := 0.0
		mut nc := 0.0
		mut nonfinite := false
		mut j := 0
		for j < dim {
			a := ref[r * dim + j]
			b := cand[r * dim + j]
			if !math.is_finite(a) || !math.is_finite(b) {
				nonfinite = true
			}
			dot += a * b
			nr += a * a
			nc += b * b
			j++
		}
		if nonfinite {
			res.bad++
			r++
			continue
		}
		mut cs := 0.0
		if nr == 0.0 && nc == 0.0 {
			cs = 1.0 // both-zero vectors defined equal
		} else if nr == 0.0 || nc == 0.0 {
			cs = 0.0
		} else {
			cs = dot / (math.sqrt(nr) * math.sqrt(nc))
		}
		if cs < res.min_cos {
			res.min_cos = cs
		}
		res.sum_cos += cs
		res.good_rows++
		if cs < thr {
			res.below++
		}
		r++
	}
	res.rows = nrows
	if res.rows == 0 {
		res.pass = false // empty-taps guard
	} else {
		res.pass = res.bad == 0 && res.below == 0
	}
	return res
}

fn emit(res VecResult, thr f64) {
	mean := if res.good_rows > 0 { res.sum_cos / f64(res.good_rows) } else { math.nan() }
	min := if res.good_rows > 0 { res.min_cos } else { math.nan() }
	v := if res.pass { 'PASS' } else { 'FAIL' }
	println('${res.name}\trows=${res.rows}\tmin_cos=${f64_str(min)}\tmean_cos=${f64_str(mean)}\tbelow=${res.below}\tbad=${res.bad}\tthr=${f64_str(thr)}\t${v}')
}

fn f64_str(x f64) string {
	if math.is_nan(x) {
		return 'nan'
	}
	if math.is_inf(x, 1) {
		return 'inf'
	}
	if math.is_inf(x, -1) {
		return '-inf'
	}
	return strconv.f64_to_str(x, 6)
}

fn list_files(root string) []string {
	mut out := []string{}
	walk := root // non-recursive: dump dirs are flat
	mut names := os.ls(walk) or { die('cannot list `${walk}`: ${err}') }
	names.sort()
	for n in names {
		p := os.join_path(walk, n)
		if os.exists(p) && !os.is_dir(p) {
			out << p
		}
	}
	return out
}

fn pair_run(ref_root string, cand_root string, dim int, thr f64, dtype string) int {
	mut fail_count := 0
	ref_is_dir := os.is_dir(ref_root)
	cand_is_dir := os.is_dir(cand_root)
	if ref_is_dir != cand_is_dir {
		die('ref/cand must be both files or both dirs')
	}
	if !ref_is_dir {
		// single pair
		rb := os.read_bytes(ref_root) or { die('read `${ref_root}`: ${err}') }
		cb := os.read_bytes(cand_root) or { die('read `${cand_root}`: ${err}') }
		res := row_stats(decode_words(rb, dtype), decode_words(cb, dtype), dim, thr, os.base(ref_root))
		emit(res, thr)
		if !res.pass {
			fail_count++
		}
		return fail_count
	}
	rf := list_files(ref_root)
	cf := list_files(cand_root)
	if rf.len != cf.len {
		die('dir pair count mismatch: ref=${rf.len} cand=${cf.len}')
	}
	mut i := 0
	for i < rf.len {
		rname := os.base(rf[i])
		cname := os.base(cf[i])
		if rname != cname {
			die('dir pair name mismatch at index ${i}: `${rname}` vs `${cname}` (alignment required)')
		}
		rb := os.read_bytes(rf[i]) or { die('read `${rf[i]}`: ${err}') }
		cb := os.read_bytes(cf[i]) or { die('read `${cf[i]}`: ${err}') }
		res := row_stats(decode_words(rb, dtype), decode_words(cb, dtype), dim, thr, rname)
		emit(res, thr)
		if !res.pass {
			fail_count++
		}
		i++
	}
	return fail_count
}

// ---------- json mode (R-5 ruling, message:0c72d3a1) ----------

fn parse_f64_bytes(b []u8) f64 {
	// strict-enough JSON number: [-+]digits[.digits][eE[+-]digits]; 'null'/garbage -> nan
	if b.len == 0 {
		return math.nan()
	}
	if b[0] == 'n'[0] {
		return math.nan()
	}
	mut i := 0
	mut neg := false
	if b[0] == '-'[0] {
		neg = true
		i++
	} else if b[0] == '+'[0] {
		i++
	}
	mut val := 0.0
	mut seen := false
	for i < b.len && b[i] >= '0'[0] && b[i] <= '9'[0] {
		val = val * 10.0 + f64(int(b[i]) - int('0'[0]))
		seen = true
		i++
	}
	if i < b.len && b[i] == '.'[0] {
		i++
		mut scale := 0.1
		for i < b.len && b[i] >= '0'[0] && b[i] <= '9'[0] {
			val += f64(int(b[i]) - int('0'[0])) * scale
			scale *= 0.1
			seen = true
			i++
		}
	}
	if !seen {
		return math.nan()
	}
	if i < b.len && (b[i] == 'e'[0] || b[i] == 'E'[0]) {
		i++
		mut eneg := false
		if i < b.len && b[i] == '-'[0] {
			eneg = true
			i++
		} else if i < b.len && b[i] == '+'[0] {
			i++
		}
		mut e := 0
		mut eseen := false
		for i < b.len && b[i] >= '0'[0] && b[i] <= '9'[0] {
			e = e * 10 + (int(b[i]) - int('0'[0]))
			eseen = true
			i++
		}
		if !eseen {
			return math.nan()
		}
		p10 := math.pow(10.0, f64(e))
		if eneg {
			val /= p10
		} else {
			val *= p10
		}
	}
	if neg {
		return -val
	}
	return val
}

fn json_vec(path string, key string) []f64 {
	src := os.read_bytes(path) or { die('read `${path}`: ${err}') }
	q := '"${key}"'.bytes()
	if q.len == 0 || src.len < q.len {
		die('json: empty key or file `${path}`')
	}
	mut pos := -1
	mut i := 0
	for i + q.len <= src.len {
		mut hit := true
		mut k := 0
		for k < q.len {
			if src[i + k] != q[k] {
				hit = false
				break
			}
			k++
		}
		if hit {
			pos = i
			break
		}
		i++
	}
	if pos < 0 {
		die('json: key `${key}` not found in `${path}`')
	}
	mut j := pos + q.len
	for j < src.len && (src[j] == ':'[0] || src[j] == ' '[0] || src[j] == '\n'[0] || src[j] == '\r'[0] || src[j] == '\t'[0]) {
		j++
	}
	if j >= src.len || src[j] != '['[0] {
		die('json: value for `${key}` is not a numeric array (scalar/object)')
	}
	mut out := []f64{}
	mut tok := []u8{}
	mut done := false
	j++
	for j < src.len && !done {
		c := src[j]
		if c == ']'[0] {
			if tok.len > 0 {
				out << parse_f64_bytes(tok)
				tok = []u8{}
			}
			done = true
		} else if c == ','[0] {
			if tok.len > 0 {
				out << parse_f64_bytes(tok)
				tok = []u8{}
			}
		} else if c == '"'[0] {
			// string element: count as non-finite so it cannot silently vanish
			j++
			for j < src.len && src[j] != '"'[0] {
				j++
			}
			out << math.nan()
		} else if c != ' '[0] && c != '\n'[0] && c != '\r'[0] && c != '\t'[0] {
			tok << c
		}
		j++
	}
	if !done {
		die('json: unterminated array for `${key}` in `${path}`')
	}
	if out.len == 0 {
		die('json: empty array for `${key}` in `${path}`')
	}
	return out
}

fn json_pair(ref string, cand string, key string, thr f64) int {
	rv := json_vec(ref, key)
	cv := json_vec(cand, key)
	n := if rv.len < cv.len { rv.len } else { cv.len }
	res := row_stats(rv[..n], cv[..n], n, thr, '${key}[0:${n}]')
	emit(res, thr)
	return if res.pass { 0 } else { 1 }
}

// ---------- selftest ----------

fn w_u16(mut b []u8, v u16) {
	b << u8(v & 0xFF)
	b << u8((v >> 8) & 0xFF)
}

fn w_f32le(mut b []u8, x f64) {
	// encode IEEE754 f32 for test values only (normal range, exactly representable)
	mut bits := u32(0)
	if x < 0 {
		bits |= 0x80000000
	}
	mut ax := math.abs(x)
	if ax == 0.0 {
		b << u8(0)
		b << u8(0)
		b << u8(0)
		b << u8(0)
		return
	}
	mut e := 0
	for ax >= 2.0 {
		ax /= 2.0
		e++
	}
	for ax > 0.0 && ax < 1.0 {
		ax *= 2.0
		e--
	}
	mant := u32(math.round((ax - 1.0) * 8388608.0))
	bits |= u32(e + 127) << 23 | mant
	b << u8(bits & 0xFF)
	b << u8((bits >> 8) & 0xFF)
	b << u8((bits >> 16) & 0xFF)
	b << u8((bits >> 24) & 0xFF)
}

fn hf(x f64) u16 {
	// minimal f16 writer for test fixtures (normal-range test values only)
	mut bits := u16(0)
	if x < 0 {
		bits |= 0x8000
	}
	mut ax := math.abs(x)
	mut e := 0
	if ax >= 2.0 {
		for ax >= 2.0 {
			ax /= 2.0
			e++
		}
	} else if ax > 0.0 && ax < 1.0 {
		for ax < 1.0 {
			ax *= 2.0
			e--
		}
	}
	mant := int(math.round(((ax - 1.0) * 1024.0)))
	return bits | u16(e + 15) << 10 | u16(mant)
}

fn tmppath(name string) string {
	dir := os.join_path(os.temp_dir(), 'cos_sim_selftest')
	os.mkdir_all(dir, os.MkdirParams{}) or {}
	return os.join_path(dir, name)
}

fn write_bytes(path string, b []u8) {
	os.write_bytes(path, b) or { die('write `${path}`: ${err}') }
}

fn check(pass bool, label string) int {
	if pass {
		println('SELFTEST ok  ${label}')
		return 0
	}
	eprintln('SELFTEST FAIL ${label}')
	return 1
}

fn selftest() int {
	mut nfail := 0
	thr := 0.999
	// 1 identical f32 vectors -> PASS cos 1
	mut a := []u8{}
	for x in [1.0, 2.0, 3.0, 4.0] {
		w_f32le(mut a, x)
	}
	write_bytes(tmppath('s1_ref.bin'), a)
	write_bytes(tmppath('s1_cand.bin'), a)
	r1 := row_stats(decode_words(a, 'f32'), decode_words(a, 'f32'), 4, thr, 's1')
	nfail += check(r1.pass && math.abs(r1.min_cos - 1.0) < 1e-9, 'identical_f32')
	// 2 orthogonal -> below threshold FAIL (cos exactly 0)
	mut o1 := []u8{}
	mut o2 := []u8{}
	for x in [1.0, 0.0] {
		w_f32le(mut o1, x)
	}
	for x in [0.0, 1.0] {
		w_f32le(mut o2, x)
	}
	r2 := row_stats(decode_words(o1, 'f32'), decode_words(o2, 'f32'), 2, thr, 's2')
	nfail += check(!r2.pass && r2.below == 1 && r2.min_cos == 0.0, 'orthogonal_zero')
	// 3 antiparallel -> cos ~ -1
	mut neg := []u8{}
	for x in [-1.0, -2.0] {
		w_f32le(mut neg, x)
	}
	r3 := row_stats(decode_words(a, 'f32')[..2], decode_words(neg, 'f32'), 2, thr, 's3')
	nfail += check(!r3.pass && math.abs(r3.min_cos + 1.0) < 1e-9, 'antiparallel_neg1')
	// 4 f16 round-trip equality vs same values widened to f32 -> PASS
	mut h := []u8{}
	mut f := []u8{}
	for x in [1.0, -2.5, 0.5, 8.0] {
		w_u16(mut h, hf(x))
		w_f32le(mut f, x)
	}
	r4 := row_stats(decode_words(h, 'f16'), decode_words(f, 'f32'), 4, thr, 's4')
	nfail += check(r4.pass && math.abs(r4.min_cos - 1.0) < 1e-9, 'f16_vs_f32_roundtrip')
	// 5 f16 quiet NaN (0x7E00) forces bad + FAIL
	mut hb := []u8{}
	mut fb := []u8{}
	mut i := 0
	for i < 3 {
		w_u16(mut hb, hf(1.0))
		w_f32le(mut fb, 1.0)
		i++
	}
	w_u16(mut hb, 0x7E00)
	w_f32le(mut fb, 1.0)
	r5 := row_stats(decode_words(hb, 'f16'), decode_words(fb, 'f32'), 4, thr, 's5')
	nfail += check(!r5.pass && r5.bad == 1 && r5.good_rows == 0, 'nan_forces_fail')
	// 6 multi-row mixed: row0 scaled (=1), row1 identical (=1), row2 diverging -> below=1
	mut mr := []u8{}
	mut mt := []u8{}
	for x in [1.0, 1.0, 1.0, 1.0, 3.0, 3.0, 1.0, 2.0, 3.0] {
		w_f32le(mut mr, x)
	}
	for x in [2.0, 2.0, 2.0, 1.0, 3.0, 3.0, 1.0, 2.0, 4.0] {
		w_f32le(mut mt, x)
	}
	r6 := row_stats(decode_words(mr, 'f32'), decode_words(mt, 'f32'), 3, thr, 's6')
	nfail += check(!r6.pass && r6.rows == 3 && r6.below == 1 && r6.bad == 0 && r6.min_cos < 1.0, 'mixed_rows_below_count')
	// 7 both-zero vectors defined equal -> PASS
	mut z := []u8{}
	mut j7 := 0
	for j7 < 4 {
		w_f32le(mut z, 0.0)
		j7++
	}
	r7 := row_stats(decode_words(z, 'f32'), decode_words(z, 'f32'), 4, thr, 's7')
	nfail += check(r7.pass && r7.min_cos == 1.0, 'zero_vectors_equal')
	// 8 empty payload -> FAIL (empty guard)
	r8 := row_stats([]f64{}, []f64{}, 4, thr, 's8')
	nfail += check(!r8.pass && r8.rows == 0, 'empty_guard')
	// 9 f32 +Inf element (bits 0x7F800000) forces bad
	mut infb := []u8{}
	infb << u8(0x00)
	infb << u8(0x00)
	infb << u8(0x80)
	infb << u8(0x7F)
	w_f32le(mut infb, 1.0)
	r9 := row_stats(decode_words(infb, 'f32'), decode_words(z, 'f32')[..2], 2, thr, 's9')
	nfail += check(!r9.pass && r9.bad == 1 && r9.good_rows == 0, 'inf_forces_fail')
	// 10 subnormal f16 decodes (2^-24 mant=1) finite non-zero
	mut sub := []u8{}
	w_u16(mut sub, 0x0001)
	dd := decode_words(sub, 'f16')
	nfail += check(dd.len == 1 && dd[0] == 5.960464477539063e-8, 'f16_subnormal_decode')
	// 11 json embedding pair, scientific notation vs decimal -> PASS (common prefix)
	j1 := '{"model":"x","data":[{"index":0,"embedding":[1.0, 2.0, 3.0, 9.5e-5]}],"usage":{"total_tokens":1}}'
	j2 := '{"embedding":[1.0, 2.0, 3.0, 0.000095]}'
	write_bytes(tmppath('s11_ref.json'), j1.bytes())
	write_bytes(tmppath('s11_cand.json'), j2.bytes())
	js1 := json_pair(tmppath('s11_ref.json'), tmppath('s11_cand.json'), 'embedding', thr)
	nfail += check(js1 == 0, 'json_embedding_pair_pass')
	// 12 json null element -> non-finite -> explicit FAIL
	j3 := '{"embedding":[1.0, null, 3.0]}'
	write_bytes(tmppath('s12_cand.json'), j3.bytes())
	js2 := json_pair(tmppath('s11_ref.json'), tmppath('s12_cand.json'), 'embedding', thr)
	nfail += check(js2 == 1, 'json_null_forces_fail')
	if nfail == 0 {
		println('SELFTEST_RESULT ok=12/12')
	} else {
		eprintln('SELFTEST_RESULT fail=${nfail}')
	}
	return nfail
}

fn usage() {
	println('usage: cos_similarity (--selftest | REF CAND [--dim N] [--dtype f16|f32] [--threshold T] | REF CAND --json [--key NAME] [--threshold T]))')
	println('  REF/CAND: aligned files or flat dirs (same names, same layout); --json reads numeric arrays under "NAME" (default embedding) from JSON files, common prefix compared.')
	println('  per-row cos, min/mean reported; non-finite or below-threshold => FAIL. rc=failing pairs.')
}

fn main() {
	args := os.args[1..]
	if args.len == 0 {
		usage()
		exit(2)
	}
	if args[0] == '--selftest' {
		rc := selftest()
		if rc > 0 {
			exit(1)
		}
		exit(0)
	}
	if args.len < 2 {
		usage()
		exit(2)
	}
	mut dim := 0
	mut thr := 0.999
	mut dtype := 'f16'
	mut json_mode := false
	mut jkey := 'embedding'
	mut i := 2
	for i < args.len {
		a := args[i]
		if a == '--json' {
			json_mode = true
			i++
			continue
		}
		if a == '--key' && i + 1 < args.len {
			jkey = args[i + 1]
			i += 2
			continue
		}
		if a == '--dim' && i + 1 < args.len {
			dim = strconv_atoi(args[i + 1]) or { die('--dim needs integer') }
			i += 2
			continue
		}
		if a == '--threshold' && i + 1 < args.len {
			thr = strconv_atof(args[i + 1]) or { die('--threshold needs float') }
			i += 2
			continue
		}
		if a == '--dtype' && i + 1 < args.len {
			dtype = args[i + 1]
			i += 2
			continue
		}
		die('unknown arg `${a}`')
	}
	if json_mode {
		fails := json_pair(args[0], args[1], jkey, thr)
		println('OVERALL ${if fails == 0 { 'PASS' } else { 'FAIL(${fails})' }}')
		if fails > 0 {
			exit(fails)
		}
		exit(0)
	}
	if dim <= 0 {
		die('--dim N (vector width in words) is required')
	}
	fails := pair_run(args[0], args[1], dim, thr, dtype)
	println('OVERALL ${if fails == 0 { 'PASS' } else { 'FAIL(${fails})' }}')
	if fails > 0 {
		exit(fails)
	}
	exit(0)
}

fn strconv_atoi(s string) !int {
	return strconv_int(s)
}

fn strconv_atof(s string) !f64 {
	return strconv_f64(s)
}

fn strconv_int(s string) !int {
	mut v := 0
	mut neg := false
	mut i := 0
	if s.len == 0 {
		return error('empty')
	}
	if s[0] == '-'[0] {
		neg = true
		i = 1
	}
	if i >= s.len {
		return error('empty digits')
	}
	for i < s.len {
		c := s[i]
		if c < '0'[0] || c > '9'[0] {
			return error('bad digit')
		}
		v = v * 10 + int(c - '0'[0])
		i++
	}
	if neg {
		return -v
	}
	return v
}

fn strconv_f64(s string) !f64 {
	// simple decimal (optionally signed/fractional), enough for thresholds
	if s.len == 0 {
		return error('empty')
	}
	mut neg := false
	mut i := 0
	if s[0] == '-'[0] {
		neg = true
		i = 1
	}
	mut whole := 0.0
	mut seen_digit := false
	for i < s.len && s[i] != '.'[0] {
		c := s[i]
		if c < '0'[0] || c > '9'[0] {
			return error('bad char')
		}
		whole = whole * 10.0 + f64(c - '0'[0])
		seen_digit = true
		i++
	}
	mut frac := 0.0
	mut scale := 1.0
	if i < s.len && s[i] == '.'[0] {
		i++
		for i < s.len {
			c := s[i]
			if c < '0'[0] || c > '9'[0] {
				return error('bad char')
			}
			frac = frac * 10.0 + f64(c - '0'[0])
			scale *= 10.0
			i++
		}
	}
	if !seen_digit && scale == 1.0 {
		return error('no digits')
	}
	v := whole + frac / scale
	if neg {
		return -v
	}
	return v
}
