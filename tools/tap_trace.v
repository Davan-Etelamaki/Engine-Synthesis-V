module main
// tap_trace.v — QA admission-grade tap->trace-jsonl deriver + per-layer cos grader.
// Consumption contract pinned in-thread (messages 7f8fcb37 + la-mode amendment 2026-12-08):
//   Usage: tap_trace <leg_dir> <golden_dir>
//     <leg_dir>   : taps.csv + per-step .bin (es side), receipt.tsv (7-col),
//                   trace.seed (producer rows: leg_meta first, rewind_event), probes.txt (opt)
//     <golden_dir>: taps.csv + mirrored .bin dumps (golden contract, msg da26c8ed)
//   Emits <leg_dir>/trace.jsonl = seed rows verbatim + derived rows, and a report on stdout.
// Derives:
//   layer_cos rows : one per gradable file-pair, key (stage,step), join = min(rows) prefix,
//                    f16->f64 cosine/row, cos = min over rows; NaN/zero-norm -> cos:null.
//                    Gradable = L{0..27}:in_norm|attn_out|boundary_hidden
//                    (moe_out skipped for this binary: live seam emits no moe_out files,
//                    per LeadArchitect audit 84 classes = 28x3, seq 1340).
//                    gdn_out / ple_injected / mtp* / moe_out skipped on both sides; asymmetric
//                    presence of SKIPPED stages is a note, not an abort. Unknown
//                    stage shapes abort (loudly).
//   measurement rows : one per 200-OK primary receipt row minus probes.txt ids minus ct<=1.
//                    arm=col1 leg, seq=col2 id, dt_ms = col4 time x 1000 by decimal
//                    shift (digit-exact), tok_count = col5 ct. Malformed rows: warn+skip.
// Aborts (rc 5): missing/unparsable inputs, dtype != f16, width mismatch on a pair,
//   missing (stage,step) counterpart among GRADABLE pairs, non-numeric id/ct/time.
// Exit: 0 no cos violations, 1 any cos<=0.999 (incl. NaN), 5 abort. No partial trace on abort.

import os { read_bytes, exists, read_lines, write_lines }
import math
import strconv

struct TapEntry {
	file string
	rows int
	path string
	w    int // elems per row
}

@[noreturn]
fn die(msg string) {
	eprintln('tap_trace ABORT: ${msg}')
	exit(5)
}

@[noreturn]
fn fail(msg string) {
	eprintln('tap_trace FAIL: ${msg}')
	exit(1)
}

fn f_nan() f64 {
	z := f64(0.0)
	return z / z
}

fn f_inf() f64 {
	big := f64(1e300)
	return big * big
}

fn build_lut() []f64 {
	mut t := []f64{len: 65536}
	for b in 0..65536 {
		s := (b >> 15) & 1
		e := (b >> 10) & 0x1f
		f := b & 0x3ff
		mut v := f64(0)
		if e == 0 {
			v = f64(f) / 1024.0 * math.pow(2.0, -14.0)
		} else if e == 31 {
			if f == 0 {
				v = f_inf()
			} else {
				v = f_nan()
			}
		} else {
			v = (1.0 + f64(f) / 1024.0) * math.pow(2.0, f64(e) - 15.0)
		}
		if s == 1 {
			v = -v
		}
		t[b] = v
	}
	return t
}

fn zeros(n int) string {
	mut z := ''
	for _ in 0..n {
		z += '0'
	}
	return z
}

fn exp_to_plain(tok string) string {
	// '%.Ne' token -> fixed-decimal digits, exact string math (receipt_check aborts on exponents)
	mut s := ''
	mut t := tok
	if t[0] == `-` {
		s = '-'
		t = t[1..]
	} else if t[0] == `+` {
		t = t[1..]
	}
	mut ei := -1
	for i in 0..t.len {
		if t[i] == `e` || t[i] == `E` {
			ei = i
			break
		}
	}
	mut mant := t
	mut e := 0
	if ei >= 0 {
		mant = t[..ei]
		mut ev := t[ei + 1..]
		if ev[0] == `+` {
			ev = ev[1..]
		}
		e = ev.int()
	}
	mut dot_pos := 1
	mut digits := ''
	if dot := mant.index('.') {
		digits = mant[..dot] + mant[dot + 1..]
	} else {
		digits = mant
	}
	dot_pos += e
	mut out := ''
	if dot_pos <= 0 {
		out = '0.' + zeros(-dot_pos) + digits
	} else if dot_pos >= digits.len {
		out = digits + zeros(dot_pos - digits.len)
	} else {
		out = digits[..dot_pos] + '.' + digits[dot_pos..]
	}
	// trim fractional trailing zeros (integral form stays bare)
	if out.contains('.') {
		for out.len > 1 && out[out.len - 1] == `0` {
			out = out[..out.len - 1]
		}
		if out.len > 0 && out[out.len - 1] == `.` {
			out = out[..out.len - 1]
		}
	}
	return s + out
}

fn fmt_f64_shortest(v f64) string {
	mut best := ''
	for p in 1..18 {
		s := strconv.f64_to_str(v, p) // '%.{p}e'
		if strconv.atof64(s) or { f64(-1e300) } == v {
			best = s
			break
		}
	}
	if best == '' {
		best = strconv.f64_to_str(v, 17)
	}
	return exp_to_plain(best)
}

fn is_uint(s string) bool {
	if s.len == 0 {
		return false
	}
	for c in s.bytes() {
		if c < `0` || c > `9` {
			return false
		}
	}
	return true
}

// strict fixed-notation unsigned decimal (rejects exponent form)
fn is_num(s string) bool {
	if s.len == 0 {
		return false
	}
	mut ndigits := 0
	mut dot := false
	for c in s.bytes() {
		if c == `.` {
			if dot {
				return false
			}
			dot = true
			continue
		}
		if c < `0` || c > `9` {
			return false
		}
		ndigits += 1
	}
	return ndigits > 0
}

// ---- taps.csv ----
fn load_taps(dir string) map[string]TapEntry {
	csvp := dir + '/taps.csv'
	if !exists(csvp) {
		die('missing ${csvp}')
	}
	mut out := map[string]TapEntry{}
	for ln in read_lines(csvp) or { die('read ${csvp}') }.filter(it.trim_space() != '') {
		cols := ln.split(',')
		if cols.len != 5 {
			die('taps.csv bad row in ${csvp}: ${ln}')
		}
		stage := cols[0].trim_space()
		step := cols[1].trim_space()
		file := cols[2].trim_space()
		rows_s := cols[3].trim_space()
		dtype := cols[4].trim_space()
		if stage == 'stage' {
			continue // header
		}
		if !is_uint(rows_s) {
			die('taps.csv rows not uint: ${ln}')
		}
		rows_n := rows_s.int()
		if dtype != 'f16' {
			die('dtype ${dtype} unsupported (f16 only): ${ln}')
		}
		p := dir + '/' + file
		if !exists(p) {
			die('missing dump ${p}')
		}
		b := read_bytes(p) or { die('read ${p}') }
		if rows_n == 0 || b.len % (2 * rows_n) != 0 {
			die('file size ${b.len} not rows*f16 (${rows_n}): ${p}')
		}
		out[stage + '|' + step] = TapEntry{ file, rows_n, p, b.len / 2 / rows_n }
	}
	return out
}

fn is_skipped(stage string) bool {
	return stage.contains('gdn_out') || stage.contains('ple_injected') || stage.contains('mtp') || stage
		.contains('moe_out')
}

// returns (layer_idx, category); dies on unrecognized gradable shapes
fn classify(stage string) (int, string) {
	if is_skipped(stage) {
		return -1, 'skipped'
	}
	at := stage.index(':') or { die('stage missing category: ${stage}') }
	name := stage[at + 1..]
	if name != 'in_norm' && name != 'attn_out' && name != 'boundary_hidden' {
		die('unknown gradable stage: ${stage}')
	}
	if !stage.starts_with('L') {
		die('stage missing L prefix: ${stage}')
	}
	if !is_uint(stage[1..at]) {
		die('stage layer not int: ${stage}')
	}
	return stage[1..at].int(), name
}

// ---- receipt.tsv ----
struct Prim {
	arm string
	id  int
	dt  string
	ct  int
}

// dt_ms = time x 1000 via decimal shift on the raw token; digit-exact. requires is_num.
fn shift3(t string) string {
	mut ip := t
	mut fp := ''
	if dot := t.index('.') {
		ip = t[..dot]
		fp = t[dot + 1..]
	}
	for ip.len > 1 && ip[0] == `0` {
		ip = ip[1..]
	} // '0' stays; '007' -> '7'
	mut frac := fp
	for frac.len < 3 {
		frac += '0'
	}
	mut out := ip + frac[..3]
	rest := frac[3..]
	if rest != '' {
		out += '.' + rest
	}
	// re-strip leading zeros created by the shift itself (e.g. 0.349149 -> 349.149)
	for out.len > 1 && out[0] == `0` && !(out.len > 1 && out[1] == `.`) {
		out = out[1..]
	}
	return out
}

fn load_primaries(dir string) []Prim {
	rp := dir + '/receipt.tsv'
	if !exists(rp) {
		die('missing ${rp}')
	}
	mut probes := map[string]bool{}
	pp := dir + '/probes.txt'
	if exists(pp) {
		for s in read_lines(pp) or { die('read ${pp}') }.filter(it.trim_space() != '') {
			probes[s.trim_space()] = true
		}
	}
	mut out := []Prim{}
	mut warned := 0
	for ln in read_lines(rp) or { die('read ${rp}') }.filter(it.trim_space() != '') {
		cols := ln.split('\t')
		if cols.len != 7 {
			warned += 1
			eprintln('warn: fused/malformed receipt row skipped: ${ln}')
			continue
		}
		id := cols[1].trim_space()
		http := cols[2].trim_space()
		if http != '200' {
			continue // also routes fused `200 0.349149` composite rows (a_exhibit legacy)
		}
		tm := cols[3].trim_space()
		ct_s := cols[5].trim_space() // cols: leg,id,http,time,pt,ct,pt_mod256
		if id.len == 0 {
			die('receipt id empty: ${ln}')
		}
		if !is_uint(ct_s) {
			die('receipt ct not uint: ${ln}')
		}
		if probes[id] {
			continue
		}
		ct := ct_s.int()
		if ct <= 1 {
			continue // max_tokens:1 alignment/mod probes (fib_a*, fib_f*)
		}
		if !is_num(tm) {
			die('exponent/anomalous time token: ${ln}')
		}
		out << Prim{ id, out.len, shift3(tm), ct } // seq = 0-based ordinal among primaries
	}
	if warned > 0 {
		eprintln('warn: ${warned} malformed receipt row(s) skipped')
	}
	if out.len == 0 {
		die('zero primaries in ${rp} (BOOT LAW: FAIL LOUD)')
	}
	return out
}

// ---- cosine ----
fn cos_pair(lut &[]f64, a []u8, b []u8, off int, w int) f64 {
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for j in 0..w {
		p := off + j * 2
		x := lut[int(a[p]) | int(a[p + 1]) << 8]
		y := lut[int(b[p]) | int(b[p + 1]) << 8]
		dot += x * y
		na += x * x
		nb += y * y
	}
	if na == 0.0 || nb == 0.0 {
		return f_nan()
	}
	return dot / math.sqrt(na * nb)
}

fn cos_vals(a &[]f64, b &[]f64) f64 {
	mut dot := 0.0
	mut na := 0.0
	mut nb := 0.0
	for j in 0..a.len {
		dot += a[j] * b[j]
		na += a[j] * a[j]
		nb += b[j] * b[j]
	}
	if na == 0.0 || nb == 0.0 {
		return f_nan()
	}
	return dot / math.sqrt(na * nb)
}

fn cos_rows_pair(a &[]f64, b &[]f64, j int, w int) f64 {
	return cos_vals(a[j * w..(j + 1) * w], b[j * w..(j + 1) * w])
}

fn decode_rows(e TapEntry, lut &[]f64) []f64 {
	b := read_bytes(e.path) or { die('read ${e.path}') }
	n := e.rows * e.w
	mut out := []f64{ len: n, cap: n }
	for i in 0..n {
		idx := int(b[2 * i]) + int(b[2 * i + 1]) * 256
		out[i] = lut[idx]
	}
	return out
}

// bucket: 0 early, 1 mid, 2 frontier
fn bucket_idx(j int, n int) int {
	if n == 256 { // prefill anchor rows: LA signature boundary (frontier = rows 242-255)
		if j >= 242 {
			return 2
		}
		if j >= 171 {
			return 1
		}
		return 0
	}
	return (j * 3) / n
}

struct Seg {
	start int
	end   int
}

fn anchors_of(m map[string]TapEntry, allow255 bool) []int {
	mut set := map[int]bool{}
	for k in m.keys() {
		if !k.contains(':in_norm|') {
			continue
		}
		st := k.split('|')[1].int()
		if m[k].rows == 256 || (allow255 && m[k].rows == 255) {
			set[st] = true
		}
	}
	mut a := set.keys()
	a.sort()
	return a
}

fn split_key(k string) (string, int) {
	p := k.split('|')
	return p[0], p[1].int()
}

fn mode_golden(leg string, gold string, lut &[]f64) {
	es := load_taps(leg)
	gd := load_taps(gold)
	// graded windows: from step_ranges.tsv beside the leg dir, else anchor-derived
	mut windows := []Seg{}
	rf := os.dir(leg) + '/step_ranges.tsv'
	base := os.file_name(leg)
	if exists(rf) {
		for ln in read_lines(rf) or { die('read ${rf}') } {
			c := ln.split('\t')
			if c.len < 5 || c[0].trim_space() != base {
				continue
			}
			if c[3].trim_space() == '0' {
				continue
			}
			windows << Seg{ c[1].trim_space().int(), c[2].trim_space().int() }
		}
	} else {
		anc := anchors_of(es, false)
		if anc.len == 0 {
			die('no 256-row prefill anchors in engine taps')
		}
		mut mx := 0
		for k in es.keys() {
			s := es[k].rows
			_ = s
			_, st := split_key(k)
			if st > mx {
				mx = st
			}
		}
		for i in 0..anc.len {
			mut e2 := mx
			if i + 1 < anc.len {
				e2 = anc[i + 1] - 1
			}
			if e2 - anc[i] + 1 >= 40 {
				windows << Seg{ anc[i], e2 }
			}
		}
	}
	if windows.len == 0 {
		die('no graded windows for ${base}')
	}
	// golden segments: split at 256-row prefill anchors
	ga := anchors_of(gd, true)
	mut gw := []Seg{}
	mut gmx := 0
	for k in gd.keys() {
		_, st := split_key(k)
		if st > gmx {
			gmx = st
		}
	}
	for i in 0..ga.len {
		mut e2 := gmx
		if i + 1 < ga.len {
			e2 = ga[i + 1] - 1
		}
		gw << Seg{ ga[i], e2 }
	}
	if gw.len != windows.len {
		die('golden has ${gw.len} prefill segments vs ${windows.len} graded engine windows')
	}

	mut viol_all := 0
	mut pf_bkt := [0, 0, 0]
	mut dc_bkt := [0, 0, 0]
	mut pv_min := [10.0, 10.0, 10.0]
	mut dv_min := [10.0, 10.0, 10.0]
	mut bonus_rows := 0
	mut bonus_viol := 0
	mut bonus_min := f64(10.0)
	mut eng_extra_rows := 0
	mut cos_rows := []string{}
	mut cat_rows := map[string]int{}
	mut cat_viol := map[string]int{}
	println('MODE GOLDEN windows=${windows.len} golden_segments=${gw.len} (ordinal pairing)')
	for wi in 0..windows.len {
		wnd := windows[wi]
		seg := gw[wi]
		mut cls_keys := map[string][]string{} // class-tag -> es non-prefill keys in window
		mut es_pf := map[string]TapEntry{}
		for k in es.keys() {
			st, stp := split_key(k)
			if is_skipped(st) || stp < wnd.start || stp > wnd.end {
				continue
			}
			li, cat := classify(st)
			tag := '${cat}@${li}'
			if es[k].rows == 256 && stp == wnd.start {
				es_pf[tag] = es[k]
				continue
			}
			cls_keys[tag] << k
		}
		// gd files by class in segment
		mut gpf := map[string]TapEntry{}
		mut gpf_stage := map[string]string{}
		mut gdec := map[string][]string{}
		for k in gd.keys() {
			st, stp := split_key(k)
			if is_skipped(st) || stp < seg.start || stp > seg.end {
				continue
			}
			li, cat := classify(st)
			tag := '${cat}@${li}'
			if (gd[k].rows == 256 || gd[k].rows == 255) && stp == seg.start {
				gpf[tag] = gd[k]
				gpf_stage[tag] = st
				continue
			}
			gdec[tag] << k
		}
		mut tags := es_pf.keys()
		tags.sort()
		for tag in tags {
			gtag := gpf[tag] or { die('window ${wi}: golden prefill missing for ${tag}') }
			epf := es_pf[tag]
			if epf.rows != 256 || (gtag.rows != 256 && gtag.rows != 255) {
				die('window ${wi} ${tag}: prefill rows ${epf.rows}/${gtag.rows} not 256/255')
			}
			if epf.w != gtag.w {
				die('window ${wi} ${tag}: prefill anchor width es=${epf.w} golden=${gtag.w}')
			}
			eb := decode_rows(epf, lut)
			mut gbv := decode_rows(gtag, lut)
			mut n_pair := gtag.rows
			if gtag.rows == 255 {
				// LE anchor amendment (seq 1429): golden anchor = step-start rows (255) ++ next-step row -> 256,
				// joining engine prefill 0..255 1:1; grafted file is removed from the decode pool (pool = ordinals 1..127).
				gk2 := '${gpf_stage[tag]}|${seg.start + 1}'
				nx := gd[gk2] or {
					die('window ${wi} ${tag}: 255-row prefill lacks graft file ${gk2}')
				}
				if nx.rows != 1 || nx.w != gtag.w {
					die('window ${wi} ${tag}: graft file ${gk2} bad (rows=${nx.rows} w=${nx.w})')
				}
				nv := decode_rows(nx, lut)
				gbv << nv[0..gtag.w]
				n_pair = 256
				mut gl2 := []string{}
				for q in gdec[tag] or { []string{} } {
					if q != gk2 {
						gl2 << q
					}
				}
				if gl2.len == (gdec[tag] or { []string{} }).len {
					die('window ${wi} ${tag}: graft file ${gk2} not present in decode pool (unexpected placement)')
				}
				gdec[tag] = gl2
				println('NOTE w${wi} ${tag}: anchor grafted 255+1 -> 256 (steps ${seg.start}+${seg.start + 1}); graft file dropped from decode pool')
			}
			// per-row anchor pairing (256<->256, or 256<->255 prefix)
			mut wmin := f64(10.0)
			mut wviol := false
			for j in 0..n_pair {
				c := cos_rows_pair(&eb, &gbv, j, epf.w)
				bk := bucket_idx(j, 256)
				if !(c > 0.999) {
					wviol = true
					pf_bkt[bk] += 1
				}
				if c < pv_min[bk] {
					pv_min[bk] = c
				}
				if c < wmin {
					wmin = c
				}
			}
			cat := tag.split('@')[0]
			li := tag.split('@')[1]
			// bonus: es 257-row rescans vs golden prefill rows (report-only)
			for k in cls_keys[tag] or { []string{} } {
				if es[k].rows != 257 {
					continue
				}
				rv := decode_rows(es[k], lut)
				mut j := 0
				for j < 257 && j < n_pair {
					c := cos_rows_pair(&rv, &gbv, j, es[k].w)
					bonus_rows += 1
					if !(c > 0.999) {
						bonus_viol += 1
					}
					if c < bonus_min {
						bonus_min = c
					}
					j += 1
				}
			}
			// decode coverage: every golden row matched by >=1 engine candidate
			mut grows := 0
			mut gmin := f64(10.0)
			mut gviol := false
			mut cand_rows := []f64{}
			mut cand_w := 0
			for k in cls_keys[tag] or { []string{} } {
				e := es[k]
				if cand_w != 0 && e.w != cand_w {
					die('window ${wi} ${tag}: engine candidate width ${e.w} != ${cand_w}')
				}
				cand_w = e.w
				rv := decode_rows(e, lut)
				cand_rows << rv
			}
			mut gtotal := 0
			for fk in gdec[tag] or { []string{} } {
				gtotal += gd[fk].rows
			}
			cr := &cand_rows
			mut n_cand := 0
			if cand_w > 0 {
				n_cand = cand_rows.len / cand_w
			}
			mut cum := 0
			for fk in gdec[tag] or { []string{} } {
				ge := gd[fk]
				if n_cand == 0 {
					die('window ${wi} ${tag}: no engine candidates for golden rows (${fk})')
				}
				if cand_w != ge.w {
					die('window ${wi} ${tag}: golden width ${ge.w} != engine candidate width ${cand_w}')
				}
				gr_a := decode_rows(ge, lut)
				gr := &gr_a
				nr := ge.rows
				if gr.len != nr * ge.w {
					die('window ${wi} ${tag}:${fk} size/rows mismatch')
				}
				cat_rows[cat] += nr
				for j in 0..nr {
					mut best := f64(-10.0)
					for c_idx in 0..n_cand {
						o := c_idx * cand_w
						cc := cos_vals(gr[j * ge.w..(j + 1) * ge.w], cr[o..o + cand_w])
						if cc > best {
							best = cc
							if best >= 0.999999 {
								break
							}
						}
					}
					mut bk := ((cum + j) * 3) / gtotal
					if bk > 2 {
						bk = 2
					}
					if !(best > 0.999) {
						gviol = true
						dc_bkt[bk] += 1
					}
					if best < dv_min[bk] {
						dv_min[bk] = best
					}
					if best < gmin {
						gmin = best
					}
					grows += 1
				}
				cum += nr
			}
			extra := n_cand - grows
			if extra > 0 {
				eng_extra_rows += extra
			}
			println('w${wi} ${tag}: prefill_min=${fmt_f64_shortest(wmin)} gold_rows=${grows} cov_min=${fmt_f64_shortest(gmin)} viol_pf=${wviol} viol_dec=${gviol}')
			if wviol || gviol {
				viol_all += 1
				cat_viol[cat] += 1
				cos_rows << '{"kind":"layer_cos","layer":${li},"cos":null}'
			} else {
				mut cm := gmin
				if wmin < cm {
					cm = wmin
				}
				cos_rows << '{"kind":"layer_cos","layer":${li},"cos":${fmt_f64_shortest(cm)}}'
			}
		}
	}
	prims := load_primaries(leg)
	mut meas_rows := []string{}
	for p in prims {
		meas_rows << '{"kind":"measurement","arm":"${p.arm}","seq":${p.id},"dt_ms":${p.dt},"tok_count":${p.ct}}'
	}
	mut seedp := leg + '/trace.seed'
	if !exists(seedp) {
		seedp = leg + '/trace_seed.jsonl'
	}
	if !exists(seedp) {
		die('missing ${leg}/trace.seed (leg_meta+rewind seed required)')
	}
	seed := read_lines(seedp) or { die('read ${seedp}') }.filter(it.trim_space() != '')
	if seed.len == 0 || !seed[0].contains('"kind":"leg_meta"') {
		die('seed first row must be leg_meta')
	}
	mut tr := []string{}
	tr << seed
	tr << cos_rows
	tr << meas_rows
	write_lines(leg + '/trace.jsonl', tr) or { die('write trace.jsonl') }
	println('buckets prefill early/mid/frontier viol=${pf_bkt[0]}/${pf_bkt[1]}/${pf_bkt[2]} min=${fmt_f64_shortest(pv_min[0])}/${fmt_f64_shortest(pv_min[1])}/${fmt_f64_shortest(pv_min[2])}')
	println('buckets decode  early/mid/frontier viol=${dc_bkt[0]}/${dc_bkt[1]}/${dc_bkt[2]} min=${fmt_f64_shortest(dv_min[0])}/${fmt_f64_shortest(dv_min[1])}/${fmt_f64_shortest(dv_min[2])}')
	println('bonus_257vsPrefill rows=${bonus_rows} viol=${bonus_viol} min=${fmt_f64_shortest(bonus_min)} (report-only)')
	println('engine_extra_rows=${eng_extra_rows} primaries=${prims.len} cos_rows=${cos_rows.len} trace_lines=${tr.len}')
	for c in ['in_norm', 'attn_out', 'boundary_hidden'] {
		println('stage ${c}: gold_rows=${cat_rows[c]} viol_layers=${cat_viol[c]}')
	}
	if viol_all > 0 {
		println('VIOLATIONS=${viol_all} layer-rows -> FAIL')
		exit(1)
	}
	println('MODE GOLDEN CLEAN')
	exit(0)
}

fn main() {
	mut gm := false
	mut ai := 1
	if os.args.len >= 2 && os.args[1] == '--golden' {
		gm = true
		ai = 2
	}
	if os.args.len - ai != 2 {
		die('usage: tap_trace [--golden] <leg_dir> <golden_dir>')
	}
	leg := os.args[ai]
	gold := os.args[ai + 1]
	lut := build_lut()
	if gm {
		mode_golden(leg, gold, &lut)
		return
	}
	es := load_taps(leg)
	gd := load_taps(gold)

	mut keys := es.keys()
	keys.sort()
	mut skip_note := 0
	mut cos_rows := []string{}
	mut cat_pairs := map[string]int{}
	mut cat_rows := map[string]int{}
	mut cat_dropped := map[string]int{}
	mut cat_viol := map[string]int{}
	mut ok := true
	mut tot_pairs := 0
	mut tot_rows := 0
	mut tot_drop := 0
	for k in keys {
		stage := k.split('|')[0]
		if is_skipped(stage) {
			skip_note += 1
			continue
		}
		li, cat := classify(stage)
		g := gd[k] or { die('missing golden counterpart for gradable pair ${k}') }
		e := es[k]
		if e.w != g.w {
			die('width mismatch ${k}: es=${e.w} golden=${g.w}')
		}
		ja := read_bytes(e.path) or { die('read ${e.path}') }
		jb := read_bytes(g.path) or { die('read ${g.path}') }
		mut rj := e.rows
		if g.rows < rj {
			rj = g.rows
		}
		stride := e.w * 2
		mut min_c := f64(10.0)
		mut viol := false
		for r in 0..rj {
			c := cos_pair(&lut, ja, jb, r * stride, e.w)
			if !(c > 0.999) {
				// covers NaN (NaN>x false) and any sub-bar/inf result
				viol = true
			}
			if c < min_c {
				min_c = c
			}
		}
		tot_pairs += 1
		tot_rows += rj
		mut drop := e.rows - g.rows
		if drop < 0 {
			drop = -drop
		}
		tot_drop += drop
		cat_pairs[cat] += 1
		cat_rows[cat] += rj
		cat_dropped[cat] += drop
		if viol {
			cat_viol[cat] += 1
			ok = false
			cos_rows << '{"kind":"layer_cos","layer":${li},"cos":null}'
		} else {
			cos_rows << '{"kind":"layer_cos","layer":${li},"cos":${fmt_f64_shortest(min_c)}}'
		}
	}
	// gd-only gradable keys => missing es counterpart
	mut gd_only := 0
	mut gdks := gd.keys()
	gdks.sort()
	for gk in gdks {
		if !(gk in es) {
			st := gk.split('|')[0]
			if is_skipped(st) {
				continue
			}
			_, _ = classify(st) // shape-validity still enforced
			gd_only += 1
			eprintln('missing-es-side: ${gk}')
		}
	}
	if gd_only > 0 {
		die('${gd_only} golden pair(s) without es counterpart')
	}

	prims := load_primaries(leg)
	mut meas_rows := []string{}
	for p in prims {
		meas_rows << '{"kind":"measurement","arm":"${p.arm}","seq":${p.id},"dt_ms":${p.dt},"tok_count":${p.ct}}'
	}

	mut seedp := leg + '/trace.seed'
	if !exists(seedp) {
		seedp = leg + '/trace_seed.jsonl' // LE drop naming; both contract-blessed
	}
	if !exists(seedp) {
		die('missing ${leg}/trace.seed (leg_meta+rewind seed required)')
	}
	seed := read_lines(seedp) or { die('read ${seedp}') }.filter(it.trim_space() != '')
	if seed.len == 0 || !seed[0].contains('"kind":"leg_meta"') {
		die('seed first row must be leg_meta')
	}

	mut tr := []string{}
	tr << seed
	tr << cos_rows
	tr << meas_rows
	write_lines(leg + '/trace.jsonl', tr) or { die('write trace.jsonl') }

	println('pairs=${tot_pairs} joined_rows=${tot_rows} dropped=${tot_drop} skipped_notes=${skip_note}')
	for c in ['in_norm', 'attn_out', 'boundary_hidden'] {
		println('stage ${c}: pairs=${cat_pairs[c]} rows=${cat_rows[c]} dropped=${cat_dropped[c]} viol_pairs=${cat_viol[c]}')
	}
	println('primaries=${prims.len} cos_rows=${cos_rows.len} trace_lines=${tr.len} -> ${leg}/trace.jsonl')
	if !ok {
		fail('cos violations present (trace emitted)')
	}
}
