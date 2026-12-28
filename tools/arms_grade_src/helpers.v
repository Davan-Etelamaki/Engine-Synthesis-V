module main

// arm-set grader — V port of the ratified `score_arm_set.py` (quarantine copy
// 20261208). Semantics @HEAD: integrity gate FIRST (fails void grades -> rc =
// fail count); per-family paired speedups w/ 10000-resample bootstrap CI;
// four-way taxonomy (ceiling §6); conjunctive rewind guard 1.28*1.10;
// variant-family stratification mix-shift guard; --tiers adds the §5b overlay
// fit + rider pricing diagnostics; --selftest runs deliberate-red fixtures.
// JSON arrives through typed structs via std json2 (Human ruling
// message:a991c27c) — no string surgery; numeric formatting via
// strconv.v_sprintf carrying the ORIGINAL Python %-format strings for
// byte-parity (pattern certified in tools/boot_pair.v).
//
// Bootstrap RNG replicates CPython random.Random(12345) (MT19937
// init_genrand, random() = 27+26-bit combine) and the equal-weight
// random.choices index rule idx = int(n*rand()).
//
// Documented divergences vs python (none reachable on battery files):
//  - malformed JSON line: python traceback; here one-line message, exit 5.
//  - row missing both dt and dt_s: python KeyError; here message, exit 5.
//  - sorted() of tuples mixing None with str (TypeError in py3): None renders
//    as 'None' and sorts lexically.
//
// Usage: arms_grade runs.jsonl [--md out.md] [--group KEY]... [--selftest] [--tiers]
// Exit: 0 clean; 1 integrity FAIL (count) / selftest red; 2 usage; 5 malformed input.

import os
import json2
import math
import strconv

struct Usage {
mut:
	completion_tokens ?f64
	completion        ?f64
	prompt_tokens     ?f64
	prompt            ?f64
}

struct Row {
mut:
	meta          ?string // 'meta' key presence routes rows (python load())
	graphs        ?string
	gate          ?string
	leg           ?string
	arm           ?string
	draft         ?f64
	variant       ?string
	round         ?f64
	dt            ?f64
	dt_s          ?f64
	launch        ?string
	text          ?string
	engine_sha12  ?string
	kernels_sha12 ?string
	usage         Usage
	eng           map[string]f64
	metrics_pre   map[string]f64
	metrics_post  map[string]f64
}

struct FamEng {
mut:
	n          int
	nh         int
	xlaunch    int
	bleed      int
	inproc     int
	unattested int
}

struct Paired {
mut:
	n                  int
	order              []string
	per                map[string][]f64
	fam_eng            map[string]FamEng
	byte_identical     int
	counters_identical bool
	on_rw              map[string]f64
}

struct Chk {
	name string
	ok   bool
	det  string
}

struct Fit {
mut:
	a     f64
	b     f64
	resid []f64
}

const sr_cs = ['none', 'replay', 'gs_mtp_ride', 'mtp', 'ngram']
const req_series = [
	'es_draft_accepted_by_source_total{source="none"}',
	'es_draft_accepted_by_source_total{source="replay"}',
	'es_draft_accepted_by_source_total{source="gs_mtp_ride"}',
	'es_draft_accepted_by_source_total{source="mtp"}',
	'es_draft_accepted_by_source_total{source="ngram"}',
	'es_draft_proposed_by_source_total{source="none"}',
	'es_draft_proposed_by_source_total{source="replay"}',
	'es_draft_proposed_by_source_total{source="gs_mtp_ride"}',
	'es_draft_proposed_by_source_total{source="mtp"}',
	'es_draft_proposed_by_source_total{source="ngram"}',
	'es_gs_lookup_hit_rate',
	'es_gs_lookup_hits_total',
	'es_gs_misses_total',
	'es_gs_chain_tokens_total',
	'es_replay_hits_total',
	'es_rewinds_total',
	'es_mtp_skipped_steps_total',
	'es_draft_proposed_total',
	'es_draft_accepted_total',
	'es_completed_jobs_total',
	'es_last_graph_bucket',
]
const graph_bar = 1.3
const spec_bar = 1.3
const multirow_bar = 1.15
const rewind_guard = 1.28 * 1.10
const bootstrap_n = 10000

fn ka(s string) string { return 'es_draft_accepted_by_source_total{source="${s}"}' }

fn kp(s string) string { return 'es_draft_proposed_by_source_total{source="${s}"}' }

fn vs(fmt string, args ...voidptr) string {
	return unsafe { strconv.v_sprintf(fmt, ...args) }
}

// ---- python str()/repr() parity ----

fn pys(v ?f64) string {
	match v {
		none {
			return 'None'
		}
		else {
			x := v or { 0 }
			if x == f64(i64(x)) {
				return '${i64(x)}'
			}
			return '${x}'
		}
	}
	return 'None'
}

fn pys_ptr(s ?string) string {
	match s {
		none {
			return 'None'
		}
		else {
			return s or { '' }
		}
	}
	return 'None'
}

fn qs(s string) string { return "'${s}'" }

fn hex_of(bs []u8) string {
	mut o := ''
	for b in bs {
		o += '${b:02x}'
	}
	return o
}

fn txt_lt(a &Row, b &Row) bool {
	va := pys_ptr(a.variant)
	vb := pys_ptr(b.variant)
	if va != vb {
		return va < vb
	}
	return (a.round or { 0 }) < (b.round or { 0 })
}

fn repr_strs(xs []string) string {
	mut o := '['
	for i, x in xs {
		o += if i > 0 { ', ' } else { '' }
		o += qs(x)
	}
	return o + ']'
}

fn repr_ints(xs []i64) string {
	mut o := '['
	for i, x in xs {
		o += if i > 0 { ', ' } else { '' }
		o += '${x}'
	}
	return o + ']'
}

// list of already-quoted strings: ['0.012', '-0.003']
fn repr_quoted(xs []string) string {
	mut o := '['
	for i, x in xs {
		o += if i > 0 { ', ' } else { '' }
		o += qs(x)
	}
	return o + ']'
}

// insertion-ordered dict of int values: {'replay-active': 6272, 'inert': 0}
fn repr_dict_od(keys []string, vals map[string]i64) string {
	mut o := '{'
	for i, k in keys {
		o += if i > 0 { ', ' } else { '' }
		o += '${qs(k)}: ${vals[k]}'
	}
	return o + '}'
}

// numeric-string sort (tiers arrive as decimal strings; python sorts ints)
fn sortnum(keys []string) []string {
	mut out := keys.clone()
	for i in 1 .. out.len {
		mut j := i
		cur := out[i]
		for j > 0 && out[j - 1].f64() > cur.f64() {
			out[j] = out[j - 1]
			j -= 1
		}
		out[j] = cur
	}
	return out
}

fn fi(v f64) string { // python %d on int-valued quantities (kills '-0')
	if v == 0 {
		return '0'
	}
	return vs('%.0f', v)
}

// ---- statistics / RNG (certified block from boot_pair.v; choices draw rule) ----

struct Mt {
mut:
	m   [624]u32
	idx int
}

fn mt_new(seed u64) Mt {
	mut mt := Mt{}
	mt.m[0] = u32(seed)
	for i in 1 .. 624 {
		prev := mt.m[i - 1]
		mt.m[i] = u32(1812433253 * u64(prev ^ (prev >> 30))) + u32(i)
	}
	mt.idx = 624
	return mt
}

fn (mut mt Mt) next_u32() u32 {
	if mt.idx >= 624 {
		for i in 0 .. 624 {
			y := (mt.m[i] & 0x80000000) + (mt.m[(i + 1) % 624] & 0x7fffffff)
			mut ak := mt.m[(i + 397) % 624] ^ (y >> 1)
			if y & 1 == 1 {
				ak ^= u32(0x9908b0df)
			}
			mt.m[i] = ak
		}
		mt.idx = 0
	}
	x := mt.m[mt.idx]
	mt.idx += 1
	mut zz := x ^ (x >> 11)
	zz = zz ^ ((zz << 7) & u32(0x9d2c5680))
	zz = zz ^ ((zz << 15) & u32(0xefc60000))
	zz = zz ^ (zz >> 18)
	return zz
}

fn (mut mt Mt) drand() f64 {
	a := u64(mt.next_u32() >> 5)
	b := u64(mt.next_u32() >> 6)
	return (f64(a) * 67108864.0 + f64(b)) / 9007199254740992.0
}

// CPython random.choices equal-weight rule (score_boot_pair differed)
// random.choices(population, k=1) index rule for equal weights (bisect on [1..n]) —
// byte-identical to the rule certified in tools/boot_pair.v vs score_boot_pair.py goldens.
fn (mut mt Mt) draw_idx(n int) int {
	x := f64(n) * mt.drand()
	y := int(x)
	if y == 0 {
		return n - 1
	}
	return y - 1
}

fn median(xs []f64) f64 {
	mut s := xs.clone()
	s.sort()
	n := s.len
	if n % 2 == 1 {
		return s[n / 2]
	}
	return (s[n / 2 - 1] + s[n / 2]) / 2.0
}

fn boot_ci(rs []f64) [2]f64 {
	mut mt := mt_new(12345)
	n := rs.len
	mut meds := []f64{len: bootstrap_n}
	mut smp := []f64{len: n}
	for j in 0 .. bootstrap_n {
		for i in 0 .. n {
			smp[i] = rs[mt.draw_idx(n)]
		}
		meds[j] = median(smp)
	}
	meds.sort()
	return [meds[int(0.025 * f64(bootstrap_n))], meds[int(0.975 * f64(bootstrap_n)) - 1]]
}

// ---- row metrics helpers ----

fn toks(r &Row) f64 {
	mut ct := r.usage.completion_tokens or { 0.0 }
	if ct == 0.0 {
		ct = r.usage.completion or { 0.0 }
	}
	return ct
}

fn tps(r &Row) f64 {
	dt := r.dt or {
		eprintln('row missing dt and dt_s (python: KeyError)')
		exit(5)
	}
	return toks(r) / dt
}

fn d(r &Row, k string) f64 { return r.metrics_post[k] - r.metrics_pre[k] }

fn hot(r &Row) bool { return r.metrics_post['es_last_graph_bucket'] != 0.0 }

fn prompt_len(r &Row) f64 {
	mut pt := r.usage.prompt_tokens or { 0.0 }
	if pt == 0.0 {
		pt = r.usage.prompt or { 0.0 }
	}
	return pt
}

// ---- loading ----

fn load(path string) ([]Row, []Row) {
	lines := os.read_lines(path) or {
		eprintln('cannot read ${path}')
		exit(1)
	}
	mut metas := []Row{}
	mut rows := []Row{}
	for li, t in lines {
		if t.trim_space().len == 0 {
			continue
		}
		r := json2.decode[Row](t) or {
			eprintln('malformed json at line ${li + 1}')
			exit(5)
		}
		if r.meta != none {
			metas << r
		} else {
			rows << r
		}
	}
	mut gl := ''
	for i := metas.len - 1; i >= 0; i -= 1 {
		gm := metas[i].graphs or { '' }
		if gm.len > 0 {
			gl = if gm.to_upper().starts_with('ON') { 'ON' } else { 'OFF' }
			break
		}
	}
	for ri in 0 .. rows.len {
		mut r := rows[ri]
		if r.dt == none && r.dt_s != none {
			r.dt = r.dt_s
		}
		if gl.len > 0 && r.graphs == none {
			r.graphs = gl
		}
		if (r.leg or { '' }) == 'b' && r.gate == none {
			a := r.arm or { '' }
			if a == 'gon' {
				r.gate = 'ON'
			} else if a == 'goff' {
				r.gate = 'OFF'
			}
		}
		rows[ri] = r
	}
	return metas, rows
}

fn field_present(rows []Row, k string) bool {
	for r in rows {
		present := match k {
			'graphs' { r.graphs != none }
			'gate' { r.gate != none }
			'arm' { r.arm != none }
			'draft' { r.draft != none }
			else { false }
		}
		if present {
			return true
		}
	}
	return false
}

fn dim_val(r &Row, k string) string {
	return match k {
		'graphs' { pys_ptr(r.graphs) }
		'gate' { pys_ptr(r.gate) }
		'arm' { pys_ptr(r.arm) }
		'draft' { pys(r.draft) }
		else { 'None' }
	}
}

// group rows by dims; key = dims values joined on \x1f (order-preserving sort)
fn group(rows []Row, dims []string) map[string][]Row {
	mut g := map[string][]Row{}
	for r in rows {
		mut key := ''
		for i, k in dims {
			if i > 0 {
				key += '\x1f'
			}
			key += dim_val(r, k)
		}
		mut bk := g[key]
		bk << r
		g[key] = bk
	}
	return g
}

// ---- integrity ----

fn integrity(rows []Row) []Chk {
	mut checks := []Chk{}
	mut miss := []string{}
	for i, r in rows {
		for k in req_series {
			if !(k in r.metrics_pre) || !(k in r.metrics_post) {
				if miss.len < 6 {
					miss << '(${i}, ${qs(k)})'
				}
			}
		}
	}
	checks << Chk{'truth set complete on all rows (law 35)', miss.len == 0, if miss.len == 0 {
		'${rows.len} rows'
	} else {
		'rows [${miss.join(', ')}]…'
	}}
	mut mism := []i64{}
	mut mc := 0
	for i, r in rows {
		mut sa := 0.0
		mut sp := 0.0
		for s in sr_cs {
			sa += d(r, ka(s))
			sp += d(r, kp(s))
		}
		if sa != d(r, 'es_draft_accepted_total') || sp != d(r, 'es_draft_proposed_total') {
			mc += 1
			if mism.len < 8 {
				mism << i64(i)
			}
		}
	}
	checks << Chk{'tripwire: by-source sums == global counters', mc == 0, if mc == 0 {
		'0/${rows.len} mismatches'
	} else {
		'rows ${repr_ints(mism)}…'
	}}
	mut neg := []string{}
	neg_keys := ['es_draft_accepted_total', 'es_draft_proposed_total', 'es_rewinds_total',
		'es_replay_hits_total', 'es_completed_jobs_total']
	for i, r in rows {
		for k in neg_keys {
			if d(r, k) < 0 {
				if neg.len < 6 {
					neg << '(${i}, ${qs(k)})'
				}
			}
		}
	}
	checks << Chk{'windowed deltas non-negative', neg.len == 0, if neg.len == 0 {
		'ok'
	} else {
		'rows [${neg.join(', ')}]…'
	}}
	return checks
}

fn integrity_meta(metas []Row) []Chk {
	mut eng := []string{}
	mut ker := []string{}
	for m in metas {
		e := m.engine_sha12 or { '' }
		k := m.kernels_sha12 or { '' }
		if e.len > 0 && e !in eng {
			eng << e
		}
		if k.len > 0 && k !in ker {
			ker << k
		}
	}
	eng.sort()
	ker.sort()
	ok := eng.len == 1 && ker.len == 1
	return [Chk{'dual-hash meta present & constant', ok, 'engine=${repr_strs(eng)} kernels=${repr_strs(ker)}'}]
}

// ---- pairing ----

fn prowkey(v ?string, rd ?f64) string { return '${pys_ptr(v)}\x1f${pys(rd)}' }

fn group_by_pr(rows []Row) map[string]Row {
	mut m := map[string]Row{}
	for r in rows {
		m[prowkey(r.variant, r.round)] = r // python dict comp: last wins
	}
	return m
}

fn paired(a []Row, b []Row) ?Paired {
	ka_ := group_by_pr(a)
	kb_ := group_by_pr(b)
	mut ck := []string{}
	for k in ka_.keys() {
		if k in kb_ {
			ck << k
		}
	}
	if ck.len == 0 {
		return none
	}
	ck.sort()
	mut p := Paired{ counters_identical: true }
	mut rwv := map[string]f64{}
	mut tkv := map[string]f64{}
	for k in ck {
		ra := ka_[k]
		rb := kb_[k]
		va := pys_ptr(ra.variant)
		if !(va in p.order) {
			p.order << va
		}
		p.per[va] << tps(ra) / tps(rb)
		mut e := if va in p.fam_eng { p.fam_eng[va] } else { FamEng{} }
		e.n += 1
		if hot(ra) {
			e.nh += 1
		}
		la := pys_ptr(ra.launch)
		lb := pys_ptr(rb.launch)
		ta := (ra.launch or { '' }).len > 0
		tb := (rb.launch or { '' }).len > 0
		if ta && tb {
			if la == lb {
				e.inproc += 1
			} else {
				e.xlaunch += 1
				if hot(rb) {
					e.bleed += 1
				}
			}
		} else {
			e.unattested += 1
		}
		p.fam_eng[va] = e
		tr_a := [d(ra, 'es_draft_proposed_total'), d(ra, 'es_draft_accepted_total'),
			d(ra, 'es_rewinds_total')]
		tr_b := [d(rb, 'es_draft_proposed_total'), d(rb, 'es_draft_accepted_total'),
			d(rb, 'es_rewinds_total')]
		if tr_a != tr_b {
			p.counters_identical = false
		}
		if pys_ptr(ra.text) == pys_ptr(rb.text) {
			p.byte_identical += 1
		}
		rwv[va] += d(ra, 'es_rewinds_total')
		tkv[va] += toks(ra)
		p.n += 1
	}
	for v, x in rwv {
		mut den := tkv[v]
		if den < 1.0 {
			den = 1.0
		}
		p.on_rw[v] = x / den
	}
	return p
}

// ---- taxonomy ----

fn band(med f64, lo f64, bar f64) string {
	if med <= 0.996 {
		return 'REJECT'
	}
	if math.abs(math.log(med)) < 0.004 {
		return 'UNTESTED (in-noise)'
	}
	if med >= bar && lo > 1.0 {
		return 'PASS'
	}
	if lo <= 1.0 {
		return 'REALNESS-UNCONFIRMED (no promote; one in-window re-run)'
	}
	return 'REAL-BUT-SUB-BAR (no promote)'
}

fn score_pair(name string, pr ?Paired, bar f64, bucket bool, required []string) string {
	if pr == none {
		return '${name}: UNTESTED (no comparator leg)'
	}
	p := pr
	mut unengaged := map[string]string{}
	mut engaged := []string{}
	for v in p.order {
		e := p.fam_eng[v]
		if e.nh == 0 {
			unengaged[v] = 'G7-bucket (never hot 0/${e.n})'
		} else if e.nh * 2 <= e.n {
			unengaged[v] = 'G7-majority (${e.nh}/${e.n} ON rows hot)'
		} else if e.bleed > 0 {
			unengaged[v] = 'config-bleed (OFF hot on ${e.bleed}/${e.xlaunch} named cross-launch rows)'
		} else {
			engaged << v
		}
	}
	if !bucket && p.byte_identical == p.n && p.counters_identical {
		return '${name}: UNTESTED — arms are replicas (row-wise identical, ${p.byte_identical}/${p.n} pairs); knob never engaged (G7)'
	}
	mut uk := unengaged.keys()
	uk.sort()
	if bucket && engaged.len == 0 {
		mut parts := []string{}
		for v in uk {
			parts << '${v}: ${unengaged[v]}'
		}
		return '${name}: UNTESTED — graphs engagement failed: ${parts.join('; ')}'
	}
	mut lines := []string{}
	for v in uk {
		lines << '    ${v}: UNTESTED — engagement: ${unengaged[v]}'
	}
	mut vk := []string{}
	if bucket {
		vk = engaged.clone()
	} else {
		vk = p.per.keys()
	}
	vk.sort()
	mut grades := map[string]string{}
	for v in vk {
		rs := p.per[v]
		med := median(rs)
		ci := boot_ci(rs)
		mut g := band(med, ci[0], bar)
		mut guard := p.on_rw[v]
		if g == 'PASS' && guard > rewind_guard {
			g = 'FAIL (rewind guard: ${vs('%.2f', guard)} tok > ${vs('%.2f', rewind_guard)})'
		}
		grades[v] = g
		mut note := ''
		if bucket {
			e := p.fam_eng[v]
			cold := if e.xlaunch == 0 && e.inproc > 0 {
				'n/a — in-process flip'
			} else if e.xlaunch > 0 {
				'ok (0/${e.xlaunch} cross-launch)'
			} else {
				'unattested rows only; relying on boot-#3 meta echo'
			}
			note = ' ON-hot ${e.nh}/${e.n}, OFF-cold: ${cold}'
		}
		lines << vs('    %s: %s med=%.4f CI95=[%.4f,%.4f] n=%d on_rew/tok=%.2f%s', v, g,
			med, ci[0], ci[1], rs.len, guard, note)
	}
	mut gk := grades.keys()
	gk.sort()
	mut req := []string{}
	mut info := []string{}
	for v in gk {
		if v in required {
			req << v
		} else {
			info << v
		}
	}
	mut overall := 'informational'
	if req.len > 0 {
		mut distinct := []string{}
		for v in req {
			if grades[v] !in distinct {
				distinct << grades[v]
			}
		}
		overall = if distinct.len > 1 {
			'SPLIT — never averaged'
		} else {
			'ALL-REQUIRED ${grades[req[0]]}'
		}
	}
	mut body := lines.join('\n') + '\n'
	if info.len > 0 {
		body += '    [informational, not required: ${info.join(',')}]\n'
	}
	return vs('%s: %s (bar %.2f)\n%s', name, overall, bar, body)
}

// ---- §5b overlay fit ----

fn ols(xs []f64, ys []f64) ?Fit {
	n := xs.len
	mut sx := 0.0
	mut sy := 0.0
	for x in xs {
		sx += x
	}
	for y in ys {
		sy += y
	}
	mx := sx / f64(n)
	my := sy / f64(n)
	mut sxx := 0.0
	mut sxy := 0.0
	for i in 0 .. n {
		dx := xs[i] - mx
		sxx += dx * dx
		sxy += dx * (ys[i] - my)
	}
	if sxx == 0 {
		return none
	}
	b := sxy / sxx
	a := my - b * mx
	mut resid := []f64{}
	for i in 0 .. n {
		resid << ys[i] - (a + b * xs[i])
	}
	return Fit{a, b, resid}
}
