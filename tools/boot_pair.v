module main

// §5b boot-pair grader — V port of the ratified `score_boot_pair.py` (@bc7a4e0 semantics).
// Pairs ON/OFF boot leg-G rows per (variant, tier); per-pair speed ratio =
// (completion_tokens/dt_s)_on / same_off; cell verdicts via the ratified taxonomy
// (ceiling 9ae9266):
//   |ln(med)| < 0.004  -> UNTESTED (in-noise)     med <= 0.996 -> REJECT
//   0.996 < med < 1.15 -> REAL-BUT-SUB-BAR if bootstrap CI excludes 1.0 else SUB-BAR(in-ci-1.0)
//   med >= 1.15        -> PASS if CI_lo > 1.0 else SUB-BAR(ci straddles)
// Cell CI: 2000 median-of-n bootstraps, Python random.Random(MT19937, seed 0xB0A)
// replicated exactly (init_genrand; random() = 27+26-bit combine; random.choices
// equal-weight index rule idx = floor(n*rand())-1 with -1 wrapping to n-1), so
// knife-edge cells (equal medians landing REAL-BUT-SUB-BAR vs SUB-BAR(in-ci-1.0))
// reproduce byte-for-byte.
// Drift guard: ON-cell median tok/s by round-order halves must agree within 10 %,
// else DRIFT(on-half). Unequal cell counts flag ASYM(n_on/n_off) and grade over the
// zipped pairs only. Per-pair ROUND IDENTITY is asserted (hard abort rc 1).
// leg-R rows pass through as raw stats (rider C-A-C priced separately downstream).
// JSON via typed structs through std json2 (Human ruling message:a991c27c) — no
// string surgery; unparsable lines are skipped silently like the Python original
// (counted to stderr). Formatting via strconv.v_sprintf with the ORIGINAL Python
// %-format strings for byte-parity.
//
// Usage: boot_pair ON.jsonl OFF.jsonl        (exit 2 on bad argv)
// Certification pair (byte-identical verdicts vs python @bc7a4e0, 2026-12-08):
//   ON  = sm89-host:~/Repos/engine-synthesis-v/proofs_legacy_untracked/boot4_graphson/runs.jsonl
//   OFF = sm89-host:~/Repos/engine-synthesis-v/proofs_legacy_untracked/boot5_graphsoff/runs.jsonl
// Golden table at tools/goldens/boot_pair_cert_expected.txt.

import os
import json2
import math
import strconv

const tax_in = 0.004
const rej_bar = 0.996
const pass_bar = 1.15
const drift_tol = 0.10

struct Row {
	leg     string
	variant string
	tier    string
	round   i64
	arm     string
	dt_s    f64
	usage   Usage
	eng     map[string]f64
}

struct Usage {
	completion_tokens i64
}

// python repr() parity for json float values (counters arrive as e.g. 88.0)
fn pyf(v f64) string {
	return '${v}'
}

fn pyopt(emap map[string]f64, key string) string {
	if key in emap {
		return pyf(emap[key])
	}
	return 'None'
}

fn vs(fmt string, args ...voidptr) string {
	return unsafe { strconv.v_sprintf(fmt, ...args) }
}

// ---- statistics ----

fn median(xs []f64) f64 {
	mut s := xs.clone()
	s.sort()
	n := s.len
	if n % 2 == 1 {
		return s[n / 2]
	}
	return (s[n / 2 - 1] + s[n / 2]) / 2.0
}

// ---- Python random.MT19937 replication (seed 0xB0A) ----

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

// random.choices(population, k=1) index rule for equal weights (bisect on [1..n]):
fn (mut mt Mt) choice_idx(n int) int {
	x := f64(n) * mt.drand()
	y := int(x)
	if y == 0 {
		return n - 1
	}
	return y - 1
}

// ---- loading ----

fn load(path string) ([]Row, int) {
	lines := os.read_lines(path) or {
		eprintln('cannot read ${path}')
		exit(1)
	}
	mut rows := []Row{}
	mut skipped := 0
	for t in lines {
		if t.trim_space().len == 0 {
			continue
		}
		r := json2.decode[Row](t) or {
			skipped += 1
			continue
		}
		if r.leg.len == 0 {
			continue // meta row
		}
		rows << r
	}
	return rows, skipped
}

fn toks(r Row) ?f64 {
	comp := r.usage.completion_tokens
	if r.dt_s > 0 && comp > 0 {
		return f64(comp) / r.dt_s
	}
	return none
}

fn sort_by_round(mut a []Row) {
	for i in 1 .. a.len {
		mut j := i
		for j > 0 && a[j].round < a[j - 1].round {
			tmp := a[j]
			a[j] = a[j - 1]
			a[j - 1] = tmp
			j -= 1
		}
	}
}

fn cell_grade(rs []f64) (string, string) {
	if rs.len < 2 {
		return 'UNTESTED', 'n<2'
	}
	med := median(rs)
	mut mt := mt_new(0xB0A)
	n := rs.len
	mut cis := []f64{len: 2000}
	mut samp := []f64{len: n}
	for it in 0 .. 2000 {
		for j in 0 .. n {
			samp[j] = rs[mt.choice_idx(n)]
		}
		cis[it] = median(samp)
	}
	cis.sort()
	ci_lo := cis[int(0.025 * 2000)]
	ci_hi := cis[int(0.975 * 2000)]
	if math.abs(math.log(med)) < tax_in {
		return 'UNTESTED', 'in-noise'
	}
	if med <= rej_bar {
		return 'REJECT', ''
	}
	if med < pass_bar {
		if ci_lo > 1.0 || ci_hi < 1.0 {
			return 'REAL-BUT-SUB-BAR', ''
		}
		return 'SUB-BAR(in-ci-1.0)', ''
	}
	if ci_lo > 1.0 {
		return 'PASS', ''
	}
	return 'SUB-BAR(ci straddles)', ''
}

fn main() {
	if os.args.len != 3 {
		println('usage: boot_pair ON.jsonl OFF.jsonl')
		exit(2)
	}
	on_raw, skip_on := load(os.args[1])
	off_raw, skip_off := load(os.args[2])
	if skip_on + skip_off > 0 {
		eprintln('skipped unparsable lines: on=${skip_on} off=${skip_off}')
	}

	mut out := ''
	out += vs('%-4s %-4s %6s %6s %8s %-22s %s\n', 'var', 'tier', 'n_on', 'n_off', 'med_rtio',
		'grade', 'flags')

	// union of leg-G cells, sorted by (variant, tier) like Python tuple sort
	mut kmap := map[string]bool{}
	mut gcount := 0
	for side in [on_raw, off_raw] {
		for r in side {
			if r.leg == 'g' {
				kmap[r.variant + '\x1f' + r.tier] = true
				gcount += 1
			}
		}
	}
	if gcount == 0 {
		eprintln('vacuous: no leg-G rows in either input')
		exit(1)
	}
	mut keys := kmap.keys()
	keys.sort()

	for k in keys {
		parts := k.split('\x1f')
		var_v, tier_v := parts[0], parts[1]
		mut o := []Row{}
		mut f := []Row{}
		for r in on_raw {
			if r.leg == 'g' && r.variant == var_v && r.tier == tier_v {
				o << r
			}
		}
		for r in off_raw {
			if r.leg == 'g' && r.variant == var_v && r.tier == tier_v {
				f << r
			}
		}
		mut po := o.clone()
		mut pf := f.clone()
		sort_by_round(mut po)
		sort_by_round(mut pf)
		mut ratios := []f64{}
		mut flags := []string{}
		if po.len != pf.len {
			flags << 'ASYM(${po.len}/${pf.len})'
		}
		mut nzip := po.len
		if pf.len < nzip {
			nzip = pf.len
		}
		for i in 0 .. nzip {
			if po[i].round != pf[i].round {
				eprintln('pair round identity mismatch in (${var_v},${tier_v}): ${po[i].round} vs ${pf[i].round}')
				exit(1)
			}
			ta := toks(po[i]) or {
				continue
			}
			tb := toks(pf[i]) or {
				continue
			}
			ratios << ta / tb
		}
		if ratios.len == 0 {
			out += vs('%-4s %-4s %6d %6d %8s %-22s %s\n', var_v, tier_v, o.len, f.len, '-',
				'UNTESTED', flags.join(' '))
			continue
		}
		half := po.len / 2
		mut mo1 := []f64{}
		mut mo2 := []f64{}
		for i in 0 .. po.len {
			tv := toks(po[i]) or {
				continue
			}
			if i < half {
				mo1 << tv
			} else {
				mo2 << tv
			}
		}
		if mo1.len > 0 && mo2.len > 0 {
			mut denom := median(mo1)
			if denom < 1e-9 {
				denom = 1e-9
			}
			if math.abs(median(mo1) - median(mo2)) / denom > drift_tol {
				flags << 'DRIFT(on-half)'
			}
		}
		grade, note := cell_grade(ratios)
		out += vs('%-4s %-4s %6d %6d %8.3f %-22s %s %s\n', var_v, tier_v, o.len, f.len,
			median(ratios), grade, note, flags.join(' '))
	}

	// leg R rider rows: pair SAME (variant, round) ctl-vs-rider, never cross-variant
	for i2 in 0 .. 2 {
		name := if i2 == 0 { 'ON-boot' } else { 'OFF-boot' }
		rows := if i2 == 0 { on_raw } else { off_raw }
		mut rr := []Row{}
		for r in rows {
			if r.leg == 'r' {
				rr << r
			}
		}
		if rr.len == 0 {
			continue
		}
		out += '\nleg R ${name}: ${rr.len} rows\n'
		mut ctl := map[string]Row{}
		mut rid := map[string]Row{}
		mut ks := []string{}
		for r in rr {
			key := '${r.variant}\x1f${r.round}'
			if !(key in ks) {
				ks << key
			}
			if r.arm == 'ctl' {
				ctl[key] = r
			} else if r.arm == 'rider' {
				rid[key] = r
			}
		}
		ks.sort() // data has <=9 rounds/cell; '\x1f' < digits, matches Python tuple order
		for kk in ks {
			if !(kk in ctl) || !(kk in rid) {
				continue
			}
			c := ctl[kk]
			q := rid[kk]
			tc := toks(c) or {
				continue
			}
			tr := toks(q) or {
				continue
			}
			kp := kk.split('\x1f')
			gs := if 'gs_mtp_ride_acc' in q.eng { pyf(q.eng['gs_mtp_ride_acc']) } else { 'n/a' }
			out += vs('  %s rnd%s ctl=%.1f rider=%.1f tok/s ratio=%.3f acc_d %s->%s gs_ride_acc=%s\n',
				kp[0], kp[1], tc, tr, tr / tc, pyopt(c.eng, 'acc_d'), pyopt(q.eng, 'acc_d'), gs)
		}
	}
	print(out)
}
