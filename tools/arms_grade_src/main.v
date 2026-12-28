module main

import os
import math
import crypto.sha256

struct TierCells {
mut:
	keep  map[string][]Row
	drop  map[string]i64
	order []string
}

fn tier_cells(rows []Row, min_rows int) TierCells {
	mut tc := TierCells{}
	for r in rows {
		key := '${pys_ptr(r.arm)}\x1f${pys(prompt_len(r))}'
		if !(key in tc.keep) {
			tc.order << key
		}
		mut tb := tc.keep[key]
		tb << r
		tc.keep[key] = tb
	}
	for k in tc.order {
		if tc.keep[k].len < min_rows {
			tc.drop[k] = i64(tc.keep[k].len)
		}
	}
	return tc
}

fn tier_fit(rows []Row, label string, min_rows int) (string, map[string]Fit) {
	mut out := ['== CEILING §5b OVERLAY FIT (${label}) — diagnostic-only; basis: tps=comp/dt per row ==']
	tc := tier_cells(rows, min_rows)
	if tc.drop.len > 0 {
		mut disp := []string{}
		for k in tc.drop.keys() {
			ps := k.split('\x1f')
			disp << "('${ps[0]}', ${ps[1]})"
		}
		// sorted(dropped.items(), key=str)[:12] — repr strings sort identically
		disp.sort()
		if disp.len > 12 {
			disp = disp[0..12]
		}
		out << '  cells below ${min_rows} rows EXCLUDED: [${disp.join(', ')}]'
	}
	// per (arm,tier) median rate
	mut rates := map[string]f64{}
	mut arm_tiers := map[string][]string{}
	for k in tc.order {
		if k in tc.drop {
			continue
		}
		idx := tc.keep[k]
		ps := k.split('\x1f')
		mut t := []f64{}
		for r in idx {
			t << tps(r)
		}
		rates[k] = median(t)
		arm := ps[0]
		lk := ps[1]
		if lk !in arm_tiers[arm] {
			arm_tiers[arm] << lk
		}
	}
	mut fits := map[string]Fit{}
	mut arms := arm_tiers.keys()
	arms.sort()
	for arm in arms {
		tkeys := sortnum(arm_tiers[arm])
		mut tiers_i := []i64{}
		for lk in tkeys {
			tiers_i << i64(lk.f64())
		}
		head := '  arm ${vs('%-10s', arm)} tiers=${repr_ints(tiers_i)}'
		if tkeys.len < 2 {
			out << '${head} -> DEGENERATE (zero x-variance; constant/marginal split unidentifiable — fixed-length probe, per §5b)'
			continue
		}
		tf := f64(tiers_i[tiers_i.len - 1])
		t0 := f64(tiers_i[0])
		if tf < 4 * t0 || tf - t0 < 256 {
			out << '${head} -> DEGENERATE (incidental jitter, not overlay tiers; need >=4x and >=256 tok spread — refusing noise-amplified slope)'
			continue
		}
		mut xs := []f64{}
		mut ys := []f64{}
		for lk in tkeys {
			xs << lk.f64() / 1000.0
			ys << 1000.0 / rates['${arm}\x1f${lk}']
		}
		f := ols(xs, ys)
		if f == none {
			out << '  arm ${vs('%-10s', arm)} -> DEGENERATE (collapsed tier abscissa)'
			continue
		}
		ff := f or { Fit{} }
		fits[arm] = ff
		mut cells_disp := []string{}
		for lk in tkeys {
			cells_disp << '(${i64(lk.f64())}, ${tc.keep['${arm}\x1f${lk}'].len})'
		}
		mut rd := []string{}
		for x in ff.resid {
			rd << vs('%.3f', x)
		}
		out << '  arm ${vs('%-10s', arm)} cells=[${cells_disp.join(', ')}] | a=${vs('%.3f', ff.a)} ms/tok (const overhead) b=${vs('%.4f', ff.b)} ms/tok/Ktok (KV marginal) | resid_ms=${repr_quoted(rd)}'
	}
	mut fk := fits.keys()
	fk.sort()
	for i in 0 .. fk.len {
		for j in i + 1 .. fk.len {
			dv := fits[fk[i]].a - fits[fk[j]].a
			out << '  cross-arm delta a(${fk[i]})-a(${fk[j]})=${vs('%+.3f', dv)} ms/tok (nsys cuda_api_sum cross-check threshold: >=1.5 chain-dominant; <1.0 escalate to memcpy/sync-tail)'
		}
	}
	out << '  NOTE: pairs restricted to same tier downstream; never a counted improvement.'
	return out.join('\n'), fits
}

// ---- rider pricing ----

fn rider_pricing(rows []Row) string {
	mut out := ['== RIDER PRICING (I-2/I-5 pre-reg I4-PRICING-PREREG; exploratory flag governs) ==']
	mut acc := map[string]f64{}
	mut prop := map[string]f64{}
	for s in sr_cs {
		mut a := 0.0
		mut p := 0.0
		for r in rows {
			a += d(r, ka(s))
			p += d(r, kp(s))
		}
		acc[s] = a
		prop[s] = p
	}
	mut pop := []string{}
	for s in sr_cs {
		if prop[s] > 0 {
			pop << s
		}
	}
	tail := if pop.len < 2 {
		' -> single/zero-source: pricing NO-GO (unchanged ruling)'
	} else {
		''
	}
	pop_disp := if pop.len > 0 { repr_strs(pop) } else { 'NONE' }
	out << '  populated sources: ${pop_disp}${tail}'
	mut comp := 0.0
	for r in rows {
		comp += toks(r)
	}
	mut acpt := 0.0
	for s in sr_cs {
		acpt += acc[s]
	}
	mut fwd := comp - acpt
	if fwd < 1 {
		fwd = 1
	}
	mut rh := 0.0
	for r in rows {
		rh += d(r, 'es_replay_hits_total')
	}
	est := rh / fwd
	out << '  pooled: comp=${fi(comp)} acc=${fi(acpt)} fwd_equiv=${fi(fwd)} step_estimator=${vs('%.4f', est)} (canon 0.0316, boot2 re-fit 0.0433 — cite which applies)'
	for s in pop {
		mut pa_den := acc[s]
		if pa_den < 1 {
			pa_den = 1
		}
		pa := prop[s] / pa_den
		ev := if est > 0 { acc[s] / math.max(prop[s] * est, 1e-9) } else { math.nan() }
		mut sh_den := acpt
		if sh_den < 1 {
			sh_den = 1
		}
		share := acc[s] / sh_den
		out << vs('  %-11s acc=%6.0f prop=%7.0f p/a=%.2f EV≈%.1f accepted/extra-fwd share=%.3f',
			s, acc[s], prop[s], pa, ev, share)
	}
	if pop.len >= 2 {
		mut kbest := pop[0]
		mut kbv := -1.0
		for s in pop {
			mut den := prop[s]
			if den < 1 {
				den = 1
			}
			sc := acc[s] / den
			if sc > kbv {
				kbv = sc
				kbest = s
			}
		}
		out << '  k*(EV-max)=${kbest} — per-cell trigger |k*-used|/used>=0.25 evaluated at grade time per (family,tier) once boot-4 rows carry template/arm columns'
	}
	return out.join('\n')
}

// ---- boot-schema leg report ----

fn leg_report(rows []Row) {
	println('\n== LEG REPORT (boot schema; no grading effect) ==')
	mut leg_keys := []string{}
	mut legs := map[string]map[string][]Row{}
	for r in rows {
		lg := r.leg or { '' }
		if lg.len == 0 {
			continue
		}
		if !(lg in legs) {
			legs[lg] = map[string][]Row{}
			leg_keys << lg
		}
		armk := pys_ptr(r.arm)
		mut lbk := legs[lg][armk]
		lbk << r
		legs[lg][armk] = lbk
	}
	leg_keys.sort()
	for lg in leg_keys {
		mut arm_map := legs[lg]
		mut arms := arm_map.keys()
		arms.sort()
		for arm in arms {
			rs := arm_map[arm]
			mut prop := 0.0
			mut acc := 0.0
			mut rew := 0.0
			for r in rs {
				prop += if 'prop_d' in r.eng {
					r.eng['prop_d']
				} else {
					d(r, 'es_draft_proposed_total')
				}
				acc += if 'acc_d' in r.eng {
					r.eng['acc_d']
				} else {
					d(r, 'es_draft_accepted_total')
				}
				rew += if 'rew_d' in r.eng { r.eng['rew_d'] } else { d(r, 'es_rewinds_total') }
			}
			mut texts := []Row{}
			for r in rs {
				mut pos := texts.len
				for pos > 0 && txt_lt(r, texts[pos - 1]) {
					pos -= 1
				}
				texts.insert(pos, r)
			}
			mut joined := []string{}
			for r in texts {
				joined << pys_ptr(r.text)
			}
			fp := hex_of(sha256.sum256(joined.join('\n').bytes()))[0..12]
			println(vs('  leg(%s) arm=%-5s n=%-3d prop=%.0f acc=%.0f rew=%.0f text_fp=%s', lg,
				arm, rs.len, prop, acc, rew, fp))
		}
		for i in 0 .. arms.len {
			for j in i + 1 .. arms.len {
				mut ma := map[string]string{}
				for r in arm_map[arms[i]] {
					ma[prowkey(r.variant, r.round)] = pys_ptr(r.text)
				}
				mut mb := map[string]string{}
				for r in arm_map[arms[j]] {
					mb[prowkey(r.variant, r.round)] = pys_ptr(r.text)
				}
				mut common := 0
				mut ident := 0
				for k, tv in ma {
					if k in mb {
						common += 1
						if mb[k] == tv {
							ident += 1
						}
					}
				}
				println('    byte-identity ${arms[i]} vs ${arms[j]}: ${ident}/${common} pairs identical (keyed variant,round)')
			}
		}
	}
}

// ---- analysis ----

fn analyze(rows []Row, extra_dims []string, md string) int {
	println('== INTEGRITY ==')
	checks := integrity(rows)
	mut fails := 0
	for c in checks {
		println('  [${if c.ok { 'PASS' } else { 'FAIL' }}] ${c.name} — ${c.det}')
		if !c.ok {
			fails += 1
		}
	}
	if fails > 0 {
		println('GRADES VOID: ${fails} integrity failures')
		return fails
	}
	mut required := []string{}
	for r in rows {
		v := pys_ptr(r.variant)
		if d(r, 'es_draft_proposed_total') > 0 && v !in required {
			required << v
		}
	}
	mut dims := extra_dims.clone()
	if dims.len == 0 {
		for k in ['graphs', 'gate', 'arm', 'draft'] {
			if field_present(rows, k) {
				dims << k
			}
		}
	}
	println('\n== GROUPS (${dims.join(',')}) ==')
	leg_report(rows)
	g := group(rows, dims)
	mut gk := g.keys()
	gk.sort()
	for key in gk {
		mut t := []f64{}
		for r in g[key] {
			t << tps(r)
		}
		mn := median(t)
		println(vs('  %-40s n=%d med_tok_s=%.1f', key, g[key].len, mn))
	}
	println('\n== PRE-REGISTERED BARS (per-family; SPLIT never averaged; CI = ${bootstrap_n}-resample bootstrap) ==')
	// graphs ON-vs-OFF
	if 'graphs' in dims {
		gg := group(rows, ['graphs'])
		mut on := []Row{}
		mut off := []Row{}
		for key, v in gg {
			if key == 'ON' {
				on = v.clone()
			} else if key == 'OFF' {
				off = v.clone()
			}
		}
		pr := if gg.len > 0 { paired(on, off) } else { none }
		println(score_pair('graphs ON-vs-OFF', pr, graph_bar, true, required))
	}
	ga := group(rows, ['arm'])
	if 'spec' in ga && 'seq' in ga {
		println(score_pair('spec-vs-seq', paired(ga['spec'], ga['seq']), spec_bar, false, required))
	}
	gt := group(rows, ['gate'])
	if 'ON' in gt && 'OFF' in gt {
		println(score_pair('leg-(b) gate ON-vs-OFF', paired(gt['ON'], gt['OFF']), multirow_bar,
			false, required))
	}
	println('\n== SOURCE SHARES ==')
	mut acc := map[string]f64{}
	mut prop := map[string]f64{}
	mut ta := 0.0
	mut tp := 0.0
	for s in sr_cs {
		mut a := 0.0
		mut p := 0.0
		for r in rows {
			a += d(r, ka(s))
			p += d(r, kp(s))
		}
		acc[s] = a
		prop[s] = p
		ta += a
		tp += p
	}
	for s in sr_cs {
		mut share := 0.0
		if ta != 0 {
			share = acc[s] / ta * 100
		}
		println(vs('  %-11s acc=%6.0f (%5.1f%%) prop=%7.0f', s, acc[s], share, prop[s]))
	}
	mut nonzero := []string{}
	for s in sr_cs {
		if acc[s] != 0 {
			nonzero << s
		}
	}
	gate_txt := if nonzero.len == 1 && nonzero[0] == 'replay' {
		'FAIL — single-source (replay only) => I-5 scope=round-policy'
	} else {
		'non-trivial multi-source present'
	}
	println('  >=2-source gate: ${gate_txt}')
	if tp != 0 {
		mut ar := ta / tp
		println('  acc_rate=${vs('%.4f', ar)}')
	}
	println('\n== STEP PRICING (pooled) ==')
	mut comp := 0.0
	mut acpt := 0.0
	mut propg := 0.0
	mut rh := 0.0
	mut rw := 0.0
	mut msk := 0.0
	for r in rows {
		comp += toks(r)
		acpt += d(r, 'es_draft_accepted_total')
		propg += d(r, 'es_draft_proposed_total')
		rh += d(r, 'es_replay_hits_total')
		rw += d(r, 'es_rewinds_total')
		msk += d(r, 'es_mtp_skipped_steps_total')
	}
	pc := if comp != 0 { propg / comp } else { math.nan() }
	pa2 := if acpt != 0 { propg / acpt } else { math.inf(1) }
	ap := if propg != 0 { acpt / propg } else { 0.0 }
	mut fwd := comp - acpt
	if fwd < 1 {
		fwd = 1
	}
	tpf := comp / fwd
	println('  proposed/completion=${vs('%.3f', pc)} proposed/accepted=${vs('%.2f', pa2)} chain=${vs('%.2f', ap)} tok/round tokens_per_forward=${vs('%.4f', tpf)} (=comp/(comp-acc); ceiling §5 ā)')
	rt := rw / comp
	est := rh / fwd
	println('  rewinds/token=${vs('%.2f', rt)} estimator d_replay_hits/(dcomp-dacc)=${vs('%.4f', est)} mtp_skip=${vs('%.0f', msk)} replay_hits=${vs('%.0f', rh)}')
	println('\n== VARIANT-FAMILY STRATIFICATION (mandatory — mix-shift guard) ==')
	// fam keyed (variant, class), python-insertion order preserved
	mut fam_keys := []string{}
	mut fam := map[string]FamAgg{}
	for r in rows {
		klass := if d(r, 'es_draft_proposed_total') > 0 { 'replay-active' } else { 'inert' }
		fk := '${pys_ptr(r.variant)}\x1f${klass}'
		if !(fk in fam) {
			fam_keys << fk
		}
		mut f := fam[fk]
		f.n += 1
		f.comp += toks(r)
		f.acc += d(r, 'es_draft_accepted_total')
		f.prop += d(r, 'es_draft_proposed_total')
		f.rw += d(r, 'es_rewinds_total')
		f.rh += d(r, 'es_replay_hits_total')
		f.t << tps(r)
		fam[fk] = f
	}
	mut sorted_keys := fam_keys.clone()
	sorted_keys.sort() // python sorted on (variant, class) tuples — encoded join
	for fk in sorted_keys {
		f := fam[fk]
		ps := fk.split('\x1f')
		v := ps[0]
		class := ps[1]
		mn := median(f.t)
		mut rwden := f.comp
		if rwden < 1 {
			rwden = 1
		}
		println(vs('  %-3s %-13s n=%d med_tok_s=%7.1f acc=%5.0f prop=%6.0f rewinds=%6.0f rewinds/tok=%5.2f',
			v, class, f.n, mn, f.acc, f.prop, f.rw, (f.rw / rwden)))
	}
	// byfam insertion order = fam.items() encounter order
	mut bf_keys := []string{}
	mut byfam := map[string]i64{}
	for fk in fam_keys {
		f := fam[fk]
		class := fk.split('\x1f')[1]
		if !(class in byfam) {
			bf_keys << class
			byfam[class] = 0
		}
		byfam[class] += i64(f.comp)
	}
	println('  family token weights: ${repr_dict_od(bf_keys, byfam)} — any cross-arm effect must be compared WITHIN family, not pooled')
	if md.len > 0 {
		os.write_file(md, '# score_arm_set report\nrows=${rows.len} · integrity CLEAN\n') or {
			eprintln('cannot write md ${md}')
		}
	}
	return 0
}

struct FamAgg {
mut:
	n    int
	comp f64
	acc  f64
	prop f64
	rw   f64
	rh   f64
	t    []f64
}

// ---- selftest ----

fn hunt(mut rowset []Row) bool {
	// ctx: (leg,graphs,gate) -> arm -> row indices into mutable rowset
	arm_of := fn (r &Row) string { return pys_ptr(r.arm) }
	leg_of := fn (r &Row) string { return pys_ptr(r.leg) }
	graphs_of := fn (r &Row) string { return pys_ptr(r.graphs) }
	gate_of := fn (r &Row) string { return pys_ptr(r.gate) }
	mut parts := map[string][]int{} // key -> row indices (mutable rowset by index)
	mut part_order := []string{}
	for i, r in rowset {
		key := '(${leg_of(r)}, ${graphs_of(r)}, ${gate_of(r)})'
		if !(key in parts) {
			parts[key] = []int{}
			part_order << key
		}
		parts[key] << i
	}
	part_order.sort() // python sorted(ctx, key=str) — tuple reprs sort lexically
	for key in part_order {
		mut names := []string{}
		for i in parts[key] {
			a := arm_of(rowset[i])
			if a !in names {
				names << a
			}
		}
		names.sort()
		for i in 0 .. names.len {
			for j in i + 1 .. names.len {
				mut ka_ := map[string]int{}
				mut kb_ := map[string]int{}
				for x in parts[key] {
					if arm_of(rowset[x]) == names[i] {
						ka_[prowkey(rowset[x].variant, rowset[x].round)] = x
					} else if arm_of(rowset[x]) == names[j] {
						kb_[prowkey(rowset[x].variant, rowset[x].round)] = x
					}
				}
				mut common := []string{}
				for k in ka_.keys() {
					if k in kb_ {
						common << k
					}
				}
				if common.len < 2 {
					continue
				}
				common.sort()
				mut sa := 0.0
				mut sb := 0.0
				for k in common {
					sa += d(rowset[ka_[k]], 'es_rewinds_total')
					sb += d(rowset[kb_[k]], 'es_rewinds_total')
				}
				if sa != sb {
					continue
				}
				mut ra := []Row{}
				mut rb := []Row{}
				for k in common {
					ra << rowset[ka_[k]]
					rb << rowset[kb_[k]]
				}
				if pr := paired(ra, rb) {
					if !pr.counters_identical {
						return true
					}
				}
				mut hit := ''
				for k in common {
					if d(rowset[ka_[k]], 'es_rewinds_total') == d(rowset[kb_[k]], 'es_rewinds_total') {
						hit = k
						break
					}
				}
				if hit.len == 0 {
					continue
				}
				mut donor := ''
				for k in common {
					if k != hit {
						donor = k
						break
					}
				}
				// within-A compensating +7/-7 (pair-sum stays equal)
				hi := ka_[hit]
				di := ka_[donor]
				mut mh := rowset[hi].metrics_post.clone()
				mut md := rowset[di].metrics_post.clone()
				old_h := mh['es_rewinds_total']
				old_d := md['es_rewinds_total']
				mh['es_rewinds_total'] = old_h + 7
				md['es_rewinds_total'] = old_d - 7
				rowset[hi].metrics_post = mh
				rowset[di].metrics_post = md
				mut sa2 := 0.0
				mut sb2 := 0.0
				for k in common {
					sa2 += d(rowset[ka_[k]], 'es_rewinds_total')
					sb2 += d(rowset[kb_[k]], 'es_rewinds_total')
				}
				mut ra2 := []Row{}
				mut rb2 := []Row{}
				for k in common {
					ra2 << rowset[ka_[k]]
					rb2 << rowset[kb_[k]]
				}
				mut hitnow := false
				if pr2 := paired(ra2, rb2) {
					hitnow = !pr2.counters_identical
				}
				if sa2 == sb2 && hitnow {
					return true
				}
				// undo, keep hunting
				mut uh := rowset[hi].metrics_post.clone()
				uh['es_rewinds_total'] = uh['es_rewinds_total'] - 7
				rowset[hi].metrics_post = uh
				mh['es_rewinds_total'] = old_h
				mut ud := rowset[di].metrics_post.clone()
				ud['es_rewinds_total'] = ud['es_rewinds_total'] + 7
				rowset[di].metrics_post = ud
			}
		}
	}
	return false
}

fn mk_synth_row(arm string, l f64, i int, a_ms f64, b_ms f64) Row {
	rate := 1000.0 / (a_ms + b_ms * l / 1000.0 + 0.001 * f64((i * 7) % 5))
	mut r := Row{}
	r.arm = arm
	r.variant = 'V1'
	r.round = f64(i)
	r.dt = 128.0 / rate
	mut u := Usage{}
	u.completion_tokens = 128.0
	u.prompt_tokens = l
	r.usage = u
	return r
}

fn fire(mut ks []string, mut vals map[string]bool, k string, v bool) {
	ks << k
	vals[k] = v
}

fn selftest(rows []Row) bool {
	mut fired_k := []string{}
	mut fired_v := map[string]bool{}
	// 1 flipped by-source value
	mut t1 := rows.clone()
	if t1.len > 0 {
		mut m := t1[0].metrics_post.clone()
		m[ka('replay')] = m[ka('replay')] + 1
		t1[0].metrics_post = m
	}
	mut any1 := false
	for c in integrity(t1) {
		if !c.ok {
			any1 = true
		}
	}
	fire(mut fired_k, mut fired_v, 'flipped by-source value', any1)
	// 2 stripped truth-set field
	if rows.len > 0 {
		mut t2 := rows.clone()
		i := t2.len / 2
		mut m2 := t2[i].metrics_post.clone()
		m2.delete('es_gs_chain_tokens_total')
		t2[i].metrics_post = m2
		mut any2 := false
		for c in integrity(t2) {
			if !c.ok {
				any2 = true
			}
		}
		fire(mut fired_k, mut fired_v, 'stripped truth-set field', any2)
	}
	// 3 compensating-deltas hunt: synthetic fixture fires by construction
	ck_lbl := 'compensating deltas hunt: synthetic two-arm fixture (+7/-7 flips row-wise screen)'
	mut synth := []Row{}
	for a in ['gon', 'goff'] {
		for i in 0 .. 4 {
			mut r := Row{}
			r.leg = 'g'
			r.graphs = 'on'
			r.gate = 'x'
			r.arm = a
			r.variant = 'V1'
			r.round = f64(i)
			r.dt = 1.0
			mut u := Usage{}
			u.completion_tokens = 128.0
			u.prompt_tokens = 4030.0
			r.usage = u
			synth << r
		}
	}
	mut sc := synth.clone()
	fire(mut fired_k, mut fired_v, ck_lbl, hunt(mut sc))
	mut rc := rows.clone()
	if hunt(mut rc) {
		println('  [INFO] real-file hunt caught a pre-existing compensating mask')
	}
	// 4 clean control
	mut allgreen := true
	for c in integrity(rows) {
		if !c.ok {
			allgreen = false
		}
	}
	fire(mut fired_k, mut fired_v, 'clean control stays green', allgreen)
	// 5 taxonomy band edges
	edge_med := [1.0039, 0.996, 1.10, 1.15, 1.20, 1.20]
	edge_lo := [0.999, 0.99, 1.03, 1.02, 0.999, 1.001]
	edge_names := ['ln|0.0039 -> UNTESTED', '0.996 -> REJECT', '1.10 w/ CI excl 1 -> REAL-BUT-SUB-BAR',
		'1.15 exactly, CI lo>1 -> PASS', '1.20 median, CI straddles 1.0 -> REALNESS-UNCONFIRMED',
		'1.20 median, CI lo 1.001 -> PASS']
	edge_want := ['UNTESTED (in-noise)', 'REJECT', 'REAL-BUT-SUB-BAR (no promote)', 'PASS',
		'REALNESS-UNCONFIRMED (no promote; one in-window re-run)', 'PASS']
	mut edges_ok := true
	mut edge_res := []bool{}
	for i in 0 .. 6 {
		got := band(edge_med[i], edge_lo[i], multirow_bar)
		res := got == edge_want[i]
		edge_res << res
		if !res {
			edges_ok = false
		}
	}
	fire(mut fired_k, mut fired_v, 'taxonomy band edges (6 cases)', edges_ok)
	// 6 §5b synthetic fit recovery
	mut syn := []Row{}
	sp_arm := ['on', 'on', 'on', 'off', 'off', 'off']
	sp_l := [512.0, 4096.0, 8192.0, 512.0, 4096.0, 8192.0]
	sp_a := [2.0, 2.0, 2.0, 4.5, 4.5, 4.5]
	for si in 0 .. 6 {
		for i in 0 .. 8 {
			syn << mk_synth_row(sp_arm[si], sp_l[si], i, sp_a[si], 0.5)
		}
	}
	_, fits_syn := tier_fit(syn, 'selftest-synth', 6)
	ok_fit := ('on' in fits_syn && 'off' in fits_syn && math.abs(fits_syn['on'].a - 2.0) < 0.05
		&& math.abs(fits_syn['off'].a - 4.5) < 0.05 && math.abs(fits_syn['on'].b - 0.5) < 0.05)
	fire(mut fired_k, mut fired_v, '§5b synth fit recovers a=2.0/4.5, b=0.5 within 0.05', ok_fit)
	// 7 zero-x-variance refusal
	mut fixed_syn := []Row{}
	for i in 0 .. 8 {
		fixed_syn << mk_synth_row('on', 4030.0, i, 2.0, 0.5)
	}
	for i in 0 .. 8 {
		fixed_syn << mk_synth_row('off', 4030.0, i, 4.5, 0.5)
	}
	_, fits_deg := tier_fit(fixed_syn, 'selftest-fixedlen', 6)
	fire(mut fired_k, mut fired_v, '§5b zero-x-variance fixture -> degenerate refusal (no fit)',
		fits_deg.len == 0)
	_, fits_real := tier_fit(rows, 'selftest-realfile-info', 6)
	if fits_real.len > 0 {
		println('  [INFO] real file has genuine tier spread -> fit legitimately exists')
	}
	// 8 min-cell rule
	mut probe := []Row{}
	for _ in 0 .. 5 {
		mut r := Row{}
		r.arm = 'x'
		mut u := Usage{}
		u.prompt_tokens = 512.0
		r.usage = u
		probe << r
	}
	for _ in 0 .. 6 {
		mut r := Row{}
		r.arm = 'y'
		mut u := Usage{}
		u.prompt_tokens = 512.0
		r.usage = u
		probe << r
	}
	tc := tier_cells(probe, 6)
	mincell := ('x\x1f512' in tc.drop) && ('y\x1f512' in tc.keep)
	fire(mut fired_k, mut fired_v, '§5b min-cell rule: 5-row cell excluded, 6-row kept', mincell)
	// 9 rider pricing executes
	rp := rider_pricing(rows)
	fire(mut fired_k, mut fired_v, 'rider pricing executes on real file (no crash; gate text present)',
		rp.contains('pricing NO-GO') || rp.contains('populated sources: ['))
	println('\n== SELFTEST (deliberate-red + patch fixtures) ==')
	for k in fired_k {
		println('  [${if fired_v[k] { 'OK' } else { 'BAD' }}] ${k}')
	}
	for i in 0 .. 6 {
		println('     · ${edge_names[i]} -> ${if edge_res[i] { 'ok' } else { 'MISFIRED' }}')
	}
	mut allok := true
	for k in fired_k {
		if !fired_v[k] {
			allok = false
		}
	}
	return allok
}

// ---- main ----

fn main() {
	mut runs := ''
	mut md := ''
	mut groups := []string{}
	mut selftest_on := false
	mut tiers := false
	mut i := 1
	for i < os.args.len {
		arg := os.args[i]
		match arg {
			'--md' {
				if i + 1 < os.args.len {
					md = os.args[i + 1]
					i += 1
				}
			}
			'--group' {
				if i + 1 < os.args.len {
					groups << os.args[i + 1]
					i += 1
				}
			}
			'--selftest' { selftest_on = true }
			'--tiers' { tiers = true }
			else {
				if runs.len == 0 && !arg.starts_with('-') {
					runs = arg
				}
			}
		}
		i += 1
	}
	if runs.len == 0 {
		eprintln('usage: arms_grade runs.jsonl [--md out.md] [--group KEY]... [--selftest] [--tiers]')
		exit(2)
	}
	metas, rows := load(runs)
	if rows.len == 0 {
		eprintln('no data rows')
		exit(2)
	}
	for c in integrity_meta(metas) {
		println('[${if c.ok { 'PASS' } else { 'FAIL' }}] META ${c.name} — ${c.det}')
	}
	mut rc := analyze(rows, groups, md)
	if tiers {
		println('')
		txt, _ := tier_fit(rows, runs, 6)
		println(txt)
		println('')
		println(rider_pricing(rows))
	}
	if selftest_on && !selftest(rows) {
		exit(1)
	}
	if rc != 0 {
		exit(rc)
	}
}
