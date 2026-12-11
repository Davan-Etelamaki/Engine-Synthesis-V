module substrate

import math

// Statistical speculative-sampling distribution equivalence gate (pure V).
// Validates that a speculative verifier preserves the exact target distribution p(x)
// using Total Variation Distance (TVD), Jensen-Shannon Divergence (JSD), and
// Pearson chi-squared per degree of freedom.

pub struct SpecDistVerdict {
pub:
	passed       bool
	tvd          f64
	jsd          f64
	chi2_per_dof f64
	dof          int
	total_target u64
	total_spec   u64
	reason       string
}

pub fn tvd_distance(p []f64, q []f64) f64 {
	n := if p.len < q.len { p.len } else { q.len }
	mut sum := 0.0
	for i := 0; i < n; i++ {
		sum += math.abs(p[i] - q[i])
	}
	return 0.5 * sum
}

pub fn jsd_divergence(p []f64, q []f64) f64 {
	n := if p.len < q.len { p.len } else { q.len }
	mut jsd := 0.0
	for i := 0; i < n; i++ {
		m := 0.5 * (p[i] + q[i])
		if m <= 0.0 {
			continue
		}
		if p[i] > 0.0 {
			jsd += 0.5 * p[i] * math.log(p[i] / m)
		}
		if q[i] > 0.0 {
			jsd += 0.5 * q[i] * math.log(q[i] / m)
		}
	}
	return jsd
}

pub fn evaluate_spec_dist_gate(target_counts []u64, spec_counts []u64, max_tvd f64, max_chi2_per_dof f64) SpecDistVerdict {
	if target_counts.len == 0 || target_counts.len != spec_counts.len {
		return SpecDistVerdict{
			passed: false
			reason: 'dimension_mismatch'
		}
	}
	mut tot_t := u64(0)
	mut tot_s := u64(0)
	for i := 0; i < target_counts.len; i++ {
		tot_t += target_counts[i]
		tot_s += spec_counts[i]
	}
	if tot_t == 0 || tot_s == 0 {
		return SpecDistVerdict{
			passed:       false
			total_target: tot_t
			total_spec:   tot_s
			reason:       'empty_samples'
		}
	}
	n := target_counts.len
	mut p := []f64{len: n}
	mut q := []f64{len: n}
	for i := 0; i < n; i++ {
		p[i] = f64(target_counts[i]) / f64(tot_t)
		q[i] = f64(spec_counts[i]) / f64(tot_s)
	}
	tvd := tvd_distance(p, q)
	jsd := jsd_divergence(p, q)
	// Two-sample Pearson chi-squared statistic across non-empty bins.
	mut chi2 := 0.0
	mut active_bins := 0
	ft := f64(tot_t)
	fs := f64(tot_s)
	for i := 0; i < n; i++ {
		c_t := f64(target_counts[i])
		c_s := f64(spec_counts[i])
		pooled := c_t + c_s
		if pooled <= 0.0 {
			continue
		}
		active_bins++
		exp_t := pooled * (ft / (ft + fs))
		exp_s := pooled * (fs / (ft + fs))
		if exp_t > 0.0 {
			dt := c_t - exp_t
			chi2 += (dt * dt) / exp_t
		}
		if exp_s > 0.0 {
			ds := c_s - exp_s
			chi2 += (ds * ds) / exp_s
		}
	}
	dof := if active_bins > 1 { active_bins - 1 } else { 1 }
	chi2_dof := chi2 / f64(dof)
	tvd_lim := if max_tvd > 0.0 { max_tvd } else { 0.03 }
	chi_lim := if max_chi2_per_dof > 0.0 { max_chi2_per_dof } else { 3.5 }
	ok := tvd <= tvd_lim && chi2_dof <= chi_lim
	reason := if ok {
		'ok'
	} else if tvd > tvd_lim {
		'tvd_exceeded'
	} else {
		'chi2_exceeded'
	}
	return SpecDistVerdict{
		passed:       ok
		tvd:          tvd
		jsd:          jsd
		chi2_per_dof: chi2_dof
		dof:          dof
		total_target: tot_t
		total_spec:   tot_s
		reason:       reason
	}
}

struct SplitMixRng {
mut:
	state u64
}

fn (mut r SplitMixRng) next_u64() u64 {
	r.state += u64(0x9e3779b97f4a7c15)
	mut z := r.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut r SplitMixRng) next_unit_f64() f64 {
	return f64(r.next_u64() >> 11) * (1.0 / 9007199254740992.0)
}

fn sample_categorical(probs []f64, u f64) int {
	mut acc := 0.0
	for i, pr in probs {
		acc += pr
		if u <= acc {
			return i
		}
	}
	return probs.len - 1
}

// simulate_direct_sample draws n_samples i.i.d. tokens directly from target distribution p.
pub fn simulate_direct_sample(p []f64, seed u64, n_samples int) []u64 {
	mut counts := []u64{len: p.len}
	mut rng := SplitMixRng{
		state: seed
	}
	for _ in 0 .. n_samples {
		idx := sample_categorical(p, rng.next_unit_f64())
		counts[idx]++
	}
	return counts
}

// simulate_leviathan_sample executes exact speculative rejection sampling:
// draw x ~ q, accept with prob min(1, p[x]/q[x]), else draw from normalized max(0, p - q).
// When sabotage_dirac_residual is true, simulates a broken verifier that falls back to argmax(p)
// on rejection (Dirac residual bias), which evaluate_spec_dist_gate must catch RED.
pub fn simulate_leviathan_sample(p []f64, q []f64, seed u64, n_samples int, sabotage_dirac_residual bool) []u64 {
	n := p.len
	mut counts := []u64{len: n}
	mut residual := []f64{len: n}
	mut res_sum := 0.0
	mut argmax_p := 0
	for i := 0; i < n; i++ {
		if p[i] > p[argmax_p] {
			argmax_p = i
		}
		d := p[i] - q[i]
		if d > 0.0 {
			residual[i] = d
			res_sum += d
		}
	}
	if res_sum > 0.0 {
		for i := 0; i < n; i++ {
			residual[i] /= res_sum
		}
	} else {
		for i := 0; i < n; i++ {
			residual[i] = p[i]
		}
	}
	mut rng := SplitMixRng{
		state: seed
	}
	for _ in 0 .. n_samples {
		x := sample_categorical(q, rng.next_unit_f64())
		qx := q[x]
		px := p[x]
		acc_prob := if qx <= 0.0 { 0.0 } else if px >= qx { 1.0 } else { px / qx }
		if rng.next_unit_f64() < acc_prob {
			counts[x]++
		} else if sabotage_dirac_residual {
			counts[argmax_p]++
		} else {
			y := sample_categorical(residual, rng.next_unit_f64())
			counts[y]++
		}
	}
	return counts
}
