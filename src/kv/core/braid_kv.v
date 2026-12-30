module core

import contracts
import math

// BraidKV (arXiv:2612.16196): Bandwidth-demand-aware 3-tier KV placement & eviction.

const braid_rls_default_l_star = 64
const braid_rls_default_lambda = 0.96
const braid_rls_scale_ps = 1.0e5
const braid_rls_scale_s2 = 1.0e4
const braid_rls_scale_s = 1.0e2
const braid_rls_p_init = 1.0e4
const braid_rls_p_trace_max = 1.0e8
const braid_rls_p_diag_min = 1.0e-9
const braid_rls_theta_bound = 1.0e9
const braid_rls_warmup_steps = 12
const braid_rls_mad_window = 9
const braid_rls_mad_to_sigma = 1.4826
const braid_rls_ewma_alpha = 0.15
const braid_rls_shift_consec = 3

pub struct BraidRlsPhase {
pub mut:
	theta           [4]f64
	cov             [16]f64
	bias_ewma       f64
	bias_mad        f64
	res_hist        [9]f64
	res_count       int
	res_head        int
	consec_outliers int
	outlier_sign    int
	warmup_seen     int
	obs_count       u64
	initialized     bool
}

fn braid_rls_reset_cov(mut phase BraidRlsPhase) {
	for i := 0; i < 16; i++ {
		phase.cov[i] = 0.0
	}
	phase.cov[0] = braid_rls_p_init
	phase.cov[5] = braid_rls_p_init
	phase.cov[10] = braid_rls_p_init
	phase.cov[15] = braid_rls_p_init
}

fn braid_rls_init_phase(a f64, b f64, c f64, d f64) BraidRlsPhase {
	mut ph := BraidRlsPhase{
		initialized: true
	}
	ph.theta[0] = a * braid_rls_scale_ps
	ph.theta[1] = b * braid_rls_scale_s2
	ph.theta[2] = c * braid_rls_scale_s
	ph.theta[3] = d
	braid_rls_reset_cov(mut ph)
	return ph
}

fn braid_rls_scaled_features(prefix_toks int, suffix_toks int) [4]f64 {
	p := math.max(0.0, f64(prefix_toks))
	s := math.max(0.0, f64(suffix_toks))
	return [
		(p * s) / braid_rls_scale_ps,
		(s * s) / braid_rls_scale_s2,
		s / braid_rls_scale_s,
		1.0,
	]!
}

fn braid_rls_dot(theta [4]f64, x [4]f64) f64 {
	return theta[0] * x[0] + theta[1] * x[1] + theta[2] * x[2] + theta[3] * x[3]
}

fn braid_is_finite(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn braid_clamp_f64(v f64, lo f64, hi f64) f64 {
	if v < lo {
		return lo
	}
	if v > hi {
		return hi
	}
	return v
}

fn braid_phase_sigma(phase &BraidRlsPhase, y_hat f64) f64 {
	mut mad := 0.0
	if phase.res_count >= 3 {
		mut abs_vals := [9]f64{}
		n := if phase.res_count < braid_rls_mad_window {
			phase.res_count
		} else {
			braid_rls_mad_window
		}
		for i := 0; i < n; i++ {
			abs_vals[i] = math.abs(phase.res_hist[i])
		}
		for i := 1; i < n; i++ {
			key := abs_vals[i]
			mut j := i - 1
			for j >= 0 && abs_vals[j] > key {
				abs_vals[j + 1] = abs_vals[j]
				j--
			}
			abs_vals[j + 1] = key
		}
		mad = abs_vals[n / 2]
	}
	mad_sigma := braid_rls_mad_to_sigma * mad
	ewma_sigma := if phase.bias_mad > 0.0 { phase.bias_mad } else { 0.0 }
	rel_floor := 0.02 * math.max(y_hat, 1.0)
	return math.max(rel_floor, math.max(mad_sigma, ewma_sigma))
}

fn braid_rls_push_residual(mut phase BraidRlsPhase, err f64) {
	phase.res_hist[phase.res_head] = err
	phase.res_head = (phase.res_head + 1) % braid_rls_mad_window
	if phase.res_count < braid_rls_mad_window {
		phase.res_count++
	}
}

fn braid_rls_enforce_cov_bounds(mut phase BraidRlsPhase) {
	mut trace := 0.0
	mut bad := false
	for i := 0; i < 4; i++ {
		for j := i + 1; j < 4; j++ {
			avg := 0.5 * (phase.cov[i * 4 + j] + phase.cov[j * 4 + i])
			if !braid_is_finite(avg) {
				bad = true
			}
			phase.cov[i * 4 + j] = avg
			phase.cov[j * 4 + i] = avg
		}
		diag := phase.cov[i * 4 + i]
		if !braid_is_finite(diag) || diag < 0.0 {
			bad = true
		}
		trace += diag
	}
	if bad || !braid_is_finite(trace) {
		braid_rls_reset_cov(mut phase)
		return
	}
	// Prevent covariance windup under forgetting factor lambda < 1 on singular inputs.
	if trace > braid_rls_p_trace_max {
		scale := braid_rls_p_trace_max / trace
		for i := 0; i < 16; i++ {
			phase.cov[i] *= scale
		}
	}
	for i := 0; i < 4; i++ {
		if phase.cov[i * 4 + i] < braid_rls_p_diag_min {
			phase.cov[i * 4 + i] = braid_rls_p_diag_min
		}
	}
}

fn braid_rls_update_phase(mut phase BraidRlsPhase, x [4]f64, y f64, lambda f64) bool {
	y_lin := braid_rls_dot(phase.theta, x)
	y_hat := math.max(0.0, y_lin + phase.bias_ewma)
	err := y - y_hat
	if !braid_is_finite(err) || !braid_is_finite(y_hat) {
		braid_rls_reset_cov(mut phase)
		return false
	}

	sigma := braid_phase_sigma(phase, y_hat)
	in_warmup := phase.warmup_seen < braid_rls_warmup_steps
	if !in_warmup && math.abs(err) > 3.0 * sigma {
		sign := if err >= 0.0 { 1 } else { -1 }
		if sign == phase.outlier_sign {
			phase.consec_outliers++
		} else {
			phase.outlier_sign = sign
			phase.consec_outliers = 1
		}
		// Reject isolated 10x spikes; only treat >= 3 same-sign outliers as a regime shift.
		if phase.consec_outliers < braid_rls_shift_consec {
			return false
		}
		braid_rls_reset_cov(mut phase)
		phase.bias_ewma = 0.0
		phase.bias_mad = 0.0
		phase.res_count = 0
		phase.res_head = 0
		phase.warmup_seen = 0
		phase.consec_outliers = 0
		phase.outlier_sign = 0
	} else {
		phase.consec_outliers = 0
		phase.outlier_sign = 0
	}

	// Numerically safe Sherman-Morrison forgetting-factor RLS update.
	mut px := [4]f64{}
	mut xpx := 0.0
	for i := 0; i < 4; i++ {
		mut s := 0.0
		for j := 0; j < 4; j++ {
			s += phase.cov[i * 4 + j] * x[j]
		}
		px[i] = s
		xpx += x[i] * s
	}
	denom := lambda + xpx
	if !braid_is_finite(xpx) || !braid_is_finite(denom) || xpx < -1e-9 || denom <= 1e-12 {
		braid_rls_reset_cov(mut phase)
		return false
	}
	inv_denom := 1.0 / denom
	inv_lambda := 1.0 / lambda
	e_rls := y - braid_rls_dot(phase.theta, x)
	mut gain := [4]f64{}
	mut next_theta := [4]f64{}
	for i := 0; i < 4; i++ {
		g := px[i] * inv_denom
		nt := phase.theta[i] + g * e_rls
		if !braid_is_finite(g) || !braid_is_finite(nt) {
			braid_rls_reset_cov(mut phase)
			return false
		}
		gain[i] = g
		next_theta[i] = braid_clamp_f64(nt, -braid_rls_theta_bound, braid_rls_theta_bound)
	}
	mut next_cov := [16]f64{}
	for i := 0; i < 4; i++ {
		for j := 0; j < 4; j++ {
			v := (phase.cov[i * 4 + j] - gain[i] * px[j]) * inv_lambda
			if !braid_is_finite(v) {
				braid_rls_reset_cov(mut phase)
				return false
			}
			next_cov[i * 4 + j] = v
		}
	}
	phase.theta = next_theta
	phase.cov = next_cov
	braid_rls_enforce_cov_bounds(mut phase)

	// Outlier-clamped (+/- 3*sigma) residual bias EWMA and robust scale tracker.
	post_err := y - braid_rls_dot(phase.theta, x)
	if braid_is_finite(post_err) {
		clamped_post := braid_clamp_f64(post_err, -3.0 * sigma, 3.0 * sigma)
		phase.bias_ewma = braid_clamp_f64((1.0 - braid_rls_ewma_alpha) * phase.bias_ewma +
			braid_rls_ewma_alpha * clamped_post, -braid_rls_theta_bound, braid_rls_theta_bound)
	}
	if in_warmup {
		phase.bias_mad = 0.8 * phase.bias_mad + 0.2 * math.min(math.abs(err), 0.5 * math.max(y, 1.0))
	} else {
		phase.bias_mad = (1.0 - braid_rls_ewma_alpha) * phase.bias_mad +
			braid_rls_ewma_alpha * math.min(math.abs(err), 3.0 * sigma)
	}
	braid_rls_push_residual(mut phase, err)
	phase.warmup_seen++
	phase.obs_count++
	return true
}

pub struct BraidComputeModel {
pub mut:
	a           f64
	b           f64
	c           f64
	d           f64
	l_star      int = braid_rls_default_l_star
	lambda      f64 = braid_rls_default_lambda
	decode_rls  BraidRlsPhase
	prefill_rls BraidRlsPhase
	obs_count   u64
}

pub fn default_braid_compute_model(gpu_class string) BraidComputeModel {
	mut m := match gpu_class {
		'blackwell_sm120' {
			BraidComputeModel{
				a: 0.00018
				b: 0.00010
				c: 1.4
				d: 280.0
			}
		}
		'hopper_sm90' {
			BraidComputeModel{
				a: 0.00024
				b: 0.00013
				c: 1.8
				d: 340.0
			}
		}
		'ada_sm89' {
			BraidComputeModel{
				a: 0.00042
				b: 0.00022
				c: 2.9
				d: 480.0
			}
		}
		'ampere_sm87', 'jetson_sm87', 'sm_87', 'uma_shared' {
			BraidComputeModel{
				a: 0.00095
				b: 0.00050
				c: 6.2
				d: 720.0
			}
		}
		else {
			BraidComputeModel{
				a: 0.00035
				b: 0.00018
				c: 2.4
				d: 400.0
			}
		}
	}
	m.l_star = braid_rls_default_l_star
	m.lambda = braid_rls_default_lambda
	m.decode_rls = braid_rls_init_phase(m.a, m.b, m.c, m.d)
	m.prefill_rls = braid_rls_init_phase(m.a, m.b, m.c, m.d)
	return m
}

// observe_compute updates the 2-phase (decode / prefill_fast split at L*) forgetting-factor
// RLS compute model and +/-3*sigma outlier-clamped residual bias calibrator on clean
// single-request (concurrent_active == 1) steps only. Initial static priors m.a..m.d
// remain untouched so neither phase overwrites the other's baseline.
pub fn (mut m BraidComputeModel) observe_compute(prefix_toks int, suffix_toks int, elapsed_us f64, concurrent_active int) bool {
	if concurrent_active != 1 || !braid_is_finite(elapsed_us) || elapsed_us <= 0.0 {
		return false
	}
	eff_l_star := if m.l_star > 0 { m.l_star } else { braid_rls_default_l_star }
	eff_lambda := if braid_is_finite(m.lambda) && m.lambda >= 0.5 && m.lambda <= 1.0 {
		m.lambda
	} else {
		braid_rls_default_lambda
	}
	if !m.decode_rls.initialized {
		m.decode_rls = braid_rls_init_phase(m.a, m.b, m.c, m.d)
	}
	if !m.prefill_rls.initialized {
		m.prefill_rls = braid_rls_init_phase(m.a, m.b, m.c, m.d)
	}
	x := braid_rls_scaled_features(prefix_toks, suffix_toks)
	is_decode := suffix_toks <= eff_l_star
	ok := if is_decode {
		braid_rls_update_phase(mut m.decode_rls, x, elapsed_us, eff_lambda)
	} else {
		braid_rls_update_phase(mut m.prefill_rls, x, elapsed_us, eff_lambda)
	}
	if ok {
		m.obs_count++
	}
	return ok
}

// Eq. 1: M_C(p, s) = a*p*s + b*s^2 + c*s + d (+ phase-specific bias when RLS is active)
pub fn (m BraidComputeModel) predict_us(prefix_toks int, suffix_toks int) f64 {
	eff_l_star := if m.l_star > 0 { m.l_star } else { braid_rls_default_l_star }
	is_decode := suffix_toks <= eff_l_star
	ph := if is_decode { m.decode_rls } else { m.prefill_rls }
	val := if ph.initialized && ph.obs_count > 0 {
		x := braid_rls_scaled_features(prefix_toks, suffix_toks)
		braid_rls_dot(ph.theta, x) + ph.bias_ewma
	} else {
		p := if prefix_toks > 0 { f64(prefix_toks) } else { 0.0 }
		s := if suffix_toks > 0 { f64(suffix_toks) } else { 0.0 }
		m.a * p * s + m.b * s * s + m.c * s + m.d
	}
	if !braid_is_finite(val) || val <= 0.0 {
		return 0.0
	}
	return val
}

pub struct BraidTierBandwidthModel {
pub mut:
	dram_bw_bytes_per_us    f64
	dram_alpha_us           f64
	ssd_bw_bytes_per_us     f64
	ssd_alpha_us            f64
	bytes_per_block         f64
	ewma_alpha              f64 = 0.2
	num_attn_layers         int = 1
	num_total_layers        int = 1
	layer0_startup_stall_us f64
}

pub fn default_dram_bw_for_gpu(gpu_class string) f64 {
	return match gpu_class {
		'blackwell_sm120', 'hopper_sm90' { 64000.0 }
		'ada_sm89' { 32000.0 }
		'ampere_sm87', 'jetson_sm87', 'sm_87', 'uma_shared' { 204800.0 }
		else { 32000.0 }
	}
}

pub fn braid_bw_from_probe_for_gpu(gpu_class string, read_bw_mb_s f64, read_lat_us f64, bytes_per_block f64) BraidTierBandwidthModel {
	ssd_bw := if read_bw_mb_s > 1.0 { read_bw_mb_s } else { 3500.0 }
	ssd_lat := if read_lat_us > 0.0 { read_lat_us } else { 80.0 }
	bpb := if bytes_per_block > 0.0 { bytes_per_block } else { 131072.0 }
	return BraidTierBandwidthModel{
		dram_bw_bytes_per_us: default_dram_bw_for_gpu(gpu_class)
		dram_alpha_us:        15.0
		ssd_bw_bytes_per_us:  ssd_bw
		ssd_alpha_us:         ssd_lat
		bytes_per_block:      bpb
		ewma_alpha:           0.2
	}
}

pub fn braid_bw_from_probe(read_bw_mb_s f64, read_lat_us f64, bytes_per_block f64) BraidTierBandwidthModel {
	return braid_bw_from_probe_for_gpu('ada_sm89', read_bw_mb_s, read_lat_us, bytes_per_block)
}

pub fn (m BraidTierBandwidthModel) dram_load_us(blocks int) f64 {
	if blocks <= 0 {
		return 0.0
	}
	bw := if m.dram_bw_bytes_per_us > 1e-6 { m.dram_bw_bytes_per_us } else { 1.0 }
	return m.dram_alpha_us + (f64(blocks) * m.bytes_per_block) / bw
}

// Eq. 3: T_ssd(x) = alpha_ssd + KVBytes(x) / B_ssd
pub fn (m BraidTierBandwidthModel) ssd_load_us(blocks int) f64 {
	if blocks <= 0 {
		return 0.0
	}
	bw := if m.ssd_bw_bytes_per_us > 1e-6 { m.ssd_bw_bytes_per_us } else { 1.0 }
	return m.ssd_alpha_us + (f64(blocks) * m.bytes_per_block) / bw
}

// Eq. 4: T_load(h, d, x) = max(T_dram(d + x), T_ssd(x)) + layer0_startup_stall_us (when offloaded)
pub fn (m BraidTierBandwidthModel) layout_load_us(h int, d int, x int) f64 {
	_ = h
	d_clamped := if d > 0 { d } else { 0 }
	x_clamped := if x > 0 { x } else { 0 }
	t_dram := m.dram_load_us(d_clamped + x_clamped)
	t_ssd := m.ssd_load_us(x_clamped)
	base := if t_dram >= t_ssd { t_dram } else { t_ssd }
	if (d_clamped + x_clamped) > 0 && m.layer0_startup_stall_us > 0.0 {
		return base + m.layer0_startup_stall_us
	}
	return base
}

pub fn (mut m BraidTierBandwidthModel) update_observed(tier PageLocation, blocks int, elapsed_us f64) {
	if blocks <= 0 || elapsed_us <= 0.0 {
		return
	}
	alpha := if m.ewma_alpha > 0.0 && m.ewma_alpha <= 1.0 { m.ewma_alpha } else { 0.2 }
	bytes := f64(blocks) * m.bytes_per_block
	match tier {
		.ram {
			if elapsed_us <= m.dram_alpha_us {
				m.dram_alpha_us = (1.0 - alpha) * m.dram_alpha_us + alpha * elapsed_us
				return
			}
			eff_us := elapsed_us - m.dram_alpha_us
			obs_bw := bytes / eff_us
			m.dram_bw_bytes_per_us = (1.0 - alpha) * m.dram_bw_bytes_per_us + alpha * obs_bw
		}
		.disk {
			if elapsed_us <= m.ssd_alpha_us {
				m.ssd_alpha_us = (1.0 - alpha) * m.ssd_alpha_us + alpha * elapsed_us
				return
			}
			eff_us := elapsed_us - m.ssd_alpha_us
			obs_bw := bytes / eff_us
			m.ssd_bw_bytes_per_us = (1.0 - alpha) * m.ssd_bw_bytes_per_us + alpha * obs_bw
		}
		.vram {}
	}
}

pub struct SuffixBucket {
pub:
	rep_tokens int
	prob       f64
}

pub struct ToolDemandPredictor {
pub mut:
	bucket_width   int = 64
	decay_factor   f64 = 0.98
	per_tool       map[string]map[int]f64
	per_tool_total map[string]f64
	combo_hist     map[string]map[int]f64
	combo_total    map[string]f64
	global_hist    map[int]f64
	global_total   f64
}

pub fn new_tool_demand_predictor(bucket_width int) ToolDemandPredictor {
	w := if bucket_width > 0 { bucket_width } else { 64 }
	return ToolDemandPredictor{
		bucket_width: w
	}
}

fn normalize_tool_key(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.starts_with('shell:') {
		rest := trimmed.all_after('shell:').trim_space()
		if rest.len == 0 {
			return 'shell'
		}
		cmd := rest.all_before(' ').trim_space()
		return 'shell:${cmd}'
	}
	return trimmed
}

fn canonical_combo_key(keys []string) string {
	mut norm := []string{cap: keys.len}
	for k in keys {
		norm << normalize_tool_key(k)
	}
	norm.sort()
	return norm.join('+')
}

fn (p &ToolDemandPredictor) hist_to_buckets(hist map[int]f64, total f64) []SuffixBucket {
	if total <= 0.0 || hist.len == 0 {
		return [SuffixBucket{
			rep_tokens: p.bucket_width / 2
			prob:       1.0
		}]
	}
	mut idxs := hist.keys()
	idxs.sort()
	mut out := []SuffixBucket{cap: idxs.len}
	inv_total := 1.0 / total
	for idx in idxs {
		cnt := hist[idx]
		if cnt <= 0.0 {
			continue
		}
		rep := idx * p.bucket_width + p.bucket_width / 2
		out << SuffixBucket{
			rep_tokens: rep
			prob:       cnt * inv_total
		}
	}
	return out
}

fn convolve_distributions(a []SuffixBucket, b []SuffixBucket, width int) []SuffixBucket {
	mut acc := map[int]f64{}
	for ba in a {
		for bb in b {
			sum_toks := ba.rep_tokens + bb.rep_tokens
			bidx := sum_toks / width
			acc[bidx] = acc[bidx] + ba.prob * bb.prob
		}
	}
	mut idxs := acc.keys()
	idxs.sort()
	mut out := []SuffixBucket{cap: idxs.len}
	mut total_p := 0.0
	for idx in idxs {
		total_p += acc[idx]
	}
	if total_p <= 0.0 {
		return [SuffixBucket{
			rep_tokens: width / 2
			prob:       1.0
		}]
	}
	for idx in idxs {
		out << SuffixBucket{
			rep_tokens: idx * width + width / 2
			prob:       acc[idx] / total_p
		}
	}
	return out
}

fn decay_and_record(mut hist map[int]f64, bidx int, decay f64) f64 {
	eff_decay := if math.is_nan(decay) || math.is_inf(decay, 0) || decay < 0.0 || decay > 1.0 {
		0.98
	} else {
		decay
	}
	mut new_total := 0.0
	mut prune_keys := []int{}
	for k, v in hist {
		if math.is_nan(v) || math.is_inf(v, 0) {
			prune_keys << k
			continue
		}
		nv := v * eff_decay
		if nv < tool_demand_prune_eps {
			prune_keys << k
		} else {
			hist[k] = nv
			new_total += nv
		}
	}
	for k in prune_keys {
		hist.delete(k)
	}
	prev_b := hist[bidx] or { 0.0 }
	hist[bidx] = prev_b + 1.0
	new_total += 1.0
	if hist.len > tool_demand_max_hist_buckets {
		for hist.len > tool_demand_max_hist_buckets {
			mut evict_k := 0
			mut min_v := 1e308
			mut found := false
			for k, v in hist {
				if k == bidx {
					continue
				}
				if !found || v < min_v {
					evict_k = k
					min_v = v
					found = true
				}
			}
			if !found {
				break
			}
			new_total -= min_v
			hist.delete(evict_k)
		}
	}
	if new_total < 0.0 || math.is_nan(new_total) || math.is_inf(new_total, 0) {
		new_total = 0.0
	}
	return new_total
}

const tool_demand_max_keys = 1024
const tool_demand_max_hist_buckets = 256
const tool_demand_prune_eps = 1e-6
const braid_kv_max_requests = 4096

pub fn (mut p ToolDemandPredictor) observe_turn(tool_key string, suffix_tokens int) {
	toks := if suffix_tokens >= 0 { suffix_tokens } else { 0 }
	bidx := toks / p.bucket_width
	decay := if !math.is_nan(p.decay_factor) && !math.is_inf(p.decay_factor, 0)
		&& p.decay_factor > 0.0 && p.decay_factor <= 1.0 {
		p.decay_factor
	} else {
		0.98
	}
	p.global_total = decay_and_record(mut p.global_hist, bidx, decay)

	if tool_key.contains('+') {
		parts := tool_key.split('+')
		ckey := canonical_combo_key(parts)
		if ckey !in p.combo_hist {
			if p.combo_hist.len >= tool_demand_max_keys {
				mut evict_k := ''
				mut min_tot := 1e308
				for k, _ in p.combo_hist {
					tot := p.combo_total[k] or { 0.0 }
					if evict_k.len == 0 || tot < min_tot {
						evict_k = k
						min_tot = tot
					}
				}
				if evict_k.len > 0 {
					p.combo_hist.delete(evict_k)
					p.combo_total.delete(evict_k)
				}
			}
			p.combo_hist[ckey] = map[int]f64{}
		}
		mut ch := p.combo_hist[ckey].clone()
		p.combo_total[ckey] = decay_and_record(mut ch, bidx, decay)
		p.combo_hist[ckey] = ch
		return
	}

	nkey := normalize_tool_key(tool_key)
	if nkey !in p.per_tool {
		if p.per_tool.len >= tool_demand_max_keys {
			mut evict_k := ''
			mut min_tot := 1e308
			for k, _ in p.per_tool {
				if k == 'shell' {
					continue
				}
				tot := p.per_tool_total[k] or { 0.0 }
				if evict_k.len == 0 || tot < min_tot {
					evict_k = k
					min_tot = tot
				}
			}
			if evict_k.len > 0 {
				p.per_tool.delete(evict_k)
				p.per_tool_total.delete(evict_k)
			}
		}
		p.per_tool[nkey] = map[int]f64{}
	}
	mut th := p.per_tool[nkey].clone()
	p.per_tool_total[nkey] = decay_and_record(mut th, bidx, decay)
	p.per_tool[nkey] = th

	if nkey.starts_with('shell:') {
		if 'shell' !in p.per_tool {
			p.per_tool['shell'] = map[int]f64{}
		}
		mut sh := p.per_tool['shell'].clone()
		p.per_tool_total['shell'] = decay_and_record(mut sh, bidx, decay)
		p.per_tool['shell'] = sh
	}
}

fn (p &ToolDemandPredictor) predict_single(tool_key string) []SuffixBucket {
	nkey := normalize_tool_key(tool_key)
	if nkey in p.per_tool && p.per_tool_total[nkey] > 0 {
		return p.hist_to_buckets(p.per_tool[nkey], p.per_tool_total[nkey])
	}
	if nkey.starts_with('shell:') && 'shell' in p.per_tool && p.per_tool_total['shell'] > 0 {
		return p.hist_to_buckets(p.per_tool['shell'], p.per_tool_total['shell'])
	}
	return p.hist_to_buckets(p.global_hist, p.global_total)
}

pub fn (p &ToolDemandPredictor) predict_distribution(tool_keys []string) []SuffixBucket {
	if tool_keys.len == 0 {
		return p.hist_to_buckets(p.global_hist, p.global_total)
	}
	if tool_keys.len == 1 {
		return p.predict_single(tool_keys[0])
	}
	ckey := canonical_combo_key(tool_keys)
	if ckey in p.combo_hist && p.combo_total[ckey] > 0 {
		return p.hist_to_buckets(p.combo_hist[ckey], p.combo_total[ckey])
	}
	// Cold-start multi-call combo: sum individual tool distributions.
	mut dist := p.predict_single(tool_keys[0])
	for i := 1; i < tool_keys.len; i++ {
		next_d := p.predict_single(tool_keys[i])
		dist = convolve_distributions(dist, next_d, p.bucket_width)
	}
	return dist
}

fn find_s_star(dist []SuffixBucket, rho f64) int {
	if dist.len == 0 {
		return 0
	}
	target := if rho <= 0.0 {
		0.0
	} else if rho > 1.0 {
		1.0
	} else {
		rho
	}
	mut s_star := dist[0].rep_tokens
	mut tail_prob := 0.0
	for i := dist.len - 1; i >= 0; i-- {
		tail_prob += dist[i].prob
		if tail_prob + 1e-12 >= target {
			s_star = dist[i].rep_tokens
			break
		}
	}
	return s_star
}

// Eq. 2: largest s_* with Pr(s >= s_*) >= rho, C_* = M_C(p, s_*)
pub fn (p &ToolDemandPredictor) predict_budget_us(prefix_toks int, tool_keys []string, rho f64, mc BraidComputeModel) (f64, int) {
	dist := p.predict_distribution(tool_keys)
	s_star := find_s_star(dist, rho)
	return mc.predict_us(prefix_toks, s_star), s_star
}

pub struct BraidLayout {
pub mut:
	hbm_blocks  int
	dram_blocks int
	ssd_blocks  int
	budget_us   f64
	s_star      int
}

// Algorithm 1 helper: invert the tier load budget into an exact (h, d, x) split conserving
// h + d + x == n with h >= reserve, given a precomputed (budget, s_star) prediction.
fn plan_braid_layout_with_budget(num_blocks int, reserve_chunk_pages int, budget f64, s_star int, ml &BraidTierBandwidthModel) BraidLayout {
	n := if num_blocks > 0 { num_blocks } else { 0 }
	min_h := if reserve_chunk_pages > 0 {
		if reserve_chunk_pages < n { reserve_chunk_pages } else { n }
	} else {
		0
	}
	max_offload := n - min_h
	eff_budget := if ml.layer0_startup_stall_us > 0.0 {
		budget - ml.layer0_startup_stall_us
	} else {
		budget
	}

	mut best_x := 0
	if max_offload > 0 && ml.bytes_per_block > 0.0 && eff_budget >= ml.ssd_alpha_us && eff_budget >= ml.dram_alpha_us {
		ssd_bw := if ml.ssd_bw_bytes_per_us > 1e-6 { ml.ssd_bw_bytes_per_us } else { 1.0 }
		dram_bw := if ml.dram_bw_bytes_per_us > 1e-6 { ml.dram_bw_bytes_per_us } else { 1.0 }
		x_ssd := int(math.floor(((eff_budget - ml.ssd_alpha_us) * ssd_bw) / ml.bytes_per_block))
		x_dram := int(math.floor(((eff_budget - ml.dram_alpha_us) * dram_bw) / ml.bytes_per_block))
		mut cand_x := if x_ssd < x_dram { x_ssd } else { x_dram }
		if cand_x > max_offload {
			cand_x = max_offload
		}
		if cand_x < 0 {
			cand_x = 0
		}
		if cand_x > 0 && ml.layout_load_us(n - cand_x, 0, cand_x) > budget {
			cand_x--
		} else if cand_x < max_offload && ml.layout_load_us(n - cand_x - 1, 0, cand_x + 1) <= budget {
			cand_x++
		}
		best_x = cand_x
	}

	mut best_d := 0
	rem := max_offload - best_x
	if rem > 0 && ml.bytes_per_block > 0.0 && eff_budget >= ml.dram_alpha_us {
		dram_bw := if ml.dram_bw_bytes_per_us > 1e-6 { ml.dram_bw_bytes_per_us } else { 1.0 }
		max_dx := int(math.floor(((eff_budget - ml.dram_alpha_us) * dram_bw) / ml.bytes_per_block))
		mut cand_d := max_dx - best_x
		if cand_d > rem {
			cand_d = rem
		}
		if cand_d < 0 {
			cand_d = 0
		}
		if cand_d > 0 && ml.layout_load_us(n - best_x - cand_d, cand_d, best_x) > budget {
			cand_d--
		} else if cand_d < rem && ml.layout_load_us(n - best_x - cand_d - 1, cand_d + 1, best_x) <= budget {
			cand_d++
		}
		best_d = cand_d
	}

	best_h := if n <= 65536 && best_d >= 0 && best_d <= n && best_x >= 0 && best_x <= n - best_d {
		contracts.braid_closed_form_split_valid(n, best_d, best_x)
	} else {
		n - best_x - best_d
	}
	assert best_h >= 0 && best_x >= 0 && best_h + best_x <= n
	if n <= 65536 {
		assert contracts.braid_tier_split_conservation(n, best_h, best_x) == best_d
	}
	return BraidLayout{
		hbm_blocks:  best_h
		dram_blocks: best_d
		ssd_blocks:  best_x
		budget_us:   budget
		s_star:      s_star
	}
}

// Algorithm 1 (O(1) closed-form inversion): maximize SSD x, then DRAM d, conserving h + d + x == n and h >= reserve.
pub fn plan_braid_initial_layout_reserved(prefix_toks int, num_blocks int, reserve_chunk_pages int, dist []SuffixBucket, rho f64, mc BraidComputeModel, ml &BraidTierBandwidthModel) BraidLayout {
	s_star := find_s_star(dist, rho)
	budget := mc.predict_us(prefix_toks, s_star)
	return plan_braid_layout_with_budget(num_blocks, reserve_chunk_pages, budget, s_star, ml)
}

pub fn plan_braid_initial_layout(prefix_toks int, num_blocks int, dist []SuffixBucket, rho f64, mc BraidComputeModel, ml &BraidTierBandwidthModel) BraidLayout {
	return plan_braid_initial_layout_reserved(prefix_toks, num_blocks, 0, dist, rho, mc, ml)
}

// Eq. 5: E_{s ~ dist}[ max(0, T_load(h, d, x) - M_C(p, s)) ]
pub fn braid_expected_stall_us(prefix_toks int, layout BraidLayout, dist []SuffixBucket, mc BraidComputeModel, ml &BraidTierBandwidthModel) f64 {
	t_load := ml.layout_load_us(layout.hbm_blocks, layout.dram_blocks, layout.ssd_blocks)
	if t_load <= 0.0 || dist.len == 0 {
		return 0.0
	}
	mut exp_stall := 0.0
	for b in dist {
		t_comp := mc.predict_us(prefix_toks, b.rep_tokens)
		if t_load > t_comp {
			exp_stall += b.prob * (t_load - t_comp)
		}
	}
	return exp_stall
}

// Algorithm 2: tail-to-head HBM->DRAM and DRAM->SSD marginal stall penalties pi.
// Each step is the canonical single-step marginal penalty applied to the layout reached so far.
pub fn compute_braid_eviction_penalties(prefix_toks int, layout BraidLayout, dist []SuffixBucket, mc BraidComputeModel, ml &BraidTierBandwidthModel) []f64 {
	h := if layout.hbm_blocks > 0 { layout.hbm_blocks } else { 0 }
	d := if layout.dram_blocks > 0 { layout.dram_blocks } else { 0 }
	x := if layout.ssd_blocks > 0 { layout.ssd_blocks } else { 0 }
	total := h + d + x
	mut penalties := []f64{len: total, init: 0.0}
	if total == 0 {
		return penalties
	}
	mut entry := BraidRequestEntry{
		prefix_toks: prefix_toks
		layout:      BraidLayout{
			hbm_blocks:  h
			dram_blocks: d
			ssd_blocks:  x
			budget_us:   layout.budget_us
			s_star:      layout.s_star
		}
		dist:        dist
	}

	// HBM -> DRAM tail-to-head marginal stall penalty
	for k := 1; k <= h; k++ {
		penalties[h - k] = braid_single_step_eviction_penalty(&entry, .vram, mc, ml)
		entry.layout.hbm_blocks--
		entry.layout.dram_blocks++
	}

	// DRAM -> SSD tail-to-head marginal stall penalty, restarting from the planned split.
	entry.layout.hbm_blocks = h
	entry.layout.dram_blocks = d
	for k := 1; k <= d; k++ {
		penalties[h + d - k] = braid_single_step_eviction_penalty(&entry, .ram, mc, ml)
		entry.layout.dram_blocks--
		entry.layout.ssd_blocks++
	}

	return penalties
}

// Single-step marginal stall penalty (O(|D|)) for evicting the next tail block
// from from_tier (.vram -> .ram or .ram -> .disk).
pub fn braid_single_step_eviction_penalty(entry &BraidRequestEntry, from_tier PageLocation, mc BraidComputeModel, ml &BraidTierBandwidthModel) f64 {
	h := if entry.layout.hbm_blocks > 0 { entry.layout.hbm_blocks } else { 0 }
	d := if entry.layout.dram_blocks > 0 { entry.layout.dram_blocks } else { 0 }
	x := if entry.layout.ssd_blocks > 0 { entry.layout.ssd_blocks } else { 0 }
	next_layout := match from_tier {
		.vram {
			if h <= 0 {
				return 0.0
			}
			BraidLayout{
				hbm_blocks:  h - 1
				dram_blocks: d + 1
				ssd_blocks:  x
				budget_us:   entry.layout.budget_us
				s_star:      entry.layout.s_star
			}
		}
		.ram {
			if d <= 0 {
				return 0.0
			}
			BraidLayout{
				hbm_blocks:  h
				dram_blocks: d - 1
				ssd_blocks:  x + 1
				budget_us:   entry.layout.budget_us
				s_star:      entry.layout.s_star
			}
		}
		.disk {
			return 0.0
		}
	}
	cur_stall := braid_expected_stall_us(entry.prefix_toks, entry.layout, entry.dist, mc, ml)
	next_stall := braid_expected_stall_us(entry.prefix_toks, next_layout, entry.dist, mc, ml)
	delta := next_stall - cur_stall
	return if delta > 0.0 { delta } else { 0.0 }
}

fn refresh_entry_penalties(mut entry BraidRequestEntry, mc BraidComputeModel, ml &BraidTierBandwidthModel) {
	penalties := compute_braid_eviction_penalties(entry.prefix_toks, entry.layout, entry.dist, mc, ml)
	h := if entry.layout.hbm_blocks > 0 { entry.layout.hbm_blocks } else { 0 }
	d := if entry.layout.dram_blocks > 0 { entry.layout.dram_blocks } else { 0 }
	entry.next_vram_pen = if h > 0 && h - 1 < penalties.len { penalties[h - 1] } else { 0.0 }
	entry.next_ram_pen = if d > 0 && h + d - 1 < penalties.len { penalties[h + d - 1] } else { 0.0 }
}

pub struct BraidRequestEntry {
pub mut:
	req_id           string
	prefix_toks      int
	layout           BraidLayout
	dist             []SuffixBucket
	next_vram_pen    f64
	next_ram_pen     f64
	last_access      u64
	shared_ref_count int = 1
}

pub struct BraidEvictionCandidate {
pub:
	req_id     string
	from_tier  PageLocation
	to_tier    PageLocation
	block_idx  int
	penalty_us f64
}

pub struct OverlappedSwapPlan {
pub:
	need_prefix_blocks       int
	free_hbm_slots           int
	evict_hbm_blocks         int
	hbm_reserve_blocks       int
	can_overlap_zero_replica bool
	streams                  int
}

pub struct BraidKvManager {
pub mut:
	mc                    BraidComputeModel
	ml                    BraidTierBandwidthModel
	predictor             ToolDemandPredictor
	requests              map[string]BraidRequestEntry
	clock                 u64
	reserve_chunk_pages   int = 16
	lru_util_threshold    f64 = 0.95
	lru_evict_fraction    f64 = 0.10
	max_requests          int = braid_kv_max_requests
	total_hbm_blocks      int
	total_dram_blocks     int
	total_ssd_blocks      int
	observed_hbm_capacity int
}

pub fn new_braid_kv_manager(mc BraidComputeModel, ml BraidTierBandwidthModel) &BraidKvManager {
	return &BraidKvManager{
		mc:                  mc
		ml:                  ml
		predictor:           new_tool_demand_predictor(64)
		requests:            map[string]BraidRequestEntry{}
		clock:               0
		reserve_chunk_pages: 16
		lru_util_threshold:  0.95
		lru_evict_fraction:  0.10
		max_requests:        braid_kv_max_requests
	}
}

pub fn (mut mgr BraidKvManager) register_request(req_id string, prefix_toks int, num_blocks int, tool_keys []string, rho f64) BraidLayout {
	if req_id in mgr.requests {
		if !mgr.unregister_request(req_id) {
			eprintln('[braid_kv] WARN: unregister_request failed for existing req_id=${req_id}')
		}
	}
	max_reqs := if mgr.max_requests > 0 { mgr.max_requests } else { braid_kv_max_requests }
	for mgr.requests.len >= max_reqs {
		mut oldest_id := ''
		mut oldest_ts := max_u64
		for rid, existing in mgr.requests {
			if oldest_id.len == 0 || existing.last_access < oldest_ts {
				oldest_id = rid
				oldest_ts = existing.last_access
			}
		}
		if oldest_id.len == 0 {
			break
		}
		if !mgr.unregister_request(oldest_id) {
			eprintln('[braid_kv] WARN: unregister_request failed for oldest_id=${oldest_id}')
			break
		}
	}
	mgr.clock++
	budget_us, s_star := mgr.predictor.predict_budget_us(prefix_toks, tool_keys, rho, mgr.mc)
	dist := mgr.predictor.predict_distribution(tool_keys)
	mut layout := if mgr.reserve_chunk_pages > 0 {
		plan_braid_layout_with_budget(num_blocks, mgr.reserve_chunk_pages, budget_us, s_star, &mgr.ml)
	} else {
		plan_braid_initial_layout(prefix_toks, num_blocks, dist, rho, mgr.mc, &mgr.ml)
	}
	if mgr.observed_hbm_capacity > 0 {
		// Capacity-aware placement: the live HBM page-table capacity is observed through
		// check_lru_safety_valve; prevent a new request from overcommitting HBM beyond the
		// reserve-protected overlap plan and demote the excess blocks to the DRAM tier.
		free_slots := mgr.observed_hbm_capacity - mgr.total_hbm_blocks
		free_clamped := if free_slots > 0 { free_slots } else { 0 }
		swap_plan := mgr.plan_overlapped_swap_slots(layout.hbm_blocks, free_clamped)
		if swap_plan.evict_hbm_blocks > 0 {
			usable_raw := swap_plan.free_hbm_slots - swap_plan.hbm_reserve_blocks
			usable := if usable_raw > 0 { usable_raw } else { 0 }
			excess := layout.hbm_blocks - usable
			if excess > 0 {
				layout.hbm_blocks -= excess
				layout.dram_blocks += excess
			}
		}
	}
	mut entry := BraidRequestEntry{
		req_id:           req_id
		prefix_toks:      prefix_toks
		layout:           layout
		dist:             dist
		last_access:      mgr.clock
		shared_ref_count: 1
	}
	refresh_entry_penalties(mut entry, mgr.mc, &mgr.ml)
	mgr.requests[req_id] = entry
	mgr.total_hbm_blocks += layout.hbm_blocks
	mgr.total_dram_blocks += layout.dram_blocks
	mgr.total_ssd_blocks += layout.ssd_blocks
	return layout
}

pub fn (mut m BraidKvManager) unregister_request(req_id string) bool {
	entry := m.requests[req_id] or { return false }
	m.total_hbm_blocks -= entry.layout.hbm_blocks
	m.total_dram_blocks -= entry.layout.dram_blocks
	m.total_ssd_blocks -= entry.layout.ssd_blocks
	if m.total_hbm_blocks < 0 {
		m.total_hbm_blocks = 0
	}
	if m.total_dram_blocks < 0 {
		m.total_dram_blocks = 0
	}
	if m.total_ssd_blocks < 0 {
		m.total_ssd_blocks = 0
	}
	m.requests.delete(req_id)
	return true
}

pub fn (mut m BraidKvManager) promote_request(req_id string, promoted_blocks int) int {
	if promoted_blocks <= 0 || req_id !in m.requests {
		return 0
	}
	mut entry := m.requests[req_id]
	from_dram := if promoted_blocks < entry.layout.dram_blocks {
		promoted_blocks
	} else {
		entry.layout.dram_blocks
	}
	rem := promoted_blocks - from_dram
	from_ssd := if rem < entry.layout.ssd_blocks {
		rem
	} else {
		entry.layout.ssd_blocks
	}
	total_promoted := from_dram + from_ssd
	if total_promoted <= 0 {
		return 0
	}
	entry.layout.dram_blocks -= from_dram
	entry.layout.ssd_blocks -= from_ssd
	entry.layout.hbm_blocks += total_promoted
	m.total_dram_blocks -= from_dram
	m.total_ssd_blocks -= from_ssd
	m.total_hbm_blocks += total_promoted
	m.clock++
	entry.last_access = m.clock
	refresh_entry_penalties(mut entry, m.mc, &m.ml)
	m.requests[req_id] = entry
	return total_promoted
}

pub fn (mut mgr BraidKvManager) touch_request(req_id string) {
	if req_id in mgr.requests {
		mgr.clock++
		mgr.requests[req_id].last_access = mgr.clock
	}
}

// Indexed eviction selection ordered by minimum marginal stall penalty pi.
pub fn (mut mgr BraidKvManager) select_eviction(from_tier PageLocation) ?BraidEvictionCandidate {
	if from_tier == .disk {
		return none
	}
	to_tier := if from_tier == .vram { PageLocation.ram } else { PageLocation.disk }
	mut found := false
	mut best_req := ''
	mut best_idx := -1
	mut best_pen := math.max_f64
	mut best_ts := max_u64

	for req_id, entry in mgr.requests {
		h := entry.layout.hbm_blocks
		d := entry.layout.dram_blocks
		idx := if from_tier == .vram {
			h - 1
		} else {
			h + d - 1
		}
		if (from_tier == .vram && h <= 0) || (from_tier == .ram && d <= 0) {
			continue
		}
		if idx < 0 {
			continue
		}
		weight := f64(if entry.shared_ref_count > 0 { entry.shared_ref_count } else { 1 })
		base_pen := if from_tier == .vram { entry.next_vram_pen } else { entry.next_ram_pen }
		pen := base_pen * weight
		if !found || pen < best_pen || (pen == best_pen && entry.last_access < best_ts) {
			found = true
			best_req = req_id
			best_idx = idx
			best_pen = pen
			best_ts = entry.last_access
		}
	}

	if !found {
		return none
	}

	mut updated := mgr.requests[best_req]
	if from_tier == .vram {
		updated.layout.hbm_blocks--
		updated.layout.dram_blocks++
		mgr.total_hbm_blocks--
		mgr.total_dram_blocks++
	} else {
		updated.layout.dram_blocks--
		updated.layout.ssd_blocks++
		mgr.total_dram_blocks--
		mgr.total_ssd_blocks++
	}
	refresh_entry_penalties(mut updated, mgr.mc, &mgr.ml)
	mgr.requests[best_req] = updated

	return BraidEvictionCandidate{
		req_id:     best_req
		from_tier:  from_tier
		to_tier:    to_tier
		block_idx:  best_idx
		penalty_us: best_pen
	}
}

// 95% utilization / 10% oldest global LRU safety valve.
pub fn (mut mgr BraidKvManager) check_lru_safety_valve(used_blocks int, capacity_blocks int) []string {
	if capacity_blocks <= 0 {
		return []string{}
	}
	mgr.observed_hbm_capacity = capacity_blocks
	if mgr.requests.len == 0 {
		return []string{}
	}
	util := f64(used_blocks) / f64(capacity_blocks)
	if util < mgr.lru_util_threshold {
		return []string{}
	}
	mut entries := []BraidRequestEntry{cap: mgr.requests.len}
	for _, e in mgr.requests {
		entries << e
	}
	entries.sort(a.last_access < b.last_access)
	mut evict_n := int(math.ceil(f64(entries.len) * mgr.lru_evict_fraction))
	if evict_n < 1 {
		evict_n = 1
	}
	if evict_n > entries.len {
		evict_n = entries.len
	}
	mut evicted := []string{cap: evict_n}
	for i := 0; i < evict_n; i++ {
		rid := entries[i].req_id
		mut e := mgr.requests[rid] or { continue }
		if e.layout.hbm_blocks > 0 {
			// Demote tail HBM blocks to DRAM instead of preempting/unregistering the entire job.
			demote_n := if e.layout.hbm_blocks > 1 { (e.layout.hbm_blocks + 1) / 2 } else { 1 }
			e.layout.hbm_blocks -= demote_n
			e.layout.dram_blocks += demote_n
			mgr.total_hbm_blocks = if mgr.total_hbm_blocks >= demote_n {
				mgr.total_hbm_blocks - demote_n
			} else {
				0
			}
			mgr.total_dram_blocks += demote_n
			refresh_entry_penalties(mut e, mgr.mc, &mgr.ml)
			mgr.requests[rid] = e
			evicted << rid
			continue
		}
		evicted << rid
		_ = mgr.unregister_request(rid)
	}
	return evicted
}

// Zero-replica 3-stream layerwise store-load-compute overlapped swap plan.
pub fn (mgr &BraidKvManager) plan_overlapped_swap_slots(need_prefix_blocks int, free_hbm_slots int) OverlappedSwapPlan {
	need := if need_prefix_blocks > 0 { need_prefix_blocks } else { 0 }
	free_slots := if free_hbm_slots > 0 { free_hbm_slots } else { 0 }
	reserve := if mgr.reserve_chunk_pages > 0 { mgr.reserve_chunk_pages } else { 0 }
	usable_free := if free_slots > reserve { free_slots - reserve } else { 0 }
	evict_needed := if need > usable_free { need - usable_free } else { 0 }
	return OverlappedSwapPlan{
		need_prefix_blocks:       need
		free_hbm_slots:           free_slots
		evict_hbm_blocks:         evict_needed
		hbm_reserve_blocks:       reserve
		can_overlap_zero_replica: free_slots >= reserve
		streams:                  3
	}
}
