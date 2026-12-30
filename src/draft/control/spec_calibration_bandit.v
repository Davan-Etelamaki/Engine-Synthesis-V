// Bidirectional IPW Platt-logit + isotonic calibration with position-stratified
// proper scoring (Brier/NLL/ECE) and sliding-window gauss_ts_sw200 / SW-UCB
// double-estimator bandit for speculative draft-width selection.
module control

import math

pub const awq_mtp_ctx_backoff_tokens = 32768
pub const sw_bandit_window = 200
const sw_bandit_max_arms = 16
const cal_max_pos_strata = 8
const cal_iso_bins = 10
const cal_ece_bins = 5

pub enum SwBanditMode {
	gauss_ts_sw200
	sw_ucb
}

pub struct SwBanditDoubleEst {
pub mut:
	mode      SwBanditMode = .gauss_ts_sw200
	arms      [200]u8
	rewards   [200]f64
	parities  [200]u8
	head      int
	count     int
	arm_seq   [17]u64
	rng_state u64 = 0x9e3779b97f4a7c15
	ucb_c     f64 = 0.35
}

pub fn new_sw_bandit_double_est(mode SwBanditMode) SwBanditDoubleEst {
	return SwBanditDoubleEst{
		mode:      mode
		rng_state: 0x9e3779b97f4a7c15
		ucb_c:     0.35
	}
}

fn (mut b SwBanditDoubleEst) next_normal() f64 {
	// Deterministic SplitMix64 Box-Muller normal sample (zero global RNG).
	mut s1 := b.rng_state + u64(0x9e3779b97f4a7c15)
	b.rng_state = s1
	s1 = (s1 ^ (s1 >> 30)) * u64(0xbf58476d1ce4e5b9)
	s1 = (s1 ^ (s1 >> 27)) * u64(0x94d049bb133111eb)
	s1 = s1 ^ (s1 >> 31)
	mut s2 := b.rng_state + u64(0x9e3779b97f4a7c15)
	b.rng_state = s2
	s2 = (s2 ^ (s2 >> 30)) * u64(0xbf58476d1ce4e5b9)
	s2 = (s2 ^ (s2 >> 27)) * u64(0x94d049bb133111eb)
	s2 = s2 ^ (s2 >> 31)
	inv := 1.0 / f64(u64(1) << 53)
	u1 := math.max(f64(s1 >> 11) * inv, 1e-12)
	u2 := f64(s2 >> 11) * inv
	return math.sqrt(-2.0 * math.log(u1)) * math.cos(2.0 * math.pi * u2)
}

const sw_bandit_max_reward = 1.0e5

pub fn (mut b SwBanditDoubleEst) observe(width int, reward f64) {
	if width <= 0 || width > sw_bandit_max_arms || math.is_nan(reward) || math.is_inf(reward, 0)
		|| reward < 0.0 || reward > sw_bandit_max_reward {
		return
	}
	b.arms[b.head] = u8(width)
	b.rewards[b.head] = reward
	b.parities[b.head] = u8(b.arm_seq[width] & u64(1))
	b.arm_seq[width]++
	b.head = (b.head + 1) % sw_bandit_window
	if b.count < sw_bandit_window {
		b.count++
	}
}

pub fn (b &SwBanditDoubleEst) distinct_arms() int {
	mut seen := [17]bool{}
	mut total := 0
	for i := 0; i < b.count; i++ {
		w := int(b.arms[i])
		if w >= 1 && w <= sw_bandit_max_arms && !seen[w] {
			seen[w] = true
			total++
		}
	}
	return total
}

// select_arm_gated picks a draft width using split-A (gauss_ts_sw200 or SW-UCB) and
// returns its unbiased value estimated strictly on disjoint split-B samples.
// When allow_unpulled is false (and >= 1 arm is observed), unpulled arms are skipped
// so gated callers never deadlock behind a 0.0 unpulled value.
pub fn (mut b SwBanditDoubleEst) select_arm_gated(max_w int, prior_floor f64, allow_unpulled bool) (int, f64) {
	lim := if max_w <= 0 {
		1
	} else if max_w > sw_bandit_max_arms {
		sw_bandit_max_arms
	} else {
		max_w
	}
	mut n_a := [17]f64{}
	mut sum_a := [17]f64{}
	mut n_b := [17]f64{}
	mut sum_b := [17]f64{}
	mut total_a := 0.0
	mut sum_all_a := 0.0
	mut has_pulled_a := false
	for i := 0; i < b.count; i++ {
		w := int(b.arms[i])
		if w < 1 || w > lim {
			continue
		}
		r := b.rewards[i]
		if math.is_nan(r) || math.is_inf(r, 0) {
			continue
		}
		if b.parities[i] == 0 {
			n_a[w] += 1.0
			sum_a[w] += r
			total_a += 1.0
			sum_all_a += r
			has_pulled_a = true
		} else {
			n_b[w] += 1.0
			sum_b[w] += r
		}
	}
	// Two-pass centered variance on split-A (avoids Inf - Inf = NaN cancellation).
	mut mu_a_arr := [17]f64{}
	mut sq_dev_a := [17]f64{}
	mut max_mu_a := 0.0
	for w := 1; w <= lim; w++ {
		if n_a[w] > 0.0 {
			mu_a_arr[w] = sum_a[w] / n_a[w]
			if mu_a_arr[w] > max_mu_a {
				max_mu_a = mu_a_arr[w]
			}
		}
	}
	mut global_sq := 0.0
	mean_all_a := if total_a > 0.0 { sum_all_a / total_a } else { 0.0 }
	for i := 0; i < b.count; i++ {
		w := int(b.arms[i])
		if w < 1 || w > lim || b.parities[i] != 0 {
			continue
		}
		r := b.rewards[i]
		if math.is_nan(r) || math.is_inf(r, 0) {
			continue
		}
		da := r - mu_a_arr[w]
		sq_dev_a[w] += da * da
		dg := r - mean_all_a
		global_sq += dg * dg
	}
	floor_val := if math.is_nan(prior_floor) || math.is_inf(prior_floor, 0) || prior_floor < 0.0 {
		0.0
	} else {
		prior_floor
	}
	prior_mu := math.max(floor_val, mean_all_a)
	global_std := if total_a > 1.0 { math.sqrt(global_sq / (total_a - 1.0)) } else { 0.0 }
	reward_scale := math.max(prior_mu, math.max(global_std, 1.0e-3))
	prior_sd := math.max(0.25 * reward_scale, 1.0e-3)
	eff_ucb_c := b.ucb_c * reward_scale
	eff_allow_unpulled := allow_unpulled || !has_pulled_a
	mut best_w := 1
	mut best_score := math.inf(-1)
	mut picked_any := false
	log_t := math.log(math.max(total_a, 2.0))
	for w := 1; w <= lim; w++ {
		na := n_a[w]
		if na <= 0.0 && !eff_allow_unpulled {
			continue
		}
		mu_a := mu_a_arr[w]
		var_a := if na > 1.0 {
			math.max(sq_dev_a[w] / (na - 1.0), 0.01 * reward_scale * reward_scale)
		} else {
			prior_sd * prior_sd
		}
		score := match b.mode {
			.gauss_ts_sw200 {
				if na <= 0.0 {
					prior_mu + prior_sd * b.next_normal()
				} else {
					mu_a + math.sqrt(var_a / (na + 1.0)) * b.next_normal()
				}
			}
			.sw_ucb {
				if na <= 0.0 {
					math.max(max_mu_a, prior_mu) + eff_ucb_c * math.sqrt(log_t) +
						0.1 * reward_scale
				} else {
					mu_a + eff_ucb_c * math.sqrt(log_t / na)
				}
			}
		}
		if !picked_any || score > best_score {
			best_score = score
			best_w = w
			picked_any = true
		}
	}
	// Double-Estimator: value pulled arm on disjoint split-B; unpulled explores at prior_mu.
	de_val := if n_b[best_w] > 0.0 {
		sum_b[best_w] / n_b[best_w]
	} else if n_a[best_w] > 0.0 {
		mu_a_arr[best_w]
	} else {
		prior_mu
	}
	return best_w, de_val
}

pub struct BidirectionalCalibrator {
pub mut:
	platt_a   f64 = 1.0
	platt_b   f64
	iso_w     [10]f64
	iso_y     [10]f64
	iso_p     [10]f64
	iso_total f64
	pos_w     [8]f64
	pos_brier [8]f64
	pos_nll   [8]f64
	ece_n     [40]f64
	ece_p     [40]f64
	ece_y     [40]f64
}

pub fn new_bidirectional_calibrator() BidirectionalCalibrator {
	mut c := BidirectionalCalibrator{
		platt_a: 1.0
	}
	for i := 0; i < cal_iso_bins; i++ {
		c.iso_p[i] = (f64(i) + 0.5) / f64(cal_iso_bins)
	}
	return c
}

fn cal_sigmoid(z f64) f64 {
	if z >= 32.0 {
		return 1.0
	}
	if z <= -32.0 {
		return 0.0
	}
	return 1.0 / (1.0 + math.exp(-z))
}

fn cal_logit(p f64) f64 {
	pc := clamp_f64(p, 1e-4, 1.0 - 1e-4)
	return math.log(pc / (1.0 - pc))
}

fn cal_iso_bin(p f64) int {
	b := int(p * f64(cal_iso_bins))
	if b < 0 {
		return 0
	}
	if b >= cal_iso_bins {
		return cal_iso_bins - 1
	}
	return b
}

fn (mut c BidirectionalCalibrator) refit_isotonic_pav() {
	// Pool Adjacent Violators (O(10)) enforcing monotone iso_p[0] <= ... <= iso_p[9].
	mut blk_w := [10]f64{}
	mut blk_y := [10]f64{}
	mut blk_end := [10]int{}
	mut n_blk := 0
	for i := 0; i < cal_iso_bins; i++ {
		w := c.iso_w[i]
		y := c.iso_y[i]
		if w <= 1e-9 {
			continue
		}
		blk_w[n_blk] = w
		blk_y[n_blk] = y
		blk_end[n_blk] = i
		n_blk++
		for n_blk >= 2 {
			prev_avg := blk_y[n_blk - 2] / blk_w[n_blk - 2]
			cur_avg := blk_y[n_blk - 1] / blk_w[n_blk - 1]
			if prev_avg <= cur_avg {
				break
			}
			blk_w[n_blk - 2] += blk_w[n_blk - 1]
			blk_y[n_blk - 2] += blk_y[n_blk - 1]
			blk_end[n_blk - 2] = blk_end[n_blk - 1]
			n_blk--
		}
	}
	if n_blk == 0 {
		return
	}
	mut start := 0
	for k := 0; k < n_blk; k++ {
		avg := clamp_f64(blk_y[k] / blk_w[k], 0.0, 1.0)
		end := blk_end[k]
		for j := start; j <= end; j++ {
			c.iso_p[j] = avg
		}
		start = end + 1
	}
	// Fill empty trailing bins monotonically from last occupied block.
	last_val := c.iso_p[start - 1]
	for j := start; j < cal_iso_bins; j++ {
		c.iso_p[j] = last_val
	}
}

pub fn (c &BidirectionalCalibrator) calibrate(p_raw f64) f64 {
	if math.is_nan(p_raw) || math.is_inf(p_raw, 0) || p_raw <= 0.0 {
		return 0.0
	}
	if p_raw >= 1.0 {
		return 1.0
	}
	z := cal_logit(p_raw)
	p_platt := cal_sigmoid(c.platt_a * z + c.platt_b)
	if c.iso_total < 4.0 {
		return clamp_f64(p_platt, 0.0, 1.0)
	}
	p_iso := c.iso_p[cal_iso_bin(p_raw)]
	return clamp_f64(0.70 * p_platt + 0.30 * p_iso, 0.0, 1.0)
}

pub fn (mut c BidirectionalCalibrator) observe(pos int, p_raw f64, hit bool, ipw_weight f64) {
	if math.is_nan(p_raw) || math.is_inf(p_raw, 0) || math.is_nan(ipw_weight)
		|| math.is_inf(ipw_weight, 0) {
		return
	}
	p := clamp_f64(p_raw, 1e-4, 1.0 - 1e-4)
	w := clamp_f64(ipw_weight, 0.25, 8.0)
	y := if hit { 1.0 } else { 0.0 }
	s := if pos < 0 {
		0
	} else if pos >= cal_max_pos_strata {
		cal_max_pos_strata - 1
	} else {
		pos
	}
	// Prequential proper scoring (computed strictly before parameter update).
	p_cal := clamp_f64(c.calibrate(p), 1e-6, 1.0 - 1e-6)
	brier := (p_cal - y) * (p_cal - y)
	nll := -(y * math.log(p_cal) + (1.0 - y) * math.log(1.0 - p_cal))
	alpha_m := 0.12
	if c.pos_w[s] <= 0.0 {
		c.pos_brier[s] = brier
		c.pos_nll[s] = nll
	} else {
		c.pos_brier[s] = (1.0 - alpha_m) * c.pos_brier[s] + alpha_m * brier
		c.pos_nll[s] = (1.0 - alpha_m) * c.pos_nll[s] + alpha_m * nll
	}
	c.pos_w[s] += 1.0
	eb := int(p_cal * f64(cal_ece_bins))
	ebi := if eb < 0 {
		0
	} else if eb >= cal_ece_bins {
		cal_ece_bins - 1
	} else {
		eb
	}
	idx := s * cal_ece_bins + ebi
	c.ece_n[idx] = c.ece_n[idx] * 0.99 + 1.0
	c.ece_p[idx] = c.ece_p[idx] * 0.99 + p_cal
	c.ece_y[idx] = c.ece_y[idx] * 0.99 + y

	// Bidirectional IPW Platt-logit SGD update with light L2 anchor to (a=1, b=0).
	z := cal_logit(p)
	p_platt := cal_sigmoid(c.platt_a * z + c.platt_b)
	g := (p_platt - y) * w
	lr := 0.10
	reg := 0.005
	c.platt_a = clamp_f64(c.platt_a - lr * (g * z + reg * (c.platt_a - 1.0)), 0.25, 3.0)
	c.platt_b = clamp_f64(c.platt_b - lr * (g + reg * c.platt_b), -4.0, 4.0)

	// Online decayed isotonic update + PAV monotonization.
	bin := cal_iso_bin(p)
	for i := 0; i < cal_iso_bins; i++ {
		c.iso_w[i] *= 0.985
		c.iso_y[i] *= 0.985
	}
	c.iso_w[bin] += w
	c.iso_y[bin] += w * y
	mut tot := 0.0
	for i := 0; i < cal_iso_bins; i++ {
		tot += c.iso_w[i]
	}
	c.iso_total = tot
	c.refit_isotonic_pav()
}

pub fn (c &BidirectionalCalibrator) metrics_at_pos(pos int) (f64, f64, f64) {
	s := if pos < 0 {
		0
	} else if pos >= cal_max_pos_strata {
		cal_max_pos_strata - 1
	} else {
		pos
	}
	mut total_n := 0.0
	mut ece := 0.0
	base := s * cal_ece_bins
	for b := 0; b < cal_ece_bins; b++ {
		n := c.ece_n[base + b]
		if n > 1e-9 {
			total_n += n
			ece += n * math.abs(c.ece_y[base + b] / n - c.ece_p[base + b] / n)
		}
	}
	eff_ece := if total_n > 1e-9 { ece / total_n } else { 0.0 }
	return c.pos_brier[s], c.pos_nll[s], eff_ece
}
