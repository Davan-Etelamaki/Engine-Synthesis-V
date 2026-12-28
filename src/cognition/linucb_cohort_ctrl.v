module cognition

import math

// Adaptive control, scheduling, and speculative drafting primitives:
// - Sherman-Morrison d=4 LinUCB contextual bandit + ADWIN Hoeffding drift detector
//   + offline per-segment shadow replay gate.
// - Log-space proportional-fair ServicePrice + survival-curve cohort scheduler.
// - Coupon-collector MoE active-expert roofline estimator + m_cap batch cap
//   + physical-layer attention-residual boundary guard.
// - 16 MiB modular n-gram hash table + neural drafter cascade arbiter.
// - Absorbed-readout bias-gated attention configuration & validation.
// - JumpNoiseBank stateless Box-Muller jumpable PRNG bank + fold_head key mixer.

pub const linucb_dim = 4
pub const linucb_bonus_cap_mult = f64(10.0)
pub const adwin_default_delta = f64(0.002)
pub const moe_coupon_excess_discount = f64(0.65)
pub const ngram_default_table_bytes = 16 * 1024 * 1024
pub const ngram_slot_bytes = 16
pub const ngram_default_n_min = 3
pub const ngram_default_n_match = 6
pub const ngram_default_n_max = 16
pub const ngram_default_neural_fallback_k = 2

fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

fn stable_softplus(x f64) f64 {
	if x > 40.0 {
		return x
	}
	if x < -40.0 {
		return math.exp(x)
	}
	return math.log(1.0 + math.exp(x))
}

fn invert_4x4(mat [4][4]f64) ![4][4]f64 {
	mut a := [4][4]f64{}
	mut inv := [4][4]f64{}
	for i := 0; i < 4; i++ {
		inv[i][i] = 1.0
		for j := 0; j < 4; j++ {
			if !is_finite_f64(mat[i][j]) {
				return error('non-finite entry in 4x4 matrix at [${i}][${j}] in invert_4x4')
			}
			a[i][j] = mat[i][j]
		}
	}
	for col := 0; col < 4; col++ {
		mut pivot_row := col
		mut max_val := math.abs(a[col][col])
		for r := col + 1; r < 4; r++ {
			v := math.abs(a[r][col])
			if v > max_val {
				max_val = v
				pivot_row = r
			}
		}
		if max_val < 1e-12 || !is_finite_f64(max_val) {
			return error('singular or non-finite 4x4 matrix in invert_4x4')
		}
		if pivot_row != col {
			for c := 0; c < 4; c++ {
				tmp_a := a[col][c]
				a[col][c] = a[pivot_row][c]
				a[pivot_row][c] = tmp_a
				tmp_i := inv[col][c]
				inv[col][c] = inv[pivot_row][c]
				inv[pivot_row][c] = tmp_i
			}
		}
		piv := a[col][col]
		for c := 0; c < 4; c++ {
			a[col][c] /= piv
			inv[col][c] /= piv
		}
		for r := 0; r < 4; r++ {
			if r == col {
				continue
			}
			factor := a[r][col]
			if factor == 0.0 {
				continue
			}
			for c := 0; c < 4; c++ {
				a[r][c] -= factor * a[col][c]
				inv[r][c] -= factor * inv[col][c]
			}
		}
	}
	return inv
}

// ============================================================================
// 1. Sherman-Morrison d=4 LinUCB Contextual Bandit
// ============================================================================

pub struct LinUcbArm {
pub mut:
	a                  [4][4]f64
	a_inv              [4][4]f64
	b                  [4]f64
	updates            int
	since_last_rebuild int
	reward_sum         f64
}

pub struct LinUcbBandit {
pub mut:
	arms             []LinUcbArm
	alpha            f64
	lambda           f64
	rebuild_interval int
}

fn make_identity_arm(lambda f64) LinUcbArm {
	mut arm := LinUcbArm{}
	inv_l := 1.0 / lambda
	for i := 0; i < linucb_dim; i++ {
		arm.a[i][i] = lambda
		arm.a_inv[i][i] = inv_l
	}
	return arm
}

pub fn new_linucb_bandit(num_arms int, alpha f64, lambda f64, rebuild_interval int) !LinUcbBandit {
	if num_arms <= 0 {
		return error('num_arms must be positive, got ${num_arms}')
	}
	if !is_finite_f64(alpha) || alpha < 0.0 {
		return error('alpha must be finite and non-negative, got ${alpha}')
	}
	if !is_finite_f64(lambda) || lambda <= 0.0 {
		return error('lambda must be finite and positive, got ${lambda}')
	}
	if rebuild_interval <= 0 {
		return error('rebuild_interval must be positive, got ${rebuild_interval}')
	}
	mut arms := []LinUcbArm{cap: num_arms}
	for _ in 0 .. num_arms {
		arms << make_identity_arm(lambda)
	}
	return LinUcbBandit{
		arms:             arms
		alpha:            alpha
		lambda:           lambda
		rebuild_interval: rebuild_interval
	}
}

pub fn (b &LinUcbBandit) score_arm(arm_idx int, x [4]f64) !f64 {
	if arm_idx < 0 || arm_idx >= b.arms.len {
		return error('arm_idx out of range: ${arm_idx}')
	}
	arm := b.arms[arm_idx]
	greedy_fallback := if arm.updates > 0 { arm.reward_sum / f64(arm.updates) } else { 0.0 }
	for i := 0; i < linucb_dim; i++ {
		if !is_finite_f64(x[i]) {
			return greedy_fallback
		}
	}
	// theta = A_inv * b, v = A_inv * x
	mut theta := [4]f64{}
	mut v := [4]f64{}
	for i := 0; i < linucb_dim; i++ {
		mut s_b := f64(0.0)
		mut s_x := f64(0.0)
		for j := 0; j < linucb_dim; j++ {
			s_b += arm.a_inv[i][j] * arm.b[j]
			s_x += arm.a_inv[i][j] * x[j]
		}
		theta[i] = s_b
		v[i] = s_x
	}
	mut mean := f64(0.0)
	mut variance := f64(0.0)
	for i := 0; i < linucb_dim; i++ {
		mean += theta[i] * x[i]
		variance += x[i] * v[i]
	}
	if !is_finite_f64(mean) || !is_finite_f64(variance) {
		return greedy_fallback
	}
	if variance < 0.0 {
		variance = 0.0
	}
	mut bonus := b.alpha * math.sqrt(variance)
	max_bonus := linucb_bonus_cap_mult * b.alpha
	if bonus > max_bonus {
		bonus = max_bonus
	}
	score := mean + bonus
	if !is_finite_f64(score) {
		return greedy_fallback
	}
	return score
}

pub fn (b &LinUcbBandit) select_arm(x [4]f64) !(int, f64) {
	if b.arms.len == 0 {
		return error('bandit has no arms')
	}
	mut best_idx := 0
	mut best_score := b.score_arm(0, x)!
	for i := 1; i < b.arms.len; i++ {
		sc := b.score_arm(i, x)!
		if sc > best_score {
			best_score = sc
			best_idx = i
		}
	}
	return best_idx, best_score
}

pub fn (mut b LinUcbBandit) rebuild_arm_inverse(arm_idx int) ! {
	if arm_idx < 0 || arm_idx >= b.arms.len {
		return error('arm_idx out of range: ${arm_idx}')
	}
	inv := invert_4x4(b.arms[arm_idx].a)!
	b.arms[arm_idx].a_inv = inv
	b.arms[arm_idx].since_last_rebuild = 0
}

pub fn (mut b LinUcbBandit) update(arm_idx int, x [4]f64, reward f64) ! {
	if arm_idx < 0 || arm_idx >= b.arms.len {
		return error('arm_idx out of range: ${arm_idx}')
	}
	if !is_finite_f64(reward) {
		return error('non-finite reward in LinUcbBandit.update')
	}
	for i := 0; i < linucb_dim; i++ {
		if !is_finite_f64(x[i]) {
			return error('non-finite feature x[${i}] in LinUcbBandit.update')
		}
	}
	mut arm := &b.arms[arm_idx]
	// Exact A += x x^T and b += reward * x.
	for i := 0; i < linucb_dim; i++ {
		arm.b[i] += reward * x[i]
		for j := 0; j < linucb_dim; j++ {
			arm.a[i][j] += x[i] * x[j]
		}
	}
	arm.updates++
	arm.reward_sum += reward
	arm.since_last_rebuild++

	// Sherman-Morrison O(d^2) rank-1 inverse update:
	// A_inv_new = A_inv - (v v^T) / (1 + x^T v), where v = A_inv x.
	mut v := [4]f64{}
	mut xtv := f64(0.0)
	for i := 0; i < linucb_dim; i++ {
		mut s := f64(0.0)
		for j := 0; j < linucb_dim; j++ {
			s += arm.a_inv[i][j] * x[j]
		}
		v[i] = s
		xtv += x[i] * s
	}
	denom := 1.0 + xtv
	if arm.since_last_rebuild >= b.rebuild_interval || denom <= 1e-12 || !is_finite_f64(denom) {
		b.rebuild_arm_inverse(arm_idx)!
		return
	}
	inv_denom := 1.0 / denom
	for i := 0; i < linucb_dim; i++ {
		for j := 0; j < linucb_dim; j++ {
			arm.a_inv[i][j] -= v[i] * v[j] * inv_denom
		}
	}
}

pub fn (mut b LinUcbBandit) reset_all() {
	for i := 0; i < b.arms.len; i++ {
		b.arms[i] = make_identity_arm(b.lambda)
	}
}

// ============================================================================
// 2. ADWIN Sliding-Window Hoeffding Drift Detector
// ============================================================================

pub struct AdwinDriftDetector {
pub mut:
	samples       []f64
	max_window    int
	min_subwindow int
	delta         f64
	drift_count   int
}

pub fn new_adwin_detector(max_window int, min_subwindow int, delta f64) !AdwinDriftDetector {
	if max_window < 4 {
		return error('max_window must be >= 4, got ${max_window}')
	}
	if min_subwindow < 2 || 2 * min_subwindow > max_window {
		return error('invalid min_subwindow ${min_subwindow} for max_window ${max_window}')
	}
	if !is_finite_f64(delta) || delta <= 0.0 || delta >= 1.0 {
		return error('delta must be in (0, 1), got ${delta}')
	}
	return AdwinDriftDetector{
		samples:       []f64{cap: max_window + 1}
		max_window:    max_window
		min_subwindow: min_subwindow
		delta:         delta
	}
}

pub fn (mut d AdwinDriftDetector) observe(value f64) !bool {
	if !is_finite_f64(value) {
		return error('non-finite sample in AdwinDriftDetector.observe')
	}
	d.samples << value
	for d.samples.len > d.max_window {
		d.samples.delete(0)
	}
	n := d.samples.len
	if n < 2 * d.min_subwindow {
		return false
	}
	mut total_sum := f64(0.0)
	for v in d.samples {
		total_sum += v
	}
	mut prefix_sum := f64(0.0)
	for split := 0; split < d.min_subwindow - 1; split++ {
		prefix_sum += d.samples[split]
	}
	for split := d.min_subwindow; split <= n - d.min_subwindow; split++ {
		prefix_sum += d.samples[split - 1]
		n_old := f64(split)
		n_new := f64(n - split)
		mean_old := prefix_sum / n_old
		mean_new := (total_sum - prefix_sum) / n_new
		m := (n_old * n_new) / f64(n)
		eps := math.sqrt((1.0 / (2.0 * m)) * math.log(4.0 * f64(n) / d.delta))
		if math.abs(mean_old - mean_new) >= eps {
			d.samples = d.samples[split..].clone()
			d.drift_count++
			return true
		}
	}
	return false
}

pub fn (d &AdwinDriftDetector) window_mean() f64 {
	if d.samples.len == 0 {
		return 0.0
	}
	mut s := f64(0.0)
	for v in d.samples {
		s += v
	}
	return s / f64(d.samples.len)
}

pub fn (d &AdwinDriftDetector) window_len() int {
	return d.samples.len
}

// ============================================================================
// 3. Offline Per-Segment Shadow Replay Gate
// ============================================================================

pub struct ReplayEvent {
pub:
	context_key       string
	segment           string
	baseline_action   int
	candidate_action  int
	action_rewards    []f64
	action_latency_ms []f64
}

pub struct ReplayGateThresholds {
pub:
	min_segment_events        int = 1
	min_reward_delta          f64
	max_latency_regression_ms f64
}

pub struct SegmentReplayReport {
pub:
	segment                   string
	event_count               int
	baseline_mean_reward      f64
	candidate_mean_reward     f64
	reward_delta              f64
	baseline_mean_latency_ms  f64
	candidate_mean_latency_ms f64
	latency_delta_ms          f64
	passed                    bool
	reason                    string
}

pub struct ReplayGateResult {
pub:
	promoted        bool
	total_events    int
	segments        []SegmentReplayReport
	failed_segments []string
}

struct SegmentAccum {
mut:
	count    int
	base_rew f64
	cand_rew f64
	base_lat f64
	cand_lat f64
}

pub fn evaluate_shadow_replay(events []ReplayEvent, thresholds ReplayGateThresholds) !ReplayGateResult {
	if events.len == 0 {
		return error('evaluate_shadow_replay requires non-empty events')
	}
	if thresholds.min_segment_events <= 0 {
		return error('min_segment_events must be positive')
	}
	if !is_finite_f64(thresholds.min_reward_delta) || !is_finite_f64(thresholds.max_latency_regression_ms) {
		return error('thresholds must be finite')
	}
	mut accums := map[string]SegmentAccum{}
	for idx, ev in events {
		if ev.segment.len == 0 {
			return error('event ${idx} has empty segment')
		}
		if ev.action_rewards.len == 0 || ev.action_rewards.len != ev.action_latency_ms.len {
			return error('event ${idx} action_rewards/action_latency_ms length mismatch')
		}
		if ev.baseline_action < 0 || ev.baseline_action >= ev.action_rewards.len {
			return error('event ${idx} baseline_action out of range')
		}
		if ev.candidate_action < 0 || ev.candidate_action >= ev.action_rewards.len {
			return error('event ${idx} candidate_action out of range')
		}
		br := ev.action_rewards[ev.baseline_action]
		cr := ev.action_rewards[ev.candidate_action]
		bl := ev.action_latency_ms[ev.baseline_action]
		cl := ev.action_latency_ms[ev.candidate_action]
		if !is_finite_f64(br) || !is_finite_f64(cr) || !is_finite_f64(bl) || !is_finite_f64(cl) {
			return error('event ${idx} has non-finite reward or latency')
		}
		mut acc := accums[ev.segment]
		acc.count++
		acc.base_rew += br
		acc.cand_rew += cr
		acc.base_lat += bl
		acc.cand_lat += cl
		accums[ev.segment] = acc
	}
	mut seg_names := accums.keys()
	seg_names.sort()
	mut reports := []SegmentReplayReport{cap: seg_names.len}
	mut failed := []string{}
	for seg in seg_names {
		acc := accums[seg]
		inv_n := 1.0 / f64(acc.count)
		base_rew := acc.base_rew * inv_n
		cand_rew := acc.cand_rew * inv_n
		rew_delta := cand_rew - base_rew
		base_lat := acc.base_lat * inv_n
		cand_lat := acc.cand_lat * inv_n
		lat_delta := cand_lat - base_lat
		mut ok := true
		mut reason := 'ok'
		if acc.count < thresholds.min_segment_events {
			ok = false
			reason = 'insufficient events'
		} else if rew_delta < thresholds.min_reward_delta {
			ok = false
			reason = 'reward regression'
		} else if lat_delta > thresholds.max_latency_regression_ms {
			ok = false
			reason = 'latency regression'
		}
		if !ok {
			failed << seg
		}
		reports << SegmentReplayReport{
			segment:                   seg
			event_count:               acc.count
			baseline_mean_reward:      base_rew
			candidate_mean_reward:     cand_rew
			reward_delta:              rew_delta
			baseline_mean_latency_ms:  base_lat
			candidate_mean_latency_ms: cand_lat
			latency_delta_ms:          lat_delta
			passed:                    ok
			reason:                    reason
		}
	}
	return ReplayGateResult{
		promoted:        failed.len == 0
		total_events:    events.len
		segments:        reports
		failed_segments: failed
	}
}

// ============================================================================
// 4. Log-Space ServicePrice + Survival-Curve Cohort Scheduler
// ============================================================================

pub struct ServicePrice {
pub mut:
	log_price f64
	mass      f64
	tau       f64
	min_price f64
	max_price f64
}

pub fn new_service_price(initial_price f64, mass f64, tau f64, min_price f64, max_price f64) !ServicePrice {
	if !is_finite_f64(initial_price) || !is_finite_f64(min_price) || !is_finite_f64(max_price) {
		return error('service price bounds must be finite')
	}
	if min_price <= 0.0 || max_price < min_price {
		return error('invalid price bounds [${min_price}, ${max_price}]')
	}
	if initial_price < min_price || initial_price > max_price {
		return error('initial_price ${initial_price} outside [${min_price}, ${max_price}]')
	}
	if !is_finite_f64(mass) || mass <= 0.0 || !is_finite_f64(tau) || tau <= 0.0 {
		return error('mass and tau must be positive finite values')
	}
	return ServicePrice{
		log_price: math.log(initial_price)
		mass:      mass
		tau:       tau
		min_price: min_price
		max_price: max_price
	}
}

pub fn (p &ServicePrice) price() f64 {
	return math.exp(p.log_price)
}

// observe integrates dp/dt = (demand_rate - p * capacity_rate) / (mass * tau)
// in log-space: d(ln p)/dt = (demand_rate / p - capacity_rate) / (mass * tau).
pub fn (mut p ServicePrice) observe(demand_rate f64, capacity_rate f64, dt f64) !f64 {
	if !is_finite_f64(demand_rate) || demand_rate < 0.0 {
		return error('demand_rate must be non-negative finite')
	}
	if !is_finite_f64(capacity_rate) || capacity_rate < 0.0 {
		return error('capacity_rate must be non-negative finite')
	}
	if !is_finite_f64(dt) || dt <= 0.0 {
		return error('dt must be positive finite')
	}
	cur_p := math.exp(p.log_price)
	d_log_p := dt * (demand_rate / cur_p - capacity_rate) / (p.mass * p.tau)
	mut next_log_p := p.log_price + d_log_p
	min_lp := math.log(p.min_price)
	max_lp := math.log(p.max_price)
	if next_log_p < min_lp {
		next_log_p = min_lp
	}
	if next_log_p > max_lp {
		next_log_p = max_lp
	}
	p.log_price = next_log_p
	return math.exp(p.log_price)
}

// rebase_upward raises the service price to at least target_floor_price across
// prefill-to-decode boundaries without ever reducing it.
pub fn (mut p ServicePrice) rebase_upward(target_floor_price f64) !f64 {
	if !is_finite_f64(target_floor_price) || target_floor_price <= 0.0 {
		return error('target_floor_price must be positive finite')
	}
	mut clamped := target_floor_price
	if clamped > p.max_price {
		clamped = p.max_price
	}
	if clamped < p.min_price {
		clamped = p.min_price
	}
	target_lp := math.log(clamped)
	if target_lp > p.log_price {
		p.log_price = target_lp
	}
	return math.exp(p.log_price)
}

pub struct SurvivalCurveCache {
pub mut:
	max_draft_len int
	curves        map[int][]f64
}

pub fn new_survival_curve_cache(max_draft_len int) !SurvivalCurveCache {
	if max_draft_len <= 0 {
		return error('max_draft_len must be positive, got ${max_draft_len}')
	}
	return SurvivalCurveCache{
		max_draft_len: max_draft_len
		curves:        map[int][]f64{}
	}
}

const survival_curve_max_slots = 4096

pub fn (mut c SurvivalCurveCache) update_slot(slot_id int, survival_probs []f64) ! {
	if slot_id < 0 {
		return error('slot_id must be non-negative')
	}
	if survival_probs.len == 0 || survival_probs.len > c.max_draft_len {
		return error('survival_probs len ${survival_probs.len} out of range 1..${c.max_draft_len}')
	}
	mut prev := f64(1.0)
	for i, sp in survival_probs {
		if !is_finite_f64(sp) || sp < 0.0 || sp > 1.0 {
			return error('survival_probs[${i}] must be in [0, 1], got ${sp}')
		}
		if sp > prev + 1e-12 {
			return error('survival curve must be non-increasing at index ${i}')
		}
		prev = sp
	}
	if slot_id !in c.curves && c.curves.len >= survival_curve_max_slots {
		mut evict_id := -1
		for sid, _ in c.curves {
			if evict_id < 0 || sid < evict_id {
				evict_id = sid
			}
		}
		if evict_id >= 0 {
			c.curves.delete(evict_id)
		}
	}
	c.curves[slot_id] = survival_probs.clone()
}

pub fn (c &SurvivalCurveCache) expected_tokens(slot_id int, draft_len int) !f64 {
	if draft_len < 0 || draft_len > c.max_draft_len {
		return error('draft_len ${draft_len} out of range 0..${c.max_draft_len}')
	}
	if draft_len == 0 {
		return 1.0
	}
	curve := c.curves[slot_id] or {
		return error('unknown slot_id ${slot_id} in SurvivalCurveCache')
	}
	mut total := f64(1.0)
	limit := if draft_len < curve.len { draft_len } else { curve.len }
	for k := 0; k < limit; k++ {
		total += curve[k]
	}
	return total
}

pub struct CohortCandidate {
pub:
	cohort_id        int
	expected_value   f64
	duration_ms      f64
	decode_age_price f64
}

pub fn score_cohort_value_rate(cand CohortCandidate) !f64 {
	if !is_finite_f64(cand.expected_value) || !is_finite_f64(cand.duration_ms)
		|| !is_finite_f64(cand.decode_age_price) {
		return error('CohortCandidate fields must be finite')
	}
	if cand.duration_ms <= 0.0 {
		return error('duration_ms must be positive, got ${cand.duration_ms}')
	}
	if cand.decode_age_price < 0.0 {
		return error('decode_age_price must be non-negative, got ${cand.decode_age_price}')
	}
	return cand.expected_value / cand.duration_ms - cand.decode_age_price * cand.duration_ms * 0.5
}

pub fn select_best_cohort(candidates []CohortCandidate) !int {
	if candidates.len == 0 {
		return error('select_best_cohort requires at least one candidate')
	}
	mut best_id := candidates[0].cohort_id
	mut best_score := score_cohort_value_rate(candidates[0])!
	for i := 1; i < candidates.len; i++ {
		sc := score_cohort_value_rate(candidates[i])!
		if sc > best_score {
			best_score = sc
			best_id = candidates[i].cohort_id
		}
	}
	return best_id
}

pub fn (c &SurvivalCurveCache) optimal_draft_len(slot_id int, step_durations_ms []f64, decode_age_price f64) !int {
	if step_durations_ms.len == 0 {
		return error('step_durations_ms must be non-empty')
	}
	if slot_id !in c.curves {
		return error('unknown slot_id ${slot_id} in SurvivalCurveCache')
	}
	max_k := if step_durations_ms.len - 1 < c.max_draft_len {
		step_durations_ms.len - 1
	} else {
		c.max_draft_len
	}
	mut best_k := 0
	mut best_rate := -1e300
	for k := 0; k <= max_k; k++ {
		exp_toks := c.expected_tokens(slot_id, k)!
		rate := score_cohort_value_rate(CohortCandidate{
			cohort_id:        k
			expected_value:   exp_toks
			duration_ms:      step_durations_ms[k]
			decode_age_price: decode_age_price
		})!
		if rate > best_rate {
			best_rate = rate
			best_k = k
		}
	}
	return best_k
}

// counterfactual_narrow_accepted returns the exact accepted count a narrower
// speculative width `narrow_k` would have achieved given `accepted` tokens
// accepted from a wider verification step: min(accepted, narrow_k).
@[inline]
pub fn counterfactual_narrow_accepted(accepted int, narrow_k int) int {
	if accepted <= 0 || narrow_k <= 0 {
		return 0
	}
	return if accepted < narrow_k { accepted } else { narrow_k }
}

// observe_counterfactual_narrow_blocks updates every bandit arm k in 1..min(proposed, arms.len)
// using the exact free counterfactual reward min(accepted, k) / step_ms so narrower
// candidate widths learn from wider verification steps at zero extra GPU cost.
pub fn (mut b LinUcbBandit) observe_counterfactual_narrow_blocks(x [4]f64, proposed int, accepted int, step_ms f64) int {
	max_k := if proposed < b.arms.len { proposed } else { b.arms.len }
	if max_k <= 0 {
		return 0
	}
	dur := if is_finite_f64(step_ms) && step_ms > 1e-3 { step_ms } else { 10.0 }
	mut updated := 0
	for k := 1; k <= max_k; k++ {
		cf_acc := counterfactual_narrow_accepted(accepted, k)
		reward := f64(1 + cf_acc) / dur
		b.update(k - 1, x, reward) or {
			eprintln('[linucb] warn=counterfactual_update_failed arm=${k - 1} err=${err.msg()}')
			continue
		}
		updated++
	}
	return updated
}

// ============================================================================
// 5. Coupon-Collector MoE Roofline Estimator + m_cap + Physical Layer Guard
// ============================================================================

pub struct MoeRooflineBudget {
pub:
	num_experts            int
	top_k                  int
	bytes_per_expert       f64
	bandwidth_bytes_per_ms f64
	base_step_ms           f64
	m_cap                  int
}

pub fn estimate_moe_active_experts(num_experts int, top_k int, rows int) !f64 {
	if num_experts <= 0 {
		return error('num_experts must be positive, got ${num_experts}')
	}
	if top_k <= 0 || top_k > num_experts {
		return error('top_k ${top_k} must be in 1..${num_experts}')
	}
	if rows <= 0 {
		return error('rows must be positive, got ${rows}')
	}
	e := f64(num_experts)
	k := f64(top_k)
	raw_coupon := e * (1.0 - math.pow(1.0 - k / e, f64(rows)))
	excess := raw_coupon - k
	mut uniq := k + moe_coupon_excess_discount * (if excess > 0.0 { excess } else { 0.0 })
	if uniq > e {
		uniq = e
	}
	return uniq
}

pub fn estimate_moe_step_bytes_and_ms(budget MoeRooflineBudget, rows int) !(f64, f64, f64) {
	if !is_finite_f64(budget.bytes_per_expert) || budget.bytes_per_expert <= 0.0 {
		return error('bytes_per_expert must be positive finite')
	}
	if !is_finite_f64(budget.bandwidth_bytes_per_ms) || budget.bandwidth_bytes_per_ms <= 0.0 {
		return error('bandwidth_bytes_per_ms must be positive finite')
	}
	if !is_finite_f64(budget.base_step_ms) || budget.base_step_ms < 0.0 {
		return error('base_step_ms must be non-negative finite')
	}
	if budget.m_cap < 0 {
		return error('m_cap must be non-negative')
	}
	raw_uniq := estimate_moe_active_experts(budget.num_experts, budget.top_k, rows)!
	mut eff_uniq := raw_uniq
	if budget.m_cap > 0 && eff_uniq > f64(budget.m_cap) {
		eff_uniq = f64(budget.m_cap)
	}
	total_bytes := eff_uniq * budget.bytes_per_expert
	est_ms := budget.base_step_ms + total_bytes / budget.bandwidth_bytes_per_ms
	return eff_uniq, total_bytes, est_ms
}

pub fn moe_roofline_gate_allows(budget MoeRooflineBudget, rows int, max_bytes f64, max_ms f64) !bool {
	if !is_finite_f64(max_bytes) || max_bytes <= 0.0 || !is_finite_f64(max_ms) || max_ms <= 0.0 {
		return error('max_bytes and max_ms must be positive finite')
	}
	_, total_bytes, est_ms := estimate_moe_step_bytes_and_ms(budget, rows)!
	return total_bytes <= max_bytes && est_ms <= max_ms
}

// is_attn_res_boundary guards physical-layer depth-skipping against dropping
// attention-residual accumulation boundaries.
pub fn is_attn_res_boundary(physical_layer_idx int, block_stride int) bool {
	if physical_layer_idx < 0 || block_stride <= 0 {
		return false
	}
	return (physical_layer_idx + 1) % block_stride == 0
}

// ============================================================================
// 6. 16 MiB Modular N-Gram Hash Table + Neural Drafter Cascade Arbiter
// ============================================================================

pub struct NgramSlot {
pub mut:
	key        u64
	next_token i32
	hits       u32
}

pub struct ModularNgramTable {
pub mut:
	slots       []NgramSlot
	mask        u64
	n_min       int
	n_match     int
	n_max       int
	table_bytes int
}

fn hash_ngram_slice(tokens []i32, start int, length int) u64 {
	mut h := u64(0xcbf29ce484222325) ^ u64(length)
	for i := 0; i < length; i++ {
		tok := u64(u32(tokens[start + i]))
		h ^= tok
		h *= u64(0x100000001b3)
		h ^= h >> 31
	}
	if h == 0 {
		return 1
	}
	return h
}

pub fn new_modular_ngram_table(table_bytes int, n_min int, n_match int, n_max int) !ModularNgramTable {
	if table_bytes < ngram_slot_bytes * 16 {
		return error('table_bytes too small: ${table_bytes}')
	}
	if n_min < 1 || n_match < n_min || n_max < n_match {
		return error('invalid n-gram bounds: n_min=${n_min}, n_match=${n_match}, n_max=${n_max}')
	}
	raw_slots := table_bytes / ngram_slot_bytes
	// Round down to nearest power of two for bitmask indexing.
	mut num_slots := 1
	for num_slots * 2 <= raw_slots {
		num_slots *= 2
	}
	return ModularNgramTable{
		slots:       []NgramSlot{len: num_slots}
		mask:        u64(num_slots - 1)
		n_min:       n_min
		n_match:     n_match
		n_max:       n_max
		table_bytes: num_slots * ngram_slot_bytes
	}
}

pub fn (mut t ModularNgramTable) ingest(tokens []i32) {
	if tokens.len <= t.n_min {
		return
	}
	max_n := if t.n_match < tokens.len { t.n_match } else { tokens.len - 1 }
	for n := t.n_min; n <= max_n; n++ {
		for start := 0; start + n < tokens.len; start++ {
			key := hash_ngram_slice(tokens, start, n)
			idx := int(key & t.mask)
			next_tok := tokens[start + n]
			if t.slots[idx].key == key && t.slots[idx].next_token == next_tok {
				t.slots[idx].hits++
			} else {
				t.slots[idx] = NgramSlot{
					key:        key
					next_token: next_tok
					hits:       1
				}
			}
		}
	}
}

pub fn (t &ModularNgramTable) lookup_draft(context []i32, max_draft int) []i32 {
	if context.len < t.n_min || max_draft <= 0 {
		return []i32{}
	}
	limit := if max_draft < t.n_max { max_draft } else { t.n_max }
	mut window := context.clone()
	mut draft := []i32{cap: limit}
	for _ in 0 .. limit {
		mut found := false
		mut next_tok := i32(0)
		hi_n := if t.n_match < window.len { t.n_match } else { window.len }
		for n := hi_n; n >= t.n_min; n-- {
			key := hash_ngram_slice(window, window.len - n, n)
			slot := t.slots[int(key & t.mask)]
			if slot.key == key && slot.hits > 0 {
				next_tok = slot.next_token
				found = true
				break
			}
		}
		if !found {
			break
		}
		draft << next_tok
		window << next_tok
	}
	return draft
}

pub struct CascadeDraftDecision {
pub:
	use_ngram      bool
	draft_tokens   []i32
	neural_draft_k int
}

pub struct DraftCascadeArbiter {
pub mut:
	table             ModularNgramTable
	neural_fallback_k int
	min_ngram_draft   int
	ngram_hits        u64
	neural_fallbacks  u64
}

pub fn new_draft_cascade_arbiter(table_bytes int, n_min int, n_match int, n_max int, neural_fallback_k int, min_ngram_draft int) !DraftCascadeArbiter {
	if neural_fallback_k <= 0 {
		return error('neural_fallback_k must be positive')
	}
	if min_ngram_draft <= 0 {
		return error('min_ngram_draft must be positive')
	}
	tbl := new_modular_ngram_table(table_bytes, n_min, n_match, n_max)!
	return DraftCascadeArbiter{
		table:             tbl
		neural_fallback_k: neural_fallback_k
		min_ngram_draft:   min_ngram_draft
	}
}

pub fn (mut a DraftCascadeArbiter) ingest_verified(tokens []i32) {
	a.table.ingest(tokens)
}

pub fn (mut a DraftCascadeArbiter) propose(context []i32, max_draft int) CascadeDraftDecision {
	draft := a.table.lookup_draft(context, max_draft)
	if draft.len >= a.min_ngram_draft {
		a.ngram_hits++
		return CascadeDraftDecision{
			use_ngram:      true
			draft_tokens:   draft
			neural_draft_k: 0
		}
	}
	a.neural_fallbacks++
	return CascadeDraftDecision{
		use_ngram:      false
		draft_tokens:   []i32{}
		neural_draft_k: a.neural_fallback_k
	}
}

// ============================================================================
// 7. Absorbed-Readout Bias-Gated Attention Configuration & Validation
// ============================================================================

pub struct AbsorbedReadoutGateConfig {
pub:
	num_layers   int
	gate_layer   int
	head_dim     int
	num_heads    int
	top_k_tokens int
	rms_eps      f64 = 1e-6
	is_full_attn []bool
	beta_init    []f64
}

pub fn validate_absorbed_readout_gate(cfg AbsorbedReadoutGateConfig) ! {
	if cfg.num_layers < 2 {
		return error('num_layers must be >= 2, got ${cfg.num_layers}')
	}
	if cfg.gate_layer < 0 || cfg.gate_layer >= cfg.num_layers - 1 {
		return error('gate_layer ${cfg.gate_layer} must be in 0..${cfg.num_layers - 2}')
	}
	if cfg.head_dim <= 0 || cfg.num_heads <= 0 || cfg.top_k_tokens <= 0 {
		return error('head_dim, num_heads, and top_k_tokens must be positive')
	}
	if !is_finite_f64(cfg.rms_eps) || cfg.rms_eps <= 0.0 {
		return error('rms_eps must be positive finite')
	}
	if cfg.is_full_attn.len != cfg.num_layers {
		return error('is_full_attn length ${cfg.is_full_attn.len} != num_layers ${cfg.num_layers}')
	}
	if !cfg.is_full_attn[cfg.gate_layer] {
		return error('gate_layer ${cfg.gate_layer} must be a full-attention layer')
	}
	if cfg.beta_init.len != cfg.num_heads {
		return error('beta_init length ${cfg.beta_init.len} != num_heads ${cfg.num_heads}')
	}
	for i, b in cfg.beta_init {
		if !is_finite_f64(b) {
			return error('beta_init[${i}] is non-finite')
		}
	}
}

// absorbed_gate_beta_init computes ||g_q o g_k||_2 / sqrt(head_dim).
pub fn absorbed_gate_beta_init(g_q []f64, g_k []f64, head_dim int) !f64 {
	if head_dim <= 0 {
		return error('head_dim must be positive')
	}
	if g_q.len == 0 || g_q.len != g_k.len {
		return error('g_q and g_k must be non-empty with equal length')
	}
	mut sum_sq := f64(0.0)
	for i := 0; i < g_q.len; i++ {
		if !is_finite_f64(g_q[i]) || !is_finite_f64(g_k[i]) {
			return error('non-finite entry in g_q or g_k at ${i}')
		}
		prod := g_q[i] * g_k[i]
		sum_sq += prod * prod
	}
	return math.sqrt(sum_sq) / math.sqrt(f64(head_dim))
}

// absorbed_gate_layer_plan returns (narrow_residual_stream, apply_key_bias).
// All layers above gate_layer narrow the residual stream (including linear-recurrent layers),
// whereas additive key-bias is applied only on full-attention layers above gate_layer.
pub fn absorbed_gate_layer_plan(cfg AbsorbedReadoutGateConfig, layer_idx int) !(bool, bool) {
	validate_absorbed_readout_gate(cfg)!
	if layer_idx < 0 || layer_idx >= cfg.num_layers {
		return error('layer_idx ${layer_idx} out of range 0..${cfg.num_layers - 1}')
	}
	narrow_residual := layer_idx > cfg.gate_layer
	apply_key_bias := narrow_residual && cfg.is_full_attn[layer_idx]
	return narrow_residual, apply_key_bias
}

// absorbed_readout_scores evaluates folded readout row against per-token SwiGLU activations,
// applies sequence-axis RMSNorm (with rms_eps inside sqrt), and scales by softplus(beta).
pub fn absorbed_readout_scores(folded_row []f64, swiglu_acts [][]f64, rms_eps f64, beta f64) ![]f64 {
	if folded_row.len == 0 || swiglu_acts.len == 0 {
		return error('folded_row and swiglu_acts must be non-empty')
	}
	if !is_finite_f64(rms_eps) || rms_eps <= 0.0 || !is_finite_f64(beta) {
		return error('rms_eps must be positive finite and beta must be finite')
	}
	seq_len := swiglu_acts.len
	mut raw := []f64{len: seq_len}
	mut mean_sq := f64(0.0)
	for t := 0; t < seq_len; t++ {
		if swiglu_acts[t].len != folded_row.len {
			return error('swiglu_acts[${t}] dim ${swiglu_acts[t].len} != folded_row len ${folded_row.len}')
		}
		mut dot := f64(0.0)
		for d := 0; d < folded_row.len; d++ {
			dot += folded_row[d] * swiglu_acts[t][d]
		}
		if !is_finite_f64(dot) {
			return error('non-finite dot product at token ${t}')
		}
		raw[t] = dot
		mean_sq += dot * dot
	}
	rms := math.sqrt(mean_sq / f64(seq_len) + rms_eps)
	scale := stable_softplus(beta) / rms
	mut out := []f64{len: seq_len}
	for t := 0; t < seq_len; t++ {
		out[t] = raw[t] * scale
	}
	return out
}

// ============================================================================
// 8. JumpNoiseBank Stateless Box-Muller Bank + fold_head Key Mixer
// ============================================================================

fn splitmix64_mix(x u64) u64 {
	mut z := x + u64(0x9e3779b97f4a7c15)
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

// fold_head deterministically mixes (seed, head_idx, layer_idx, token_id) into a 64-bit key
// with full avalanche across head and layer boundaries.
pub fn fold_head(seed u64, head_idx int, layer_idx int, token_id int) u64 {
	mut h := splitmix64_mix(seed ^ u64(0x243f6a8885a308d3))
	h = splitmix64_mix(h ^ (u64(u32(head_idx)) * u64(0x9e3779b185ebca87)))
	h = splitmix64_mix(h ^ (u64(u32(layer_idx)) * u64(0xc2b2ae3d27d4eb4f)))
	h = splitmix64_mix(h ^ (u64(u32(token_id)) * u64(0x165667b19e3779f9)))
	return h
}

// stateless_box_muller_pair generates a deterministic standard-normal pair N(0, 1)
// using multiply-xorshift hashing and Box-Muller transform.
pub fn stateless_box_muller_pair(seed u64, draw_idx u64, lane_idx u64) (f64, f64) {
	k0 := splitmix64_mix(seed ^ (draw_idx * u64(0x9e3779b97f4a7c15)) ^ (lane_idx * u64(0xbf58476d1ce4e5b9)))
	k1 := splitmix64_mix(k0 ^ u64(0x94d049bb133111eb))
	// Map 53 bits to (0, 1) strictly bounded away from 0 to avoid log(0).
	inv_53 := f64(1.0) / f64(u64(1) << 53)
	u1 := (f64(k0 >> 11) + 0.5) * inv_53
	u2 := (f64(k1 >> 11) + 0.5) * inv_53
	r := math.sqrt(-2.0 * math.log(u1))
	theta := 2.0 * math.pi * u2
	return r * math.cos(theta), r * math.sin(theta)
}

pub struct JumpNoiseBank {
pub mut:
	seed         u64
	num_draws    int
	hidden_dim   int
	proj_draws   [][]f64
	log_z        []f64
	norm_weights []f64
}

pub fn new_jump_noise_bank(seed u64, num_draws int, hidden_dim int) !JumpNoiseBank {
	if num_draws <= 0 || hidden_dim <= 0 {
		return error('num_draws and hidden_dim must be positive')
	}
	mut draws := [][]f64{len: num_draws}
	for d := 0; d < num_draws; d++ {
		mut row := []f64{len: hidden_dim}
		mut lane := 0
		for lane < hidden_dim {
			z0, z1 := stateless_box_muller_pair(seed, u64(d), u64(lane / 2))
			row[lane] = z0
			if lane + 1 < hidden_dim {
				row[lane + 1] = z1
			}
			lane += 2
		}
		draws[d] = row
	}
	init_w := 1.0 / f64(num_draws)
	mut weights := []f64{len: num_draws, init: init_w}
	mut lz := []f64{len: num_draws, init: 0.0}
	return JumpNoiseBank{
		seed:         seed
		num_draws:    num_draws
		hidden_dim:   hidden_dim
		proj_draws:   draws
		log_z:        lz
		norm_weights: weights
	}
}

pub fn (b &JumpNoiseBank) jump_draw(draw_idx int) ![]f64 {
	if draw_idx < 0 || draw_idx >= b.num_draws {
		return error('draw_idx ${draw_idx} out of range 0..${b.num_draws - 1}')
	}
	return b.proj_draws[draw_idx].clone()
}

// update_sparse_support updates the bank's log-partition and normalized weights over a
// sparse top-k support set and returns the weighted embedding state plus log_z.
pub fn (mut b JumpNoiseBank) update_sparse_support(support_ids []int, support_logits []f64, embeddings [][]f64) !([]f64, f64) {
	if support_ids.len == 0 || support_ids.len != support_logits.len {
		return error('support_ids and support_logits must be non-empty with equal length')
	}
	mut max_l := support_logits[0]
	for i, l in support_logits {
		if !is_finite_f64(l) {
			return error('non-finite support logit at ${i}')
		}
		if l > max_l {
			max_l = l
		}
		tid := support_ids[i]
		if tid < 0 || tid >= embeddings.len {
			return error('support_id ${tid} out of embeddings range')
		}
		if embeddings[tid].len != b.hidden_dim {
			return error('embedding[${tid}] dim ${embeddings[tid].len} != hidden_dim ${b.hidden_dim}')
		}
	}
	mut sum_exp := f64(0.0)
	mut exps := []f64{len: support_ids.len}
	for i, l in support_logits {
		e := math.exp(l - max_l)
		exps[i] = e
		sum_exp += e
	}
	log_z_val := max_l + math.log(sum_exp)
	mut weighted := []f64{len: b.hidden_dim}
	for i, tid in support_ids {
		w := exps[i] / sum_exp
		emb := embeddings[tid]
		for d := 0; d < b.hidden_dim; d++ {
			weighted[d] += w * emb[d]
		}
	}
	// Update draw-level log_z and normalized weights against the new support state.
	mut max_score := -1e300
	mut draw_scores := []f64{len: b.num_draws}
	for idx := 0; idx < b.num_draws; idx++ {
		mut dot := f64(0.0)
		for d := 0; d < b.hidden_dim; d++ {
			dot += b.proj_draws[idx][d] * weighted[d]
		}
		b.log_z[idx] = log_z_val
		draw_scores[idx] = dot
		if dot > max_score {
			max_score = dot
		}
	}
	mut z_norm := f64(0.0)
	for idx := 0; idx < b.num_draws; idx++ {
		e := math.exp(draw_scores[idx] - max_score)
		b.norm_weights[idx] = e
		z_norm += e
	}
	for idx := 0; idx < b.num_draws; idx++ {
		b.norm_weights[idx] /= z_norm
	}
	return weighted, log_z_val
}

// fold_head_subset_matrix fuses lm_head[draft_ids] @ head_proj into a compact [len(draft_ids), out_dim] matrix.
pub fn fold_head_subset_matrix(lm_head_rows [][]f64, draft_ids []int, head_proj [][]f64) ![][]f64 {
	if draft_ids.len == 0 || lm_head_rows.len == 0 || head_proj.len == 0 {
		return error('fold_head_subset_matrix requires non-empty inputs')
	}
	in_dim := head_proj.len
	out_dim := head_proj[0].len
	if out_dim == 0 {
		return error('head_proj out_dim must be positive')
	}
	for r := 0; r < in_dim; r++ {
		if head_proj[r].len != out_dim {
			return error('ragged head_proj row ${r}')
		}
	}
	mut out := [][]f64{len: draft_ids.len}
	for i, did in draft_ids {
		if did < 0 || did >= lm_head_rows.len {
			return error('draft_id ${did} out of range 0..${lm_head_rows.len - 1}')
		}
		row := lm_head_rows[did]
		if row.len != in_dim {
			return error('lm_head_rows[${did}] len ${row.len} != head_proj in_dim ${in_dim}')
		}
		mut res := []f64{len: out_dim}
		for c := 0; c < out_dim; c++ {
			mut acc := f64(0.0)
			for k := 0; k < in_dim; k++ {
				acc += row[k] * head_proj[k][c]
			}
			res[c] = acc
		}
		out[i] = res
	}
	return out
}
