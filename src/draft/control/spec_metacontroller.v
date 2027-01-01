module control

import math

// Stall-Proof Speculative Metacontroller primitives (arXiv:2612.37709, arXiv:2607.05147).
// Provides:
//   1. AsymmetricCostEma + MarginalCostRing (32-slot median-of-5 comparable paired deltas)
//   2. AdaptiveDepthController (One-SE parking, 2-round steady probe, 256-decision stalest re-price)
//   3. QCalibration + staircase_verify_cut (GPU tensor-core tile boundaries 8/16/24/32)
//   4. admit_batch_spec_candidates (global sorted-survival prefix admission across tile cliffs)
//   5. classify_prompt_spec_strategy (zero-alloc stack token-ID sketch) + LatencyDebtGuard
//   6. VerifyModeChooser (per-bit-length sliding-window W=32 with EXPLORE=16 probes)

pub const marginal_cost_ring_cap = 32
pub const marginal_cost_pair_window = 5
pub const adaptive_probe_min_interval = 16
pub const adaptive_probe_max_interval = 128
pub const adaptive_reprice_interval = u64(256)
pub const verify_mode_window = 32
pub const verify_mode_explore = 16
pub const verify_mode_max_buckets = 16
pub const prompt_sketch_max_tokens = 512

fn clamp_f64(x f64, lo f64, hi f64) f64 {
	if math.is_nan(x) || x < lo {
		return lo
	}
	if x > hi {
		return hi
	}
	return x
}

fn is_valid_nonneg(x f64) bool {
	return !math.is_nan(x) && !math.is_inf(x, 0) && x >= 0.0
}

fn is_valid_pos(x f64) bool {
	return !math.is_nan(x) && !math.is_inf(x, 0) && x > 0.0
}

// int_bit_length returns n.bit_length() (0 for n <= 0, 1 for 1, 2 for 2..3, etc.).
fn int_bit_length(n int) int {
	if n <= 0 {
		return 0
	}
	mut v := u32(n)
	mut bits := 0
	for v > 0 {
		v >>= 1
		bits++
	}
	return bits
}

// AsymmetricCostEma tracks latency with slow upward response (alpha_up=0.2) and fast
// downward recovery (alpha_down=0.5), because GPU stalls only add latency.
pub struct AsymmetricCostEma {
pub mut:
	value       f64
	initialized bool
	alpha_up    f64 = 0.2
	alpha_down  f64 = 0.5
}

pub fn (mut e AsymmetricCostEma) update(sample f64) f64 {
	if !is_valid_nonneg(sample) {
		return e.value
	}
	if !e.initialized {
		e.value = sample
		e.initialized = true
		return e.value
	}
	alpha := if sample > e.value { e.alpha_up } else { e.alpha_down }
	e.value = (1.0 - alpha) * e.value + alpha * sample
	return e.value
}

pub struct MarginalCostSample {
pub:
	log2_ctx    int
	rows        int
	concurrency int
	units       int
	ms          f64
	valid       bool
}

// MarginalCostRing stores the last 32 latency samples keyed by (log2_ctx, rows, concurrency)
// and estimates stall-proof marginal cost per unit as the median of the last 5 comparable
// paired deltas (ms - o.ms) / (units - o.units), smoothed by AsymmetricCostEma.
pub struct MarginalCostRing {
pub mut:
	ring  [32]MarginalCostSample
	head  int
	count int
	ema   AsymmetricCostEma
}

pub fn new_marginal_cost_ring() MarginalCostRing {
	return MarginalCostRing{
		ema: AsymmetricCostEma{
			alpha_up:   0.2
			alpha_down: 0.5
		}
	}
}

fn median_of_small(mut buf [5]f64, n int) f64 {
	// Insertion sort for n <= 5 on the stack.
	for i := 1; i < n; i++ {
		key := buf[i]
		mut j := i - 1
		for j >= 0 && buf[j] > key {
			buf[j + 1] = buf[j]
			j--
		}
		buf[j + 1] = key
	}
	if (n & 1) == 1 {
		return buf[n / 2]
	}
	return 0.5 * (buf[n / 2 - 1] + buf[n / 2])
}

// push_and_estimate records a round and returns (estimated_marginal_ms, has_pair_estimate).
pub fn (mut r MarginalCostRing) push_and_estimate(log2_ctx int, rows int, concurrency int, units int, ms f64) (f64, bool) {
	if !is_valid_pos(ms) {
		return r.ema.value, r.ema.initialized
	}
	mut deltas := [5]f64{}
	mut pair_cnt := 0
	for back := 1; back <= r.count && pair_cnt < marginal_cost_pair_window; back++ {
		idx := (r.head - back + marginal_cost_ring_cap) & (marginal_cost_ring_cap - 1)
		o := r.ring[idx]
		if !o.valid {
			continue
		}
		if o.log2_ctx == log2_ctx && o.rows == rows && o.concurrency == concurrency && o.units != units {
			delta := (ms - o.ms) / f64(units - o.units)
			if !math.is_nan(delta) && !math.is_inf(delta, 0) {
				deltas[pair_cnt] = delta
				pair_cnt++
			}
		}
	}
	r.ring[r.head] = MarginalCostSample{
		log2_ctx:    log2_ctx
		rows:        rows
		concurrency: concurrency
		units:       units
		ms:          ms
		valid:       true
	}
	r.head = (r.head + 1) & (marginal_cost_ring_cap - 1)
	if r.count < marginal_cost_ring_cap {
		r.count++
	}
	if pair_cnt > 0 {
		raw_med := median_of_small(mut deltas, pair_cnt)
		med := if raw_med > 0.0 { raw_med } else { 0.0 }
		r.ema.update(med)
		return med, true
	}
	return r.ema.value, r.ema.initialized
}

// AdaptiveDepthController implements One-SE parking at K=0, 2-round steady-state
// full-depth probing at exponentially backed-off intervals (16..128), and periodic
// stalest-depth re-pricing every 256 active decisions.
pub struct AdaptiveDepthController {
pub:
	max_depth        int = 8
	reprice_interval u64 = adaptive_reprice_interval
pub mut:
	alpha_ema       f64 = 0.65
	trials          int
	parked          bool
	park_interval   int = adaptive_probe_min_interval
	park_steps      int
	probe_round     int // 0=idle, 1=catch-up round, 2=steady-state measurement round
	decisions       u64
	depth_last_seen []u64
	depth_cost_ema  []AsymmetricCostEma
	default_slope   f64 = 0.06
}

pub fn new_adaptive_depth_controller(max_depth int) AdaptiveDepthController {
	d := if max_depth > 0 { max_depth } else { 8 }
	mut costs := []AsymmetricCostEma{len: d + 1, init: AsymmetricCostEma{
		alpha_up:   0.2
		alpha_down: 0.5
	}}
	costs[0].value = 10.0
	return AdaptiveDepthController{
		max_depth:       d
		depth_last_seen: []u64{len: d + 1, init: u64(0)}
		depth_cost_ema:  costs
	}
}

fn geometric_expected_tokens(alpha f64, depth int) f64 {
	if depth <= 0 {
		return 1.0
	}
	a := clamp_f64(alpha, 0.0, 1.0)
	if a >= 1.0 - 1e-9 {
		return f64(depth + 1)
	}
	return (1.0 - math.pow(a, f64(depth + 1))) / (1.0 - a)
}

pub fn (c &AdaptiveDepthController) alpha_upper_bound() f64 {
	a := clamp_f64(c.alpha_ema, 0.0, 1.0)
	n := if c.trials > 1 { f64(c.trials) } else { 1.0 }
	se := math.sqrt(a * (1.0 - a) / n)
	return clamp_f64(a + se, 0.0, 1.0)
}

fn (c &AdaptiveDepthController) depth_ms(k int) f64 {
	base := if c.depth_cost_ema.len > 0 && c.depth_cost_ema[0].value > 1e-6 {
		c.depth_cost_ema[0].value
	} else {
		10.0
	}
	if k <= 0 || k >= c.depth_cost_ema.len {
		return base
	}
	if c.depth_cost_ema[k].initialized && c.depth_cost_ema[k].value > 1e-6 {
		return c.depth_cost_ema[k].value
	}
	return base * (1.0 + c.default_slope * f64(k))
}

fn (c &AdaptiveDepthController) best_depth_for_alpha(alpha f64) (int, f64) {
	mut best_k := 1
	mut best_tps := 0.0
	for k := 1; k <= c.max_depth; k++ {
		tps := geometric_expected_tokens(alpha, k) / c.depth_ms(k)
		if k == 1 || tps > best_tps {
			best_k = k
			best_tps = tps
		}
	}
	return best_k, best_tps
}

// decide returns the next draft depth K (0 when parked, max_depth during 2-round probes).
pub fn (mut c AdaptiveDepthController) decide() int {
	if c.parked {
		if c.probe_round == 1 || c.probe_round == 2 {
			return c.max_depth
		}
		c.park_steps++
		if c.park_steps >= c.park_interval {
			c.park_steps = 0
			c.probe_round = 1
			return c.max_depth
		}
		return 0
	}

	plain_tps := 1.0 / c.depth_ms(0)
	_, upper_tps := c.best_depth_for_alpha(c.alpha_upper_bound())
	if upper_tps <= plain_tps {
		c.parked = true
		c.park_steps = 0
		c.probe_round = 0
		return 0
	}

	c.decisions++
	if c.reprice_interval > 0 && c.decisions % c.reprice_interval == 0 {
		mut stalest_k := 1
		mut oldest := c.depth_last_seen[1]
		for k := 2; k <= c.max_depth; k++ {
			if c.depth_last_seen[k] < oldest {
				oldest = c.depth_last_seen[k]
				stalest_k = k
			}
		}
		return stalest_k
	}

	best_k, _ := c.best_depth_for_alpha(c.alpha_ema)
	return best_k
}

// observe updates depth latency EMAs, acceptance statistics, and 2-round probe state.
pub fn (mut c AdaptiveDepthController) observe(depth int, accepted int, step_ms f64) {
	if !is_valid_pos(step_ms) {
		return
	}
	k := if depth < 0 {
		0
	} else if depth > c.max_depth {
		c.max_depth
	} else {
		depth
	}
	acc := if accepted < 0 {
		0
	} else if accepted > k {
		k
	} else {
		accepted
	}

	if c.parked && k > 0 {
		if c.probe_round == 1 {
			// Round 1 absorbs catch-up / cold-cache latency; advance to steady-state round 2.
			c.probe_round = 2
			return
		}
		if c.probe_round == 2 {
			// Round 2 measures steady-state cost and decides unpark vs exponential backoff.
			c.depth_cost_ema[k].update(step_ms)
			c.depth_last_seen[k] = c.decisions
			n_trials := if acc < k { acc + 1 } else { k }
			rate := f64(acc) / f64(n_trials)
			c.trials = if c.trials + n_trials < 4096 { c.trials + n_trials } else { 4096 }
			c.alpha_ema = clamp_f64(0.85 * c.alpha_ema + 0.15 * rate, 0.0, 1.0)
			plain_tps := 1.0 / c.depth_ms(0)
			_, upper_tps := c.best_depth_for_alpha(c.alpha_upper_bound())
			probe_tps := f64(1 + acc) / step_ms
			if upper_tps > plain_tps || probe_tps > plain_tps {
				c.parked = false
				c.probe_round = 0
				c.park_interval = adaptive_probe_min_interval
				c.park_steps = 0
			} else {
				c.probe_round = 0
				next_iv := c.park_interval * 2
				c.park_interval = if next_iv > adaptive_probe_max_interval {
					adaptive_probe_max_interval
				} else {
					next_iv
				}
			}
			return
		}
	}

	c.depth_cost_ema[k].update(step_ms)
	c.depth_last_seen[k] = c.decisions
	if k > 0 {
		n_trials := if acc < k { acc + 1 } else { k }
		rate := f64(acc) / f64(n_trials)
		w := if c.trials < 20 { 1.0 / f64(c.trials + 1) } else { 0.15 }
		c.trials = if c.trials + n_trials < 4096 { c.trials + n_trials } else { 4096 }
		c.alpha_ema = clamp_f64((1.0 - w) * c.alpha_ema + w * rate, 0.0, 1.0)
	}
}

// QCalibration maintains an online EMA scaling factor between predicted draft acceptance
// probabilities and realized accepted tokens for staircase_verify_cut.
pub struct QCalibration {
pub mut:
	scale        f64 = 1.0
	ema_alpha    f64 = 0.1
	observations u64
}

pub fn new_q_calibration() QCalibration {
	return QCalibration{
		scale:     1.0
		ema_alpha: 0.1
	}
}

pub fn (mut qc QCalibration) observe(pred_sum f64, realized_acc f64) {
	if !is_valid_pos(pred_sum) || !is_valid_nonneg(realized_acc) {
		return
	}
	ratio := clamp_f64(realized_acc / pred_sum, 0.2, 1.5)
	qc.scale = clamp_f64((1.0 - qc.ema_alpha) * qc.scale + qc.ema_alpha * ratio, 0.2, 1.5)
	qc.observations++
}

pub fn (qc &QCalibration) calibrate(raw_q f64) f64 {
	return clamp_f64(clamp_f64(raw_q, 0.0, 1.0) * qc.scale, 0.0, 1.0)
}

pub struct StaircaseCutConfig {
pub:
	verify_ms [4]f64 // latency at tile boundaries 8, 16, 24, 32 rows (<=0 uses default [10.0, 10.6, 11.4, 12.4])
	draft_ms  f64 = 0.5
	commit_ms f64 = 0.2
}

pub struct StaircaseCutResult {
pub:
	tile_rows        int
	kept_draft_nodes int
	expected_tokens  f64
	total_ms         f64
	tokens_per_ms    f64
}

// staircase_verify_cut evaluates only GPU tensor-core tile boundaries (8, 16, 24, 32 rows =
// 7, 15, 23, 31 draft nodes + root) maximizing (1 + min(sum_q, kept)) / (verify_ms + draft_ms + commit_ms).
pub fn staircase_verify_cut(node_probs []f64, qcal &QCalibration, cfg StaircaseCutConfig) StaircaseCutResult {
	default_verify_ms := [10.0, 10.6, 11.4, 12.4]!
	d_ms := if is_valid_nonneg(cfg.draft_ms) { cfg.draft_ms } else { 0.0 }
	c_ms := if is_valid_nonneg(cfg.commit_ms) { cfg.commit_ms } else { 0.0 }
	if node_probs.len == 0 {
		v0 := if is_valid_pos(cfg.verify_ms[0]) { cfg.verify_ms[0] } else { default_verify_ms[0] }
		tot0 := v0 + d_ms + c_ms
		return StaircaseCutResult{
			tile_rows:        1
			kept_draft_nodes: 0
			expected_tokens:  1.0
			total_ms:         tot0
			tokens_per_ms:    1.0 / tot0
		}
	}

	mut best := StaircaseCutResult{}
	mut has_best := false
	for idx in 0 .. 4 {
		tile_rows := (idx + 1) * 8
		cap_nodes := tile_rows - 1
		kept := if node_probs.len < cap_nodes { node_probs.len } else { cap_nodes }
		mut sum_q := 0.0
		for i in 0 .. kept {
			sum_q += qcal.calibrate(node_probs[i])
		}
		capped_q := if sum_q < f64(kept) { sum_q } else { f64(kept) }
		exp_tok := 1.0 + capped_q
		v_ms := if is_valid_pos(cfg.verify_ms[idx]) {
			cfg.verify_ms[idx]
		} else {
			default_verify_ms[idx]
		}
		tot_ms := v_ms + d_ms + c_ms
		tps := exp_tok / tot_ms
		if !has_best || tps > best.tokens_per_ms {
			best = StaircaseCutResult{
				tile_rows:        tile_rows
				kept_draft_nodes: kept
				expected_tokens:  exp_tok
				total_ms:         tot_ms
				tokens_per_ms:    tps
			}
			has_best = true
		}
	}
	return best
}

pub struct BatchSpecCandidate {
pub:
	req_idx  int
	pos      int
	survival f64
}

pub struct BatchAdmissionResult {
pub:
	admitted         []BatchSpecCandidate
	per_req_depth    []int
	total_batch_rows int
	expected_tokens  f64
	throughput       f64
}

// admit_batch_spec_candidates sorts all (req, pos) candidates globally by survival prod c_{r,i}
// descending and scans every batch size (without early break across tile cliffs) maximizing tau * sps(B).
pub fn admit_batch_spec_candidates(req_probs [][]f64, sps_fn fn (int) f64) BatchAdmissionResult {
	r_cnt := req_probs.len
	if r_cnt == 0 {
		return BatchAdmissionResult{}
	}
	mut total_cands := 0
	for probs in req_probs {
		total_cands += probs.len
	}
	mut cands := []BatchSpecCandidate{cap: total_cands}
	for r_idx, probs in req_probs {
		mut surv := 1.0
		for pos, raw_c in probs {
			surv *= clamp_f64(raw_c, 0.0, 1.0)
			cands << BatchSpecCandidate{
				req_idx:  r_idx
				pos:      pos
				survival: surv
			}
		}
	}
	// Sort globally by survival descending; tie-break by pos ascending so prefixes stay valid.
	cands.sort_with_compare(fn (a &BatchSpecCandidate, b &BatchSpecCandidate) int {
		if a.survival > b.survival {
			return -1
		}
		if a.survival < b.survival {
			return 1
		}
		if a.pos < b.pos {
			return -1
		}
		if a.pos > b.pos {
			return 1
		}
		if a.req_idx < b.req_idx {
			return -1
		}
		if a.req_idx > b.req_idx {
			return 1
		}
		return 0
	})

	mut tau := f64(r_cnt)
	mut best_k := 0
	mut best_tau := tau
	mut best_b := r_cnt
	base_sps := sps_fn(r_cnt)
	mut best_tput := if is_valid_nonneg(base_sps) { tau * base_sps } else { 0.0 }

	// Full scan across all candidate prefixes (no early break across GPU tile cliffs).
	for k := 1; k <= cands.len; k++ {
		tau += cands[k - 1].survival
		b := r_cnt + k
		sps := sps_fn(b)
		if !is_valid_nonneg(sps) {
			continue
		}
		tput := tau * sps
		if tput > best_tput {
			best_tput = tput
			best_k = k
			best_tau = tau
			best_b = b
		}
	}

	mut per_req := []int{len: r_cnt, init: 0}
	mut admitted := []BatchSpecCandidate{cap: best_k}
	for i in 0 .. best_k {
		c := cands[i]
		admitted << c
		per_req[c.req_idx]++
	}
	return BatchAdmissionResult{
		admitted:         admitted
		per_req_depth:    per_req
		total_batch_rows: best_b
		expected_tokens:  best_tau
		throughput:       best_tput
	}
}

pub enum PromptSpecStrategy {
	plain
	ngram
	draft
}

pub struct PromptSketchFeatures {
pub:
	sampled_tokens      int
	repeat_ratio        f64
	peak_bucket_count   int
	bigram_hit_rate     f64
	digit_punct_density f64
	strategy            PromptSpecStrategy
}

@[inline]
fn is_digit_punct_token(tok u32) bool {
	return (tok >= 33 && tok <= 64) || (tok >= 91 && tok <= 96) || (tok >= 123 && tok <= 126)
}

// classify_prompt_spec_strategy runs a zero-allocation stack-only sketch over up to 512
// token IDs (1024-bucket repeat ratio + peak count, 4096-bit bigram hit rate, and
// digit/punctuation density) to choose plain vs ngram vs draft before prefill.
pub fn classify_prompt_spec_strategy(tokens []u32) PromptSketchFeatures {
	if tokens.len == 0 {
		return PromptSketchFeatures{
			strategy: .draft
		}
	}
	start := if tokens.len > prompt_sketch_max_tokens {
		tokens.len - prompt_sketch_max_tokens
	} else {
		0
	}
	n := tokens.len - start

	mut buckets := [1024]u16{}
	mut bigram_bits := [64]u64{} // 64 * 64 = 4096 bits on stack
	mut repeat_hits := 0
	mut peak_count := 0
	mut bigram_hits := 0
	mut dp_count := 0
	mut prev := u32(0)

	for i := 0; i < n; i++ {
		t := tokens[start + i]
		b := int((t * u32(2654435761)) >> 22) & 1023
		if buckets[b] > 0 {
			repeat_hits++
		}
		buckets[b]++
		if int(buckets[b]) > peak_count {
			peak_count = int(buckets[b])
		}
		if i > 0 {
			h := (prev * u32(2654435761)) ^ (t * u32(2246822519))
			bh := ((h ^ (h >> 16)) >> 20) & 4095
			word := bh >> 6
			bit := u64(1) << (bh & 63)
			if (bigram_bits[word] & bit) != 0 {
				bigram_hits++
			}
			bigram_bits[word] |= bit
		}
		if is_digit_punct_token(t) {
			dp_count++
		}
		prev = t
	}

	repeat_ratio := f64(repeat_hits) / f64(n)
	bigram_hit_rate := if n > 1 { f64(bigram_hits) / f64(n - 1) } else { 0.0 }
	dp_density := f64(dp_count) / f64(n)

	strategy := if n < 8 {
		PromptSpecStrategy.draft
	} else if bigram_hit_rate >= 0.25 || (repeat_ratio >= 0.55 && peak_count >= 8) {
		PromptSpecStrategy.ngram
	} else if dp_density >= 0.55 && bigram_hit_rate < 0.12 && repeat_ratio < 0.25 {
		PromptSpecStrategy.plain
	} else {
		PromptSpecStrategy.draft
	}

	return PromptSketchFeatures{
		sampled_tokens:      n
		repeat_ratio:        repeat_ratio
		peak_bucket_count:   peak_count
		bigram_hit_rate:     bigram_hit_rate
		digit_punct_density: dp_density
		strategy:            strategy
	}
}

// LatencyDebtGuard enforces 3-round latency-debt cooldown and retirement:
// debt_us += elapsed_us - (matched + 1) * plain_us.
pub struct LatencyDebtGuard {
pub mut:
	debt_us          f64
	debt_streak      int
	cooldown_rounds  int
	cooldown_strikes int
	retired          bool
	cooldown_len     int = 3
}

pub fn new_latency_debt_guard() LatencyDebtGuard {
	return LatencyDebtGuard{
		cooldown_len: 3
	}
}

pub fn (mut g LatencyDebtGuard) observe(elapsed_us f64, matched int, plain_us f64) {
	if !is_valid_pos(elapsed_us) || !is_valid_pos(plain_us) {
		return
	}
	m := if matched > 0 { matched } else { 0 }
	delta_us := elapsed_us - f64(m + 1) * plain_us
	g.debt_us += delta_us
	if g.debt_us <= 0.0 {
		g.debt_us = 0.0
		g.debt_streak = 0
		return
	}
	if delta_us > 0.0 {
		g.debt_streak++
		if g.debt_streak >= 3 {
			g.debt_streak = 0
			g.cooldown_strikes++
			if g.cooldown_strikes >= 2 {
				g.retired = true
				g.cooldown_rounds = 0
			} else {
				g.cooldown_rounds = if g.cooldown_len > 0 { g.cooldown_len } else { 3 }
			}
		}
	} else {
		g.debt_streak = 0
	}
}

pub fn (mut g LatencyDebtGuard) should_allow_spec() bool {
	if g.retired {
		return false
	}
	if g.cooldown_rounds > 0 {
		g.cooldown_rounds--
		return false
	}
	return true
}

pub enum VerifyMode {
	single_block
	multi_block_hier
}

pub struct VerifyModeBucket {
pub mut:
	single_tps   [32]f64
	single_head  int
	single_count int
	multi_tps    [32]f64
	multi_head   int
	multi_count  int
	probes       int
	active_mode  VerifyMode
}

// VerifyModeChooser maintains a sliding window (W=32) of measured tokens/sec per
// n.bit_length() batch bucket, toggling single-block vs multi-block hierarchical verify
// after EXPLORE=16 alternating probes.
pub struct VerifyModeChooser {
pub mut:
	buckets [16]VerifyModeBucket
}

pub fn new_verify_mode_chooser() VerifyModeChooser {
	return VerifyModeChooser{}
}

fn verify_bucket_idx(batch_n int) int {
	bl := int_bit_length(batch_n)
	return if bl >= verify_mode_max_buckets {
		verify_mode_max_buckets - 1
	} else {
		bl
	}
}

fn window_mean(arr [32]f64, count int) f64 {
	if count <= 0 {
		return 0.0
	}
	mut sum := 0.0
	for i in 0 .. count {
		sum += arr[i]
	}
	return sum / f64(count)
}

fn compute_verify_bucket_mode(bk &VerifyModeBucket) VerifyMode {
	s_mean := window_mean(bk.single_tps, bk.single_count)
	m_mean := window_mean(bk.multi_tps, bk.multi_count)
	return if m_mean > s_mean {
		VerifyMode.multi_block_hier
	} else {
		VerifyMode.single_block
	}
}

pub fn (c &VerifyModeChooser) choose(batch_n int) VerifyMode {
	b := verify_bucket_idx(batch_n)
	bk := c.buckets[b]
	if bk.probes < verify_mode_explore {
		return if (bk.probes & 1) == 0 {
			VerifyMode.single_block
		} else {
			VerifyMode.multi_block_hier
		}
	}
	return bk.active_mode
}

pub fn (mut c VerifyModeChooser) observe(batch_n int, mode VerifyMode, tokens_per_sec f64) {
	if !is_valid_pos(tokens_per_sec) {
		return
	}
	b := verify_bucket_idx(batch_n)
	if mode == .single_block {
		c.buckets[b].single_tps[c.buckets[b].single_head] = tokens_per_sec
		c.buckets[b].single_head = (c.buckets[b].single_head + 1) & (verify_mode_window - 1)
		if c.buckets[b].single_count < verify_mode_window {
			c.buckets[b].single_count++
		}
	} else {
		c.buckets[b].multi_tps[c.buckets[b].multi_head] = tokens_per_sec
		c.buckets[b].multi_head = (c.buckets[b].multi_head + 1) & (verify_mode_window - 1)
		if c.buckets[b].multi_count < verify_mode_window {
			c.buckets[b].multi_count++
		}
	}
	c.buckets[b].probes++
	if c.buckets[b].probes >= verify_mode_explore {
		c.buckets[b].active_mode = compute_verify_bucket_mode(&c.buckets[b])
	}
}
