module control

import draft.methods
import draft.replay
import draft.template
import math

pub enum SpecPolicy {
	plain
	mtp
	lookup
	dflash
}

pub struct SpecDecision {
pub:
	policy              SpecPolicy
	draft_width         int
	expected_tok_per_ms f64
	verify_mode         VerifyMode
	drafter_kind        ArbDrafterKind
}

pub struct SpeculationController {
pub:
	max_width      int
	has_dflash     bool
	has_mtp        bool
	probe_interval int = 250 // <= 0.4% probe budget (1 / 250 = 0.004)
pub mut:
	base_decode_ms          f64 = 10.0 // D: plain single-token decode latency (ms)
	gamma                   f64 = 0.06 // NLMS per-draft-token verify latency slope
	mtp_draft_cost_ms       f64 = 0.35 // c * kappa for MTP
	dflash_draft_cost_ms    f64 = 0.20 // c * kappa for DFlash
	lookup_draft_cost_ms    f64 = 0.02 // c * kappa for lookup copy-row
	mtp_cost_measured       bool
	dflash_cost_measured    bool
	lookup_cost_measured    bool
	last_seq_pos            int = -1
	q                       []f64 // per-position marginal acceptance EMA
	lookup_accept_ema       f64  = 0.85
	spec_armed              bool = true
	plain_steps_since_probe int
	steps_below_max_width   int
	stale_probe_interval    int = 64
	observations            u64
	dflash_prime_queue      DFlashPrimeQueue
	dflash_prime_consumer   ?fn (DFlashPrimeEntry) !
	gdn_ring                replay.GdnReplayRing
	penalty_ring            methods.MirroredPenaltyRing
	drafter_registry        DrafterRegistry
	jacobi_width            template.DraftWidthController
	capture_buf             DrafterCaptureBuffer
	mtp_vocab_map           MtpVocabPruneMap
	suffix_policy           replay.SuffixPolicy
	prob_deciles            ProbDeciles
	bi_cal                  BidirectionalCalibrator
	sw_bandit               SwBanditDoubleEst
	bandit_use_ucb          bool
	awq_mtp_active          bool
	awq_mtp_backoffs        u64
	obs_acc_ema             f64 = 0.5
	obs_pred_ema            f64 = 0.5
	row_cost_learner        RowCostLearner
	session_patterns        template.SessionPatternStore
	marginal_ring           MarginalCostRing
	adaptive_depth          AdaptiveDepthController
	q_cal                   QCalibration
	latency_debt            LatencyDebtGuard
	verify_mode_chooser     VerifyModeChooser
	prompt_strategy         PromptSpecStrategy = .draft
	last_marginal_cost_ms   f64
	econ_gate               SpecEconGate
	drafter_arb             HybridDrafterArbitrator
	suffix_table            SuffixDraftTable
	verdict_dedup           StepVerdictDedup
	tie_guard_enabled       bool // opt-in BF16/FP16 parallel greedy verify margin guard (default OFF for FP32)
	tie_eps                 f32  // calibrated margin threshold (e.g. 0.15 for BF16/FP16); 0.0 disables near-tie trigger
	tie_fallbacks           u64
	tie_nonfinite_fallbacks u64
}

pub const default_low_prec_tie_eps = f32(0.15)

pub struct LogitTieCheck {
pub:
	top1_idx       int
	top2_idx       int
	top1_logit     f32
	top2_logit     f32
	delta          f32
	is_nonfinite   bool
	needs_fallback bool
}

pub struct GreedyTieGuardResult {
pub:
	path         []i32
	accepted     []u32
	bonus        u32
	fell_back    bool
	stopped_row  int = -1
	stopped_step int = -1
	check        LogitTieCheck
}

fn nonfinite_tie_check(top1_i int, top2_i int, top1_v f32, top2_v f32) LogitTieCheck {
	return LogitTieCheck{
		top1_idx:       top1_i
		top2_idx:       top2_i
		top1_logit:     top1_v
		top2_logit:     top2_v
		delta:          f32(math.nan())
		is_nonfinite:   true
		needs_fallback: true
	}
}

// compute_logit_tie_margin computes top1, top2, and delta = top1 - top2 for one
// greedy verify row. Fails closed on NaN/Inf logits (or invalid tie_eps when armed).
pub fn compute_logit_tie_margin(row_logits []f32, tie_guard_enabled bool, tie_eps f32) LogitTieCheck {
	if tie_guard_enabled && (math.is_nan(f64(tie_eps)) || math.is_inf(f64(tie_eps), 0)) {
		return nonfinite_tie_check(-1, -1, 0.0, 0.0)
	}
	if row_logits.len < 2 {
		if row_logits.len == 1 && !math.is_nan(f64(row_logits[0]))
			&& !math.is_inf(f64(row_logits[0]), 0) {
			return LogitTieCheck{
				top1_idx:   0
				top1_logit: row_logits[0]
				delta:      f32(math.inf(1))
			}
		}
		return nonfinite_tie_check(-1, -1, 0.0, 0.0)
	}
	mut top1_i := -1
	mut top2_i := -1
	mut top1_v := f32(math.inf(-1))
	mut top2_v := f32(math.inf(-1))
	for i := 0; i < row_logits.len; i++ {
		v := row_logits[i]
		if math.is_nan(f64(v)) || math.is_inf(f64(v), 0) {
			return nonfinite_tie_check(top1_i, top2_i, top1_v, top2_v)
		}
		if top1_i < 0 || v > top1_v {
			top2_i = top1_i
			top2_v = top1_v
			top1_i = i
			top1_v = v
		} else if top2_i < 0 || v > top2_v {
			top2_i = i
			top2_v = v
		}
	}
	delta_f64 := f64(top1_v) - f64(top2_v)
	if math.is_nan(delta_f64) || math.is_inf(delta_f64, 0) || delta_f64 < 0.0 {
		return nonfinite_tie_check(top1_i, top2_i, top1_v, top2_v)
	}
	delta := if delta_f64 > 3.4028234e+38 { f32(3.4028234e+38) } else { f32(delta_f64) }
	near_tie := tie_guard_enabled && tie_eps > 0.0 && delta_f64 < f64(tie_eps)
	return LogitTieCheck{
		top1_idx:       top1_i
		top2_idx:       top2_i
		top1_logit:     top1_v
		top2_logit:     top2_v
		delta:          delta
		needs_fallback: near_tie
	}
}

// record_tie_fallback increments structured fallback counters for a triggered tie check.
pub fn (mut sc SpeculationController) record_tie_fallback(chk LogitTieCheck) {
	if !chk.needs_fallback {
		return
	}
	sc.tie_fallbacks++
	if chk.is_nonfinite {
		sc.tie_nonfinite_fallbacks++
	}
}

// verify_greedy_tie_chain checks each parallel greedy verify row along path using
// compute_logit_tie_margin. On the first near-tie (delta < tie_eps) or non-finite row,
// it stops the accept chain at that step, records tie_fallbacks, and invokes single_row_fn.
pub fn (mut sc SpeculationController) verify_greedy_tie_chain(candidate_logits []f32, vocab_size int, path []i32, accepted []u32, bonus u32, single_row_fn fn (step int, row int) !i32) !GreedyTieGuardResult {
	if path.len == 0 || (candidate_logits.len == 0 && (!sc.tie_guard_enabled || sc.tie_eps <= 0.0)) {
		return GreedyTieGuardResult{ path: path.clone(), accepted: accepted.clone(), bonus: bonus }
	}
	for step := 0; step < path.len; step++ {
		row := int(path[step])
		chk := if row < 0 || vocab_size <= 0 || u64(row + 1) * u64(vocab_size) > u64(candidate_logits.len) {
			nonfinite_tie_check(-1, -1, 0.0, 0.0)
		} else {
			compute_logit_tie_margin(candidate_logits[row * vocab_size..(row + 1) * vocab_size],
				sc.tie_guard_enabled, sc.tie_eps)
		}
		if chk.needs_fallback {
			sc.record_tie_fallback(chk)
			seq_tok := single_row_fn(step, row)!
			if seq_tok < 0 {
				return error('verify_greedy_tie_chain: invalid sequential token ${seq_tok} at row ${row}')
			}
			kept_acc := if step < accepted.len {
				accepted[..step].clone()
			} else {
				accepted.clone()
			}
			return GreedyTieGuardResult{ path: path[..step + 1].clone(), accepted: kept_acc, bonus: u32(seq_tok), fell_back: true, stopped_row: row, stopped_step: step, check: chk }
		}
	}
	return GreedyTieGuardResult{ path: path.clone(), accepted: accepted.clone(), bonus: bonus }
}

// TensorFold online weighted-OLS row_cost slope learner with >3.5x graph-capture
// spike rejection, 2*sigma noise gate, exponential decay, and plain_acc_min EMA fallback.
pub struct RowCostLearner {
pub mut:
	decay            f64 = 0.96
	w_sum            f64
	wx_sum           f64
	wy_sum           f64
	wxx_sum          f64
	wxy_sum          f64
	wyy_sum          f64
	plain_ema_ms     f64 = 10.0
	plain_obs        int
	plain_acc_min    int = 4
	slope_ms         f64 = 0.6
	intercept_ms     f64 = 10.0
	ols_valid        bool
	rejected_spikes  u64
	accepted_samples u64
}

pub fn (mut r RowCostLearner) observe(extra_rows int, step_ms f64) bool {
	if math.is_nan(step_ms) || math.is_inf(step_ms, 0) || step_ms <= 0.0 {
		return false
	}
	x := math.max(f64(extra_rows), 0.0)
	y := step_ms

	// >3.5x CUDA-graph-capture spike rejection against current reference latency.
	if r.accepted_samples > 0 || r.plain_obs > 0 {
		ref_ms := if r.ols_valid {
			r.intercept_ms + r.slope_ms * x
		} else if r.plain_obs > 0 {
			r.plain_ema_ms * (1.0 + 0.06 * x)
		} else if r.w_sum > 0.0 {
			r.wy_sum / r.w_sum
		} else {
			r.plain_ema_ms
		}
		if ref_ms > 0.0 && y > 3.5 * ref_ms {
			r.rejected_spikes++
			return false
		}
	}

	if x <= 0.0 {
		if r.plain_obs == 0 {
			r.plain_ema_ms = y
		} else {
			r.plain_ema_ms = 0.85 * r.plain_ema_ms + 0.15 * y
		}
		r.plain_obs++
	}

	d := if r.decay > 0.5 && r.decay < 1.0 { r.decay } else { 0.96 }
	r.w_sum = r.w_sum * d + 1.0
	r.wx_sum = r.wx_sum * d + x
	r.wy_sum = r.wy_sum * d + y
	r.wxx_sum = r.wxx_sum * d + x * x
	r.wxy_sum = r.wxy_sum * d + x * y
	r.wyy_sum = r.wyy_sum * d + y * y
	r.accepted_samples++

	if r.plain_obs < r.plain_acc_min || r.w_sum <= 3.0 {
		r.ols_valid = false
		return true
	}

	mean_x := r.wx_sum / r.w_sum
	mean_y := r.wy_sum / r.w_sum
	s_xx := r.wxx_sum - r.w_sum * mean_x * mean_x
	if s_xx <= 1e-6 {
		r.ols_valid = false
		return true
	}
	s_xy := r.wxy_sum - r.w_sum * mean_x * mean_y
	s_yy := r.wyy_sum - r.w_sum * mean_y * mean_y
	beta := s_xy / s_xx
	alpha := mean_y - beta * mean_x
	raw_rss := s_yy - beta * s_xy
	rss := if raw_rss > 0.0 { raw_rss } else { 0.0 }
	dof := r.w_sum - 2.0
	se_beta := if dof > 0.0 { math.sqrt((rss / dof) / s_xx) } else { 1e9 }

	// 2*sigma noise gate: accept OLS slope only when statistically above noise.
	if beta > 0.0 && beta >= 2.0 * se_beta {
		r.slope_ms = beta
		r.intercept_ms = if alpha > 0.05 { alpha } else { r.plain_ema_ms }
		r.ols_valid = true
	} else {
		r.ols_valid = false
	}
	return true
}

pub fn (r &RowCostLearner) row_cost_ratio(fallback_gamma f64) f64 {
	if r.ols_valid && r.intercept_ms > 1e-4 {
		ratio := r.slope_ms / r.intercept_ms
		return if ratio < 0.005 {
			0.005
		} else if ratio > 0.50 {
			0.50
		} else {
			ratio
		}
	}
	return fallback_gamma
}

pub fn new_spec_controller(max_width int, has_dflash bool, has_mtp bool) SpeculationController {
	w := if max_width > 0 { max_width } else { 8 }
	mut reg := new_drafter_registry()
	if has_dflash {
		reg.register(DrafterProfile{
			kind:          .dflash
			name:          'dflash'
			static_graph:  true
			supports_tree: false
			max_width:     w
			cost_ms:       0.20
			enabled:       true
			accept_ema:    0.65
		})
	}
	if has_mtp {
		reg.register(DrafterProfile{
			kind:          .mtp
			name:          'mtp'
			static_graph:  true
			supports_tree: false
			max_width:     w
			cost_ms:       0.35
			enabled:       true
			accept_ema:    0.65
		})
	}
	return SpeculationController{
		max_width:           w
		has_dflash:          has_dflash
		has_mtp:             has_mtp
		q:                   []f64{len: w, init: 0.65}
		spec_armed:          has_dflash || has_mtp
		dflash_prime_queue:  new_dflash_prime_queue(32, u64(256 * 1024 * 1024))
		gdn_ring:            replay.new_gdn_replay_ring(64)
		penalty_ring:        methods.new_mirrored_penalty_ring(methods.mirrored_penalty_ring_cap)
		drafter_registry:    reg
		jacobi_width:        template.new_draft_width_controller(2, w, if w >= 4 { 4 } else { w })
		capture_buf:         new_drafter_capture_buffer(1024)
		suffix_policy:       replay.new_suffix_policy()
		prob_deciles:        new_prob_deciles()
		bi_cal:              new_bidirectional_calibrator()
		sw_bandit:           new_sw_bandit_double_est(.gauss_ts_sw200)
		session_patterns:    template.new_session_pattern_store(template.lookup_session_default_ttl_ms, 64, 12, 8192)
		marginal_ring:       new_marginal_cost_ring()
		adaptive_depth:      new_adaptive_depth_controller(w)
		q_cal:               new_q_calibration()
		latency_debt:        new_latency_debt_guard()
		verify_mode_chooser: new_verify_mode_chooser()
		econ_gate:           new_spec_econ_gate()
		drafter_arb:         new_hybrid_drafter_arbitrator(arb_default_window_edge_pos)
		suffix_table:        new_suffix_draft_table(4096)
		verdict_dedup:       new_step_verdict_dedup(256)
	}
}

pub fn (mut c SpeculationController) record_offline_capture(s DrafterCaptureSample) !bool {
	return c.capture_buf.record_sample(s)
}

pub fn (c &SpeculationController) map_full_to_short_token(full_id int) int {
	if full_id in c.mtp_vocab_map.full_to_short {
		return c.mtp_vocab_map.full_to_short[full_id]
	}
	return -1
}

fn (sc &SpeculationController) draft_cost_for(policy SpecPolicy) f64 {
	return match policy {
		.dflash { sc.dflash_draft_cost_ms }
		.mtp { sc.mtp_draft_cost_ms }
		.lookup { sc.lookup_draft_cost_ms }
		.plain { 0.0 }
	}
}

fn (sc &SpeculationController) effective_marginal_gamma(d f64) f64 {
	base_gamma := sc.row_cost_learner.row_cost_ratio(sc.gamma)
	if sc.marginal_ring.ema.initialized && sc.marginal_ring.count >= 6
		&& sc.marginal_ring.ema.value > 0.0 && d > 1e-4 {
		return clamp_f64(sc.marginal_ring.ema.value / d, 0.005, 0.50)
	}
	return base_gamma
}

// observe_draft_cost updates the per-drafter per-token draft latency EMA from
// live measured draft execution time instead of relying solely on boot constants.
pub fn (mut sc SpeculationController) observe_draft_cost(policy SpecPolicy, draft_ms f64, width int) {
	if width <= 0 || math.is_nan(draft_ms) || math.is_inf(draft_ms, 0) || draft_ms <= 0.0 {
		return
	}
	per_tok := clamp_f64(draft_ms / f64(width), 0.005, 50.0)
	alpha := 0.20
	match policy {
		.mtp {
			if !sc.mtp_cost_measured {
				sc.mtp_draft_cost_ms = per_tok
				sc.mtp_cost_measured = true
			} else {
				sc.mtp_draft_cost_ms = (1.0 - alpha) * sc.mtp_draft_cost_ms + alpha * per_tok
			}
		}
		.dflash {
			if !sc.dflash_cost_measured {
				sc.dflash_draft_cost_ms = per_tok
				sc.dflash_cost_measured = true
			} else {
				sc.dflash_draft_cost_ms = (1.0 - alpha) * sc.dflash_draft_cost_ms + alpha * per_tok
			}
		}
		.lookup {
			if !sc.lookup_cost_measured {
				sc.lookup_draft_cost_ms = per_tok
				sc.lookup_cost_measured = true
			} else {
				sc.lookup_draft_cost_ms = (1.0 - alpha) * sc.lookup_draft_cost_ms + alpha * per_tok
			}
		}
		.plain {}
	}
}

fn (sc &SpeculationController) current_drafter_arb_decision() ArbDrafterKind {
	base_pos := if sc.last_seq_pos >= 0 { sc.last_seq_pos } else { 0 }
	eff_pos := if sc.drafter_arb.mtp_init || sc.drafter_arb.probe_steps_left > 0
		|| sc.drafter_arb.switches > 0 {
		if base_pos > sc.drafter_arb.window_edge_pos {
			base_pos
		} else {
			sc.drafter_arb.window_edge_pos
		}
	} else {
		base_pos
	}
	return sc.drafter_arb.select_drafter(eff_pos)
}

fn (sc &SpeculationController) make_decision(policy SpecPolicy, draft_width int, expected_tok_per_ms f64) SpecDecision {
	verify_rows := if policy == .plain || draft_width <= 0 { 1 } else { 1 + draft_width }
	return SpecDecision{
		policy:              policy
		draft_width:         draft_width
		expected_tok_per_ms: expected_tok_per_ms
		verify_mode:         sc.verify_mode_chooser.choose(verify_rows)
		drafter_kind:        sc.current_drafter_arb_decision()
	}
}

fn (sc &SpeculationController) refine_width_tile_boundary(neural_policy SpecPolicy, cand_w int, bs int) int {
	if cand_w <= 7 || sc.observations < 8 || !sc.marginal_ring.ema.initialized
		|| sc.marginal_ring.count < 6 || sc.q.len < 8 {
		return cand_w
	}
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	eff_g := sc.effective_marginal_gamma(d)
	b_scale := if bs > 1 { 1.0 + 0.05 * f64(bs - 1) } else { 1.0 }
	cfg := StaircaseCutConfig{
		verify_ms: [
			d * (1.0 + eff_g * b_scale * 7.0),
			d * (1.0 + eff_g * b_scale * 15.0),
			d * (1.0 + eff_g * b_scale * 23.0),
			d * (1.0 + eff_g * b_scale * 31.0),
		]!
		draft_ms:  sc.draft_cost_for(neural_policy)
		commit_ms: 0.0
	}
	lim := if cand_w < sc.q.len { cand_w } else { sc.q.len }
	cut := staircase_verify_cut(sc.q[..lim], &sc.q_cal, cfg)
	if cut.kept_draft_nodes >= 1 && cut.kept_draft_nodes < cand_w {
		return cut.kept_draft_nodes
	}
	return cand_w
}

fn (sc &SpeculationController) predict_step_ms(policy SpecPolicy, width int, batch_size int) f64 {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	if policy == .plain || width <= 0 {
		return d
	}
	b_scale := if batch_size > 1 { 1.0 + 0.05 * f64(batch_size - 1) } else { 1.0 }
	t := f64(width)
	c_kappa := sc.draft_cost_for(policy)
	eff_gamma := sc.effective_marginal_gamma(d)
	// L(T) = D * (1 + gamma * T) + c * kappa * T
	return d * (1.0 + eff_gamma * b_scale * t) + c_kappa * t
}

fn (sc &SpeculationController) expected_extra_tokens(width int) f64 {
	if width <= 0 || sc.q.len == 0 {
		return 0.0
	}
	lim := if width < sc.q.len { width } else { sc.q.len }
	mut sum := 0.0
	for i := 0; i < lim; i++ {
		sum += sc.q[i]
	}
	return sum
}

fn (sc &SpeculationController) best_neural_width(policy SpecPolicy, batch_size int) (int, f64, f64, f64) {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	mut best_w := 1
	mut best_tps := 0.0
	mut best_e_acc := 0.0
	mut best_e_star := 0.0
	for w := 1; w <= sc.max_width; w++ {
		e_acc := sc.expected_extra_tokens(w)
		l_ms := sc.predict_step_ms(policy, w, batch_size)
		tps := (1.0 + e_acc) / l_ms
		e_star := (l_ms / d) - 1.0
		if w == 1 || tps > best_tps {
			best_w = w
			best_tps = tps
			best_e_acc = e_acc
			best_e_star = e_star
		}
	}
	return best_w, best_tps, best_e_acc, best_e_star
}

pub fn (mut sc SpeculationController) recommend(batch_size int, has_lookup_match bool, lookup_len int) SpecDecision {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	plain_tps := 1.0 / d
	bs := if batch_size > 0 { batch_size } else { 1 }

	// 1. Lookup burst takes priority whenever a match beats plain decode.
	if has_lookup_match && lookup_len > 0 {
		max_lookup := if sc.max_width > 0 && sc.max_width < 63 { sc.max_width } else { 63 }
		w := if lookup_len < max_lookup { lookup_len } else { max_lookup }
		l_ms := sc.predict_step_ms(.lookup, w, bs)
		e_tokens := 1.0 + f64(w) * sc.calibrate_prob(sc.lookup_accept_ema)
		lookup_tps := e_tokens / l_ms
		if lookup_tps > plain_tps {
			return sc.make_decision(.lookup, w, lookup_tps)
		}
	}

	// 2. Neural draft policy (DFlash preferred over MTP when available).
	if !sc.has_dflash && !sc.has_mtp {
		return sc.make_decision(.plain, 0, plain_tps)
	}
	neural_policy := if sc.has_dflash { SpecPolicy.dflash } else { SpecPolicy.mtp }
	if sc.awq_mtp_active && neural_policy == .mtp && sc.last_seq_pos >= awq_mtp_ctx_backoff_tokens {
		sc.awq_mtp_backoffs++
		return sc.make_decision(.plain, 0, plain_tps)
	}
	best_w, best_tps, _, _ := sc.best_neural_width(neural_policy, bs)

	if sc.spec_armed {
		sc.plain_steps_since_probe = 0
		// 2a. Economics gate (64-round window >5% loss -> parked, re-probes per SpecEconGate schedule,
		// and periodic anchor-only calibration rounds return plain W=0).
		if !sc.econ_gate.should_draft() {
			return sc.make_decision(.plain, 0, plain_tps)
		}
		// 2b. Latency-debt cooldown / retirement guard (engages after warm-up).
		if sc.observations >= 8 && !sc.latency_debt.should_allow_spec() {
			return sc.make_decision(.plain, 0, plain_tps)
		}
		mut rec_w := best_w
		mut ad_cap := sc.max_width
		// 2c. AdaptiveDepthController One-SE parking, 2-round steady probe, and depth refinement.
		if sc.observations >= 8 && sc.adaptive_depth.trials >= 16
			&& sc.adaptive_depth.depth_cost_ema.len > 0 && sc.adaptive_depth.depth_cost_ema[0].initialized {
			ad_k := sc.adaptive_depth.decide()
			if ad_k <= 0 {
				return sc.make_decision(.plain, 0, plain_tps)
			}
			ad_cap = if ad_k <= sc.max_width { ad_k } else { sc.max_width }
			if sc.adaptive_depth.parked && (sc.adaptive_depth.probe_round == 1
				|| sc.adaptive_depth.probe_round == 2) {
				rec_w = ad_cap
			} else if ad_cap < rec_w {
				rec_w = ad_cap
			}
		}
		// 2d. Sliding-window gauss_ts_sw200 / SW-UCB double-estimator width selection.
		// Skips unpulled arms under the plain_tps gate and respects AdaptiveDepthController cap.
		if sc.sw_bandit.count >= 32 && sc.sw_bandit.distinct_arms() >= 2 {
			sc.sw_bandit.mode = if sc.bandit_use_ucb {
				SwBanditMode.sw_ucb
			} else {
				SwBanditMode.gauss_ts_sw200
			}
			bw, b_val := sc.sw_bandit.select_arm_gated(ad_cap, plain_tps, false)
			if b_val > plain_tps && bw >= 1 && bw <= ad_cap {
				rec_w = bw
			}
		}
		// 2e. GPU tensor-core tile-boundary refinement (staircase_verify_cut + marginal_ring).
		rec_w = sc.refine_width_tile_boundary(neural_policy, rec_w, bs)
		if rec_w < sc.max_width {
			mut eff_stale_interval := sc.stale_probe_interval
			if sc.bi_cal.pos_w[0] >= 16.0 {
				_, _, ece0 := sc.calibration_metrics_at_pos(0)
				if ece0 > 0.25 && eff_stale_interval > 16 {
					eff_stale_interval = 16
				}
			}
			sc.steps_below_max_width++
			if eff_stale_interval > 0 && sc.steps_below_max_width >= eff_stale_interval {
				sc.steps_below_max_width = 0
				rec_w = rec_w + 1
			}
		} else {
			sc.steps_below_max_width = 0
		}
		rec_tps := if rec_w == best_w {
			best_tps
		} else {
			(1.0 + sc.expected_extra_tokens(rec_w)) / sc.predict_step_ms(neural_policy, rec_w, bs)
		}
		return sc.make_decision(neural_policy, rec_w, rec_tps)
	}

	// Disarmed: honor <= 0.4% probe budget (1 probe per 250 plain steps).
	sc.plain_steps_since_probe++
	if sc.plain_steps_since_probe >= sc.probe_interval {
		sc.plain_steps_since_probe = 0
		probe_w := if sc.max_width >= 1 { 1 } else { 0 }
		probe_tps := (1.0 + sc.expected_extra_tokens(probe_w)) / sc.predict_step_ms(neural_policy, probe_w, bs)
		return sc.make_decision(neural_policy, probe_w, probe_tps)
	}

	return sc.make_decision(.plain, 0, plain_tps)
}

// recommend_deterministic evaluates the speculative policy without mutating
// probe counters or shared controller state (seed-deterministic mode for temp==0).
pub fn (sc &SpeculationController) recommend_deterministic(batch_size int, has_lookup_match bool, lookup_len int) SpecDecision {
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	plain_tps := 1.0 / d
	bs := if batch_size > 0 { batch_size } else { 1 }
	if has_lookup_match && lookup_len > 0 {
		max_lookup := if sc.max_width > 0 && sc.max_width < 63 { sc.max_width } else { 63 }
		w := if lookup_len < max_lookup { lookup_len } else { max_lookup }
		l_ms := sc.predict_step_ms(.lookup, w, bs)
		lookup_tps := (1.0 + f64(w) * sc.lookup_accept_ema) / l_ms
		if lookup_tps > plain_tps {
			return sc.make_decision(.lookup, w, lookup_tps)
		}
	}
	if !sc.has_dflash && !sc.has_mtp {
		return sc.make_decision(.plain, 0, plain_tps)
	}
	neural_policy := if sc.has_dflash { SpecPolicy.dflash } else { SpecPolicy.mtp }
	if sc.awq_mtp_active && neural_policy == .mtp && sc.last_seq_pos >= awq_mtp_ctx_backoff_tokens {
		return sc.make_decision(.plain, 0, plain_tps)
	}
	best_w, best_tps, _, _ := sc.best_neural_width(neural_policy, bs)
	if sc.spec_armed {
		if sc.econ_gate.state == .disabled {
			return sc.make_decision(.plain, 0, plain_tps)
		}
		if sc.observations >= 8 && sc.latency_debt.retired {
			return sc.make_decision(.plain, 0, plain_tps)
		}
		if sc.observations >= 8 && sc.adaptive_depth.parked && sc.adaptive_depth.probe_round == 0 {
			return sc.make_decision(.plain, 0, plain_tps)
		}
		rec_w := sc.refine_width_tile_boundary(neural_policy, best_w, bs)
		rec_tps := if rec_w == best_w {
			best_tps
		} else {
			(1.0 + sc.expected_extra_tokens(rec_w)) / sc.predict_step_ms(neural_policy, rec_w, bs)
		}
		return sc.make_decision(neural_policy, rec_w, rec_tps)
	}
	return sc.make_decision(.plain, 0, plain_tps)
}

pub fn (mut sc SpeculationController) observe(policy SpecPolicy, proposed int, accepted int, step_ms f64) {
	sc.observe_at_pos(policy, proposed, accepted, step_ms, -1)
}

pub fn (mut sc SpeculationController) observe_at_pos(policy SpecPolicy, proposed int, accepted int, step_ms f64, seq_pos int) {
	sc.observations++
	if seq_pos >= 0 {
		sc.last_seq_pos = seq_pos
	}
	acc := if accepted < 0 {
		0
	} else if accepted > proposed {
		proposed
	} else {
		accepted
	}

	// 1. Update online weighted-OLS row_cost learner, stall-proof metacontroller, and NLMS latency model.
	if !math.is_nan(step_ms) && !math.is_inf(step_ms, 0) && step_ms > 0.0 {
		extra_rows := if policy == .plain || proposed <= 0 { 0 } else { proposed }
		sc.row_cost_learner.observe(extra_rows, step_ms)
		est_ms, est_ok := sc.marginal_ring.push_and_estimate(0, 1, 1, extra_rows, step_ms)
		if est_ok {
			sc.last_marginal_cost_ms = est_ms
		}
		sc.adaptive_depth.observe(extra_rows, acc, step_ms)
		verify_rows := 1 + extra_rows
		sc.econ_gate.observe(verify_rows, 1 + acc, step_ms * 1000.0)
		vmode := sc.verify_mode_chooser.choose(verify_rows)
		sc.verify_mode_chooser.observe(verify_rows, vmode, f64(1 + acc) * 1000.0 / step_ms)
		expected_ms := sc.predict_step_ms(policy, proposed, 1)
		max_clamp := if expected_ms > 0.1 { 5.0 * expected_ms } else { 500.0 }
		eff_step_ms := if step_ms > max_clamp {
			max_clamp
		} else if step_ms < 0.05 {
			0.05
		} else {
			step_ms
		}
		if extra_rows > 0 {
			sc.q_cal.observe(sc.expected_extra_tokens(extra_rows), f64(acc))
			sc.latency_debt.observe(step_ms * 1000.0, acc, sc.base_decode_ms * 1000.0)
			if policy == .mtp || policy == .dflash {
				if extra_rows <= sc.max_width && extra_rows <= sw_bandit_max_arms {
					sc.sw_bandit.observe(extra_rows, f64(1 + acc) / eff_step_ms)
				}
				if seq_pos >= 0 {
					arb_kind := if policy == .mtp {
						ArbDrafterKind.mtp
					} else {
						ArbDrafterKind.cheap
					}
					sc.drafter_arb.observe(seq_pos, arb_kind, f64(1 + acc) / eff_step_ms)
				}
			}
		}
		if policy == .plain || proposed <= 0 {
			alpha_d := 0.15
			sc.base_decode_ms = math.max((1.0 - alpha_d) * sc.base_decode_ms + alpha_d * eff_step_ms, 0.1)
		} else {
			d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
			t := f64(proposed)
			c_kappa := sc.draft_cost_for(policy)
			l_hat := d * (1.0 + sc.gamma * t) + c_kappa * t
			err := eff_step_ms - l_hat
			x := d * t
			mu := 0.15
			eps := 1.0
			sc.gamma += mu * err * x / (x * x + eps)
			if sc.gamma < 0.005 {
				sc.gamma = 0.005
			} else if sc.gamma > 0.50 {
				sc.gamma = 0.50
			}
		}
	}

	// 2. Update acceptance statistics.
	if proposed > 0 {
		if policy == .lookup {
			rate := f64(acc) / f64(proposed)
			sc.lookup_accept_ema = 0.8 * sc.lookup_accept_ema + 0.2 * rate
		} else if policy == .mtp || policy == .dflash {
			ema_alpha := 0.20
			lim := if proposed < sc.q.len { proposed } else { sc.q.len }
			for i := 0; i < lim; i++ {
				hit := if i < acc { 1.0 } else { 0.0 }
				sc.q[i] = math.clamp((1.0 - ema_alpha) * sc.q[i] + ema_alpha * hit, 0.0, 1.0)
			}
			// Enforce monotone non-increasing marginal acceptance probability across draft positions.
			// Untested tail positions (q[lim..]) are bounded above by q[lim-1] without false decay.
			for i := 1; i < sc.q.len; i++ {
				if sc.q[i] > sc.q[i - 1] {
					sc.q[i] = sc.q[i - 1]
				}
			}
			// 3. Schmitt-trigger (+/-10% hysteresis) on online speculative breakeven e*.
			_, _, best_e_acc, best_e_star := sc.best_neural_width(policy, 1)
			was_armed := sc.spec_armed
			if sc.spec_armed {
				if sc.observations >= 8 && best_e_acc <= 0.90 * best_e_star {
					sc.spec_armed = false
				}
			} else {
				if best_e_acc >= 1.10 * best_e_star {
					sc.spec_armed = true
				}
			}
			if !was_armed && sc.spec_armed {
				sc.latency_debt = new_latency_debt_guard()
				sc.adaptive_depth.parked = false
				sc.adaptive_depth.probe_round = 0
				sc.adaptive_depth.park_steps = 0
			}
		}
	}
}

// --- Wired P2 APIs (D6-03 .. D6-08) ---

// park_dflash_prefill defers DFlash priming onto the host-parked queue.
pub fn (mut sc SpeculationController) park_dflash_prefill(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int) bool {
	return sc.dflash_prime_queue.park_prefill(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority)
}

// claim_dflash_prime claims a deferred host-parked DFlash entry when DFlash is armed.
// park_dflash_prefill_with_data parks the same entry while carrying the real
// staged host buffer that the DFlash prime consumer receives on claim.
pub fn (mut sc SpeculationController) park_dflash_prefill_with_data(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int, host_data []u8) bool {
	if !sc.has_dflash || !sc.spec_armed {
		return false
	}
	return sc.dflash_prime_queue.park_prefill_data(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority, host_data)
}

// set_dflash_prime_consumer registers the real priming consumer that receives
// the claimed host-parked payload and must prime the drafter state before the
// lifecycle can report success. Without a consumer the lifecycle never claims
// a prime completed.
pub fn (mut sc SpeculationController) set_dflash_prime_consumer(cb fn (DFlashPrimeEntry) !) {
	sc.dflash_prime_consumer = cb
}

pub fn (sc &SpeculationController) has_dflash_prime_consumer() bool {
	return sc.dflash_prime_consumer != none
}

pub fn (mut sc SpeculationController) claim_dflash_prime(slot_id int, expected_hash u64) ?DFlashPrimeEntry {
	if !sc.has_dflash || !sc.spec_armed {
		return none
	}
	return sc.dflash_prime_queue.claim_prime(slot_id, expected_hash)
}

pub fn (mut sc SpeculationController) complete_dflash_prime(slot_id int) bool {
	return sc.dflash_prime_queue.complete_prime(slot_id)
}

// recommend_with_union combines SpeculationController's breakeven model with the pluggable
// tri-proposer union (neural + suffix + session), honoring GPU-drafter bypass on strong suffix hits.
pub fn (mut sc SpeculationController) recommend_with_union(batch_size int, neural replay.DraftCandidate, suffix replay.DraftCandidate, session replay.DraftCandidate, cfg replay.TriUnionConfig) (SpecDecision, replay.TriUnionResult) {
	merged := replay.union_tri_proposers(neural, suffix, session, cfg)
	if merged.bypass_gpu_drafter {
		dec := sc.recommend(batch_size, true, merged.tokens.len)
		return dec, merged
	}
	dec := sc.recommend(batch_size, false, 0)
	return dec, merged
}

// recommend_from_registry selects the optimal enabled drafter profile from the registry.
pub fn (sc &SpeculationController) recommend_from_registry(require_tree bool) ?DrafterProfile {
	return sc.drafter_registry.select_best(sc.base_decode_ms, require_tree)
}

// verify_gated_step verifies a single gated speculative proposal using the exact lossless target measure.
pub fn (sc &SpeculationController) verify_gated_step(p []f64, q []f64, draft_tok int, min_spec_prob f64, u_accept f64, u_fallback f64) methods.GatedVerifyResult {
	gate_open := if draft_tok >= 0 && draft_tok < p.len && draft_tok < q.len {
		methods.spec_prob_gate(p[draft_tok], q[draft_tok], min_spec_prob)
	} else {
		false
	}
	return methods.verify_gated_proposal(p, q, draft_tok, gate_open, u_accept, u_fallback)
}

pub struct SpecPolicySelection {
pub:
	decision         SpecDecision
	merged           replay.TriUnionResult
	profile          ?DrafterProfile
	mapped_short_id  int
	capture_recorded bool
	gated_verify     methods.GatedVerifyResult
}

// step_dflash_prime_lifecycle advances a slot through park -> claim -> consumer
// prime -> complete on the host-parked DFlash prime queue and reports the
// resulting queue status. A registered consumer must prime the drafter state;
// when no consumer is registered or the consumer fails, nothing is marked primed.
pub fn (mut sc SpeculationController) step_dflash_prime_lifecycle(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int) (?DFlashPrimeEntry, DFlashPrimeStatus, bool) {
	return sc.run_dflash_prime_lifecycle(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority, []u8{})
}

// step_dflash_prime_lifecycle_with_data runs the same lifecycle while delivering
// the actual staged host byte buffer (not just its length) to the consumer.
pub fn (mut sc SpeculationController) step_dflash_prime_lifecycle_with_data(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int, host_data []u8) (?DFlashPrimeEntry, DFlashPrimeStatus, bool) {
	if host_data.len == 0 {
		return sc.step_dflash_prime_lifecycle(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority)
	}
	return sc.run_dflash_prime_lifecycle(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority, host_data)
}

fn (mut sc SpeculationController) run_dflash_prime_lifecycle(slot_id int, prompt_len int, tap_layers int, host_bytes u64, context_hash u64, now_ms i64, priority int, host_data []u8) (?DFlashPrimeEntry, DFlashPrimeStatus, bool) {
	if !sc.has_dflash || !sc.spec_armed {
		return none, prime_queue_status(&sc.dflash_prime_queue, slot_id), false
	}
	consumer := sc.dflash_prime_consumer or {
		return none, prime_queue_status(&sc.dflash_prime_queue, slot_id), false
	}
	mut parked := false
	if host_data.len == 0 {
		parked = sc.park_dflash_prefill(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority)
	} else {
		parked = sc.park_dflash_prefill_with_data(slot_id, prompt_len, tap_layers, host_bytes, context_hash, now_ms, priority, host_data)
	}
	if !parked {
		return none, prime_queue_status(&sc.dflash_prime_queue, slot_id), false
	}
	claimed := sc.claim_dflash_prime(slot_id, context_hash) or {
		return none, prime_queue_status(&sc.dflash_prime_queue, slot_id), false
	}
	consumer(claimed) or {
		sc.dflash_prime_queue.invalidate_slot(slot_id)
		return none, prime_queue_status(&sc.dflash_prime_queue, slot_id), false
	}
	completed := sc.complete_dflash_prime(slot_id)
	return claimed, prime_queue_status(&sc.dflash_prime_queue, slot_id), completed
}

// select_candidate_policy combines tri-proposer union, registry profile selection,
// MTP vocab pruning lookup, optional offline capture, and gated lossless verification.
pub fn (mut sc SpeculationController) select_candidate_policy(batch_size int, neural replay.DraftCandidate, suffix replay.DraftCandidate, session replay.DraftCandidate, cfg replay.TriUnionConfig, require_tree bool, full_token_id int, capture ?DrafterCaptureSample, target_p []f64, draft_q []f64, draft_tok int, min_spec_prob f64, u_accept f64, u_fallback f64) !SpecPolicySelection {
	dec, merged := sc.recommend_with_union(batch_size, neural, suffix, session, cfg)
	prof := sc.recommend_from_registry(require_tree)
	short_id := sc.map_full_to_short_token(full_token_id)
	captured := if cap_sample := capture {
		sc.record_offline_capture(cap_sample)!
	} else {
		false
	}
	gv := if target_p.len > 0 && draft_q.len > 0 {
		sc.verify_gated_step(target_p, draft_q, draft_tok, min_spec_prob, u_accept, u_fallback)
	} else {
		methods.GatedVerifyResult{}
	}
	return SpecPolicySelection{
		decision:         dec
		merged:           merged
		profile:          prof
		mapped_short_id:  short_id
		capture_recorded: captured
		gated_verify:     gv
	}
}

// Evaluates whether suffix replay beats neural draft throughput by the configured margin (>= 3%).
pub fn (sc &SpeculationController) should_select_suffix(match_len int, suffix_width int, batch_size int) bool {
	if suffix_width <= 0 {
		return false
	}
	d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
	bs := if batch_size > 0 { batch_size } else { 1 }
	b_scale := 1.0 + 0.05 * f64(bs - 1)
	rc := sc.row_cost_learner.row_cost_ratio(sc.gamma) * b_scale + sc.lookup_draft_cost_ms / d
	mut neural_norm_tps := 1.0
	if sc.spec_armed && (sc.has_dflash || sc.has_mtp) {
		neural_policy := if sc.has_dflash { SpecPolicy.dflash } else { SpecPolicy.mtp }
		_, best_tps, _, _ := sc.best_neural_width(neural_policy, bs)
		if best_tps * d > neural_norm_tps {
			neural_norm_tps = best_tps * d
		}
	}
	return sc.suffix_policy.should_select_suffix(match_len, suffix_width, neural_norm_tps, rc)
}

// Updates the empirical 5-bucket Beta-geometric survival model from a verified suffix step.
pub fn (mut sc SpeculationController) observe_suffix(match_len int, proposed int, accepted int) {
	sc.suffix_policy.observe(match_len, proposed, accepted)
}

// Updates survival-censored bidirectional IPW Platt-logit + isotonic calibration
// from observed prefix positions only (positions > accepted are right-censored).
pub fn (mut sc SpeculationController) update_calibration(pred_probs []f64, accepted int) {
	if pred_probs.len == 0 {
		return
	}
	acc := if accepted < 0 {
		0
	} else if accepted > pred_probs.len {
		pred_probs.len
	} else {
		accepted
	}
	n_obs := if acc < pred_probs.len { acc + 1 } else { pred_probs.len }
	ema_beta := 0.08
	mut prop := 1.0
	for i := 0; i < n_obs; i++ {
		mut p := pred_probs[i]
		if math.is_nan(p) || math.is_inf(p, 0) {
			continue
		}
		p = clamp_f64(p, 1e-4, 1.0 - 1e-4)
		hit_b := i < acc
		hit := if hit_b { 1.0 } else { 0.0 }
		ipw := clamp_f64(1.0 / math.max(prop, 0.125), 0.25, 8.0)
		sc.bi_cal.observe(i, p, hit_b, ipw)
		sc.prob_deciles.observe(f32(p), hit_b)
		sc.obs_acc_ema = (1.0 - ema_beta) * sc.obs_acc_ema + ema_beta * hit
		sc.obs_pred_ema = (1.0 - ema_beta) * sc.obs_pred_ema + ema_beta * p
		prop *= p
	}
}

// Applies bidirectional IPW Platt-logit + isotonic calibration to p_raw.
pub fn (sc &SpeculationController) calibrate_prob(p_raw f64) f64 {
	return sc.bi_cal.calibrate(p_raw)
}

// calibration_metrics_at_pos returns stratified prequential (Brier, NLL, ECE) for draft position pos.
pub fn (sc &SpeculationController) calibration_metrics_at_pos(pos int) (f64, f64, f64) {
	return sc.bi_cal.metrics_at_pos(pos)
}

// Online 10-bin probability decile hit-rate calibrator (TandemEngine StairCut / ProbDeciles).
pub struct ProbDeciles {
pub mut:
	hits  [10]f32
	total [10]f32
	decay f32 = 0.995
}

pub fn new_prob_deciles() ProbDeciles {
	mut pd := ProbDeciles{}
	for i in 0 .. 10 {
		pd.total[i] = f32(4.0)
		pd.hits[i] = f32(4.0) * (f32(i) + 0.5) / f32(10.0)
	}
	return pd
}

fn prob_decile_bin(p f32) int {
	if p <= 0.0 {
		return 0
	}
	if p >= 1.0 {
		return 9
	}
	b := int(p * f32(10.0))
	return if b < 0 {
		0
	} else if b > 9 {
		9
	} else {
		b
	}
}

pub fn (mut pd ProbDeciles) observe(raw_p f32, accepted bool) {
	b := prob_decile_bin(raw_p)
	pd.total[b] = pd.total[b] * pd.decay + f32(1.0)
	pd.hits[b] = pd.hits[b] * pd.decay + if accepted { f32(1.0) } else { f32(0.0) }
}

pub fn (pd &ProbDeciles) calibrate(raw_p f32) f32 {
	b := prob_decile_bin(raw_p)
	if pd.total[b] <= f32(1e-6) {
		return if raw_p < 0.0 {
			f32(0.0)
		} else if raw_p > 1.0 {
			f32(1.0)
		} else {
			raw_p
		}
	}
	cal := pd.hits[b] / pd.total[b]
	return if cal <= 0.0 {
		f32(0.0)
	} else if cal > 1.0 {
		f32(1.0)
	} else {
		cal
	}
}

pub struct MergedTreePlan {
pub:
	tokens  []u32
	parents []i32
	probs   []f32
	ev      f32
}

// TandemEngine StairCut merged tree admission: combines DFlash2 spine, sibling branches,
// and suffix/template continuation using ProbDeciles-calibrated expected value per verify row.
pub fn staircut_admit_merged_tree(spine_toks []u32, spine_probs []f32, sib_toks []u32, sib_parents []i32, sib_probs []f32, suffix_toks []u32, suffix_prob f32, pd &ProbDeciles, row_cost f32, max_nodes int) MergedTreePlan {
	if max_nodes <= 0 || spine_toks.len == 0 {
		return MergedTreePlan{}
	}
	cost := if row_cost < 0.0 { f32(0.0) } else { row_cost }
	mut toks := []u32{cap: max_nodes}
	mut parents := []i32{cap: max_nodes}
	mut probs := []f32{cap: max_nodes}
	mut cum_q := f32(0.0)
	// 1. Always admit spine root + calibrated spine chain up to max_nodes.
	spine_lim := if spine_toks.len < max_nodes { spine_toks.len } else { max_nodes }
	for i in 0 .. spine_lim {
		raw_p := if i < spine_probs.len { spine_probs[i] } else { f32(0.5) }
		q := pd.calibrate(raw_p)
		if i > 0 {
			cur_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
			next_ev := (f32(1.0) + cum_q + q) / (f32(1.0) + cost * f32(toks.len))
			if next_ev < cur_ev {
				break
			}
		}
		toks << spine_toks[i]
		parents << if i == 0 { i32(-1) } else { i32(i - 1) }
		probs << q
		cum_q += q
	}
	// 2. Admit calibrated sibling branches when they improve StairCut EV.
	for i in 0 .. sib_toks.len {
		if toks.len >= max_nodes {
			break
		}
		par := if i < sib_parents.len { sib_parents[i] } else { i32(0) }
		if par < 0 || int(par) >= toks.len {
			continue
		}
		raw_p := if i < sib_probs.len { sib_probs[i] } else { f32(0.25) }
		q := pd.calibrate(raw_p)
		cur_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
		next_ev := (f32(1.0) + cum_q + q) / (f32(1.0) + cost * f32(toks.len))
		if next_ev > cur_ev {
			toks << sib_toks[i]
			parents << par
			probs << q
			cum_q += q
		}
	}
	// 3. Admit suffix/template continuation branch chained off root when it improves EV.
	if suffix_toks.len > 0 && toks.len < max_nodes {
		mut par := i32(0)
		mut q_chain := pd.calibrate(suffix_prob)
		for st in suffix_toks {
			if toks.len >= max_nodes {
				break
			}
			cur_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
			next_ev := (f32(1.0) + cum_q + q_chain) / (f32(1.0) + cost * f32(toks.len))
			if next_ev <= cur_ev {
				break
			}
			toks << st
			parents << par
			probs << q_chain
			cum_q += q_chain
			par = i32(toks.len - 1)
			q_chain *= f32(0.95)
		}
	}
	final_ev := (f32(1.0) + cum_q) / (f32(1.0) + cost * f32(toks.len - 1))
	return MergedTreePlan{
		tokens:  toks
		parents: parents
		probs:   probs
		ev:      final_ev
	}
}

pub enum DraftPipelineMode {
	none
	bidir_markov
	gdn_shortlist
	hybrid_mtp
	ncm
	recgen
	coupled_verify
	lookup_session
	sparse_rejection
	meta_plan
	sampling_tree_plan
}

pub struct SamplingTreePlanConfig {
pub:
	logits                []f32
	probs                 []f32
	temperature           f32
	top_p                 f32 = 0.95
	block_id              u32
	pos                   u32
	stream_tag            u32
	seed                  u64
	draft_tok             int
	seq_pos               int
	obs_drafter           ArbDrafterKind
	obs_tok_per_ms        f64
	trigger_shadow        bool
	tree_builder          SpecTreeBuilder
	rank_probs            []f64
	node_experts          [][]int
	max_expert_ratio      f64 = 2.0
	suffix_ingest         []u32
	suffix_context        []u32
	suffix_max_len        int = 8
	verdict               StepVerdict
	has_verdict           bool
	has_reasoning_advance bool
	reasoning_advance     ReasoningAdvanceInput
}

pub struct SamplingTreePlanOutcome {
pub:
	sampled_tok       int
	top_p_kept        []int
	point_mass_verify PointMassVerifyResult
	econ_should_draft bool
	econ_is_anchor    bool
	econ_w1_us        f64
	selected_drafter  ArbDrafterKind
	shadow_started    bool
	tree_nodes        []SpecTreeNode
	tree_expected_tok f64
	moe_pruned        MoePruneResult
	suffix_draft      []u32
	cached_verdict    ?StepVerdict
	verdict_applied   bool
	reasoning_advance ?ReasoningAdvanceResult
}

pub struct MetaPlanOutcome {
pub:
	prompt_sketch    PromptSketchFeatures
	adaptive_depth   int
	staircase        StaircaseCutResult
	batch_admission  BatchAdmissionResult
	verify_mode      VerifyMode
	debt_allows_spec bool
	marginal_cost_ms f64
}

pub struct DraftPipelineRequest {
pub:
	mode             DraftPipelineMode
	bidir_cfg        BidirMarkovStepConfig
	gdn_cfg          GdnShortlistStepConfig
	hybrid_mtp_cfg   HybridMtpStepConfig
	ncm_cfg          NcmDraftStepConfig
	recgen_cfg       RecGenStepConfig
	verify_log_probs []f64
	verify_logits    []f32
	verify_temp      f32
	verify_seed      u64
	verify_seq_pos   u64
	repeat_pen       f64
	freq_pen         f64
	pres_pen         f64
	target_p         []f64
	draft_q          []f64
	gate_prob        f64
	proposed         []u32
	gate_probs       []f64
	min_gate         f64
	corpus           []u32
	verified_prefix  []u32
	neural_spine     []u32
	route_hints      []u16
	expected_pos     int
	max_draft        int
	eos_tokens       []u32
	session_id       string
	now_ms           i64
	ttl_ms           i64
	logits_rows      [][]f64
	temperature      f64
	sparse_inp       methods.SparseRejectionBatchInput
	prompt_tokens    []u32
	tree_node_probs  []f64
	staircase_cfg    StaircaseCutConfig
	batch_req_probs  [][]f64
	batch_sps_fn     ?fn (int) f64
	sampling_tree    SamplingTreePlanConfig
}

pub struct DraftPipelineOutcome {
pub:
	mode             DraftPipelineMode
	executed         bool
	bidir            BidirMarkovStepResult
	gdn              GdnShortlistStepResult
	hybrid_mtp       HybridMtpStepResult
	ncm              NcmDraftStepResult
	recgen           RecGenStepResult
	coupled          CoupledVerifyOutcome
	lookup           LookupSessionResult
	sparse_rejection []methods.SparseRejectionRowResult
	meta_plan        MetaPlanOutcome
	sampling_tree    SamplingTreePlanOutcome
}

// execute_pipeline_mode dispatches the selected speculative drafting or verification
// strategy through SpeculationController using its live GDN and penalty rings.
pub fn (mut sc SpeculationController) execute_pipeline_mode(req DraftPipelineRequest, mut sam replay.ReplaySAM) !DraftPipelineOutcome {
	match req.mode {
		.none {
			return DraftPipelineOutcome{
				mode: .none
			}
		}
		.bidir_markov {
			res := run_bidir_markov_draft_step(&req.bidir_cfg)!
			return DraftPipelineOutcome{
				mode:     .bidir_markov
				executed: true
				bidir:    res
			}
		}
		.gdn_shortlist {
			res := run_gdn_shortlist_draft_step(mut sc.gdn_ring, &req.gdn_cfg)
			return DraftPipelineOutcome{
				mode:     .gdn_shortlist
				executed: true
				gdn:      res
			}
		}
		.hybrid_mtp {
			res := run_hybrid_mtp_draft_step(&req.hybrid_mtp_cfg)!
			return DraftPipelineOutcome{
				mode:       .hybrid_mtp
				executed:   true
				hybrid_mtp: res
			}
		}
		.ncm {
			res := run_ncm_draft_step(&req.ncm_cfg)!
			return DraftPipelineOutcome{
				mode:     .ncm
				executed: true
				ncm:      res
			}
		}
		.recgen {
			res := run_recgen_draft_step(&req.recgen_cfg)!
			return DraftPipelineOutcome{
				mode:     .recgen
				executed: true
				recgen:   res
			}
		}
		.coupled_verify {
			res := run_coupled_verify_step(mut sc.penalty_ring, req.verify_log_probs,
				req.verify_logits, req.verify_temp, req.verify_seed, req.verify_seq_pos,
				req.repeat_pen, req.freq_pen, req.pres_pen, req.target_p, req.draft_q,
				req.gate_prob, req.proposed, req.gate_probs, req.min_gate)
			return DraftPipelineOutcome{
				mode:     .coupled_verify
				executed: true
				coupled:  res
			}
		}
		.lookup_session {
			res := if req.session_id.len == 0 {
				run_lookup_session_splice(req.corpus, req.verified_prefix, req.neural_spine,
					mut sam, req.route_hints, req.expected_pos, req.max_draft, req.eos_tokens,
					req.session_id, req.now_ms, req.ttl_ms)
			} else {
				run_lookup_session_splice_with_store(req.corpus, req.verified_prefix, req.neural_spine,
					mut sam, req.route_hints, req.expected_pos, req.max_draft, req.eos_tokens,
					req.session_id, req.now_ms, mut sc.session_patterns)
			}
			return DraftPipelineOutcome{
				mode:     .lookup_session
				executed: true
				lookup:   res
			}
		}
		.sparse_rejection {
			res := run_sparse_rejection_step(req.logits_rows, req.temperature, &req.sparse_inp)!
			return DraftPipelineOutcome{
				mode:             .sparse_rejection
				executed:         true
				sparse_rejection: res
			}
		}
		.meta_plan {
			sketch := classify_prompt_spec_strategy(req.prompt_tokens)
			if req.prompt_tokens.len > 0 {
				sc.prompt_strategy = sketch.strategy
			}
			depth := sc.adaptive_depth.decide()
			cut := staircase_verify_cut(req.tree_node_probs, &sc.q_cal, req.staircase_cfg)
			base_d := if sc.base_decode_ms > 1e-4 { sc.base_decode_ms } else { 10.0 }
			eff_g := sc.row_cost_learner.row_cost_ratio(sc.gamma)
			sps_cb := req.batch_sps_fn or {
				fn [base_d, eff_g] (b int) f64 {
					extra := if b > 1 { f64(b - 1) } else { 0.0 }
					return 1000.0 / (base_d * (1.0 + eff_g * extra))
				}
			}
			admit := admit_batch_spec_candidates(req.batch_req_probs, sps_cb)
			v_rows := if admit.total_batch_rows > 0 {
				admit.total_batch_rows
			} else if cut.tile_rows > 0 {
				cut.tile_rows
			} else {
				1 + depth
			}
			vmode := sc.verify_mode_chooser.choose(v_rows)
			debt_ok := sc.latency_debt.should_allow_spec() && sc.prompt_strategy != .plain
			return DraftPipelineOutcome{
				mode:      .meta_plan
				executed:  true
				meta_plan: MetaPlanOutcome{
					prompt_sketch:    sketch
					adaptive_depth:   depth
					staircase:        cut
					batch_admission:  admit
					verify_mode:      vmode
					debt_allows_spec: debt_ok
					marginal_cost_ms: sc.last_marginal_cost_ms
				}
			}
		}
		.sampling_tree_plan {
			cfg := req.sampling_tree
			sampled := gumbel_max_sample_f32(cfg.logits, cfg.temperature, cfg.block_id,
				cfg.pos, cfg.stream_tag, cfg.seed)
			filtered_probs, kept := filter_top_p_nucleus_f32(cfg.probs, cfg.top_p)
			verify_probs := if filtered_probs.len > 0 { filtered_probs } else { cfg.probs }
			pm := point_mass_reject_verify_f32(verify_probs, cfg.draft_tok, cfg.block_id,
				cfg.pos, cfg.seed)
			shadow_started := if cfg.trigger_shadow {
				sc.drafter_arb.trigger_shadow_probe(cfg.seq_pos)
			} else {
				false
			}
			if cfg.obs_tok_per_ms > 0.0 {
				sc.drafter_arb.observe(cfg.seq_pos, cfg.obs_drafter, cfg.obs_tok_per_ms)
			}
			drafter := sc.drafter_arb.select_drafter(cfg.seq_pos)
			tree := cfg.tree_builder.build(cfg.rank_probs)
			exp_tok := spec_tree_expected_tokens(tree)
			pruned := prune_moe_tree_leaves(tree, cfg.node_experts, cfg.max_expert_ratio)
			if cfg.suffix_ingest.len > 0 {
				sc.suffix_table.ingest(cfg.suffix_ingest)
			}
			suf := sc.suffix_table.propose(cfg.suffix_context, cfg.suffix_max_len)
			mut cached := sc.verdict_dedup.lookup(cfg.verdict.step_id)
			mut applied := false
			if cfg.has_verdict {
				cv, ok := sc.verdict_dedup.commit_once(cfg.verdict)
				cached = cv
				applied = ok
			}
			trimmed_res := if cfg.has_reasoning_advance {
				?ReasoningAdvanceResult(trim_reasoning_for_advance(cfg.reasoning_advance))
			} else {
				?ReasoningAdvanceResult(none)
			}
			return DraftPipelineOutcome{
				mode:          .sampling_tree_plan
				executed:      true
				sampling_tree: SamplingTreePlanOutcome{
					sampled_tok:       sampled
					top_p_kept:        kept
					point_mass_verify: pm
					econ_should_draft: sc.econ_gate.should_draft()
					econ_is_anchor:    sc.econ_gate.is_anchor_round()
					econ_w1_us:        sc.econ_gate.fitted_w1_us()
					selected_drafter:  drafter
					shadow_started:    shadow_started
					tree_nodes:        tree
					tree_expected_tok: exp_tok
					moe_pruned:        pruned
					suffix_draft:      suf
					cached_verdict:    cached
					verdict_applied:   applied
					reasoning_advance: trimmed_res
				}
			}
		}
	}
}
