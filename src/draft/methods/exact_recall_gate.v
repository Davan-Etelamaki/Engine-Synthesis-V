// Opt-in eviction-only dual-channel recall gate for speculative replay.
// Strictly disabled under full-KV (evicted_tokens == 0) and fail-closed on
// invalid config, non-finite inputs, stop/EOS boundaries, and cooldown limits.
module methods

import math

pub enum ExactRecallChannel {
	none
	short_uncertain
	long_verbatim
}

pub struct ExactRecallGateConfig {
pub:
	enabled      bool
	m_long       int = 8
	m_short      int = 4
	u_min        f64 = 0.80
	tau_h        f64 = 1.80
	delta_max    f64 = 0.65
	tau_stop     f64 = 0.85
	c_max        int = 64
	cooldown_len int = 4
	alpha_long   f64 = 0.75
	alpha_short  f64 = 0.60
}

pub struct ExactRecallGateInput {
pub:
	evicted_tokens             u64
	match_len                  int
	u_latest                   f64
	entropy_h                  f64
	logit_margin               f64
	p_stop                     f64
	cand_id                    int
	cand_masked                bool
	cand_is_stop               bool
	suppress_verbatim_override bool
}

pub struct ExactRecallGateDecision {
pub:
	allow         bool
	alpha         f64
	channel       ExactRecallChannel
	reason        string
	stop_guard_ok bool
}

pub struct ExactRecallGateState {
pub mut:
	consecutive_overrides int
	cooldown_left         int
	nan_alarm_count       u64
	suppressed_count      u64
}

fn is_finite_f64(v f64) bool {
	return !math.is_nan(v) && !math.is_inf(v, 0)
}

pub fn (cfg ExactRecallGateConfig) validate() ! {
	if !is_finite_f64(cfg.alpha_short) || cfg.alpha_short <= 0.0 || cfg.alpha_short >= 1.0 {
		return error('exact_recall_gate: alpha_short ${cfg.alpha_short} must be finite in (0, 1)')
	}
	if !is_finite_f64(cfg.alpha_long) || cfg.alpha_long <= 0.0 || cfg.alpha_long >= 1.0 {
		return error('exact_recall_gate: alpha_long ${cfg.alpha_long} must be finite in (0, 1)')
	}
	if cfg.m_short < 1 {
		return error('exact_recall_gate: m_short ${cfg.m_short} must be >= 1')
	}
	if cfg.m_long < cfg.m_short {
		return error('exact_recall_gate: m_long ${cfg.m_long} must be >= m_short ${cfg.m_short}')
	}
	if !is_finite_f64(cfg.u_min) || cfg.u_min < 0.0 || cfg.u_min > 1.0 {
		return error('exact_recall_gate: u_min ${cfg.u_min} must be finite in [0, 1]')
	}
	if !is_finite_f64(cfg.tau_stop) {
		return error('exact_recall_gate: tau_stop ${cfg.tau_stop} must be finite in (0, 1]')
	}
	if cfg.tau_stop <= 0.0 || cfg.tau_stop > 1.0 {
		return error('exact_recall_gate: tau_stop ${cfg.tau_stop} must be finite in (0, 1]')
	}
	if !is_finite_f64(cfg.tau_h) || cfg.tau_h < 0.0 {
		return error('exact_recall_gate: tau_h ${cfg.tau_h} must be finite and >= 0')
	}
	if !is_finite_f64(cfg.delta_max) || cfg.delta_max < 0.0 {
		return error('exact_recall_gate: delta_max ${cfg.delta_max} must be finite and >= 0')
	}
	if cfg.c_max < 1 {
		return error('exact_recall_gate: c_max ${cfg.c_max} must be >= 1')
	}
	if cfg.cooldown_len < 0 {
		return error('exact_recall_gate: cooldown_len ${cfg.cooldown_len} must be >= 0')
	}
}

pub fn (mut st ExactRecallGateState) on_emitted_token(cfg ExactRecallGateConfig, is_stop bool) {
	if is_stop {
		st.cooldown_left = if cfg.cooldown_len > 0 { cfg.cooldown_len } else { 0 }
		st.consecutive_overrides = 0
	}
}

// evaluate runs the single canonical dual-channel eviction-only recall gate.
// Returns allow=false and alpha=0.0 whenever disabled, under full-KV, on invalid
// config/inputs, during stop-guard suppression or cooldown, or past c_max.
pub fn (mut st ExactRecallGateState) evaluate(cfg ExactRecallGateConfig, inp ExactRecallGateInput) ExactRecallGateDecision {
	cfg.validate() or {
		st.consecutive_overrides = 0
		st.suppressed_count++
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'invalid_config'
		}
	}
	if !cfg.enabled {
		st.consecutive_overrides = 0
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'gate_disabled'
		}
	}
	if inp.evicted_tokens == 0 {
		st.consecutive_overrides = 0
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'full_kv_disabled'
		}
	}
	if !is_finite_f64(inp.u_latest) || !is_finite_f64(inp.entropy_h)
		|| !is_finite_f64(inp.logit_margin) || !is_finite_f64(inp.p_stop)
		|| inp.match_len < 0 || inp.cand_id < 0 {
		st.nan_alarm_count++
		st.suppressed_count++
		st.consecutive_overrides = 0
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'non_finite_input'
		}
	}
	if inp.u_latest < 0.0 || inp.u_latest > 1.0 || inp.p_stop < 0.0 || inp.p_stop > 1.0
		|| inp.entropy_h < 0.0 || inp.logit_margin < 0.0 {
		st.nan_alarm_count++
		st.suppressed_count++
		st.consecutive_overrides = 0
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'out_of_domain_input'
		}
	}
	if inp.cand_masked {
		st.consecutive_overrides = 0
		st.suppressed_count++
		if st.cooldown_left > 0 {
			st.cooldown_left--
		}
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'cand_masked'
		}
	}
	if inp.cand_is_stop {
		st.consecutive_overrides = 0
		st.cooldown_left = cfg.cooldown_len
		st.suppressed_count++
		return ExactRecallGateDecision{
			allow:   false
			alpha:   0.0
			channel: .none
			reason:  'cand_is_stop'
		}
	}
	if st.cooldown_left > 0 {
		st.cooldown_left--
		st.consecutive_overrides = 0
		st.suppressed_count++
		return ExactRecallGateDecision{
			allow:         false
			alpha:         0.0
			channel:       .none
			reason:        'cooldown_active'
			stop_guard_ok: false
		}
	}
	stop_guard_ok := inp.p_stop < cfg.tau_stop
	if !stop_guard_ok {
		st.consecutive_overrides = 0
		st.suppressed_count++
		return ExactRecallGateDecision{
			allow:         false
			alpha:         0.0
			channel:       .none
			reason:        'stop_prob_suppressed'
			stop_guard_ok: false
		}
	}
	if st.consecutive_overrides >= cfg.c_max {
		st.consecutive_overrides = 0
		st.cooldown_left = cfg.cooldown_len
		st.suppressed_count++
		return ExactRecallGateDecision{
			allow:         false
			alpha:         0.0
			channel:       .none
			reason:        'c_max_cooldown'
			stop_guard_ok: false
		}
	}
	long_ok := !inp.suppress_verbatim_override && inp.match_len >= cfg.m_long
		&& st.consecutive_overrides < cfg.c_max
	if long_ok {
		st.consecutive_overrides++
		return ExactRecallGateDecision{
			allow:         true
			alpha:         cfg.alpha_long
			channel:       .long_verbatim
			reason:        'long_channel_allow'
			stop_guard_ok: true
		}
	}
	short_ok := inp.match_len >= cfg.m_short && inp.u_latest >= cfg.u_min
		&& (inp.entropy_h >= cfg.tau_h || inp.logit_margin <= cfg.delta_max)
	if short_ok {
		st.consecutive_overrides++
		return ExactRecallGateDecision{
			allow:         true
			alpha:         cfg.alpha_short
			channel:       .short_uncertain
			reason:        'short_channel_allow'
			stop_guard_ok: true
		}
	}
	st.consecutive_overrides = 0
	return ExactRecallGateDecision{
		allow:         false
		alpha:         0.0
		channel:       .none
		reason:        'below_threshold'
		stop_guard_ok: true
	}
}
