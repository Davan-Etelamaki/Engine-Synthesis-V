// Scope: Truth-table and sabotage tests for the opt-in eviction-only
// dual-channel exact recall gate (default OFF under full-KV, fail-closed on
// invalid config, NaN/Inf, stop/EOS boundaries, cooldown decay, and c_max cap).
module methods

import math

fn verify_recall_contract(cfg ExactRecallGateConfig, inp ExactRecallGateInput, dec ExactRecallGateDecision) ! {
	if dec.allow {
		if !cfg.enabled {
			return error('contract violation: allowed while gate disabled')
		}
		if inp.evicted_tokens == 0 {
			return error('contract violation: allowed under full-KV (evicted_tokens == 0)')
		}
		if inp.p_stop >= cfg.tau_stop {
			return error('contract violation: allowed with p_stop=${inp.p_stop} >= tau_stop=${cfg.tau_stop}')
		}
		if inp.cand_masked || inp.cand_is_stop {
			return error('contract violation: allowed masked or stop candidate')
		}
		if dec.alpha <= 0.0 || dec.alpha >= 1.0 {
			return error('contract violation: invalid alpha=${dec.alpha}')
		}
	}
}

fn enabled_cfg() ExactRecallGateConfig {
	return ExactRecallGateConfig{
		enabled: true
	}
}

fn base_evicted_input() ExactRecallGateInput {
	return ExactRecallGateInput{
		evicted_tokens: 256
		match_len:      4
		u_latest:       0.85
		entropy_h:      1.0
		logit_margin:   1.2
		p_stop:         0.05
		cand_id:        42
	}
}

fn test_exact_recall_gate_truth_table() {
	cfg := enabled_cfg()
	mut st := ExactRecallGateState{}

	// 1. Default config is disabled.
	d_off := st.evaluate(ExactRecallGateConfig{}, base_evicted_input())
	assert !d_off.allow && d_off.alpha == 0.0 && d_off.reason == 'gate_disabled'
	assert d_off.channel == .none

	// 2. Full-KV (evicted_tokens == 0) is strictly disabled even when enabled=true and match_len huge.
	full_kv_inp := ExactRecallGateInput{
		...base_evicted_input()
		evicted_tokens: 0
		match_len:      64
		entropy_h:      5.0
		logit_margin:   0.01
	}
	d_full := st.evaluate(cfg, full_kv_inp)
	assert !d_full.allow && d_full.alpha == 0.0 && d_full.reason == 'full_kv_disabled'

	// 3. Evicted-KV below entropy/margin thresholds stays off.
	d_low := st.evaluate(cfg, base_evicted_input())
	assert !d_low.allow && d_low.alpha == 0.0 && d_low.reason == 'below_threshold'

	// 4. Short channel via high entropy (entropy_h >= tau_h).
	short_h := ExactRecallGateInput{
		...base_evicted_input()
		entropy_h: 1.80
	}
	d_sh := st.evaluate(cfg, short_h)
	assert d_sh.allow && d_sh.alpha == cfg.alpha_short && d_sh.channel == .short_uncertain
	assert d_sh.stop_guard_ok && st.consecutive_overrides == 1
	verify_recall_contract(cfg, short_h, d_sh) or { panic(err) }

	// 5. Short channel via small logit margin (logit_margin <= delta_max).
	short_m := ExactRecallGateInput{
		...base_evicted_input()
		logit_margin: 0.65
	}
	d_sm := st.evaluate(cfg, short_m)
	assert d_sm.allow && d_sm.alpha == cfg.alpha_short && d_sm.channel == .short_uncertain
	assert st.consecutive_overrides == 2
	verify_recall_contract(cfg, short_m, d_sm) or { panic(err) }

	// 6. Long channel supersedes short when both qualify.
	long_inp := ExactRecallGateInput{
		...base_evicted_input()
		match_len:    8
		entropy_h:    2.5
		logit_margin: 0.1
	}
	d_long := st.evaluate(cfg, long_inp)
	assert d_long.allow && d_long.alpha == cfg.alpha_long && d_long.channel == .long_verbatim
	assert st.consecutive_overrides == 3
	verify_recall_contract(cfg, long_inp, d_long) or { panic(err) }

	// 7. suppress_verbatim_override blocks unconditional long bypass (low uncertainty -> denied; high uncertainty -> short).
	sup_low := ExactRecallGateInput{
		...base_evicted_input()
		match_len:                  12
		suppress_verbatim_override: true
	}
	d_sup_low := st.evaluate(cfg, sup_low)
	assert !d_sup_low.allow && d_sup_low.alpha == 0.0 && d_sup_low.reason == 'below_threshold'
	assert st.consecutive_overrides == 0

	sup_hi := ExactRecallGateInput{
		...sup_low
		entropy_h: 2.0
	}
	d_sup_hi := st.evaluate(cfg, sup_hi)
	assert d_sup_hi.allow && d_sup_hi.alpha == cfg.alpha_short && d_sup_hi.channel == .short_uncertain

	// 8. p_stop >= 0.85 suppresses both channels and resets streak.
	stop_p_inp := ExactRecallGateInput{
		...long_inp
		p_stop: 0.85
	}
	d_sp := st.evaluate(cfg, stop_p_inp)
	assert !d_sp.allow && d_sp.alpha == 0.0 && d_sp.reason == 'stop_prob_suppressed'
	assert !d_sp.stop_guard_ok && st.consecutive_overrides == 0

	// 9. cand_masked suppresses cleanly and never underflows cooldown_left below 0.
	assert st.cooldown_left == 0
	d_mask := st.evaluate(cfg, ExactRecallGateInput{
		...long_inp
		cand_masked: true
	})
	assert !d_mask.allow && d_mask.alpha == 0.0 && d_mask.reason == 'cand_masked'
	assert st.cooldown_left == 0

	// 10. cand_is_stop suppresses AND triggers cooldown decay over cooldown_len steps.
	d_stop := st.evaluate(cfg, ExactRecallGateInput{
		...long_inp
		cand_is_stop: true
	})
	assert !d_stop.allow && d_stop.reason == 'cand_is_stop' && st.cooldown_left == cfg.cooldown_len
	for step := 0; step < cfg.cooldown_len; step++ {
		dc := st.evaluate(cfg, long_inp)
		assert !dc.allow && dc.alpha == 0.0 && dc.reason == 'cooldown_active'
		assert st.cooldown_left == cfg.cooldown_len - 1 - step
	}
	d_after_cd := st.evaluate(cfg, long_inp)
	assert d_after_cd.allow && d_after_cd.alpha == cfg.alpha_long

	// 11. on_emitted_token(true) re-triggers cooldown; on_emitted_token(false) leaves it alone.
	st.on_emitted_token(cfg, false)
	assert st.cooldown_left == 0
	st.on_emitted_token(cfg, true)
	assert st.cooldown_left == cfg.cooldown_len && st.consecutive_overrides == 0
}

fn test_exact_recall_gate_c_max_invalid_config_nan_and_sabotage() {
	cfg := enabled_cfg()
	long_inp := ExactRecallGateInput{
		...base_evicted_input()
		match_len: 10
	}
	mut st := ExactRecallGateState{}
	for i := 0; i < cfg.c_max; i++ {
		d := st.evaluate(cfg, long_inp)
		assert d.allow && d.alpha == cfg.alpha_long
		assert st.consecutive_overrides == i + 1
	}
	// Step c_max + 1 triggers c_max_cooldown and resets streak.
	d_cap := st.evaluate(cfg, long_inp)
	assert !d_cap.allow && d_cap.alpha == 0.0 && d_cap.reason == 'c_max_cooldown'
	assert st.consecutive_overrides == 0 && st.cooldown_left == cfg.cooldown_len

	// Invalid configs fail closed on validate() and evaluate().
	bad_cfgs := [
		ExactRecallGateConfig{ enabled: true, alpha_short: 0.0 },
		ExactRecallGateConfig{ enabled: true, alpha_short: 1.0 },
		ExactRecallGateConfig{ enabled: true, alpha_long: math.nan() },
		ExactRecallGateConfig{ enabled: true, m_short: 0 },
		ExactRecallGateConfig{ enabled: true, m_short: 6, m_long: 4 },
		ExactRecallGateConfig{ enabled: true, u_min: 1.1 },
		ExactRecallGateConfig{ enabled: true, tau_stop: 0.0 },
		ExactRecallGateConfig{ enabled: true, c_max: 0 },
		ExactRecallGateConfig{ enabled: true, cooldown_len: -1 },
	]
	for bc in bad_cfgs {
		mut v_err := false
		bc.validate() or { v_err = true }
		assert v_err
		mut st_bad := ExactRecallGateState{}
		db := st_bad.evaluate(bc, long_inp)
		assert !db.allow && db.alpha == 0.0 && db.reason == 'invalid_config'
	}

	// NaN / Inf / negative match_len / negative cand_id bump nan_alarm_count and fail closed.
	mut st_nan := ExactRecallGateState{}
	bad_inps := [
		ExactRecallGateInput{ ...long_inp, u_latest: math.nan() },
		ExactRecallGateInput{ ...long_inp, entropy_h: math.inf(1) },
		ExactRecallGateInput{ ...long_inp, logit_margin: math.inf(-1) },
		ExactRecallGateInput{ ...long_inp, p_stop: math.nan() },
		ExactRecallGateInput{ ...long_inp, match_len: -1 },
		ExactRecallGateInput{ ...long_inp, cand_id: -5 },
	]
	for bi in bad_inps {
		prev := st_nan.nan_alarm_count
		dn := st_nan.evaluate(cfg, bi)
		assert !dn.allow && dn.alpha == 0.0 && dn.reason == 'non_finite_input'
		assert st_nan.nan_alarm_count == prev + 1
	}

	// Sabotage negative-control checks: allowing p_stop=0.99 or evicted_tokens==0 MUST fail contract RED.
	mut caught_stop := false
	verify_recall_contract(cfg, ExactRecallGateInput{ ...long_inp, p_stop: 0.99 }, ExactRecallGateDecision{
		allow:   true
		alpha:   cfg.alpha_long
		channel: .long_verbatim
	}) or { caught_stop = err.msg().contains('p_stop') }
	assert caught_stop

	mut caught_full := false
	verify_recall_contract(cfg, ExactRecallGateInput{ ...long_inp, evicted_tokens: 0 }, ExactRecallGateDecision{
		allow:   true
		alpha:   cfg.alpha_long
		channel: .long_verbatim
	}) or { caught_full = err.msg().contains('full-KV') }
	assert caught_full
}
