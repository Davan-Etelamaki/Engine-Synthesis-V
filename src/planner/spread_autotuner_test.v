// Scope: Noise-spread-gated autotuner, interleaved baseline cadence, and atomic journal proofs.
// Targets: SpreadGatedAutotuner, hardware_spec_fingerprint, alternating confirmation, and resume.
// Invariants: baseline interleaved every 2 variants, acceptance requires gain > margin && gain > 2*spread
// plus AB/BA confirmation, atomic .tmp+fsync+rename persistence, and fail-closed fingerprint mismatch.
module planner

import math
import os

fn autotuner_test_hw(sms int, bw_gbs f64) HardwareSpec {
	mut spec := HardwareSpec{
		arch: 'sm_120', device_index: 0, device_name: 'test_gpu'
		cc_major: 12, cc_minor: 0, sms: sms
		smem_per_sm_bytes: 102400, optin_smem_per_block_bytes: 101376
		regs_per_sm: 65536, max_threads_per_sm: 1536, warp_size: 32
		l2_bytes: 98304000, sm_clock_khz: 2600000, mem_clock_khz: 14000000
		mem_bus_width_bits: 512, mem_bw_gbs: bw_gbs, mem_bw_overridden: true
		tc_fp16_flops_per_sm_cycle: 2048.0, tc_fp8_flops_per_sm_cycle: 4096.0
		tc_fp4_flops_per_sm_cycle: 8192.0, has_fp8_tc: true, has_fp4_tc: true
		source: 'test_fixture'
	}
	recompute_peak_tflops(mut spec)
	return spec
}

fn autotuner_temp_dir(tag string) string {
	dir := os.join_path(os.temp_dir(), 'es_autotune_${tag}_${os.getpid()}')
	if os.exists(dir) {
		os.rmdir_all(dir) or {}
	}
	os.mkdir_all(dir) or { panic('mkdir failed: ${err}') }
	return dir
}

fn test_hardware_spec_fingerprint_sensitivity() {
	hw1 := autotuner_test_hw(188, 1792.0)
	hw2 := autotuner_test_hw(188, 1792.0)
	hw_diff_sms := autotuner_test_hw(128, 1792.0)
	hw_diff_bw := autotuner_test_hw(188, 1008.0)

	fp1 := hardware_spec_fingerprint(hw1, 'knobs_v1')
	fp2 := hardware_spec_fingerprint(hw2, 'knobs_v1')
	fp_content := hardware_spec_fingerprint(hw1, 'knobs_v2')
	fp_sms := hardware_spec_fingerprint(hw_diff_sms, 'knobs_v1')
	fp_bw := hardware_spec_fingerprint(hw_diff_bw, 'knobs_v1')

	assert fp1.len == 64
	assert fp1 == fp2
	assert hw1.fingerprint.len == 64
	assert fp1 != fp_content
	assert fp1 != fp_sms
	assert fp1 != fp_bw
}

fn test_interleaved_baseline_every_two_variants_and_spread_gate() {
	hw := autotuner_test_hw(188, 1792.0)
	mut tuner := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           0.10
		interleave_every: 2
		confirm_pairs:    2
		higher_is_better: false
		content_tag:      'spread_gate_test'
	}) or { panic(err) }

	// Baseline oscillates in [10.00, 10.40] => live spread = 0.40, 2*spread = 0.80.
	// - cand0 (9.95): gain ~ 0.25 > margin (0.10), but <= 2*spread (0.80) => REJECTED.
	// - cand1 (9.50): gain ~ 0.70 > margin (0.10), but <= 2*spread (0.80) => REJECTED.
	// - Interleaved baseline fires before cand2 (every 2 variants).
	// - cand2 (8.90): gain ~ 1.30 > margin (0.10) && > 2*spread (0.80), confirmed => ACCEPTED.
	base_seq := [10.00, 10.40, 10.20, 10.10, 10.30, 10.15]
	mut base_idx := 0
	mut base_idx_ref := &base_idx
	measure := fn [base_seq, mut base_idx_ref] (knobs map[string]string) !f64 {
		tile := knobs['tile'] or { 'base' }
		if tile == 'base' {
			v := base_seq[(*base_idx_ref) % base_seq.len]
			unsafe { *base_idx_ref = *base_idx_ref + 1 }
			return v
		}
		return match tile {
			'm32' { 9.95 }
			'm64' { 9.50 }
			'm128' { 8.90 }
			else { 10.20 }
		}
	}

	cands := [
		AutotuneCandidate{ knob_name: 'tile', value: 'm32' },
		AutotuneCandidate{ knob_name: 'tile', value: 'm64' },
		AutotuneCandidate{ knob_name: 'tile', value: 'm128' },
	]
	decisions := tuner.run(cands, measure) or { panic(err) }
	assert decisions.len == 3
	assert !decisions[0].accepted && !decisions[0].confirmed
	assert decisions[0].reason == 'rejected_noise_spread_or_margin_gate'
	assert !decisions[1].accepted && !decisions[1].confirmed
	assert math.abs(decisions[1].spread - 0.40) < 1e-9
	assert decisions[2].accepted && decisions[2].confirmed
	assert decisions[2].reason == 'accepted_after_alternating_confirm'
	assert tuner.accepted_knobs()['tile'] == 'm128'

	// Verify interleaved baseline occurred after 2 variants (2 seed + 1 interleaved before cand2).
	base_samples := tuner.journal.samples.filter(it.kind == 'baseline')
	assert base_samples.len == 3
	confirm_base_samples := tuner.journal.samples.filter(it.kind == 'confirm_base')
	confirm_cand_samples := tuner.journal.samples.filter(it.kind == 'confirm_cand')
	assert confirm_base_samples.len == 2
	assert confirm_cand_samples.len == 2
}

fn test_alternating_confirmation_rejects_one_shot_spike() {
	hw := autotuner_test_hw(188, 1792.0)
	mut tuner := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           0.10
		interleave_every: 2
		confirm_pairs:    2
		higher_is_better: false
		content_tag:      'confirm_spike_test'
	}) or { panic(err) }

	mut spike_calls := 0
	mut spike_ref := &spike_calls
	measure := fn [mut spike_ref] (knobs map[string]string) !f64 {
		mode := knobs['mode'] or { 'base' }
		if mode == 'base' {
			return 10.00
		}
		// First trial looks artificially fast (8.0), but confirmation reverts to 10.05.
		n := unsafe { *spike_ref }
		unsafe { *spike_ref = n + 1 }
		return if n == 0 { 8.00 } else { 10.05 }
	}

	decisions := tuner.run([AutotuneCandidate{ knob_name: 'mode', value: 'flaky' }], measure) or {
		panic(err)
	}
	assert decisions.len == 1
	assert !decisions[0].accepted
	assert !decisions[0].confirmed
	assert decisions[0].reason == 'rejected_failed_alternating_confirm'
	assert 'mode' !in tuner.accepted_knobs()
}

fn test_higher_is_better_throughput_mode() {
	hw := autotuner_test_hw(188, 1792.0)
	mut tuner := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           5.0
		interleave_every: 2
		confirm_pairs:    2
		higher_is_better: true
		content_tag:      'tps_mode'
	}) or { panic(err) }

	measure := fn (knobs map[string]string) !f64 {
		k := knobs['sched'] or { 'base' }
		return match k {
			'slow' { 90.0 }
			'fast' { 125.0 }
			else { 100.0 }
		}
	}
	decisions := tuner.run([
		AutotuneCandidate{ knob_name: 'sched', value: 'slow' },
		AutotuneCandidate{ knob_name: 'sched', value: 'fast' },
	], measure) or { panic(err) }
	assert decisions.len == 2
	assert !decisions[0].accepted
	assert decisions[1].accepted && decisions[1].confirmed
	assert math.abs(decisions[1].gain - 25.0) < 1e-9
	assert tuner.accepted_knobs()['sched'] == 'fast'
}

fn test_atomic_journal_resume_and_fingerprint_mismatch_fail_closed() {
	tmp := autotuner_temp_dir('resume')
	defer { os.rmdir_all(tmp) or {} }
	journal_path := os.join_path(tmp, 'autotune.journal.json')
	hw := autotuner_test_hw(188, 1792.0)

	all_cands := [
		AutotuneCandidate{ knob_name: 'k1', value: 'v1' },
		AutotuneCandidate{ knob_name: 'k2', value: 'v2' },
		AutotuneCandidate{ knob_name: 'k3', value: 'v3' },
	]
	mut calls := 0
	mut calls_ref := &calls
	measure := fn [mut calls_ref] (knobs map[string]string) !f64 {
		unsafe { *calls_ref = *calls_ref + 1 }
		mut lat := 10.0
		if knobs['k1'] or { '' } == 'v1' {
			lat -= 1.0
		}
		if knobs['k2'] or { '' } == 'v2' {
			lat -= 0.01 // below margin
		}
		if knobs['k3'] or { '' } == 'v3' {
			lat -= 1.5
		}
		return lat
	}

	// Phase 1: run first 2 candidates and persist journal atomically.
	mut t1 := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           0.10
		interleave_every: 2
		confirm_pairs:    2
		journal_path:     journal_path
		content_tag:      'resume_v1'
	}) or { panic(err) }
	d1 := t1.run(all_cands[..2], measure) or { panic(err) }
	assert d1.len == 2
	assert d1[0].accepted
	assert !d1[1].accepted
	assert os.is_file(journal_path)
	// Ensure no leftover .tmp files exist after atomic rename.
	entries := os.ls(tmp) or { panic(err) }
	assert !entries.any(it.contains('.tmp.'))

	// Phase 2: resume from journal; first 2 candidates must be skipped without re-measuring.
	calls_before_resume := calls
	mut t2 := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           0.10
		interleave_every: 2
		confirm_pairs:    2
		journal_path:     journal_path
		content_tag:      'resume_v1'
	}) or { panic(err) }
	d2 := t2.run(all_cands, measure) or { panic(err) }
	assert d2.len == 3
	assert d2[2].accepted
	assert t2.accepted_knobs()['k1'] == 'v1'
	assert t2.accepted_knobs()['k3'] == 'v3'
	// Phase 2 should only measure cand3 (1 trial + 2*2 confirm = 5 calls), never re-running k1/k2.
	assert calls - calls_before_resume == 5

	// Phase 3: hardware or content mismatch must fail closed.
	hw_other := autotuner_test_hw(128, 1008.0)
	mut mismatch_failed := false
	_ := new_spread_gated_autotuner(hw_other, SpreadAutotunerConfig{
		margin:       0.10
		journal_path: journal_path
		content_tag:  'resume_v1'
	}) or {
		mismatch_failed = err.msg().contains('fingerprint mismatch')
		SpreadGatedAutotuner{}
	}
	assert mismatch_failed

	mut dir_mismatch_failed := false
	_ := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           0.10
		higher_is_better: true
		journal_path:     journal_path
		content_tag:      'resume_v1'
	}) or {
		dir_mismatch_failed = err.msg().contains('direction mismatch')
		SpreadGatedAutotuner{}
	}
	assert dir_mismatch_failed
}

fn test_fail_closed_invalid_inputs_and_bottleneck_autotune_wiring() {
	hw := autotuner_test_hw(188, 1792.0)
	mut bad_margin := false
	_ := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{ margin: -0.5 }) or {
		bad_margin = true
		SpreadGatedAutotuner{}
	}
	assert bad_margin

	mut tuner := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{ margin: 0.1 }) or {
		panic(err)
	}
	mut bad_nan := false
	_ := tuner.run([AutotuneCandidate{ knob_name: 'x', value: '1' }], fn (_ map[string]string) !f64 {
		return math.nan()
	}) or {
		bad_nan = err.msg().contains('non-finite')
		[]AutotuneDecision{}
	}
	assert bad_nan

	// End-to-end wiring into analyze_bottlenecks(..., 'autotune').
	wp := ModelWeightProfile{
		n_layers: 24, n_gdp_layers: 12, n_dsa_layers: 4, n_moe_layers: 8, n_dense_layers: 4
		hidden_size: 2048, vocab_size: 65536, n_experts: 64, top_k: 4, mtp_depth: 2
		hot_exl3_bytes: 1000000000, hot_mxfp4_bytes: 8000000000, hot_routed_bytes: 8000000000
		lmhead_bytes: 200000000, mtp_bytes: 50000000
		active_exl3_bytes: 1000000000, active_mxfp4_routed_b: 500000000, active_c1_bytes: 1500000000
	}
	an := analyze_bottlenecks(hw, wp, '', '', 'autotune') or { panic(err) }
	assert an.counterfactual != 'baseline'
	assert an.regimes.len >= 12
	assert an.autotune.enabled
	assert an.autotune.fingerprint.len == 64
	assert an.autotune.selected_cf == an.counterfactual
	assert an.autotune.decisions.len == 5
	assert an.autotune.accepted_knobs['cf'] == an.counterfactual
	rep_txt := format_bottleneck_report(an, []ReconciliationRow{})
	assert rep_txt.contains('Spread-Gated Autotune Recommendations')
	assert rep_txt.contains('HW-FP    : ${hw.fingerprint}')
	rep_json := format_bottleneck_json(an, []ReconciliationRow{})
	assert rep_json.contains('"autotune"')
	assert rep_json.contains('"selected_cf"')
}

fn test_baseline_spread_direct() {
	hw := autotuner_test_hw(188, 1792.0)
	mut tuner := new_spread_gated_autotuner(hw, SpreadAutotunerConfig{
		margin:           0.10
		interleave_every: 2
		confirm_pairs:    2
		content_tag:      'baseline_spread_direct'
	}) or { panic(err) }

	// Fewer than 2 baseline samples yields 0.0 spread.
	assert tuner.baseline_spread() == 0.0
	tuner.journal.baseline_samples << 10.40
	assert tuner.baseline_spread() == 0.0

	// Multiple samples spanning both lower and higher extrema yield max - min.
	tuner.journal.baseline_samples << 10.00
	tuner.journal.baseline_samples << 10.25
	tuner.journal.baseline_samples << 10.65
	tuner.journal.baseline_samples << 10.10
	assert math.abs(tuner.baseline_spread() - 0.65) < 1e-12

	// Constant samples yield 0.0 spread.
	tuner.journal.baseline_samples = [8.5, 8.5, 8.5]
	assert tuner.baseline_spread() == 0.0
}
