// Scope: Homogeneous batch sampler detection, fast-path guards, chunked history packing, and tree GDN commit selection.
// Targets: row_samplers_are_homogeneous, pack_row_sampler_histories, pack_history_with_draft_prefix, fast-path guards, select_tree_gdn_commit_mode.
// Invariants: row_samplers bypass fast paths, chunked history matches unchunked per-row draft prefixes, tree GDN never silently no-ops.
module integration

import draft.control
import math
import model.qwen4
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn test_row_samplers_are_homogeneous_invariants() {
	assert !qwen4.row_samplers_are_homogeneous([]infra.RowSamplerSpec{})
	base := infra.RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		min_p: 0.0
		rep_penalty: 1.0
		freq_penalty: 0.0
		pres_penalty: 1.5
		history_tokens: [u32(10), 20]
		rng_seed: 101
	}
	same_diff_hist := infra.RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		min_p: 0.0
		rep_penalty: 1.0
		freq_penalty: 0.0
		pres_penalty: 1.5
		history_tokens: [u32(30), 40, 50]
		rng_seed: 101
	}
	assert qwen4.row_samplers_are_homogeneous([base, same_diff_hist])
	assert !qwen4.can_use_batch_homog_sampler([base, same_diff_hist])

	diff_seed := infra.RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		min_p: 0.0
		rep_penalty: 1.0
		freq_penalty: 0.0
		pres_penalty: 1.5
		history_tokens: [u32(30), 40, 50]
		rng_seed: 202
	}
	assert !qwen4.row_samplers_are_homogeneous([base, diff_seed])
	assert !qwen4.can_use_batch_homog_sampler([base, diff_seed])

	unseeded_a := infra.RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		rng_seed: 0
	}
	unseeded_b := infra.RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		rng_seed: 0
	}
	assert !qwen4.can_use_batch_homog_sampler([unseeded_a, unseeded_b])

	greedy_a := infra.RowSamplerSpec{
		temperature: 0.0
		rng_seed: 101
	}
	greedy_b := infra.RowSamplerSpec{
		temperature: 0.0
		rng_seed: 101
	}
	assert qwen4.can_use_batch_homog_sampler([greedy_a, greedy_b])

	diff_temp := infra.RowSamplerSpec{
		temperature: 0.7
		top_k: 20
		top_p: 0.95
		pres_penalty: 1.5
	}
	assert !qwen4.row_samplers_are_homogeneous([base, diff_temp])

	diff_pres := infra.RowSamplerSpec{
		temperature: 1.0
		top_k: 20
		top_p: 0.95
		pres_penalty: 0.5
	}
	assert !qwen4.row_samplers_are_homogeneous([base, diff_pres])
}

fn test_pack_row_sampler_histories_layout_and_zero_alloc_reuse() {
	mut h_buf := []i32{}
	mut l_buf := []i32{}
	rows := [
		infra.RowSamplerSpec{
			history_tokens: [u32(11), 22]
			gen_history_tokens: [u32(99)]
		},
		infra.RowSamplerSpec{
			history_tokens: [u32(33), 44, 55, 66]
			gen_history_tokens: [u32(88), 77]
		},
		infra.RowSamplerSpec{
			history_tokens: []u32{}
			gen_history_tokens: []u32{}
		},
	]
	stride := qwen4.pack_row_sampler_histories(rows, false, mut h_buf, mut l_buf)
	assert stride == 4
	assert l_buf[0] == 2
	assert l_buf[1] == 4
	assert l_buf[2] == 0
	assert h_buf[0] == 11 && h_buf[1] == 22
	assert h_buf[4] == 33 && h_buf[5] == 44 && h_buf[6] == 55 && h_buf[7] == 66

	// Reuse same backing buffer without reallocating when packing smaller gen histories
	ptr_before := h_buf.data
	gen_stride := qwen4.pack_row_sampler_histories(rows, true, mut h_buf, mut l_buf)
	assert gen_stride == 2
	assert h_buf.data == ptr_before
	assert l_buf[0] == 1 && h_buf[0] == 99
	assert l_buf[1] == 2 && h_buf[2] == 88 && h_buf[3] == 77
	assert l_buf[2] == 0
}

fn test_fastpath_guards_reject_row_samplers() {
	assert qwen4.can_use_screen_greedy_fastpath(false, 2, 2, 0.0, false, 0, 0, false, 0, 0, 0, true,
		true, 6, true)
	assert !qwen4.can_use_screen_greedy_fastpath(false, 2, 2, 0.0, false, 0, 0, false, 2, 0, 0, true,
		true, 6, true)

	assert qwen4.can_use_raw_f16_sample_fastpath(false, 1, 1, 1, 0.7, 16, 0.0, false, 0, 0, false, 0,
		0, 0, true)
	assert !qwen4.can_use_raw_f16_sample_fastpath(false, 1, 1, 1, 0.7, 16, 0.0, false, 0, 0, false, 1,
		0, 0, true)
}

fn test_pack_history_chunked_vs_unchunked_parity() {
	hist := [u32(10), 20, 30]
	draft_ids := [i32(100), 101, 102, 103]
	sample_rows := draft_ids.len + 1
	mut h_full := []i32{}
	mut l_full := []i32{}
	s_full := qwen4.pack_history_with_draft_prefix(hist, draft_ids, true, 0, sample_rows, mut h_full, mut l_full)
	assert s_full == 7

	mut h_c0 := []i32{}
	mut l_c0 := []i32{}
	s_c0 := qwen4.pack_history_with_draft_prefix(hist, draft_ids, true, 0, 2, mut h_c0, mut l_c0)
	assert s_c0 == 4

	mut h_c1 := []i32{}
	mut l_c1 := []i32{}
	s_c1 := qwen4.pack_history_with_draft_prefix(hist, draft_ids, true, 2, 3, mut h_c1, mut l_c1)
	assert s_c1 == 7

	for r := 0; r < 2; r++ {
		assert l_c0[r] == l_full[r]
		for k := 0; k < int(l_full[r]); k++ {
			assert h_c0[r * s_c0 + k] == h_full[r * s_full + k]
		}
	}
	for r := 0; r < 3; r++ {
		gr := r + 2
		assert l_c1[r] == l_full[gr]
		for k := 0; k < int(l_full[gr]); k++ {
			assert h_c1[r * s_c1 + k] == h_full[gr * s_full + k]
		}
	}
}

fn test_tree_gdn_commit_mode_fail_closed() {
	assert q4rt.select_tree_gdn_commit_mode(0, 3, false, false, false, [i32(0), 1, 2]) == .none
	assert q4rt.select_tree_gdn_commit_mode(4, 0, false, false, false, []i32{}) == .none
	assert q4rt.select_tree_gdn_commit_mode(4, 3, true, false, false, [i32(0), 2, 4]) == .proj_keep
	assert q4rt.select_tree_gdn_commit_mode(4, 3, false, true, false, [i32(0), 1, 2]) == .deltalog
	assert q4rt.select_tree_gdn_commit_mode(4, 3, false, false, true, [i32(0), 1, 2]) == .verify_ckpt_linear
	assert q4rt.select_tree_gdn_commit_mode(4, 3, false, false, true, [i32(0), 2, 3]) == .unsupported_fail
	assert q4rt.select_tree_gdn_commit_mode(4, 3, false, false, false, [i32(0), 1, 2]) == .unsupported_fail
	assert q4rt.select_tree_gdn_commit_mode(4, infra.gdn_max_verify_steps + 1, false, false, true, [
		i32(0),
		1,
		2,
		3,
		4,
		5,
		6,
		7,
		8,
		9,
		10,
		11,
		12,
		13,
		14,
		15,
		16,
	]) == .unsupported_fail
}

struct TieSeqSpy {
mut:
	calls     int
	seen_step int = -1
	seen_row  int = -1
}

fn test_logit_tie_margin_guard_positive_and_nonfinite() {
	eps := control.default_low_prec_tie_eps
	near_tie := control.compute_logit_tie_margin([f32(10.00), 9.92, 1.0], true, eps)
	assert near_tie.top1_idx == 0 && near_tie.top2_idx == 1
	assert !near_tie.is_nonfinite
	assert near_tie.delta > 0.07 && near_tie.delta < 0.09
	assert near_tie.needs_fallback

	clear := control.compute_logit_tie_margin([f32(10.00), 8.00, 1.0], true, eps)
	assert clear.top1_idx == 0 && clear.top2_idx == 1
	assert !clear.is_nonfinite
	assert math.abs(f64(clear.delta) - 2.0) < 1e-6
	assert !clear.needs_fallback

	exact_tie := control.compute_logit_tie_margin([f32(5.0), 5.0, 1.0], true, eps)
	assert exact_tie.delta == 0.0 && !exact_tie.is_nonfinite && exact_tie.needs_fallback

	// Non-finite logits (NaN, +Inf, -Inf) and invalid tie_eps must fail closed.
	nan_chk := control.compute_logit_tie_margin([f32(10.0), f32(math.nan()), 1.0], true, eps)
	assert nan_chk.is_nonfinite && nan_chk.needs_fallback
	pinf_chk := control.compute_logit_tie_margin([f32(math.inf(1)), 1.0, 0.0], true, eps)
	assert pinf_chk.is_nonfinite && pinf_chk.needs_fallback
	ninf_chk := control.compute_logit_tie_margin([f32(10.0), f32(math.inf(-1)), 1.0], true, eps)
	assert ninf_chk.is_nonfinite && ninf_chk.needs_fallback
	bad_eps := control.compute_logit_tie_margin([f32(10.0), 8.0, 1.0], true, f32(math.nan()))
	assert bad_eps.is_nonfinite && bad_eps.needs_fallback

	// Huge finite spread must not overflow delta into a false non-finite fallback.
	huge := control.compute_logit_tie_margin([f32(3.0e38), f32(-3.0e38)], true, eps)
	assert !huge.is_nonfinite && !huge.needs_fallback

	// Multi-row parallel greedy verify vs sequential rows=1 oracle.
	mut sc := control.new_spec_controller(4, true, false)
	sc.tie_guard_enabled = true
	sc.tie_eps = eps
	oracle_seq := [i32(11), 99, 77]
	mut spy := &TieSeqSpy{}

	// Case A: all rows clear (delta=2.0 >= 0.15) -> no fallback.
	clear_logits := [
		f32(10.0), 8.0, 1.0,
		f32(9.0), 7.0, 0.5,
		f32(8.0), 6.0, 0.2,
	]
	ra := sc.verify_greedy_tie_chain(clear_logits, 3, [i32(0), 1, 2], [u32(11), 22], u32(33),
		fn [mut spy, oracle_seq] (step int, row int) !i32 {
		spy.calls++
		spy.seen_step = step
		spy.seen_row = row
		return oracle_seq[row]
	}) or {
		assert false, 'unexpected clear error: ${err}'
		return
	}
	assert !ra.fell_back && spy.calls == 0 && sc.tie_fallbacks == 0 && sc.tie_nonfinite_fallbacks == 0
	assert ra.path == [i32(0), 1, 2] && ra.accepted == [u32(11), 22] && ra.bonus == u32(33)

	// Case B: row 1 near-tie (delta=0.08 < 0.15) -> stop at step 1, emit sequential oracle token.
	near_logits := [
		f32(10.0), 8.0, 1.0,
		f32(10.00), 9.92, 1.0,
		f32(8.0), 6.0, 0.2,
	]
	rb := sc.verify_greedy_tie_chain(near_logits, 3, [i32(0), 1, 2], [u32(11), 22], u32(33),
		fn [mut spy, oracle_seq] (step int, row int) !i32 {
		spy.calls++
		spy.seen_step = step
		spy.seen_row = row
		return oracle_seq[row]
	}) or {
		assert false, 'unexpected near-tie error: ${err}'
		return
	}
	assert rb.fell_back && rb.stopped_step == 1 && rb.stopped_row == 1
	assert spy.calls == 1 && spy.seen_step == 1 && spy.seen_row == 1
	assert sc.tie_fallbacks == 1 && sc.tie_nonfinite_fallbacks == 0
	assert rb.path == [i32(0), 1] && rb.accepted == [u32(11)] && rb.bonus == u32(oracle_seq[1])

	// Case C: row 2 NaN -> stop at step 2, increment both tie_fallbacks and tie_nonfinite_fallbacks.
	nan_logits := [
		f32(10.0), 8.0, 1.0,
		f32(9.0), 7.0, 0.5,
		f32(8.0), f32(math.nan()), 0.2,
	]
	rc := sc.verify_greedy_tie_chain(nan_logits, 3, [i32(0), 1, 2], [u32(11), 22], u32(33),
		fn [mut spy, oracle_seq] (step int, row int) !i32 {
		spy.calls++
		spy.seen_step = step
		spy.seen_row = row
		return oracle_seq[row]
	}) or {
		assert false, 'unexpected nan error: ${err}'
		return
	}
	assert rc.fell_back && rc.stopped_step == 2 && rc.stopped_row == 2 && rc.check.is_nonfinite
	assert spy.calls == 2 && sc.tie_fallbacks == 2 && sc.tie_nonfinite_fallbacks == 1
	assert rc.path == [i32(0), 1, 2] && rc.accepted == [u32(11), 22]
	assert rc.bonus == u32(oracle_seq[2])

	// Case D: missing candidate_logits while tie_guard armed -> fail closed at step 0.
	rd := sc.verify_greedy_tie_chain([]f32{}, 3, [i32(0), 1, 2], [u32(11), 22], u32(33),
		fn [mut spy, oracle_seq] (step int, row int) !i32 {
		spy.calls++
		spy.seen_step = step
		spy.seen_row = row
		return oracle_seq[row]
	}) or {
		assert false, 'unexpected empty-logits error: ${err}'
		return
	}
	assert rd.fell_back && rd.stopped_step == 0 && rd.check.is_nonfinite
	assert spy.calls == 3 && sc.tie_fallbacks == 3 && sc.tie_nonfinite_fallbacks == 2
	assert rd.path == [i32(0)] && rd.accepted.len == 0 && rd.bonus == u32(oracle_seq[0])
}

fn test_logit_tie_margin_guard_sabotage_and_negative_control() {
	// Negative control 1: tie_eps = 0.0 skips near-tie trigger.
	mut sc_zero := control.new_spec_controller(4, true, false)
	sc_zero.tie_guard_enabled = true
	sc_zero.tie_eps = 0.0
	near_row := [f32(10.00), 9.92, 1.0]
	chk_zero := control.compute_logit_tie_margin(near_row, true, 0.0)
	assert !chk_zero.needs_fallback && !chk_zero.is_nonfinite
	mut spy := &TieSeqSpy{}
	rz := sc_zero.verify_greedy_tie_chain(near_row, 3, [i32(0)], []u32{}, u32(5),
		fn [mut spy] (step int, row int) !i32 {
		spy.calls++
		return i32(42)
	}) or {
		assert false, 'unexpected zero-eps error: ${err}'
		return
	}
	assert !rz.fell_back && spy.calls == 0 && sc_zero.tie_fallbacks == 0 && rz.bonus == u32(5)

	// Negative control 2: tie_guard_enabled = false leaves finite FP32 greedy untouched.
	chk_off := control.compute_logit_tie_margin(near_row, false, control.default_low_prec_tie_eps)
	assert !chk_off.needs_fallback && !chk_off.is_nonfinite
	// Non-finite still fails closed even when guard disabled and tie_eps = 0.0.
	chk_off_nan := control.compute_logit_tie_margin([f32(1.0), f32(math.nan())], false, 0.0)
	assert chk_off_nan.is_nonfinite && chk_off_nan.needs_fallback

	// Exact binary boundary proves strict `<` comparator (delta == tie_eps does not trigger).
	chk_eq := control.compute_logit_tie_margin([f32(10.25), 10.0], true, f32(0.25))
	assert !chk_eq.needs_fallback

	// Inverted comparator sabotage check: flipping `<` to `>` contradicts real guard verdict.
	eps := control.default_low_prec_tie_eps
	chk_near := control.compute_logit_tie_margin(near_row, true, eps)
	chk_clear := control.compute_logit_tie_margin([f32(10.0), 8.0, 1.0], true, eps)
	inverted_near := chk_near.delta > eps
	inverted_clear := chk_clear.delta < eps
	assert inverted_near != chk_near.needs_fallback
	assert !inverted_clear && chk_clear.delta >= eps && !chk_clear.needs_fallback
}

fn test_verify_dflash_tree_step_with_tie_guard_rejects_disabled_or_short_draft() {
	mut sc := control.new_spec_controller(4, true, false)
	sc.tie_guard_enabled = true
	sc.tie_eps = control.default_low_prec_tie_eps

	mut a_off := &q4rt.Qwen4Arenas{}
	mut m_off := qwen4.Qwen4ExpModel{
		arenas:    a_off
		slot_bank: &q4rt.Qwen4SlotBank{
			arenas: a_off
		}
	}
	m_off.cfg.spec_tree_enabled = false
	m_off.sync_to_arenas()
	acc_off, bonus_off, path_off := m_off.slot_bank.verify_dflash_tree_step_with_tie_guard(0, u32(1),
		[u32(2), 3], [i32(0), 1], 0, [i32(0)], true, mut sc) or {
		assert false, 'disabled spec_tree must return empty slices, not error: ${err}'
		return
	}
	m_off.sync_from_arenas()
	assert acc_off.len == 0 && bonus_off == 0 && path_off.len == 0
	assert sc.tie_fallbacks == 0 && sc.tie_nonfinite_fallbacks == 0

	mut a_on := &q4rt.Qwen4Arenas{}
	mut m_on := qwen4.Qwen4ExpModel{
		arenas:    a_on
		slot_bank: &q4rt.Qwen4SlotBank{
			arenas: a_on
		}
	}
	m_on.cfg.spec_tree_enabled = true
	m_on.sync_to_arenas()
	acc_short, bonus_short, path_short := m_on.slot_bank.verify_dflash_tree_step_with_tie_guard(0, u32(1),
		[u32(2)], [i32(0)], 0, [i32(0)], true, mut sc) or {
		assert false, 'short draft (< 2) must return empty slices, not error: ${err}'
		return
	}
	m_on.sync_from_arenas()
	assert acc_short.len == 0 && bonus_short == 0 && path_short.len == 0
	assert sc.tie_fallbacks == 0 && sc.tie_nonfinite_fallbacks == 0
}

fn test_needle_position_sampler_packing_and_seed_invariance() {
	needle_prompt := [u32(42), 77, 13, 99, 251]
	needle_gen := [u32(251), 88]
	needle_greedy := infra.RowSamplerSpec{
		temperature:        0.0
		top_k:              0
		top_p:              1.0
		rep_penalty:        1.0
		history_tokens:     needle_prompt
		gen_history_tokens: needle_gen
		rng_seed:           777
	}
	needle_stoch := infra.RowSamplerSpec{
		...needle_greedy
		temperature: 0.7
	}
	mut h_solo := []i32{}
	mut l_solo := []i32{}
	solo_stride := qwen4.pack_row_sampler_histories([needle_greedy], false, mut h_solo, mut l_solo)
	assert solo_stride == needle_prompt.len

	for bsz in [2, 4, 8] {
		for needle_pos in 0 .. bsz {
			mut greedy_rows := []infra.RowSamplerSpec{cap: bsz}
			mut stoch_rows := []infra.RowSamplerSpec{cap: bsz}
			for i in 0 .. bsz {
				if i == needle_pos {
					greedy_rows << needle_greedy
					stoch_rows << needle_stoch
				} else {
					flen := 1 + ((i * 3 + bsz) % 9)
					mut fhist := []u32{len: flen}
					for k in 0 .. flen {
						fhist[k] = u32(1000 + i * 31 + k)
					}
					greedy_rows << infra.RowSamplerSpec{
						temperature:        0.0
						top_k:              0
						top_p:              1.0
						rep_penalty:        1.0
						history_tokens:     fhist
						gen_history_tokens: [u32(2000 + i)]
						rng_seed:           777
					}
					stoch_rows << infra.RowSamplerSpec{
						temperature:        0.7
						top_k:              0
						top_p:              1.0
						rep_penalty:        1.0
						history_tokens:     fhist
						gen_history_tokens: [u32(2000 + i)]
						rng_seed:           777
					}
				}
			}
			// Stochastic batches MUST bypass single-launch row-index-XOR seed fast path at every needle_pos.
			assert !qwen4.can_use_batch_homog_sampler(stoch_rows), 'bsz=${bsz} needle_pos=${needle_pos} stochastic batch must stay per-row'
			// Identical greedy batches remain eligible regardless of needle_pos.
			assert qwen4.can_use_batch_homog_sampler(greedy_rows), 'bsz=${bsz} needle_pos=${needle_pos} greedy batch should stay eligible'

			mut h_batch := []i32{}
			mut l_batch := []i32{}
			stride := qwen4.pack_row_sampler_histories(greedy_rows, false, mut h_batch, mut l_batch)
			assert l_batch[needle_pos] == l_solo[0]
			for k in 0 .. int(l_solo[0]) {
				assert h_batch[needle_pos * stride + k] == h_solo[k], 'bsz=${bsz} needle_pos=${needle_pos} k=${k} history drift'
			}
			mut hg_batch := []i32{}
			mut lg_batch := []i32{}
			gstride := qwen4.pack_row_sampler_histories(greedy_rows, true, mut hg_batch, mut lg_batch)
			assert lg_batch[needle_pos] == i32(needle_gen.len)
			for k in 0 .. needle_gen.len {
				assert hg_batch[needle_pos * gstride + k] == i32(needle_gen[k])
			}
		}
	}
}
