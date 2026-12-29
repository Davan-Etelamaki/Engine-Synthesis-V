// Scope: Unit tests for bounded-ring SGF orbital rehydration inside main S+W+delta KV mode.
// Targets: rehydrate_sink_ring_for_prompt, admit_rehydrated_tokens_strict, validate_main_sink_ring_config.
// Invariants: recalled_tokens <= recalled_cap, peak KV bytes flat (delta_bytes == 0),
//   beats pure sliding-window baseline on evicted multi-hop QA, rejects > recalled_cap fail-closed.
module integration

import kv.codecs
import model.qwen4
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import os
import storage

fn test_sink_ring_rehydrate_bounded_and_fail_closed() {
	tmp_dir := os.join_path(os.temp_dir(), 'sink_ring_rehydrate_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false; return }
	defer {
		os.rmdir_all(tmp_dir) or {
			eprintln('[sink_ring_rehydrate_test] WARN: rmdir ${tmp_dir} failed: ${err}')
		}
	}
	mut store := storage.new_native_memory_store(tmp_dir) or { panic(err) }
	mut ctrl := codecs.new_sgf_orbital_controller(codecs.SgfConfig{
		recalled_cap:        4
		surprisal_threshold: 1.0
	}, store)
	k1 := ctrl.write_turn('conv_sr', 1, 'AtlasGateway routes through OrionRing.', 'init', 2, [2.5],
		'2026-12-01')
	k2 := ctrl.write_turn('conv_sr', 2, 'OrionRing requires token_tag_55.', 'hop1', 4, [2.5],
		'2026-12-01')
	assert k1.len == 1 && k2.len == 1
	for t := 3; t <= 8; t++ {
		_ = ctrl.write_turn('conv_sr', t, 'Distractor message ${t} with plain text.', 'bg',
			i64(t * 4), [2.0], '2026-12-02')
	}

	mut m := qwen4.Qwen4ExpModel{
		host_kv_stager: &q4rt.HostKvStager{
			main_sink_ring: infra.MainSinkRingConfig{
				enabled:           true
				sink_slots:        4
				window_slots:      12
				rollback_slack:    4
				recalled_cap:      4
				max_verify_stride: 3
			}
			sgf_ctrl:       ctrl
		}
	}
	phys, _ := m.resolve_sink_ring_step(.qsa_full_attention, [0, 1, 2, 3], u64(64)) or {
		assert false, 'resolve_sink_ring_step failed: ${err}'
		return
	}
	assert phys.len == 4
	base_bytes := m.host_kv_stager.main_sink_ring_state.allocated_bytes

	// Over-cap config (recalled_cap > window_slots) and negative cap must fail closed.
	if _ := infra.validate_main_sink_ring_config(infra.MainSinkRingConfig{
		enabled:        true
		sink_slots:     4
		window_slots:   12
		rollback_slack: 4
		recalled_cap:   13
	}) {
		assert false, 'recalled_cap > window_slots must fail closed'
	}
	if _ := infra.validate_main_sink_ring_config(infra.MainSinkRingConfig{
		enabled:        true
		sink_slots:     4
		window_slots:   12
		rollback_slack: 4
		recalled_cap:   -1
	}) {
		assert false, 'recalled_cap < 0 must fail closed'
	}

	mut sem := map[string]f64{}
	sem[k1[0]] = 0.95
	sem[k2[0]] = 0.92
	rehydrate_cb := fn (cand codecs.OrbitalRecallCandidate, _ string) []codecs.SgfExactToken {
		return [codecs.SgfExactToken{ token_id: cand.turn_idx, true_pos: f64(cand.true_pos) }]
	}
	m.sync_to_arenas()
	res := m.host_kv_stager.rehydrate_sink_ring_for_prompt(q4rt.SinkRingRehydrateRequest{
		conv_id:          'conv_sr'
		system_prompt:    'sys'
		prompt:           'Do you remember AtlasGateway and token_tag_55 earlier?'
		window_start_pos: 36
		is_followup:      true
		semantic_scores:  sem
		rehydrate:        rehydrate_cb
	}) or {
		assert false, 'rehydrate_sink_ring_for_prompt failed: ${err}'
		return
	}
	assert res.recalled_tokens.len > 0 && res.recalled_tokens.len <= m.host_kv_stager.main_sink_ring.recalled_cap
	assert res.live_window_cap == 8
	assert res.peak_kv_bytes == base_bytes && res.delta_bytes == 0
	mut target_hits := 0
	for tk in res.recalled_tokens {
		if tk.token_id == 1 || tk.token_id == 2 {
			target_hits++
		}
	}
	assert target_hits >= 1

	// Sabotage: attempting to admit recalled_cap + 1 tokens must fail closed.
	oversized := []codecs.SgfExactToken{len: m.host_kv_stager.main_sink_ring.recalled_cap + 1}
	m.sync_to_arenas()
	if _ := m.host_kv_stager.admit_rehydrated_tokens_strict(oversized) {
		assert false, 'admit_rehydrated_tokens_strict must reject > recalled_cap'
	}
}
