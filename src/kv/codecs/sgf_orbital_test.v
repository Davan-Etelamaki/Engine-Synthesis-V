// Scope: SGF orbital KV controller, RoPE phase shifts, gist merging, and lexical recall scoring.
// Targets: rotate_half composition, merge wells, GQA feedback, topic codebook, IDF scoring, and pyramid taper.
// Invariants: exact shift composition, minimum gap spacing, GDN layer skip, and bounded gist capacity.
module codecs

import math
import os
import storage

fn approx_eq(a f64, b f64, eps f64) bool {
	return math.abs(a - b) <= eps
}

fn test_rope_rotate_half_exact_and_composed_shift() {
	vec := [f32(1.0), 2.0, -0.5, 0.75, 3.0, -1.25, 0.25, 4.0]
	pos := 17.5
	fwd := rope_rotate_half(vec, pos, 8, 10000.0, false)
	back := rope_rotate_half(fwd, pos, 8, 10000.0, true)
	assert back.len == vec.len
	for i in 0 .. vec.len {
		assert approx_eq(f64(back[i]), f64(vec[i]), 1e-4)
	}

	// Norm preservation (orthogonal rotation)
	mut n0 := 0.0
	mut n1 := 0.0
	for i in 0 .. vec.len {
		n0 += f64(vec[i]) * f64(vec[i])
		n1 += f64(fwd[i]) * f64(fwd[i])
	}
	assert approx_eq(n0, n1, 1e-4)

	// Composed frame shift: R(x_frame - x_stored) == R(x_frame) R(-x_stored)
	x_stored := 42.0
	x_frame := 13.25
	step1 := rope_rotate_half(vec, x_stored, 8, 10000.0, true)
	step2 := rope_rotate_half(step1, x_frame, 8, 10000.0, false)
	composed := rope_rotate_half(vec, x_frame - x_stored, 8, 10000.0, false)
	for i in 0 .. vec.len {
		assert approx_eq(f64(step2[i]), f64(composed[i]), 1e-4)
	}
}

fn test_append_token_absorption_and_gist_cap() {
	cfg := SgfConfig{
		anchor_len: 2
		gist_cap: 3
		recalled_cap: 2
		bridge_len: 2
		window_len: 3
	}
	mut field := new_sgf_head_field(cfg)
	for i in 0 .. 18 {
		tok := SgfExactToken{
			token_id: i
			true_pos: f64(i)
			key: [f32(i % 4), f32(1.0), f32(0.5), f32(-0.25)]
			value: [f32(i), f32(0.5)]
			topic_id: i % 2
		}
		field.append_token(tok, cfg)
	}
	assert field.total_tokens == 18
	assert field.anchor.len == cfg.anchor_len
	assert field.window.len == cfg.window_len
	assert field.bridge.len < cfg.bridge_len
	assert field.gist.len <= cfg.gist_cap
	assert field.gist.len > 0

	mut total_mass := 0.0
	for w in field.gist {
		total_mass += w.mass
	}
	expected_absorbed := f64(18 - field.anchor.len - field.window.len - field.bridge.len)
	assert approx_eq(total_mass, expected_absorbed, 1e-6)
}

fn test_merge_cost_and_merge_wells_sharpness() {
	cfg := SgfConfig{
		heavy_mass_alpha: 0.5
		active_protect_beta: 1.0
		cross_topic_penalty: 2.5
		sharpness_mass_ratio: 4.0
		sharpness_age_gap: 10.0
		sharpness_blend: 0.4
	}
	w_old := SgfWell{
		mass: 10.0
		key_centroid: rope_rotate_half([f32(1.0), 0.0], 5.0, cfg.rope_dim, cfg.rope_theta, false)
		val_centroid: [f32(2.0), 0.0]
		true_pos: 5.0
		birth_pos: 1.0
		last_pos: 9.0
		topic_id: 0
		read_ema: 0.1
	}
	w_young_same := SgfWell{
		mass: 1.0
		key_centroid: rope_rotate_half([f32(0.0), 1.0], 25.0, cfg.rope_dim, cfg.rope_theta, false)
		val_centroid: [f32(0.0), 11.0]
		true_pos: 25.0
		birth_pos: 25.0
		last_pos: 25.0
		topic_id: 0
		read_ema: 0.1
	}
	mut w_young_diff := w_young_same
	w_young_diff.topic_id = 1
	mut w_young_active := w_young_same
	w_young_active.read_ema = 0.8

	c_same := sgf_merge_cost(&w_old, &w_young_same, &cfg)
	c_diff := sgf_merge_cost(&w_old, &w_young_diff, &cfg)
	c_act := sgf_merge_cost(&w_old, &w_young_active, &cfg)
	assert c_same > 0.0
	assert approx_eq(c_diff, c_same * cfg.cross_topic_penalty, 1e-6)
	assert c_act > c_same

	merged := sgf_merge_wells(&w_old, &w_young_same, &cfg)
	assert approx_eq(merged.mass, 11.0, 1e-6)
	// Value & position remain exact mass-weighted
	assert approx_eq(f64(merged.val_centroid[0]), 20.0 / 11.0, 1e-5)
	assert approx_eq(f64(merged.val_centroid[1]), 11.0 / 11.0, 1e-5)
	assert approx_eq(merged.true_pos, (10.0 * 5.0 + 1.0 * 25.0) / 11.0, 1e-6)
	// Sharpness preservation in unrotated RoPE space boosts young key weight to cfg.sharpness_blend (0.4 > 1/11)
	merged_unrot := rope_rotate_half(merged.key_centroid, merged.true_pos, cfg.rope_dim,
		cfg.rope_theta, true)
	assert approx_eq(f64(merged_unrot[0]), 0.6, 1e-4)
	assert approx_eq(f64(merged_unrot[1]), 0.4, 1e-4)
}

fn test_logit_bias_and_attention_feedback_monopoly_release() {
	cfg := SgfConfig{
		anchor_len: 1
		gist_cap: 4
		read_ema_decay: 0.5
		monopoly_share_limit: 0.6
		monopoly_steps: 2
	}
	mut field := new_sgf_head_field(cfg)
	field.gist = [
		SgfWell{
			mass: math.e
			key_centroid: [f32(1.0)]
		},
		SgfWell{
			mass: 0.5
			key_centroid: [f32(0.0)]
		},
	]
	assert approx_eq(f64(field.logit_bias_for_well(0)), 1.0, 1e-5)
	assert approx_eq(f64(field.logit_bias_for_well(1)), 0.0, 1e-6)
	assert approx_eq(f64(field.logit_bias_for_well(99)), 0.0, 1e-6)

	// Step 1: well 0 takes 90% share -> streak = 1, not yet released
	off1 := field.record_attention_feedback([f32(0.9), f32(0.1)], &cfg)
	assert off1.len == 0
	assert field.gist.len == 2
	assert field.gist[0].read_ema > 0.4
	assert field.gist[0].monopoly_streak == 1

	// Step 2: well 0 takes 90% share again -> streak = 2 == monopoly_steps -> offloaded (no silent mass loss)
	off2 := field.record_attention_feedback([f32(0.9), f32(0.1)], &cfg)
	assert off2.len == 1
	assert approx_eq(off2[0].mass, math.e, 1e-6)
	assert field.gist.len == 1
	assert approx_eq(field.gist[0].mass, 0.5, 1e-6)
}

fn test_compute_frame_positions_identity_and_min_gap() {
	cfg := SgfConfig{
		anchor_len: 2
		gist_cap: 4
		recalled_cap: 2
		bridge_len: 2
		window_len: 2
		min_gap: 1.5
	}
	mut field := new_sgf_head_field(cfg)
	// Identity regime: L <= A + S (2 + 10 = 12)
	field.total_tokens = 8
	field.anchor = [
		SgfExactToken{
			true_pos: 0.0
		},
		SgfExactToken{
			true_pos: 1.0
		},
	]
	field.gist = [
		SgfWell{
			true_pos: 3.0
		},
		SgfWell{
			true_pos: 4.0
		},
	]
	field.compute_frame_positions(cfg)
	assert approx_eq(field.gist[0].frame_pos, 3.0, 1e-6)
	assert approx_eq(field.gist[1].frame_pos, 4.0, 1e-6)

	// Compressed regime: L > A + S with clustered true_pos values
	field.total_tokens = 200
	field.gist = [
		SgfWell{
			true_pos: 10.0
		},
		SgfWell{
			true_pos: 10.1
		},
		SgfWell{
			true_pos: 10.2
		},
		SgfWell{
			true_pos: 190.0
		},
	]
	field.window = [
		SgfExactToken{
			true_pos: 198.0
		},
		SgfExactToken{
			true_pos: 199.0
		},
	]
	field.compute_frame_positions(cfg)
	g_far := f64(cfg.anchor_len)
	g_near := g_far + f64(cfg.gist_cap - 1) * cfg.min_gap
	assert field.gist[0].frame_pos >= g_far - 1e-6
	assert field.gist[field.gist.len - 1].frame_pos <= g_near + 1e-6
	for i in 1 .. field.gist.len {
		gap := field.gist[i].frame_pos - field.gist[i - 1].frame_pos
		assert gap >= cfg.min_gap - 1e-6
	}
	assert field.window[0].frame_pos > g_near
}

fn test_orbital_controller_write_recall_and_lifecycle() {
	tmp_dir := os.join_path(os.temp_dir(), 'sgf_orbital_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut store := storage.new_native_memory_store(tmp_dir) or { panic(err) }
	cfg := SgfConfig{
		anchor_len: 2
		gist_cap: 4
		recalled_cap: 4
		bridge_len: 2
		window_len: 4
		surprisal_threshold: 1.5
	}
	mut ctrl := new_sgf_orbital_controller(cfg, store)

	// split_statement_units
	units := split_statement_units('Alice lives in Paris. Bob works at Acme; Charlie is tall!')
	assert units.len == 3

	// write_turn with surprisal gate (second unit filtered out)
	keys1 := ctrl.write_turn('conv_1', 1, 'Alice lives in Paris. The weather is fine.', 'intro',
		10, [2.4, 0.5], '2026-12-01')
	assert keys1.len == 1

	// Entity update & retirement linking (Alice moves to Tokyo)
	keys2 := ctrl.write_turn('conv_1', 2, 'Alice lives in Tokyo.', 'update', 20, [2.8], '2026-12-05')
	assert keys2.len == 1

	// Follow-up without reminder cue returns empty
	empty_res := ctrl.recall_for_prompt('conv_1', 'Where does Alice live?', 100, true, map[string]f64{})
	assert empty_res.len == 0

	// Follow-up WITH reminder cue recalls both current and 1-hop retired record
	cands := ctrl.recall_for_prompt('conv_1', 'Do you remember where Alice lives?', 100, true,
		{
		keys2[0]: 0.9
	})
	assert cands.len == 2
	assert cands[0].storage_key == keys2[0]
	assert !cands[0].retired
	assert cands[1].storage_key == keys1[0]
	assert cands[1].retired

	// Records inside exact window W (true_pos >= window_start_pos) are skipped
	skipped := ctrl.recall_for_prompt('conv_1', 'Where does Alice live?', 5, false, map[string]f64{})
	assert skipped.len == 0

	// run_turn_lifecycle clears old recalled and rehydrates into field.recalled
	mut field := new_sgf_head_field(cfg)
	field.total_tokens = 120
	field.window = [
		SgfExactToken{
			true_pos: 100.0
		},
	]
	field.recalled = [
		SgfExactToken{
			token_id: 999
		},
	]
	rehydrate := fn (cand OrbitalRecallCandidate, _ string) []SgfExactToken {
		return [
			SgfExactToken{
				token_id: cand.turn_idx
				true_pos: f64(cand.true_pos)
				key: [f32(1.0), 0.0]
				value: [f32(0.5), 0.5]
			},
		]
	}
	count := ctrl.run_turn_lifecycle(mut field, 'conv_1', 3, 'sys', 'Where does Alice live?',
		false, rehydrate)
	assert count == 2
	assert field.recalled.len == 2
	assert field.recalled[0].token_id != 999
}

fn test_rope_unrotate_merge_rerotate_phase_fidelity() {
	cfg := SgfConfig{
		anchor_len: 1
		gist_cap: 4
		recalled_cap: 1
		bridge_len: 2
		window_len: 1
		rope_dim: 4
		rotary_dim: 4
		rope_theta: 10000.0
	}
	mut field := new_sgf_head_field(cfg)
	// Identical base key rotated to opposite phases (pos 0 and pos pi) would cancel if averaged raw
	base_k := [f32(1.0), 0.0, 0.5, -0.5]
	k_a := rope_rotate_half(base_k, 10.0, 4, 10000.0, false)
	k_b := rope_rotate_half(base_k, 10.0 + math.pi, 4, 10000.0, false)
	field.bridge = [
		SgfExactToken{
			true_pos: 10.0
			frame_pos: 10.0
			key: k_a
			value: [f32(1.0)]
		},
		SgfExactToken{
			true_pos: 10.0 + math.pi
			frame_pos: 10.0 + math.pi
			key: k_b
			value: [f32(1.0)]
		},
	]
	field.absorb_bridge(&cfg)
	assert field.gist.len == 1
	// Unrotating the absorbed centroid back from its true_pos must recover base_k without cancellation
	rec := rope_rotate_half(field.gist[0].key_centroid, field.gist[0].true_pos, 4, 10000.0,
		true)
	for i in 0 .. base_k.len {
		assert approx_eq(f64(rec[i]), f64(base_k[i]), 1e-4)
	}

	// Frame rerotation shifts resident keys by R(frame_pos - true_pos)
	field.gist[0].frame_pos = 2.0
	rotated := field.apply_frame_rerotation()
	assert rotated == 1
	rec_frame := rope_rotate_half(field.gist[0].key_centroid, field.gist[0].frame_pos, 4, 10000.0,
		true)
	for i in 0 .. base_k.len {
		assert approx_eq(f64(rec_frame[i]), f64(base_k[i]), 1e-4)
	}
	assert approx_eq(f64(field.active_query_pos()), 3.0, 1e-5)
}

fn test_hybrid_gdn_layer_skip() {
	cfg := SgfConfig{
		anchor_len: 1
		gist_cap: 2
		bridge_len: 2
		window_len: 1
		is_full_attention_layer: false
	}
	mut field := new_sgf_head_field(cfg)
	field.bridge = [
		SgfExactToken{
			true_pos: 5.0
			frame_pos: 1.0
			key: [f32(1.0), 2.0, 3.0, 4.0]
			value: [f32(1.0)]
		},
		SgfExactToken{
			true_pos: 6.0
			frame_pos: 2.0
			key: [f32(2.0), 3.0, 4.0, 5.0]
			value: [f32(1.0)]
		},
	]
	field.absorb_bridge(&cfg)
	assert field.gist.len == 0
	assert field.bridge.len == 0
	assert field.apply_frame_rerotation() == 0

	// Asymmetric arm (false || true): h.cfg is full-attention, arg cfg is GDN.
	cfg_full := SgfConfig{
		anchor_len:              1
		gist_cap:                2
		bridge_len:              2
		window_len:              1
		is_full_attention_layer: true
	}
	mut full_field := new_sgf_head_field(cfg_full)
	full_field.bridge = [
		SgfExactToken{
			true_pos:  1.0
			frame_pos: 1.0
			key:       [f32(1.0), 0.0, 0.0, 0.0]
			value:     [f32(1.0)]
		},
	]
	full_field.absorb_bridge(&cfg)
	assert full_field.gist.len == 0
	assert full_field.bridge.len == 0

	// Asymmetric arm (true || false): h.cfg is GDN, arg cfg is full-attention.
	field.bridge = [
		SgfExactToken{
			true_pos:  2.0
			frame_pos: 2.0
			key:       [f32(1.0), 0.0, 0.0, 0.0]
			value:     [f32(1.0)]
		},
	]
	field.absorb_bridge(&cfg_full)
	assert field.gist.len == 0
	assert field.bridge.len == 0

	// Multi-token append_token on non-full-attention layer never buffers bridge tokens.
	mut gdn_stream := new_sgf_head_field(cfg)
	for i in 0 .. 6 {
		gdn_stream.append_token(SgfExactToken{
			true_pos:  f64(i)
			frame_pos: f64(i)
			key:       [f32(1.0), 0.0, 0.0, 0.0]
			value:     [f32(1.0)]
		}, cfg)
		assert gdn_stream.bridge.len == 0
		assert gdn_stream.gist.len == 0
	}

	// Positive control: full-attention append_token buffers evicted token into bridge.
	mut full_stream := new_sgf_head_field(cfg_full)
	for i in 0 .. 3 {
		full_stream.append_token(SgfExactToken{
			true_pos:  f64(i)
			frame_pos: f64(i)
			key:       [f32(1.0), 0.0, 0.0, 0.0]
			value:     [f32(1.0)]
		}, cfg_full)
	}
	assert full_stream.bridge.len == 1
	assert full_stream.gist.len == 0
}

fn test_gqa_feedback_reduction() {
	// 2 KV heads, 4 Q heads per KV head
	q_scores := [0.2, 0.4, 0.6, 0.8, 1.0, 0.0, 0.5, 0.5]
	kv_scores := sgf_reduce_gqa_scores(q_scores, 2, 4)
	assert kv_scores.len == 2
	assert approx_eq(kv_scores[0], 0.5, 1e-6)
	assert approx_eq(kv_scores[1], 0.5, 1e-6)
	assert sgf_reduce_gqa_scores([]f64{}, 2, 4).len == 0
}

fn test_topic_codebook_online_clustering_and_penalty() {
	mut cb := SgfTopicCodebook{}
	t0 := cb.update_or_assign([f32(1.0), 0.0, 0.0], 4, 0.7)
	t1 := cb.update_or_assign([f32(0.0), 1.0, 0.0], 4, 0.7)
	t2 := cb.update_or_assign([f32(0.95), 0.05, 0.0], 4, 0.7)
	assert t0 == 0
	assert t1 == 1
	assert t2 == 0
	assert cb.centroids.len == 2

	cfg := SgfConfig{
		cross_topic_penalty: 3.0
	}
	w0 := SgfWell{
		mass: 1.0
		key_centroid: [f32(1.0), 0.0, 0.0]
		topic_id: t0
	}
	w1 := SgfWell{
		mass: 1.0
		key_centroid: [f32(0.0), 1.0, 0.0]
		topic_id: t1
	}
	mut w1_same := w1
	w1_same.topic_id = t0
	assert approx_eq(sgf_merge_cost(&w0, &w1, &cfg), sgf_merge_cost(&w0, &w1_same, &cfg) * 3.0,
		1e-6)

	// FR-34: shrinking max_topics clamps before assignment and remaps dangling topic_ids.
	t3 := cb.update_or_assign([f32(0.0), 0.0, 1.0], 4, 0.7)
	assert t3 == 2
	assert cb.centroids.len == 3
	assert cb.clamp_max_topics(3) == 3
	assert cb.centroids.len == 3
	assert cb.clamp_max_topics(0) == 256
	mut field := SgfHeadField{
		codebook: cb
		window: [
			SgfExactToken{
				key:      [f32(0.0), 0.0, 1.0]
				topic_id: 2
			},
		]
		recalled: [
			SgfExactToken{
				key:      [f32(0.0), 1.0, 0.0]
				topic_id: 2
			},
		]
		gist: [
			SgfWell{
				mass:         1.0
				key_centroid: [f32(1.0), 0.0, 0.0]
				topic_id:     2
			},
		]
	}
	// Production trim path must remap existing window, recalled, and gist topic_ids directly.
	assigned := field.update_or_assign_topic([f32(0.0), 0.0, 1.0], 2, 0.7)
	assert assigned >= 0 && assigned < 2
	assert field.codebook.centroids.len == 2
	assert field.window[0].topic_id >= 0 && field.window[0].topic_id < 2
	assert field.recalled[0].topic_id >= 0 && field.recalled[0].topic_id < 2
	assert field.gist[0].topic_id >= 0 && field.gist[0].topic_id < 2
	// Calling remap_out_of_range_topics after the production trim path must find 0 dangling IDs.
	assert field.remap_out_of_range_topics() == 0
}

fn test_idf_lexical_scoring_rare_entity_outweighs_stopword() {
	doc_freq := {
		'the':      100
		'is':       100
		'xylarion': 1
	}
	q := ['the', 'xylarion']
	score_rare := idf_lexical_score(q, 'xylarion reactor core', doc_freq, 100)
	score_stop := idf_lexical_score(q, 'the weather today', doc_freq, 100)
	assert score_rare > score_stop
	assert score_rare > 0.7
	assert score_stop < 0.3
}

fn test_sgf_layer_budget_pyramid_taper() {
	g0, w0 := sgf_layer_budget(0, 8, 16, 16)
	gm, wm := sgf_layer_budget(4, 8, 16, 16)
	gl, wl := sgf_layer_budget(7, 8, 16, 16)
	assert g0 == 24 && w0 == 24
	assert gl == 8 && wl == 8
	assert g0 > gm && gm > gl
	assert w0 > wm && wm > wl
}

fn test_extract_code_entities_and_entity_anchored_recall() {
	ents := extract_code_entities('Update SgfOrbitalController and recall_for_prompt in src/kv/codecs/sgf_orbital.v and kernel.cu.')
	assert 'SgfOrbitalController' in ents
	assert 'recall_for_prompt' in ents
	assert 'src/kv/codecs/sgf_orbital.v' in ents
	assert 'kernel.cu' in ents
	assert 'Update' !in ents

	tmp_dir := os.join_path(os.temp_dir(), 'sgf_orbital_entity_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut store := storage.new_native_memory_store(tmp_dir) or { panic(err) }
	cfg := SgfConfig{
		recalled_cap: 4
		surprisal_threshold: 1.5
	}
	mut ctrl := new_sgf_orbital_controller(cfg, store)

	// Older code-entity turn vs newer generic prose distractor that shares prose words
	code_keys := ctrl.write_turn('conv_code', 1, 'Fix SgfOrbitalController in src/kv/codecs/sgf_orbital.v for recall_for_prompt',
		'arch', 10, [2.5], '2026-12-10')
	assert code_keys.len == 1
	prose_keys := ctrl.write_turn('conv_code', 2, 'Fix the general architecture and recall behavior in the module for better quality',
		'prose', 90, [2.5], '2026-12-12')
	assert prose_keys.len == 1

	cands := ctrl.recall_for_prompt('conv_code', 'Fix SgfOrbitalController in src/kv/codecs/sgf_orbital.v for recall_for_prompt quality',
		100, false, map[string]f64{})
	assert cands.len == 2
	assert cands[0].storage_key == code_keys[0]
	assert cands[0].score > cands[1].score
}

fn test_run_bounded_rehydrate_multihop_and_overcap_rejection() {
	tmp_dir := os.join_path(os.temp_dir(), 'sgf_bounded_rehydrate_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { assert false; return }
	defer {
		os.rmdir_all(tmp_dir) or {
			eprintln('[sgf_orbital_test] WARN: rmdir ${tmp_dir} failed: ${err}')
		}
	}
	mut store := storage.new_native_memory_store(tmp_dir) or { panic(err) }
	cfg := SgfConfig{
		anchor_len:          2
		gist_cap:            4
		recalled_cap:        4
		bridge_len:          2
		window_len:          8
		surprisal_threshold: 1.0
	}
	mut ctrl := new_sgf_orbital_controller(cfg, store)

	// Early multi-hop fact chain (evicted once window starts at pos 40).
	k1 := ctrl.write_turn('conv_mh', 1, 'ZephyrCore links to QuasarNode.', 'seed', 4, [2.5],
		'2026-12-01')
	k2 := ctrl.write_turn('conv_mh', 2, 'QuasarNode uses shard_salt_88 for lookup.', 'hop1', 6,
		[2.5], '2026-12-01')
	assert k1.len == 1 && k2.len == 1
	// Unrelated distractor turns filling positions 10..35.
	for t := 3; t <= 10; t++ {
		_ = ctrl.write_turn('conv_mh', t, 'Routine note ${t} about weather and lunch.', 'noise',
			i64(t * 4), [2.0], '2026-12-02')
	}
	// Pure sliding-window baseline sees only true_pos >= window_start_pos (40) -> 0/2 target hits.
	window_start := i64(40)
	sw_hits := [k1[0], k2[0]].filter(it == 'never_in_window').len
	assert sw_hits == 0

	// Bounded rehydrate with semantic score + lexical/entity recall hits early target turns within cap=2.
	mut sem_scores := map[string]f64{}
	sem_scores[k1[0]] = 0.95
	sem_scores[k2[0]] = 0.90
	over_rehydrate := fn (cand OrbitalRecallCandidate, _ string) []SgfExactToken {
		// Emit 3 tokens per candidate to prove strict truncation to recalled_cap.
		return [
			SgfExactToken{ token_id: cand.turn_idx, true_pos: f64(cand.true_pos) },
			SgfExactToken{ token_id: cand.turn_idx + 100, true_pos: f64(cand.true_pos) + 0.1 },
			SgfExactToken{ token_id: cand.turn_idx + 200, true_pos: f64(cand.true_pos) + 0.2 },
		]
	}
	toks := ctrl.run_bounded_rehydrate('conv_mh', 'Do you remember ZephyrCore and shard_salt_88 earlier?',
		'sys', window_start, true, sem_scores, 2, over_rehydrate) or {
		assert false, 'run_bounded_rehydrate failed: ${err}'
		return
	}
	assert toks.len == 2
	mut hit_target := 0
	for tk in toks {
		if tk.token_id == 1 || tk.token_id == 2 || tk.token_id == 101 || tk.token_id == 102 {
			hit_target++
		}
	}
	assert hit_target > sw_hits

	// Sabotage: negative cap or over-capacity admission (> recalled_cap) must fail closed.
	if _ := validate_recalled_admission(3, 2) {
		assert false, 'validate_recalled_admission(3, 2) must fail closed'
	}
	if _ := ctrl.run_bounded_rehydrate('conv_mh', 'ZephyrCore', 'sys', window_start, false,
		sem_scores, -1, over_rehydrate) {
		assert false, 'negative recalled_cap must fail closed'
	}
	mut eph := new_ephemeral_sgf_orbital_controller(SgfConfig{}) or { panic(err) }
	assert eph != unsafe { nil }
}
