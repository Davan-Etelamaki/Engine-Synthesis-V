// Scope: Pure zero-upward-import unit tests for critic pixel diff, tool classification,
//        compaction ratios, tail repetition trimming, and reasoning effort step-down.
// Targets: compute_agent_pixel_diff, format_agent_pixel_diff_json, classify_agent_tool_kind,
//          is_visual_verify_debt_tool, compaction_ratio_for_window,
//          detect_and_trim_tail_repetition, step_down_reasoning_effort.
// Invariants: L-infinity threshold is strictly > 24, noop requires < 14 changed pixels,
//             invalid dims fail closed (valid=false), and reasoning effort steps down monotonically.
module critic

import json2
import os

fn test_compute_agent_pixel_diff_threshold_bbox_and_mask() {
	w := 4
	h := 4
	total_bytes := w * h * 4
	before := []u8{len: total_bytes, init: 100}
	mut after_eq := before.clone()
	// Delta exactly 24 equals image_agent_diff_linf_threshold and must not count as changed.
	for i := 0; i < w * h; i++ {
		after_eq[i * 4] = 124
	}
	eq_metrics := compute_agent_pixel_diff(before, after_eq, []u8{}, w, h)
	assert eq_metrics.valid
	assert eq_metrics.total_pixels == 16
	assert eq_metrics.changed_pixels == 0
	assert eq_metrics.changed_pct == 0.0
	assert eq_metrics.mae_luma > 0.0
	assert !eq_metrics.has_changed_bbox
	assert eq_metrics.is_noop
	assert !eq_metrics.has_mask

	// Delta 25 on the right half (x >= 2, 8 pixels) plus 6 pixels on the left (14 total).
	mut after := before.clone()
	mut mask := []u8{len: total_bytes, init: 0}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			if x >= 2 {
				mask[idx] = 255
				after[idx] = 125
			} else if y < 3 {
				after[idx + 1] = 75
			}
		}
	}
	metrics := compute_agent_pixel_diff(before, after, mask, w, h)
	assert metrics.valid
	assert metrics.changed_pixels == 14
	assert !metrics.is_noop
	assert metrics.has_changed_bbox
	assert metrics.changed_bbox == [0.0, 0.0, 1.0, 1.0]!
	assert metrics.has_mask
	assert metrics.changed_inside_mask_pct == 100.0
	assert metrics.changed_outside_mask_pct == 75.0
	json_frag := format_agent_pixel_diff_json(&metrics)
	assert json_frag.contains('"changed_pct":87.50')
	assert json_frag.contains('"is_noop":false')
	assert json_frag.contains('"changed_inside_mask_pct":100.00')
	assert json_frag.contains('"changed_outside_mask_pct":75.00')

	invalid := compute_agent_pixel_diff(before, after[..total_bytes - 4], []u8{}, w, h)
	assert !invalid.valid
	assert format_agent_pixel_diff_json(&invalid).contains('"changed_pct":null')
	assert !compute_agent_pixel_diff(before, after, []u8{}, 0, h).valid
}

fn test_verify_debt_tool_classification_and_compaction_ratio() {
	assert classify_agent_tool_kind('list_assets') == .read
	assert classify_agent_tool_kind('inspect_result') == .read
	assert classify_agent_tool_kind('web_search') == .read
	assert classify_agent_tool_kind('ask_user') == .control
	assert classify_agent_tool_kind('run_deterministic_ops') == .mutate
	assert classify_agent_tool_kind('run_diffusion_edit') == .mutate
	assert classify_agent_tool_kind('create_layer') == .mutate

	assert is_visual_verify_debt_tool('run_deterministic_ops')
	assert is_visual_verify_debt_tool('run_diffusion_edit')
	assert is_visual_verify_debt_tool('run_upscale_detail')
	assert !is_visual_verify_debt_tool('inspect_result')
	assert !is_visual_verify_debt_tool('analyze_image_region')
	assert !is_visual_verify_debt_tool('ask_user')

	assert compaction_ratio_for_window(16384) == 0.65
	assert compaction_ratio_for_window(32768) == 0.65
	assert compaction_ratio_for_window(65536) == 0.70
	assert compaction_ratio_for_window(131072) == 0.75
	assert compaction_ratio_for_window(262144) == 0.80
}

fn test_tail_repetition_trim_and_reasoning_step_down() {
	short_txt, short_trimmed := detect_and_trim_tail_repetition('abcabcabc')
	assert !short_trimmed
	assert short_txt == 'abcabcabc'

	rep_txt, rep_trimmed := detect_and_trim_tail_repetition('header line ' + 'xyz'.repeat(10))
	assert rep_trimmed
	assert rep_txt == 'header line'

	clean_txt, clean_trimmed := detect_and_trim_tail_repetition('distinct sentence with varied tokens and zero looping suffix')
	assert !clean_trimmed
	assert clean_txt == 'distinct sentence with varied tokens and zero looping suffix'

	assert step_down_reasoning_effort('xhigh') == 'high'
	assert step_down_reasoning_effort('HIGH') == 'medium'
	assert step_down_reasoning_effort('medium') == 'low'
	assert step_down_reasoning_effort('low') == 'none'
	assert step_down_reasoning_effort('none') == 'none'
	assert step_down_reasoning_effort('unrecognized') == 'low'
}

fn test_critic_wave5_pub_fn_coverage() {
	// agent_shared_types helpers.
	assert is_known_agent_tool_name('list_assets')
	assert !is_known_agent_tool_name('nonexistent_tool_xyz')
	assert sanitize_agent_attachment_label('  Ref\n1  ') == 'Ref1'
	dv, ds := format_diff_value_and_status(12.5, 'ok')
	assert dv == '12.500' && ds == '0.0490'
	dv_na, ds_na := format_diff_value_and_status(-1.0, 'missing')
	assert dv_na == 'null' && ds_na == 'null'

	mut sess := ImageAgentSession{
		session_id:         'c-w5'
		original_thumb_b64: 'orig_b64'
		base_thumb_b64:     'base_b64'
		base_width:         64
		base_height:        48
	}
	assert sess.canvas_state_id().len > 0
	assert original_anchor_thumb_b64(&sess) == 'orig_b64'
	assert latest_working_image_thumb_b64(&sess) == 'base_b64'
	assert latest_inspectable_staged_layer(&sess) == none
	assert 'base' in agent_valid_layer_ids_locked(&sess)
	assert agent_valid_layer_ids_json_locked(&sess).contains('"base"')
	lid, lw, lh := agent_working_layer_meta_locked(&sess)
	assert lid.len > 0 && lw == 64 && lh == 48

	layer_map := json2.decode[json2.Any]('{"id":"L1","name":"Paint","type":"raster","visible":true,"opacity":0.8}') or {
		panic(err)
	}.as_map()
	cl := parse_single_agent_client_layer(layer_map)
	assert cl.id == 'L1' && cl.name == 'Paint'
	assert parse_client_layers_structs('[{"id":"L2","name":"Top","type":"raster"}]').len == 1

	syn_msg := 'Visual preview of current canvas\n\nKeep foreground.'
	assert is_synthetic_vision_message('Visual preview of current canvas')
	assert !is_synthetic_vision_message('Keep foreground.')
	assert strip_synthetic_vision_paragraphs(syn_msg) == 'Keep foreground.'

	// agent_skills_shared helpers.
	assert is_base_agent_skill_id(builtin_image_agent_skills()[0].id)
	assert !is_base_agent_skill_id('custom_nonexistent_id')
	assert truncate_utf8_safe('hello world', 5) == 'hello'
	assert sanitize_skill_tags(['Tone', 'tone', 'Color']) == ['tone', 'color']
	norm_sk := validate_and_normalize_skill(ImageAgentSkill{
		id:      'demo_skill'
		title:   'Demo'
		summary: 'Demo summary'
		body:    'Apply gentle contrast.'
		tags:    ['Tone']
	}, 'session') or { panic(err) }
	assert norm_sk.source == 'session'
	sk_json := image_agent_skill_to_json(norm_sk)
	assert sk_json.contains('"id":"demo_skill"')
	assert image_agent_skill_summary_json(norm_sk).contains('"summary":"Demo summary"')
	assert image_agent_skills_list_to_json([norm_sk]).starts_with('[')
	assert parse_skills_json_array('[${sk_json}]', 'session').len == 1
	assert parse_client_skills_json('[${sk_json}]').len == 1
	assert agent_skills_prompt_summary_base('[${sk_json}]').contains('demo_skill')

	// image_agent_context_compact + hygiene helpers.
	assert estimate_agent_text_tokens('abcdefgh') > 0
	merged := merge_adjacent_agent_user_messages([
		ImageAgentMessage{ role: 'user', content: 'first' },
		ImageAgentMessage{ role: 'user', content: 'second' },
	])
	assert merged.len == 1 && merged[0].content.contains('first') && merged[0].content.contains('second')
	sess.messages << ImageAgentMessage{ role: 'user', content: 'brighten sky' }
	assert latest_agent_user_message_text_locked(&sess) == 'brighten sky'
	gb := agent_grounding_block_outcome(&sess)
	assert !gb.ok

	tmp_off := os.join_path(os.temp_dir(), 'es_w5_offload_${os.getpid()}')
	defer {
		os.rmdir_all(tmp_off) or {}
	}
	mut comp := AgentContextCompactor{}
	mut c_msgs := [
		ImageAgentMessage{ role: 'user', content: 'goal' },
		ImageAgentMessage{ role: 'assistant', content: 'step' },
	]
	_ = comp.compact_messages_with_offload(mut c_msgs, 64, 1, tmp_off, 'sys')

	clean_t, extra_imgs := split_tool_images_atomic_with_hook(ImageAgentMessage{
		role:    'tool'
		content: 'done'
		images:  [ImageAgentAttachment{ b64: 'YWJj', label: 'preview' }]
	}, unsafe { nil })
	assert clean_t.images.len == 0 && extra_imgs.len == 1

	// grounding + verify_debt + visual_diff helpers.
	sig1 := build_agent_op_args_sig(layer_map, 'm1')
	sig2 := build_agent_op_args_sig(layer_map, 'm2')
	assert sig1 != sig2 && sig1.len > 0
	assert vision_slot_key(1, 2) != vision_slot_key(2, 1)
	raw_steps := json2.decode[json2.Any]('[{"tool":"list_assets","args":{}}]') or { panic(err) }.as_array()
	assert (validate_agent_batch_steps(raw_steps) or { panic(err) }).len == 1

	dmask := decode_agent_mask_rgba_with_fn('dummy', 2, 2, fn (_ string, w int, h int) ![]u8 {
		return []u8{len: w * h, init: 255}
	})
	assert dmask.len == 16
	empt_rgba, ew, eh := decode_staged_layer_rgba(&ImageAgentStagedLayer{})
	assert empt_rgba.len == 0 && ew == 0 && eh == 0
	sweep := exec_agent_inspect_layer_sweep(mut sess, []json2.Any{})
	assert !sweep.ok

	rm := json2.decode[json2.Any]('{"region":[0.1,0.2,0.8,0.9]}') or { panic(err) }.as_map()
	has_reg, reg := parse_agent_region_array(rm) or { panic(err) }
	assert has_reg && reg[0] == 0.1 && reg[3] == 0.9
	pm := json2.decode[json2.Any]('{"sample_point":[0.5,0.25]}') or { panic(err) }.as_map()
	has_pt, px, py, prad := parse_agent_sample_point(pm) or { panic(err) }
	assert has_pt && px == 0.5 && py == 0.25 && prad == 1
}
