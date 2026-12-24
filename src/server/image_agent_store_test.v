// Scope: Direct unit and mutation-killing tests for src/server/image_agent_store.v.
// Targets: parse_agent_reference_images, trim_agent_messages_locked, should_count_diffusion_attempt,
// guard/dedup fingerprints, chat/layer parsing, RGBA diff formatting, and tool call summaries.
// Invariants: kills bounds/relational mutants (lines 688, 892) and verifies fail-closed store guards.
module server

import diffusion
import encoding.base64

fn make_store_test_png_b64(w int, h int, r u8, g u8, b u8) string {
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = r
		rgba[i * 4 + 1] = g
		rgba[i * 4 + 2] = b
		rgba[i * 4 + 3] = 255
	}
	png := diffusion.encode_png(rgba, w, h, 4) or { panic('encode_png failed: ${err}') }
	return base64.encode(png)
}

fn test_parse_agent_reference_images_and_bounds() {
	empty_map := decode_json_object('{"reference_images":[]}') or { panic(err) }
	empty_res := parse_agent_reference_images(empty_map) or { panic(err) }
	assert empty_res.len == 0

	null_map := decode_json_object('{"reference_images":null}') or { panic(err) }
	null_res := parse_agent_reference_images(null_map) or { panic(err) }
	assert null_res.len == 0

	bad_type := decode_json_object('{"reference_images":"oops"}') or { panic(err) }
	if _ := parse_agent_reference_images(bad_type) {
		assert false, 'expected error for non-array reference_images'
	}

	b64 := make_store_test_png_b64(8, 8, 200, 100, 50)
	ok_map := decode_json_object('{"reference_images":[{"image_b64":${jstr(b64)},"label":"Style Ref"}]}') or {
		panic(err)
	}
	ok_res := parse_agent_reference_images(ok_map) or { panic(err) }
	assert ok_res.len == 1
	assert ok_res[0].pinned
	assert ok_res[0].label == 'User reference 1: Style Ref'
	assert ok_res[0].b64.len > 0

	mut too_many := []string{cap: image_agent_max_ref_attachments + 1}
	for _ in 0 .. image_agent_max_ref_attachments + 1 {
		too_many << '{"image_b64":${jstr(b64)}}'
	}
	over_map := decode_json_object('{"reference_images":[${too_many.join(',')}]}') or { panic(err) }
	if _ := parse_agent_reference_images(over_map) {
		assert false, 'expected error for exceeding max attachments'
	}
}

fn test_trim_agent_messages_locked_non_user_tail_boundary() {
	// Kills line 688 mutant (`start >= s.messages.len` -> `start > s.messages.len`):
	// anchor is at index 0 with role='user'; all tail messages are non-user so loop exits at start == s.messages.len.
	mut sess := ImageAgentSession{
		session_id:         'trim_test'
		original_thumb_b64: 'orig_thumb'
		base_thumb_b64:     'orig_thumb'
	}
	sess.messages << ImageAgentMessage{
		role:    'user'
		content: 'Original goal'
		images:  [ImageAgentAttachment{ b64: 'orig_thumb', label: 'orig', pinned: true }]
	}
	for i := 0; i < image_agent_max_messages + 2; i++ {
		sess.messages << ImageAgentMessage{
			role:    if i == 3 { 'tool' } else { 'assistant' }
			content: 'step_${i}'
		}
	}
	assert sess.messages.len == image_agent_max_messages + 3
	trim_agent_messages_locked(mut sess)
	// With `>=`, start resets to s.messages.len - budget (index 4, role='tool') and skips leading 'tool' to index 5,
	// yielding anchor + 62 assistant messages = 63 (image_agent_max_messages - 1).
	// With mutated `>`, s.messages[start..] would be empty and sess.messages.len would collapse to 1.
	assert sess.messages.len == image_agent_max_messages - 1
	assert sess.messages[0].role == 'user'
	assert sess.messages[0].content == 'Original goal'
	assert sess.messages[1].role == 'assistant'
	assert sess.messages[1].content == 'step_4'
}

fn test_should_count_diffusion_attempt_tool_and_errors() {
	// Kills line 892 mutant (`tool_name != 'run_diffusion_edit'` -> `==`).
	assert should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{ ok: true }) == true
	assert should_count_diffusion_attempt('list_assets', &ImageAgentToolOutcome{ ok: true }) == false
	assert should_count_diffusion_attempt('run_deterministic_ops', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'image_edit_failed'
	}) == false
	assert should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
		ok:         false
		error_code: 'image_edit_failed'
	}) == true
	for skipped in ['grounding_required', 'missing_prompt', 'model_not_loaded',
		'invalid_dimensions', 'invalid_loras', 'duplicate_tool_call', 'parallel_diffusion_rejected'] {
		assert should_count_diffusion_attempt('run_diffusion_edit', &ImageAgentToolOutcome{
			ok:         false
			error_code: skipped
		}) == false
	}
}

fn test_store_guards_history_layers_diffs_and_summaries() {
	assert sanitize_agent_session_id('abc-123_x.y!@#') == 'abc-123_x.y'
	assert sanitize_agent_session_id('   ').starts_with('img_')
	assert normalize_reasoning_effort('HIGH') == 'high'
	assert normalize_reasoning_effort('low') == 'low'
	assert normalize_reasoning_effort('other') == 'medium'

	mut sess := ImageAgentSession{
		session_id: 'guard_test'
	}
	if blocked := check_agent_tool_guards(mut sess, 'run_diffusion_edit', '{"prompt":"x"}', 1) {
		assert !blocked.ok && blocked.error_code == 'parallel_diffusion_rejected'
	} else {
		assert false, 'expected parallel_diffusion_rejected'
	}
	record_agent_mutating_call_fingerprint(mut sess, 'run_diffusion_edit', '{"a":1,"b":2}')
	if dup := check_agent_tool_guards(mut sess, 'run_diffusion_edit', '{"b":2,"a":1}', 0) {
		assert !dup.ok && dup.error_code == 'duplicate_tool_call'
	} else {
		assert false, 'expected duplicate_tool_call'
	}
	// Changing active mask or canvas_epoch allows retrying without duplicate_tool_call block.
	sess.selection_b64 = 'REFINED_MASK_B64'
	assert check_agent_tool_guards(mut sess, 'run_diffusion_edit', '{"b":2,"a":1}', 0) == none

	// Control studio actions (13) vs full allowed UI actions (16).
	assert image_agent_control_studio_actions.len == 13
	assert image_agent_allowed_ui_actions.len == 16
	assert 'save_skill' !in image_agent_control_studio_actions
	assert 'save_skill' in image_agent_allowed_ui_actions
	assert is_allowed_agent_ui_action_payload('{"action":"save_skill","params":{}}')
	assert !is_allowed_agent_ui_action_payload('{"action":"evil_unlisted_action"}')

	// parse_agent_request_client_state populates undo/redo/active_layer_id/loras/controlnets.
	cs_map := decode_json_object('{"undo_depth":5,"redo_depth":2,"active_layer_id":"L3","loras":[{"name":"detail"}],"controlnets":[{"name":"canny"}]}') or {
		panic(err)
	}
	parse_agent_request_client_state(cs_map, mut sess)
	assert sess.client_undo_depth == 5
	assert sess.client_redo_depth == 2
	assert sess.client_active_layer_id == 'L3'
	assert sess.client_loras_json.contains('detail')
	assert sess.client_controlnets_json.contains('canny')

	hist_map := decode_json_object('{"chat_history":[{"role":"user","content":"Hi"},{"role":"user","content":"Again"},{"role":"assistant","content":"Done"},{"role":"system","content":"Ignored"}]}') or {
		panic(err)
	}
	hist := parse_agent_chat_history(hist_map)
	assert hist.len == 2
	assert hist[0].role == 'user' && hist[0].content.contains('Hi') && hist[0].content.contains('Again')
	assert hist[1].role == 'assistant' && hist[1].content == 'Done'

	lmap := decode_json_object('{"layers":[{"id":"L0","label":"Bg","kind":"raster","visible":true},{"id":"L1","label":"L1","kind":"mask","visible":false}]}') or {
		panic(err)
	}
	sum, ljson := parse_agent_client_layers_json(lmap)
	assert sum == '2 client layer(s)'
	compact := compact_client_layers_summary(ljson)
	assert compact.contains('L0:Bg(raster,visible)') && compact.contains('L1(mask,hidden)')

	a := [u8(10), 20, 30, 255]
	b := [u8(40), 20, 30, 255]
	diff, status := compute_rgba_diff_info(a, 1, 1, b, 1, 1)
	assert status == 'ok' && diff > 7.4 && diff < 7.6
	// Alpha-only difference must be detected (non-zero).
	c := [u8(10), 20, 30, 155]
	adiff, astatus := compute_rgba_diff_info(a, 1, 1, c, 1, 1)
	assert astatus == 'ok' && adiff > 24.9 && adiff < 25.1
	_, mm_status := compute_rgba_diff_info(a, 1, 1, b, 2, 1)
	assert mm_status == 'dimension_mismatch'
	df_json := format_staged_diff_fields_json(&ImageAgentStagedLayer{
		width:            1
		height:           1
		diff_vs_base:     diff
		diff_base_status: 'ok'
		diff_vs_prev:     -1.0
		diff_prev_status: 'no_previous_layer'
	}, 1, 1)
	assert df_json.contains('"mean_abs_diff_vs_base":7.500')
	assert summarize_agent_tool_call('list_assets', '{}').contains('models')
	assert summarize_agent_tool_call('control_studio', '{"action":"clear_mask"}') == 'control_studio: clear_mask'
}
