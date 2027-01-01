// Scope: Direct unit and mutation-killing tests for src/server/image_agent_store.v.
// Targets: parse_agent_reference_images, trim_agent_messages_locked, should_count_diffusion_attempt,
// guard/dedup fingerprints, chat/layer parsing, RGBA diff formatting, and tool call summaries.
// Invariants: kills bounds/relational mutants (lines 688, 892) and verifies fail-closed store guards.
module image_agent

import diffusion.imaging
import encoding.base64
import json2
import net
import net.http
import os
import server.image_agent.critic
import server.infra
import server.prompt_assist
import server.web_tools
import time

fn make_store_test_png_b64(w int, h int, r u8, g u8, b u8) string {
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = r
		rgba[i * 4 + 1] = g
		rgba[i * 4 + 2] = b
		rgba[i * 4 + 3] = 255
	}
	png := imaging.encode_png(rgba, w, h, 4) or { panic('encode_png failed: ${err}') }
	return base64.encode(png)
}

fn test_parse_agent_reference_images_and_bounds() {
	empty_map := infra.decode_json_object('{"reference_images":[]}') or { panic(err) }
	empty_res := parse_agent_reference_images(empty_map) or { panic(err) }
	assert empty_res.len == 0

	null_map := infra.decode_json_object('{"reference_images":null}') or { panic(err) }
	null_res := parse_agent_reference_images(null_map) or { panic(err) }
	assert null_res.len == 0

	bad_type := infra.decode_json_object('{"reference_images":"oops"}') or { panic(err) }
	if _ := parse_agent_reference_images(bad_type) {
		assert false, 'expected error for non-array reference_images'
	}

	b64 := make_store_test_png_b64(8, 8, 200, 100, 50)
	ok_map := infra.decode_json_object('{"reference_images":[{"image_b64":${infra.jstr(b64)},"label":"Style Ref"}]}') or {
		panic(err)
	}
	ok_res := parse_agent_reference_images(ok_map) or { panic(err) }
	assert ok_res.len == 1
	assert ok_res[0].pinned
	assert ok_res[0].label == 'User reference 1: Style Ref'
	assert ok_res[0].b64.len > 0

	mut too_many := []string{cap: image_agent_max_ref_attachments + 1}
	for _ in 0 .. image_agent_max_ref_attachments + 1 {
		too_many << '{"image_b64":${infra.jstr(b64)}}'
	}
	over_map := infra.decode_json_object('{"reference_images":[${too_many.join(',')}]}') or { panic(err) }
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
	cs_map := infra.decode_json_object('{"undo_depth":5,"redo_depth":2,"active_layer_id":"L3","loras":[{"name":"detail"}],"controlnets":[{"name":"canny"}]}') or {
		panic(err)
	}
	parse_agent_request_client_state(cs_map, mut sess)
	assert sess.client_undo_depth == 5
	assert sess.client_redo_depth == 2
	assert sess.client_active_layer_id == 'L3'
	assert sess.client_loras_json.contains('detail')
	assert sess.client_controlnets_json.contains('canny')

	hist_map := infra.decode_json_object('{"chat_history":[{"role":"user","content":"Hi"},{"role":"user","content":"Again"},{"role":"assistant","content":"Done"},{"role":"system","content":"Ignored"}]}') or {
		panic(err)
	}
	hist := parse_agent_chat_history(hist_map)
	assert hist.len == 2
	assert hist[0].role == 'user' && hist[0].content.contains('Hi') && hist[0].content.contains('Again')
	assert hist[1].role == 'assistant' && hist[1].content == 'Done'

	lmap := infra.decode_json_object('{"layers":[{"id":"L0","label":"Bg","kind":"raster","visible":true},{"id":"L1","label":"L1","kind":"mask","visible":false}]}') or {
		panic(err)
	}
	sum, ljson := parse_agent_client_layers_json(lmap)
	assert sum == '2 client layer(s)'
	compact := critic.compact_client_layers_summary(ljson)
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
	df_json := critic.format_staged_diff_fields_json(&ImageAgentStagedLayer{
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

fn test_image_agent_wave5_pub_fn_coverage() {
	// image_json_parse helpers.
	m := json2.decode[json2.Any]('{"f":1.5,"i":7,"b":true,"ramp_in":0.2,"ramp_out":0.8}') or {
		panic(err)
	}.as_map()
	assert (parse_opt_f32(m, 'f', 0.0) or { panic(err) }) == f32(1.5)
	assert (parse_opt_f32(m, 'missing', 3.0) or { panic(err) }) == f32(3.0)
	assert (parse_opt_int(m, 'i', 0) or { panic(err) }) == 7
	assert (parse_opt_bool(m, 'b', false) or { panic(err) }) == true
	cs, ce := parse_cn_ramp_pair(m) or { panic(err) }
	assert cs == f32(0.2) && ce == f32(0.8)
	assert 'brightness' in find_canonical_server_op_numeric_params('tone.balance')

	// Constructors + steering hub bounds/drain/close.
	ov := new_agent_studio_overrides_store()
	lk := new_image_agent_skills_lock()
	assert ov != unsafe { nil } && lk != unsafe { nil }
	mut hub := &AgentSteeringHub{}
	assert agent_steering_enqueue_to(mut hub, 's1', 'hello')
	assert agent_steering_drain_from(mut hub, 's1') == ['hello']
	assert agent_steering_drain_from(mut hub, 's1').len == 0
	assert agent_steering_enqueue_to(mut hub, 's2', 'bye')
	agent_steering_close_session(mut hub, 's2')
	assert agent_steering_drain_from(mut hub, 's2').len == 0

	// Skills store path + summary + list/save/delete handlers on temp file.
	tmp_skills := os.join_path(os.temp_dir(), 'es_w5_skills_${os.getpid()}.json')
	defer {
		os.rm(tmp_skills) or {}
	}
	assert agent_skills_store_path_with_cfg(AgentSkillsConfig{ path: tmp_skills }) == tmp_skills
	mut irh := &ImageAgentRouteState{
		skills_cfg: AgentSkillsConfig{
			path: tmp_skills
		}
	}
	sum := agent_skills_prompt_summary_for(mut irh, '')
	assert sum.contains('Skills (')
	list_r := irh.handle_image_agent_skills_list(http.Request{ method: .get })
	assert list_r.status_code == 200 && list_r.body.contains('"ok":true')
	save_r := irh.handle_image_agent_skills_save(http.Request{
		method: .post
		data:   '{"id":"w5_custom_skill","title":"W5 Test","summary":"testing skill","body":"Use crisp lighting."}'
	})
	assert save_r.status_code == 200 && save_r.body.contains('w5_custom_skill')
	del_r := irh.handle_image_agent_skills_delete(http.Request{ method: .delete }, 'w5_custom_skill')
	assert del_r.status_code == 200 && del_r.body.contains('"deleted":true')

	// Session upstream request JSON builder + empty parallel read wave.
	mut sess := ImageAgentSession{
		session_id: 'w5-sess'
	}
	up_json := build_agent_upstream_request_json_with_state(mut irh, 'vlm-test', 'low', &sess, false, false)
	assert up_json.contains('"model":"vlm-test"')
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	empty_outs := execute_agent_read_wave_parallel_with_state(mut irh, mut sess, []ImageAgentToolCall{}, 0, 'req-w5', mut nil_ctx)
	assert empty_outs.len == 0

	// Upstream retry/wait helpers fail closed on expired deadline.
	mut dummy_conn := &net.TcpConn(unsafe { nil })
	mut breaker := UpstreamAvailabilityTracker{}
	ep_fn := fn () i64 {
		return 0
	}
	assert !wait_retry_after_interruptible_cb(50, time.sys_mono_now() - 1, 0, ep_fn, mut dummy_conn)
	if _ := stream_agent_turn_http_with_retry_cb(prompt_assist.PromptAssistUrl{}, '', '{}', 1, time.sys_mono_now() - 1, 0, ep_fn, mut breaker, mut dummy_conn) {
		assert false, 'expired deadline must fail stream_agent_turn_http_with_retry_cb'
	}
}

fn test_h441_length_streak_breaker_unknown_finish_and_tool_choice_none() {
	// 1. Consecutive finish_reason='length' caps at 2 (1 step-down retry, 2nd aborts).
	d1, s1, e1 := classify_agent_turn_finish(0, 'length', 'xhigh', 1, 10)
	assert d1 == .continue_step_down && s1 == 1 && e1 == 'high'
	d2, s2, e2 := classify_agent_turn_finish(s1, 'length', e1, 2, 10)
	assert d2 == .abort_truncated && s2 == 2 && e2 == 'high'

	// Reset on non-length finish allows another step-down on a later length finish.
	d_reset, s_reset, e_reset := classify_agent_turn_finish(s1, 'tool_calls', e1, 2, 10)
	assert d_reset == .proceed && s_reset == 0 && e_reset == 'high'
	d3, s3, e3 := classify_agent_turn_finish(s_reset, 'length', e_reset, 3, 10)
	assert d3 == .continue_step_down && s3 == 1 && e3 == 'medium'

	// Already at 'none' effort aborts immediately with no retry.
	d_none, s_none, _ := classify_agent_turn_finish(0, 'length', 'none', 1, 10)
	assert d_none == .abort_truncated && s_none == 1

	// At max_turns boundary aborts immediately.
	d_max, s_max, _ := classify_agent_turn_finish(0, 'length', 'high', 5, 5)
	assert d_max == .abort_truncated && s_max == 1

	// 2. finish_reason='unknown' or empty/blank maps explicitly to abort_incomplete_stream and resets streak.
	for inc_fr in [' UNKNOWN ', '', '   '] {
		du, su, eu := classify_agent_turn_finish(1, inc_fr, 'high', 2, 10)
		assert du == .abort_incomplete_stream && su == 0 && eu == 'high'
	}

	// 3. tool_choice='none' parsing, dispatcher guard, and upstream JSON serialization.
	tc_none_m := infra.decode_json_object('{"tool_choice":" NONE "}') or { panic(err) }
	tc_auto_m := infra.decode_json_object('{"tool_choice":"auto"}') or { panic(err) }
	assert is_agent_tool_choice_none(tc_none_m)
	assert !is_agent_tool_choice_none(tc_auto_m)
	assert !is_agent_tool_choice_none(map[string]json2.Any{})

	assert dispatch_agent_tool_choice_guard(false, 'run_diffusion_edit') == none
	if blocked := dispatch_agent_tool_choice_guard(true, 'run_diffusion_edit') {
		assert !blocked.ok && blocked.error_code == 'tool_choice_none'
		assert blocked.result_json.contains('"tool_choice_none"')
	} else {
		assert false, 'expected tool_choice_none block from dispatcher guard'
	}

	mut irh := &ImageAgentRouteState{}
	mut sess := ImageAgentSession{
		session_id: 'h441-sess'
	}
	up_none := build_agent_upstream_request_json_for_choice(mut irh, 'vlm-test', 'low', &sess, false, false, true)
	assert up_none.contains('"tool_choice":"none"')
	up_auto := build_agent_upstream_request_json_with_state(mut irh, 'vlm-test', 'low', &sess, false, false)
	assert up_auto.contains('"tool_choice":"auto"')

	// 4. Verify abort_incomplete_stream SSE payload emits exact error code over loopback.
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		listener.close() or {}
	}
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := listener.accept() or { panic(err) }
	emit_agent_sse_checked(mut irh, mut srv, 'error', '{"code":"incomplete-stream","message":"Agent turn ended with unknown finish_reason"}')
	srv.close() or {}
	mut buf := []u8{len: 512}
	n := cli.read(mut buf) or { 0 }
	cli.close() or {}
	sse := buf[..n].bytestr()
	assert sse.contains('"code":"incomplete-stream"')
}

fn test_format_pending_question_reply_preserves_question_and_options() {
	assert format_pending_question_reply('', []string{}, '  hello  ') == 'hello'
	with_q := format_pending_question_reply('Which crop?', []string{}, 'tight')
	assert with_q == '[Answer to pending question: Which crop?]\ntight'
	with_opts := format_pending_question_reply('Which background?', ['Studio', 'Outdoor'], '2')
	assert with_opts == '[Answer to pending question: Which background? | Options: Studio, Outdoor]\n2'
}
