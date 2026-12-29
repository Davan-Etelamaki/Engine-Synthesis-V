// Scope: Unit and boundary tests for verification debt, loop guards, read-parallel/mutate-serial
//        batch scheduling, two-phase validate-before-mutate batch tool, salvage turn, and SSE CORS.
// Targets: AgentVerifyDebtState, AgentLoopGuards, plan_agent_tool_batch, exec_agent_batch_tool,
//          build_agent_salvage_done_request_json, stream_image_agent_edit_map CORS/SSE outcome.
module integration

import config
import diffusion.imaging
import encoding.base64
import json2
import net
import net.http
import os
import scheduler.core as sched_core
import kv.core
import server.http as srv_http
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.prompt_assist
import server.web_tools

fn ia_vd2_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn test_verify_debt_refuse_then_downgrade_and_clear() {
	mut d := critic.AgentVerifyDebtState{}
	// No open debt -> allow completion.
	v0 := d.check_completion(true)
	assert v0.decision == .allow
	assert v0.status == 'completed'

	// Mutating tool creates open debt.
	d.record_tool_effect('tc1', 'run_deterministic_ops', 'S1', true, false, false, 1)
	assert d.open_count() == 1

	// 1st completion attempt refused.
	v1 := d.check_completion(true)
	assert v1.decision == .refuse_verify
	assert v1.status == 'refused'
	assert v1.message.contains('inspect_result')
	assert v1.unverified_lines.len == 1

	// 2nd consecutive refusal downgrades to partial.
	v2 := d.check_completion(true)
	assert v2.decision == .downgrade_partial
	assert v2.status == 'partial'
	assert v2.unverified_lines.len == 1

	// Visual inspect at rev >= 1 clears open debt and resets refusal counter.
	d.record_tool_effect('tc2', 'inspect_result', 'S1', true, false, false, 1)
	assert d.open_count() == 0
	assert d.refusal_count == 0
	v3 := d.check_completion(true)
	assert v3.decision == .allow
	assert v3.status == 'completed'

	// Destroyed target before verification flips to unverifiable.
	d.record_tool_effect('tc3', 'run_diffusion_edit', 'S2', true, false, false, 2)
	d.mark_target_destroyed('S2')
	assert d.open_count() == 0
	lines := d.unverified_lines()
	assert lines.len == 1
	assert lines[0].contains('S2')

	// Non-image / client-only / setup tools MUST NOT open visual verification debt.
	mut d_non_img := critic.AgentVerifyDebtState{}
	for non_img_tool in ['run_layer_ops', 'control_studio', 'save_skill', 'delete_skill',
		'run_selection_mask', 'run_preprocessor_preview', 'batch'] {
		d_non_img.record_tool_effect('ni_${non_img_tool}', non_img_tool, 'S1', true, false, false, 1)
	}
	assert d_non_img.open_count() == 0

	// analyze_image_region MUST NOT clear visual verify debt; inspect_result on latest S2 clears S1 + S2.
	mut d_multi := critic.AgentVerifyDebtState{}
	d_multi.record_tool_effect('m1', 'run_deterministic_ops', 'S1', true, false, false, 1)
	d_multi.record_tool_effect('m2', 'run_diffusion_edit', 'S2', true, false, false, 2)
	assert d_multi.open_count() == 2
	d_multi.record_tool_effect('r1', 'analyze_image_region', 'S2', true, false, false, 2)
	assert d_multi.open_count() == 2, 'analyze_image_region must not clear verify debt'
	d_multi.record_tool_effect('r2', 'inspect_result', 'S2', true, false, false, 2)
	assert d_multi.open_count() == 0, 'inspect_result on latest layer S2 must clear S1 and S2'
}

fn test_loop_guards_intent_stripped_repeat_and_no_effect() {
	mut g := critic.AgentLoopGuards{}
	// Different free-text intent strings at the same canvas_epoch must produce the same repeat signature.
	s1 := g.record_call('run_deterministic_ops', '{"intent":"try 1","ops":[{"op":"tone.adjust"}]}',
		'run_deterministic_ops:tone.adjust', true, '', false, 1)
	assert !s1.repeat_nudge
	s2 := g.record_call('run_deterministic_ops', '{"intent":"try 2","ops":[{"op":"tone.adjust"}]}',
		'run_deterministic_ops:tone.adjust', true, '', false, 1)
	assert !s2.repeat_nudge
	s3 := g.record_call('run_deterministic_ops', '{"intent":"try 3","ops":[{"op":"tone.adjust"}]}',
		'run_deterministic_ops:tone.adjust', true, '', false, 1)
	assert s3.repeat_nudge
	assert s3.note.contains('repeated identical')

	// inspect_result() across 3 different canvas epochs must NEVER false-positive repeat_nudge.
	mut g_insp := critic.AgentLoopGuards{}
	assert !g_insp.record_call('inspect_result', '{}', 'inspect_result:canvas', true, '', false, 1).repeat_nudge
	assert !g_insp.record_call('inspect_result', '{}', 'inspect_result:canvas', true, '', false, 2).repeat_nudge
	assert !g_insp.record_call('inspect_result', '{}', 'inspect_result:canvas', true, '', false, 3).repeat_nudge

	// Per-target noEffect using stable target key (NOT newly allocated S1/S2/S3): nudge at 2, stop at 3.
	mut g2 := critic.AgentLoopGuards{}
	tk := critic.stable_agent_guard_target_key('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":1}]}')
	assert tk == 'run_deterministic_ops:tone.adjust'
	n1 := g2.record_call('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":1}]}', tk, true,
		'', true, 1)
	assert !n1.no_effect_nudge && !n1.should_stop
	n2 := g2.record_call('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":2}]}', tk, true,
		'', true, 2)
	assert n2.no_effect_nudge && !n2.should_stop
	n3 := g2.record_call('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":3}]}', tk, true,
		'', true, 3)
	assert n3.should_stop && n3.stop_reason == 'no_effect_limit'

	// Consecutive error stop at 5.
	mut g3 := critic.AgentLoopGuards{}
	for i := 0; i < 4; i++ {
		es := g3.record_call('run_diffusion_edit', '{"i":${i}}', 'run_diffusion_edit:canvas', false,
			'err', false, 1)
		assert !es.should_stop
	}
	e5 := g3.record_call('run_diffusion_edit', '{"i":4}', 'run_diffusion_edit:canvas', false, 'err',
		false, 1)
	assert e5.should_stop && e5.stop_reason == 'consecutive_error_limit'
}

fn test_batch_scheduler_parallel_reads_control_cut_and_removed_refs() {
	calls := [
		image_agent.ImageAgentToolCall{ id: 'c1', name: 'list_assets', arguments: '{}' },
		image_agent.ImageAgentToolCall{ id: 'c2', name: 'inspect_layer_stack', arguments: '{}' },
		image_agent.ImageAgentToolCall{ id: 'c3', name: 'run_deterministic_ops', arguments: '{}' },
		image_agent.ImageAgentToolCall{ id: 'c4', name: 'ask_user', arguments: '{"question":"ok?"}' },
		image_agent.ImageAgentToolCall{ id: 'c5', name: 'inspect_result', arguments: '{}' },
	]
	// Truncated reply skips all calls.
	cut := critic.plan_agent_tool_batch(calls, 'length')
	assert cut.waves.len == 0
	assert cut.skipped_ids.len == 5
	assert cut.skip_reason == 'cut_reply'

	// Normal reply groups c1+c2 parallel read wave, c3 serial mutate, c4 control truncating c5.
	sched := critic.plan_agent_tool_batch(calls, 'tool_calls')
	assert sched.waves.len == 3
	assert sched.waves[0].parallel && sched.waves[0].calls.len == 2
	assert !sched.waves[1].parallel && sched.waves[1].calls[0].id == 'c3'
	assert !sched.waves[2].parallel && sched.waves[2].calls[0].id == 'c4'
	assert sched.skipped_ids == ['c5']
	assert sched.skip_reason == 'skip_control'

	// Removed ref extraction & target matching.
	removed := critic.extract_removed_layer_refs('{"ok":true,"removed_layer_ids":["S1","S2"]}')
	assert removed == ['S1', 'S2']
	rm_map := {
		'S1': true
	}
	assert critic.tool_targets_removed_ref('{"layer_id":"S1"}', rm_map)
	assert !critic.tool_targets_removed_ref('{"layer_id":"S3"}', rm_map)
}

fn make_verify_debt_test_session(id string, w int, h int) image_agent.ImageAgentSession {
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = 80
		rgba[i * 4 + 1] = 120
		rgba[i * 4 + 2] = 160
		rgba[i * 4 + 3] = 255
	}
	png := imaging.encode_png(rgba, w, h, 4) or { panic(err) }
	b64 := base64.encode(png)
	return image_agent.ImageAgentSession{
		session_id:     id
		base_image_b64: b64
		base_width:     w
		base_height:    h
		base_rgba:      rgba
	}
}

fn test_two_phase_batch_tool_and_salvage_request() {
	mut sess := make_verify_debt_test_session('batch-test', 16, 16)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// Phase 1 rejects entire batch BEFORE mutating if step[1] is invalid.
	bad_args := '{"steps":[{"tool":"run_deterministic_ops","arguments":{"ops":[{"op":"tone.desaturate"}]}},{"tool":"unknown_tool_xyz","arguments":{}}]}'
	bad_out := ia_vd2_exec(mut sess, 'batch', bad_args, epoch, 'req-b1', mut
		nil_ctx)
	assert !bad_out.ok
	assert bad_out.error_code == 'batch_validation_failed'
	assert sess.staged.len == 0, 'two-phase validation must not mutate before rejecting'

	// Valid 2-step batch executes sequentially and compacts intermediate images.
	ok_args := '{"steps":[{"tool":"run_deterministic_ops","arguments":{"ops":[{"op":"tone.desaturate"}]}},{"tool":"inspect_layer_stack","arguments":{}}]}'
	ok_out := ia_vd2_exec(mut sess, 'batch', ok_args, epoch, 'req-b2', mut
		nil_ctx)
	assert ok_out.ok
	assert ok_out.result_json.contains('"committed_steps":2')
	assert sess.staged.len == 1

	// Intermediate image compaction replaces base64 fields with [image omitted].
	compacted := critic.compact_intermediate_batch_result('{"ok":true,"thumb_b64":"AAAA","png_b64":"BBBB"}')
	assert compacted.contains('[image omitted]')
	assert !compacted.contains('AAAA')

	// Salvage DONE-only request constrains tools strictly to done, merges user messages,
	// and includes Action Ledger + staged layers.
	sess.original_goal = 'Desaturate the image'
	sess.compactor.record_ledger_action(1, 'run_deterministic_ops', 'S1', true, 'desaturated')
	salvage := critic.build_agent_salvage_done_request_json('test-model', &sess, 'max_turns', [
		'- run_deterministic_ops(S1): not verified',
	])
	dec := (json2.decode[json2.Any](salvage) or { panic(err) }).as_map()
	tools := (dec['tools'] or { panic('missing tools') }).as_array()
	assert tools.len == 1
	msgs := (dec['messages'] or { panic('missing messages') }).as_array()
	// System + single merged user message (zero adjacent user messages).
	assert msgs.len == 2
	assert salvage.contains('"name":"done"')
	assert salvage.contains('<action-ledger>')
	assert salvage.contains('Staged layers:')
	assert salvage.contains('S1')
	assert salvage.contains('not verified')

	// Batch validation coerces stringified step args and validates skill required keys & control_studio actions.
	coerced_batch := '{"steps":[{"tool":"run_deterministic_ops","arguments":{"ops":"[{\\"op\\":\\"tone.desaturate\\"}]"}},{"tool":"inspect_result","arguments":{}}]}'
	coerced_out := ia_vd2_exec(mut sess, 'batch', coerced_batch, epoch,
		'req-b3', mut nil_ctx)
	assert coerced_out.ok
	assert sess.verify_debt.open_count() == 0, 'inspect_result inside batch must clear debt opened by prior batch step'
	assert coerced_out.preview_thumb_b64.len > 0

	bad_skill_batch := '{"steps":[{"tool":"save_skill","arguments":{"id":"my_skill","title":"T"}}]}'
	bad_skill_out := ia_vd2_exec(mut sess, 'batch', bad_skill_batch, epoch,
		'req-b4', mut nil_ctx)
	assert !bad_skill_out.ok && bad_skill_out.error_code == 'batch_validation_failed'

	bad_ctrl_batch := '{"steps":[{"tool":"control_studio","arguments":{"action":"save_skill"}}]}'
	bad_ctrl_out := ia_vd2_exec(mut sess, 'batch', bad_ctrl_batch, epoch,
		'req-b5', mut nil_ctx)
	assert !bad_ctrl_out.ok && bad_ctrl_out.error_code == 'batch_validation_failed'
}

fn test_stream_image_agent_edit_map_writes_cors_and_sse_outcome() {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	defer {
		ln.close() or {}
	}
	addr := ln.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	defer {
		cli.close() or {}
	}
	mut srv := ln.accept() or { panic(err) }
	defer {
		srv.close() or {}
	}
	prev_cors := os.getenv('ESV_CORS_ORIGIN')
	os.setenv('ESV_CORS_ORIGIN', 'https://allowed.example', true)
	defer {
		if prev_cors.len > 0 {
			os.setenv('ESV_CORS_ORIGIN', prev_cors, true)
		} else {
			os.unsetenv('ESV_CORS_ORIGIN')
		}
	}
	// Register a real http.Request with Origin header on srv.handle (Audit A3 fix):
	// Verify stream_image_agent_edit_map calls write_sse_headers(mut conn) so live req
	// is threaded through CORS policy and SSE outcome telemetry is recorded as 200.
	mut req := http.Request{
		method: .post
		url:    '/v1/agent/cors-probe'
		header: http.new_header(key: .origin, value: 'https://allowed.example')
	}
	req_id_box := infra.new_request_id_state_box()
	infra.set_conn_request_context(req_id_box, srv.handle, 'req-cors-a3', req)
	defer {
		infra.clear_conn_request_id(req_id_box, srv.handle)
	}
	// Unconfigured prompt-assist will write SSE headers + error event and return cleanly.
	mut pa_st := &prompt_assist.PromptAssistState{}
	prompt_assist.configure_prompt_assist_with_state(mut pa_st, '', '', '', '') or {}
	mut h := srv_http.Handler{
		cfg_store:      &config.ConfigStore(unsafe { nil })
		pt:             &core.PageTable(unsafe { nil })
		sched:          &sched_core.Scheduler(unsafe { nil })
		metrics:        &infra.ServerMetrics(unsafe { nil })
		image_agent_st: &image_agent.ImageAgentRouteState{
			infra_st: &infra.ServerInfraState{
				req_id_state: req_id_box
			}
		}
	}
	h.image_agent_st.stream_image_agent_edit_map(map[string]json2.Any{}, 'req-cors-a3', mut srv)
	st_ok, det_ok := infra.get_conn_sse_outcome(req_id_box, srv.handle)
	assert st_ok == 200 && det_ok == ''
	mut buf := []u8{len: 2048}
	n := cli.read(mut buf) or { 0 }
	raw := buf[..n].bytestr()
	assert raw.contains('text/event-stream')
	assert raw.contains('X-Request-Id: req-cors-a3')
	assert raw.contains('Access-Control-Allow-Origin: https://allowed.example')
}

fn test_execute_agent_read_wave_parallel_isolated_and_merges_metadata() {
	mut sess := make_verify_debt_test_session('par-read-wave', 16, 16)
	sess.canvas_epoch = 3
	sess.edits_since_inspect = 2
	sess.turns_since_inspect = 4
	sess.stale_tracker.mark_mutated(3)
	assert sess.stale_tracker.is_render_stale()

	calls := [
		image_agent.ImageAgentToolCall{ id: 'r1', name: 'list_assets', arguments: '{}' },
		image_agent.ImageAgentToolCall{ id: 'r2', name: 'inspect_layer_stack', arguments: '{}' },
		image_agent.ImageAgentToolCall{ id: 'r3', name: 'analyze_image_region', arguments: '{}' },
		image_agent.ImageAgentToolCall{ id: 'r4', name: 'inspect_result', arguments: '{}' },
	]
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)
	mut irh_par := image_agent.ImageAgentRouteState{}
	outs := image_agent.execute_agent_read_wave_parallel_with_state(mut irh_par, mut sess, calls, epoch, 'req-par-1', mut nil_ctx)
	assert outs.len == 4
	for o in outs {
		assert o.ok, 'parallel read wave tool failed: ${o.result_json}'
	}
	// Deterministic main-thread merge cleared inspect counters and stale render flag.
	assert sess.edits_since_inspect == 0
	assert sess.turns_since_inspect == 0
	assert !sess.stale_tracker.is_render_stale()
}

fn test_r2_audit_regressions_pairing_batch_ui_actions_and_salvage_summary() {
	// R2-1: append_unanswered_tool_replies_locked answers only unanswered IDs without duplicates.
	mut msgs := []image_agent.ImageAgentMessage{}
	mut answered := {
		'c1': true
	}
	critic.append_unanswered_tool_replies_locked(mut msgs, ['c1', 'c2', 'c3'], mut answered,
		'preempted_by_steering')
	assert msgs.len == 2
	assert msgs[0].tool_call_id == 'c2' && msgs[0].content.contains('preempted_by_steering')
	assert msgs[1].tool_call_id == 'c3' && msgs[1].content.contains('preempted_by_steering')

	// R2-5: exec_agent_batch_tool preserves ui_action_json in extra_ui_actions.
	mut sess := make_verify_debt_test_session('batch-ui-act', 16, 16)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)
	ua_batch := '{"steps":[{"tool":"control_studio","arguments":{"action":"clear_mask"}},{"tool":"run_layer_ops","arguments":{"ops":[{"op":"stack.create","name":"L1"}]}}]}'
	ua_out := ia_vd2_exec(mut sess, 'batch', ua_batch, epoch, 'req-ua', mut
		nil_ctx)
	assert ua_out.ok
	assert ua_out.extra_ui_actions.len == 2
	assert ua_out.extra_ui_actions[0].contains('"action":"clear_mask"')
	assert ua_out.extra_ui_actions[1].contains('"action":"run_layer_ops"')

	// R2-6: extract_salvage_done_summary extracts summary from done tool call, deduping only if identical to res.content.
	res_tool_only := image_agent.AgentTurnStreamResult{
		content:    ''
		tool_calls: [
			image_agent.ImageAgentToolCall{
				id:        'd1'
				name:      'done'
				arguments: '{"outcome":"partial","summary":"Completed tone pass; sky unverified."}'
			},
		]
	}
	assert critic.extract_salvage_done_summary(res_tool_only) == 'Completed tone pass; sky unverified.'
	res_diff_content := image_agent.AgentTurnStreamResult{
		content:    'Streamed preamble text'
		tool_calls: res_tool_only.tool_calls
	}
	assert critic.extract_salvage_done_summary(res_diff_content) == 'Completed tone pass; sky unverified.'
	res_same_content := image_agent.AgentTurnStreamResult{
		content:    'Completed tone pass; sky unverified.'
		tool_calls: res_tool_only.tool_calls
	}
	assert critic.extract_salvage_done_summary(res_same_content) == ''
}
