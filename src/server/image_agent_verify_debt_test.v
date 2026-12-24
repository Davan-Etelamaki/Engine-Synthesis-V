// Scope: Unit and boundary tests for verification debt, loop guards, read-parallel/mutate-serial
//        batch scheduling, two-phase validate-before-mutate batch tool, salvage turn, and SSE CORS.
// Targets: AgentVerifyDebtState, AgentLoopGuards, plan_agent_tool_batch, exec_agent_batch_tool,
//          build_agent_salvage_done_request_json, stream_image_agent_edit_map CORS/SSE outcome.
module server

import config
import diffusion
import draft
import encoding.base64
import json2
import kv
import net
import net.http
import os
import scheduler
import storage

fn test_verify_debt_refuse_then_downgrade_and_clear() {
	mut d := AgentVerifyDebtState{}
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
	d.record_tool_effect('tc3', 'run_layer_ops', 'L2', true, false, false, 2)
	d.mark_target_destroyed('L2')
	assert d.open_count() == 0
	lines := d.unverified_lines()
	assert lines.len == 1
	assert lines[0].contains('L2')
}

fn test_loop_guards_intent_stripped_repeat_and_no_effect() {
	mut g := AgentLoopGuards{}
	// Different free-text intent strings must produce the same repeat signature.
	s1 := g.record_call('run_deterministic_ops', '{"intent":"try 1","ops":[{"op":"tone.adjust"}]}',
		'S1', true, '', false)
	assert !s1.repeat_nudge
	s2 := g.record_call('run_deterministic_ops', '{"intent":"try 2","ops":[{"op":"tone.adjust"}]}',
		'S1', true, '', false)
	assert !s2.repeat_nudge
	s3 := g.record_call('run_deterministic_ops', '{"intent":"try 3","ops":[{"op":"tone.adjust"}]}',
		'S1', true, '', false)
	assert s3.repeat_nudge
	assert s3.note.contains('repeated identical')

	// Per-target noEffect: nudge at 2, stop at 3.
	mut g2 := AgentLoopGuards{}
	n1 := g2.record_call('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":1}]}', 'S2',
		true, '', true)
	assert !n1.no_effect_nudge && !n1.should_stop
	n2 := g2.record_call('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":2}]}', 'S2',
		true, '', true)
	assert n2.no_effect_nudge && !n2.should_stop
	n3 := g2.record_call('run_deterministic_ops', '{"ops":[{"op":"tone.adjust","v":3}]}', 'S2',
		true, '', true)
	assert n3.should_stop && n3.stop_reason == 'no_effect_limit'

	// Consecutive error stop at 5.
	mut g3 := AgentLoopGuards{}
	for i := 0; i < 4; i++ {
		es := g3.record_call('run_diffusion_edit', '{"i":${i}}', 'canvas', false, 'err', false)
		assert !es.should_stop
	}
	e5 := g3.record_call('run_diffusion_edit', '{"i":4}', 'canvas', false, 'err', false)
	assert e5.should_stop && e5.stop_reason == 'consecutive_error_limit'
}

fn test_batch_scheduler_parallel_reads_control_cut_and_removed_refs() {
	calls := [
		ImageAgentToolCall{ id: 'c1', name: 'list_assets', arguments: '{}' },
		ImageAgentToolCall{ id: 'c2', name: 'inspect_layer_stack', arguments: '{}' },
		ImageAgentToolCall{ id: 'c3', name: 'run_deterministic_ops', arguments: '{}' },
		ImageAgentToolCall{ id: 'c4', name: 'ask_user', arguments: '{"question":"ok?"}' },
		ImageAgentToolCall{ id: 'c5', name: 'inspect_result', arguments: '{}' },
	]
	// Truncated reply skips all calls.
	cut := plan_agent_tool_batch(calls, 'length')
	assert cut.waves.len == 0
	assert cut.skipped_ids.len == 5
	assert cut.skip_reason == 'cut_reply'

	// Normal reply groups c1+c2 parallel read wave, c3 serial mutate, c4 control truncating c5.
	sched := plan_agent_tool_batch(calls, 'tool_calls')
	assert sched.waves.len == 3
	assert sched.waves[0].parallel && sched.waves[0].calls.len == 2
	assert !sched.waves[1].parallel && sched.waves[1].calls[0].id == 'c3'
	assert !sched.waves[2].parallel && sched.waves[2].calls[0].id == 'c4'
	assert sched.skipped_ids == ['c5']
	assert sched.skip_reason == 'skip_control'

	// Removed ref extraction & target matching.
	removed := extract_removed_layer_refs('{"ok":true,"removed_layer_ids":["S1","S2"]}')
	assert removed == ['S1', 'S2']
	rm_map := {
		'S1': true
	}
	assert tool_targets_removed_ref('{"layer_id":"S1"}', rm_map)
	assert !tool_targets_removed_ref('{"layer_id":"S3"}', rm_map)
}

fn make_verify_debt_test_session(id string, w int, h int) ImageAgentSession {
	mut rgba := []u8{len: w * h * 4}
	for i := 0; i < w * h; i++ {
		rgba[i * 4] = 80
		rgba[i * 4 + 1] = 120
		rgba[i * 4 + 2] = 160
		rgba[i * 4 + 3] = 255
	}
	png := diffusion.encode_png(rgba, w, h, 4) or { panic(err) }
	b64 := base64.encode(png)
	return ImageAgentSession{
		session_id:     id
		base_image_b64: b64
		base_width:     w
		base_height:    h
		base_rgba:      rgba
	}
}

fn test_two_phase_batch_tool_and_salvage_request() {
	mut sess := make_verify_debt_test_session('batch-test', 16, 16)
	mut nil_ctx := &ServerToolContext(unsafe { nil })
	epoch := get_image_interrupt_epoch()

	// Phase 1 rejects entire batch BEFORE mutating if step[1] is invalid.
	bad_args := '{"steps":[{"tool":"run_deterministic_ops","arguments":{"ops":[{"op":"tone.desaturate"}]}},{"tool":"unknown_tool_xyz","arguments":{}}]}'
	bad_out := execute_agent_tool_call_with_ctx(mut sess, 'batch', bad_args, epoch, 'req-b1', mut
		nil_ctx)
	assert !bad_out.ok
	assert bad_out.error_code == 'batch_validation_failed'
	assert sess.staged.len == 0, 'two-phase validation must not mutate before rejecting'

	// Valid 2-step batch executes sequentially and compacts intermediate images.
	ok_args := '{"steps":[{"tool":"run_deterministic_ops","arguments":{"ops":[{"op":"tone.desaturate"}]}},{"tool":"inspect_layer_stack","arguments":{}}]}'
	ok_out := execute_agent_tool_call_with_ctx(mut sess, 'batch', ok_args, epoch, 'req-b2', mut
		nil_ctx)
	assert ok_out.ok
	assert ok_out.result_json.contains('"committed_steps":2')
	assert sess.staged.len == 1

	// Intermediate image compaction replaces base64 fields with [image omitted].
	compacted := compact_intermediate_batch_result('{"ok":true,"thumb_b64":"AAAA","png_b64":"BBBB"}')
	assert compacted.contains('[image omitted]')
	assert !compacted.contains('AAAA')

	// Salvage DONE-only request constrains tools strictly to done.
	salvage := build_agent_salvage_done_request_json('test-model', &sess, 'max_turns', [
		'- run_deterministic_ops(S1): not verified',
	])
	dec := (json2.decode[json2.Any](salvage) or { panic(err) }).as_map()
	tools := (dec['tools'] or { panic('missing tools') }).as_array()
	assert tools.len == 1
	assert salvage.contains('"name":"done"')
	assert salvage.contains('not verified')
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
	set_conn_request_context(srv.handle, 'req-cors-a3', req)
	defer {
		clear_conn_request_id(srv.handle)
	}
	// Unconfigured prompt-assist will write SSE headers + error event and return cleanly.
	configure_prompt_assist_with_policy('', '', '', '') or {}
	mut h := Handler{
		cfg_store: &config.ConfigStore(unsafe { nil })
		pt:        &kv.PageTable(unsafe { nil })
		sched:     &scheduler.Scheduler(unsafe { nil })
		store:     &draft.MmapStore(unsafe { nil })
		disk:      &storage.DiskTier(unsafe { nil })
		metrics:   &ServerMetrics(unsafe { nil })
	}
	h.stream_image_agent_edit_map(map[string]json2.Any{}, 'req-cors-a3', mut srv)
	st_ok, det_ok := get_conn_sse_outcome(srv.handle)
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
		ImageAgentToolCall{ id: 'r1', name: 'list_assets', arguments: '{}' },
		ImageAgentToolCall{ id: 'r2', name: 'inspect_layer_stack', arguments: '{}' },
		ImageAgentToolCall{ id: 'r3', name: 'analyze_image_region', arguments: '{}' },
		ImageAgentToolCall{ id: 'r4', name: 'inspect_result', arguments: '{}' },
	]
	mut nil_ctx := &ServerToolContext(unsafe { nil })
	epoch := get_image_interrupt_epoch()
	outs := execute_agent_read_wave_parallel(mut sess, calls, epoch, 'req-par-1', mut nil_ctx)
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
	mut msgs := []ImageAgentMessage{}
	mut answered := {
		'c1': true
	}
	append_unanswered_tool_replies_locked(mut msgs, ['c1', 'c2', 'c3'], mut answered,
		'preempted_by_steering')
	assert msgs.len == 2
	assert msgs[0].tool_call_id == 'c2' && msgs[0].content.contains('preempted_by_steering')
	assert msgs[1].tool_call_id == 'c3' && msgs[1].content.contains('preempted_by_steering')

	// R2-5: exec_agent_batch_tool preserves ui_action_json in extra_ui_actions.
	mut sess := make_verify_debt_test_session('batch-ui-act', 16, 16)
	mut nil_ctx := &ServerToolContext(unsafe { nil })
	epoch := get_image_interrupt_epoch()
	ua_batch := '{"steps":[{"tool":"control_studio","arguments":{"action":"clear_mask"}},{"tool":"run_layer_ops","arguments":{"ops":[{"op":"stack.create","name":"L1"}]}}]}'
	ua_out := execute_agent_tool_call_with_ctx(mut sess, 'batch', ua_batch, epoch, 'req-ua', mut
		nil_ctx)
	assert ua_out.ok
	assert ua_out.extra_ui_actions.len == 2
	assert ua_out.extra_ui_actions[0].contains('"action":"clear_mask"')
	assert ua_out.extra_ui_actions[1].contains('"action":"run_layer_ops"')

	// R2-6: extract_salvage_done_summary extracts summary from done tool call only when content is empty.
	res_tool_only := AgentTurnStreamResult{
		content:    ''
		tool_calls: [
			ImageAgentToolCall{
				id:        'd1'
				name:      'done'
				arguments: '{"outcome":"partial","summary":"Completed tone pass; sky unverified."}'
			},
		]
	}
	assert extract_salvage_done_summary(res_tool_only) == 'Completed tone pass; sky unverified.'
	res_with_content := AgentTurnStreamResult{
		content:    'Already streamed summary'
		tool_calls: res_tool_only.tool_calls
	}
	assert extract_salvage_done_summary(res_with_content) == ''
}
