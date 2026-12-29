// Purpose: Unit and mutation-boundary tests for src/server/image_agent_session.v.
// Targets: build_agent_system_prompt_ex, build_inspect_visual_attachments,
//          process_upstream_sse_event_data, merge_agent_tool_call_name,
//          normalize_agent_tool_call_name, remap_agent_upstream_tool_call_id,
//          build_agent_upstream_request_json_ex, and agent_grounding_required.
module integration

import net
import strings
import x.json2
import server.image_agent
import server.image_agent.critic

fn session_test_loopback_pair() (&net.TcpListener, &net.TcpConn, &net.TcpConn) {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := ln.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	mut srv := ln.accept() or { panic(err) }
	return ln, srv, cli
}

fn test_session_system_prompt_earlier_goal_and_tools() {
	base_sess := image_agent.ImageAgentSession{
		session_id:    'sess-prompt-goal'
		base_width:    512
		base_height:   512
		original_goal: 'Brighten sky'
		messages:      [
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Brighten sky'
			},
		]
	}
	// Equal goal: must NOT emit earlier-goal context (kills `!= -> ==` mutant on line 257).
	p_same := critic.build_agent_system_prompt_ex(&base_sess, false, false)
	assert !p_same.contains('Earlier goal context')
	assert !p_same.contains(', web_search')
	assert !p_same.contains(', web_fetch')

	// Changed goal: MUST emit earlier-goal context.
	diff_sess := image_agent.ImageAgentSession{
		...base_sess
		messages: [
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Switch to moody sunset'
			},
		]
	}
	p_diff := critic.build_agent_system_prompt_ex(&diff_sess, true, true)
	assert p_diff.contains('Earlier goal context (prioritize the latest user message if it changes direction): Brighten sky.')
	assert p_diff.contains(', web_search')
	assert p_diff.contains(', web_fetch')
}

fn test_session_inspect_visual_attachments_goal_boundary() {
	outcome := image_agent.ImageAgentToolOutcome{
		ok:                    true
		preview_layer_id:      'S1'
		preview_dims:          '64x64'
		preview_ref_thumb_b64: 'REF_B64'
		preview_thumb_b64:     'CUR_B64'
		extra_visuals:         [
			image_agent.ImageAgentAttachment{
				b64:   ''
				label: 'empty'
			},
			image_agent.ImageAgentAttachment{
				b64:   'DIFF_B64'
				label: 'diff'
			},
		]
	}
	// Empty goal: kills `goal.len > 0` -> `>= 0` mutant on line 387 and empty-b64 filter.
	empty_sess := image_agent.ImageAgentSession{
		session_id:  'sess-no-goal'
		base_width:  64
		base_height: 64
	}
	atts_empty, lead_empty := critic.build_inspect_visual_attachments(&empty_sess, &outcome)
	assert atts_empty.len == 3
	assert atts_empty[0].b64 == 'REF_B64'
	assert atts_empty[1].b64 == 'CUR_B64'
	assert atts_empty[2].b64 == 'DIFF_B64'
	assert lead_empty == 'Grounding check — compare the original reference and current output:'

	// Non-empty goal: includes goal suffix.
	goal_sess := image_agent.ImageAgentSession{
		session_id:    'sess-with-goal'
		base_width:    64
		base_height:   64
		original_goal: 'Sharpen eyes'
	}
	_, lead_goal := critic.build_inspect_visual_attachments(&goal_sess, &outcome)
	assert lead_goal == 'Grounding check — compare the original reference and current output against the user goal: Sharpen eyes'
}

fn test_session_sse_tool_call_id_preservation_and_name_normalization() {
	mut pair_ln, mut srv, mut cli := session_test_loopback_pair()
	defer {
		pair_ln.close() or {}
		srv.close() or {}
		cli.close() or {}
	}
	mut reasoning_sb := strings.new_builder(16)
	mut content_sb := strings.new_builder(16)
	mut tc_builders := map[int]image_agent.AgentToolCallBuilder{}
	mut slot_redirects := map[int]int{}
	mut fr := []string{}
	mut em := [false]

	// Chunk 1 sets id="call_1" and name="inspect_result_edcall_chatcmpl-26_0".
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"id":"call_1","function":{"name":"inspect_result_edcall_chatcmpl-26_0","arguments":"{"}}]},"finish_reason":null}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }
	// Chunk 2 omits id (id_str.len == 0): must NOT wipe b.id (kills `id_str.len > 0` -> `>= 0` on line 661).
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"tool_calls":[{"index":0,"function":{"arguments":"\\"layer_id\\":\\"S1\\"}"}}]},"finish_reason":"tool_calls"}]}',
		1, mut reasoning_sb, mut content_sb, mut tc_builders, mut slot_redirects, mut fr, mut em, mut srv) or { false }

	assert tc_builders.len == 1
	assert tc_builders[0].id == 'call_1'
	assert tc_builders[0].name == 'inspect_result'
	assert tc_builders[0].args == '{"layer_id":"S1"}'

	// Direct normalization + merge checks including negative controls and repeated-prefix subwords.
	assert image_agent.normalize_agent_tool_call_name('run_diffusion_edit-yetcall_chatcmpl-21_0') == 'run_diffusion_edit'
	assert image_agent.normalize_agent_tool_call_name('shell_exec_call_chatcmpl-1_0') == 'shell_exec_call_chatcmpl-1_0'
	assert image_agent.merge_agent_tool_call_name('inspect_result', 'inspect_result_edcall_chatcmpl-26_0') == 'inspect_result'
	assert image_agent.merge_agent_tool_call_name(image_agent.merge_agent_tool_call_name('save_', 's'), 'kill') == 'save_skill'

	// delta['reasoning'] fallback alongside delta['reasoning_content'].
	mut r_sb := strings.new_builder(16)
	mut c_sb := strings.new_builder(16)
	mut tcb := map[int]image_agent.AgentToolCallBuilder{}
	mut sr := map[int]int{}
	mut fr2 := []string{}
	mut em2 := [false]
	assert image_agent.process_upstream_sse_event_data_ex('{"choices":[{"delta":{"reasoning":"plan step 1"},"finish_reason":null}]}',
		1, mut r_sb, mut c_sb, mut tcb, mut sr, mut fr2, mut em2, mut srv) or { false }
	assert r_sb.str() == 'plan step 1'
}

fn test_session_upstream_id_remapping_and_grounding_thresholds() {
	sess := image_agent.ImageAgentSession{
		session_id:            'sess-remap-ground'
		base_width:            64
		base_height:           64
		edits_since_inspect:   0
		turns_since_inspect:   9
		grounding_every_edits: 3
		grounding_every_turns: 8
		messages:              [
			image_agent.ImageAgentMessage{
				role:    'user'
				content: 'Refine portrait'
			},
			image_agent.ImageAgentMessage{
				role:       'assistant'
				tool_calls: [
					image_agent.ImageAgentToolCall{
						id:        'call_chatcmpl-26_0'
						name:      'inspect_result'
						arguments: '{}'
					},
				]
			},
			image_agent.ImageAgentMessage{
				role:         'tool'
				tool_call_id: 'call_chatcmpl-26_0'
				content:      '{"ok":true}'
			},
		]
	}
	// Zero edits since inspect never triggers grounding even when turns_since_inspect > threshold.
	assert !critic.agent_grounding_required(&sess)
	sess_due := image_agent.ImageAgentSession{
		...sess
		edits_since_inspect: 3
		turns_since_inspect: 1
	}
	assert critic.agent_grounding_required(&sess_due)

	mut irh_ses := image_agent.ImageAgentRouteState{}
	body := image_agent.build_agent_upstream_request_json_with_state(mut irh_ses, 'test-model', 'medium', &sess, false, false)
	assert body.contains('"stream_options":{"include_usage":true},')
	assert !body.contains('call_chatcmpl-26_0')
	dec := json2.decode[json2.Any](body) or { panic(err) }
	msgs := (dec.as_map()['messages'] or { panic('missing messages') }).as_array()
	tcs := (msgs[2].as_map()['tool_calls'] or { panic('missing tool_calls') }).as_array()
	assert (tcs[0].as_map()['id'] or { json2.Null{} }).str() == 'c00000001'
	assert (msgs[3].as_map()['tool_call_id'] or { json2.Null{} }).str() == 'c00000001'
}

fn test_agent_bounds_and_sanitization() {
	assert image_agent.clamp_agent_max_turns(0) == 0
	assert image_agent.clamp_agent_max_turns(-5) == 0
	assert image_agent.clamp_agent_max_turns(5) == 5
	assert image_agent.clamp_agent_max_turns(16) == 16
	assert image_agent.clamp_agent_max_turns(99) == 99
	assert image_agent.image_agent_total_deadline_ms == i64(24) * 60 * 60 * 1000
	assert image_agent.normalize_reasoning_effort('low') == 'low'
	assert image_agent.normalize_reasoning_effort('HIGH') == 'high'
	assert image_agent.normalize_reasoning_effort('none') == 'medium'
	assert image_agent.normalize_reasoning_effort('') == 'medium'
	assert image_agent.sanitize_agent_session_id('sess_01-ok.a') == 'sess_01-ok.a'
	assert image_agent.sanitize_agent_session_id('bad/id;rm').contains('/') == false
	// Anti-loop guards: parallel_diffusion_rejected and duplicate_tool_call (with key-order normalization).
	mut g := image_agent.ImageAgentSession{
		session_id: 'sess_guard_1'
	}
	assert image_agent.check_agent_tool_guards(mut g, 'run_diffusion_edit', '{"prompt":"a","steps":4}', 0) == none
	par := image_agent.check_agent_tool_guards(mut g, 'run_diffusion_edit', '{"prompt":"b"}', 1) or { panic('expected block') }
	assert !par.ok && par.error_code == 'parallel_diffusion_rejected'
	assert image_agent.check_agent_tool_guards(mut g, 'run_deterministic_ops', '{"ops":[]}', 1) == none
	image_agent.record_agent_mutating_call_fingerprint(mut g, 'run_diffusion_edit', '{"prompt":"a","steps":4}')
	dup := image_agent.check_agent_tool_guards(mut g, 'run_diffusion_edit', '{ "steps": 4, "prompt": "a" }', 0) or { panic('expected dup') }
	assert !dup.ok && dup.error_code == 'duplicate_tool_call'
	assert image_agent.check_agent_tool_guards(mut g, 'run_diffusion_edit', '{"prompt":"b","steps":4}', 0) == none
	image_agent.record_agent_mutating_call_fingerprint(mut g, 'run_layer_ops', '{"ops":[{"op":"stack.flatten"}]}')
	dup_l := image_agent.check_agent_tool_guards(mut g, 'run_layer_ops', '{"ops":[{"op":"stack.flatten"}]}', 0) or { panic('expected layer dup') }
	assert !dup_l.ok && dup_l.error_code == 'duplicate_tool_call'
}
