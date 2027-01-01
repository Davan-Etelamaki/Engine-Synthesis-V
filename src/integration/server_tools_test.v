// Scope: Server-side tool detection, conversation derivation, auto-injection, and multi-wire tool loops.
// Targets: Chat, Responses, and Anthropic server-tool loops plus request and streaming guards.
// Invariants: deterministic conversation IDs, bounded result buffering, and clean tool-loop termination.
module integration

import cognition.consensus
import config
import os
import server.infra
import server.security
import server.web_tools
import strings
import tokenizer
import x.json2

fn make_test_tool_cfg() config.RuntimeConfig {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_server_tools_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = true
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	return cfg
}

fn test_is_server_tool() {
	for name in ['web_search', 'web_fetch', 'get_current_datetime', 'retrieve_stored_message',
		'search_stored_messages', 'store_memory', 'list_memories', 'delete_memory'] {
		assert security.is_server_tool(name), 'expected ${name} to be a server tool'
	}
	assert !security.is_server_tool('bash')
	assert !security.is_server_tool('read_file')
	assert !security.is_server_tool('')
}

fn test_derive_conversation_id() {
	assert web_tools.derive_conversation_id('') == 'unknown'
	id1 := web_tools.derive_conversation_id('conv-seed-1')
	id2 := web_tools.derive_conversation_id('conv-seed-1')
	id3 := web_tools.derive_conversation_id('conv-seed-2')
	assert id1.len == 16
	assert id1 == id2
	assert id1 != id3

	assert web_tools.derive_conversation_id_from_msgs([
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
	]) == 'unknown'
	sys_id := web_tools.derive_conversation_id_from_msgs([
		tokenizer.ChatMessage{
			role:    'system'
			content: 'You are a helpful assistant.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
	])
	assert sys_id == web_tools.derive_conversation_id('You are a helpful assistant.')
	dev_id := web_tools.derive_conversation_id_from_msgs([
		tokenizer.ChatMessage{
			role:    'developer'
			content: 'Dev prompt'
		},
	])
	assert dev_id == web_tools.derive_conversation_id('Dev prompt')
}

fn test_buffer_tool_result() {
	small := 'hello world'
	assert web_tools.buffer_tool_result(small) == small

	big_text := strings.repeat(`A`, 60_000)
	trunc_text := web_tools.buffer_tool_result(big_text)
	assert trunc_text.len < 20_000
	assert trunc_text.contains('TRUNCATED')
	assert trunc_text.contains('60000')

	big_json := '{"data":"' + strings.repeat(`B`, 60_000) + '"}'
	trunc_json := web_tools.buffer_tool_result(big_json)
	decoded := json2.decode[json2.Any](trunc_json) or {
		assert false, 'truncated JSON must remain valid JSON: ${err}'
		return
	}
	m := decoded.as_map()
	assert (m['truncated'] or { json2.Any(false) }).bool() == true
	assert (m['original_size'] or { json2.Any(0) }).int() == big_json.len
}

fn test_autoinject_server_tools() {
	mut cfg := make_test_tool_cfg()

	// Disabled config skips injection
	cfg.server_tools_enabled = false
	mut req_off := map[string]json2.Any{}
	req_off['tools'] = json2.Any([]json2.Any{})
	web_tools.autoinject_server_tools(mut req_off, 'chat', &cfg)
	assert (req_off['tools'] or { json2.Any([]json2.Any{}) }).as_array().len == 0

	// Enabled config with chat shape and non-empty tools injects web+datetime+memory
	cfg.server_tools_enabled = true
	mut existing_fn := map[string]json2.Any{}
	existing_fn['name'] = json2.Any('custom_tool')
	mut existing_tool := map[string]json2.Any{}
	existing_tool['type'] = json2.Any('function')
	existing_tool['function'] = json2.Any(existing_fn)

	mut req_chat := map[string]json2.Any{}
	req_chat['tools'] = json2.Any([json2.Any(existing_tool)])
	web_tools.autoinject_server_tools(mut req_chat, 'chat', &cfg)
	chat_tools := (req_chat['tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert chat_tools.len > 4

	// Responses shape
	mut req_resp := map[string]json2.Any{}
	req_resp['tools'] = json2.Any([json2.Any(existing_tool)])
	web_tools.autoinject_server_tools(mut req_resp, 'responses', &cfg)
	resp_tools := (req_resp['tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert resp_tools.len > 4

	// Anthropic shape
	mut req_anth := map[string]json2.Any{}
	req_anth['tools'] = json2.Any([json2.Any(existing_tool)])
	web_tools.autoinject_server_tools(mut req_anth, 'anthropic', &cfg)
	anth_tools := (req_anth['tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert anth_tools.len > 4
}

fn test_new_server_tool_context_and_execute() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	assert ctx.enabled

	dt := web_tools.execute_server_tool(mut ctx, 'req-1', 'conv-1', 'get_current_datetime', '{}')
	dt_any := json2.decode[json2.Any](dt) or { panic('get_current_datetime invalid JSON: ${err}: ${dt}') }
	dt_obj := dt_any.as_map()
	assert (dt_obj['success'] or { json2.Any(false) }).bool(), 'get_current_datetime must succeed: ${dt}'
	assert (dt_obj['utc'] or { json2.Any('') }).str().len > 0

	stored := web_tools.execute_server_tool(mut ctx, 'req-2', 'conv-1', 'store_memory', '{"content":"phase2 memory test","title":"p2"}')
	stored_any := json2.decode[json2.Any](stored) or { panic('store_memory invalid JSON: ${err}: ${stored}') }
	stored_obj := stored_any.as_map()
	assert (stored_obj['success'] or { json2.Any(false) }).bool(), 'store_memory must succeed: ${stored}'
	stored_key := (stored_obj['storage_key'] or { json2.Any('') }).str()
	assert stored_key.len > 0, 'store_memory must return non-empty storage_key: ${stored}'

	listed := web_tools.execute_server_tool(mut ctx, 'req-3', 'conv-1', 'list_memories', '{}')
	listed_any := json2.decode[json2.Any](listed) or { panic('list_memories invalid JSON: ${err}: ${listed}') }
	listed_obj := listed_any.as_map()
	assert (listed_obj['success'] or { json2.Any(false) }).bool(), 'list_memories must succeed: ${listed}'
	results := (listed_obj['results'] or { json2.Any([]json2.Any{}) }).as_array()
	mut found_key := false
	for item in results {
		item_obj := item.as_map()
		if (item_obj['storage_key'] or { json2.Any('') }).str() == stored_key {
			found_key = true
			break
		}
	}
	assert found_key, 'list_memories must contain stored storage_key=${stored_key}: ${listed}'

	unk := web_tools.execute_server_tool(mut ctx, 'req-4', 'conv-1', 'nonexistent_tool', '{}')
	unk_any := json2.decode[json2.Any](unk) or { panic('unknown tool invalid JSON: ${err}: ${unk}') }
	unk_obj := unk_any.as_map()
	assert (unk_obj['error'] or { json2.Any('') }).str().contains('unknown server tool')
}

fn test_run_chat_server_tool_loop() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})

	out := web_tools.run_chat_server_tool_loop(mut ctx, 'req-chat', 'conv-chat', true, fn (round int, appended []map[string]json2.Any) web_tools.ServerToolRoundResult {
		if round == 0 {
			return web_tools.ServerToolRoundResult{
				text:              ''
				finish_reason:     'tool_calls'
				tool_calls:        [
					web_tools.ServerToolCallItem{
						id:        'call_1'
						name:      'get_current_datetime'
						args_json: '{}'
					},
				]
				prompt_tokens:     10
				completion_tokens: 5
			}
		}
		assert appended.len == 2
		return web_tools.ServerToolRoundResult{
			text:              'Done.'
			finish_reason:     'stop'
			prompt_tokens:     20
			completion_tokens: 7
		}
	})
	assert out.rounds == 2
	assert out.text == 'Done.'
	assert out.prompt_tokens == 30
	assert out.completion_tokens == 12
	assert out.notices.len == 1
	assert out.executed_tools == ['get_current_datetime']

	// Mixed server+client batch passes through on round 0
	mixed := web_tools.run_chat_server_tool_loop(mut ctx, 'req-mix', 'conv-mix', false, fn (round int, _ []map[string]json2.Any) web_tools.ServerToolRoundResult {
		return web_tools.ServerToolRoundResult{
			finish_reason: 'tool_calls'
			tool_calls:    [
				web_tools.ServerToolCallItem{
					id:        'c1'
					name:      'get_current_datetime'
					args_json: '{}'
				},
				web_tools.ServerToolCallItem{
					id:        'c2'
					name:      'client_tool'
					args_json: '{}'
				},
			]
		}
	})
	assert mixed.rounds == 1
	assert mixed.executed_tools.len == 0
}

fn test_run_responses_server_tool_loop() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})

	out := web_tools.run_responses_server_tool_loop(mut ctx, 'req-resp', 'conv-resp', true, fn (round int, appended []map[string]json2.Any, seq int, out_idx int) web_tools.ServerToolRoundResult {
		if round == 0 {
			assert seq == 0
			assert out_idx == 0
			return web_tools.ServerToolRoundResult{
				finish_reason: 'tool_calls'
				tool_calls:    [
					web_tools.ServerToolCallItem{
						id:        'fc_1'
						name:      'get_current_datetime'
						args_json: '{}'
					},
				]
			}
		}
		assert appended.len == 2
		assert seq > 0
		assert out_idx > 0
		return web_tools.ServerToolRoundResult{
			text:          'Responses done.'
			finish_reason: 'stop'
		}
	})
	assert out.rounds == 2
	assert out.text == 'Responses done.'
	assert out.notices.len == 1
	assert out.notices[0].contains('get_current_datetime')
}

fn test_run_anthropic_server_tool_loop() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})

	out := web_tools.run_anthropic_server_tool_loop(mut ctx, 'req-anth', 'conv-anth', true, fn (round int, appended []map[string]json2.Any) web_tools.ServerToolRoundResult {
		if round == 0 {
			return web_tools.ServerToolRoundResult{
				finish_reason: 'tool_use'
				tool_calls:    [
					web_tools.ServerToolCallItem{
						id:        'toolu_1'
						name:      'get_current_datetime'
						args_json: '{}'
					},
				]
			}
		}
		assert appended.len == 2
		return web_tools.ServerToolRoundResult{
			text:          'Anthropic done.'
			finish_reason: 'end_turn'
		}
	})
	assert out.rounds == 2
	assert out.text == 'Anthropic done.'
	assert out.notices.len == 1
}

fn test_run_request_and_stream_guards() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})

	res := web_tools.run_request_and_stream_guards(mut ctx, &web_tools.ServerGuardInput{
		session_id:        'sess-guard-1'
		prompt_tokens:     1000
		response_text:     'Valid answer'
		finish_reason:     'stop'
		require_non_empty: true
		loop_msgs:         [
			consensus.LoopTurnMsg{
				role:    'user'
				content: 'hello'
			},
		]
		shell_arg_key:     'command'
		shell_arg_val:     'echo hello'
		shell_repeated:    false
		image_bytes:       []u8{len: 16, init: 0}
		stream_path:       '/v1/chat/completions'
		stream_kind:       'sse'
		stream_model:      'test-model'
		stream_elapsed_s:  0.1
		stream_chunks:     1
		stream_last_ev:    'delta'
		stream_preview:    'hi'
		stream_failed:     false
	})
	assert res.audit_passed
	assert !res.spiral_suspect
	assert !res.image_ok
	assert res.image_note.len > 0
	assert res.receipts.any(it.contains('"guard":"image_guard"'))

	// Reject mode must fail audit_passed and propagate image_note into audit_reasons.
	mut rej_cfg := make_test_tool_cfg()
	rej_cfg.image_guard_mode = 'reject'
	mut rej_ctx := web_tools.new_server_tool_context_with_cfg(&rej_cfg, &web_tools.WebToolsConfig{})
	rej_res := web_tools.run_request_and_stream_guards(mut rej_ctx, &web_tools.ServerGuardInput{
		session_id:     'sess-guard-rej'
		response_text:  'Valid answer'
		finish_reason:  'stop'
		shell_arg_key:  'command'
		shell_arg_val:  'grep foo(bar file.txt'
		shell_repeated: true
		image_bytes:    []u8{len: 16, init: 0}
	})
	assert !rej_res.audit_passed
	assert !rej_res.image_ok
	assert rej_res.audit_reasons.any(it == rej_res.image_note)
	assert rej_res.receipts.any(it.contains('"guard":"image_guard"'))
	assert rej_res.shell_healed
	assert rej_res.healed_shell_val == 'grep foo(bar file.txt)'
	assert rej_res.receipts.any(it.contains('"guard":"shell_regex_heal"'))
}

fn test_server_tool_regressions_schema_errors_env_and_followup_extras() {
	// 1. is_server_tool normalizes whitespace and homoglyph/bidi characters.
	assert security.is_server_tool('  web_search  ')
	assert security.is_server_tool('g\u0435t_curr\u0435nt_d\u0430t\u0435tim\u0435')

	// 2. autoinject_server_tools injects all 5 memory tools including list_memories and delete_memory.
	mut cfg := make_test_tool_cfg()
	mut existing_fn := map[string]json2.Any{}
	existing_fn['name'] = json2.Any('custom_tool')
	mut existing_tool := map[string]json2.Any{}
	existing_tool['type'] = json2.Any('function')
	existing_tool['function'] = json2.Any(existing_fn)
	for call_type in ['chat', 'responses', 'anthropic'] {
		mut req := map[string]json2.Any{}
		req['tools'] = json2.Any([json2.Any(existing_tool)])
		web_tools.autoinject_server_tools(mut req, call_type, &cfg)
		names := web_tools.extract_tool_names_from_any((req['tools'] or { json2.Any([]json2.Any{}) }).as_array())
		for expected in ['web_search', 'web_fetch', 'get_current_datetime',
			'retrieve_stored_message', 'search_stored_messages', 'store_memory', 'list_memories',
			'delete_memory'] {
			assert expected in names, 'missing ${expected} in ${call_type} autoinject: ${names}'
		}
	}

	// 3. tool_result_indicates_error catches structured tool errors (incl. ssrf_refused).
	assert web_tools.tool_result_indicates_error('{"success":false,"error_code":"ssrf_refused","error":"fetch refused"}')
	assert web_tools.tool_result_indicates_error('{"error":"unknown server tool"}')
	assert !web_tools.tool_result_indicates_error('{"success":true,"results":[]}')
	assert !web_tools.tool_result_indicates_error('plain text ok')

	// 4. execute_server_tool handles nil memory_store and nil search_cache without panicking.
	mut nil_ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	nil_ctx.memory_store = unsafe { nil }
	nil_ctx.search_cache = unsafe { nil }
	mem_err := web_tools.execute_server_tool(mut nil_ctx, 'req-nil', 'conv-nil', 'list_memories', '{}')
	assert web_tools.tool_result_indicates_error(mem_err)
	assert mem_err.contains('memory store unavailable')
	ws_err := web_tools.execute_server_tool(mut nil_ctx, 'req-nil-ws', 'conv-nil', 'web_search', '{}')
	assert web_tools.tool_result_indicates_error(ws_err)
	assert nil_ctx.search_cache != unsafe { nil }

	// 5. resolve_web_tools_config honors injected WebToolsConfig when RuntimeConfig fields are empty,
	//    and lets non-empty RuntimeConfig fields take precedence.
	mut env_cfg := config.RuntimeConfig{
		searxng_url:            ''
		web_fetch_allowed_nets: ''
		obscura_bin:            ''
	}
	inj_cfg := web_tools.WebToolsConfig{
		searxng_url:  'http://127.0.0.1:8899'
		allowed_nets: '127.0.0.0/8'
		obscura_bin:  '/usr/local/bin/obscura-test'
	}
	resolved := web_tools.resolve_web_tools_config(&env_cfg, &inj_cfg)
	assert resolved.searxng_url == 'http://127.0.0.1:8899'
	assert resolved.allowed_nets == '127.0.0.0/8'
	assert resolved.obscura_bin == '/usr/local/bin/obscura-test'
	override_cfg := config.RuntimeConfig{
		searxng_url:            'http://127.0.0.1:9900'
		web_fetch_allowed_nets: '10.0.0.0/8'
		obscura_bin:            '/usr/local/bin/obscura-override'
	}
	resolved_ov := web_tools.resolve_web_tools_config(&override_cfg, &inj_cfg)
	assert resolved_ov.searxng_url == 'http://127.0.0.1:9900'
	assert resolved_ov.allowed_nets == '10.0.0.0/8'
	assert resolved_ov.obscura_bin == '/usr/local/bin/obscura-override'

	// 6. followup_round_extras clears override_prompt_ids and preserves/falls back request_id.
	base_extras := infra.RequestForwardExtras{
		override_prompt_ids: [u32(1), 2, 3]
		request_id:          'req-orig'
	}
	next_extras := web_tools.followup_round_extras(&base_extras, 'req-fallback')
	assert next_extras.override_prompt_ids.len == 0
	assert next_extras.request_id == 'req-orig'

	empty_id_extras := infra.RequestForwardExtras{
		override_prompt_ids: [u32(42)]
	}
	next_fb := web_tools.followup_round_extras(&empty_id_extras, 'req-fallback')
	assert next_fb.override_prompt_ids.len == 0
	assert next_fb.request_id == 'req-fallback'
}

fn test_run_python_is_removed_and_default_denied() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	assert !security.is_server_tool('run_python')
	raw := web_tools.execute_server_tool(mut ctx, 'req-py', 'conv-py', 'run_python', '{"code":"print(1)"}')
	obj := json2.decode[json2.Any](raw) or { panic('invalid JSON: ${err}: ${raw}') }.as_map()
	assert (obj['error'] or { json2.Any('') }).str().contains('unknown server tool')
}

fn test_run_chat_server_tool_loop_uses_args_for_loop_guard() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})

	// 3 distinct-arg calls to the same server tool across rounds must ALL execute without tripping loop guard.
	distinct_out := web_tools.run_chat_server_tool_loop(mut ctx, 'req-distinct', 'conv-distinct', false, fn (round int, _ []map[string]json2.Any) web_tools.ServerToolRoundResult {
		if round < 3 {
			return web_tools.ServerToolRoundResult{
				finish_reason: 'tool_calls'
				tool_calls:    [
					web_tools.ServerToolCallItem{
						id:        'c_${round}'
						name:      'retrieve_stored_message'
						args_json: '{"message_id":"msg_${round}"}'
					},
				]
			}
		}
		return web_tools.ServerToolRoundResult{
			text:          'all distinct ok'
			finish_reason: 'stop'
		}
	})
	assert distinct_out.executed_tools.len == 3
	assert distinct_out.text == 'all distinct ok'
	assert distinct_out.finish_reason == 'stop'

	// 3 identical-arg calls to the same server tool MUST trip the loop guard on the 3rd call.
	identical_out := web_tools.run_chat_server_tool_loop(mut ctx, 'req-ident', 'conv-ident', false, fn (round int, _ []map[string]json2.Any) web_tools.ServerToolRoundResult {
		return web_tools.ServerToolRoundResult{
			finish_reason: 'tool_calls'
			tool_calls:    [
				web_tools.ServerToolCallItem{
					id:        'ci_${round}'
					name:      'retrieve_stored_message'
					args_json: '{"message_id":"same_msg"}'
				},
			]
		}
	})
	assert identical_out.executed_tools.len == 2
	assert identical_out.finish_reason == 'stop'
}

fn test_responses_and_anthropic_tool_loops_detect_reordered_key_repeats() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})

	resp_out := web_tools.run_responses_server_tool_loop(mut ctx, 'req-rloop', 'conv-rloop', false, fn (round int, _ []map[string]json2.Any, _ int, _ int) web_tools.ServerToolRoundResult {
		if round == 0 {
			return web_tools.ServerToolRoundResult{
				finish_reason: 'tool_calls'
				tool_calls:    [
					web_tools.ServerToolCallItem{ id: 'r1', name: 'retrieve_stored_message', args_json: '{"a":1,"b":2}' },
					web_tools.ServerToolCallItem{ id: 'r2', name: 'retrieve_stored_message', args_json: '{"b":2,"a":1}' },
					web_tools.ServerToolCallItem{ id: 'r3', name: 'retrieve_stored_message', args_json: '{"a":1, "b":2}' },
					web_tools.ServerToolCallItem{ id: 'r4', name: 'retrieve_stored_message', args_json: '{"b":2, "a":1}' },
					web_tools.ServerToolCallItem{ id: 'r5', name: 'retrieve_stored_message', args_json: '{"a":1,"b":2}' },
					web_tools.ServerToolCallItem{ id: 'r6', name: 'retrieve_stored_message', args_json: '{"b":2,"a":1}' },
				]
			}
		}
		return web_tools.ServerToolRoundResult{ text: 'should not reach', finish_reason: 'stop' }
	})
	assert resp_out.executed_tools.len == 4
	assert resp_out.finish_reason == 'stop'
	assert resp_out.notices.any(it.contains('soft limit'))
	assert resp_out.notices.any(it.contains('hard stop'))

	anth_out := web_tools.run_anthropic_server_tool_loop(mut ctx, 'req-aloop', 'conv-aloop', false, fn (round int, _ []map[string]json2.Any) web_tools.ServerToolRoundResult {
		if round == 0 {
			return web_tools.ServerToolRoundResult{
				finish_reason: 'tool_use'
				tool_calls:    [
					web_tools.ServerToolCallItem{ id: 'a1', name: 'retrieve_stored_message', args_json: '{"a":1,"b":2}' },
					web_tools.ServerToolCallItem{ id: 'a2', name: 'retrieve_stored_message', args_json: '{"b":2,"a":1}' },
					web_tools.ServerToolCallItem{ id: 'a3', name: 'retrieve_stored_message', args_json: '{"a":1, "b":2}' },
					web_tools.ServerToolCallItem{ id: 'a4', name: 'retrieve_stored_message', args_json: '{"b":2, "a":1}' },
					web_tools.ServerToolCallItem{ id: 'a5', name: 'retrieve_stored_message', args_json: '{"a":1,"b":2}' },
				]
			}
		}
		return web_tools.ServerToolRoundResult{ text: 'should not reach', finish_reason: 'stop' }
	})
	assert anth_out.executed_tools.len == 4
	assert anth_out.finish_reason == 'stop'
	assert anth_out.notices.any(it.contains('soft limit'))
	assert anth_out.notices.any(it.contains('hard stop'))
}

fn test_execute_server_tool_exposure_validation_and_error_normalization() {
	cfg := make_test_tool_cfg()
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	for bad in ['admin', 'system', 'all_tools', 'wildcard_exec'] {
		raw := web_tools.execute_server_tool(mut ctx, 'req-exp', 'conv-exp', bad, '{}')
		obj := json2.decode[json2.Any](raw) or { panic('invalid JSON: ${err}: ${raw}') }.as_map()
		assert !(obj['success'] or { json2.Any(true) }).bool()
		err_s := (obj['error'] or { json2.Any('') }).str()
		assert err_s == 'tool_name_reserved' || err_s == 'tool_name_banned_prefix'
	}
	huge := 'Bearer secret_tok_987654 ' + 'E'.repeat(1000)
	norm_json := web_tools.sanitize_failed_server_tool_result('{"success":false,"error":${infra.jstr(huge)}}', true)
	obj := json2.decode[json2.Any](norm_json) or { panic('invalid JSON: ${err}: ${norm_json}') }.as_map()
	assert !(obj['success'] or { json2.Any(true) }).bool()
	err_msg := (obj['error'] or { json2.Any('') }).str()
	assert !err_msg.contains('secret_tok_987654')
	assert err_msg.contains('[REDACTED]')
	assert err_msg.contains('[truncated ')

	// hook_is_error derived from parsed error field must still flip success=false even when original_is_error=false.
	hook_json := web_tools.sanitize_failed_server_tool_result('{"success":true,"error":"hook failed"}', false)
	hook_obj := json2.decode[json2.Any](hook_json) or { panic('invalid JSON: ${err}: ${hook_json}') }.as_map()
	assert !(hook_obj['success'] or { json2.Any(true) }).bool()
	assert (hook_obj['error'] or { json2.Any('') }).str() == 'hook failed'
}
