// Scope: Server-side tool detection, conversation derivation, auto-injection, and multi-wire tool loops.
// Targets: Chat, Responses, and Anthropic server-tool loops plus request and streaming guards.
// Invariants: deterministic conversation IDs, bounded result buffering, and clean tool-loop termination.
module server

import cognition
import config
import os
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
		assert is_server_tool(name), 'expected ${name} to be a server tool'
	}
	assert !is_server_tool('bash')
	assert !is_server_tool('read_file')
	assert !is_server_tool('')
}

fn test_derive_conversation_id() {
	assert derive_conversation_id('') == 'unknown'
	id1 := derive_conversation_id('conv-seed-1')
	id2 := derive_conversation_id('conv-seed-1')
	id3 := derive_conversation_id('conv-seed-2')
	assert id1.len == 16
	assert id1 == id2
	assert id1 != id3

	assert derive_conversation_id_from_msgs([
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
	]) == 'unknown'
	sys_id := derive_conversation_id_from_msgs([
		tokenizer.ChatMessage{
			role:    'system'
			content: 'You are a helpful assistant.'
		},
		tokenizer.ChatMessage{
			role:    'user'
			content: 'hi'
		},
	])
	assert sys_id == derive_conversation_id('You are a helpful assistant.')
	dev_id := derive_conversation_id_from_msgs([
		tokenizer.ChatMessage{
			role:    'developer'
			content: 'Dev prompt'
		},
	])
	assert dev_id == derive_conversation_id('Dev prompt')
}

fn test_buffer_tool_result() {
	small := 'hello world'
	assert buffer_tool_result(small) == small

	big_text := strings.repeat(`A`, 60_000)
	trunc_text := buffer_tool_result(big_text)
	assert trunc_text.len < 20_000
	assert trunc_text.contains('TRUNCATED')
	assert trunc_text.contains('60000')

	big_json := '{"data":"' + strings.repeat(`B`, 60_000) + '"}'
	trunc_json := buffer_tool_result(big_json)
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
	autoinject_server_tools(mut req_off, 'chat', &cfg)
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
	autoinject_server_tools(mut req_chat, 'chat', &cfg)
	chat_tools := (req_chat['tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert chat_tools.len > 4

	// Responses shape
	mut req_resp := map[string]json2.Any{}
	req_resp['tools'] = json2.Any([json2.Any(existing_tool)])
	autoinject_server_tools(mut req_resp, 'responses', &cfg)
	resp_tools := (req_resp['tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert resp_tools.len > 4

	// Anthropic shape
	mut req_anth := map[string]json2.Any{}
	req_anth['tools'] = json2.Any([json2.Any(existing_tool)])
	autoinject_server_tools(mut req_anth, 'anthropic', &cfg)
	anth_tools := (req_anth['tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert anth_tools.len > 4
}

fn test_new_server_tool_context_and_execute() {
	cfg := make_test_tool_cfg()
	mut ctx := new_server_tool_context(&cfg)
	assert ctx.enabled

	dt := execute_server_tool(mut ctx, 'req-1', 'conv-1', 'get_current_datetime', '{}')
	dt_any := json2.decode[json2.Any](dt) or { panic('get_current_datetime invalid JSON: ${err}: ${dt}') }
	dt_obj := dt_any.as_map()
	assert (dt_obj['success'] or { json2.Any(false) }).bool(), 'get_current_datetime must succeed: ${dt}'
	assert (dt_obj['utc'] or { json2.Any('') }).str().len > 0

	stored := execute_server_tool(mut ctx, 'req-2', 'conv-1', 'store_memory', '{"content":"phase2 memory test","title":"p2"}')
	stored_any := json2.decode[json2.Any](stored) or { panic('store_memory invalid JSON: ${err}: ${stored}') }
	stored_obj := stored_any.as_map()
	assert (stored_obj['success'] or { json2.Any(false) }).bool(), 'store_memory must succeed: ${stored}'
	stored_key := (stored_obj['storage_key'] or { json2.Any('') }).str()
	assert stored_key.len > 0, 'store_memory must return non-empty storage_key: ${stored}'

	listed := execute_server_tool(mut ctx, 'req-3', 'conv-1', 'list_memories', '{}')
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

	unk := execute_server_tool(mut ctx, 'req-4', 'conv-1', 'nonexistent_tool', '{}')
	unk_any := json2.decode[json2.Any](unk) or { panic('unknown tool invalid JSON: ${err}: ${unk}') }
	unk_obj := unk_any.as_map()
	assert (unk_obj['error'] or { json2.Any('') }).str().contains('unknown server tool')
}

fn test_run_chat_server_tool_loop() {
	cfg := make_test_tool_cfg()
	mut ctx := new_server_tool_context(&cfg)

	out := run_chat_server_tool_loop(mut ctx, 'req-chat', 'conv-chat', true, fn (round int, appended []map[string]json2.Any) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              ''
				finish_reason:     'tool_calls'
				tool_calls:        [
					ServerToolCallItem{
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
		return ServerToolRoundResult{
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
	mixed := run_chat_server_tool_loop(mut ctx, 'req-mix', 'conv-mix', false, fn (round int, _ []map[string]json2.Any) ServerToolRoundResult {
		return ServerToolRoundResult{
			finish_reason: 'tool_calls'
			tool_calls:    [
				ServerToolCallItem{
					id:        'c1'
					name:      'get_current_datetime'
					args_json: '{}'
				},
				ServerToolCallItem{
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
	mut ctx := new_server_tool_context(&cfg)

	out := run_responses_server_tool_loop(mut ctx, 'req-resp', 'conv-resp', true, fn (round int, appended []map[string]json2.Any, seq int, out_idx int) ServerToolRoundResult {
		if round == 0 {
			assert seq == 0
			assert out_idx == 0
			return ServerToolRoundResult{
				finish_reason: 'tool_calls'
				tool_calls:    [
					ServerToolCallItem{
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
		return ServerToolRoundResult{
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
	mut ctx := new_server_tool_context(&cfg)

	out := run_anthropic_server_tool_loop(mut ctx, 'req-anth', 'conv-anth', true, fn (round int, appended []map[string]json2.Any) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				finish_reason: 'tool_use'
				tool_calls:    [
					ServerToolCallItem{
						id:        'toolu_1'
						name:      'get_current_datetime'
						args_json: '{}'
					},
				]
			}
		}
		assert appended.len == 2
		return ServerToolRoundResult{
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
	mut ctx := new_server_tool_context(&cfg)

	res := run_request_and_stream_guards(mut ctx, &ServerGuardInput{
		session_id:        'sess-guard-1'
		prompt_tokens:     1000
		response_text:     'Valid answer'
		finish_reason:     'stop'
		require_non_empty: true
		loop_msgs:         [
			cognition.LoopTurnMsg{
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
}
