module server

import cognition
import config
import crypto.sha256
import multimodal
import net
import os
import storage
import strings
import time
import tokenizer
import x.json2

const server_tool_result_max_bytes = 50_000
const server_tool_result_head_bytes = 12_500
const server_tool_result_tail_bytes = 5_000
const max_server_tool_depth = 4

pub struct ServerToolContext {
pub mut:
	memory_store   &storage.NativeMemoryStore
	search_cache   &WebSearchCache
	session_growth &cognition.SessionGrowthTracker
	loop_table     cognition.LoopBreakerTable
	cfg            config.RuntimeConfig
	web_cfg        WebToolsConfig
	guard_mode     string
	image_mode     multimodal.ImageGuardMode
	enabled        bool
}

pub struct ServerToolCallItem {
pub mut:
	id        string
	name      string
	args_json string
}

pub struct ServerToolRoundResult {
pub mut:
	text              string
	finish_reason     string
	tool_calls        []ServerToolCallItem
	prompt_tokens     int
	completion_tokens int
}

pub struct ServerToolLoopOutput {
pub mut:
	rounds            int
	text              string
	finish_reason     string
	tool_calls        []ServerToolCallItem
	prompt_tokens     int
	completion_tokens int
	notices           []string
	executed_tools    []string
}

pub struct ServerGuardInput {
pub:
	session_id        string
	prompt_tokens     int
	response_text     string
	finish_reason     string
	require_non_empty bool
	tools             []cognition.ParsedToolCall
	loop_msgs         []cognition.LoopTurnMsg
	shell_arg_key     string
	shell_arg_val     string
	shell_repeated    bool
	image_bytes       []u8
	stream_path       string
	stream_kind       string
	stream_model      string
	stream_elapsed_s  f64
	stream_chunks     int
	stream_last_ev    string
	stream_preview    string
	stream_failed     bool
}

pub struct ServerGuardResult {
pub mut:
	spiral_suspect   bool
	audit_passed     bool
	audit_reasons    []string
	loop_action      string
	healed_shell_val string
	shell_healed     bool
	image_ok         bool = true
	image_note       string
	receipts         []string
}

fn env_or_default(primary string, env_keys []string, fallback string) string {
	if primary.trim_space().len > 0 {
		return primary.trim_space()
	}
	for k in env_keys {
		v := os.getenv(k).trim_space()
		if v.len > 0 {
			return v
		}
	}
	return fallback
}

pub fn new_server_tool_context(cfg config.RuntimeConfig) &ServerToolContext {
	data_dir := env_or_default(cfg.memory_data_dir, ['ES_MEMORY_DATA_DIR'], os.join_path(os.temp_dir(),
		'esv_memory'))
	searxng_url := env_or_default(cfg.searxng_url, ['SEARXNG_API_BASE', 'ES_SEARXNG_URL'], '')
	allowed_nets := env_or_default(cfg.web_fetch_allowed_nets, ['WEB_FETCH_ALLOWED_NETS',
		'ES_WEB_FETCH_ALLOWED_NETS'], '')
	obscura_bin := env_or_default(cfg.obscura_bin, ['ES_OBSCURA_BIN'], '')
	mut store := storage.new_native_memory_store(data_dir) or {
		fallback_dir := os.join_path(os.temp_dir(), 'esv_memory_fallback')
		storage.new_native_memory_store(fallback_dir) or { &storage.NativeMemoryStore{} }
	}
	store.cleanup_expired(false)
	store.compact() or {}
	return &ServerToolContext{
		memory_store:   store
		search_cache:   &WebSearchCache{}
		session_growth: cognition.new_session_growth_tracker()
		loop_table:     cognition.LoopBreakerTable{}
		cfg:            cfg
		web_cfg:        WebToolsConfig{
			searxng_url:  searxng_url
			allowed_nets: allowed_nets
			obscura_bin:  obscura_bin
		}
		guard_mode:     cfg.guard_score_mode
		image_mode:     multimodal.parse_image_guard_mode(cfg.image_guard_mode)
		enabled:        cfg.server_tools_enabled
	}
}

fn (mut h Handler) get_tool_ctx() &ServerToolContext {
	cfg := h.cfg_store.snapshot()
	if h.tool_ctx == unsafe { nil } {
		h.tool_ctx = new_server_tool_context(cfg)
	} else {
		h.tool_ctx.cfg = cfg
		h.tool_ctx.enabled = cfg.server_tools_enabled
		h.tool_ctx.guard_mode = cfg.guard_score_mode
		h.tool_ctx.image_mode = multimodal.parse_image_guard_mode(cfg.image_guard_mode)
	}
	return h.tool_ctx
}

pub fn is_server_tool(name string) bool {
	return match name {
		'web_search', 'web_fetch', 'get_current_datetime', 'retrieve_stored_message',
		'search_stored_messages', 'store_memory', 'list_memories', 'delete_memory' {
			true
		}
		else {
			false
		}
	}
}

pub fn buffer_tool_result(raw string) string {
	if raw.len <= server_tool_result_max_bytes {
		return raw
	}
	head_end := if server_tool_result_head_bytes < raw.len {
		server_tool_result_head_bytes
	} else {
		raw.len
	}
	tail_start := if raw.len > server_tool_result_tail_bytes {
		raw.len - server_tool_result_tail_bytes
	} else {
		0
	}
	head := raw[..head_end]
	tail := raw[tail_start..]
	trimmed := raw.trim_space()
	if trimmed.starts_with('{') || trimmed.starts_with('[') {
		mut obj := map[string]json2.Any{}
		obj['truncated'] = json2.Any(true)
		obj['original_size'] = json2.Any(raw.len)
		obj['note'] = json2.Any('Result truncated to fit context budget.')
		obj['head'] = json2.Any(head)
		obj['tail'] = json2.Any(tail)
		return json2.Any(obj).json_str()
	}
	return '${head}\n\n... [TRUNCATED: original_size=${raw.len} bytes, showing head ${head.len} + tail ${tail.len} bytes] ...\n\n${tail}'
}

pub fn derive_conversation_id(seed string) string {
	if seed.len == 0 {
		return 'unknown'
	}
	h := sha256.hexhash(seed)
	if h.len >= 16 {
		return h[..16]
	}
	return h
}

pub fn derive_conversation_id_from_msgs(msgs []tokenizer.ChatMessage) string {
	for m in msgs {
		if (m.role == 'system' || m.role == 'developer') && m.content.trim_space().len > 0 {
			return derive_conversation_id(m.content)
		}
	}
	return 'unknown'
}

fn extract_tool_names_from_any(tools []json2.Any) []string {
	mut names := []string{}
	for item in tools {
		m := item.as_map()
		if fn_val := m['function'] {
			fn_map := fn_val.as_map()
			if nv := fn_map['name'] {
				n := nv.str()
				if n.len > 0 {
					names << n
					continue
				}
			}
		}
		if nv := m['name'] {
			n := nv.str()
			if n.len > 0 {
				names << n
			}
		}
	}
	return names
}

fn make_memory_tool_schema(name string, desc string, props map[string]json2.Any, required []json2.Any, call_type string) json2.Any {
	mut schema := map[string]json2.Any{}
	schema['type'] = json2.Any('object')
	schema['properties'] = json2.Any(props)
	schema['required'] = json2.Any(required)

	if call_type == 'anthropic' {
		mut out := map[string]json2.Any{}
		out['name'] = json2.Any(name)
		out['description'] = json2.Any(desc)
		out['input_schema'] = json2.Any(schema)
		return json2.Any(out)
	}
	if call_type == 'responses' {
		mut out := map[string]json2.Any{}
		out['type'] = json2.Any('function')
		out['name'] = json2.Any(name)
		out['description'] = json2.Any(desc)
		out['parameters'] = json2.Any(schema)
		return json2.Any(out)
	}
	mut fn_obj := map[string]json2.Any{}
	fn_obj['name'] = json2.Any(name)
	fn_obj['description'] = json2.Any(desc)
	fn_obj['parameters'] = json2.Any(schema)
	mut out := map[string]json2.Any{}
	out['type'] = json2.Any('function')
	out['function'] = json2.Any(fn_obj)
	return json2.Any(out)
}

fn make_str_prop(desc string) json2.Any {
	mut p := map[string]json2.Any{}
	p['type'] = json2.Any('string')
	p['description'] = json2.Any(desc)
	return json2.Any(p)
}

fn append_memory_tools(mut tools []json2.Any, call_type string) {
	mut p_ret := map[string]json2.Any{}
	p_ret['storage_key'] = make_str_prop('The storage key of the message to retrieve.')
	tools << make_memory_tool_schema('retrieve_stored_message', 'Retrieve a previously stored message or memory by storage_key.',
		p_ret, [json2.Any('storage_key')], call_type)

	mut p_search := map[string]json2.Any{}
	p_search['query'] = make_str_prop('Search query for stored messages or memories.')
	tools << make_memory_tool_schema('search_stored_messages', 'Search stored messages and memories by keyword query.',
		p_search, [json2.Any('query')], call_type)

	mut p_store := map[string]json2.Any{}
	p_store['content'] = make_str_prop('The text content to store in memory.')
	p_store['title'] = make_str_prop('Optional short title for the memory.')
	tools << make_memory_tool_schema('store_memory', 'Store a fact, note, or message in persistent server memory.',
		p_store, [json2.Any('content')], call_type)
}

pub fn autoinject_server_tools(mut req_map map[string]json2.Any, call_type string, cfg config.RuntimeConfig) {
	if !cfg.server_tools_enabled {
		return
	}
	tools_val := req_map['tools'] or { return }
	if tools_val is json2.Null {
		return
	}
	mut tools := tools_val.as_array()
	had_nonempty_tools := tools.len > 0
	inject_web_and_datetime_tools(mut tools, call_type)
	if had_nonempty_tools {
		existing_names := extract_tool_names_from_any(tools)
		if !storage.has_memory_tool_name(existing_names) {
			append_memory_tools(mut tools, call_type)
		}
	}
	req_map['tools'] = json2.Any(tools)
}

pub fn execute_server_tool(mut ctx ServerToolContext, req_id string, conv_id string, name string, args_json string) string {
	t0 := time.now()
	mut raw := ''
	mut ok := true
	match name {
		'web_search' {
			raw = execute_web_search(args_json, ctx.web_cfg, mut ctx.search_cache)
		}
		'web_fetch' {
			raw = execute_web_fetch(args_json, ctx.web_cfg)
		}
		'get_current_datetime' {
			raw = execute_get_current_datetime()
		}
		'retrieve_stored_message', 'search_stored_messages', 'store_memory', 'list_memories',
		'delete_memory' {
			raw = ctx.memory_store.execute_memory_tool(name, args_json, conv_id)
		}
		else {
			ok = false
			raw = '{"error":"unknown server tool: ${name}"}'
		}
	}
	buffered := buffer_tool_result(raw)
	elapsed_ms := (time.now() - t0).milliseconds()
	log_tool_execution(req_id, conv_id, name, ok, elapsed_ms)
	return buffered
}

fn all_calls_are_server_tools(calls []ServerToolCallItem) bool {
	if calls.len == 0 {
		return false
	}
	for c in calls {
		if !is_server_tool(c.name) {
			return false
		}
	}
	return true
}

fn sanitize_tool_args_preview(args_json string) string {
	clean := args_json.replace('\n', ' ').replace('\r', ' ').trim_space()
	if clean.len > 120 {
		return clean[..120] + '...'
	}
	return clean
}

pub fn run_chat_server_tool_loop(mut ctx ServerToolContext, req_id string, conv_id string, streaming bool, run_round fn (int, []map[string]json2.Any) ServerToolRoundResult) ServerToolLoopOutput {
	mut out := ServerToolLoopOutput{}
	mut appended_msgs := []map[string]json2.Any{}
	for round in 0 .. max_server_tool_depth {
		res := run_round(round, appended_msgs)
		out.rounds = round + 1
		out.text = res.text
		out.finish_reason = res.finish_reason
		out.tool_calls = res.tool_calls.clone()
		out.prompt_tokens += res.prompt_tokens
		out.completion_tokens += res.completion_tokens

		if res.finish_reason != 'tool_calls' || !all_calls_are_server_tools(res.tool_calls) {
			break
		}
		if round + 1 >= max_server_tool_depth {
			break
		}
		mut asst_calls := []json2.Any{}
		mut tool_msgs := []map[string]json2.Any{}
		for tc in res.tool_calls {
			if streaming {
				out.notices << '\n> 🔧 ${tc.name} …\n'
			}
			out.executed_tools << tc.name
			result_str := execute_server_tool(mut ctx, req_id, conv_id, tc.name, tc.args_json)

			mut fn_obj := map[string]json2.Any{}
			fn_obj['name'] = json2.Any(tc.name)
			fn_obj['arguments'] = json2.Any(tc.args_json)
			mut tc_obj := map[string]json2.Any{}
			tc_obj['id'] = json2.Any(tc.id)
			tc_obj['type'] = json2.Any('function')
			tc_obj['function'] = json2.Any(fn_obj)
			asst_calls << json2.Any(tc_obj)

			mut tmsg := map[string]json2.Any{}
			tmsg['role'] = json2.Any('tool')
			tmsg['tool_call_id'] = json2.Any(tc.id)
			tmsg['name'] = json2.Any(tc.name)
			tmsg['content'] = json2.Any(result_str)
			tool_msgs << tmsg
		}
		mut asst_msg := map[string]json2.Any{}
		asst_msg['role'] = json2.Any('assistant')
		asst_msg['content'] = json2.Any(res.text)
		asst_msg['tool_calls'] = json2.Any(asst_calls)
		appended_msgs << asst_msg
		for tm in tool_msgs {
			appended_msgs << tm
		}
		mut nudge := map[string]json2.Any{}
		nudge['role'] = json2.Any('user')
		nudge['content'] = json2.Any('Continue using the tool results above.')
		appended_msgs << nudge
	}
	return out
}

pub fn run_responses_server_tool_loop(mut ctx ServerToolContext, req_id string, conv_id string, streaming bool, run_round fn (int, []map[string]json2.Any, int, int) ServerToolRoundResult) ServerToolLoopOutput {
	mut out := ServerToolLoopOutput{}
	mut appended_items := []map[string]json2.Any{}
	mut seq_num := 0
	mut output_idx := 0
	for round in 0 .. max_server_tool_depth {
		res := run_round(round, appended_items, seq_num, output_idx)
		out.rounds = round + 1
		out.text = res.text
		out.finish_reason = res.finish_reason
		out.tool_calls = res.tool_calls.clone()
		out.prompt_tokens += res.prompt_tokens
		out.completion_tokens += res.completion_tokens
		seq_num++
		output_idx++

		if !all_calls_are_server_tools(res.tool_calls) {
			break
		}
		if round + 1 >= max_server_tool_depth {
			break
		}
		for tc in res.tool_calls {
			if streaming {
				preview := sanitize_tool_args_preview(tc.args_json)
				out.notices << '\n> 🔧 ${tc.name}(${preview})'
			}
			out.executed_tools << tc.name
			result_str := execute_server_tool(mut ctx, req_id, conv_id, tc.name, tc.args_json)

			mut fc_item := map[string]json2.Any{}
			fc_item['type'] = json2.Any('function_call')
			fc_item['call_id'] = json2.Any(tc.id)
			fc_item['name'] = json2.Any(tc.name)
			fc_item['arguments'] = json2.Any(tc.args_json)
			appended_items << fc_item

			mut out_item := map[string]json2.Any{}
			out_item['type'] = json2.Any('function_call_output')
			out_item['call_id'] = json2.Any(tc.id)
			out_item['output'] = json2.Any(result_str)
			appended_items << out_item
			seq_num += 2
			output_idx += 2
		}
	}
	return out
}

pub fn run_anthropic_server_tool_loop(mut ctx ServerToolContext, req_id string, conv_id string, streaming bool, run_round fn (int, []map[string]json2.Any) ServerToolRoundResult) ServerToolLoopOutput {
	mut out := ServerToolLoopOutput{}
	mut appended_msgs := []map[string]json2.Any{}
	for round in 0 .. max_server_tool_depth {
		res := run_round(round, appended_msgs)
		out.rounds = round + 1
		out.text = res.text
		out.finish_reason = res.finish_reason
		out.tool_calls = res.tool_calls.clone()
		out.prompt_tokens += res.prompt_tokens
		out.completion_tokens += res.completion_tokens

		if !all_calls_are_server_tools(res.tool_calls) {
			break
		}
		if round + 1 >= max_server_tool_depth {
			break
		}
		mut asst_blocks := []json2.Any{}
		mut user_blocks := []json2.Any{}
		for tc in res.tool_calls {
			if streaming {
				out.notices << '\n> 🔧 ${tc.name} …\n'
			}
			out.executed_tools << tc.name
			result_str := execute_server_tool(mut ctx, req_id, conv_id, tc.name, tc.args_json)

			mut tu := map[string]json2.Any{}
			tu['type'] = json2.Any('tool_use')
			tu['id'] = json2.Any(tc.id)
			tu['name'] = json2.Any(tc.name)
			tu['input'] = json2.decode[json2.Any](tc.args_json) or { json2.Any(map[string]json2.Any{}) }
			asst_blocks << json2.Any(tu)

			mut tr := map[string]json2.Any{}
			tr['type'] = json2.Any('tool_result')
			tr['tool_use_id'] = json2.Any(tc.id)
			tr['content'] = json2.Any(result_str)
			user_blocks << json2.Any(tr)
		}
		mut asst_msg := map[string]json2.Any{}
		asst_msg['role'] = json2.Any('assistant')
		asst_msg['content'] = json2.Any(asst_blocks)
		appended_msgs << asst_msg

		mut user_msg := map[string]json2.Any{}
		user_msg['role'] = json2.Any('user')
		user_msg['content'] = json2.Any(user_blocks)
		appended_msgs << user_msg
	}
	return out
}

pub fn run_request_and_stream_guards(mut ctx ServerToolContext, inp ServerGuardInput) ServerGuardResult {
	mut res := ServerGuardResult{
		audit_passed:     true
		healed_shell_val: inp.shell_arg_val
		image_ok:         true
	}
	now_ms := time.now().unix_milli()

	if inp.session_id.len > 0 && inp.prompt_tokens > 0 {
		res.spiral_suspect = ctx.session_growth.record_turn(inp.session_id, inp.prompt_tokens)
		if res.spiral_suspect {
			res.receipts << cognition.format_guard_receipt_jsonl(cognition.GuardReceipt{
				ts_ms:      now_ms
				guard:      'session_growth'
				action:     ctx.guard_mode
				session_id: inp.session_id
				reason:     'prompt_growth_spiral'
				detail:     'prompt_tokens=${inp.prompt_tokens}'
			})
		}
	}

	audit := cognition.audit_before_submit_with_reason(inp.response_text, inp.tools, inp.require_non_empty,
		inp.finish_reason)
	res.audit_passed = audit.passed
	res.audit_reasons = audit.failures.clone()
	if !audit.passed {
		res.receipts << cognition.format_guard_receipt_jsonl(cognition.GuardReceipt{
			ts_ms:      now_ms
			guard:      'pre_submit_audit'
			action:     ctx.guard_mode
			session_id: inp.session_id
			reason:     audit.failures.join(',')
			detail:     inp.finish_reason
		})
	}

	if inp.loop_msgs.len > 0 {
		dec := ctx.loop_table.check_with_session(inp.session_id, inp.loop_msgs)
		res.loop_action = dec.action
		if dec.action.len > 0 && dec.action != 'allow' {
			res.receipts << cognition.format_guard_receipt_jsonl(cognition.GuardReceipt{
				ts_ms:      now_ms
				guard:      'jev_loop_breaker'
				action:     res.loop_action
				session_id: inp.session_id
				reason:     dec.reason
			})
		}
	}

	if inp.shell_arg_key.len > 0 && inp.shell_arg_val.len > 0 {
		healed, did_heal := cognition.heal_shell_regex_imbalance(inp.shell_arg_key, inp.shell_arg_val,
			inp.shell_repeated)
		res.healed_shell_val = healed
		res.shell_healed = did_heal
	}

	if inp.image_bytes.len > 0 {
		img_ok, img_note := multimodal.guard_image_or_note(inp.image_bytes, ctx.image_mode)
		res.image_ok = img_ok
		res.image_note = img_note
	}

	if inp.stream_failed {
		log_stream_failure(inp.stream_path, inp.stream_kind, inp.stream_model, inp.stream_elapsed_s,
			inp.stream_chunks, inp.stream_last_ev, inp.stream_preview)
	}

	return res
}

fn (mut h Handler) prepare_server_tools_and_guards(mut req_map map[string]json2.Any, call_type string, path string) {
	cfg := h.cfg_store.snapshot()
	autoinject_server_tools(mut req_map, call_type, cfg)
	mut ctx := h.get_tool_ctx()
	seed := if mv := req_map['model'] { mv.str() } else { path }
	conv_id := derive_conversation_id(seed)
	_ = run_request_and_stream_guards(mut ctx, ServerGuardInput{
		session_id:  conv_id
		stream_path: path
	})
}

fn all_parsed_are_server_tools(tcs []cognition.ParsedToolCall) bool {
	if tcs.len == 0 {
		return false
	}
	for tc in tcs {
		if !is_server_tool(tc.name) {
			return false
		}
	}
	return true
}

fn parsed_tcs_to_server_items(tcs []cognition.ParsedToolCall, tools []tokenizer.ChatTool, id_prefix string) []ServerToolCallItem {
	mut items := []ServerToolCallItem{cap: tcs.len}
	for idx, tc in tcs {
		schema := find_tool_schema_json(tools, tc.name)
		args_json := cognition.normalize_tool_args_json(tc.args, schema)
		items << ServerToolCallItem{
			id:        '${id_prefix}_${idx}'
			name:      tc.name
			args_json: args_json
		}
	}
	return items
}

fn appended_json_to_chat_msgs(base []tokenizer.ChatMessage, appended []map[string]json2.Any) []tokenizer.ChatMessage {
	mut out := base.clone()
	for m in appended {
		role := (m['role'] or { json2.Any('user') }).str()
		if role == 'assistant' {
			mut tcs := []tokenizer.ChatToolCall{}
			if tc_any := m['tool_calls'] {
				for item in tc_any.as_array() {
					im := item.as_map()
					fn_m := (im['function'] or { json2.Any(map[string]json2.Any{}) }).as_map()
					tcs << tokenizer.ChatToolCall{
						id:        (im['id'] or { json2.Any('') }).str()
						call_type: 'function'
						name:      (fn_m['name'] or { json2.Any('') }).str()
						arguments: (fn_m['arguments'] or { json2.Any('{}') }).str()
					}
				}
			}
			out << tokenizer.ChatMessage{
				role:       'assistant'
				content:    (m['content'] or { json2.Any('') }).str()
				tool_calls: tcs
			}
		} else if role == 'tool' {
			out << tokenizer.ChatMessage{
				role:         'tool'
				name:         (m['name'] or { json2.Any('') }).str()
				tool_call_id: (m['tool_call_id'] or { json2.Any('') }).str()
				content:      (m['content'] or { json2.Any('') }).str()
			}
		} else if (m['type'] or { json2.Any('') }).str() == 'function_call' {
			out << tokenizer.ChatMessage{
				role:       'assistant'
				tool_calls: [
					tokenizer.ChatToolCall{
						id:        (m['call_id'] or { json2.Any('') }).str()
						call_type: 'function'
						name:      (m['name'] or { json2.Any('') }).str()
						arguments: (m['arguments'] or { json2.Any('{}') }).str()
					},
				]
			}
		} else if (m['type'] or { json2.Any('') }).str() == 'function_call_output' {
			out << tokenizer.ChatMessage{
				role:         'tool'
				tool_call_id: (m['call_id'] or { json2.Any('') }).str()
				content:      (m['output'] or { json2.Any('') }).str()
			}
		} else {
			out << tokenizer.ChatMessage{
				role:    role
				content: (m['content'] or { json2.Any('') }).str()
			}
		}
	}
	return out
}

fn collect_round_deltas(deltas []cognition.StreamDelta) (string, string, []cognition.ParsedToolCall) {
	mut content := ''
	mut reasoning := ''
	mut tcs := []cognition.ParsedToolCall{}
	for d in deltas {
		if d.content.len > 0 {
			content += d.content
		}
		if d.reasoning.len > 0 {
			reasoning += d.reasoning
		}
		if tc := d.tool_call {
			tcs << tc
		}
	}
	return content, reasoning, tcs
}

@[heap]
struct ServerLoopCaptureState {
pub mut:
	last_reasoning string
	last_tcs       []cognition.ParsedToolCall
}

@[heap]
struct StreamServerToolBuf {
pub mut:
	tcs []cognition.ParsedToolCall
}

fn (mut h Handler) maybe_run_chat_server_tools(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, fwd_extras RequestForwardExtras, req_id string, content_str string, reasoning_str string, mut parsed_tcs []cognition.ParsedToolCall, mut tc_json_list []string, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	cfg := h.cfg_store.snapshot()
	if !cfg.server_tools_enabled || finish_reason != 'tool_calls'
		|| !all_parsed_are_server_tools(parsed_tcs) {
		return content_str, reasoning_str, finish_reason, prompt_toks, comp_toks
	}
	mut ctx := h.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	init_text := content_str
	init_finish := finish_reason
	init_items := parsed_tcs_to_server_items(parsed_tcs, tools, 'call_${req_id}')
	init_pt := prompt_toks
	init_ct := comp_toks
	mut st := &ServerLoopCaptureState{
		last_reasoning: reasoning_str
		last_tcs:       parsed_tcs.clone()
	}

	out := run_chat_server_tool_loop(mut ctx, req_id, conv_id, false, fn [mut h, msgs, tools, enable_think, preserve_think, custom_tpl, params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras, req_id, init_text, init_finish, init_items, init_pt, init_ct, mut st] (round int, appended []map[string]json2.Any) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              init_text
				finish_reason:     init_finish
				tool_calls:        init_items
				prompt_tokens:     init_pt
				completion_tokens: init_ct
			}
		}
		round_msgs := appended_json_to_chat_msgs(msgs, appended)
		prompt := tokenizer.render_chat_prompt(round_msgs, tools, enable_think, preserve_think,
			custom_tpl)
		deltas, pt, ct, _, _, raw_fr, _, _, _, _ := h.run_scheduled_request_with_cache(prompt,
			params, loop_dec, ban_eos, tools_json, response_format_json, fwd_extras)
		c_txt, r_txt, r_tcs := collect_round_deltas(deltas)
		st.last_reasoning = r_txt
		st.last_tcs = r_tcs.clone()
		fr := if r_tcs.len > 0 { 'tool_calls' } else { raw_fr }
		return ServerToolRoundResult{
			text:              c_txt
			finish_reason:     fr
			tool_calls:        parsed_tcs_to_server_items(r_tcs, tools, 'call_${req_id}_r${round}')
			prompt_tokens:     pt
			completion_tokens: ct
		}
	})
	if out.rounds > 1 {
		parsed_tcs = st.last_tcs.clone()
		tc_json_list.clear()
		for idx, tc in parsed_tcs {
			tc_json_list << encode_tool_call_json_with_schema(tc, idx, 'call_${req_id}_f${idx}',
				find_tool_schema_json(tools, tc.name))
		}
		return out.text, st.last_reasoning, out.finish_reason, out.prompt_tokens, out.completion_tokens
	}
	return content_str, reasoning_str, finish_reason, prompt_toks, comp_toks
}

fn (mut h Handler) maybe_run_responses_server_tools(prep PreparedResponsesRequest, resp_id string, text string, reasoning_txt string, mut parsed_tcs []cognition.ParsedToolCall, finish_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	cfg := h.cfg_store.snapshot()
	if !cfg.server_tools_enabled || !all_parsed_are_server_tools(parsed_tcs) {
		return text, reasoning_txt, finish_reason, prompt_toks, comp_toks
	}
	mut ctx := h.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(prep.msgs)
	init_text := text
	init_finish := finish_reason
	init_items := parsed_tcs_to_server_items(parsed_tcs, prep.tools, 'fc_${resp_id}')
	init_pt := prompt_toks
	init_ct := comp_toks
	mut st := &ServerLoopCaptureState{
		last_reasoning: reasoning_txt
		last_tcs:       parsed_tcs.clone()
	}

	out := run_responses_server_tool_loop(mut ctx, resp_id, conv_id, false, fn [mut h, prep, resp_id, init_text, init_finish, init_items, init_pt, init_ct, mut st] (round int, appended []map[string]json2.Any, _ int, _ int) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              init_text
				finish_reason:     init_finish
				tool_calls:        init_items
				prompt_tokens:     init_pt
				completion_tokens: init_ct
			}
		}
		round_msgs := appended_json_to_chat_msgs(prep.msgs, appended)
		prompt := tokenizer.render_chat_prompt(round_msgs, prep.tools, prep.enable_think,
			prep.preserve_think, prep.custom_tpl)
		deltas, pt, ct, _, _, raw_fr, _, _, _, _ := h.run_scheduled_request_with_cache(prompt,
			prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json, prep.fwd_extras)
		c_txt, r_txt, r_tcs := collect_round_deltas(deltas)
		st.last_reasoning = r_txt
		st.last_tcs = r_tcs.clone()
		return ServerToolRoundResult{
			text:              c_txt
			finish_reason:     raw_fr
			tool_calls:        parsed_tcs_to_server_items(r_tcs, prep.tools, 'fc_${resp_id}_r${round}')
			prompt_tokens:     pt
			completion_tokens: ct
		}
	})
	if out.rounds > 1 {
		parsed_tcs = st.last_tcs.clone()
		return out.text, st.last_reasoning, out.finish_reason, out.prompt_tokens, out.completion_tokens
	}
	return text, reasoning_txt, finish_reason, prompt_toks, comp_toks
}

fn (mut h Handler) maybe_run_anthropic_server_tools(msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, params cognition.SamplerParams, loop_dec cognition.LoopDecision, tools_json string, out_rf_json string, fwd_extras RequestForwardExtras, msg_id string, anth_text string, anth_reason string, mut anth_parsed_tcs []cognition.ParsedToolCall, stop_reason string, prompt_toks int, comp_toks int) (string, string, string, int, int) {
	cfg := h.cfg_store.snapshot()
	if !cfg.server_tools_enabled || stop_reason != 'tool_use'
		|| !all_parsed_are_server_tools(anth_parsed_tcs) {
		return anth_text, anth_reason, stop_reason, prompt_toks, comp_toks
	}
	mut ctx := h.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	init_text := anth_text
	init_stop := stop_reason
	init_items := parsed_tcs_to_server_items(anth_parsed_tcs, tools, 'toolu_${msg_id}')
	init_pt := prompt_toks
	init_ct := comp_toks
	mut st := &ServerLoopCaptureState{
		last_reasoning: anth_reason
		last_tcs:       anth_parsed_tcs.clone()
	}

	out := run_anthropic_server_tool_loop(mut ctx, msg_id, conv_id, false, fn [mut h, msgs, tools, enable_think, params, loop_dec, tools_json, out_rf_json, fwd_extras, msg_id, init_text, init_stop, init_items, init_pt, init_ct, mut st] (round int, appended []map[string]json2.Any) ServerToolRoundResult {
		if round == 0 {
			return ServerToolRoundResult{
				text:              init_text
				finish_reason:     init_stop
				tool_calls:        init_items
				prompt_tokens:     init_pt
				completion_tokens: init_ct
			}
		}
		round_msgs := appended_json_to_chat_msgs(msgs, appended)
		prompt := tokenizer.render_chat_prompt(round_msgs, tools, enable_think, false, '')
		deltas, pt, ct, _, _, raw_fr, _, _, _, _ := h.run_scheduled_request_with_cache(prompt,
			params, loop_dec, false, tools_json, out_rf_json, fwd_extras)
		c_txt, r_txt, r_tcs := collect_round_deltas(deltas)
		st.last_reasoning = r_txt
		st.last_tcs = r_tcs.clone()
		sr := if r_tcs.len > 0 { 'tool_use' } else if raw_fr == 'length' { 'max_tokens' } else { 'end_turn' }
		return ServerToolRoundResult{
			text:              c_txt
			finish_reason:     sr
			tool_calls:        parsed_tcs_to_server_items(r_tcs, tools, 'toolu_${msg_id}_r${round}')
			prompt_tokens:     pt
			completion_tokens: ct
		}
	})
	if out.rounds > 1 {
		anth_parsed_tcs = st.last_tcs.clone()
		return out.text, st.last_reasoning, out.finish_reason, out.prompt_tokens, out.completion_tokens
	}
	return anth_text, anth_reason, stop_reason, prompt_toks, comp_toks
}

fn (mut h Handler) stream_chat_server_tool_followup(mut conn net.TcpConn, mut emit SseEmitState, choice_pfx string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, preserve_think bool, custom_tpl string, c_params cognition.SamplerParams, loop_dec cognition.LoopDecision, ban_eos bool, tools_json string, response_format_json string, c_extras RequestForwardExtras, req_id string, init_tcs []cognition.ParsedToolCall, init_pt int, init_ct int, init_acc int, init_rej int) (string, int, int, int, int) {
	mut ctx := h.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	mut cur_msgs := msgs.clone()
	mut cur_tcs := init_tcs.clone()
	mut pt_sum := init_pt
	mut ct_sum := init_ct
	mut acc_sum := init_acc
	mut rej_sum := init_rej
	mut final_fr := 'stop'
	mut conn_ptr := &conn

	for round in 1 .. max_server_tool_depth {
		if cur_tcs.len == 0 || !all_parsed_are_server_tools(cur_tcs) {
			break
		}
		items := parsed_tcs_to_server_items(cur_tcs, tools, 'call_${req_id}_r${round}')
		mut asst_calls := []tokenizer.ChatToolCall{}
		mut tool_msgs := []tokenizer.ChatMessage{}
		for tc in items {
			notice := '\n> 🔧 ${tc.name} …\n'
			write_sse_chunk(mut conn_ptr, '${choice_pfx}{"content":${jstr(notice)}},"finish_reason":null}]}\n\n') or {
				emit.write_ok = false
				return final_fr, pt_sum, ct_sum, acc_sum, rej_sum
			}
			res_str := execute_server_tool(mut ctx, req_id, conv_id, tc.name, tc.args_json)
			asst_calls << tokenizer.ChatToolCall{
				id:        tc.id
				call_type: 'function'
				name:      tc.name
				arguments: tc.args_json
			}
			tool_msgs << tokenizer.ChatMessage{
				role:         'tool'
				name:         tc.name
				tool_call_id: tc.id
				content:      res_str
			}
		}
		cur_msgs << tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: asst_calls
		}
		for tm in tool_msgs {
			cur_msgs << tm
		}
		cur_msgs << tokenizer.ChatMessage{
			role:    'user'
			content: 'Continue using the tool results above.'
		}
		prompt := tokenizer.render_chat_prompt(cur_msgs, tools, enable_think, preserve_think,
			custom_tpl)
		mut next_buf := &StreamServerToolBuf{}
		on_start := fn (_ int) bool { return true }
		on_delta := fn [mut emit, mut conn_ptr, mut next_buf, choice_pfx] (d cognition.StreamDelta) bool {
			if d.reasoning.len > 0 {
				write_sse_chunk(mut conn_ptr, '${choice_pfx}{"reasoning_content":${jstr(d.reasoning)},"reasoning":${jstr(d.reasoning)}},"finish_reason":null}]}\n\n') or {
					emit.write_ok = false
					return false
				}
			}
			if d.content.len > 0 {
				write_sse_chunk(mut conn_ptr, '${choice_pfx}{"content":${jstr(d.content)}},"finish_reason":null}]}\n\n') or {
					emit.write_ok = false
					return false
				}
			}
			if tc := d.tool_call {
				if is_server_tool(tc.name) {
					next_buf.tcs << tc
				}
			}
			return true
		}
		pt, ct, ap, rp, fr, _, _, _ := h.stream_scheduled_request_with_cache(prompt, c_params,
			loop_dec, ban_eos, tools_json, response_format_json, c_extras, on_start, on_delta)
		pt_sum += pt
		ct_sum += ct
		acc_sum += ap
		rej_sum += rp
		final_fr = fr
		cur_tcs = next_buf.tcs.clone()
		if !emit.write_ok || cur_tcs.len == 0 {
			break
		}
	}
	return final_fr, pt_sum, ct_sum, acc_sum, rej_sum
}

fn (mut h Handler) stream_responses_server_tool_followup(prep PreparedResponsesRequest, resp_id string, send_ev fn (string, string) bool, mut st ResponsesStreamState, init_tcs []cognition.ParsedToolCall, init_pt int, init_ct int) (string, int, int) {
	mut ctx := h.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(prep.msgs)
	mut cur_msgs := prep.msgs.clone()
	mut cur_tcs := init_tcs.clone()
	mut pt_sum := init_pt
	mut ct_sum := init_ct
	mut final_fr := 'stop'

	for round in 1 .. max_server_tool_depth {
		if cur_tcs.len == 0 || !all_parsed_are_server_tools(cur_tcs) {
			break
		}
		items := parsed_tcs_to_server_items(cur_tcs, prep.tools, 'fc_${resp_id}_r${round}')
		for tc in items {
			preview := sanitize_tool_args_preview(tc.args_json)
			notice := '\n> 🔧 ${tc.name}(${preview})\n'
			st.seq_num++
			send_ev('response.output_text.delta', '{"type":"response.output_text.delta","sequence_number":${st.seq_num},"output_index":${st.output_index},"content_index":0,"delta":${jstr(notice)}}')
			res_str := execute_server_tool(mut ctx, resp_id, conv_id, tc.name, tc.args_json)
			cur_msgs << tokenizer.ChatMessage{
				role:       'assistant'
				tool_calls: [
					tokenizer.ChatToolCall{
						id:        tc.id
						call_type: 'function'
						name:      tc.name
						arguments: tc.args_json
					},
				]
			}
			cur_msgs << tokenizer.ChatMessage{
				role:         'tool'
				name:         tc.name
				tool_call_id: tc.id
				content:      res_str
			}
		}
		prompt := tokenizer.render_chat_prompt(cur_msgs, prep.tools, prep.enable_think,
			prep.preserve_think, prep.custom_tpl)
		mut next_buf := &StreamServerToolBuf{}
		on_start := fn (_ int) bool { return true }
		on_delta := fn [send_ev, mut st, mut next_buf] (d cognition.StreamDelta) bool {
			if d.content.len > 0 {
				st.seq_num++
				if !send_ev('response.output_text.delta', '{"type":"response.output_text.delta","sequence_number":${st.seq_num},"output_index":${st.output_index},"content_index":0,"delta":${jstr(d.content)}}') {
					return false
				}
			}
			if tc := d.tool_call {
				if is_server_tool(tc.name) {
					next_buf.tcs << tc
				}
			}
			return true
		}
		pt, ct, _, _, fr, _, _, _ := h.stream_scheduled_request_with_cache(prompt, prep.params,
			prep.loop_dec, false, prep.tools_json, prep.response_format_json, prep.fwd_extras, on_start,
			on_delta)
		pt_sum += pt
		ct_sum += ct
		final_fr = fr
		cur_tcs = next_buf.tcs.clone()
		if cur_tcs.len == 0 {
			break
		}
	}
	return final_fr, pt_sum, ct_sum
}

fn (mut h Handler) stream_anthropic_server_tool_followup(mut conn net.TcpConn, mut emit SseEmitState, msg_id string, msgs []tokenizer.ChatMessage, tools []tokenizer.ChatTool, enable_think bool, params cognition.SamplerParams, loop_dec cognition.LoopDecision, tools_json string, response_format_json string, fwd_extras RequestForwardExtras, init_tcs []cognition.ParsedToolCall, init_ct int) (string, int) {
	mut ctx := h.get_tool_ctx()
	conv_id := derive_conversation_id_from_msgs(msgs)
	mut cur_msgs := msgs.clone()
	mut cur_tcs := init_tcs.clone()
	mut ct_sum := init_ct
	mut stop_reason := 'end_turn'
	mut conn_ptr := &conn

	for round in 1 .. max_server_tool_depth {
		if cur_tcs.len == 0 || !all_parsed_are_server_tools(cur_tcs) {
			break
		}
		items := parsed_tcs_to_server_items(cur_tcs, tools, 'toolu_${msg_id}_r${round}')
		mut asst_calls := []tokenizer.ChatToolCall{}
		mut tool_msgs := []tokenizer.ChatMessage{}
		for tc in items {
			notice := '\n> 🔧 ${tc.name} …\n'
			mut nsb := strings.new_builder(128)
			if emit.blk_type != 'text' {
				if emit.blk_type.len > 0 {
					sse_named_event(mut nsb, 'content_block_stop', '{"type":"content_block_stop","index":${emit.blk_idx}}')
					emit.blk_idx++
				}
				emit.blk_type = 'text'
				sse_named_event(mut nsb, 'content_block_start', '{"type":"content_block_start","index":${emit.blk_idx},"content_block":{"type":"text","text":""}}')
			}
			sse_named_event(mut nsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"text_delta","text":${jstr(notice)}}}')
			write_sse_chunk(mut conn_ptr, nsb.str()) or {
				emit.write_ok = false
				return stop_reason, ct_sum
			}
			res_str := execute_server_tool(mut ctx, msg_id, conv_id, tc.name, tc.args_json)
			asst_calls << tokenizer.ChatToolCall{
				id:        tc.id
				call_type: 'function'
				name:      tc.name
				arguments: tc.args_json
			}
			tool_msgs << tokenizer.ChatMessage{
				role:         'tool'
				name:         tc.name
				tool_call_id: tc.id
				content:      res_str
			}
		}
		cur_msgs << tokenizer.ChatMessage{
			role:       'assistant'
			tool_calls: asst_calls
		}
		for tm in tool_msgs {
			cur_msgs << tm
		}
		prompt := tokenizer.render_chat_prompt(cur_msgs, tools, enable_think, false, '')
		mut next_buf := &StreamServerToolBuf{}
		on_start := fn (_ int) bool { return true }
		on_delta := fn [mut emit, mut conn_ptr, mut next_buf] (d cognition.StreamDelta) bool {
			if d.content.len > 0 {
				mut dsb := strings.new_builder(128)
				sse_named_event(mut dsb, 'content_block_delta', '{"type":"content_block_delta","index":${emit.blk_idx},"delta":{"type":"text_delta","text":${jstr(d.content)}}}')
				write_sse_chunk(mut conn_ptr, dsb.str()) or {
					emit.write_ok = false
					return false
				}
			}
			if tc := d.tool_call {
				if is_server_tool(tc.name) {
					next_buf.tcs << tc
				}
			}
			return true
		}
		_, ct, _, _, fr, _, _, _ := h.stream_scheduled_request_with_cache(prompt, params, loop_dec,
			false, tools_json, response_format_json, fwd_extras, on_start, on_delta)
		ct_sum += ct
		stop_reason = if fr == 'length' { 'max_tokens' } else { 'end_turn' }
		cur_tcs = next_buf.tcs.clone()
		if !emit.write_ok || cur_tcs.len == 0 {
			break
		}
	}
	return stop_reason, ct_sum
}
