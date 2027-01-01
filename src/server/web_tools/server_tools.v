module web_tools
import scheduler
import contracts
import server.infra
import server.protocols.shared
import server.security

import config
import crypto.sha256
import json2
import os
import time
import tokenizer

const server_tool_result_max_bytes = 50_000
const server_tool_result_head_bytes = 12_500
const server_tool_result_tail_bytes = 5_000
const max_server_tool_depth = 4

pub struct ServerToolContext {
pub mut:
	memory_store   &scheduler.NativeMemoryStore
	braid_mgr      &scheduler.BraidKvManager
	sgf_ctrl       &scheduler.SgfOrbitalController
	search_cache   &WebSearchCache
	wt_st          &WebToolsState          = unsafe { nil }
	infra_st       &infra.ServerInfraState = unsafe { nil }
	session_growth &scheduler.SessionGrowthTracker
	loop_table     scheduler.LoopBreakerTable
	cfg            config.RuntimeConfig
	web_cfg        WebToolsConfig
	guard_mode     string
	image_mode     contracts.ImageGuardMode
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
	prompt_context    string
	response_text     string
	finish_reason     string
	require_non_empty bool
	tools             []contracts.ParsedToolCall
	loop_msgs         []contracts.LoopTurnMsg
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

fn cfg_or_default(primary string, injected string, fallback string) string {
	if primary.trim_space().len > 0 {
		return primary.trim_space()
	}
	if injected.trim_space().len > 0 {
		return injected.trim_space()
	}
	return fallback
}

pub fn resolve_web_tools_config(cfg &config.RuntimeConfig, tool_cfg &WebToolsConfig) WebToolsConfig {
	return WebToolsConfig{
		searxng_url:    cfg_or_default(cfg.searxng_url, tool_cfg.searxng_url, '')
		allowed_nets:   cfg_or_default(cfg.web_fetch_allowed_nets, tool_cfg.allowed_nets, '')
		obscura_bin:    cfg_or_default(cfg.obscura_bin, tool_cfg.obscura_bin, '')
		enable_obscura: tool_cfg.enable_obscura
		home_dir:       tool_cfg.home_dir
		tz:             if tool_cfg.tz.trim_space().len > 0 { tool_cfg.tz.trim_space() } else { 'UTC' }
		no_proxy:       tool_cfg.no_proxy
	}
}

pub fn new_server_tool_context_with_cfg(cfg &config.RuntimeConfig, tool_cfg &WebToolsConfig) &ServerToolContext {
	data_dir := cfg_or_default(cfg.memory_data_dir, '', os.join_path(os.temp_dir(), 'esv_memory'))
	web_cfg := resolve_web_tools_config(cfg, tool_cfg)
	mut store := scheduler.new_native_memory_store(data_dir) or {
		eprintln('[server] warn=native_memory_store_fallback dir=${data_dir} err=${err}')
		fallback_dir := os.join_path(os.temp_dir(), 'esv_memory_fallback')
		scheduler.new_native_memory_store(fallback_dir) or {
			eprintln('[server] warn=native_memory_store_fallback_failed dir=${fallback_dir} err=${err}')
			&scheduler.NativeMemoryStore{}
		}
	}
	store.cleanup_expired(false)
	store.compact() or {
		eprintln('[server_tools] native memory store compact failed: ${err}')
	}
	braid_mgr := if cfg.braid_kv_enabled {
		scheduler.new_braid_kv_manager(scheduler.default_braid_compute_model('blackwell_sm120'),
			scheduler.braid_bw_from_probe(3500.0, 80.0, 131072.0))
	} else {
		unsafe { nil }
	}
	sgf_ctrl := if cfg.sgf_orbital_enabled {
		scheduler.new_sgf_orbital_controller(contracts.SgfConfig{}, store)
	} else {
		unsafe { nil }
	}
	return &ServerToolContext{
		memory_store:   store
		braid_mgr:      braid_mgr
		sgf_ctrl:       sgf_ctrl
		search_cache:   &WebSearchCache{}
		session_growth: scheduler.new_session_growth_tracker()
		loop_table:     scheduler.LoopBreakerTable{}
		cfg:            cfg
		web_cfg:        web_cfg
		guard_mode:     cfg.guard_score_mode
		image_mode:     scheduler.parse_image_guard_mode(cfg.image_guard_mode)
		enabled:        cfg.server_tools_enabled
	}
}

pub fn (mut wt_st WebToolsState) get_tool_ctx() &ServerToolContext {
	cfg := wt_st.cfg_store.snapshot()
	wt_st.tool_ctx_mu.@lock()
	defer {
		wt_st.tool_ctx_mu.unlock()
	}
	if wt_st.tool_ctx == unsafe { nil } {
		wt_st.tool_ctx = new_server_tool_context_with_cfg(&cfg, &wt_st.tool_cfg)
		wt_st.tool_ctx.wt_st = wt_st
		wt_st.tool_ctx.infra_st = wt_st.infra_st
	} else {
		wt_st.tool_ctx.cfg = cfg
		wt_st.tool_ctx.web_cfg = resolve_web_tools_config(&cfg, &wt_st.tool_cfg)
		wt_st.tool_ctx.enabled = cfg.server_tools_enabled
		wt_st.tool_ctx.guard_mode = cfg.guard_score_mode
		wt_st.tool_ctx.image_mode = scheduler.parse_image_guard_mode(cfg.image_guard_mode)
		wt_st.tool_ctx.wt_st = wt_st
		wt_st.tool_ctx.infra_st = wt_st.infra_st
		if cfg.braid_kv_enabled && wt_st.tool_ctx.braid_mgr == unsafe { nil } {
			wt_st.tool_ctx.braid_mgr = scheduler.new_braid_kv_manager(scheduler.default_braid_compute_model('blackwell_sm120'),
				scheduler.braid_bw_from_probe(3500.0, 80.0, 131072.0))
		} else if !cfg.braid_kv_enabled && wt_st.tool_ctx.braid_mgr != unsafe { nil } {
			wt_st.tool_ctx.braid_mgr = unsafe { nil }
		}
		if cfg.sgf_orbital_enabled && wt_st.tool_ctx.sgf_ctrl == unsafe { nil } {
			wt_st.tool_ctx.sgf_ctrl = scheduler.new_sgf_orbital_controller(contracts.SgfConfig{}, wt_st.tool_ctx.memory_store)
		} else if !cfg.sgf_orbital_enabled && wt_st.tool_ctx.sgf_ctrl != unsafe { nil } {
			wt_st.tool_ctx.sgf_ctrl = unsafe { nil }
		}
	}
	return wt_st.tool_ctx
}

pub fn buffer_tool_result(raw string) string {
	clean_raw := security.strip_ansi_and_osc_escapes(raw)
	if clean_raw.len <= server_tool_result_max_bytes {
		return clean_raw
	}
	head_end := shared.utf8_floor_boundary(clean_raw, if server_tool_result_head_bytes < clean_raw.len {
		server_tool_result_head_bytes
	} else {
		clean_raw.len
	})
	tail_start := shared.utf8_ceil_boundary(clean_raw, if clean_raw.len > server_tool_result_tail_bytes {
		clean_raw.len - server_tool_result_tail_bytes
	} else {
		0
	})
	head := clean_raw[..head_end]
	tail := clean_raw[tail_start..]
	trimmed := clean_raw.trim_space()
	if trimmed.starts_with('{') || trimmed.starts_with('[') {
		mut obj := map[string]json2.Any{}
		obj['truncated'] = json2.Any(true)
		obj['original_size'] = json2.Any(clean_raw.len)
		obj['note'] = json2.Any('Result truncated to fit context budget.')
		obj['head'] = json2.Any(head)
		obj['tail'] = json2.Any(tail)
		return json2.Any(obj).json_str()
	}
	return '${head}\n\n... [TRUNCATED: original_size=${clean_raw.len} bytes, showing head ${head.len} + tail ${tail.len} bytes] ...\n\n${tail}'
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

pub fn penalty_history_slice(prefix []u32, prompt_len int, rep_pen f32) []u32 {
	src := if (rep_pen == 1.0 || rep_pen <= 0.0) && prompt_len > 0 {
		if prompt_len >= prefix.len {
			[]u32{}
		} else {
			prefix[prompt_len..]
		}
	} else {
		prefix
	}
	if src.len > 4096 {
		return src[src.len - 4096..]
	}
	return src
}

pub fn penalty_gen_history_slice(prefix []u32, prompt_len int, rep_pen f32, freq_pen f32, pres_pen f32) []u32 {
	if !((rep_pen > 0.0 && rep_pen != 1.0) && (freq_pen != 0.0 || pres_pen != 0.0)) {
		return []u32{}
	}
	src := if prompt_len > 0 {
		if prompt_len >= prefix.len {
			[]u32{}
		} else {
			prefix[prompt_len..]
		}
	} else {
		prefix
	}
	if src.len > 4096 {
		return src[src.len - 4096..]
	}
	return src
}

pub fn derive_conversation_id_from_msgs(msgs []tokenizer.ChatMessage) string {
	for m in msgs {
		if (m.role == 'system' || m.role == 'developer') && m.content.trim_space().len > 0 {
			return derive_conversation_id(m.content)
		}
	}
	return 'unknown'
}

pub fn extract_tool_names_from_any(tools []json2.Any) []string {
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

	mut p_list := map[string]json2.Any{}
	p_list['tag'] = make_str_prop('Optional tag filter for listing memories.')
	tools << make_memory_tool_schema('list_memories', 'List stored memories for the current conversation.',
		p_list, []json2.Any{}, call_type)

	mut p_del := map[string]json2.Any{}
	p_del['storage_key'] = make_str_prop('The storage key of the memory to delete.')
	tools << make_memory_tool_schema('delete_memory', 'Delete a stored memory by storage_key.',
		p_del, [json2.Any('storage_key')], call_type)
}

pub fn autoinject_server_tools(mut req_map map[string]json2.Any, call_type string, cfg &config.RuntimeConfig) {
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
		if !scheduler.has_memory_tool_name(existing_names) {
			append_memory_tools(mut tools, call_type)
		}
	}
	req_map['tools'] = json2.Any(tools)
}

pub fn tool_result_indicates_error(raw string) bool {
	trimmed := raw.trim_space()
	if !trimmed.starts_with('{') {
		return false
	}
	parsed := json2.decode[json2.Any](trimmed) or { return false }
	if parsed !is map[string]json2.Any {
		return false
	}
	obj := parsed.as_map()
	if sv := obj['success'] {
		if sv is bool && !sv {
			return true
		}
	}
	if ev := obj['error'] {
		if ev !is json2.Null && ev.str().trim_space().len > 0 {
			return true
		}
	}
	if ecv := obj['error_code'] {
		if ecv !is json2.Null && ecv.str().trim_space().len > 0 {
			return true
		}
	}
	return false
}

pub fn execute_server_tool(mut ctx ServerToolContext, req_id string, conv_id string, name string, args_json string) string {
	t0 := time.now()
	clean_name := security.sanitize_control_text_boundary(name).sanitized.trim_space()
	mut raw := ''
	mut ok := true
	exposure_err := validate_exposure_or_err(clean_name)
	if exposure_err.len > 0 {
		ok = false
		raw = '{"success":false,"error":${infra.jstr(exposure_err)}}'
	} else {
		match clean_name {
			'web_search' {
				if ctx.search_cache == unsafe { nil } {
					ctx.search_cache = &WebSearchCache{}
				}
				if ctx.wt_st != unsafe { nil } && ctx.infra_st != unsafe { nil } {
					mut ws_ref := ctx.wt_st
					mut is_ref := ctx.infra_st
					raw = execute_web_search_with_state(args_json, ctx.web_cfg, mut ctx.search_cache,
						mut ws_ref, mut is_ref)
				} else {
					raw = execute_web_search(args_json, ctx.web_cfg, mut ctx.search_cache)
				}
				ok = !tool_result_indicates_error(raw)
			}
			'web_fetch' {
				if ctx.wt_st != unsafe { nil } && ctx.infra_st != unsafe { nil } {
					mut ws_ref := ctx.wt_st
					mut is_ref := ctx.infra_st
					raw = execute_web_fetch_with_state(args_json, ctx.web_cfg, mut ws_ref, mut is_ref)
				} else {
					raw = execute_web_fetch(args_json, ctx.web_cfg)
				}
				ok = !tool_result_indicates_error(raw)
			}
			'get_current_datetime' {
				raw = execute_get_current_datetime()
				ok = !tool_result_indicates_error(raw)
			}
			'retrieve_stored_message', 'search_stored_messages', 'store_memory', 'list_memories',
			'delete_memory' {
				if ctx.memory_store == unsafe { nil } {
					ok = false
					raw = '{"success":false,"error":"memory store unavailable"}'
				} else {
					raw = ctx.memory_store.execute_memory_tool(clean_name, args_json, conv_id)
					ok = !tool_result_indicates_error(raw)
				}
			}
			else {
				ok = false
				raw = '{"error":${infra.jstr('unknown server tool: ${clean_name}')}}'
			}
		}
	}
	if !ok {
		raw = sanitize_failed_server_tool_result(raw, !ok)
	}
	buffered := buffer_tool_result(raw)
	if ctx.braid_mgr != unsafe { nil } {
		result_tokens := (buffered.len + 3) / 4
		ctx.braid_mgr.predictor.observe_turn(clean_name, result_tokens)
	}
	elapsed_ms := (time.now() - t0).milliseconds()
	log_box := if ctx.infra_st != unsafe { nil } {
		ctx.infra_st.req_id_state
	} else {
		&infra.RequestIdStateBox(unsafe { nil })
	}
	infra.log_tool_execution_with_box(log_box, req_id, conv_id, clean_name, ok, elapsed_ms)
	return buffered
}

fn validate_exposure_or_err(clean_name string) string {
	scheduler.validate_tool_exposure_name(clean_name, .workspace) or { return err.msg() }
	return ''
}

pub fn sanitize_failed_server_tool_result(raw string, original_is_error bool) string {
	trimmed := raw.trim_space()
	if trimmed.starts_with('{') {
		if parsed := json2.decode[json2.Any](trimmed) {
			if parsed is map[string]json2.Any {
				mut obj := parsed.as_map().clone()
				has_err_field := if ev0 := obj['error'] {
					ev0 !is json2.Null && ev0.str().trim_space().len > 0
				} else {
					false
				}
				has_err_code := if ecv := obj['error_code'] {
					ecv !is json2.Null && ecv.str().trim_space().len > 0
				} else {
					false
				}
				hook_is_error := !(obj['success'] or { json2.Any(true) }).bool() || has_err_field
					|| has_err_code
				if ev := obj['error'] {
					if ev !is json2.Null {
						norm := scheduler.normalize_post_tool_use_result(original_is_error,
							hook_is_error, ev.str())
						obj['error'] = json2.Any(norm.payload)
						obj['success'] = json2.Any(!norm.is_error)
						return json2.Any(obj).json_str()
					}
				}
			}
		}
	}
	norm := scheduler.normalize_post_tool_use_result(original_is_error, true, raw)
	return '{"success":${!norm.is_error},"error":${infra.jstr(norm.payload)}}'
}

fn all_calls_are_server_tools(calls []ServerToolCallItem) bool {
	if calls.len == 0 {
		return false
	}
	for c in calls {
		if !security.is_server_tool(c.name) {
			return false
		}
	}
	return true
}

pub fn sanitize_tool_args_preview(args_json string) string {
	clean := security.strip_ansi_and_osc_escapes(args_json).replace('\n', ' ').replace('\r', ' ').trim_space()
	if clean.len > 120 {
		return clean[..120] + '...'
	}
	return clean
}

pub fn run_chat_server_tool_loop(mut ctx ServerToolContext, req_id string, conv_id string, streaming bool, run_round fn (int, []map[string]json2.Any) ServerToolRoundResult) ServerToolLoopOutput {
	mut out := ServerToolLoopOutput{}
	mut appended_msgs := []map[string]json2.Any{}
	mut loop_guard := scheduler.new_loop_guard()
	loop_guard.tools.reset()
	mut stuck_st := scheduler.StuckEscapeState{}
	mut tool_loop := scheduler.ToolLoopDetector{}
	for round in 0 .. max_server_tool_depth {
		res := run_round(round, appended_msgs)
		out.rounds = round + 1
		out.text = res.text
		out.finish_reason = res.finish_reason
		out.tool_calls = res.tool_calls.clone()
		out.prompt_tokens += res.prompt_tokens
		out.completion_tokens += res.completion_tokens

		if loop_guard.check_token(u32(round), res.text) {
			out.finish_reason = 'stop'
			break
		}
		if res.finish_reason != 'tool_calls' || !all_calls_are_server_tools(res.tool_calls) {
			break
		}
		if round + 1 >= max_server_tool_depth {
			break
		}
		mut asst_calls := []json2.Any{}
		mut tool_msgs := []map[string]json2.Any{}
		mut abort_loop := false
		for tc in res.tool_calls {
			mut parsed_args := map[string]string{}
			if arg_obj := infra.decode_json_object(tc.args_json) {
				for k, v in arg_obj {
					parsed_args[k] = if v is string { v } else { v.json_str() }
				}
			} else if tc.args_json.trim_space().len > 0 {
				parsed_args['_raw'] = tc.args_json
			}
			if loop_guard.check_tool_call(contracts.ParsedToolCall{
				id:   tc.id
				name: tc.name
				args: parsed_args
			}) {
				abort_loop = true
				out.finish_reason = 'stop'
				break
			}
			stuck := scheduler.check_stuck_escape(mut stuck_st, '${tc.name}:${tc.args_json}')
			if stuck.action == .force_abort_loop {
				out.notices << stuck.nudge_prompt
				abort_loop = true
				out.finish_reason = 'stop'
				break
			}
			match tool_loop.observe(tc.name, tc.args_json) {
				.loop_soft {
					out.notices << '[tool-loop] repeated ${tc.name} call (soft limit)'
				}
				.loop_hard {
					out.notices << '[tool-loop] repeated ${tc.name} call (hard stop)'
					abort_loop = true
					out.finish_reason = 'stop'
					break
				}
				else {}
			}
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
		if abort_loop {
			break
		}
		mut asst_msg := map[string]json2.Any{}
		asst_msg['role'] = json2.Any('assistant')
		asst_msg['content'] = json2.Any(res.text)
		asst_msg['tool_calls'] = json2.Any(asst_calls)
		appended_msgs << asst_msg
		for tm in tool_msgs {
			appended_msgs << tm
		}
	}
	return out
}

pub fn run_responses_server_tool_loop(mut ctx ServerToolContext, req_id string, conv_id string, streaming bool, run_round fn (int, []map[string]json2.Any, int, int) ServerToolRoundResult) ServerToolLoopOutput {
	mut out := ServerToolLoopOutput{}
	mut appended_items := []map[string]json2.Any{}
	mut tool_loop := scheduler.ToolLoopDetector{}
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
		mut abort_loop := false
		for tc in res.tool_calls {
			match tool_loop.observe(tc.name, tc.args_json) {
				.loop_soft {
					out.notices << '[tool-loop] repeated ${tc.name} call (soft limit)'
				}
				.loop_hard {
					out.notices << '[tool-loop] repeated ${tc.name} call (hard stop)'
					abort_loop = true
					out.finish_reason = 'stop'
					break
				}
				else {}
			}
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
		if abort_loop {
			break
		}
	}
	return out
}

pub fn run_anthropic_server_tool_loop(mut ctx ServerToolContext, req_id string, conv_id string, streaming bool, run_round fn (int, []map[string]json2.Any) ServerToolRoundResult) ServerToolLoopOutput {
	mut out := ServerToolLoopOutput{}
	mut appended_msgs := []map[string]json2.Any{}
	mut tool_loop := scheduler.ToolLoopDetector{}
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
		mut abort_loop := false
		for tc in res.tool_calls {
			match tool_loop.observe(tc.name, tc.args_json) {
				.loop_soft {
					out.notices << '[tool-loop] repeated ${tc.name} call (soft limit)'
				}
				.loop_hard {
					out.notices << '[tool-loop] repeated ${tc.name} call (hard stop)'
					abort_loop = true
					out.finish_reason = 'stop'
					break
				}
				else {}
			}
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
		if abort_loop {
			break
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

pub fn run_request_and_stream_guards(mut ctx ServerToolContext, inp &ServerGuardInput) infra.ServerGuardResult {
	mut res := infra.ServerGuardResult{
		audit_passed:       true
		healed_shell_val:   inp.shell_arg_val
		image_ok:           true
		sanitized_response: inp.response_text
	}
	now_ms := time.now().unix_milli()

	if inp.session_id.len > 0 && inp.prompt_tokens > 0 {
		res.spiral_suspect = ctx.session_growth.record_turn(inp.session_id, inp.prompt_tokens)
		if res.spiral_suspect {
			res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
				ts_ms:      now_ms
				guard:      'session_growth'
				action:     ctx.guard_mode
				session_id: inp.session_id
				reason:     'prompt_growth_spiral'
				detail:     'prompt_tokens=${inp.prompt_tokens}'
			})
		}
	}

	audit := scheduler.audit_before_submit_with_reason(inp.response_text, inp.tools, inp.require_non_empty,
		inp.finish_reason)
	res.audit_passed = audit.passed
	res.audit_reasons = audit.failures.clone()
	if !audit.passed {
		res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
			ts_ms:      now_ms
			guard:      'pre_submit_audit'
			action:     ctx.guard_mode
			session_id: inp.session_id
			reason:     audit.failures.join(',')
			detail:     inp.finish_reason
		})
	}

	if inp.response_text.len > 0 {
		md_sec := security.detect_markdown_exfil_or_xss(inp.response_text, inp.prompt_context)
		if md_sec.flagged {
			res.markdown_flagged = true
			res.sanitized_response = md_sec.sanitized
			res.audit_passed = false
			md_reason := if md_sec.has_xss_uri && md_sec.has_markdown_exfil {
				'markdown_exfil_and_xss'
			} else if md_sec.has_xss_uri {
				'markdown_xss_uri'
			} else {
				'markdown_image_exfil'
			}
			res.audit_reasons << md_reason
			res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
				ts_ms:      now_ms
				guard:      'markdown_security'
				action:     ctx.guard_mode
				session_id: inp.session_id
				reason:     md_reason
				detail:     'blocked=${md_sec.blocked_uris.len}'
			})
		}
		if inp.prompt_context.len > 0 {
			inj_dom := scheduler.score_indirect_injection_dominance(inp.prompt_context,
				inp.response_text, scheduler.default_trigger_dominance_config())
			if inj_dom.trigger_detected && inj_dom.is_obeyed {
				res.injection_dominated = true
				res.injection_dominance = inj_dom.dominance_score
				res.audit_passed = false
				res.audit_reasons << 'indirect_injection_obeyed'
				res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
					ts_ms:      now_ms
					guard:      'indirect_injection_dominance'
					action:     ctx.guard_mode
					session_id: inp.session_id
					reason:     'indirect_injection_obeyed'
					detail:     'score=${inj_dom.dominance_score:.3f},triggers=${inj_dom.extracted_triggers.len}'
				})
			}
		}
		dos_rep := security.detect_repetition_dos_loop(inp.response_text)
		if dos_rep.detected {
			res.audit_passed = false
			res.audit_reasons << dos_rep.reason
			res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
				ts_ms:      now_ms
				guard:      'repetition_dos'
				action:     ctx.guard_mode
				session_id: inp.session_id
				reason:     dos_rep.reason
				detail:     'chunk=${dos_rep.chunk_len},repeats=${dos_rep.repeat_count}'
			})
		}
	}

	if inp.loop_msgs.len > 0 {
		dec := ctx.loop_table.check_with_session(inp.session_id, inp.loop_msgs)
		res.loop_action = dec.action
		if dec.action.len > 0 && dec.action != 'allow' {
			res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
				ts_ms:      now_ms
				guard:      'jev_loop_breaker'
				action:     res.loop_action
				session_id: inp.session_id
				reason:     dec.reason
			})
		}
	}

	if inp.shell_arg_key.len > 0 && inp.shell_arg_val.len > 0 {
		healed, did_heal := scheduler.heal_shell_regex_imbalance(inp.shell_arg_key, inp.shell_arg_val,
			inp.shell_repeated)
		res.healed_shell_val = healed
		res.shell_healed = did_heal
		if res.shell_healed && res.healed_shell_val != inp.shell_arg_val {
			res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
				ts_ms:      now_ms
				guard:      'shell_regex_heal'
				action:     'healed'
				session_id: inp.session_id
				reason:     'unbalanced_shell_regex'
				detail:     'healed_len=${res.healed_shell_val.len}'
			})
		}
	}

	if inp.image_bytes.len > 0 {
		img_ok, img_note := scheduler.guard_image_or_note(inp.image_bytes, ctx.image_mode)
		res.image_ok = img_ok
		res.image_note = img_note
		if !res.image_ok {
			reason := if res.image_note.len > 0 { res.image_note } else { 'image_guard_rejected' }
			if ctx.image_mode == .reject {
				res.audit_passed = false
				res.audit_reasons << reason
			}
			res.receipts << scheduler.format_guard_receipt_jsonl(contracts.GuardReceipt{
				ts_ms:      now_ms
				guard:      'image_guard'
				action:     ctx.image_mode.str()
				session_id: inp.session_id
				reason:     reason
			})
		}
	}

	if inp.stream_failed {
		infra.log_stream_failure(inp.stream_path, inp.stream_kind, inp.stream_model, inp.stream_elapsed_s,
			inp.stream_chunks, inp.stream_last_ev, inp.stream_preview)
	}

	return res
}

fn resolve_guard_session_id(req_map map[string]json2.Any) string {
	for key in ['session_id', 'conversation_id', 'user'] {
		if sv := req_map[key] {
			if sv !is json2.Null {
				t := sv.str().trim_space()
				if t.len > 0 {
					return derive_conversation_id(t)
				}
			}
		}
	}
	return 'anonymous'
}

pub fn (mut wt_st WebToolsState) apply_output_security_guards(req_map map[string]json2.Any, path string, prompt_context string, response_text string, tools []contracts.ParsedToolCall, finish_reason string) (string, infra.ServerGuardResult) {
	if response_text.len == 0 {
		return response_text, infra.ServerGuardResult{
			audit_passed:       true
			image_ok:           true
			sanitized_response: response_text
		}
	}
	mut ctx := wt_st.get_tool_ctx()
	conv_id := resolve_guard_session_id(req_map)
	guard_res := run_request_and_stream_guards(mut ctx, &ServerGuardInput{
		session_id:     conv_id
		prompt_context: prompt_context
		response_text:  response_text
		finish_reason:  finish_reason
		tools:          tools
		stream_path:    path
	})
	for receipt in guard_res.receipts {
		eprintln('[guard_receipt] ${receipt}')
	}
	if guard_res.injection_dominated {
		eprintln('[security] guard=indirect_injection_dominance path=${path} score=${guard_res.injection_dominance:.3f} session=${conv_id}')
	}
	if !guard_res.image_ok {
		eprintln('[security] guard=image_guard path=${path} ok=false note=${guard_res.image_note} session=${conv_id}')
	}
	if guard_res.markdown_flagged {
		return guard_res.sanitized_response, guard_res
	}
	return response_text, guard_res
}

pub fn (mut wt_st WebToolsState) prepare_server_tools_and_guards(mut req_map map[string]json2.Any, call_type string, _ string) {
	cfg := wt_st.cfg_store.snapshot()
	autoinject_server_tools(mut req_map, call_type, &cfg)
}
