// Scope: Canonical web_search and web_fetch wiring inside the image agent session.
// Targets: image_agent_tool_schemas_json_ex, build_agent_upstream_request_json_ex, summarize_agent_tool_call, execute_agent_tool_call_with_ctx.
// Invariants: schema gating by flags, privacy-safe summaries, fail-closed disabled/missing-SearXNG handling, and SSRF refusal.
module server

import config
import json2
import os

fn make_web_tool_test_cfg(enabled bool, searxng_url string) (config.RuntimeConfig, string) {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_image_agent_web_tools_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = enabled
	cfg.searxng_url = searxng_url
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	return cfg, tmp_dir
}

fn make_web_tool_test_session() ImageAgentSession {
	return ImageAgentSession{
		session_id: 'web-tool-test'
	}
}

fn find_tool_schema_by_name(raw_json string, name string) ?map[string]json2.Any {
	dec := json2.decode[json2.Any](raw_json) or { return none }
	if dec !is []json2.Any {
		return none
	}
	for item in dec.as_array() {
		if item !is map[string]json2.Any {
			continue
		}
		fn_any := item.as_map()['function'] or { continue }
		if fn_any !is map[string]json2.Any {
			continue
		}
		fm := fn_any.as_map()
		if nv := fm['name'] {
			if nv.str() == name {
				return fm
			}
		}
	}
	return none
}

fn test_image_agent_web_tool_schemas_gated() {
	disabled := image_agent_tool_schemas_json_ex(false, false)
	assert find_tool_schema_by_name(disabled, 'web_search') == none
	assert find_tool_schema_by_name(disabled, 'web_fetch') == none

	enabled := image_agent_tool_schemas_json_ex(true, true)
	ws := find_tool_schema_by_name(enabled, 'web_search') or {
		assert false, 'web_search schema missing when enabled'
		return
	}
	ws_params := ws['parameters'] or {
		assert false, 'web_search missing parameters'
		return
	}
	ws_props := ws_params.as_map()['properties'] or {
		assert false, 'web_search missing properties'
		return
	}
	assert 'query' in ws_props.as_map()

	wf := find_tool_schema_by_name(enabled, 'web_fetch') or {
		assert false, 'web_fetch schema missing when enabled'
		return
	}
	wf_params := wf['parameters'] or {
		assert false, 'web_fetch missing parameters'
		return
	}
	wf_props := wf_params.as_map()['properties'] or {
		assert false, 'web_fetch missing properties'
		return
	}
	assert 'url' in wf_props.as_map()

	// Ensure summarize_agent_tool_call does not leak raw query strings or URLs.
	ws_sum := summarize_agent_tool_call('web_search', '{"query":"private search query"}')
	assert ws_sum == 'Searching the web'
	assert !ws_sum.contains('private')
	wf_sum := summarize_agent_tool_call('web_fetch', '{"url":"https://example.invalid/secret"}')
	assert wf_sum == 'Fetching web page'
	assert !wf_sum.contains('example.invalid')
}

fn test_image_agent_web_tools_fail_closed_when_disabled() {
	mut sess := make_web_tool_test_session()
	epoch := get_image_interrupt_epoch()

	mut nil_ctx := &ServerToolContext(unsafe { nil })
	ws_nil := execute_agent_tool_call_with_ctx(mut sess, 'web_search', '{"query":"test"}',
		epoch, 'req-nil-ws', mut nil_ctx)
	assert !ws_nil.ok
	assert ws_nil.error_code == 'web_tools_disabled'

	wf_nil := execute_agent_tool_call_with_ctx(mut sess, 'web_fetch',
		'{"url":"https://example.invalid/"}', epoch, 'req-nil-wf', mut nil_ctx)
	assert !wf_nil.ok
	assert wf_nil.error_code == 'web_tools_disabled'

	cfg, tmp_dir := make_web_tool_test_cfg(false, '')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut disabled_ctx := new_server_tool_context(cfg)
	ws_dis := execute_agent_tool_call_with_ctx(mut sess, 'web_search', '{"query":"test"}',
		epoch, 'req-dis-ws', mut disabled_ctx)
	assert !ws_dis.ok
	assert ws_dis.error_code == 'web_tools_disabled'

	wf_dis := execute_agent_tool_call_with_ctx(mut sess, 'web_fetch',
		'{"url":"https://example.invalid/"}', epoch, 'req-dis-wf', mut disabled_ctx)
	assert !wf_dis.ok
	assert wf_dis.error_code == 'web_tools_disabled'
}

fn test_image_agent_web_tools_empty_searxng_and_ssrf_blocked() {
	mut sess := make_web_tool_test_session()
	epoch := get_image_interrupt_epoch()

	cfg, tmp_dir := make_web_tool_test_cfg(true, '')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut ctx := new_server_tool_context(cfg)
	ctx.web_cfg = WebToolsConfig{
		searxng_url: ''
	}

	ws := execute_agent_tool_call_with_ctx(mut sess, 'web_search', '{"query":"color theory"}',
		epoch, 'req-empty-searx', mut ctx)
	assert !ws.ok

	wf_loopback := execute_agent_tool_call_with_ctx(mut sess, 'web_fetch',
		'{"url":"http://127.0.0.1:1/"}', epoch, 'req-ssrf-loop', mut ctx)
	assert !wf_loopback.ok
	assert wf_loopback.error_code == 'ssrf_refused'

	wf_meta := execute_agent_tool_call_with_ctx(mut sess, 'web_fetch',
		'{"url":"http://169.254.169.254/latest/meta-data/"}', epoch, 'req-ssrf-meta', mut ctx)
	assert !wf_meta.ok
	assert wf_meta.error_code == 'ssrf_refused'
}

fn test_build_agent_upstream_request_json_ex_web_flags() {
	sess := make_web_tool_test_session()
	off_json := build_agent_upstream_request_json_ex('test', 'medium', &sess, false, false)
	assert !off_json.contains('"name":"web_search"')
	assert !off_json.contains('"name":"web_fetch"')

	on_json := build_agent_upstream_request_json_ex('test', 'medium', &sess, true, true)
	assert on_json.contains('"name":"web_search"')
	assert on_json.contains('"name":"web_fetch"')
}
