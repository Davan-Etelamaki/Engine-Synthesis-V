// Scope: Cross-surface contract test coupling image op schemas, agent UI actions, and op parser to web/admin.js and web/admin.html.
// Targets: ops.canonical_image_op_schemas, image_agent_allowed_ui_actions, image_agent_op_item_extra_props_json, parse_image_op_item, imgStudioAgentHandleUiAction.
// Invariants: zero unimplemented client_only ops, every allowed control_studio action handled, every advertised extra op prop parsed via lookup_op_field, and every getElementById target present in web/admin.html.
module image_routes

import diffusion.ops
import json2
import os
import server.image_agent

fn co_repo_root() string {
	return os.dir(os.dir(os.dir(os.dir(@FILE))))
}

fn co_read_repo_file(rel string) string {
	path := os.join_path(co_repo_root(), rel)
	return os.read_file(path) or { panic('failed to read ${path}: ${err}') }
}

fn co_read_admin_html() string {
	mut parts := [co_read_repo_file('web/admin.html')]
	mut partials := os.walk_ext(os.join_path(co_repo_root(), 'web/admin/partials'), '.html')
	partials.sort()
	assert partials.len > 0, 'no admin html partials found under web/admin/partials'
	for p in partials {
		parts << os.read_file(p) or { panic('failed to read ${p}: ${err}') }
	}
	return parts.join('\n')
}

fn co_read_admin_js() string {
	mut files := os.walk_ext(os.join_path(co_repo_root(), 'web/admin/js'), '.js')
	files.sort()
	assert files.len > 0, 'no admin js modules found under web/admin/js'
	mut parts := []string{cap: files.len}
	for f in files {
		parts << os.read_file(f) or { panic('failed to read ${f}: ${err}') }
	}
	return parts.join('\n')
}

fn co_extract_top_level_fn(src string, header string) string {
	start := if idx := src.index('export ' + header) {
		idx
	} else {
		src.index(header) or { panic('missing function header: ${header}') }
	}
	rest := src[start..]
	end_rel := rest.index('\n}') or { panic('missing closing brace for function: ${header}') }
	return rest[..end_rel + 2]
}

fn co_extract_get_element_by_ids(fn_body string) []string {
	needle := 'document.getElementById('
	mut ids := []string{}
	mut pos := 0
	for {
		idx := fn_body.index_after(needle, pos) or { break }
		mut i := idx + needle.len
		for i < fn_body.len && (fn_body[i] == ` ` || fn_body[i] == `\t`) {
			i++
		}
		if i >= fn_body.len {
			break
		}
		q := fn_body[i]
		if q != `'` && q != `"` {
			pos = i + 1
			continue
		}
		i++
		start := i
		for i < fn_body.len && fn_body[i] != q {
			i++
		}
		if i < fn_body.len {
			id := fn_body[start..i]
			if id.len > 0 && id !in ids {
				ids << id
			}
		}
		pos = i + 1
	}
	return ids
}

fn test_client_only_ops_handled_in_admin_js() {
	admin_js := co_read_admin_js()
	mut client_ops := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if spec.client_only {
			client_ops << spec.op
		}
	}
	assert client_ops.len >= 11, 'expected at least 11 client_only ops, got ${client_ops.len}'
	for expected in ['style.clear', 'draw.text', 'svg', 'stack.create', 'stack.update', 'stack.delete',
		'stack.reorder', 'stack.duplicate', 'stack.merge', 'stack.clip_mask', 'stack.mask_attach'] {
		assert expected in client_ops, 'expected client_only op missing from canonical schema: ${expected}'
	}
	mut missing := []string{}
	for op in client_ops {
		if !admin_js.contains("opName === '${op}'") {
			missing << op
		}
	}
	assert missing.len == 0, 'client_only ops missing handler in web/admin.js: ${missing.join(', ')}'
}

fn test_control_studio_actions_handled_in_admin_js() {
	admin_js := co_read_admin_js()
	handler := co_extract_top_level_fn(admin_js, 'function imgStudioAgentHandleUiAction(ev)')
	assert image_agent.image_agent_allowed_ui_actions.len > 0
	mut missing := []string{}
	for action in image_agent.image_agent_allowed_ui_actions {
		if !handler.contains("action === '${action}'") {
			missing << action
		}
	}
	assert missing.len == 0, 'control_studio actions missing in imgStudioAgentHandleUiAction: ${missing.join(', ')}'
}

fn test_agent_op_extra_props_parsed_via_lookup_op_field() {
	raw_props := '{' + image_agent.image_agent_op_item_extra_props_json() + '}'
	dec := json2.decode[json2.Any](raw_props) or {
		assert false, 'failed to decode image_agent.image_agent_op_item_extra_props_json(): ${err}'
		return
	}
	props_map := dec.as_map()
	assert props_map.len > 0, 'expected non-empty extra op props schema'
	ops_routes := co_read_repo_file('src/server/image_agent/image_json_parse.v')
	parser_body := co_extract_top_level_fn(ops_routes, 'fn parse_image_op_item(')
	mut missing := []string{}
	for key, _ in props_map {
		if !parser_body.contains("lookup_op_field(p_map, a_map, m, '${key}')") {
			missing << key
		}
	}
	assert missing.len == 0, 'extra op props not parsed via lookup_op_field in parse_image_op_item: ${missing.join(', ')}'
}

fn co_extract_sse_payloads(src string, event_name string) []string {
	needles := ['write_agent_sse_event(', 'emit_agent_sse_checked(']
	marker := ", '${event_name}', "
	mut out := []string{}
	mut pos := 0
	for {
		mut idx := -1
		for needle in needles {
			cand := src.index_after(needle, pos) or { continue }
			if idx < 0 || cand < idx {
				idx = cand
			}
		}
		if idx < 0 {
			break
		}
		line_end := src.index_after('\n', idx) or { src.len }
		line := src[idx..line_end]
		if line.contains(marker) {
			after := line.all_after(marker)
			out << after
		}
		pos = line_end + 1
	}
	return out
}

fn co_extract_json_status_value(payload string) string {
	key := '"status":"'
	idx := payload.index(key) or { return '' }
	start := idx + key.len
	end := payload.index_after('"', start) or { return '' }
	return payload[start..end]
}

fn test_ui_action_get_element_by_id_targets_exist_in_admin_html() {
	admin_js := co_read_admin_js()
	admin_html := co_read_admin_html()
	handler := co_extract_top_level_fn(admin_js, 'function imgStudioAgentHandleUiAction(ev)')
	ids := co_extract_get_element_by_ids(handler)
	assert ids.len >= 1, 'expected at least 1 document.getElementById call in imgStudioAgentHandleUiAction'
	mut missing := []string{}
	for id in ids {
		if !admin_html.contains('id="${id}"') {
			missing << id
		}
	}
	assert missing.len == 0, 'getElementById targets missing in web/admin.html: ${missing.join(', ')}'
}

fn test_agent_sse_done_status_and_max_turns_contract_parity() {
	session_v := co_read_repo_file('src/server/image_agent/image_agent_session.v')
	admin_js := co_read_admin_js()
	handle_ev := co_extract_top_level_fn(admin_js, 'function imgStudioAgentHandleEvent(eventName, payload)')
	run_fn := co_extract_top_level_fn(admin_js, 'async function imgStudioAgentRun(opts)')

	done_payloads := co_extract_sse_payloads(session_v, 'done')
	assert done_payloads.len >= 4, 'expected at least 4 done SSE emissions, got ${done_payloads.len}'
	mut statuses := []string{}
	for p in done_payloads {
		st := co_extract_json_status_value(p)
		assert st.len > 0, 'done SSE payload missing literal status field: ${p}'
		if st !in statuses {
			statuses << st
		}
	}
	for expected in ['waiting_user', 'completed', 'cancelled', 'max_turns'] {
		assert expected in statuses, 'expected done.status missing from image_agent_session.v: ${expected}'
	}
	assert handle_ev.contains("else if (eventName === 'done')"), 'missing done event branch in imgStudioAgentHandleEvent'
	assert handle_ev.contains("if (ev.status === 'waiting_user')"), 'missing explicit waiting_user branch in done handler'
	assert handle_ev.contains('ev.turns_used'), 'done handler must display ev.turns_used'
	assert handle_ev.contains('ev.staged_count'), 'done handler must display ev.staged_count'
	assert handle_ev.contains("ev.status ? String(ev.status) : 'Ready'"), 'done handler must render non-waiting_user ev.status consistently'

	session_payloads := co_extract_sse_payloads(session_v, 'session')
	assert session_payloads.len >= 1, 'expected at least 1 session SSE emission'
	for p in session_payloads {
		assert p.contains('"max_turns":'), 'session SSE payload missing max_turns: ${p}'
	}
	assert run_fn.count('max_turns: 0') >= 2, 'imgStudioAgentRun must send max_turns: 0 for both initial and follow-up requests'
	assert handle_ev.contains('ev.max_turns !== undefined && ev.max_turns !== null'), 'session handler must check both 0 and non-zero ev.max_turns explicitly'
	assert handle_ev.contains('Number(ev.max_turns) || 0'), 'session handler must normalize ev.max_turns=0 and non-zero values'
	assert image_agent.clamp_agent_max_turns(0) == 0
	assert image_agent.clamp_agent_max_turns(12) == 12
}

fn test_agent_sse_error_and_tool_result_field_parity() {
	session_v := co_read_repo_file('src/server/image_agent/image_agent_session.v')
	admin_js := co_read_admin_js()
	handle_ev := co_extract_top_level_fn(admin_js, 'function imgStudioAgentHandleEvent(eventName, payload)')
	handle_tr := co_extract_top_level_fn(admin_js, 'function imgStudioAgentHandleToolResult(ev)')

	err_payloads := co_extract_sse_payloads(session_v, 'error')
	assert err_payloads.len >= 6, 'expected at least 6 error SSE emissions, got ${err_payloads.len}'
	for p in err_payloads {
		assert p.contains('"code":'), 'error SSE payload missing code field: ${p}'
		assert p.contains('"message":'), 'error SSE payload missing message field: ${p}'
	}
	assert handle_ev.contains("else if (eventName === 'error')"), 'missing error event branch in imgStudioAgentHandleEvent'
	assert handle_ev.contains('ev.code'), 'error handler must read ev.code'
	assert handle_ev.contains('ev.message'), 'error handler must read ev.message'

	tr_payloads := co_extract_sse_payloads(session_v, 'tool_result')
	assert tr_payloads.len >= 1, 'expected at least 1 tool_result SSE emission'
	for p in tr_payloads {
		for field in ['"ok":', '"latency_ms":', '"staged_layer_id":', '"thumb_b64":', '"error_code":',
			'"error_detail":'] {
			assert p.contains(field), 'tool_result SSE payload missing ${field}: ${p}'
		}
	}
	assert handle_ev.contains("else if (eventName === 'tool_result')"), 'missing tool_result event branch in imgStudioAgentHandleEvent'
	for js_field in ['ev.ok', 'ev.latency_ms', 'ev.staged_layer_id', 'ev.thumb_b64', 'ev.error_code',
		'ev.error_detail'] {
		assert handle_tr.contains(js_field), 'imgStudioAgentHandleToolResult missing handler for ${js_field}'
	}
}

fn test_run_layer_ops_queue_guards_in_admin_js() {
	admin_js := co_read_admin_js()
	handler := co_extract_top_level_fn(admin_js, 'function imgStudioAgentHandleUiAction(ev)')
	branch_idx := handler.index("else if (action === 'run_layer_ops')") or {
		assert false, 'missing run_layer_ops branch in imgStudioAgentHandleUiAction'
		return
	}
	branch := handler[branch_idx..]
	next_idx := branch.index("else if (action === 'save_skill')") or {
		assert false, 'missing save_skill branch boundary after run_layer_ops'
		return
	}
	body := branch[..next_idx]
	cap_sess := body.index('const reqSessionId = imgStudioAgentState.sessionId;') or { -1 }
	cap_seq := body.index('const reqSeq = imgStudioAgentState.runSeq;') or { -1 }
	prev_q := body.index('state.imgStudioAgentApplyQueue') or { -1 }
	then_idx := body.index('prevQueue.then(() => {') or { -1 }
	guard_idx := body.index('if (imgStudioAgentState.sessionId !== reqSessionId || imgStudioAgentState.runSeq !== reqSeq)') or {
		-1
	}
	exec_idx := body.index('return imgStudioExecuteEditorOps(opsArr, { fromAgent: true, fromAiEdit: true, commitToCanvas: true });') or {
		-1
	}
	catch_idx := body.index('}).catch((err) => {') or { -1 }
	err_guard_idx := body.index_after('if (imgStudioAgentState.sessionId === reqSessionId && imgStudioAgentState.runSeq === reqSeq)', catch_idx) or {
		-1
	}
	status_idx := body.index_after("imgStudioAgentSetStatus('Layer op failed: ' + msg, true);", err_guard_idx) or {
		-1
	}
	assign_q := body.index('state.imgStudioAgentApplyQueue = queuedOps;') or { -1 }

	assert cap_sess >= 0 && cap_seq >= 0, 'run_layer_ops must capture sessionId and runSeq before queueing'
	assert prev_q >= 0 && then_idx > prev_q, 'run_layer_ops must chain onto state.imgStudioAgentApplyQueue'
	assert cap_sess < then_idx && cap_seq < then_idx, 'sessionId and runSeq must be captured before prevQueue.then'
	assert guard_idx > then_idx && exec_idx > guard_idx, 'stale sessionId/runSeq guard must precede imgStudioExecuteEditorOps'
	assert catch_idx > exec_idx, 'run_layer_ops queue must attach .catch to prevent promise poisoning'
	assert err_guard_idx > catch_idx && status_idx > err_guard_idx, 'failure status must be gated on matching sessionId/runSeq'
	assert body[catch_idx..assign_q].contains('return false;'), '.catch must return false to resolve queuedOps cleanly'
	assert assign_q > catch_idx, 'state.imgStudioAgentApplyQueue must be updated to the caught queuedOps promise'
}

fn test_chat_sse_client_parses_event_and_error_frames() {
	admin_js := co_read_admin_js()
	stream_v := co_read_repo_file('src/server/protocols/openai/openai_completions_stream.v')
	assert stream_v.contains("event: error\\ndata: "), 'server must emit event: error SSE frames'
	assert admin_js.contains("let curEvent = 'message';"), 'chat SSE client must track curEvent'
	assert admin_js.contains("else if (line.startsWith('event:'))"), 'chat SSE client must parse event: lines'
	assert admin_js.contains("if (evt === 'error' || (parsed && (parsed['type'] === 'error' || (parsed['error'] !== undefined && parsed['error'] !== null))))"), 'chat SSE client must detect event: error and structured error payloads'
	assert admin_js.contains('throw new Error(formatChatSseError(parsed, dataStr));'), 'chat SSE client must throw on SSE error frames instead of marking ready'
	assert admin_js.contains('if (curData.length > 0) {\n            dispatchChatSseEvent();'), 'chat SSE client must flush trailing SSE event at EOF'
}

fn test_server_exec_ops_routed_in_admin_js() {
	admin_js := co_read_admin_js()
	set_start := admin_js.index('const IMG_STUDIO_SERVER_EXEC_OPS = new Set([') or {
		assert false, 'missing IMG_STUDIO_SERVER_EXEC_OPS set in web/admin.js'
		return
	}
	set_rest := admin_js[set_start..]
	set_end := set_rest.index(']);') or {
		assert false, 'missing closing delimiter for IMG_STUDIO_SERVER_EXEC_OPS'
		return
	}
	set_body := set_rest[..set_end + 3]
	route_fn := co_extract_top_level_fn(admin_js, 'function imgStudioShouldRouteToServer(opName, op)')
	dual_path := ['draw.stroke', 'draw.gradient', 'xform.crop', 'xform.basic']
	mut server_ops := []string{}
	mut missing := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if !spec.server_exec {
			continue
		}
		server_ops << spec.op
		if spec.op in dual_path {
			if !route_fn.contains("k === '${spec.op}'") {
				missing << '${spec.op} (missing dual-path branch in imgStudioShouldRouteToServer)'
			}
		} else if !set_body.contains("'${spec.op}'") {
			missing << spec.op
		}
	}
	assert server_ops.len >= 40, 'expected at least 40 server_exec ops, got ${server_ops.len}'
	assert missing.len == 0, 'canonical server_exec ops missing from web/admin.js routing: ${missing.join(', ')}'
	assert admin_js.contains("k.startsWith('comp.')"), 'imgStudioIsServerPixelOp must include comp.* prefix'
}

fn test_server_ops_fail_closed_on_http_error_in_admin_js() {
	admin_js := co_read_admin_js()
	exec_fn := co_extract_top_level_fn(admin_js, 'async function imgStudioExecuteEditorOps(ops, opts)')
	guard_idx := exec_fn.index('if (httpStatus >= 400 || !o.allowLocalFallback)') or {
		assert false, 'flushServerBatch catch must fail closed on HTTP >= 400 or without explicit allowLocalFallback'
		return
	}
	fallback_idx := exec_fn.index("out.appliedOps.push('style.set(local)')") or {
		assert false, 'expected explicit offline fallback branch after fail-closed guard'
		return
	}
	assert guard_idx < fallback_idx, 'fail-closed guard must run before any local fallback mutation'
	guard_block := exec_fn[guard_idx..fallback_idx]
	assert guard_block.contains('out.ok = false;'), 'fail-closed branch must set out.ok = false'
	assert guard_block.contains('out.error = errMsg;'), 'fail-closed branch must propagate sanitized error'
	assert guard_block.contains('out.skippedOps.push('), 'fail-closed branch must record skipped ops'
	assert guard_block.contains("imgStudioSetStatus('Server op failed: '"), 'fail-closed branch must surface error in status'
	assert guard_block.contains('return true;'), 'fail-closed branch must abort and return before local approximations'
}
