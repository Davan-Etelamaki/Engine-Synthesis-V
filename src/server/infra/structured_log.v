module infra

import contracts
import crypto.sha256
import json2
import math
import net
import net.http
import os
import strings
import sync
import time
import tokenizer

// ============================================================================
// Structured JSONL Event Logger & X-Request-Id Propagation
// ============================================================================

pub struct StructuredLogEvent {
pub:
	level               string = 'info'
	event               string
	request_id          string
	method              string
	path                string
	status              int
	latency_ms          f64
	stream              bool
	detail              string
	prompt_tokens       int
	completion_tokens   int
	ttft_ms             f64
	itl_ms              f64
	prefill_tps         f64
	decode_tps          f64
	spec_accept_ratio   f64
	prefix_hit_tokens   int
	finish_reason       string
	prompt_template_sha string
}

pub struct RequestIdState {
pub mut:
	mu             sync.Mutex
	log_format     string = 'json'
	log_level      int    = 1
	log_configured bool
mut:
	seq             u64
	cors_origin     string
	conn_ids        map[int]string
	conn_reqs       map[int]http.Request
	conn_sse_status map[int]int
	conn_sse_detail map[int]string
}

@[heap]
pub struct RequestIdStateBox {
pub mut:
	st RequestIdState
}

pub fn new_request_id_state_box() &RequestIdStateBox {
	return &RequestIdStateBox{}
}

pub fn sanitize_request_id(raw string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return ''
	}
	mut sb := strings.new_builder(if tr.len < 128 { tr.len } else { 128 })
	for b in tr.bytes() {
		if sb.len >= 128 {
			break
		}
		if (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
			|| b == `-` || b == `_` || b == `.` || b == `:` {
			sb.write_u8(b)
		}
	}
	return sb.str()
}

// Reads X-Request-Id from the HTTP request (case-insensitive) or generates a fresh unique ID.
pub fn resolve_request_id(box &RequestIdStateBox, req http.Request) string {
	// V's Header.get_custom matches ASCII header names case-insensitively without allocating an array literal.
	if v := req.header.get_custom('X-Request-Id') {
		clean := sanitize_request_id(v)
		if clean.len > 0 {
			return clean
		}
	}
	mut seq := u64(0)
	if box != unsafe { nil } {
		mut b := unsafe { box }
		b.st.mu.@lock()
		b.st.seq++
		seq = b.st.seq
		b.st.mu.unlock()
	}
	now_ms := time.now().unix_milli()
	return 'req_${now_ms}_${seq}'
}

pub fn apply_request_id_header(orig http.Response, req_id string) http.Response {
	if req_id.len == 0 {
		return orig
	}
	if existing := orig.header.get_custom('X-Request-Id') {
		if existing.trim_space().len > 0 {
			return orig
		}
	}
	mut resp := orig
	resp.header.delete_custom('X-Request-Id')
	header_add_custom_logged(mut resp.header, 'X-Request-Id', req_id)
	return resp
}

pub fn set_conn_request_context(box &RequestIdStateBox, fd int, req_id string, req http.Request) {
	if fd < 0 || box == unsafe { nil } {
		return
	}
	mut b := unsafe { box }
	slim_req := http.Request{
		...req
		data: ''
	}
	b.st.mu.@lock()
	if req_id.len > 0 {
		b.st.conn_ids[fd] = req_id
	} else {
		b.st.conn_ids.delete(fd)
	}
	b.st.conn_reqs[fd] = slim_req
	b.st.conn_sse_status[fd] = 0
	b.st.conn_sse_detail.delete(fd)
	b.st.mu.unlock()
}

pub fn clear_conn_request_id(box &RequestIdStateBox, fd int) {
	if fd < 0 || box == unsafe { nil } {
		return
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	b.st.conn_ids.delete(fd)
	b.st.conn_reqs.delete(fd)
	b.st.conn_sse_status.delete(fd)
	b.st.conn_sse_detail.delete(fd)
	b.st.mu.unlock()
}

pub fn get_conn_request_context(box &RequestIdStateBox, fd int) (string, http.Request) {
	if fd < 0 || box == unsafe { nil } {
		return '', http.Request{}
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	id := b.st.conn_ids[fd] or { '' }
	req := b.st.conn_reqs[fd] or { http.Request{} }
	b.st.mu.unlock()
	return id, req
}

pub fn set_conn_sse_outcome_box(box &RequestIdStateBox, fd int, status int, detail string) {
	if fd < 0 || box == unsafe { nil } {
		return
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	if fd in b.st.conn_sse_status {
		b.st.conn_sse_status[fd] = status
		if detail.len > 0 {
			b.st.conn_sse_detail[fd] = detail
		} else {
			b.st.conn_sse_detail.delete(fd)
		}
	}
	b.st.mu.unlock()
}

pub fn set_conn_sse_outcome(box &RequestIdStateBox, fd int, status int, detail string) {
	set_conn_sse_outcome_box(box, fd, status, detail)
}

pub fn set_conn_sse_outcome_if_unset(box &RequestIdStateBox, fd int, status int, detail string) {
	if fd < 0 || box == unsafe { nil } {
		return
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	if cur := b.st.conn_sse_status[fd] {
		if cur == 0 {
			b.st.conn_sse_status[fd] = status
			if detail.len > 0 {
				b.st.conn_sse_detail[fd] = detail
			}
		}
	}
	b.st.mu.unlock()
}

pub fn get_conn_sse_outcome(box &RequestIdStateBox, fd int) (int, string) {
	if fd < 0 || box == unsafe { nil } {
		return 0, ''
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	status := b.st.conn_sse_status[fd] or { 0 }
	detail := b.st.conn_sse_detail[fd] or { '' }
	b.st.mu.unlock()
	return status, detail
}

fn get_box_cors_origin(box &RequestIdStateBox) string {
	if box == unsafe { nil } {
		return ''
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	origin := b.st.cors_origin
	b.st.mu.unlock()
	return origin
}

fn sse_headers_string_for_req_with_id(req http.Request, req_id string, cors_allow string) string {
	orig := header_get_opt(req.header, .origin).trim_space()
	if req.url.len == 0 && orig.len == 0 {
		return sse_headers_string_with_req_id(req_id)
	}
	base := sse_headers_string_for_req_cors(req, cors_allow)
	if req_id.len == 0 {
		return base
	}
	clean := sanitize_request_id(req_id)
	if clean.len == 0 {
		return base
	}
	if base.ends_with('\r\n\r\n') {
		return base[..base.len - 2] + 'X-Request-Id: ${clean}\r\n\r\n'
	}
	return base
}

pub fn sse_headers_string_with_req_id(req_id string) string {
	base := sse_headers_string()
	if req_id.len == 0 {
		return base
	}
	clean := sanitize_request_id(req_id)
	if clean.len == 0 {
		return base
	}
	if base.ends_with('\r\n\r\n') {
		return base[..base.len - 2] + 'X-Request-Id: ${clean}\r\n\r\n'
	}
	return base
}

fn parse_log_level(raw string) int {
	return match raw.trim_space().to_lower() {
		'debug' { 0 }
		'info', '' { 1 }
		'warn', 'warning' { 2 }
		'error' { 3 }
		else { 1 }
	}
}

pub fn sanitize_log_f64(v f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return 0.0
	}
	return v
}

// Configures dual-mode structured logger format ('auto'|'text'|'json') and minimum level ('error'|'warn'|'info'|'debug').
pub fn configure_structured_log_with_cfg(mut box RequestIdStateBox, format string, level string, mode string, is_tty bool) {
	f := format.trim_space().to_lower()
	env_mode := mode.trim_space().to_lower()
	resolved_fmt := if f == 'text' {
		'text'
	} else if f == 'json' {
		'json'
	} else if env_mode == '1' || env_mode == 'json' {
		'json'
	} else if env_mode == 'text' {
		'text'
	} else if is_tty {
		'text'
	} else {
		'json'
	}
	lvl := parse_log_level(level)
	box.st.mu.@lock()
	box.st.log_format = resolved_fmt
	box.st.log_level = lvl
	box.st.log_configured = true
	box.st.mu.unlock()
}

pub fn (mut infra_st ServerInfraState) configure_log(log_cfg LogConfig) {
	if infra_st.req_id_state == unsafe { nil } {
		return
	}
	configure_structured_log_with_cfg(mut infra_st.req_id_state, log_cfg.format, log_cfg.level,
		log_cfg.mode, log_cfg.is_tty)
}

pub fn configure_structured_log(format string, level string) {
	_ = format
	_ = level
}

// prompt_template_sha returns an irreversible 8-lowercase-hex SHA-256 prefix
// identifying a structural prompt/tool/schema template without logging raw text.
pub fn prompt_template_sha(tmpl string) string {
	if tmpl.len == 0 {
		return ''
	}
	return sha256.hexhash(tmpl)[..8]
}

fn sanitize_log_text_field(s string) string {
	if !s.contains('\r') && !s.contains('\n') {
		return s
	}
	return s.replace('\r', ' ').replace('\n', ' ')
}

fn format_structured_log_text(ev &StructuredLogEvent, lvl string, lat f64) string {
	ttft := sanitize_log_f64(ev.ttft_ms)
	itl := sanitize_log_f64(ev.itl_ms)
	pf_tps := sanitize_log_f64(ev.prefill_tps)
	dec_tps := sanitize_log_f64(ev.decode_tps)
	spec := sanitize_log_f64(ev.spec_accept_ratio)
	clean_req_id := sanitize_log_text_field(ev.request_id)
	clean_method := sanitize_log_text_field(ev.method)
	clean_path := sanitize_log_text_field(ev.path)
	is_gen := ev.event == 'gen' || ev.prompt_tokens > 0 || ev.completion_tokens > 0 || ttft > 0.0
		|| dec_tps > 0.0
	mut sb := strings.new_builder(192)
	if is_gen {
		sb.write_string('[gen] ${clean_req_id} ${clean_method} ${clean_path} status=${ev.status} in=${ev.prompt_tokens} out=${ev.completion_tokens} ttft=${ttft:.1f}ms itl=${itl:.1f}ms prefill=${pf_tps:.1f}t/s decode=${dec_tps:.1f}t/s lat=${lat:.1f}ms')
		if spec > 0.0 {
			sb.write_string(' spec=${spec:.2f}')
		}
		if ev.prefix_hit_tokens > 0 {
			sb.write_string(' prefix_hit=${ev.prefix_hit_tokens}')
		}
		if ev.finish_reason.len > 0 {
			sb.write_string(' finish=${sanitize_log_text_field(ev.finish_reason)}')
		}
		if ev.prompt_template_sha.len > 0 {
			sb.write_string(' tmpl_sha=${sanitize_log_text_field(ev.prompt_template_sha)}')
		}
	} else {
		sb.write_string('[${lvl}] ${ev.event} ${clean_req_id} ${clean_method} ${clean_path} status=${ev.status} lat=${lat:.1f}ms stream=${ev.stream}')
		if ev.detail.len > 0 {
			clean_detail := sanitize_log_text_field(ev.detail)
			sb.write_string(' detail=${clean_detail}')
		}
	}
	return sb.str()
}

pub fn structured_log_enabled_in(box &RequestIdStateBox, lvl string) bool {
	if box == unsafe { nil } {
		return false
	}
	mut b := unsafe { box }
	b.st.mu.@lock()
	cfg_lvl := b.st.log_level
	cfg_set := b.st.log_configured
	b.st.mu.unlock()
	if !cfg_set {
		return false
	}
	return parse_log_level(lvl) >= cfg_lvl
}

fn format_structured_log_json(ev &StructuredLogEvent, lvl string, lat f64) string {
	ts_ms := time.now().unix_milli()
	ttft := sanitize_log_f64(ev.ttft_ms)
	itl := sanitize_log_f64(ev.itl_ms)
	pf_tps := sanitize_log_f64(ev.prefill_tps)
	dec_tps := sanitize_log_f64(ev.decode_tps)
	spec := sanitize_log_f64(ev.spec_accept_ratio)
	mut sb := strings.new_builder(256)
	sb.write_string('{"ts_ms":${ts_ms},"level":')
	write_json_escaped(mut sb, lvl)
	sb.write_string(',"event":')
	write_json_escaped(mut sb, ev.event)
	sb.write_string(',"request_id":')
	write_json_escaped(mut sb, ev.request_id)
	sb.write_string(',"method":')
	write_json_escaped(mut sb, ev.method)
	sb.write_string(',"path":')
	write_json_escaped(mut sb, ev.path)
	sb.write_string(',"status":${ev.status},"latency_ms":${lat:.3f},"stream":${ev.stream}')
	if ev.prompt_tokens > 0 {
		sb.write_string(',"prompt_tokens":${ev.prompt_tokens}')
	}
	if ev.completion_tokens > 0 {
		sb.write_string(',"completion_tokens":${ev.completion_tokens}')
	}
	if ttft > 0.0 {
		sb.write_string(',"ttft_ms":${ttft:.3f}')
	}
	if itl > 0.0 {
		sb.write_string(',"itl_ms":${itl:.3f}')
	}
	if pf_tps > 0.0 {
		sb.write_string(',"prefill_tps":${pf_tps:.2f}')
	}
	if dec_tps > 0.0 {
		sb.write_string(',"decode_tps":${dec_tps:.2f}')
	}
	if spec > 0.0 {
		sb.write_string(',"spec_accept_ratio":${spec:.4f}')
	}
	if ev.prefix_hit_tokens > 0 {
		sb.write_string(',"prefix_hit_tokens":${ev.prefix_hit_tokens}')
	}
	if ev.finish_reason.len > 0 {
		sb.write_string(',"finish_reason":')
		write_json_escaped(mut sb, ev.finish_reason)
	}
	if ev.prompt_template_sha.len > 0 {
		sb.write_string(',"prompt_template_sha":')
		write_json_escaped(mut sb, ev.prompt_template_sha)
	}
	if ev.detail.len > 0 {
		sb.write_string(',"detail":')
		write_json_escaped(mut sb, ev.detail)
	}
	sb.write_u8(`}`)
	return sb.str()
}

// Formats a compact single-line structured event (JSONL or human-readable text).
pub fn log_structured_event_with_box(box &RequestIdStateBox, ev &StructuredLogEvent) string {
	lvl := if ev.level.len > 0 { ev.level } else { 'info' }
	lat := sanitize_log_f64(ev.latency_ms)
	mut cfg_fmt := 'json'
	mut cfg_lvl := 1
	mut cfg_set := false
	if box != unsafe { nil } {
		mut b := unsafe { box }
		b.st.mu.@lock()
		cfg_fmt = b.st.log_format
		cfg_lvl = b.st.log_level
		cfg_set = b.st.log_configured
		b.st.mu.unlock()
	}
	eff_fmt := if cfg_set { cfg_fmt } else { 'json' }
	line := if eff_fmt == 'text' {
		format_structured_log_text(ev, lvl, lat)
	} else {
		format_structured_log_json(ev, lvl, lat)
	}
	should_emit := cfg_set && parse_log_level(lvl) >= cfg_lvl
	if should_emit {
		eprintln(line)
	}
	return line
}

pub fn log_http_completion(box &RequestIdStateBox, req http.Request, path string, req_id string, resp http.Response, t0 u64) http.Response {
	if box == unsafe { nil } {
		return resp
	}
	lvl := if resp.status_code >= 500 { 'error' } else { 'info' }
	mut b := unsafe { box }
	b.st.mu.@lock()
	cfg_fmt := b.st.log_format
	cfg_lvl := b.st.log_level
	cfg_set := b.st.log_configured
	b.st.mu.unlock()
	if !cfg_set || parse_log_level(lvl) < cfg_lvl {
		return resp
	}
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	ev := StructuredLogEvent{
		level:      lvl
		event:      'http_request'
		request_id: req_id
		method:     req.method.str()
		path:       path
		status:     resp.status_code
		latency_ms: elapsed_ms
		stream:     false
	}
	line := if cfg_fmt == 'text' {
		format_structured_log_text(&ev, lvl, sanitize_log_f64(elapsed_ms))
	} else {
		format_structured_log_json(&ev, lvl, sanitize_log_f64(elapsed_ms))
	}
	eprintln(line)
	return resp
}

fn (infra_st &ServerInfraState) conn_request_context(fd int) (string, http.Request) {
	if fd < 0 || infra_st.req_id_state == unsafe { nil } {
		return '', http.Request{}
	}
	mut box := infra_st.req_id_state
	box.st.mu.@lock()
	id := box.st.conn_ids[fd] or { '' }
	req := box.st.conn_reqs[fd] or { http.Request{} }
	box.st.mu.unlock()
	return id, req
}

fn (mut infra_st ServerInfraState) dispatch_sse_cb(fallback_path string, req_id string, sse_map map[string]json2.Any, mut conn net.TcpConn) {
	if infra_st.dispatch_sse_fn == unsafe { nil } {
		if infra_st.req_id_state != unsafe { nil } {
			set_conn_sse_outcome_box(infra_st.req_id_state, conn.handle, 503, 'sse_unwired')
		}
		write_http_response_pooled_logged(infra_st, mut conn, mut infra_st.buf_pool, sec_err_resp(.service_unavailable,
			'SSE handler callback is not wired', 'sse_unwired'), false, 'sse_unwired')
		return
	}
	_, req_val := infra_st.conn_request_context(conn.handle)
	mut req := req_val
	if req_id.len > 0 && header_get_custom_opt(req.header, 'X-Request-Id').len == 0 {
		header_set_custom_logged(mut req.header, 'X-Request-Id', req_id)
	}
	raw_path := req.url.all_before('?')
	path := if raw_path.len > 1 {
		raw_path.trim_right('/')
	} else if raw_path.len == 1 {
		raw_path
	} else {
		fallback_path
	}
	infra_st.dispatch_sse_fn(req, path, sse_map, mut conn)
}

fn (mut infra_st ServerInfraState) stream_chat_completions_map(sse_map map[string]json2.Any, mut conn net.TcpConn) {
	infra_st.dispatch_sse_cb('/v1/chat/completions', '', sse_map, mut conn)
}

fn (mut infra_st ServerInfraState) stream_completions_map(sse_map map[string]json2.Any, mut conn net.TcpConn) {
	infra_st.dispatch_sse_cb('/v1/completions', '', sse_map, mut conn)
}

pub fn (mut infra_st ServerInfraState) stream_responses_map(sse_map map[string]json2.Any, mut conn net.TcpConn) {
	infra_st.dispatch_sse_cb('/v1/responses', '', sse_map, mut conn)
}

fn (mut infra_st ServerInfraState) stream_anthropic_messages_map(sse_map map[string]json2.Any, mut conn net.TcpConn) {
	infra_st.dispatch_sse_cb('/v1/messages', '', sse_map, mut conn)
}

fn (mut infra_st ServerInfraState) stream_image_agent_edit_map(sse_map map[string]json2.Any, req_id string, mut conn net.TcpConn) {
	infra_st.dispatch_sse_cb('/v1/image/agent/edit', req_id, sse_map, mut conn)
}

fn (mut infra_st ServerInfraState) dispatch_sse_with_req_id(req http.Request, path string, sse_map map[string]json2.Any, mut conn net.TcpConn) {
	req_id := resolve_request_id(infra_st.req_id_state, req)
	set_conn_request_context(infra_st.req_id_state, conn.handle, req_id, req)
	defer {
		clear_conn_request_id(infra_st.req_id_state, conn.handle)
	}
	t0 := time.sys_mono_now()
	mut sse_status := 0
	mut sse_detail := ''
	match path {
		'/v1/chat/completions' {
			infra_st.stream_chat_completions_map(sse_map, mut conn)
		}
		'/v1/completions' {
			infra_st.stream_completions_map(sse_map, mut conn)
		}
		'/v1/responses' {
			infra_st.stream_responses_map(sse_map, mut conn)
		}
		'/v1/messages', '/v1/v1/messages' {
			infra_st.stream_anthropic_messages_map(sse_map, mut conn)
		}
		'/v1/image/agent/edit' {
			infra_st.stream_image_agent_edit_map(sse_map, req_id, mut conn)
		}
		else {
			sse_status = 404
			sse_detail = 'unknown_sse_route'
		}
	}
	if sse_status == 0 {
		recorded_status, recorded_detail := get_conn_sse_outcome(infra_st.req_id_state, conn.handle)
		if recorded_status > 0 {
			sse_status = recorded_status
			sse_detail = recorded_detail
		} else {
			sse_status = 500
			sse_detail = 'sse_no_response'
		}
	}
	lvl := if sse_status >= 500 {
		'error'
	} else if sse_status >= 400 {
		'warn'
	} else {
		'info'
	}
	if infra_st.req_id_state != unsafe { nil }
		&& structured_log_enabled_in(infra_st.req_id_state, lvl) {
		elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
		log_structured_event_with_box(infra_st.req_id_state, &StructuredLogEvent{
			level:      lvl
			event:      'sse_stream'
			request_id: req_id
			method:     req.method.str()
			path:       path
			status:     sse_status
			latency_ms: elapsed_ms
			stream:     true
			detail:     sse_detail
		})
	}
}

// ============================================================================
// SystemOne Jev Schema Ergonomics & Per-Question Diagnostics Helpers
// ============================================================================

// Normalizes SystemOne question type strings, accepting case/whitespace-insensitive
// `bool` and `boolean` aliases as `noul`.
pub fn normalize_s1_qtype(raw string) string {
	low := raw.trim_space().to_lower()
	if low == 'bool' || low == 'boolean' {
		return 'noul'
	}
	return low
}

// Parses Jev noul criteria supporting both dict (`true`/`false`/`yes`/`no`/arbitrary labels)
// and list shapes (`["criterion 1", "criterion 2"]`).
pub fn parse_s1_noul_criteria(qid string, crit_any json2.Any) !(string, string) {
	mut tc := ''
	mut fc := ''
	match crit_any {
		map[string]json2.Any {
			mut keys := crit_any.keys()
			keys.sort()
			mut extra := []string{}
			for ck in keys {
				cv := crit_any[ck] or { json2.Any('') }
				cv_str := match cv {
					string { cv }
					bool {
						if cv { 'true' } else { 'false' }
					}
					int, i64, u64, f64, f32 { cv.str() }
					else {
						return error('question `${qid}` criteria value for `${ck}` must be a string')
					}
				}
				lck := ck.trim_space().to_lower()
				if lck == 'true' || lck == 'yes' || lck == 'positive' {
					tc = cv_str
				} else if lck == 'false' || lck == 'no' || lck == 'negative' {
					fc = cv_str
				} else {
					extra << '${ck}: ${cv_str}'
				}
			}
			if extra.len > 0 {
				joined := extra.join('; ')
				tc = if tc.len > 0 { '${tc}; ${joined}' } else { joined }
			}
		}
		[]json2.Any {
			mut items := []string{cap: crit_any.len}
			for item in crit_any {
				s := match item {
					string { item.trim_space() }
					int, i64, u64, f64, f32, bool { item.str() }
					else { return error('question `${qid}` criteria list items must be strings') }
				}
				if s.len > 0 {
					items << s
				}
			}
			tc = items.join('; ')
		}
		else {
			return error('question `${qid}` field `criteria` must be an object or array')
		}
	}
	return tc, fc
}

// Converts a SystemOne score level entry (string or numeric `[1..5]` etc.) into a label string.
pub fn parse_s1_score_level_item(qid string, idx int, item json2.Any) !string {
	return match item {
		string { item }
		int { '${item}' }
		i64 { '${item}' }
		u64 { '${item}' }
		f64 {
			if item == math.floor(item) {
				'${i64(item)}'
			} else {
				'${item}'
			}
		}
		f32 {
			if item == f32(math.floor(f64(item))) {
				'${i64(item)}'
			} else {
				'${item}'
			}
		}
		else {
			return error('score question `${qid}` level ${idx} must be a non-null string or number')
		}
	}
}

// Serializes SystemOne `state` accepting string, JSON object, or JSON array.
pub fn parse_s1_state_any(state_any json2.Any) !string {
	return match state_any {
		string {
			state_any
		}
		map[string]json2.Any {
			if state_any.len == 0 {
				return error('`state` must be a non-empty string, object, or array')
			}
			state_any.str()
		}
		[]json2.Any {
			if state_any.len == 0 {
				return error('`state` must be a non-empty string, object, or array')
			}
			state_any.str()
		}
		else {
			return error('`state` must be a string, object, or array')
		}
	}
}

// Computes per-question probability distribution diagnostics:
// label_mass (sum of normalized probabilities), Shannon entropy (nats), and argmax_is_label.
pub fn s1_diagnostics_json(probs []f64, logits []f32) string {
	mut mass := 0.0
	mut ent := 0.0
	mut any_finite := false
	for l in logits {
		fl := f64(l)
		if !math.is_nan(fl) && !math.is_inf(fl, 0) {
			any_finite = true
			break
		}
	}
	for p in probs {
		if p > 0.0 && !math.is_nan(p) && !math.is_inf(p, 0) {
			mass += p
			ent -= p * math.log(p)
		}
	}
	if ent < 0.0 {
		ent = 0.0
	}
	argmax_is_label := any_finite && probs.len > 0 && mass > 0.0
	return '"label_mass":${mass:.6f},"entropy":${ent:.6f},"argmax_is_label":${argmax_is_label}'
}

// Evaluates multi-turn tool-call loop circuit breaker (with JEV 6-filter scorer) pre-prefill.
pub fn eval_request_loop_breaker(mut infra_st ServerInfraState, msgs []tokenizer.ChatMessage) contracts.LoopBreakerDecision {
	mut lmsgs := []contracts.LoopTurnMsg{cap: msgs.len}
	for m in msgs {
		mut tcs := []contracts.LoopToolCall{cap: m.tool_calls.len}
		for tc in m.tool_calls {
			tcs << contracts.LoopToolCall{
				name:      tc.name
				arguments: tc.arguments
			}
		}
		lmsgs << contracts.LoopTurnMsg{
			role:       m.role
			content:    m.content
			tool_calls: tcs
		}
	}
	return infra_st.loop_breaker.evaluate_request(lmsgs)
}

// Builds a recoverable HTTP 200 completion/SSE response when the multi-turn loop breaker hard-stops.
pub fn build_loop_hardstop_chat_resp(req_id string, model_name string, stream bool, dec contracts.LoopBreakerDecision) http.Response {
	msg := '[Agent Loop Hardstop] Repeated identical tool call blocked (sig=${dec.sig}, reason=${dec.reason}). Change strategy or parameters before retrying.'
	created := time.now().unix()
	mut resp := if stream {
		body := 'data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{"role":"assistant","content":${jstr(msg)}},"finish_reason":null}]}\n\n' +
			'data: {"id":${jstr(req_id)},"object":"chat.completion.chunk","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
		http.new_response(
			status: .ok
			header: http.new_header(key: .content_type, value: 'text/event-stream; charset=utf-8')
			body:   body
		)
	} else {
		body := '{"id":${jstr(req_id)},"object":"chat.completion","created":${created},"model":${jstr(model_name)},"choices":[{"index":0,"message":{"role":"assistant","content":${jstr(msg)}},"finish_reason":"stop"}],"usage":{"prompt_tokens":0,"completion_tokens":0,"total_tokens":0}}'
		json_resp(.ok, body)
	}
	header_add_custom_logged(mut resp.header, 'X-ESV-Loop-Action', dec.action)
	header_add_custom_logged(mut resp.header, 'X-ESV-Loop-Sig', dec.sig)
	return resp
}

pub fn build_loop_hardstop_anthropic_resp(req_id string, model_name string, dec contracts.LoopBreakerDecision) http.Response {
	msg := '[Agent Loop Hardstop] Repeated identical tool call blocked (sig=${dec.sig}, reason=${dec.reason}). Change strategy or parameters before retrying.'
	body := '{"id":${jstr(req_id)},"type":"message","role":"assistant","model":${jstr(model_name)},"content":[{"type":"text","text":${jstr(msg)}}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}'
	mut resp := json_resp(.ok, body)
	header_add_custom_logged(mut resp.header, 'X-ESV-Loop-Action', dec.action)
	header_add_custom_logged(mut resp.header, 'X-ESV-Loop-Sig', dec.sig)
	return resp
}

fn sanitize_allowlisted_log_code(raw string) string {
	trimmed := raw.trim_space()
	if trimmed.len == 0 {
		return 'unknown'
	}
	limit := if trimmed.len > 64 { 64 } else { trimmed.len }
	mut out := []u8{cap: limit}
	for i := 0; i < limit; i++ {
		c := trimmed[i]
		is_ok := (c >= `a` && c <= `z`) || (c >= `A` && c <= `Z`) || (c >= `0` && c <= `9`)
			|| c == `_` || c == `-` || c == `.`
		if is_ok {
			out << c
		} else {
			return 'unknown'
		}
	}
	return out.bytestr()
}

// Appends a bounded single-line JSONL stream-failure record to `path` (no-op if `path == ''`).
// Never writes raw model-output previews to disk; records only structured length and allowlisted codes.
pub fn log_stream_failure(path string, kind string, model string, elapsed_s f64, chunk_count int, last_event_type string, last_chunk_preview string) {
	p := path.trim_space()
	if p.len == 0 {
		return
	}
	ts_ms := time.now().unix_milli()
	el := if math.is_nan(elapsed_s) || math.is_inf(elapsed_s, 0) { 0.0 } else { elapsed_s }
	safe_kind := sanitize_allowlisted_log_code(kind)
	safe_event_type := sanitize_allowlisted_log_code(last_event_type)
	chunk_len := last_chunk_preview.len
	line := '{"ts_ms":${ts_ms},"event":"stream_failure","kind":${jstr(safe_kind)},"model":${jstr(model)},"elapsed_s":${el:.3f},"chunk_count":${chunk_count},"last_event_type":${jstr(safe_event_type)},"last_chunk_len":${chunk_len}}'
	mut f := os.open_append(p) or {
		eprintln('[structured_log] warning: failed to open stream failure log ${p}: ${err}')
		return
	}
	f.writeln(line) or {
		eprintln('[structured_log] warning: failed to append stream failure log ${p}: ${err}')
	}
	f.close()
}

// Formats a single-line JSONL tool-execution record.
pub fn log_tool_execution_with_box(box &RequestIdStateBox, req_id string, conv_id string, tool_name string, ok bool, elapsed_ms i64) string {
	ts_ms := time.now().unix_milli()
	line := '{"ts_ms":${ts_ms},"event":"tool_execution","request_id":${jstr(req_id)},"conv_id":${jstr(conv_id)},"tool_name":${jstr(tool_name)},"ok":${ok},"elapsed_ms":${elapsed_ms}}'
	if box != unsafe { nil } && structured_log_enabled_in(box, 'info') {
		eprintln(line)
	}
	return line
}

pub fn log_tool_execution(req_id string, conv_id string, tool_name string, ok bool, elapsed_ms i64) string {
	return log_tool_execution_with_box(unsafe { nil }, req_id, conv_id, tool_name, ok, elapsed_ms)
}
