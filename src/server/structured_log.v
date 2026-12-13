module server

import cognition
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
	level      string = 'info'
	event      string
	request_id string
	method     string
	path       string
	status     int
	latency_ms f64
	stream     bool
	detail     string
}

struct RequestIdState {
mut:
	mu       sync.Mutex
	seq      u64
	conn_ids map[int]string
}

@[heap]
struct RequestIdStateBox {
mut:
	st RequestIdState
}

const req_id_state_box = &RequestIdStateBox{}

fn sanitize_request_id(raw string) string {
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
pub fn resolve_request_id(req http.Request) string {
	for k in ['X-Request-Id', 'x-request-id', 'X-Request-ID'] {
		if v := req.header.get_custom(k) {
			clean := sanitize_request_id(v)
			if clean.len > 0 {
				return clean
			}
		}
	}
	mut box := unsafe { req_id_state_box }
	box.st.mu.@lock()
	box.st.seq++
	seq := box.st.seq
	box.st.mu.unlock()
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
	resp.header.add_custom('X-Request-Id', req_id) or {}
	return resp
}

fn set_conn_request_id(fd int, req_id string) {
	if fd < 0 || req_id.len == 0 {
		return
	}
	mut box := unsafe { req_id_state_box }
	box.st.mu.@lock()
	box.st.conn_ids[fd] = req_id
	box.st.mu.unlock()
}

fn clear_conn_request_id(fd int) {
	if fd < 0 {
		return
	}
	mut box := unsafe { req_id_state_box }
	box.st.mu.@lock()
	box.st.conn_ids.delete(fd)
	box.st.mu.unlock()
}

fn get_conn_request_id(fd int) string {
	if fd < 0 {
		return ''
	}
	mut box := unsafe { req_id_state_box }
	box.st.mu.@lock()
	id := box.st.conn_ids[fd] or { '' }
	box.st.mu.unlock()
	return id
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

// Formats a compact single-line JSONL event using jstr().
pub fn log_structured_event(ev StructuredLogEvent) string {
	lvl := if ev.level.len > 0 { ev.level } else { 'info' }
	ts_ms := time.now().unix_milli()
	lat := if math.is_nan(ev.latency_ms) || math.is_inf(ev.latency_ms, 0) {
		0.0
	} else {
		ev.latency_ms
	}
	mut sb := strings.new_builder(192)
	sb.write_string('{"ts_ms":${ts_ms},"level":${jstr(lvl)},"event":${jstr(ev.event)},"request_id":${jstr(ev.request_id)},"method":${jstr(ev.method)},"path":${jstr(ev.path)},"status":${ev.status},"latency_ms":${lat:.3f},"stream":${ev.stream}')
	if ev.detail.len > 0 {
		sb.write_string(',"detail":${jstr(ev.detail)}')
	}
	sb.write_u8(`}`)
	line := sb.str()
	if os.getenv('ESV_STRUCTURED_LOG') == '1' {
		eprintln(line)
	}
	return line
}

fn log_http_completion(req http.Request, path string, req_id string, resp http.Response, t0 u64) http.Response {
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	log_structured_event(StructuredLogEvent{
		level:      if resp.status_code >= 500 { 'error' } else { 'info' }
		event:      'http_request'
		request_id: req_id
		method:     req.method.str()
		path:       path
		status:     resp.status_code
		latency_ms: elapsed_ms
		stream:     false
	})
	return resp
}

fn (mut h Handler) dispatch_sse_with_req_id(req http.Request, path string, sse_map map[string]json2.Any, mut conn net.TcpConn) {
	req_id := resolve_request_id(req)
	set_conn_request_id(conn.handle, req_id)
	defer {
		clear_conn_request_id(conn.handle)
	}
	t0 := time.sys_mono_now()
	match path {
		'/v1/chat/completions' {
			h.stream_chat_completions_map(sse_map, mut conn)
		}
		'/v1/completions' {
			h.stream_completions_map(sse_map, mut conn)
		}
		'/v1/responses' {
			h.stream_responses_map(sse_map, mut conn)
		}
		'/v1/messages', '/v1/v1/messages' {
			h.stream_anthropic_messages_map(sse_map, mut conn)
		}
		else {}
	}
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	log_structured_event(StructuredLogEvent{
		level:      'info'
		event:      'sse_stream'
		request_id: req_id
		method:     req.method.str()
		path:       path
		status:     200
		latency_ms: elapsed_ms
		stream:     true
	})
}

// ============================================================================
// SystemOne Jev Schema Ergonomics & Per-Question Diagnostics Helpers
// ============================================================================

// Normalizes SystemOne question type strings, accepting case/whitespace-insensitive
// `bool` and `boolean` aliases as `noul`.
fn normalize_s1_qtype(raw string) string {
	low := raw.trim_space().to_lower()
	if low == 'bool' || low == 'boolean' {
		return 'noul'
	}
	return low
}

// Parses Jev noul criteria supporting both dict (`true`/`false`/`yes`/`no`/arbitrary labels)
// and list shapes (`["criterion 1", "criterion 2"]`).
fn parse_s1_noul_criteria(qid string, crit_any json2.Any) !(string, string) {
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
					bool { if cv { 'true' } else { 'false' } }
					int, i64, u64, f64, f32 { cv.str() }
					else { return error('question `${qid}` criteria value for `${ck}` must be a string') }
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
fn parse_s1_score_level_item(qid string, idx int, item json2.Any) !string {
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
fn parse_s1_state_any(state_any json2.Any) !string {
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
fn eval_request_loop_breaker(mut h Handler, msgs []tokenizer.ChatMessage) cognition.LoopBreakerDecision {
	mut lmsgs := []cognition.LoopTurnMsg{cap: msgs.len}
	for m in msgs {
		mut tcs := []cognition.LoopToolCall{cap: m.tool_calls.len}
		for tc in m.tool_calls {
			tcs << cognition.LoopToolCall{
				name:      tc.name
				arguments: tc.arguments
			}
		}
		lmsgs << cognition.LoopTurnMsg{
			role:       m.role
			content:    m.content
			tool_calls: tcs
		}
	}
	return h.loop_breaker.evaluate_request(lmsgs)
}

// Builds a recoverable HTTP 200 completion/SSE response when the multi-turn loop breaker hard-stops.
fn build_loop_hardstop_chat_resp(req_id string, model_name string, stream bool, dec cognition.LoopBreakerDecision) http.Response {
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
	resp.header.add_custom('X-ESV-Loop-Action', dec.action) or {}
	resp.header.add_custom('X-ESV-Loop-Sig', dec.sig) or {}
	return resp
}

fn build_loop_hardstop_anthropic_resp(req_id string, model_name string, dec cognition.LoopBreakerDecision) http.Response {
	msg := '[Agent Loop Hardstop] Repeated identical tool call blocked (sig=${dec.sig}, reason=${dec.reason}). Change strategy or parameters before retrying.'
	body := '{"id":${jstr(req_id)},"type":"message","role":"assistant","model":${jstr(model_name)},"content":[{"type":"text","text":${jstr(msg)}}],"stop_reason":"end_turn","stop_sequence":null,"usage":{"input_tokens":0,"output_tokens":0}}'
	mut resp := json_resp(.ok, body)
	resp.header.add_custom('X-ESV-Loop-Action', dec.action) or {}
	resp.header.add_custom('X-ESV-Loop-Sig', dec.sig) or {}
	return resp
}

// Appends a bounded single-line JSONL stream-failure record to `path` (no-op if `path == ''`).
pub fn log_stream_failure(path string, kind string, model string, elapsed_s f64, chunk_count int, last_event_type string, last_chunk_preview string) {
	p := path.trim_space()
	if p.len == 0 {
		return
	}
	ts_ms := time.now().unix_milli()
	el := if math.is_nan(elapsed_s) || math.is_inf(elapsed_s, 0) { 0.0 } else { elapsed_s }
	preview := if last_chunk_preview.len > 256 {
		last_chunk_preview[..256]
	} else {
		last_chunk_preview
	}
	line := '{"ts_ms":${ts_ms},"event":"stream_failure","kind":${jstr(kind)},"model":${jstr(model)},"elapsed_s":${el:.3f},"chunk_count":${chunk_count},"last_event_type":${jstr(last_event_type)},"last_chunk_preview":${jstr(preview)}}'
	mut f := os.open_append(p) or { return }
	f.writeln(line) or {}
	f.close()
}

// Formats a single-line JSONL tool-execution record.
pub fn log_tool_execution(req_id string, conv_id string, tool_name string, ok bool, elapsed_ms i64) string {
	ts_ms := time.now().unix_milli()
	line := '{"ts_ms":${ts_ms},"event":"tool_execution","request_id":${jstr(req_id)},"conv_id":${jstr(conv_id)},"tool_name":${jstr(tool_name)},"ok":${ok},"elapsed_ms":${elapsed_ms}}'
	if os.getenv('ESV_STRUCTURED_LOG') == '1' {
		eprintln(line)
	}
	return line
}
