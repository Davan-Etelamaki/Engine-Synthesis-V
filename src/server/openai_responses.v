module server

import cognition
import crypto.sha256
import json2
import net
import net.http
import strings
import sync
import time
import tokenizer

const responses_meta_max_entries = 2048

@[heap]
struct ResponsesMetadataStore {
mut:
	mu    sync.Mutex
	meta  map[string]string
	order []string
}

const g_responses_meta_store = &ResponsesMetadataStore{}

fn responses_meta_touch_locked(mut st ResponsesMetadataStore, id string) {
	mut idx := -1
	for i, k in st.order {
		if k == id {
			idx = i
			break
		}
	}
	if idx >= 0 {
		st.order.delete(idx)
	}
	st.order << id
}

fn responses_meta_put(id string, meta_json string) {
	if id.len == 0 {
		return
	}
	mut st := unsafe { g_responses_meta_store }
	st.mu.@lock()
	if id !in st.meta {
		for st.meta.len >= responses_meta_max_entries && st.order.len > 0 {
			oldest := st.order[0]
			st.order.delete(0)
			st.meta.delete(oldest)
		}
	}
	st.meta[id] = if meta_json.len > 0 { meta_json } else { '{}' }
	responses_meta_touch_locked(mut st, id)
	st.mu.unlock()
}

fn responses_meta_get(id string) string {
	mut st := unsafe { g_responses_meta_store }
	st.mu.@lock()
	v := st.meta[id] or {
		st.mu.unlock()
		return '{}'
	}
	responses_meta_touch_locked(mut st, id)
	st.mu.unlock()
	return v
}

fn responses_meta_delete(id string) {
	mut st := unsafe { g_responses_meta_store }
	st.mu.@lock()
	st.meta.delete(id)
	for i := 0; i < st.order.len; i++ {
		if st.order[i] == id {
			st.order.delete(i)
			break
		}
	}
	st.mu.unlock()
}

// ===== /v1/responses — Full OpenAI Responses API Parity + State Store =====

struct PreparedResponsesRequest {
	model_name                  string
	sys_instructions            string
	previous_response_id        string
	owner_key_hash              string
	store_flag                  bool
	stream                      bool
	msgs                        []tokenizer.ChatMessage
	media                       []MediaAttachment
	tools                       []tokenizer.ChatTool
	custom_tool_names           map[string]bool
	tool_choice_none            bool
	parallel_tool_calls         bool = true
	include_encrypted_reasoning bool
	return_progress             bool
	params                      cognition.SamplerParams
	enable_think                bool
	preserve_think              bool
	custom_tpl                  string
	tools_json                  string
	response_format_json        string
	prompt                      string
	loop_dec                    cognition.LoopDecision
	metadata_json                string = '{}'
	truncation                   string = 'disabled'
	service_tier                 string = 'default'
	stream_options_include_usage bool
	safety_identifier            string
	prompt_cache_retention       string
mut:
	fwd_extras RequestForwardExtras
}

fn responses_err(status http.Status, msg string, etype string, param string, code string) http.Response {
	mut pb := 'null'
	if param.len > 0 {
		pb = jstr(param)
	}
	mut resp := json_resp(status, '{"error":{"message":${jstr(msg)},"type":${jstr(etype)},"param":${pb},"code":${jstr(code)}}}')
	if status == .too_many_requests {
		resp.header.set(.retry_after, '2')
	} else if status == .service_unavailable {
		resp.header.set(.retry_after, '1')
	}
	return resp
}

fn responses_err_from(err_str string, fallback_param string) http.Response {
	parts := err_str.split('|')
	if parts.len == 3 {
		st := if parts[1] == 'model_not_found' || parts[1] == 'resource_not_found' {
			http.Status.not_found
		} else {
			http.Status.bad_request
		}
		return responses_err(st, parts[2], 'invalid_request_error', parts[0], parts[1])
	}
	return responses_err(.bad_request, err_str, 'invalid_request_error', fallback_param, 'invalid_input')
}

fn resp_usage_json(prompt_toks int, comp_toks int, reasoning_toks int, cached_toks int) string {
	return resp_usage_json_with_cache_write(prompt_toks, comp_toks, reasoning_toks, cached_toks, 0)
}

fn resp_usage_json_with_cache_write(prompt_toks int, comp_toks int, reasoning_toks int, cached_toks int, cache_write_toks int) string {
	cw := if cache_write_toks > 0 { cache_write_toks } else { 0 }
	return '{"input_tokens":${prompt_toks},"input_tokens_details":{"cached_tokens":${cached_toks},"cache_write_tokens":${cw}},"prompt_tokens_details":{"cached_tokens":${cached_toks}},"output_tokens":${comp_toks},"output_tokens_details":{"reasoning_tokens":${reasoning_toks}},"total_tokens":${prompt_toks + comp_toks}}'
}

fn responses_turn_state_token(resp_id string) string {
	return 'ts_' + sha256.sum256('turn_state:${resp_id}'.bytes()).hex()[..16]
}

fn (mut h Handler) apply_responses_parity_headers(mut resp http.Response, resp_id string, reasoning_included bool) {
	header_add_custom_logged(mut resp.header, 'x-esv-turn-state', responses_turn_state_token(resp_id))
	header_add_custom_logged(mut resp.header, 'x-reasoning-included', if reasoning_included {
		'true'
	} else {
		'false'
	})
	h.metrics.mu.@lock()
	active := h.metrics.active_jobs
	h.metrics.mu.unlock()
	cfg := h.cfg_store.snapshot()
	max_b := if cfg.max_batch_size > 0 { cfg.max_batch_size } else { 1 }
	mut pct := active * 100 / max_b
	if pct > 100 {
		pct = 100
	}
	header_add_custom_logged(mut resp.header, 'x-esv-primary-used-percent', '${pct}')
	header_add_custom_logged(mut resp.header, 'x-esv-primary-window-minutes', '1')
	header_add_custom_logged(mut resp.header, 'x-esv-secondary-used-percent', '${pct}')
	header_add_custom_logged(mut resp.header, 'x-esv-secondary-window-minutes', '60')
}

fn resp_reasoning_item_json_enc(rs_id string, status string, text string, enc_content string) string {
	enc_part := if enc_content.len > 0 { ',"encrypted_content":${jstr(enc_content)}' } else { '' }
	sum_part := if text.len > 0 { '[{"type":"summary_text","text":${jstr(text)}}]' } else { '[]' }
	return '{"type":"reasoning","id":${jstr(rs_id)},"status":${jstr(status)},"summary":${sum_part},"content":[{"type":"reasoning_text","text":${jstr(text)}}]${enc_part}}'
}

fn resp_item_json(msg_id string, status string, text string) string {
	return resp_item_json_with_logprobs(msg_id, status, text, '')
}

fn response_format_requires_json_schema(rf_json string) (bool, bool) {
	trimmed := rf_json.trim_space()
	if trimmed.len == 0 {
		return false, false
	}
	rf_map := decode_json_object(trimmed) or {
		eprintln('[engine-synthesis] warn=response_format_decode_failed err=${err}')
		return true, true
	}
	rf_type := (rf_map['type'] or { json2.Any('') }).str().to_lower()
	if rf_type == 'json_schema' || 'json_schema' in rf_map || 'properties' in rf_map {
		return true, false
	}
	return false, false
}

fn validate_structured_json_schema_response(rf_json string, output_text string, vocab_strs []string) bool {
	rf_map := decode_json_object(rf_json) or {
		eprintln('[engine-synthesis] warn=json_schema_rf_decode_failed err=${err}')
		return false
	}
	mut schema_json := ''
	if js_any := rf_map['json_schema'] {
		if js_any !is map[string]json2.Any {
			return false
		}
		js_map := js_any.as_map()
		s_any := js_map['schema'] or { return false }
		schema_json = s_any.json_str()
	} else if s_any := rf_map['schema'] {
		if s_any !is map[string]json2.Any {
			return false
		}
		schema_json = s_any.json_str()
	} else if 'properties' in rf_map {
		schema_json = rf_json
	}
	if schema_json.trim_space().len == 0 {
		return false
	}
	if g := cognition.compile_json_schema_to_gbnf(schema_json) {
		if g.rules.len == 0 {
			return false
		}
	} else {
		return false
	}
	mut la := cognition.new_json_schema_lookahead(schema_json, false) or {
		eprintln('[engine-synthesis] warn=json_schema_lookahead_init_failed err=${err}')
		return false
	}
	if vocab_strs.len > 0 {
		forced := la.next_forced_tokens(vocab_strs, 4)
		if forced.len > 0 {
			if la.preview_draft(forced, vocab_strs) < 0 {
				return false
			}
		}
		mask := la.pda.build_allowed_bitmask(vocab_strs)
		if mask.len == 0 {
			return false
		}
	}
	trimmed := output_text.trim_space()
	fb := la.pda.forced_bytes(16)
	if fb.len > 0 && !trimmed.starts_with(fb.bytestr()) {
		return false
	}
	if !la.pda.feed_text(trimmed) {
		return false
	}
	if !la.pda.validate_complete_json() {
		return false
	}
	// Enforce JSON Schema string "pattern" constraints via cognition.regex_matches_pattern.
	if schema_map := decode_json_object(schema_json) {
		if props_any := schema_map['properties'] {
			if props_any is map[string]json2.Any {
				if out_map := decode_json_object(trimmed) {
					for pname, pspec_any in props_any.as_map() {
						if pspec_any !is map[string]json2.Any {
							continue
						}
						pmap := pspec_any.as_map()
						pat_any := pmap['pattern'] or { continue }
						pat_str := pat_any.str()
						if pat_str.len == 0 {
							continue
						}
						val_any := out_map[pname] or { continue }
						if val_any !is string {
							return false
						}
						matched := cognition.regex_matches_pattern(pat_str, val_any.str()) or {
							eprintln('[engine-synthesis] warn=json_schema_pattern_compile_failed field=${pname} err=${err}')
							return false
						}
						if !matched {
							return false
						}
					}
				}
			}
		}
	}
	return true
}

fn resp_item_json_with_logprobs(msg_id string, status string, text string, logprobs_json string) string {
	lp_part := if logprobs_json.len > 0 { ',"logprobs":${logprobs_json}' } else { '' }
	return '{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":${jstr(status)},"content":[{"type":"output_text","text":${jstr(text)},"annotations":[]${lp_part}}]}'
}

fn resp_function_call_item_json(fc_id string, call_id string, name string, args_json string, status string) string {
	return '{"type":"function_call","id":${jstr(fc_id)},"call_id":${jstr(call_id)},"name":${jstr(name)},"arguments":${jstr(args_json)},"status":${jstr(status)}}'
}

fn resp_custom_tool_call_item_json(ctc_id string, call_id string, name string, raw_input string, status string) string {
	return '{"type":"custom_tool_call","id":${jstr(ctc_id)},"call_id":${jstr(call_id)},"name":${jstr(name)},"input":${jstr(raw_input)},"status":${jstr(status)}}'
}

fn extract_custom_tool_input(tc cognition.ParsedToolCall, fallback_json string) string {
	if inp := tc.args['input'] {
		return inp
	}
	if tc.args.len == 1 {
		for _, v in tc.args {
			return v
		}
	}
	return fallback_json
}

fn resp_object_json(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool) string {
	return resp_object_json_with_meta(id, created, srv_model, status, inc_reason, err_msg, output_json, output_text, usage_json, prev_id, store_flag, '{}')
}

fn resp_object_json_with_meta(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool, metadata_json string) string {
	return resp_object_json_with_meta_code(id, created, srv_model, status, inc_reason, err_msg,
		if err_msg.len > 0 { 'internal_error' } else { '' }, output_json, output_text, usage_json,
		prev_id, store_flag, metadata_json)
}

fn resp_object_json_with_opts(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, err_code string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool, metadata_json string, truncation string, service_tier string, safety_identifier string, prompt_cache_retention string) string {
	base := resp_object_json_with_meta_code(id, created, srv_model, status, inc_reason, err_msg,
		err_code, output_json, output_text, usage_json, prev_id, store_flag, metadata_json)
	if !base.ends_with('}') {
		return base
	}
	mut extra := strings.new_builder(128)
	if truncation.len > 0 {
		extra.write_string(',"truncation":${jstr(truncation)}')
	}
	if service_tier.len > 0 {
		extra.write_string(',"service_tier":${jstr(service_tier)}')
	}
	if safety_identifier.len > 0 {
		extra.write_string(',"safety_identifier":${jstr(safety_identifier)}')
	}
	if prompt_cache_retention.len > 0 {
		extra.write_string(',"prompt_cache_retention":${jstr(prompt_cache_retention)}')
	}
	return '${base[..base.len - 1]}${extra.str()}}'
}

fn resp_object_json_with_meta_code(id string, created i64, srv_model string, status string, inc_reason string, err_msg string, err_code string, output_json string, output_text string, usage_json string, prev_id string, store_flag bool, metadata_json string) string {
	mut sb := strings.new_builder(512)
	prev_val := if prev_id.len > 0 { jstr(prev_id) } else { 'null' }
	meta_val := if metadata_json.len > 0 { metadata_json } else { '{}' }
	sb.write_string('{"id":${jstr(id)},"object":"response","created_at":${created},"created":${created},"model":${jstr(srv_model)},"status":${jstr(status)},"previous_response_id":${prev_val},"store":${store_flag},"metadata":${meta_val}')
	if inc_reason.len > 0 {
		sb.write_string(',"incomplete_details":{"reason":${jstr(inc_reason)}}')
	}
	if err_msg.len > 0 {
		code_val := if err_code.len > 0 { err_code } else { 'internal_error' }
		sb.write_string(',"error":{"type":"error","code":${jstr(code_val)},"message":${jstr(err_msg)}}')
	}
	sb.write_string(',"output":[${output_json}],"output_text":${jstr(output_text)}')
	if usage_json.len > 0 {
		sb.write_string(',"usage":${usage_json}')
	}
	sb.write_string('}')
	return sb.str()
}

fn sse_named_event(mut sb strings.Builder, event string, data string) {
	sb.write_string('event: ${event}\ndata: ${data}\n\n')
}

const responses_max_tool_calls = 256

@[heap]
struct ResponsesStreamState {
mut:
	seq_num                     int
	output_index                int
	active_type                 string
	active_id                   string
	active_sb                   strings.Builder = strings.new_builder(128)
	reasoning_sb                strings.Builder = strings.new_builder(128)
	text_sb                     strings.Builder = strings.new_builder(256)
	tool_calls                  []tokenizer.ChatToolCall
	completed_items             []string
	has_message_or_tool         bool
	started                     bool
	write_ok                    bool = true
	include_encrypted_reasoning bool
	compaction_secret           []u8
	tc_streaming                bool
	tc_closed_by_delta          bool
	tc_closed_name              string
	tc_id                       string
	tc_call_id                  string
	tc_name                     string
	tc_is_custom                bool
	tc_param_idx                int
	tc_cur_key                  string
	tc_cur_val                  string
	tc_cur_args                 string
	tc_cur_is_raw               bool
	tc_cur_schema               string
	tc_args_sb                  strings.Builder = strings.new_builder(128)
	coal_phase_kind             string
	coal_phase_id               string
	coal_kind                   string
	coal_id                     string
	coal_idx                    int
	coal_sb                     strings.Builder = strings.new_builder(256)
	emit_sb                     strings.Builder = strings.new_builder(512)
	coal_last_ns                i64
	coal_phase_emits            int
}

fn (mut st ResponsesStreamState) emit(send_event fn (string, string) bool, ev_type string, body_fields string) bool {
	if !st.write_ok { return false }
	if st.coal_sb.len > 0 && !st.flush_delta(send_event) { return false }
	sn := st.seq_num
	st.seq_num++
	payload := '{"type":${jstr(ev_type)},"sequence_number":${sn},${body_fields}}'
	if !send_event(ev_type, payload) {
		st.write_ok = false
		return false
	}
	return true
}

fn (mut st ResponsesStreamState) emit_checked(send_event fn (string, string) bool, ev_type string, body_fields string, resp_id string) {
	if !st.emit(send_event, ev_type, body_fields) {
		eprintln('[engine-synthesis] /v1/responses warn=sse_emit_failed event=${ev_type} resp_id=${resp_id}')
	}
}

fn (mut st ResponsesStreamState) close_active_item_checked(send_event fn (string, string) bool, item_status string, resp_id string) {
	if !st.close_active_item(send_event, item_status) {
		eprintln('[engine-synthesis] /v1/responses warn=close_active_item_failed status=${item_status} resp_id=${resp_id}')
	}
}

fn (mut st ResponsesStreamState) flush_delta(send_event fn (string, string) bool) bool {
	if st.coal_sb.len == 0 { return true }
	kind, id, idx := st.coal_kind, st.coal_id, st.coal_idx
	chunk := st.coal_sb.str()
	st.coal_sb.go_back_to(0)
	st.coal_kind = ''
	st.coal_last_ns = time.now().unix_nano()
	return st.emit_delta_now(send_event, kind, id, idx, chunk)
}

fn (mut st ResponsesStreamState) emit_delta_now(send_event fn (string, string) bool, kind string, id string, idx int, chunk string) bool {
	if !st.write_ok { return false }
	ev_type := match kind {
		'reasoning' { 'response.reasoning_summary_text.delta' }
		'content' { 'response.output_text.delta' }
		'fc_args' { 'response.function_call_arguments.delta' }
		'ctc_input' { 'response.custom_tool_call_input.delta' }
		else { return true }
	}
	sn := st.seq_num
	st.seq_num++
	st.emit_sb.go_back_to(0)
	st.emit_sb.write_string('{"type":"')
	st.emit_sb.write_string(ev_type)
	st.emit_sb.write_string('","sequence_number":')
	st.emit_sb.write_string(sn.str())
	st.emit_sb.write_string(',"item_id":')
	write_json_escaped(mut st.emit_sb, id)
	st.emit_sb.write_string(',"output_index":')
	st.emit_sb.write_string(idx.str())
	if kind == 'reasoning' {
		st.emit_sb.write_string(',"summary_index":0')
	} else if kind == 'content' {
		st.emit_sb.write_string(',"content_index":0')
	}
	st.emit_sb.write_string(',"delta":')
	write_json_escaped(mut st.emit_sb, chunk)
	st.emit_sb.write_u8(`}`)
	payload := st.emit_sb.str()
	if !send_event(ev_type, payload) {
		st.write_ok = false
		return false
	}
	if kind == 'reasoning' {
		rt_sn := st.seq_num
		st.seq_num++
		rt_payload := '{"type":"response.reasoning_text.delta","sequence_number":${rt_sn},"item_id":${jstr(id)},"output_index":${idx},"content_index":0,"delta":${jstr(chunk)}}'
		if !send_event('response.reasoning_text.delta', rt_payload) {
			st.write_ok = false
			return false
		}
	}
	return true
}

fn (mut st ResponsesStreamState) emit_delta(send_event fn (string, string) bool, kind string, id string, idx int, text string) bool {
	if text.len == 0 { return true }
	if kind != st.coal_phase_kind || id != st.coal_phase_id {
		if !st.flush_delta(send_event) { return false }
		st.coal_phase_kind = kind
		st.coal_phase_id = id
		st.coal_phase_emits = 1
		st.coal_last_ns = time.now().unix_nano()
		return st.emit_delta_now(send_event, kind, id, idx, text)
	}
	if st.coal_phase_emits < 3 {
		st.coal_phase_emits++
		st.coal_last_ns = time.now().unix_nano()
		return st.emit_delta_now(send_event, kind, id, idx, text)
	}
	st.coal_kind, st.coal_id, st.coal_idx = kind, id, idx
	st.coal_sb.write_string(text)
	if st.coal_sb.len >= 256 || (time.now().unix_nano() - st.coal_last_ns) >= 33_000_000 {
		return st.flush_delta(send_event)
	}
	return true
}

fn (mut st ResponsesStreamState) close_active_item(send_event fn (string, string) bool, item_status string) bool {
	if st.active_type == 'reasoning' {
		txt, idx, aid := st.active_sb.str(), st.output_index, st.active_id
		if !st.emit(send_event, 'response.reasoning_summary_text.done', '"item_id":${jstr(aid)},"output_index":${idx},"summary_index":0,"text":${jstr(txt)}') {
			return false
		}
		if !st.emit(send_event, 'response.reasoning_summary_part.done', '"item_id":${jstr(aid)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":${jstr(txt)}}') {
			return false
		}
		enc_c := if st.include_encrypted_reasoning && txt.len > 0 {
			sign_compaction_summary(st.compaction_secret, txt)
		} else {
			''
		}
		item_json := resp_reasoning_item_json_enc(aid, item_status, txt, enc_c)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(aid)},"output_index":${idx},"item":${item_json}') {
			return false
		}
		st.completed_items << item_json
		st.output_index++
		st.active_type, st.active_id, st.active_sb = '', '', strings.new_builder(128)
	}
	if st.active_type == 'message' {
		txt, idx, aid := st.active_sb.str(), st.output_index, st.active_id
		if !st.emit(send_event, 'response.output_text.done', '"item_id":${jstr(aid)},"output_index":${idx},"content_index":0,"text":${jstr(txt)}') {
			return false
		}
		if !st.emit(send_event, 'response.content_part.done', '"item_id":${jstr(aid)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":${jstr(txt)},"annotations":[]}') {
			return false
		}
		item_json := resp_item_json(aid, item_status, txt)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(aid)},"output_index":${idx},"item":${item_json}') {
			return false
		}
		st.completed_items << item_json
		st.output_index++
		st.active_type, st.active_id, st.active_sb = '', '', strings.new_builder(128)
	}
	if st.tc_streaming { return st.close_active_tool_item(send_event, item_status) }
	return true
}

fn (mut h Handler) run_responses_stream(prep &PreparedResponsesRequest, resp_id string, created i64, send_event fn (string, string) bool) (StoredResponse, string, int, int, int, bool) {
	mut st := &ResponsesStreamState{
		include_encrypted_reasoning: prep.include_encrypted_reasoning
		compaction_secret:           effective_compaction_secret(h.compaction_secret)
	}
	mut h_ptr := &h
	custom_names := prep.custom_tool_names.clone()
	mut run_extras := prep.fwd_extras
	if run_extras.request_id.len == 0 {
		run_extras.request_id = resp_id
	}
	if prep.return_progress {
		run_extras.on_progress = fn [mut st, send_event] (processed int, total int, cached int) bool {
			return st.emit(send_event, 'response.prefill.progress', '"processed_tokens":${processed},"total_tokens":${total},"cached_tokens":${cached}')
		}
	}

	on_start := fn [mut st, send_event, resp_id, created, prep] (_prompt_toks int) bool {
		st.started = true
		in_prog := resp_object_json_with_meta(resp_id, created, prep.model_name, 'in_progress', '', '', '', '', '', prep.previous_response_id, prep.store_flag, prep.metadata_json)
		if !st.emit(send_event, 'response.created', '"response":${in_prog}') { return false }
		return st.emit(send_event, 'response.in_progress', '"response":${in_prog}')
	}

	mut srv_buf := &StreamServerToolBuf{}
	on_delta := fn [mut st, mut h_ptr, mut srv_buf, send_event, custom_names, prep] (d cognition.StreamDelta) bool {
		if d.reasoning.len > 0 {
			if st.active_type != 'reasoning' {
				if st.active_type.len > 0 || st.tc_streaming {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				rs_id := h_ptr.next_hex_id('rs') or {
					eprintln('[server] err=next_hex_id_failed prefix=rs')
					return false
				}
				idx := st.output_index
				if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"reasoning","id":${jstr(rs_id)},"status":"in_progress","summary":[],"content":[]}') {
					return false
				}
				if !st.emit(send_event, 'response.reasoning_summary_part.added', '"item_id":${jstr(rs_id)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":""}') {
					return false
				}
				st.active_type = 'reasoning'
				st.active_id = rs_id
				st.active_sb = strings.new_builder(128)
			}
			st.active_sb.write_string(d.reasoning)
			st.reasoning_sb.write_string(d.reasoning)
			if !st.emit_delta(send_event, 'reasoning', st.active_id, st.output_index, d.reasoning) {
				return false
			}
		}
		if d.content.len > 0 && !(st.active_type != 'message' && d.content.trim_space().len == 0) {
			if st.active_type != 'message' {
				if st.active_type.len > 0 || st.tc_streaming {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				msg_id := h_ptr.next_hex_id('msg') or {
					eprintln('[server] err=next_hex_id_failed prefix=msg')
					return false
				}
				idx := st.output_index
				if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}') {
					return false
				}
				if !st.emit(send_event, 'response.content_part.added', '"item_id":${jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}') {
					return false
				}
				st.active_type = 'message'
				st.active_id = msg_id
				st.active_sb = strings.new_builder(256)
				st.has_message_or_tool = true
			}
			st.active_sb.write_string(d.content)
			st.text_sb.write_string(d.content)
			if !st.emit_delta(send_event, 'content', st.active_id, st.output_index, d.content) {
				return false
			}
		}
		if td := d.tool_call_delta {
			if h_ptr.cfg_store.snapshot().server_tools_enabled && is_server_tool(td.name) {
				return true
			}
			if prep.tool_choice_none || (!prep.parallel_tool_calls && st.tool_calls.len >= 1) {
				return true
			}
			if td.is_start {
				if st.active_type.len > 0 || st.tc_streaming {
					if !st.close_active_item(send_event, 'completed') {
						return false
					}
				}
				call_id := h_ptr.next_hex_id('call') or {
					eprintln('[server] err=next_hex_id_failed prefix=call')
					return false
				}
				is_cust := custom_names[td.name]
				item_id := if is_cust {
					h_ptr.next_hex_id('ctc') or {
						eprintln('[server] err=next_hex_id_failed prefix=ctc')
						return false
					}
				} else {
					h_ptr.next_hex_id('fc') or {
						eprintln('[server] err=next_hex_id_failed prefix=fc')
						return false
					}
				}
				idx := st.output_index
				st.has_message_or_tool = true
				st.tc_streaming = true
				st.tc_closed_by_delta = false
				st.tc_closed_name = ''
				st.tc_id = item_id
				st.tc_call_id = call_id
				st.tc_name = td.name
				st.tc_is_custom = is_cust
				st.tc_param_idx = 0
				st.tc_cur_key = ''
				st.tc_cur_val = ''
				st.tc_cur_args = ''
				st.tc_cur_is_raw = false
				st.tc_cur_schema = find_tool_schema_json(prep.tools, td.name)
				st.tc_args_sb = strings.new_builder(128)
				if is_cust {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${jstr(item_id)},"call_id":${jstr(call_id)},"name":${jstr(td.name)},"input":"","status":"in_progress"}') {
						return false
					}
				} else {
					st.tc_args_sb.write_u8(`{`)
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${jstr(item_id)},"call_id":${jstr(call_id)},"name":${jstr(td.name)},"arguments":"","status":"in_progress"}') {
						return false
					}
					if !st.emit_delta(send_event, 'fc_args', item_id, idx, '{') { return false }
				}
			}
			if st.tc_streaming && td.arg_key.len > 0 {
				idx := st.output_index
				if st.tc_is_custom {
					if td.arg_delta.len > 0 {
						st.tc_args_sb.write_string(td.arg_delta)
						if !st.emit_delta(send_event, 'ctc_input', st.tc_id, idx, td.arg_delta) {
							return false
						}
					}
				} else {
					mut arg_st := StreamedToolArgState{
						cur_key:      st.tc_cur_key
						cur_val:      st.tc_cur_val
						cur_args:     st.tc_cur_args
						cur_is_raw:   st.tc_cur_is_raw
						emitted_keys: st.tc_param_idx
					}
					frag := advance_streamed_tool_arg(mut arg_st, &td, st.tc_cur_schema)
					st.tc_cur_key = arg_st.cur_key
					st.tc_cur_val = arg_st.cur_val
					st.tc_cur_args = arg_st.cur_args
					st.tc_cur_is_raw = arg_st.cur_is_raw
					st.tc_param_idx = arg_st.emitted_keys
					if frag.len > 0 {
						st.tc_args_sb.write_string(frag)
						if !st.emit_delta(send_event, 'fc_args', st.tc_id, idx, frag) {
							return false
						}
					}
				}
			}
			if td.is_end && st.tc_streaming {
				closed_name := if td.name.len > 0 { td.name } else { st.tc_name }
				if !st.close_active_tool_item(send_event, 'completed') {
					return false
				}
				st.tc_closed_by_delta = true
				st.tc_closed_name = closed_name
			}
		}
		if tc := d.tool_call {
			if h_ptr.cfg_store.snapshot().server_tools_enabled && is_server_tool(tc.name) {
				srv_buf.tcs << tc
				return true
			}
			if prep.tool_choice_none || (!prep.parallel_tool_calls && st.tool_calls.len >= 1) {
				st.tc_streaming = false
				st.tc_closed_by_delta = false
				st.tc_closed_name = ''
				return true
			}
			if !st.tc_streaming && st.tc_closed_by_delta && (st.tc_closed_name.len == 0 || st.tc_closed_name == tc.name) {
				st.tc_closed_by_delta = false
				st.tc_closed_name = ''
				return true
			}
			st.tc_closed_by_delta = false
			st.tc_closed_name = ''
			if !st.tc_streaming && st.active_type.len > 0 {
				if !st.close_active_item(send_event, 'completed') {
					return false
				}
			}
			rep := cognition.repair_tool_call(tc, prep.tools, []string{})
			rep_tc := cognition.ParsedToolCall{
				name: rep.name
				args: rep.args
			}
			schema := find_tool_schema_json(prep.tools, rep.name)
			args_json := cognition.normalize_tool_args_json(rep.args, schema)
			was_streaming := st.tc_streaming
			call_id := if was_streaming {
				st.tc_call_id
			} else {
				h_ptr.next_hex_id('call') or {
					eprintln('[server] err=next_hex_id_failed prefix=call')
					return false
				}
			}
			idx := st.output_index
			st.has_message_or_tool = true
			if st.tool_calls.len < responses_max_tool_calls {
				st.tool_calls << tokenizer.ChatToolCall{
					id:        call_id
					call_type: 'function'
					name:      rep.name
					arguments: args_json
				}
			}
			is_cust := if was_streaming { st.tc_is_custom } else { custom_names[rep.name] }
			if is_cust {
				ctc_id := if was_streaming {
					st.tc_id
				} else {
					h_ptr.next_hex_id('ctc') or {
						eprintln('[server] err=next_hex_id_failed prefix=ctc')
						return false
					}
				}
				raw_inp := extract_custom_tool_input(rep_tc, args_json)
				if !was_streaming {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${jstr(ctc_id)},"call_id":${jstr(call_id)},"name":${jstr(rep.name)},"input":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_event, 'response.custom_tool_call_input.delta', '"item_id":${jstr(ctc_id)},"output_index":${idx},"delta":${jstr(raw_inp)}') {
						return false
					}
				}
				if !st.emit(send_event, 'response.custom_tool_call_input.done', '"item_id":${jstr(ctc_id)},"output_index":${idx},"input":${jstr(raw_inp)}') {
					return false
				}
				ctc_item := resp_custom_tool_call_item_json(ctc_id, call_id, rep.name, raw_inp, 'completed')
				if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(ctc_id)},"output_index":${idx},"item":${ctc_item}') {
					return false
				}
				st.completed_items << ctc_item
				st.output_index++
			} else {
				fc_id := if was_streaming {
					st.tc_id
				} else {
					h_ptr.next_hex_id('fc') or {
						eprintln('[server] err=next_hex_id_failed prefix=fc')
						return false
					}
				}
				if was_streaming {
					cur_args := st.tc_args_sb.str()
					close_frag := closing_tool_args_fragment(&StreamedToolArgState{
						cur_key:      st.tc_cur_key
						cur_val:      st.tc_cur_val
						cur_args:     cur_args
						cur_is_raw:   st.tc_cur_is_raw
						emitted_keys: st.tc_param_idx
					}, st.tc_cur_schema)
					if !st.emit_delta(send_event, 'fc_args', fc_id, idx, close_frag) {
						return false
					}
				} else {
					if !st.emit(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${jstr(fc_id)},"call_id":${jstr(call_id)},"name":${jstr(rep.name)},"arguments":"","status":"in_progress"}') {
						return false
					}
					if !st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${jstr(fc_id)},"output_index":${idx},"delta":${jstr(args_json)}') {
						return false
					}
				}
				if !st.emit(send_event, 'response.function_call_arguments.done', '"item_id":${jstr(fc_id)},"output_index":${idx},"arguments":${jstr(args_json)}') {
					return false
				}
				fc_item := resp_function_call_item_json(fc_id, call_id, rep.name, args_json, 'completed')
				if !st.emit(send_event, 'response.output_item.done', '"item_id":${jstr(fc_id)},"output_index":${idx},"item":${fc_item}') {
					return false
				}
				st.completed_items << fc_item
				st.output_index++
			}
			st.tc_streaming = false
			st.tc_id = ''
			st.tc_call_id = ''
			st.tc_name = ''
			st.tc_is_custom = false
			st.tc_param_idx = 0
			st.tc_cur_key = ''
			st.tc_cur_val = ''
			st.tc_cur_args = ''
			st.tc_cur_is_raw = false
			st.tc_cur_schema = ''
		}
		return true
	}

	mut prompt_toks, mut comp_toks, _, _, mut finish_reason, esv_step, _, cached_prefix := h.stream_scheduled_request_with_cache(prep.prompt,
		&prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json,
		&run_extras, on_start, on_delta)
	if srv_buf.tcs.len > 0 && st.tool_calls.len == 0 && st.write_ok {
		finish_reason, prompt_toks, comp_toks = h.stream_responses_server_tool_followup(prep, resp_id, send_event, mut st, srv_buf.tcs, prompt_toks, comp_toks)
	}

	if finish_reason == 'overloaded' && !st.started {
		eprintln('[engine-synthesis] /v1/responses overloaded stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return StoredResponse{}, finish_reason, prompt_toks, comp_toks, esv_step, false
	}
	if !st.write_ok {
		eprintln('[engine-synthesis] /v1/responses sse_write_failed resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		return StoredResponse{}, finish_reason, prompt_toks, comp_toks, esv_step, false
	}

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	mut err_code := 'server_error'
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
		eprintln('[engine-synthesis] /v1/responses incomplete stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} reason=max_output_tokens')
	} else if finish_reason in ['error', 'fault', 'cancelled', 'overloaded'] {
		eprintln('[engine-synthesis] /v1/responses abort stream=true resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		if finish_reason != 'cancelled' {
			status = 'failed'
			if finish_reason == 'overloaded' {
				err_msg = 'Scheduler queue/batch capacity exceeded'
				err_code = 'overloaded'
			} else {
				err_msg = 'generation failed upstream'
			}
		}
	}

	reasoning_txt := st.reasoning_sb.str()
	reasoning_toks := if reasoning_txt.len > 0 { h.encode_prompt(reasoning_txt).len } else { 0 }
	cache_write_toks := if prep.prompt_cache_retention.len > 0 && prompt_toks > cached_prefix {
		prompt_toks - cached_prefix
	} else {
		0
	}
	usage_json := resp_usage_json_with_cache_write(prompt_toks, comp_toks, reasoning_toks, cached_prefix, cache_write_toks)

	if status == 'completed' && prep.response_format_json.trim_space().len > 0 {
		req_schema, bad_rf := response_format_requires_json_schema(prep.response_format_json)
		if bad_rf || (req_schema
			&& !validate_structured_json_schema_response(prep.response_format_json, st.text_sb.str(), h.vocab_strs)) {
			status = 'failed'
			err_code = 'schema_validation_failed'
			err_msg = 'Structured output failed json_schema validation'
		}
	}

	if status == 'failed' {
		if st.active_type.len > 0 || st.tc_streaming {
			st.close_active_item_checked(send_event, 'incomplete', resp_id)
		}
		fail_out_json := st.completed_items.join(',')
		st.completed_items.clear()
		fail_resp := resp_object_json_with_meta_code(resp_id, created, prep.model_name, status, '',
			err_msg, err_code, fail_out_json, st.text_sb.str(), usage_json,
			prep.previous_response_id, prep.store_flag, prep.metadata_json)
		st.emit_checked(send_event, 'response.failed', '"error":{"type":"error","message":${jstr(err_msg)},"code":${jstr(err_code)}},"response":${fail_resp}', resp_id)
		return StoredResponse{
			id:                   resp_id
			created_at:           created
			model:                prep.model_name
			status:               status
			usage_json:           usage_json
			input_tokens:         prompt_toks
			output_tokens:        comp_toks
			instructions:         prep.sys_instructions
			previous_response_id: prep.previous_response_id
			owner_key_hash:       prep.owner_key_hash
			stored:               false
		}, finish_reason, prompt_toks, comp_toks, esv_step, true
	}

	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	if st.active_type.len > 0 || st.tc_streaming {
		st.close_active_item_checked(send_event, item_status, resp_id)
	}
	if !prep.tool_choice_none && st.tool_calls.len == 0 && st.text_sb.len > 0 && prep.tools.len > 0 {
		raw_txt := st.text_sb.str()
		mut rec_tcs := []cognition.ParsedToolCall{}
		rep_tcs, _, any_rep := finalize_tool_calls_with_repair(rec_tcs, raw_txt, finish_reason, prep.tools, []string{})
		if any_rep {
			rec_tcs = rep_tcs.clone()
		}
		if rec_tcs.len == 0 {
			_, _, wd_tcs := apply_nonstream_wire_dialect(map[string]json2.Any{}, raw_txt, '', true, prep.tool_choice_none, prep.parallel_tool_calls)
			if wd_tcs.len > 0 {
				rec_tcs = wd_tcs.clone()
			}
		}
		for tc in rec_tcs {
			if !prep.parallel_tool_calls && st.tool_calls.len >= 1 {
				break
			}
			schema := find_tool_schema_json(prep.tools, tc.name)
			args_json := cognition.normalize_tool_args_json(tc.args, schema)
			call_id := h.next_hex_id('call') or {
				return StoredResponse{}, 'error', 0, 0, esv_step, false
			}
			idx := st.output_index
			st.has_message_or_tool = true
			if st.tool_calls.len < responses_max_tool_calls {
				st.tool_calls << tokenizer.ChatToolCall{
					id:        call_id
					call_type: 'function'
					name:      tc.name
					arguments: args_json
				}
			}
			if custom_names[tc.name] {
				ctc_id := h.next_hex_id('ctc') or {
					return StoredResponse{}, 'error', 0, 0, esv_step, false
				}
				raw_inp := extract_custom_tool_input(tc, args_json)
				st.emit_checked(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"custom_tool_call","id":${jstr(ctc_id)},"call_id":${jstr(call_id)},"name":${jstr(tc.name)},"input":"","status":"in_progress"}', resp_id)
				st.emit_checked(send_event, 'response.custom_tool_call_input.delta', '"item_id":${jstr(ctc_id)},"output_index":${idx},"delta":${jstr(raw_inp)}', resp_id)
				st.emit_checked(send_event, 'response.custom_tool_call_input.done', '"item_id":${jstr(ctc_id)},"output_index":${idx},"input":${jstr(raw_inp)}', resp_id)
				ctc_item := resp_custom_tool_call_item_json(ctc_id, call_id, tc.name, raw_inp, item_status)
				st.emit_checked(send_event, 'response.output_item.done', '"item_id":${jstr(ctc_id)},"output_index":${idx},"item":${ctc_item}', resp_id)
				st.completed_items << ctc_item
			} else {
				fc_id := h.next_hex_id('fc') or {
					return StoredResponse{}, 'error', 0, 0, esv_step, false
				}
				st.emit_checked(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"function_call","id":${jstr(fc_id)},"call_id":${jstr(call_id)},"name":${jstr(tc.name)},"arguments":"","status":"in_progress"}', resp_id)
				st.emit_checked(send_event, 'response.function_call_arguments.delta', '"item_id":${jstr(fc_id)},"output_index":${idx},"delta":${jstr(args_json)}', resp_id)
				st.emit_checked(send_event, 'response.function_call_arguments.done', '"item_id":${jstr(fc_id)},"output_index":${idx},"arguments":${jstr(args_json)}', resp_id)
				fc_item := resp_function_call_item_json(fc_id, call_id, tc.name, args_json, item_status)
				st.emit_checked(send_event, 'response.output_item.done', '"item_id":${jstr(fc_id)},"output_index":${idx},"item":${fc_item}', resp_id)
				st.completed_items << fc_item
			}
			st.output_index++
		}
	}
	if !st.has_message_or_tool {
		msg_id := h.next_hex_id('msg') or {
			return StoredResponse{}, 'error', 0, 0, esv_step, false
		}
		idx := st.output_index
		st.emit_checked(send_event, 'response.output_item.added', '"output_index":${idx},"item":{"type":"message","id":${jstr(msg_id)},"role":"assistant","status":"in_progress","content":[]}', resp_id)
		st.emit_checked(send_event, 'response.content_part.added', '"item_id":${jstr(msg_id)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":"","annotations":[]}', resp_id)
		st.active_type = 'message'
		st.active_id = msg_id
		st.active_sb = strings.new_builder(16)
		st.close_active_item_checked(send_event, item_status, resp_id)
	}

	output_json := st.completed_items.join(',')
	st.completed_items.clear()
	raw_output_text := st.text_sb.str()
	output_text, _ := h.apply_output_security_guards(map[string]json2.Any{}, '/v1/responses',
		prep.prompt, raw_output_text, []cognition.ParsedToolCall{}, finish_reason)

	mut full_msgs := prep.msgs.clone()
	full_msgs << tokenizer.ChatMessage{
		role:              'assistant'
		content:           output_text
		reasoning_content: reasoning_txt
		tool_calls:        st.tool_calls.clone()
	}

	rec := StoredResponse{
		id:                   resp_id
		created_at:           created
		model:                prep.model_name
		status:               status
		incomplete_reason:    inc_reason
		messages:             full_msgs
		media:                prep.media.clone()
		output_json:          output_json
		output_text:          output_text
		usage_json:           usage_json
		input_tokens:         prompt_toks
		output_tokens:        comp_toks
		instructions:         prep.sys_instructions
		previous_response_id: prep.previous_response_id
		owner_key_hash:       prep.owner_key_hash
		stored:               prep.store_flag
	}
	if prep.store_flag {
		h.resp_store.put(&rec)
		responses_meta_put(resp_id, prep.metadata_json)
	}

	stream_usage_json := if prep.stream_options_include_usage || usage_json.len > 0 {
		usage_json
	} else {
		''
	}
	final_resp := resp_object_json_with_opts(resp_id, created, prep.model_name, status, inc_reason,
		'', '', output_json, output_text, stream_usage_json, prep.previous_response_id,
		prep.store_flag, prep.metadata_json, prep.truncation, prep.service_tier,
		prep.safety_identifier, prep.prompt_cache_retention)
	if status == 'incomplete' {
		st.emit_checked(send_event, 'response.incomplete', '"response":${final_resp}', resp_id)
	} else {
		st.emit_checked(send_event, 'response.completed', '"response":${final_resp}', resp_id)
	}
	return rec, finish_reason, prompt_toks, comp_toks, esv_step, true
}

fn (mut h Handler) request_owner_principal_hash(req http.Request) string {
	k := extract_presented_api_key(req)
	if k.len > 0 {
		return sha256.sum256(k.bytes()).hex()
	}
	cookie := extract_session_cookie(req)
	if cookie.len > 0 && h.cookie_signer.verify_session(cookie, time.now().unix()) {
		return sha256.sum256('session:${cookie}'.bytes()).hex()
	}
	return ''
}

fn (mut h Handler) caller_can_access_response(req http.Request, owner_hash string) bool {
	if owner_hash.len == 0 {
		return false
	}
	presented := extract_presented_api_key(req)
	if presented.len > 0 {
		caller_hash := sha256.sum256(presented.bytes()).hex()
		if constant_time_eq(caller_hash, owner_hash) {
			return true
		}
		master_key := h.active_api_key()
		if master_key.len > 0 && constant_time_eq(presented, master_key) {
			return true
		}
		return h.scoped_auth.is_configured() && h.scoped_auth.authorize(presented, .admin)
	}
	cookie := extract_session_cookie(req)
	if cookie.len > 0 && h.cookie_signer.verify_session(cookie, time.now().unix()) {
		sess_hash := sha256.sum256('session:${cookie}'.bytes()).hex()
		return constant_time_eq(sess_hash, owner_hash)
	}
	return false
}

fn (mut h Handler) handle_get_response(req http.Request, id string) http.Response {
	rec := h.resp_store.get(id) or {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if !h.caller_can_access_response(req, rec.owner_key_hash) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	body := resp_object_json_with_meta(rec.id, rec.created_at, rec.model, rec.status, rec.incomplete_reason, '', rec.output_json, rec.output_text, rec.usage_json, rec.previous_response_id, rec.stored, responses_meta_get(rec.id))
	etag := '"${sha256.sum256(body.bytes()).hex()[..16]}"'
	req_id := resolve_request_id(req)
	inm := header_get_custom_opt(req.header, 'If-None-Match').trim_space()
	if inm.len > 0 && constant_time_eq(inm, etag) {
		mut hdr := http.new_header()
		hdr.add_custom('ETag', etag) or {
			eprintln('[server] warn=set_etag_failed err=${err}')
		}
		hdr.add_custom('X-Request-Id', req_id) or {
			eprintln('[server] warn=set_req_id_failed err=${err}')
		}
		return http.new_response(
			status: .not_modified
			header: hdr
			body:   ''
		)
	}
	mut resp := json_resp(.ok, body)
	header_add_custom_logged(mut resp.header, 'ETag', etag)
	header_add_custom_logged(mut resp.header, 'X-Request-Id', req_id)
	h.apply_responses_parity_headers(mut resp, rec.id, rec.output_json.contains('"type":"reasoning"'))
	return resp
}

fn (mut h Handler) handle_delete_response(req http.Request, id string) http.Response {
	rec := h.resp_store.get(id) or {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if !h.caller_can_access_response(req, rec.owner_key_hash) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	if !h.resp_store.delete(id) {
		return responses_err(.not_found, 'Response `${id}` not found.', 'invalid_request_error', '', 'resource_not_found')
	}
	responses_meta_delete(id)
	return json_resp(.ok, '{"id":${jstr(id)},"object":"response","deleted":true}')
}

fn (mut h Handler) handle_responses(req http.Request) http.Response {
	if req.method != .post {
		return err_resp(.method_not_allowed, 'Method not allowed', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		eprintln('[engine-synthesis] /v1/responses invalid_json: ${err}')
		return responses_err(.bad_request, 'Invalid JSON body', 'invalid_request_error', '', 'invalid_json')
	}

	mut prep := h.prepare_responses_prompt_for_req(req, m, none, false) or {
		eprintln('[engine-synthesis] /v1/responses prepare_failed: ${err}')
		return responses_err_from('${err}', 'input')
	}

	active_req_id := resolve_request_id(req)
	prep.fwd_extras.request_id = active_req_id
	resp_id := h.next_hex_id('resp') or {
		return err_resp(.internal_server_error, 'ID generation failed', 'server_error')
	}
	created := time.now().unix()

	if prep.stream {
		mut emit := &SseEmitState{}
		send_ev := fn [mut emit] (ev_type string, payload string) bool {
			sse_named_event(mut emit.text_sb, ev_type, payload)
			return true
		}
		_, finish_reason, prompt_toks, _, esv_step, ok := h.run_responses_stream(&prep, resp_id, created, send_ev)
		if !ok && finish_reason == 'overloaded' {
			return responses_err(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded_error', '', 'overloaded')
		}
		budget := h.compute_budget_for_request(prompt_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
		mut sresp := apply_request_id_header(with_budget_headers(with_step_header(text_resp(.ok, 'text/event-stream', emit.text_sb.str()), esv_step), budget), active_req_id)
		h.apply_responses_parity_headers(mut sresp, resp_id, emit.text_sb.str().contains('response.reasoning_text.delta'))
		return sresp
	}

	deltas, mut prompt_toks, mut comp_toks, _acc_pred, _rej_pred, mut finish_reason, esv_step, resp_lps, _, cached_prefix := h.run_scheduled_request_with_cache(prep.prompt,
		&prep.params, prep.loop_dec, false, prep.tools_json, prep.response_format_json, &prep.fwd_extras)
	if finish_reason == 'overloaded' {
		eprintln('[engine-synthesis] /v1/responses overloaded stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks}')
		return responses_err(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded_error', '', 'overloaded')
	}

	mut reason_sb := strings.new_builder(128)
	mut text_sb := strings.new_builder(256)
	mut parsed_tcs := []cognition.ParsedToolCall{}
	for d in deltas {
		if d.reasoning.len > 0 {
			reason_sb.write_string(d.reasoning)
		}
		if d.content.len > 0 {
			text_sb.write_string(d.content)
		}
		if tc := d.tool_call {
			if prep.tool_choice_none || (!prep.parallel_tool_calls && parsed_tcs.len >= 1) {
				continue
			}
			parsed_tcs << tc
		}
	}
	mut reasoning_txt := reason_sb.str()
	mut text := text_sb.str()
	if !prep.tool_choice_none && prep.tools.len > 0 {
		repaired_tcs, repaired_text, any_rep := finalize_tool_calls_with_repair(parsed_tcs, text,
			finish_reason, prep.tools, []string{})
		if any_rep {
			parsed_tcs = repaired_tcs.clone()
			text = repaired_text
		}
	}
	wd_t, wd_r, resp_wd_tcs := apply_nonstream_wire_dialect(m, text, reasoning_txt,
		parsed_tcs.len == 0, prep.tool_choice_none, prep.parallel_tool_calls)
	text = wd_t
	reasoning_txt = wd_r
	if resp_wd_tcs.len > 0 {
		parsed_tcs << resp_wd_tcs
	}
	text, reasoning_txt, finish_reason, prompt_toks, comp_toks = h.maybe_run_responses_server_tools(&prep, resp_id, text, reasoning_txt, mut parsed_tcs, finish_reason, prompt_toks, comp_toks)
	guarded_resp_text, resp_guard := h.apply_output_security_guards(m, '/v1/responses',
		prep.prompt, text, parsed_tcs, finish_reason)
	text = guarded_resp_text
	guarded_resp_reason, resp_reason_guard := h.apply_output_security_guards(m, '/v1/responses',
		prep.prompt, reasoning_txt, []cognition.ParsedToolCall{}, finish_reason)
	reasoning_txt = guarded_resp_reason
	mut tcalls := []tokenizer.ChatToolCall{}
	mut fc_items := []string{}
	for tc in parsed_tcs {
		if prep.tool_choice_none || (!prep.parallel_tool_calls && tcalls.len >= 1) {
			break
		}
		schema := find_tool_schema_json(prep.tools, tc.name)
		args_json := cognition.normalize_tool_args_json(tc.args, schema)
		call_id := h.next_hex_id('call') or {
			return err_resp(.internal_server_error, 'ID generation failed', 'server_error')
		}
		tcalls << tokenizer.ChatToolCall{
			id:        call_id
			call_type: 'function'
			name:      tc.name
			arguments: args_json
		}
		if prep.custom_tool_names[tc.name] {
			ctc_id := h.next_hex_id('ctc') or {
				return err_resp(.internal_server_error, 'ID generation failed', 'server_error')
			}
			raw_inp := extract_custom_tool_input(tc, args_json)
			fc_items << resp_custom_tool_call_item_json(ctc_id, call_id, tc.name, raw_inp, 'completed')
		} else {
			fc_id := h.next_hex_id('fc') or {
				return err_resp(.internal_server_error, 'ID generation failed', 'server_error')
			}
			fc_items << resp_function_call_item_json(fc_id, call_id, tc.name, args_json, 'completed')
		}
	}
	reasoning_toks := if reasoning_txt.len > 0 { h.encode_prompt(reasoning_txt).len } else { 0 }
	cache_write_toks := if prep.prompt_cache_retention.len > 0 && prompt_toks > cached_prefix {
		prompt_toks - cached_prefix
	} else {
		0
	}
	usage_json := resp_usage_json_with_cache_write(prompt_toks, comp_toks, reasoning_toks, cached_prefix, cache_write_toks)

	mut status := 'completed'
	mut inc_reason := ''
	mut err_msg := ''
	if finish_reason == 'length' {
		status = 'incomplete'
		inc_reason = 'max_output_tokens'
		eprintln('[engine-synthesis] /v1/responses incomplete stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} reason=max_output_tokens')
	} else if finish_reason in ['error', 'fault', 'cancelled'] {
		eprintln('[engine-synthesis] /v1/responses abort stream=false resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		if finish_reason != 'cancelled' {
			status = 'failed'
			err_msg = 'generation failed upstream'
		}
	}

	budget := h.compute_budget_for_request(prompt_toks, &prep.params, prep.enable_think, &prep.fwd_extras)
	if status == 'failed' {
		body := resp_object_json_with_meta(resp_id, created, prep.model_name, status, '', err_msg, '', '', usage_json, prep.previous_response_id, prep.store_flag, prep.metadata_json)
		return with_budget_headers(with_step_header(json_resp(.internal_server_error, body), esv_step), budget)
	}

	item_status := if status == 'incomplete' { 'incomplete' } else { 'completed' }
	mut out_items := []string{}
	if reasoning_txt.len > 0 {
		enc_c := if prep.include_encrypted_reasoning {
			sign_compaction_summary(effective_compaction_secret(h.compaction_secret), reasoning_txt)
		} else {
			''
		}
		rs_id := h.next_hex_id('rs') or {
			return err_resp(.internal_server_error, 'ID generation failed', 'server_error')
		}
		out_items << resp_reasoning_item_json_enc(rs_id, item_status, reasoning_txt, enc_c)
	}
	if text.trim_space().len > 0 || fc_items.len == 0 {
		if prep.response_format_json.len > 0 && text.trim_space().starts_with('{') {
			text = cognition.repair_latex_json_escapes(text)
		}
		msg_id := h.next_hex_id('msg') or {
			return err_resp(.internal_server_error, 'ID generation failed', 'server_error')
		}
		lp_json := if prep.fwd_extras.want_logprobs {
			eff_rlps := if resp_lps.len == 0 && text.len > 0 && h.opts.infer_fn != none {
				h.synthesize_logprobs_for_text(text)
			} else {
				resp_lps
			}
			if eff_rlps.len > 0 {
				h.format_responses_logprobs_array_json(eff_rlps, prep.fwd_extras.top_logprobs)
			} else {
				'[]'
			}
		} else {
			''
		}
		req_schema, bad_rf := response_format_requires_json_schema(prep.response_format_json)
		if bad_rf || (req_schema
			&& !validate_structured_json_schema_response(prep.response_format_json, text, h.vocab_strs)) {
			eprintln('[engine-synthesis] warn=json_schema_pda_validation_failed resp_id=${resp_id}')
			return responses_err(.unprocessable_entity, 'Structured output failed json_schema validation',
				'invalid_response_error', '', 'schema_validation_failed')
		}
		out_items << resp_item_json_with_logprobs(msg_id, item_status, text, lp_json)
	}
	for fci in fc_items {
		out_items << fci
	}
	output_json := out_items.join(',')

	mut full_msgs := prep.msgs.clone()
	full_msgs << tokenizer.ChatMessage{
		role:              'assistant'
		content:           text
		reasoning_content: reasoning_txt
		tool_calls:        tcalls
	}
	if prep.store_flag {
		h.resp_store.put(&StoredResponse{
			id:                   resp_id
			created_at:           created
			model:                prep.model_name
			status:               status
			incomplete_reason:    inc_reason
			messages:             full_msgs
			media:                prep.media.clone()
			output_json:          output_json
			output_text:          text
			usage_json:           usage_json
			input_tokens:         prompt_toks
			output_tokens:        comp_toks
			instructions:         prep.sys_instructions
			previous_response_id: prep.previous_response_id
			owner_key_hash:       h.request_owner_principal_hash(req)
			stored:               true
		})
		responses_meta_put(resp_id, prep.metadata_json)
	}

	mut body := resp_object_json_with_opts(resp_id, created, prep.model_name, status, inc_reason, '', '',
		output_json, text, usage_json, prep.previous_response_id, prep.store_flag, prep.metadata_json,
		prep.truncation, prep.service_tier, prep.safety_identifier, prep.prompt_cache_retention)
	if prep.response_format_json.trim_space().len > 0 && text.trim_space().starts_with('{')
		&& body.ends_with('}') {
		spans := cognition.extract_structured_logprob_spans(text)
		if spans.len > 0 {
			body = '${body[..body.len - 1]},"structured_field_spans":${spans.len}}'
		}
	}
	mut resp_out := with_budget_headers(with_step_header(json_resp(.ok, body), esv_step), budget)
	header_add_custom_logged(mut resp_out.header, 'X-ESV-Audit-Passed', if resp_guard.audit_passed && resp_reason_guard.audit_passed {
		'true'
	} else {
		'false'
	})
	h.apply_responses_parity_headers(mut resp_out, resp_id, reasoning_txt.len > 0)
	return apply_request_id_header(resp_out, active_req_id)
}

fn (mut h Handler) stream_responses_map(m map[string]json2.Any, mut conn net.TcpConn) {
	conn_req_id, conn_req := get_conn_request_context(conn.handle)
	mut prep := h.prepare_responses_prompt_for_req(conn_req, m, none, false) or {
		eprintln('[engine-synthesis] /v1/responses prepare_failed stream=true: ${err}')
		write_http_response_logged(mut conn, responses_err_from('${err}', 'input'), false, '/v1/responses')
		return
	}

	resp_id := h.next_hex_id('resp') or {
		write_http_response_logged(mut conn, err_resp(.internal_server_error, 'ID generation failed', 'server_error'), false, '/v1/responses')
		return
	}
	prep.fwd_extras.request_id = if conn_req_id.len > 0 { conn_req_id } else { resp_id }
	created := time.now().unix()
	mut emit := &SseEmitState{}
	mut conn_ptr := &conn
	defer {
		finalize_sse_stream(mut conn, mut emit)
	}
	prep.fwd_extras.is_disconnected = fn [conn_ptr] () bool { return is_tcp_peer_closed(conn_ptr) }
	prep.fwd_extras.on_keepalive = fn [mut emit, mut conn_ptr] () bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		write_sse_chunk(mut conn_ptr, ': keep-alive\n\n') or {
			emit.write_ok = false
			return false
		}
		return true
	}

	send_ev := fn [mut emit, mut conn_ptr] (ev_type string, payload string) bool {
		if !emit.headers_sent {
			write_sse_headers(mut conn_ptr) or {
				emit.write_ok = false
				return false
			}
			emit.headers_sent = true
		}
		evt := 'event: ${ev_type}\ndata: ${payload}\n\n'
		write_sse_chunk(mut conn_ptr, evt) or {
			emit.write_ok = false
			return false
		}
		return true
	}

	_, finish_reason, prompt_toks, comp_toks, _, ok := h.run_responses_stream(&prep, resp_id, created, send_ev)
	if !ok && finish_reason == 'overloaded' {
		if !emit.headers_sent {
			mut ov := responses_err(.service_unavailable, 'Scheduler queue/batch capacity exceeded', 'overloaded_error', '', 'overloaded')
			write_http_response_logged(mut conn, ov, false, '/v1/responses')
		} else {
			if !write_sse_chunk_logged(mut conn, 'event: error\ndata: {"type":"error","error":{"type":"overloaded_error","message":"Scheduler queue/batch capacity exceeded","code":"overloaded"}}\n\n', '/v1/responses') {
				emit.write_ok = false
			}
			finalize_sse_stream(mut conn, mut emit)
		}
		return
	}
	if !emit.write_ok {
		if ok {
			eprintln('[engine-synthesis] /v1/responses sse_write_failed resp_id=${resp_id} model=${prep.model_name} prompt_toks=${prompt_toks} comp_toks=${comp_toks} finish_reason=${finish_reason}')
		}
		return
	}
	if !emit.headers_sent {
		write_sse_headers(mut conn) or {
			emit.write_ok = false
			return
		}
		emit.headers_sent = true
	}
	finalize_sse_stream(mut conn, mut emit)
}
