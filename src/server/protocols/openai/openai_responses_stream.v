// Streaming state and SSE item emission helpers for /v1/responses.
module openai

import server.infra
import server.wire
import strings
import time
import tokenizer

pub const responses_max_tool_calls = 256

@[heap]
pub struct ResponsesStreamState {
pub mut:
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
	tc_ignore_cur               bool
	tc_seen_keys                map[string]bool = map[string]bool{}
	tc_cur_schema               string
	tc_args_sb                  strings.Builder = strings.new_builder(128)
	tool_parser_hooks           infra.ToolParserHooks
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

pub fn (mut st ResponsesStreamState) emit(send_event fn (string, string) bool, ev_type string, body_fields string) bool {
	if !st.write_ok { return false }
	if st.coal_sb.len > 0 && !st.flush_delta(send_event) { return false }
	sn := st.seq_num
	st.seq_num++
	payload := '{"type":${wire.jstr(ev_type)},"sequence_number":${sn},${body_fields}}'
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
	infra.write_json_escaped(mut st.emit_sb, id)
	st.emit_sb.write_string(',"output_index":')
	st.emit_sb.write_string(idx.str())
	if kind == 'reasoning' {
		st.emit_sb.write_string(',"summary_index":0')
	} else if kind == 'content' {
		st.emit_sb.write_string(',"content_index":0')
	}
	st.emit_sb.write_string(',"delta":')
	infra.write_json_escaped(mut st.emit_sb, chunk)
	st.emit_sb.write_u8(`}`)
	payload := st.emit_sb.str()
	if !send_event(ev_type, payload) {
		st.write_ok = false
		return false
	}
	if kind == 'reasoning' {
		rt_sn := st.seq_num
		st.seq_num++
		rt_payload := '{"type":"response.reasoning_text.delta","sequence_number":${rt_sn},"item_id":${wire.jstr(id)},"output_index":${idx},"content_index":0,"delta":${wire.jstr(chunk)}}'
		if !send_event('response.reasoning_text.delta', rt_payload) {
			st.write_ok = false
			return false
		}
	}
	return true
}

pub fn (mut st ResponsesStreamState) emit_delta(send_event fn (string, string) bool, kind string, id string, idx int, text string) bool {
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

pub fn (mut st ResponsesStreamState) close_active_item(send_event fn (string, string) bool, item_status string) bool {
	if st.active_type == 'reasoning' {
		txt, idx, aid := st.active_sb.str(), st.output_index, st.active_id
		if !st.emit(send_event, 'response.reasoning_summary_text.done', '"item_id":${wire.jstr(aid)},"output_index":${idx},"summary_index":0,"text":${wire.jstr(txt)}') {
			return false
		}
		if !st.emit(send_event, 'response.reasoning_summary_part.done', '"item_id":${wire.jstr(aid)},"output_index":${idx},"summary_index":0,"part":{"type":"summary_text","text":${wire.jstr(txt)}}') {
			return false
		}
		enc_c := if st.include_encrypted_reasoning && txt.len > 0 {
			sign_compaction_summary(st.compaction_secret, txt)
		} else {
			''
		}
		item_json := resp_reasoning_item_json_enc(aid, item_status, txt, enc_c)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${wire.jstr(aid)},"output_index":${idx},"item":${item_json}') {
			return false
		}
		st.completed_items << item_json
		st.output_index++
		st.active_type, st.active_id, st.active_sb = '', '', strings.new_builder(128)
	}
	if st.active_type == 'message' {
		txt, idx, aid := st.active_sb.str(), st.output_index, st.active_id
		if !st.emit(send_event, 'response.output_text.done', '"item_id":${wire.jstr(aid)},"output_index":${idx},"content_index":0,"text":${wire.jstr(txt)}') {
			return false
		}
		if !st.emit(send_event, 'response.content_part.done', '"item_id":${wire.jstr(aid)},"output_index":${idx},"content_index":0,"part":{"type":"output_text","text":${wire.jstr(txt)},"annotations":[]}') {
			return false
		}
		item_json := resp_item_json(aid, item_status, txt)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${wire.jstr(aid)},"output_index":${idx},"item":${item_json}') {
			return false
		}
		st.completed_items << item_json
		st.output_index++
		st.active_type, st.active_id, st.active_sb = '', '', strings.new_builder(128)
	}
	if st.tc_streaming { return st.close_active_tool_item(send_event, item_status) }
	return true
}

fn (mut st ResponsesStreamState) close_active_tool_item(send_event fn (string, string) bool, item_status string) bool {
	idx := st.output_index
	if st.tc_is_custom {
		raw_inp := st.tc_args_sb.str()
		if !st.emit(send_event, 'response.custom_tool_call_input.done', '"item_id":${wire.jstr(st.tc_id)},"output_index":${idx},"input":${wire.jstr(raw_inp)}') {
			return false
		}
		ctc_item := resp_custom_tool_call_item_json(st.tc_id, st.tc_call_id, st.tc_name, raw_inp, item_status)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${wire.jstr(st.tc_id)},"output_index":${idx},"item":${ctc_item}') {
			return false
		}
		st.completed_items << ctc_item
	} else {
		mut cur_args := st.tc_args_sb.str()
		close_frag := infra.closing_tool_args_fragment_with_hooks(st.tool_parser_hooks, &infra.StreamedToolArgState{
			cur_key:      st.tc_cur_key
			cur_val:      st.tc_cur_val
			cur_args:     cur_args
			cur_is_raw:   st.tc_cur_is_raw
			ignore_cur:   st.tc_ignore_cur
			seen_keys:    st.tc_seen_keys
			emitted_keys: st.tc_param_idx
		}, st.tc_cur_schema)
		final_args := cur_args + close_frag
		if !st.emit(send_event, 'response.function_call_arguments.delta', '"item_id":${wire.jstr(st.tc_id)},"output_index":${idx},"delta":${wire.jstr(close_frag)}') {
			return false
		}
		if !st.emit(send_event, 'response.function_call_arguments.done', '"item_id":${wire.jstr(st.tc_id)},"output_index":${idx},"arguments":${wire.jstr(final_args)}') {
			return false
		}
		fc_item := resp_function_call_item_json(st.tc_id, st.tc_call_id, st.tc_name, final_args, item_status)
		if !st.emit(send_event, 'response.output_item.done', '"item_id":${wire.jstr(st.tc_id)},"output_index":${idx},"item":${fc_item}') {
			return false
		}
		if st.tool_calls.len < responses_max_tool_calls {
			st.tool_calls << tokenizer.ChatToolCall{ id: st.tc_call_id, call_type: 'function', name: st.tc_name, arguments: final_args }
		}
		st.completed_items << fc_item
	}
	st.output_index++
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
	st.tc_ignore_cur = false
	st.tc_seen_keys = map[string]bool{}
	st.tc_cur_schema = ''
	st.tc_args_sb = strings.new_builder(128)
	return true
}
