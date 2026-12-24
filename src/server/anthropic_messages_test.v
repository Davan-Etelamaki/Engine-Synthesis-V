// Scope: Anthropic /v1/messages SSE streaming state-machine regression tests.
// Targets: anthropic_messages.v (emit_anthropic_stream_delta) suppressed tool-call
//   flush (Bug #3) and back-to-back streamed tool-call boundary handling (Bug #4).
// Invariants: buffered thinking/text events are never dropped on suppressed tool calls,
//   and back-to-back td.is_start cleanly closes the prior tool call before starting or suppressing the next.
module server

import cognition
import json2
import net
import strings
import time
import tokenizer

fn anth_loopback_pair() (&net.TcpListener, &net.TcpConn, &net.TcpConn) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	addr := listener.addr() or { panic(err) }
	mut cli := net.dial_tcp(addr.str()) or { panic(err) }
	cli.set_read_timeout(3 * time.second)
	mut srv := listener.accept() or { panic(err) }
	return listener, cli, srv
}

fn anth_read_all(mut cli net.TcpConn) string {
	mut out := []u8{}
	mut buf := []u8{len: 4096}
	for {
		n := cli.read(mut buf) or { break }
		if n <= 0 {
			break
		}
		out << buf[..n]
	}
	return out.bytestr()
}

fn anth_sample_tools() []tokenizer.ChatTool {
	return [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'get_weather'
				description: 'Get weather'
				parameters:  '{"type":"object","properties":{"city":{"type":"string"}}}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'get_time'
				description: 'Get time'
				parameters:  '{"type":"object","properties":{"tz":{"type":"string"}}}'
			}
		},
	]
}

fn test_anthropic_sse_suppressed_tool_call_flushes_buffered_thinking_and_text() {
	tools := anth_sample_tools()

	// Case A: anth_tc_none == true with reasoning + content + suppressed tool_call in same delta.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &SseEmitState{
			headers_sent: true
		}
		mut srv_buf := &StreamServerToolBuf{}
		mut tc_st := &AnthropicToolStreamState{}
		mut stream_content := &StreamFallbackCapture{}

		d1 := cognition.StreamDelta{
			reasoning: 'step one reasoning'
			content:   'visible answer'
			tool_call: cognition.ParsedToolCall{
				name: 'get_weather'
				args: {
					'city': 'NYC'
				}
			}
		}
		ok1 := emit_anthropic_stream_delta(d1, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_tc_none', true, true, tools, false)
		assert ok1 && emit.write_ok
		assert emit.blk_type == 'text'
		assert emit.blk_idx == 1
		assert emit.tool_idx == 0

		// Subsequent text delta must stay synchronized on index 1 without duplicate content_block_start.
		d2 := cognition.StreamDelta{
			content: ' continued'
		}
		ok2 := emit_anthropic_stream_delta(d2, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_tc_none', true, true, tools, false)
		assert ok2 && emit.write_ok
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"thinking","thinking":""'), 'missing thinking block start: ${wire}'
		assert wire.contains('"thinking_delta","thinking":"step one reasoning"'), 'missing thinking delta: ${wire}'
		assert wire.contains('"type":"signature_delta"'), 'missing signature_delta before text: ${wire}'
		assert wire.contains('"type":"content_block_stop","index":0'), 'missing thinking stop index 0: ${wire}'
		assert wire.contains('"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}'), 'missing text start index 1: ${wire}'
		assert wire.contains('"text_delta","text":"visible answer"'), 'missing flushed text delta: ${wire}'
		assert wire.contains('"text_delta","text":" continued"'), 'missing follow-up text delta: ${wire}'
		assert !wire.contains('"type":"tool_use"'), 'suppressed tool_call must not emit tool_use: ${wire}'
	}

	// Case B: !allow_parallel_tools && emit.tool_idx >= 1 with buffered text + suppressed second tool_call.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &SseEmitState{
			headers_sent: true
			blk_idx:      1
			tool_idx:     1
		}
		mut srv_buf := &StreamServerToolBuf{}
		mut tc_st := &AnthropicToolStreamState{}
		mut stream_content := &StreamFallbackCapture{}

		d := cognition.StreamDelta{
			content:   'after first tool'
			tool_call: cognition.ParsedToolCall{
				name: 'get_time'
				args: {
					'tz': 'UTC'
				}
			}
		}
		ok := emit_anthropic_stream_delta(d, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_no_par', false, false, tools, false)
		assert ok && emit.write_ok
		assert emit.blk_type == 'text'
		assert emit.blk_idx == 1
		assert emit.tool_idx == 1
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}'), 'missing text start: ${wire}'
		assert wire.contains('"text_delta","text":"after first tool"'), 'missing buffered text flush: ${wire}'
		assert !wire.contains('"type":"tool_use"'), 'second tool_call must be suppressed: ${wire}'
	}
}

fn collect_tool_json_by_index(wire string) map[int]string {
	mut acc := map[int]strings.Builder{}
	for line in wire.split('\n') {
		if !line.starts_with('data: ') {
			continue
		}
		payload := line[6..].trim_space()
		obj := decode_json_object(payload) or { continue }
		if (obj['type'] or { json2.Any('') }).str() != 'content_block_delta' {
			continue
		}
		idx := (obj['index'] or { json2.Any(-1) }).int()
		delta_any := obj['delta'] or { continue }
		if delta_any is map[string]json2.Any {
			if (delta_any['type'] or { json2.Any('') }).str() == 'input_json_delta' {
				pj := (delta_any['partial_json'] or { json2.Any('') }).str()
				if idx !in acc {
					acc[idx] = strings.new_builder(64)
				}
				acc[idx].write_string(pj)
			}
		}
	}
	mut out := map[int]string{}
	for k, mut sb in acc {
		out[k] = sb.str()
	}
	return out
}

fn test_anthropic_sse_back_to_back_streamed_tool_calls_without_is_end() {
	tools := anth_sample_tools()

	// Case A: allow_parallel_tools == true — second td.is_start arrives while first tool call is still live.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &SseEmitState{
			headers_sent: true
		}
		mut srv_buf := &StreamServerToolBuf{}
		mut tc_st := &AnthropicToolStreamState{}
		mut stream_content := &StreamFallbackCapture{}

		d1 := cognition.StreamDelta{
			tool_call_delta: cognition.ToolCallDelta{
				is_start:  true
				name:      'get_weather'
				arg_key:   'city'
				arg_delta: 'NYC'
				is_end:    false
			}
		}
		d2 := cognition.StreamDelta{
			tool_call_delta: cognition.ToolCallDelta{
				is_start:  true
				name:      'get_time'
				arg_key:   'tz'
				arg_delta: 'UTC'
				is_end:    true
			}
		}
		assert emit_anthropic_stream_delta(d1, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_par', true, false, tools, false)
		assert tc_st.tc_live && tc_st.tc_name == 'get_weather'
		assert emit_anthropic_stream_delta(d2, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_par', true, false, tools, false)
		assert !tc_st.tc_live
		assert emit.blk_idx == 2
		assert emit.tool_idx == 2
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_msg_par_0","name":"get_weather","input":{}}')
		assert wire.contains('"type":"content_block_stop","index":0')
		assert wire.contains('"type":"content_block_start","index":1,"content_block":{"type":"tool_use","id":"toolu_msg_par_1","name":"get_time","input":{}}')
		assert wire.contains('"type":"content_block_stop","index":1')

		by_idx := collect_tool_json_by_index(wire)
		j0 := decode_json_object(by_idx[0]) or {
			assert false, 'tool 0 JSON invalid: ${by_idx[0]}'
			return
		}
		j1 := decode_json_object(by_idx[1]) or {
			assert false, 'tool 1 JSON invalid: ${by_idx[1]}'
			return
		}
		assert (j0['city'] or { json2.Any('') }).str() == 'NYC'
		assert 'tz' !in j0
		assert (j1['tz'] or { json2.Any('') }).str() == 'UTC'
		assert 'city' !in j1
	}

	// Case B: allow_parallel_tools == false — second td.is_start closes tool 0 cleanly and suppresses tool 1.
	{
		mut listener, mut cli, mut srv := anth_loopback_pair()
		defer {
			cli.close() or {}
			listener.close() or {}
		}
		mut emit := &SseEmitState{
			headers_sent: true
		}
		mut srv_buf := &StreamServerToolBuf{}
		mut tc_st := &AnthropicToolStreamState{}
		mut stream_content := &StreamFallbackCapture{}

		d1 := cognition.StreamDelta{
			tool_call_delta: cognition.ToolCallDelta{
				is_start:  true
				name:      'get_weather'
				arg_key:   'city'
				arg_delta: 'NYC'
				is_end:    false
			}
		}
		d2 := cognition.StreamDelta{
			tool_call_delta: cognition.ToolCallDelta{
				is_start:  true
				name:      'get_time'
				arg_key:   'tz'
				arg_delta: 'UTC'
				is_end:    true
			}
		}
		assert emit_anthropic_stream_delta(d1, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_seq', false, false, tools, false)
		assert emit_anthropic_stream_delta(d2, mut emit, mut srv, mut srv_buf, mut tc_st,
			mut stream_content, false, 'msg_seq', false, false, tools, false)
		assert !tc_st.tc_live
		assert emit.blk_idx == 1
		assert emit.tool_idx == 1
		srv.close() or {}

		wire := anth_read_all(mut cli)
		assert wire.contains('"type":"content_block_start","index":0,"content_block":{"type":"tool_use","id":"toolu_msg_seq_0","name":"get_weather","input":{}}')
		assert wire.contains('"type":"content_block_stop","index":0')
		assert !wire.contains('get_time'), 'second tool must be suppressed when allow_parallel_tools=false: ${wire}'
		assert !wire.contains('UTC'), 'second tool args must not leak into first tool: ${wire}'

		by_idx := collect_tool_json_by_index(wire)
		j0 := decode_json_object(by_idx[0]) or {
			assert false, 'tool 0 JSON invalid: ${by_idx[0]}'
			return
		}
		assert (j0['city'] or { json2.Any('') }).str() == 'NYC'
		assert 1 !in by_idx
	}
}
