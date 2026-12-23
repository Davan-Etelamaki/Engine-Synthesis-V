// Scope: Incremental StreamParser handling of think blocks, XML/JSON tool calls, and malformed markup.
// Targets: literal prose passthrough, runaway flush, code-fence masking, call repair, and Mistral streaming.
// Invariants: monotonic close-scan offsets, finite sampler sanitization, and balanced JSON repair safety.
module cognition

import math
import tokenizer

fn test_stream_parser_literal_tool_call_prose_streams_during_feed() {
	// Single-chunk literal `<tool_call>` followed by non-XML/non-JSON prose must
	// stream immediately as `content` during `feed()`, not buffer until `flush()`.
	mut p1 := StreamParser{}
	d1 := p1.feed('<tool_call> is an XML tag used by models')
	assert d1.len == 1
	assert d1[0].tool_call == none
	assert d1[0].content == '<tool_call> is an XML tag used by models'
	assert !p1.in_tool
	assert p1.buf.len == 0
	assert p1.flush().len == 0

	// Multi-chunk streaming: `<tool_call>` holds until disambiguating token arrives,
	// then immediately flushes as `content` during `feed()` and subsequent chunks stream live.
	mut p2 := StreamParser{}
	d2a := p2.feed('<tool_call>')
	assert d2a.len == 0
	assert p2.in_tool

	d2b := p2.feed(' is an XML tag')
	assert d2b.len == 1
	assert d2b[0].tool_call == none
	assert d2b[0].content == '<tool_call> is an XML tag'
	assert !p2.in_tool
	assert p2.buf.len == 0

	d2c := p2.feed(' used by models')
	assert d2c.len == 1
	assert d2c[0].content == ' used by models'
	assert p2.flush().len == 0

	// Partial `<` prefix that diverges from `<function=` / `</tool_call>` also releases during `feed()`.
	mut p3 := StreamParser{}
	assert p3.feed('<tool_call><f').len == 0
	assert p3.in_tool
	d3 := p3.feed('oo>bar')
	assert d3.len == 1
	assert d3[0].tool_call == none
	assert d3[0].content == '<tool_call><foo>bar'
	assert !p3.in_tool
	assert p3.flush().len == 0
}

fn make_non_repeating_chunk(chunk_idx int, size int) string {
	mut out := []u8{cap: size}
	mut v := u32(chunk_idx * 131 + 17)
	for i := 0; i < size; i++ {
		v = v * u32(1664525) + u32(1013904223)
		out << u8(`a` + ((v >> 16) % u32(26)))
	}
	return out.bytestr()
}

fn test_stream_parser_runaway_unclosed_tool_call_flushes_incrementally() {
	// Runaway unclosed XML `<tool_call><function=write_file><parameter=content>`
	// exceeding 128 KiB must flush during `feed()` instead of buffering forever.
	mut p := StreamParser{}
	d0 := p.feed('<tool_call><function=write_file><parameter=content>')
	assert d0.len == 0
	assert p.in_tool
	assert p.tool_name == 'write_file'
	assert p.cur_param == 'content'

	mut flushed_during_feed := false
	mut flushed_bytes := 0
	for i in 0 .. 33 {
		chunk := make_non_repeating_chunk(i, 4096)
		deltas := p.feed(chunk)
		if i < 32 {
			// Up to and including 128 KiB (32 * 4096 = 131072) stays buffered.
			assert deltas.len == 0
		} else {
			// Chunk 33 crosses 128 KiB -> must flush immediately during `feed()`.
			assert deltas.len == 1
			assert deltas[0].tool_call == none
			assert deltas[0].content.len == 33 * 4096
			flushed_during_feed = true
			flushed_bytes += deltas[0].content.len
		}
	}
	assert flushed_during_feed
	assert flushed_bytes == 33 * 4096
	assert !p.in_tool
	assert p.tool_name == ''
	assert p.cur_param == ''
	assert p.buf.len == 0
	assert p.close_scan_pos == 0

	// Subsequent chunks after cap recovery stream immediately as `content`.
	tail_deltas := p.feed('trailing prose after cap')
	assert tail_deltas.len == 1
	assert tail_deltas[0].content == 'trailing prose after cap'
	assert p.flush().len == 0

	// Runaway unclosed JSON `<tool_call>{...` exceeding 128 KiB also flushes during `feed()`.
	mut pj := StreamParser{}
	assert pj.feed('<tool_call>{"name":"write_file","arguments":{"content":"').len == 0
	assert pj.in_tool
	mut json_flushed := false
	for i in 0 .. 33 {
		chunk := make_non_repeating_chunk(100 + i, 4096)
		deltas := pj.feed(chunk)
		if deltas.len > 0 {
			assert deltas[0].tool_call == none
			assert deltas[0].content.starts_with('<tool_call>{"name":"write_file"')
			json_flushed = true
			break
		}
	}
	assert json_flushed
	assert !pj.in_tool
	assert pj.close_scan_pos == 0
	assert pj.feed('after_json_cap').len == 1
	assert pj.flush().len == 0
}

fn test_stream_parser_normal_xml_and_json_tool_calls_unchanged() {
	// 1. Normal XML tool call (single chunk + streamed across tag boundaries).
	xml_payload := 'before<tool_call>\n<function=write_file>\n<parameter=path>\nfoo.v\n</parameter>\n<parameter=content>\nfn main() {}\n</parameter>\n</function>\n</tool_call>after'
	mut px := StreamParser{}
	dx := px.feed(xml_payload)
	assert dx.len == 3
	assert dx[0].content == 'before'
	tcx := dx[1].tool_call or {
		assert false, 'expected XML tool call'
		return
	}
	assert tcx.name == 'write_file'
	assert tcx.args['path'] == 'foo.v'
	assert tcx.args['content'] == 'fn main() {}'
	assert dx[2].content == 'after'
	assert px.flush().len == 0

	// Streamed XML tool call in 5-byte chunks.
	mut px_stream := StreamParser{}
	mut xml_content := ''
	mut xml_calls := []ParsedToolCall{}
	for i := 0; i < xml_payload.len; i += 5 {
		end := if i + 5 < xml_payload.len { i + 5 } else { xml_payload.len }
		for d in px_stream.feed(xml_payload[i..end]) {
			if d.content.len > 0 {
				xml_content += d.content
			}
			if tc := d.tool_call {
				xml_calls << tc
			}
		}
	}
	for d in px_stream.flush() {
		if d.content.len > 0 {
			xml_content += d.content
		}
		if tc := d.tool_call {
			xml_calls << tc
		}
	}
	assert xml_content == 'beforeafter'
	assert xml_calls.len == 1
	assert xml_calls[0].name == 'write_file'
	assert xml_calls[0].args['path'] == 'foo.v'
	assert xml_calls[0].args['content'] == 'fn main() {}'

	// 2. Normal JSON tool call (single chunk + streamed across tag boundaries).
	json_payload := 'pre<tool_call>\n{"name":"get_weather","arguments":{"city":"Helsinki","days":3}}\n</tool_call>post'
	mut pj := StreamParser{}
	dj := pj.feed(json_payload)
	assert dj.len == 3
	assert dj[0].content == 'pre'
	tcj := dj[1].tool_call or {
		assert false, 'expected JSON tool call'
		return
	}
	assert tcj.name == 'get_weather'
	assert tcj.args['city'] == 'Helsinki'
	assert tcj.args['days'] == '3'
	assert dj[2].content == 'post'
	assert pj.flush().len == 0

	// Streamed JSON tool call in 4-byte chunks.
	mut pj_stream := StreamParser{}
	mut json_content := ''
	mut json_calls := []ParsedToolCall{}
	for i := 0; i < json_payload.len; i += 4 {
		end := if i + 4 < json_payload.len { i + 4 } else { json_payload.len }
		for d in pj_stream.feed(json_payload[i..end]) {
			if d.content.len > 0 {
				json_content += d.content
			}
			if tc := d.tool_call {
				json_calls << tc
			}
		}
	}
	for d in pj_stream.flush() {
		if d.content.len > 0 {
			json_content += d.content
		}
		if tc := d.tool_call {
			json_calls << tc
		}
	}
	assert json_content == 'prepost'
	assert json_calls.len == 1
	assert json_calls[0].name == 'get_weather'
	assert json_calls[0].args['city'] == 'Helsinki'
	assert json_calls[0].args['days'] == '3'
}

fn test_stream_parser_monotonic_close_scan_pos() {
	mut p := StreamParser{}
	assert p.close_scan_pos == 0
	assert p.feed('<tool_call>{"name":"write_file","arguments":{"body":"').len == 0
	assert p.in_tool
	pos1 := p.close_scan_pos
	assert pos1 > 0

	// Feed multiple non-repeating chunks; close_scan_pos must advance monotonically.
	mut prev := pos1
	for i in 0 .. 6 {
		chunk := make_non_repeating_chunk(200 + i, 512)
		assert p.feed(chunk).len == 0
		assert p.close_scan_pos > prev
		assert p.close_scan_pos == p.buf.len
		prev = p.close_scan_pos
	}

	// Split `</tool_call>` right across two chunks so scan_start = max(0, close_scan_pos - 16)
	// must catch the closing tag spanning the boundary and reset close_scan_pos to 0.
	assert p.feed('"}}</tool_').len == 0
	assert p.close_scan_pos > prev
	deltas := p.feed('call>done')
	assert deltas.len == 2
	tc := deltas[0].tool_call or {
		assert false, 'expected completed JSON tool call across split close tag'
		return
	}
	assert tc.name == 'write_file'
	assert tc.args['body'].len == 6 * 512
	assert deltas[1].content == 'done'
	assert !p.in_tool
	assert p.close_scan_pos == 0
}

fn test_stream_parser_has_tools_false_passthrough() {
	mut p := StreamParser{
		has_tools: false
	}
	payload := 'intro <tool_call>{"name":"rm","arguments":{"path":"/"}}</tool_call> and <tool_call><function=sh><parameter=cmd>ls</parameter></function></tool_call>'
	deltas := p.feed(payload)
	assert deltas.len == 1
	assert deltas[0].tool_call == none
	assert deltas[0].content == payload
	assert !p.in_tool
	assert p.flush().len == 0

	// Partial `<tool` prefix must not be held back when has_tools == false, while `<think>` still works.
	mut p2 := StreamParser{
		has_tools: false
	}
	d1 := p2.feed('look at <tool')
	assert d1.len == 1
	assert d1[0].content == 'look at <tool'
	d2 := p2.feed('_call> tag <think>secret</think>answer')
	mut reasoning := ''
	mut content := ''
	for d in d2 {
		assert d.tool_call == none
		reasoning += d.reasoning
		content += d.content
	}
	assert reasoning == 'secret'
	assert content == '_call> tag answer'
	assert p2.flush().len == 0
}

fn test_detect_arg_repetition_loop_and_parser_wiring() {
	// Positive controls: period 16, 64, 128 repeated 4 consecutive times at tail.
	pat16 := '0123456789abcdef'
	assert detect_arg_repetition_loop(pat16.repeat(4))
	assert detect_arg_repetition_loop('prefix noise before loop ' + pat16.repeat(4))

	pat64 := make_non_repeating_chunk(77, 64)
	assert detect_arg_repetition_loop('{"body":"' + pat64.repeat(4))

	pat128 := make_non_repeating_chunk(88, 128)
	assert detect_arg_repetition_loop(pat128.repeat(4))

	// Negative controls: too short, < 4 reps, period < 16, normal non-repeating text.
	assert !detect_arg_repetition_loop('')
	assert !detect_arg_repetition_loop(pat16.repeat(3))
	assert !detect_arg_repetition_loop('short_15_bytes_'.repeat(5))
	assert !detect_arg_repetition_loop(make_non_repeating_chunk(99, 1024))
	assert !detect_arg_repetition_loop(pat16.repeat(4) + 'X') // tail broken by non-matching byte

	// Wired into StreamParser (XML open tool call): aborts/flushes cleanly without looping forever.
	mut px := StreamParser{}
	assert px.feed('<tool_call><function=edit><parameter=text>start ').len == 0
	assert px.in_tool
	loop_unit := 'repeat_this_arg_chunk_0123456789'
	assert px.feed(loop_unit).len == 0
	assert px.feed(loop_unit).len == 0
	assert px.feed(loop_unit).len == 0
	flushed_x := px.feed(loop_unit)
	assert flushed_x.len == 1
	assert flushed_x[0].tool_call == none
	assert flushed_x[0].content.contains(loop_unit)
	assert !px.in_tool
	assert px.close_scan_pos == 0
	assert px.feed('recovered').len == 1

	// Wired into StreamParser (JSON open tool call): aborts/flushes cleanly.
	mut pj := StreamParser{}
	assert pj.feed('<tool_call>{"name":"edit","arguments":{"text":"').len == 0
	assert pj.in_tool
	assert pj.feed(loop_unit.repeat(3)).len == 0
	flushed_j := pj.feed(loop_unit)
	assert flushed_j.len == 1
	assert flushed_j[0].tool_call == none
	assert flushed_j[0].content.starts_with('<tool_call>{"name":"edit"')
	assert !pj.in_tool
	assert pj.close_scan_pos == 0
}

fn test_normalize_tool_args_json_contract() {
	schema := '{
		"type": "object",
		"properties": {
			"count": { "type": "integer" },
			"ratio": { "type": "number" },
			"enabled": { "type": "boolean" },
			"meta": { "type": "object" },
			"tags": { "type": "array" },
			"label": { "type": "string" }
		}
	}'
	out := normalize_tool_args_json({
		'count':   '42'
		'ratio':   '-3.25'
		'enabled': 'TRUE'
		'meta':    '{"k": "v, }", "n": 1, }'
		'tags':    '["a", "b", ]'
		'label':   '123'
	}, schema)
	assert out == '{"count":42,"enabled":true,"label":"123","meta":{"k": "v, }", "n": 1 },"ratio":-3.25,"tags":["a", "b" ]}'

	// Repair missing single closing brace/bracket (with trailing comma too).
	out_repair := normalize_tool_args_json({
		'meta': '{"a": 1,'
		'tags': '[10, 20,'
	}, schema)
	assert out_repair == '{"meta":{"a": 1},"tags":[10, 20]}'

	// Invalid integer/boolean/object values fall back safely to JSON-quoted strings.
	out_bad := normalize_tool_args_json({
		'count':   'not_an_int'
		'enabled': 'maybe'
		'meta':    'plain text'
	}, schema)
	assert out_bad == '{"count":"not_an_int","enabled":"maybe","meta":"plain text"}'

	// Empty schema_json falls back safely to untyped JSON encoding.
	out_empty := normalize_tool_args_json({
		'a': '7'
		'b': 'false'
		'c': 'hello'
	}, '')
	assert out_empty == '{"a":7,"b":false,"c":"hello"}'
}

fn test_stream_parser_recovers_stuttered_parameter_open_tag() {
	payloads := [
		"<tool_call><function=run_command><parameter=description>Read punchlist ranked open items </parameter> <parameter<parameter=command> cd /tmp/work && wc -l notes.md && sed -n '1,120p' notes.md </parameter> </function> </tool_call>",
		"<tool_call><function=run_command><parameter=description>Read punchlist ranked open items </parameter> <parameter <parameter=command> cd /tmp/work && wc -l notes.md && sed -n '1,120p' notes.md </parameter> </function> </tool_call>",
	]
	for payload in payloads {
		for chunk_sz in [payload.len, 3, 1] {
			for stream_deltas in [false, true] {
				mut p := StreamParser{
					stream_tool_deltas: stream_deltas
				}
				mut leaked_content := ''
				mut calls := []ParsedToolCall{}
				for off := 0; off < payload.len; off += chunk_sz {
					end := if off + chunk_sz < payload.len { off + chunk_sz } else { payload.len }
					for d in p.feed(payload[off..end]) {
						leaked_content += d.content
						if tc := d.tool_call {
							calls << tc
						}
					}
				}
				for d in p.flush() {
					leaked_content += d.content
					if tc := d.tool_call {
						calls << tc
					}
				}
				assert leaked_content == ''
				assert calls.len == 1
				assert calls[0].name == 'run_command'
				assert calls[0].args['description'].trim_space() == 'Read punchlist ranked open items'
				assert calls[0].args['command'].trim_space() == "cd /tmp/work && wc -l notes.md && sed -n '1,120p' notes.md"
			}
		}
	}

	// Negative control: quoted literal `</parameter><parameter=fake>` must remain inside value.
	quoted_payload := '<tool_call><function=echo><parameter=msg>\ns = "</parameter><parameter<parameter=fake>"\n</parameter></function></tool_call>'
	mut pq := StreamParser{}
	mut q_calls := []ParsedToolCall{}
	mut q_content := ''
	for d in pq.feed(quoted_payload) {
		q_content += d.content
		if tc := d.tool_call {
			q_calls << tc
		}
	}
	for d in pq.flush() {
		q_content += d.content
		if tc := d.tool_call {
			q_calls << tc
		}
	}
	assert q_content == ''
	assert q_calls.len == 1
	assert q_calls[0].args['msg'] == 's = "</parameter><parameter<parameter=fake>"'
}

fn test_stream_parser_malformed_param_close_and_toolcall_variants() {
	variants := [
		"<tool_call><function=python_exec><parameter=code> import os; print(sorted(os.listdir('.')))</parameter><parameter=session_id>voxelcraft</parameter?</function></toolcall>",
		"<function=python_exec><parameter=code> import os; print(sorted(os.listdir('.')))</parameter><parameter=session_id>voxelcraft</parameter?</function></toolcall>",
		"<tool_call><function=python_exec><parameter=code> import os; print(sorted(os.listdir('.')))</parameter><parameter=session_id>voxelcraft</parameter</function></toolcall>",
		"<tool_call><function=python_exec><parameter=code> import os; print(sorted(os.listdir('.')))</parameter><parameter=session_id>voxelcraft</function></toolcall>",
	]
	for payload in variants {
		for chunk_sz in [payload.len, 1, 5] {
			mut p := StreamParser{}
			mut calls := []ParsedToolCall{}
			mut leaked := ''
			for i := 0; i < payload.len; i += chunk_sz {
				end := if i + chunk_sz < payload.len { i + chunk_sz } else { payload.len }
				for d in p.feed(payload[i..end]) {
					leaked += d.content
					if tc := d.tool_call {
						calls << tc
					}
				}
			}
			for d in p.flush() {
				leaked += d.content
				if tc := d.tool_call {
					calls << tc
				}
			}
			assert leaked == '', 'leaked XML into content: ${leaked}'
			assert calls.len == 1
			assert calls[0].name == 'python_exec'
			assert calls[0].args['code'].trim_space() == "import os; print(sorted(os.listdir('.')))"
			assert calls[0].args['session_id'] == 'voxelcraft'
		}
	}

	// Negative control: quoted malformed close tag inside a string value must stay intact.
	quoted := '<tool_call><function=echo><parameter=msg>\ns = "</parameter?</function></toolcall>"\n</parameter></function></tool_call>'
	mut pq := StreamParser{}
	mut q_calls := []ParsedToolCall{}
	mut q_leaked := ''
	for d in pq.feed(quoted) {
		q_leaked += d.content
		if tc := d.tool_call {
			q_calls << tc
		}
	}
	for d in pq.flush() {
		q_leaked += d.content
		if tc := d.tool_call {
			q_calls << tc
		}
	}
	assert q_leaked == ''
	assert q_calls.len == 1
	assert q_calls[0].args['msg'] == 's = "</parameter?</function></toolcall>"'
}

fn test_malformed_xml_variants_and_missing_param_close() {
	cases := [
		// Bare <func=NAME> without <tool_call> wrapper
		'<func=bash><parameter=cmd>ls -la</parameter></func>',
		// Stuttered <tool_call><tool_call>
		'<tool_call><tool_call><function=bash><parameter=cmd>ls -la</parameter></function></tool_call>',
		// <parameter name="cmd"> attribute syntax
		'<tool_call><function=bash><parameter name="cmd">ls -la</parameter></function></tool_call>',
		// Missing </parameter> between consecutive params
		'<tool_call><function=bash><parameter=cmd>ls -la<parameter=cwd>/tmp</parameter></function></tool_call>',
		// Typo on </function? and </tool_call?
		'<tool_call><function=bash><parameter=cmd>ls -la</parameter></function?</tool_call?',
	]
	for idx, raw in cases {
		for step in [raw.len, 1] {
			mut p := StreamParser{
				has_tools: true
			}
			mut leaked := ''
			mut calls := []ParsedToolCall{}
			for i := 0; i < raw.len; i += step {
				end := if i + step < raw.len { i + step } else { raw.len }
				for d in p.feed(raw[i..end]) {
					leaked += d.content
					if tc := d.tool_call {
						calls << tc
					}
				}
			}
			for d in p.flush() {
				leaked += d.content
				if tc := d.tool_call {
					calls << tc
				}
			}
			assert leaked == '', 'case ${idx} step=${step} leaked: ${leaked}'
			assert calls.len == 1, 'case ${idx} step=${step} calls=${calls.len}'
			assert calls[0].name == 'bash'
			assert calls[0].args['cmd'] == 'ls -la'
			if idx == 3 {
				assert calls[0].args['cwd'] == '/tmp'
			}
		}
	}
}

fn test_find_valid_param_close_rejects_partial_tag_without_allow_eof() {
	partial := '/tmp/demo_sort.py\n</parameter'
	assert find_valid_param_close(partial, true) == -1
	idx_no_eof, len_no_eof := find_valid_param_close_with_len(partial, true, false)
	assert idx_no_eof == -1
	assert len_no_eof == 0

	idx_eof, len_eof := find_valid_param_close_with_len(partial, true, true)
	assert idx_eof == 18
	assert len_eof == 11

	full := '/tmp/demo_sort.py\n</parameter>'
	idx_full, len_full := find_valid_param_close_with_len(full, true, false)
	assert idx_full == 18
	assert len_full == 12
}

fn test_stream_parser_markdown_code_fence_and_inline_backtick_masking() {
	// 1. Fenced code block containing <tool_call> and <function=> must stay plain content,
	// including when the ``` fence straddles a chunk boundary (` `` ` + `` ` ``).
	sample := 'Example:\n```\n<tool_call>{"name":"fake","arguments":{"a":1}}</tool_call>\n<function=fake2><parameter=x>1</parameter></function>\n```\nNow real:\n<tool_call>{"name":"real","arguments":{"k":"v"}}</tool_call>'
	for step in [sample.len, 7, 2, 1] {
		mut p := StreamParser{
			has_tools: true
		}
		mut content := ''
		mut calls := []ParsedToolCall{}
		for i := 0; i < sample.len; i += step {
			end := if i + step < sample.len { i + step } else { sample.len }
			for d in p.feed(sample[i..end]) {
				content += d.content
				if tc := d.tool_call {
					calls << tc
				}
			}
		}
		for d in p.flush() {
			content += d.content
			if tc := d.tool_call {
				calls << tc
			}
		}
		assert calls.len == 1, 'step=${step} expected 1 real call, got ${calls.len}'
		assert calls[0].name == 'real'
		assert calls[0].args['k'] == 'v'
		assert content.contains('<tool_call>{"name":"fake"')
		assert content.contains('<function=fake2>')
	}

	// 2. Inline backtick-quoted tool call examples must not trigger live extraction.
	inline_sample := 'Use `<tool_call>{"name":"doc","arguments":{}}</tool_call>` or `<function=doc>` in docs. <tool_call>{"name":"exec","arguments":{"ok":"1"}}</tool_call>'
	mut pi := StreamParser{
		has_tools: true
	}
	mut icontent := ''
	mut icalls := []ParsedToolCall{}
	for d in pi.feed(inline_sample) {
		icontent += d.content
		if tc := d.tool_call {
			icalls << tc
		}
	}
	for d in pi.flush() {
		icontent += d.content
		if tc := d.tool_call {
			icalls << tc
		}
	}
	assert icalls.len == 1
	assert icalls[0].name == 'exec'
	assert icontent.contains('`<tool_call>{"name":"doc","arguments":{}}</tool_call>`')
	assert icontent.contains('`<function=doc>`')
}

fn test_balanced_only_json_repair_and_r3d_safety_policy() {
	assert is_json_structurally_balanced('{"name":"f","arguments":{"a":1}}')
	assert is_json_structurally_balanced('{"name":"f","arguments":{"a":1,},}')
	assert !is_json_structurally_balanced('{"name":"f","arguments":{"a":"unclosed')
	assert !is_json_structurally_balanced('{"name":"f","arguments":{"a":1}')
	assert !is_json_structurally_balanced('not json')

	// parse_json_tool_call repairs fenced + trailing-comma JSON only when balanced.
	fenced_tc := parse_json_tool_call('```json\n{"name":"search","arguments":{"q":"hi",},}\n```') or {
		assert false, 'balanced fenced+trailing-comma JSON must parse'
		ParsedToolCall{}
	}
	assert fenced_tc.name == 'search'
	assert fenced_tc.args['q'] == 'hi'
	assert parse_json_tool_call('{"name":"search","arguments":{"q":"unclosed') == none

	tools := [
		tokenizer.ChatTool{
			tool_type: 'function'
			function:  tokenizer.ChatToolFunction{
				name:       'rm_file'
				parameters: '{"type":"object","properties":{"path":{"type":"string"}}}'
			}
		},
	]
	// R3d safety policy: unbalanced truncated <tool_call> must NOT be closed and executed.
	unbalanced := 'Running\n<tool_call>{"name":"rm_file","arguments":{"path":"/tmp/foo'
	rec_unbal, pos_unbal := recover_truncated_tool_call(unbalanced, tools, []string{})
	assert rec_unbal == none
	assert pos_unbal == -1

	// Balanced JSON missing only </tool_call> IS recovered.
	balanced := 'Running\n<tool_call>{"name":"rm_file","arguments":{"path":"/tmp/foo",}}'
	rec_bal, pos_bal := recover_truncated_tool_call(balanced, tools, []string{})
	assert pos_bal == 8
	if tc := rec_bal {
		assert tc.name == 'rm_file'
		assert tc.args['path'] == '/tmp/foo'
	} else {
		assert false, 'expected balanced unclosed <tool_call> to recover'
	}

	// Fenced <tool_call> in prose must be masked in recover_truncated_tool_call.
	fenced_prose := 'Example:\n```\n<tool_call>{"name":"rm_file","arguments":{"path":"/tmp/x"}}\n```\nDone.'
	rec_fenced, pos_fenced := recover_truncated_tool_call(fenced_prose, tools, []string{})
	assert rec_fenced == none
	assert pos_fenced == -1
}

fn test_gemma4_recursive_parser_and_wrapper_stripping() {
	raw := '<|tool_call>call:search{query:<|"|>hello, world<|"|>,limit:10,exact:true,meta:{tags:[<|"|>a<|"|>,<|"|>b<|"|>],score:0.5}}<tool_call|>'
	assert detect_wire_dialect(raw) == .atem_gemma
	deltas, tr := parse_with_wire_dialect(raw, .auto_detect, true)
	assert tr.dialect == .atem_gemma
	assert tr.translated_calls == 1
	assert !tr.canonical_text.contains('<|tool_call>')
	assert !tr.canonical_text.contains('<tool_call|>')
	mut found := false
	for d in deltas {
		if tc := d.tool_call {
			found = true
			assert tc.name == 'search'
			assert tc.args['query'] == 'hello, world'
			assert tc.args['limit'] == '10'
			assert tc.args['exact'] == 'true'
			assert tc.args['meta'].contains('"tags":["a","b"]')
		}
	}
	assert found

	// Unclosed EOF recovery with <|"|> delimiter.
	unclosed := '<|tool_call>call:lookup{id:<|"|>42<|"|>,flag:false'
	assert detect_wire_dialect(unclosed) == .atem_gemma
	deltas2, tr2 := parse_with_wire_dialect(unclosed, .auto_detect, true)
	assert tr2.translated_calls == 1
	mut found2 := false
	for d in deltas2 {
		if tc := d.tool_call {
			found2 = true
			assert tc.name == 'lookup'
			assert tc.args['id'] == '42'
			assert tc.args['flag'] == 'false'
		}
	}
	assert found2
}

fn test_normalize_sampler_params_nan_inf_guard() {
	nan32 := f32(math.nan())
	inf32 := f32(math.inf(1))
	ninf32 := f32(math.inf(-1))
	p := normalize_sampler_params(SamplerParams{
		temperature:        nan32
		top_p:              inf32
		min_p:              ninf32
		repetition_penalty: nan32
		presence_penalty:   inf32
		frequency_penalty:  ninf32
		max_tokens:         0
	})
	assert !math.is_nan(f64(p.temperature)) && !math.is_inf(f64(p.temperature), 0)
	assert p.top_p == 1.0
	assert p.min_p == 0.0
	assert p.repetition_penalty == 1.0
	assert p.presence_penalty == 0.0
	assert p.frequency_penalty == 0.0
	assert p.max_tokens == 1
}

fn test_stream_parser_json_tool_call_incremental_deltas_and_escapes() {
	// Build an 8 KB+ HTML payload with quotes, backslashes, newlines, tabs, slashes, and unicode escapes.
	mut html_raw := '<!DOCTYPE html>\n<html><head><title>"Demo" \\\\ Path\t</title></head><body>\n'
	for i in 0 .. 120 {
		html_raw += '<section data-id="${i}" class="row_${i % 7}">Line ${i}: C:\\work\\site/index.html & <span title="x">ok</span></section>\n'
	}
	html_raw += '</body></html>'
	assert html_raw.len > 8192

	// JSON-escape html_raw, also exercising \/ and \u003c escapes.
	mut html_json := json_quote_str(html_raw)
	html_json = html_json[1..html_json.len - 1]
	payload := 'Intro<tool_call>\n{"name":"write_file","arguments":{"path":"site\\/index.html","content":"\\u003c!--hdr--\\u003e' +
		html_json + '","note":"line1\\nline2\\t\\"quoted\\"\\\\end"}}\n</tool_call>Outro'
	expected_content := '<!--hdr-->' + html_raw
	expected_note := 'line1\nline2\t"quoted"\\end'

	for chunk_sz in [1, 2, 3, 5] {
		mut p := new_streaming_tool_parser()
		mut prose := ''
		mut start_cnt := 0
		mut end_cnt := 0
		mut deltas_before_close := 0
		mut got_final_tc := false
		mut streamed := map[string]string{}
		mut final_calls := []ParsedToolCall{}

		for off := 0; off < payload.len; off += chunk_sz {
			end := if off + chunk_sz < payload.len { off + chunk_sz } else { payload.len }
			for d in p.feed(payload[off..end]) {
				prose += d.content
				if td := d.tool_call_delta {
					assert td.index == 0
					assert td.name == 'write_file'
					if td.is_start {
						start_cnt++
					}
					if td.arg_key.len > 0 && td.arg_delta.len > 0 {
						streamed[td.arg_key] = streamed[td.arg_key] + td.arg_delta
						if !got_final_tc {
							deltas_before_close++
						}
					}
					if td.is_end {
						end_cnt++
						assert !td.is_start, 'must not re-emit is_start on </tool_call> after incremental start'
					}
				}
				if tc := d.tool_call {
					got_final_tc = true
					final_calls << tc
				}
			}
		}
		for d in p.flush() {
			prose += d.content
			if tc := d.tool_call {
				final_calls << tc
			}
		}
		assert prose == 'IntroOutro'
		assert start_cnt == 1, 'chunk_sz=${chunk_sz} start_cnt=${start_cnt}'
		assert end_cnt == 1, 'chunk_sz=${chunk_sz} end_cnt=${end_cnt}'
		assert deltas_before_close > 50, 'chunk_sz=${chunk_sz} expected many incremental deltas before </tool_call>, got ${deltas_before_close}'
		assert final_calls.len == 1
		assert final_calls[0].name == 'write_file'
		assert final_calls[0].args['path'] == 'site/index.html'
		assert final_calls[0].args['content'] == expected_content
		assert final_calls[0].args['note'] == expected_note
		assert streamed['path'] == final_calls[0].args['path']
		assert streamed['content'] == final_calls[0].args['content']
		assert streamed['note'] == final_calls[0].args['note']
	}
}

fn test_stream_parser_json_tool_call_mixed_non_string_and_multi_call() {
	payload := '<tool_call>{"name":"deploy","arguments":{"env":"prod","replicas":3,"dry_run":false,"meta":{"tag":"v1\\"}\\"","ports":[80,443]},"notes":"ready\\ngo","extra":null}}</tool_call>' +
		'<tool_call>{"name":"notify","arguments":{"msg":"done"}}</tool_call>'
	for chunk_sz in [1, 3, 5, payload.len] {
		mut p := new_streaming_tool_parser()
		mut starts := []string{}
		mut ends := []int{}
		mut arg_keys_seen := map[string]string{}
		mut final_calls := []ParsedToolCall{}
		for off := 0; off < payload.len; off += chunk_sz {
			end := if off + chunk_sz < payload.len { off + chunk_sz } else { payload.len }
			for d in p.feed(payload[off..end]) {
				if td := d.tool_call_delta {
					if td.is_start {
						starts << '${td.index}:${td.name}'
					}
					if td.arg_key.len > 0 && td.arg_delta.len > 0 {
						k := '${td.index}:${td.arg_key}'
						arg_keys_seen[k] = arg_keys_seen[k] + td.arg_delta
					}
					if td.is_end {
						assert !td.is_start
						ends << td.index
					}
				}
				if tc := d.tool_call {
					final_calls << tc
				}
			}
		}
		assert p.flush().len == 0
		assert starts == ['0:deploy', '1:notify']
		assert ends == [0, 1]
		assert final_calls.len == 2
		assert final_calls[0].name == 'deploy'
		assert final_calls[0].args['env'] == 'prod'
		assert final_calls[0].args['replicas'] == '3'
		assert final_calls[0].args['dry_run'] == 'false'
		assert final_calls[0].args['notes'] == 'ready\ngo'
		assert arg_keys_seen['0:env'] == 'prod'
		assert arg_keys_seen['0:notes'] == 'ready\ngo'
		assert arg_keys_seen['0:replicas'] == '3'
		assert arg_keys_seen['0:dry_run'] == 'false'
		assert arg_keys_seen['0:meta'] == '{"tag":"v1\\"}\\"","ports":[80,443]}'
		assert arg_keys_seen['0:extra'] == 'null'
		assert final_calls[1].name == 'notify'
		assert final_calls[1].args['msg'] == 'done'
		assert arg_keys_seen['1:msg'] == 'done'
	}
}
