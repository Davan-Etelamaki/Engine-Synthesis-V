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

fn test_stream_parser_mistral_v15_single_and_parallel_streaming() {
	// 1. Single Tekken v15 tool call with [THINK]...[/THINK] (exact live diagnostic pattern).
	single := '[THINK]I should check Tokyo weather.[/THINK][TOOL_CALLS]get_weather[ARGS]{"location": "Tokyo"}'
	for chunk_sz in [1, 3, 7, single.len] {
		mut p := new_streaming_tool_parser()
		mut reasoning := ''
		mut content := ''
		mut starts := []string{}
		mut ends := []int{}
		mut streamed := map[string]string{}
		mut calls := []ParsedToolCall{}
		mut arg_deltas := 0
		for off := 0; off < single.len; off += chunk_sz {
			end := if off + chunk_sz < single.len { off + chunk_sz } else { single.len }
			for d in p.feed(single[off..end]) {
				reasoning += d.reasoning
				content += d.content
				if td := d.tool_call_delta {
					if td.is_start {
						starts << '${td.index}:${td.name}'
					}
					if td.arg_key.len > 0 && td.arg_delta.len > 0 {
						k := '${td.index}:${td.arg_key}'
						streamed[k] = streamed[k] + td.arg_delta
						arg_deltas++
					}
					if td.is_end {
						assert !td.is_start
						ends << td.index
					}
				}
				if tc := d.tool_call {
					calls << tc
				}
			}
		}
		assert reasoning == 'I should check Tokyo weather.', 'chunk_sz=${chunk_sz} r=${reasoning}'
		assert content == '', 'chunk_sz=${chunk_sz} leaked content=${content}'
		assert starts == ['0:get_weather'], 'chunk_sz=${chunk_sz} starts=${starts}'
		assert ends == [0], 'chunk_sz=${chunk_sz} ends=${ends}'
		assert arg_deltas >= 1, 'chunk_sz=${chunk_sz} expected live arg_delta'
		assert streamed['0:location'] == 'Tokyo', 'chunk_sz=${chunk_sz} streamed=${streamed}'
		assert calls.len == 1, 'chunk_sz=${chunk_sz} expected emit before flush()'
		assert calls[0].name == 'get_weather'
		assert calls[0].args['location'] == 'Tokyo'
		assert p.flush().len == 0, 'chunk_sz=${chunk_sz} flush must be empty after balanced close'
	}

	// 2. Non-streaming (stream_tool_deltas = false) emits ParsedToolCall cleanly without delta events.
	mut p_nodelta := StreamParser{
		has_tools:          true
		stream_tool_deltas: false
	}
	mut nd_r := ''
	mut nd_c := ''
	mut nd_calls := []ParsedToolCall{}
	for d in p_nodelta.feed(single) {
		nd_r += d.reasoning
		nd_c += d.content
		assert d.tool_call_delta == none
		if tc := d.tool_call {
			nd_calls << tc
		}
	}
	assert p_nodelta.flush().len == 0
	assert nd_r == 'I should check Tokyo weather.'
	assert nd_c == ''
	assert nd_calls.len == 1
	assert nd_calls[0].name == 'get_weather'
	assert nd_calls[0].args['location'] == 'Tokyo'

	// 3. Parallel [TOOL_CALLS] with [CALL_ID], escaped braces/tags in strings, non-string args, and trailing prose.
	parallel := '[THINK]Call both.[/THINK][TOOL_CALLS]get_weather[CALL_ID]call_1[ARGS]{"location":"Tokyo","unit":"celsius","note":"a } b [TOOL_CALLS] c","days":3,"live":true}[TOOL_CALLS]get_time[CALL_ID]call_2[ARGS]{"tz":"Asia/Tokyo","meta":{"fmt":"24h"}}Done.'
	for chunk_sz in [1, 5, 13, parallel.len] {
		mut p := new_streaming_tool_parser()
		mut reasoning := ''
		mut content := ''
		mut starts := []string{}
		mut ends := []int{}
		mut streamed := map[string]string{}
		mut calls := []ParsedToolCall{}
		for off := 0; off < parallel.len; off += chunk_sz {
			end := if off + chunk_sz < parallel.len { off + chunk_sz } else { parallel.len }
			for d in p.feed(parallel[off..end]) {
				reasoning += d.reasoning
				content += d.content
				if td := d.tool_call_delta {
					if td.is_start {
						starts << '${td.index}:${td.name}'
					}
					if td.arg_key.len > 0 && td.arg_delta.len > 0 {
						k := '${td.index}:${td.arg_key}'
						streamed[k] = streamed[k] + td.arg_delta
					}
					if td.is_end {
						assert !td.is_start
						ends << td.index
					}
				}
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
		assert reasoning == 'Call both.'
		assert content == 'Done.', 'chunk_sz=${chunk_sz} content=${content}'
		assert starts == ['0:get_weather', '1:get_time'], 'chunk_sz=${chunk_sz} starts=${starts}'
		assert ends == [0, 1], 'chunk_sz=${chunk_sz} ends=${ends}'
		assert calls.len == 2
		assert calls[0].name == 'get_weather'
		assert calls[0].args['location'] == 'Tokyo'
		assert calls[0].args['unit'] == 'celsius'
		assert calls[0].args['note'] == 'a } b [TOOL_CALLS] c'
		assert calls[0].args['days'] == '3'
		assert calls[0].args['live'] == 'true'
		assert streamed['0:location'] == 'Tokyo'
		assert streamed['0:note'] == 'a } b [TOOL_CALLS] c'
		assert streamed['0:days'] == '3'
		assert streamed['0:live'] == 'true'
		assert calls[1].name == 'get_time'
		assert calls[1].args['tz'] == 'Asia/Tokyo'
		assert calls[1].args['meta'].contains('24h')
		assert streamed['1:tz'] == 'Asia/Tokyo'
	}

	// 4. Legacy [TOOL_CALLS][{...}] array with trailing prose.
	legacy := '[THINK]leg[/THINK][TOOL_CALLS][{"name":"weather","arguments":{"city":"Oslo"}},{"name":"clock","arguments":"{\\"tz\\":\\"UTC\\"}"}] ok'
	for chunk_sz in [1, 4, legacy.len] {
		mut p := new_streaming_tool_parser()
		mut reasoning := ''
		mut content := ''
		mut calls := []ParsedToolCall{}
		mut starts := []string{}
		mut ends := []int{}
		for off := 0; off < legacy.len; off += chunk_sz {
			end := if off + chunk_sz < legacy.len { off + chunk_sz } else { legacy.len }
			for d in p.feed(legacy[off..end]) {
				reasoning += d.reasoning
				content += d.content
				if td := d.tool_call_delta {
					if td.is_start {
						starts << '${td.index}:${td.name}'
					}
					if td.is_end {
						ends << td.index
					}
				}
				if tc := d.tool_call {
					calls << tc
				}
			}
		}
		for d in p.flush() {
			content += d.content
		}
		assert reasoning == 'leg'
		assert content == ' ok', 'chunk_sz=${chunk_sz} content=${content}'
		assert starts == ['0:weather', '1:clock']
		assert ends == [0, 1]
		assert calls.len == 2
		assert calls[0].name == 'weather' && calls[0].args['city'] == 'Oslo'
		assert calls[1].name == 'clock' && calls[1].args['tz'] == 'UTC'
	}

	// 5. has_tools == false keeps [TOOL_CALLS] verbatim in content.
	mut p_notools := StreamParser{
		has_tools: false
	}
	mut nt_c := ''
	for d in p_notools.feed(single) {
		assert d.tool_call == none
		nt_c += d.content
	}
	for d in p_notools.flush() {
		assert d.tool_call == none
		nt_c += d.content
	}
	assert nt_c == '[TOOL_CALLS]get_weather[ARGS]{"location": "Tokyo"}'

	// 6. EOF flush recovers missing closing brace on Tekken v15 tool call.
	mut p_eof := new_streaming_tool_parser()
	mut eof_calls := []ParsedToolCall{}
	mut eof_ends := []int{}
	for d in p_eof.feed('[TOOL_CALLS]get_weather[ARGS]{"location": "Osaka"') {
		if td := d.tool_call_delta {
			if td.is_end {
				eof_ends << td.index
			}
		}
		if tc := d.tool_call {
			eof_calls << tc
		}
	}
	assert eof_calls.len == 0
	for d in p_eof.flush() {
		if td := d.tool_call_delta {
			if td.is_end {
				eof_ends << td.index
			}
		}
		if tc := d.tool_call {
			eof_calls << tc
		}
	}
	assert eof_calls.len == 1
	assert eof_calls[0].name == 'get_weather'
	assert eof_calls[0].args['location'] == 'Osaka'
	assert eof_ends == [0]

	// 7. Malformed [TOOL_CALLS] without [ARGS] or non-JSON args preserves prose without fabricating calls.
	mut p_bad := new_streaming_tool_parser()
	mut bad_c := ''
	for d in p_bad.feed('[TOOL_CALLS]just prose without args') {
		assert d.tool_call == none
		bad_c += d.content
	}
	for d in p_bad.flush() {
		assert d.tool_call == none
		bad_c += d.content
	}
	assert bad_c == '[TOOL_CALLS]just prose without args'
	mut p_bad_args := new_streaming_tool_parser()
	mut bad_args_c := ''
	for d in p_bad_args.feed('[TOOL_CALLS]fn[ARGS]not-json') {
		assert d.tool_call == none
		assert d.tool_call_delta == none
		bad_args_c += d.content
	}
	for d in p_bad_args.flush() {
		assert d.tool_call == none
		bad_args_c += d.content
	}
	assert bad_args_c == '[TOOL_CALLS]fn[ARGS]not-json'
}

fn test_fix_wave_d_non_string_json_deltas_and_legacy_mistral_deltas() {
	// #21: Non-string JSON arguments emit ToolCallDelta with is_raw_json == true; string args keep is_raw_json == false.
	payload := '<tool_call>{"name":"cfg","arguments":{"s":"ok","n":42,"f":3.5,"b":true,"nil":null,"arr":[1,"two"],"obj":{"k":"v"}}}</tool_call>'
	for chunk_sz in [1, 3, 7, payload.len] {
		mut p := new_streaming_tool_parser()
		mut vals := map[string]string{}
		mut raw_flags := map[string]bool{}
		mut starts := 0
		mut ends := 0
		for off := 0; off < payload.len; off += chunk_sz {
			end := if off + chunk_sz < payload.len { off + chunk_sz } else { payload.len }
			for d in p.feed(payload[off..end]) {
				if td := d.tool_call_delta {
					if td.is_start {
						starts++
					}
					if td.is_end {
						ends++
					}
					if td.arg_key.len > 0 && td.arg_delta.len > 0 {
						vals[td.arg_key] = vals[td.arg_key] + td.arg_delta
						raw_flags[td.arg_key] = td.is_raw_json
					}
				}
			}
		}
		assert p.flush().len == 0
		assert starts == 1 && ends == 1
		assert vals['s'] == 'ok' && !raw_flags['s']
		assert vals['n'] == '42' && raw_flags['n']
		assert vals['f'] == '3.5' && raw_flags['f']
		assert vals['b'] == 'true' && raw_flags['b']
		assert vals['nil'] == 'null' && raw_flags['nil']
		assert vals['arr'] == '[1,"two"]' && raw_flags['arr']
		assert vals['obj'] == '{"k":"v"}' && raw_flags['obj']
	}

	// #22: Legacy [TOOL_CALLS][{...}] emits arg deltas between is_start and is_end.
	legacy := '[TOOL_CALLS][{"name":"w","arguments":{"city":"Oslo","days":5}},{"name":"c","arguments":"{\\"tz\\":\\"UTC\\",\\"dst\\":false}"}]'
	mut p_leg := new_streaming_tool_parser()
	mut leg_events := []string{}
	mut leg_raw := map[string]bool{}
	mut leg_vals := map[string]string{}
	for d in p_leg.feed(legacy) {
		if td := d.tool_call_delta {
			if td.is_start {
				leg_events << 'start:${td.index}:${td.name}'
			}
			if td.arg_key.len > 0 {
				leg_events << 'arg:${td.index}:${td.arg_key}'
				leg_vals['${td.index}:${td.arg_key}'] = td.arg_delta
				leg_raw['${td.index}:${td.arg_key}'] = td.is_raw_json
			}
			if td.is_end {
				leg_events << 'end:${td.index}:${td.name}'
			}
		}
	}
	assert p_leg.flush().len == 0
	assert leg_events == ['start:0:w', 'arg:0:city', 'arg:0:days', 'end:0:w', 'start:1:c', 'arg:1:tz',
		'arg:1:dst', 'end:1:c']
	assert leg_vals['0:city'] == 'Oslo' && !leg_raw['0:city']
	assert leg_vals['0:days'] == '5' && leg_raw['0:days']
	assert leg_vals['1:tz'] == 'UTC' && !leg_raw['1:tz']
	assert leg_vals['1:dst'] == 'false' && leg_raw['1:dst']
}

fn test_fix_wave_d_eof_balanced_end_parameters_fallback_and_surrogates() {
	// #23a: Truncated <tool_call> JSON after is_start must emit balanced is_end: true on flush().
	mut p_trunc := new_streaming_tool_parser()
	mut starts_t := 0
	mut ends_t := 0
	for d in p_trunc.feed('<tool_call>{"name":"foo","arguments":{"a":"b"') {
		if td := d.tool_call_delta {
			if td.is_start { starts_t++ }
			if td.is_end { ends_t++ }
		}
	}
	assert starts_t == 1 && ends_t == 0
	for d in p_trunc.flush() {
		if td := d.tool_call_delta {
			if td.is_start { starts_t++ }
			if td.is_end { ends_t++ }
		}
	}
	assert starts_t == 1 && ends_t == 1

	// #23b: Closed <tool_call> with invalid JSON after is_start emits balanced is_end: true.
	mut p_bad_close := new_streaming_tool_parser()
	mut s_bc := 0
	mut e_bc := 0
	for d in p_bad_close.feed('<tool_call>{"name":"foo", bad}</tool_call>') {
		if td := d.tool_call_delta {
			if td.is_start { s_bc++ }
			if td.is_end { e_bc++ }
		}
	}
	assert s_bc == 1 && e_bc == 1

	// #23c: Truncated Mistral v15 [ARGS] JSON after is_start emits balanced is_end: true on flush().
	mut p_mtrunc := new_streaming_tool_parser()
	mut s_mt := 0
	mut e_mt := 0
	for d in p_mtrunc.feed('[TOOL_CALLS]foo[ARGS]{"a":') {
		if td := d.tool_call_delta {
			if td.is_start { s_mt++ }
			if td.is_end { e_mt++ }
		}
	}
	for d in p_mtrunc.flush() {
		if td := d.tool_call_delta {
			if td.is_start { s_mt++ }
			if td.is_end { e_mt++ }
		}
	}
	assert s_mt == 1 && e_mt == 1

	// #24: parse_json_tool_call falls back to `parameters` when `arguments` is absent.
	tc_params := parse_json_tool_call('{"name":"lookup","parameters":{"id":7,"ok":true}}') or {
		assert false, 'expected parameters fallback'
		return
	}
	assert tc_params.name == 'lookup'
	assert tc_params.args['id'] == '7'
	assert tc_params.args['ok'] == 'true'

	tc_params_str := parse_json_tool_call('{"name":"lookup2","parameters":"{\\"q\\":\\"hi\\"}"}') or {
		assert false, 'expected string parameters fallback'
		return
	}
	assert tc_params_str.args['q'] == 'hi'

	tc_both := parse_json_tool_call('{"name":"prefer","arguments":{"src":"arg"},"parameters":{"src":"param"}}') or {
		assert false, 'expected arguments precedence'
		return
	}
	assert tc_both.args['src'] == 'arg'

	// #29: Unpaired UTF-16 surrogates decode to U+FFFD; valid surrogate pair still decodes cleanly.
	mut p_sur := new_streaming_tool_parser()
	mut sur_calls := []ParsedToolCall{}
	mut sur_delta := ''
	sur_raw := '<tool_call>{"name":"echo","arguments":{"t":"\\uD800-\\uDBFF\\u0041-\\uDC00-\\uDFFF-\\uD83D\\uDE00"}}</tool_call>'
	for d in p_sur.feed(sur_raw) {
		if td := d.tool_call_delta {
			if td.arg_key == 't' {
				sur_delta += td.arg_delta
			}
		}
		if tc := d.tool_call {
			sur_calls << tc
		}
	}
	assert p_sur.flush().len == 0
	assert sur_calls.len == 1
	assert sur_delta == '\ufffd-\ufffdA-\ufffd-\ufffd-\U0001f600'
}

fn test_fix_wave_d_stray_backtick_watermark_and_mistral_header_cap() {
	// #25: Single stray backtick resets in_inline_code on `\n` so tags on the next line parse.
	stray := 'Here is a `stray quote\n<tool_call>{"name":"run","arguments":{"ok":"1"}}</tool_call>\n`another\n<think>real thought</think>done'
	for chunk_sz in [1, 4, stray.len] {
		mut p := new_streaming_tool_parser()
		mut content := ''
		mut reasoning := ''
		mut calls := []ParsedToolCall{}
		for off := 0; off < stray.len; off += chunk_sz {
			end := if off + chunk_sz < stray.len { off + chunk_sz } else { stray.len }
			for d in p.feed(stray[off..end]) {
				content += d.content
				reasoning += d.reasoning
				if tc := d.tool_call {
					calls << tc
				}
			}
		}
		for d in p.flush() {
			content += d.content
			reasoning += d.reasoning
			if tc := d.tool_call {
				calls << tc
			}
		}
		assert calls.len == 1 && calls[0].name == 'run' && calls[0].args['ok'] == '1', 'chunk_sz=${chunk_sz}'
		assert reasoning == 'real thought', 'chunk_sz=${chunk_sz} r=${reasoning}'
		assert content.contains('done'), 'chunk_sz=${chunk_sz} c=${content}'
	}

	// #30: Watermark check stops at all 4 XML param opener forms (`<parameter=`, `<param=`, `<parameter `, `<param `).
	for opener in ['<param=inner>', '<parameter name="inner">', '<param name="inner">'] {
		nested := '<tool_call><function=write><parameter=body>head ${opener}x</parameter> tail padding 12345678901234567890</parameter></function></tool_call>'
		mut p := StreamParser{
			has_tools: true
		}
		mut calls := []ParsedToolCall{}
		for off := 0; off < nested.len; off += 5 {
			end := if off + 5 < nested.len { off + 5 } else { nested.len }
			for d in p.feed(nested[off..end]) {
				if tc := d.tool_call {
					calls << tc
				}
			}
		}
		for d in p.flush() {
			if tc := d.tool_call {
				calls << tc
			}
		}
		assert calls.len == 1, 'opener=${opener}'
		assert calls[0].name == 'write', 'opener=${opener}'
		assert calls[0].args['body'] == 'head ${opener}x</parameter> tail padding 12345678901234567890', 'opener=${opener} got=${calls[0].args['body']}'
	}

	// #31: [TOOL_CALLS] header cap raised from 256 -> 2048 bytes.
	long_id := 'id_' + 'x'.repeat(400)
	long_hdr := '[TOOL_CALLS]get_item[CALL_ID]${long_id}[ARGS]{"k":"v"}'
	mut p_ok := new_streaming_tool_parser()
	mut ok_calls := []ParsedToolCall{}
	for d in p_ok.feed(long_hdr) {
		if tc := d.tool_call {
			ok_calls << tc
		}
	}
	assert p_ok.flush().len == 0
	assert ok_calls.len == 1 && ok_calls[0].name == 'get_item' && ok_calls[0].args['k'] == 'v'

	// Positive control: header exceeding 2048 bytes without [ARGS] still releases cleanly as content.
	too_long := '[TOOL_CALLS]' + 'z'.repeat(2100)
	mut p_over := new_streaming_tool_parser()
	mut over_content := ''
	for d in p_over.feed(too_long) {
		assert d.tool_call == none
		over_content += d.content
	}
	for d in p_over.flush() {
		assert d.tool_call == none
		over_content += d.content
	}
	assert over_content == too_long
}

fn test_stream_parser_json_tool_call_empty_string_arg() {
	// Single-chunk empty string value emits `""` with is_raw_json=true instead of being dropped.
	single := '<tool_call>{"name":"plan_trip","arguments":{"note":"","city":"Paris"}}</tool_call>'
	mut p1 := new_streaming_tool_parser()
	mut raw_seen1 := map[string]string{}
	mut raw_flags1 := map[string]bool{}
	mut calls1 := []ParsedToolCall{}
	for d in p1.feed(single) {
		if td := d.tool_call_delta {
			if td.arg_key.len > 0 {
				raw_seen1[td.arg_key] = raw_seen1[td.arg_key] + td.arg_delta
				raw_flags1[td.arg_key] = td.is_raw_json
			}
		}
		if tc := d.tool_call {
			calls1 << tc
		}
	}
	assert p1.flush().len == 0
	assert calls1.len == 1 && calls1[0].name == 'plan_trip'
	assert calls1[0].args['note'] == '' && calls1[0].args['city'] == 'Paris'
	assert raw_seen1['note'] == '""' && raw_flags1['note']
	assert raw_seen1['city'] == 'Paris' && !raw_flags1['city']

	// Split across chunk boundary right inside the empty string value (`"note":"` + `","city":"Paris"}}`).
	mut p2 := new_streaming_tool_parser()
	mut raw_seen2 := map[string]string{}
	mut raw_flags2 := map[string]bool{}
	mut calls2 := []ParsedToolCall{}
	for chunk in ['<tool_call>{"name":"plan_trip","arguments":{"note":"',
		'","city":"Paris"}}</tool_call>'] {
		for d in p2.feed(chunk) {
			if td := d.tool_call_delta {
				if td.arg_key.len > 0 {
					raw_seen2[td.arg_key] = raw_seen2[td.arg_key] + td.arg_delta
					raw_flags2[td.arg_key] = td.is_raw_json
				}
			}
			if tc := d.tool_call {
				calls2 << tc
			}
		}
	}
	assert p2.flush().len == 0
	assert calls2.len == 1 && calls2[0].name == 'plan_trip'
	assert calls2[0].args['note'] == '' && calls2[0].args['city'] == 'Paris'
	assert raw_seen2['note'] == '""' && raw_flags2['note']
	assert raw_seen2['city'] == 'Paris' && !raw_flags2['city']

	// Negative control: non-empty string split across chunks must NOT emit a spurious `""`.
	mut p3 := new_streaming_tool_parser()
	mut note_deltas := []string{}
	mut calls3 := []ParsedToolCall{}
	for chunk in ['<tool_call>{"name":"plan_trip","arguments":{"note":"hi', '"}}</tool_call>'] {
		for d in p3.feed(chunk) {
			if td := d.tool_call_delta {
				if td.arg_key == 'note' {
					note_deltas << td.arg_delta
				}
			}
			if tc := d.tool_call {
				calls3 << tc
			}
		}
	}
	assert p3.flush().len == 0
	assert calls3.len == 1 && calls3[0].args['note'] == 'hi'
	assert note_deltas == ['hi']
}

fn test_stream_parser_suppresses_duplicate_think_open_tags() {
	// Single-chunk and split-chunk duplicate [THINK] / <think> suppression inside open think block.
	payload := '[THINK]start [THINK]mid <think>end[/THINK]\nanswer'
	for chunk_sz in [payload.len, 1, 3, 5] {
		mut p := StreamParser{}
		mut reasoning := ''
		mut content := ''
		for off := 0; off < payload.len; off += chunk_sz {
			end := if off + chunk_sz < payload.len { off + chunk_sz } else { payload.len }
			for d in p.feed(payload[off..end]) {
				reasoning += d.reasoning
				content += d.content
			}
		}
		for d in p.flush() {
			reasoning += d.reasoning
			content += d.content
		}
		assert reasoning == 'start mid end', 'chunk_sz=${chunk_sz} r=${reasoning}'
		assert content == 'answer', 'chunk_sz=${chunk_sz} c=${content}'
		assert !p.in_think
	}

	// Explicit split right across both duplicate openers and trailing EOF partial control.
	mut ps := StreamParser{
		in_think:      true
		think_started: true
	}
	mut sr := ''
	mut sc := ''
	for ch in ['alpha [TH', 'INK]beta <th', 'ink>gamma[/TH', 'INK]final'] {
		for d in ps.feed(ch) {
			sr += d.reasoning
			sc += d.content
		}
	}
	for d in ps.flush() {
		sr += d.reasoning
		sc += d.content
	}
	assert sr == 'alpha beta gamma', 'sr=${sr}'
	assert sc == 'final', 'sc=${sc}'

	// EOF trailing duplicate [THINK] is suppressed; normal bracket text is preserved.
	mut pe := StreamParser{
		in_think:      true
		think_started: true
	}
	mut er := ''
	for d in pe.feed('ok [note] [THINK]') {
		er += d.reasoning
	}
	for d in pe.flush() {
		er += d.reasoning
	}
	assert er == 'ok [note] ', 'er=${er}'

	// ThinkingBudgetController recognizes [THINK]/[/THINK] in both observe methods.
	mut c1 := new_thinking_budget_controller(10, 'medium', -1.0, false)
	assert c1.observe_token('[THINK]', true) == .continue_gen
	assert c1.in_thinking && c1.think_tokens == 0
	assert c1.observe_token('step', true) == .continue_gen
	assert c1.think_tokens == 1
	assert c1.observe_token('[/THINK]', true) == .continue_gen
	assert !c1.in_thinking && c1.closed

	mut c2 := new_thinking_budget_controller(10, 'medium', -1.0, false)
	assert c2.observe_token_with_signals('[THINK]', true, 0.9, true, 0.1, true) == .continue_gen
	assert c2.in_thinking && c2.think_tokens == 0
	assert c2.observe_token_with_signals('step', true, 0.9, true, 0.1, true) == .continue_gen
	assert c2.think_tokens == 1
	assert c2.observe_token_with_signals('[/THINK]', true, 0.9, true, 0.1, true) == .continue_gen
	assert !c2.in_thinking && c2.closed
}

fn test_mistral_v15_run_layer_ops_and_no_raw_leak() {
	mut ops := []string{}
	for id in ['L0', 'L8', 'L9', 'L10', 'L11', 'L12', 'L13', 'L14', 'L15', 'L16', 'L17'] {
		ops << '{"op":"stack.update","id":"${id}","visible":false}'
	}
	full := '[TOOL_CALLS]run_layer_ops[ARGS]{"ops":[' + ops.join(',') + ']}'
	assert !detect_arg_repetition_loop(full)
	mut p := new_streaming_tool_parser()
	mut deltas := p.feed(full[..40])
	deltas << p.feed(full[40..])
	deltas << p.flush()
	assert deltas.filter(it.content.contains('[TOOL_CALLS]')).len == 0
	assert deltas.filter((it.tool_call or { ParsedToolCall{} }).name == 'run_layer_ops').len == 1
	for raw in ['[TOOL_CALLS]run_layer_ops[ARGS]{"ops":[{"op":"stack.update","id":"L',
		'[TOOL_CALLS]run_layer_ops[ARGS]{"ops":[' + '{"op":"stack.update","id":"L1","visible":false},'.repeat(4)] {
		mut pt := new_streaming_tool_parser()
		mut td := pt.feed(raw)
		td << pt.flush()
		assert td.filter(it.content.contains('[TOOL_CALLS]')).len == 0
		assert td.filter((it.tool_call_delta or { ToolCallDelta{} }).is_start).len == 1
		assert td.filter((it.tool_call_delta or { ToolCallDelta{} }).is_end).len == 1
	}
}
