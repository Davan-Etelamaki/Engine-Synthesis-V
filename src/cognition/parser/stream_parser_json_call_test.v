// Scope: White-box unit tests for JSON tool-call parsing, balanced-only repair, parameters fallback, and UTF-16 surrogates.
// Targets: parse_json_tool_call, is_json_structurally_balanced, recover_truncated_tool_call, new_streaming_tool_parser.
// Invariants: unbalanced JSON never repaired/executed, parameters fallback only when arguments absent, balanced is_start/is_end deltas, unpaired surrogates decode to U+FFFD.
module parser

import json2
import strings
import tokenizer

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

	// #23b: Closed <tool_call> with invalid JSON after arguments `{` starts emits balanced is_end: true,
	// whereas invalid JSON before arguments `{` starts emits zero deltas.
	mut p_bad_pre := new_streaming_tool_parser()
	mut s_bp := 0
	mut e_bp := 0
	for d in p_bad_pre.feed('<tool_call>{"name":"foo", bad}</tool_call>') {
		if td := d.tool_call_delta {
			if td.is_start { s_bp++ }
			if td.is_end { e_bp++ }
		}
	}
	assert s_bp == 0 && e_bp == 0
	mut p_bad_close := new_streaming_tool_parser()
	mut s_bc := 0
	mut e_bc := 0
	for d in p_bad_close.feed('<tool_call>{"name":"foo","arguments":{"a": bad}</tool_call>') {
		if td := d.tool_call_delta {
			if td.is_start { s_bc++ }
			if td.is_end { e_bc++ }
		}
	}
	assert s_bc == 1 && e_bc == 1

	// #23c: Truncated Mistral v15 [ARGS] unparseable JSON on EOF must NOT emit a fabricated closed is_end: true.
	mut p_mtrunc := new_streaming_tool_parser()
	mut s_mt := 0
	mut e_mt := 0
	mut tc_mt := 0
	for d in p_mtrunc.feed('[TOOL_CALLS]foo[ARGS]{"a":') {
		if td := d.tool_call_delta {
			if td.is_start { s_mt++ }
			if td.is_end { e_mt++ }
		}
		if _ := d.tool_call { tc_mt++ }
	}
	for d in p_mtrunc.flush() {
		if td := d.tool_call_delta {
			if td.is_start { s_mt++ }
			if td.is_end { e_mt++ }
		}
		if _ := d.tool_call { tc_mt++ }
	}
	assert s_mt == 1 && e_mt == 0 && tc_mt == 0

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

fn test_parser_json_scan_and_schema_ref_helpers() {
	assert skip_ws_idx('  \t x', 0) == 4
	assert scan_json_string_end('"ab\\"c"x', 0) == 7
	vend, vok := skip_json_value_end('{"a":[1,2]}x', 0, 12)
	assert vok && vend == 11
	mut sb := strings.new_builder(32)
	wend, wok := write_ordered_json_value('{"b": 2, "a": 1}', 0, mut sb)
	assert wok && wend == 16 && sb.str() == '{"b":2,"a":1}'
	doc := json2.decode[json2.Any]('{"\$defs":{"item":{"type":"string"}}}') or { panic(err) }
	resolved := resolve_schema_ref(doc.as_map(), '#/\$defs/item') or { panic('missing ref') }
	assert (resolved['type'] or { json2.Any('') }).str() == 'string'
}

fn test_unrecognized_structured_tool_call_suppressed_while_prose_preserved() {
	closed_cases := [
		'before <tool_call>{"cmd":"secret"}</tool_call> after',
		'before <tool_call>{"a":1}</tool_call> after',
		'before <tool_call>{"name":"","arguments":{"x":1}}</tool_call> after',
		'before <tool_call>[{"cmd":"secret"}]</tool_call> after',
		'before <tool_call>[1, {"cmd":"secret"}]</tool_call> after',
		'before <tool_call>[true, {"cmd":"secret"}]</tool_call> after',
		'before <tool_call>[null, {"cmd":"secret"}]</tool_call> after',
		'before <tool_call>[-1, {"cmd":"secret"}]</tool_call> after',
		'before <tool_call>```json\n{"cmd":"secret"}\n```</tool_call> after',
		'before <tool_call>``` json\n{"cmd":"secret"}\n```</tool_call> after',
		'before <tool_call>```json {"cmd":"secret"}```</tool_call> after',
		'before <tool_call>``` json {"cmd":"secret"}```</tool_call> after',
		'before <tool_call>``` {"cmd":"secret"}```</tool_call> after',
		'before <tool_call>```json\r{"cmd":"secret"}\r```</tool_call> after',
		'before <tool_call>```json\r"cmd":"secret"\r```</tool_call> after',
		'before <tool_call>\xef\xbb\xbf{"cmd":"secret"}</tool_call> after',
		'before <tool_call>\v\f\xc2\xa0{"cmd":"secret"}</tool_call> after',
	]
	unclosed_cases := [
		'before <tool_call>{"cmd":"secret"}',
		'before <tool_call>[{"cmd":"secret"}',
		'before <tool_call>[1, {"cmd":"secret"}',
	]
	for raw in closed_cases {
		mut p := new_streaming_tool_parser()
		mut content := ''
		mut calls := 0
		mut starts := 0
		mut ends := 0
		for i := 0; i < raw.len; i += 3 {
			end := if i + 3 < raw.len { i + 3 } else { raw.len }
			for d in p.feed(raw[i..end]) {
				content += d.content
				if _ := d.tool_call {
					calls++
				}
				if td := d.tool_call_delta {
					if td.is_start {
						starts++
					}
					if td.is_end {
						ends++
					}
				}
			}
		}
		for d in p.flush() {
			content += d.content
			if _ := d.tool_call {
				calls++
			}
			if td := d.tool_call_delta {
				if td.is_start {
					starts++
				}
				if td.is_end {
					ends++
				}
			}
		}
		assert calls == 0, 'unrecognized payload must not execute: ${raw}'
		assert starts == 0 && ends == 0, 'nameless payload emitted deltas for ${raw}: ${starts}/${ends}'
		assert content == 'before  after', 'expected exact stripped output for ${raw}, got "${content}"'
	}
	for raw in unclosed_cases {
		mut p := new_streaming_tool_parser()
		mut content := ''
		mut calls := 0
		mut starts := 0
		mut ends := 0
		for i := 0; i < raw.len; i += 3 {
			end := if i + 3 < raw.len { i + 3 } else { raw.len }
			for d in p.feed(raw[i..end]) {
				content += d.content
				if _ := d.tool_call {
					calls++
				}
				if td := d.tool_call_delta {
					if td.is_start {
						starts++
					}
					if td.is_end {
						ends++
					}
				}
			}
		}
		for d in p.flush() {
			content += d.content
			if _ := d.tool_call {
				calls++
			}
			if td := d.tool_call_delta {
				if td.is_start {
					starts++
				}
				if td.is_end {
					ends++
				}
			}
		}
		assert calls == 0 && starts == 0 && ends == 0
		assert content == 'before ', 'expected exact unclosed stripped output for ${raw}, got "${content}"'
	}

	// Trailing content after a closed unrecognized JSON payload still streams normally.
	mut p_tail := new_streaming_tool_parser()
	mut c_tail := ''
	for d in p_tail.feed('pre <tool_call>{"cmd":"secret"}</tool_call> post') {
		c_tail += d.content
	}
	for d in p_tail.flush() {
		c_tail += d.content
	}
	assert c_tail == 'pre  post'

	// Legitimate prose and bracketed placeholder mentions remain intact.
	mut p_prose := new_streaming_tool_parser()
	mut c_prose := ''
	for d in p_prose.feed('Use <tool_call> for tool syntax and <tool_call>[note]</tool_call> as label.') {
		c_prose += d.content
	}
	for d in p_prose.flush() {
		c_prose += d.content
	}
	assert c_prose == 'Use <tool_call> for tool syntax and <tool_call>[note]</tool_call> as label.'

	// Split bracketed prose across chunk boundaries does not get dropped.
	mut p_split_prose := new_streaming_tool_parser()
	mut c_split_prose := ''
	for ch in ['See <tool_call>[', 'note]</tool_call> ok'] {
		for d in p_split_prose.feed(ch) {
			c_split_prose += d.content
		}
	}
	for d in p_split_prose.flush() {
		c_split_prose += d.content
	}
	assert c_split_prose == 'See <tool_call>[note]</tool_call> ok'

	// Direct structured-payload helper checks (incl. BOM, CR-only, single-line fence, post-fence fragment).
	assert looks_like_structured_tool_payload('{"cmd":"secret"}')
	assert looks_like_structured_tool_payload('[1, {"x":1}]')
	assert looks_like_structured_tool_payload('```json\n{"function":"x"}\n```')
	assert looks_like_structured_tool_payload('```json {"cmd":"secret"}```')
	assert looks_like_structured_tool_payload('``` json\n{"cmd":"secret"}\n```')
	assert looks_like_structured_tool_payload('``` json {"cmd":"secret"}```')
	assert strip_tool_code_fence_variants('```{"a":1}```') == '{"a":1}'
	assert looks_like_structured_tool_payload('```json\r"cmd":"secret"\r```')
	assert looks_like_structured_tool_payload('\xef\xbb\xbf\v\f{"a":1}')
	assert trim_left_tool_ws('\xef\xbb') == '\xef\xbb'
	assert trim_left_tool_ws('\xc2') == '\xc2'
	assert trim_left_tool_ws('\xef\xbb\xbf\xc2\xa0ok') == 'ok'
	assert looks_like_structured_tool_payload('prefix "arguments": {}')
	assert looks_like_structured_tool_payload('{"a":1}')
	assert looks_like_structured_tool_payload('{}')
	assert !looks_like_structured_tool_payload('{not valid json')
	assert !looks_like_structured_tool_payload('[not valid')
	assert !looks_like_structured_tool_payload('plain English note')
	assert !looks_like_structured_tool_payload('   ')

	// has_tools == false leaves literal `<tool_call>{"cmd":"secret"}</tool_call>` untouched as prose.
	mut p_no_tools := StreamParser{
		has_tools: false
	}
	mut c_no_tools := ''
	for d in p_no_tools.feed('<tool_call>{"cmd":"secret"}</tool_call>') {
		c_no_tools += d.content
	}
	for d in p_no_tools.flush() {
		c_no_tools += d.content
	}
	assert c_no_tools == '<tool_call>{"cmd":"secret"}</tool_call>'

	// Empty and whitespace-only closed/unclosed `<tool_call>` emit zero content deltas.
	for empty_tc in ['<tool_call></tool_call>', '<tool_call>   </tool_call>', '<tool_call>   '] {
		mut p_empty := new_streaming_tool_parser()
		mut empty_deltas := p_empty.feed(empty_tc)
		empty_deltas << p_empty.flush()
		assert empty_deltas.len == 0, 'empty tool_call must emit zero deltas: ${empty_tc}'
	}

	// EOF branch with in_tool=true and has_tools=false preserves raw payload instead of suppressing.
	mut p_nt_eof := StreamParser{
		in_tool:   true
		has_tools: false
		buf:       '{"cmd":"secret"}'
	}
	nt_eof_deltas := p_nt_eof.flush()
	assert nt_eof_deltas.len == 1 && nt_eof_deltas[0].content == '{"cmd":"secret"}'
}

fn test_stream_parser_xml_ordered_args_preserves_arg_order() {
	mut p := new_streaming_tool_parser()
	raw := '<tool_call><function=deploy><parameter=zebra>last</parameter><parameter=alpha>first</parameter><parameter=middle>mid</parameter></function></tool_call>'
	mut deltas := p.feed(raw)
	deltas << p.flush()
	mut found := false
	for d in deltas {
		if tc := d.tool_call {
			found = true
			assert tc.name == 'deploy'
			assert tc.args.keys() == ['zebra', 'alpha', 'middle']
			assert tc.args['zebra'] == 'last'
			assert tc.args['alpha'] == 'first'
			assert tc.args['middle'] == 'mid'
		}
	}
	assert found

	// Empty arg_order fallback preserves populated args unchanged.
	p_empty_order := StreamParser{
		args:      {
			'k': 'v'
		}
		arg_order: []string{}
	}
	assert p_empty_order.ordered_args() == {
		'k': 'v'
	}

	// Explicit arg_order overrides map insertion order (kills stream_parser.v:63 == -> !=).
	p_reordered := StreamParser{
		args:      {
			'alpha': '1'
			'zebra': '2'
		}
		arg_order: ['zebra', 'alpha']
	}
	assert p_reordered.ordered_args().keys() == ['zebra', 'alpha']

	// Leading '\n' exits inline code so a following <think>...</think> parses as reasoning.
	mut p_inl := new_streaming_tool_parser()
	mut inl_deltas := p_inl.feed('`code')
	inl_deltas << p_inl.feed('\n<think>t</think>ok')
	inl_deltas << p_inl.flush()
	mut inl_content := ''
	mut inl_reasoning := ''
	for d in inl_deltas {
		inl_content += d.content
		inl_reasoning += d.reasoning
	}
	assert inl_content == '`code\nok', 'got content=${inl_content}'
	assert inl_reasoning == 't', 'got reasoning=${inl_reasoning}'
}
