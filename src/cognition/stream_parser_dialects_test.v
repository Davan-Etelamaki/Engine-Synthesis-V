// Scope: Streaming tool-parser dialect tests for Mistral v15, legacy/non-string deltas, and regressions.
// Targets: single/parallel Mistral v15 calls, EOF balanced fallback, watermark/header cap, and think deduplication.
// Invariants: zero raw marker leakage, bounded header buffers, and UTF-16 surrogate/empty-arg parity.
module cognition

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

	// 7. Malformed [TOOL_CALLS] without [ARGS] or non-JSON args fails closed:
	// no fabricated call AND no raw marker text leaked into content.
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
	assert bad_c == ''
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
	assert bad_args_c == ''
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

	// Positive control: header exceeding 2048 bytes without [ARGS] is suppressed (no raw leak).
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
	assert over_content == ''
}

fn test_mistral_v15_malformed_marker_leak_loop_regression() {
	// Verbatim owner-esque regression: repeated malformed [TOOL_CALLS] markers with no
	// [CALL_ID]/[ARGS], then a well-formed call. Must not leak raw markers/content,
	// must not fabricate calls from malformed headers, and must resync to the valid call.
	malformed := '[TOOL_CALLS]bash call_chatcmpl-119_0? Should proper tool name functions.bash. I\'ll call.' +
		'[TOOL_CALLS]basher... I\'ll use multi_tool parallel with three bash calls.' +
		'[TOOL_CALLS]basher... I\'ll properly call multi_tool.[TOOL_CALLS]basher... I need avoid weird text.' +
		'[TOOL_CALLS]basher... No more.[TOOL_CALLS]basher... Stop.[TOOL_CALLS]basher... Done.'
	valid := '[TOOL_CALLS]get_weather[CALL_ID]call_ok[ARGS]{"city":"Paris"}'
	for stream_mode in [true, false] {
		for chunk_sz in [1, 7, malformed.len + valid.len] {
			msg := malformed + valid
			mut p := StreamParser{
				has_tools:          true
				stream_tool_deltas: stream_mode
			}
			mut content := ''
			mut calls := []ParsedToolCall{}
			mut starts := 0
			mut ends := 0
			for off := 0; off < msg.len; off += chunk_sz {
				end := if off + chunk_sz < msg.len { off + chunk_sz } else { msg.len }
				for d in p.feed(msg[off..end]) {
					content += d.content
					if tc := d.tool_call {
						calls << tc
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
				if tc := d.tool_call {
					calls << tc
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
			assert !content.contains('[TOOL_CALLS]'), 'stream=${stream_mode} chunk=${chunk_sz} leaked raw marker content="${content}"'
			assert content.trim_space() == '', 'stream=${stream_mode} chunk=${chunk_sz} leaked malformed content="${content}"'
			assert calls.len == 1, 'stream=${stream_mode} chunk=${chunk_sz} calls=${calls.len}'
			assert calls[0].name == 'get_weather' && calls[0].args['city'] == 'Paris'
			if stream_mode {
				assert starts == 1 && ends == 1, 'stream=${stream_mode} chunk=${chunk_sz} starts=${starts} ends=${ends}'
			} else {
				assert starts == 0 && ends == 0
			}
		}
	}
	// Unbounded repeated malformed markers: bounded output, zero calls, zero leaks.
	mut loop_raw := ''
	for i in 0 .. 2000 {
		loop_raw += '[TOOL_CALLS]basher... I\'ll call ${i}.'
	}
	mut p_loop := StreamParser{
		has_tools:          true
		stream_tool_deltas: true
	}
	mut loop_content := ''
	mut loop_calls := 0
	for off := 0; off < loop_raw.len; off += 97 {
		end := if off + 97 < loop_raw.len { off + 97 } else { loop_raw.len }
		for d in p_loop.feed(loop_raw[off..end]) {
			loop_content += d.content
			if _ := d.tool_call {
				loop_calls++
			}
		}
	}
	for d in p_loop.flush() {
		loop_content += d.content
		if _ := d.tool_call {
			loop_calls++
		}
	}
	assert loop_calls == 0
	assert loop_content.trim_space() == ''
	assert !loop_content.contains('[TOOL_CALLS]')

	// Server step-guard layer (independent of parser suppression) must also detect the
	// runaway malformed marker storm, while allowing valid parallel [ARGS] calls.
	mut og := OutputLoopGuard{}
	assert og.push_text_and_check(loop_raw)
	assert og.last_cause == 'malformed_tool_call_marker_storm'
	mut og_valid := OutputLoopGuard{}
	valid_parallel := '[TOOL_CALLS]get_weather[CALL_ID]c1[ARGS]{"city":"Paris"}' +
		'[TOOL_CALLS]get_time[CALL_ID]c2[ARGS]{"tz":"UTC"}' +
		'[TOOL_CALLS]get_news[CALL_ID]c3[ARGS]{"topic":"tech"}' +
		'[TOOL_CALLS]get_quote[CALL_ID]c4[ARGS]{"symbol":"ACME"}'
	assert !og_valid.push_text_and_check(valid_parallel)

	// 4 legacy `[TOOL_CALLS][{...}]` arrays have no [ARGS]: valid, must not be aborted by
	// the malformed-marker storm guard and must all parse through the streaming parser.
	legacy_parallel := '[TOOL_CALLS][{"name":"ping","arguments":{"host":"alpha-host-one"}}]' +
		'[TOOL_CALLS][{"name":"ping","arguments":{"host":"bravo-host-two"}}]' +
		'[TOOL_CALLS][{"name":"ping","arguments":{"host":"charlie-host-three"}}]' +
		'[TOOL_CALLS][{"name":"ping","arguments":{"host":"delta-host-four"}}]'
	mut og_legacy := OutputLoopGuard{}
	assert !og_legacy.push_text_and_check(legacy_parallel)
	mut p_legacy := new_streaming_tool_parser()
	mut legacy_calls := []ParsedToolCall{}
	mut legacy_content := ''
	for d in p_legacy.feed(legacy_parallel) {
		legacy_content += d.content
		if tc := d.tool_call {
			legacy_calls << tc
		}
	}
	for d in p_legacy.flush() {
		legacy_content += d.content
		if tc := d.tool_call {
			legacy_calls << tc
		}
	}
	assert legacy_calls.len == 4, 'legacy_calls=${legacy_calls.len}'
	assert legacy_calls[0].args['host'] == 'alpha-host-one'
	assert legacy_calls[1].args['host'] == 'bravo-host-two'
	assert legacy_calls[2].args['host'] == 'charlie-host-three'
	assert legacy_calls[3].args['host'] == 'delta-host-four'
	assert legacy_content == ''

	// 2. EOF state leak: non-JSON args must not leave tool state stuck after flush;
	// resync to a following marker while streaming, and clean EOF suppression otherwise.
	mut p_bad_then_good := new_streaming_tool_parser()
	mut btg_content := ''
	mut btg_calls := []ParsedToolCall{}
	for d in p_bad_then_good.feed('[TOOL_CALLS]get_weather[ARGS]not-json') {
		btg_content += d.content
		if tc := d.tool_call {
			btg_calls << tc
		}
	}
	assert btg_content == '' && btg_calls.len == 0
	assert p_bad_then_good.in_tool && p_bad_then_good.mistral_v15_tool
	for d in p_bad_then_good.feed('[TOOL_CALLS]get_time[ARGS]{"tz":"UTC"}') {
		btg_content += d.content
		if tc := d.tool_call {
			btg_calls << tc
		}
	}
	for d in p_bad_then_good.flush() {
		btg_content += d.content
		if tc := d.tool_call {
			btg_calls << tc
		}
	}
	assert btg_content == ''
	assert btg_calls.len == 1 && btg_calls[0].name == 'get_time' && btg_calls[0].args['tz'] == 'UTC'
	assert !p_bad_then_good.in_tool && !p_bad_then_good.mistral_v15_tool

	mut p_eof_bad_args := StreamParser{
		has_tools:          true
		stream_tool_deltas: true
		in_tool:            true
		mistral_v15_tool:   true
		tool_name:          'get_weather'
		buf:                'not-json'
	}
	mut eof_bad_content := ''
	mut eof_bad_calls := 0
	for d in p_eof_bad_args.flush() {
		eof_bad_content += d.content
		if _ := d.tool_call {
			eof_bad_calls++
		}
	}
	assert eof_bad_content == '' && eof_bad_calls == 0
	assert !p_eof_bad_args.in_tool && !p_eof_bad_args.mistral_v15_tool

	// 3. Whitespace-only header buffer is bounded and leaves clean state after flush.
	mut p_ws := new_streaming_tool_parser()
	mut ws_content := ''
	for d in p_ws.feed('[TOOL_CALLS]') {
		ws_content += d.content
	}
	for d in p_ws.feed(' '.repeat(4096)) {
		ws_content += d.content
	}
	assert p_ws.buf.len == 0, 'ws buf len=${p_ws.buf.len}'
	for d in p_ws.flush() {
		ws_content += d.content
	}
	assert ws_content == ''
	assert !p_ws.in_tool && !p_ws.mistral_v15_tool

	// 4. Partial [TOOL_CALLS]name[ARGS] at EOF must not fabricate an empty-args call.
	for partial in ['[TOOL_CALLS]get_weather[ARGS]', '[TOOL_CALLS]get_weather[ARGS]   '] {
		for stream_mode in [true, false] {
			mut p_partial := StreamParser{
				has_tools:          true
				stream_tool_deltas: stream_mode
			}
			mut partial_content := ''
			mut partial_calls := 0
			mut partial_deltas := 0
			for d in p_partial.feed(partial) {
				partial_content += d.content
				if _ := d.tool_call {
					partial_calls++
				}
				if _ := d.tool_call_delta {
					partial_deltas++
				}
			}
			for d in p_partial.flush() {
				partial_content += d.content
				if _ := d.tool_call {
					partial_calls++
				}
				if _ := d.tool_call_delta {
					partial_deltas++
				}
			}
			assert partial_content == '', 'partial leaked content="${partial_content}"'
			assert partial_calls == 0, 'partial fabricated call count=${partial_calls}'
			assert partial_deltas == 0, 'partial emitted deltas=${partial_deltas}'
			assert !p_partial.in_tool && !p_partial.mistral_v15_tool
		}
	}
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
	// EOF-truncated unparseable JSON must NOT emit a fabricated closed is_end: true or leak raw marker.
	mut pt_eof := new_streaming_tool_parser()
	mut td_eof := pt_eof.feed('[TOOL_CALLS]run_layer_ops[ARGS]{"ops":[{"op":"stack.update","id":"L')
	td_eof << pt_eof.flush()
	assert td_eof.filter(it.content.contains('[TOOL_CALLS]')).len == 0
	assert td_eof.filter((it.tool_call_delta or { ToolCallDelta{} }).is_start).len == 1
	assert td_eof.filter((it.tool_call_delta or { ToolCallDelta{} }).is_end).len == 0
	assert td_eof.filter(it.tool_call != none).len == 0
	// Mid-stream repetition-loop cap (non-EOF) still closes cleanly without leaking raw marker.
	mut pt_rep := new_streaming_tool_parser()
	mut td_rep := pt_rep.feed('[TOOL_CALLS]run_layer_ops[ARGS]{"ops":[' + '{"op":"stack.update","id":"L1","visible":false},'.repeat(4))
	td_rep << pt_rep.flush()
	assert td_rep.filter(it.content.contains('[TOOL_CALLS]')).len == 0
	assert td_rep.filter((it.tool_call_delta or { ToolCallDelta{} }).is_start).len == 1
	assert td_rep.filter((it.tool_call_delta or { ToolCallDelta{} }).is_end).len == 1
}

fn test_json_tool_call_deltas_args_before_name_and_stringified_args() {
	// 1. "arguments" preceding "name" must NOT emit empty is_start/is_end before ParsedToolCall.
	mut p1 := new_streaming_tool_parser()
	mut d1 := p1.feed('<tool_call>{"arguments":{"city":"Paris","days":3},"name":"get_weather"}</tool_call>')
	d1 << p1.flush()
	assert d1.filter((it.tool_call_delta or { ToolCallDelta{} }).is_start).len == 0
	assert d1.filter((it.tool_call_delta or { ToolCallDelta{} }).is_end).len == 0
	tcs1 := d1.filter(it.tool_call != none).map(it.tool_call or { ParsedToolCall{} })
	assert tcs1.len == 1
	assert tcs1[0].name == 'get_weather'
	assert tcs1[0].args['city'] == 'Paris' && tcs1[0].args['days'] == '3'

	// 2. "arguments" as a JSON-encoded string must NOT emit empty is_start/is_end before ParsedToolCall.
	mut p2 := new_streaming_tool_parser()
	mut d2 := p2.feed('<tool_call>{"name":"get_weather","arguments":"{\\"city\\":\\"Tokyo\\",\\"unit\\":\\"c\\"}"}</tool_call>')
	d2 << p2.flush()
	assert d2.filter((it.tool_call_delta or { ToolCallDelta{} }).is_start).len == 0
	assert d2.filter((it.tool_call_delta or { ToolCallDelta{} }).is_end).len == 0
	tcs2 := d2.filter(it.tool_call != none).map(it.tool_call or { ParsedToolCall{} })
	assert tcs2.len == 1
	assert tcs2[0].name == 'get_weather'
	assert tcs2[0].args['city'] == 'Tokyo' && tcs2[0].args['unit'] == 'c'

	// 3. Second call after a non-streamed call gets monotonic tool_call_index == 1.
	mut p3 := new_streaming_tool_parser()
	mut d3 := p3.feed('<tool_call>{"arguments":{"a":"1"},"name":"first"}</tool_call><tool_call>{"name":"second","arguments":{"b":"2"}}</tool_call>')
	d3 << p3.flush()
	starts3 := d3.filter((it.tool_call_delta or { ToolCallDelta{} }).is_start)
	assert starts3.len == 1
	assert (starts3[0].tool_call_delta or { ToolCallDelta{} }).index == 1
	assert (starts3[0].tool_call_delta or { ToolCallDelta{} }).name == 'second'
}

fn test_mistral_v15_call_id_preservation_and_validation() {
	// Valid 9-char alphanumeric [CALL_ID] preserved on ToolCallDelta (start/arg/end) and ParsedToolCall.
	mut p := new_streaming_tool_parser()
	mut ds := p.feed('[TOOL_CALLS]get_weather[CALL_ID]AbCd12345[ARGS]{"city":"Oslo"}')
	ds << p.flush()
	mut seen_start := false
	mut seen_arg := false
	mut seen_end := false
	mut seen_tc := false
	for d in ds {
		if td := d.tool_call_delta {
			assert td.id == 'AbCd12345', 'expected preserved call_id on delta, got "${td.id}"'
			if td.is_start { seen_start = true }
			if td.arg_key == 'city' { seen_arg = true }
			if td.is_end { seen_end = true }
		}
		if tc := d.tool_call {
			assert tc.id == 'AbCd12345'
			assert tc.name == 'get_weather'
			assert tc.args['city'] == 'Oslo'
			seen_tc = true
		}
	}
	assert seen_start && seen_arg && seen_end && seen_tc

	// Invalid [CALL_ID] (wrong length or non-alnum) must not leak into id field.
	for bad_id in ['short', '1234567890', 'AbCd_2345'] {
		mut pb := new_streaming_tool_parser()
		mut db := pb.feed('[TOOL_CALLS]ping[CALL_ID]${bad_id}[ARGS]{"x":1}')
		db << pb.flush()
		for d in db {
			if td := d.tool_call_delta {
				assert td.id == ''
			}
			if tc := d.tool_call {
				assert tc.id == ''
			}
		}
	}
}
