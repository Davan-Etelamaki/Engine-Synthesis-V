// Scope: Deterministic chunk-boundary and protocol fuzz test for StreamParser.
// Targets: [THINK]/<think> tags, Tekken v15 [TOOL_CALLS]...[CALL_ID]...[ARGS]{...}, nested JSON,
//          escaped quotes, embedded } and [TOOL_CALLS], parallel calls, truncated EOF, and 4x loops.
// Invariants: balanced tool_call_delta start/end, zero raw [TOOL_CALLS] leak on started calls,
//             valid JSON tool_call args via json2.decode, and no duplicate tool_call emissions.
module cognition

import json2
import strings

struct SplitMix64 {
mut:
	state u64
}

fn new_splitmix64(seed u64) SplitMix64 {
	return SplitMix64{
		state: seed
	}
}

fn (mut rng SplitMix64) next_u64() u64 {
	rng.state += u64(0x9e3779b97f4a7c15)
	mut z := rng.state
	z = (z ^ (z >> 30)) * u64(0xbf58476d1ce4e5b9)
	z = (z ^ (z >> 27)) * u64(0x94d049bb133111eb)
	return z ^ (z >> 31)
}

fn (mut rng SplitMix64) next_int(bound int) int {
	if bound <= 1 {
		return 0
	}
	return int(rng.next_u64() % u64(bound))
}

fn (mut rng SplitMix64) next_bool() bool {
	return (rng.next_u64() & u64(1)) == u64(1)
}

const fuzz_tool_names = ['read_file', 'write_file', 'run_layer_ops', 'search_code', 'get_status',
	'apply_patch']
const fuzz_arg_keys = ['path', 'query', 'payload', 'note', 'mode', 'id', 'ops']
const fuzz_prose_snippets = ['Sure, ', 'Working on it. ', 'Done.\n', 'Result ready ', 'Checking: ',
	'ok ']
const fuzz_think_snippets = ['analyzing input', 'plan step 1 -> step 2',
	'consider [note] and <tag> inside', 'verify edge case } and {']
const fuzz_loop_patterns = [
	'{"op":"stack.update","id":"L1","visible":false},',
	'abcdefghijklmnop0123456789ABCDEF',
	'repeat_chunk_alpha_beta_gamma_01',
]

struct FuzzCase {
	stream         string
	has_truncated  bool
	has_rep_loop   bool
	expected_calls int
	call_names     []string
}

fn fuzz_json_string(mut rng SplitMix64, depth int) string {
	match rng.next_int(7) {
		0 {
			return '"simple_${rng.next_int(999)}"'
		}
		1 {
			return '"with \\"escaped\\" quotes_${rng.next_int(99)}"'
		}
		2 {
			return '"brace } and { inside string"'
		}
		3 {
			return '"literal [TOOL_CALLS]fake[ARGS]{} marker"'
		}
		4 {
			return '"line1\\nline2\\t${depth}"'
		}
		5 {
			return '""'
		}
		else {
			return '"id_L${rng.next_int(50)}_ok"'
		}
	}
}

fn fuzz_json_value(mut rng SplitMix64, depth int) string {
	if depth >= 3 {
		match rng.next_int(5) {
			0 { return fuzz_json_string(mut rng, depth) }
			1 { return '${rng.next_int(1000) - 250}' }
			2 { return if rng.next_bool() { 'true' } else { 'false' } }
			3 { return 'null' }
			else { return '{}' }
		}
	}
	match rng.next_int(7) {
		0 {
			return fuzz_json_string(mut rng, depth)
		}
		1 {
			return '${rng.next_int(1000)}'
		}
		2 {
			return if rng.next_bool() { 'true' } else { 'false' }
		}
		3 {
			return fuzz_json_object(mut rng, depth + 1, rng.next_int(3))
		}
		4 {
			count := rng.next_int(3)
			mut elems := []string{cap: count}
			for _ in 0 .. count {
				elems << fuzz_json_value(mut rng, depth + 1)
			}
			return '[' + elems.join(',') + ']'
		}
		5 {
			return 'null'
		}
		else {
			return '{}'
		}
	}
}

fn fuzz_json_object(mut rng SplitMix64, depth int, field_count int) string {
	if field_count <= 0 {
		return '{}'
	}
	mut pairs := []string{cap: field_count}
	mut used := map[string]bool{}
	for _ in 0 .. field_count {
		mut k := fuzz_arg_keys[rng.next_int(fuzz_arg_keys.len)]
		if used[k] {
			k = '${k}_${rng.next_int(99)}'
		}
		used[k] = true
		v := fuzz_json_value(mut rng, depth)
		pairs << '"${k}":${v}'
	}
	return '{' + pairs.join(',') + '}'
}

fn build_v15_call(mut rng SplitMix64, name string) (string, string) {
	mut sb := strings.new_builder(128)
	sb.write_string('[TOOL_CALLS]')
	sb.write_string(name)
	if rng.next_int(5) != 0 {
		sb.write_string('[CALL_ID]cid_${rng.next_int(99999)}')
	}
	sb.write_string('[ARGS]')
	args_json := match rng.next_int(4) {
		0 { '{}' }
		else { fuzz_json_object(mut rng, 0, 1 + rng.next_int(4)) }
	}
	sb.write_string(args_json)
	return sb.str(), args_json
}

fn build_think_block(mut rng SplitMix64) string {
	body := fuzz_think_snippets[rng.next_int(fuzz_think_snippets.len)]
	if rng.next_bool() {
		return '[THINK]${body}[/THINK]\n'
	}
	return '<think>${body}</think>\n'
}

fn build_fuzz_case(mut rng SplitMix64, case_idx int) FuzzCase {
	mut sb := strings.new_builder(256)
	mut call_names := []string{}
	mut expected_calls := 0
	mut has_truncated := false
	mut has_rep_loop := false

	// Optional leading think block or prose.
	if rng.next_int(3) != 0 {
		sb.write_string(build_think_block(mut rng))
	}
	if rng.next_bool() {
		sb.write_string(fuzz_prose_snippets[rng.next_int(fuzz_prose_snippets.len)])
	}

	mode := case_idx % 8
	match mode {
		0 {
			// Single valid Tekken v15 tool call with optional trailing prose.
			name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			raw, _ := build_v15_call(mut rng, name)
			sb.write_string(raw)
			call_names << name
			expected_calls = 1
			if rng.next_bool() {
				sb.write_string('\n')
				sb.write_string(fuzz_prose_snippets[rng.next_int(fuzz_prose_snippets.len)])
			}
		}
		1 {
			// Empty args `{}` call possibly wrapped with think blocks.
			name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			sb.write_string('[TOOL_CALLS]${name}[CALL_ID]empty_${case_idx}[ARGS]{}')
			call_names << name
			expected_calls = 1
			if rng.next_bool() {
				sb.write_string(build_think_block(mut rng))
			}
		}
		2 {
			// Sequential / parallel tool calls (2..4 calls).
			n := 2 + rng.next_int(3)
			for i in 0 .. n {
				name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
				raw, _ := build_v15_call(mut rng, name)
				sb.write_string(raw)
				call_names << name
				expected_calls++
				if i + 1 < n && rng.next_int(3) == 0 {
					sb.write_string(' ')
				}
			}
		}
		3 {
			// Truncated EOF mid-JSON after [ARGS]{...
			name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			raw, _ := build_v15_call(mut rng, name)
			args_pos := raw.index('[ARGS]{') or { raw.len - 1 }
			min_cut := args_pos + 7
			cut := if min_cut < raw.len {
				min_cut + rng.next_int(raw.len - min_cut)
			} else {
				raw.len
			}
			sb.write_string(raw[..cut])
			call_names << name
			has_truncated = true
		}
		4 {
			// Truncated EOF mid-tag inside [TOOL_CALLS], [CALL_ID], or [ARGS].
			name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			raw := '[TOOL_CALLS]${name}[CALL_ID]trunc_${case_idx}[ARGS]{"k":"v"}'
			cut := 1 + rng.next_int(raw.len - 2)
			sb.write_string(raw[..cut])
			call_names << name
			has_truncated = true
		}
		5 {
			// 4x exact repetition loop inside tool call arguments.
			name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			pat := fuzz_loop_patterns[rng.next_int(fuzz_loop_patterns.len)]
			sb.write_string('[TOOL_CALLS]${name}[CALL_ID]loop_${case_idx}[ARGS]{"ops":[')
			sb.write_string(pat.repeat(4))
			call_names << name
			has_rep_loop = true
		}
		6 {
			// Valid tool call followed by think block, prose, and another call (or truncated call).
			name1 := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			raw1, _ := build_v15_call(mut rng, name1)
			sb.write_string(raw1)
			call_names << name1
			expected_calls = 1
			sb.write_string(build_think_block(mut rng))
			name2 := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			raw2, _ := build_v15_call(mut rng, name2)
			if rng.next_bool() {
				cut := 6 + rng.next_int(raw2.len - 6)
				sb.write_string(raw2[..cut])
				has_truncated = true
			} else {
				sb.write_string(raw2)
				expected_calls++
			}
			call_names << name2
		}
		else {
			// Think block with embedded [TOOL_CALLS] / <think> followed by tool call with nested strings.
			sb.write_string('[THINK]considering [TOOL_CALLS]ignored[ARGS]{}[/THINK]\n')
			name := fuzz_tool_names[rng.next_int(fuzz_tool_names.len)]
			nested := '{"outer":{"inner":"quote \\"and\\" } and [TOOL_CALLS]x[ARGS]{}"},"arr":[1,{"k":"v"}]}'
			sb.write_string('[TOOL_CALLS]${name}[CALL_ID]nest_${case_idx}[ARGS]${nested}')
			call_names << name
			expected_calls = 1
		}
	}

	return FuzzCase{
		stream:         sb.str()
		has_truncated:  has_truncated
		has_rep_loop:   has_rep_loop
		expected_calls: expected_calls
		call_names:     call_names
	}
}

fn check_stream_invariants(seed u64, case_idx int, chunk_sz int, fc FuzzCase) {
	ctx := '[seed=${seed} case=${case_idx} chunk=${chunk_sz}]'
	mut p := new_streaming_tool_parser()
	mut deltas := []StreamDelta{}
	for off := 0; off < fc.stream.len; off += chunk_sz {
		end := if off + chunk_sz < fc.stream.len { off + chunk_sz } else { fc.stream.len }
		deltas << p.feed(fc.stream[off..end])
	}
	deltas << p.flush()

	mut starts := 0
	mut ends := 0
	mut start_names := map[int]string{}
	mut ended_indices := map[int]bool{}
	mut active_depth := 0
	mut content_sb := strings.new_builder(64)
	mut tool_calls := []ParsedToolCall{}
	mut last_end_idx := -1
	mut tc_after_end_count := map[int]int{}

	for d in deltas {
		if d.content.len > 0 {
			content_sb.write_string(d.content)
		}
		if tcd := d.tool_call_delta {
			if tcd.is_start {
				starts++
				active_depth++
				start_names[tcd.index] = tcd.name
			}
			if tcd.is_end {
				ends++
				active_depth--
				assert active_depth >= 0, '${ctx} tool_call_delta is_end before is_start (index=${tcd.index} name=${tcd.name})'
				assert !ended_indices[tcd.index], '${ctx} duplicate tool_call_delta is_end for index=${tcd.index}'
				ended_indices[tcd.index] = true
				last_end_idx = tcd.index
			}
		}
		if tc := d.tool_call {
			tool_calls << tc
			if last_end_idx >= 0 {
				tc_after_end_count[last_end_idx] = tc_after_end_count[last_end_idx] + 1
				assert tc_after_end_count[last_end_idx] == 1, '${ctx} duplicate tool_call emitted for delta index=${last_end_idx} name=${tc.name}'
			}
		}
	}

	content := content_sb.str()

	// 1. Balanced is_start == is_end on tool_call_delta for non-truncated streams;
	// on EOF-truncated streams, Mistral v15 intentionally suppresses fabricated is_end: true
	// for unparseable truncated JSON args (so at most 1 trailing call may remain open).
	if fc.has_truncated {
		assert starts >= ends && starts - ends <= 1, '${ctx} invalid truncated tool_call_delta balance: starts=${starts} ends=${ends} stream_len=${fc.stream.len}'
		assert active_depth == starts - ends, '${ctx} inconsistent truncated active tool_call_delta depth=${active_depth} (starts=${starts} ends=${ends})'
	} else {
		assert starts == ends, '${ctx} unbalanced tool_call_delta: starts=${starts} ends=${ends} stream_len=${fc.stream.len}'
		assert active_depth == 0, '${ctx} non-zero active tool_call_delta depth=${active_depth}'
	}

	// 2. Zero raw [TOOL_CALLS] leaked into content whenever is_start was emitted for that call.
	for _, sname in start_names {
		if sname.len > 0 {
			marker := '[TOOL_CALLS]' + sname + '[ARGS]'
			assert !content.contains(marker), '${ctx} leaked raw started call marker "${marker}" into content="${content}"'
		}
	}
	if starts > 0 && !fc.has_truncated {
		assert !content.contains('[TOOL_CALLS]'), '${ctx} leaked raw [TOOL_CALLS] into content="${content}"'
	}

	// 3. Every emitted ParsedToolCall encodes to valid JSON via json2.decode[json2.Any].
	for i, tc in tool_calls {
		assert tc.name.len > 0, '${ctx} empty tool_call name at i=${i}'
		encoded := normalize_tool_args_json(tc.args, '')
		_ := json2.decode[json2.Any](encoded) or {
			assert false, '${ctx} invalid JSON arguments for call "${tc.name}": err=${err} encoded=${encoded}'
			return
		}
	}

	// 4. tool_call count matches cleanly and never duplicates a completed tool_call_delta.
	assert tool_calls.len <= ends, '${ctx} tool_calls.len (${tool_calls.len}) > tool_call_delta is_end (${ends})'
	if !fc.has_truncated && !fc.has_rep_loop {
		assert tool_calls.len == fc.expected_calls, '${ctx} tool_call count mismatch: got=${tool_calls.len} expected=${fc.expected_calls} starts=${starts} ends=${ends}'
		assert ends == fc.expected_calls, '${ctx} delta end count mismatch: got=${ends} expected=${fc.expected_calls}'
	}
}

fn test_stream_parser_dst_fuzz_chunk_boundaries() {
	seeds := [
		u64(0x51a7f3c901234567),
		u64(0xdeadbeefcafebabe),
		u64(0x1337c0de99887766),
		u64(0xa5a5a5a55a5a5a5a),
		u64(0x0123456789abcdef),
		u64(0xfedcba9876543210),
	]
	cases_per_seed := 80
	mut total_streams := 0
	for seed in seeds {
		mut rng := new_splitmix64(seed)
		for case_idx in 0 .. cases_per_seed {
			fc := build_fuzz_case(mut rng, case_idx)
			chunk_sz := 1 + rng.next_int(17)
			check_stream_invariants(seed, case_idx, chunk_sz, fc)
			total_streams++
		}
	}
	assert total_streams == 480
}
