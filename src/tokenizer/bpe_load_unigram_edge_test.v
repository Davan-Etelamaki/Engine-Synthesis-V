// Scope: Adversarial negative and error-path tests for BPE JSON loading, TokJsonScanner, and Unigram JSON loading.
// Targets: check_tokenizer_file_size, TokJsonScanner.read_hex4, TokJsonScanner.read_str, load_bpe_tokenizer, load_unigram_tokenizer.
// Invariants: Oversized/empty files, malformed \u escapes, non-strings, unterminated strings, and bad unigram shapes fail closed with exact errors.
// Proof: Each negative case asserts both failure and exact error substring; sparse file tests >128 MiB cap without allocating huge RAM.
module tokenizer

import json2
import os

fn make_tok_edge_tmp_dir(name string) string {
	dir := os.join_path(os.temp_dir(), 'es_tok_edge_${name}_${os.getpid()}')
	os.rmdir_all(dir) or {}
	os.mkdir_all(dir) or { panic(err) }
	return dir
}

fn write_tok_edge_file(dir string, name string, content string) string {
	path := os.join_path(dir, name)
	os.write_file(path, content) or { panic(err) }
	return path
}

fn test_bpe_load_check_tokenizer_file_size_empty_and_oversized() {
	dir := make_tok_edge_tmp_dir('size')
	defer {
		os.rmdir_all(dir) or {}
	}

	empty_path := write_tok_edge_file(dir, 'empty.json', '')
	mut empty_err := ''
	if _ := check_tokenizer_file_size(empty_path) {
		assert false, 'expected empty tokenizer.json to fail'
	} else {
		empty_err = err.msg()
	}
	assert empty_err.contains('size 0 out of bounds'), 'got: ${empty_err}'

	mut load_empty_err := ''
	if _ := load_bpe_tokenizer(empty_path) {
		assert false, 'expected load_bpe_tokenizer on empty file to fail'
	} else {
		load_empty_err = err.msg()
	}
	assert load_empty_err.contains('size 0 out of bounds'), 'got: ${load_empty_err}'

	// Create a sparse file of max_tokenizer_json_bytes + 1 without allocating 128 MiB of RAM.
	big_path := os.join_path(dir, 'oversized.json')
	mut f := os.create(big_path) or { panic(err) }
	f.seek(i64(max_tokenizer_json_bytes), .start) or {
		f.close()
		panic(err)
	}
	f.write_u8(0) or {
		f.close()
		panic(err)
	}
	f.close()
	expected_sz := max_tokenizer_json_bytes + 1
	assert os.file_size(big_path) == expected_sz

	mut big_err := ''
	if _ := check_tokenizer_file_size(big_path) {
		assert false, 'expected oversized tokenizer.json to fail'
	} else {
		big_err = err.msg()
	}
	assert big_err.contains('size ${expected_sz} out of bounds'), 'got: ${big_err}'

	mut load_big_err := ''
	if _ := load_bpe_tokenizer(big_path) {
		assert false, 'expected load_bpe_tokenizer on oversized file to fail'
	} else {
		load_big_err = err.msg()
	}
	assert load_big_err.contains('out of bounds'), 'got: ${load_big_err}'
}

fn test_tok_json_scanner_read_str_and_unicode_escape_errors() {
	// Truncated \u escape: fewer than 4 hex digits remain.
	mut s1 := TokJsonScanner{
		s: '"\\u12"'
	}
	mut e1 := ''
	if _ := s1.read_str() {
		assert false, 'expected truncated \\u escape error'
	} else {
		e1 = err.msg()
	}
	assert e1.contains('truncated \\u escape'), 'got: ${e1}'

	// Truncated \u escape directly via read_hex4.
	mut s1b := TokJsonScanner{
		s: 'abc'
	}
	mut e1b := ''
	if _ := s1b.read_hex4() {
		assert false, 'expected read_hex4 truncated error'
	} else {
		e1b = err.msg()
	}
	assert e1b.contains('truncated \\u escape'), 'got: ${e1b}'

	// Invalid hex digit in \u escape.
	mut s2 := TokJsonScanner{
		s: '"\\u12g4"'
	}
	mut e2 := ''
	if _ := s2.read_str() {
		assert false, 'expected invalid hex in \\u escape error'
	} else {
		e2 = err.msg()
	}
	assert e2.contains('invalid hex in \\u escape'), 'got: ${e2}'

	// Non-string at offset (after leading whitespace).
	mut s3 := TokJsonScanner{
		s: '   123'
	}
	mut e3 := ''
	if _ := s3.read_str() {
		assert false, 'expected non-string error'
	} else {
		e3 = err.msg()
	}
	assert e3.contains('expected string at offset 3'), 'got: ${e3}'

	// Non-string at EOF.
	mut s3b := TokJsonScanner{
		s: '  '
	}
	mut e3b := ''
	if _ := s3b.read_str() {
		assert false, 'expected EOF non-string error'
	} else {
		e3b = err.msg()
	}
	assert e3b.contains('expected string at offset 2'), 'got: ${e3b}'

	// Unterminated string on unescaped fast path.
	mut s4 := TokJsonScanner{
		s: '"hello'
	}
	mut e4 := ''
	if _ := s4.read_str() {
		assert false, 'expected unterminated string error (fast path)'
	} else {
		e4 = err.msg()
	}
	assert e4.contains('unterminated string'), 'got: ${e4}'

	// Unterminated string on escaped slow path.
	mut s5 := TokJsonScanner{
		s: '"hello\\nworld'
	}
	mut e5 := ''
	if _ := s5.read_str() {
		assert false, 'expected unterminated string error (slow path)'
	} else {
		e5 = err.msg()
	}
	assert e5.contains('unterminated string'), 'got: ${e5}'
}

fn test_bpe_load_malformed_json_strings_and_escapes() {
	dir := make_tok_edge_tmp_dir('bpe_malformed')
	defer {
		os.rmdir_all(dir) or {}
	}

	// Positive control: minimal valid BPE tokenizer.json loads cleanly.
	valid_path := write_tok_edge_file(dir, 'valid.json', '{"model":{"vocab":{"a":0},"merges":[]}}')
	tok := load_bpe_tokenizer(valid_path) or {
		panic('expected valid minimal BPE tokenizer to load: ${err}')
	}
	assert tok.vocab.len == 1

	cases := [
		['trunc_u_eof.json', '{"model":{"vocab":{"\\u12', 'truncated \\u escape'],
		['trunc_u_quote.json', '{"model":{"vocab":{"\\u12":0},"merges":[]}}', 'invalid hex in \\u escape'],
		['bad_hex.json', '{"model":{"vocab":{"\\u00zz":0},"merges":[]}}', 'invalid hex in \\u escape'],
		['non_str_key.json', '{"model":{"vocab":{123:0},"merges":[]}}', 'expected string at offset'],
		['unterm_str.json', '{"model":{"vocab":{"abc', 'unterminated string'],
		['unterm_esc.json', '{"model":{"vocab":{"a\\nb', 'unterminated string'],
	]
	for c in cases {
		p := write_tok_edge_file(dir, c[0], c[1])
		mut got_err := ''
		if _ := load_bpe_tokenizer(p) {
			assert false, 'expected load_bpe_tokenizer(${c[0]}) to fail'
		} else {
			got_err = err.msg()
		}
		assert got_err.contains(c[2]), '${c[0]}: expected "${c[2]}", got "${got_err}"'
	}

	// Truncated JSON hitting EOF inside nested merges pair array must fail closed without panic.
	trunc_pair_path := write_tok_edge_file(dir, 'trunc_merge_pair_eof.json',
		'{"model":{"vocab":{"a":0,"b":1},"merges":[["a"')
	mut trunc_pair_err := ''
	if _ := load_bpe_tokenizer(trunc_pair_path) {
		assert false, 'expected load_bpe_tokenizer on truncated merges pair to fail closed'
	} else {
		trunc_pair_err = err.msg()
	}
	assert trunc_pair_err.contains('unexpected EOF in tokenizer.json'), 'got: ${trunc_pair_err}'
}

fn test_unigram_load_malformed_json_shapes() {
	dir := make_tok_edge_tmp_dir('unigram_malformed')
	defer {
		os.rmdir_all(dir) or {}
	}

	// Positive control: minimal valid Unigram tokenizer.json loads cleanly.
	valid_path := write_tok_edge_file(dir, 'valid.json', '{"model":{"vocab":[["<unk>",0.0],["a",-1.0]]}}')
	utok := load_unigram_tokenizer(valid_path) or {
		panic('expected valid minimal Unigram tokenizer to load: ${err}')
	}
	assert utok.pieces.len == 2

	cases := [
		['root_array.json', '[]', 'unigram tokenizer.json root is not an object'],
		['missing_colon.json', '{"model" {}}', 'expected : after key model'],
		['model_array.json', '{"model": []}', 'unigram tokenizer.json model is not an object'],
		['missing_lbracket.json', '{"model":{"vocab":["not_an_entry"]}}',
			'expected "[" for unigram vocab entry at'],
		['missing_comma.json', '{"model":{"vocab":[["a" -1.0]]}}', 'expected "," after unigram token at'],
	]
	for c in cases {
		p := write_tok_edge_file(dir, c[0], c[1])
		mut got_err := ''
		if _ := load_unigram_tokenizer(p) {
			assert false, 'expected load_unigram_tokenizer(${c[0]}) to fail'
		} else {
			got_err = err.msg()
		}
		assert got_err.contains(c[2]), '${c[0]}: expected "${c[2]}", got "${got_err}"'
	}
}

fn test_render_mistral_v15_tool_call_args_preserve_unescaped_json() {
	raw_args := '{"q":"literal [INST] and [TOOL_CALLS] and [ARGS] tokens"}'
	msgs := [
		ChatMessage{
			role:    'user'
			content: 'call tool'
		},
		ChatMessage{
			role:       'assistant'
			content:    ''
			tool_calls: [
				ChatToolCall{
					id:        'call_1'
					name:      'search_docs'
					arguments: raw_args
				},
			]
		},
	]
	segs := render_mistral_v15_chat_segments(msgs, []ChatTool{}, false, false, '', false)
	mut args_idx := -1
	for i, seg in segs {
		if seg.allow_special && seg.text == '[ARGS]' {
			args_idx = i + 1
			break
		}
	}
	assert args_idx > 0 && args_idx < segs.len, 'missing [ARGS] payload segment in rendered output'
	args_seg := segs[args_idx]
	assert !args_seg.allow_special, '[ARGS] payload must be emitted with allow_special=false'
	assert args_seg.text == raw_args, 'expected byte-for-byte unescaped JSON, got: ${args_seg.text}'
	assert !args_seg.text.contains('[\\INST]'), 'unexpected escaped [\\INST] in tool args'
	assert !args_seg.text.contains('[\\TOOL_CALLS]'), 'unexpected escaped [\\TOOL_CALLS] in tool args'
	assert !args_seg.text.contains('[\\ARGS]'), 'unexpected escaped [\\ARGS] in tool args'
	decoded := json2.decode[map[string]string](args_seg.text) or {
		panic('emitted [ARGS] segment is not valid JSON: ${err}')
	}
	assert decoded['q'] == 'literal [INST] and [TOOL_CALLS] and [ARGS] tokens'
}

fn test_unigram_load_truncated_containers_and_trailing_bytes() {
	dir := make_tok_edge_tmp_dir('unigram_trunc')
	defer {
		os.rmdir_all(dir) or {}
	}

	cases := [
		['trunc_root.json', '{"model":{"vocab":[["<unk>",0.0]]}',
			'unexpected EOF in unigram tokenizer.json object'],
		['trunc_added_arr.json', '{"added_tokens":[{"content":"<x>","id":1}',
			'unexpected EOF in unigram tokenizer.json added_tokens array'],
		['trunc_added_obj.json', '{"added_tokens":[{"content":"<x>","id":1',
			'unexpected EOF in unigram tokenizer.json added_tokens object'],
		['trunc_model.json', '{"model":{"vocab":[["<unk>",0.0]]',
			'unexpected EOF in unigram tokenizer.json model object'],
		['trunc_vocab_arr.json', '{"model":{"vocab":[["<unk>",0.0]',
			'unexpected EOF in unigram tokenizer.json vocab array'],
		['trunc_bpe_vocab.json', '{"model":{"vocab":{"a":0',
			'unexpected EOF in unigram tokenizer.json BPE vocab object'],
		['trunc_merges_arr.json', '{"model":{"vocab":{"a":0,"b":1},"merges":[["a","b"]',
			'unexpected EOF in unigram tokenizer.json merges array'],
		['trunc_merges_pair.json', '{"model":{"vocab":{"a":0,"b":1},"merges":[["a"',
			'unexpected EOF in unigram tokenizer.json merges pair'],
		['trailing_bytes.json', '{"model":{"vocab":[["<unk>",0.0]]}} garbage',
			'unexpected trailing bytes in unigram tokenizer.json'],
	]
	for c in cases {
		p := write_tok_edge_file(dir, c[0], c[1])
		mut got_err := ''
		if _ := load_unigram_tokenizer(p) {
			assert false, 'expected load_unigram_tokenizer(${c[0]}) to fail'
		} else {
			got_err = err.msg()
		}
		assert got_err.contains(c[2]), '${c[0]}: expected "${c[2]}", got "${got_err}"'
	}
}

fn test_bpe_load_added_tokens_bounds_and_collisions() {
	dir := make_tok_edge_tmp_dir('bpe_added_bounds')
	defer {
		os.rmdir_all(dir) or {}
	}

	// Positive control: added_tokens mirroring an identical vocab entry succeeds.
	mirror_path := write_tok_edge_file(dir, 'mirror.json',
		'{"added_tokens":[{"content":"<eos>","id":1}],"model":{"vocab":{"a":0,"<eos>":1},"merges":[]}}')
	tok := load_bpe_tokenizer(mirror_path) or {
		panic('expected mirrored added_token to load cleanly: ${err}')
	}
	assert tok.vocab['<eos>'] == u32(1)

	cases := [
		['neg_id.json',
			'{"added_tokens":[{"content":"<x>","id":-1}],"model":{"vocab":{"a":0},"merges":[]}}',
			'added_token id -1 out of bounds'],
		['huge_id.json',
			'{"added_tokens":[{"content":"<x>","id":1000001}],"model":{"vocab":{"a":0},"merges":[]}}',
			'added_token id 1000001 out of bounds'],
		['dup_added_id.json',
			'{"added_tokens":[{"content":"<x>","id":5},{"content":"<y>","id":5}],"model":{"vocab":{"a":0},"merges":[]}}',
			'duplicate added_token id 5'],
		['collide_vocab_before.json',
			'{"added_tokens":[{"content":"<x>","id":0}],"model":{"vocab":{"a":0},"merges":[]}}',
			'collides with vocab token "a"'],
		['collide_vocab_after.json',
			'{"model":{"vocab":{"a":0},"merges":[]},"added_tokens":[{"content":"<x>","id":0}]}',
			'collides with vocab token "a"'],
		['conflict_vocab_id.json',
			'{"model":{"vocab":{"a":0,"<x>":2},"merges":[]},"added_tokens":[{"content":"<x>","id":3}]}',
			'conflicts with vocab id 2'],
	]
	for c in cases {
		p := write_tok_edge_file(dir, c[0], c[1])
		mut got_err := ''
		if _ := load_bpe_tokenizer(p) {
			assert false, 'expected load_bpe_tokenizer(${c[0]}) to fail'
		} else {
			got_err = err.msg()
		}
		assert got_err.contains(c[2]), '${c[0]}: expected "${c[2]}", got "${got_err}"'
	}
}

fn test_unigram_viterbi_fallback_relaxes_when_score_improves() {
	// Path 0->1->2 via 'a' (-1.0) + fallback 'b' (-100.0) = -101.0 beats
	// path 0->2 via 'ab' (-500.0), and 'bc' (-1000.0) makes matched_any true at ci=1.
	// Previously ci=1 matched 'bc' and best_prev[2] was 0 (!= -1), skipping fallback 1->2!
	mut t := UnigramTokenizer{
		vocab:         {
			'<unk>': u32(0)
			'a':     u32(1)
			'ab':    u32(2)
			'bc':    u32(3)
			'c':     u32(4)
		}
		pieces:        [
			UnigramPiece{ token: '<unk>', score: -10.0 },
			UnigramPiece{ token: 'a', score: -1.0 },
			UnigramPiece{ token: 'ab', score: -500.0 },
			UnigramPiece{ token: 'bc', score: -1000.0 },
			UnigramPiece{ token: 'c', score: -1.0 },
		]
		unk_id:        0
		max_piece_len: 8
		add_dummy_pfx: false
	}
	ids := t.encode('abc')
	// Best path must use 'a' (1), fallback <unk> (0) for 'b', and 'c' (4) = -102.0
	// (beats 'ab'+'c' = -501.0 and 'a'+'bc' = -1001.0).
	assert ids == [u32(1), 0, 4], 'expected [1, 0, 4], got ${ids}'
}

fn test_unigram_load_non_bpe_round_trip_and_bpe_lazy_merges() {
	dir := make_tok_edge_tmp_dir('unigram_roundtrip')
	defer {
		os.rmdir_all(dir) or {}
	}

	// Non-BPE unigram tokenizer.json (no "merges" key): lazy empty merges, exact round-trip.
	unigram_json := '{"added_tokens":[{"content":"<special>","id":6}],"model":{"vocab":[["<pad>",0.0],["<eos>",0.0],["<bos>",0.0],["<unk>",0.0],["\u2581hello",-1.0],["\u2581world",-1.0],["<special>",0.0]]}}'
	upath := write_tok_edge_file(dir, 'unigram.json', unigram_json)
	utok := load_unigram_tokenizer(upath) or {
		panic('expected non-BPE unigram tokenizer to load: ${err}')
	}
	assert !utok.is_bpe
	assert utok.pair_merges.len == 0
	assert utok.added_tokens['<special>'] == u32(6)
	ids := utok.encode_with_special('hello world')
	assert ids == [u32(2), u32(4), u32(5), u32(1)], 'got ${ids}'
	assert utok.decode(ids) == 'hello world', 'got "${utok.decode(ids)}"'

	// BPE tokenizer.json via load_unigram_tokenizer (lazy merges_l/merges_r grow on demand).
	bpe_json := '{"model":{"vocab":{"<pad>":0,"<eos>":1,"<bos>":2,"<unk>":3,"a":4,"b":5,"ab":6},"merges":[["a","b"]]}}'
	bpath := write_tok_edge_file(dir, 'bpe.json', bpe_json)
	btok := load_unigram_tokenizer(bpath) or {
		panic('expected BPE unigram tokenizer to load: ${err}')
	}
	assert btok.is_bpe
	assert btok.pair_merges.len == 1
	assert btok.encode('ab') == [u32(6)], 'got ${btok.encode('ab')}'
}

fn test_bpe_load_max_added_id_and_nested_unknown_metadata() {
	dir := make_tok_edge_tmp_dir('max_id_skip_nested')
	defer {
		os.rmdir_all(dir) or {}
	}
	// Exact id == max_tokenizer_id succeeds (kills bpe_load.v:392 > -> >=) and nested
	// unknown metadata with quoted closing brace skips cleanly (kills bpe_load.v:202 == -> !=).
	tok_json := '{"extra":{"nested":{"inner":[1,2,3]},"k":"}"},"added_tokens":[{"id":${max_tokenizer_id},"content":"<MAX>"}],"model":{"vocab":{"a":0},"merges":[]}}'
	path := write_tok_edge_file(dir, 'max_id_nested.json', tok_json)
	tok := load_bpe_tokenizer(path) or {
		panic('expected max_tokenizer_id and nested metadata to load: ${err}')
	}
	assert tok.added_tokens['<MAX>'] == u32(max_tokenizer_id)
}
