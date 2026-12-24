// Scope: End-to-end integration of cognition, BPE/Unigram tokenizers, CLI helpers, and context budgets.
// Targets: Viterbi segmentation, UTF-8 byte fallback, 1-byte chunked parsing, schema templates, and env flags.
// Invariants: valid UTF-8 round-trips, partial tag rollback, and consistent slot budgeting across context sizes.
module main

import cognition
import config
import loader
import os
import scheduler
import server
import substrate
import tokenizer

fn make_full_byte_bpe_vocab() map[string]u32 {
	b2r, _ := tokenizer.build_byte_unicode()
	mut vocab := map[string]u32{}
	for b := 0; b < 256; b++ {
		r := b2r[u8(b)] or { rune(b) }
		vocab[r.str()] = u32(b)
	}
	return vocab
}

fn collect_stream_deltas(deltas []cognition.StreamDelta) (string, string, []cognition.ParsedToolCall) {
	mut content := ''
	mut reasoning := ''
	mut calls := []cognition.ParsedToolCall{}
	for d in deltas {
		content += d.content
		reasoning += d.reasoning
		if tc := d.tool_call {
			calls << tc
		}
	}
	return content, reasoning, calls
}

fn feed_stream_1byte(input string) (string, string, []cognition.ParsedToolCall) {
	mut p := cognition.StreamParser{}
	mut all := []cognition.StreamDelta{}
	for i := 0; i < input.len; i++ {
		all << p.feed(input[i..i + 1])
	}
	all << p.flush()
	return collect_stream_deltas(all)
}

// ============================================================================
// 1. tokenizer/unigram.v coverage
// ============================================================================

fn test_unigram_viterbi_optimal_segmentation_and_eg2_helpers() {
	assert tokenizer.eg2_format_query('paged kv') == 'task: search result | query: paged kv'
	assert tokenizer.eg2_format_document('', 'body text') == 'title: none | text: body text'
	assert tokenizer.eg2_format_document('Spec', 'body text') == 'title: Spec | text: body text'

	u := tokenizer.spiece_underline
	// Viterbi MUST beat greedy longest-match:
	// '▁abcd' (-10.0) is worse than '▁ab' (-1.0) + 'cd' (-1.0) = -2.0.
	pieces := [
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<eos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<bos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '${u}abcd', score: -10.0 },
		tokenizer.UnigramPiece{ token: '${u}ab', score: -1.0 },
		tokenizer.UnigramPiece{ token: 'cd', score: -1.0 },
		tokenizer.UnigramPiece{ token: '${u}', score: -3.0 },
		tokenizer.UnigramPiece{ token: 'ab', score: -2.0 },
	]
	mut tok := tokenizer.new_unigram_tokenizer_from_pieces(pieces)
	ids := tok.encode('abcd')
	assert ids == [u32(5), u32(6)]
	assert tok.decode(ids) == 'abcd'

	// encode_with_special wraps <bos> and <eos>; decode strips <bos>/<eos>/<pad>.
	sp_ids := tok.encode_with_special('abcd')
	assert sp_ids == [u32(2), u32(5), u32(6), u32(1)]
	assert tok.decode([u32(0), u32(2), u32(5), u32(6), u32(1), u32(0)]) == 'abcd'

	// When single piece has higher score (-0.5 > -2.0), Viterbi picks single piece.
	pieces2 := [
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<eos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<bos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '${u}abcd', score: -0.5 },
		tokenizer.UnigramPiece{ token: '${u}ab', score: -1.0 },
		tokenizer.UnigramPiece{ token: 'cd', score: -1.0 },
	]
	tok2 := tokenizer.new_unigram_tokenizer_from_pieces(pieces2)
	assert tok2.encode('abcd') == [u32(4)]

	// add_dummy_pfx = false disables leading SPIECE_UNDERLINE normalization.
	tok.add_dummy_pfx = false
	assert tok.normalize_spiece_seg('', tok.add_dummy_pfx) == ''
	assert tok.normalize_spiece_seg('ab cd', tok.add_dummy_pfx) == 'ab${u}cd'
	ids_no_pfx := tok.encode('abcd')
	assert ids_no_pfx == [u32(8), u32(6)]
	assert tok.decode(ids_no_pfx) == 'abcd'
}

fn test_unigram_multibyte_utf8_byte_fallback_unk_and_edge_strings() {
	u := tokenizer.spiece_underline
	mut pieces := [
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<eos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<bos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '${u}', score: -1.0 },
		tokenizer.UnigramPiece{ token: 'a', score: -1.0 },
	]
	// Register all 256 byte-fallback tokens, mixing lowercase and uppercase hex.
	for b := 0; b < 256; b++ {
		hex := if b % 2 == 0 { '<0x${u8(b):02X}>' } else { '<0x${u8(b):02x}>' }
		pieces << tokenizer.UnigramPiece{ token: hex, score: -12.0 }
	}
	tok := tokenizer.new_unigram_tokenizer_from_pieces(pieces)

	// Empty and whitespace-only edge strings.
	assert tok.encode('') == []u32{}
	assert tok.decode([]u32{}) == ''
	assert tok.decode(tok.encode('   ')) == '   '
	assert tok.decode(tok.encode('  a  ')) == '  a  '

	// Multi-byte UTF-8: 2-byte ('é'), 3-byte ('日'), 4-byte ('🚀') round-trip via <0xNN> fallback.
	sample := 'a é 日 🚀'
	ids := tok.encode(sample)
	assert ids.len > 6
	assert !ids.contains(tok.unk_id)
	assert tok.decode(ids) == sample

	// Partial byte table (missing 0xA5 of '日' = E6 97 A5) MUST emit 1 <unk>, never partial bytes.
	partial_pieces := [
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<eos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<bos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '${u}', score: -1.0 },
		tokenizer.UnigramPiece{ token: '<0xE6>', score: -10.0 },
		tokenizer.UnigramPiece{ token: '<0x97>', score: -10.0 },
	]
	tok_partial := tokenizer.new_unigram_tokenizer_from_pieces(partial_pieces)
	assert tok_partial.encode('日') == [u32(4), u32(3)]
	// Out-of-range ID in decode is skipped safely.
	assert tok_partial.decode([u32(99999), u32(4)]) == ''
}

fn test_unigram_load_json_added_tokens_and_error_handling() {
	pid := os.getpid()
	good_path := '/tmp/esv_unigram_good_${pid}.json'
	bad_root_path := '/tmp/esv_unigram_bad_root_${pid}.json'
	no_vocab_path := '/tmp/esv_unigram_no_vocab_${pid}.json'
	defer {
		os.rm(good_path) or {}
		os.rm(bad_root_path) or {}
		os.rm(no_vocab_path) or {}
	}

	u := tokenizer.spiece_underline
	good_json := '{"added_tokens":[{"id":6,"content":"<tool_call>"},{"id":7,"content":"<tool>"}],"model":{"type":"Unigram","unk_id":3,"vocab":[["<pad>",0.0],["</s>",0.0],["<s>",0.0],["<unk>",0.0],["${u}hi",-1.0],["${u}",-2.0],["<tool_call>",0.0],["<tool>",0.0],["!",-1.5]]}}'
	os.write_file(good_path, good_json) or {
		assert false, 'write failed: ${err}'
		return
	}
	os.write_file(bad_root_path, '[1, 2, 3]') or {
		assert false
		return
	}
	os.write_file(no_vocab_path, '{"model":{"type":"Unigram"}}') or {
		assert false
		return
	}

	tok := tokenizer.load_unigram_tokenizer(good_path) or {
		assert false, 'load_unigram_tokenizer failed: ${err}'
		return
	}
	assert tok.bos_id == 2
	assert tok.eos_id == 1
	assert tok.unk_id == 3
	assert tok.pad_id == 0
	assert '<tool_call>' !in tok.vocab
	assert '<tool>' !in tok.vocab

	// Longest added token '<tool_call>' wins over shorter prefix '<tool>'.
	ids := tok.encode('<tool_call>hi<tool>!')
	assert ids[0] == u32(6)
	assert ids.contains(u32(7))
	assert tok.decode(ids).contains('<tool_call>')

	// Malformed / missing files fail with errors instead of panicking.
	mut failed_root := false
	_ = tokenizer.load_unigram_tokenizer(bad_root_path) or {
		failed_root = true
		tokenizer.UnigramTokenizer{}
	}
	assert failed_root

	mut failed_vocab := false
	_ = tokenizer.load_unigram_tokenizer(no_vocab_path) or {
		failed_vocab = true
		tokenizer.UnigramTokenizer{}
	}
	assert failed_vocab

	mut failed_missing := false
	_ = tokenizer.load_unigram_tokenizer('/tmp/esv_nonexistent_unigram_${pid}.json') or {
		failed_missing = true
		tokenizer.UnigramTokenizer{}
	}
	assert failed_missing
}

// ============================================================================
// 2. tokenizer/bpe.v + incremental StreamDecoder coverage
// ============================================================================

fn test_bpe_special_tokens_merge_priority_tiebreaks_and_edges() {
	mut vocab := make_full_byte_bpe_vocab()
	vocab['ab'] = 300
	vocab['bc'] = 301
	vocab['aa'] = 302
	vocab['aaaa'] = 303
	vocab['<|im_start|>'] = 151644
	vocab['<|im_end|>'] = 151645
	vocab['<tool_call>'] = 151657
	vocab['</tool_call>'] = 151658

	// Rank 0 ('b c') MUST beat Rank 1 ('a b') on 'abc' -> ['a', 'bc'].
	// Rank 2 ('a a') on 'aaa' MUST tie-break left-to-right -> ['aa', 'a'].
	// On 'aaaa' -> ['aa', 'aa'] -> Rank 3 ('aa aa') -> ['aaaa'].
	merges := ['b c', 'a b', 'a a', 'aa aa']
	mut tok := tokenizer.new_bpe_tokenizer(vocab, merges, map[string]u32{})

	// Qwen specials present in vocab are auto-promoted to added_tokens.
	assert '<|im_start|>' in tok.added_tokens
	assert '<tool_call>' in tok.added_tokens

	ids_abc := tok.encode('abc')
	assert ids_abc == [vocab['a'], u32(301)]
	assert tok.encode_readonly('abc') == ids_abc

	ids_aaa := tok.encode('aaa')
	assert ids_aaa == [u32(302), vocab['a']]
	assert tok.decode(ids_aaa) == 'aaa'

	ids_aaaa := tok.encode('aaaa')
	assert ids_aaaa == [u32(303)]
	assert tok.decode(ids_aaaa) == 'aaaa'

	// Atomic special tokens interleaved with normal BPE text.
	chat := '<|im_start|>user\n<tool_call>abc</tool_call><|im_end|>'
	ids_chat := tok.encode(chat)
	assert ids_chat[0] == 151644
	assert ids_chat.contains(u32(151657))
	assert ids_chat.contains(u32(151658))
	assert ids_chat[ids_chat.len - 1] == 151645
	assert tok.decode(ids_chat) == chat

	// Empty input & unknown IDs in decode.
	assert tok.encode('') == []u32{}
	assert tok.encode_readonly('') == []u32{}
	assert tok.decode([]u32{}) == ''
	assert tok.decode([u32(999999)]) == ''

	// Byte fallback <0xNN> when byte-unicode entry is omitted from vocab.
	mut sparse_vocab := map[string]u32{}
	sparse_vocab['<0x5A>'] = 77
	mut sparse_tok := tokenizer.new_bpe_tokenizer(sparse_vocab, []string{}, map[string]u32{})
	assert sparse_tok.encode('Z') == [u32(77)]
	assert sparse_tok.encode('?') == []u32{}
}

fn test_bpe_load_json_pretokenize_and_malformed_files() {
	pid := os.getpid()
	good_path := '/tmp/esv_bpe_good_${pid}.json'
	trunc_path := '/tmp/esv_bpe_trunc_${pid}.json'
	bad_hex_path := '/tmp/esv_bpe_bad_hex_${pid}.json'
	defer {
		os.rm(good_path) or {}
		os.rm(trunc_path) or {}
		os.rm(bad_hex_path) or {}
	}

	// Test both string merges ("a b") and 2-element array merges (["ab", "c"]), plus \u escapes.
	good_json := '{"added_tokens":[{"id":10,"content":"<|im_end|>"}],"model":{"type":"BPE","vocab":{"a":0,"b":1,"c":2,"ab":3,"abc":4,"\\u0120":5,"\\uD83D\\uDE00":6},"merges":["a b",["ab","c"]]}}'
	os.write_file(good_path, good_json) or {
		assert false
		return
	}
	os.write_file(trunc_path, '{"model":{"vocab":{"a":0') or {
		assert false
		return
	}
	os.write_file(bad_hex_path, '{"model":{"vocab":{"\\uZZZZ":0}}}') or {
		assert false
		return
	}

	mut tok := tokenizer.load_bpe_tokenizer(good_path) or {
		assert false, 'load_bpe_tokenizer failed: ${err}'
		return
	}
	assert tok.encode('abc<|im_end|>') == [u32(4), u32(10)]
	assert tok.decode([u32(4), u32(10)]) == 'abc<|im_end|>'

	// Malformed / truncated JSON errors cleanly.
	mut bad_hex_err := false
	_ = tokenizer.load_bpe_tokenizer(bad_hex_path) or {
		bad_hex_err = true
		tokenizer.BpeTokenizer{}
	}
	assert bad_hex_err

	// Truncated JSON without closing brace still returns error or missing vocab; ensure no panic.
	_ = tokenizer.load_bpe_tokenizer(trunc_path) or { tokenizer.BpeTokenizer{} }

	// Pretokenizer edge cases: contractions (mixed case), digits, newlines, punctuation.
	assert tokenizer.pretokenize_qwen('') == []string{}
	assert tokenizer.pretokenize_qwen("don't I'VE we'll 42!\n\n") == [
		'don',
		"'t",
		' I',
		"'VE",
		' we',
		"'ll",
		' ',
		'4',
		'2',
		'!\n\n',
	]
}

fn test_bpe_split_multibyte_utf8_incremental_stream_decoder() {
	mut vocab := make_full_byte_bpe_vocab()
	vocab['<|im_end|>'] = 151645
	// Zero merges: every UTF-8 byte becomes its own BPE token ID, so multi-byte
	// characters ('é' 2B, '日' 3B, '🚀' 4B) are guaranteed to split across 1-token steps!
	mut tok := tokenizer.new_bpe_tokenizer(vocab, []string{}, map[string]u32{})

	text := 'Hi café 日本語 🚀!'
	ids := tok.encode(text + '<|im_end|>')
	assert ids.len > text.len // includes <|im_end|>

	mut dec := scheduler.new_stream_decoder(1, ['<|im_end|>'])
	detok := fn [tok] (step_toks []u32) string {
		return tok.decode(step_toks)
	}

	mut emitted := ''
	mut stopped := false
	for idx, id in ids {
		fr := dec.on_step(scheduler.StepOutput{
			job_id:     1
			new_tokens: [id]
			step_index: u64(idx + 1)
		}, detok)
		// Every intermediate emitted chunk must be valid UTF-8 (no split continuation bytes).
		if fr.content.len > 0 {
			bs := fr.content.bytes()
			assert (bs[0] & 0xC0) != 0x80, 'emitted leading UTF-8 continuation byte at step ${idx}'
			// Verify round-trip through runes matches byte length (no invalid UTF-8 sequences).
			mut rebuilt := ''
			for r in fr.content.runes() {
				rebuilt += r.str()
			}
			assert rebuilt == fr.content, 'invalid UTF-8 emitted at step ${idx}: ${bs}'
		}
		emitted += fr.content
		if fr.finished {
			assert fr.finish_reason == 'stop'
			stopped = true
			break
		}
	}
	assert stopped
	assert emitted == text

	// Verify truncated multi-byte UTF-8 at EOF flushes cleanly without panicking.
	emoji_ids := tok.encode('🚀')
	assert emoji_ids.len == 4
	mut dec_trunc := scheduler.new_stream_decoder(2, []string{})
	fr1 := dec_trunc.on_step(scheduler.StepOutput{
		job_id:     2
		new_tokens: [emoji_ids[0]]
		step_index: 1
	}, detok)
	assert fr1.content == '' // held back!
	fr2 := dec_trunc.on_step(scheduler.StepOutput{
		job_id:        2
		new_tokens:    [emoji_ids[1]]
		finished:      true
		finish_reason: 'length'
		step_index:    2
	}, detok)
	assert fr2.finished
	assert fr2.content.len == 0 // incomplete trailing UTF-8 bytes dropped on length truncation (no trailing U+FFFD)
}

// ============================================================================
// 3. cognition/stream_parser.v coverage
// ============================================================================

fn test_stream_parser_1byte_chunked_interleaved_think_and_tool_calls() {
	payload := 'Intro <think>step 1\nstep 2</think>Mid ' +
		'<tool_call>\n<function=search>\n<parameter=query>\nhello world\n</parameter>\n' +
		'<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>' +
		'Between <tool_call>{"name":"calc","arguments":{"expr":"2+2","strict":true}}</tool_call>' +
		'Plus <tool_call>{"name":"str_args","arguments":"{\\"k\\":\\"v\\"}"}</tool_call>Outro'

	content, reasoning, calls := feed_stream_1byte(payload)
	assert content == 'Intro Mid Between Plus Outro'
	assert reasoning == 'step 1\nstep 2'
	assert calls.len == 3
	assert calls[0].name == 'search'
	assert calls[0].args['query'] == 'hello world'
	assert calls[0].args['limit'] == '5'
	assert calls[1].name == 'calc'
	assert calls[1].args['expr'] == '2+2'
	assert calls[1].args['strict'] == 'true'
	assert calls[2].name == 'str_args'
	assert calls[2].args['k'] == 'v'
}

fn test_stream_parser_partial_tag_prefix_rollback() {
	// Content mode: '<th' held back, then 'e' rolls back and emits '<the' as content!
	mut p := cognition.StreamParser{}
	assert p.feed('<').len == 0
	assert p.feed('t').len == 0
	assert p.feed('h').len == 0
	d_e := p.feed('e')
	c_e, r_e, tc_e := collect_stream_deltas(d_e)
	assert c_e == '<the'
	assert r_e == ''
	assert tc_e.len == 0

	// '<tool_c' held back, then 'at' rolls back and emits '<tool_cat' as content.
	for ch in ['<', 't', 'o', 'o', 'l', '_', 'c'] {
		assert p.feed(ch).len == 0
	}
	c_cat, _, _ := collect_stream_deltas(p.feed('at'))
	assert c_cat == '<tool_cat'

	// Back-to-back '<t<think>ok</think>' 1 byte at a time.
	c2, r2, tc2 := feed_stream_1byte('<t<think>ok</think>')
	assert c2 == '<t'
	assert r2 == 'ok'
	assert tc2.len == 0

	// Inside <think>: '</th' held back, then 'x' emits '</thx' as reasoning.
	mut p3 := cognition.StreamParser{}
	_ = p3.feed('<think>')
	for ch in ['<', '/', 't', 'h'] {
		assert p3.feed(ch).len == 0
	}
	c3, r3, _ := collect_stream_deltas(p3.feed('x'))
	assert c3 == ''
	assert r3 == '</thx'
	_ = p3.feed('</think>')
	assert !p3.in_think
}

fn test_stream_parser_nested_quoted_unclosed_and_malformed_tags() {
	// 1. Nested <parameter=...> inside an outer parameter value (1 byte at a time).
	nested := '<tool_call><function=write_file><parameter=code>\n' +
		'example: <parameter=inner>val</parameter> done\n</parameter></function></tool_call>'
	c1, _, tc1 := feed_stream_1byte(nested)
	assert c1 == ''
	assert tc1.len == 1
	assert tc1[0].name == 'write_file'
	assert tc1[0].args['code'] == 'example: <parameter=inner>val</parameter> done'

	// 2. Quoted '</parameter></tool_call>', '</parameter></function>', and
	// '</parameter><parameter=fake>' inside double quotes MUST NOT prematurely close
	// even when streamed 1 byte at a time (regression test for stream_parser.v).
	quoted := '<tool_call><function=echo><parameter=msg>\n' +
		's = "</parameter></tool_call>"\n</parameter></function></tool_call>'
	_, _, tc2 := feed_stream_1byte(quoted)
	assert tc2.len == 1
	assert tc2[0].args['msg'] == 's = "</parameter></tool_call>"'

	quoted_fn := '<tool_call><function=echo><parameter=msg>\n' +
		's = "</parameter></function>"\n</parameter></function></tool_call>'
	_, _, tc2b := feed_stream_1byte(quoted_fn)
	assert tc2b.len == 1
	assert tc2b[0].args['msg'] == 's = "</parameter></function>"'

	quoted_param := '<tool_call><function=echo><parameter=msg>\n' +
		's = "</parameter><parameter=fake>"\n</parameter></function></tool_call>'
	_, _, tc2c := feed_stream_1byte(quoted_param)
	assert tc2c.len == 1
	assert tc2c[0].args['msg'] == 's = "</parameter><parameter=fake>"'

	// 3. Unpaired quote (5") and prose apostrophe (don't) recover cleanly at confirmed boundary,
	// including when followed by another parameter.
	unpaired := '<tool_call><function=note><parameter=txt>\n' +
		'don\'t measure 5" wrong\n</parameter><parameter=tag>\nok\n</parameter></function></tool_call>'
	_, _, tc3 := feed_stream_1byte(unpaired)
	assert tc3.len == 1
	assert tc3[0].args['txt'] == 'don\'t measure 5" wrong'
	assert tc3[0].args['tag'] == 'ok'

	// 4. Unclosed <think> flushes remaining text as reasoning.
	c4, r4, tc4 := feed_stream_1byte('head<think>unclosed thought')
	assert c4 == 'head'
	assert r4 == 'unclosed thought'
	assert tc4.len == 0

	// 5. Unclosed JSON <tool_call> at EOF still parses valid JSON tool call.
	c5, _, tc5 := feed_stream_1byte('<tool_call>{"name":"eof_fn","arguments":{"a":1}}')
	assert c5 == ''
	assert tc5.len == 1
	assert tc5[0].name == 'eof_fn'
	assert tc5[0].args['a'] == '1'

	// 6. Malformed JSON inside <tool_call> falls back to content; empty <tool_call> emits nothing.
	c6, _, tc6 := feed_stream_1byte('<tool_call>{not valid json</tool_call><tool_call>   </tool_call>')
	assert c6 == '{not valid json'
	assert tc6.len == 0
}

// ============================================================================
// 4. cognition/response_template.v coverage
// ============================================================================

fn test_response_template_schema_compilation_and_malformed_rejection() {
	// OpenAI tools array with const, singleton enum, multi-enum, nullable, object, array, optional.
	tools_json := '[{"type":"function","function":{"name":"deploy","parameters":{"type":"object","required":["version","env","status","meta","targets","note"],"properties":{"version":{"const":"v2"},"env":{"enum":["prod"]},"status":{"enum":["ok","ok_warn"]},"meta":{"type":"object"},"targets":{"type":"array"},"note":{"type":["string","null"]},"dry_run":{"type":"boolean"}}}}}]'
	tpls := cognition.parse_tools_to_templates(tools_json)
	assert 'deploy' in tpls
	tpl := tpls['deploy'] or { panic('missing deploy') }
	assert tpl.fields.len == 7
	// Verify singleton enum 'env' was promoted to const.
	mut saw_env_const := false
	mut saw_status_enum := false
	mut saw_note_nullable := false
	for f in tpl.fields {
		if f.name == 'env' {
			assert f.is_const()
			assert f.const_value == '"prod"'
			saw_env_const = true
		} else if f.name == 'status' {
			assert f.enum_values == ['"ok"', '"ok_warn"']
			saw_status_enum = true
		} else if f.name == 'note' {
			assert f.nullable
			assert f.field_type == 'string'
			saw_note_nullable = true
		}
	}
	assert saw_env_const && saw_status_enum && saw_note_nullable

	// response_format with json_schema.
	rf_json := '{"response_format":{"type":"json_schema","json_schema":{"name":"report","schema":{"type":"object","required":["id"],"properties":{"id":{"type":"integer"}}}}}}'
	rf_tpls := cognition.parse_tools_to_templates(rf_json)
	assert 'report' in rf_tpls

	// Direct JSON schema with properties.
	direct_json := '{"title":"direct_obj","properties":{"x":{"type":"number"}},"required":["x"]}'
	direct_tpls := cognition.parse_tools_to_templates(direct_json)
	assert 'direct_obj' in direct_tpls

	// Malformed / invalid schemas are cleanly rejected (empty map, no panics).
	bad_inputs := [
		'',
		'   ',
		'{not valid json',
		'42',
		'true',
		'null',
		'"just a string"',
		'[123, null, {"no_name": true}]',
		'{"unrelated": 1}',
	]
	for bad in bad_inputs {
		res := cognition.parse_tools_to_templates(bad)
		assert res.len == 0, 'malformed schema should yield 0 templates: ${bad}'
	}
}

fn test_response_template_static_injection_nested_objects_arrays_enums_and_xml() {
	schema_json := '{"json_schema":{"name":"audit","schema":{"type":"object","required":["ver","kind","status","meta","items","opt_null"],"properties":{"ver":{"const":2},"kind":{"enum":["fixed"]},"status":{"enum":["ok","ok_ext"]},"meta":{"type":"object"},"items":{"type":"array"},"opt_null":{"type":["string","null"]},"extra":{"type":"boolean"}}}}}'
	mut ctrl := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	assert ctrl.register_from_json(schema_json) == 1
	assert ctrl.activate('audit')

	// Fast-forward injects '{', const "ver":2, singleton-enum "kind":"fixed", and key "status":
	ff1 := ctrl.next_fast_forward_chunk()
	assert ff1 == '{"ver":2,"kind":"fixed","status":'
	assert ctrl.awaiting_value

	// Enum with prefix overlap ("ok" vs "ok_ext"): feed '"ok"' then delimiter ',' to disambiguate.
	ctrl.advance_after_model_token('"ok"')
	assert !ctrl.awaiting_value // '"' closed '"ok"', no longer prefix of '"ok_ext"'!
	ff2 := ctrl.next_fast_forward_chunk()
	assert ff2 == ',"meta":'

	// Nested object containing escaped quotes and inner braces.
	ctrl.advance_after_model_token('{"a":')
	assert ctrl.awaiting_value
	ctrl.advance_after_model_token('{"b":"x\\"}y"}}')
	assert !ctrl.awaiting_value
	ff3 := ctrl.next_fast_forward_chunk()
	assert ff3 == ',"items":'

	// Nested array of mixed elements.
	ctrl.advance_after_model_token('[1,[2,3],')
	assert ctrl.awaiting_value
	ctrl.advance_after_model_token('{"k":"v"}]')
	assert !ctrl.awaiting_value
	ff4 := ctrl.next_fast_forward_chunk()
	assert ff4 == ',"opt_null":'

	// Nullable field accepting null.
	ctrl.advance_after_model_token('nu')
	assert ctrl.awaiting_value
	ctrl.advance_after_model_token('ll')
	assert !ctrl.awaiting_value

	// Now only optional field 'extra' remains -> controller enters awaiting_optional_key.
	assert ctrl.has_remaining_optional_fields()
	ff5 := ctrl.next_fast_forward_chunk()
	assert ff5 == ''
	assert ctrl.awaiting_optional_key

	// Emit optional field 'extra': true, then controller fast-forwards closing '}'.
	ctrl.advance_after_model_token(',"extra":')
	assert ctrl.awaiting_value
	ctrl.advance_after_model_token('true')
	assert !ctrl.awaiting_value
	ff6 := ctrl.next_fast_forward_chunk()
	assert ff6 == '}'
	assert ctrl.complete
	assert !ctrl.active

	// Thinking suppression + auto_activate_name after </think>.
	mut ctrl2 := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	ctrl2.register(cognition.ResponseTemplate{
		name:   'ans'
		fields: [
			cognition.TemplateField{ name: 'ok', field_type: 'const', const_value: 'true', required: true },
		]
	})
	ctrl2.set_thinking_enabled(true)
	ctrl2.set_auto_activate('ans')
	assert ctrl2.on_text_emitted('<think>considering {"name":"ans"}') == ''
	assert !ctrl2.active
	assert ctrl2.on_text_emitted('</think>') == 'ans'
	assert ctrl2.active
	assert ctrl2.next_fast_forward_chunk() == '{"ok":true}'
	assert ctrl2.complete

	// Qwen XML tool call latching + static const injection + close_current_xml_parameter.
	mut ctrl3 := cognition.new_dynamic_template_controller(map[string]cognition.ResponseTemplate{})
	ctrl3.register(cognition.ResponseTemplate{
		name:   'run_cmd'
		syntax: .qwen_xml
		fields: [
			cognition.TemplateField{ name: 'shell', field_type: 'const', const_value: 'bash', required: true },
			cognition.TemplateField{ name: 'cmd', field_type: 'string', required: true },
		]
	})
	assert ctrl3.on_text_emitted('<tool_call>\n<function=run_cmd>\n') == 'run_cmd'
	xml_ff := ctrl3.next_fast_forward_chunk()
	assert xml_ff == '<parameter=shell>\nbash\n</parameter>\n<parameter=cmd>\n'
	ctrl3.advance_after_model_token('echo hi')
	xml_close := ctrl3.close_current_xml_parameter()
	assert xml_close == '\n</parameter>\n</function>\n</tool_call>'
	assert ctrl3.complete
}

// ============================================================================
// 5. src/main.v CLI helpers + dynamic slot / context sizing coverage
// ============================================================================

fn test_main_cli_helpers_and_env_overrides() {
	// parse_env_bool & parse_env_bool_checked
	for tr in ['1', 'true', 'TRUE', ' yes ', 'On'] {
		assert parse_env_bool(tr)
		assert parse_env_bool_checked(tr) or { panic('expected true for ${tr}: ${err}') }
	}
	for fl in ['0', 'false', 'no', 'off'] {
		assert !parse_env_bool(fl)
		v := parse_env_bool_checked(fl) or { panic('expected false for ${fl}: ${err}') }
		assert !v
	}
	for bad in ['', 'maybe'] {
		mut rejected := false
		_ = parse_env_bool_checked(bad) or {
			rejected = true
			false
		}
		assert rejected, 'expected parse_env_bool_checked to reject ${bad}'
	}

	// sync_cache_mode
	mut cfg_cm := config.RuntimeConfig{}
	mut opts_cm := server.ServerOptions{}
	sync_cache_mode(mut cfg_cm, mut opts_cm, 'FP16')
	assert opts_cm.cache_mode == 'FP16'
	assert cfg_cm.kv_codec == 'fp16'
	sync_cache_mode(mut cfg_cm, mut opts_cm, 'nvfp4')
	assert opts_cm.cache_mode == 'NVFP4'
	assert cfg_cm.kv_codec == 'nvfp4'
	mut bad_cm := false
	sync_cache_mode_checked(mut cfg_cm, mut opts_cm, 'bogus_codec') or {
		bad_cm = true
	}
	assert bad_cm, 'expected sync_cache_mode_checked to reject bogus_codec'

	// infer_gpu_bw_gbs across named GPUs and compute_cap fallbacks
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'NVIDIA B200' }) == 8000.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'NVIDIA H200' }) == 4800.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'NVIDIA H100' }) == 3350.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'NVIDIA RTX PRO 6000' }) == 1792.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'RTX 4090' }) == 1008.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'A100 40GB' }) == 1555.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'A100 80GB' }) == 2039.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: 'Jetson Orin' }) == 204.8
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: '', compute_cap: '12.0' }) == 1792.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: '', compute_cap: '8.9' }) == 1008.0
	assert infer_gpu_bw_gbs(&substrate.HostCapabilities{ gpu_name: '', compute_cap: 'unknown' }) == 1008.0

	// is_embedding_only_model
	assert is_embedding_only_model(&loader.ModelConfig{ model_type: 'embedding_gemma2' })
	assert is_embedding_only_model(&loader.ModelConfig{ model_type: 'embedding_gemma2_text' })
	assert is_embedding_only_model(&loader.ModelConfig{ model_type: 'gemma3_text', arch: 'Gemma3Embedding' })
	assert !is_embedding_only_model(&loader.ModelConfig{ model_type: 'qwen4', arch: 'Qwen4ForCausalLM' })

	// require_flag_val, parse_cli_int_range, parse_cli_f64_range
	v1, i1 := require_flag_val('--port', true, '9000', ['--port=9000'], 0)
	assert v1 == '9000' && i1 == 0
	v2, i2 := require_flag_val('--port', false, '', ['--port', '9001'], 0)
	assert v2 == '9001' && i2 == 1
	assert parse_cli_int_range('--port', ' 8888 ', 1, 65535) == 8888
	assert parse_cli_f64_range('--vram-reserve-gib', ' 4.5 ', 0.0, 64.0) == 4.5

	// apply_env_overrides: verify EXL3_* aliases override legacy names; restore env afterward.
	env_keys := [
		'EXL3_MODEL_PATH',
		'MODEL_PATH',
		'EXL3_PORT',
		'PORT',
		'EXL3_HOST',
		'HOST',
		'EXL3_MAX_BATCH_SIZE',
		'MAX_BATCH_SIZE',
		'EXL3_MAX_SEQ',
		'MAX_SEQ_LEN',
		'EXL3_TOTAL_KV_TOKENS',
		'ESV_VRAM_RESERVE_GIB',
		'EXL3_GRAPH_BUCKETS',
		'EXL3_LOOPED_QWEN',
		'EXL3_LOOPED_QWEN_PASSES',
		'DRY_RUN',
	]
	mut saved := map[string]?string{}
	for k in env_keys {
		saved[k] = os.getenv_opt(k)
	}
	defer {
		for k in env_keys {
			if old := saved[k] {
				os.setenv(k, old, true)
			} else {
				os.unsetenv(k)
			}
		}
	}
	os.setenv('MODEL_PATH', '/legacy/model', true)
	os.setenv('EXL3_MODEL_PATH', '/override/model', true)
	os.setenv('PORT', '7777', true)
	os.setenv('EXL3_PORT', '8899', true)
	os.setenv('HOST', '127.0.0.1', true)
	os.setenv('EXL3_HOST', '0.0.0.0', true)
	os.setenv('MAX_BATCH_SIZE', '4', true)
	os.setenv('EXL3_MAX_BATCH_SIZE', '12', true)
	os.setenv('MAX_SEQ_LEN', '8192', true)
	os.setenv('EXL3_MAX_SEQ', '65536', true)
	os.setenv('EXL3_TOTAL_KV_TOKENS', '2359296', true)
	os.setenv('ESV_VRAM_RESERVE_GIB', '3.5', true)
	os.setenv('EXL3_GRAPH_BUCKETS', '0', true)
	os.setenv('EXL3_LOOPED_QWEN', '1', true)
	os.setenv('EXL3_LOOPED_QWEN_PASSES', '3', true)
	os.setenv('DRY_RUN', '1', true)

	mut cfg := config.RuntimeConfig{}
	mut opts := server.ServerOptions{}
	apply_env_overrides(mut cfg, mut opts)
	assert cfg.model_dir == '/override/model'
	assert cfg.port == 8899
	assert opts.host == '0.0.0.0'
	assert cfg.max_batch_size == 12
	assert cfg.contexts == 12
	assert cfg.max_seq_len == 65536
	assert cfg.total_kv_tokens == 2359296
	assert cfg.vram_reserve_gib == 3.5
	assert cfg.graph_buckets.len == 0
	assert cfg.loop_passes == 3
	assert opts.dry_run
}

fn test_dynamic_slot_and_context_budgeting_393k_vs_10k() {
	// Default RuntimeConfig: 6 slots @ 393,216 tokens = 2,359,296 total KV tokens (9,216 pages @ 256).
	cfg := config.RuntimeConfig{}
	assert cfg.contexts == 6
	assert cfg.max_batch_size == 6
	assert cfg.max_seq_len == 393216
	assert cfg.page_size == 256

	total_kv := config.total_context_tokens(cfg)
	assert total_kv == i64(6) * i64(393216)
	total_pages := int(total_kv / i64(cfg.page_size))
	assert total_pages == 9216

	// 1. Full 393k request budget: ~6 slots fit in the 9,216-page pool.
	b_393k := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:     389120
		max_tokens:        4096
		page_size:         cfg.page_size
		model_max_seq_len: cfg.max_seq_len
	})
	assert !b_393k.exceeds_model_limit
	assert b_393k.max_context_tokens == 393216
	assert b_393k.reserved_pages == 1537 // 393216/256 + 1 slack page
	slots_393k := total_pages / b_393k.reserved_pages
	assert slots_393k >= 5 && slots_393k <= 6

	// 2. Short <= 10k request budget (prompt 6000 + max_tokens 4000 = 10000):
	//    200+ concurrent slots fit in the EXACT SAME 6*393k KV pool!
	b_10k := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:     6000
		max_tokens:        4000
		page_size:         cfg.page_size
		model_max_seq_len: cfg.max_seq_len
	})
	assert !b_10k.exceeds_model_limit
	assert b_10k.max_context_tokens == 10000
	assert b_10k.new_kv_tokens == 10000
	assert b_10k.reserved_pages == 41 // ceil(10000/256)=40 + 1 slack page
	slots_10k := total_pages / b_10k.reserved_pages
	assert slots_10k >= 200, 'expected 200+ slots @ 10k, got ${slots_10k}'

	// Verify admission scheduler actually admits 220 concurrent 10k jobs in 1 step from the same 9216-page pool.
	mut acc := scheduler.new_admission_accounting()
	mut short_queue := []scheduler.WaitingJob{cap: 220}
	for jid := 1; jid <= 220; jid++ {
		short_queue << scheduler.WaitingJob{
			job_id:             jid
			prompt_left:        6000
			max_new:            4000
			submit_seq:         jid
			reserved_pages:     b_10k.reserved_pages
			max_context_tokens: b_10k.max_context_tokens
		}
	}
	res_short := acc.admit(scheduler.StepCtxMirror{
		waiting_fifo: short_queue
		running_set:  map[int]bool{}
		page_budget:  total_pages
		max_batch:    256
		page_size:    cfg.page_size
		sched_mode:   'continuous'
		step_index:   1
	})
	assert res_short.admitted.len == 220
	assert res_short.forced.len == 0

	// Same 9216-page pool with 10 waiting 393k jobs admits at most 5-6 slots.
	mut acc_long := scheduler.new_admission_accounting()
	mut long_queue := []scheduler.WaitingJob{cap: 10}
	for jid := 1; jid <= 10; jid++ {
		long_queue << scheduler.WaitingJob{
			job_id:             jid
			prompt_left:        389120
			max_new:            4096
			submit_seq:         jid
			reserved_pages:     b_393k.reserved_pages
			max_context_tokens: b_393k.max_context_tokens
		}
	}
	res_long := acc_long.admit(scheduler.StepCtxMirror{
		waiting_fifo: long_queue
		running_set:  map[int]bool{}
		page_budget:  total_pages
		max_batch:    256
		page_size:    cfg.page_size
		sched_mode:   'continuous'
		step_index:   1
	})
	assert res_long.admitted.len == slots_393k

	// 3. Context budget special modes: decision-only, extraction, thinking budget, reasoning_effort,
	//    cached prefix reduction, branching (n/best_of), and model limit overflow.
	b_dec := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:    512
		is_decision_only: true
		draft_tokens:     8
	})
	assert b_dec.effective_max_output == 1
	assert b_dec.new_kv_tokens == 513
	assert b_dec.reserved_pages == 3 // ceil(513/256)=3, 0 slack page

	b_ext := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:     200
		is_extraction:     true
		extraction_fields: 4
	})
	assert b_ext.effective_max_output == 384 // 4*64 + 128

	b_think := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:          100
		thinking_budget_tokens: 2048
	})
	assert b_think.effective_max_output == 3072

	assert scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:    100
		reasoning_effort: 'low'
	}).effective_max_output == 1024
	assert scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:    100
		reasoning_effort: 'high'
	}).effective_max_output == 8192
	assert scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:   100
		enable_thinking: false
	}).effective_max_output == 2048

	b_cached := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:        4096
		cached_prefix_tokens: 3072
		max_tokens:           512
		n:                    2
		draft_tokens:         4
	})
	assert b_cached.branch_factor == 2
	assert b_cached.new_kv_tokens == 1024 + 2 * (512 + 4)

	b_over := scheduler.compute_request_context_budget(scheduler.RequestBudgetInput{
		prompt_tokens:     393216
		max_tokens:        100
		model_max_seq_len: 393216
	})
	assert b_over.exceeds_model_limit
	assert b_over.effective_max_output == 0
}
