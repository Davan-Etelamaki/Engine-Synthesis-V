// Unit tests for CLIP end_of_word_suffix, Lowercase + whitespace-collapse
// normalizer, and Split(Removed, invert=true) pre-tokenizer support.
// Covers synthetic tokenizer.json loading, contractions, digit splitting,
// special token isolation, decode arena/fallback parity, and GPT-2 regression.
module tokenizer

import os

fn write_temp_tokenizer_json(name string, content string) string {
	dir := os.join_path(os.temp_dir(), 'esv_clip_tok_test_${os.getpid()}')
	os.mkdir_all(dir) or { panic(err) }
	p := os.join_path(dir, name)
	os.write_file(p, content) or { panic(err) }
	return p
}

fn synthetic_clip_json() string {
	// Include printable ASCII letters/digits/punct + needed EOW variants and UTF-8 bytes for café (0xC3 0xA9).
	mut vocab_entries := []string{}
	mut id := 0
	for b_int := 0; b_int < 256; b_int++ {
		r := gpt2_byte_to_rune[b_int]
		rs := r.str()
		if rs == '"' {
			vocab_entries << '"\\"": ${id}'
		} else if rs == '\\' {
			vocab_entries << '"\\\\": ${id}'
		} else {
			vocab_entries << '"${rs}": ${id}'
		}
		id++
	}
	for b_int := 0; b_int < 256; b_int++ {
		r := gpt2_byte_to_rune[b_int]
		rs := r.str()
		if rs == '"' {
			vocab_entries << '"\\"</w>": ${id}'
		} else if rs == '\\' {
			vocab_entries << '"\\\\</w>": ${id}'
		} else {
			vocab_entries << '"${rs}</w>": ${id}'
		}
		id++
	}
	extra := ['re', 'red</w>', 'on', 'on</w>', 'do', 'don</w>', 'it', 'it</w>', 'ca', 'caf',
		'cafÃ', 'cafÃ©</w>', "'s</w>", "'t</w>", "'r", "'re</w>", "'v", "'ve</w>", "'m</w>", "'l",
		"'ll</w>", "'d</w>", '!?']
	for tok in extra {
		vocab_entries << '"${tok}": ${id}'
		id++
	}
	sot_id := id
	id++
	eot_id := id
	id++
	vocab_entries << '"<|startoftext|>": ${sot_id}'
	vocab_entries << '"<|endoftext|>": ${eot_id}'

	merges := [
		'r e',
		're d</w>',
		'd o',
		'do n</w>',
		'o n</w>',
		'i t</w>',
		"' s</w>",
		"' t</w>",
		"' r",
		"'r e</w>",
		"' v",
		"'v e</w>",
		"' m</w>",
		"' l",
		"'l l</w>",
		"' d</w>",
		'c a',
		'ca f',
		'caf Ã',
		'cafÃ ©</w>',
	]
	mut merge_json := []string{}
	for m in merges {
		merge_json << '"${m}"'
	}
	return '{
  "added_tokens": [
    {"id": ${sot_id}, "content": "<|startoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": true, "special": true},
    {"id": ${eot_id}, "content": "<|endoftext|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
  ],
  "normalizer": {
    "type": "Sequence",
    "normalizers": [
      {"type": "NFC"},
      {"type": "Replace", "pattern": {"Regex": "\\\\s+"}, "content": " "},
      {"type": "Lowercase"}
    ]
  },
  "pre_tokenizer": {
    "type": "Sequence",
    "pretokenizers": [
      {
        "type": "Split",
        "pattern": {"Regex": "\'s|\'t|\'re|\'ve|\'m|\'ll|\'d|[\\\\p{L}]+|[\\\\p{N}]|[^\\\\s\\\\p{L}\\\\p{N}]+"},
        "behavior": "Removed",
        "invert": true
      },
      {"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true}
    ]
  },
  "model": {
    "type": "BPE",
    "end_of_word_suffix": "</w>",
    "vocab": {${vocab_entries.join(',')}},
    "merges": [${merge_json.join(',')}]
  }
}'
}

fn test_clip_normalizer_and_pretokenizer() {
	assert apply_bpe_normalizer('  A   RED\t\nAPPLE\u00A0 ', true, true) == ' a red apple '
	assert apply_bpe_normalizer('CAFÉ', true, false) == 'café'
	assert apply_bpe_normalizer('already lower', true, true) == 'already lower'

	sample := "it's don't you're i've i'm we'll he'd 2026!? café"
	spans := pretokenize_clip_spans(sample)
	mut parts := []string{}
	for sp in spans {
		parts << sample[sp.start..sp.end]
	}
	assert parts == ['it', "'s", 'don', "'t", 'you', "'re", 'i', "'ve", 'i', "'m", 'we', "'ll",
		'he', "'d", '2', '0', '2', '6', '!?', 'café']
}

fn test_clip_tokenizer_load_encode_decode_and_specials() {
	p := write_temp_tokenizer_json('clip_synth.json', synthetic_clip_json())
	defer {
		os.rm(p) or {}
		os.rmdir(os.dir(p)) or {}
	}
	mut tok := load_bpe_tokenizer(p) or { panic(err) }
	assert tok.end_of_word_suffix == '</w>'
	assert tok.lowercase_normalizer
	assert tok.collapse_ws_normalizer
	assert tok.clip_pretokenizer

	// Verify warm_words ('on', 'a', etc.) were purged and use EOW suffix.
	ids_basic := tok.encode('  RED\tON   A  ')
	assert ids_basic == [tok.vocab['red</w>'], tok.vocab['on</w>'], tok.vocab['a</w>']]
	assert tok.encode_readonly('  RED\tON   A  ') == ids_basic
	assert tok.decode(ids_basic) == 'red on a '

	// Verify contractions, single-digit splitting, punctuation, and Unicode lowercasing.
	ids_rich := tok.encode("DON'T IT'S 2026! CAFÉ")
	assert ids_rich == [tok.vocab['don</w>'], tok.vocab["'t</w>"], tok.vocab['it</w>'],
		tok.vocab["'s</w>"], tok.vocab['2</w>'], tok.vocab['0</w>'], tok.vocab['2</w>'],
		tok.vocab['6</w>'], tok.vocab['!</w>'], tok.vocab['cafÃ©</w>']]
	assert tok.decode(ids_rich) == "don 't it 's 2 0 2 6 ! café "

	// Verify fallback decode path matches arena decode path.
	arena_decoded := tok.decode(ids_rich)
	tok.decode_off = []u32{}
	tok.decode_len = []u16{}
	assert tok.decode(ids_rich) == arena_decoded

	// Special tokens preserved verbatim without normalization.
	sot := tok.added_tokens['<|startoftext|>']
	eot := tok.added_tokens['<|endoftext|>']
	ids_sp := tok.encode('<|startoftext|>RED<|endoftext|>')
	assert ids_sp == [sot, tok.vocab['red</w>'], eot]

	// Parallel path (>= 4096 bytes) matches serial path exactly.
	long_text := '  RED ON A  '.repeat(400)
	assert long_text.len >= 4096
	assert tok.encode_plain_parallel(long_text) == tok.encode_plain_serial(long_text)
}

fn test_non_clip_tokenizer_unaffected() {
	raw := '{
  "normalizer": null,
  "pre_tokenizer": {"type": "ByteLevel", "add_prefix_space": false},
  "model": {
    "type": "BPE",
    "vocab": {"a": 0, "b": 1, "Ġ": 2, "ab": 3},
    "merges": ["a b"]
  }
}'
	p := write_temp_tokenizer_json('gpt2_plain.json', raw)
	defer {
		os.rm(p) or {}
		os.rmdir(os.dir(p)) or {}
	}
	tok := load_bpe_tokenizer(p) or { panic(err) }
	assert tok.end_of_word_suffix == ''
	assert !tok.lowercase_normalizer
	assert !tok.collapse_ws_normalizer
	assert !tok.clip_pretokenizer
	assert tok.encode_readonly('ab') == [u32(3)]
	assert tok.decode([u32(3)]) == 'ab'
}
