// Scope: Unit and invariant tests for 24-head rolling 4-gram hash, cross-tokenizer 8-token
//        UTF-8 suffix bridging, shared-vocab canonical lowest-ID matching, and glitch/control sanitizer.
// Targets: compute_ngram_24head_row_ids, match_shared_vocab_canonical_lowest_id,
//          bridge_cross_tokenizer_suffix, detect_glitch_or_smuggled_tokens, and bpe/bpe_chat wiring.
module tokenizer

fn oracle_ngram_head(t0 u32, t1 u32, t2 u32, t3 u32, order int, mult u64, prime u64, seed u64) u32 {
	mut acc := (u64(t0) ^ seed) * mult
	acc = (acc ^ u64(t1)) * mult
	if order == 2 {
		return u32(acc % prime)
	}
	acc = (acc ^ u64(t2)) * mult
	if order == 3 {
		return u32(acc % prime)
	}
	acc = (acc ^ u64(t3)) * mult
	return u32(acc % prime)
}

fn make_test_bpe_tok(vocab map[string]u32, added map[string]u32) BpeTokenizer {
	return new_bpe_tokenizer(vocab, []string{}, added)
}

fn test_compute_ngram_24head_row_ids_oracle_and_causal_dead_propagation() {
	base_cfg := default_ngram_24head_config(1000)
	cfg := Ngram24HeadConfig{
		vocab_size:       1000
		pad_token_id:     0
		has_pad_token:    true
		pad_mapped:       777
		dead_token_ids:   [u32(999)]
		head_multipliers: base_cfg.head_multipliers
		head_primes:      base_cfg.head_primes
		head_seeds:       base_cfg.head_seeds
	}

	// Sequence:
	//   pos 0: 10
	//   pos 1: 20
	//   pos 2: 30
	//   pos 3: 40 (all 3 orders valid)
	//   pos 4: 999 (dead_token_ids)
	//   pos 5: 50 (pos-1 dead => all 3 orders pad_mapped)
	//   pos 6: 60 (pos-2 dead => order 2 valid, order 3 & 4 pad_mapped)
	//   pos 7: 70 (pos-3 dead => order 2 & 3 valid, order 4 pad_mapped)
	//   pos 8: 80 (all 3 orders valid again)
	//   pos 9: 1500 (OOB >= vocab_size => dead)
	toks := [u32(10), 20, 30, 40, 999, 50, 60, 70, 80, 1500]
	rows := compute_ngram_24head_row_ids(toks, &cfg) or { panic(err) }
	assert rows.len == toks.len * 24

	// pos 0: all 24 heads must be pad_mapped
	for i := 0; i < 24; i++ {
		assert rows[i] == 777
	}
	// pos 1: order 2 valid, order 3 & 4 pad_mapped
	for h := 0; h < 8; h++ {
		exp2 := oracle_ngram_head(20, 10, 0, 0, 2, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		assert rows[1 * 24 + h] == exp2
		assert rows[1 * 24 + 8 + h] == 777
		assert rows[1 * 24 + 16 + h] == 777
	}
	// pos 2: order 2 & 3 valid, order 4 pad_mapped
	for h := 0; h < 8; h++ {
		exp2 := oracle_ngram_head(30, 20, 10, 0, 2, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		exp3 := oracle_ngram_head(30, 20, 10, 0, 3, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		assert rows[2 * 24 + h] == exp2
		assert rows[2 * 24 + 8 + h] == exp3
		assert rows[2 * 24 + 16 + h] == 777
	}
	// pos 3: all 3 orders valid and strictly < head_primes[h]
	for h := 0; h < 8; h++ {
		exp2 := oracle_ngram_head(40, 30, 20, 10, 2, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		exp3 := oracle_ngram_head(40, 30, 20, 10, 3, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		exp4 := oracle_ngram_head(40, 30, 20, 10, 4, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		assert rows[3 * 24 + h] == exp2
		assert rows[3 * 24 + 8 + h] == exp3
		assert rows[3 * 24 + 16 + h] == exp4
		assert u64(rows[3 * 24 + 16 + h]) < cfg.head_primes[h]
	}
	// pos 4 (dead) & pos 5 (t1 dead): all 24 heads pad_mapped
	for p in [4, 5, 9] {
		for i := 0; i < 24; i++ {
			assert rows[p * 24 + i] == 777
		}
	}
	// pos 6 (t2 dead): order 2 valid, order 3 & 4 pad_mapped
	for h := 0; h < 8; h++ {
		exp2 := oracle_ngram_head(60, 50, 0, 0, 2, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		assert rows[6 * 24 + h] == exp2
		assert rows[6 * 24 + 8 + h] == 777
		assert rows[6 * 24 + 16 + h] == 777
	}
	// pos 7 (t3 dead): order 2 & 3 valid, order 4 pad_mapped
	for h := 0; h < 8; h++ {
		exp2 := oracle_ngram_head(70, 60, 50, 0, 2, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		exp3 := oracle_ngram_head(70, 60, 50, 0, 3, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		assert rows[7 * 24 + h] == exp2
		assert rows[7 * 24 + 8 + h] == exp3
		assert rows[7 * 24 + 16 + h] == 777
	}
	// pos 8: all 3 orders valid again
	for h := 0; h < 8; h++ {
		exp4 := oracle_ngram_head(80, 70, 60, 50, 4, cfg.head_multipliers[h], cfg.head_primes[h],
			cfg.head_seeds[h])
		assert rows[8 * 24 + 16 + h] == exp4
	}
}

fn test_compute_ngram_24head_fail_closed_invalid_config() {
	mut bad_prime := default_ngram_24head_config(100)
	mut primes := bad_prime.head_primes
	primes[3] = 0
	bad_cfg := Ngram24HeadConfig{
		vocab_size:       100
		head_multipliers: bad_prime.head_multipliers
		head_primes:      primes
		head_seeds:       bad_prime.head_seeds
	}
	mut failed := false
	_ := compute_ngram_24head_row_ids([u32(1), 2], &bad_cfg) or {
		failed = true
		[]u32{}
	}
	assert failed
	default_cfg := default_ngram_24head_config(100)
	empty_rows := compute_ngram_24head_row_ids([]u32{}, &default_cfg) or {
		panic(err)
	}
	assert empty_rows.len == 0
}

fn test_shared_vocab_canonical_lowest_id_matcher() {
	src_tok := make_test_bpe_tok({
		'a':     u32(10)
		'hello': u32(20)
		'only':  u32(30)
	}, map[string]u32{})

	mut dst_tok := make_test_bpe_tok({
		'hello': u32(42)
		'a':     u32(7)
	}, map[string]u32{})
	// Inject a duplicate surface entry with a lower ID (5 < 42) to verify canonical lowest-ID selection.
	dst_tok.id_to_token[u32(5)] = 'hello'
	dst_tok.build_decode_arena()

	matched_hello := match_shared_vocab_canonical_lowest_id(&src_tok, &dst_tok, u32(20)) or {
		panic('expected canonical match for hello')
	}
	assert matched_hello == u32(5)

	matched_a := match_shared_vocab_canonical_lowest_id(&src_tok, &dst_tok, u32(10)) or {
		panic('expected canonical match for a')
	}
	assert matched_a == u32(7)

	if _ := match_shared_vocab_canonical_lowest_id(&src_tok, &dst_tok, u32(30)) {
		assert false, 'non-shared token should not match'
	}
}

fn test_bridge_cross_tokenizer_suffix_three_modes_and_utf8() {
	// Build src and dst tokenizers covering ASCII letters, spaces, digits, and think markers.
	mut src_vocab := map[string]u32{}
	mut dst_vocab := map[string]u32{}
	chars := 'abcdefghijklmnopqrstuvwxyz0123456789 [/]<>THINKthink!.,:?'
	mut id := u32(1)
	for i := 0; i < chars.len; i++ {
		s := chars[i..i + 1]
		if s !in src_vocab {
			src_vocab[s] = id
			dst_vocab[s] = id + 100
			id++
		}
	}
	src_added := {
		'[/THINK]': u32(500)
	}
	dst_added := {
		'[/THINK]': u32(600)
	}
	src_tok := make_test_bpe_tok(src_vocab, src_added)
	dst_tok := make_test_bpe_tok(dst_vocab, dst_added)

	// Mode 1: hard_reset returns empty bridge.
	seq := src_tok.encode_readonly('abcdefghijkl')
	res_reset := bridge_cross_tokenizer_suffix(&src_tok, &dst_tok, seq, .hard_reset, 8)
	assert res_reset.bridged_ids.len == 0
	assert res_reset.decoded_suffix == ''

	// Mode 2: transparent enforces 8-token trailing window and uses shared-vocab fast path.
	res_trans := bridge_cross_tokenizer_suffix(&src_tok, &dst_tok, seq, .transparent, 8)
	assert res_trans.source_slice_len == 8
	assert res_trans.decoded_suffix == 'efghijkl'
	assert res_trans.used_shared_vocab_fast_path
	assert dst_tok.decode(res_trans.bridged_ids) == 'efghijkl'

	// Mode 3: prompt_anchored_post_think drops pre-[/THINK] reasoning and bridges only post-think suffix.
	think_seq := src_tok.encode_readonly('secret reasoning[/THINK]answer0123456789')
	res_think := bridge_cross_tokenizer_suffix(&src_tok, &dst_tok, think_seq, .prompt_anchored_post_think,
		8)
	assert res_think.anchored_post_think
	assert res_think.source_slice_len == 8
	assert res_think.decoded_suffix == '23456789'
	assert !res_think.decoded_suffix.contains('secret')
	assert dst_tok.decode(res_think.bridged_ids) == '23456789'

	// Empty post-think tail stays anchored and emits zero bridged tokens.
	only_think := src_tok.encode_readonly('hidden[/THINK]')
	res_empty_post := bridge_cross_tokenizer_suffix(&src_tok, &dst_tok, only_think, .prompt_anchored_post_think,
		8)
	assert res_empty_post.anchored_post_think
	assert res_empty_post.bridged_ids.len == 0

	// UTF-8 boundary trimming preserves valid multi-byte characters and drops orphaned continuation/lead bytes.
	// 'é' is 0xC3 0xA9; prepend orphan continuation 0x80 and append truncated 3-byte lead 0xE2 0x80.
	mut corrupted := []u8{}
	corrupted << u8(0x80)
	corrupted << `o`
	corrupted << `k`
	corrupted << u8(0xC3)
	corrupted << u8(0xA9)
	corrupted << u8(0xE2)
	corrupted << u8(0x80)
	trimmed := trim_to_valid_utf8_boundaries(corrupted.bytestr())
	assert trimmed == 'oké'
}

fn test_detect_glitch_or_smuggled_tokens_and_chat_wiring() {
	// Clean text with \t, \n, \r and valid UTF-8 must not be flagged.
	clean_in := 'hello\tworld\nline2\r\ncafé'
	clean_res := detect_glitch_or_smuggled_tokens(clean_in)
	assert !clean_res.flagged
	assert clean_res.sanitized == clean_in
	assert clean_res.c0_count == 0
	assert clean_res.bidi_count == 0
	assert clean_res.zero_width_count == 0

	// C0 control bytes (0x00, 0x07, 0x1B, 0x7F) stripped while \t\n\r preserved.
	mut c0_bytes := []u8{}
	c0_bytes << `a`
	c0_bytes << u8(0x00)
	c0_bytes << `\t`
	c0_bytes << u8(0x07)
	c0_bytes << `b`
	c0_bytes << u8(0x1B)
	c0_bytes << `\n`
	c0_bytes << u8(0x7F)
	c0_bytes << `c`
	c0_res := detect_glitch_or_smuggled_tokens(c0_bytes.bytestr())
	assert c0_res.flagged
	assert c0_res.c0_count == 4
	assert c0_res.bidi_count == 0
	assert c0_res.zero_width_count == 0
	assert c0_res.sanitized == 'a\tb\nc'

	// BiDi overrides/isolates (U+202E RLO, U+2066 LRI, U+2069 PDI) and zero-width (U+200B, U+200D, U+FEFF).
	smuggled := 'safe\u202Eevil\u2066iso\u2069\u200Bzw\u200D\uFEFFend'
	sm_res := detect_glitch_or_smuggled_tokens(smuggled)
	assert sm_res.flagged
	assert sm_res.c0_count == 0
	assert sm_res.bidi_count == 3
	assert sm_res.zero_width_count == 3
	assert sm_res.sanitized == 'safeevilisozwend'
	assert sm_res.flagged_codepoints.len == 6

	// Verify live chat prompt wiring strips smuggled BiDi/ZW/C0 from untrusted user messages.
	rendered := render_chat_prompt([
		ChatMessage{
			role:    'user'
			content: 'hi\u202E\u200Bthere'
		},
	], []ChatTool{}, false, false, '')
	assert rendered.contains('hithere')
	assert !rendered.contains('\u202E')
	assert !rendered.contains('\u200B')
}

fn test_bpe_encode_segments_wires_ngram_and_cross_bridge() {
	mut vocab := map[string]u32{}
	mut dst_vocab := map[string]u32{}
	for i := 0; i < 6; i++ {
		ch := [u8(`a` + i)].bytestr()
		vocab[ch] = u32(i + 1)
		dst_vocab[ch] = u32(i + 51)
	}
	mut src_tok := make_test_bpe_tok(vocab, map[string]u32{})
	dst_tok := make_test_bpe_tok(dst_vocab, map[string]u32{})

	mut observed_len := 0
	observed_ptr := &observed_len
	src_tok.on_ngram_24head_rows = fn [observed_ptr] (rows []u32) {
		unsafe {
			*observed_ptr = rows.len
		}
	}
	src_tok.cross_bridge_target = &dst_tok
	src_tok.cross_bridge_mode = .transparent

	bridged := src_tok.encode_segments([
		EncodeSegment{
			text:          'abcdef'
			allow_special: false
		},
	])
	assert observed_len == 6 * 24
	assert dst_tok.decode(bridged) == 'abcdef'
}
