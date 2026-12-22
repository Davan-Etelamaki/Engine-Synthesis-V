// Scope: Unit tests for fixed-buffer BPE merge, inline pretoken packing/cache insertion, reasoning prompt formatting, and Tekken encode_plain.
// Targets: bpe_merge_short_fixed, pack_inline_tokens_fixed, put_str_fixed, format_reasoning_instructions, TekkenTokenizer.encode_plain.
// Invariants: fixed-buffer merge matches slice merge exactly; inline packing round-trips 1..4 ids; encode_plain never matches specials.
// Roofline: O(n^2) bounded n<=16 stack merge; O(1) cache pack/put; O(len) Tekken chunk encoding.
module tokenizer

fn test_bpe_merge_short_fixed_matches_slice_merge() {
	entries := [
		PairMergeEntry{left: 1, right: 2, rank: 0, merged_id: 100},
		PairMergeEntry{left: 100, right: 3, rank: 1, merged_id: 101},
		PairMergeEntry{left: 3, right: 4, rank: 2, merged_id: 102},
	]
	tbl := new_pair_rank_table(entries) or { panic(err) }

	mut out := [16]u32{}
	mut inp := [16]u32{}
	assert bpe_merge_short_fixed(&tbl, inp, 0, mut out) == 0

	inp[0] = 42
	assert bpe_merge_short_fixed(&tbl, inp, 1, mut out) == 1
	assert out[0] == 42

	// Multi-step rank-ordered merge: [1, 2, 3, 4] -> [100, 3, 4] -> [101, 4].
	inp[0] = 1
	inp[1] = 2
	inp[2] = 3
	inp[3] = 4
	cnt := bpe_merge_short_fixed(&tbl, inp, 4, mut out)
	assert cnt == 2
	assert out[0] == 101
	assert out[1] == 4

	mut ref_out := [16]u32{}
	ref_cnt := bpe_merge_short_into(&tbl, [u32(1), 2, 3, 4], mut ref_out)
	assert cnt == ref_cnt
	assert out[0] == ref_out[0] && out[1] == ref_out[1]

	// Unmergeable sequence passes through unchanged.
	inp[0] = 9
	inp[1] = 8
	inp[2] = 7
	assert bpe_merge_short_fixed(&tbl, inp, 3, mut out) == 3
	assert out[0] == 9 && out[1] == 8 && out[2] == 7
}

fn test_pack_inline_tokens_fixed_and_put_str_fixed() {
	mut ids := [16]u32{}
	_, _, ok0 := pack_inline_tokens_fixed(ids, 0)
	assert !ok0
	_, _, ok5 := pack_inline_tokens_fixed(ids, 5)
	assert !ok5
	ids[0] = short_cache_inline_tok0_limit
	_, _, ok_lim := pack_inline_tokens_fixed(ids, 1)
	assert !ok_lim

	ids[0] = 11
	ids[1] = 22
	ids[2] = 33
	ids[3] = 44
	val, ext, ok := pack_inline_tokens_fixed(ids, 4)
	assert ok
	assert unpack_inline_tokens(val, ext) == [u32(11), 22, 33, 44]

	mut cache := new_short_pretoken_cache(4)
	assert !cache.put_str_fixed('', ids, 1)
	assert !cache.put_str_fixed('toolongstring123', ids, 1)
	assert !cache.put_str_fixed('a', ids, 0)
	assert !cache.put_str_fixed('a', ids, 17)

	// Inline entry (n=3).
	assert cache.put_str_fixed('cat', ids, 3)
	assert (cache.get_str('cat') or { []u32{} }) == [u32(11), 22, 33]

	// Spilled entry (n=6) into token_arena.
	for i := 0; i < 6; i++ {
		ids[i] = u32(500 + i)
	}
	assert cache.put_str_fixed('abcdef', ids, 6)
	assert (cache.get_str('abcdef') or { []u32{} }) == [u32(500), 501, 502, 503, 504, 505]

	// Trigger resize beyond initial 4-slot load factor.
	for k := 0; k < 8; k++ {
		ids[0] = u32(k + 1)
		assert cache.put_str_fixed('k${k}', ids, 1)
	}
	for k := 0; k < 8; k++ {
		assert (cache.get_str('k${k}') or { []u32{} }) == [u32(k + 1)]
	}
}

fn test_format_reasoning_instructions() {
	assert format_reasoning_instructions(false, 'low') == ''
	assert format_reasoning_instructions(false, 'high') == ''
	assert format_reasoning_instructions(true, '') == ''
	assert format_reasoning_instructions(true, 'medium') == ''
	low := format_reasoning_instructions(true, '  LOW  ')
	assert low.contains('low') && low.contains('brief')
	high := format_reasoning_instructions(true, 'high')
	xhigh := format_reasoning_instructions(true, 'xhigh')
	assert high == xhigh
	assert xhigh.contains('xhigh')
}

fn test_tekken_encode_plain() {
	tok := TekkenTokenizer{
		config:             TekkenConfig{
			pattern: tekken_v15_pattern
		}
		num_special_tokens: 10
		special_to_id:      {'<s>': u32(1)}
		id_to_special:      {u32(1): '<s>'}
		special_by_first:   {u8(`<`): ['<s>']}
		bytes_to_rank:      {
			'a':   0
			'b':   1
			'ab':  2
			'<':   3
			's':   4
			'>':   5
			'<s>': 6
		}
		rank_to_bytes:      {
			0: 'a'.bytes()
			1: 'b'.bytes()
			2: 'ab'.bytes()
			3: '<'.bytes()
			4: 's'.bytes()
			5: '>'.bytes()
			6: '<s>'.bytes()
		}
	}
	assert tok.encode_plain('') == []u32{}
	// Direct hit for 'ab' (10+2=12) repeated twice hits chunk path.
	assert tok.encode_plain('ab') == [u32(12)]
	// Special token text '<s>' must NOT map to special ID 1 in encode_plain; it encodes as plain bytes.
	got := tok.encode_plain('<s>')
	assert u32(1) !in got
	assert got == [u32(13), u32(14), u32(15)]
}
