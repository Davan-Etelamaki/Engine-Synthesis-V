// Scope: Positive and sabotage tests for trailing-whitespace/punctuation
// BPE split-boundary healing (bounded <= 4 probes, exact UTF-8 byte-prefix
// equality, 5-token/9-token split keys, and splice_edit_lookup integration).
module replay

const test_bpe_vocab = [
	'<pad>', // 0
	'UUID', // 1
	' ', // 2
	'UUID ', // 3
	'abc', // 4
	'123', // 5
	'key', // 6
	' val', // 7
	'key_1', // 8
	'0', // 9
	'a', // 10
	'b', // 11
	'c', // 12
	'd', // 13
	'e', // 14
	'f', // 15
	'g', // 16
	'h', // 17
	' next', // 18
	':', // 19
	'x', // 20
	'end', // 21
	'a b', // 22
	' val2', // 23
]

fn vocab_bpe_decode(tok u32) string {
	idx := int(tok)
	if idx < 0 || idx >= test_bpe_vocab.len {
		return ''
	}
	return test_bpe_vocab[idx]
}

// Greedy longest-match encoder reproducing merged BPE tokens like "UUID ".
fn vocab_bpe_encode(s string) []u32 {
	mut out := []u32{}
	mut pos := 0
	for pos < s.len {
		mut best_id := u32(0)
		mut best_len := 0
		for id := 1; id < test_bpe_vocab.len; id++ {
			piece := test_bpe_vocab[id]
			if piece.len > best_len && pos + piece.len <= s.len
				&& s[pos..pos + piece.len] == piece {
				best_id = u32(id)
				best_len = piece.len
			}
		}
		if best_len == 0 {
			return []u32{}
		}
		out << best_id
		pos += best_len
	}
	return out
}

fn vocab_bpe_tok() BoundaryTokenizer {
	return BoundaryTokenizer{
		has_hooks:  true
		decode_tok: vocab_bpe_decode
		encode_str: vocab_bpe_encode
	}
}

fn test_boundary_heal_uuid_key_and_long_split_keys() {
	tok := vocab_bpe_tok()

	// 1. "UUID" + " " (split) vs "UUID " (merged) + continuation "abc", "123".
	uuid_corpus := [u32(3), 4, 5] // ["UUID ", "abc", "123"]
	uuid_query := [u32(1), 2] // ["UUID", " "]
	res_uuid := heal_trailing_boundary_match(uuid_corpus, uuid_query, 0, 2, 4, tok)
	assert res_uuid.matched && res_uuid.reason == 'healed_resplit'
	assert res_uuid.probes_used >= 1 && res_uuid.probes_used <= max_boundary_probes
	assert res_uuid.healed_bytes == 'UUID '
	assert res_uuid.continuation == [u32(4), 5]

	// 2. ["key", " "] vs ["key", " val"] (trailing space merged into continuation token).
	key_corpus := [u32(6), 7, 21] // ["key", " val", "end"]
	key_query := [u32(6), 2] // ["key", " "]
	res_key := heal_trailing_boundary_match(key_corpus, key_query, 0, 2, 4, tok)
	assert res_key.matched && res_key.reason == 'healed_prefix_merge'
	assert res_key.probes_used >= 1 && res_key.probes_used <= max_boundary_probes
	assert res_key.healed_bytes.starts_with('key ')
	assert res_key.continuation == [u32(7), 21]

	// 3. 5-token split key: ["a", "b", "c", "d", " "] vs ["a", "b", "c", "d", " next", "end"].
	c5 := [u32(10), 11, 12, 13, 18, 21]
	q5 := [u32(10), 11, 12, 13, 2]
	r5 := heal_trailing_boundary_match(c5, q5, 0, 5, 4, tok)
	assert r5.matched && r5.probes_used <= max_boundary_probes
	assert r5.healed_bytes.starts_with('abcd ')
	assert r5.continuation == [u32(18), 21]

	// 4. 9-token split key: ["a","b","c","d","e","f","g","h"," "] vs merged " next" continuation.
	c9 := [u32(10), 11, 12, 13, 14, 15, 16, 17, 18, 21]
	q9 := [u32(10), 11, 12, 13, 14, 15, 16, 17, 2]
	r9 := heal_trailing_boundary_match(c9, q9, 0, 9, 4, tok)
	assert r9.matched && r9.probes_used <= max_boundary_probes
	assert r9.healed_bytes.starts_with('abcdefgh ')
	assert r9.continuation == [u32(18), 21]

	// 5. Does not fire when primary_match_len >= min_match.
	r_skip := heal_trailing_boundary_match(uuid_corpus, uuid_query, 2, 2, 4, tok)
	assert !r_skip.matched && r_skip.reason == 'primary_sufficient' && r_skip.probes_used == 0

	// 6. End-to-end splice_edit_lookup_with_boundary_heal wiring recovers a primary miss.
	sp := splice_edit_lookup_with_boundary_heal(c5, q5, 0, 5, 8, 4, 2, []u32{}, tok)
	assert sp.spliced && sp.tokens == [u32(18), 21] && sp.bypass_gpu_drafter
	// Without tokenizer hook, exact primary lookup misses cleanly.
	sp_none := splice_edit_lookup(c5, q5, 0, 5, 8, 4, 2, []u32{})
	assert !sp_none.spliced && sp_none.tokens.len == 0
}

fn test_boundary_heal_sabotage_and_cross_word_rejection() {
	tok := vocab_bpe_tok()

	// Cross-word mismatch: query ["key_1", " "] must NOT match corpus ["key_1", "0"] ("key_10").
	cross_corpus := [u32(8), 9, 21] // ["key_1", "0", "end"]
	cross_query := [u32(8), 2] // ["key_1", " "]
	res_cross := heal_trailing_boundary_match(cross_corpus, cross_query, 0, 2, 4, tok)
	assert !res_cross.matched
	assert res_cross.probes_used <= max_boundary_probes

	// Non-whitespace/non-punctuation suffix must NOT activate healing.
	res_non_ws := heal_trailing_boundary_match([u32(8), 9, 21], [u32(8), 20], 0, 2, 4, tok)
	assert !res_non_ws.matched && res_non_ws.reason == 'not_boundary_tail'
	assert res_non_ws.probes_used == 0

	// Sabotage control: dropping UTF-8 equality check on the prefix-anchor match
	// would falsely accept ["key_1", "0"], whereas verify_healed_utf8_prefix rejects it RED.
	raw_prefix_hit := find_latest_token_match(cross_corpus, [u32(8)], true)
	assert raw_prefix_hit == 1, 'sabotage setup expects raw token prefix ["key_1"] to match at pos 1'
	utf8_ok, _ := verify_healed_utf8_prefix(cross_corpus, 0, raw_prefix_hit, 'key_1 ', true, vocab_bpe_decode)
	assert !utf8_ok, 'UTF-8 byte-prefix guard must reject "key_1 " vs "key_10"'

	// Probe cap invariant even when every probe misses.
	miss_res := heal_trailing_boundary_match([u32(20), 21], [u32(10), 11, 12, 2], 0, 4, 4, tok)
	assert !miss_res.matched && miss_res.probes_used <= max_boundary_probes
}
