// Scope: Unicode normalization, tiered BPE merging, and prefix-trie grammar masking equivalence.
// Targets: NFC/combining marks, added tokens, 3-tier BPE merge tables, JSON/GBNF trie masks, and DoS caps.
// Invariants: bit-for-bit parity vs reference BPE across 600 sequences and exact O(V) grammar mask match.
module main

import cognition
import tokenizer

// Reference O(L^2) BPE merge oracle for bit-for-bit verification of tiered PairRankTable merges.
fn reference_bpe_merge_oracle(init_ids []u32, pair_merges map[u64]u64) []u32 {
	if init_ids.len <= 1 || pair_merges.len == 0 {
		return init_ids.clone()
	}
	mut cur := init_ids.clone()
	for cur.len > 1 {
		mut best_rank := u32(0xffffffff)
		mut best_pos := -1
		mut best_mid := u32(0)
		for i := 0; i < cur.len - 1; i++ {
			key := (u64(cur[i]) << 32) | u64(cur[i + 1])
			if packed := pair_merges[key] {
				rk := u32(packed >> 32)
				if rk < best_rank {
					best_rank = rk
					best_pos = i
					best_mid = u32(packed & 0xffffffff)
				}
			}
		}
		if best_pos < 0 {
			break
		}
		mut nxt := []u32{cap: cur.len - 1}
		for i := 0; i < cur.len; i++ {
			if i == best_pos {
				nxt << best_mid
				i++
			} else {
				nxt << cur[i]
			}
		}
		cur = nxt.clone()
	}
	return cur
}

// Reference O(V) GBNF mask oracle for exact bit-for-bit verification of TokenizerPrefixTree DFS.
fn reference_gbnf_mask_oracle(g &cognition.GbnfGrammar, st cognition.GbnfState, vocab []string) cognition.VocabBitmask {
	mut mask := cognition.new_vocab_bitmask(vocab.len)
	for id, tok in vocab {
		if tok.len == 0 {
			continue
		}
		mut cur := st
		mut ok := true
		for i := 0; i < tok.len; i++ {
			nxt := g.advance_byte(cur, tok[i]) or {
				ok = false
				break
			}
			cur = nxt
		}
		if ok {
			mask.set_allowed(id)
		}
	}
	return mask
}

// ============================================================================
// 1. Unicode Combining-Mark Pretokenizer, U+017F Folding, NFC, ignore_merges, AddedToken
// ============================================================================

fn test_proof_unicode_combining_marks_and_contraction_folding() {
	// Combining marks (Mn, Mc, Me) must be classified as marks, not punctuation.
	assert tokenizer.is_unicode_combining_mark(rune(0x0301)) // COMBINING ACUTE ACCENT (Mn)
	assert tokenizer.is_unicode_combining_mark(rune(0x093E)) // DEVANAGARI VOWEL SIGN AA (Mc)
	assert tokenizer.is_unicode_combining_mark(rune(0x20DD)) // COMBINING ENCLOSING CIRCLE (Me)
	assert tokenizer.is_unicode_combining_mark(rune(0x064E)) // ARABIC FATHA (Mn)
	assert !tokenizer.is_unicode_combining_mark(`a`)
	assert !tokenizer.is_unicode_combining_mark(`!`)

	assert tokenizer.is_letter_or_mark(`a`)
	assert tokenizer.is_letter_or_mark(rune(0x0301))
	assert !tokenizer.is_letter_or_mark(`!`)

	assert tokenizer.is_punct_excluding_marks(`!`)
	assert !tokenizer.is_punct_excluding_marks(rune(0x0301))
	assert !tokenizer.is_punct_excluding_marks(` `)
	assert !tokenizer.is_punct_excluding_marks(`5`)

	// Decomposed NFD "cafe\u0301" keeps combining acute joined to the letter run.
	nfd_cafe := 'cafe' + rune(0x0301).str() + '!'
	pieces := tokenizer.pretokenize_unicode_marks(nfd_cafe)
	assert pieces.len == 2
	assert pieces[0] == 'cafe' + rune(0x0301).str()
	assert pieces[1] == '!'

	// Standalone combining mark run is treated as [\p{L}\p{M}]+, not absorbed into punctuation.
	standalone := '!' + rune(0x0301).str() + rune(0x0308).str()
	sp := tokenizer.pretokenize_unicode_marks(standalone)
	assert sp.len == 1
	assert sp[0] == standalone // optional 1-char non-[\r\n\p{L}\p{M}\p{N}] prefix + mark run

	// U+017F (LATIN SMALL LETTER LONG S) case-folds to 's' in contractions.
	long_s_runes := [`'`, rune(0x017F), ` `]
	assert tokenizer.match_contraction_folded(long_s_runes, 0) == 2
	assert tokenizer.match_contraction_folded("'RE".runes(), 0) == 3
	assert tokenizer.match_contraction_folded("'ll".runes(), 0) == 3
	assert tokenizer.match_contraction_folded("'x".runes(), 0) == 0

	long_s_text := "it'" + rune(0x017F).str() + ' fine'
	ls_pieces := tokenizer.pretokenize_unicode_marks(long_s_text)
	assert ls_pieces == ['it', "'" + rune(0x017F).str(), ' fine']
}

fn test_proof_nfc_fast_path_and_normalization() {
	// Zero-alloc ASCII fast path.
	assert tokenizer.is_ascii_only('Hello, world 123!')
	assert !tokenizer.is_ascii_only('café')
	assert tokenizer.is_nfc_fast('plain ascii')
	assert tokenizer.normalize_nfc_fast('plain ascii') == 'plain ascii'

	// Already-NFC text stays untouched.
	nfc_cafe := 'caf' + rune(0x00E9).str()
	assert tokenizer.is_nfc_fast(nfc_cafe)
	assert tokenizer.normalize_nfc_fast(nfc_cafe) == nfc_cafe

	// NFD decomposed accents compose to NFC.
	nfd_cafe := 'cafe' + rune(0x0301).str()
	assert !tokenizer.is_nfc_fast(nfd_cafe)
	assert tokenizer.normalize_nfc_fast(nfd_cafe) == nfc_cafe

	// Canonical combining class reordering (CCC 230 before CCC 220 -> CCC 220 then CCC 230).
	misordered := 'a' + rune(0x0301).str() + rune(0x0323).str()
	assert !tokenizer.is_nfc_fast(misordered)
	reordered := tokenizer.normalize_nfc_fast(misordered)
	// After reordering: 'a' + U+0323 (below, CCC 220) + U+0301 (above, CCC 230),
	// and since U+0323 has lower CCC than U+0301, U+0301 composes with 'a' -> U+00E1 + U+0323.
	assert reordered == rune(0x00E1).str() + rune(0x0323).str()

	// Hangul Jamo L + V + T canonical composition: U+1112 + U+1161 + U+11AB -> U+D55C ('한').
	nfd_hangul := rune(0x1112).str() + rune(0x1161).str() + rune(0x11AB).str()
	assert !tokenizer.is_nfc_fast(nfd_hangul)
	assert tokenizer.normalize_nfc_fast(nfd_hangul) == rune(0xD55C).str()
}

fn test_proof_added_token_lstrip_rstrip_and_ignore_merges() {
	ac := tokenizer.new_added_token_automaton({
		'<|sep|>':     u32(900)
		'<|sep|>long': u32(901)
	})
	assert ac.has_entries

	// Exact match for `<|sep|>` in text.
	text_sep := 'hello <|sep|> world'
	s1, e1, id1 := ac.find_next_leftmost_longest(text_sep, 0)
	assert s1 == 6 && e1 == 13 && id1 == 900 && text_sep[s1..e1] == '<|sep|>'

	// Leftmost-longest match prefers `<|sep|>long` over `<|sep|>`.
	text_long := 'a <|sep|>long b'
	s2, e2, id2 := ac.find_next_leftmost_longest(text_long, 0)
	assert s2 == 2 && e2 == 13 && id2 == 901 && text_long[s2..e2] == '<|sep|>long'

	// No match returns (-1, -1, 0).
	s3, e3, id3 := ac.find_next_leftmost_longest('plain text', 0)
	assert s3 == -1 && e3 == -1 && id3 == 0

	// ignore_merges whole-word lookup bypasses BPE merges when enabled.
	mut vocab := map[string]u32{}
	mut byte_id := [256]u32{}
	mut has_byte_id := [256]bool{}
	for b := 0; b < 256; b++ {
		byte_id[b] = u32(b)
		has_byte_id[b] = true
	}
	vocab['hello'] = 5000
	entries := [
		tokenizer.PairMergeEntry{ left: u32(`h`), right: u32(`e`), rank: 0, merged_id: 300 },
		tokenizer.PairMergeEntry{ left: 300, right: u32(`l`), rank: 1, merged_id: 301 },
	]
	tbl := tokenizer.new_pair_rank_table_with_dense(entries, 64) or { panic(err.msg()) }
	whole := tokenizer.encode_pretoken_with_ignore_merges(vocab, &tbl, byte_id, has_byte_id,
		'hello', true)
	assert whole == [u32(5000)]

	merged := tokenizer.encode_pretoken_with_ignore_merges(vocab, &tbl, byte_id, has_byte_id,
		'hello', false)
	assert merged == [u32(301), u32(`l`), u32(`o`)]
}

// ============================================================================
// 2. Two-Level PairRankTable & Three-Tier BPE Merge Equivalence Proof
// ============================================================================

fn test_proof_pair_rank_table_dense_and_long_tail() {
	// Default 2048x2048 dense grid + long-tail IDs >= 2048 in 63-bit flat open-addressed table.
	mut entries := []tokenizer.PairMergeEntry{}
	// Dense pairs (both < 2048)
	entries << tokenizer.PairMergeEntry{ left: 10, right: 20, rank: 0, merged_id: 300 }
	entries << tokenizer.PairMergeEntry{ left: 2047, right: 2047, rank: 1, merged_id: 301 }
	// Long-tail pairs (>= 2048, up to 2^21 - 1)
	entries << tokenizer.PairMergeEntry{ left: 2048, right: 5, rank: 2, merged_id: 4000 }
	entries << tokenizer.PairMergeEntry{ left: 150000, right: 151935, rank: 3, merged_id: 152000 }
	entries << tokenizer.PairMergeEntry{ left: 2097150, right: 2097151, rank: 4, merged_id: 2097151 }

	tbl := tokenizer.new_pair_rank_table(entries) or { panic(err.msg()) }
	assert tbl.dense_prefix == tokenizer.default_dense_prefix
	assert tbl.dense.len == 2048 * 2048
	assert tbl.num_pairs == 5

	assert tbl.lookup_rank(10, 20) == 0 && tbl.lookup_merged(0) == 300
	assert tbl.lookup_rank(2047, 2047) == 1 && tbl.lookup_merged(1) == 301
	assert tbl.lookup_rank(2048, 5) == 2 && tbl.lookup_merged(2) == 4000
	assert tbl.lookup_rank(150000, 151935) == 3 && tbl.lookup_merged(3) == 152000
	assert tbl.lookup_rank(2097150, 2097151) == 4 && tbl.lookup_merged(4) == 2097151
	assert tbl.lookup_rank(10, 21) == tokenizer.pair_rank_none
	assert tbl.lookup_rank(2048, 6) == tokenizer.pair_rank_none
	assert tbl.lookup_rank(10, 20) == 0
	assert tbl.lookup_rank(150000, 151935) == 3

	// Sabotage arm: ID exceeding 21-bit bound must fail closed.
	mut bad := false
	_ = tokenizer.new_pair_rank_table_with_dense([
		tokenizer.PairMergeEntry{ left: u32(1) << 21, right: 1, rank: 0, merged_id: 2 },
	], 64) or {
		bad = true
		tokenizer.PairRankTable{}
	}
	assert bad
}

fn test_proof_tiered_bpe_merge_matches_reference_bit_for_bit() {
	// Build a deterministic merge table spanning both dense (< 64) and long-tail (>= 64) IDs.
	mut pair_merges := map[u64]u64{}
	mut rank := u32(0)
	mut next_id := u32(40)
	// Dense alphabet 0..31 merges into 40..120 (crossing dense_prefix=64 boundary into Level 2).
	mut rng := u64(0x123456789abcdef0)
	for _ in 0 .. 180 {
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		a := u32((rng >> 16) % u64(next_id))
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		b := u32((rng >> 16) % u64(next_id))
		key := (u64(a) << 32) | u64(b)
		if key !in pair_merges {
			pair_merges[key] = (u64(rank) << 32) | u64(next_id)
			rank++
			next_id++
		}
	}

	tbl := tokenizer.pair_rank_table_from_map(pair_merges, 64) or { panic(err.msg()) }
	mut scratch := tokenizer.BpeMergeScratch{}

	// Verify 600 randomized sequences covering all 3 tiers: n in [1..15], [16..32], [33..96].
	for trial := 0; trial < 600; trial++ {
		rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
		n := match trial % 3 {
			0 { int((rng >> 16) % 15) + 1 } // Tier 1: short stack (1..15)
			1 { int((rng >> 16) % 17) + 16 } // Tier 2: small stack (16..32)
			else { int((rng >> 16) % 64) + 33 } // Tier 3: scratch heap (33..96)
		}
		mut ids := []u32{len: n}
		for i := 0; i < n; i++ {
			rng = rng * u64(6364136223846793005) + u64(1442695040888963407)
			ids[i] = u32((rng >> 20) % 40)
		}
		expected := reference_bpe_merge_oracle(ids, pair_merges)
		got := tokenizer.bpe_merge_tiered(&tbl, ids)
		assert got == expected

		got_scratch := tokenizer.bpe_merge_tiered_with_scratch(&tbl, ids, mut scratch)
		assert got_scratch == expected

		if n <= tokenizer.short_merge_max {
			mut stack_out := [16]u32{}
			cnt := tokenizer.bpe_merge_short_into(&tbl, ids, mut stack_out)
			assert cnt == expected.len
			for k := 0; k < cnt; k++ {
				assert stack_out[k] == expected[k]
			}
			assert tokenizer.bpe_merge_short_stack(&tbl, ids) == expected
		} else if n <= tokenizer.small_merge_max {
			assert tokenizer.bpe_merge_small_stack(&tbl, ids) == expected
		} else {
			assert scratch.merge(&tbl, ids) == expected
		}
	}

	// Sabotage arm: corrupting a single dense entry causes divergence from the reference oracle.
	mut sabotaged := tokenizer.pair_rank_table_from_map(pair_merges, 64) or { panic(err.msg()) }
	mut found_div := false
	for k, v in pair_merges {
		a := u32(k >> 32)
		b := u32(k & 0xffffffff)
		if a < 64 && b < 64 {
			d_idx := (int(a) << sabotaged.dense_shift) | int(b)
			sabotaged.dense[d_idx] = tokenizer.pair_rank_none
			probe := [a, b]
			expected_p := reference_bpe_merge_oracle(probe, pair_merges)
			got_p := tokenizer.bpe_merge_tiered(&sabotaged, probe)
			assert expected_p == [u32(v & 0xffffffff)]
			assert got_p == probe
			found_div = true
			break
		}
	}
	assert found_div
}

// ============================================================================
// 3. TokenizerPrefixTree Exact Equivalence & O(L) Forced-Token Proof
// ============================================================================

fn build_synthetic_json_vocab() []string {
	mut vocab := []string{cap: 1500}
	// Single-byte tokens across printable ASCII + whitespace + control chars.
	for b := 0; b < 128; b++ {
		vocab << [u8(b)].bytestr()
	}
	// Multi-byte JSON structural, literal, number, escape, and prose tokens.
	specials := [
		'{"', '"}', '":', '",', '": "', '", "', '":true', '":false', '":null', '":123',
		'true', 'tru', 'false', 'fals', 'null', 'nul', '01', '-0', '-01', '123.45e-6',
		'\\n', '\\u00', '\\u0041', '\\uZZZZ', '\\x', '  ', '\n  ', '[]', '{}', '[{', '}]',
		'hello', 'world', 'name', 'value', 'status', 'ok', 'error', 'items', 'count',
		'{"name":"', '","count":', ',"active":true}', 'abc"def', 'foo\\', 'bar\n',
		'name', // intentional duplicate token string to prove multi-ID node storage
	]
	for s in specials {
		vocab << s
	}
	// Add 1,000 prose/identifier tokens to verify sublinear trie visitation on structural states.
	for i := 0; i < 1000; i++ {
		vocab << 'tok_${i}_word'
	}
	return vocab
}

fn test_proof_prefix_trie_json_mask_exact_equivalence() {
	vocab := build_synthetic_json_vocab()
	trie := cognition.new_tokenizer_prefix_tree(vocab)

	// Verify child_for_byte, node_token_ids, and intersect_byte_mask directly.
	root_brace := trie.child_for_byte(0, `{`)
	assert root_brace > 0
	assert trie.node_token_ids(root_brace).len >= 1
	assert trie.child_for_byte(0, 0xFE) == -1
	allowed_brace := [u64(0), u64(1) << u64(`{` - 64), 0, 0]!
	inter := trie.intersect_byte_mask(0, allowed_brace)
	assert inter[1] == (u64(1) << u64(`{` - 64))

	// Duplicate token string `'name'` must store both vocab IDs at the same terminal node.
	mut cur := 0
	for ch in 'name'.bytes() {
		cur = trie.child_for_byte(cur, ch)
		assert cur > 0
	}
	assert trie.node_token_ids(cur).len == 2

	// Test every distinct JsonGrammarFsm state against brute-force O(V) compile_json_mask!
	prefixes := [
		'',
		'{',
		'{"',
		'{"name',
		'{"name\\',
		'{"name\\u00',
		'{"name"',
		'{"name":',
		'{"name":t',
		'{"name":tr',
		'{"name":true',
		'{"name":0',
		'{"name":12',
		'{"name":12.',
		'{"name":12.3e',
		'{"name":12.3e-',
		'{"name":12.3e-4',
		'{"name":[',
		'{"name":[1,',
		'{"name":[1]}',
	]
	for p in prefixes {
		mut fsm := cognition.new_json_grammar_fsm()
		if p.len > 0 {
			assert fsm.feed_str(p)
		}
		// Verify json_fsm_allowed_bytes matches feed_byte for all 256 bytes!
		ab := cognition.json_fsm_allowed_bytes(fsm)
		for b_int := 0; b_int < 256; b_int++ {
			b := u8(b_int)
			mut probe := fsm
			ok := probe.feed_byte(b)
			bit_set := ((ab[b >> 6] >> u64(b & 63)) & u64(1)) != 0
			assert bit_set == ok
		}

		ref_mask := cognition.compile_json_mask(fsm, vocab)
		trie_mask, visited := trie.compile_json_mask_trie(fsm)
		assert trie_mask.words == ref_mask.words

		// On narrow structural states (e.g. expecting `:`), visited nodes must be << vocab.len.
		if p == '{"name"' {
			assert visited < 40
			assert visited * 20 < vocab.len
		}
	}

	// Sabotage arm: flipping one bit in trie_mask breaks bit-for-bit equality with oracle.
	mut fsm_root := cognition.new_json_grammar_fsm()
	ref_root := cognition.compile_json_mask(fsm_root, vocab)
	mut sab_root, _ := trie.compile_json_mask_trie(fsm_root)
	sab_root.words[0] ^= u32(1)
	assert sab_root.words != ref_root.words
}

fn test_proof_prefix_trie_gbnf_mask_and_forced_tokens() {
	vocab := build_synthetic_json_vocab()
	trie := cognition.new_tokenizer_prefix_tree(vocab)

	ebnf := 'root ::= "{\\"name\\":\\"" [a-z]+ "\\",\\"count\\":" [0-9]+ "}"\n'
	g := cognition.parse_gbnf(ebnf) or { panic(err.msg()) }
	st0 := g.new_state()

	// Exact equivalence of compile_gbnf_mask_trie vs O(V) reference scan across states.
	ref0 := reference_gbnf_mask_oracle(&g, st0, vocab)
	got0, visited0 := trie.compile_gbnf_mask_trie(&g, st0)
	assert got0.words == ref0.words
	assert visited0 < 30

	// Advance past forced prefix `{"name":"` and verify mask equivalence at the `[a-z]+` branch.
	mut st_val := st0
	for b in '{"name":"'.bytes() {
		st_val = g.advance_byte(st_val, b) or { panic('failed to advance forced prefix') }
	}
	ref_v := reference_gbnf_mask_oracle(&g, st_val, vocab)
	got_v, _ := trie.compile_gbnf_mask_trie(&g, st_val)
	assert got_v.words == ref_v.words

	// O(L) forced_tokens_gbnf must match O(L * V) GbnfGrammar.forced_tokens identically.
	ref_forced := g.forced_tokens(st0, vocab, 16)
	trie_forced := trie.forced_tokens_gbnf(&g, st0, 16)
	assert trie_forced.len > 0
	assert trie_forced == ref_forced

	// Direct forced_tokens_from_bytes check on `{"name":"`: must pick the single 9-byte token.
	direct := trie.forced_tokens_from_bytes('{"name":"'.bytes(), 8)
	assert direct.len == 1
	assert vocab[direct[0]] == '{"name":"'
}

// ============================================================================
// 4. Pre-Compile Grammar DoS Caps & Unsupported JSON Schema Keyword Reject-List
// ============================================================================

fn test_proof_grammar_dos_caps_and_reject_list() {
	limits := cognition.GrammarLimits{}

	// 1. Valid schema passes.
	valid_schema := '{"type":"object","properties":{"name":{"type":"string"},"if":{"type":"boolean"}},"required":["name"]}'
	r_ok := cognition.validate_json_schema_grammar(valid_schema, limits)
	assert r_ok.ok
	assert r_ok.err.kind == .none
	assert r_ok.nodes_visited > 0

	// 2. Cap 1: max_grammar_bytes (65536).
	oversize_bytes := '{"type":"string","description":"' + 'a'.repeat(cognition.max_grammar_bytes) + '"}'
	r_bytes := cognition.validate_json_schema_grammar(oversize_bytes, limits)
	assert !r_bytes.ok
	assert r_bytes.err.kind == .grammar_bytes_exceeded
	assert r_bytes.err.limit == cognition.max_grammar_bytes
	assert r_bytes.err.format_error_envelope().contains('"code":"grammar_limit_exceeded"')

	// 3. Cap 2: max_schema_depth (16) — 18 nested `items` must fail closed.
	mut deep_schema := '{"type":"string"}'
	for _ in 0 .. 18 {
		deep_schema = '{"type":"array","items":' + deep_schema + '}'
	}
	r_depth := cognition.validate_json_schema_grammar(deep_schema, limits)
	assert !r_depth.ok
	assert r_depth.err.kind == .schema_depth_exceeded
	assert r_depth.err.limit == cognition.max_schema_depth

	// 4. Cap 3: max_schema_traversal_depth (128) — deep unknown annotation subtree must fail closed.
	mut deep_annot := '1'
	for _ in 0 .. 135 {
		deep_annot = '[' + deep_annot + ']'
	}
	annot_schema := '{"type":"string","x-meta":' + deep_annot + '}'
	r_trav := cognition.validate_json_schema_grammar(annot_schema, limits)
	assert !r_trav.ok
	assert r_trav.err.kind == .schema_traversal_depth_exceeded
	assert r_trav.err.limit == cognition.max_schema_traversal_depth

	// 5. Cap 4: max_schema_nodes (16384) — wide shallow schema blocked quickly.
	tight_node_limits := cognition.GrammarLimits{
		max_bytes: 262144
		max_nodes: 16384
	}
	mut wide_parts := []string{cap: 17000}
	for i := 0; i < 17000; i++ {
		wide_parts << '"k${i}":1'
	}
	wide_schema := '{"type":"object","x-wide":{' + wide_parts.join(',') + '}}'
	r_nodes := cognition.validate_json_schema_grammar(wide_schema, tight_node_limits)
	assert !r_nodes.ok
	assert r_nodes.err.kind == .schema_nodes_exceeded
	assert r_nodes.err.limit == 16384

	// 6. Cap 5: max_regex_len (4096).
	assert cognition.validate_regex_grammar('^[a-z]{1,16}$', limits).ok
	r_regex := cognition.validate_regex_grammar('a'.repeat(cognition.max_regex_len + 1), limits)
	assert !r_regex.ok
	assert r_regex.err.kind == .regex_len_exceeded
	assert r_regex.err.limit == cognition.max_regex_len

	// 7. Cap 6: max_ebnf_len (8192).
	assert cognition.validate_ebnf_grammar('root ::= "ok"\n', limits).ok
	r_ebnf := cognition.validate_ebnf_grammar('a'.repeat(cognition.max_ebnf_len + 1), limits)
	assert !r_ebnf.ok
	assert r_ebnf.err.kind == .ebnf_len_exceeded
	assert r_ebnf.err.limit == cognition.max_ebnf_len

	// 8. Explicit unsupported-keyword reject-list (all 6 keywords must fail closed with exact JSON path).
	unsupported := ['\$dynamicRef', 'if', 'then', 'else', 'unevaluatedProperties', 'dependentSchemas']
	for kw in unsupported {
		assert cognition.is_unsupported_schema_keyword(kw)
		bad_schema := '{"type":"object","properties":{"user":{"type":"object","' + kw + '":{}}}}'
		res := cognition.validate_json_schema_grammar(bad_schema, limits)
		assert !res.ok
		assert res.err.kind == .unsupported_keyword
		assert res.err.code == 'unsupported_field'
		assert res.err.param == '$.properties.user.' + kw
		env := res.err.format_error_envelope()
		assert env.contains('"type":"invalid_request_error"')
		assert env.contains('"code":"unsupported_field"')
		assert env.contains('"param":"$.properties.user.' + kw + '"')
	}
	assert !cognition.is_unsupported_schema_keyword('properties')
	assert !cognition.is_unsupported_schema_keyword('required')

	// 9. External $ref rejected; internal acyclic $ref accepted; circular $ref rejected.
	ext_ref := '{"\$ref":"https://example.com/schema.json"}'
	r_ext := cognition.validate_json_schema_grammar(ext_ref, limits)
	assert !r_ext.ok
	assert r_ext.err.kind == .external_ref_rejected

	acyclic_ref := '{"\$defs":{"A":{"type":"string"}},"properties":{"x":{"\$ref":"#/\$defs/A"}}}'
	assert cognition.validate_json_schema_grammar(acyclic_ref, limits).ok

	cyclic_ref := '{"\$defs":{"A":{"\$ref":"#/\$defs/B"},"B":{"\$ref":"#/\$defs/A"}},"properties":{"x":{"\$ref":"#/\$defs/A"}}}'
	r_cyc := cognition.validate_json_schema_grammar(cyclic_ref, limits)
	assert !r_cyc.ok
	assert r_cyc.err.kind == .cyclic_ref_rejected
}
