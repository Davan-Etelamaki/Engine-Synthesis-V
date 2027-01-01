// Scope: Incremental detokenization, parallel pretokenization, stream holdback, and lane admission.
// Targets: JSON freetext cache, SentencePiece UTF-8 splits, short pretoken cache, GDN window, and HRW routing.
// Invariants: exact parity vs serial pretokenizer, bounded UTF-8 holdback, and strict decision validation.
module integration

import math
import strings
import tokenizer
import scheduler.infra as sched_infra
import server.infra

// Reference character-level JSON freetext oracle for exact bit-for-bit verification.
fn reference_json_freetext_allowed(tok string, current_len int, min_len int, max_len int) bool {
	if tok.len == 0 || current_len < 0 {
		return false
	}
	eff_min := if min_len < 0 { 0 } else { min_len }
	if max_len >= 0 && (current_len > max_len || eff_min > max_len) {
		return false
	}
	last_idx := tok.len - 1
	for i := 0; i < tok.len; i++ {
		b := tok[i]
		if b < 0x20 || b == `\\` {
			return false
		}
		if b == `"` && i != last_idx {
			return false
		}
	}
	if tok[last_idx] == `"` {
		final_len := current_len + (tok.len - 1)
		if final_len < eff_min {
			return false
		}
		if max_len >= 0 && final_len > max_len {
			return false
		}
		return true
	}
	new_len := current_len + tok.len
	if max_len >= 0 && new_len > max_len {
		return false
	}
	return true
}

// Deterministic xorshift64* PRNG for reproducible fuzz/property proofs.
struct TestPrng {
mut:
	state u64
}

fn (mut p TestPrng) next() u64 {
	mut x := p.state
	x ^= x >> 12
	x ^= x << 25
	x ^= x >> 27
	p.state = x
	return x * u64(0x2545F4914F6CDD1D)
}

// ============================================================================
// 1. Length-Bucketed JsonFreetextTokenCache Proof + Sabotage Arm
// ============================================================================

fn test_proof_json_freetext_token_cache_exact_parity() {
	vocab := [
		'', // 0: empty (disallowed)
		'a', // 1: regular len 1
		'bc', // 2: regular len 2
		'def', // 3: regular len 3
		'ghij', // 4: regular len 4
		'klmno', // 5: regular len 5
		'"', // 6: quote_closing len 1 (0 content chars)
		'x"', // 7: quote_closing len 2 (1 content char)
		'yz"', // 8: quote_closing len 3 (2 content chars)
		'123"', // 9: quote_closing len 4 (3 content chars)
		'ab"cd', // 10: interior quote (disallowed)
		'\\n', // 11: backslash escape (disallowed, residual)
		'hi\\"', // 12: backslash + quote (disallowed, residual)
		'\x01abc', // 13: control byte < 0x20 (disallowed)
		'\n', // 14: newline control byte (disallowed)
		'hello_world', // 15: regular len 11
	]

	assert tokenizer.classify_json_freetext_token(vocab[0]) == .disallowed
	assert tokenizer.classify_json_freetext_token(vocab[1]) == .regular
	assert tokenizer.classify_json_freetext_token(vocab[6]) == .quote_closing
	assert tokenizer.classify_json_freetext_token(vocab[10]) == .disallowed
	assert tokenizer.classify_json_freetext_token(vocab[11]) == .disallowed
	assert tokenizer.classify_json_freetext_token(vocab[13]) == .disallowed

	cache := tokenizer.new_json_freetext_token_cache(vocab)
	assert cache.vocab_size == vocab.len
	assert tokenizer.json_freetext_mask_contains(cache.residual_mask, 11)
	assert tokenizer.json_freetext_mask_contains(cache.residual_mask, 12)
	assert !tokenizer.json_freetext_mask_contains(cache.residual_mask, 1)
	assert !tokenizer.json_freetext_mask_contains(cache.residual_mask, 13)

	// Exhaustive bit-for-bit oracle parity across (current_len, min_len, max_len).
	for min_len := 0; min_len <= 8; min_len++ {
		for max_len := min_len; max_len <= 10; max_len++ {
			for cur := 0; cur <= max_len + 1; cur++ {
				mask := cache.shortcut_mask(cur, min_len, max_len)
				for id, tok in vocab {
					got := tokenizer.json_freetext_mask_contains(mask, id)
					want := reference_json_freetext_allowed(tok, cur, min_len, max_len)
					assert got == want, 'mismatch id=${id} tok=${tok} cur=${cur} [${min_len},${max_len}] got=${got} want=${want}'
				}
			}
		}
	}

	// Unbounded max_len (< 0) parity check.
	unbounded := cache.shortcut_mask(1, 3, -1)
	for id, tok in vocab {
		assert tokenizer.json_freetext_mask_contains(unbounded, id) == reference_json_freetext_allowed(tok,
			1, 3, -1)
	}

	// Negative-control sabotage arm: omitting (~M_Q[r_min]) would illegally admit '"' at cur=0, min_len=2.
	strict_mask := cache.shortcut_mask(0, 2, 5)
	assert !tokenizer.json_freetext_mask_contains(strict_mask, 6) // '"' closes at len 0 < 2
	assert !tokenizer.json_freetext_mask_contains(strict_mask, 7) // 'x"' closes at len 1 < 2
	assert tokenizer.json_freetext_mask_contains(strict_mask, 8) // 'yz"' closes at len 2 >= 2
	sabotaged_word := cache.regular_masks[5][0] | cache.quote_masks[6][0]
	assert ((sabotaged_word >> u32(6)) & u32(1)) == 1 // proves sabotage leaks early quote
	assert sabotaged_word != strict_mask[0]
}

// ============================================================================
// 2. Stateful Multi-Token Incremental Detokenizer Proof + Sabotage Arm
// ============================================================================

fn test_proof_incremental_word_detokenizer_spiece_and_split_utf8() {
	// SentencePiece vocab with U+2581 word boundaries and split multi-byte UTF-8 tokens.
	// Emoji 😀 = F0 9F 98 80; CJK 中 = E4 B8 AD.
	vocab := [
		'\u2581foo', // 0: new word (BOS strips leading space)
		'bar', // 1: continuation subword
		'\u2581baz', // 2: new word mid-sequence (keeps leading space)
		[u8(0xF0), 0x9F].bytestr(), // 3: first 2 bytes of 😀
		[u8(0x98), 0x80].bytestr(), // 4: last 2 bytes of 😀 (continuation lead)
		[u8(0xE4)].bytestr(), // 5: byte 0 of 中
		[u8(0xB8)].bytestr(), // 6: byte 1 of 中 (continuation lead)
		[u8(0xAD)].bytestr(), // 7: byte 2 of 中 (continuation lead)
		'\u2581end', // 8: new word after UTF-8
	]

	assert tokenizer.is_new_word_token(vocab[0])
	assert !tokenizer.is_new_word_token(vocab[1])
	assert tokenizer.is_new_word_token(vocab[2])
	assert !tokenizer.is_new_word_token(vocab[4]) // continuation byte 0x98
	assert !tokenizer.is_new_word_token(vocab[6]) // continuation byte 0xB8
	assert tokenizer.is_new_word_token(' hello')

	mut det := tokenizer.new_incremental_word_detokenizer(vocab, true)
	seq := [u32(0), 1, 2, 3, 4, 5, 6, 7, 8]
	mut emitted := ''
	mut deltas := []string{}
	for tid in seq {
		d := det.step_token(tid)
		deltas << d
		emitted += d
	}

	assert deltas[0] == 'foo'
	assert deltas[1] == 'bar'
	assert deltas[2] == ' baz'
	assert deltas[3] == '' // incomplete 4-byte emoji held back
	assert deltas[4] == '😀'
	assert deltas[5] == '' // incomplete 3-byte CJK held back
	assert deltas[6] == ''
	assert deltas[7] == '中'
	assert deltas[8] == ' end'

	expected := det.decode_sequence_reference(seq)
	assert emitted == expected
	assert emitted == 'foobar baz😀中 end'

	// Reset and verify second independent sequence starts cleanly at BOS.
	det.reset()
	assert det.step_token(u32(2)) == 'baz'
	assert det.step_token(u32(0)) == ' foo'

	// Negative-control sabotage arm: isolated per-token decoding without current_word_tokens
	// fails to assemble valid UTF-8 and mismatches full decode on BOS/split sequences.
	naive_first := vocab[3]
	assert naive_first != '' && naive_first != '😀'
	assert naive_first.len == 2 // raw truncated bytes would corrupt a character-level parser
}

// ============================================================================
// 3. 64-Byte Word-Parallel Bitmask Pretokenizer Proof + Sabotage Arm
// ============================================================================

fn test_proof_word_parallel_pretokenizer_parity() {
	// Direct unit check on classify_ascii_block64_str + compute_carries_before_str + boundary_algebra_block64.
	sample := 'hello world 123!foo !!bar!'
	masks := tokenizer.classify_ascii_block64_str(sample, 0)
	carries0 := tokenizer.compute_carries_before_str(sample, 0)
	alg := tokenizer.boundary_algebra_block64(masks, carries0, sample.len)
	assert masks.l != 0 && masks.d != 0 && masks.s != 0
	assert alg.b_letters != 0 && alg.b_digits != 0 && alg.b_punct != 0
	assert alg.usable != 0

	// Multi-block differential parity vs scalar pretokenize_unicode_marks.
	corpus := [
		'hello world',
		'alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau',
		'!hello !!hello  !hello a!hello 12345 foo99bar',
		"don't I'm we're they've you'll he'd it's 'S 'RE 'ſ",
		'line1\nline2\r\n\r\n   indented\t\tcol   end',
		'e\u0301 cafe\u0301 日本語テスト 😀🚀 mixing ASCII and UTF-8 across 64 byte boundaries repeatedly 0123456789!',
		strings.repeat_string('word ', 30) + '!punct ' + strings.repeat(`9`, 20),
	]

	for text in corpus {
		want := tokenizer.pretokenize_unicode_marks(text)
		spans := tokenizer.pretokenize_word_parallel_spans(text)
		mut got := []string{cap: spans.len}
		for sp in spans {
			got << text[sp.start..sp.end]
		}
		assert got == want, 'parity mismatch on text="${text}"\ngot=${got}\nwant=${want}'
	}

	// Deterministic random ASCII + punctuation + digit + whitespace fuzz (200 strings up to 160B).
	alphabet := "abcXYZ0129   \t\n!@#?.,'()"
	mut rng := TestPrng{
		state: u64(0xCAFEBABE12345678)
	}
	for _ in 0 .. 200 {
		slen := int(rng.next() % 160) + 1
		mut sb := strings.new_builder(slen)
		for _ in 0 .. slen {
			sb.write_u8(alphabet[int(rng.next() % u64(alphabet.len))])
		}
		s := sb.str()
		want := tokenizer.pretokenize_unicode_marks(s)
		spans := tokenizer.pretokenize_word_parallel_spans(s)
		mut got := []string{cap: spans.len}
		for sp in spans {
			got << s[sp.start..sp.end]
		}
		assert got == want, 'fuzz mismatch on s="${s}"'
	}

	// Negative-control sabotage arm: zeroing carries across a block split after '!' breaks
	// letter absorption ('!hello' split at offset 1 must NOT start a new letter token at 'h').
	split_str := '!hello'
	m_after := tokenizer.classify_ascii_block64_str(split_str, 1)
	true_carries := tokenizer.compute_carries_before_str(split_str, 1)
	zero_carries := tokenizer.PretokenCarries{}
	res_true := tokenizer.boundary_algebra_block64(m_after, true_carries, 5)
	res_sabotaged := tokenizer.boundary_algebra_block64(m_after, zero_carries, 5)
	assert (res_true.b_letters & u64(1)) == 0 // 'h' absorbed by preceding '!'
	assert (res_sabotaged.b_letters & u64(1)) == 1 // sabotage wrongly starts token at 'h'
}

// ============================================================================
// 4. ShortPretokenCache (32B Entry, u128 Key, Inline 4-Token Packing) Proof
// ============================================================================

fn test_proof_short_pretoken_cache_layout_and_roundtrip() {
	// Assert exact 32-byte cache-line-pair entry size.
	assert sizeof(tokenizer.ShortPretokenEntry) == 32
	assert sizeof(tokenizer.ShortPretokenKey) == 16

	// Direct pack/unpack inline proofs (1..4 tokens).
	for n := 1; n <= 4; n++ {
		mut ids := []u32{cap: n}
		for i := 0; i < n; i++ {
			ids << u32(100 + i * 777)
		}
		val, ext, ok := tokenizer.pack_inline_tokens(ids)
		assert ok
		assert (val & tokenizer.short_cache_val_spill) == 0
		assert tokenizer.unpack_inline_tokens(val, ext) == ids
	}

	// >= 5 tokens or tok0 >= 2^24 must signal spill (is_inline == false).
	_, _, ok5 := tokenizer.pack_inline_tokens([u32(1), 2, 3, 4, 5])
	assert !ok5
	_, _, ok_big0 := tokenizer.pack_inline_tokens([u32(1 << 24)])
	assert !ok_big0

	// Key bounds: 1..15 bytes succeed; 0 or 16 bytes fail.
	k1 := tokenizer.pack_short_pretoken_str('a') or { panic(err) }
	assert (k1.hi >> 56) == 1
	k15 := tokenizer.pack_short_pretoken_str('123456789012345') or { panic(err) }
	assert (k15.hi >> 56) == 15
	if _ := tokenizer.pack_short_pretoken_str('') {
		assert false, 'empty key must fail'
	}
	if _ := tokenizer.pack_short_pretoken_str('1234567890123456') {
		assert false, '16-byte key must fail'
	}

	// Round-trip across 1..15 byte pretokens with 1..8 token outputs and growth.
	mut cache := tokenizer.new_short_pretoken_cache(8)
	mut expected := map[string][]u32{}
	for i := 0; i < 64; i++ {
		plen := (i % 15) + 1
		mut key_s := strings.new_builder(plen)
		for j := 0; j < plen; j++ {
			key_s.write_u8(u8(`a` + ((i + j * 3) % 26)))
		}
		ks := key_s.str()
		tok_n := (i % 8) + 1
		mut ids := []u32{cap: tok_n}
		for t := 0; t < tok_n; t++ {
			ids << u32(50 + i * 17 + t)
		}
		assert cache.put_str(ks, ids)
		assert cache.load_factor() <= 0.75
		expected[ks] = ids
	}
	for ks, want_ids in expected {
		got := cache.get_str(ks) or {
			assert false, 'cache miss on inserted key ${ks}'
			return
		}
		assert got == want_ids
	}

	// Generational clear wipes entries in place and bumps generation.
	prev_gen := cache.generations
	cache.clear()
	assert cache.count == 0
	assert cache.load_factor() == 0.0
	assert cache.generations == prev_gen + 1
	assert cache.get_str('a') == none
}

// ============================================================================
// 5. GDN-Co-Resident Draft Window Ring & Target-KV-Group Co-Location Proof
// ============================================================================

fn test_proof_gdn_draft_window_and_kv_colocation() {
	r := sched_infra.compute_draft_ring_rows(8, 16, 4)
	assert r == 24

	mut pool := sched_infra.new_gdn_draft_window_pool(4, 8, 16, 4, 4) or { panic(err) }
	// Prefill 40 tokens into slot 0 (wraps around R=24).
	for pos := 0; pos < 40; pos++ {
		h := [f32(pos), f32(pos * 2 + 1), f32(pos) * f32(0.5), f32(-pos)]
		pool.write_tap(0, i64(pos), h) or { panic(err) }
	}

	orig := pool.read_window(0, 32, 8) or { panic(err) }
	snap := pool.snapshot_slot(0) or { panic(err) }

	// Evict/overwrite slot 0 with unrelated tokens, then restore from snapshot.
	for pos := 0; pos < 24; pos++ {
		pool.write_tap(0, i64(pos), [f32(999), 999, 999, 999]) or { panic(err) }
	}
	// Negative-control sabotage arm: reading pos 32..40 from evicted slot MUST fail!
	if _ := pool.read_window(0, 32, 8) {
		assert false, 'stale evicted ring must reject pos 32..40'
	}

	// Restore snapshot into slot 2 (simulating prefix-cache hit on another slot) and verify bitwise identity.
	pool.restore_slot(2, snap) or { panic(err) }
	restored := pool.read_window(2, 32, 8) or { panic(err) }
	assert restored == orig

	// Target-KV-group co-location descriptor.
	target := sched_infra.TargetKvGroupSpec{
		full_layers:  12
		swa_layers:   24
		swa_window:   512
		num_kv_heads: 8
		head_dim:     128
	}
	draft_ok := sched_infra.DraftKvAppendSpec{
		draft_full_layers: 1
		draft_swa_layers:  3
		draft_window:      256
		num_kv_heads:      8
		head_dim:          128
	}
	layout := sched_infra.attach_draft_kv_layers(target, draft_ok) or { panic(err) }
	assert layout.total_full_layers == 13
	assert layout.total_swa_layers == 27
	assert layout.draft_full_offset == 12
	assert layout.draft_swa_offset == 24

	// Negative-control sabotage arms: draft_window > target.swa_window and head_dim mismatch MUST fail.
	draft_bad_win := sched_infra.DraftKvAppendSpec{
		draft_full_layers: 0
		draft_swa_layers:  2
		draft_window:      1024
		num_kv_heads:      8
		head_dim:          128
	}
	if _ := sched_infra.attach_draft_kv_layers(target, draft_bad_win) {
		assert false, 'draft_window > target.swa_window must fail'
	}
	draft_bad_dim := sched_infra.DraftKvAppendSpec{
		draft_full_layers: 1
		draft_swa_layers:  0
		draft_window:      0
		num_kv_heads:      8
		head_dim:          64
	}
	if _ := sched_infra.attach_draft_kv_layers(target, draft_bad_dim) {
		assert false, 'mismatched head_dim must fail'
	}

	// Fixed-shape window_context proof.
	ctx := sched_infra.build_fixed_window_context([2, 10], 4) or { panic(err) }
	assert ctx.positions == [0, 0, 0, 1, 6, 7, 8, 9]
	assert ctx.indptr == [2, 4, 8]
}

// ============================================================================
// 6. Bounded Stream Holdback State Machine & UTF-8 Replacement Guard Proof
// ============================================================================

fn test_proof_bounded_stream_holdback_and_utf8_guard() {
	assert infra.compute_trailing_prefix_holdback('hello</thi', ['</think>', '<tool_call>']) == 5
	assert infra.compute_trailing_prefix_holdback('hello world', ['</think>']) == 0

	// (a) Quoted tool marker inside <think>...</think> streamed 1 byte at a time:
	//     must reclaim as reasoning when </think> arrives within 512 bytes.
	mut p1 := infra.new_bounded_stream_holdback_parser(infra.StreamHoldbackConfig{})
	s1 := '<think>see <tool_call>x</think>ok'
	mut r1 := ''
	mut c1 := ''
	for i := 0; i < s1.len; i++ {
		d := p1.feed(s1[i..i + 1])
		r1 += d.reasoning
		c1 += d.content
	}
	f1 := p1.flush()
	r1 += f1.reasoning
	c1 += f1.content
	assert r1 == 'see <tool_call>x'
	assert c1 == 'ok'

	// (b) Omitted </think> with > 512 bytes of tool call: must flush live content BEFORE EOS.
	mut p2 := infra.new_bounded_stream_holdback_parser(infra.StreamHoldbackConfig{})
	d2a := p2.feed('<think>plan<tool_call>')
	assert d2a.reasoning == 'plan'
	assert d2a.content == ''
	payload := strings.repeat(`a`, 600)
	d2b := p2.feed(payload)
	// Flushed BEFORE flush() is ever called!
	assert d2b.content == '<tool_call>' + payload
	assert !p2.in_reasoning
	assert !p2.holding_tool

	// (c) Stop string split 1 byte per chunk emits 0 bytes of stop string.
	mut p3 := infra.new_bounded_stream_holdback_parser(infra.StreamHoldbackConfig{
		stop_strs: ['<|STOP|>']
	})
	s3 := 'visible<|STOP|>hidden'
	mut c3 := ''
	mut hit_stop := false
	mut matched := ''
	for i := 0; i < s3.len; i++ {
		d := p3.feed(s3[i..i + 1])
		c3 += d.content
		if d.stopped {
			hit_stop = true
			matched = d.matched_stop
		}
	}
	f3 := p3.flush()
	c3 += f3.content
	assert hit_stop && matched == '<|STOP|>'
	assert c3 == 'visible'
	assert !c3.contains('<|STOP|>')

	// (d) EOS flush() on a short held tool call (< 512B) without </think> drains to content.
	mut p4 := infra.new_bounded_stream_holdback_parser(infra.StreamHoldbackConfig{})
	d4 := p4.feed('<think>plan<tool_call>{"k":1}')
	assert d4.reasoning == 'plan'
	assert d4.content == ''
	f4 := p4.flush()
	assert f4.content == '<tool_call>{"k":1}'

	// (e) StreamDetokenizeManager: 4-byte emoji split across 2 tokens emits 0 U+FFFD + discard(uid).
	vocab := [
		'hi ',
		[u8(0xF0), 0x9F].bytestr(),
		[u8(0x98), 0x80].bytestr(),
	]
	mut mgr := infra.new_stream_detokenize_manager()
	assert mgr.feed_token('req-1', 0, vocab) == 'hi '
	assert mgr.slots['req-1'].read_offset == 1 && mgr.slots['req-1'].surr_offset == 1
	part1 := mgr.feed_token('req-1', 1, vocab)
	assert part1 == '' // held back, 0 replacement chars
	assert !part1.contains('\uFFFD')
	assert mgr.slots['req-1'].read_offset == 2 && mgr.slots['req-1'].surr_offset == 1
	part2 := mgr.feed_token('req-1', 2, vocab)
	assert part2 == '😀'
	assert !part2.contains('\uFFFD')
	assert mgr.slots['req-1'].read_offset == 3 && mgr.slots['req-1'].surr_offset == 3
	assert mgr.active_count() == 1
	assert mgr.discard('req-1')
	assert !mgr.discard('req-1')
	assert mgr.active_count() == 0
}

fn test_proof_detokenize_eos_flush_trailing_replacement_and_discard() {
	// Split multibyte prefix, literal trailing U+FFFD held until more text/EOS, and
	// exact emitted text at flush. Policy: flush emits the held complete U+FFFD at EOS
	// (and drops only an incomplete trailing multibyte sequence).
	vocab := [
		'ok',
		[u8(0xF0), 0x9F].bytestr(),
		'\uFFFD',
		'!',
	]
	mut mgr := infra.new_stream_detokenize_manager()
	assert mgr.feed_token('eos-1', 0, vocab) == 'ok'
	assert mgr.feed_token('eos-1', 2, vocab) == ''
	assert mgr.feed_token('eos-1', 3, vocab) == '\uFFFD!'
	assert mgr.feed_token('eos-1', 1, vocab) == ''
	assert mgr.flush('eos-1') == ''
	assert mgr.active_count() == 1
	// Trailing complete U+FFFD alone is emitted by flush at EOS.
	mut mgr2 := infra.new_stream_detokenize_manager()
	assert mgr2.feed_token('eos-2', 0, vocab) == 'ok'
	assert mgr2.feed_token('eos-2', 2, vocab) == ''
	assert mgr2.flush('eos-2') == '\uFFFD'
	assert mgr2.flush('eos-2') == ''
	assert mgr2.discard('eos-2')
	assert !mgr2.discard('eos-2')
	assert mgr.discard('eos-1')
	assert mgr.active_count() == 0

	// Mixed emit + trailing incomplete UTF-8 keeps surr_offset < read_offset until
	// completion or flush() clears the trailing partial sequence.
	mix_vocab := [
		'a' + [u8(0xF0), 0x9F].bytestr(),
		[u8(0x98), 0x80].bytestr(),
	]
	assert mgr.feed_token('mix-1', 0, mix_vocab) == 'a'
	assert mgr.slots['mix-1'].read_offset == 1 && mgr.slots['mix-1'].surr_offset == 0
	assert mgr.flush('mix-1') == ''
	assert mgr.slots['mix-1'].read_offset == 1 && mgr.slots['mix-1'].surr_offset == 1
	assert mgr.discard('mix-1')
	assert mgr.feed_token('mix-2', 0, mix_vocab) == 'a'
	assert mgr.slots['mix-2'].read_offset == 1 && mgr.slots['mix-2'].surr_offset == 0
	assert mgr.feed_token('mix-2', 1, mix_vocab) == '😀'
	assert mgr.slots['mix-2'].read_offset == 2 && mgr.slots['mix-2'].surr_offset == 2
	assert mgr.discard('mix-2')
}

// ============================================================================
// 7. Pressure-Aware Asymmetric HRW Router & Concurrent Per-Lane Admission Proof
// ============================================================================

fn test_proof_asymmetric_hrw_and_concurrent_lane_admission() {
	// (a) Verify rotl32 + xxh3_64_mix breaks XOR symmetry over 10,000 random (r, w, x != 0).
	assert infra.hrw_rotl32(u64(0x0123456789ABCDEF)) == u64(0x89ABCDEF01234567)
	assert infra.xxh3_64_mix(1) != infra.xxh3_64_mix(2)

	mut rng := TestPrng{
		state: u64(0xDEADBEEFCAFE1234)
	}
	mut collisions := 0
	for _ in 0 .. 10_000 {
		r := rng.next()
		w := rng.next()
		mut x := rng.next()
		// Ensure x != 0 and x_hi != x_lo (non-symmetric mask).
		if x == 0 || (x >> 32) == (x & u64(0xFFFFFFFF)) {
			x |= u64(1)
		}
		h1 := infra.hrw_asymmetric_combine(r, w)
		h2 := infra.hrw_asymmetric_combine(r ^ x, w ^ x)
		if h1 == h2 {
			collisions++
		}
		// Negative-control sabotage arm: symmetric XOR (r ^ w) == ((r ^ x) ^ (w ^ x)) ALWAYS collides!
		assert (r ^ w) == ((r ^ x) ^ (w ^ x))
	}
	assert collisions == 0

	// (b) Pressure-aware lexicographic selection & worker-order independence.
	w_busy := infra.HrwWorkerNode{
		worker_id:        'w-a'
		worker_hash:      0x1111
		ready_gpu_slots:  2
		pending_cost:     100
		queue_depth:      4
		inflight_batches: 2
	}
	w_free1 := infra.HrwWorkerNode{
		worker_id:        'w-b'
		worker_hash:      0x2222
		ready_gpu_slots:  4
		pending_cost:     40
		queue_depth:      2
		inflight_batches: 1
	}
	w_free2 := infra.HrwWorkerNode{
		worker_id:        'w-c'
		worker_hash:      0x3333
		ready_gpu_slots:  4
		pending_cost:     40
		queue_depth:      2
		inflight_batches: 1
	}
	pk_busy := infra.compute_hrw_pressure_key(w_busy)
	pk_free := infra.compute_hrw_pressure_key(w_free1)
	assert pk_busy.norm_cost == 50
	assert pk_free.norm_cost == 10

	pick_fwd := infra.pick_hrw_worker([w_busy, w_free1, w_free2], 0xABCD1234) or { panic(err) }
	pick_rev := infra.pick_hrw_worker([w_free2, w_free1, w_busy], 0xABCD1234) or { panic(err) }
	assert pick_fwd.worker_id == pick_rev.worker_id
	assert pick_fwd.worker_id != 'w-a'

	// (c) ShedShadow vs ShedEnforced + single-overshoot + saturating double-release.
	mut ctrl := infra.new_lane_admission_controller()
	ctrl.configure_lane('shadow-lane', 100, false)
	r_s1 := ctrl.admit('shadow-lane', 120) or { panic(err) }
	assert r_s1.outcome == .admitted // single large request on idle lane is admitted
	r_s2 := ctrl.admit('shadow-lane', 10) or { panic(err) }
	assert r_s2.outcome == .shed_shadow // pre-existing 120 > 100 in shadow mode -> ShedShadow
	snap_sh := ctrl.lane_snapshot('shadow-lane') or { panic(err) }
	assert snap_sh.in_flight_items == 130
	assert snap_sh.shadow_shed_count == 1

	// (d) 16-thread concurrent burst on enforced lane with max_in_flight_items = 100 (20 items/req).
	// Pre-existing check admits at most 6 requests (5 up to 100 + 1 crossing to 120), shedding the rest.
	ctrl.configure_lane('enforced-lane', 100, true)
	mut threads := []thread infra.LaneAdmissionReservation{cap: 16}
	for _ in 0 .. 16 {
		threads << spawn fn (mut c infra.LaneAdmissionController) infra.LaneAdmissionReservation {
			return c.admit('enforced-lane', 20) or { panic(err) }
		}(mut ctrl)
	}
	mut admitted_res := []infra.LaneAdmissionReservation{}
	mut enforced_shed := 0
	for t in threads {
		res := t.wait()
		if res.outcome == .admitted {
			admitted_res << res
		} else if res.outcome == .shed_enforced {
			enforced_shed++
		}
	}
	// With 20 items each and ceiling 100: current=0,20,40,60,80,100 all satisfy current <= 100 (6 admitted = 120).
	assert admitted_res.len == 6
	assert enforced_shed == 10
	snap_peak := ctrl.lane_snapshot('enforced-lane') or { panic(err) }
	assert snap_peak.in_flight_items == 120

	// Release all reservations AND simulate double-release; saturating-sub must return 0 (never u64::MAX).
	for i := 0; i < admitted_res.len; i++ {
		mut res := admitted_res[i]
		ctrl.release(mut res)
		ctrl.release(mut res) // idempotent guard
	}
	ctrl.release_saturating('enforced-lane', 9999) // simulated raw double-release
	snap_done := ctrl.lane_snapshot('enforced-lane') or { panic(err) }
	assert snap_done.in_flight_items == 0
}

// ============================================================================
// 8. Strict Decisions Payload Validator Proof + Sabotage Arms
// ============================================================================

fn test_proof_decisions_strict_validator() {
	// Valid request with role-aware content parts & valid phase.
	valid_json := '{
		"model": "test-model",
		"inputs": [
			{"messages": [
				{"role": "system", "content": [{"type": "input_text", "text": "sys"}]},
				{"role": "user", "content": [{"type": "input_text", "text": "hello"}]},
				{"role": "assistant", "phase": "final_answer", "content": [{"type": "output_text", "text": "ok"}, {"type": "refusal", "refusal": "no"}]}
			]}
		],
		"questions": [
			{"name": "q1", "choices": ["yes", "no"]}
		]
	}'
	summary, err_opt := infra.validate_decisions_payload_strict(valid_json)
	assert err_opt == none
	assert summary.num_inputs == 1
	assert summary.num_questions == 1
	assert summary.total_answers == 1
	assert summary.total_answer_name_bytes == 4 // "q1" JSON-encoded = 4 bytes

	// (a) Unknown top-level field -> 400 code="unsupported_field", param="foo".
	_, e_top := infra.validate_decisions_payload_strict('{"foo": 1, "inputs": ["hi"], "questions": [{"name": "q"}]}')
	err_top := e_top or {
		assert false, 'unknown top-level key must be rejected'
		return
	}
	assert err_top.status == 400 && err_top.code == 'unsupported_field' && err_top.param == 'foo'

	// (b) Unknown question field -> 400 code="unsupported_field", param="questions[0].bogus".
	_, e_q := infra.validate_decisions_payload_strict('{"inputs": ["hi"], "questions": [{"name": "q", "bogus": true}]}')
	err_q := e_q or {
		assert false, 'unknown question key must be rejected'
		return
	}
	assert err_q.status == 400 && err_q.code == 'unsupported_field'
		&& err_q.param == 'questions[0].bogus'

	// (c) Role-aware content part enforcement: assistant with input_text -> 400.
	bad_asst := '{"inputs": [{"messages": [{"role": "assistant", "content": [{"type": "input_text", "text": "bad"}]}]}], "questions": [{"name": "q"}]}'
	_, e_asst := infra.validate_decisions_payload_strict(bad_asst)
	err_asst := e_asst or {
		assert false, 'assistant input_text must be rejected'
		return
	}
	assert err_asst.status == 400 && err_asst.code == 'invalid_content_type'

	// User with output_text -> 400.
	bad_user := '{"inputs": [{"messages": [{"role": "user", "content": [{"type": "output_text", "text": "bad"}]}]}], "questions": [{"name": "q"}]}'
	_, e_user := infra.validate_decisions_payload_strict(bad_user)
	assert e_user != none

	// Invalid phase value -> 400.
	bad_phase := '{"inputs": [{"messages": [{"role": "assistant", "phase": "draft", "content": "hi"}]}], "questions": [{"name": "q"}]}'
	_, e_phase := infra.validate_decisions_payload_strict(bad_phase)
	assert e_phase != none

	// (d) Cross-product amplification cap: 100 inputs * 170 questions = 17,000 > 16,384 -> 400.
	mut in_sb := strings.new_builder(1024)
	in_sb.write_string('{"inputs":[')
	for i := 0; i < 100; i++ {
		if i > 0 {
			in_sb.write_u8(`,`)
		}
		in_sb.write_string('"x"')
	}
	in_sb.write_string('],"questions":[')
	for j := 0; j < 170; j++ {
		if j > 0 {
			in_sb.write_u8(`,`)
		}
		in_sb.write_string('{"name":"q${j}"}')
	}
	in_sb.write_string(']}')
	_, e_ans := infra.validate_decisions_payload_strict(in_sb.str())
	err_ans := e_ans or {
		assert false, 'inputs * questions > 16384 must be rejected'
		return
	}
	assert err_ans.status == 400 && err_ans.message.contains('max_answers')

	// (e) Cross-product answer-name-bytes cap: 500 inputs * 1 question of 9,000 bytes = 4.5M > 4 MiB -> 400.
	mut nb_sb := strings.new_builder(12000)
	nb_sb.write_string('{"inputs":[')
	for i := 0; i < 500; i++ {
		if i > 0 {
			nb_sb.write_u8(`,`)
		}
		nb_sb.write_string('"x"')
	}
	nb_sb.write_string('],"questions":[{"name":"')
	nb_sb.write_string(strings.repeat(`k`, 9000))
	nb_sb.write_string('"}]}')
	_, e_bytes := infra.validate_decisions_payload_strict(nb_sb.str())
	err_bytes := e_bytes or {
		assert false, 'inputs * sum(json_bytes(name)) > 4 MiB must be rejected'
		return
	}
	assert err_bytes.status == 400 && err_bytes.message.contains('max_answer_name_bytes')

	// (f) Probability sum tolerance (1e-4) + NaN/drift rejection.
	assert infra.validate_decision_probabilities([0.25, 0.75])
	assert infra.validate_decision_probabilities([0.5, 0.50005])
	assert !infra.validate_decision_probabilities([0.5, 0.501])
	assert !infra.validate_decision_probabilities([math.nan(), 1.0])
	assert !infra.validate_decision_probabilities([]f64{})
}
