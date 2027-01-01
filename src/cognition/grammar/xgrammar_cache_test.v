// Scope: White-box unit tests for XGrammar mask caching, TagDispatcher, and GBNF DoS stack bounds.
// Targets: new_cross_grammar_mask_cache, CrossGrammarMaskCache, compute_vocab_signature, TagDispatcher, gbnf_max_stacks.
// Invariants: LRU eviction and clear semantics, cross-schema cache reuse, think-block suppression, and gr_max_work/gbnf_max_stacks termination bounds.
module grammar

import cognition.dfa
import json2
import tokenizer

// Independent RFC 8259 code-point oracle: validates JSON string syntax via
// `json2.decode[string]` (with minimal closing completion for open tokens) and
// counts Unicode scalar values using `.runes().len`, independent of grammar_mask.v.
fn independent_json_str_oracle(buf string, tok string, min_len int, max_len int, more_req bool, has_opt bool, suffix string, suffix_consumed int) bool {
	if tok.len == 0 {
		return false
	}
	eff_min := if min_len < 0 { 0 } else { min_len }
	if max_len >= 0 && eff_min > max_len {
		return false
	}
	// Check prefix code-point length independently (using dummy closing completion when partial).
	combined := buf + tok
	mut closed_at := -1
	mut i := buf.len
	// Determine escape state strictly at end of buf from trailing backslashes / \uXXXX.
	mut bs := 0
	mut k := buf.len - 1
	for k >= 0 && buf[k] == `\\` {
		bs++
		k--
	}
	mut esc := (bs % 2) == 1
	mut u_rem := 0
	if !esc {
		mut p := 0
		for p < buf.len {
			if buf[p] == `\\` && p + 1 < buf.len {
				if buf[p + 1] == `u` {
					mut h := 0
					for p + 2 + h < buf.len && h < 4 {
						h++
					}
					if h < 4 {
						u_rem = 4 - h
						break
					}
					p += 6
					continue
				}
				p += 2
				continue
			}
			p++
		}
	}
	for i < combined.len {
		ch := combined[i]
		if u_rem > 0 {
			if !dfa.is_json_hex_digit(ch) {
				return false
			}
			u_rem--
			i++
			continue
		}
		if esc {
			esc = false
			if ch == `u` {
				u_rem = 4
			} else if !dfa.is_valid_json_escape(ch) {
				return false
			}
			i++
			continue
		}
		if ch == `\\` {
			esc = true
			i++
			continue
		}
		if ch == `"` {
			closed_at = i
			break
		}
		if ch < 0x20 {
			return false
		}
		i++
	}
	if closed_at >= 0 {
		raw_inner := combined[..closed_at]
		decoded := json2.decode[string]('"' + raw_inner + '"') or { return false }
		cp_len := decoded.runes().len
		if cp_len < eff_min || (max_len >= 0 && cp_len > max_len) {
			return false
		}
		tail := combined[closed_at + 1..]
		return allows_post_value_tail_fast(more_req, has_opt, suffix, suffix_consumed, tail, 0)
	}
	// Open string token: reject illegal escapes/UTF-8 by decoding with a minimal completion.
	// If ending in a partial \u escape, test whether completing with a low surrogate (dc00)
	// or ordinary BMP char (0041) yields a valid decoded string within max_len.
	if u_rem > 0 {
		// Determine digits already emitted after the final \u.
		u_start := combined.len - (4 - u_rem)
		emitted := combined[u_start..].to_lower()
		mut low_ok := false
		mut bmp_ok := false
		if emitted.len <= 4 {
			if max_len < 0 {
				low_ok = true
				bmp_ok = true
			} else {
				// Try completing the partial \u with a BMP filler ('0') and a low-surrogate filler.
				pad_zero := '0'.repeat(u_rem)
				if dec_bmp := json2.decode[string]('"' + combined + pad_zero + '"') {
					bmp_ok = dec_bmp.runes().len <= max_len
				}
				mut surr_tail := ''
				if u_rem == 4 {
					surr_tail = 'dc00'
				} else if u_rem == 3 && emitted[0] == `d` {
					surr_tail = 'c00'
				} else if u_rem == 2 && emitted[0] == `d` && emitted[1] in [`c`, `d`, `e`, `f`] {
					surr_tail = '00'
				} else if u_rem == 1 && emitted[0] == `d` && emitted[1] in [`c`, `d`, `e`, `f`] {
					surr_tail = '0'
				}
				if surr_tail.len > 0 {
					if dec_low := json2.decode[string]('"' + combined + surr_tail + '"') {
						low_ok = dec_low.runes().len <= max_len
					}
				}
			}
		}
		return low_ok || bmp_ok
	}
	if esc {
		if max_len < 0 {
			return true
		}
		// Could be \uDC00 (if buf+tok[:-1] ended with high surrogate) or a 1-cp escape like \n.
		base := combined[..combined.len - 1]
		mut min_len_possible := 0
		if dec_n := json2.decode[string]('"' + base + '\\n"') {
			min_len_possible = dec_n.runes().len
		} else {
			return false
		}
		if base.len >= 6 && base[base.len - 6..base.len - 4] == '\\u' {
			hi_hex := base[base.len - 4..].to_lower()
			if hi_hex[0] == `d` && hi_hex[1] in [`8`, `9`, `a`, `b`] {
				if dec_pair := json2.decode[string]('"' + base + '\\udc00"') {
					if dec_pair.runes().len < min_len_possible {
						min_len_possible = dec_pair.runes().len
					}
				}
			}
		}
		return min_len_possible <= max_len
	}
	decoded := json2.decode[string]('"' + combined + '"') or { return false }
	if max_len >= 0 && decoded.runes().len > max_len {
		return false
	}
	return true
}

fn test_xgrammar_length_bucketed_string_mask_oracle_and_cache_isolation() {
	vocab := [
		'',
		'a',
		'ab',
		'abc',
		'abcd',
		'"',
		'x"',
		'xy"',
		'xyz"',
		'xyzw"',
		'a",',
		'a"}',
		'\\n',
		'\\"',
		'\\u0041',
		'\\u0041"',
		'\\u00',
		'\n',
		'ab"cd',
		'"ab"',
		'中',
		'中"',
		'😀',
		'😀"',
	]
	empty_fsm := dfa.new_json_grammar_fsm()
	for min_len := 0; min_len <= 4; min_len++ {
		for max_len := -1; max_len <= 5; max_len++ {
			hi_cur := if max_len < 0 { 5 } else { max_len + 1 }
			for cur_len := 0; cur_len <= hi_cur; cur_len++ {
				tpl := ResponseTemplate{
					name:           'len_tpl'
					prefix_literal: '{'
					suffix_literal: '}'
					fields:         [
						TemplateField{
							name:       's'
							field_type: 'string'
							required:   true
							min_length: min_len
							max_length: max_len
						},
					]
				}
				mut ctrl := new_dynamic_template_controller({
					'len_tpl': tpl
				})
				assert ctrl.activate('len_tpl')
				_ = ctrl.next_fast_forward_chunk()
				ctrl.value_buf = 'a'.repeat(cur_len)
				ctrl.value_in_string = true
				ctrl.value_escaped = false
				mask := compile_template_mask(&ctrl, &empty_fsm, vocab)
				for id, tok in vocab {
					got := mask.is_allowed(id)
					want := independent_json_str_oracle(ctrl.value_buf, tok, min_len, max_len,
						false, false, '}', 0)
					assert got == want, 'id=${id} tok=${tok} cur=${cur_len} [${min_len},${max_len}] got=${got} want=${want}'
				}
			}
		}
	}

	// Code-point length accounting: escapes, UTF-8 multi-byte, and UTF-16 surrogate pairs.
	st_esc := json_string_len_state('\\n\\"\\u0041')
	assert st_esc.cur_len == 3 && st_esc.hex_rem == 0 && !st_esc.pending_high_surr
	st_utf8 := json_string_len_state('中😀a')
	assert st_utf8.cur_len == 3 && st_utf8.hex_rem == 0
	st_pair := json_string_len_state('\\uD83D\\uDE00')
	assert st_pair.cur_len == 1 && st_pair.hex_rem == 0 && !st_pair.pending_high_surr
	st_hi := json_string_len_state('\\uD83D')
	assert st_hi.cur_len == 1 && st_hi.pending_high_surr
	st_part := json_string_len_state('a\\u00')
	assert st_part.cur_len == 1 && st_part.hex_rem == 2

	// Surrogate pair ceiling test: at max_len=1 after \uD83D, \uDE00 is allowed (1 cp)
	// while 'a' and \u0041 are rejected (would become 2 cp).
	surr_vocab := ['\\uDE00', '\\u0041', 'a', '"', '\\uD', '\\u0', '\\uDE']
	mut surr_ctrl := new_dynamic_template_controller({
		'surr': ResponseTemplate{
			name:           'surr'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:       's'
					field_type: 'string'
					required:   true
					min_length: 1
					max_length: 1
				},
			]
		}
	})
	assert surr_ctrl.activate('surr')
	_ = surr_ctrl.next_fast_forward_chunk()
	surr_ctrl.value_buf = '\\uD83D'
	surr_ctrl.value_in_string = true
	surr_ctrl.value_escaped = false
	surr_mask := compile_template_mask(&surr_ctrl, &empty_fsm, surr_vocab)
	assert surr_mask.is_allowed(0) // \uDE00 completes 1 code point
	assert !surr_mask.is_allowed(1) // \u0041 would be 2 code points
	assert !surr_mask.is_allowed(2) // 'a' would be 2 code points
	assert surr_mask.is_allowed(3) // '"' closes at 1 code point
	assert surr_mask.is_allowed(4) // \uD can continue to low surrogate
	assert !surr_mask.is_allowed(5) // \u0 cannot be low surrogate
	assert surr_mask.is_allowed(6) // \uDE can continue to low surrogate

	// esc_init == true and hex_rem_init > 0 direct state tests.
	mut esc_ctrl := surr_ctrl
	esc_ctrl.value_buf = '\\'
	esc_ctrl.value_escaped = true
	esc_mask := compile_template_mask(&esc_ctrl, &empty_fsm, ['n', 'z', 'u', '"'])
	assert esc_mask.is_allowed(0) && !esc_mask.is_allowed(1) && esc_mask.is_allowed(2)
		&& esc_mask.is_allowed(3)
	mut hx_ctrl := surr_ctrl
	hx_ctrl.value_buf = '\\u00'
	hx_ctrl.value_escaped = false
	hx_mask := compile_template_mask(&hx_ctrl, &empty_fsm, ['41"', 'zz', '"'])
	assert hx_mask.is_allowed(0) && !hx_mask.is_allowed(1) && !hx_mask.is_allowed(2)

	// CrossGrammarMaskCache MUST isolate partial-\u and surrogate state even on UNBOUNDED strings.
	vsig := compute_vocab_signature(vocab)
	mut c_unb := new_cross_grammar_mask_cache(16)
	mut unb_ctrl := new_dynamic_template_controller({
		'unb': ResponseTemplate{
			name:           'unb'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:       's'
					field_type: 'string'
					required:   true
					min_length: 0
					max_length: -1
				},
			]
		}
	})
	assert unb_ctrl.activate('unb')
	_ = unb_ctrl.next_fast_forward_chunk()
	unb_ctrl.value_buf = 'a'
	unb_ctrl.value_in_string = true
	k_unb_a := canonical_mask_cache_key(&unb_ctrl, vsig)
	w_unb_a := c_unb.compile_active_mask_words_cached_sig(&unb_ctrl, vocab, vsig)
	unb_ctrl.value_buf = 'a\\u00'
	k_unb_hx := canonical_mask_cache_key(&unb_ctrl, vsig)
	w_unb_hx := c_unb.compile_active_mask_words_cached_sig(&unb_ctrl, vocab, vsig)
	assert k_unb_a != k_unb_hx
	assert ((w_unb_a[0] >> u32(5)) & u32(1)) == 1 // '"' allowed after 'a'
	assert ((w_unb_hx[0] >> u32(5)) & u32(1)) == 0 // '"' disallowed mid-\u00

	// CrossGrammarMaskCache MUST isolate keys and masks across different remaining-length states.
	tpl_b := ResponseTemplate{
		name:           'bounded'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       's'
				field_type: 'string'
				required:   true
				min_length: 2
				max_length: 3
			},
		]
	}
	mut ctrl := new_dynamic_template_controller({
		'bounded': tpl_b
	})
	assert ctrl.activate('bounded')
	_ = ctrl.next_fast_forward_chunk()
	mut cache := new_cross_grammar_mask_cache(16)

	ctrl.value_buf = ''
	k0 := canonical_mask_cache_key(&ctrl, vsig)
	w0 := cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert ((w0[0] >> u32(5)) & u32(1)) == 0 // '"' disallowed at cur=0 < min=2
	assert ((w0[0] >> u32(3)) & u32(1)) == 1 // 'abc' allowed at cur=0 <= max=3

	ctrl.value_buf = 'ab'
	k2 := canonical_mask_cache_key(&ctrl, vsig)
	w2 := cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert k0 != k2
	assert ((w2[0] >> u32(5)) & u32(1)) == 1 // '"' allowed at cur=2 in [2,3]
	assert ((w2[0] >> u32(2)) & u32(1)) == 0 // 'ab' disallowed at cur=2 (would reach 4 > 3)

	ctrl.value_buf = 'abc'
	k3 := canonical_mask_cache_key(&ctrl, vsig)
	w3 := cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert k2 != k3
	assert ((w3[0] >> u32(1)) & u32(1)) == 0 // 'a' disallowed at cur=3 == max=3
	assert ((w3[0] >> u32(5)) & u32(1)) == 1 // '"' allowed at cur=3 == max=3

	// Partial \u escape state must also be distinguished in cache key.
	ctrl.value_buf = 'a\\u00'
	k_hx := canonical_mask_cache_key(&ctrl, vsig)
	assert k_hx != k0 && k_hx != k2 && k_hx != k3
	w_hx := cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig)
	assert ((w_hx[0] >> u32(5)) & u32(1)) == 0 // '"' disallowed mid-\uXXXX
	assert ((w_hx[0] >> u32(1)) & u32(1)) == 1 // 'a' is hex digit
	h, m := cache.stats()
	assert h == 0 && m == 4

	// Pending high-surrogate partial \u hex prefix must isolate cache keys & masks at max_len=1.
	hs_vocab := ['c00"', '00"', '0']
	hs_sig := compute_vocab_signature(hs_vocab)
	mut hs_cache := new_cross_grammar_mask_cache(16)
	mut hs_ctrl := surr_ctrl
	hs_ctrl.value_buf = '\\uD83D\\uD'
	k_hd := canonical_mask_cache_key(&hs_ctrl, hs_sig)
	w_hd := hs_cache.compile_active_mask_words_cached_sig(&hs_ctrl, hs_vocab, hs_sig)
	hs_ctrl.value_buf = '\\uD83D\\u0'
	k_h0 := canonical_mask_cache_key(&hs_ctrl, hs_sig)
	w_h0 := hs_cache.compile_active_mask_words_cached_sig(&hs_ctrl, hs_vocab, hs_sig)
	assert k_hd != k_h0
	assert ((w_hd[0] >> u32(0)) & u32(1)) == 1 // 'c00"' completes low surrogate \uDC00
	assert ((w_h0[0] >> u32(0)) & u32(1)) == 0 // \u0... cannot be a low surrogate
	assert w_hd != w_h0

	hs_ctrl.value_buf = '\\uD83D\\uDC'
	k_hdc := canonical_mask_cache_key(&hs_ctrl, hs_sig)
	w_hdc := hs_cache.compile_active_mask_words_cached_sig(&hs_ctrl, hs_vocab, hs_sig)
	hs_ctrl.value_buf = '\\uD83D\\uD0'
	k_hd0 := canonical_mask_cache_key(&hs_ctrl, hs_sig)
	w_hd0 := hs_cache.compile_active_mask_words_cached_sig(&hs_ctrl, hs_vocab, hs_sig)
	assert k_hdc != k_hd0
	assert ((w_hdc[0] >> u32(1)) & u32(1)) == 1 // '00"' completes low surrogate \uDC00
	assert ((w_hd0[0] >> u32(1)) & u32(1)) == 0 // \uD0... cannot be a low surrogate
	assert w_hdc != w_hd0
	hs_h, hs_m := hs_cache.stats()
	assert hs_h == 0 && hs_m == 4
}

fn test_xgrammar_cache_put_get_lru_and_clear() {
	// Non-positive capacity defaults to 512
	def_cache := new_cross_grammar_mask_cache(0)
	assert def_cache.max_entries == 512

	mut c := new_cross_grammar_mask_cache(3)

	// Empty key put is ignored
	c.put('', [u32(1)])
	assert c.entries.len == 0

	// Initial miss increments miss counter
	assert c.get('k1') == none
	h0, m0 := c.stats()
	assert h0 == 0 && m0 == 1

	// Put 3 entries at capacity
	c.put('k1', [u32(0b0001)])
	c.put('k2', [u32(0b0010)])
	c.put('k3', [u32(0b0100)])
	assert c.entries.len == 3

	// Hit on k1 promotes k1 to MRU (LRU order is now k2, k3, k1)
	got1 := c.get('k1') or { panic('expected k1 hit') }
	assert got1 == [u32(0b0001)]
	h1, m1 := c.stats()
	assert h1 == 1 && m1 == 1

	// Inserting k4 at capacity=3 evicts LRU entry k2
	c.put('k4', [u32(0b1000)])
	assert c.entries.len == 3
	assert c.get('k2') == none
	assert (c.get('k1') or { panic('expected k1') }) == [u32(0b0001)]
	assert (c.get('k3') or { panic('expected k3') }) == [u32(0b0100)]
	assert (c.get('k4') or { panic('expected k4') }) == [u32(0b1000)]

	// Updating existing key refreshes its value and MRU position
	c.put('k1', [u32(0b1111)])
	assert (c.get('k1') or { panic('expected updated k1') }) == [u32(0b1111)]
	// Now order is k3, k4, k1 -> inserting k5 evicts k3
	c.put('k5', [u32(0b1010)])
	assert c.get('k3') == none
	assert c.get('k1') != none
	assert c.get('k4') != none
	assert c.get('k5') != none

	// Clear resets entries, order, and stats
	c.clear()
	assert c.entries.len == 0
	assert c.order.len == 0
	hc, mc := c.stats()
	assert hc == 0 && mc == 0
}

fn test_xgrammar_cache_cross_schema_reuse_and_tag_dispatcher() {
	vocab := ['"a"', '"b"', '123', 'true', '}']
	sig1 := compute_vocab_signature(vocab)
	assert sig1 == compute_vocab_signature(vocab)
	assert sig1 != compute_vocab_signature(['"b"', '"a"', '123', 'true', '}'])

	// Two distinct schemas with an identical active integer sub-grammar share one cache entry
	tpl_a := ResponseTemplate{
		name:           'schema_a'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       'count'
				field_type: 'integer'
				required:   true
			},
		]
	}
	tpl_b := ResponseTemplate{
		name:           'schema_b'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       'total'
				field_type: 'integer'
				required:   true
			},
		]
	}
	mut ctrl_a := new_dynamic_template_controller({
		'schema_a': tpl_a
	})
	assert ctrl_a.activate('schema_a')
	_ = ctrl_a.next_fast_forward_chunk()

	mut ctrl_b := new_dynamic_template_controller({
		'schema_b': tpl_b
	})
	assert ctrl_b.activate('schema_b')
	_ = ctrl_b.next_fast_forward_chunk()

	mut cache := new_cross_grammar_mask_cache(16)
	vsig := compute_vocab_signature(vocab)
	m_a := cache.compile_active_mask_words_cached_sig(&ctrl_a, vocab, vsig)
	m_b := cache.compile_active_mask_words_cached_sig(&ctrl_b, vocab, vsig)
	assert m_a == m_b
	hits, misses := cache.stats()
	assert hits == 1 && misses == 1

	// TagDispatcher: <think> suppression across chunks + <tool_call><function=...>
	mut disp := new_default_tag_dispatcher()
	tpls := {
		'lookup': tpl_a
	}
	// Trigger inside <think> is suppressed
	ev1 := disp.feed('<think>maybe <template:lookup>', tpls)
	assert !ev1.matched
	assert disp.in_suppressed

	// Close </think> across chunk boundary, then trigger <template:lookup>
	ev2 := disp.feed('</think><template:lookup>tail', tpls)
	assert ev2.matched
	assert ev2.action == .activate_template
	assert ev2.target_name == 'lookup'
	assert ev2.tail == 'tail'

	// XML tool requires <tool_call> scope
	ev3 := disp.feed('<function=lookup>', tpls)
	assert !ev3.matched
	ev4 := disp.feed('<tool_call><function=lookup>arg', tpls)
	assert ev4.matched
	assert ev4.action == .activate_xml_tool
	assert ev4.target_name == 'lookup'
	assert ev4.in_tool_call
}

fn test_gbnf_exponential_alternation_dos_bounded_by_gr_max_work() {
	// Adversarial GBNF grammar 1: exponential duplicate alternation (a0 ::= a1 | a1, ...).
	mut g1_src := 'root ::= a0\n'
	for i := 0; i < 24; i++ {
		g1_src += 'a${i} ::= a${i + 1} | a${i + 1}\n'
	}
	g1_src += 'a24 ::= "x" | "x"\n'
	g1 := parse_gbnf(g1_src) or {
		assert false, 'parse_gbnf failed on exponential alt grammar: ${err}'
		return
	}
	st1 := g1.new_state()
	assert st1.stacks.len > 0
	assert g1.can_accept_token(st1, 'x'.bytes())

	// Adversarial GBNF grammar 2: non-tail exponential distinct-stack blowup (2^20 distinct stacks).
	mut g2_src := 'root ::= b0\n'
	for i := 0; i < 20; i++ {
		g2_src += 'b${i} ::= b${i + 1} "a" | b${i + 1} "b"\n'
	}
	g2_src += 'b20 ::= "z"\n'
	g2 := parse_gbnf(g2_src) or {
		assert false, 'parse_gbnf failed on non-tail exponential grammar: ${err}'
		return
	}
	st2 := g2.new_state()
	// Must terminate cleanly bounded by gr_max_work without hang/OOM.
	assert st2.stacks.len <= gbnf_max_stacks
}

fn test_xgrammar_cache_verified_collision_empty_mask_and_u32_state_key() {
	// 1. put_verified / get_verified rejects mismatched source_eq on identical key hash,
	//    and unverified put() clears any stale entry_sources metadata.
	mut c := new_cross_grammar_mask_cache(8)
	c.put_verified('same_key', 'enum=a', [u32(0b01)])
	assert c.get_verified('same_key', 'enum=a') or { []u32{} } == [u32(0b01)]
	assert c.get_verified('same_key', 'enum=b') == none
	assert c.collisions == 1
	c.put('same_key', [u32(0b10)])
	assert 'same_key' !in c.entry_sources
	assert c.get_verified('same_key', 'enum=a') == none
	assert c.collisions == 2

	// 2. Verified empty all-zero grammar masks are cached under exact_src (preventing
	//    repeated full-vocab recompile DoS) and return an all-zero mask consistently.
	tpl := ResponseTemplate{
		name:           'unsat_enum'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:        'code'
				field_type:  'string'
				required:    true
				enum_values: ['"never_matches"']
			},
		]
	}
	mut ctrl := new_dynamic_template_controller({
		'unsat_enum': tpl
	})
	assert ctrl.activate('unsat_enum')
	_ = ctrl.next_fast_forward_chunk()
	disjoint_vocab := ['"x"', '"y"']
	vsig := compute_vocab_signature(disjoint_vocab)
	mut c2 := new_cross_grammar_mask_cache(8)
	empty_key := canonical_mask_cache_key(&ctrl, vsig)
	assert empty_key.len > 0
	empty_words := c2.compile_active_mask_words_cached_sig(&ctrl, disjoint_vocab, vsig)
	assert !has_any_allowed_bit(empty_words)
	assert empty_key in c2.entries
	h0, m0 := c2.stats()
	assert h0 == 0 && m0 == 1
	empty_words_hit := c2.compile_active_mask_words_cached_sig(&ctrl, disjoint_vocab, vsig)
	assert !has_any_allowed_bit(empty_words_hit)
	h1, m1 := c2.stats()
	assert h1 == 1 && m1 == 1

	// 3. active_mask_exact_source length-prefixes enum values (no \x1f delimiter collision).
	mut ctrl_e1 := new_dynamic_template_controller({
		'e1': ResponseTemplate{
			name:           'e1'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:        'code'
					field_type:  'string'
					required:    true
					enum_values: ['a\x1fb', 'c']
				},
			]
		}
	})
	mut ctrl_e2 := new_dynamic_template_controller({
		'e2': ResponseTemplate{
			name:           'e2'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:        'code'
					field_type:  'string'
					required:    true
					enum_values: ['a', 'b\x1fc']
				},
			]
		}
	})
	assert ctrl_e1.activate('e1')
	_ = ctrl_e1.next_fast_forward_chunk()
	assert ctrl_e2.activate('e2')
	_ = ctrl_e2.next_fast_forward_chunk()
	assert active_mask_exact_source(&ctrl_e1, 'k') != active_mask_exact_source(&ctrl_e2, 'k')

	// 4. gbnf_state_exact_key preserves full 32-bit rule_id (no 16-bit truncation aliasing).
	st_lo := GbnfState{
		stacks: [[GbnfPos{
			rule_id:  1
			alt_idx:  0
			elem_idx: 0
		}]]
	}
	st_hi := GbnfState{
		stacks: [[GbnfPos{
			rule_id:  65537
			alt_idx:  0
			elem_idx: 0
		}]]
	}
	assert gbnf_state_exact_key(st_lo) != gbnf_state_exact_key(st_hi)
}

fn test_tag_dispatcher_fallback_matcher_and_offset_zero_tool_call() {
	tpl := ResponseTemplate{
		name:           'lookup'
		prefix_literal: '{'
		suffix_literal: '}'
		fields:         [
			TemplateField{
				name:       'id'
				field_type: 'integer'
				required:   true
			},
		]
	}
	tpls := {
		'lookup': tpl
	}

	// Kills line 641 mutant (!= -> ==) in the !has_open_matcher fallback path.
	mut fb_disp := new_default_tag_dispatcher()
	fb_disp.has_open_matcher = false
	ev_tpl := fb_disp.feed('<template:lookup>ok', tpls)
	assert ev_tpl.matched
	assert ev_tpl.action == .activate_template
	assert ev_tpl.target_name == 'lookup'
	assert ev_tpl.tail == 'ok'
	assert !fb_disp.in_suppressed

	fb_disp.reset_buffer()
	ev_sup := fb_disp.feed('<think>hidden <template:lookup>', tpls)
	assert !ev_sup.matched
	assert fb_disp.in_suppressed
	assert fb_disp.suppress_close_tag == '</think>'

	// Kills line 693 mutant (>= -> >) when <tool_call> starts at byte offset 0.
	mut fresh := new_default_tag_dispatcher()
	ev_zero := fresh.feed('<tool_call><function=lookup>arg', tpls)
	assert ev_zero.matched
	assert ev_zero.action == .activate_xml_tool
	assert ev_zero.target_name == 'lookup'
	assert ev_zero.in_tool_call
	assert ev_zero.tail == 'arg'

	// Empty open_tag or close_tag must never match via index_after('', 0) == 0.
	name_empty_open, s1, e1 := find_delimited_tag_trigger('lookup>', '', '>', tpls)
	assert name_empty_open == '' && s1 == -1 && e1 == -1
	tpls_with_empty := {
		'':       tpl
		'lookup': tpl
	}
	name_empty_close, s2, e2 := find_delimited_tag_trigger('<template:', '<template:', '',
		tpls_with_empty)
	assert name_empty_close == '' && s2 == -1 && e2 == -1
}

fn test_json_string_utf8_rem_rejects_stray_continuation_and_allows_split_utf8() {
	cont_a9 := [u8(0xA9)].bytestr()
	cont_80 := [u8(0x80)].bytestr()
	cont_b8_ad := [u8(0xB8), 0xAD].bytestr()
	lead_c3 := [u8(0xC3)].bytestr() // first byte of é (C3 A9)
	lead_e4_b8 := [u8(0xE4), 0xB8].bytestr() // first 2 bytes of 中 (E4 B8 AD)
	cont_ad := [u8(0xAD)].bytestr()
	lead_f0_9f := [u8(0xF0), 0x9F].bytestr() // first 2 bytes of 😀 (F0 9F 98 80)
	cont_98_80 := [u8(0x98), 0x80].bytestr()
	bad_lead_c0 := [u8(0xC0)].bytestr()
	bad_lead_f5 := [u8(0xF5)].bytestr()
	bad_c3_quote := [u8(0xC3), `"`].bytestr()
	cont_a9_quote := [u8(0xA9), `"`].bytestr()
	vocab := [
		cont_a9, // 0: stray continuation
		cont_80, // 1: stray continuation
		cont_b8_ad, // 2: 2 continuation bytes
		lead_c3, // 3: 2-byte lead
		lead_e4_b8, // 4: 3-byte prefix (rem=1)
		cont_ad, // 5: 1 continuation byte
		lead_f0_9f, // 6: 4-byte prefix (rem=2)
		cont_98_80, // 7: 2 continuation bytes
		bad_lead_c0, // 8: invalid overlong lead
		bad_lead_f5, // 9: invalid >U+10FFFF lead
		bad_c3_quote, // 10: incomplete UTF-8 closed by quote
		cont_a9_quote, // 11: continuation completing codepoint then closing quote
		'a', // 12: ASCII
		'"', // 13: closing quote
	]

	// Classifier excludes stray continuation / invalid UTF-8 from regular_masks[0] / unbounded fast path.
	assert tokenizer.classify_json_freetext_token(cont_a9) == .disallowed
	assert tokenizer.classify_json_freetext_token(cont_b8_ad) == .disallowed
	assert tokenizer.classify_json_freetext_token(bad_lead_c0) == .disallowed
	assert tokenizer.classify_json_freetext_token(bad_lead_f5) == .disallowed
	assert tokenizer.classify_json_freetext_token(bad_c3_quote) == .disallowed
	assert tokenizer.classify_json_freetext_token(lead_c3) == .regular
	assert tokenizer.classify_json_freetext_token(lead_e4_b8) == .regular
	ft_cache := tokenizer.new_json_freetext_token_cache(vocab)
	assert !tokenizer.json_freetext_mask_contains(ft_cache.regular_masks[0], 0)
	assert !tokenizer.json_freetext_mask_contains(ft_cache.regular_masks[0], 1)
	assert !tokenizer.json_freetext_mask_contains(ft_cache.regular_masks[0], 2)

	empty_fsm := dfa.new_json_grammar_fsm()
	mut ctrl := new_dynamic_template_controller({
		'u': ResponseTemplate{
			name:           'u'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:       's'
					field_type: 'string'
					required:   true
					min_length: 1
					max_length: 1
				},
			]
		}
	})
	assert ctrl.activate('u')
	_ = ctrl.next_fast_forward_chunk()
	ctrl.value_in_string = true

	// After ASCII 'a' at cur_len == max_len == 1: stray continuations rejected, '"' allowed.
	ctrl.value_buf = 'a'
	m_ascii := compile_template_mask(&ctrl, &empty_fsm, vocab)
	assert !m_ascii.is_allowed(0) && !m_ascii.is_allowed(1) && !m_ascii.is_allowed(2)
	assert !m_ascii.is_allowed(3) && !m_ascii.is_allowed(8) && !m_ascii.is_allowed(9)
	assert !m_ascii.is_allowed(10) && !m_ascii.is_allowed(11) && !m_ascii.is_allowed(12)
	assert m_ascii.is_allowed(13)

	// Start of string (cur_len == 0, utf8_rem == 0): valid multi-byte prefixes allowed, stray cont rejected.
	ctrl.value_buf = ''
	m_start := compile_template_mask(&ctrl, &empty_fsm, vocab)
	assert !m_start.is_allowed(0) && !m_start.is_allowed(2) && !m_start.is_allowed(8)
		&& !m_start.is_allowed(9) && !m_start.is_allowed(10)
	assert m_start.is_allowed(3) && m_start.is_allowed(4) && m_start.is_allowed(6)

	// Mid 2-byte UTF-8 after [0xC3] (cur_len == 1, utf8_rem == 1): 1-byte continuation allowed, '"' / 'a' / 2-byte cont rejected.
	ctrl.value_buf = lead_c3
	st_c3 := json_string_len_state(ctrl.value_buf)
	assert st_c3.cur_len == 1 && st_c3.utf8_rem == 1
	m_c3 := compile_template_mask(&ctrl, &empty_fsm, vocab)
	assert m_c3.is_allowed(0) && m_c3.is_allowed(1) && m_c3.is_allowed(5) && m_c3.is_allowed(11)
	assert !m_c3.is_allowed(2) && !m_c3.is_allowed(7) && !m_c3.is_allowed(3)
		&& !m_c3.is_allowed(12) && !m_c3.is_allowed(13)

	// Completed 2-byte UTF-8 [0xC3, 0xA9] (cur_len == 1, utf8_rem == 0): '"' allowed, stray cont rejected.
	ctrl.value_buf = lead_c3 + cont_a9
	m_ea := compile_template_mask(&ctrl, &empty_fsm, vocab)
	assert !m_ea.is_allowed(0) && m_ea.is_allowed(13)

	// Mid 3-byte UTF-8 after [0xE4, 0xB8] (cur_len == 1, utf8_rem == 1): [0xAD] allowed, '"' & 2-byte cont rejected.
	ctrl.value_buf = lead_e4_b8
	m_e4 := compile_template_mask(&ctrl, &empty_fsm, vocab)
	assert m_e4.is_allowed(5) && !m_e4.is_allowed(7) && !m_e4.is_allowed(13)

	// Mid 4-byte UTF-8 after [0xF0, 0x9F] (cur_len == 1, utf8_rem == 2):
	// 1-byte continuation advances utf8_rem 2 -> 1 (valid partial token); '"' and cont+'"' are rejected.
	ctrl.value_buf = lead_f0_9f
	m_f0 := compile_template_mask(&ctrl, &empty_fsm, vocab)
	assert m_f0.is_allowed(5) && m_f0.is_allowed(7) && !m_f0.is_allowed(13) && !m_f0.is_allowed(11)

	// RFC 3629 strict bounds: overlong (E0 80 AF, F0 80 80 AF), surrogates (ED A0 80), >U+10FFFF (F4 90 80 80).
	ov_e0 := [u8(0xE0), 0x80, 0xAF].bytestr()
	surr_ed := [u8(0xED), 0xA0, 0x80].bytestr()
	ov_f0 := [u8(0xF0), 0x80, 0x80, 0xAF].bytestr()
	hi_f4 := [u8(0xF4), 0x90, 0x80, 0x80].bytestr()
	bad_80 := [u8(0x80)].bytestr()
	bad_90 := [u8(0x90)].bytestr()
	bad_a0 := [u8(0xA0)].bytestr()
	lead_e0 := [u8(0xE0)].bytestr()
	lead_ed := [u8(0xED)].bytestr()
	lead_f0 := [u8(0xF0)].bytestr()
	lead_f4 := [u8(0xF4)].bytestr()
	rfc_vocab := [ov_e0, surr_ed, ov_f0, hi_f4, bad_80, bad_90, bad_a0, [u8(0x8F)].bytestr(),
		[u8(0x9F)].bytestr()]
	assert tokenizer.classify_json_freetext_token(ov_e0) == .disallowed
	assert tokenizer.classify_json_freetext_token(surr_ed) == .disallowed
	assert tokenizer.classify_json_freetext_token(ov_f0) == .disallowed
	assert tokenizer.classify_json_freetext_token(hi_f4) == .disallowed
	// Split-token bounds at utf8_rem == 2 and utf8_rem == 3.
	ctrl.value_buf = lead_e0
	m_le0 := compile_template_mask(&ctrl, &empty_fsm, rfc_vocab)
	assert !m_le0.is_allowed(4) && !m_le0.is_allowed(5) && m_le0.is_allowed(6) // E0 requires >= 0xA0
	ctrl.value_buf = lead_ed
	m_led := compile_template_mask(&ctrl, &empty_fsm, rfc_vocab)
	assert m_led.is_allowed(4) && m_led.is_allowed(8) && !m_led.is_allowed(6) // ED requires <= 0x9F
	ctrl.value_buf = lead_f0
	st_f0 := json_string_len_state(lead_f0)
	assert st_f0.utf8_rem == 3 && st_f0.utf8_min_b == 0x90 && st_f0.utf8_max_b == 0xBF
	m_lf0 := compile_template_mask(&ctrl, &empty_fsm, rfc_vocab)
	assert !m_lf0.is_allowed(4) && m_lf0.is_allowed(5) && m_lf0.is_allowed(6) // F0 requires >= 0x90
	ctrl.value_buf = lead_f4
	m_lf4 := compile_template_mask(&ctrl, &empty_fsm, rfc_vocab)
	assert m_lf4.is_allowed(4) && m_lf4.is_allowed(7) && !m_lf4.is_allowed(5) // F4 requires <= 0x8F
	// Invalid prefix sets state.invalid, rejects all tokens, and emits :inv in cache key.
	ctrl.value_buf = ov_e0
	st_inv := json_string_len_state(ov_e0)
	assert st_inv.invalid
	m_inv := compile_template_mask(&ctrl, &empty_fsm, vocab)
	for id := 0; id < vocab.len; id++ {
		assert !m_inv.is_allowed(id)
	}
	// Cross-check complete ASCII/UTF-8 tokens at cur_len=0, max_len=1 against independent_json_str_oracle.
	for tok in ['a', 'ab', '"', 'a"', '中', '中"'] {
		ctrl.value_buf = ''
		m_ck := compile_template_mask(&ctrl, &empty_fsm, [tok])
		want := independent_json_str_oracle('', tok, 1, 1, false, false, '}', 0)
		assert m_ck.is_allowed(0) == want
	}

	// Unbounded string cache isolation across utf8_rem=0, 1, 2, 3, bounds, and :inv.
	mut unb_ctrl := new_dynamic_template_controller({
		'unb_u': ResponseTemplate{
			name:           'unb_u'
			prefix_literal: '{'
			suffix_literal: '}'
			fields:         [
				TemplateField{
					name:       's'
					field_type: 'string'
					required:   true
					min_length: 0
					max_length: -1
				},
			]
		}
	})
	assert unb_ctrl.activate('unb_u')
	_ = unb_ctrl.next_fast_forward_chunk()
	unb_ctrl.value_in_string = true
	vsig := compute_vocab_signature(vocab)
	mut ucache := new_cross_grammar_mask_cache(16)
	unb_ctrl.value_buf = 'a'
	k0 := canonical_mask_cache_key(&unb_ctrl, vsig)
	w0 := ucache.compile_active_mask_words_cached_sig(&unb_ctrl, vocab, vsig)
	unb_ctrl.value_buf = lead_c3
	k1 := canonical_mask_cache_key(&unb_ctrl, vsig)
	w1 := ucache.compile_active_mask_words_cached_sig(&unb_ctrl, vocab, vsig)
	unb_ctrl.value_buf = lead_f0_9f
	k2 := canonical_mask_cache_key(&unb_ctrl, vsig)
	w2 := ucache.compile_active_mask_words_cached_sig(&unb_ctrl, vocab, vsig)
	unb_ctrl.value_buf = lead_e0
	k_e0 := canonical_mask_cache_key(&unb_ctrl, vsig)
	unb_ctrl.value_buf = lead_ed
	k_ed := canonical_mask_cache_key(&unb_ctrl, vsig)
	unb_ctrl.value_buf = ov_e0
	k_inv := canonical_mask_cache_key(&unb_ctrl, vsig)
	assert k0 != k1 && k1 != k2 && k0 != k2 && k_e0 != k_ed && k_inv.contains(':inv')
	// Kills xgrammar_cache.v:275 (> -> >=): utf8_rem == 0 must omit :ur and constraint suffix.
	assert !k0.contains(':ur') && !k0.contains(':ml') && !k0.contains(':inv')
	unb_ctrl.value_buf = ''
	assert canonical_mask_cache_key(&unb_ctrl, vsig) == k0
	unb_ctrl.value_buf = lead_c3 + cont_a9
	assert canonical_mask_cache_key(&unb_ctrl, vsig) == k0
	assert k1.contains(':ur1_80_bf') && k2.contains(':ur2_80_bf')
	assert k_e0.contains(':ur2_a0_bf') && k_ed.contains(':ur2_80_9f')
	assert ((w0[0] >> u32(13)) & u32(1)) == 1 && ((w0[0] >> u32(0)) & u32(1)) == 0
	assert ((w1[0] >> u32(13)) & u32(1)) == 0 && ((w1[0] >> u32(0)) & u32(1)) == 1
	assert ((w2[0] >> u32(13)) & u32(1)) == 0 && ((w2[0] >> u32(7)) & u32(1)) == 1
}

fn test_tag_dispatcher_suppress_closed_blocks_reentry_until_explicit_reset() {
	tpl := ResponseTemplate{
		name:   'lookup'
		syntax: .json
	}
	tpls := {
		'lookup': tpl
	}
	mut td := new_default_tag_dispatcher()
	assert !td.feed('<think>plan</think>', tpls).matched
	assert td.suppress_closed && !td.in_suppressed

	// Literal <think> after </think> must not re-enter suppression or block <template:lookup>.
	ev := td.feed('<think><template:lookup>ok', tpls)
	assert ev.matched && ev.action == .activate_template && ev.target_name == 'lookup'
	assert !td.in_suppressed

	// Explicit set_suppressed(true, ...) clears suppress_closed and re-enables suppression.
	td.set_suppressed(true, '</custom>')
	assert td.in_suppressed && !td.suppress_closed
	assert !td.feed('<template:lookup>', tpls).matched
	assert td.feed('</custom><template:lookup>after', tpls).matched
	assert td.suppress_closed && !td.in_suppressed
}

fn test_qwen_xml_xgrammar_cache_parity_and_inactive_complete_guards() {
	tools_json := '[
		{
			"type": "function",
			"function": {
				"name": "set_alarm",
				"parameters": {
					"type": "object",
					"properties": {
						"hour": { "type": "integer" },
						"label": { "type": "string" }
					},
					"required": ["hour", "label"]
				}
			}
		}
	]'
	mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(tools_json))
	mut local_cache := new_cross_grammar_mask_cache(16)
	vocab := ['\n<parameter=hour>\n', '<parameter=wrong>\n', '7', 'abc', '\n</parameter>',
		'</parameter>\n</function>\n</tool_call>', '</parameter>\n</tool_call>', 'wake up',
		'<function=evil>']
	vsig := u64(0x0123456789abcdef)

	// Inactive controller returns empty mask from both global and local cached entrypoints.
	assert compile_active_mask_words_cached_sig(&ctrl, vocab, vsig).len == 0
	assert local_cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig).len == 0

	// Active open/pending tag state: cache key empty and direct == cached.
	assert ctrl.on_text_emitted('<tool_call>\n<function=set_alarm>') == 'set_alarm'
	assert ctrl.active_syntax == .qwen_xml
	assert canonical_mask_cache_key(&ctrl, vsig) == ''
	open_direct := compile_active_mask_words(&ctrl, vocab)
	assert open_direct.len > 0
	assert compile_active_mask_words_cached_sig(&ctrl, vocab, vsig) == open_direct
	assert local_cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig) == open_direct

	// Closing tag state after integer value: direct == cached.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=hour>\n'
	ctrl.advance_after_model_token('7')
	assert canonical_mask_cache_key(&ctrl, vsig) == ''
	close_direct := compile_active_mask_words(&ctrl, vocab)
	assert close_direct.len > 0
	assert compile_active_mask_words_cached_sig(&ctrl, vocab, vsig) == close_direct
	assert local_cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig) == close_direct
	ctrl.advance_after_model_token('\n</parameter>')

	// Active string parameter state: direct == cached.
	assert ctrl.next_fast_forward_chunk() == '\n<parameter=label>\n'
	assert canonical_mask_cache_key(&ctrl, vsig) == ''
	str_direct := compile_active_mask_words(&ctrl, vocab)
	assert str_direct.len > 0
	assert compile_active_mask_words_cached_sig(&ctrl, vocab, vsig) == str_direct
	assert local_cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig) == str_direct

	// Complete (with active still forced true) must return empty mask (kills || -> &&).
	ctrl.complete = true
	assert compile_active_mask_words(&ctrl, vocab).len == 0
	assert compile_active_mask_words_cached_sig(&ctrl, vocab, vsig).len == 0
	assert local_cache.compile_active_mask_words_cached_sig(&ctrl, vocab, vsig).len == 0
}
