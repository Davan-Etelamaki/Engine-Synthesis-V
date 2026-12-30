// Scope: White-box unit tests for XGrammar mask caching, TagDispatcher, and GBNF DoS stack bounds.
// Targets: new_cross_grammar_mask_cache, CrossGrammarMaskCache, compute_vocab_signature, TagDispatcher, gbnf_max_stacks.
// Invariants: LRU eviction and clear semantics, cross-schema cache reuse, think-block suppression, and gr_max_work/gbnf_max_stacks termination bounds.
module grammar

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
}
