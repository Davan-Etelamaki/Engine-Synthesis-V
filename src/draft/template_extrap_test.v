module draft

fn make_test_vocab_and_encoder() (DigitVocabMap, map[string]u32, []string) {
	mut strs := []string{len: 256, init: ''}
	mut s2id := map[string]u32{}
	// Single-digit tokens 0..9 at IDs 15..24 (mirrors Qwen BPE)
	for d in 0 .. 10 {
		ch := ('0'[0] + u8(d)).ascii_str()
		id := u32(15 + d)
		strs[id] = ch
		s2id[ch] = id
	}
	fixed := {
		u32(10): '\n'
		u32(11): '-'
		u32(12): '#'
		u32(30): '  <rect x="'
		u32(31): '" y="'
		u32(32): '" width="'
		u32(33): '" height="'
		u32(34): '" fill="'
		u32(35): '"/>'
		u32(36): '  <stop offset="'
		u32(37): '%" stop-color="'
		u32(38): 'a'
		u32(39): 'b'
		u32(40): 'c'
		u32(41): 'd'
		u32(42): 'e'
		u32(43): 'f'
		u32(44): '  <g id="r'
		u32(45): '">'
		u32(46): '  </g>'
		u32(47): ', '
		u32(48): 'hello'
		u32(49): ' world'
		u32(50): ' foo'
		u32(51): ' bar'
		u32(52): ' baz'
		u32(53): ' qux'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	return dmap, s2id, strs
}

fn encode_test_parts(parts []string, s2id map[string]u32) []u32 {
	mut out := []u32{}
	for p in parts {
		if id := s2id[p] {
			out << id
		} else {
			for ch in p.bytes() {
				out << s2id[ch.ascii_str()] or { u32(0) }
			}
		}
	}
	return out
}

fn decode_test_toks(toks []u32, strs []string) string {
	mut out := ''
	for t in toks {
		if int(t) < strs.len {
			out += strs[t]
		}
	}
	return out
}

fn test_template_extrap_svg_rects_linear_progression() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	assert dmap.ready
	mut toks := []u32{}
	for i in 0 .. 3 {
		x := 80 + i * 50
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '100', '" width="', '40',
			'" height="', '200', '" fill="', '#123456', '"/>', '\n'], s2id)
	}
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 255)
	assert prop.source == 'template'
	assert prop.matched_periods == 3
	assert prop.period_len == 1
	assert prop.draft.len > 100
	dec := decode_test_toks(prop.draft, strs)
	assert dec.starts_with('  <rect x="230" y="100" width="40" height="200" fill="#123456"/>\n  <rect x="280" y="100"')
	assert dec.contains('  <rect x="330" y="100"')
	mut te_m := TemplateExtrapolator{}
	gated_miss := te_m.try_propose_gated(toks, &dmap, [u32(99)], 255)
	assert gated_miss.len == 0
	gated_hit := te_m.try_propose_gated(toks, &dmap, [prop.draft[0], prop.draft[1]], 255)
	assert gated_hit.len >= 14 && te_m.hits == 1
}

fn test_template_extrap_zero_padded_ids_and_multiline_block() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	mut toks := []u32{}
	for i in 1 .. 4 {
		id_s := '00${i}'
		y := i * 20
		toks << encode_test_parts(['  <g id="r', id_s, '">', '\n'], s2id)
		toks << encode_test_parts(['  <rect x="', '10', '" y="', '${y}', '" width="', '40',
			'" height="', '10', '"/>', '\n'], s2id)
		toks << encode_test_parts(['  </g>', '\n'], s2id)
	}
	// Also append partial prefix of the 4th block: '  <g id="r00'
	toks << encode_test_parts(['  <g id="r', '00'], s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 127)
	assert prop.source == 'template'
	assert prop.period_len == 3
	assert prop.matched_periods == 3
	dec := decode_test_toks(prop.draft, strs)
	assert dec.starts_with('4">\n  <rect x="10" y="80" width="40" height="10"/>\n  </g>\n  <g id="r005">')
}

fn test_template_extrap_partial_unpredictable_slot_stops_cleanly() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	mut toks := []u32{}
	// Irregular offsets (0, 35, 60 -> d1=35, 25 -> not linear), same hex color
	toks << encode_test_parts(['  <stop offset="', '0', '%" stop-color="', '#123456', '"/>', '\n'], s2id)
	toks << encode_test_parts(['  <stop offset="', '35', '%" stop-color="', '#123456', '"/>', '\n'], s2id)
	toks << encode_test_parts(['  <stop offset="', '60', '%" stop-color="', '#123456', '"/>', '\n'], s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 63)
	// Skeleton before unpredictable offset slot is only 1 token (< 6), so returns empty cleanly (no garbage).
	assert prop.draft.len == 0

	// Now make x linear (10, 20, 30) and y irregular (100, 145, 160) -> stops cleanly before y!
	mut toks2 := []u32{}
	toks2 << encode_test_parts(['  <rect x="', '10', '" width="', '40', '" height="', '200', '" y="', '100', '"/>', '\n'], s2id)
	toks2 << encode_test_parts(['  <rect x="', '20', '" width="', '40', '" height="', '200', '" y="', '145', '"/>', '\n'], s2id)
	toks2 << encode_test_parts(['  <rect x="', '30', '" width="', '40', '" height="', '200', '" y="', '160', '"/>', '\n'], s2id)
	prop2 := te.propose(toks2, &dmap, 63)
	assert prop2.source == 'template'
	dec2 := decode_test_toks(prop2.draft, strs)
	assert dec2 == '  <rect x="40" width="40" height="200" y="'
}

fn test_template_extrap_inline_numeric_fallback_and_negative_and_prose() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	// Inline single-digit arithmetic progression via draft_numeric_tokens: 1, 2, 3, 4,
	mut num_toks := []u32{}
	for _ in 0 .. 4 {
		num_toks << s2id['hello']
	}
	num_toks << encode_test_parts(['1', ', ', '2', ', ', '3', ', ', '4', ', '], s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(num_toks, &dmap, 16)
	assert prop.source == 'numeric'
	assert decode_test_toks(prop.draft, strs).starts_with('5, 6, 7, 8, 9')

	// Negative coordinates linear progression
	mut neg_toks := []u32{}
	for i in 0 .. 3 {
		x := -100 + i * 25
		neg_toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '-50', '" width="', '20',
			'" height="', '10', '"/>', '\n'], s2id)
	}
	prop_neg := te.propose(neg_toks, &dmap, 63)
	assert prop_neg.source == 'template'
	assert decode_test_toks(prop_neg.draft, strs).starts_with('  <rect x="-25" y="-50" width="20" height="10"/>\n  <rect x="0" y="-50"')

	// Non-matching prose must return empty
	prose := encode_test_parts(['hello', ' world', ' foo', ' bar', '\n', ' baz', ' qux', ' hello',
		' world', '\n', ' foo', ' bar', ' baz', ' qux', '\n', ' hello', ' world'], s2id)
	assert te.propose(prose, &dmap, 31).draft.len == 0
}

fn test_template_extrap_bandit_observe_ramp_and_reset() {
	dm := new_digit_vocab_map([u32(15), 16, 17, 18, 19, 20, 21, 22, 23, 24]!, u32(10), u32(11), u32(12))
	assert dm.ready && dm.digit_toks[0] == 15 && dm.digit_toks[9] == 24
	mut te := TemplateExtrapolator{}
	assert te.cap == 15 && te.streak == 0
	te.observe(15, 12, 511)
	assert te.streak == 1 && te.cap == 31
	te.observe(31, 31, 511)
	assert te.streak == 2 && te.cap == 63
	te.observe(63, 63, 511)
	assert te.streak == 3 && te.cap == 127
	te.observe(127, 127, 511)
	assert te.streak == 4 && te.cap == 255
	te.observe(255, 255, 511)
	assert te.streak == 5 && te.cap == 511
	// Reject resets cleanly
	te.observe(511, 2, 511)
	assert te.streak == 0 && te.cap == 15
}
