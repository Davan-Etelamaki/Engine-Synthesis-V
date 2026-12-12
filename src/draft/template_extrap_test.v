module draft

fn make_test_vocab_and_encoder() (DigitVocabMap, map[string]u32, []string) {
	mut strs := []string{len: 256, init: ''}
	mut s2id := map[string]u32{}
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

fn test_template_extrap_svg_rects_linear_and_replay_arbitration() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	assert dmap.ready
	mut toks := []u32{}
	for i in 0 .. 3 {
		x := 80 + i * 50
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '100', '" width="', '40',
			'" height="', '200', '" fill="', '#00e5ff', '"/>', '\n'], s2id)
	}
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 255)
	assert prop.source == 'template' && prop.has_nonconst_slot
	assert prop.matched_periods == 3 && prop.period_len == 1
	assert prop.draft.len > 100
	dec := decode_test_toks(prop.draft, strs)
	assert dec.starts_with('  <rect x="230" y="100" width="40" height="200" fill="#00e5ff"/>\n  <rect x="280" y="100"')

	// Arbitration: ReplaySAM proposes stale x="80" (sam_agree=1), while DFlash2 agrees with x="230" (tpl_agree=5)
	stale_replay := encode_test_parts(['  <rect x="', '80', '" y="', '100'], s2id)
	dflash_true := prop.draft[..5]
	mut te_m := TemplateExtrapolator{}
	superseded := te_m.try_propose_over_replay(toks, &dmap, dflash_true, stale_replay, true, 0, 511)
	assert superseded.len >= 60 && te_m.hits == 1

	// Verbatim replay protection: when ReplaySAM matches all DFlash2 tokens (sam_agree == tpl_agree), do not supersede
	mut te_v := TemplateExtrapolator{}
	not_superseded := te_v.try_propose_over_replay(toks, &dmap, dflash_true, dflash_true, true, 0, 511)
	assert not_superseded.len == 0
}

fn test_template_extrap_2d_10col_svg_grid_row_wrap() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	mut toks := []u32{}
	// Two complete 10-column rows: y=40 and y=80, x=40..490 step 50
	for row in 0 .. 2 {
		y := 40 + row * 40
		for col in 0 .. 10 {
			x := 40 + col * 50
			toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '${y}', '" width="', '30',
				'" height="', '24', '" fill="', '#00e5ff', '"/>', '\n'], s2id)
		}
	}
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 511)
	assert prop.source == 'template' && prop.has_nonconst_slot
	assert prop.period_len == 10 && prop.matched_periods == 2
	assert prop.draft.len == 511
	dec := decode_test_toks(prop.draft, strs)
	// Must extrapolate Row 2 (y=120) starting at x=40..490 AND wrap into Row 3 (y=160) at x=40!
	assert dec.starts_with('  <rect x="40" y="120" width="30" height="24" fill="#00e5ff"/>\n  <rect x="90" y="120"')
	assert dec.contains('  <rect x="490" y="120" width="30" height="24" fill="#00e5ff"/>\n  <rect x="40" y="160"')
}

fn test_template_extrap_varying_hex_color_wildcard() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	mut toks := []u32{}
	colors := ['#05010f', '#0a0524', '#1a0a3a']
	for i in 0 .. 3 {
		x := 100 + i * 50
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '100', '" width="', '40',
			'" height="', '200', '" fill="', colors[i], '"/>', '\n'], s2id)
	}
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 127)
	assert prop.source == 'template' && prop.has_nonconst_slot
	dec := decode_test_toks(prop.draft, strs)
	// Must extrapolate the entire predictable prefix and stop cleanly right after '#'
	assert dec == '  <rect x="250" y="100" width="40" height="200" fill="#'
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
	toks << encode_test_parts(['  <g id="r', '00'], s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 127)
	assert prop.source == 'template' && prop.period_len == 3 && prop.matched_periods == 3
	dec := decode_test_toks(prop.draft, strs)
	assert dec.starts_with('4">\n  <rect x="10" y="80" width="40" height="10"/>\n  </g>\n  <g id="r005">')
}

fn test_template_extrap_inline_numeric_fallback_and_negative_and_prose() {
	dmap, s2id, strs := make_test_vocab_and_encoder()
	mut num_toks := []u32{}
	for _ in 0 .. 4 {
		num_toks << s2id['hello']
	}
	num_toks << encode_test_parts(['1', ', ', '2', ', ', '3', ', ', '4', ', '], s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(num_toks, &dmap, 16)
	assert prop.source == 'numeric'
	assert decode_test_toks(prop.draft, strs).starts_with('5, 6, 7, 8, 9')

	mut neg_toks := []u32{}
	for i in 0 .. 3 {
		x := -100 + i * 25
		neg_toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '-50', '" width="', '20',
			'" height="', '10', '"/>', '\n'], s2id)
	}
	prop_neg := te.propose(neg_toks, &dmap, 63)
	assert prop_neg.source == 'template'
	assert decode_test_toks(prop_neg.draft, strs).starts_with('  <rect x="-25" y="-50" width="20" height="10"/>\n  <rect x="0" y="-50"')

	prose := encode_test_parts(['hello', ' world', ' foo', ' bar', '\n', ' baz', ' qux', ' hello',
		' world', '\n', ' foo', ' bar', ' baz', ' qux', '\n', ' hello', ' world'], s2id)
	assert te.propose(prose, &dmap, 31).draft.len == 0
}

fn test_template_extrap_bandit_observe_ramp_and_reset() {
	mut te := TemplateExtrapolator{}
	assert te.cap == 63 && te.streak == 0
	te.observe(63, 60, 511)
	assert te.streak == 1 && te.cap == 127
	te.observe(127, 127, 511)
	assert te.streak == 2 && te.cap == 255
	te.observe(255, 255, 511)
	assert te.streak == 3 && te.cap == 511
	te.observe(511, 2, 511)
	assert te.streak == 0 && te.cap == 63
}
