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
	// Fast width ramp on streak >= 1: 63 -> 255 -> 511 in 2 steps.
	te.observe(63, 60, 511)
	assert te.streak == 1 && te.cap == 255
	te.observe(255, 250, 511)
	assert te.streak == 2 && te.cap == 511
	te.observe(511, 511, 511)
	assert te.streak == 3 && te.cap == 511
	// Hysteresis band [40%, 60%) holds streak and cap without resetting.
	te.observe(100, 50, 511)
	assert te.streak == 3 && te.cap == 511
	// Miss (< 40% or < 4 accepted) resets to cold 63.
	te.observe(511, 2, 511)
	assert te.streak == 0 && te.cap == 63

	// Respects smaller max_tokens cap.
	mut te_small := TemplateExtrapolator{}
	te_small.observe(63, 60, 127)
	assert te_small.streak == 1 && te_small.cap == 127

	// End-to-end try_propose_over_replay fast ramp (63 -> 255 -> 511) on repeating SVG rects.
	dmap, s2id, _ := make_test_vocab_and_encoder()
	mut toks := []u32{}
	for i in 0 .. 3 {
		x := 80 + i * 50
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '100', '" width="', '40',
			'" height="', '200', '" fill="', '#00e5ff', '"/>', '\n'], s2id)
	}
	mut te_live := TemplateExtrapolator{}
	p0 := te_live.try_propose_over_replay(toks, &dmap, []u32{}, []u32{}, false, 0, 511)
	assert p0.len == 63
	te_live.observe(p0.len, p0.len, 511)
	assert te_live.streak == 1 && te_live.cap == 255
	p1 := te_live.try_propose_over_replay(toks, &dmap, []u32{}, []u32{}, false, 0, 511)
	assert p1.len == 255
	te_live.observe(p1.len, p1.len, 511)
	assert te_live.streak == 2 && te_live.cap == 511
	p2 := te_live.try_propose_over_replay(toks, &dmap, []u32{}, []u32{}, false, 0, 511)
	assert p2.len == 511

	// ReplayBandit fast ramp (63 -> 255 -> 511) when max_tokens == 511.
	rcfg := ReplayConfig{
		hybrid_tokens: 7
		max_tokens:    511
		gate_rounds:   1
		anchor_chunk:  true
	}
	mut b := new_replay_bandit(7)
	b.observe(rcfg, 63, 63)
	assert b.streak == 1 && b.cap == 255
	b.observe(rcfg, 255, 255)
	assert b.streak == 2 && b.cap == 511

	// ReplaySAM.match_sticky_follow fast ramp (63 -> 255 -> 511) when max_draft == 511.
	mut sam := new_replay_sam(4096)
	mut corpus := []u32{cap: 1024}
	for i in 0 .. 1024 {
		corpus << u32(5000 + i)
	}
	sam.ingest(corpus)
	m1 := sam.match_sticky_follow(corpus[16..20], 511)
	assert m1.draft.len == 63 && sam.follow_streak == 1
	m2 := sam.match_sticky_follow(corpus[79..83], 511)
	assert m2.draft.len == 255 && sam.follow_streak == 2
	m3 := sam.match_sticky_follow(corpus[334..338], 511)
	assert m3.draft.len == 511 && sam.follow_streak == 3
}

fn test_template_extrap_inline_decimal_and_cycling_palette() {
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
		u32(13): '.'
		u32(14): ' '
		u32(30): '<rect x="'
		u32(31): '" y="'
		u32(32): '" fill="'
		u32(33): '"/>'
		u32(34): '<path d="M '
		u32(35): ' L '
		u32(36): '<td>'
		u32(37): '</td>'
		u32(38): '>'
		u32(39): '<'
		u32(40): 'a'
		u32(41): 'b'
		u32(42): 'c'
		u32(43): 'd'
		u32(44): 'e'
		u32(45): 'f'
		u32(46): 'v="'
		u32(47): '" '
		u32(48): '/>'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready && dmap.has_dot
	te := TemplateExtrapolator{}

	// (a1) Inline SVG path without newlines: <path d="M 10 20 L 30 40 L 50 60 L 70 80
	path_toks := encode_test_parts(['<path d="M ', '10', ' ', '20', ' L ', '30', ' ', '40',
		' L ', '50', ' ', '60', ' L ', '70', ' ', '80', ' L '], s2id)
	p_path := te.propose(path_toks, &dmap, 63)
	assert p_path.source == 'template' && p_path.has_nonconst_slot
	dec_path := decode_test_toks(p_path.draft, strs)
	assert dec_path.starts_with('90 100 L 110 120')

	// (a2) Inline <rect .../><rect .../> without newlines
	mut rect_toks := []u32{}
	for i in 0 .. 3 {
		x := 10 + i * 20
		rect_toks << encode_test_parts(['<rect x="', '${x}', '" y="', '5', '" fill="', '#ff0000',
			'"/>'], s2id)
	}
	p_rect := te.propose(rect_toks, &dmap, 63)
	assert p_rect.source == 'template' && p_rect.has_nonconst_slot
	assert decode_test_toks(p_rect.draft, strs).starts_with('<rect x="70" y="5" fill="#ff0000"/><rect x="90"')

	// (b) Fixed-point decimals across integer carries: 0.2, 0.4, 0.6, 0.8 -> 1.0, 1.2
	mut dec_toks := []u32{}
	for dv in ['0.2', '0.4', '0.6', '0.8'] {
		dec_toks << encode_test_parts(['<rect x="', dv, '" y="', '1.5', '"/>', '\n'], s2id)
	}
	p_dec := te.propose(dec_toks, &dmap, 63)
	assert p_dec.source == 'template' && p_dec.has_nonconst_slot
	assert decode_test_toks(p_dec.draft, strs).starts_with('<rect x="1.0" y="1.5"/>\n<rect x="1.2" y="1.5"/>')

	// (b2) Decimals 12.5, 15.0, 17.5 -> 20.0, 22.5
	mut dec2_toks := []u32{}
	for dv in ['12.5', '15.0', '17.5'] {
		dec2_toks << encode_test_parts(['<rect x="', dv, '" y="', '10.0', '"/>', '\n'], s2id)
	}
	p_dec2 := te.propose(dec2_toks, &dmap, 63)
	assert p_dec2.source == 'template' && p_dec2.has_nonconst_slot
	assert decode_test_toks(p_dec2.draft, strs).starts_with('<rect x="20.0" y="10.0"/>\n<rect x="22.5" y="10.0"/>')

	// (c) Periodic #hex palette cycling (period_c = 2: #ff0000, #00ff00, #ff0000, #00ff00 -> #ff0000, #00ff00)
	mut cyc_toks := []u32{}
	pal := ['#ff0000', '#00ff00', '#ff0000', '#00ff00']
	for i in 0 .. 4 {
		x := 10 + i * 10
		cyc_toks << encode_test_parts(['<rect x="', '${x}', '" y="', '5', '" fill="', pal[i],
			'"/>', '\n'], s2id)
	}
	p_cyc := te.propose(cyc_toks, &dmap, 95)
	assert p_cyc.source == 'template' && p_cyc.has_nonconst_slot
	dec_cyc := decode_test_toks(p_cyc.draft, strs)
	assert dec_cyc.starts_with('<rect x="50" y="5" fill="#ff0000"/>\n<rect x="60" y="5" fill="#00ff00"/>')
}

fn test_replay_sam_match_consensus_and_virtual_tail_splice() {
	// Prior records: [10, 11, 12, 13, 14, 15, <val1>, 20, 21, 22]
	//                [10, 11, 12, 13, 14, 15, <val2>, 20, 21, 22]
	// Anchor [10, 11] has >=2 prior occurrences that agree on [12, 13, 14, 15] and diverge at <val1>=100 vs <val2>=200!
	mut sam := new_replay_sam(4096)
	hist := [
		u32(10), 11, 12, 13, 14, 15, 100, 20, 21, 22,
		10, 11, 12, 13, 14, 15, 200, 20, 21, 22,
	]
	for t in hist {
		sam.extend(t)
	}
	cons := sam.match_consensus([u32(99), 10, 11], 16)
	assert cons == [u32(12), 13, 14, 15]

	// Virtual-tail splice: neural draft ends on [10, 11], splice_virtual_tail_suffix appends invariant >=4-tok [12, 13, 14, 15]
	spliced := splice_virtual_tail_suffix(hist, [u32(300), 10, 11], &sam, 15)
	assert spliced == [u32(300), 10, 11, 12, 13, 14, 15]

	// Guard: <4-tok consensus must NOT be spliced onto neural draft.
	mut sam_short := new_replay_sam(4096)
	short_hist := [
		u32(10), 11, 12, 13, 14, 100, 20, 21,
		10, 11, 12, 13, 14, 200, 20, 21,
	]
	for t in short_hist {
		sam_short.extend(t)
	}
	assert sam_short.match_consensus([u32(99), 10, 11], 16) == [u32(12), 13, 14]
	assert splice_virtual_tail_suffix(short_hist, [u32(300), 10, 11], &sam_short, 31) == [u32(300), 10, 11]
}

fn make_html_svg_test_vocab() (DigitVocabMap, map[string]u32, []string) {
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
		u32(13): '.'
		u32(14): ' '
		u32(25): ','
		u32(30): '<div'
		u32(31): ' class="'
		u32(32): 'card'
		u32(33): '">'
		u32(34): '<h'
		u32(35): '>'
		u32(36): '</h'
		u32(37): '<p'
		u32(38): '</p'
		u32(39): '</div'
		u32(40): '<tr'
		u32(41): '<td'
		u32(42): '</td'
		u32(43): '</tr'
		u32(44): '<option'
		u32(45): ' value="'
		u32(46): '</option'
		u32(47): 'item'
		u32(48): ' {'
		u32(49): ' color:'
		u32(50): ';'
		u32(51): '}'
		u32(52): 'Alpha'
		u32(53): 'Beta'
		u32(54): 'Gamma'
		u32(55): 'First'
		u32(56): 'Second'
		u32(57): 'Third'
		u32(58): 'Alice'
		u32(59): 'Bob'
		u32(60): 'Charlie'
		u32(61): 'red'
		u32(62): 'blue'
		u32(63): 'green'
		u32(64): '<path d="'
		u32(65): '<polygon points="'
		u32(66): 'M'
		u32(67): 'L'
		u32(68): 'H'
		u32(69): 'Q'
		u32(70): 'The'
		u32(71): ' quick'
		u32(72): ' brown'
		u32(73): ' fox'
		u32(74): ' jumps'
		u32(75): ' slow'
		u32(76): ' red'
		u32(77): ' cat'
		u32(78): ' sleeps'
		u32(79): '</tr>'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	return dmap, s2id, strs
}

fn test_template_extrap_html_css_short_wildcard_prefix_and_bridge() {
	dmap, s2id, strs := make_html_svg_test_vocab()
	assert dmap.ready && dmap.has_space && dmap.has_comma
	te := TemplateExtrapolator{}

	// 1. HTML cards: <div class="card"><h3>...</h3><p>...</p></div>
	mut card_toks := []u32{}
	card_toks << encode_test_parts(['<div', ' class="', 'card', '">', '<h', '3', '>', 'Alpha',
		'</h', '3', '>', '<p', '>', 'First', '</p', '>', '</div', '>', '\n'], s2id)
	card_toks << encode_test_parts(['<div', ' class="', 'card', '">', '<h', '3', '>', 'Beta',
		'</h', '3', '>', '<p', '>', 'Second', '</p', '>', '</div', '>', '\n'], s2id)
	p_card := te.propose(card_toks, &dmap, 63)
	assert p_card.source == 'wildcard' && p_card.matched_periods == 2
	assert decode_test_toks(p_card.draft, strs) == '<div class="card"><h3>'

	// Bridge across first wildcard: partial ends inside </h3> -> completes </h3><p> and stops before <p> text.
	mut card_mid := card_toks.clone()
	card_mid << encode_test_parts(['<div', ' class="', 'card', '">', '<h', '3', '>', 'Gamma', '</h'], s2id)
	p_card_mid := te.propose(card_mid, &dmap, 63)
	assert p_card_mid.source == 'wildcard'
	assert decode_test_toks(p_card_mid.draft, strs) == '3><p>'

	// Bridge across second wildcard into next card: partial ends with </p -> completes ></div>\n<div class="card"><h3>.
	mut card_end := card_toks.clone()
	card_end << encode_test_parts(['<div', ' class="', 'card', '">', '<h', '3', '>', 'Gamma',
		'</h', '3', '>', '<p', '>', 'Third', '</p'], s2id)
	p_card_end := te.propose(card_end, &dmap, 63)
	assert p_card_end.source == 'wildcard'
	assert decode_test_toks(p_card_end.draft, strs) == '></div>\n<div class="card"><h3>'

	// 2. HTML table rows with incrementing numeric slot + varying text slot: <tr><td>1</td><td>Alice</td></tr>
	mut tr_toks := []u32{}
	tr_toks << encode_test_parts(['<tr', '>', '<td', '>', '1', '</td', '>', '<td', '>', 'Alice',
		'</td', '>', '</tr', '>', '\n'], s2id)
	tr_toks << encode_test_parts(['<tr', '>', '<td', '>', '2', '</td', '>', '<td', '>', 'Bob',
		'</td', '>', '</tr', '>', '\n'], s2id)
	p_tr := te.propose(tr_toks, &dmap, 63)
	assert p_tr.source == 'wildcard' && p_tr.has_nonconst_slot
	assert decode_test_toks(p_tr.draft, strs) == '<tr><td>3</td><td>'

	// 3. HTML <option value="1">Alpha</option> -> <option value="3">
	mut opt_toks := []u32{}
	opt_toks << encode_test_parts(['<option', ' value="', '1', '">', 'Alpha', '</option', '>', '\n'], s2id)
	opt_toks << encode_test_parts(['<option', ' value="', '2', '">', 'Beta', '</option', '>', '\n'], s2id)
	p_opt := te.propose(opt_toks, &dmap, 63)
	assert p_opt.source == 'wildcard' && p_opt.has_nonconst_slot
	assert decode_test_toks(p_opt.draft, strs) == '<option value="3">'

	// 4. CSS rules: .item-1 { color: red; } / .item-2 { color: blue; } -> .item-3 { color: 
	mut css_toks := []u32{}
	css_toks << encode_test_parts(['.', 'item', '-', '1', ' {', ' color:', ' ', 'red', ';', ' ', '}', '\n'], s2id)
	css_toks << encode_test_parts(['.', 'item', '-', '2', ' {', ' color:', ' ', 'blue', ';', ' ', '}', '\n'], s2id)
	p_css := te.propose(css_toks, &dmap, 63)
	assert p_css.source == 'wildcard' && p_css.has_nonconst_slot
	assert decode_test_toks(p_css.draft, strs) == '.item-3 { color: '

	// Inline CSS without newlines (delimited by '}')
	mut css_inline := []u32{}
	css_inline << encode_test_parts(['.', 'item', '-', '1', ' {', ' color:', ' ', 'red', ';', ' ', '}'], s2id)
	css_inline << encode_test_parts([' ', '.', 'item', '-', '2', ' {', ' color:', ' ', 'blue', ';', ' ', '}'], s2id)
	css_inline << encode_test_parts([' ', '.', 'item', '-', '3', ' {', ' color:', ' ', 'green', ';', ' ', '}'], s2id)
	p_css_in := te.propose(css_inline, &dmap, 63)
	assert p_css_in.source == 'wildcard' && p_css_in.has_nonconst_slot
	assert decode_test_toks(p_css_in.draft, strs) == ' .item-4 { color: '

	// 5. Prose safety guard: two prose lines sharing only 1 leading token must NOT trigger wildcard.
	prose := encode_test_parts(['The', ' quick', ' brown', ' fox', ' jumps', '.', '\n',
		'The', ' slow', ' red', ' cat', ' sleeps', '.', '\n'], s2id)
	assert te.propose(prose, &dmap, 63).draft.len == 0
}

fn test_template_extrap_svg_path_and_polygon_coord_progressions() {
	dmap, s2id, strs := make_html_svg_test_vocab()
	te := TemplateExtrapolator{}

	// 1. SVG <path d="M 10 20 L 30 40 L 50 60"> with separate ' ', 'L', ' ' tokens (integers).
	p_int := encode_test_parts(['<path d="', 'M', ' ', '10', ' ', '20', ' ', 'L', ' ', '30', ' ',
		'40', ' ', 'L', ' ', '50', ' ', '60'], s2id)
	res_int := te.propose(p_int, &dmap, 63)
	assert res_int.source == 'svg_coord' && res_int.has_nonconst_slot && res_int.matched_periods == 3
	assert decode_test_toks(res_int.draft, strs).starts_with(' L 70 80 L 90 100 L 110 120')

	// 2. SVG <path d="M 1.5 2.5 L 3.0 5.0 L 4.5 7.5"> (fixed-precision decimals).
	p_dec := encode_test_parts(['<path d="', 'M', ' ', '1.5', ' ', '2.5', ' ', 'L', ' ', '3.0', ' ',
		'5.0', ' ', 'L', ' ', '4.5', ' ', '7.5'], s2id)
	res_dec := te.propose(p_dec, &dmap, 63)
	assert res_dec.source == 'svg_coord' && res_dec.has_nonconst_slot
	assert decode_test_toks(res_dec.draft, strs).starts_with(' L 6.0 10.0 L 7.5 12.5')

	// 3. SVG <path d="M 0 0 H 10 H 20 H 30"> (1-coord H command) and Q (4-coord quadratic Bezier).
	p_h := encode_test_parts(['<path d="', 'M', ' ', '0', ' ', '0', ' ', 'H', ' ', '10', ' ', 'H',
		' ', '20', ' ', 'H', ' ', '30'], s2id)
	res_h := te.propose(p_h, &dmap, 63)
	assert res_h.source == 'svg_coord'
	assert decode_test_toks(res_h.draft, strs).starts_with(' H 40 H 50 H 60')

	p_q := encode_test_parts(['<path d="', 'M', ' ', '0', ' ', '0', ' ', 'Q', ' ', '10', ' ', '20',
		' ', '30', ' ', '40', ' ', 'Q', ' ', '20', ' ', '30', ' ', '40', ' ', '50', ' ', 'Q', ' ',
		'30', ' ', '40', ' ', '50', ' ', '60'], s2id)
	res_q := te.propose(p_q, &dmap, 63)
	assert res_q.source == 'svg_coord' && res_q.slot_count == 4
	assert decode_test_toks(res_q.draft, strs).starts_with(' Q 40 50 60 70')

	// 4. SVG <path d="M 10 20 L 30 40 50 60 70 80"> (implicit repeated L pairs).
	p_imp := encode_test_parts(['<path d="', 'M', ' ', '10', ' ', '20', ' ', 'L', ' ', '30', ' ',
		'40', ' ', '50', ' ', '60', ' ', '70', ' ', '80'], s2id)
	res_imp := te.propose(p_imp, &dmap, 63)
	assert res_imp.source == 'svg_coord'
	assert decode_test_toks(res_imp.draft, strs).starts_with(' 90 100 110 120')

	// 5. SVG <polygon points="10,20 30,40 50,60"> (integers, trailing space, and partial x,).
	poly_int := encode_test_parts(['<polygon points="', '10', ',', '20', ' ', '30', ',', '40', ' ',
		'50', ',', '60'], s2id)
	res_poly := te.propose(poly_int, &dmap, 63)
	assert res_poly.source == 'svg_coord' && res_poly.matched_periods == 3
	assert decode_test_toks(res_poly.draft, strs).starts_with(' 70,80 90,100 110,120')

	mut poly_part := poly_int.clone()
	poly_part << encode_test_parts([' ', '70', ','], s2id)
	res_poly_part := te.propose(poly_part, &dmap, 63)
	assert res_poly_part.source == 'svg_coord'
	assert decode_test_toks(res_poly_part.draft, strs).starts_with('80 90,100 110,120')

	// 6. SVG <polygon points="10.5,20.25 15.5,22.75 20.5,25.25"> (fixed-precision decimals).
	poly_dec := encode_test_parts(['<polygon points="', '10.5', ',', '20.25', ' ', '15.5', ',',
		'22.75', ' ', '20.5', ',', '25.25'], s2id)
	res_poly_dec := te.propose(poly_dec, &dmap, 63)
	assert res_poly_dec.source == 'svg_coord' && res_poly_dec.has_nonconst_slot
	assert decode_test_toks(res_poly_dec.draft, strs).starts_with(' 25.5,27.75 30.5,30.25')
}
