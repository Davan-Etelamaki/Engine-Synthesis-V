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
	assert te_live.streak == 1 && te_live.cap == 511
	p1 := te_live.try_propose_over_replay(toks, &dmap, []u32{}, []u32{}, false, 0, 511)
	assert p1.len == 511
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

fn make_grid_multiline_test_vocab() (DigitVocabMap, map[string]u32, []string) {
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
		u32(26): '  '
		u32(27): 'a'
		u32(28): 'b'
		u32(29): 'c'
		u32(30): 'd'
		u32(31): 'e'
		u32(32): 'f'
		u32(33): '  <rect x="'
		u32(34): '" y="'
		u32(35): '" width="'
		u32(36): '" height="'
		u32(37): '" fill="'
		u32(38): '"/>'
		u32(39): '  <rect id="tile-'
		u32(40): '" x="'
		u32(41): '<g transform="translate('
		u32(42): ', '
		u32(43): ')">'
		u32(44): '  <rect width="'
		u32(45): '  <text x="'
		u32(46): '">'
		u32(47): '</text>'
		u32(48): '</g>'
		u32(49): '<div class="card" id="card-'
		u32(50): '  <h'
		u32(51): '>'
		u32(52): '</h'
		u32(53): '  <p class="val">'
		u32(54): '</p>'
		u32(55): '</div>'
		u32(56): 'Metric '
		u32(57): 'Alpha'
		u32(58): 'Beta'
		u32(59): 'Gamma'
		u32(60): '<section id="s-'
		u32(61): '</'
		u32(62): 'section'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	return dmap, s2id, strs
}

fn test_template_extrap_2d_grid_locks_at_elem_12_and_wraps_multi_rows() {
	dmap, s2id, strs := make_grid_multiline_test_vocab()
	te := TemplateExtrapolator{}

	// Build 10x8 grid up to element 11 (row 0 = 10 elems, row 1 = 1 elem: x=0, y=100).
	mut toks := []u32{}
	for idx in 0 .. 11 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '${y}', '" width="', '80',
			'" height="', '80', '" fill="', '#3b82f6', '"/>', '\n'], s2id)
	}
	// Element 11 (x=0, y=100) after 10 exact linear row-0 elements locks 2D grid immediately.
	prop11 := te.propose(toks, &dmap, 511)
	assert prop11.source == 'template' && prop11.period_len == 10 && prop11.draft.len == 511
	assert decode_test_toks(prop11.draft, strs).starts_with('  <rect x="100" y="100" width="80" height="80" fill="#3b82f6"/>\n')

	// Add element 12 (idx=11: x=100, y=100) -> 2D grid locks on immediately!
	toks << encode_test_parts(['  <rect x="', '100', '" y="', '100', '" width="', '80',
		'" height="', '80', '" fill="', '#3b82f6', '"/>', '\n'], s2id)
	prop12 := te.propose(toks, &dmap, 511)
	assert prop12.source == 'template' && prop12.has_nonconst_slot
	assert prop12.period_len == 10 && prop12.draft.len == 511
	dec12 := decode_test_toks(prop12.draft, strs)
	// Predicts remaining row 1, wraps to row 2 (x=900,y=100 -> x=0,y=200), and wraps to row 3!
	assert dec12.starts_with('  <rect x="200" y="100" width="80" height="80" fill="#3b82f6"/>\n')
	assert dec12.contains('  <rect x="900" y="100" width="80" height="80" fill="#3b82f6"/>\n  <rect x="0" y="200" width="80" height="80" fill="#3b82f6"/>\n  <rect x="100" y="200"')
	assert dec12.contains('  <rect x="900" y="200" width="80" height="80" fill="#3b82f6"/>\n  <rect x="0" y="300"')

	// At element 18 (row 0 = 10 elems, row 1 = 8 elems), 2D grid must supersede 1D linear
	// and wrap x=900,y=100 -> x=0,y=200 instead of mispredicting x=1000,y=100!
	for idx in 12 .. 18 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '${y}', '" width="', '80',
			'" height="', '80', '" fill="', '#3b82f6', '"/>', '\n'], s2id)
	}
	prop18 := te.propose(toks, &dmap, 511)
	assert prop18.period_len == 10 && prop18.draft.len == 511
	dec18 := decode_test_toks(prop18.draft, strs)
	assert dec18.starts_with('  <rect x="800" y="100" width="80" height="80" fill="#3b82f6"/>\n  <rect x="900" y="100" width="80" height="80" fill="#3b82f6"/>\n  <rect x="0" y="200"')
	assert !dec18.contains('x="1000"')

	// After 55 elements (window truncates row 0 with non-zero phase), 2D grid still locks on!
	for idx in 18 .. 55 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		toks << encode_test_parts(['  <rect x="', '${x}', '" y="', '${y}', '" width="', '80',
			'" height="', '80', '" fill="', '#3b82f6', '"/>', '\n'], s2id)
	}
	prop55 := te.propose(toks, &dmap, 511)
	assert prop55.period_len == 10 && prop55.draft.len == 511
	dec55 := decode_test_toks(prop55.draft, strs)
	assert dec55.starts_with('  <rect x="500" y="500" width="80" height="80" fill="#3b82f6"/>\n')
	assert dec55.contains('  <rect x="900" y="500" width="80" height="80" fill="#3b82f6"/>\n  <rect x="0" y="600"')
}

fn test_template_extrap_2d_grid_with_linear_index_palette_and_decimals() {
	dmap, s2id, strs := make_grid_multiline_test_vocab()
	te := TemplateExtrapolator{}

	// 1. 4-col grid with 1D linear tile-id (1..6) AND 3-color cycling palette.
	pal := ['#ef4444', '#3b82f6', '#10b981']
	mut toks := []u32{}
	for idx in 0 .. 6 {
		x := (idx % 4) * 50
		y := (idx / 4) * 60
		toks << encode_test_parts(['  <rect id="tile-', '${idx + 1}', '" x="', '${x}', '" y="',
			'${y}', '" fill="', pal[idx % 3], '"/>', '\n'], s2id)
	}
	prop := te.propose(toks, &dmap, 511)
	assert prop.source == 'template' && prop.period_len == 4 && prop.has_nonconst_slot
	dec := decode_test_toks(prop.draft, strs)
	assert dec.starts_with('  <rect id="tile-7" x="100" y="60" fill="#ef4444"/>\n  <rect id="tile-8" x="150" y="60" fill="#3b82f6"/>\n  <rect id="tile-9" x="0" y="120" fill="#10b981"/>\n  <rect id="tile-10" x="50" y="120" fill="#ef4444"/>')

	// 2. Fixed-precision decimal 2D grid (W=3: x=0.0, 1.5, 3.0; y=0.0, 2.5, 5.0).
	xs := ['0.0', '1.5', '3.0']
	ys := ['0.0', '2.5']
	mut dec_toks := []u32{}
	for idx in 0 .. 5 {
		dec_toks << encode_test_parts(['  <rect x="', xs[idx % 3], '" y="', ys[idx / 3],
			'" fill="', '#3b82f6', '"/>', '\n'], s2id)
	}
	p_dec := te.propose(dec_toks, &dmap, 255)
	assert p_dec.source == 'template' && p_dec.period_len == 3
	d_dec := decode_test_toks(p_dec.draft, strs)
	assert d_dec.starts_with('  <rect x="3.0" y="2.5" fill="#3b82f6"/>\n  <rect x="0.0" y="5.0" fill="#3b82f6"/>\n  <rect x="1.5" y="5.0"')
}

fn test_template_extrap_multiline_svg_g_translate_blocks() {
	dmap, s2id, strs := make_grid_multiline_test_vocab()
	te := TemplateExtrapolator{}

	// 1. 1D multi-line <g transform="translate(x, y)"> blocks (4 lines each), tested mid-block!
	mut g_toks := []u32{}
	for i in 0 .. 2 {
		x := i * 100
		g_toks << encode_test_parts(['<g transform="translate(', '${x}', ', ', '0', ')">', '\n'], s2id)
		g_toks << encode_test_parts(['  <rect width="', '80', '" height="', '80', '" fill="', '#3b82f6', '"/>', '\n'], s2id)
		g_toks << encode_test_parts(['  <text x="', '40', '" y="', '45', '">', '${i + 1}', '</text>', '\n'], s2id)
		g_toks << encode_test_parts(['</g>', '\n'], s2id)
	}
	// Mid-block partial: first line of block 3 already emitted!
	mut g_mid := g_toks.clone()
	g_mid << encode_test_parts(['<g transform="translate(', '200', ', ', '0', ')">', '\n', '  <rect width="'], s2id)
	p_mid := te.propose(g_mid, &dmap, 255)
	assert p_mid.source == 'template' && p_mid.period_len == 4 && p_mid.has_nonconst_slot
	dec_mid := decode_test_toks(p_mid.draft, strs)
	assert dec_mid.starts_with('80" height="80" fill="#3b82f6"/>\n  <text x="40" y="45">3</text>\n</g>\n<g transform="translate(300, 0)">')

	// 2. 2D grid of multi-line <g transform="translate(x, y)"> blocks (W=3, 5 blocks -> wraps!).
	mut g2d := []u32{}
	for idx in 0 .. 5 {
		x := (idx % 3) * 100
		y := (idx / 3) * 100
		g2d << encode_test_parts(['<g transform="translate(', '${x}', ', ', '${y}', ')">', '\n'], s2id)
		g2d << encode_test_parts(['  <rect width="', '80', '" height="', '80', '" fill="', '#3b82f6', '"/>', '\n'], s2id)
		g2d << encode_test_parts(['  <text x="', '40', '" y="', '45', '">', '${idx + 1}', '</text>', '\n'], s2id)
		g2d << encode_test_parts(['</g>', '\n'], s2id)
	}
	p_g2d := te.propose(g2d, &dmap, 511)
	assert p_g2d.source == 'template' && p_g2d.period_len == 3 && p_g2d.has_nonconst_slot
	dec_g2d := decode_test_toks(p_g2d.draft, strs)
	assert dec_g2d.starts_with('<g transform="translate(200, 100)">\n  <rect width="80" height="80" fill="#3b82f6"/>\n  <text x="40" y="45">6</text>\n</g>\n<g transform="translate(0, 200)">')
}

fn test_template_extrap_multiline_html_cards_deterministic_and_wildcard() {
	dmap, s2id, strs := make_grid_multiline_test_vocab()
	te := TemplateExtrapolator{}

	// 1. Fully deterministic multi-line HTML <div class="card"> (mid-block after line 1).
	mut det_cards := []u32{}
	for i in 1 .. 3 {
		det_cards << encode_test_parts(['<div class="card" id="card-', '${i}', '">', '\n'], s2id)
		det_cards << encode_test_parts(['  <h', '3', '>', 'Metric ', '${i}', '</h', '3', '>', '\n'], s2id)
		det_cards << encode_test_parts(['  <p class="val">', '${i * 100}', '</p>', '\n'], s2id)
		det_cards << encode_test_parts(['</div>', '\n'], s2id)
	}
	mut det_mid := det_cards.clone()
	det_mid << encode_test_parts(['<div class="card" id="card-', '3', '">', '\n'], s2id)
	p_det := te.propose(det_mid, &dmap, 255)
	assert p_det.source == 'template' && p_det.period_len == 4 && p_det.has_nonconst_slot
	dec_det := decode_test_toks(p_det.draft, strs)
	assert dec_det.starts_with('  <h3>Metric 3</h3>\n  <p class="val">300</p>\n</div>\n<div class="card" id="card-4">\n  <h3>Metric 4</h3>\n  <p class="val">400</p>\n</div>\n')

	// 2. Multi-line HTML <div class="card"> with varying inner text wildcard (Alpha / Beta).
	mut wc_cards := []u32{}
	titles := ['Alpha', 'Beta']
	for i in 0 .. 2 {
		wc_cards << encode_test_parts(['<div class="card" id="card-', '${i + 1}', '">', '\n'], s2id)
		wc_cards << encode_test_parts(['  <h', '3', '>', titles[i], '</h', '3', '>', '\n'], s2id)
		wc_cards << encode_test_parts(['  <p class="val">', '${(i + 1) * 100}', '</p>', '\n'], s2id)
		wc_cards << encode_test_parts(['</div>', '\n'], s2id)
	}
	// At block boundary: extrapolates card-3 prefix and stops cleanly right before varying title!
	p_wc := te.propose(wc_cards, &dmap, 127)
	assert p_wc.source == 'wildcard' && p_wc.period_len == 4 && p_wc.has_nonconst_slot
	assert decode_test_toks(p_wc.draft, strs) == '<div class="card" id="card-3">\n  <h3>'

	// Mid-block after varying title Gamma + '</h': bridges through <p class="val">300</p> into card-4!
	mut wc_mid := wc_cards.clone()
	wc_mid << encode_test_parts(['<div class="card" id="card-', '3', '">', '\n'], s2id)
	wc_mid << encode_test_parts(['  <h', '3', '>', 'Gamma', '</h'], s2id)
	p_wc_mid := te.propose(wc_mid, &dmap, 127)
	assert p_wc_mid.source == 'wildcard' && p_wc_mid.period_len == 4
	assert decode_test_toks(p_wc_mid.draft, strs) == '3>\n  <p class="val">300</p>\n</div>\n<div class="card" id="card-4">\n  <h3>'

	// 3. 3-token BPE closing tag split (['</', 'section', '>']) on multi-line <section> blocks.
	mut sec_toks := []u32{}
	for i in 1 .. 3 {
		sec_toks << encode_test_parts(['<section id="s-', '${i}', '">', '\n'], s2id)
		sec_toks << encode_test_parts(['  <p class="val">', '${i * 10}', '</p>', '\n'], s2id)
		sec_toks << encode_test_parts(['</', 'section', '>', '\n'], s2id)
	}
	sec_toks << encode_test_parts(['<section id="s-', '3', '">', '\n'], s2id)
	p_sec := te.propose(sec_toks, &dmap, 127)
	assert p_sec.source == 'template' && p_sec.period_len == 3 && p_sec.has_nonconst_slot
	assert decode_test_toks(p_sec.draft, strs).starts_with('  <p class="val">30</p>\n</section>\n<section id="s-4">')
}

fn test_template_extrap_fresh_10x8_grid_svg_qwen_bpe_and_typo_recovery() {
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
		u32(13): ' '
		u32(30): '<'
		u32(31): 'svg'
		u32(32): ' viewBox'
		u32(33): '="'
		u32(34): '">'
		u32(35): 'rect'
		u32(36): ' x'
		u32(37): '"'
		u32(38): ' y'
		u32(39): ' width'
		u32(40): ' height'
		u32(41): ' fill'
		u32(42): '="#'
		u32(43): 'f'
		u32(44): 'e'
		u32(45): ' />'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready
	te := TemplateExtrapolator{}

	encode_rect := fn [s2id] (x int, y int) []u32 {
		return encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', '4', 'f',
			'46', 'e', '5', '"', ' />', '\n'], s2id)
	}

	mut toks := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000', ' ',
		'800', '">', '\n'], s2id)
	for idx in 0 .. 11 {
		toks << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	// Element 11 (x=0, y=100) locks 2D grid immediately (no bogus negative-x 2-point extrapolation).
	p11 := te.propose(toks, &dmap, 511)
	dec11 := decode_test_toks(p11.draft, strs)
	assert p11.source == 'template' && p11.period_len == 10 && !dec11.contains('x="-900"')
	assert dec11.starts_with('<rect x="100" y="100" width="90" height="90" fill="#4f46e5" />\n')

	// Element 12 (x=100, y=100) locks 2D grid immediately and emits 511 exact tokens across multiple row wraps.
	toks << encode_rect(100, 100)
	p12 := te.propose(toks, &dmap, 511)
	assert p12.source == 'template' && p12.period_len == 10 && p12.draft.len == 511
	mut expected := []u32{}
	for idx in 12 .. 35 {
		expected << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	assert p12.draft == expected[..511]
	dec12 := decode_test_toks(p12.draft, strs)
	assert dec12.starts_with('<rect x="200" y="100" width="90" height="90" fill="#4f46e5" />\n')
	assert dec12.contains('<rect x="900" y="100" width="90" height="90" fill="#4f46e5" />\n<rect x="0" y="200"')

	// At element 16 (x=500, y=100), 511 tokens spans TWO full row wraps (row 1->2 and row 2->3).
	for idx in 12 .. 16 {
		toks << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	p16 := te.propose(toks, &dmap, 511)
	assert p16.source == 'template' && p16.period_len == 10 && p16.draft.len == 511
	dec16 := decode_test_toks(p16.draft, strs)
	assert dec16.contains('<rect x="900" y="100" width="90" height="90" fill="#4f46e5" />\n<rect x="0" y="200"')
	assert dec16.contains('<rect x="900" y="200" width="90" height="90" fill="#4f46e5" />\n<rect x="0" y="300"')

	// Append rows through element 30, then inject the 1-line typo at element 31 (x=0, y=300 missing height=").
	for idx in 16 .. 30 {
		toks << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	toks << encode_test_parts(['<', 'rect', ' x', '="', '0', '"', ' y', '="', '300', '"',
		' width', '="', '90', '"', ' ', '90', '"', ' fill', '="#', '4', 'f', '46', 'e', '5', '"',
		' />', '\n'], s2id)
	for idx in 31 .. 41 {
		toks << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	// Element 41 (x=0, y=400) must not emit bogus x="-900".
	p41 := te.propose(toks, &dmap, 511)
	assert !decode_test_toks(p41.draft, strs).contains('x="-900"')

	// Element 42 (x=100, y=400): only 1 wrap after typo with phase=1 -> must re-lock immediately!
	toks << encode_rect(100, 400)
	p42 := te.propose(toks, &dmap, 511)
	assert p42.source == 'template' && p42.period_len == 10 && p42.draft.len == 511
	mut exp_post := []u32{}
	for idx in 42 .. 65 {
		exp_post << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	assert p42.draft == exp_post[..511]
}

fn test_template_extrap_fresh_10x8_grid_svg_fused_nl_replay_hits() {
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
		u32(13): ' '
		u32(30): '<'
		u32(31): 'svg'
		u32(32): ' viewBox'
		u32(33): '="'
		u32(34): '">\n'
		u32(35): 'rect'
		u32(36): ' x'
		u32(37): '"'
		u32(38): ' y'
		u32(39): ' width'
		u32(40): ' height'
		u32(41): ' fill'
		u32(42): '="#'
		u32(43): 'f'
		u32(44): 'e'
		u32(45): ' />\n'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready && dmap.ends_with_nl[s2id[' />\n']] && dmap.ends_with_nl[s2id['">\n']]

	encode_rect := fn [s2id] (x int, y int) []u32 {
		return encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', '4', 'f',
			'4', '6', 'e', '5', '"', ' />\n'], s2id)
	}
	mut full := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000', ' ',
		'800', '">\n'], s2id)
	for idx in 0 .. 59 {
		full << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}

	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut pos := 12
	sam.ingest(full[..pos])
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		}
	}
	e_acc := f64(te.total_accepted) / f64(te.hits)
	assert te.hits >= 4 && te.hits <= 8
	assert e_acc > 180.0
	assert te.total_accepted > u64(full.len * 8 / 10)
}

fn test_template_extrap_fresh_html_40_cards_whitespace_typo_tolerance() {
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
		u32(13): ' '
		u32(30): '<'
		u32(31): 'div'
		u32(32): ' class'
		u32(33): '="'
		u32(34): 'card'
		u32(35): '"'
		u32(36): ' id'
		u32(37): 'card-'
		u32(38): '"><'
		u32(39): 'h'
		u32(40): '>'
		u32(41): 'Metric'
		u32(42): '</'
		u32(43): 'p'
		u32(44): 'val'
		u32(45): 'span'
		u32(46): 'delta'
		u32(47): '+'
		u32(48): '%</'
		u32(49): '>\n'
		u32(50): '">'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready && dmap.ends_with_nl[s2id['>\n']]

	encode_card := fn [s2id] (idx int, dbl_space bool) []u32 {
		mut parts := ['<', 'div', ' class', '="', 'card', '"']
		if dbl_space {
			parts << ' '
		}
		parts << [' id', '="', 'card-', '${idx}', '"><', 'h', '3', '>', 'Metric', ' ', '${idx}',
			'</', 'h', '3', '>', '<', 'p', ' class', '="', 'val', '">', '${90 + idx * 10}', '</',
			'p', '>', '<', 'span', ' class', '="', 'delta', '">', '+', '${idx}', '%</', 'span',
			'>', '</', 'div', '>\n']
		return encode_test_parts(parts, s2id)
	}

	// Direct check right after the double-space typo on card-11: must emit clean single-space card-12.
	mut prefix11 := []u32{}
	for idx in 1 .. 12 {
		prefix11 << encode_card(idx, idx == 11)
	}
	te_chk := TemplateExtrapolator{}
	p12 := te_chk.propose(prefix11, &dmap, 511)
	assert p12.source == 'template' && p12.draft.len == 511
	dec12 := decode_test_toks(p12.draft, strs)
	assert dec12.starts_with('<div class="card" id="card-12"><h3>Metric 12</h3><p class="val">210</p><span class="delta">+12%</span></div>\n')
	assert !dec12.contains('"card"  id=')

	// Full 43-card replay with double-space typos on card-11 and card-18.
	mut full := []u32{}
	for idx in 1 .. 44 {
		full << encode_card(idx, idx == 11 || idx == 18)
	}
	mut te := TemplateExtrapolator{}
	mut pos := encode_card(1, false).len + encode_card(2, false).len
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, []u32{}, false, 0,
			511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			pos += step
		} else {
			pos += if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
		}
	}
	assert te.hits <= 10
	assert te.total_accepted > u64(full.len * 8 / 10)
}

fn test_template_extrap_minified_10x8_svg_grid_and_html_cards() {
	// 1. Exact single-line minified 10x8 SVG grid (zero newlines) with ' />' + '<' + 'rect' BPE split.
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
		u32(13): ' '
		u32(30): '<'
		u32(31): 'svg'
		u32(32): ' viewBox'
		u32(33): '="'
		u32(34): ' xmlns'
		u32(35): 'http://www.w3.org/2000/svg'
		u32(36): '">'
		u32(37): 'rect'
		u32(38): ' x'
		u32(39): '"'
		u32(40): ' y'
		u32(41): ' width'
		u32(42): ' height'
		u32(43): ' fill'
		u32(44): '="#'
		u32(45): 'f'
		u32(46): 'e'
		u32(47): ' />'
		u32(48): ' /><'
		u32(49): '"><'
		u32(50): 'div'
		u32(51): ' class'
		u32(52): 'card'
		u32(53): ' id'
		u32(54): 'card-'
		u32(55): 'h'
		u32(56): '>'
		u32(57): 'Metric'
		u32(58): '</'
		u32(59): 'p'
		u32(60): 'val'
		u32(61): 'span'
		u32(62): 'delta'
		u32(63): '+'
		u32(64): '%</'
		u32(65): '><'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready

	encode_rect := fn [s2id] (x int, y int) []u32 {
		return encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', '4', 'f',
			'4', '6', 'e', '5', '"', ' />'], s2id)
	}
	mut full_svg := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000',
		' ', '800', '"', ' xmlns', '="', 'http://www.w3.org/2000/svg', '">'], s2id)
	for idx in 0 .. 80 {
		full_svg << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}

	run_replay := fn [dmap] (full []u32, init_pos int) (u64, f64, u64) {
		mut te := TemplateExtrapolator{}
		mut sam := new_replay_sam(8192)
		mut pos := init_pos
		sam.ingest(full[..pos])
		for pos < full.len {
			rem := full.len - pos
			mtp_len := if rem < 15 { rem } else { 15 }
			mtp_cand := full[pos..pos + mtp_len].clone()
			sm := sam.match_suffix_sam(6, 127)
			used_replay := sm.matched >= 6 && sm.draft.len > 0
			tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, sm.draft,
				used_replay, 0, 511)
			if tpl_draft.len > 0 {
				mut acc := 0
				for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
					acc++
				}
				te.observe(tpl_draft.len, acc, 511)
				step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
				for k in 0 .. step {
					sam.extend(full[pos + k])
				}
				pos += step
			} else {
				step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
				for k in 0 .. step {
					sam.extend(full[pos + k])
				}
				pos += step
			}
		}
		e_acc := if te.hits > 0 { f64(te.total_accepted) / f64(te.hits) } else { 0.0 }
		return te.hits, e_acc, te.total_accepted
	}

	svg_hits, svg_e_acc, svg_acc := run_replay(full_svg, 16)
	assert svg_hits >= 4 && svg_hits <= 10
	assert svg_e_acc >= 120.0
	assert svg_acc > u64(full_svg.len * 8 / 10)

	// 2. Same minified 10x8 SVG grid with fused ' /><' boundary token.
	mut full_svg_fused := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ',
		'1000', ' ', '800', '"', ' xmlns', '="', 'http://www.w3.org/2000/svg', '"><'], s2id)
	for idx in 0 .. 80 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		end_tok := if idx + 1 < 80 { ' /><' } else { ' />' }
		full_svg_fused << encode_test_parts(['rect', ' x', '="', '${x}', '"', ' y', '="', '${y}',
			'"', ' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', '4', 'f',
			'4', '6', 'e', '5', '"', end_tok], s2id)
	}
	fused_hits, fused_e_acc, fused_acc := run_replay(full_svg_fused, 16)
	assert fused_hits >= 4 && fused_hits <= 10
	assert fused_e_acc >= 120.0
	assert fused_acc > u64(full_svg_fused.len * 8 / 10)

	// 3. Minified single-line HTML cards (<div>...</div><div>...</div>) with multi-token '</' + 'div' + '><'.
	mut full_cards := encode_test_parts(['<'], s2id)
	for idx in 1 .. 41 {
		end_tok := if idx < 40 { '><' } else { '>' }
		full_cards << encode_test_parts(['div', ' class', '="', 'card', '"', ' id', '="', 'card-',
			'${idx}', '"><', 'h', '3', '>', 'Metric', ' ', '${idx}', '</', 'h', '3', '><', 'p',
			' class', '="', 'val', '">', '${90 + idx * 10}', '</', 'p', '><', 'span', ' class',
			'="', 'delta', '">', '+', '${idx}', '%</', 'span', '>', '</', 'div', end_tok], s2id)
	}
	card_hits, card_e_acc, card_acc := run_replay(full_cards, 20)
	assert card_hits >= 3 && card_hits <= 10
	assert card_e_acc >= 120.0
	assert card_acc > u64(full_cards.len * 8 / 10)
}

fn test_template_extrap_r17_fresh_10x8_grid_svg_partial_wrap_and_ramp() {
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
		u32(13): ' '
		u32(30): '<'
		u32(31): 'svg'
		u32(32): ' viewBox'
		u32(33): '="'
		u32(34): '">\n'
		u32(35): 'rect'
		u32(36): ' x'
		u32(37): '"'
		u32(38): ' y'
		u32(39): ' width'
		u32(40): ' height'
		u32(41): ' fill'
		u32(42): '="#'
		u32(43): 'f'
		u32(44): 'e'
		u32(45): ' />\n'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready

	encode_rect := fn [s2id] (x int, y int) []u32 {
		return encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', '4', 'f',
			'4', '6', 'e', '5', '"', ' />\n'], s2id)
	}
	mut row0 := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000', ' ',
		'800', '">\n'], s2id)
	for idx in 0 .. 10 {
		row0 << encode_rect(idx * 100, 0)
	}

	// Mid-line Row 1 Col 0 lock-on once y="100" closes (trailing quote, not digit).
	mut partial_ok := row0.clone()
	partial_ok << encode_test_parts(['<', 'rect', ' x', '="', '0', '"', ' y', '="', '100', '"'], s2id)
	te_probe := TemplateExtrapolator{}
	p_wrap := te_probe.propose(partial_ok, &dmap, 511)
	assert p_wrap.source == 'template' && p_wrap.period_len == 10 && p_wrap.draft.len == 511
	dec_wrap := decode_test_toks(p_wrap.draft, strs)
	assert dec_wrap.starts_with(' width="90" height="90" fill="#4f46e5" />\n<rect x="100" y="100"')
	assert dec_wrap.contains('<rect x="900" y="100" width="90" height="90" fill="#4f46e5" />\n<rect x="0" y="200"')

	// Guard: do not lock on while trailing y="1 digit is still incomplete.
	mut partial_incomp := row0.clone()
	partial_incomp << encode_test_parts(['<', 'rect', ' x', '="', '0', '"', ' y', '="', '1'], s2id)
	p_incomp := te_probe.propose(partial_incomp, &dmap, 511)
	assert p_incomp.period_len != 10

	// observe() ramps cap to 511 when accepted >= 127 even below 60% of 255.
	mut te_ramp := TemplateExtrapolator{streak: 1, cap: 255}
	te_ramp.observe(255, 145, 511)
	assert te_ramp.streak == 2 && te_ramp.cap == 511

	// Full 60-line replay simulation with realistic SAM fallback: combined hits <= 8.
	mut full := row0.clone()
	for idx in 10 .. 59 {
		full << encode_rect((idx % 10) * 100, (idx / 10) * 100)
	}
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut sam_hits := u64(0)
	mut pos := 12
	sam.ingest(full[..pos])
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(full[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < full.len && tpl_draft[acc] == full[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < full.len && sm.draft[acc] == full[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= full.len { acc + 1 } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		}
	}
	total_hits := te.hits + sam_hits
	assert te.hits >= 4 && te.hits <= 6
	assert total_hits <= 8
	assert te.total_accepted > u64(full.len * 85 / 100)
}

fn test_template_extrap_r19_short_mtp_grid_html_cards_and_prose_guard() {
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
		u32(13): ' '
		u32(30): '<'
		u32(31): 'svg'
		u32(32): ' viewBox'
		u32(33): '="'
		u32(34): '">\n'
		u32(35): 'rect'
		u32(36): ' x'
		u32(37): '"'
		u32(38): ' y'
		u32(39): ' width'
		u32(40): ' height'
		u32(41): ' fill'
		u32(42): '="#'
		u32(43): 'f'
		u32(44): 'e'
		u32(45): ' />\n'
		u32(50): '<div'
		u32(51): ' class="card" id="card-'
		u32(52): '"><h3>Metric '
		u32(53): '</h3><p class="val">'
		u32(54): '</p><span class="delta">+'
		u32(55): '%</span></div>\n'
		u32(60): 'The'
		u32(61): ' quick'
		u32(62): ' brown'
		u32(63): ' fox'
		u32(64): ' jumps'
		u32(65): ' over'
		u32(66): ' the'
		u32(67): ' lazy'
		u32(68): ' dog.'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready

	// 1. 10x8 SVG grid with realistic short MTP (3 tokens) + SAM fallback: total hits <= 8.
	mut grid := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000', ' ',
		'800', '">\n'], s2id)
	for idx in 0 .. 59 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		grid << encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width', '="', '90', '"', ' height', '="', '90', '"', ' fill', '="#', '4', 'f',
			'4', '6', 'e', '5', '"', ' />\n'], s2id)
	}
	mut te_g := TemplateExtrapolator{}
	mut sam_g := new_replay_sam(8192)
	mut sam_g_hits := u64(0)
	mut pos := 12
	sam_g.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm := sam_g.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_g.try_propose_over_replay(grid[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < grid.len && tpl_draft[acc] == grid[pos + acc] {
				acc++
			}
			te_g.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam_g.extend(grid[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_g_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < grid.len && sm.draft[acc] == grid[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam_g.extend(grid[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= grid.len { mtp_len } else { grid.len - pos }
			for k in 0 .. step {
				sam_g.extend(grid[pos + k])
			}
			pos += step
		}
	}
	assert te_g.hits + sam_g_hits <= 8
	assert te_g.total_accepted > u64(grid.len * 85 / 100)

	// 2. HTML 40 cards with realistic short MTP (3 tokens) + full-block ramp 63->511: hits <= 4.
	mut cards := []u32{}
	for i in 1 .. 44 {
		val := 90 + i * 10
		cards << encode_test_parts(['<div', ' class="card" id="card-', '${i}', '"><h3>Metric ',
			'${i}', '</h3><p class="val">', '${val}', '</p><span class="delta">+', '${i}',
			'%</span></div>\n'], s2id)
	}
	mut te_c := TemplateExtrapolator{}
	mut sam_c := new_replay_sam(8192)
	mut sam_c_hits := u64(0)
	pos = 0
	for pos < cards.len {
		rem := cards.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := cards[pos..pos + mtp_len].clone()
		sm := sam_c.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_c.try_propose_over_replay(cards[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < cards.len && tpl_draft[acc] == cards[pos + acc] {
				acc++
			}
			te_c.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= cards.len { acc + 1 } else { cards.len - pos }
			for k in 0 .. step {
				sam_c.extend(cards[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_c_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < cards.len && sm.draft[acc] == cards[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= cards.len { acc + 1 } else { cards.len - pos }
			for k in 0 .. step {
				sam_c.extend(cards[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= cards.len { mtp_len } else { cards.len - pos }
			for k in 0 .. step {
				sam_c.extend(cards[pos + k])
			}
			pos += step
		}
	}
	assert te_c.hits + sam_c_hits <= 4
	assert te_c.total_accepted > u64(cards.len * 85 / 100)

	// 3. English prose zero-FP guard (both propose and try_propose_over_replay).
	prose := encode_test_parts(['The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the',
		' lazy', ' dog.', '\n', 'The', ' lazy', ' dog.', ' jumps', ' over', ' the', ' quick',
		' brown', ' fox', '\n', 'The', ' quick'], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
	assert te_p.try_propose_over_replay(prose, &dmap, prose[..3], prose[..8], true, 0, 511).len == 0
}

fn test_r20_w1_full_10x8_grid_svg_80_rects_hits_le_6() {
	mut strs := []string{len: 80}
	mut s2id := map[string]u32{}
	for d in 0 .. 10 {
		s := '${d}'
		strs[d + 1] = s
		s2id[s] = u32(d + 1)
	}
	fixed := {
		u32(11): '\n'
		u32(12): ' '
		u32(13): '<'
		u32(14): 'svg'
		u32(15): ' viewBox'
		u32(16): '="'
		u32(17): '">\n'
		u32(18): 'rect'
		u32(19): ' x'
		u32(20): '"'
		u32(21): ' y'
		u32(22): ' width="90"'
		u32(23): ' height="90"'
		u32(24): ' fill="#4f46e5"'
		u32(25): ' />\n'
		u32(29): 'The'
		u32(30): ' quick'
		u32(31): ' brown'
		u32(32): ' fox'
		u32(33): ' jumps'
		u32(34): ' over'
		u32(35): ' the'
		u32(36): ' lazy'
		u32(37): ' dog.'
	}
	for id, s in fixed {
		strs[id] = s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready

	// Exact 80-rect 10x8 SVG grid from ws_r19_samples/fresh_10x8_grid_svg.txt.
	mut grid := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000', ' ',
		'800', '">\n'], s2id)
	for idx in 0 .. 80 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		grid << encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width="90"', ' height="90"', ' fill="#4f46e5"', ' />\n'], s2id)
	}
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut sam_hits := u64(0)
	mut pos := 12
	sam.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(grid[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < grid.len && tpl_draft[acc] == grid[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam.extend(grid[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < grid.len && sm.draft[acc] == grid[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam.extend(grid[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= grid.len { mtp_len } else { grid.len - pos }
			for k in 0 .. step {
				sam.extend(grid[pos + k])
			}
			pos += step
		}
	}
	assert te.hits + sam_hits <= 6, 'expected <= 6 total hits on 80-rect 10x8 grid, got te=${te.hits} sam=${sam_hits}'
	assert te.total_accepted > u64(grid.len * 88 / 100)

	// English prose zero-FP guard.
	prose := encode_test_parts(['The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the',
		' lazy', ' dog.', '\n', 'The', ' lazy', ' dog.', ' jumps', ' over', ' the', ' quick',
		' brown', ' fox', '\n', 'The', ' quick'], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
	assert te_p.try_propose_over_replay(prose, &dmap, prose[..3], prose[..8], true, 0, 511).len == 0
}

fn test_r20_typo_poisoning_grid_and_json_cycle_regression() {
	mut strs := []string{len: 200, init: ''}
	mut s2id := map[string]u32{}
	mut next_id := u32(1)
	for d in 0 .. 10 {
		s := '${d}'
		strs[next_id] = s
		s2id[s] = next_id
		next_id++
	}
	fixed := [
		'<', 'svg', ' viewBox', '="', ' ', '">\n', 'rect', ' x', ' y', '"', ' width="90"',
		' height="90"', ' fill="#', '4f46e5', '4f26e5', '" />\n', '\n',
		'[\n', '{"id": ', ', "code": "ITEM-', '", "score": ', ', "active": ', ', "tier": "',
		'"},\n', 'true', 'false', 'ok', 'warn', 'err',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.',
	]
	for s in fixed {
		strs[next_id] = s
		s2id[s] = next_id
		next_id++
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	assert dmap.ready

	// 1. Exact 10x8 SVG grid with single-char typo fill="#4f26e5" on Row 1 Col 0 (idx 10).
	mut grid := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1000', ' ',
		'800', '">\n'], s2id)
	for idx in 0 .. 80 {
		x := (idx % 10) * 100
		y := (idx / 10) * 100
		grid << encode_test_parts(['<', 'rect', ' x', '="', '${x}', '"', ' y', '="', '${y}', '"',
			' width="90"', ' height="90"', ' fill="#', if idx == 10 { '4f26e5' } else { '4f46e5' },
			'" />\n'], s2id)
	}
	mut te_g := TemplateExtrapolator{}
	mut sam_g := new_replay_sam(8192)
	mut sam_g_hits := u64(0)
	mut pos := 12
	sam_g.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm := sam_g.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_g.try_propose_over_replay(grid[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < grid.len && tpl_draft[acc] == grid[pos + acc] {
				acc++
			}
			te_g.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam_g.extend(grid[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_g_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < grid.len && sm.draft[acc] == grid[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam_g.extend(grid[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= grid.len { mtp_len } else { grid.len - pos }
			for k in 0 .. step {
				sam_g.extend(grid[pos + k])
			}
			pos += step
		}
	}
	assert te_g.hits <= 8, 'expected <= 8 template hits on 10x8 SVG grid with #4f26e5 typo, got te=${te_g.hits} sam=${sam_g_hits}'
	assert te_g.hits + sam_g_hits <= 9, 'expected <= 9 total hits on 10x8 SVG grid with #4f26e5 typo, got te=${te_g.hits} sam=${sam_g_hits}'
	assert te_g.total_accepted > u64(grid.len * 80 / 100)

	// 2. Exact JSON objects with line-6 repeated "warn" typo shifting the 3-cycle ok->warn->err.
	tiers := ['ok', 'warn', 'err']
	mut json_toks := encode_test_parts(['[\n'], s2id)
	for i in 1 .. 81 {
		score := 95 + i * 5
		active := if i % 2 == 1 { 'true' } else { 'false' }
		tier := if i <= 5 {
			tiers[(i - 1) % 3]
		} else if i == 6 {
			'warn'
		} else {
			tiers[(i - 5) % 3]
		}
		mut parts := ['{"id": ']
		for ch in '${i}'.bytes() {
			parts << ch.ascii_str()
		}
		parts << ', "code": "ITEM-'
		for ch in '${i}'.bytes() {
			parts << ch.ascii_str()
		}
		parts << '", "score": '
		for ch in '${score}'.bytes() {
			parts << ch.ascii_str()
		}
		parts << [', "active": ', active, ', "tier": "', tier, '"},\n']
		json_toks << encode_test_parts(parts, s2id)
	}
	mut te_j := TemplateExtrapolator{}
	mut sam_j := new_replay_sam(8192)
	mut sam_j_hits := u64(0)
	mut jpos := 1
	sam_j.ingest(json_toks[..jpos])
	for jpos < json_toks.len {
		rem := json_toks.len - jpos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := json_toks[jpos..jpos + mtp_len].clone()
		sm := sam_j.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_j.try_propose_over_replay(json_toks[..jpos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && jpos + acc < json_toks.len
				&& tpl_draft[acc] == json_toks[jpos + acc] {
				acc++
			}
			te_j.observe(tpl_draft.len, acc, 511)
			step := if jpos + acc + 1 <= json_toks.len { acc + 1 } else { json_toks.len - jpos }
			for k in 0 .. step {
				sam_j.extend(json_toks[jpos + k])
			}
			jpos += step
		} else if used_replay {
			sam_j_hits++
			mut acc := 0
			for acc < sm.draft.len && jpos + acc < json_toks.len
				&& sm.draft[acc] == json_toks[jpos + acc] {
				acc++
			}
			step := if jpos + acc + 1 <= json_toks.len { acc + 1 } else { json_toks.len - jpos }
			for k in 0 .. step {
				sam_j.extend(json_toks[jpos + k])
			}
			jpos += step
		} else {
			step := if jpos + mtp_len <= json_toks.len { mtp_len } else { json_toks.len - jpos }
			for k in 0 .. step {
				sam_j.extend(json_toks[jpos + k])
			}
			jpos += step
		}
	}
	assert te_j.hits + sam_j_hits <= 10, 'expected <= 10 total hits on JSON objects with line-6 warn typo, got te=${te_j.hits} sam=${sam_j_hits}'
	assert te_j.total_accepted > u64(json_toks.len * 80 / 100)

	// 3. English prose zero-FP guard.
	prose := encode_test_parts(['The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the',
		' lazy', ' dog.', '\n', 'The', ' lazy', ' dog.', ' jumps', ' over', ' the', ' quick',
		' brown', ' fox', '\n', 'The', ' quick'], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
	assert te_p.try_propose_over_replay(prose, &dmap, prose[..3], prose[..8], true, 0, 511).len == 0
}

fn test_r22_10x8_grid_row0_to_row1_handoff_over_stale_sam_1tok_mtp() {
	vocab := [
		'<svg>\n', '  <rect x="', '" y="', '" width="', '" height="', '" fill="#', '"/>\n',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
		'4f46e5', '10b981',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.', '\n',
	]
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}
	mut grid := encode_test_parts(['<svg>\n'], s2id)
	for r in 0 .. 8 {
		for c in 0 .. 10 {
			x := c * 100
			y := r * 100
			fill := '4f46e5'
			mut parts := ['  <rect x="']
			for ch in '${x}'.bytes() {
				parts << ch.ascii_str()
			}
			parts << '" y="'
			for ch in '${y}'.bytes() {
				parts << ch.ascii_str()
			}
			parts << ['" width="', '9', '0', '" height="', '9', '0', '" fill="#', fill, '"/>\n']
			grid << encode_test_parts(parts, s2id)
		}
	}

	// Simulate clean 10x8 SVG grid with 1-token MTP at Row 1 after Row 0's 1D linear proposal
	// misses at the Row 0->1 wrap (resetting te.streak to 0) while ReplaySAM returns stale Row 0 y="0".
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut sam_hits := u64(0)
	mut pos := 1
	sam.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 1 { rem } else { 1 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te.try_propose_over_replay(grid[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < grid.len && tpl_draft[acc] == grid[pos + acc] {
				acc++
			}
			te.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam.extend(grid[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < grid.len && sm.draft[acc] == grid[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= grid.len { acc + 1 } else { grid.len - pos }
			for k in 0 .. step {
				sam.extend(grid[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= grid.len { mtp_len } else { grid.len - pos }
			for k in 0 .. step {
				sam.extend(grid[pos + k])
			}
			pos += step
		}
	}
	assert sam_hits <= 1, 'expected <= 1 stale SAM hit on clean 10x8 SVG grid with 1-tok MTP, got sam=${sam_hits} te=${te.hits}'
	assert te.hits + sam_hits <= 8, 'expected <= 8 total hits on clean 10x8 SVG grid with 1-tok MTP, got te=${te.hits} sam=${sam_hits}'
	assert te.total_accepted > u64(grid.len * 80 / 100)

	// English prose zero-FP guard with 1-token MTP and stale ReplaySAM.
	prose := encode_test_parts(['The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the',
		' lazy', ' dog.', '\n', 'The', ' lazy', ' dog.', ' jumps', ' over', ' the', ' quick',
		' brown', ' fox', '\n', 'The', ' quick'], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
	assert te_p.try_propose_over_replay(prose, &dmap, prose[..1], prose[..8], true, 0, 511).len == 0
}

fn test_r23_fresh_10x8_grid_svg_ws_typo_partial_recovery() {
	// Reproduce exact Qwen4 tokenization of fresh_10x8_grid_svg.txt with stray double-space
	// tokens (" ") in row 0 col 5 (before fill), row 0 col 8 (before x), and row 2 col 7 (before x).
	vocab := [
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
		'<', 'svg', ' viewBox', '="', ' ', '">', '\n', 'rect', ' x', ' y', ' width', ' height',
		' fill', '="#', 'f', 'e', '"', ' />', 'The', ' quick', ' brown', ' fox', ' jumps',
		' over', ' the', ' lazy', ' dog.',
	]
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}
	mut grid := encode_test_parts(['<', 'svg', ' viewBox', '="', '0', ' ', '0', ' ', '1', '0', '0',
		'0', ' ', '8', '0', '0', '">', '\n'], s2id)
	for row in 0 .. 6 {
		for col in 0 .. 10 {
			x_str := '${col * 100}'
			y_str := '${row * 100}'
			mut parts := ['<', 'rect']
			if (row == 0 && col == 8) || (row == 2 && col == 7) {
				parts << ' ' // stray double-space token before " x"
			}
			parts << [' x', '="']
			for ch in x_str {
				parts << ch.ascii_str()
			}
			parts << ['"', ' y', '="']
			for ch in y_str {
				parts << ch.ascii_str()
			}
			parts << ['"', ' width', '="', '9', '0', '"', ' height', '="', '9', '0', '"']
			if row == 0 && col == 5 {
				parts << ' ' // stray double-space token before " fill"
			}
			parts << [' fill', '="#', '4', 'f', '4', '6', 'e', '5', '"', ' />', '\n']
			grid << encode_test_parts(parts, s2id)
		}
	}

	// Direct partial-line recovery check right after stray space in row 2 col 7 ("<rect  ").
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(4096)
	mut pos := 1
	sam.extend(grid[0])
	mut rep_hits := 0
	for pos < grid.len {
		ctx := grid[..pos].clone()
		mtp_len := if grid.len - pos >= 5 { 5 } else { grid.len - pos }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		rep_cand := sam.match_suffix_sam(3, 16).draft
		used_replay := rep_cand.len > mtp_cand.len
		te_cand := te.try_propose_over_replay(ctx, &dmap, mtp_cand, rep_cand, used_replay, 0, 511)
		mut prop := []u32{}
		mut src := 'mtp'
		if te_cand.len > 0 {
			prop = te_cand.clone()
			src = 'te'
		} else if used_replay {
			prop = rep_cand.clone()
			src = 'rep'
			rep_hits++
		} else {
			prop = mtp_cand.clone()
		}
		mut acc := 0
		for acc < prop.len && pos + acc < grid.len && prop[acc] == grid[pos + acc] {
			acc++
		}
		adv := if pos + acc < grid.len { acc + 1 } else { acc }
		if src == 'te' {
			te.observe(prop.len, acc, 511)
		}
		for i in 0 .. adv {
			sam.extend(grid[pos + i])
		}
		pos += adv
	}
	assert rep_hits <= 7, 'expected <= 7 ReplaySAM hits on 10x8 SVG grid with ws typos, got ${rep_hits}'
	assert te.total_accepted > u64(grid.len * 85 / 100), 'expected >85% tokens accepted via TemplateExtrapolator, got ${te.total_accepted}/${grid.len}'

	// English prose zero-FP guard with stray double-space in cur_partial.
	prose := encode_test_parts(['The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the',
		' lazy', ' dog.', '\n', 'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the',
		' lazy', ' dog.', '\n', 'The', ' ', ' quick'], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
}

fn test_stray_newline_split_html_cards_and_prose_guard() {
	vocab := [
		'<div', ' class="', 'card', '" id="', 'card-', '"><h3>', 'Metric ', '</h3><p class="val">',
		'</p><span class="delta">', '+', '%</span>', '</div>', '\n',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.',
	]
	mut s2id := map[string]u32{}
	for idx, s in vocab {
		s2id[s] = u32(idx)
	}
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut cards := []u32{}
	for idx in 1 .. 36 {
		id_s := '${idx}'
		val_s := '${90 + idx * 10}'
		mut parts := ['<div', ' class="']
		if idx == 12 || idx == 27 {
			parts << '\n'
		}
		parts << ['card', '" id="']
		if idx == 32 {
			parts << '\n'
		}
		parts << ['card-']
		for ch in id_s {
			parts << ch.ascii_str()
		}
		parts << ['"><h3>', 'Metric ']
		for ch in id_s {
			parts << ch.ascii_str()
		}
		if idx == 8 {
			parts << '\n'
		}
		parts << ['</h3><p class="val">']
		for ch in val_s {
			parts << ch.ascii_str()
		}
		parts << ['</p><span class="delta">', '+']
		for ch in id_s {
			parts << ch.ascii_str()
		}
		parts << ['%</span>', '</div>', '\n']
		cards << encode_test_parts(parts, s2id)
	}
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut pos := 12
	sam.ingest(cards[..pos])
	mut rep_hits := 0
	for pos < cards.len {
		ctx := cards[..pos].clone()
		mtp_len := if cards.len - pos >= 3 { 3 } else { cards.len - pos }
		mtp_cand := cards[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		te_cand := te.try_propose_over_replay(ctx, &dmap, mtp_cand, sm.draft, used_replay, 0, 511)
		mut prop := []u32{}
		mut src := 'mtp'
		if te_cand.len > 0 {
			prop = te_cand.clone()
			src = 'te'
		} else if used_replay {
			prop = sm.draft.clone()
			src = 'rep'
			rep_hits++
		} else {
			prop = mtp_cand.clone()
		}
		mut acc := 0
		for acc < prop.len && pos + acc < cards.len && prop[acc] == cards[pos + acc] {
			acc++
		}
		adv := if pos + acc < cards.len { acc + 1 } else { acc }
		if src == 'te' {
			te.observe(prop.len, acc, 511)
		}
		for i in 0 .. adv {
			sam.extend(cards[pos + i])
		}
		pos += adv
	}
	assert rep_hits <= 4, 'expected <= 4 ReplaySAM hits on HTML cards with stray newlines, got ${rep_hits}'
	assert te.total_accepted > u64(cards.len * 85 / 100), 'expected >85% tokens accepted via TemplateExtrapolator, got ${te.total_accepted}/${cards.len}'

	// English prose zero-FP guard with stray mid-line newline splits.
	prose := encode_test_parts([
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.', '\n',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.', '\n',
		'The', ' quick', '\n', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.', '\n',
		'The', ' quick', '\n', ' brown',
	], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
	assert te_p.try_propose_over_replay(prose, &dmap, prose[..3], prose[..8], true, 0, 511).len == 0
}

fn test_2d_grid_single_token_quote_typo_recovery_and_prose_zero_fp() {
	mut vocab := ['<pad>', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '\n', ' ', '"', '""',
		'<', 'rect', ' x', '="', ' y', ' width', ' height', ' fill', '="#', 'f', 'e', ' />',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.', ' cat.',
		'In', ' year', ' we', ' saw', ' birds', ' fly', ' south.']
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}

	// Build a 10x4 SVG rect grid with a 1-token quote typo (`""` instead of `"`) on row 1 col 1.
	mut grid_toks := []u32{}
	for row in 0 .. 4 {
		y_s := (row * 100).str()
		for col in 0 .. 10 {
			x_s := (col * 100).str()
			mut parts := ['<', 'rect', ' x', '="']
			for ch in x_s {
				parts << ch.ascii_str()
			}
			parts << ['"', ' y', '="']
			for ch in y_s {
				parts << ch.ascii_str()
			}
			if row == 1 && col == 1 {
				parts << '""'
			} else {
				parts << '"'
			}
			parts << [' width', '="', '9', '0', '"', ' height', '="', '9', '0', '"', ' fill', '="#',
				'4', 'f', '4', '6', 'e', '5', '"', ' />', '\n']
			grid_toks << encode_test_parts(parts, s2id)
		}
	}

	// Simulate full decode with ReplaySAM + TemplateExtrapolator.
	mut te := TemplateExtrapolator{}
	mut sam := new_replay_sam(8192)
	mut pos := 12
	sam.ingest(grid_toks[..pos])
	mut rep_hits := 0
	for pos < grid_toks.len {
		ctx := grid_toks[..pos].clone()
		mtp_len := if grid_toks.len - pos >= 3 { 3 } else { grid_toks.len - pos }
		mtp_cand := grid_toks[pos..pos + mtp_len].clone()
		sm := sam.match_suffix_sam(6, 127)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		te_cand := te.try_propose_over_replay(ctx, &dmap, mtp_cand, sm.draft, used_replay, 0, 511)
		mut prop := []u32{}
		mut src := 'mtp'
		if te_cand.len > 0 {
			prop = te_cand.clone()
			src = 'te'
		} else if used_replay {
			prop = sm.draft.clone()
			src = 'rep'
			rep_hits++
		} else {
			prop = mtp_cand.clone()
		}
		mut acc := 0
		for acc < prop.len && pos + acc < grid_toks.len && prop[acc] == grid_toks[pos + acc] {
			acc++
		}
		adv := if pos + acc < grid_toks.len { acc + 1 } else { acc }
		if src == 'te' {
			te.observe(prop.len, acc, 511)
		}
		for i in 0 .. adv {
			sam.extend(grid_toks[pos + i])
		}
		pos += adv
	}
	assert rep_hits <= 6, 'expected <= 6 ReplaySAM hits on 10x4 SVG grid with 1-tok quote typo, got ${rep_hits}'
	assert te.total_accepted > u64(grid_toks.len * 85 / 100), 'expected >85% tokens accepted via TemplateExtrapolator, got ${te.total_accepted}/${grid_toks.len}'

	// English prose zero-FP guard with 1-token word/punctuation variation.
	prose := encode_test_parts([
		'In', ' year', ' ', '2', '0', '2', '1', ' we', ' saw', ' ', '3', ' birds', ' fly', ' south.', '\n',
		'In', ' year', ' ', '2', '0', '2', '2', ' we', ' saw', ' ', '4', ' birds', ' fly', ' south.', '\n',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' dog.', '\n',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over', ' the', ' lazy', ' cat.', '\n',
		'The', ' quick', ' brown', ' fox', ' jumps', ' over',
	], s2id)
	mut te_p := TemplateExtrapolator{}
	assert te_p.propose(prose, &dmap, 63).draft.len == 0
}

fn test_template_extrap_svg_viewbox_row0_wrap() {
	vocab := [
		'<svg viewBox="', ' ', '">', '<rect x="', '" y="', '" width="', '" height="', '" />', '\n',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
	]
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}
	mut parts := ['<svg viewBox="', '0', ' ', '0', ' ', '1', '0', '0', '0', ' ', '8', '0', '0', '">', '\n']
	for col in 0 .. 5 {
		parts << ['<rect x="']
		for ch in '${col * 100}' {
			parts << ch.ascii_str()
		}
		parts << ['" y="', '0', '" width="', '9', '0', '" height="', '9', '0', '" />', '\n']
	}
	toks := encode_test_parts(parts, s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 255)
	assert prop.source == 'template'
	mut decoded := ''
	for t in prop.draft {
		decoded += vocab[int(t)]
	}
	assert decoded.contains('<rect x="900" y="0" width="90" height="90" />\n<rect x="0" y="100" width="90" height="90" />'), 'expected viewBox row-0 wrap, got: ${decoded}'
}

fn test_template_extrap_shifted_linear_recovery() {
	vocab := [
		'\tEntry{ id: ', ', port: ', ', weight: ', ' },', '\n',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
	]
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}
	ids := [20, 21, 22, 23, 24, 25, 23, 24]
	mut parts := []string{}
	for idx, id in ids {
		parts << ['\tEntry{ id: ']
		for ch in '${id}' {
			parts << ch.ascii_str()
		}
		parts << [', port: ']
		for ch in '${8020 + idx}' {
			parts << ch.ascii_str()
		}
		parts << [', weight: ']
		for ch in '${105 + idx * 5}' {
			parts << ch.ascii_str()
		}
		parts << [' },', '\n']
	}
	toks := encode_test_parts(parts, s2id)
	te := TemplateExtrapolator{}
	prop := te.propose(toks, &dmap, 127)
	assert prop.source == 'template'
	mut decoded := ''
	for t in prop.draft {
		decoded += vocab[int(t)]
	}
	assert decoded.starts_with('\tEntry{ id: 25, port: 8028, weight: 145 },\n\tEntry{ id: 26, port: 8029, weight: 150 },'), 'expected shifted linear recovery to id 25/26, got: ${decoded}'
}

fn test_template_extrap_viewbox_grid_cold_wide() {
	vocab := [
		'<svg viewBox="', ' ', '">', '<rect x="', '" y="', '" width="', '" height="', '" />', '\n',
		'0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
	]
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}
	mut parts := ['<svg viewBox="', '0', ' ', '0', ' ', '1', '0', '0', '0', ' ', '8', '0', '0', '">', '\n']
	for col in 0 .. 2 {
		parts << ['<rect x="']
		for ch in '${col * 100}' {
			parts << ch.ascii_str()
		}
		parts << ['" y="', '0', '" width="', '9', '0', '" height="', '9', '0', '" />', '\n']
	}
	toks := encode_test_parts(parts, s2id)
	mtp_cand := encode_test_parts(['<rect x="', '2'], s2id)
	mut te := TemplateExtrapolator{}
	draft_toks := te.try_propose_over_replay(toks, &dmap, mtp_cand, []u32{}, false, 0, 511)
	assert draft_toks.len == 511, 'expected cold viewBox grid to propose wide (511), got ${draft_toks.len}'
}

fn test_template_extrap_multi_slot_cold_wide_and_prose_guard() {
	vocab := [
		'<div class="card" id="card-', '"><h3>Metric ', '</h3><p class="val">', '</p></div>', '\n',
		'Step ', ': ', 'check', '0', '1', '2', '3', '4', '5', '6', '7', '8', '9',
	]
	dmap := build_digit_vocab_map_from_vocab_strs(vocab)
	mut s2id := map[string]u32{}
	for i, s in vocab {
		s2id[s] = u32(i)
	}
	mut html_parts := []string{}
	for i in 1 .. 4 {
		html_parts << '<div class="card" id="card-'
		for ch in '${i}' {
			html_parts << ch.ascii_str()
		}
		html_parts << '"><h3>Metric '
		for ch in '${i}' {
			html_parts << ch.ascii_str()
		}
		html_parts << '</h3><p class="val">'
		for ch in '${100 + (i - 1) * 10}' {
			html_parts << ch.ascii_str()
		}
		html_parts << ['</p></div>', '\n']
	}
	html_toks := encode_test_parts(html_parts, s2id)
	html_mtp := encode_test_parts(['<div class="card" id="card-', '4'], s2id)
	mut te_html := TemplateExtrapolator{}
	html_draft := te_html.try_propose_over_replay(html_toks, &dmap, html_mtp, []u32{}, false, 0, 511)
	assert html_draft.len == 511, 'expected cold multi-slot HTML template (k=3, 3 advancing slots) to propose wide (511), got ${html_draft.len}'

	mut prose_parts := []string{}
	for i in 1 .. 4 {
		prose_parts << ['Step ', '${i}', ': ', 'check', '\n']
	}
	prose_toks := encode_test_parts(prose_parts, s2id)
	prose_mtp := encode_test_parts(['Step ', '4'], s2id)
	mut te_prose := TemplateExtrapolator{}
	prose_draft := te_prose.try_propose_over_replay(prose_toks, &dmap, prose_mtp, []u32{}, false, 0, 511)
	assert prose_draft.len <= 63, 'expected single-slot short prose list NOT to trigger cold_wide, got ${prose_draft.len}'
}
