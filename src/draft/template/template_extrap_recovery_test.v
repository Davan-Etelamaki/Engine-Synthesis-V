// Template extrapolator recovery tests: partial row wrap, typo poisoning,
// stale SAM handoff, stray newline splits, viewbox, multi-slot prose guards.
module template

import draft.replay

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
	mut sam := replay.new_replay_sam(8192)
	mut sam_hits := u64(0)
	mut pos := 12
	sam.ingest(full[..pos])
	for pos < full.len {
		rem := full.len - pos
		mtp_len := if rem < 15 { rem } else { 15 }
		mtp_cand := full[pos..pos + mtp_len].clone()
		sm, _ := sam.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam_g := replay.new_replay_sam(8192)
	mut sam_g_hits := u64(0)
	mut pos := 12
	sam_g.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm, _ := sam_g.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam_c := replay.new_replay_sam(8192)
	mut sam_c_hits := u64(0)
	pos = 0
	for pos < cards.len {
		rem := cards.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := cards[pos..pos + mtp_len].clone()
		sm, _ := sam_c.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam := replay.new_replay_sam(8192)
	mut sam_hits := u64(0)
	mut pos := 12
	sam.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm, _ := sam.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam_g := replay.new_replay_sam(8192)
	mut sam_g_hits := u64(0)
	mut pos := 12
	sam_g.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm, _ := sam_g.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam_j := replay.new_replay_sam(8192)
	mut sam_j_hits := u64(0)
	mut jpos := 1
	sam_j.ingest(json_toks[..jpos])
	for jpos < json_toks.len {
		rem := json_toks.len - jpos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := json_toks[jpos..jpos + mtp_len].clone()
		sm, _ := sam_j.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam := replay.new_replay_sam(8192)
	mut sam_hits := u64(0)
	mut pos := 1
	sam.ingest(grid[..pos])
	for pos < grid.len {
		rem := grid.len - pos
		mtp_len := if rem < 1 { rem } else { 1 }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		sm, _ := sam.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam := replay.new_replay_sam(4096)
	mut pos := 1
	sam.extend(grid[0])
	mut rep_hits := 0
	for pos < grid.len {
		ctx := grid[..pos].clone()
		mtp_len := if grid.len - pos >= 5 { 5 } else { grid.len - pos }
		mtp_cand := grid[pos..pos + mtp_len].clone()
		rep_sm, _ := sam.match_suffix_sam_with_pos(3, 16, false)
		rep_cand := rep_sm.draft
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
	mut sam := replay.new_replay_sam(8192)
	mut pos := 12
	sam.ingest(cards[..pos])
	mut rep_hits := 0
	for pos < cards.len {
		ctx := cards[..pos].clone()
		mtp_len := if cards.len - pos >= 3 { 3 } else { cards.len - pos }
		mtp_cand := cards[pos..pos + mtp_len].clone()
		sm, _ := sam.match_suffix_sam_with_pos(6, 127, false)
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
	mut sam := replay.new_replay_sam(8192)
	mut pos := 12
	sam.ingest(grid_toks[..pos])
	mut rep_hits := 0
	for pos < grid_toks.len {
		ctx := grid_toks[..pos].clone()
		mtp_len := if grid_toks.len - pos >= 3 { 3 } else { grid_toks.len - pos }
		mtp_cand := grid_toks[pos..pos + mtp_len].clone()
		sm, _ := sam.match_suffix_sam_with_pos(6, 127, false)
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
