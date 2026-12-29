// Scope: Template extrapolator edge, creative markup, and regression tests across code and SVG/HTML traces.
// Targets: Python defs, inline tags, CSS majority, SVG stops, and short-MTP replay interactions.
// Invariants: structural bridging, typo tolerance, replay handoff, and zero false positives on prose.
module template

import draft.replay

fn make_code_test_vocab(extra []string) (DigitVocabMap, map[string]u32, []string) {
	mut strs := []string{len: 40, init: ''}
	mut s2id := map[string]u32{}
	for d in 0 .. 10 {
		ch := ('0'[0] + u8(d)).ascii_str()
		id := u32(15 + d)
		strs[id] = ch
		s2id[ch] = id
	}
	base := {
		u32(10): '\n'
		u32(11): '-'
		u32(12): '#'
		u32(13): '.'
		u32(14): ' '
		u32(25): ','
		u32(26): ';'
		u32(27): ':'
		u32(28): '{'
		u32(29): '}'
		u32(30): '['
		u32(31): ']'
		u32(32): '('
		u32(33): ')'
		u32(34): '"'
		u32(35): "'"
		u32(36): '='
		u32(37): '|'
		u32(38): '  '
		u32(39): '    '
	}
	for id, s in base {
		strs[id] = s
		s2id[s] = id
	}
	for s in extra {
		if s.len == 0 || s in s2id {
			continue
		}
		id := u32(strs.len)
		strs << s
		s2id[s] = id
	}
	dmap := build_digit_vocab_map_from_vocab_strs(strs)
	return dmap, s2id, strs
}

fn enc_code(parts []string, s2id map[string]u32) []u32 {
	mut out := []u32{}
	for p in parts {
		if id := s2id[p] {
			out << id
		} else {
			for ch in p.bytes() {
				out << s2id[ch.ascii_str()] or { panic('missing char token: ${ch.ascii_str()}') }
			}
		}
	}
	return out
}

fn dec_code(toks []u32, strs []string) string {
	mut out := ''
	for t in toks {
		if int(t) < strs.len {
			out += strs[t]
		}
	}
	return out
}

fn test_code_extrap_fresh_python_defs_fused_ws_replay() {
	dmap, s2id, strs := make_code_test_vocab([
		'RECORDS',
		' =',
		' [\n',
		'    ',
		"{'",
		'id',
		"': ",
		"':",
		', ',
		"'x",
		"'y",
		"'tag",
		"'row_",
		"'},\n",
		']\n\n',
		'def',
		' handler_',
		'(x:',
		' int)',
		' ->',
		' int:\n',
		'return',
		' x',
		' +',
		'\n\n',
	])
	assert dmap.ready && dmap.ends_with_nl[s2id["'},\n"]] && dmap.ends_with_nl[s2id['\n\n']]
	assert tokens_equiv_horiz_ws(s2id["': "], s2id["':"], &dmap)

	encode_rec := fn [s2id] (idx int, missing_y_space bool) []u32 {
		y_sep := if missing_y_space { "':" } else { "': " }
		return enc_code(['    ', "{'", 'id', "': ", '${idx}', ', ', "'x", "': ", '${idx * 10}',
			', ', "'y", y_sep, '${15 + idx * 5}', ', ', "'tag", "': ", "'row_", '${idx}', "'},\n"], s2id)
	}
	encode_def := fn [s2id] (idx int) []u32 {
		return enc_code(['def', ' handler_', '${idx}', '(x:', ' int)', ' ->', ' int:\n', '    ',
			'return', ' x', ' +', ' ', '1', '\n\n'], s2id)
	}

	// Direct check right after line 14 ('y':85): must match prior skeleton and emit clean 'y': 90.
	mut prefix14 := enc_code(['RECORDS', ' =', ' [\n'], s2id)
	for idx in 1 .. 15 {
		prefix14 << encode_rec(idx, idx == 14)
	}
	te_chk := TemplateExtrapolator{}
	p15 := te_chk.propose(prefix14, &dmap, 511)
	assert p15.source == 'template' && p15.draft.len == 511
	dec15 := dec_code(p15.draft, strs)
	assert dec15.starts_with("    {'id': 15, 'x': 150, 'y': 90, 'tag': 'row_15'},\n")
	assert !dec15.contains("'y':90")

	// Full replay of RECORDS (1..50, with line 14 'y':85) + 20 def handler_N blocks.
	mut full := enc_code(['RECORDS', ' =', ' [\n'], s2id)
	for idx in 1 .. 51 {
		full << encode_rec(idx, idx == 14)
	}
	full << enc_code([']\n\n'], s2id)
	for idx in 1 .. 21 {
		full << encode_def(idx)
	}

	mut te := TemplateExtrapolator{}
	mut sam := replay.new_replay_sam(8192)
	mut pos := enc_code(['RECORDS', ' =', ' [\n'], s2id).len + encode_rec(1, false).len +
		encode_rec(2, false).len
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
		} else {
			step := if pos + mtp_len <= full.len { mtp_len } else { full.len - pos }
			for k in 0 .. step {
				sam.extend(full[pos + k])
			}
			pos += step
		}
	}
	e_acc := if te.hits > 0 { f64(te.total_accepted) / f64(te.hits) } else { 0.0 }
	assert te.hits >= 4 && te.hits <= 9
	assert e_acc > 170.0
	assert te.total_accepted > u64(full.len * 8 / 10)
}

fn test_code_extrap_creative_inline_tags_single_prior_and_css_lcp() {
	dmap, s2id, strs := make_code_test_vocab([
		'   ',
		'     ',
		' <',
		'<',
		'stop',
		' offset',
		'="',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'"/>',
		'"/>\n',
		'pattern',
		' id',
		'win',
		'Warm',
		'Cool',
		' width',
		' height',
		' pattern',
		'Units',
		'userSpaceOnUse',
		'>\n',
		'display',
		':',
		' flex',
		';',
		' align',
		'-items',
		' center',
		' gap',
		'px',
		';\n',
		'border',
		' solid',
		' var',
		'(--',
		'border',
		')',
		';\n',
		'background',
		'surface',
		'-2',
		' The',
		' quick',
		' brown',
		' fox',
		'note:',
		' value',
		'item',
		'a',
		'b',
		'c',
		'd',
		'e',
		'f',
	])
	te := TemplateExtrapolator{}

	// 1. Inline self-closing SVG <stop .../><stop .../> tags on a single line (svg_chat_think line 28).
	mut inline_stops := enc_code([
		'     ',
		' <',
		'stop',
		' offset',
		'="',
		'0',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'1a1f3d',
		'"/>',
		'<',
		'stop',
		' offset',
		'="',
		'55',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'12152e',
		'"/>',
		'<',
		'stop',
		' offset',
		'="',
		'100',
		'%',
	], s2id)
	p_inl := te.propose(inline_stops, &dmap, 63)
	assert p_inl.source == 'wildcard'
	assert dec_code(p_inl.draft, strs) == '" stop-color="#'

	// 2. Single-prior XML tag bridge (<pattern id="winWarm" ...> -> <pattern id="winCool" ...>).
	mut pat := enc_code([
		'   ',
		' <',
		'pattern',
		' id',
		'="',
		'win',
		'Warm',
		'"',
		' width',
		'="',
		'14',
		'"',
		' height',
		'="',
		'18',
		'"',
		' pattern',
		'Units',
		'="',
		'userSpaceOnUse',
		'>\n',
		'   ',
		' <',
		'pattern',
		' id',
		'="',
		'win',
		'Cool',
		'"',
		' width',
		'="',
		'12',
		'"',
		' height',
		'="',
		'16',
	], s2id)
	p_pat := te.propose(pat, &dmap, 63)
	assert p_pat.source == 'wildcard'
	assert dec_code(p_pat.draft, strs) == '" patternUnits="'

	// 3. CSS declaration LCP recall (html_app_think: non-adjacent display: flex and border: 1px solid var(--border);).
	mut css := enc_code([
		'    ',
		'display',
		':',
		' flex',
		';',
		' align',
		'-items',
		':',
		' center',
		';',
		' gap',
		':',
		' ',
		'12',
		'px',
		';\n',
		'    ',
		'border',
		':',
		' ',
		'1',
		'px',
		' solid',
		' var',
		'(--',
		'border',
		')',
		';\n',
		'    ',
		'background',
		':',
		' var',
		'(--',
		'surface',
		')',
		';\n',
		'    ',
		'display',
		':',
		' flex',
		';',
		' align',
		'-items',
		':',
		' center',
		';',
		' gap',
		':',
		' ',
		'6',
		'px',
		';\n',
		'    ',
		'border',
		':',
		' ',
		'1',
		'px',
		' solid',
		' var',
		'(--',
		'border',
		')',
		';\n',
		'    ',
		'display',
		':',
	], s2id)
	p_flex := te.propose(css, &dmap, 63)
	assert p_flex.source == 'wildcard'
	assert dec_code(p_flex.draft, strs) == ' flex; align-items: center; gap: '

	mut css_b := css[..css.len - 3].clone()
	css_b << enc_code(['    ', 'border', ':'], s2id)
	p_border := te.propose(css_b, &dmap, 63)
	assert p_border.source == 'wildcard'
	assert dec_code(p_border.draft, strs) == ' 1px solid var(--border);\n'

	// 4. Anti-prose guard: indented prose lines with ':' but no code terminator must produce 0 proposals.
	prose := enc_code([
		'    ',
		'note:',
		' The',
		' quick',
		' brown',
		' fox',
		'\n',
		'    ',
		'note:',
		' The',
		' quick',
		' brown',
		' value',
		'\n',
		'    ',
		'note:',
	], s2id)
	assert te.propose(prose, &dmap, 63).draft.len == 0
}

fn test_code_extrap_creative_svg_stops_css_skip_mirror_and_guards() {
	dmap, s2id, strs := make_code_test_vocab([
		'     ',
		'   ',
		' <',
		'<',
		'stop',
		' offset',
		'="',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'-opacity',
		' />',
		'/>\n',
		'"/><',
		'"/>',
		' --',
		'primary',
		'-hover',
		'danger',
		'shadow',
		'-lg',
		':',
		' ',
		';',
		';\n',
		' #',
		'rgba',
		'(',
		')',
		'px',
		'def',
		'foo',
		' foo',
		'bar',
		' bar',
		'return',
		'{"',
		'":',
		'"}',
		'The',
		' quick',
		' brown',
		' fox',
		' jumps',
		'a',
		'b',
		'c',
		'd',
		'e',
		'f',
	])
	te := TemplateExtrapolator{}

	// 1. Multi-line <stop> tags: adjacent <stop> lines with different trailing attributes still
	// predict the shared '<stop offset="' line-start prefix, and mid-line after stop-color="#..."
	// falls back to the latest <stop> to bridge '" stop-opacity="'.
	mut stops_mixed := enc_code([
		'     ',
		' <',
		'stop',
		' offset',
		'="',
		'0',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'050514',
		'"',
		' />',
		'\n',
		'     ',
		' <',
		'stop',
		' offset',
		'="',
		'30',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'ffefb2',
		'"',
		' stop',
		'-opacity',
		'="',
		'0',
		'.',
		'8',
		'"',
		' />',
		'\n',
	], s2id)
	p_start := te.propose(stops_mixed, &dmap, 63)
	assert p_start.source == 'wildcard' && dec_code(p_start.draft, strs).starts_with('      <stop offset="')

	// Mid-line after stop-color="#d99a42" following <stop> lines with mixed int/float stop-opacity
	// and earlier <stop> lines without stop-opacity: falls back to latest <stop> and bridges '" stop-opacity="'.
	mut stops_op := stops_mixed.clone()
	stops_op << enc_code([
		'     ',
		' <',
		'stop',
		' offset',
		'="',
		'0',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'ffffff',
		'"',
		' stop',
		'-opacity',
		'="',
		'1',
		'"',
		' />',
		'\n',
		'     ',
		' <',
		'stop',
		' offset',
		'="',
		'70',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'd99a42',
	], s2id)
	p_op := te.propose(stops_op, &dmap, 63)
	assert p_op.source == 'wildcard' && dec_code(p_op.draft, strs) == '" stop-opacity="'

	// 2. Inline fused '"/><' <stop> tags on one line.
	inl_fused := enc_code([
		'     ',
		' <',
		'stop',
		' offset',
		'="',
		'0',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'1a1f3d',
		'"/><',
		'stop',
		' offset',
		'="',
		'55',
		'%',
		'"',
		' stop',
		'-color',
		'="#',
		'12152e',
		'"/><',
		'stop',
		' offset',
		'="',
		'100',
		'%',
	], s2id)
	p_fused := te.propose(inl_fused, &dmap, 63)
	assert p_fused.source == 'wildcard' && dec_code(p_fused.draft, strs) == '" stop-color="#'

	// 3. CSS custom property mirror recovers after skipping --danger between --primary-hover and --shadow.
	css_skip := enc_code([
		'   ',
		' --',
		'primary',
		':',
		' #',
		'4f6df5',
		';\n',
		'   ',
		' --',
		'primary',
		'-hover',
		':',
		' #',
		'3d5ae8',
		';\n',
		'   ',
		' --',
		'danger',
		':',
		' #',
		'e5484d',
		';\n',
		'   ',
		' --',
		'shadow',
		':',
		' ',
		'0',
		' ',
		'1',
		'px',
		';\n',
		'   ',
		' --',
		'shadow',
		'-lg',
		':',
		' ',
		'0',
		' ',
		'10',
		'px',
		';\n',
		'   ',
		' --',
		'primary',
		':',
		' #',
		'6c86ff',
		';\n',
		'   ',
		' --',
		'primary',
		'-hover',
		':',
		' #',
		'5a76f2',
		';\n',
		'   ',
		' --',
		'shadow',
		':',
		' ',
		'0',
		' ',
		'1',
		'px',
		';\n',
	], s2id)
	p_css := te.propose(css_skip, &dmap, 63)
	assert p_css.source == 'wildcard' && dec_code(p_css.draft, strs) == '    --shadow-lg: '

	// 4. Zero false positives on prose, JSON, and Python.
	prose_t := enc_code([
		'The',
		' quick',
		' brown',
		' fox',
		' jumps',
		'\n',
		'The',
		' quick',
		' fox',
		' jumps',
		'\n',
	], s2id)
	assert te.propose(prose_t, &dmap, 63).draft.len == 0

	json_t := enc_code([
		'{"',
		'foo',
		'":',
		' ',
		'1',
		'}',
		'\n',
		'{"',
		'bar',
		'":',
		' ',
		'2',
		'}',
		'\n',
	], s2id)
	assert te.propose(json_t, &dmap, 63).draft.len == 0

	py_t := enc_code([
		'def',
		' foo',
		'(',
		')',
		':',
		'\n',
		'   ',
		' ',
		'return',
		' ',
		'1',
		'\n',
		'def',
		' bar',
		'(',
		')',
		':',
		'\n',
	], s2id)
	assert te.propose(py_t, &dmap, 63).draft.len == 0
}

fn test_code_extrap_r17_creative_svg_stops_and_html_css_majority() {
	dmap, s2id, strs := make_code_test_vocab([
		'      ',
		'<stop',
		' offset',
		'="',
		'%"',
		' ',
		' stop',
		'-color',
		'="#',
		' stop-opacity',
		'"/>\n',
		'050518',
		'0d1030',
		'1a1a4a',
		'fffbe0',
		'ffeeb8',
		'ffe9a0',
		'    ',
		'   ',
		' --',
		'bg',
		'surface',
		'-2',
		'text',
		'-muted',
		':',
		' #',
		';\n',
		'f4f6fa',
		'ffffff',
		'eef1f6',
		'1e2430',
		'6b7686',
		'12151c',
		'1c212c',
		'252b38',
		'e8ebf2',
		'border',
		' 1px',
		' solid',
		' var',
		'(--',
		'border',
		');\n',
		' none',
		'color',
		'text',
		' #fff',
		'The',
		' quick',
		' brown',
		' fox',
		' jumps',
		' over',
	])
	te := TemplateExtrapolator{}

	// 1. SVG <stop> double-space alignment padding (0%"  stop-color) bridged cleanly to 1-space stop-color.
	svg_stops := enc_code([
		'      ',
		'<stop',
		' offset',
		'="',
		'0',
		'%"',
		' ',
		' stop',
		'-color',
		'="#',
		'050518',
		'"/>\n',
		'      ',
		'<stop',
		' offset',
		'="',
		'45',
		'%"',
		' stop',
		'-color',
		'="#',
		'0d1030',
		'"/>\n',
		'      ',
		'<stop',
		' offset',
		'="',
		'80',
	], s2id)
	p_stop := te.propose(svg_stops, &dmap, 63)
	assert p_stop.source == 'wildcard'
	assert dec_code(p_stop.draft, strs) == '%" stop-color="#'

	// 2. Single-prior <stop> with double-space padding emits clean 1-space attribute bridge.
	svg_single := enc_code([
		'      ',
		'<stop',
		' offset',
		'="',
		'0',
		'%"',
		' ',
		' stop',
		'-color',
		'="#',
		'050518',
		'"/>\n',
		'      ',
		'<stop',
		' offset',
		'="',
		'45',
	], s2id)
	p_single := te.propose(svg_single, &dmap, 63)
	assert p_single.source == 'wildcard'
	assert dec_code(p_single.draft, strs) == '%" stop-color="#'

	// 3. CSS :root -> [data-theme="dark"] mirror reports matched_periods >= 3 after 3 mirrored props.
	css_mirror := enc_code([
		'   ',
		' --',
		'bg',
		':',
		' #',
		'f4f6fa',
		';\n',
		'   ',
		' --',
		'surface',
		':',
		' #',
		'ffffff',
		';\n',
		'   ',
		' --',
		'surface',
		'-2',
		':',
		' #',
		'eef1f6',
		';\n',
		'   ',
		' --',
		'text',
		':',
		' #',
		'1e2430',
		';\n',
		'   ',
		' --',
		'text',
		'-muted',
		':',
		' #',
		'6b7686',
		';\n',
		'   ',
		' --',
		'bg',
		':',
		' #',
		'12151c',
		';\n',
		'   ',
		' --',
		'surface',
		':',
		' #',
		'1c212c',
		';\n',
		'   ',
		' --',
		'surface',
		'-2',
		':',
		' #',
		'252b38',
		';\n',
		'   ',
		' --',
		'text',
		':',
		' #',
		'e8ebf2',
		';\n',
	], s2id)
	p_mir := te.propose(css_mirror, &dmap, 63)
	assert p_mir.source == 'wildcard' && p_mir.matched_periods >= 3
	assert dec_code(p_mir.draft, strs) == '    --text-muted: #'

	// 4. CSS repeated declaration majority recall ignores outlier (border: none; / color: #fff;).
	css_border := enc_code([
		'    ',
		'border',
		':',
		' 1px',
		' solid',
		' var',
		'(--',
		'border',
		');\n',
		'    ',
		'border',
		':',
		' none',
		';\n',
		'    ',
		'border',
		':',
		' 1px',
		' solid',
		' var',
		'(--',
		'border',
		');\n',
		'    ',
		'border',
		':',
	], s2id)
	p_border := te.propose(css_border, &dmap, 63)
	assert p_border.source == 'wildcard' && p_border.matched_periods == 2
	assert dec_code(p_border.draft, strs) == ' 1px solid var(--border);\n'

	css_color := enc_code([
		'    ',
		'color',
		':',
		' var',
		'(--',
		'text',
		');\n',
		'    ',
		'color',
		':',
		' var',
		'(--',
		'text',
		');\n',
		'    ',
		'color',
		':',
		' #fff',
		';\n',
		'    ',
		'color',
		':',
	], s2id)
	p_color := te.propose(css_color, &dmap, 63)
	assert p_color.source == 'wildcard' && p_color.matched_periods == 2
	assert dec_code(p_color.draft, strs) == ' var(--text);\n'

	// 5. Zero false positives on English prose.
	prose := enc_code([
		'The',
		' quick',
		' brown',
		' fox',
		' jumps',
		'\n',
		'The',
		' quick',
		' brown',
		' fox',
		' over',
		'\n',
		'The',
		' quick',
	], s2id)
	assert te.propose(prose, &dmap, 63).draft.len == 0
}

fn test_code_extrap_r19_python_defs_and_csharp_props_short_mtp_replay() {
	dmap, s2id, _ := make_code_test_vocab([
		'RECORDS',
		' =',
		' [',
		'\n',
		'    ',
		"{'id': ",
		", 'x': ",
		", 'y': ",
		", 'tag': 'row_",
		"'},",
		']',
		'def',
		' handler_',
		'(x:',
		' int)',
		' ->',
		' int:',
		'return',
		' x',
		' + ',
		'public',
		' class',
		' MetricsDto',
		'{',
		'}',
		' int',
		' Metric',
		' { get; set; } = ',
		' { get set; } = ',
		';',
		' GetMetric(int id)',
		'        switch (id)',
		'        {',
		'            case ',
		': return Metric',
		'            default: return 0;',
		'        }',
	])

	// 1. fresh_python_defs: 50 RECORDS dicts + 20 def handler_N blocks with 3-token MTP + SAM.
	mut py := enc_code(['RECORDS', ' =', ' [', '\n'], s2id)
	for i in 1 .. 51 {
		py << enc_code(['    ', "{'id': ", '${i}', ", 'x': ", '${i * 10}', ", 'y': ", '${15 + i * 5}',
			", 'tag': 'row_", '${i}', "'},", '\n'], s2id)
	}
	py << enc_code([']', '\n', '\n'], s2id)
	for i in 1 .. 21 {
		py << enc_code(['def', ' handler_', '${i}', '(x:', ' int)', ' ->', ' int:', '\n', '    ',
			'return', ' x', ' + ', '1', '\n', '\n'], s2id)
	}
	mut te_py := TemplateExtrapolator{}
	mut sam_py := replay.new_replay_sam(8192)
	mut sam_py_hits := u64(0)
	mut pos := 0
	for pos < py.len {
		rem := py.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := py[pos..pos + mtp_len].clone()
		sm, _ := sam_py.match_suffix_sam_with_pos(6, 127, false)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_py.try_propose_over_replay(py[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < py.len && tpl_draft[acc] == py[pos + acc] {
				acc++
			}
			te_py.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= py.len { acc + 1 } else { py.len - pos }
			for k in 0 .. step {
				sam_py.extend(py[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_py_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < py.len && sm.draft[acc] == py[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= py.len { acc + 1 } else { py.len - pos }
			for k in 0 .. step {
				sam_py.extend(py[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= py.len { mtp_len } else { py.len - pos }
			for k in 0 .. step {
				sam_py.extend(py[pos + k])
			}
			pos += step
		}
	}
	assert te_py.hits + sam_py_hits <= 8
	assert te_py.total_accepted > u64(py.len * 80 / 100)

	// 2. fresh_csharp_props: 50 MetricN properties (with typo on Metric23) + 30 switch cases.
	mut cs := enc_code(['public', ' class', ' MetricsDto', '\n', '{', '\n'], s2id)
	for i in 1 .. 51 {
		prop_body := if i == 23 { ' { get set; } = ' } else { ' { get; set; } = ' }
		cs << enc_code(['    ', 'public', ' int', ' Metric', '${i}', prop_body, '${i * 10}', ';',
			'\n'], s2id)
	}
	cs << enc_code(['\n', '    ', 'public', ' int', ' GetMetric(int id)', '\n', '    ', '{', '\n',
		'        switch (id)', '\n', '        {', '\n'], s2id)
	for i in 1 .. 31 {
		cs << enc_code(['            case ', '${i}', ': return Metric', '${i}', ';', '\n'], s2id)
	}
	cs << enc_code(['            default: return 0;', '\n', '        }', '\n', '    ', '}', '\n',
		'}', '\n'], s2id)
	mut te_cs := TemplateExtrapolator{}
	mut sam_cs := replay.new_replay_sam(8192)
	mut sam_cs_hits := u64(0)
	pos = 0
	for pos < cs.len {
		rem := cs.len - pos
		mtp_len := if rem < 3 { rem } else { 3 }
		mtp_cand := cs[pos..pos + mtp_len].clone()
		sm, _ := sam_cs.match_suffix_sam_with_pos(6, 127, false)
		used_replay := sm.matched >= 6 && sm.draft.len > 0
		tpl_draft := te_cs.try_propose_over_replay(cs[..pos], &dmap, mtp_cand, sm.draft,
			used_replay, 0, 511)
		if tpl_draft.len > 0 {
			mut acc := 0
			for acc < tpl_draft.len && pos + acc < cs.len && tpl_draft[acc] == cs[pos + acc] {
				acc++
			}
			te_cs.observe(tpl_draft.len, acc, 511)
			step := if pos + acc + 1 <= cs.len { acc + 1 } else { cs.len - pos }
			for k in 0 .. step {
				sam_cs.extend(cs[pos + k])
			}
			pos += step
		} else if used_replay {
			sam_cs_hits++
			mut acc := 0
			for acc < sm.draft.len && pos + acc < cs.len && sm.draft[acc] == cs[pos + acc] {
				acc++
			}
			step := if pos + acc + 1 <= cs.len { acc + 1 } else { cs.len - pos }
			for k in 0 .. step {
				sam_cs.extend(cs[pos + k])
			}
			pos += step
		} else {
			step := if pos + mtp_len <= cs.len { mtp_len } else { cs.len - pos }
			for k in 0 .. step {
				sam_cs.extend(cs[pos + k])
			}
			pos += step
		}
	}
	assert te_cs.hits + sam_cs_hits <= 9
	assert te_cs.total_accepted > u64(cs.len * 75 / 100)

	// 3. Guard tpl_beats_stale_sam: cold 1D template must not override SAM on 1-token MTP
	// or 2-period post-typo matches (fresh_csharp_props Metric11 -> Metric10 regression).
	mut typo_ctx := enc_code(['    ', 'public', ' int', ' Metric', '10', ' { get; set; } = ', '120',
		';', '\n', '    ', 'public', ' int', ' Metric', '11', ' { get; set; } = ', '130', ';',
		'\n'], s2id)
	replay_stub := enc_code(['    ', 'public', ' int', ' Metric', '10', ' { get; set; } = ', '100',
		';', '\n'], s2id)
	mut te_guard := TemplateExtrapolator{}
	assert te_guard.try_propose_over_replay(typo_ctx, &dmap, replay_stub[..1], replay_stub,
		true, 0, 511).len == 0
	assert te_guard.try_propose_over_replay(typo_ctx, &dmap, replay_stub[..3], replay_stub,
		true, 0, 511).len == 0
	// After 3 clean consecutive periods with >=2-token MTP agreement, template overrides stale SAM.
	typo_ctx << enc_code(['    ', 'public', ' int', ' Metric', '12', ' { get; set; } = ', '140',
		';', '\n'], s2id)
	assert te_guard.try_propose_over_replay(typo_ctx, &dmap, replay_stub[..3], replay_stub,
		true, 0, 511).len >= 6
}
