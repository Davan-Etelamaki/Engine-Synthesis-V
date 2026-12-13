module draft

struct CreativeVocabMap {
	starts_dbl_dash map[u32]bool
	has_colon       map[u32]bool
	has_semi        map[u32]bool
	is_lt_only      map[u32]bool
	is_lt_tag       map[u32]bool
	is_tag_ident    map[u32]bool
	has_eq          map[u32]bool
	is_hash_opener  map[u32]bool
	ready           bool
}

fn build_creative_vocab_map(vocab_strs []string) CreativeVocabMap {
	if vocab_strs.len == 0 {
		return CreativeVocabMap{}
	}
	mut starts_dbl_dash := map[u32]bool{}
	mut has_colon := map[u32]bool{}
	mut has_semi := map[u32]bool{}
	mut is_lt_only := map[u32]bool{}
	mut is_lt_tag := map[u32]bool{}
	mut is_tag_ident := map[u32]bool{}
	mut has_eq := map[u32]bool{}
	mut is_hash_opener := map[u32]bool{}

	for id_i, s in vocab_strs {
		if s.len == 0 || s.len > 32 {
			continue
		}
		tid := u32(id_i)
		mut lo := 0
		for lo < s.len && (s[lo] == ` ` || s[lo] == `\t`) {
			lo++
		}
		mut hi := s.len
		for hi > lo && (s[hi - 1] == ` ` || s[hi - 1] == `\t` || s[hi - 1] == `\n` || s[hi - 1] == `\r`) {
			hi--
		}
		if lo == hi {
			continue
		}
		t := s[lo..hi]
		if t.starts_with('--') {
			starts_dbl_dash[tid] = true
		}
		if t.contains(':') {
			has_colon[tid] = true
		}
		if t.contains(';') {
			has_semi[tid] = true
		}
		if t.contains('=') {
			has_eq[tid] = true
		}
		if t == '<' {
			is_lt_only[tid] = true
		} else if t.len >= 2 && t[0] == `<`
			&& ((t[1] >= `a` && t[1] <= `z`) || (t[1] >= `A` && t[1] <= `Z`)) {
			is_lt_tag[tid] = true
		}
		if lo == 0 && hi == s.len && is_xml_tag_ident(t) {
			is_tag_ident[tid] = true
		}
		if t == '#' || s.ends_with(' #') || s.ends_with(':#') {
			is_hash_opener[tid] = true
		}
	}
	return CreativeVocabMap{
		starts_dbl_dash: starts_dbl_dash
		has_colon:       has_colon
		has_semi:        has_semi
		is_lt_only:      is_lt_only
		is_lt_tag:       is_lt_tag
		is_tag_ident:    is_tag_ident
		has_eq:          has_eq
		is_hash_opener:  is_hash_opener
		ready:           true
	}
}

struct CssCustomPropLine {
	indent []u32
	key    []u32
	opener []u32
	valid  bool
}

fn parse_css_custom_prop_line(line []u32, dmap &DigitVocabMap) CssCustomPropLine {
	cv := dmap.code_vocab.creative
	if !cv.ready || line.len < 4 {
		return CssCustomPropLine{}
	}
	mut end := line.len
	if end > 0 && (line[end - 1] == dmap.newline_tok || dmap.code_vocab.is_pure_nl[line[end - 1]]) {
		end--
	}
	mut p := 0
	for p < end && dmap.code_vocab.is_pure_ws[line[p]] {
		p++
	}
	if p >= end {
		return CssCustomPropLine{}
	}
	mut has_semi := false
	for idx := p; idx < end; idx++ {
		if cv.has_semi[line[idx]] {
			has_semi = true
			break
		}
	}
	if !has_semi {
		return CssCustomPropLine{}
	}
	is_dd := cv.starts_dbl_dash[line[p]]
		|| (dmap.has_minus && line[p] == dmap.minus_tok && p + 1 < end && line[p + 1] == dmap.minus_tok)
	if !is_dd {
		return CssCustomPropLine{}
	}
	mut colon_idx := -1
	for idx := p; idx < end && idx - p <= 8; idx++ {
		if cv.has_colon[line[idx]] {
			colon_idx = idx
			break
		}
	}
	if colon_idx < p {
		return CssCustomPropLine{}
	}
	mut opener := []u32{}
	if colon_idx + 1 < end {
		nxt := line[colon_idx + 1]
		if cv.is_hash_opener[nxt] {
			opener << nxt
		} else if dmap.has_space && nxt == dmap.space_tok {
			opener << nxt
			if colon_idx + 2 < end && cv.is_hash_opener[line[colon_idx + 2]] {
				opener << line[colon_idx + 2]
			}
		}
	}
	return CssCustomPropLine{
		indent: line[..p].clone()
		key:    line[p..colon_idx + 1].clone()
		opener: opener
		valid:  true
	}
}

// extrapolate_css_prop_mirror detects when a CSS block (e.g. [data-theme="dark"]) mirrors
// the exact custom-property sequence of an earlier block (e.g. :root) and predicts the next
// property declaration prefix (--prop: # or --prop: ).
fn extrapolate_css_prop_mirror(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	if !dmap.code_vocab.creative.ready || lines.len < 5 {
		return TemplateProposal{}
	}
	n := lines.len
	last_p := parse_css_custom_prop_line(lines[n - 1], dmap)
	prev_p := parse_css_custom_prop_line(lines[n - 2], dmap)
	if !last_p.valid || !prev_p.valid {
		return TemplateProposal{}
	}
	for j := n - 4; j >= 1; j-- {
		pj := parse_css_custom_prop_line(lines[j], dmap)
		if !pj.valid || pj.key != last_p.key {
			continue
		}
		pj_prev := parse_css_custom_prop_line(lines[j - 1], dmap)
		if !pj_prev.valid || pj_prev.key != prev_p.key {
			continue
		}
		if j + 1 >= n - 2 {
			continue
		}
		nxt := parse_css_custom_prop_line(lines[j + 1], dmap)
		if !nxt.valid {
			continue
		}
		mut cand := []u32{cap: last_p.indent.len + nxt.key.len + nxt.opener.len}
		cand << last_p.indent
		cand << nxt.key
		cand << nxt.opener
		if cur_partial.len > 0 {
			if cand.len <= cur_partial.len || cand[..cur_partial.len] != cur_partial {
				continue
			}
			cand = cand[cur_partial.len..].clone()
		}
		if cand.len > eff_cap {
			cand = cand[..eff_cap].clone()
		}
		if cand.len >= 4 {
			return TemplateProposal{
				draft:             cand
				matched_periods:   2
				slot_count:        1
				period_len:        1
				has_nonconst_slot: true
				source:            'wildcard'
			}
		}
	}
	return TemplateProposal{}
}

fn extract_xml_tag_opener(toks []u32, dmap &DigitVocabMap) ([]u32, bool) {
	cv := dmap.code_vocab.creative
	if !cv.ready || toks.len < 2 {
		return []u32{}, false
	}
	mut p := 0
	for p < toks.len && dmap.code_vocab.is_pure_ws[toks[p]] {
		p++
	}
	if p >= toks.len {
		return []u32{}, false
	}
	if cv.is_lt_tag[toks[p]] {
		return toks[..p + 1].clone(), true
	}
	if cv.is_lt_only[toks[p]] && p + 1 < toks.len && cv.is_tag_ident[toks[p + 1]] {
		return toks[..p + 2].clone(), true
	}
	return []u32{}, false
}

// extrapolate_recent_tag_skeleton bridges deterministic attribute skeletons on non-adjacent
// XML/SVG/HTML tag lines (e.g. <stop>, <linearGradient>, <rect>) across parent blocks.
fn extrapolate_recent_tag_skeleton(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	cv := dmap.code_vocab.creative
	if !cv.ready || lines.len < 2 || cur_partial.len < 2 {
		return TemplateProposal{}
	}
	opener, ok := extract_xml_tag_opener(cur_partial, dmap)
	if !ok {
		return TemplateProposal{}
	}
	mut rev_matches := [][]u32{}
	for i := lines.len - 1; i >= 0 && rev_matches.len < 6; i-- {
		ln := lines[i]
		if ln.len <= opener.len || ln[..opener.len] != opener {
			continue
		}
		mut has_eq := false
		for tok in ln[opener.len..] {
			if cv.has_eq[tok] {
				has_eq = true
				break
			}
		}
		if has_eq {
			rev_matches << ln
		}
	}
	if rev_matches.len < 2 {
		return TemplateProposal{}
	}
	mut chrono := [][]u32{cap: rev_matches.len}
	for ci := rev_matches.len - 1; ci >= 0; ci-- {
		chrono << rev_matches[ci]
	}
	prop := evaluate_code_cycle_wildcard(chrono, cur_partial, dmap, eff_cap, false, 1)
	if prop.draft.len >= 4 {
		// Non-adjacent tags do not imply the next line starts with the same tag; stop at EOL.
		mut end_len := prop.draft.len
		for i, tok in prop.draft {
			if tok == dmap.newline_tok || dmap.ends_with_nl[tok] {
				end_len = i + 1
				break
			}
		}
		if end_len >= 4 {
			return TemplateProposal{
				draft:             prop.draft[..end_len].clone()
				matched_periods:   prop.matched_periods
				slot_count:        prop.slot_count
				period_len:        1
				has_nonconst_slot: prop.has_nonconst_slot
				source:            prop.source
			}
		}
	}
	return TemplateProposal{}
}

fn evaluate_creative_blocks(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	css_prop := extrapolate_css_prop_mirror(lines, cur_partial, dmap, eff_cap)
	if css_prop.draft.len >= 4 {
		return css_prop
	}
	tag_prop := extrapolate_recent_tag_skeleton(lines, cur_partial, dmap, eff_cap)
	if tag_prop.draft.len >= 4 {
		return tag_prop
	}
	return TemplateProposal{}
}
