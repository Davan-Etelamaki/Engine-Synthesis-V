module template

struct CreativeVocabMap {
	starts_dbl_dash map[u32]bool
	has_colon       map[u32]bool
	has_semi        map[u32]bool
	is_lt_only      map[u32]bool
	is_lt_tag       map[u32]bool
	is_tag_ident    map[u32]bool
	has_eq          map[u32]bool
	is_hash_opener  map[u32]bool
	is_self_close   map[u32]bool
	is_self_close_lt map[u32]bool
	is_slash_end    map[u32]bool
	is_gt_lt        map[u32]bool
	is_close_tag_lt map[u32]bool
	is_ident_gt_lt  map[u32]bool
	ends_code_term  map[u32]bool
	ends_eq_quote   map[u32]bool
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
	mut is_self_close := map[u32]bool{}
	mut is_self_close_lt := map[u32]bool{}
	mut is_slash_end := map[u32]bool{}
	mut is_gt_lt := map[u32]bool{}
	mut is_close_tag_lt := map[u32]bool{}
	mut is_ident_gt_lt := map[u32]bool{}
	mut ends_code_term := map[u32]bool{}
	mut ends_eq_quote := map[u32]bool{}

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
		mut has_nl := false
		for hi > lo && (s[hi - 1] == ` ` || s[hi - 1] == `\t` || s[hi - 1] == `\n` || s[hi - 1] == `\r`) {
			if s[hi - 1] == `\n` || s[hi - 1] == `\r` {
				has_nl = true
			}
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
		if t == '/>' || t == '"/>' {
			is_self_close[tid] = true
		}
		if !has_nl {
			if t == '/><' || t == '"/><' {
				is_self_close_lt[tid] = true
			}
			if t == '/' || t == '"/' {
				is_slash_end[tid] = true
			}
			if t == '><' || t == '"><' {
				is_gt_lt[tid] = true
			}
			if t.len >= 5 && t.starts_with('</') && t.ends_with('><')
				&& is_xml_tag_ident(t[2..t.len - 2]) {
				is_close_tag_lt[tid] = true
			}
			if lo == 0 && t.len >= 3 && t.ends_with('><') && is_xml_tag_ident(t[..t.len - 2]) {
				is_ident_gt_lt[tid] = true
			}
		}
		if t.ends_with(';') || t.ends_with('>') || t.ends_with('{') || t.ends_with(')') {
			ends_code_term[tid] = true
		}
		if t.ends_with('="') || t.ends_with("='") || t.ends_with('="#') {
			ends_eq_quote[tid] = true
		}
	}
	return CreativeVocabMap{
		starts_dbl_dash:  starts_dbl_dash
		has_colon:        has_colon
		has_semi:         has_semi
		is_lt_only:       is_lt_only
		is_lt_tag:        is_lt_tag
		is_tag_ident:     is_tag_ident
		has_eq:           has_eq
		is_hash_opener:   is_hash_opener
		is_self_close:    is_self_close
		is_self_close_lt: is_self_close_lt
		is_slash_end:     is_slash_end
		is_gt_lt:         is_gt_lt
		is_close_tag_lt:  is_close_tag_lt
		is_ident_gt_lt:   is_ident_gt_lt
		ends_code_term:   ends_code_term
		ends_eq_quote:    ends_eq_quote
		ready:            true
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
		// Match prev_p either immediately before j or within 1..3 skipped properties in the same block.
		mut prev_matched := false
		min_prev := if j - 4 > 0 { j - 4 } else { 0 }
		for k := j - 1; k >= min_prev; k-- {
			pk := parse_css_custom_prop_line(lines[k], dmap)
			if !pk.valid {
				break
			}
			if pk.key == prev_p.key {
				prev_matched = true
				break
			}
		}
		if !prev_matched {
			continue
		}
		if j + 1 >= n - 2 {
			continue
		}
		nxt := parse_css_custom_prop_line(lines[j + 1], dmap)
		if !nxt.valid {
			continue
		}
		mut matched_run := 2
		mut a_idx := n - 3
		mut b_idx := j - 2
		for a_idx >= 0 && b_idx >= 0 && matched_run < 8 {
			pa := parse_css_custom_prop_line(lines[a_idx], dmap)
			pb := parse_css_custom_prop_line(lines[b_idx], dmap)
			if !pa.valid || !pb.valid || pa.key != pb.key {
				break
			}
			matched_run++
			a_idx--
			b_idx--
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
				matched_periods:   matched_run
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
// XML/SVG/HTML tag lines (e.g. <stop>, <linearGradient>, <rect>) across parent blocks, and
// predicts the shared tag+first-attribute prefix at line start after >=2 adjacent matching tags.
fn extrapolate_recent_tag_skeleton(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	cv := dmap.code_vocab.creative
	if !cv.ready || lines.len < 1 {
		return TemplateProposal{}
	}
	if cur_partial.len == 0 {
		if lines.len < 2 {
			return TemplateProposal{}
		}
		l1 := lines[lines.len - 1]
		l0 := lines[lines.len - 2]
		op1, ok1 := extract_xml_tag_opener(l1, dmap)
		op0, ok0 := extract_xml_tag_opener(l0, dmap)
		if !ok1 || !ok0 || op1 != op0 {
			return TemplateProposal{}
		}
		mut has_eq1 := false
		for tok in l1[op1.len..] {
			if cv.has_eq[tok] {
				has_eq1 = true
				break
			}
		}
		if !has_eq1 {
			return TemplateProposal{}
		}
		pb1 := decompose_template_block(l1, dmap)
		pb0 := decompose_template_block(l0, dmap)
		lim := if pb1.skeleton.len < pb0.skeleton.len { pb1.skeleton.len } else { pb0.skeleton.len }
		mut pfx := []u32{cap: 16}
		for idx := 0; idx < lim && pfx.len < eff_cap; idx++ {
			tok := pb1.skeleton[idx]
			if tok != pb0.skeleton[idx] || tok == tpl_slot_sentinel || tok == tpl_float_sentinel
				|| tok == tpl_hex_sentinel {
				break
			}
			pfx << tok
			if cv.ends_eq_quote[tok] || tok == dmap.newline_tok || dmap.ends_with_nl[tok] {
				break
			}
		}
		if pfx.len >= 4 {
			return TemplateProposal{
				draft:             pfx
				matched_periods:   2
				slot_count:        1
				period_len:        1
				has_nonconst_slot: true
				source:            'wildcard'
			}
		}
		return TemplateProposal{}
	}
	if cur_partial.len < 2 {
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
	if rev_matches.len == 1 {
		return extrapolate_single_prior_tag_tail(rev_matches[0], opener.len, cur_partial, dmap, eff_cap)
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
	return extrapolate_single_prior_tag_tail(rev_matches[0], opener.len, cur_partial, dmap, eff_cap)
}

// extrapolate_single_prior_tag_tail bridges the next deterministic attribute prefix (up to the
// next value slot) when a tag line matches 1 prior XML/SVG/HTML tag with the same opener and
// already shares an attribute key in cur_partial.
fn extrapolate_single_prior_tag_tail(prev []u32, opener_len int, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	cv := dmap.code_vocab.creative
	mut cur_eqs := 0
	for tok in cur_partial[opener_len..] {
		if cv.has_eq[tok] {
			cur_eqs++
		}
	}
	if cur_eqs == 0 {
		return TemplateProposal{}
	}
	mut prev_eqs := 0
	for tok in prev[opener_len..] {
		if cv.has_eq[tok] {
			prev_eqs++
		}
	}
	if prev_eqs < 2 {
		return TemplateProposal{}
	}
	pb := decompose_template_block(prev, dmap)
	cb := decompose_template_block(cur_partial, dmap)
	ps := pb.skeleton
	cs := cb.skeleton
	if cs.len < opener_len + 2 || ps.len <= opener_len + 2 || ps[..opener_len] != cs[..opener_len] {
		return TemplateProposal{}
	}
	// Align cur_partial skeleton onto prev skeleton, allowing int/float equivalence and short value gaps.
	mut pi := opener_len
	mut ci := opener_len
	for ci < cs.len && pi < ps.len {
		if cs[ci] == ps[pi]
			|| ((cs[ci] == tpl_slot_sentinel || cs[ci] == tpl_float_sentinel)
				&& (ps[pi] == tpl_slot_sentinel || ps[pi] == tpl_float_sentinel)) {
			ci++
			pi++
			continue
		}
		mut synced := false
		for d_p := 0; d_p <= 6 && !synced; d_p++ {
			for d_c := 0; d_c <= 6; d_c++ {
				if d_p == 0 && d_c == 0 {
					continue
				}
				if pi + d_p < ps.len && ci + d_c < cs.len && ps[pi + d_p] == cs[ci + d_c]
					&& (cv.has_eq[ps[pi + d_p]]
						|| (pi + d_p + 1 < ps.len && ci + d_c + 1 < cs.len
							&& ps[pi + d_p + 1] == cs[ci + d_c + 1])) {
					pi += d_p
					ci += d_c
					synced = true
					break
				}
			}
		}
		if !synced {
			return TemplateProposal{}
		}
	}
	if ci != cs.len || pi >= ps.len {
		return TemplateProposal{}
	}
	// Emit deterministic attribute tokens from ps[pi..] until the next numeric/hex/quoted value,
	// skipping redundant alignment padding spaces before an already-space-prefixed attribute token.
	mut out := []u32{cap: 16}
	for k := pi; k < ps.len && out.len < eff_cap; k++ {
		tok := ps[k]
		if tok == tpl_slot_sentinel || tok == tpl_float_sentinel || tok == tpl_hex_sentinel {
			break
		}
		if is_horiz_ws_tok(tok, dmap) && k + 1 < ps.len
			&& (dmap.code_vocab.tok_lead_ws[ps[k + 1]] > 0 || is_horiz_ws_tok(ps[k + 1], dmap)) {
			continue
		}
		out << tok
		if cv.ends_eq_quote[tok] || tok == dmap.newline_tok || dmap.ends_with_nl[tok] {
			break
		}
	}
	if out.len < 4 {
		return TemplateProposal{}
	}
	return TemplateProposal{
		draft:             out
		matched_periods:   2
		slot_count:        1
		period_len:        1
		has_nonconst_slot: true
		source:            'wildcard'
	}
}

// extrapolate_inline_xml_tag_wildcard bridges repeated self-closing XML/SVG tags on a single
// line (e.g. <stop offset="0%" stop-color="#..."/><stop offset="55%" .../>).
fn extrapolate_inline_xml_tag_wildcard(tokens []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	cv := dmap.code_vocab.creative
	if !cv.ready || tokens.len < 12 {
		return TemplateProposal{}
	}
	win_start := if tokens.len > 256 { tokens.len - 256 } else { 0 }
	mut line_start := tokens.len
	for line_start > win_start {
		prev := tokens[line_start - 1]
		if prev == dmap.newline_tok || dmap.ends_with_nl[prev] {
			break
		}
		line_start--
	}
	seg := tokens[line_start..]
	if seg.len < 10 {
		return TemplateProposal{}
	}
	mut chunks := [][]u32{}
	mut st := 0
	mut used_lt_close := false
	for i, tok in seg {
		if cv.is_self_close[tok] || cv.is_self_close_lt[tok] {
			if cv.is_self_close_lt[tok] {
				used_lt_close = true
			}
			mut c := seg[st..i + 1].clone()
			if chunks.len == 0 {
				mut p := 0
				for p < c.len && dmap.code_vocab.is_pure_ws[c[p]] {
					p++
				}
				c = c[p..].clone()
			}
			if c.len >= 4 {
				chunks << c
			}
			st = i + 1
		}
	}
	if chunks.len < 2 {
		return TemplateProposal{}
	}
	if used_lt_close {
		trim_inline_leading_wrapper(mut chunks, dmap)
	} else if chunks[0][0] != chunks[1][0] && tokens_equiv_horiz_ws(chunks[0][0], chunks[1][0], dmap) {
		chunks[0][0] = chunks[1][0]
	}
	cur_p := if st < seg.len { seg[st..] } else { []u32{} }
	if !used_lt_close {
		op0, ok0 := extract_xml_tag_opener(chunks[chunks.len - 1], dmap)
		op1, ok1 := extract_xml_tag_opener(chunks[chunks.len - 2], dmap)
		if !ok0 || !ok1 || op0 != op1 {
			return TemplateProposal{}
		}
		prop := evaluate_code_cycle_wildcard(chunks, cur_p, dmap, eff_cap, true, 1)
		if prop.draft.len >= 4 {
			return prop
		}
		if cur_p.len >= op0.len && cur_p[..op0.len] == op0 {
			return extrapolate_single_prior_tag_tail(chunks[chunks.len - 1], op0.len, cur_p, dmap, eff_cap)
		}
		return TemplateProposal{}
	}
	if chunks[chunks.len - 1][0] != chunks[chunks.len - 2][0] {
		return TemplateProposal{}
	}
	prop := evaluate_code_cycle_wildcard(chunks, cur_p, dmap, eff_cap, true, 1)
	if prop.draft.len >= 4 {
		return prop
	}
	if cur_p.len >= 1 && cur_p[0] == chunks[chunks.len - 1][0] {
		return extrapolate_single_prior_tag_tail(chunks[chunks.len - 1], 1, cur_p, dmap, eff_cap)
	}
	return TemplateProposal{}
}

// extrapolate_css_decl_and_code_lcp recalls the exact longest common prefix shared by >=2
// prior code/CSS/HTML lines matching cur_partial (e.g. repeated CSS flex/border/var(--...)
// idioms or JS DOM queries), strictly guarded against English prose.
fn extrapolate_css_decl_and_code_lcp(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	cv := dmap.code_vocab.creative
	if !cv.ready || lines.len < 2 || cur_partial.len < 2 {
		return TemplateProposal{}
	}
	mut p_ws := 0
	for p_ws < cur_partial.len && dmap.code_vocab.is_pure_ws[cur_partial[p_ws]] {
		p_ws++
	}
	if p_ws >= cur_partial.len {
		return TemplateProposal{}
	}
	body_cur := cur_partial[p_ws..]
	has_indent := p_ws > 0 || dmap.code_vocab.tok_lead_ws[cur_partial[0]] > 0
	is_xml := cv.is_lt_tag[body_cur[0]] || cv.is_lt_only[body_cur[0]]
	if !has_indent && !is_xml {
		return TemplateProposal{}
	}
	mut has_anchor := is_xml
	for tok in body_cur {
		if cv.has_colon[tok] || cv.has_eq[tok] || cv.has_semi[tok] {
			has_anchor = true
			break
		}
	}
	if !has_anchor {
		return TemplateProposal{}
	}
	mut tails := [][]u32{}
	for i := lines.len - 1; i >= 0 && tails.len < 8; i-- {
		ln := lines[i]
		mut end := ln.len
		if end > 0 && (ln[end - 1] == dmap.newline_tok || dmap.code_vocab.is_pure_nl[ln[end - 1]]) {
			end--
		}
		if end < body_cur.len + 4 || !cv.ends_code_term[ln[end - 1]] {
			continue
		}
		mut lp := 0
		for lp < end && dmap.code_vocab.is_pure_ws[ln[lp]] {
			lp++
		}
		if lp + body_cur.len >= ln.len || ln[lp..lp + body_cur.len] != body_cur {
			continue
		}
		tails << ln[lp + body_cur.len..]
	}
	if tails.len < 2 {
		return TemplateProposal{}
	}
	mut lcp := tails[0].len
	for ti := 1; ti < tails.len; ti++ {
		lim := if tails[ti].len < lcp { tails[ti].len } else { lcp }
		mut m := 0
		for m < lim && tails[ti][m] == tails[0][m] {
			m++
		}
		lcp = m
	}
	if lcp > eff_cap {
		lcp = eff_cap
	}
	if lcp >= 4 {
		return TemplateProposal{
			draft:             tails[0][..lcp].clone()
			matched_periods:   tails.len
			slot_count:        1
			period_len:        1
			has_nonconst_slot: true
			source:            'wildcard'
		}
	}
	// When an outlier declaration (e.g. border: none;) shortens the all-tails LCP, recall
	// the most frequent repeated exact tail (ties broken by recency) or the longest recent pair LCP.
	mut best_idx := -1
	mut best_cnt := 1
	for ti := 0; ti < tails.len; ti++ {
		if tails[ti].len < 4 {
			continue
		}
		mut cnt := 1
		for tj := ti + 1; tj < tails.len; tj++ {
			if tails[tj] == tails[ti] {
				cnt++
			}
		}
		if cnt > best_cnt {
			best_cnt = cnt
			best_idx = ti
		}
	}
	if best_idx >= 0 {
		out_len := if tails[best_idx].len > eff_cap { eff_cap } else { tails[best_idx].len }
		if out_len >= 4 {
			return TemplateProposal{
				draft:             tails[best_idx][..out_len].clone()
				matched_periods:   best_cnt
				slot_count:        1
				period_len:        1
				has_nonconst_slot: true
				source:            'wildcard'
			}
		}
	}
	mut pair_lcp := 0
	for ti := 1; ti < tails.len; ti++ {
		lim := if tails[ti].len < tails[0].len { tails[ti].len } else { tails[0].len }
		mut m := 0
		for m < lim && tails[ti][m] == tails[0][m] {
			m++
		}
		if m > pair_lcp {
			pair_lcp = m
		}
	}
	if pair_lcp > eff_cap {
		pair_lcp = eff_cap
	}
	if pair_lcp >= 4 {
		return TemplateProposal{
			draft:             tails[0][..pair_lcp].clone()
			matched_periods:   2
			slot_count:        1
			period_len:        1
			has_nonconst_slot: true
			source:            'wildcard'
		}
	}
	return TemplateProposal{}
}

fn evaluate_creative_blocks(tokens []u32, lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	css_prop := extrapolate_css_prop_mirror(lines, cur_partial, dmap, eff_cap)
	if css_prop.draft.len >= 4 {
		return css_prop
	}
	inline_tag := extrapolate_inline_xml_tag_wildcard(tokens, dmap, eff_cap)
	if inline_tag.draft.len >= 4 {
		return inline_tag
	}
	tag_prop := extrapolate_recent_tag_skeleton(lines, cur_partial, dmap, eff_cap)
	if tag_prop.draft.len >= 4 {
		return tag_prop
	}
	lcp_prop := extrapolate_css_decl_and_code_lcp(lines, cur_partial, dmap, eff_cap)
	if lcp_prop.draft.len >= 4 {
		return lcp_prop
	}
	return TemplateProposal{}
}

// Recover a linear slot progression after a single-line counter reset/glitch when the
// trailing step matches a majority of adjacent differences in the observed window.
fn predict_slot_with_shift_fallback(s_vals []i64, pr PolyProgressionResult, count int) ([]i64, bool, bool) {
	if pr.detected {
		return pr.predictions, true, pr.degree != 0
	}
	k := s_vals.len
	if k < 4 {
		return []i64{}, false, false
	}
	d_tail := s_vals[k - 1] - s_vals[k - 2]
	if d_tail == 0 || d_tail < -1000 || d_tail > 1000 {
		return []i64{}, false, false
	}
	mut same := 0
	for i := 0; i + 1 < k; i++ {
		if s_vals[i + 1] - s_vals[i] == d_tail {
			same++
		}
	}
	if same * 2 < k {
		return []i64{}, false, false
	}
	mut preds := []i64{cap: count}
	mut cur := s_vals[k - 1]
	for _ in 0 .. count {
		cur += d_tail
		preds << cur
	}
	return preds, true, true
}

fn exp_copy_window_double(cur int, max_tokens int) int {
	if max_tokens < 1 { return 0 }
	lim := if max_tokens > 1023 { 1023 } else { max_tokens }
	next_w := if cur < 63 { 63 } else if cur < 255 { 255 } else { cur * 2 + 1 }
	return if next_w < lim { next_w } else { lim }
}

// Wrap row-0 SVG grid coordinates (x advancing, y constant) using an earlier
// viewBox="0 0 W H" header when W and H are exact multiples of the x step.
fn apply_svg_viewbox_grid_wrap(lines [][]u32, k int, period int, chrono []ParsedTemplateBlock, dmap &DigitVocabMap, mut slot_preds [][]i64, slot_ok []bool) bool {
	if period != 1 || k < 2 || slot_ok.len < 2 || !slot_ok[0] || !slot_ok[1] {
		return false
	}
	if slot_preds[0].len < 2 || slot_preds[1].len < 2 {
		return false
	}
	dx := slot_preds[0][1] - slot_preds[0][0]
	dy := slot_preds[1][1] - slot_preds[1][0]
	if dx <= 0 || dy != 0 {
		return false
	}
	x0 := chrono[0].vals[0]
	y0 := chrono[0].vals[1]
	if x0 < 0 || x0 >= dx || y0 < 0 || y0 >= dx {
		return false
	}
	hdr_end := lines.len - k
	for hi := hdr_end - 1; hi >= 0; hi-- {
		hb := decompose_template_block(lines[hi], dmap)
		if hb.vals.len != 4 || hb.vals[0] != 0 || hb.vals[1] != 0 {
			continue
		}
		vw := hb.vals[2]
		vh := hb.vals[3]
		if vw < 2 * dx || vh < 2 * dx || vw % dx != 0 || vh % dx != 0 {
			continue
		}
		cols := int(vw / dx)
		rows := int(vh / dx)
		if cols < 2 || cols > 64 || rows < 2 || rows > 64 || k >= cols {
			continue
		}
		for fi in 0 .. slot_preds[0].len {
			idx := k + fi
			slot_preds[0][fi] = x0 + i64(idx % cols) * dx
			slot_preds[1][fi] = y0 + i64(idx / cols) * dx
		}
		return true
	}
	return false
}

// is_high_confidence_cold_wide returns true when a multi-slot template has
// exact structural match across k >= 3 periods, all slots resolved (all_ok),
// and at least 2 advancing/cycling slots (or a verified viewbox grid).
// Guarded by skeleton length >= 10 and non-inline to avoid false triggers on
// short prose or thinking lists.
fn is_high_confidence_cold_wide(k int, all_ok bool, viewbox_grid bool, is_inline bool, skel_len int, chrono []ParsedTemplateBlock, slot_ok []bool, float_ok []bool, hex_cycle []int) bool {
	if !all_ok {
		return false
	}
	if viewbox_grid {
		return true
	}
	if k < 3 || is_inline || skel_len < 8 {
		return false
	}
	mut advancing := 0
	for s in 0 .. slot_ok.len {
		if !slot_ok[s] {
			continue
		}
		v0 := chrono[0].vals[s]
		for ci in 1 .. k {
			if chrono[ci].vals[s] != v0 {
				advancing++
				break
			}
		}
	}
	for fs in 0 .. float_ok.len {
		if !float_ok[fs] {
			continue
		}
		v0 := chrono[0].float_vals[fs]
		for ci in 1 .. k {
			if chrono[ci].float_vals[fs] != v0 {
				advancing++
				break
			}
		}
	}
	for hc in hex_cycle {
		if hc > 1 {
			advancing++
		}
	}
	return advancing >= 2
}
