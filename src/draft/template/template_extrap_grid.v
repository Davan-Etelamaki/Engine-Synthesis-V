module template

const tpl_grid_min_w = 2
const tpl_grid_max_w = 32
const tpl_grid_max_hex_cycle = 16
const tpl_ml_min_lines = 2
const tpl_ml_max_lines = 12

fn is_pure_ascii_hex(s string) bool {
	if s.len == 0 || s.len > 6 {
		return false
	}
	for ch in s.bytes() {
		if !((ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`) || (ch >= `A` && ch <= `F`)) {
			return false
		}
	}
	return true
}

fn detect_svg_path_cmd(s string) u8 {
	if s.len == 0 || s.len > 3 {
		return 0
	}
	mut lo := 0
	mut hi := s.len
	if lo < hi && s[lo] == ` ` {
		lo++
	}
	if hi > lo && s[hi - 1] == ` ` {
		hi--
	}
	if hi - lo != 1 {
		return 0
	}
	ch := s[lo]
	return match ch {
		`M`, `L`, `H`, `V`, `C`, `Q`, `T`, `S`, `m`, `l`, `h`, `v`, `c`, `q`, `t`, `s` { ch }
		else { u8(0) }
	}
}

fn pow10_i64(n int) i64 {
	mut p := i64(1)
	for _ in 0 .. n {
		p *= 10
	}
	return p
}

fn is_horiz_ws_tok(tok u32, dmap &DigitVocabMap) bool {
	return (dmap.has_space && tok == dmap.space_tok) || dmap.code_vocab.is_pure_ws[tok]
}

fn tokens_equiv_horiz_ws(a u32, b u32, dmap &DigitVocabMap) bool {
	ga := dmap.code_vocab.horiz_ws_group[a]
	return ga != 0 && ga == dmap.code_vocab.horiz_ws_group[b]
}

// skeletons_match_ws_tolerant returns true when skeletons a and b are identical or differ
// by at most 2 inserted, deleted, substituted, or fused horizontal-whitespace tokens.
fn skeletons_match_ws_tolerant(a []u32, b []u32, dmap &DigitVocabMap) bool {
	if a == b {
		return true
	}
	diff := a.len - b.len
	if diff < -2 || diff > 2 {
		return false
	}
	mut i := 0
	mut j := 0
	mut ws_edits := 0
	for i < a.len && j < b.len {
		if a[i] == b[j] {
			i++
			j++
			continue
		}
		if ws_edits >= 2 {
			return false
		}
		rem_diff := (a.len - i) - (b.len - j)
		if rem_diff > 0 && is_horiz_ws_tok(a[i], dmap) {
			i++
			ws_edits++
		} else if rem_diff < 0 && is_horiz_ws_tok(b[j], dmap) {
			j++
			ws_edits++
		} else if rem_diff > 0 && i + 1 < a.len && tokens_equiv_horiz_ws(a[i], b[j], dmap)
			&& is_horiz_ws_tok(a[i + 1], dmap) {
			i += 2
			j++
			ws_edits++
		} else if rem_diff < 0 && j + 1 < b.len && tokens_equiv_horiz_ws(a[i], b[j], dmap)
			&& is_horiz_ws_tok(b[j + 1], dmap) {
			i++
			j += 2
			ws_edits++
		} else if (is_horiz_ws_tok(a[i], dmap) && is_horiz_ws_tok(b[j], dmap))
			|| tokens_equiv_horiz_ws(a[i], b[j], dmap) {
			i++
			j++
			ws_edits++
		} else {
			return false
		}
	}
	for i < a.len {
		if ws_edits >= 2 || !is_horiz_ws_tok(a[i], dmap) {
			return false
		}
		i++
		ws_edits++
	}
	for j < b.len {
		if ws_edits >= 2 || !is_horiz_ws_tok(b[j], dmap) {
			return false
		}
		j++
		ws_edits++
	}
	return ws_edits <= 2
}

fn is_tpl_sentinel(tok u32) bool {
	return tok == tpl_slot_sentinel || tok == tpl_hex_sentinel || tok == tpl_float_sentinel
}

// skeletons_match_typo_tolerant extends ws-tolerant matching to tolerate an isolated
// single-token non-sentinel literal typo (substitution, insertion, or deletion) on
// structured templates (skeleton len >= 8) so a stray quote/punctuation typo does not
// shatter 2D grid history.
fn skeletons_match_typo_tolerant(a []u32, b []u32, dmap &DigitVocabMap) bool {
	if skeletons_match_ws_tolerant(a, b, dmap) {
		return true
	}
	if a.len < 8 || b.len < 8 {
		return false
	}
	diff := a.len - b.len
	if diff == 0 {
		mut mismatches := 0
		for i in 0 .. a.len {
			if a[i] != b[i] {
				if is_tpl_sentinel(a[i]) || is_tpl_sentinel(b[i]) {
					return false
				}
				mismatches++
				if mismatches > 1 {
					return false
				}
			}
		}
		return mismatches == 1
	}
	if diff == 1 {
		mut i := 0
		mut j := 0
		mut skipped := false
		for i < a.len && j < b.len {
			if a[i] == b[j] {
				i++
				j++
			} else if !skipped && !is_tpl_sentinel(a[i]) {
				skipped = true
				i++
			} else {
				return false
			}
		}
		return true
	}
	if diff == -1 {
		mut i := 0
		mut j := 0
		mut skipped := false
		for i < a.len && j < b.len {
			if a[i] == b[j] {
				i++
				j++
			} else if !skipped && !is_tpl_sentinel(b[j]) {
				skipped = true
				j++
			} else {
				return false
			}
		}
		return true
	}
	return false
}

// match_partial_prefix_ws_tolerant aligns cur_partial against the start of out,
// tolerating at most 2 inserted, deleted, or equivalent horizontal-whitespace tokens,
// or 1 isolated non-sentinel literal typo after >= 4 matched non-whitespace tokens.
// Returns the index in out where the remaining draft begins, or -1 on mismatch.
fn match_partial_prefix_ws_tolerant(out []u32, cur_partial []u32, dmap &DigitVocabMap, allow_ws_edits bool) int {
	if cur_partial.len == 0 {
		return 0
	}
	if cur_partial.len < out.len && out[..cur_partial.len] == cur_partial {
		return cur_partial.len
	}
	mut i := 0
	mut j := 0
	mut ws_edits := 0
	mut typo_edits := 0
	mut matched_non_ws := 0
	for j < cur_partial.len {
		if i < out.len && out[i] == cur_partial[j] {
			if !is_horiz_ws_tok(out[i], dmap) {
				matched_non_ws++
			}
			i++
			j++
			continue
		}
		if allow_ws_edits && ws_edits < 2 && is_horiz_ws_tok(cur_partial[j], dmap) {
			j++
			ws_edits++
			continue
		}
		if matched_non_ws >= 3 && typo_edits == 0 && i < out.len
			&& out[i] !in dmap.tok_to_digit && cur_partial[j] !in dmap.tok_to_digit {
			if i + 2 < out.len && j + 2 < cur_partial.len
				&& out[i + 1] == cur_partial[j + 1] && out[i + 2] == cur_partial[j + 2] {
				i++
				j++
				typo_edits++
				continue
			}
			if allow_ws_edits && j + 1 < cur_partial.len && out[i] == cur_partial[j + 1] {
				j++
				typo_edits++
				continue
			}
		}
		return -1
	}
	if i == 0 || i >= out.len || ((ws_edits > 0 || typo_edits > 0) && matched_non_ws == 0) {
		return -1
	}
	return i
}

// choose_majority_skeleton prefers the clean prior skeleton when the newest block carries
// an isolated 1-token whitespace typo so future proposals do not propagate the typo.
fn choose_majority_skeleton(blocks []ParsedTemplateBlock) []u32 {
	if blocks.len >= 3 && blocks[0].skeleton != blocks[1].skeleton
		&& blocks[1].skeleton == blocks[2].skeleton {
		return blocks[1].skeleton
	}
	return blocks[0].skeleton
}

// build_block_close_kinds classifies vocabulary tokens for structural multi-line block
// closing tags (</g>, </div>, </tr>, </li>, </section>, </article>) across 1-, 2-, and
// 3-token BPE splits:
//   1..6:   complete closing tag token (optional surrounding spaces/tabs)
//   11..16: closing tag without trailing '>' (e.g. "</div")
//   21..26: bare tag name ("g", "div", "tr", "li", "section", "article")
//   28:     pure horizontal whitespace (' ' / '\t')
//   29:     "</" (optional leading horizontal whitespace)
//   30:     ">" (optional trailing horizontal whitespace)
//   31..36: bare tag name with trailing '>' ("g>", "div>", ...)
fn build_block_close_kinds(vocab_strs []string) map[u32]u8 {
	mut kinds := map[u32]u8{}
	for id_i, s in vocab_strs {
		if s.len == 0 || s.len > 24 {
			continue
		}
		k := classify_block_close_tok(s)
		if k != 0 {
			kinds[u32(id_i)] = k
		}
	}
	return kinds
}

fn is_xml_tag_ident(s string) bool {
	if s.len == 0 || s.len > 20 {
		return false
	}
	for ch in s.bytes() {
		ok := (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`)
			|| (ch >= `0` && ch <= `9`) || ch == `-` || ch == `_`
		if !ok {
			return false
		}
	}
	return (s[0] >= `a` && s[0] <= `z`) || (s[0] >= `A` && s[0] <= `Z`)
}

fn classify_block_close_tok(s string) u8 {
	mut lo := 0
	mut hi := s.len
	for lo < hi && (s[lo] == ` ` || s[lo] == `\t`) {
		lo++
	}
	mut has_nl := false
	for hi > lo && (s[hi - 1] == ` ` || s[hi - 1] == `\t` || s[hi - 1] == `\n` || s[hi - 1] == `\r`) {
		if s[hi - 1] == `\n` || s[hi - 1] == `\r` {
			has_nl = true
		}
		hi--
	}
	if lo == hi {
		return if has_nl { u8(0) } else { u8(28) }
	}
	for idx := lo; idx < hi; idx++ {
		if s[idx] == `\n` || s[idx] == `\r` {
			return u8(0)
		}
	}
	t := s[lo..hi]
	if lo == 0 && hi == s.len && !has_nl {
		match t {
			'g' { return u8(21) }
			'div' { return u8(22) }
			'tr' { return u8(23) }
			'li' { return u8(24) }
			'section' { return u8(25) }
			'article' { return u8(26) }
			else {}
		}
	}
	if lo == 0 {
		match t {
			'g>' { return u8(31) }
			'div>' { return u8(32) }
			'tr>' { return u8(33) }
			'li>' { return u8(34) }
			'section>' { return u8(35) }
			'article>' { return u8(36) }
			else {}
		}
	}
	fixed := match t {
		'</g>' { u8(1) }
		'</div>' { u8(2) }
		'</tr>' { u8(3) }
		'</li>' { u8(4) }
		'</section>' { u8(5) }
		'</article>' { u8(6) }
		'</g' { u8(11) }
		'</div' { u8(12) }
		'</tr' { u8(13) }
		'</li' { u8(14) }
		'</section' { u8(15) }
		'</article' { u8(16) }
		'</' { u8(29) }
		'>' { u8(30) }
		else { u8(0) }
	}
	if fixed != 0 {
		return fixed
	}
	if t.len >= 4 && t.starts_with('</') && t.ends_with('>') && is_xml_tag_ident(t[2..t.len - 1]) {
		return u8(7)
	}
	if !has_nl && t.len >= 3 && t.starts_with('</') && is_xml_tag_ident(t[2..]) {
		return u8(17)
	}
	if lo == 0 {
		if t.len >= 2 && t.ends_with('>') && is_xml_tag_ident(t[..t.len - 1]) {
			return u8(37)
		}
		if hi == s.len && !has_nl && is_xml_tag_ident(t) {
			return u8(27)
		}
	}
	return u8(0)
}

fn line_closing_tag_kind(line []u32, dmap &DigitVocabMap) u8 {
	mut end := line.len
	if end > 0 && (line[end - 1] == dmap.newline_tok || dmap.code_vocab.is_pure_nl[line[end - 1]]) {
		end--
	}
	mut p := 0
	for p < end && dmap.block_close_kinds[line[p]] == 28 {
		p++
	}
	for end > p && dmap.block_close_kinds[line[end - 1]] == 28 {
		end--
	}
	rem := end - p
	if rem == 1 {
		k0 := dmap.block_close_kinds[line[p]]
		if k0 >= 1 && k0 <= 7 {
			return k0
		}
	} else if rem == 2 {
		k0 := dmap.block_close_kinds[line[p]]
		k1 := dmap.block_close_kinds[line[p + 1]]
		if k0 >= 11 && k0 <= 17 && k1 == 30 {
			return k0 - 10
		}
		if k0 == 29 && k1 >= 31 && k1 <= 37 {
			return k1 - 30
		}
	} else if rem == 3 {
		k0 := dmap.block_close_kinds[line[p]]
		k1 := dmap.block_close_kinds[line[p + 1]]
		k2 := dmap.block_close_kinds[line[p + 2]]
		if k0 == 29 && k1 >= 21 && k1 <= 27 && k2 == 30 {
			return k1 - 20
		}
		if k0 == 29 && k1 >= 21 && k1 <= 27 && k2 >= 31 && k2 <= 37 {
			return u8(7)
		}
	} else if rem == 4 || rem == 5 {
		k0 := dmap.block_close_kinds[line[p]]
		kl := dmap.block_close_kinds[line[end - 1]]
		if k0 == 29 && (kl == 30 || (kl >= 31 && kl <= 37)) {
			mut mid_ok := true
			for idx := p + 1; idx < end - 1; idx++ {
				km := dmap.block_close_kinds[line[idx]]
				if km < 21 || km > 27 {
					mid_ok = false
					break
				}
			}
			if mid_ok {
				return u8(7)
			}
		}
	}
	return u8(0)
}

// match_outer_grid_series tests whether series u follows u[i] = y0 + ((phase + i) / w) * dy
// with dy != 0, returning (y0, dy, true) when every element matches.
fn match_outer_grid_series(u []i64, w int, phase int) (i64, i64, bool) {
	first_wrap := w - phase
	if first_wrap <= 0 || first_wrap >= u.len {
		return 0, 0, false
	}
	y0 := u[0]
	dy := u[first_wrap] - y0
	if dy == 0 {
		return 0, 0, false
	}
	for i, val in u {
		if val != y0 + i64((phase + i) / w) * dy {
			return 0, 0, false
		}
	}
	return y0, dy, true
}

// match_inner_grid_series tests whether series v follows v[i] = x0 + ((phase + i) % w) * dx
// with dx != 0, returning (x0, dx, true) when every element matches.
fn match_inner_grid_series(v []i64, w int, phase int) (i64, i64, bool) {
	first_wrap := w - phase
	if first_wrap <= 0 || first_wrap >= v.len {
		return 0, 0, false
	}
	x0 := v[first_wrap]
	dx := if first_wrap + 1 < v.len {
		v[first_wrap + 1] - x0
	} else if phase == 0 && first_wrap >= 3 && v[0] == x0 {
		v[1] - v[0]
	} else {
		return 0, 0, false
	}
	if dx == 0 {
		return 0, 0, false
	}
	for i, val in v {
		if val != x0 + i64((phase + i) % w) * dx {
			return 0, 0, false
		}
	}
	return x0, dx, true
}

// detect_2d_grid_geometry searches numeric slot series for a 2D nested-loop (row, col)
// progression with row width w in 2..32 and arbitrary starting phase in 0..w-1.
// Locks on immediately at element w when phase==0 and row 0 has >=3 linear points, or at
// element w+1 for arbitrary phase.
fn detect_2d_grid_geometry(series [][]i64) (int, int, bool) {
	if series.len < 2 || series[0].len < tpl_grid_min_w + 2 {
		return 0, 0, false
	}
	n := series[0].len
	for s_out, u in series {
		mut first_wrap := -1
		for i := 1; i < n; i++ {
			if u[i] != u[0] {
				first_wrap = i
				break
			}
		}
		if first_wrap < 1 || first_wrap >= n {
			continue
		}
		if first_wrap == n - 1 {
			if first_wrap >= 3 && first_wrap <= tpl_grid_max_w {
				_, _, outer_ok := match_outer_grid_series(u, first_wrap, 0)
				if outer_ok {
					for s_in, v in series {
						if s_in == s_out {
							continue
						}
						_, _, inner_ok := match_inner_grid_series(v, first_wrap, 0)
						if inner_ok {
							return first_wrap, 0, true
						}
					}
				}
			}
			continue
		}
		mut second_wrap := -1
		for i := first_wrap + 1; i < n; i++ {
			if u[i] != u[first_wrap] {
				second_wrap = i
				break
			}
		}
		if second_wrap > first_wrap {
			w := second_wrap - first_wrap
			phase := w - first_wrap
			if w < tpl_grid_min_w || w > tpl_grid_max_w || phase < 0 || phase >= w || n < w + 2 {
				continue
			}
			_, _, outer_ok := match_outer_grid_series(u, w, phase)
			if !outer_ok {
				continue
			}
			for s_in, v in series {
				if s_in == s_out {
					continue
				}
				_, _, inner_ok := match_inner_grid_series(v, w, phase)
				if inner_ok {
					return w, phase, true
				}
			}
		} else {
			// Single wrap visible: infer starting phase from candidate inner series so
			// recovery after a mid-row break or window truncation locks immediately.
			for s_in, v in series {
				if s_in == s_out {
					continue
				}
				x0 := v[first_wrap]
				dx := v[first_wrap + 1] - x0
				if dx == 0 {
					continue
				}
				diff := v[0] - x0
				if diff % dx != 0 {
					continue
				}
				phase := int(diff / dx)
				w := first_wrap + phase
				if w < tpl_grid_min_w || w > tpl_grid_max_w || phase < 0 || phase >= w {
					continue
				}
				if (phase == 0 && n < w + 2) || (phase > 0 && first_wrap < 2) {
					continue
				}
				_, _, outer_ok := match_outer_grid_series(u, w, phase)
				if !outer_ok {
					continue
				}
				_, _, inner_ok := match_inner_grid_series(v, w, phase)
				if inner_ok {
					return w, phase, true
				}
			}
		}
	}
	return 0, 0, false
}

fn predict_2d_grid_series(v []i64, w int, phase int, count int) ([]i64, bool) {
	n := v.len
	if n == 0 {
		return []i64{}, false
	}
	mut is_const := true
	for i := 1; i < n; i++ {
		if v[i] != v[0] {
			is_const = false
			break
		}
	}
	if is_const {
		return []i64{len: count, init: v[0]}, true
	}
	x0, dx, in_ok := match_inner_grid_series(v, w, phase)
	if in_ok {
		mut preds := []i64{cap: count}
		for fi in 0 .. count {
			preds << x0 + i64((phase + n + fi) % w) * dx
		}
		return preds, true
	}
	y0, dy, out_ok := match_outer_grid_series(v, w, phase)
	if out_ok {
		mut preds := []i64{cap: count}
		for fi in 0 .. count {
			preds << y0 + i64((phase + n + fi) / w) * dy
		}
		return preds, true
	}
	pr := predict_poly_progression(v, count)
	if pr.detected {
		return pr.predictions, true
	}
	maj_v, maj_ok := detect_majority_const_i64(v)
	if maj_ok {
		return []i64{len: count, init: maj_v}, true
	}
	return []i64{}, false
}

// detect_majority_const_i64 returns the dominant value and true when n >= 4 and
// at most 1 single-chunk outlier disagrees with the majority.
fn detect_majority_const_i64(v []i64) (i64, bool) {
	n := v.len
	if n < 4 {
		return 0, false
	}
	mut best_val := v[0]
	mut best_cnt := 0
	for i in 0 .. n {
		mut cnt := 0
		for j in 0 .. n {
			if v[j] == v[i] {
				cnt++
			}
		}
		if cnt > best_cnt {
			best_cnt = cnt
			best_val = v[i]
		}
	}
	if best_cnt >= n - 1 {
		return best_val, true
	}
	return 0, false
}

// detect_majority_const_seq returns the dominant sequence and true when all elements match
// or when n >= 4 and at most 1 single-chunk outlier disagrees with the majority.
fn detect_majority_const_seq(seqs [][]u32) ([]u32, bool) {
	n := seqs.len
	if n == 0 {
		return []u32{}, false
	}
	mut best_idx := 0
	mut best_cnt := 0
	for i in 0 .. n {
		mut cnt := 0
		for j in 0 .. n {
			if seqs[j] == seqs[i] {
				cnt++
			}
		}
		if cnt > best_cnt {
			best_cnt = cnt
			best_idx = i
		}
	}
	if best_cnt == n || (n >= 4 && best_cnt >= n - 1) {
		return seqs[best_idx], true
	}
	return []u32{}, false
}

// detect_suffix_cycle_period checks if the trailing suffix of seqs repeats with a period
// in periods. Requires a full-history match when k == pc + 1, or at least 2 consecutive
// trailing period-matches when recovering after an earlier mismatch.
fn detect_suffix_cycle_period(seqs [][]u32, periods []int, require_nonempty bool) int {
	k := seqs.len
	for pc in periods {
		if k < pc + 1 {
			continue
		}
		if require_nonempty {
			mut any_empty := false
			for ci := k - pc; ci < k; ci++ {
				if seqs[ci].len == 0 {
					any_empty = true
					break
				}
			}
			if any_empty {
				continue
			}
		}
		mut matched := 0
		for ci := k - 1; ci >= pc; ci-- {
			if (require_nonempty && seqs[ci - pc].len == 0) || seqs[ci] != seqs[ci - pc] {
				break
			}
			matched++
		}
		min_need := if matched == k - pc { 1 } else { 2 }
		if matched >= min_need {
			return pc
		}
	}
	return 0
}

// evaluate_2d_grid_chunks detects 2D row-wrapping grids (width W in 2..32) over trailing
// matching chunks and extrapolates inner/outer coordinates, 1D counters, decimals, and
// cycling hex palettes across all future row wraps up to eff_cap.
fn evaluate_2d_grid_chunks(chunks [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool) TemplateProposal {
	if chunks.len < tpl_grid_min_w + 2 {
		return TemplateProposal{}
	}
	last_blk := decompose_template_block(chunks[chunks.len - 1], dmap)
	min_skel := if is_inline { 3 } else { 6 }
	if last_blk.skeleton.len < min_skel || last_blk.vals.len + last_blk.float_vals.len < 2 {
		return TemplateProposal{}
	}
	mut rev_blocks := [last_blk]
	mut typo_blocks := 0
	for idx := chunks.len - 2; idx >= 0; idx-- {
		blk := decompose_template_block(chunks[idx], dmap)
		if blk.vals.len != last_blk.vals.len || blk.float_vals.len != last_blk.float_vals.len
			|| blk.hex_runs.len != last_blk.hex_runs.len {
			break
		}
		if skeletons_match_ws_tolerant(blk.skeleton, last_blk.skeleton, dmap) {
			rev_blocks << blk
		} else if typo_blocks < 2
			&& skeletons_match_typo_tolerant(blk.skeleton, last_blk.skeleton, dmap) {
			typo_blocks++
			rev_blocks << blk
		} else {
			break
		}
	}
	n := rev_blocks.len
	if n < tpl_grid_min_w + 2 {
		return TemplateProposal{}
	}
	mut chrono := []ParsedTemplateBlock{cap: n}
	for ci := n - 1; ci >= 0; ci-- {
		chrono << rev_blocks[ci]
	}
	n_slots := last_blk.vals.len
	n_floats := last_blk.float_vals.len
	mut all_series := [][]i64{cap: n_slots + n_floats}
	for s in 0 .. n_slots {
		mut sv := []i64{cap: n}
		for ci in 0 .. n {
			sv << chrono[ci].vals[s]
		}
		all_series << sv
	}
	mut float_fracs := []int{len: n_floats}
	for fs in 0 .. n_floats {
		mut max_fd := 1
		for ci in 0 .. n {
			if chrono[ci].float_fracs[fs] > max_fd {
				max_fd = chrono[ci].float_fracs[fs]
			}
		}
		float_fracs[fs] = max_fd
		mut fv := []i64{cap: n}
		for ci in 0 .. n {
			fv << chrono[ci].float_vals[fs] * pow10_i64(max_fd - chrono[ci].float_fracs[fs])
		}
		all_series << fv
	}
	mut w, mut phase, mut found := detect_2d_grid_geometry(all_series)
	mut partial_wrap_lock := false
	mut partial_vals := []i64{}
	if !found && n >= 3 && n <= tpl_grid_max_w && n_floats == 0 && cur_partial.len >= 4 {
		last_pt := cur_partial[cur_partial.len - 1]
		last_is_num := last_pt in dmap.tok_to_digit
			|| (dmap.has_dot && last_pt == dmap.dot_tok)
			|| (dmap.has_minus && last_pt == dmap.minus_tok)
		if !last_is_num {
			cur_blk := decompose_template_block(cur_partial, dmap)
			if cur_blk.vals.len >= 2 && cur_blk.vals.len <= n_slots
				&& cur_blk.float_vals.len == 0 && cur_blk.skeleton.len < last_blk.skeleton.len
				&& cur_blk.skeleton == last_blk.skeleton[..cur_blk.skeleton.len] {
				mut ext_ok := true
				mut ext_series := [][]i64{cap: n_slots}
				for s in 0 .. n_slots {
					mut sv := all_series[s].clone()
					if s < cur_blk.vals.len {
						sv << cur_blk.vals[s]
					} else {
						for ci in 1 .. n {
							if all_series[s][ci] != all_series[s][0] {
								ext_ok = false
								break
							}
						}
						if !ext_ok {
							break
						}
						sv << all_series[s][0]
					}
					ext_series << sv
				}
				if ext_ok {
					pw, pp, pfound := detect_2d_grid_geometry(ext_series)
					if pfound && pp == 0 && pw == n {
						w, phase, found = pw, pp, true
						partial_wrap_lock = true
						partial_vals = []i64{cap: n_slots}
						for s in 0 .. n_slots {
							partial_vals << ext_series[s][n]
						}
						all_series = ext_series.clone()
					}
				}
			}
		}
	}
	if !found {
		return TemplateProposal{}
	}
	mut slot_preds := [][]i64{len: n_slots}
	mut slot_ok := []bool{len: n_slots}
	mut all_ok := true
	for s in 0 .. n_slots {
		if partial_wrap_lock {
			tail_preds, ok := predict_2d_grid_series(all_series[s], w, phase, tpl_max_future_periods - 1)
			if ok {
				mut combined := []i64{cap: tail_preds.len + 1}
				combined << partial_vals[s]
				combined << tail_preds
				slot_preds[s] = combined
				slot_ok[s] = true
			} else {
				all_ok = false
			}
		} else {
			preds, ok := predict_2d_grid_series(all_series[s], w, phase, tpl_max_future_periods)
			slot_preds[s] = preds
			slot_ok[s] = ok
			all_ok = all_ok && ok
		}
	}
	mut float_preds := [][]i64{len: n_floats}
	mut float_ok := []bool{len: n_floats}
	for fs in 0 .. n_floats {
		preds, ok := predict_2d_grid_series(all_series[n_slots + fs], w, phase, tpl_max_future_periods)
		float_preds[fs] = preds
		float_ok[fs] = ok
		all_ok = all_ok && ok
	}
	n_hex := last_blk.hex_runs.len
	mut hex_ok := []bool{len: n_hex}
	mut hex_cycle := []int{len: n_hex, init: 1}
	mut hex_by_row := []bool{len: n_hex}
	mut hex_const_val := [][]u32{len: n_hex}
	for h in 0 .. n_hex {
		mut h_seqs := [][]u32{cap: n}
		for ci in 0 .. n {
			h_seqs << chrono[ci].hex_runs[h]
		}
		maj_hex, maj_ok := detect_majority_const_seq(h_seqs)
		if maj_ok {
			hex_ok[h] = true
			hex_const_val[h] = maj_hex
			continue
		}
		for pc in 2 .. tpl_grid_max_hex_cycle + 1 {
			min_need := if pc <= 4 { pc + 1 } else { pc + 2 }
			if n < min_need {
				continue
			}
			mut cyc_ok := true
			for ci in pc .. n {
				if chrono[ci].hex_runs[h] != chrono[ci - pc].hex_runs[h] {
					cyc_ok = false
					break
				}
			}
			if cyc_ok {
				hex_ok[h] = true
				hex_cycle[h] = pc
				break
			}
		}
		if !hex_ok[h] {
			mut row_colors := [][]u32{}
			mut row_uniform := true
			for ci in 0 .. n {
				r := (phase + ci) / w
				if r >= row_colors.len {
					row_colors << chrono[ci].hex_runs[h]
				} else if chrono[ci].hex_runs[h] != row_colors[r] {
					row_uniform = false
					break
				}
			}
			if row_uniform && row_colors.len >= 3 {
				for pc in 2 .. 5 {
					if row_colors.len < pc + 1 {
						continue
					}
					mut rcyc := true
					for r in pc .. row_colors.len {
						if row_colors[r] != row_colors[r - pc] {
							rcyc = false
							break
						}
					}
					if rcyc {
						hex_ok[h] = true
						hex_cycle[h] = pc
						hex_by_row[h] = true
						break
					}
				}
			}
		}
		all_ok = all_ok && hex_ok[h]
	}
	target_len := eff_cap + cur_partial.len
	mut out := []u32{cap: target_len + 32}
	emit_skel := choose_majority_skeleton(rev_blocks)
	n_emit := if all_ok { tpl_max_future_periods } else { 1 }
	for fi in 0 .. n_emit {
		mut s_idx := 0
		mut f_idx := 0
		mut h_idx := 0
		mut stopped := false
		for tok in emit_skel {
			if tok == tpl_slot_sentinel {
				if !slot_ok[s_idx] || !encode_int_to_digit_tokens(slot_preds[s_idx][fi],
					last_blk.widths[s_idx], last_blk.zpad[s_idx], dmap, mut out) {
					stopped = true
					break
				}
				s_idx++
			} else if tok == tpl_float_sentinel {
				if !float_ok[f_idx] || !encode_fixed_point_to_digit_tokens(float_preds[f_idx][fi],
					float_fracs[f_idx], dmap, mut out) {
					stopped = true
					break
				}
				f_idx++
			} else if tok == tpl_hex_sentinel {
				if !hex_ok[h_idx] {
					stopped = true
					break
				}
				pc := hex_cycle[h_idx]
				if hex_by_row[h_idx] {
					target_r := ((phase + n + fi) / w) % pc
					mut picked := chrono[0].hex_runs[h_idx]
					for ci in 0 .. n {
						if (phase + ci) / w == target_r {
							picked = chrono[ci].hex_runs[h_idx]
							break
						}
					}
					out << picked
				} else if pc == 1 {
					out << hex_const_val[h_idx]
				} else {
					out << chrono[n - pc + (fi % pc)].hex_runs[h_idx]
				}
				h_idx++
			} else {
				out << tok
			}
			if out.len >= target_len {
				break
			}
		}
		if stopped || out.len >= target_len {
			break
		}
	}
	if cur_partial.len > 0 {
		matched_end := match_partial_prefix_ws_tolerant(out, cur_partial, dmap, true)
		if matched_end < 0 || matched_end >= out.len {
			return TemplateProposal{}
		}
		out = out[matched_end..].clone()
	}
	if out.len > eff_cap {
		out = out[..eff_cap].clone()
	}
	min_out := if is_inline { 4 } else { 6 }
	if out.len < min_out {
		return TemplateProposal{}
	}
	matched_rows := if n >= 2 * w { n / w } else { 2 }
	return TemplateProposal{
		draft:             out
		matched_periods:   matched_rows
		slot_count:        n_slots + n_floats
		period_len:        w
		has_nonconst_slot: true
		cold_wide:         matched_rows >= 3 && n_slots + n_floats >= 2
		source:            'template'
	}
}

// segment_multiline_closing_blocks groups trailing lines into repeating 2..12-line blocks
// delimited by closing-tag lines (</g>, </div>, </tr>, </li>, </section>, </article>)
// plus any multi-line partial block currently in progress after the last closing tag.
fn segment_multiline_closing_blocks(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap) ([][]u32, []u32, int) {
	if lines.len < tpl_ml_min_lines * 2 || dmap.block_close_kinds.len == 0 {
		return [][]u32{}, []u32{}, 0
	}
	mut last_close := -1
	mut tag := u8(0)
	for i := lines.len - 1; i >= 0; i-- {
		k := line_closing_tag_kind(lines[i], dmap)
		if k != 0 {
			last_close = i
			tag = k
			break
		}
	}
	if last_close < tpl_ml_min_lines {
		return [][]u32{}, []u32{}, 0
	}
	mut close_idxs := []int{}
	for i := 0; i <= last_close; i++ {
		if line_closing_tag_kind(lines[i], dmap) == tag && lines[i] == lines[last_close] {
			close_idxs << i
		}
	}
	if close_idxs.len < 2 {
		return [][]u32{}, []u32{}, 0
	}
	c_last := close_idxs[close_idxs.len - 1]
	c_prev := close_idxs[close_idxs.len - 2]
	blk_lines := c_last - c_prev
	if blk_lines < tpl_ml_min_lines || blk_lines > tpl_ml_max_lines {
		return [][]u32{}, []u32{}, 0
	}
	rem_lines := lines.len - 1 - c_last
	if rem_lines >= blk_lines {
		return [][]u32{}, []u32{}, 0
	}
	mut first_ci := close_idxs.len - 2
	for first_ci > 0 && close_idxs[first_ci] - close_idxs[first_ci - 1] == blk_lines {
		first_ci--
	}
	mut blocks := [][]u32{}
	for ci := first_ci; ci < close_idxs.len; ci++ {
		end_idx := close_idxs[ci]
		start_idx := end_idx - blk_lines + 1
		if start_idx >= 0 {
			blocks << concat_lines(lines, start_idx, blk_lines)
		}
	}
	if blocks.len < 2 {
		return [][]u32{}, []u32{}, 0
	}
	mut blk_partial := []u32{}
	if rem_lines > 0 {
		blk_partial << concat_lines(lines, c_last + 1, rem_lines)
	}
	if cur_partial.len > 0 {
		blk_partial << cur_partial
	}
	return blocks, blk_partial, blk_lines
}

// has_pending_2d_grid_wrap detects the exact 1-element-into-row-1 boundary (e.g. x=0..900,0
// and y=0..0,100) where a 2D grid has wrapped once but not yet emitted its second element.
// Suppressing multi-line period>=2 aliases here prevents bogus k==2 negative-step proposals.
fn has_pending_2d_grid_wrap(chunks [][]u32, dmap &DigitVocabMap) bool {
	if chunks.len < tpl_grid_min_w + 1 {
		return false
	}
	last_blk := decompose_template_block(chunks[chunks.len - 1], dmap)
	if last_blk.vals.len < 2 {
		return false
	}
	mut rev_blocks := [last_blk]
	mut typo_blocks := 0
	for idx := chunks.len - 2; idx >= 0; idx-- {
		blk := decompose_template_block(chunks[idx], dmap)
		if blk.vals.len != last_blk.vals.len || blk.float_vals.len != last_blk.float_vals.len
			|| blk.hex_runs.len != last_blk.hex_runs.len {
			break
		}
		if skeletons_match_ws_tolerant(blk.skeleton, last_blk.skeleton, dmap) {
			rev_blocks << blk
		} else if typo_blocks < 2
			&& skeletons_match_typo_tolerant(blk.skeleton, last_blk.skeleton, dmap) {
			typo_blocks++
			rev_blocks << blk
		} else {
			break
		}
	}
	n := rev_blocks.len
	if n < tpl_grid_min_w + 1 {
		return false
	}
	mut has_stepped_outer := false
	mut has_wrapped_inner := false
	for s in 0 .. last_blk.vals.len {
		// rev_blocks[0] is the newest (index n-1); rev_blocks[n-1] is oldest (index 0).
		newest := rev_blocks[0].vals[s]
		prev1 := rev_blocks[1].vals[s]
		oldest := rev_blocks[n - 1].vals[s]
		mut prev_const := true
		for ri := 2; ri < n; ri++ {
			if rev_blocks[ri].vals[s] != prev1 {
				prev_const = false
				break
			}
		}
		if prev_const && newest != prev1 {
			has_stepped_outer = true
			continue
		}
		dx := prev1 - rev_blocks[2].vals[s]
		if dx != 0 {
			mut prev_lin := true
			for ri := 2; ri < n - 1; ri++ {
				if rev_blocks[ri].vals[s] - rev_blocks[ri + 1].vals[s] != dx {
					prev_lin = false
					break
				}
			}
			if prev_lin && ((dx > 0 && newest <= oldest) || (dx < 0 && newest >= oldest)) {
				has_wrapped_inner = true
			}
		}
	}
	return has_stepped_outer && has_wrapped_inner
}

fn evaluate_chunks_with_grid(chunks [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool) TemplateProposal {
	min_out := if is_inline { 4 } else { 6 }
	grid_prop := evaluate_2d_grid_chunks(chunks, cur_partial, dmap, eff_cap, is_inline)
	if grid_prop.draft.len >= min_out {
		return grid_prop
	}
	if !is_inline {
		blocks, blk_partial, _ := segment_multiline_closing_blocks(chunks, cur_partial, dmap)
		if blocks.len >= tpl_grid_min_w + 2 {
			ml_grid := evaluate_2d_grid_chunks(blocks, blk_partial, dmap, eff_cap, false)
			if ml_grid.draft.len >= 6 {
				return ml_grid
			}
		}
	}
	prop := evaluate_chunks(chunks, cur_partial, dmap, eff_cap, is_inline)
	if prop.period_len >= 2 && has_pending_2d_grid_wrap(chunks, dmap) {
		return TemplateProposal{}
	}
	return prop
}

// evaluate_multiline_blocks extrapolates repeating 2..12-line HTML/SVG blocks delimited
// by closing-tag lines, supporting deterministic numeric/coordinate progressions as well
// as short-wildcard varying inner text slots both at block boundaries and mid-block.
fn evaluate_multiline_blocks(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	blocks, blk_partial, blk_lines := segment_multiline_closing_blocks(lines, cur_partial, dmap)
	if blocks.len < 2 {
		return TemplateProposal{}
	}
	prop, all_ok := evaluate_period(blocks, blk_partial, 1, dmap, eff_cap, false)
	if all_ok && prop.draft.len >= 6 {
		return TemplateProposal{
			draft:             prop.draft
			matched_periods:   prop.matched_periods
			slot_count:        prop.slot_count
			period_len:        blk_lines
			has_nonconst_slot: prop.has_nonconst_slot
			source:            prop.source
		}
	}
	if dmap.code_vocab.ready {
		cw := evaluate_code_cycle_wildcard(blocks, blk_partial, dmap, eff_cap, false, blk_lines)
		if cw.draft.len >= 4 {
			return cw
		}
	}
	if prop.draft.len >= 6 {
		return TemplateProposal{
			draft:             prop.draft
			matched_periods:   prop.matched_periods
			slot_count:        prop.slot_count
			period_len:        blk_lines
			has_nonconst_slot: prop.has_nonconst_slot
			source:            prop.source
		}
	}
	wc_prop, wc_ok := evaluate_wildcard_period(blocks, blk_partial, 1, dmap, eff_cap, false)
	if wc_ok && wc_prop.draft.len >= 4 {
		return TemplateProposal{
			draft:             wc_prop.draft
			matched_periods:   wc_prop.matched_periods
			slot_count:        wc_prop.slot_count
			period_len:        blk_lines
			has_nonconst_slot: wc_prop.has_nonconst_slot
			source:            wc_prop.source
		}
	}
	return TemplateProposal{}
}

// trim_inline_leading_wrapper strips a leading parent-container prefix (e.g. <svg ...>)
// from the first non-matching inline sibling chunk when it contains the trailing sibling's
// opener prefix, preserving element 0 for immediate 1D and 2D grid lock-on.
fn trim_inline_leading_wrapper(mut chunks [][]u32, dmap &DigitVocabMap) {
	if chunks.len < 2 {
		return
	}
	ref := chunks[chunks.len - 1]
	if ref.len < 4 {
		return
	}
	cv := dmap.code_vocab.creative
	pfx_len := if ref.len >= 2 { 2 } else { 1 }
	pfx := ref[..pfx_len]
	for i := chunks.len - 2; i >= 0; i-- {
		c := chunks[i]
		if c.len >= pfx_len && c[..pfx_len] == pfx {
			continue
		}
		mut trimmed := false
		for pos := c.len - pfx_len; pos >= 1; pos-- {
			if c[pos..pos + pfx_len] == pfx && c.len - pos >= 4 {
				chunks[i] = c[pos..].clone()
				trimmed = true
				break
			}
		}
		if !trimmed && ref.len >= 3 && cv.is_lt_only[ref[0]] {
			sub := ref[1..3]
			for pos := c.len - 2; pos >= 1; pos-- {
				if c[pos..pos + 2] == sub && cv.is_gt_lt[c[pos - 1]] && c.len - pos >= 3 {
					mut rebuilt := []u32{cap: 1 + c.len - pos}
					rebuilt << ref[0]
					rebuilt << c[pos..]
					chunks[i] = rebuilt
					break
				}
			}
		}
		break
	}
}

fn match_inline_closing_tag_at(seg []u32, i int, dmap &DigitVocabMap) int {
	cv := dmap.code_vocab.creative
	k0 := dmap.block_close_kinds[seg[i]]
	if (k0 >= 1 && k0 <= 7) || cv.is_close_tag_lt[seg[i]] {
		return 1
	}
	if i + 1 < seg.len {
		k1 := dmap.block_close_kinds[seg[i + 1]]
		if k0 >= 11 && k0 <= 17 && (k1 == 30 || cv.is_gt_lt[seg[i + 1]]) {
			return 2
		}
		if k0 == 29 && ((k1 >= 31 && k1 <= 37) || cv.is_ident_gt_lt[seg[i + 1]]) {
			return 2
		}
	}
	if i + 2 < seg.len && k0 == 29 {
		k1 := dmap.block_close_kinds[seg[i + 1]]
		k2 := dmap.block_close_kinds[seg[i + 2]]
		if k1 >= 21 && k1 <= 27 && (k2 == 30 || cv.is_gt_lt[seg[i + 2]]) {
			return 3
		}
	}
	return 0
}

// evaluate_inline_xml_siblings detects single-line/minified repeated XML/SVG/HTML sibling
// elements delimited by self-closing tags (/>, " />", /><, " /><", or 2-token / + >/>)
// or multi-token closing tags (</tag>, </tag><, </ + tag + >/>) without requiring newlines.
fn evaluate_inline_xml_siblings(tokens []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	cv := dmap.code_vocab.creative
	if !cv.ready || tokens.len < 8 {
		return TemplateProposal{}
	}
	win_start := if tokens.len > tpl_max_window { tokens.len - tpl_max_window } else { 0 }
	mut line_start := tokens.len
	for line_start > win_start {
		prev := tokens[line_start - 1]
		if prev == dmap.newline_tok || dmap.ends_with_nl[prev] {
			break
		}
		line_start--
	}
	seg := tokens[line_start..]
	if seg.len < 8 {
		return TemplateProposal{}
	}

	// Pass A: self-closing XML/SVG siblings (e.g. <rect ... /><rect ... />).
	mut sc_chunks := [][]u32{}
	mut st := 0
	mut i := 0
	for i < seg.len {
		tok := seg[i]
		if cv.is_self_close[tok] || cv.is_self_close_lt[tok] {
			if i + 1 > st {
				sc_chunks << seg[st..i + 1]
			}
			st = i + 1
			i++
		} else if i + 1 < seg.len && cv.is_slash_end[tok]
			&& (dmap.block_close_kinds[seg[i + 1]] == 30 || cv.is_gt_lt[seg[i + 1]]) {
			if i + 2 > st {
				sc_chunks << seg[st..i + 2]
			}
			st = i + 2
			i += 2
		} else {
			i++
		}
	}
	if sc_chunks.len >= 2 {
		sc_partial := if st < seg.len { seg[st..] } else { []u32{} }
		if sc_chunks.len > tpl_max_lines {
			sc_chunks = sc_chunks[sc_chunks.len - tpl_max_lines..]
		}
		trim_inline_leading_wrapper(mut sc_chunks, dmap)
		sc_prop := evaluate_chunks_with_grid(sc_chunks, sc_partial, dmap, eff_cap, true)
		if sc_prop.draft.len >= 4 {
			return sc_prop
		}
	}

	// Pass B: closing-tag XML/HTML siblings (e.g. <div>...</div><div>...</div>).
	mut close_sigs := [][]u32{}
	mut close_ends := [][]int{}
	i = 0
	for i < seg.len {
		clen := match_inline_closing_tag_at(seg, i, dmap)
		if clen > 0 {
			sig := seg[i..i + clen]
			end_pos := i + clen
			mut found_idx := -1
			for si, existing in close_sigs {
				if existing == sig {
					found_idx = si
					break
				}
			}
			if found_idx >= 0 {
				close_ends[found_idx] << end_pos
			} else if close_sigs.len < 12 {
				close_sigs << sig.clone()
				close_ends << [end_pos]
			}
			i = end_pos
		} else {
			i++
		}
	}
	mut best := TemplateProposal{}
	mut best_wc := TemplateProposal{}
	for si := close_sigs.len - 1; si >= 0; si-- {
		ends := close_ends[si]
		if ends.len < 2 {
			continue
		}
		mut chunks := [][]u32{cap: ends.len}
		mut prev_end := 0
		for ep in ends {
			if ep > prev_end {
				chunks << seg[prev_end..ep]
			}
			prev_end = ep
		}
		if chunks.len < 2 {
			continue
		}
		cur_p := if prev_end < seg.len { seg[prev_end..] } else { []u32{} }
		if chunks.len > tpl_max_lines {
			chunks = chunks[chunks.len - tpl_max_lines..]
		}
		trim_inline_leading_wrapper(mut chunks, dmap)
		prop := evaluate_chunks_with_grid(chunks, cur_p, dmap, eff_cap, true)
		if prop.draft.len > best.draft.len
			|| (prop.draft.len == best.draft.len && prop.draft.len >= 4
				&& prop.period_len < best.period_len) {
			best = prop
		}
		if best.draft.len < 4 {
			wcp := evaluate_wildcard_chunks(chunks, cur_p, dmap, eff_cap, true)
			if wcp.draft.len > best_wc.draft.len {
				best_wc = wcp
			}
		}
	}
	if best.draft.len >= 4 {
		return best
	}
	if best_wc.draft.len >= 4 {
		return best_wc
	}
	return TemplateProposal{}
}

// heal_stray_newline_splits rejoins lines that were split mid-line by an isolated bare newline
// token (common in long HTML/SVG generation) when surrounding lines share a dominant start token
// and pre-newline closing token. Returns the healed (lines, cur_partial, changed).
fn heal_stray_newline_splits(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap) ([][]u32, []u32, bool) {
	if lines.len < 3 {
		return lines, cur_partial, false
	}
	win_start := if lines.len > 12 { lines.len - 12 } else { 0 }
	mut start_counts := map[u32]int{}
	mut end_counts := map[u32]int{}
	for i := win_start; i < lines.len; i++ {
		ln := lines[i]
		if ln.len >= 3 && ln[ln.len - 1] == dmap.newline_tok {
			start_counts[ln[0]] = start_counts[ln[0]] + 1
			end_counts[ln[ln.len - 2]] = end_counts[ln[ln.len - 2]] + 1
		}
	}
	mut anchor_tok := u32(0)
	mut anchor_cnt := 0
	for tok, cnt in start_counts {
		if cnt > anchor_cnt {
			anchor_tok = tok
			anchor_cnt = cnt
		}
	}
	mut close_tok := u32(0)
	mut close_cnt := 0
	for tok, cnt in end_counts {
		if cnt > close_cnt {
			close_tok = tok
			close_cnt = cnt
		}
	}
	if anchor_cnt < 2 || close_cnt < 2 {
		return lines, cur_partial, false
	}
	mut out_lines := [][]u32{cap: lines.len}
	mut healed := false
	mut i := 0
	for i < lines.len {
		ln := lines[i]
		is_trunc := ln.len >= 2 && ln[0] == anchor_tok && ln[ln.len - 1] == dmap.newline_tok
			&& ln[ln.len - 2] != close_tok
		if is_trunc && i + 1 < lines.len {
			nxt := lines[i + 1]
			if nxt.len >= 2 && nxt[0] != anchor_tok {
				mut merged := []u32{cap: ln.len - 1 + nxt.len}
				merged << ln[..ln.len - 1]
				merged << nxt
				out_lines << merged
				healed = true
				i += 2
				continue
			}
		}
		out_lines << ln
		i++
	}
	if out_lines.len >= 2 {
		last := out_lines[out_lines.len - 1]
		last_is_trunc := last.len >= 2 && last[0] == anchor_tok
			&& last[last.len - 1] == dmap.newline_tok && last[last.len - 2] != close_tok
		if last_is_trunc && (cur_partial.len == 0 || cur_partial[0] != anchor_tok) {
			mut merged_p := []u32{cap: last.len - 1 + cur_partial.len}
			merged_p << last[..last.len - 1]
			merged_p << cur_partial
			return out_lines[..out_lines.len - 1], merged_p, true
		}
	}
	return out_lines, cur_partial, healed
}

fn evaluate_healed_newline_chunks(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	h_lines, h_partial, healed := heal_stray_newline_splits(lines, cur_partial, dmap)
	if !healed {
		return TemplateProposal{}
	}
	h_prop := evaluate_chunks_with_grid(h_lines, h_partial, dmap, eff_cap, false)
	return if h_prop.has_nonconst_slot { h_prop } else { TemplateProposal{} }
}
