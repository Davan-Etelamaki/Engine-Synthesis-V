module template

const code_max_wild_span = 16
const code_max_wild_slots = 6
const code_ml_min_lines = 2
const code_ml_max_lines = 16

struct CodeVocabMap {
	is_pure_ws      map[u32]bool
	is_pure_nl      map[u32]bool
	ws_width        map[u32]int
	tok_lead_ws     map[u32]int
	close_tok_kind  map[u32]u8
	inline_end_kind map[u32]u8
	is_strong_anch  map[u32]bool
	is_comma_or_tab map[u32]bool
	flat_hdr_kind   map[u32]u8
	ends_with_hash  map[u32]bool
	horiz_ws_group  map[u32]u32
	creative        CreativeVocabMap
	ready           bool
}

struct CodeDecompBlock {
	parsed     ParsedTemplateBlock
	raw        []u32
	raw_starts []int
	raw_ends   []int
}

struct CodeMatchedBlock {
	slots WildcardBlockSlots
	gaps  [][]u32
}

fn build_code_vocab_map(vocab_strs []string) CodeVocabMap {
	if vocab_strs.len == 0 {
		return CodeVocabMap{}
	}
	mut is_pure_ws := map[u32]bool{}
	mut is_pure_nl := map[u32]bool{}
	mut ws_width := map[u32]int{}
	mut tok_lead_ws := map[u32]int{}
	mut close_tok_kind := map[u32]u8{}
	mut inline_end_kind := map[u32]u8{}
	mut is_strong_anch := map[u32]bool{}
	mut is_comma_or_tab := map[u32]bool{}
	mut flat_hdr_kind := map[u32]u8{}
	mut ends_with_hash := map[u32]bool{}
	mut horiz_ws_group := map[u32]u32{}
	mut ws_core_first := map[string]u32{}

	for id_i, s in vocab_strs {
		if s.len == 0 {
			continue
		}
		tid := u32(id_i)
		mut lead_ws := 0
		mut lo := 0
		for lo < s.len {
			ch := s[lo]
			if ch == ` ` {
				lead_ws++
				lo++
			} else if ch == `\t` {
				lead_ws += 4
				lo++
			} else {
				break
			}
		}
		mut hi := s.len
		mut has_trail_nl := false
		for hi > lo && (s[hi - 1] == ` ` || s[hi - 1] == `\t` || s[hi - 1] == `\n` || s[hi - 1] == `\r`) {
			if s[hi - 1] == `\n` || s[hi - 1] == `\r` {
				has_trail_nl = true
			}
			hi--
		}
		mut has_mid_nl := false
		for idx := lo; idx < hi; idx++ {
			ch := s[idx]
			if ch == `\n` || ch == `\r` {
				has_mid_nl = true
			}
			if ch == `,` || ch == `\t` {
				is_comma_or_tab[tid] = true
			}
		}
		if has_mid_nl {
			continue
		}
		if lo == hi {
			if has_trail_nl {
				is_pure_nl[tid] = true
			} else {
				is_pure_ws[tid] = true
				ws_width[tid] = lead_ws
			}
			continue
		}
		if lead_ws > 0 {
			tok_lead_ws[tid] = lead_ws
		}
		t := s[lo..hi]
		if !has_trail_nl && t.len <= 16 {
			if prev_tid := ws_core_first[t] {
				gid := prev_tid + 1
				horiz_ws_group[prev_tid] = gid
				horiz_ws_group[tid] = gid
			} else {
				ws_core_first[t] = tid
			}
		}
		ck := classify_code_close_tok(t)
		if ck != 0 {
			close_tok_kind[tid] = ck
		}
		ik := classify_code_inline_end_tok(t)
		if ik != 0 {
			inline_end_kind[tid] = ik
		}
		if is_code_strong_anchor_str(t) {
			is_strong_anch[tid] = true
		}
		if !has_trail_nl && (s == '#' || s.ends_with('="#') || s.ends_with(' #')
			|| s.ends_with(':#') || s.ends_with("'#")) {
			ends_with_hash[tid] = true
		}
		hk := classify_code_flat_header_tok(t)
		if hk != 0 {
			flat_hdr_kind[tid] = hk
		}
	}
	return CodeVocabMap{
		is_pure_ws:      is_pure_ws
		is_pure_nl:      is_pure_nl
		ws_width:        ws_width
		tok_lead_ws:     tok_lead_ws
		close_tok_kind:  close_tok_kind
		inline_end_kind: inline_end_kind
		is_strong_anch:  is_strong_anch
		is_comma_or_tab: is_comma_or_tab
		flat_hdr_kind:   flat_hdr_kind
		ends_with_hash:  ends_with_hash
		horiz_ws_group:  horiz_ws_group
		creative:        build_creative_vocab_map(vocab_strs)
		ready:           true
	}
}

fn classify_code_close_tok(t string) u8 {
	return match t {
		'}' { u8(1) }
		'},' { u8(2) }
		'};' { u8(3) }
		'],' { u8(4) }
		');' { u8(5) }
		'),' { u8(6) }
		'/>' { u8(7) }
		']' { u8(8) }
		')' { u8(9) }
		'break;' { u8(10) }
		',' { u8(20) }
		';' { u8(21) }
		'/' { u8(22) }
		'>' { u8(23) }
		'break' { u8(24) }
		else { u8(0) }
	}
}

fn classify_code_inline_end_tok(t string) u8 {
	if t.len == 0 || t.len > 8 {
		return u8(0)
	}
	ck := classify_code_close_tok(t)
	if ck >= 1 && ck <= 10 {
		return ck
	}
	if ck == 21 {
		return u8(21)
	}
	if t.len <= 4 {
		if t.ends_with('},') {
			return u8(2)
		}
		if t.ends_with('};') {
			return u8(3)
		}
		if t.ends_with('],') {
			return u8(4)
		}
		if t.ends_with(');') {
			return u8(5)
		}
		if t.ends_with('),') {
			return u8(6)
		}
		if t.ends_with('/>') {
			return u8(7)
		}
	}
	return u8(0)
}

fn is_code_strong_anchor_str(t string) bool {
	for ch in t.bytes() {
		if ch in [`{`, `}`, `[`, `]`, `;`, `:`, `=`, `(`, `)`, `|`] {
			return true
		}
	}
	if t.contains('->') || t.contains('/>') || t.contains('#[') || t.contains('@[') {
		return true
	}
	if t == '-' || (t.len >= 2 && t[0] == `@`) {
		return true
	}
	return t in ['def', 'class', 'elif', 'case', 'pub', 'fn', 'func', 'struct', 'enum', 'const',
		'let', 'var', 'interface', 'VALUES', 'match', 'switch']
}

fn classify_code_flat_header_tok(t string) u8 {
	if t.starts_with('[[') {
		return u8(1)
	}
	if t == '-' || t.starts_with('- ') {
		return u8(2)
	}
	if t == 'case' || t.starts_with('case ') {
		return u8(3)
	}
	if t == 'def' || t.starts_with('def ') || t == 'async' {
		return u8(4)
	}
	if t == 'class' || t.starts_with('class ') {
		return u8(5)
	}
	if t == 'elif' || t.starts_with('elif ') {
		return u8(6)
	}
	if t.len >= 2 && t[0] == `@` {
		return u8(7)
	}
	if t.starts_with('#[') {
		return u8(8)
	}
	if t == 'pub' || t.starts_with('pub ') || t == 'fn' || t.starts_with('fn ') || t == 'func'
		|| t.starts_with('func ') {
		return u8(9)
	}
	return u8(0)
}

fn code_line_indent(line []u32, dmap &DigitVocabMap) (int, bool) {
	mut end := line.len
	if end > 0 && (line[end - 1] == dmap.newline_tok || dmap.code_vocab.is_pure_nl[line[end - 1]]) {
		end--
	}
	mut w := 0
	mut p := 0
	for p < end && dmap.code_vocab.is_pure_ws[line[p]] {
		w += dmap.code_vocab.ws_width[line[p]]
		p++
	}
	if p >= end {
		return w, true
	}
	w += dmap.code_vocab.tok_lead_ws[line[p]]
	return w, false
}

fn code_line_first_nonws(line []u32, dmap &DigitVocabMap) (u32, bool) {
	mut end := line.len
	if end > 0 && (line[end - 1] == dmap.newline_tok || dmap.code_vocab.is_pure_nl[line[end - 1]]) {
		end--
	}
	mut p := 0
	for p < end && dmap.code_vocab.is_pure_ws[line[p]] {
		p++
	}
	if p >= end {
		return u32(0), false
	}
	return line[p], true
}

fn code_line_close_kind(line []u32, dmap &DigitVocabMap) (u8, int) {
	indent, is_blank := code_line_indent(line, dmap)
	if is_blank {
		return u8(0), indent
	}
	mut end := line.len
	if end > 0 && (line[end - 1] == dmap.newline_tok || dmap.code_vocab.is_pure_nl[line[end - 1]]) {
		end--
	}
	mut nonws := []u32{cap: 4}
	for i := 0; i < end; i++ {
		if dmap.code_vocab.is_pure_ws[line[i]] {
			continue
		}
		nonws << line[i]
		if nonws.len > 3 {
			return u8(0), indent
		}
	}
	if nonws.len == 1 {
		k0 := dmap.code_vocab.close_tok_kind[nonws[0]]
		if k0 >= 1 && k0 <= 10 {
			return k0, indent
		}
	} else if nonws.len == 2 {
		k0 := dmap.code_vocab.close_tok_kind[nonws[0]]
		k1 := dmap.code_vocab.close_tok_kind[nonws[1]]
		if k0 == 1 && k1 == 20 {
			return u8(2), indent
		}
		if k0 == 1 && k1 == 21 {
			return u8(3), indent
		}
		if k0 == 8 && k1 == 20 {
			return u8(4), indent
		}
		if k0 == 9 && k1 == 21 {
			return u8(5), indent
		}
		if k0 == 9 && k1 == 20 {
			return u8(6), indent
		}
		if k0 == 22 && k1 == 23 {
			return u8(7), indent
		}
		if k0 == 24 && k1 == 21 {
			return u8(10), indent
		}
	}
	return u8(0), indent
}

fn block_has_code_anchor(block []u32, dmap &DigitVocabMap) bool {
	mut strong := 0
	mut commas := 0
	mut digits := 0
	for tok in block {
		if dmap.code_vocab.is_strong_anch[tok] {
			strong++
		}
		if dmap.code_vocab.is_comma_or_tab[tok] {
			commas++
		}
		if tok in dmap.tok_to_digit || tok in dmap.tok_to_int {
			digits++
		}
	}
	return strong >= 1 || (commas >= 2 && digits >= 1)
}

fn decompose_code_block(block []u32, dmap &DigitVocabMap) CodeDecompBlock {
	mut skel := []u32{cap: block.len}
	mut raw_starts := []int{cap: block.len}
	mut raw_ends := []int{cap: block.len}
	mut vals := []i64{}
	mut widths := []int{}
	mut zpad := []bool{}
	mut float_vals := []i64{}
	mut float_fracs := []int{}
	mut hex_runs := [][]u32{}
	mut i := 0
	for i < block.len {
		tid := block[i]
		if (dmap.has_hash && tid == dmap.hash_tok) || dmap.code_vocab.ends_with_hash[tid] {
			skel << tid
			raw_starts << i
			raw_ends << i + 1
			i++
			h_start := i
			mut hrun := []u32{}
			for i < block.len && hrun.len < 6 {
				if dmap.is_hex_tok[block[i]] {
					hrun << block[i]
					i++
				} else {
					break
				}
			}
			if hrun.len > 0 {
				skel << tpl_hex_sentinel
				raw_starts << h_start
				raw_ends << i
				hex_runs << hrun
			}
			continue
		}
		mut neg := false
		mut dig_start := i
		if dmap.has_minus && tid == dmap.minus_tok && i + 1 < block.len
			&& block[i + 1] in dmap.tok_to_digit {
			prev_is_num := skel.len > 0
				&& (skel[skel.len - 1] == tpl_slot_sentinel || skel[skel.len - 1] == tpl_float_sentinel
					|| skel[skel.len - 1] in dmap.tok_to_digit)
			if !prev_is_num {
				neg = true
				dig_start = i + 1
			}
		}
		if dig_start < block.len && block[dig_start] in dmap.tok_to_digit {
			tok_start := i
			mut j := dig_start
			mut v := i64(0)
			mut n_dig := 0
			first_dig := dmap.tok_to_digit[block[dig_start]] or { 0 }
			for j < block.len && n_dig < tpl_max_digits {
				d := dmap.tok_to_digit[block[j]] or { break }
				v = v * 10 + i64(d)
				j++
				n_dig++
			}
			if dmap.has_dot && j + 1 < block.len && block[j] == dmap.dot_tok
				&& block[j + 1] in dmap.tok_to_digit {
				mut fj := j + 1
				mut frac_d := 0
				for fj < block.len && frac_d < tpl_max_frac_digits && n_dig + frac_d < tpl_max_digits {
					fd := dmap.tok_to_digit[block[fj]] or { break }
					v = v * 10 + i64(fd)
					fj++
					frac_d++
				}
				if frac_d > 0 {
					if neg {
						v = -v
					}
					skel << tpl_float_sentinel
					raw_starts << tok_start
					raw_ends << fj
					float_vals << v
					float_fracs << frac_d
					i = fj
					continue
				}
			}
			if neg {
				v = -v
			}
			skel << tpl_slot_sentinel
			raw_starts << tok_start
			raw_ends << j
			vals << v
			widths << n_dig
			zpad << (!neg && n_dig > 1 && first_dig == 0)
			i = j
			continue
		}
		skel << tid
		raw_starts << i
		raw_ends << i + 1
		i++
	}
	return CodeDecompBlock{
		parsed:     ParsedTemplateBlock{
			skeleton:    skel
			vals:        vals
			widths:      widths
			zpad:        zpad
			float_vals:  float_vals
			float_fracs: float_fracs
			hex_runs:    hex_runs
		}
		raw:        block
		raw_starts: raw_starts
		raw_ends:   raw_ends
	}
}

fn align_code_skeletons(s0 []u32, s1 []u32, dmap &DigitVocabMap, is_inline bool) ([][]u32, bool) {
	if s0.len < 4 || s1.len < 4 {
		return [][]u32{}, false
	}
	mut segments := [][]u32{}
	mut i0, mut i1, mut matched_toks := 0, 0, 0
	for {
		mut seg := []u32{}
		for i0 < s0.len && i1 < s1.len && s0[i0] == s1[i1] {
			seg << s0[i0]
			i0++
			i1++
		}
		segments << seg
		matched_toks += seg.len
		if i0 == s0.len && i1 == s1.len {
			break
		}
		if (segments.len == 1 && seg.len < 2) || segments.len > code_max_wild_slots {
			return [][]u32{}, false
		}
		mut found := false
		mut best_d0, mut best_d1 := 0, 0
		for total_d := 1; total_d <= code_max_wild_span * 2 && !found; total_d++ {
			for d0 := 0; d0 <= total_d && d0 <= code_max_wild_span; d0++ {
				d1 := total_d - d0
				p0 := i0 + d0
				p1 := i1 + d1
				if d1 > code_max_wild_span || p0 >= s0.len || p1 >= s1.len || s0[p0] != s1[p1] {
					continue
				}
				if (p0 + 1 < s0.len && p1 + 1 < s1.len && s0[p0 + 1] == s1[p1 + 1])
					|| (p0 + 1 == s0.len && p1 + 1 == s1.len)
					|| dmap.code_vocab.is_strong_anch[s0[p0]]
					|| dmap.code_vocab.is_comma_or_tab[s0[p0]] {
					best_d0, best_d1, found = d0, d1, true
					break
				}
			}
		}
		if !found {
			return [][]u32{}, false
		}
		i0 += best_d0
		i1 += best_d1
	}
	max_len := if s0.len > s1.len { s0.len } else { s1.len }
	min_matched := if is_inline { 3 } else { 4 }
	if segments.len < 2 || segments[0].len < 2 || segments[segments.len - 1].len < 1
		|| matched_toks < min_matched || matched_toks * 2 < max_len {
		return [][]u32{}, false
	}
	return segments, true
}

fn match_code_block_to_segments(blk CodeDecompBlock, segments [][]u32) (CodeMatchedBlock, bool) {
	skel := blk.parsed.skeleton
	if segments.len < 1 || skel.len < segments[0].len || skel[..segments[0].len] != segments[0] {
		return CodeMatchedBlock{}, false
	}
	mut pos, mut v_idx, mut f_idx, mut h_idx := 0, 0, 0, 0
	mut slots := WildcardBlockSlots{}
	mut gaps := [][]u32{cap: segments.len - 1}
	for m, seg in segments {
		if m > 0 {
			mut next_p := -1
			lim := if pos + code_max_wild_span < skel.len { pos + code_max_wild_span } else { skel.len }
			if m == segments.len - 1 {
				cand := skel.len - seg.len
				if cand >= pos && cand <= lim && skel[cand..] == seg {
					next_p = cand
				}
			} else {
				for p := pos; p <= lim && p + seg.len <= skel.len; p++ {
					if skel[p..p + seg.len] == seg {
						next_p = p
						break
					}
				}
			}
			if next_p < 0 {
				return CodeMatchedBlock{}, false
			}
			if next_p > pos {
				r_lo := blk.raw_starts[pos]
				r_hi := blk.raw_ends[next_p - 1]
				gaps << blk.raw[r_lo..r_hi].clone()
			} else {
				gaps << []u32{}
			}
			for k := pos; k < next_p; k++ {
				if skel[k] == tpl_slot_sentinel {
					v_idx++
				} else if skel[k] == tpl_float_sentinel {
					f_idx++
				} else if skel[k] == tpl_hex_sentinel {
					h_idx++
				}
			}
			pos = next_p
		}
		max_block_slots := 1024
		for tok in seg {
			if tok == tpl_slot_sentinel {
				if v_idx >= blk.parsed.vals.len || slots.vals.len >= max_block_slots
					|| slots.widths.len >= max_block_slots || slots.zpad.len >= max_block_slots {
					return CodeMatchedBlock{}, false
				}
				slots.vals << blk.parsed.vals[v_idx]
				slots.widths << blk.parsed.widths[v_idx]
				slots.zpad << blk.parsed.zpad[v_idx]
				v_idx++
			} else if tok == tpl_float_sentinel {
				if f_idx >= blk.parsed.float_vals.len || slots.float_vals.len >= max_block_slots
					|| slots.float_fracs.len >= max_block_slots {
					return CodeMatchedBlock{}, false
				}
				slots.float_vals << blk.parsed.float_vals[f_idx]
				slots.float_fracs << blk.parsed.float_fracs[f_idx]
				f_idx++
			} else if tok == tpl_hex_sentinel {
				if h_idx >= blk.parsed.hex_runs.len || slots.hex_runs.len >= max_block_slots {
					return CodeMatchedBlock{}, false
				}
				slots.hex_runs << blk.parsed.hex_runs[h_idx]
				h_idx++
			}
		}
		pos += seg.len
	}
	if pos != skel.len {
		return CodeMatchedBlock{}, false
	}
	return CodeMatchedBlock{
		slots: slots
		gaps:  gaps
	}, true
}

// evaluate_code_det_short handles 2-block deterministic code patterns whose skeleton is
// shorter than evaluate_period's 10-token k==2 threshold (e.g. compact Python def or SQL rows).
fn evaluate_code_det_short(blocks [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool, period_lines int) TemplateProposal {
	if blocks.len < 2 {
		return TemplateProposal{}
	}
	last_blk := decompose_template_block(blocks[blocks.len - 1], dmap)
	if last_blk.skeleton.len < 4 || last_blk.vals.len + last_blk.float_vals.len < 1 {
		return TemplateProposal{}
	}
	prev_blk := decompose_template_block(blocks[blocks.len - 2], dmap)
	if !skeletons_match_ws_tolerant(prev_blk.skeleton, last_blk.skeleton, dmap)
		|| prev_blk.vals.len != last_blk.vals.len
		|| prev_blk.float_vals.len != last_blk.float_vals.len
		|| prev_blk.hex_runs.len != last_blk.hex_runs.len {
		return TemplateProposal{}
	}
	if blocks.len >= 3 {
		prev2_blk := decompose_template_block(blocks[blocks.len - 3], dmap)
		if skeletons_match_ws_tolerant(prev2_blk.skeleton, last_blk.skeleton, dmap)
			&& prev2_blk.vals.len == last_blk.vals.len
			&& prev2_blk.float_vals.len == last_blk.float_vals.len
			&& prev2_blk.hex_runs.len == last_blk.hex_runs.len {
			return TemplateProposal{}
		}
	}
	n_slots := last_blk.vals.len
	mut slot_preds := [][]i64{len: n_slots}
	mut has_nc := false
	for s in 0 .. n_slots {
		pv, ok, nc := predict_series_i64([prev_blk.vals[s], last_blk.vals[s]], tpl_max_future_periods, 1000)
		if !ok {
			return TemplateProposal{}
		}
		slot_preds[s] = pv
		has_nc = has_nc || nc
	}
	n_floats := last_blk.float_vals.len
	mut float_preds := [][]i64{len: n_floats}
	mut float_fracs := []int{len: n_floats}
	for fs in 0 .. n_floats {
		max_fd := if prev_blk.float_fracs[fs] > last_blk.float_fracs[fs] {
			prev_blk.float_fracs[fs]
		} else {
			last_blk.float_fracs[fs]
		}
		float_fracs[fs] = max_fd
		v0 := prev_blk.float_vals[fs] * pow10_i64(max_fd - prev_blk.float_fracs[fs])
		v1 := last_blk.float_vals[fs] * pow10_i64(max_fd - last_blk.float_fracs[fs])
		pv, ok, nc := predict_series_i64([v0, v1], tpl_max_future_periods, i64(1000) * pow10_i64(max_fd))
		if !ok {
			return TemplateProposal{}
		}
		float_preds[fs] = pv
		has_nc = has_nc || nc
	}
	for h in 0 .. last_blk.hex_runs.len {
		if prev_blk.hex_runs[h] != last_blk.hex_runs[h] {
			return TemplateProposal{}
		}
	}
	if !has_nc {
		return TemplateProposal{}
	}
	target_len := eff_cap + cur_partial.len
	mut out := []u32{cap: target_len + 32}
	for fi in 0 .. tpl_max_future_periods {
		mut s_idx, mut f_idx, mut h_idx := 0, 0, 0
		mut stopped := false
		for tok in last_blk.skeleton {
			if tok == tpl_slot_sentinel {
				if !encode_int_to_digit_tokens(slot_preds[s_idx][fi], last_blk.widths[s_idx],
					last_blk.zpad[s_idx], dmap, mut out) {
					stopped = true
					break
				}
				s_idx++
			} else if tok == tpl_float_sentinel {
				if !encode_fixed_point_to_digit_tokens(float_preds[f_idx][fi], float_fracs[f_idx],
					dmap, mut out) {
					stopped = true
					break
				}
				f_idx++
			} else if tok == tpl_hex_sentinel {
				out << last_blk.hex_runs[h_idx]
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
		if out.len <= cur_partial.len || out[..cur_partial.len] != cur_partial {
			return TemplateProposal{}
		}
		out = out[cur_partial.len..].clone()
	}
	if out.len > eff_cap {
		out = out[..eff_cap].clone()
	}
	min_out := if is_inline { 4 } else { 6 }
	if out.len < min_out {
		return TemplateProposal{}
	}
	return TemplateProposal{
		draft:             out
		matched_periods:   2
		slot_count:        n_slots + n_floats
		period_len:        period_lines
		has_nonconst_slot: true
		source:            'template'
	}
}

// evaluate_code_cycle_wildcard aligns repeating code blocks with varying gaps, detects
// cycling string/enum/boolean palettes across gaps, and either extrapolates multiple full
// future blocks (when all gaps cycle) or stops cleanly before unpredictable wildcards and
// bridges across completed wildcards.
fn evaluate_code_cycle_wildcard(blocks [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool, period_lines int) TemplateProposal {
	if blocks.len < 2 {
		return TemplateProposal{}
	}
	blk1 := decompose_code_block(blocks[blocks.len - 1], dmap)
	blk0 := decompose_code_block(blocks[blocks.len - 2], dmap)
	mut segments := [][]u32{}
	mut ws_single := false
	same_slot_shape := blk0.parsed.vals.len == blk1.parsed.vals.len
		&& blk0.parsed.float_vals.len == blk1.parsed.float_vals.len
		&& blk0.parsed.hex_runs.len == blk1.parsed.hex_runs.len
	if same_slot_shape && skeletons_match_ws_tolerant(blk0.parsed.skeleton, blk1.parsed.skeleton, dmap) {
		n_var := blk1.parsed.vals.len + blk1.parsed.float_vals.len + blk1.parsed.hex_runs.len
		if blk1.parsed.skeleton.len < 4 || n_var < 1 {
			return TemplateProposal{}
		}
		segments = [blk1.parsed.skeleton]
		ws_single = blk0.parsed.skeleton != blk1.parsed.skeleton
	} else {
		mut aligned := false
		segments, aligned = align_code_skeletons(blk0.parsed.skeleton, blk1.parsed.skeleton, dmap, is_inline)
		if !aligned {
			return TemplateProposal{}
		}
	}
	match_blk := fn [segments, ws_single, blk1, dmap] (b CodeDecompBlock) (CodeMatchedBlock, bool) {
		if ws_single {
			if b.parsed.vals.len == blk1.parsed.vals.len
				&& b.parsed.float_vals.len == blk1.parsed.float_vals.len
				&& b.parsed.hex_runs.len == blk1.parsed.hex_runs.len
				&& skeletons_match_ws_tolerant(b.parsed.skeleton, blk1.parsed.skeleton, dmap) {
				return CodeMatchedBlock{
					slots: WildcardBlockSlots{
						vals:        b.parsed.vals
						widths:      b.parsed.widths
						zpad:        b.parsed.zpad
						float_vals:  b.parsed.float_vals
						float_fracs: b.parsed.float_fracs
						hex_runs:    b.parsed.hex_runs
					}
				}, true
			}
			return CodeMatchedBlock{}, false
		}
		return match_code_block_to_segments(b, segments)
	}
	m1, ok1 := match_blk(blk1)
	m0, ok0 := match_blk(blk0)
	if !ok1 || !ok0 {
		return TemplateProposal{}
	}
	k_lim := if blocks.len > 12 { 12 } else { blocks.len }
	mut rev_matched := [m1, m0]
	for b_i := 2; b_i < k_lim; b_i++ {
		blk := decompose_code_block(blocks[blocks.len - 1 - b_i], dmap)
		mb, ok := match_blk(blk)
		if !ok {
			break
		}
		rev_matched << mb
	}
	k := rev_matched.len
	mut chrono := []CodeMatchedBlock{cap: k}
	for ci := k - 1; ci >= 0; ci-- {
		chrono << rev_matched[ci]
	}
	sl1 := m1.slots
	n_slots := sl1.vals.len
	mut slot_preds := [][]i64{len: n_slots}
	mut slot_ok := []bool{len: n_slots}
	mut has_nonconst := false
	for s in 0 .. n_slots {
		mut s_vals := []i64{cap: k}
		for ci in 0 .. k {
			s_vals << chrono[ci].slots.vals[s]
		}
		mut p_vals, mut ok, mut nc := predict_series_i64(s_vals, tpl_max_future_periods, 1000)
		if !ok && s_vals.len >= 4 {
			for trim := 1; s_vals.len - trim >= 3; trim++ {
				pr := predict_poly_progression(s_vals[trim..], tpl_max_future_periods)
				if pr.detected && pr.degree <= 1 {
					p_vals, ok, nc = pr.predictions, true, pr.degree > 0
					break
				}
			}
		}
		if ok {
			slot_preds[s], slot_ok[s] = p_vals, true
			if nc {
				has_nonconst = true
			}
		}
	}
	n_floats := sl1.float_vals.len
	mut float_preds := [][]i64{len: n_floats}
	mut float_fracs := []int{len: n_floats}
	mut float_ok := []bool{len: n_floats}
	for fs in 0 .. n_floats {
		mut max_fd := 1
		for ci in 0 .. k {
			if chrono[ci].slots.float_fracs[fs] > max_fd {
				max_fd = chrono[ci].slots.float_fracs[fs]
			}
		}
		float_fracs[fs] = max_fd
		mut f_vals := []i64{cap: k}
		for ci in 0 .. k {
			f_vals << chrono[ci].slots.float_vals[fs] * pow10_i64(max_fd - chrono[ci].slots.float_fracs[fs])
		}
		mut p_vals, mut ok, mut nc := predict_series_i64(f_vals, tpl_max_future_periods, i64(1000) * pow10_i64(max_fd))
		if !ok && f_vals.len >= 4 {
			for trim := 1; f_vals.len - trim >= 3; trim++ {
				pr := predict_poly_progression(f_vals[trim..], tpl_max_future_periods)
				if pr.detected && pr.degree <= 1 {
					p_vals, ok, nc = pr.predictions, true, pr.degree > 0
					break
				}
			}
		}
		if ok {
			float_preds[fs], float_ok[fs] = p_vals, true
			if nc {
				has_nonconst = true
			}
		}
	}
	n_hex := sl1.hex_runs.len
	mut hex_ok := []bool{len: n_hex}
	mut hex_cycle := []int{len: n_hex, init: 1}
	for h in 0 .. n_hex {
		mut is_const := true
		for ci in 1 .. k {
			if chrono[ci].slots.hex_runs[h] != chrono[0].slots.hex_runs[h] {
				is_const = false
				break
			}
		}
		if is_const {
			hex_ok[h] = true
			continue
		}
		mut h_seqs := [][]u32{cap: k}
		for ci in 0 .. k {
			h_seqs << chrono[ci].slots.hex_runs[h]
		}
		pc := detect_suffix_cycle_period(h_seqs, [2, 3, 4], false)
		if pc > 0 {
			hex_ok[h], hex_cycle[h], has_nonconst = true, pc, true
		}
	}
	n_gaps := segments.len - 1
	mut gap_ok := []bool{len: n_gaps}
	mut gap_cycle := []int{len: n_gaps}
	for g in 0 .. n_gaps {
		mut g_seqs := [][]u32{cap: k}
		for ci in 0 .. k {
			g_seqs << chrono[ci].gaps[g]
		}
		pc := detect_suffix_cycle_period(g_seqs, [2, 3, 4], true)
		if pc > 0 {
			gap_ok[g], gap_cycle[g], has_nonconst = true, pc, true
		}
	}
	mut all_ok := true
	for ok in slot_ok {
		all_ok = all_ok && ok
	}
	for ok in float_ok {
		all_ok = all_ok && ok
	}
	for ok in hex_ok {
		all_ok = all_ok && ok
	}
	for ok in gap_ok {
		all_ok = all_ok && ok
	}

	if all_ok {
		if segments.len == 1 && n_hex == 0 {
			return TemplateProposal{}
		}
		target_len := eff_cap + cur_partial.len
		mut out := []u32{cap: target_len + 32}
		for fi in 0 .. tpl_max_future_periods {
			mut si, mut fi_idx, mut hi := 0, 0, 0
			mut stopped := false
			for m, seg in segments {
				for tok in seg {
					if tok == tpl_slot_sentinel {
						if !encode_int_to_digit_tokens(slot_preds[si][fi], sl1.widths[si],
							sl1.zpad[si], dmap, mut out) {
							stopped = true
							break
						}
						si++
					} else if tok == tpl_float_sentinel {
						if !encode_fixed_point_to_digit_tokens(float_preds[fi_idx][fi],
							float_fracs[fi_idx], dmap, mut out) {
							stopped = true
							break
						}
						fi_idx++
					} else if tok == tpl_hex_sentinel {
						hpc := hex_cycle[hi]
						out << chrono[k - hpc + (fi % hpc)].slots.hex_runs[hi]
						hi++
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
				if m < n_gaps {
					gpc := gap_cycle[m]
					out << chrono[k - gpc + (fi % gpc)].gaps[m]
					if out.len >= target_len {
						break
					}
				}
			}
			if stopped || out.len >= target_len {
				break
			}
		}
		if cur_partial.len > 0 {
			if out.len <= cur_partial.len || out[..cur_partial.len] != cur_partial {
				return TemplateProposal{}
			}
			out = out[cur_partial.len..].clone()
		}
		if out.len > eff_cap {
			out = out[..eff_cap].clone()
		}
		min_out := if is_inline { 4 } else { 6 }
		if out.len < min_out {
			return TemplateProposal{}
		}
		return TemplateProposal{
			draft:             out
			matched_periods:   k
			slot_count:        n_slots + n_floats + n_gaps
			period_len:        period_lines
			has_nonconst_slot: has_nonconst
			source:            'template'
		}
	}

	// Partial/wildcard mode: fuse predictable cycling gaps into contiguous deterministic runs,
	// stop cleanly before unpredictable wildcards, and bridge across completed wildcards.
	render_runs := fn [segments, sl1, slot_ok, slot_preds, float_ok, float_preds, float_fracs, hex_ok, hex_cycle, gap_ok, gap_cycle, chrono, k, n_gaps, dmap] (fi int) ([][]u32, []bool) {
		mut runs := [][]u32{}
		mut rcomplete := []bool{}
		mut cur_buf := []u32{}
		mut cur_ok := true
		mut si, mut fi_idx, mut hi := 0, 0, 0
		for m, seg in segments {
			for tok in seg {
				if tok == tpl_slot_sentinel {
					if !slot_ok[si] {
						runs << cur_buf.clone()
						rcomplete << cur_ok
						cur_buf = []u32{}
						cur_ok = true
						si++
						continue
					}
					if !encode_int_to_digit_tokens(slot_preds[si][fi], sl1.widths[si],
						sl1.zpad[si], dmap, mut cur_buf) {
						cur_ok = false
						break
					}
					si++
				} else if tok == tpl_float_sentinel {
					if !float_ok[fi_idx] {
						runs << cur_buf.clone()
						rcomplete << cur_ok
						cur_buf = []u32{}
						cur_ok = true
						fi_idx++
						continue
					}
					if !encode_fixed_point_to_digit_tokens(float_preds[fi_idx][fi],
						float_fracs[fi_idx], dmap, mut cur_buf) {
						cur_ok = false
						break
					}
					fi_idx++
				} else if tok == tpl_hex_sentinel {
					if !hex_ok[hi] {
						runs << cur_buf.clone()
						rcomplete << cur_ok
						cur_buf = []u32{}
						cur_ok = true
						hi++
						continue
					}
					hpc := hex_cycle[hi]
					cur_buf << chrono[k - hpc + (fi % hpc)].slots.hex_runs[hi]
					hi++
				} else {
					cur_buf << tok
				}
			}
			if m < n_gaps {
				if cur_ok && gap_ok[m] {
					gpc := gap_cycle[m]
					cur_buf << chrono[k - gpc + (fi % gpc)].gaps[m]
				} else {
					runs << cur_buf.clone()
					rcomplete << cur_ok
					cur_buf = []u32{}
					cur_ok = true
				}
			}
		}
		runs << cur_buf
		rcomplete << cur_ok
		return runs, rcomplete
	}
	runs, rcomplete := render_runs(0)
	next_runs, _ := render_runs(1)
	next_run0 := next_runs[0]

	mut out := []u32{}
	if cur_partial.len == 0 {
		out = runs[0].clone()
	} else if cur_partial.len < runs[0].len && runs[0][..cur_partial.len] == cur_partial {
		out = runs[0][cur_partial.len..].clone()
	} else if rcomplete[0] && cur_partial.len >= runs[0].len
		&& cur_partial[..runs[0].len] == runs[0] {
		mut pos := runs[0].len
		for m := 1; m < runs.len; m++ {
			bseg := runs[m]
			if bseg.len == 0 {
				break
			}
			lim := if pos + code_max_wild_span < cur_partial.len {
				pos + code_max_wild_span
			} else {
				cur_partial.len
			}
			mut matched_full := false
			for p := pos + 1; p <= lim; p++ {
				if p + bseg.len <= cur_partial.len && cur_partial[p..p + bseg.len] == bseg {
					pos = p + bseg.len
					matched_full = true
					if m == runs.len - 1 && pos == cur_partial.len {
						out = next_run0.clone()
					}
					break
				}
				rem_cur := cur_partial.len - p
				if rem_cur > 0 && rem_cur < bseg.len && bseg[..rem_cur] == cur_partial[p..] {
					out = bseg[rem_cur..].clone()
					if m == runs.len - 1 && rcomplete[m] {
						out << next_run0
					}
					break
				}
			}
			if out.len > 0 || !matched_full || !rcomplete[m] {
				break
			}
		}
	}
	if out.len > eff_cap {
		out = out[..eff_cap].clone()
	}
	if out.len < 4 {
		return TemplateProposal{}
	}
	return TemplateProposal{
		draft:             out
		matched_periods:   k
		slot_count:        n_slots + n_floats
		period_len:        period_lines
		has_nonconst_slot: has_nonconst
		source:            'wildcard'
	}
}

fn evaluate_code_blocks_seq(blocks [][]u32, blk_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool, period_lines int) TemplateProposal {
	if blocks.len < 2 || !block_has_code_anchor(blocks[blocks.len - 1], dmap) {
		return TemplateProposal{}
	}
	min_out := if is_inline { 4 } else { 6 }
	if blocks.len >= tpl_grid_min_w + 2 {
		gp := evaluate_2d_grid_chunks(blocks, blk_partial, dmap, eff_cap, is_inline)
		if gp.draft.len >= min_out {
			return gp
		}
	}
	det, all_ok := evaluate_period(blocks, blk_partial, 1, dmap, eff_cap, is_inline)
	if all_ok && det.draft.len >= min_out {
		return TemplateProposal{
			draft:             det.draft
			matched_periods:   det.matched_periods
			slot_count:        det.slot_count
			period_len:        period_lines
			has_nonconst_slot: det.has_nonconst_slot
			source:            det.source
		}
	}
	short_det := evaluate_code_det_short(blocks, blk_partial, dmap, eff_cap, is_inline, period_lines)
	if short_det.draft.len >= min_out {
		return short_det
	}
	cw := evaluate_code_cycle_wildcard(blocks, blk_partial, dmap, eff_cap, is_inline, period_lines)
	if cw.draft.len >= 4 {
		return cw
	}
	if det.draft.len >= min_out {
		return TemplateProposal{
			draft:             det.draft
			matched_periods:   det.matched_periods
			slot_count:        det.slot_count
			period_len:        period_lines
			has_nonconst_slot: det.has_nonconst_slot
			source:            det.source
		}
	}
	return TemplateProposal{}
}

// segment_code_closing_blocks groups trailing lines into repeating 2..16-line braced/delimited
// blocks segmented by matching-indentation closing delimiters (}, },, };, ],, );, ),, />, break;).
fn segment_code_closing_blocks(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap) ([][]u32, []u32, int) {
	if lines.len < code_ml_min_lines * 2 {
		return [][]u32{}, []u32{}, 0
	}
	mut last_close := -1
	mut tag := u8(0)
	mut close_indent := 0
	for i := lines.len - 1; i >= 0; i-- {
		k, ind := code_line_close_kind(lines[i], dmap)
		if k != 0 {
			last_close = i
			tag = k
			close_indent = ind
			break
		}
	}
	if last_close < code_ml_min_lines {
		return [][]u32{}, []u32{}, 0
	}
	mut close_idxs := []int{}
	for i := 0; i <= last_close; i++ {
		k, ind := code_line_close_kind(lines[i], dmap)
		if k == tag && ind == close_indent {
			close_idxs << i
		}
	}
	if close_idxs.len < 2 {
		return [][]u32{}, []u32{}, 0
	}
	c_last := close_idxs[close_idxs.len - 1]
	c_prev := close_idxs[close_idxs.len - 2]
	blk_lines := c_last - c_prev
	if blk_lines < code_ml_min_lines || blk_lines > code_ml_max_lines {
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
	_, sep_is_blank := code_line_indent(lines[c_prev + 1], dmap)
	mut blocks := [][]u32{}
	for ci := first_ci; ci < close_idxs.len; ci++ {
		end_idx := close_idxs[ci]
		start_idx := end_idx - blk_lines + 1
		if start_idx >= 0 {
			blocks << concat_lines(lines, start_idx, blk_lines)
		} else if start_idx == -1 && sep_is_blank {
			mut b := lines[c_prev + 1].clone()
			b << concat_lines(lines, 0, blk_lines - 1)
			blocks << b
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

fn build_blocks_from_header_idxs(lines [][]u32, cur_partial []u32, hdr_idxs []int, dmap &DigitVocabMap) ([][]u32, []u32, int) {
	if hdr_idxs.len < 2 {
		return [][]u32{}, []u32{}, 0
	}
	last_h := hdr_idxs[hdr_idxs.len - 1]
	prev_h := hdr_idxs[hdr_idxs.len - 2]
	blk_lines := last_h - prev_h
	if blk_lines < code_ml_min_lines || blk_lines > code_ml_max_lines {
		return [][]u32{}, []u32{}, 0
	}
	rem_lines := lines.len - last_h
	_, prev_end_blank := code_line_indent(lines[last_h - 1], dmap)

	// Case 1: trailing block is complete (exact line count or missing only trailing blank separator).
	if cur_partial.len == 0 && (rem_lines == blk_lines || (prev_end_blank && rem_lines == blk_lines - 1)) {
		mut first_hi := hdr_idxs.len - 2
		for first_hi > 0 && hdr_idxs[first_hi] - hdr_idxs[first_hi - 1] == blk_lines {
			first_hi--
		}
		mut blocks := [][]u32{}
		if prev_end_blank && rem_lines == blk_lines - 1 {
			blank := lines[last_h - 1]
			for hi := first_hi; hi < hdr_idxs.len; hi++ {
				st := hdr_idxs[hi]
				mut b := blank.clone()
				b << concat_lines(lines, st, blk_lines - 1)
				blocks << b
			}
			return blocks, []u32{}, blk_lines
		}
		for hi := first_hi; hi < hdr_idxs.len; hi++ {
			blocks << concat_lines(lines, hdr_idxs[hi], blk_lines)
		}
		return blocks, []u32{}, blk_lines
	}

	// Case 2: trailing header starts a partial block in progress (requires >= 2 completed blocks before it).
	if hdr_idxs.len >= 3 && rem_lines < blk_lines {
		c_last := hdr_idxs[hdr_idxs.len - 2]
		c_prev := hdr_idxs[hdr_idxs.len - 3]
		if c_last - c_prev != blk_lines {
			return [][]u32{}, []u32{}, 0
		}
		mut first_hi := hdr_idxs.len - 3
		for first_hi > 0 && hdr_idxs[first_hi] - hdr_idxs[first_hi - 1] == blk_lines {
			first_hi--
		}
		mut blocks := [][]u32{}
		for hi := first_hi; hi < hdr_idxs.len - 1; hi++ {
			blocks << concat_lines(lines, hdr_idxs[hi], blk_lines)
		}
		mut blk_partial := concat_lines(lines, last_h, rem_lines)
		if cur_partial.len > 0 {
			blk_partial << cur_partial
		}
		return blocks, blk_partial, blk_lines
	}
	return [][]u32{}, []u32{}, 0
}

// segment_indent_scoped_blocks groups repeating indentation-scoped blocks (Python def/class/elif,
// YAML list items, Nim) and flat-header blocks (TOML [[items]], decorators, switch/case).
fn segment_indent_scoped_blocks(lines [][]u32, cur_partial []u32, dmap &DigitVocabMap) ([][]u32, []u32, int) {
	if lines.len < code_ml_min_lines * 2 {
		return [][]u32{}, []u32{}, 0
	}
	mut indents := []int{len: lines.len}
	mut blanks := []bool{len: lines.len}
	for i, ln in lines {
		ind, bl := code_line_indent(ln, dmap)
		indents[i] = ind
		blanks[i] = bl
	}

	// Strategy A: strictly indented body (header line has indent h, next non-blank line has indent > h).
	mut tried_h := []int{}
	for i := lines.len - 1; i >= 0 && tried_h.len < 4; i-- {
		if blanks[i] {
			continue
		}
		mut next_nb := i + 1
		for next_nb < lines.len && blanks[next_nb] {
			next_nb++
		}
		if next_nb < lines.len && indents[next_nb] > indents[i] {
			h := indents[i]
			if h in tried_h {
				continue
			}
			tried_h << h
			mut hdr_idxs := []int{}
			for j := 0; j < lines.len; j++ {
				if blanks[j] || indents[j] != h {
					continue
				}
				mut nb := j + 1
				for nb < lines.len && blanks[nb] {
					nb++
				}
				if (nb < lines.len && indents[nb] > h) || j == lines.len - 1 {
					hdr_idxs << j
				}
			}
			blocks, blk_partial, blk_lines := build_blocks_from_header_idxs(lines, cur_partial, hdr_idxs, dmap)
			if blocks.len >= 2 {
				return blocks, blk_partial, blk_lines
			}
		}
	}

	// Strategy B: flat header marker lines (TOML [[items]], @decorator, case, - item).
	mut tried_hk := []u8{}
	for i := lines.len - 1; i >= 0 && tried_hk.len < 4; i-- {
		tok0, ok := code_line_first_nonws(lines[i], dmap)
		if !ok {
			continue
		}
		hk := dmap.code_vocab.flat_hdr_kind[tok0]
		if hk == 0 || hk in tried_hk {
			continue
		}
		tried_hk << hk
		h := indents[i]
		mut hdr_idxs := []int{}
		for j := 0; j < lines.len; j++ {
			if blanks[j] || indents[j] != h {
				continue
			}
			jt0, jok := code_line_first_nonws(lines[j], dmap)
			if jok && dmap.code_vocab.flat_hdr_kind[jt0] == hk {
				hdr_idxs << j
			}
		}
		blocks, blk_partial, blk_lines := build_blocks_from_header_idxs(lines, cur_partial, hdr_idxs, dmap)
		if blocks.len >= 2 {
			return blocks, blk_partial, blk_lines
		}
	}
	return [][]u32{}, []u32{}, 0
}

// segment_inline_code_blocks splits single-line repeating code blocks by 1- or 2-token
// closing delimiters (}, };, ], );, ),, break;, ;, }).
fn segment_inline_code_blocks(tokens []u32, dmap &DigitVocabMap, target_kind u8) ([][]u32, []u32) {
	win_start := if tokens.len > tpl_max_window { tokens.len - tpl_max_window } else { 0 }
	win := tokens[win_start..]
	mut chunks := [][]u32{}
	mut start := 0
	mut i := 0
	for i < win.len {
		mut matched_end := -1
		ik := dmap.code_vocab.inline_end_kind[win[i]]
		if ik == target_kind {
			matched_end = i + 1
		} else if i + 1 < win.len {
			k0 := dmap.code_vocab.close_tok_kind[win[i]]
			k1 := dmap.code_vocab.close_tok_kind[win[i + 1]]
			mut pair_k := u8(0)
			if k0 == 1 && k1 == 20 {
				pair_k = u8(2)
			} else if k0 == 1 && k1 == 21 {
				pair_k = u8(3)
			} else if k0 == 8 && k1 == 20 {
				pair_k = u8(4)
			} else if k0 == 9 && k1 == 21 {
				pair_k = u8(5)
			} else if k0 == 9 && k1 == 20 {
				pair_k = u8(6)
			} else if k0 == 24 && k1 == 21 {
				pair_k = u8(10)
			}
			if pair_k == target_kind {
				matched_end = i + 2
			}
		}
		if matched_end > 0 {
			chunks << win[start..matched_end]
			start = matched_end
			i = matched_end
		} else {
			i++
		}
	}
	cur_partial := if start < win.len { win[start..] } else { []u32{} }
	if chunks.len >= 2 && dmap.has_space && chunks[1].len >= 2 && chunks[1][0] == dmap.space_tok
		&& chunks[0].len >= 1 && chunks[0][0] != dmap.space_tok {
		if chunks[0][0] == chunks[1][1] {
			mut fixed0 := []u32{cap: chunks[0].len + 1}
			fixed0 << dmap.space_tok
			fixed0 << chunks[0]
			chunks[0] = fixed0
		} else if chunks[0].len >= 2 && chunks[0][1] == chunks[1][1] {
			mut fixed0 := []u32{cap: chunks[0].len}
			fixed0 << dmap.space_tok
			fixed0 << chunks[0][1..]
			chunks[0] = fixed0
		}
	}
	if chunks.len > tpl_max_lines {
		chunks = chunks[chunks.len - tpl_max_lines..]
	}
	return chunks, cur_partial
}

// evaluate_code_blocks is the unified entry point for structural & formatting code
// extrapolation across braced/delimited, indentation-scoped, and tabular/declarative families.
fn evaluate_code_blocks(tokens []u32, lines [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	if !dmap.code_vocab.ready {
		return TemplateProposal{}
	}
	// 1. Multi-line braced/delimited blocks (JSON, JS/TS, C/C++/C#, Java, Rust, V, Go, CSS, JSX).
	c_blocks, c_partial, c_lines := segment_code_closing_blocks(lines, cur_partial, dmap)
	if c_blocks.len >= 2 {
		prop := evaluate_code_blocks_seq(c_blocks, c_partial, dmap, eff_cap, false, c_lines)
		if prop.draft.len >= 4 {
			return prop
		}
	}

	// 2. Indentation-scoped & flat-header blocks (Python, YAML, TOML, Nim, switch/case).
	i_blocks, i_partial, i_lines := segment_indent_scoped_blocks(lines, cur_partial, dmap)
	if i_blocks.len >= 2 {
		prop := evaluate_code_blocks_seq(i_blocks, i_partial, dmap, eff_cap, false, i_lines)
		if prop.draft.len >= 4 {
			return prop
		}
	}

	// 3. Single-line / 2-line tabular & declarative rows (SQL, Protobuf, Markdown tables, C# props, TS/V/Rust arms).
	if lines.len >= 2 {
		row_prop := evaluate_code_blocks_seq(lines, cur_partial, dmap, eff_cap, false, 1)
		if row_prop.draft.len >= 4 {
			return row_prop
		}
	}

	// 4. Inline single-line delimited blocks (e.g. {"id": 1}, {"id": 2}, or SQL (1, 'a'), (2, 'b'), ).
	for tk in [u8(2), u8(3), u8(6), u8(5), u8(4), u8(10), u8(21), u8(1)] {
		chunks, partial := segment_inline_code_blocks(tokens, dmap, tk)
		if chunks.len >= 2 {
			ip := evaluate_code_blocks_seq(chunks, partial, dmap, eff_cap, true, 1)
			if ip.draft.len >= 4 {
				return ip
			}
		}
	}
	return TemplateProposal{}
}
