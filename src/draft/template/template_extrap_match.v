module template

struct WildcardBlockSlots {
mut:
	vals        []i64
	widths      []int
	zpad        []bool
	float_vals  []i64
	float_fracs []int
	hex_runs    [][]u32
}

// align_wildcard_skeletons aligns two non-identical decomposed block skeletons into
// deterministic structural segments separated by 1..tpl_max_wild_slots short varying slots.
fn align_wildcard_skeletons(s0 []u32, s1 []u32, is_inline bool) ([][]u32, bool) {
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
		if (segments.len == 1 && seg.len < 2) || segments.len > tpl_max_wild_slots {
			return [][]u32{}, false
		}
		mut found := false
		mut best_d0, mut best_d1 := 0, 0
		for total_d := 1; total_d <= tpl_max_wild_span * 2 && !found; total_d++ {
			for d0 := 0; d0 <= total_d && d0 <= tpl_max_wild_span; d0++ {
				d1 := total_d - d0
				p0 := i0 + d0
				p1 := i1 + d1
				if d1 > tpl_max_wild_span || p0 >= s0.len || p1 >= s1.len || s0[p0] != s1[p1] {
					continue
				}
				if (p0 + 1 < s0.len && p1 + 1 < s1.len && s0[p0 + 1] == s1[p1 + 1])
					|| (p0 + 1 == s0.len && p1 + 1 == s1.len) {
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
	min_matched := if is_inline { 3 } else { 5 }
	if segments.len < 2 || segments[0].len < 2 || segments[segments.len - 1].len < 1
		|| matched_toks < min_matched || matched_toks * 2 < max_len {
		return [][]u32{}, false
	}
	return segments, true
}

fn match_block_to_wildcard_segments(blk ParsedTemplateBlock, segments [][]u32) (WildcardBlockSlots, bool) {
	skel := blk.skeleton
	if segments.len < 2 || skel.len < segments[0].len || skel[..segments[0].len] != segments[0] {
		return WildcardBlockSlots{}, false
	}
	mut pos, mut v_idx, mut f_idx, mut h_idx := 0, 0, 0, 0
	mut out := WildcardBlockSlots{}
	for m, seg in segments {
		if m > 0 {
			mut next_p := -1
			lim := if pos + tpl_max_wild_span < skel.len {
				pos + tpl_max_wild_span
			} else {
				skel.len
			}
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
				return WildcardBlockSlots{}, false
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
		for tok in seg {
			if tok == tpl_slot_sentinel {
				if v_idx >= blk.vals.len {
					return WildcardBlockSlots{}, false
				}
				out.vals << blk.vals[v_idx]
				out.widths << blk.widths[v_idx]
				out.zpad << blk.zpad[v_idx]
				v_idx++
			} else if tok == tpl_float_sentinel {
				if f_idx >= blk.float_vals.len {
					return WildcardBlockSlots{}, false
				}
				out.float_vals << blk.float_vals[f_idx]
				out.float_fracs << blk.float_fracs[f_idx]
				f_idx++
			} else if tok == tpl_hex_sentinel {
				if h_idx >= blk.hex_runs.len {
					return WildcardBlockSlots{}, false
				}
				out.hex_runs << blk.hex_runs[h_idx]
				h_idx++
			}
		}
		pos += seg.len
	}
	if pos != skel.len {
		return WildcardBlockSlots{}, false
	}
	return out, true
}

fn predict_series_i64(vals []i64, count int, max_step i64) ([]i64, bool, bool) {
	pr := predict_poly_progression(vals, count)
	if pr.detected {
		return pr.predictions, true, pr.degree > 0
	}
	if vals.len == 2 {
		step := vals[1] - vals[0]
		if step >= -max_step && step <= max_step {
			mut preds := []i64{cap: count}
			mut cur := vals[1]
			for _ in 0 .. count {
				cur += step
				preds << cur
			}
			return preds, true, step != 0
		}
	}
	return []i64{}, false, false
}

fn evaluate_wildcard_period(lines [][]u32, cur_partial []u32, period int, dmap &DigitVocabMap, eff_cap int, is_inline bool) (TemplateProposal, bool) {
	max_k := lines.len / period
	if max_k < 2 {
		return TemplateProposal{}, false
	}
	k_lim := if max_k > 8 { 8 } else { max_k }
	blk1 := decompose_template_block(concat_lines(lines, lines.len - period, period), dmap)
	blk0 := decompose_template_block(concat_lines(lines, lines.len - 2 * period, period), dmap)
	if blk0.skeleton == blk1.skeleton {
		return TemplateProposal{}, false
	}
	segments, aligned := align_wildcard_skeletons(blk0.skeleton, blk1.skeleton, is_inline)
	if !aligned {
		return TemplateProposal{}, false
	}
	sl1, ok1 := match_block_to_wildcard_segments(blk1, segments)
	sl0, ok0 := match_block_to_wildcard_segments(blk0, segments)
	if !ok1 || !ok0 {
		return TemplateProposal{}, false
	}
	mut matched_slots := [sl1, sl0]
	for b_i := 2; b_i < k_lim; b_i++ {
		blk := decompose_template_block(concat_lines(lines, lines.len - (b_i + 1) * period, period), dmap)
		sl, ok := match_block_to_wildcard_segments(blk, segments)
		if !ok {
			break
		}
		matched_slots << sl
	}
	k := matched_slots.len
	mut chrono := []WildcardBlockSlots{cap: k}
	for ci := k - 1; ci >= 0; ci-- {
		chrono << matched_slots[ci]
	}
	n_slots := sl1.vals.len
	mut slot_preds := [][]i64{len: n_slots}
	mut slot_ok := []bool{len: n_slots}
	mut has_nonconst := false
	for s in 0 .. n_slots {
		mut s_vals := []i64{cap: k}
		for ci in 0 .. k {
			s_vals << chrono[ci].vals[s]
		}
		p_vals, ok, nc := predict_series_i64(s_vals, 2, 1000)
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
			if chrono[ci].float_fracs[fs] > max_fd {
				max_fd = chrono[ci].float_fracs[fs]
			}
		}
		float_fracs[fs] = max_fd
		mut f_vals := []i64{cap: k}
		for ci in 0 .. k {
			f_vals << chrono[ci].float_vals[fs] * pow10_i64(max_fd - chrono[ci].float_fracs[fs])
		}
		p_vals, ok, nc := predict_series_i64(f_vals, 2, i64(1000) * pow10_i64(max_fd))
		if ok {
			float_preds[fs], float_ok[fs] = p_vals, true
			if nc {
				has_nonconst = true
			}
		}
	}
	n_hex := sl1.hex_runs.len
	mut hex_ok := []bool{len: n_hex}
	for h in 0 .. n_hex {
		mut is_const := true
		for ci in 1 .. k {
			if chrono[ci].hex_runs[h] != chrono[0].hex_runs[h] {
				is_const = false
				break
			}
		}
		hex_ok[h] = is_const
	}
	render_segments := fn [segments, sl1, slot_ok, slot_preds, float_ok, float_preds, float_fracs, hex_ok, chrono, dmap] (fi int) ([][]u32, []bool) {
		mut rsegs := [][]u32{len: segments.len}
		mut rcomplete := []bool{len: segments.len}
		mut si, mut fi_idx, mut hi := 0, 0, 0
		for m, seg in segments {
			mut buf := []u32{cap: seg.len + 8}
			mut ok := true
			for tok in seg {
				if tok == tpl_slot_sentinel {
					if !slot_ok[si] || !encode_int_to_digit_tokens(slot_preds[si][fi], sl1.widths[si],
						sl1.zpad[si], dmap, mut buf) {
						ok = false
						break
					}
					si++
				} else if tok == tpl_float_sentinel {
					if !float_ok[fi_idx] || !encode_fixed_point_to_digit_tokens(float_preds[fi_idx][fi],
						float_fracs[fi_idx], dmap, mut buf) {
						ok = false
						break
					}
					fi_idx++
				} else if tok == tpl_hex_sentinel {
					if !hex_ok[hi] {
						ok = false
						break
					}
					buf << chrono[0].hex_runs[hi]
					hi++
				} else {
					buf << tok
				}
			}
			rsegs[m], rcomplete[m] = buf, ok
		}
		return rsegs, rcomplete
	}
	rsegs, rcomplete := render_segments(0)
	next_rsegs, _ := render_segments(1)
	next_seg0 := next_rsegs[0]

	mut out := []u32{}
	if cur_partial.len == 0 {
		out = rsegs[0].clone()
	} else if cur_partial.len < rsegs[0].len && rsegs[0][..cur_partial.len] == cur_partial {
		out = rsegs[0][cur_partial.len..].clone()
	} else if rcomplete[0] && cur_partial.len >= rsegs[0].len
		&& cur_partial[..rsegs[0].len] == rsegs[0] {
		mut pos := rsegs[0].len
		for m := 1; m < rsegs.len; m++ {
			bseg := rsegs[m]
			if bseg.len == 0 {
				break
			}
			lim := if pos + tpl_max_wild_span < cur_partial.len {
				pos + tpl_max_wild_span
			} else {
				cur_partial.len
			}
			mut matched_full := false
			for p := pos + 1; p <= lim; p++ {
				if p + bseg.len <= cur_partial.len && cur_partial[p..p + bseg.len] == bseg {
					pos = p + bseg.len
					matched_full = true
					if m == rsegs.len - 1 && pos == cur_partial.len {
						out = next_seg0.clone()
					}
					break
				}
				rem_cur := cur_partial.len - p
				if rem_cur > 0 && rem_cur < bseg.len && bseg[..rem_cur] == cur_partial[p..] {
					out = bseg[rem_cur..].clone()
					if m == rsegs.len - 1 && rcomplete[m] {
						out << next_seg0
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
		return TemplateProposal{}, false
	}
	return TemplateProposal{
		draft:             out
		matched_periods:   k
		slot_count:        n_slots + n_floats
		period_len:        period
		has_nonconst_slot: has_nonconst
		source:            'wildcard'
	}, true
}

fn evaluate_wildcard_chunks(chunks [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool) TemplateProposal {
	if chunks.len < 2 {
		return TemplateProposal{}
	}
	mut best := TemplateProposal{}
	for period in 1 .. tpl_max_period + 1 {
		prop, ok := evaluate_wildcard_period(chunks, cur_partial, period, dmap, eff_cap, is_inline)
		if ok && prop.draft.len > best.draft.len {
			best = prop
			if period == 1 {
				break
			}
		}
	}
	return best
}

struct SvgCoordNum {
	val         i64
	frac_digits int
	start       int
	end         int
}

fn parse_svg_num_at(win []u32, pos int, dmap &DigitVocabMap) (SvgCoordNum, bool) {
	if pos >= win.len {
		return SvgCoordNum{}, false
	}
	mut neg := false
	mut dig_start := pos
	if dmap.has_minus && win[pos] == dmap.minus_tok && pos + 1 < win.len
		&& (win[pos + 1] in dmap.tok_to_digit || win[pos + 1] in dmap.tok_to_int) {
		neg = true
		dig_start = pos + 1
	}
	if dig_start >= win.len {
		return SvgCoordNum{}, false
	}
	mut j := dig_start
	mut v := i64(0)
	mut n_dig := 0
	if win[dig_start] in dmap.tok_to_digit {
		for j < win.len && n_dig < tpl_max_digits {
			d := dmap.tok_to_digit[win[j]] or { break }
			v = v * 10 + i64(d)
			j++
			n_dig++
		}
	} else if iv := dmap.tok_to_int[win[dig_start]] {
		v = iv
		j = dig_start + 1
		n_dig = 1
		mut tmp := iv
		for tmp >= 10 {
			tmp /= 10
			n_dig++
		}
	} else {
		return SvgCoordNum{}, false
	}
	mut frac_d := 0
	if dmap.has_dot && j + 1 < win.len && win[j] == dmap.dot_tok
		&& win[j + 1] in dmap.tok_to_digit {
		mut fj := j + 1
		for fj < win.len && frac_d < tpl_max_frac_digits && n_dig + frac_d < tpl_max_digits {
			fd := dmap.tok_to_digit[win[fj]] or { break }
			v = v * 10 + i64(fd)
			fj++
			frac_d++
		}
		if frac_d > 0 {
			j = fj
		}
	}
	if neg {
		v = -v
	}
	return SvgCoordNum{
		val:         v
		frac_digits: frac_d
		start:       pos
		end:         j
	}, true
}

fn extract_svg_nums_and_seps(slice []u32, from int, to int, dmap &DigitVocabMap) ([]SvgCoordNum, [][]u32) {
	mut nums := []SvgCoordNum{}
	mut seps := [][]u32{}
	mut p := from
	for p < to {
		num, ok := parse_svg_num_at(slice, p, dmap)
		if ok && num.end <= to {
			if nums.len > 0 {
				seps << slice[nums[nums.len - 1].end..num.start].clone()
			}
			nums << num
			p = num.end
		} else {
			p++
		}
	}
	return nums, seps
}

fn predict_svg_coord_series(nums []SvgCoordNum, count int) ([]i64, int, bool, bool) {
	if nums.len < 2 {
		return []i64{}, 0, false, false
	}
	mut max_fd := 0
	for n in nums {
		if n.frac_digits > max_fd {
			max_fd = n.frac_digits
		}
	}
	mut scaled := []i64{cap: nums.len}
	for n in nums {
		scaled << n.val * pow10_i64(max_fd - n.frac_digits)
	}
	preds, ok, nc := predict_series_i64(scaled, count, i64(1000) * pow10_i64(max_fd))
	return preds, max_fd, ok, nc
}

fn encode_svg_coord(val i64, frac_digits int, dmap &DigitVocabMap, mut out []u32) bool {
	if frac_digits > 0 {
		return encode_fixed_point_to_digit_tokens(val, frac_digits, dmap, mut out)
	}
	return encode_int_to_digit_tokens(val, 0, false, dmap, mut out)
}

fn is_svg_coord_span_tok(tok u32, dmap &DigitVocabMap) bool {
	return tok in dmap.tok_to_digit || tok in dmap.tok_to_int
		|| (dmap.has_minus && tok == dmap.minus_tok)
		|| (dmap.has_dot && tok == dmap.dot_tok)
		|| (dmap.has_space && tok == dmap.space_tok)
		|| (dmap.has_comma && tok == dmap.comma_tok)
		|| tok in dmap.svg_cmd_toks
}

struct SvgCmdSeg {
	cmd        u8
	prefix     []u32
	nums       []SvgCoordNum
	intra_seps [][]u32
	start      int
}

// extrapolate_svg_coord_progression detects repeating arithmetic/polynomial coordinate
// progressions in SVG path d="..." commands (M/L/H/V/C/Q/T/S) and polygon/polyline
// points="x,y x,y ..." lists, supporting both integers and fixed-precision decimals.
fn extrapolate_svg_coord_progression(tokens []u32, dmap &DigitVocabMap, eff_cap int) TemplateProposal {
	win_start := if tokens.len > 256 { tokens.len - 256 } else { 0 }
	win := tokens[win_start..]
	mut span_start := win.len
	for span_start > 0 && is_svg_coord_span_tok(win[span_start - 1], dmap) {
		span_start--
	}
	has_opener := span_start > 0 && win[span_start - 1] in dmap.svg_attr_openers
	span := win[span_start..]
	if span.len < 4 {
		return TemplateProposal{}
	}

	// Path A: explicit repeating SVG path commands (L, H, V, C, Q, T, S, etc.).
	mut cmd_starts := []int{}
	mut cmd_bytes := []u8{}
	for i, tok in span {
		if cb := dmap.svg_cmd_toks[tok] {
			st := if i > 0 && dmap.has_space && span[i - 1] == dmap.space_tok { i - 1 } else { i }
			cmd_starts << st
			cmd_bytes << cb
		}
	}
	if cmd_starts.len >= 2 {
		mut segs := []SvgCmdSeg{}
		if cmd_starts[0] > 0 {
			lead_nums, lead_seps := extract_svg_nums_and_seps(span, 0, cmd_starts[0], dmap)
			if lead_nums.len > 0 {
				segs << SvgCmdSeg{ cmd: `M`, nums: lead_nums, intra_seps: lead_seps }
			}
		}
		for ci, st in cmd_starts {
			seg_end := if ci + 1 < cmd_starts.len { cmd_starts[ci + 1] } else { span.len }
			s_nums, s_seps := extract_svg_nums_and_seps(span, st, seg_end, dmap)
			pfx := if s_nums.len > 0 {
				span[st..s_nums[0].start].clone()
			} else {
				span[st..seg_end].clone()
			}
			segs << SvgCmdSeg{ cmd: cmd_bytes[ci], prefix: pfx, nums: s_nums, intra_seps: s_seps, start: st }
		}
		if segs.len >= 2 {
			mut last_c := segs.len - 1
			mut cur_p := []u32{}
			if last_c >= 2 && segs[last_c].nums.len < segs[last_c - 1].nums.len
				&& segs[last_c].cmd == segs[last_c - 1].cmd {
				cur_p = span[segs[last_c].start..].clone()
				last_c--
			}
			ref := segs[last_c]
			if ref.nums.len >= 1 && ref.nums.len <= 6 && ref.prefix.len > 0 {
				mut matched := [ref]
				mut idx := last_c - 1
				for idx >= 0 && segs[idx].cmd == ref.cmd && segs[idx].nums.len == ref.nums.len
					&& segs[idx].intra_seps == ref.intra_seps {
					matched << segs[idx]
					idx--
				}
				if idx >= 0 && ref.nums.len == 2 && ref.cmd in [`L`, `l`, `T`, `t`]
					&& segs[idx].cmd in [`M`, `m`] && segs[idx].nums.len == 2 {
					matched << segs[idx]
				}
				if matched.len >= 2 && (matched.len >= 3 || has_opener) {
					k, arity := matched.len, ref.nums.len
					mut preds := [][]i64{len: arity}
					mut fracs := []int{len: arity}
					mut all_ok, mut has_nc := true, false
					for c in 0 .. arity {
						mut series := []SvgCoordNum{cap: k}
						for ci := k - 1; ci >= 0; ci-- {
							series << matched[ci].nums[c]
						}
						pv, fd, ok, nc := predict_svg_coord_series(series, tpl_max_future_periods)
						if !ok {
							all_ok = false
							break
						}
						preds[c], fracs[c], has_nc = pv, fd, has_nc || nc
					}
					if all_ok && has_nc {
						tlen := eff_cap + cur_p.len
						mut out := []u32{cap: tlen + 32}
						for fi in 0 .. tpl_max_future_periods {
							out << ref.prefix
							mut enc_ok := true
							for c in 0 .. arity {
								if c > 0 {
									out << ref.intra_seps[c - 1]
								}
								if !encode_svg_coord(preds[c][fi], fracs[c], dmap, mut out) {
									enc_ok = false
									break
								}
							}
							if !enc_ok || out.len >= tlen {
								break
							}
						}
						if cur_p.len > 0 {
							out = if out.len > cur_p.len && out[..cur_p.len] == cur_p {
								out[cur_p.len..].clone()
							} else {
								[]u32{}
							}
						}
						if out.len > eff_cap {
							out = out[..eff_cap].clone()
						}
						if out.len >= 4 {
							return TemplateProposal{ draft: out, matched_periods: k, slot_count: arity, period_len: 1, has_nonconst_slot: true, source: 'svg_coord' }
						}
					}
				}
			}
		}
	}

	// Path B: <polygon points="x0,y0 x1,y1 ..."> or implicit space-separated x y pairs.
	mut pair_start := 0
	mut has_cmd_before := false
	for i := span.len - 1; i >= 0; i-- {
		if span[i] in dmap.svg_cmd_toks {
			pair_start = i + 1
			has_cmd_before = true
			break
		}
	}
	sub := span[pair_start..]
	nums, seps := extract_svg_nums_and_seps(sub, 0, sub.len, dmap)
	n_pairs := nums.len / 2
	if n_pairs < 2 {
		return TemplateProposal{}
	}
	xy_sep := seps[0]
	pair_sep := seps[1]
	if xy_sep.len == 0 || pair_sep.len == 0 {
		return TemplateProposal{}
	}
	for pi in 0 .. n_pairs {
		if seps[pi * 2] != xy_sep || (pi + 1 < n_pairs && seps[pi * 2 + 1] != pair_sep) {
			return TemplateProposal{}
		}
	}
	distinct_seps := xy_sep != pair_sep
	if (distinct_seps && n_pairs < 3 && !has_opener)
		|| (!distinct_seps && (n_pairs < 3 || (!has_opener && !has_cmd_before))) {
		return TemplateProposal{}
	}
	last_pair_end := nums[n_pairs * 2 - 1].end
	cur_partial := if last_pair_end < sub.len { sub[last_pair_end..].clone() } else { []u32{} }
	mut xs := []SvgCoordNum{cap: n_pairs}
	mut ys := []SvgCoordNum{cap: n_pairs}
	for pi in 0 .. n_pairs {
		xs << nums[pi * 2]
		ys << nums[pi * 2 + 1]
	}
	x_preds, x_fd, x_ok, x_nc := predict_svg_coord_series(xs, tpl_max_future_periods)
	y_preds, y_fd, y_ok, y_nc := predict_svg_coord_series(ys, tpl_max_future_periods)
	if !x_ok || !y_ok || (!x_nc && !y_nc) {
		return TemplateProposal{}
	}
	target_len := eff_cap + cur_partial.len
	mut out := []u32{cap: target_len + 32}
	for fi in 0 .. tpl_max_future_periods {
		out << pair_sep
		if !encode_svg_coord(x_preds[fi], x_fd, dmap, mut out) {
			break
		}
		out << xy_sep
		if !encode_svg_coord(y_preds[fi], y_fd, dmap, mut out) || out.len >= target_len {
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
	if out.len < 4 {
		return TemplateProposal{}
	}
	return TemplateProposal{ draft: out, matched_periods: n_pairs, slot_count: 2, period_len: 1, has_nonconst_slot: true, source: 'svg_coord' }
}
