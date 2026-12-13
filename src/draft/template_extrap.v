module draft

import contracts

const tpl_slot_sentinel = u32(0xFFFFFFFF)
const tpl_hex_sentinel = u32(0xFFFFFFFE)
const tpl_float_sentinel = u32(0xFFFFFFFD)
const tpl_max_window = 1536
const tpl_max_lines = 48
const tpl_max_period = 16
const tpl_max_future_periods = 128
const tpl_max_digits = 12
const tpl_max_frac_digits = 6
const tpl_max_wild_span = 12
const tpl_max_wild_slots = 4

// DigitVocabMap holds single-digit ('0'..'9'), hex, and control token IDs resolved once
// from the loaded tokenizer vocabulary for zero-allocation numeric template extrapolation.
pub struct DigitVocabMap {
	code_vocab CodeVocabMap
pub:
	digit_toks            [10]u32
	tok_to_digit          map[u32]int
	tok_to_int            map[u32]i64
	int_to_tok            map[i64]u32
	is_hex_tok            map[u32]bool
	newline_tok           u32
	ends_with_nl          map[u32]bool
	minus_tok             u32
	hash_tok              u32
	dot_tok               u32
	space_tok             u32
	comma_tok             u32
	has_minus             bool
	has_hash              bool
	has_dot               bool
	has_space             bool
	has_comma             bool
	svg_cmd_toks          map[u32]u8
	svg_attr_openers      map[u32]bool
	inline_after_delims   []u32
	inline_before_delims  []u32
	wildcard_close_delims []u32
	block_close_kinds     map[u32]u8
	ready                 bool
}

pub struct TemplateProposal {
pub:
	draft             []u32
	matched_periods   int
	slot_count        int
	period_len        int
	has_nonconst_slot bool
	cold_wide         bool
	source            string
}

pub struct TemplateExtrapolator {
pub mut:
	streak         int
	cap            int = 63
	hits           u64
	total_proposed u64
	total_accepted u64
}

pub fn build_digit_vocab_map_from_vocab_strs(vocab_strs []string) DigitVocabMap {
	if vocab_strs.len == 0 {
		return DigitVocabMap{}
	}
	mut digit_toks := [10]u32{}
	mut digit_found := [10]bool{}
	mut t2d := map[u32]int{}
	mut t2i := map[u32]i64{}
	mut i2t := map[i64]u32{}
	mut hex_tok := map[u32]bool{}
	mut svg_cmds := map[u32]u8{}
	mut svg_openers := map[u32]bool{}
	mut ends_nl := map[u32]bool{}
	mut newline_tok := u32(0)
	mut has_nl := false
	mut minus_tok := u32(0)
	mut has_minus := false
	mut hash_tok := u32(0)
	mut has_hash := false
	mut dot_tok := u32(0)
	mut has_dot := false
	mut space_tok := u32(0)
	mut has_space := false
	mut comma_tok := u32(0)
	mut has_comma := false
	mut inline_after := []u32{}
	mut inline_before := []u32{}
	mut wildcard_close := []u32{}

	for id_i, s in vocab_strs {
		if s.len == 0 {
			continue
		}
		tid := u32(id_i)
		if s.ends_with('\n') {
			ends_nl[tid] = true
		}
		if is_pure_ascii_hex(s) {
			hex_tok[tid] = true
		}
		cmd := detect_svg_path_cmd(s)
		if cmd != 0 {
			svg_cmds[tid] = cmd
		}
		if s.contains('points="') || s.contains('d="') {
			svg_openers[tid] = true
		}
		if s == '/>' || s == ' />' || s == '"/>' || s == '" />' || s == '/><' || s == ' /><'
			|| s == '"/><' || s == '" /><' || s == '>' || s == ', ' || s == '</tr>'
			|| s == '</div>' || s == '</option>' || s == '</li>' || s == '</tr><'
			|| s == '</div><' || s == '</option><' || s == '</li><' {
			inline_after << tid
		} else if s == '<' || s == ' L ' || s == ' C ' {
			inline_before << tid
		}
		if s == '</tr>' || s == '</div>' || s == '</option>' || s == '</li>' || s == '}'
			|| s == '; }' || s == ';}' {
			wildcard_close << tid
		}
		if s.len == 1 {
			b := s[0]
			if b >= `0` && b <= `9` {
				d := int(b - `0`)
				if !digit_found[d] {
					digit_toks[d] = tid
					digit_found[d] = true
					t2d[tid] = d
					t2i[tid] = i64(d)
					i2t[i64(d)] = tid
				}
			} else if b == `\n` && !has_nl {
				newline_tok = tid
				has_nl = true
			} else if b == `-` && !has_minus {
				minus_tok = tid
				has_minus = true
			} else if b == `#` && !has_hash {
				hash_tok = tid
				has_hash = true
			} else if b == `.` && !has_dot {
				dot_tok = tid
				has_dot = true
			} else if b == ` ` && !has_space {
				space_tok = tid
				has_space = true
			} else if b == `,` && !has_comma {
				comma_tok = tid
				has_comma = true
			}
		} else if s.len <= 3 {
			mut all_dig := true
			mut val := i64(0)
			for ch in s.bytes() {
				if ch < `0` || ch > `9` {
					all_dig = false
					break
				}
				val = val * 10 + i64(ch - `0`)
			}
			if all_dig && s[0] != `0` {
				t2i[tid] = val
				if val !in i2t {
					i2t[val] = tid
				}
			}
		}
	}
	mut all_digits_ok := has_nl
	for d in 0 .. 10 {
		if !digit_found[d] {
			all_digits_ok = false
			break
		}
	}
	return DigitVocabMap{
		digit_toks:            digit_toks
		tok_to_digit:          t2d
		tok_to_int:            t2i
		int_to_tok:            i2t
		is_hex_tok:            hex_tok
		newline_tok:           newline_tok
		ends_with_nl:          ends_nl
		minus_tok:             minus_tok
		hash_tok:              hash_tok
		dot_tok:               dot_tok
		space_tok:             space_tok
		comma_tok:             comma_tok
		has_minus:             has_minus
		has_hash:              has_hash
		has_dot:               has_dot
		has_space:             has_space
		has_comma:             has_comma
		svg_cmd_toks:          svg_cmds
		svg_attr_openers:      svg_openers
		inline_after_delims:   inline_after
		inline_before_delims:  inline_before
		wildcard_close_delims: wildcard_close
		block_close_kinds:     build_block_close_kinds(vocab_strs)
		code_vocab:            build_code_vocab_map(vocab_strs)
		ready:                 all_digits_ok
	}
}

fn leading_match_len(a []u32, b []u32) int {
	lim := if a.len < b.len { a.len } else { b.len }
	mut n := 0
	for n < lim && a[n] == b[n] {
		n++
	}
	return n
}

pub fn (mut te TemplateExtrapolator) try_propose_over_replay(tokens []u32, dmap &DigitVocabMap, mtp_cand []u32, replay_draft []u32, used_replay bool, full_copy_streak int, eff_replay_max int) []u32 {
	cold_cap := if eff_replay_max < 63 { eff_replay_max } else { 63 }
	tpl_cap := if te.streak >= 1 {
		contracts.snap_replay_width_to_bucket(te.cap, eff_replay_max)
	} else {
		cold_cap
	}
	mut tp := te.propose(tokens, dmap, tpl_cap)
	if tp.cold_wide && eff_replay_max > tpl_cap {
		tp = te.propose(tokens, dmap, contracts.snap_replay_width_to_bucket(eff_replay_max, eff_replay_max))
	}
	min_prop := if tp.source == 'wildcard' || tp.source == 'svg_coord' { 4 } else { 6 }
	if tp.draft.len < min_prop {
		return []u32{}
	}
	tpl_agree := leading_match_len(tp.draft, mtp_cand)
	sam_agree := if used_replay { leading_match_len(replay_draft, mtp_cand) } else { 0 }
	streak_ok := te.streak >= 1 && (mtp_cand.len == 0
		|| (!used_replay && tpl_agree >= 1)
		|| (used_replay && (tpl_agree > sam_agree || tpl_agree == mtp_cand.len)))
	ok := if !used_replay {
		streak_ok
			|| (mtp_cand.len >= 1 && tpl_agree >= 1
				&& (tp.matched_periods >= 3 || mtp_cand.len < 2 || tpl_agree >= 2))
			|| (mtp_cand.len == 0 && tp.matched_periods >= 3)
	} else {
		tpl_beats_stale_sam := tp.source == 'template'
			&& ((tp.matched_periods >= 3 && mtp_cand.len >= 2)
				|| (tp.period_len >= 2 && tp.matched_periods >= 2 && mtp_cand.len >= 1))
			&& tpl_agree == mtp_cand.len && replay_draft.len > mtp_cand.len
			&& leading_match_len(tp.draft, replay_draft) < replay_draft.len
		tp.has_nonconst_slot && full_copy_streak < 2
			&& (streak_ok || tpl_beats_stale_sam
				|| (mtp_cand.len >= 2 && tpl_agree > sam_agree && tpl_agree >= 2))
	}
	if !ok {
		return []u32{}
	}
	te.hits++
	return tp.draft
}

pub fn (mut te TemplateExtrapolator) observe(proposed int, accepted int, max_tokens int) {
	if proposed <= 0 {
		return
	}
	te.total_proposed += u64(proposed)
	te.total_accepted += u64(accepted)
	if accepted == proposed {
		te.streak++
		if proposed >= 255 {
			te.cap = exp_copy_window_double(proposed, max_tokens)
		} else if proposed >= 48 {
			te.cap = if max_tokens > 511 { 511 } else { max_tokens }
		} else {
			te.cap = exp_copy_window_double(te.cap, if max_tokens > 511 { 511 } else { max_tokens })
		}
	} else if proposed > 511 {
		te.streak = if accepted >= 63 { 1 } else { 0 }
		te.cap = if accepted >= 63 { (if max_tokens < 255 { max_tokens } else { 255 }) } else { 63 }
	} else if (accepted >= 4 && accepted * 5 >= proposed * 3) || accepted >= 127 {
		te.streak++
		cap_lim := if accepted >= 127 { max_tokens } else if max_tokens > 511 { 511 } else { max_tokens }
		te.cap = exp_copy_window_double(te.cap, cap_lim)
	} else if accepted < 63 && (accepted < 4 || accepted * 5 < proposed * 2) {
		te.streak = if te.streak >= 2 && accepted >= 32 { 1 } else { 0 }
		te.cap = if te.streak == 1 { (if max_tokens < 255 { max_tokens } else { 255 }) } else { 63 }
	}
}

struct ParsedTemplateBlock {
	skeleton    []u32
	vals        []i64
	widths      []int
	zpad        []bool
	float_vals  []i64
	float_fracs []int
	hex_runs    [][]u32
}

fn decompose_template_block(block []u32, dmap &DigitVocabMap) ParsedTemplateBlock {
	mut skel := []u32{cap: block.len}
	mut vals := []i64{}
	mut widths := []int{}
	mut zpad := []bool{}
	mut float_vals := []i64{}
	mut float_fracs := []int{}
	mut hex_runs := [][]u32{}
	mut i := 0
	for i < block.len {
		tid := block[i]
		// Capture hex color payload following '#' as a wildcard slot so varying '#hex' colors
		// still match the surrounding template skeleton cleanly.
		if (dmap.has_hash && tid == dmap.hash_tok) || dmap.code_vocab.ends_with_hash[tid] {
			skel << tid
			i++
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
			vals << v
			widths << n_dig
			zpad << (!neg && n_dig > 1 && first_dig == 0)
			i = j
			continue
		}
		skel << tid
		i++
	}
	return ParsedTemplateBlock{
		skeleton:    skel
		vals:        vals
		widths:      widths
		zpad:        zpad
		float_vals:  float_vals
		float_fracs: float_fracs
		hex_runs:    hex_runs
	}
}

fn encode_fixed_point_to_digit_tokens(val i64, frac_digits int, dmap &DigitVocabMap, mut out []u32) bool {
	if !dmap.has_dot || frac_digits <= 0 {
		return encode_int_to_digit_tokens(val, 0, false, dmap, mut out)
	}
	mut v := val
	if v < 0 {
		if !dmap.has_minus {
			return false
		}
		out << dmap.minus_tok
		v = -v
	}
	scale := pow10_i64(frac_digits)
	int_part := v / scale
	frac_part := v % scale
	if !encode_int_to_digit_tokens(int_part, 0, false, dmap, mut out) {
		return false
	}
	out << dmap.dot_tok
	return encode_int_to_digit_tokens(frac_part, frac_digits, true, dmap, mut out)
}

fn encode_int_to_digit_tokens(val i64, pad_width int, zero_pad bool, dmap &DigitVocabMap, mut out []u32) bool {
	mut v := val
	if v < 0 {
		if !dmap.has_minus {
			return false
		}
		out << dmap.minus_tok
		v = -v
	}
	mut rev := []int{cap: 20}
	if v == 0 {
		rev << 0
	} else {
		for v > 0 && rev.len < 20 {
			rev << int(v % 10)
			v /= 10
		}
	}
	eff_pad := if zero_pad && pad_width > rev.len { pad_width } else { rev.len }
	total_w := contracts.template_digit_buf_bound(rev.len, eff_pad)
	for _ in rev.len .. total_w {
		out << dmap.digit_toks[0]
	}
	for k := rev.len - 1; k >= 0; k-- {
		out << dmap.digit_toks[rev[k]]
	}
	return true
}

fn split_trailing_lines(tokens []u32, dmap &DigitVocabMap) ([][]u32, []u32) {
	win_start := if tokens.len > tpl_max_window { tokens.len - tpl_max_window } else { 0 }
	win := tokens[win_start..]
	mut lines := [][]u32{}
	mut start := 0
	for i, tid in win {
		if tid == dmap.newline_tok || dmap.ends_with_nl[tid] {
			lines << win[start..i + 1]
			start = i + 1
		}
	}
	cur_partial := if start < win.len { win[start..] } else { []u32{} }
	if lines.len > tpl_max_lines {
		lines = lines[lines.len - tpl_max_lines..]
	}
	return lines, cur_partial
}

fn concat_lines(lines [][]u32, from int, count int) []u32 {
	mut total := 0
	for i := from; i < from + count; i++ {
		total += lines[i].len
	}
	mut out := []u32{cap: total}
	for i := from; i < from + count; i++ {
		out << lines[i]
	}
	return out
}

fn split_trailing_by_delim(tokens []u32, delim_tok u32, split_before bool) ([][]u32, []u32) {
	win_start := if tokens.len > tpl_max_window { tokens.len - tpl_max_window } else { 0 }
	win := tokens[win_start..]
	mut chunks := [][]u32{}
	mut start := 0
	for i, tid in win {
		if tid == delim_tok {
			if split_before {
				if i > start {
					chunks << win[start..i]
					start = i
				}
			} else {
				chunks << win[start..i + 1]
				start = i + 1
			}
		}
	}
	cur_partial := if start < win.len { win[start..] } else { []u32{} }
	if chunks.len > tpl_max_lines {
		chunks = chunks[chunks.len - tpl_max_lines..]
	}
	return chunks, cur_partial
}

fn evaluate_period(lines [][]u32, cur_partial []u32, period int, dmap &DigitVocabMap, eff_cap int, is_inline bool) (TemplateProposal, bool) {
	max_k := lines.len / period
	if max_k < 2 {
		return TemplateProposal{}, false
	}
	k_lim := if max_k > 8 { 8 } else { max_k }
	last_start := lines.len - period
	last_blk := decompose_template_block(concat_lines(lines, last_start, period), dmap)
	min_skel := if is_inline { 3 } else { 6 }
	if last_blk.skeleton.len < min_skel {
		return TemplateProposal{}, false
	}
	mut matched_blocks := [last_blk]
	for b_i := 1; b_i < k_lim; b_i++ {
		st_i := lines.len - (b_i + 1) * period
		blk := decompose_template_block(concat_lines(lines, st_i, period), dmap)
		if skeletons_match_ws_tolerant(blk.skeleton, last_blk.skeleton, dmap)
			&& blk.vals.len == last_blk.vals.len && blk.float_vals.len == last_blk.float_vals.len
			&& blk.hex_runs.len == last_blk.hex_runs.len {
			matched_blocks << blk
		} else {
			break
		}
	}
	if matched_blocks.len < 2 {
		return TemplateProposal{}, false
	}
	k := matched_blocks.len
	mut chrono := []ParsedTemplateBlock{cap: k}
	for ci := k - 1; ci >= 0; ci-- {
		chrono << matched_blocks[ci]
	}
	n_slots := last_blk.vals.len
	mut slot_preds := [][]i64{len: n_slots}
	mut slot_ok := []bool{len: n_slots}
	mut const_slots := 0
	mut has_nonconst := false
	for s in 0 .. n_slots {
		mut s_vals := []i64{cap: k}
		for ci in 0 .. k {
			s_vals << chrono[ci].vals[s]
		}
		pr := predict_poly_progression(s_vals, tpl_max_future_periods)
		sp, sp_ok, sp_nc := predict_slot_with_shift_fallback(s_vals, pr, tpl_max_future_periods)
		if sp_ok {
			slot_preds[s], slot_ok[s] = sp, true
			if !sp_nc {
				const_slots++
			} else {
				has_nonconst = true
			}
		}
	}
	for s in 0 .. n_slots {
		if slot_ok[s] || k != 2 {
			continue
		}
		if const_slots >= 1 || last_blk.skeleton.len >= 10 || (is_inline && last_blk.skeleton.len >= 4) {
			preds, ok, nc := predict_series_i64([chrono[0].vals[s], chrono[1].vals[s]], tpl_max_future_periods, 1000)
			if ok && nc {
				slot_preds[s], slot_ok[s], has_nonconst = preds, true, true
			}
		}
	}
	viewbox_grid := apply_svg_viewbox_grid_wrap(lines, k, period, chrono, dmap, mut slot_preds, slot_ok)
	n_floats := last_blk.float_vals.len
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
		p_vals, ok, nc := predict_series_i64(f_vals, tpl_max_future_periods, i64(1000) * pow10_i64(max_fd))
		if ok && (k != 2 || !nc || const_slots >= 1 || last_blk.skeleton.len >= 6 || is_inline) {
			float_preds[fs], float_ok[fs] = p_vals, true
			if !nc {
				const_slots++
			} else {
				has_nonconst = true
			}
		}
	}
	n_hex := last_blk.hex_runs.len
	mut hex_ok := []bool{len: n_hex}
	mut hex_cycle := []int{len: n_hex, init: 1}
	for h in 0 .. n_hex {
		mut is_const := true
		for ci in 1 .. k {
			if chrono[ci].hex_runs[h] != chrono[0].hex_runs[h] {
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
			h_seqs << chrono[ci].hex_runs[h]
		}
		pc := detect_suffix_cycle_period(h_seqs, [2, 3, 4], false)
		if pc > 0 {
			hex_ok[h], hex_cycle[h], has_nonconst = true, pc, true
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
	target_len := eff_cap + cur_partial.len
	mut out := []u32{cap: target_len + 32}
	n_emit := if all_ok { tpl_max_future_periods } else { 1 }
	emit_skel := choose_majority_skeleton(matched_blocks)
	for fi in 0 .. n_emit {
		mut s_idx := 0
		mut f_idx := 0
		mut h_idx := 0
		mut stopped := false
		for tok in emit_skel {
			if tok == tpl_slot_sentinel {
				if !slot_ok[s_idx] {
					stopped = true
					break
				}
				pv := slot_preds[s_idx][fi]
				if !encode_int_to_digit_tokens(pv, last_blk.widths[s_idx],
					last_blk.zpad[s_idx], dmap, mut out) {
					stopped = true
					break
				}
				s_idx++
			} else if tok == tpl_float_sentinel {
				if !float_ok[f_idx] {
					stopped = true
					break
				}
				pv := float_preds[f_idx][fi]
				if !encode_fixed_point_to_digit_tokens(pv, float_fracs[f_idx], dmap, mut out) {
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
				out << chrono[k - pc + (fi % pc)].hex_runs[h_idx]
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
		matched_end := if has_nonconst {
			match_partial_prefix_ws_tolerant(out, cur_partial, dmap, false)
		} else if out.len > cur_partial.len && out[..cur_partial.len] == cur_partial {
			cur_partial.len
		} else {
			-1
		}
		if matched_end < 0 {
			return TemplateProposal{}, false
		}
		out = out[matched_end..].clone()
	}
	if out.len > eff_cap {
		out = out[..eff_cap].clone()
	}
	min_out := if is_inline { 4 } else { 6 }
	if out.len < min_out {
		return TemplateProposal{}, false
	}
	return TemplateProposal{
		draft:             out
		matched_periods:   k
		slot_count:        n_slots + n_floats
		period_len:        period
		has_nonconst_slot: has_nonconst
		cold_wide:         is_high_confidence_cold_wide(k, all_ok, viewbox_grid, is_inline, last_blk.skeleton.len, chrono, slot_ok, float_ok, hex_cycle)
		source:            'template'
	}, all_ok
}

fn evaluate_chunks(chunks [][]u32, cur_partial []u32, dmap &DigitVocabMap, eff_cap int, is_inline bool) TemplateProposal {
	if chunks.len < 2 {
		return TemplateProposal{}
	}
	min_out := if is_inline { 4 } else { 6 }
	mut best_all_ok := TemplateProposal{}
	mut best_all_ok_covered := 0
	mut best_partial := TemplateProposal{}
	for period in 1 .. tpl_max_period + 1 {
		prop, all_ok := evaluate_period(chunks, cur_partial, period, dmap, eff_cap, is_inline)
		if prop.draft.len < min_out {
			continue
		}
		covered := prop.period_len * prop.matched_periods
		if all_ok && (period == 1 || prop.has_nonconst_slot) {
			// Prefer the period that explains strictly more trailing lines (e.g. 2D 10-col
			// row-wrap period=10 covers 20 lines vs period=1/2 covering only the last 10);
			// break ties in favor of the smallest period (e.g. period=1 on a 1D list).
			if covered > best_all_ok_covered {
				best_all_ok = prop
				best_all_ok_covered = covered
			}
			if period == 1 && prop.matched_periods >= 8 {
				break
			}
		} else if best_partial.draft.len == 0 {
			best_partial = prop
		}
	}
	if best_all_ok.draft.len >= min_out {
		return best_all_ok
	}
	if best_partial.draft.len >= min_out {
		return best_partial
	}
	return TemplateProposal{}
}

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
			lim := if pos + tpl_max_wild_span < skel.len { pos + tpl_max_wild_span } else { skel.len }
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
				segs << SvgCmdSeg{cmd: `M`, nums: lead_nums, intra_seps: lead_seps}
			}
		}
		for ci, st in cmd_starts {
			seg_end := if ci + 1 < cmd_starts.len { cmd_starts[ci + 1] } else { span.len }
			s_nums, s_seps := extract_svg_nums_and_seps(span, st, seg_end, dmap)
			pfx := if s_nums.len > 0 { span[st..s_nums[0].start].clone() } else { span[st..seg_end].clone() }
			segs << SvgCmdSeg{cmd: cmd_bytes[ci], prefix: pfx, nums: s_nums, intra_seps: s_seps, start: st}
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
							out = if out.len > cur_p.len && out[..cur_p.len] == cur_p { out[cur_p.len..].clone() } else { []u32{} }
						}
						if out.len > eff_cap {
							out = out[..eff_cap].clone()
						}
						if out.len >= 4 {
							return TemplateProposal{draft: out, matched_periods: k, slot_count: arity, period_len: 1, has_nonconst_slot: true, source: 'svg_coord'}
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
	return TemplateProposal{draft: out, matched_periods: n_pairs, slot_count: 2, period_len: 1, has_nonconst_slot: true, source: 'svg_coord'}
}

pub fn (te &TemplateExtrapolator) propose(tokens []u32, dmap &DigitVocabMap, max_draft int) TemplateProposal {
	if !dmap.ready || tokens.len < 8 || max_draft <= 0 {
		return TemplateProposal{}
	}
	eff_cap := contracts.clamp_template_extrap_width(max_draft, 1023)
	if eff_cap < 4 {
		return TemplateProposal{}
	}
	lines, cur_partial := split_trailing_lines(tokens, dmap)
	mut nl_prop := evaluate_chunks_with_grid(lines, cur_partial, dmap, eff_cap, false)
	if nl_prop.draft.len < 6 {
		nl_prop = evaluate_healed_newline_chunks(lines, cur_partial, dmap, eff_cap)
	}
	if nl_prop.draft.len >= 6 {
		if nl_prop.period_len >= 2 && nl_prop.matched_periods == 2 {
			cyc_prop := evaluate_code_blocks(tokens, lines, cur_partial, dmap, eff_cap)
			if cyc_prop.source == 'template' && cyc_prop.period_len == 1
				&& cyc_prop.matched_periods >= 4 && cyc_prop.draft.len >= 6 {
				return cyc_prop
			}
		}
		return nl_prop
	}
	ml_prop := evaluate_multiline_blocks(lines, cur_partial, dmap, eff_cap)
	if ml_prop.draft.len >= 4 {
		return ml_prop
	}
	inline_xml_prop := evaluate_inline_xml_siblings(tokens, dmap, eff_cap)
	if inline_xml_prop.draft.len >= 4 {
		return inline_xml_prop
	}
	for dt in dmap.inline_after_delims {
		chunks, partial := split_trailing_by_delim(tokens, dt, false)
		if chunks.len >= 2 && chunks[chunks.len - 1].len > 0
			&& (chunks[chunks.len - 1][0] == dmap.newline_tok || dmap.ends_with_nl[chunks[chunks.len - 1][0]]) {
			continue
		}
		ip := evaluate_chunks_with_grid(chunks, partial, dmap, eff_cap, true)
		if ip.draft.len >= 4 {
			return ip
		}
	}
	for dt in dmap.inline_before_delims {
		chunks, partial := split_trailing_by_delim(tokens, dt, true)
		ip := evaluate_chunks_with_grid(chunks, partial, dmap, eff_cap, true)
		if ip.draft.len >= 4 {
			return ip
		}
	}
	svg_prop := extrapolate_svg_coord_progression(tokens, dmap, eff_cap)
	if svg_prop.draft.len >= 4 {
		return svg_prop
	}
	code_prop := evaluate_code_blocks(tokens, lines, cur_partial, dmap, eff_cap)
	if code_prop.draft.len >= 4 {
		return code_prop
	}
	creative_prop := evaluate_creative_blocks(tokens, lines, cur_partial, dmap, eff_cap)
	if creative_prop.draft.len >= 4 {
		return creative_prop
	}
	wc_prop := evaluate_wildcard_chunks(lines, cur_partial, dmap, eff_cap, false)
	if wc_prop.draft.len >= 4 {
		return wc_prop
	}
	for dt in dmap.wildcard_close_delims {
		chunks, partial := split_trailing_by_delim(tokens, dt, false)
		wcp := evaluate_wildcard_chunks(chunks, partial, dmap, eff_cap, true)
		if wcp.draft.len >= 4 {
			return wcp
		}
	}
	num_draft := draft_numeric_tokens(tokens, dmap.tok_to_int, dmap.int_to_tok, eff_cap)
	if num_draft.len >= 4 {
		return TemplateProposal{draft: num_draft, matched_periods: 2, slot_count: 1, period_len: 1, has_nonconst_slot: true, source: 'numeric'}
	}
	return TemplateProposal{}
}
