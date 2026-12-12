module draft

import contracts

const tpl_slot_sentinel = u32(0xFFFFFFFF)
const tpl_hex_sentinel = u32(0xFFFFFFFE)
const tpl_float_sentinel = u32(0xFFFFFFFD)
const tpl_max_window = 1536
const tpl_max_lines = 48
const tpl_max_period = 16
const tpl_max_future_periods = 24
const tpl_max_digits = 12
const tpl_max_frac_digits = 6

// DigitVocabMap holds single-digit ('0'..'9'), hex, and control token IDs resolved once
// from the loaded tokenizer vocabulary for zero-allocation numeric template extrapolation.
pub struct DigitVocabMap {
pub:
	digit_toks          [10]u32
	tok_to_digit        map[u32]int
	tok_to_int          map[u32]i64
	int_to_tok          map[i64]u32
	is_hex_tok          map[u32]bool
	newline_tok         u32
	minus_tok           u32
	hash_tok            u32
	dot_tok             u32
	has_minus           bool
	has_hash            bool
	has_dot             bool
	inline_after_delims []u32
	inline_before_delims []u32
	ready               bool
}

pub struct TemplateProposal {
pub:
	draft             []u32
	matched_periods   int
	slot_count        int
	period_len        int
	has_nonconst_slot bool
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

fn is_pure_ascii_hex(s string) bool {
	if s.len == 0 || s.len > 6 {
		return false
	}
	for ch in s.bytes() {
		is_d := ch >= `0` && ch <= `9`
		is_lo := ch >= `a` && ch <= `f`
		is_hi := ch >= `A` && ch <= `F`
		if !is_d && !is_lo && !is_hi {
			return false
		}
	}
	return true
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
	mut newline_tok := u32(0)
	mut has_nl := false
	mut minus_tok := u32(0)
	mut has_minus := false
	mut hash_tok := u32(0)
	mut has_hash := false
	mut dot_tok := u32(0)
	mut has_dot := false
	mut inline_after := []u32{}
	mut inline_before := []u32{}

	for id_i, s in vocab_strs {
		if s.len == 0 {
			continue
		}
		tid := u32(id_i)
		if is_pure_ascii_hex(s) {
			hex_tok[tid] = true
		}
		if s == '/>' || s == '"/>' || s == '>' || s == ', ' {
			inline_after << tid
		} else if s == '<' || s == ' L ' || s == ' C ' {
			inline_before << tid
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
		digit_toks:           digit_toks
		tok_to_digit:         t2d
		tok_to_int:           t2i
		int_to_tok:           i2t
		is_hex_tok:           hex_tok
		newline_tok:          newline_tok
		minus_tok:            minus_tok
		hash_tok:             hash_tok
		dot_tok:              dot_tok
		has_minus:            has_minus
		has_hash:             has_hash
		has_dot:              has_dot
		inline_after_delims:  inline_after
		inline_before_delims: inline_before
		ready:                all_digits_ok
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
	tp := te.propose(tokens, dmap, tpl_cap)
	if tp.draft.len < 6 {
		return []u32{}
	}
	tpl_agree := leading_match_len(tp.draft, mtp_cand)
	sam_agree := if used_replay { leading_match_len(replay_draft, mtp_cand) } else { 0 }
	ok := if !used_replay {
		te.streak >= 1
			|| (mtp_cand.len >= 1 && tpl_agree >= 1
				&& (tp.matched_periods >= 3 || mtp_cand.len < 2 || tpl_agree >= 2))
			|| (mtp_cand.len == 0 && tp.matched_periods >= 3)
	} else {
		tp.has_nonconst_slot && full_copy_streak < 2
			&& (te.streak >= 1 || (mtp_cand.len >= 2 && tpl_agree > sam_agree && tpl_agree >= 2))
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
	if accepted >= 4 && accepted * 5 >= proposed * 3 {
		te.streak++
		te.cap = contracts.next_replay_ladder_width(te.cap, max_tokens)
	} else if accepted < 4 || accepted * 5 < proposed * 2 {
		te.streak = 0
		te.cap = 63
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

fn pow10_i64(n int) i64 {
	mut p := i64(1)
	for _ in 0 .. n {
		p *= 10
	}
	return p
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
		if dmap.has_hash && tid == dmap.hash_tok {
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

fn split_trailing_lines(tokens []u32, newline_tok u32) ([][]u32, []u32) {
	win_start := if tokens.len > tpl_max_window { tokens.len - tpl_max_window } else { 0 }
	win := tokens[win_start..]
	mut lines := [][]u32{}
	mut start := 0
	for i, tid in win {
		if tid == newline_tok {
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
		if blk.skeleton == last_blk.skeleton && blk.vals.len == last_blk.vals.len
			&& blk.float_vals.len == last_blk.float_vals.len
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
		if pr.detected {
			slot_preds[s] = pr.predictions
			slot_ok[s] = true
			if pr.degree == 0 {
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
		step := chrono[1].vals[s] - chrono[0].vals[s]
		if step != 0 && step >= -1000 && step <= 1000
			&& (const_slots >= 1 || last_blk.skeleton.len >= 10 || (is_inline && last_blk.skeleton.len >= 4)) {
			mut preds := []i64{cap: tpl_max_future_periods}
			mut cur := chrono[1].vals[s]
			for _ in 0 .. tpl_max_future_periods {
				cur += step
				preds << cur
			}
			slot_preds[s] = preds
			slot_ok[s] = true
			has_nonconst = true
		}
	}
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
			scale := pow10_i64(max_fd - chrono[ci].float_fracs[fs])
			f_vals << chrono[ci].float_vals[fs] * scale
		}
		pr := predict_poly_progression(f_vals, tpl_max_future_periods)
		if pr.detected {
			float_preds[fs] = pr.predictions
			float_ok[fs] = true
			if pr.degree == 0 {
				const_slots++
			} else {
				has_nonconst = true
			}
		} else if k == 2 {
			step := f_vals[1] - f_vals[0]
			max_step := i64(1000) * pow10_i64(max_fd)
			if step != 0 && step >= -max_step && step <= max_step
				&& (const_slots >= 1 || last_blk.skeleton.len >= 6 || is_inline) {
				mut preds := []i64{cap: tpl_max_future_periods}
				mut cur := f_vals[1]
				for _ in 0 .. tpl_max_future_periods {
					cur += step
					preds << cur
				}
				float_preds[fs] = preds
				float_ok[fs] = true
				has_nonconst = true
			}
		}
	}
	n_hex := last_blk.hex_runs.len
	mut hex_ok := []bool{len: n_hex}
	mut hex_cycle := []int{len: n_hex, init: 1}
	for h in 0 .. n_hex {
		ref_run := chrono[0].hex_runs[h]
		mut is_const := true
		for ci in 1 .. k {
			if chrono[ci].hex_runs[h] != ref_run {
				is_const = false
				break
			}
		}
		if is_const {
			hex_ok[h] = true
			hex_cycle[h] = 1
			continue
		}
		for pc in [2, 3, 4] {
			if k < pc + 1 {
				continue
			}
			mut cyc_ok := true
			for ci in pc .. k {
				if chrono[ci].hex_runs[h] != chrono[ci - pc].hex_runs[h] {
					cyc_ok = false
					break
				}
			}
			if cyc_ok {
				hex_ok[h] = true
				hex_cycle[h] = pc
				has_nonconst = true
				break
			}
		}
	}
	mut all_ok := true
	for ok in slot_ok {
		if !ok {
			all_ok = false
			break
		}
	}
	if all_ok {
		for ok in float_ok {
			if !ok {
				all_ok = false
				break
			}
		}
	}
	if all_ok {
		for ok in hex_ok {
			if !ok {
				all_ok = false
				break
			}
		}
	}
	target_len := eff_cap + cur_partial.len
	mut out := []u32{cap: target_len + 32}
	n_emit := if all_ok { tpl_max_future_periods } else { 1 }
	for fi in 0 .. n_emit {
		mut s_idx := 0
		mut f_idx := 0
		mut h_idx := 0
		mut stopped := false
		for tok in last_blk.skeleton {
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
				out << chrono[(k + fi) % pc].hex_runs[h_idx]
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
			return TemplateProposal{}, false
		}
		out = out[cur_partial.len..].clone()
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

pub fn (te &TemplateExtrapolator) propose(tokens []u32, dmap &DigitVocabMap, max_draft int) TemplateProposal {
	if !dmap.ready || tokens.len < 8 || max_draft <= 0 {
		return TemplateProposal{}
	}
	eff_cap := contracts.clamp_template_extrap_width(max_draft, 511)
	if eff_cap < 4 {
		return TemplateProposal{}
	}
	lines, cur_partial := split_trailing_lines(tokens, dmap.newline_tok)
	nl_prop := evaluate_chunks(lines, cur_partial, dmap, eff_cap, false)
	if nl_prop.draft.len >= 6 {
		return nl_prop
	}
	for dt in dmap.inline_after_delims {
		chunks, partial := split_trailing_by_delim(tokens, dt, false)
		ip := evaluate_chunks(chunks, partial, dmap, eff_cap, true)
		if ip.draft.len >= 4 {
			return ip
		}
	}
	for dt in dmap.inline_before_delims {
		chunks, partial := split_trailing_by_delim(tokens, dt, true)
		ip := evaluate_chunks(chunks, partial, dmap, eff_cap, true)
		if ip.draft.len >= 4 {
			return ip
		}
	}
	num_draft := draft_numeric_tokens(tokens, dmap.tok_to_int, dmap.int_to_tok, eff_cap)
	if num_draft.len >= 4 {
		return TemplateProposal{
			draft:             num_draft
			matched_periods:   2
			slot_count:        1
			period_len:        1
			has_nonconst_slot: true
			source:            'numeric'
		}
	}
	return TemplateProposal{}
}
