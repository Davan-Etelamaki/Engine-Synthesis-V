module draft

import contracts

const tpl_slot_sentinel = u32(0xFFFFFFFF)
const tpl_max_window = 512
const tpl_max_lines = 16
const tpl_max_period = 6
const tpl_max_future_periods = 12
const tpl_max_digits = 12

// DigitVocabMap holds single-digit ('0'..'9') and control token IDs resolved once
// from the loaded tokenizer vocabulary for zero-allocation numeric template extrapolation.
pub struct DigitVocabMap {
pub:
	digit_toks  [10]u32
	tok_to_digit map[u32]int
	tok_to_int  map[u32]i64
	int_to_tok  map[i64]u32
	newline_tok u32
	minus_tok   u32
	hash_tok    u32
	has_minus   bool
	has_hash    bool
	ready       bool
}

pub struct TemplateProposal {
pub:
	draft           []u32
	matched_periods int
	slot_count      int
	period_len      int
	source          string
}

pub struct TemplateExtrapolator {
pub mut:
	streak         int
	cap            int = 15
	hits           u64
	total_proposed u64
	total_accepted u64
}

fn new_digit_vocab_map(digit_toks [10]u32, newline_tok u32, minus_tok u32, hash_tok u32) DigitVocabMap {
	mut t2d := map[u32]int{}
	mut t2i := map[u32]i64{}
	mut i2t := map[i64]u32{}
	for d in 0 .. 10 {
		tid := digit_toks[d]
		t2d[tid] = d
		t2i[tid] = i64(d)
		i2t[i64(d)] = tid
	}
	return DigitVocabMap{
		digit_toks:   digit_toks
		tok_to_digit: t2d
		tok_to_int:   t2i
		int_to_tok:   i2t
		newline_tok:  newline_tok
		minus_tok:    minus_tok
		hash_tok:     hash_tok
		has_minus:    minus_tok != 0
		has_hash:     hash_tok != 0
		ready:        true
	}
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
	mut newline_tok := u32(0)
	mut has_nl := false
	mut minus_tok := u32(0)
	mut has_minus := false
	mut hash_tok := u32(0)
	mut has_hash := false

	for id_i, s in vocab_strs {
		if s.len == 0 {
			continue
		}
		tid := u32(id_i)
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
		digit_toks:   digit_toks
		tok_to_digit: t2d
		tok_to_int:   t2i
		int_to_tok:   i2t
		newline_tok:  newline_tok
		minus_tok:    minus_tok
		hash_tok:     hash_tok
		has_minus:    has_minus
		has_hash:     has_hash
		ready:        all_digits_ok
	}
}

pub fn (mut te TemplateExtrapolator) try_propose_gated(tokens []u32, dmap &DigitVocabMap, mtp_cand []u32, eff_replay_max int) []u32 {
	tpl_cap := if te.streak >= 1 { contracts.snap_replay_width_to_bucket(te.cap, eff_replay_max) } else { 31 }
	tp := te.propose(tokens, dmap, tpl_cap)
	if tp.draft.len < 6 {
		return []u32{}
	}
	ok := te.streak >= 1
		|| (mtp_cand.len >= 1 && tp.draft[0] == mtp_cand[0]
			&& (tp.matched_periods >= 3 || mtp_cand.len < 2 || tp.draft[1] == mtp_cand[1]))
		|| (mtp_cand.len == 0 && tp.matched_periods >= 3)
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
		te.cap = 15
	}
}

struct ParsedTemplateBlock {
	skeleton []u32
	vals     []i64
	widths   []int
	zpad     []bool
}

fn decompose_template_block(block []u32, dmap &DigitVocabMap) ParsedTemplateBlock {
	mut skel := []u32{cap: block.len}
	mut vals := []i64{}
	mut widths := []int{}
	mut zpad := []bool{}
	mut i := 0
	for i < block.len {
		tid := block[i]
		// Skip hex color literals directly following '#' so '#05010f' stays literal.
		if dmap.has_hash && tid == dmap.hash_tok {
			skel << tid
			i++
			mut hex_skip := 0
			for i < block.len && hex_skip < 8 {
				if block[i] in dmap.tok_to_digit {
					skel << block[i]
					i++
					hex_skip++
				} else {
					break
				}
			}
			continue
		}
		mut neg := false
		mut dig_start := i
		if dmap.has_minus && tid == dmap.minus_tok && i + 1 < block.len
			&& block[i + 1] in dmap.tok_to_digit {
			// Only treat '-' as negative sign when not immediately preceded by a digit or slot.
			prev_is_num := skel.len > 0
				&& (skel[skel.len - 1] == tpl_slot_sentinel || skel[skel.len - 1] in dmap.tok_to_digit)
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
		skeleton: skel
		vals:     vals
		widths:   widths
		zpad:     zpad
	}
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

pub fn (te &TemplateExtrapolator) propose(tokens []u32, dmap &DigitVocabMap, max_draft int) TemplateProposal {
	if !dmap.ready || tokens.len < 8 || max_draft <= 0 {
		return TemplateProposal{}
	}
	eff_cap := contracts.clamp_template_extrap_width(max_draft, 511)
	if eff_cap < 4 {
		return TemplateProposal{}
	}
	lines, cur_partial := split_trailing_lines(tokens, dmap.newline_tok)
	if lines.len >= 2 {
		for period in 1 .. tpl_max_period + 1 {
			max_k := lines.len / period
			if max_k < 2 {
				continue
			}
			k_lim := if max_k > 6 { 6 } else { max_k }
			// Parse the most recent complete period block first.
			last_start := lines.len - period
			last_blk := decompose_template_block(concat_lines(lines, last_start, period), dmap)
			if last_blk.skeleton.len < 6 {
				continue
			}
			mut matched_blocks := [last_blk]
			for b_i := 1; b_i < k_lim; b_i++ {
				st_i := lines.len - (b_i + 1) * period
				blk := decompose_template_block(concat_lines(lines, st_i, period), dmap)
				if blk.skeleton == last_blk.skeleton && blk.vals.len == last_blk.vals.len {
					matched_blocks << blk
				} else {
					break
				}
			}
			if matched_blocks.len < 2 {
				continue
			}
			// Reverse into chronological order.
			k := matched_blocks.len
			mut chrono := []ParsedTemplateBlock{cap: k}
			for ci := k - 1; ci >= 0; ci-- {
				chrono << matched_blocks[ci]
			}
			n_slots := last_blk.vals.len
			mut slot_preds := [][]i64{len: n_slots}
			mut slot_ok := []bool{len: n_slots}
			mut const_slots := 0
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
					}
				}
			}
			// Allow 2-sample linear step when skeleton is rich or another slot is constant.
			for s in 0 .. n_slots {
				if slot_ok[s] || k != 2 {
					continue
				}
				step := chrono[1].vals[s] - chrono[0].vals[s]
				if step != 0 && step >= -1000 && step <= 1000
					&& (const_slots >= 1 || last_blk.skeleton.len >= 10) {
					mut preds := []i64{cap: tpl_max_future_periods}
					mut cur := chrono[1].vals[s]
					for _ in 0 .. tpl_max_future_periods {
						cur += step
						preds << cur
					}
					slot_preds[s] = preds
					slot_ok[s] = true
				}
			}
			mut all_slots_ok := true
			for ok in slot_ok {
				if !ok {
					all_slots_ok = false
					break
				}
			}
			target_len := eff_cap + cur_partial.len
			mut out := []u32{cap: target_len + 32}
			n_emit := if all_slots_ok { tpl_max_future_periods } else { 1 }
			for fi in 0 .. n_emit {
				mut s_idx := 0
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
					continue
				}
				out = out[cur_partial.len..].clone()
			}
			if out.len > eff_cap {
				out = out[..eff_cap].clone()
			}
			if out.len >= 6 {
				return TemplateProposal{
					draft:           out
					matched_periods: k
					slot_count:      n_slots
					period_len:      period
					source:          'template'
				}
			}
		}
	}
	// Fallback: inline polynomial numeric sequence via session_patterns.draft_numeric_tokens.
	num_draft := draft_numeric_tokens(tokens, dmap.tok_to_int, dmap.int_to_tok, eff_cap)
	if num_draft.len >= 4 {
		return TemplateProposal{
			draft:           num_draft
			matched_periods: 2
			slot_count:      1
			period_len:      1
			source:          'numeric'
		}
	}
	return TemplateProposal{}
}
