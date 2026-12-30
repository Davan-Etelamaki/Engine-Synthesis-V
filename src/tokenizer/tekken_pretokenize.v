// Scope: Exact pattern-aware pretokenization for Tekken v15 (Mistral5 / NemoChonk).
// Targets: pretokenize_tekken_spans matching tekken.json config.pattern including R-to-L 3-digit grouping.
// Invariants: zero-copy ByteSpan output partitions non-empty input with exact regex leftmost-first parity.
module tokenizer

// Exact default pretokenization regex shipped in Tekken v15 tekken.json config.pattern.
pub const tekken_v15_pattern = r'[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+'

@[inline]
fn decode_cls_at(text string, pos int) (rune, u8, int) {
	b0 := text[pos]
	if b0 < 0x80 {
		mut cls := u8(0)
		if b0 >= `a` && b0 <= `z` {
			cls = tk_cls_l_only
		} else if b0 >= `A` && b0 <= `Z` {
			cls = tk_cls_u_only
		} else if b0 >= `0` && b0 <= `9` {
			cls = tk_cls_n
		} else if b0 == ` ` || (b0 >= 0x09 && b0 <= 0x0D) {
			cls = tk_cls_ws
		}
		return rune(b0), cls, 1
	}
	r, rlen := decode_utf8_at(text, pos)
	return r, tekken_char_class(r), rlen
}

// match_u_star_l_plus matches [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+ starting at start.
// Returns end byte offset > start on match, or -1 on no match.
@[inline]
fn match_u_star_l_plus(text string, start int) int {
	mut p := start
	mut last_overlap_end := -1
	for p < text.len {
		_, cls, rlen := decode_cls_at(text, p)
		if (cls & tk_mask_u_cls) == 0 {
			break
		}
		p += rlen
		if (cls & tk_mask_ul_ov) != 0 {
			last_overlap_end = p
		}
	}
	mut p2 := p
	for p2 < text.len {
		_, cls, rlen := decode_cls_at(text, p2)
		if (cls & tk_mask_l_cls) == 0 {
			break
		}
		p2 += rlen
	}
	if p2 > p {
		return p2
	}
	if last_overlap_end > start {
		return last_overlap_end
	}
	return -1
}

// match_u_plus_l_star matches [\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]* starting at start.
// Returns end byte offset > start on match, or -1 on no match.
@[inline]
fn match_u_plus_l_star(text string, start int) int {
	mut p := start
	for p < text.len {
		_, cls, rlen := decode_cls_at(text, p)
		if (cls & tk_mask_u_cls) == 0 {
			break
		}
		p += rlen
	}
	if p == start {
		return -1
	}
	for p < text.len {
		_, cls, rlen := decode_cls_at(text, p)
		if (cls & tk_mask_l_cls) == 0 {
			break
		}
		p += rlen
	}
	return p
}

// pretokenize_non_crlf_spans splits on \r/\n runs while keeping line breaks for lossless round-trips.
fn pretokenize_non_crlf_spans(text string) []ByteSpan {
	mut spans := []ByteSpan{}
	mut pos := 0
	for pos < text.len {
		if text[pos] == `\r` || text[pos] == `\n` {
			start := pos
			for pos < text.len && (text[pos] == `\r` || text[pos] == `\n`) {
				pos++
			}
			spans << ByteSpan{
				start: start
				end:   pos
			}
			continue
		}
		start := pos
		for pos < text.len && text[pos] != `\r` && text[pos] != `\n` {
			pos++
		}
		spans << ByteSpan{
			start: start
			end:   pos
		}
	}
	return spans
}

// pretokenize_tekken_v15_spans splits text into zero-copy ByteSpan slices matching
// tekken_v15_pattern exactly with O(n) worst-case runtime (including digit and whitespace runs).
fn pretokenize_tekken_v15_spans(text string) []ByteSpan {
	if text.len == 0 {
		return []ByteSpan{}
	}
	mut spans := []ByteSpan{cap: text.len / 3 + 4}
	mut pos := 0
	mut digit_ends := []int{}
	for pos < text.len {
		r0, cls0, len0 := decode_cls_at(text, pos)
		is_pref0 := r0 != `\r` && r0 != `\n` && (cls0 & tk_mask_ln) == 0

		// Branch 1: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
		if is_pref0 && pos + len0 < text.len {
			e := match_u_star_l_plus(text, pos + len0)
			if e > pos + len0 {
				spans << ByteSpan{
					start: pos
					end:   e
				}
				pos = e
				continue
			}
		}
		e1 := match_u_star_l_plus(text, pos)
		if e1 > pos {
			spans << ByteSpan{
				start: pos
				end:   e1
			}
			pos = e1
			continue
		}

		// Branch 2: [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
		if is_pref0 && pos + len0 < text.len {
			e := match_u_plus_l_star(text, pos + len0)
			if e > pos + len0 {
				spans << ByteSpan{
					start: pos
					end:   e
				}
				pos = e
				continue
			}
		}
		e2 := match_u_plus_l_star(text, pos)
		if e2 > pos {
			spans << ByteSpan{
				start: pos
				end:   e2
			}
			pos = e2
			continue
		}

		// Branch 3 & 4: \p{N}{1,3}(?=(?:\p{N}{3})*(?!\p{N}))|\p{N}{1,2}
		// Emit the entire contiguous digit run in right-to-left groups of 3 in O(k).
		if (cls0 & tk_cls_n) != 0 {
			digit_ends.clear()
			mut dp := pos
			for dp < text.len {
				_, dcls, dlen := decode_cls_at(text, dp)
				if (dcls & tk_cls_n) == 0 {
					break
				}
				dp += dlen
				digit_ends << dp
			}
			count := digit_ends.len
			rem := count % 3
			mut first := if rem == 0 { 3 } else { rem }
			mut cur_start := pos
			mut idx := first - 1
			for idx < count {
				end_pos := digit_ends[idx]
				spans << ByteSpan{
					start: cur_start
					end:   end_pos
				}
				cur_start = end_pos
				idx += 3
			}
			pos = dp
			continue
		}

		// Branch 5:  ?[^\s\p{L}\p{N}]+[\r\n/]*
		mut p5 := if r0 == ` ` { pos + 1 } else { pos }
		if p5 < text.len {
			_, cls5, len5 := decode_cls_at(text, p5)
			if (cls5 & tk_mask_wsln) == 0 {
				p5 += len5
				for p5 < text.len {
					_, c, cl := decode_cls_at(text, p5)
					if (c & tk_mask_wsln) != 0 {
						break
					}
					p5 += cl
				}
				for p5 < text.len {
					b := text[p5]
					if b == `\r` || b == `\n` || b == `/` {
						p5++
					} else {
						break
					}
				}
				spans << ByteSpan{
					start: pos
					end:   p5
				}
				pos = p5
				continue
			}
		}

		// Branches 6, 7, 8: \s*[\r\n]+ | \s+(?!\S) | \s+
		if (cls0 & tk_cls_ws) != 0 {
			mut wp := pos
			mut prev_wp := pos
			mut last_crlf_end := -1
			for wp < text.len {
				wr, wcls, wlen := decode_cls_at(text, wp)
				if (wcls & tk_cls_ws) == 0 {
					break
				}
				prev_wp = wp
				wp += wlen
				if wr == `\r` || wr == `\n` {
					last_crlf_end = wp
				}
			}
			// Branch 6: \s*[\r\n]+
			if last_crlf_end > pos {
				spans << ByteSpan{
					start: pos
					end:   last_crlf_end
				}
				pos = last_crlf_end
				continue
			}
			// Branch 7: \s+(?!\S)
			if wp == text.len {
				spans << ByteSpan{
					start: pos
					end:   wp
				}
				pos = wp
				continue
			}
			if prev_wp > pos {
				spans << ByteSpan{
					start: pos
					end:   prev_wp
				}
				pos = prev_wp
				continue
			}
			// Branch 8: \s+
			spans << ByteSpan{
				start: pos
				end:   wp
			}
			pos = wp
			continue
		}

		// Unmatched single code point safety advance (all valid Unicode matches above).
		spans << ByteSpan{
			start: pos
			end:   pos + len0
		}
		pos += len0
	}
	return spans
}

fn is_supported_tekken_pattern(pattern string) bool {
	return pattern.len == 0 || pattern == r'[^\r\n]+' || pattern == '[^\r\n]+'
		|| pattern == tekken_v15_pattern
}

// pretokenize_tekken_spans_checked dispatches exact pretokenization based on tekken.json config.pattern
// and returns an error instead of panicking on unsupported patterns.
fn pretokenize_tekken_spans_checked(text string, pattern string) ![]ByteSpan {
	if !is_supported_tekken_pattern(pattern) {
		return error('tekken_pretokenize: unsupported pretokenize pattern: ${pattern}')
	}
	if text.len == 0 {
		return []ByteSpan{}
	}
	if pattern.len == 0 {
		return [ByteSpan{
			start: 0
			end:   text.len
		}]
	}
	if pattern == r'[^\r\n]+' || pattern == '[^\r\n]+' {
		return pretokenize_non_crlf_spans(text)
	}
	return pretokenize_tekken_v15_spans(text)
}

// pretokenize_tekken_spans dispatches exact pretokenization based on tekken.json config.pattern.
fn pretokenize_tekken_spans(text string, pattern string) ![]ByteSpan {
	return pretokenize_tekken_spans_checked(text, pattern)
}
