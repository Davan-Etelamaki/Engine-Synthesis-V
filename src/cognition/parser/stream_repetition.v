// Bounded dual-signal runaway prose and thinking repetition detector
// (normalized blank-line paragraphs + Z-array periodic tail suffix).
module parser

import encoding.utf8

const rep_check_interval_chars = 256
const rep_window_max_bytes = 8192
const rep_block_min_chars = 24
const rep_tail_min_period = 24
const rep_tail_phrase_chars = 60
const rep_text_block_threshold = 4
const rep_think_block_threshold = 8
const rep_text_tail_threshold = 4
const rep_think_tail_threshold = 8
const rep_max_tracked_blocks = 64

struct ProseRepetitionDetector {
mut:
	window            string
	chars_since_check int
	block_counts      map[string]int
	block_order       []string
	cur_h1            u64
	cur_h2            u64
	cur_len           int
	cur_has_alnum     bool
	cur_in_ws         bool
	cur_has_bytes     bool
	utf8_buf          [4]u8
	utf8_len          int
	pending_nl        int
	triggered         bool
}

@[inline]
fn is_rep_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
}

@[inline]
fn is_rep_word_rune(r rune) bool {
	if r < 128 {
		return is_rep_ascii_alnum(u8(r))
	}
	return utf8.is_letter(r) || utf8.is_number(r)
}

@[inline]
fn decode_utf8_bytes(b0 u8, b1 u8, b2 u8, b3 u8, need int) rune {
	mut cp := u32(0)
	if need == 2 {
		cp = (u32(b0 & 0x1F) << 6) | u32(b1 & 0x3F)
		if cp < 0x80 {
			return rune(0xFFFD)
		}
	} else if need == 3 {
		cp = (u32(b0 & 0x0F) << 12) | (u32(b1 & 0x3F) << 6) | u32(b2 & 0x3F)
		if cp < 0x800 || (cp >= 0xD800 && cp <= 0xDFFF) {
			return rune(0xFFFD)
		}
	} else if need == 4 {
		cp = (u32(b0 & 0x07) << 18) | (u32(b1 & 0x3F) << 12) | (u32(b2 & 0x3F) << 6) | u32(b3 & 0x3F)
		if cp < 0x10000 || cp > 0x10FFFF {
			return rune(0xFFFD)
		}
	} else {
		return rune(0xFFFD)
	}
	return rune(cp)
}

fn decode_rep_utf8_at(s string, pos int, end int) (rune, int) {
	b0 := s[pos]
	if b0 < 0x80 {
		return rune(b0), 1
	}
	if (b0 & 0xE0) == 0xC0 && pos + 1 < end {
		b1 := s[pos + 1]
		if (b1 & 0xC0) == 0x80 {
			r := decode_utf8_bytes(b0, b1, 0, 0, 2)
			return r, if r == rune(0xFFFD) { 1 } else { 2 }
		}
		return rune(0xFFFD), 1
	}
	if (b0 & 0xF0) == 0xE0 && pos + 2 < end {
		b1 := s[pos + 1]
		b2 := s[pos + 2]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
			r := decode_utf8_bytes(b0, b1, b2, 0, 3)
			return r, if r == rune(0xFFFD) { 1 } else { 3 }
		}
		return rune(0xFFFD), 1
	}
	if (b0 & 0xF8) == 0xF0 && pos + 3 < end {
		b1 := s[pos + 1]
		b2 := s[pos + 2]
		b3 := s[pos + 3]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
			r := decode_utf8_bytes(b0, b1, b2, b3, 4)
			return r, if r == rune(0xFFFD) { 1 } else { 4 }
		}
		return rune(0xFFFD), 1
	}
	return rune(0xFFFD), 1
}

fn (mut s ProseRepetitionDetector) track_utf8_word_byte(b u8) {
	if s.cur_has_alnum {
		return
	}
	if b < 0x80 {
		s.utf8_len = 0
		if is_rep_ascii_alnum(b) {
			s.cur_has_alnum = true
		}
		return
	}
	if (b & 0xC0) == 0xC0 {
		if b >= 0xC2 && b <= 0xF4 {
			s.utf8_buf[0] = b
			s.utf8_len = 1
		} else {
			s.utf8_len = 0
		}
		return
	}
	if s.utf8_len > 0 && s.utf8_len < 4 {
		s.utf8_buf[s.utf8_len] = b
		s.utf8_len++
		b0 := s.utf8_buf[0]
		need := if (b0 & 0xE0) == 0xC0 {
			2
		} else if (b0 & 0xF0) == 0xE0 {
			3
		} else if (b0 & 0xF8) == 0xF0 {
			4
		} else {
			0
		}
		if need == 0 {
			s.utf8_len = 0
			return
		}
		if s.utf8_len == need {
			r := decode_utf8_bytes(b0, s.utf8_buf[1], s.utf8_buf[2], s.utf8_buf[3], need)
			s.utf8_len = 0
			if is_rep_word_rune(r) {
				s.cur_has_alnum = true
			}
		}
	} else {
		s.utf8_len = 0
	}
}

fn (mut s ProseRepetitionDetector) hash_norm_byte(b u8) {
	if !s.cur_has_bytes {
		s.cur_h1 = u64(14695981039346656037)
		s.cur_h2 = u64(5381)
		s.cur_has_bytes = true
	}
	s.track_utf8_word_byte(b)
	nb := if b >= `A` && b <= `Z` { b + 32 } else { b }
	s.cur_h1 ^= u64(nb)
	s.cur_h1 *= u64(1099511628211)
	s.cur_h2 = ((s.cur_h2 << 5) + s.cur_h2) + u64(nb)
	s.cur_len++
}

fn (mut s ProseRepetitionDetector) commit_block(is_think bool) string {
	mut sig := ''
	if s.cur_len >= rep_block_min_chars && s.cur_has_alnum {
		key := '${s.cur_h1:016x}_${s.cur_h2:016x}_${s.cur_len}'
		if key !in s.block_counts && s.block_order.len >= rep_max_tracked_blocks {
			evict := s.block_order[0]
			s.block_order.delete(0)
			s.block_counts.delete(evict)
		}
		cnt := (s.block_counts[key] or { 0 }) + 1
		if key !in s.block_counts {
			s.block_order << key
		}
		s.block_counts[key] = cnt
		thresh := if is_think { rep_think_block_threshold } else { rep_text_block_threshold }
		if cnt >= thresh {
			s.triggered = true
			sig = 'repeated_block'
		}
	}
	s.cur_h1 = 0
	s.cur_h2 = 0
	s.cur_len = 0
	s.cur_has_alnum = false
	s.cur_in_ws = false
	s.cur_has_bytes = false
	s.utf8_len = 0
	return sig
}

// Require real word content (>= 2 distinct UTF-8 word runes or >= 2 words) so
// markdown dividers ('---'), rules ('==='), box-drawing ('───'), CJK punctuation ('。。。'),
// spaces, and hashes never false-positive, while CJK/Cyrillic/non-ASCII loops are caught.
fn periodic_unit_has_word_content(win string, start int, length int) bool {
	mut first_rune := rune(0)
	mut has_first := false
	mut words := 0
	mut in_word := false
	end := start + length
	mut idx := start
	for idx < end {
		r, rlen := decode_rep_utf8_at(win, idx, end)
		idx += rlen
		if is_rep_word_rune(r) {
			if !in_word {
				in_word = true
				words++
				if words >= 2 {
					return true
				}
			}
			// ASCII-only case folding for single-rune repeat suppression (non-ASCII compared verbatim).
			lr := if r >= `A` && r <= `Z` { r + 32 } else { r }
			if !has_first {
				first_rune = lr
				has_first = true
			} else if lr != first_rune {
				return true
			}
		} else {
			in_word = false
		}
	}
	return false
}

fn detect_periodic_tail(win string, min_period int, phrase_chars int, min_reps int) bool {
	n := win.len
	if min_period <= 0 || min_reps < 2 {
		return false
	}
	min_span := if min_period * min_reps > phrase_chars {
		min_period * min_reps
	} else {
		phrase_chars
	}
	if n < min_span {
		return false
	}
	w := if n < rep_window_max_bytes { n } else { rep_window_max_bytes }
	max_p := w / min_reps
	if max_p < min_period {
		return false
	}
	mut z := []int{len: max_p + 1}
	mut l := 0
	mut r := 0
	for i := 1; i <= max_p; i++ {
		mut zi := 0
		if i <= r {
			rem := r - i + 1
			zi = if z[i - l] < rem { z[i - l] } else { rem }
		}
		for i + zi < w && win[n - 1 - zi] == win[n - 1 - (i + zi)] {
			zi++
		}
		z[i] = zi
		if i + zi - 1 > r {
			l = i
			r = i + zi - 1
		}
		if i >= min_period && zi >= (min_reps - 1) * i && min_reps * i >= phrase_chars {
			if periodic_unit_has_word_content(win, n - i, i) {
				return true
			}
		}
	}
	return false
}

fn (mut s ProseRepetitionDetector) check_signals(is_think bool, is_eof bool) string {
	if s.triggered {
		return ''
	}
	// Check uncommitted partial block ONLY at EOF to avoid 256-byte mid-stream prefix false positives.
	if is_eof && s.cur_len >= rep_block_min_chars && s.cur_has_alnum {
		key := '${s.cur_h1:016x}_${s.cur_h2:016x}_${s.cur_len}'
		thresh := if is_think { rep_think_block_threshold } else { rep_text_block_threshold }
		if (s.block_counts[key] or { 0 }) + 1 >= thresh {
			s.triggered = true
			return 'repeated_block'
		}
	}
	tail_thresh := if is_think { rep_think_tail_threshold } else { rep_text_tail_threshold }
	if detect_periodic_tail(s.window, rep_tail_min_period, rep_tail_phrase_chars, tail_thresh) {
		s.triggered = true
		return 'repeated_tail'
	}
	return ''
}

fn (mut s ProseRepetitionDetector) trim_window() {
	if s.window.len <= rep_window_max_bytes {
		return
	}
	mut cut := s.window.len - rep_window_max_bytes
	for cut < s.window.len && (s.window[cut] & 0xC0) == 0x80 {
		cut++
	}
	s.window = s.window[cut..].clone()
}

fn (mut s ProseRepetitionDetector) observe(chunk string, is_think bool, is_eof bool) string {
	if s.triggered {
		return ''
	}
	mut pos := 0
	for pos < chunk.len {
		rem := rep_check_interval_chars - s.chars_since_check
		step := if rem > 0 && pos + rem < chunk.len { rem } else { chunk.len - pos }
		slice := chunk[pos..pos + step]
		s.window += slice
		s.trim_window()
		for i := 0; i < slice.len; i++ {
			ch := slice[i]
			if ch == `\n` {
				s.utf8_len = 0
				s.cur_in_ws = s.cur_len > 0
				s.pending_nl++
				if s.pending_nl >= 2 {
					sig := s.commit_block(is_think)
					if sig.len > 0 {
						return sig
					}
				}
				continue
			}
			// Normalize lone '\r', spaces, and tabs as whitespace (never fusing words across '\r').
			if ch == `\r` || ch == ` ` || ch == `\t` {
				s.utf8_len = 0
				if s.cur_len > 0 {
					s.cur_in_ws = true
				}
				continue
			}
			if s.cur_len > 0 && s.cur_in_ws {
				s.hash_norm_byte(` `)
			}
			s.pending_nl = 0
			s.cur_in_ws = false
			s.hash_norm_byte(ch)
		}
		s.chars_since_check += step
		pos += step
		if s.chars_since_check >= rep_check_interval_chars {
			s.chars_since_check = 0
			sig := s.check_signals(is_think, false)
			if sig.len > 0 {
				return sig
			}
		}
	}
	if is_eof {
		sig := s.check_signals(is_think, true)
		s.chars_since_check = 0
		if sig.len > 0 {
			return sig
		}
	}
	return ''
}

fn (mut p StreamParser) observe_rep_content(s string, in_code bool, mut out []StreamDelta) {
	if in_code || s.len == 0 || p.text_rep.triggered {
		return
	}
	sig := p.text_rep.observe(s, false, false)
	if sig.len > 0 {
		out << StreamDelta{
			error_code: 'content_repetition_loop:${sig}'
		}
	}
}

fn (mut p StreamParser) observe_rep_reasoning(s string, mut out []StreamDelta) {
	if s.len == 0 || p.think_rep.triggered {
		return
	}
	sig := p.think_rep.observe(s, true, false)
	if sig.len > 0 {
		out << StreamDelta{
			error_code: 'thinking_repetition_loop:${sig}'
		}
	}
}

fn (mut p StreamParser) observe_rep_eof(mut out []StreamDelta) {
	if !p.text_rep.triggered {
		sig := p.text_rep.observe('', false, true)
		if sig.len > 0 {
			out << StreamDelta{
				error_code: 'content_repetition_loop:${sig}'
			}
		}
	}
	if !p.think_rep.triggered {
		sig := p.think_rep.observe('', true, true)
		if sig.len > 0 {
			out << StreamDelta{
				error_code: 'thinking_repetition_loop:${sig}'
			}
		}
	}
}
