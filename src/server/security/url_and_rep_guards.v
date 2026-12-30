module security

import encoding.utf8
import strings

// Minimum normalized UTF-8 byte length required before a paragraph is tracked for repetition.
const rep_dos_para_min_bytes = 24
const rep_dos_text_para_threshold = 4
const rep_dos_think_para_threshold = 8
const rep_dos_think_chunk_min_repeats = 8
const rep_dos_tail_max_period = 512
const rep_dos_tail_window_bytes = 8192
const rep_dos_max_tracked_paras = 256

// Bounded percent-decoding DoS cap: handles single-, double-, and triple-encoding
// while exiting early on the first pass that makes no changes.
const max_url_decode_passes = 3
const max_url_segment_bytes = 4096
const url_decode_overlap_bytes = 512
const max_url_nested_depth = 2

@[inline]
fn is_rep_dos_ascii_alnum(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`)
}

@[inline]
fn is_rep_dos_word_rune(r rune) bool {
	if r < 128 {
		return is_rep_dos_ascii_alnum(u8(r))
	}
	return utf8.is_letter(r) || utf8.is_number(r)
}

@[inline]
fn decode_rep_dos_utf8_seq(b0 u8, b1 u8, b2 u8, b3 u8, need int) rune {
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

fn decode_rep_dos_utf8_at(s string, pos int, end int) (rune, int) {
	b0 := s[pos]
	if b0 < 0x80 {
		return rune(b0), 1
	}
	if (b0 & 0xE0) == 0xC0 && pos + 1 < end {
		b1 := s[pos + 1]
		if (b1 & 0xC0) == 0x80 {
			r := decode_rep_dos_utf8_seq(b0, b1, 0, 0, 2)
			return r, if r == rune(0xFFFD) { 1 } else { 2 }
		}
		return rune(0xFFFD), 1
	}
	if (b0 & 0xF0) == 0xE0 && pos + 2 < end {
		b1 := s[pos + 1]
		b2 := s[pos + 2]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
			r := decode_rep_dos_utf8_seq(b0, b1, b2, 0, 3)
			return r, if r == rune(0xFFFD) { 1 } else { 3 }
		}
		return rune(0xFFFD), 1
	}
	if (b0 & 0xF8) == 0xF0 && pos + 3 < end {
		b1 := s[pos + 1]
		b2 := s[pos + 2]
		b3 := s[pos + 3]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
			r := decode_rep_dos_utf8_seq(b0, b1, b2, b3, 4)
			return r, if r == rune(0xFFFD) { 1 } else { 4 }
		}
		return rune(0xFFFD), 1
	}
	return rune(0xFFFD), 1
}

struct RepParaHasher {
mut:
	h1        u64
	h2        u64
	norm_len  int
	has_bytes bool
	has_alnum bool
	in_ws     bool
	utf8_buf  [4]u8
	utf8_len  int
	counts    map[string]int
	ring      []string
	ring_head int
}

fn (mut h RepParaHasher) track_word_byte(b u8) {
	if h.has_alnum {
		return
	}
	if b < 0x80 {
		h.utf8_len = 0
		if is_rep_dos_ascii_alnum(b) {
			h.has_alnum = true
		}
		return
	}
	if (b & 0xC0) == 0xC0 {
		if b >= 0xC2 && b <= 0xF4 {
			h.utf8_buf[0] = b
			h.utf8_len = 1
		} else {
			h.utf8_len = 0
		}
		return
	}
	if h.utf8_len > 0 && h.utf8_len < 4 {
		h.utf8_buf[h.utf8_len] = b
		h.utf8_len++
		b0 := h.utf8_buf[0]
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
			h.utf8_len = 0
			return
		}
		if h.utf8_len == need {
			r := decode_rep_dos_utf8_seq(b0, h.utf8_buf[1], h.utf8_buf[2], h.utf8_buf[3], need)
			h.utf8_len = 0
			if is_rep_dos_word_rune(r) {
				h.has_alnum = true
			}
		}
	} else {
		h.utf8_len = 0
	}
}

fn (mut h RepParaHasher) hash_byte(b u8) {
	if !h.has_bytes {
		h.h1 = u64(14695981039346656037)
		h.h2 = u64(5381)
		h.has_bytes = true
	}
	h.track_word_byte(b)
	nb := ascii_lower_byte(b)
	h.h1 ^= u64(nb)
	h.h1 *= u64(1099511628211)
	h.h2 = ((h.h2 << 5) + h.h2) + u64(nb)
	h.norm_len++
}

fn (mut h RepParaHasher) commit(thresh int) RepetitionDosResult {
	mut res := RepetitionDosResult{}
	if h.norm_len >= rep_dos_para_min_bytes && h.has_alnum {
		key := '${h.h1:016x}_${h.h2:016x}_${h.norm_len}'
		if key !in h.counts {
			if h.ring.len < rep_dos_max_tracked_paras {
				h.ring << key
			} else {
				evict := h.ring[h.ring_head]
				h.counts.delete(evict)
				h.ring[h.ring_head] = key
				h.ring_head = (h.ring_head + 1) % rep_dos_max_tracked_paras
			}
		}
		cnt := (h.counts[key] or { 0 }) + 1
		h.counts[key] = cnt
		if cnt >= thresh {
			res = RepetitionDosResult{
				detected:     true
				reason:       'repeated_paragraph_loop'
				chunk_len:    h.norm_len
				repeat_count: cnt
			}
		}
	}
	h.h1 = 0
	h.h2 = 0
	h.norm_len = 0
	h.has_bytes = false
	h.has_alnum = false
	h.in_ws = false
	h.utf8_len = 0
	return res
}

// detect_repeated_paragraph_dos detects blank-line-separated paragraphs (>= 24
// normalized chars) repeating >= thresh times in a single O(N) pass with O(1)
// ring eviction and ASCII case + whitespace normalization.
fn detect_repeated_paragraph_dos(text string, thresh int) RepetitionDosResult {
	mut h := RepParaHasher{}
	mut saw_nl := false
	n := text.len
	mut i := 0
	for i < n {
		ch := text[i]
		if ch == `\n` {
			h.utf8_len = 0
			if h.norm_len > 0 {
				h.in_ws = true
			}
			if saw_nl {
				res := h.commit(thresh)
				if res.detected {
					return res
				}
			} else {
				saw_nl = true
			}
			i++
			continue
		}
		if ch == `\r` || ch == ` ` || ch == `\t` {
			h.utf8_len = 0
			if h.norm_len > 0 {
				h.in_ws = true
			}
			i++
			continue
		}
		if h.norm_len > 0 && h.in_ws {
			h.hash_byte(` `)
		}
		saw_nl = false
		h.in_ws = false
		h.hash_byte(ch)
		i++
	}
	return h.commit(thresh)
}

fn tail_unit_has_word_content(s string, start int, length int) bool {
	mut first_rune := rune(0)
	mut has_first := false
	mut words := 0
	mut in_word := false
	end := start + length
	mut idx := start
	for idx < end {
		r, rlen := decode_rep_dos_utf8_at(s, idx, end)
		idx += rlen
		if is_rep_dos_word_rune(r) {
			if !in_word {
				in_word = true
				words++
				if words >= 2 {
					return true
				}
			}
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

// detect_periodic_tail_dos runs a bounded O(W) reversed-tail Z-array scan
// (W <= 8192 bytes) covering periods min_period..max_period (up to 512 chars).
fn detect_periodic_tail_dos(text string, min_period int, max_period int, min_reps int) RepetitionDosResult {
	mut tail_end := text.len
	for tail_end > 0 && text[tail_end - 1] in [` `, `\t`, `\r`, `\n`] {
		tail_end--
	}
	if tail_end < min_period * min_reps || min_period <= 0 || min_reps < 2 {
		return RepetitionDosResult{}
	}
	w := int_min(tail_end, rep_dos_tail_window_bytes)
	max_p := int_min(w / min_reps, max_period)
	if max_p < min_period {
		return RepetitionDosResult{}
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
		for i + zi < w && text[tail_end - 1 - zi] == text[tail_end - 1 - (i + zi)] {
			zi++
		}
		z[i] = zi
		if i + zi - 1 > r {
			l = i
			r = i + zi - 1
		}
		if i >= min_period && zi >= (min_reps - 1) * i {
			if tail_unit_has_word_content(text, tail_end - i, i) {
				return RepetitionDosResult{
					detected:     true
					reason:       'repeated_chunk_loop'
					chunk_len:    i
					repeat_count: (zi / i) + 1
				}
			}
		}
	}
	return RepetitionDosResult{}
}

// detect_repetition_dos_loop_mode detects single-token/short-phrase storms (> 2000 chars),
// blank-line-separated repeated paragraphs (>= 24 normalized chars, calibrated for text vs
// thinking), repeated 10..100-char chunks, and periodic 101..512-char tail loops in O(N).
pub fn detect_repetition_dos_loop_mode(text string, is_thinking bool) RepetitionDosResult {
	n := text.len
	min_reps := if is_thinking {
		rep_dos_think_chunk_min_repeats
	} else {
		repetition_dos_min_repeats
	}
	para_thresh := if is_thinking {
		rep_dos_think_para_threshold
	} else {
		rep_dos_text_para_threshold
	}
	if n < repetition_dos_chunk_min * min_reps {
		return RepetitionDosResult{}
	}
	// Check 1: contiguous short-unit (1..9 char) repetition storm exceeding 2000 chars.
	if n > repetition_dos_storm_threshold {
		for unit_len := 1; unit_len < repetition_dos_chunk_min; unit_len++ {
			mut run_bytes := unit_len
			mut i := unit_len
			for i < n {
				if text[i] == text[i - unit_len] {
					run_bytes++
					if run_bytes > repetition_dos_storm_threshold {
						return RepetitionDosResult{
							detected:     true
							reason:       'long_repetition_storm'
							chunk_len:    unit_len
							repeat_count: run_bytes / unit_len
						}
					}
				} else {
					run_bytes = unit_len
				}
				i++
			}
		}
	}
	// Check 2: blank-line-separated repeated paragraph (>= 24 normalized chars, O(N)).
	para_hit := detect_repeated_paragraph_dos(text, para_thresh)
	if para_hit.detected {
		return para_hit
	}
	// Check 3: repeated 10..100-char chunk appearing >= min_reps consecutively anywhere.
	max_p := int_min(n / min_reps, repetition_dos_chunk_max)
	for p := repetition_dos_chunk_min; p <= max_p; p++ {
		mut match_run := 0
		need := p * (min_reps - 1)
		for i := p; i < n; i++ {
			if text[i] == text[i - p] {
				match_run++
				if match_run >= need {
					return RepetitionDosResult{
						detected:     true
						reason:       'repeated_chunk_loop'
						chunk_len:    p
						repeat_count: (match_run / p) + 1
					}
				}
			} else {
				match_run = 0
			}
		}
	}
	// Check 4: extended 101..512-char periodic tail loop via bounded O(W) Z-array.
	return detect_periodic_tail_dos(text, repetition_dos_chunk_max + 1, rep_dos_tail_max_period,
		min_reps)
}

@[inline]
fn url_hex_nibble(b u8) int {
	if b >= `0` && b <= `9` {
		return int(b - `0`)
	}
	if b >= `a` && b <= `f` {
		return int(b - `a` + 10)
	}
	if b >= `A` && b <= `F` {
		return int(b - `A` + 10)
	}
	return -1
}

fn percent_decode_once_safe(s string) (string, bool) {
	if !s.contains('%') {
		return s, false
	}
	mut sb := strings.new_builder(s.len)
	mut changed := false
	mut i := 0
	n := s.len
	for i < n {
		if s[i] == `%` && i + 2 < n {
			hi := url_hex_nibble(s[i + 1])
			lo := url_hex_nibble(s[i + 2])
			if hi >= 0 && lo >= 0 {
				sb.write_u8(u8((hi << 4) | lo))
				changed = true
				i += 3
				continue
			}
		}
		sb.write_u8(s[i])
		i++
	}
	if !changed {
		return s, false
	}
	return sb.str(), true
}

fn percent_decode_bounded(s string, max_passes int, max_len int) string {
	if s.len == 0 || !s.contains('%') || max_passes <= 0 {
		return s
	}
	mut cur := if max_len > 0 && s.len > max_len { s[..max_len] } else { s }
	for _ in 0 .. max_passes {
		next, changed := percent_decode_once_safe(cur)
		if !changed {
			break
		}
		cur = next
	}
	return cur
}

// Fast-path guard avoiding SecretScrubber.entries cloning/sorting on clean values.
fn maybe_redact_core_secrets(text string, scrubber &SecretScrubber) string {
	if text.len == 0 {
		return text
	}
	mut has_entry_hit := false
	if scrubber != unsafe { nil } {
		for secret in scrubber.entries {
			if secret.len >= scrubber.min_secret_len && text.contains(secret) {
				has_entry_hit = true
				break
			}
		}
	}
	mut has_pattern_hint := false
	if text.len >= 12 {
		low := ascii_lower_str(text)
		has_pattern_hint = low.contains('bearer') || low.contains('basic')
			|| low.contains('sk_live_') || low.contains('sk_test_') || low.contains('rk_live_')
			|| low.contains('sk-') || low.contains('akia') || low.contains('asia')
			|| low.contains('aiza') || low.contains('ghp_') || low.contains('gho_')
			|| low.contains('ghu_') || low.contains('ghs_') || low.contains('ghr_')
			|| low.contains('github_pat_') || low.contains('xox') || low.contains('-----begin ')
		if !has_pattern_hint && text.len >= 13 {
			mut digits := 0
			for b in text.bytes() {
				if b >= `0` && b <= `9` {
					digits++
					if digits >= 13 {
						has_pattern_hint = true
						break
					}
				} else if b != `-` && b != ` ` {
					digits = 0
				}
			}
		}
	}
	if !has_entry_hit && !has_pattern_hint {
		return text
	}
	eff_scrubber := if has_entry_hit { scrubber } else { unsafe { nil } }
	return redact_core_secrets(text, eff_scrubber)
}

@[inline]
fn is_url_scheme_char(b u8) bool {
	return (b >= `a` && b <= `z`) || (b >= `A` && b <= `Z`) || (b >= `0` && b <= `9`) || b == `+`
		|| b == `.` || b == `-`
}

@[inline]
fn is_url_stop_byte(b u8) bool {
	return b <= 0x20 || b == `"` || b == `'` || b == `<` || b == `>` || b == `)` || b == `\``
		|| b == `{` || b == `}`
}

// Scan URL end preserving RFC 3986 IPv6 `[...]` brackets, `;`, `,`, and `\` inside
// userinfo/query values while trimming trailing prose punctuation (`,`, `;`, unmatched `]`).
fn scan_url_span_end(text string, start int, stop_at_amp bool) int {
	n := text.len
	mut j := start
	mut bracket_depth := 0
	for j < n {
		b := text[j]
		if is_url_stop_byte(b) || (stop_at_amp && b == `&`) {
			break
		}
		if b == `\\` && j + 1 < n && (text[j + 1] == `"` || text[j + 1] == `'`) {
			break
		}
		if b == `[` {
			bracket_depth++
		} else if b == `]` {
			if bracket_depth == 0 {
				break
			}
			bracket_depth--
		}
		j++
	}
	for j > start && (text[j - 1] == `,` || text[j - 1] == `;`) {
		j--
	}
	return j
}

fn find_url_scheme_start(text string, sep_pos int) int {
	mut start := sep_pos
	mut walked := 0
	for start > 0 && walked < 16 && is_url_scheme_char(text[start - 1]) {
		start--
		walked++
	}
	if start >= sep_pos {
		return -1
	}
	first := text[start]
	if !((first >= `a` && first <= `z`) || (first >= `A` && first <= `Z`)) {
		return -1
	}
	return start
}

const enc_at_tokens = ['%252540', '%2540', '%40']
const enc_scheme_tokens = ['%25253a%25252f%25252f', '%253a%252f%252f', '%3a%2f%2f']
const enc_query_tokens = ['%25253f', '%253f', '%3f']
const enc_semi_tokens = ['%25253b', '%253b', '%3b']

fn find_earliest_ci_token(low string, tokens []string) (int, int) {
	mut best_idx := -1
	mut best_len := 0
	for tok in tokens {
		idx := low.index(tok) or { continue }
		if best_idx < 0 || idx < best_idx || (idx == best_idx && tok.len > best_len) {
			best_idx = idx
			best_len = tok.len
		}
	}
	return best_idx, best_len
}

fn is_scheme_relative_url_at(text string, pos int) bool {
	n := text.len
	if pos + 2 >= n || text[pos] != `/` || text[pos + 1] != `/` {
		return false
	}
	if pos > 0 {
		prev := text[pos - 1]
		if prev == `:` || prev == `/` || !(prev <= 0x20 || prev in [`"`, `'`, `(`, `=`, `<`, `{`,
			`[`, `,`, `;`, `\``]) {
			return false
		}
	}
	nxt := text[pos + 2]
	if is_url_stop_byte(nxt) || nxt == `/` || nxt == `*` || nxt == `]` {
		return false
	}
	mut auth_end := pos + 2
	for auth_end < n && !is_url_stop_byte(text[auth_end]) && text[auth_end] !in [`/`, `?`, `#`] {
		auth_end++
	}
	auth := text[pos + 2..auth_end]
	if auth.contains('@') || auth.contains('.') || auth.contains(':') {
		return true
	}
	if !auth.contains('%') {
		return false
	}
	low_auth := ascii_lower_str(auth)
	idx, _ := find_earliest_ci_token(low_auth, enc_at_tokens)
	return idx >= 0
}

fn match_encoded_scheme_sep(text string, pos int) int {
	if text[pos] != `%` {
		return 0
	}
	for tok in enc_scheme_tokens {
		if pos + tok.len <= text.len && ascii_eq_ignore_case_at(text, pos, tok) {
			return tok.len
		}
	}
	return 0
}

fn is_sensitive_url_param(name_low string, decoded_val string) bool {
	if decoded_val.len == 0 || decoded_val.starts_with('[REDACTED') {
		return false
	}
	return match name_low {
		'password', 'passwd', 'pwd', 'client_secret', 'api_key', 'apikey', 'x-api-key',
		'access_token', 'refresh_token', 'id_token', 'private_key', 'authorization',
		'x-amz-signature', 'x-amz-security-token' {
			true
		}
		'token', 'secret', 'auth', 'pass', 'sig', 'signature', 'sas' {
			decoded_val.len >= 4
		}
		else {
			false
		}
	}
}

fn redact_url_authority(auth string) (string, bool) {
	if auth.len == 0 {
		return auth, false
	}
	last_at := auth.last_index_u8(`@`)
	if last_at > 0 {
		if auth[..last_at] == '[REDACTED_SECRET]' {
			return auth, false
		}
		return '[REDACTED_SECRET]' + auth[last_at..], true
	}
	mut enc_at := -1
	mut i := 0
	for i + 2 < auth.len {
		if auth[i] == `%` {
			mut matched_len := 0
			for tok in enc_at_tokens {
				if i + tok.len <= auth.len && ascii_eq_ignore_case_at(auth, i, tok) {
					matched_len = tok.len
					break
				}
			}
			if matched_len > 0 {
				enc_at = i
				i += matched_len
				continue
			}
		}
		i++
	}
	if enc_at > 0 {
		if auth[..enc_at] == '[REDACTED_SECRET]' {
			return auth, false
		}
		return '[REDACTED_SECRET]' + auth[enc_at..], true
	}
	return auth, false
}

fn split_url_amp_and_semi_kv(seg string) ([]string, []u8) {
	mut parts := []string{}
	mut seps := []u8{}
	mut start := 0
	mut i := 0
	for i < seg.len {
		ch := seg[i]
		if ch == `&` {
			parts << seg[start..i]
			seps << `&`
			start = i + 1
		} else if ch == `;` {
			mut next_sep := seg.len
			for k := i + 1; k < seg.len; k++ {
				if seg[k] == `&` || seg[k] == `;` {
					next_sep = k
					break
				}
			}
			if seg[i + 1..next_sep].contains('=') {
				parts << seg[start..i]
				seps << `;`
				start = i + 1
			}
		}
		i++
	}
	parts << seg[start..]
	return parts, seps
}

fn snap_percent_boundary(s string, pos int) int {
	mut p := pos
	// Snap back past incomplete UTF-8 continuation bytes.
	mut u := 0
	for p > 0 && u < 3 && (s[p] & 0xC0) == 0x80 {
		p--
		u++
	}
	// Snap back before any '%' starting a single/double/triple escape straddling p (<= 7 bytes).
	for back := 1; back <= 7 && p - back >= 0; back++ {
		idx := p - back
		if s[idx] == `%` {
			mut only_esc := true
			for k := idx + 1; k < p; k++ {
				b := s[k]
				if b != `%` && url_hex_nibble(b) < 0 {
					only_esc = false
					break
				}
			}
			if only_esc {
				p = idx
				break
			}
		}
	}
	return p
}

fn find_trailing_secret_or_url_start(raw string, pos int, win_end int) int {
	scan_start := int_max(pos + 1, win_end - url_decode_overlap_bytes)
	scan_end := int_min(raw.len, win_end + 32)
	tail := raw[scan_start..scan_end]
	if tail.len == 0 {
		return -1
	}
	mut best := -1
	if p_lit := tail.index('://') {
		s_idx := find_url_scheme_start(raw, scan_start + p_lit)
		if s_idx > pos && s_idx < win_end && (best < 0 || s_idx < best) {
			best = s_idx
		}
	}
	if tail.contains('%') {
		low_tail := ascii_lower_str(tail)
		enc_idx, _ := find_earliest_ci_token(low_tail, enc_scheme_tokens)
		if enc_idx >= 0 {
			s_idx := find_url_scheme_start(raw, scan_start + enc_idx)
			if s_idx > pos && s_idx < win_end && (best < 0 || s_idx < best) {
				best = s_idx
			}
		}
	}
	return best
}

fn choose_window_end(raw string, pos int, max_win int) int {
	raw_end := int_min(pos + max_win, raw.len)
	if raw_end >= raw.len {
		return raw.len
	}
	min_delim := pos + max_win / 2
	for k := raw_end - 1; k >= min_delim; k-- {
		ch := raw[k]
		if ch == `&` || ch == `;` || ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n`
			|| ch == `|` || ch == `"` || ch == `'` {
			return k + 1
		}
	}
	trail_start := find_trailing_secret_or_url_start(raw, pos, raw_end)
	if trail_start > pos {
		return trail_start
	}
	snapped := snap_percent_boundary(raw, raw_end)
	if snapped <= pos {
		return raw_end
	}
	return snapped
}

fn redact_nested_query_or_frag(cur string, scrubber &SecretScrubber, nested_depth int) (string, bool) {
	q_pos := cur.index_u8(`?`)
	h_pos := cur.index_u8(`#`)
	if q_pos >= 0 && (h_pos < 0 || q_pos < h_pos) {
		q_end := if h_pos >= 0 { h_pos } else { cur.len }
		mut out_s := cur
		mut changed := false
		kv_v, kv_ch := redact_url_kv_pairs(cur[q_pos + 1..q_end], scrubber, nested_depth)
		if kv_ch {
			out_s = cur[..q_pos + 1] + kv_v + cur[q_end..]
			changed = true
		}
		if h_pos >= 0 {
			new_h := if changed { q_pos + 1 + kv_v.len } else { h_pos }
			f_v, f_ch := redact_url_kv_pairs(out_s[new_h + 1..], scrubber, nested_depth)
			if f_ch {
				out_s = out_s[..new_h + 1] + f_v
				changed = true
			}
		}
		return out_s, changed
	}
	if h_pos >= 0 {
		f_v, f_ch := redact_url_kv_pairs(cur[h_pos + 1..], scrubber, nested_depth)
		if f_ch {
			return cur[..h_pos + 1] + f_v, true
		}
	} else if cur.contains('=') {
		return redact_url_kv_pairs(cur, scrubber, nested_depth)
	}
	return cur, false
}

fn scrub_decoded_fragment(raw string, scrubber &SecretScrubber, nested_depth int, check_kv bool) (string, bool) {
	dec := percent_decode_bounded(raw, max_url_decode_passes, 0)
	mut cur := dec
	mut ch := false
	if nested_depth < max_url_nested_depth {
		nested_v, nested_ch := redact_url_credentials_inner(cur, scrubber, nested_depth + 1)
		if nested_ch {
			cur = nested_v
			ch = true
		}
		if check_kv {
			kv_v, kv_ch := redact_nested_query_or_frag(cur, scrubber, nested_depth + 1)
			if kv_ch {
				cur = kv_v
				ch = true
			}
		}
	}
	core_v := maybe_redact_core_secrets(cur, scrubber)
	if core_v != cur {
		cur = core_v
		ch = true
	}
	if !ch {
		return raw, false
	}
	return cur, true
}

// Slide <= 4096-byte windows with delimiter-aware / trailing-URL-aware cuts and overlap
// so secrets straddling byte 4096 (even when an earlier hit triggers in the same window)
// are caught and trailing bytes are never dropped or truncated.
fn scrub_url_segment_windowed(raw string, scrubber &SecretScrubber, nested_depth int, check_kv bool) (string, bool) {
	if raw.len <= max_url_segment_bytes {
		return scrub_decoded_fragment(raw, scrubber, nested_depth, check_kv)
	}
	mut sb := strings.new_builder(raw.len)
	mut pos := 0
	mut changed := false
	for pos < raw.len {
		win_end := choose_window_end(raw, pos, max_url_segment_bytes)
		chunk := raw[pos..win_end]
		red_chunk, c_ch := scrub_decoded_fragment(chunk, scrubber, nested_depth, check_kv)
		if c_ch {
			sb.write_string(red_chunk)
			changed = true
			pos = win_end
			continue
		}
		if win_end >= raw.len {
			sb.write_string(chunk)
			break
		}
		mut adv_end := win_end - url_decode_overlap_bytes
		if adv_end <= pos {
			adv_end = win_end
		} else {
			adv_end = snap_percent_boundary(raw, adv_end)
			if adv_end <= pos {
				adv_end = win_end
			}
		}
		sb.write_string(raw[pos..adv_end])
		pos = adv_end
	}
	if !changed {
		return raw, false
	}
	return sb.str(), true
}

fn redact_url_kv_pairs(seg string, scrubber &SecretScrubber, nested_depth int) (string, bool) {
	if seg.len == 0 {
		return seg, false
	}
	parts, seps := split_url_amp_and_semi_kv(seg)
	mut changed := false
	mut out := []string{cap: parts.len}
	for part in parts {
		eq := part.index_u8(`=`)
		if eq < 0 {
			if part.contains('%') {
				red_p, p_ch := scrub_url_segment_windowed(part, scrubber, nested_depth, true)
				if p_ch {
					out << red_p
					changed = true
					continue
				}
			} else if nested_depth < max_url_nested_depth && (part.contains('://')
				|| part.contains('//')) {
				red_p, p_ch := redact_url_credentials_inner(part, scrubber, nested_depth + 1)
				if p_ch {
					out << red_p
					changed = true
					continue
				}
			}
			out << part
			continue
		}
		raw_key := part[..eq]
		raw_val := part[eq + 1..]
		dec_key := ascii_lower_str(percent_decode_bounded(raw_key, max_url_decode_passes, 256))
		dec_val_head := if raw_val.len <= 128 {
			percent_decode_bounded(raw_val, max_url_decode_passes, 0)
		} else {
			raw_val
		}
		hash_in_key := dec_key.index_u8(`#`)
		eff_key := if hash_in_key >= 0 { dec_key[hash_in_key + 1..] } else { dec_key }
		if is_sensitive_url_param(dec_key, dec_val_head)
			|| (hash_in_key >= 0 && is_sensitive_url_param(eff_key, dec_val_head)) {
			out << '${raw_key}=[REDACTED_SECRET]'
			changed = true
			continue
		}
		if raw_val.len > 0 && raw_val.contains('%') {
			red_v, v_ch := scrub_url_segment_windowed(raw_val, scrubber, nested_depth, true)
			if v_ch {
				out << '${raw_key}=${red_v}'
				changed = true
				continue
			}
		} else if nested_depth < max_url_nested_depth && (raw_val.contains('://')
			|| raw_val.contains('//') || raw_val.contains('?') || raw_val.contains('#')) {
			mut cur_v := raw_val
			mut v_ch := false
			nested_v, nested_ch := redact_url_credentials_inner(cur_v, scrubber, nested_depth + 1)
			if nested_ch {
				cur_v = nested_v
				v_ch = true
			}
			kv_v, kv_ch := redact_nested_query_or_frag(cur_v, scrubber, nested_depth + 1)
			if kv_ch {
				cur_v = kv_v
				v_ch = true
			}
			if v_ch {
				out << '${raw_key}=${cur_v}'
				changed = true
				continue
			}
		}
		out << part
	}
	if !changed {
		return seg, false
	}
	mut sb := strings.new_builder(seg.len)
	for i, part in out {
		sb.write_string(part)
		if i < seps.len {
			sb.write_u8(seps[i])
		}
	}
	return sb.str(), true
}

fn redact_url_path_encoded_query_or_matrix(path string, scrubber &SecretScrubber, nested_depth int) (string, bool) {
	if path.len == 0 {
		return path, false
	}
	if path.contains('%') {
		low_p := ascii_lower_str(path)
		enc_q, enc_q_len := find_earliest_ci_token(low_p, enc_query_tokens)
		enc_s, enc_s_len := find_earliest_ci_token(low_p, enc_semi_tokens)
		if enc_q >= 0 && (enc_s < 0 || enc_q < enc_s) {
			red_q, q_ch := scrub_url_segment_windowed(path[enc_q + enc_q_len..], scrubber,
				nested_depth, true)
			if q_ch {
				return '${path[..enc_q]}?${red_q}', true
			}
		} else if enc_s >= 0 {
			red_s, s_ch := scrub_url_segment_windowed(path[enc_s + enc_s_len..], scrubber,
				nested_depth, true)
			if s_ch {
				return '${path[..enc_s]};${red_s}', true
			}
		}
	}
	semi := path.index_u8(`;`)
	if semi >= 0 && path[semi + 1..].contains('=') {
		new_m, m_ch := redact_url_kv_pairs(path[semi + 1..], scrubber, nested_depth)
		if m_ch {
			return '${path[..semi]};${new_m}', true
		}
	}
	return path, false
}

fn redact_single_url_span(url string, scrubber &SecretScrubber, nested_depth int) (string, bool) {
	mut after := 0
	if sep := url.index('://') {
		after = sep + 3
	} else if url.starts_with('//') {
		after = 2
	} else {
		return url, false
	}
	mut auth_end := url.len
	for k := after; k < url.len; k++ {
		if url[k] == `/` || url[k] == `?` || url[k] == `#` {
			auth_end = k
			break
		}
	}
	new_auth, auth_ch := redact_url_authority(url[after..auth_end])
	mut q_idx := -1
	mut f_idx := -1
	for k := auth_end; k < url.len; k++ {
		if url[k] == `?` && q_idx < 0 {
			q_idx = k
		} else if url[k] == `#` && f_idx < 0 {
			f_idx = k
			break
		}
	}
	mut path_end := url.len
	if q_idx >= 0 {
		path_end = q_idx
	} else if f_idx >= 0 {
		path_end = f_idx
	}
	new_path, path_ch := redact_url_path_encoded_query_or_matrix(url[auth_end..path_end], scrubber,
		nested_depth)
	mut changed := auth_ch || path_ch
	mut sb := strings.new_builder(url.len)
	sb.write_string(url[..after])
	sb.write_string(new_auth)
	sb.write_string(new_path)
	if q_idx >= 0 {
		q_end := if f_idx >= 0 { f_idx } else { url.len }
		new_q, q_ch := redact_url_kv_pairs(url[q_idx + 1..q_end], scrubber, nested_depth)
		if q_ch {
			changed = true
		}
		sb.write_u8(`?`)
		sb.write_string(new_q)
	}
	if f_idx >= 0 {
		new_f, f_ch := redact_url_kv_pairs(url[f_idx + 1..], scrubber, nested_depth)
		if f_ch {
			changed = true
		}
		sb.write_u8(`#`)
		sb.write_string(new_f)
	}
	if !changed {
		return url, false
	}
	return sb.str(), true
}

fn redact_url_credentials_inner(text string, scrubber &SecretScrubber, nested_depth int) (string, bool) {
	if text.len == 0 || (!text.contains('://') && !text.contains('//') && !text.contains('%')) {
		return text, false
	}
	mut sb := strings.new_builder(text.len)
	mut plain_start := 0
	mut changed := false
	mut i := 0
	n := text.len
	for i < n {
		if text[i] == `:` && i + 3 <= n && text[i + 1] == `/` && text[i + 2] == `/` {
			start := find_url_scheme_start(text, i)
			if start >= plain_start {
				end := scan_url_span_end(text, i + 3, false)
				red_url, u_ch := redact_single_url_span(text[start..end], scrubber, nested_depth)
				if u_ch {
					sb.write_string(text[plain_start..start])
					sb.write_string(red_url)
					plain_start = end
					changed = true
				}
				i = end
				continue
			}
		} else if is_scheme_relative_url_at(text, i) {
			end := scan_url_span_end(text, i + 2, false)
			red_url, u_ch := redact_single_url_span(text[i..end], scrubber, nested_depth)
			if u_ch {
				sb.write_string(text[plain_start..i])
				sb.write_string(red_url)
				plain_start = end
				changed = true
			}
			i = end
			continue
		} else if nested_depth < max_url_nested_depth && text[i] == `%` {
			enc_len := match_encoded_scheme_sep(text, i)
			if enc_len > 0 {
				start := find_url_scheme_start(text, i)
				if start >= plain_start {
					end := scan_url_span_end(text, i + enc_len, true)
					raw_enc := text[start..end]
					red_enc, e_ch := scrub_url_segment_windowed(raw_enc, scrubber, nested_depth,
						true)
					if e_ch {
						sb.write_string(text[plain_start..start])
						sb.write_string(red_enc)
						plain_start = end
						changed = true
					}
					i = end
					continue
				}
			}
		}
		i++
	}
	if !changed {
		return text, false
	}
	if plain_start < n {
		sb.write_string(text[plain_start..])
	}
	return sb.str(), true
}

fn redact_url_credentials(text string, scrubber &SecretScrubber) string {
	red, _ := redact_url_credentials_inner(text, scrubber, 0)
	return red
}

fn is_sensitive_json_key_or_encoded(key string) bool {
	if is_sensitive_json_key(key) {
		return true
	}
	if key.contains('%') {
		return is_sensitive_json_key(percent_decode_bounded(key, max_url_decode_passes, 256))
	}
	return false
}
