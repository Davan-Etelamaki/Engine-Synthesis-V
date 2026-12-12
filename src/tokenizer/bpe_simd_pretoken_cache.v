module tokenizer

import math.bits

// ============================================================================
// 1. Length-Bucketed JSON Freetext Token Cache (O(V/32) minLength/maxLength)
// ============================================================================

pub enum JsonFreetextClass {
	disallowed
	regular
	quote_closing
}

// classify_json_freetext_token partitions vocabulary tokens into context-independent
// JSON string freetext classes:
// - disallowed: empty, contains control byte < 0x20, contains backslash '\' (escape FSM),
//   or contains '"' before the final byte.
// - quote_closing: legal freetext bytes ending with '"'.
// - regular: legal freetext bytes not ending with '"'.
pub fn classify_json_freetext_token(tok string) JsonFreetextClass {
	if tok.len == 0 {
		return .disallowed
	}
	last_idx := tok.len - 1
	for i := 0; i < tok.len; i++ {
		b := tok[i]
		if b < 0x20 || b == `\\` {
			return .disallowed
		}
		if b == `"` && i != last_idx {
			return .disallowed
		}
	}
	if tok[last_idx] == `"` {
		return .quote_closing
	}
	return .regular
}

pub struct JsonFreetextTokenCache {
pub:
	vocab_size    int
	word_count    int
	max_token_len int
	regular_masks [][]u32 // [len][word] cumulative mask for regular tokens with |t| <= len
	quote_masks   [][]u32 // [len][word] cumulative mask for quote-closing tokens with |t| <= len
	residual_mask []u32   // tokens containing '\' that require residual escape-FSM traversal
}

// new_json_freetext_token_cache precomputes cumulative packed u32 bitmasks per token
// length bucket once at tokenizer load so minLength/maxLength JSON string masks
// compile in O(V/32) bitwise operations.
pub fn new_json_freetext_token_cache(vocab []string) JsonFreetextTokenCache {
	vocab_size := vocab.len
	word_count := (vocab_size + 31) / 32
	mut max_len := 1
	mut classes := []JsonFreetextClass{len: vocab_size, init: .disallowed}
	mut residual := []u32{len: word_count, init: u32(0)}

	for id, tok in vocab {
		cls := classify_json_freetext_token(tok)
		classes[id] = cls
		if cls != .disallowed {
			if tok.len > max_len {
				max_len = tok.len
			}
		} else if tok.len > 0 {
			// Flag tokens containing '\' (without unescaped control chars) as residual escape candidates.
			mut has_bs := false
			mut has_ctrl := false
			for i := 0; i < tok.len; i++ {
				b := tok[i]
				if b < 0x20 {
					has_ctrl = true
					break
				}
				if b == `\\` {
					has_bs = true
				}
			}
			if has_bs && !has_ctrl {
				residual[id >> 5] |= u32(1) << u32(id & 31)
			}
		}
	}

	mut reg_masks := [][]u32{len: max_len + 1}
	mut quo_masks := [][]u32{len: max_len + 1}
	for l := 0; l <= max_len; l++ {
		reg_masks[l] = []u32{len: word_count, init: u32(0)}
		quo_masks[l] = []u32{len: word_count, init: u32(0)}
	}

	// Populate exact-length buckets first.
	for id, tok in vocab {
		cls := classes[id]
		if cls == .disallowed {
			continue
		}
		l := tok.len
		w := id >> 5
		bit := u32(1) << u32(id & 31)
		if cls == .regular {
			reg_masks[l][w] |= bit
		} else if cls == .quote_closing {
			quo_masks[l][w] |= bit
		}
	}

	// Prefix-OR into cumulative masks M_R[l] and M_Q[l].
	for l := 1; l <= max_len; l++ {
		for w := 0; w < word_count; w++ {
			reg_masks[l][w] |= reg_masks[l - 1][w]
			quo_masks[l][w] |= quo_masks[l - 1][w]
		}
	}

	return JsonFreetextTokenCache{
		vocab_size:    vocab_size
		word_count:    word_count
		max_token_len: max_len
		regular_masks: reg_masks
		quote_masks:   quo_masks
		residual_mask: residual
	}
}

// shortcut_mask computes the exact admissible freetext token bitmask in O(V/32) bitwise ops
// for a JSON string currently at byte length current_len with schema bounds [min_len, max_len].
// Pass max_len < 0 for an unbounded upper length.
pub fn (c &JsonFreetextTokenCache) shortcut_mask(current_len int, min_len int, max_len int) []u32 {
	mut out := []u32{len: c.word_count, init: u32(0)}
	if c.word_count == 0 || current_len < 0 {
		return out
	}
	eff_min := if min_len < 0 { 0 } else { min_len }
	if max_len >= 0 && (current_len > max_len || eff_min > max_len) {
		return out
	}

	mut r_min := eff_min - current_len
	if r_min < 0 {
		r_min = 0
	}
	if r_min > c.max_token_len {
		r_min = c.max_token_len
	}

	mut r_max := c.max_token_len
	if max_len >= 0 {
		rem := max_len - current_len
		if rem < r_max {
			r_max = rem
		}
	}
	if r_max < 0 {
		return out
	}

	q_hi := if r_max + 1 > c.max_token_len { c.max_token_len } else { r_max + 1 }
	mr := c.regular_masks[r_max]
	mq_hi := c.quote_masks[q_hi]
	mq_lo := c.quote_masks[r_min]

	for w := 0; w < c.word_count; w++ {
		out[w] = mr[w] | (mq_hi[w] & (~mq_lo[w]))
	}
	return out
}

// json_freetext_mask_contains tests whether token_id is set in a packed u32 bitmask.
pub fn json_freetext_mask_contains(mask []u32, token_id int) bool {
	if token_id < 0 {
		return false
	}
	w := token_id >> 5
	if w >= mask.len {
		return false
	}
	return ((mask[w] >> u32(token_id & 31)) & u32(1)) != 0
}

// ============================================================================
// 2. Stateful Multi-Token Incremental Detokenizer (SentencePiece / Split-UTF-8)
// ============================================================================

// is_new_word_token classifies whether a vocabulary piece starts a new word boundary
// (leading SentencePiece underline U+2581, GPT-2 space marker U+0120, or ASCII whitespace)
// and does not begin with a UTF-8 continuation byte (0x80..0xBF).
pub fn is_new_word_token(tok string) bool {
	if tok.len == 0 {
		return false
	}
	b0 := tok[0]
	// UTF-8 continuation byte: always mid-codepoint, never a new word.
	if (b0 & 0xC0) == 0x80 {
		return false
	}
	// SentencePiece U+2581 (0xE2 0x96 0x81)
	if tok.len >= 3 && b0 == 0xE2 && tok[1] == 0x96 && tok[2] == 0x81 {
		return true
	}
	// GPT-2 space marker U+0120 (0xC4 0xA0)
	if tok.len >= 2 && b0 == 0xC4 && tok[1] == 0xA0 {
		return true
	}
	// Leading ASCII whitespace
	if b0 == ` ` || b0 == `\t` || b0 == `\n` || b0 == `\r` {
		return true
	}
	return false
}

// utf8_valid_prefix_len returns the length of the longest prefix of bytes that does not
// end in a truncated multi-byte UTF-8 sequence.
fn utf8_valid_prefix_len(data []u8) int {
	n := data.len
	if n == 0 {
		return 0
	}
	// Inspect up to the last 3 bytes for a truncated leading byte.
	mut back := 1
	for back <= 3 && back <= n {
		b := data[n - back]
		if (b & 0x80) == 0 {
			// Pure ASCII byte: everything up to here is complete.
			return n
		}
		if (b & 0xC0) == 0xC0 {
			// Found UTF-8 leading byte at index (n - back).
			expected := if (b & 0xE0) == 0xC0 {
				2
			} else if (b & 0xF0) == 0xE0 {
				3
			} else if (b & 0xF8) == 0xF0 {
				4
			} else {
				1
			}
			if back < expected {
				return n - back
			}
			return n
		}
		back++
	}
	// If all last 3 bytes were continuation bytes, check if 4th byte back is a 4-byte starter.
	if n >= 4 {
		b := data[n - 4]
		if (b & 0xF8) == 0xF0 {
			return n
		}
	}
	// Leading orphan continuation bytes: hold nothing back once length >= 4, else wait if < 4.
	if n < 4 && (data[0] & 0xC0) == 0x80 {
		return 0
	}
	return n
}

fn decode_word_bytes(vocab []string, ids []u32, is_spiece bool, strip_bos_space bool) []u8 {
	mut raw := []u8{}
	for tid in ids {
		idx := int(tid)
		if idx < 0 || idx >= vocab.len {
			continue
		}
		s := vocab[idx]
		if is_spiece {
			mut i := 0
			for i < s.len {
				if i + 2 < s.len && s[i] == 0xE2 && s[i + 1] == 0x96 && s[i + 2] == 0x81 {
					raw << ` `
					i += 3
				} else {
					raw << s[i]
					i++
				}
			}
		} else {
			for i := 0; i < s.len; i++ {
				raw << s[i]
			}
		}
	}
	if is_spiece && strip_bos_space && raw.len > 0 && raw[0] == ` ` {
		return raw[1..].clone()
	}
	return raw
}

pub struct IncrementalWordDetokenizer {
pub:
	vocab            []string
	is_sentencepiece bool
	new_word_flags   []bool
pub mut:
	current_word_tokens []u32
	is_first_word       bool = true
	emitted_in_word     int
	has_pending_utf8    bool
}

// new_incremental_word_detokenizer builds a stateful per-slot detokenizer that tracks
// current_word_tokens and computes exact incremental UTF-8/SentencePiece deltas.
pub fn new_incremental_word_detokenizer(vocab []string, is_sentencepiece bool) IncrementalWordDetokenizer {
	mut flags := []bool{len: vocab.len, init: false}
	for id, tok in vocab {
		flags[id] = is_new_word_token(tok)
	}
	return IncrementalWordDetokenizer{
		vocab:               vocab.clone()
		is_sentencepiece:    is_sentencepiece
		new_word_flags:      flags
		current_word_tokens: []u32{}
		is_first_word:       true
		emitted_in_word:     0
		has_pending_utf8:    false
	}
}

// reset clears per-slot state for a new sequence.
pub fn (mut d IncrementalWordDetokenizer) reset() {
	d.current_word_tokens.clear()
	d.is_first_word = true
	d.emitted_in_word = 0
	d.has_pending_utf8 = false
}

// step_token advances current_word_tokens with tid and returns only the newly completed
// UTF-8 string delta for grammar state advance.
pub fn (mut d IncrementalWordDetokenizer) step_token(tid u32) string {
	idx := int(tid)
	is_nw := if idx >= 0 && idx < d.new_word_flags.len { d.new_word_flags[idx] } else { false }

	if d.current_word_tokens.len == 0 {
		d.current_word_tokens << tid
		d.is_first_word = true
		d.emitted_in_word = 0
	} else if is_nw && !d.has_pending_utf8 {
		d.current_word_tokens = [tid]
		d.is_first_word = false
		d.emitted_in_word = 0
	} else {
		d.current_word_tokens << tid
	}

	raw := decode_word_bytes(d.vocab, d.current_word_tokens, d.is_sentencepiece, d.is_first_word)
	valid_len := utf8_valid_prefix_len(raw)
	d.has_pending_utf8 = valid_len < raw.len

	if valid_len <= d.emitted_in_word {
		return ''
	}
	delta := raw[d.emitted_in_word..valid_len].bytestr()
	d.emitted_in_word = valid_len
	return delta
}

// decode_sequence_reference decodes a full token sequence from scratch for differential proof.
pub fn (d &IncrementalWordDetokenizer) decode_sequence_reference(ids []u32) string {
	raw := decode_word_bytes(d.vocab, ids, d.is_sentencepiece, true)
	return raw.bytestr()
}

// ============================================================================
// 3. 64-Byte Word-Parallel Bitmask Pretokenizer Boundary Algebra
// ============================================================================

pub struct AsciiClassMasks {
pub:
	l  u64 // ASCII letters [A-Za-z]
	d  u64 // ASCII digits [0-9]
	s  u64 // ASCII space 0x20
	wt u64 // non-NL/non-space ASCII whitespace (\t, \v, \f)
	n  u64 // newline (\r, \n)
	hi u64 // non-ASCII (>= 0x80)
	ap u64 // apostrophe (')
}

pub struct PretokenCarries {
pub:
	pl    u64 // prev byte was letter
	ps    u64 // prev byte was space
	pwt   u64 // prev byte was wt
	po    u64 // prev byte was punct/other
	pws   u64 // prev byte was any whitespace
	pd    u64 // prev byte was digit
	c2_os u64 // 2 bytes back was punct or space
}

pub struct BoundaryMaskResult {
pub:
	usable       u64
	bad          u64
	b_letters    u64
	b_digits     u64
	b_punct      u64
	next_carries PretokenCarries
}

pub struct ByteSpan {
pub:
	start int
	end   int
}

// classify_ascii_block64 computes the 7 u64 class bitmasks for up to 64 bytes starting at offset.
// Portable across x86_64 and ARM64 using branchless bitmask accumulation.
pub fn classify_ascii_block64(data []u8, offset int) AsciiClassMasks {
	mut l := u64(0)
	mut d := u64(0)
	mut s := u64(0)
	mut wt := u64(0)
	mut n := u64(0)
	mut hi := u64(0)
	mut ap := u64(0)

	end := if offset + 64 < data.len { offset + 64 } else { data.len }
	for i := offset; i < end; i++ {
		b := data[i]
		bit := u64(1) << u64(i - offset)
		if b >= 0x80 {
			hi |= bit
		} else {
			lower := b | 0x20
			if lower >= `a` && lower <= `z` {
				l |= bit
			} else if b >= `0` && b <= `9` {
				d |= bit
			} else if b == ` ` {
				s |= bit
			} else if b == `\r` || b == `\n` {
				n |= bit
			} else if b == `\t` || b == 0x0B || b == 0x0C {
				wt |= bit
			} else if b == `'` {
				ap |= bit
			}
		}
	}
	return AsciiClassMasks{
		l:  l
		d:  d
		s:  s
		wt: wt
		n:  n
		hi: hi
		ap: ap
	}
}

fn byte_class_flags(b u8) (u64, u64, u64, u64, u64, u64) {
	// returns (is_l, is_s, is_wt, is_o, is_ws, is_d)
	if b >= 0x80 {
		return 0, 0, 0, 0, 0, 0
	}
	lower := b | 0x20
	if lower >= `a` && lower <= `z` {
		return 1, 0, 0, 0, 0, 0
	}
	if b >= `0` && b <= `9` {
		return 0, 0, 0, 0, 0, 1
	}
	if b == ` ` {
		return 0, 1, 0, 0, 1, 0
	}
	if b == `\r` || b == `\n` {
		return 0, 0, 0, 0, 1, 0
	}
	if b == `\t` || b == 0x0B || b == 0x0C {
		return 0, 0, 1, 0, 1, 0
	}
	return 0, 0, 0, 1, 0, 0
}

// compute_carries_before builds the 2-byte carry state immediately preceding offset.
pub fn compute_carries_before(data []u8, offset int) PretokenCarries {
	mut pl := u64(0)
	mut ps := u64(0)
	mut pwt := u64(0)
	mut po := u64(0)
	mut pws := u64(0)
	mut pd := u64(0)
	mut c2_os := u64(0)

	if offset >= 1 && offset - 1 < data.len {
		pl, ps, pwt, po, pws, pd = byte_class_flags(data[offset - 1])
	}
	if offset >= 2 && offset - 2 < data.len {
		_, s2, _, o2, _, _ := byte_class_flags(data[offset - 2])
		c2_os = s2 | o2
	}
	return PretokenCarries{
		pl:    pl
		ps:    ps
		pwt:   pwt
		po:    po
		pws:   pws
		pd:    pd
		c2_os: c2_os
	}
}

// boundary_algebra_block64 evaluates the pure-u64 pretokenizer boundary equations
// over a 64-byte class mask block with 2-byte carries.
pub fn boundary_algebra_block64(m AsciiClassMasks, c PretokenCarries, block_len int) BoundaryMaskResult {
	if block_len <= 0 {
		return BoundaryMaskResult{
			next_carries: c
		}
	}
	blen := if block_len > 64 { 64 } else { block_len }
	valid := if blen == 64 { ~u64(0) } else { (u64(1) << u64(blen)) - 1 }

	o := (~(m.l | m.d | m.s | m.wt | m.n | m.hi)) & valid
	ws := (m.s | m.wt | m.n) & valid

	p_l := ((m.l << 1) | c.pl) & valid
	p_s := ((m.s << 1) | c.ps) & valid
	p_wt := ((m.wt << 1) | c.pwt) & valid
	p_o := ((o << 1) | c.po) & valid

	c_test := (((o | m.s) << 1) | c.po | c.ps) & valid
	b_2back := ((c_test << 1) | c.c2_os) & valid
	absorb := p_o & (~b_2back)

	b_letters := m.l & (~p_l) & (~p_s) & (~p_wt) & (~absorb)
	b_digits := m.d & valid
	b_punct := o & (~p_o) & (~p_s)
	// Clean single-space prefix before a letter or punctuation run (not preceded by space/wt).
	next_lo := ((m.l | o) >> 1) & valid
	b_space_prefix := m.s & next_lo & (~p_s) & (~p_wt)

	// Mark zones requiring scalar fallback: non-ASCII, apostrophes (contractions),
	// newlines/tabs, multi-space lookahead, and block-end boundary lookahead.
	edge_bit := u64(1) << u64(blen - 1)
	multi_space := m.s & ((m.s >> 1) | p_s | (m.n >> 1) | (m.wt >> 1) | edge_bit)
	space_before_digit := m.s & (m.d >> 1)
	// Any position near non-ASCII, apostrophe, newline, tab/vt/ff, or lookahead space.
	raw_bad := (m.hi | m.ap | m.n | m.wt | multi_space | space_before_digit) & valid
	// Smear bad 1 bit forward and backward so straddling prefixes fall back cleanly.
	bad := (raw_bad | (raw_bad << 1) | (raw_bad >> 1) | edge_bit) & valid

	raw_starts := (b_letters | b_digits | b_punct | b_space_prefix) & valid
	usable := raw_starts & (~bad)

	last_shift := u64(blen - 1)
	prev2_os := if blen >= 2 {
		((o | m.s) >> u64(blen - 2)) & u64(1)
	} else {
		(c.po | c.ps) & u64(1)
	}

	next_carries := PretokenCarries{
		pl:    (m.l >> last_shift) & u64(1)
		ps:    (m.s >> last_shift) & u64(1)
		pwt:   (m.wt >> last_shift) & u64(1)
		po:    (o >> last_shift) & u64(1)
		pws:   (ws >> last_shift) & u64(1)
		pd:    (m.d >> last_shift) & u64(1)
		c2_os: prev2_os
	}

	return BoundaryMaskResult{
		usable:       usable
		bad:          bad
		b_letters:    b_letters
		b_digits:     b_digits
		b_punct:      b_punct
		next_carries: next_carries
	}
}

// decode_utf8_at decodes one UTF-8 rune starting at data[pos] and returns (rune, byte_len).
fn decode_utf8_at(data []u8, pos int) (rune, int) {
	b0 := data[pos]
	if b0 < 0x80 {
		return rune(b0), 1
	}
	if (b0 & 0xE0) == 0xC0 && pos + 1 < data.len {
		cp := (u32(b0 & 0x1F) << 6) | u32(data[pos + 1] & 0x3F)
		return rune(cp), 2
	}
	if (b0 & 0xF0) == 0xE0 && pos + 2 < data.len {
		cp := (u32(b0 & 0x0F) << 12) | (u32(data[pos + 1] & 0x3F) << 6) | u32(data[pos + 2] & 0x3F)
		return rune(cp), 3
	}
	if (b0 & 0xF8) == 0xF0 && pos + 3 < data.len {
		cp := (u32(b0 & 0x07) << 18) | (u32(data[pos + 1] & 0x3F) << 12) | (u32(data[pos + 2] & 0x3F) << 6) | u32(data[pos + 3] & 0x3F)
		return rune(cp), 4
	}
	return rune(b0), 1
}

// scalar_advance_token_end computes the exact byte end of the pretoken starting at data[pos],
// matching pretokenize_unicode_marks byte-for-byte.
fn scalar_advance_token_end(data []u8, pos int) int {
	n := data.len
	if pos >= n {
		return n
	}
	// Branch 1: contractions (?i:'s|'t|'re|'ve|'m|'ll|'d) including U+017F long s.
	if data[pos] == `'` && pos + 1 < n {
		r1, l1 := decode_utf8_at(data, pos + 1)
		if r1 == rune(0x017F) {
			return pos + 1 + l1
		}
		c1 := if r1 >= `A` && r1 <= `Z` { r1 + 32 } else { r1 }
		if c1 == `s` || c1 == `t` || c1 == `m` || c1 == `d` {
			return pos + 1 + l1
		}
		if pos + 1 + l1 < n {
			r2, l2 := decode_utf8_at(data, pos + 1 + l1)
			c2 := if r2 >= `A` && r2 <= `Z` { r2 + 32 } else { r2 }
			if (c1 == `r` && c2 == `e`) || (c1 == `v` && c2 == `e`) || (c1 == `l` && c2 == `l`) {
				return pos + 1 + l1 + l2
			}
		}
	}

	r0, l0 := decode_utf8_at(data, pos)
	// Branch 2: [\p{L}\p{M}]+
	if is_letter_or_mark(r0) {
		mut p := pos + l0
		for p < n {
			rn, ln := decode_utf8_at(data, p)
			if !is_letter_or_mark(rn) {
				break
			}
			p += ln
		}
		return p
	}
	// Branch 3: [^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+
	if r0 != `\r` && r0 != `\n` && !is_number(r0) && pos + l0 < n {
		r1, l1 := decode_utf8_at(data, pos + l0)
		if is_letter_or_mark(r1) {
			mut p := pos + l0 + l1
			for p < n {
				rn, ln := decode_utf8_at(data, p)
				if !is_letter_or_mark(rn) {
					break
				}
				p += ln
			}
			return p
		}
	}
	// Branch 4: single \p{N}
	if is_number(r0) {
		return pos + l0
	}
	// Branch 5: ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*
	if is_punct_excluding_marks(r0) {
		mut p := pos + l0
		for p < n {
			rn, ln := decode_utf8_at(data, p)
			if !is_punct_excluding_marks(rn) {
				break
			}
			p += ln
		}
		for p < n && (data[p] == `\r` || data[p] == `\n`) {
			p++
		}
		return p
	}
	if r0 == ` ` && pos + l0 < n {
		r1, l1 := decode_utf8_at(data, pos + l0)
		if is_punct_excluding_marks(r1) {
			mut p := pos + l0 + l1
			for p < n {
				rn, ln := decode_utf8_at(data, p)
				if !is_punct_excluding_marks(rn) {
					break
				}
				p += ln
			}
			for p < n && (data[p] == `\r` || data[p] == `\n`) {
				p++
			}
			return p
		}
	}
	// Branch 6: \s*[\r\n]+ | \s+(?!\S) | \s+
	mut ws_end := pos + l0
	mut prev_ws_start := pos
	mut last_nl := if r0 == `\r` || r0 == `\n` { pos + l0 } else { -1 }
	mut ws_runes := 1
	for ws_end < n {
		rn, ln := decode_utf8_at(data, ws_end)
		if !is_ws(rn) {
			break
		}
		prev_ws_start = ws_end
		ws_end += ln
		ws_runes++
		if rn == `\r` || rn == `\n` {
			last_nl = ws_end
		}
	}
	if last_nl > 0 {
		return last_nl
	}
	if ws_end < n && ws_runes > 1 {
		return prev_ws_start
	}
	return ws_end
}

// pretokenize_word_parallel_spans splits text into zero-copy ByteSpan slices using the
// 64-byte bitmask boundary algebra on clean ASCII runs and scalar fallback on bad zones.
pub fn pretokenize_word_parallel_spans(text string) []ByteSpan {
	if text.len == 0 {
		return []ByteSpan{}
	}
	data := text.bytes()
	n := data.len
	mut spans := []ByteSpan{cap: n / 4 + 1}
	mut pos := 0

	for pos < n {
		// Compute a 64-byte block starting at current pos.
		rem := n - pos
		blen := if rem >= 64 { 64 } else { rem }
		masks := classify_ascii_block64(data, pos)
		carries := compute_carries_before(data, pos)
		res := boundary_algebra_block64(masks, carries, blen)

		// Find first bad bit in this block; everything strictly before first_bad
		// can be emitted directly by popping set bits from res.usable via ctz/blsr.
		first_bad := if res.bad == 0 { blen } else { bits.trailing_zeros_64(res.bad) }

		// If the very first byte is bad or there are no clean interior boundaries before first_bad,
		// advance one token via scalar fallback.
		if first_bad <= 1 {
			end := scalar_advance_token_end(data, pos)
			spans << ByteSpan{
				start: pos
				end:   end
			}
			pos = end
			continue
		}

		// Collect clean boundaries strictly inside [0, first_bad).
		// Bit 0 is always the start of the current token at `pos`.
		clean_mask := ((u64(1) << u64(first_bad)) - 1)
		mut starts := (res.usable & clean_mask) & (~u64(1))
		if starts == 0 {
			// Single token spans past first_bad; let scalar resolve its exact end.
			end := scalar_advance_token_end(data, pos)
			spans << ByteSpan{
				start: pos
				end:   end
			}
			pos = end
			continue
		}

		mut cur_start := pos
		for starts != 0 {
			bit_idx := bits.trailing_zeros_64(starts)
			starts &= starts - 1 // blsr
			next_start := pos + bit_idx
			spans << ByteSpan{
				start: cur_start
				end:   next_start
			}
			cur_start = next_start
		}
		// Advance pos to cur_start (which is < pos + first_bad) and let next iteration
		// resolve the token starting at cur_start (which may cross first_bad).
		pos = cur_start
	}
	return spans
}

// ============================================================================
// 4. ShortPretokenCache: 32B Cache-Line-Pair Open-Addressed Table (u128 Key)
// ============================================================================

pub const short_pretoken_max_bytes = 15
pub const short_cache_val_spill = u64(0x80)
pub const short_cache_inline_tok0_limit = u32(1 << 24)

// ShortPretokenKey packs a 1..15 byte pretoken into 128 bits (lo, hi) with
// length in the top byte of hi. Empty sentinel is {0, 0}.
pub struct ShortPretokenKey {
pub:
	lo u64
	hi u64
}

// ShortPretokenEntry is exactly 32 bytes: 16B key + 8B val + 8B ext.
// Even home bucket (idx & mask & ~1) places slots idx and idx+1 in one 64B cache line.
pub struct ShortPretokenEntry {
pub:
	key ShortPretokenKey
	val u64
	ext u64
}

pub fn pack_short_pretoken_key(bytes []u8) !ShortPretokenKey {
	if bytes.len == 0 || bytes.len > short_pretoken_max_bytes {
		return error('short pretoken length ${bytes.len} out of range 1..15')
	}
	mut lo := u64(0)
	mut hi := u64(0)
	for i := 0; i < bytes.len; i++ {
		if i < 8 {
			lo |= u64(bytes[i]) << u64(i * 8)
		} else {
			hi |= u64(bytes[i]) << u64((i - 8) * 8)
		}
	}
	hi |= u64(bytes.len) << 56
	return ShortPretokenKey{
		lo: lo
		hi: hi
	}
}

pub fn pack_short_pretoken_str(s string) !ShortPretokenKey {
	if s.len == 0 || s.len > short_pretoken_max_bytes {
		return error('short pretoken length ${s.len} out of range 1..15')
	}
	mut lo := u64(0)
	mut hi := u64(0)
	for i := 0; i < s.len; i++ {
		if i < 8 {
			lo |= u64(s[i]) << u64(i * 8)
		} else {
			hi |= u64(s[i]) << u64((i - 8) * 8)
		}
	}
	hi |= u64(s.len) << 56
	return ShortPretokenKey{
		lo: lo
		hi: hi
	}
}

@[inline]
fn short_key_is_empty(k ShortPretokenKey) bool {
	return (k.lo | k.hi) == 0
}

@[inline]
fn short_key_eq(a ShortPretokenKey, b ShortPretokenKey) bool {
	return a.lo == b.lo && a.hi == b.hi
}

@[inline]
fn hash_short_key(k ShortPretokenKey) u64 {
	mut h := k.lo ^ (k.hi * u64(0x9E3779B97F4A7C15))
	h ^= h >> 30
	h *= u64(0xBF58476D1CE4E5B9)
	h ^= h >> 27
	h *= u64(0x94D049BB133111EB)
	h ^= h >> 31
	return h
}

// pack_inline_tokens packs 1..4 token IDs into (val, ext) with VAL_SPILL=0 when
// ids.len in 1..4 and ids[0] < 2^24. Returns (val, ext, true) on inline success,
// or (0, 0, false) if caller must spill to the token arena.
pub fn pack_inline_tokens(ids []u32) (u64, u64, bool) {
	if ids.len == 0 || ids.len > 4 {
		return 0, 0, false
	}
	if ids[0] >= short_cache_inline_tok0_limit {
		return 0, 0, false
	}
	t0 := u64(ids[0])
	t1 := if ids.len > 1 { u64(ids[1]) } else { u64(0) }
	t2 := if ids.len > 2 { u64(ids[2]) } else { u64(0) }
	t3 := if ids.len > 3 { u64(ids[3]) } else { u64(0) }
	val := u64(ids.len) | (t0 << 8) | (t1 << 32)
	ext := t2 | (t3 << 32)
	return val, ext, true
}

// unpack_inline_tokens decodes an inline (VAL_SPILL == 0) (val, ext) pair into token IDs.
pub fn unpack_inline_tokens(val u64, ext u64) []u32 {
	if (val & short_cache_val_spill) != 0 {
		return []u32{}
	}
	count := int(val & u64(0x7F))
	if count <= 0 || count > 4 {
		return []u32{}
	}
	mut out := []u32{cap: count}
	out << u32((val >> 8) & u64(0xFFFFFF))
	if count >= 2 {
		out << u32(val >> 32)
	}
	if count >= 3 {
		out << u32(ext & u64(0xFFFFFFFF))
	}
	if count >= 4 {
		out << u32(ext >> 32)
	}
	return out
}

pub struct ShortPretokenCache {
pub mut:
	entries     []ShortPretokenEntry
	token_arena []u32
	mask        u64
	count       int
	cap_slots   int
	generations u64
}

fn next_pow2_min4(n int) int {
	mut p := 4
	for p < n {
		p <<= 1
	}
	return p
}

// new_short_pretoken_cache allocates a power-of-two (>= 4) open-addressed table of 32-byte
// ShortPretokenEntry slots with even cache-line-pair home buckets.
pub fn new_short_pretoken_cache(initial_cap int) ShortPretokenCache {
	cap_slots := next_pow2_min4(initial_cap)
	return ShortPretokenCache{
		entries:     []ShortPretokenEntry{len: cap_slots}
		token_arena: []u32{}
		mask:        u64(cap_slots - 1)
		count:       0
		cap_slots:   cap_slots
		generations: 1
	}
}

// load_factor returns current occupancy ratio in [0.0, 1.0].
pub fn (c &ShortPretokenCache) load_factor() f64 {
	if c.cap_slots <= 0 {
		return 0.0
	}
	return f64(c.count) / f64(c.cap_slots)
}

// clear resets all slots and truncates the spill arena in-place without reallocating.
pub fn (mut c ShortPretokenCache) clear() {
	for i := 0; i < c.entries.len; i++ {
		c.entries[i] = ShortPretokenEntry{}
	}
	c.token_arena.clear()
	c.count = 0
	c.generations++
}

fn (mut c ShortPretokenCache) grow() {
	old_entries := c.entries.clone()
	old_arena := c.token_arena.clone()
	new_cap := c.cap_slots << 1
	c.entries = []ShortPretokenEntry{len: new_cap}
	c.token_arena = []u32{cap: old_arena.len}
	c.mask = u64(new_cap - 1)
	c.cap_slots = new_cap
	c.count = 0

	for e in old_entries {
		if short_key_is_empty(e.key) {
			continue
		}
		mut val := e.val
		mut ext := e.ext
		if (val & short_cache_val_spill) != 0 {
			old_off := int(val >> 32)
			n := int(ext)
			new_off := c.token_arena.len
			for i := 0; i < n; i++ {
				c.token_arena << old_arena[old_off + i]
			}
			val = (u64(n) & u64(0x7F)) | short_cache_val_spill | (u64(new_off) << 32)
		}
		c.insert_raw(e.key, val, ext)
	}
}

fn (mut c ShortPretokenCache) insert_raw(key ShortPretokenKey, val u64, ext u64) {
	// Even home bucket: slots idx and idx+1 share one 64B cache line.
	mut idx := (hash_short_key(key) & c.mask) & (~u64(1))
	for step := 0; step < c.cap_slots; step++ {
		cur := c.entries[int(idx)]
		if short_key_is_empty(cur.key) {
			c.entries[int(idx)] = ShortPretokenEntry{
				key: key
				val: val
				ext: ext
			}
			c.count++
			return
		}
		if short_key_eq(cur.key, key) {
			c.entries[int(idx)] = ShortPretokenEntry{
				key: key
				val: val
				ext: ext
			}
			return
		}
		idx = (idx + 1) & c.mask
	}
}

// get looks up a 1..15 byte pretoken and returns its cached token IDs on hit.
pub fn (c &ShortPretokenCache) get(bytes []u8) ?[]u32 {
	key := pack_short_pretoken_key(bytes) or { return none }
	mut idx := (hash_short_key(key) & c.mask) & (~u64(1))
	for step := 0; step < c.cap_slots; step++ {
		cur := c.entries[int(idx)]
		if short_key_is_empty(cur.key) {
			return none
		}
		if short_key_eq(cur.key, key) {
			if (cur.val & short_cache_val_spill) == 0 {
				return unpack_inline_tokens(cur.val, cur.ext)
			}
			off := int(cur.val >> 32)
			n := int(cur.ext)
			if off < 0 || n < 0 || off + n > c.token_arena.len {
				return none
			}
			return c.token_arena[off..off + n].clone()
		}
		idx = (idx + 1) & c.mask
	}
	return none
}

// put inserts or updates a 1..15 byte pretoken's token IDs, growing before load exceeds 0.75.
pub fn (mut c ShortPretokenCache) put(bytes []u8, ids []u32) bool {
	if ids.len == 0 {
		return false
	}
	key := pack_short_pretoken_key(bytes) or { return false }
	// Enforce load factor <= 0.75 before insert.
	if c.load_factor() >= 0.75 || (c.count + 1) * 4 > c.cap_slots * 3 {
		c.grow()
	}
	val_in, ext_in, is_inline := pack_inline_tokens(ids)
	if is_inline {
		c.insert_raw(key, val_in, ext_in)
		return true
	}
	// Spill to append-only token arena.
	off := c.token_arena.len
	for id in ids {
		c.token_arena << id
	}
	val_sp := (u64(ids.len) & u64(0x7F)) | short_cache_val_spill | (u64(off) << 32)
	ext_sp := u64(ids.len)
	c.insert_raw(key, val_sp, ext_sp)
	return true
}

// get_str looks up a 1..15 byte string pretoken without allocating a []u8 copy.
pub fn (c &ShortPretokenCache) get_str(s string) ?[]u32 {
	if c.cap_slots <= 0 {
		return none
	}
	key := pack_short_pretoken_str(s) or { return none }
	mut idx := (hash_short_key(key) & c.mask) & (~u64(1))
	for step := 0; step < c.cap_slots; step++ {
		cur := c.entries[int(idx)]
		if short_key_is_empty(cur.key) {
			return none
		}
		if short_key_eq(cur.key, key) {
			if (cur.val & short_cache_val_spill) == 0 {
				return unpack_inline_tokens(cur.val, cur.ext)
			}
			off := int(cur.val >> 32)
			n := int(cur.ext)
			if off < 0 || n < 0 || off + n > c.token_arena.len {
				return none
			}
			return c.token_arena[off..off + n].clone()
		}
		idx = (idx + 1) & c.mask
	}
	return none
}

// append_str looks up a 1..15 byte string pretoken and appends its cached token IDs
// directly into `out` with zero intermediate slice allocation.
pub fn (c &ShortPretokenCache) append_str(s string, mut out []u32) bool {
	if c.cap_slots <= 0 {
		return false
	}
	key := pack_short_pretoken_str(s) or { return false }
	mut idx := (hash_short_key(key) & c.mask) & (~u64(1))
	for step := 0; step < c.cap_slots; step++ {
		cur := c.entries[int(idx)]
		if short_key_is_empty(cur.key) {
			return false
		}
		if short_key_eq(cur.key, key) {
			if (cur.val & short_cache_val_spill) == 0 {
				count := int(cur.val & u64(0x7F))
				if count <= 0 || count > 4 {
					return false
				}
				out << u32((cur.val >> 8) & u64(0xFFFFFF))
				if count >= 2 {
					out << u32(cur.val >> 32)
				}
				if count >= 3 {
					out << u32(cur.ext & u64(0xFFFFFFFF))
				}
				if count >= 4 {
					out << u32(cur.ext >> 32)
				}
				return true
			}
			off := int(cur.val >> 32)
			n := int(cur.ext)
			if off < 0 || n < 0 || off + n > c.token_arena.len {
				return false
			}
			for i := 0; i < n; i++ {
				out << c.token_arena[off + i]
			}
			return true
		}
		idx = (idx + 1) & c.mask
	}
	return false
}

// put_str inserts or updates a 1..15 byte string pretoken without allocating a []u8 copy.
pub fn (mut c ShortPretokenCache) put_str(s string, ids []u32) bool {
	if ids.len == 0 || c.cap_slots <= 0 {
		return false
	}
	key := pack_short_pretoken_str(s) or { return false }
	if c.load_factor() >= 0.75 || (c.count + 1) * 4 > c.cap_slots * 3 {
		c.grow()
	}
	val_in, ext_in, is_inline := pack_inline_tokens(ids)
	if is_inline {
		c.insert_raw(key, val_in, ext_in)
		return true
	}
	off := c.token_arena.len
	for id in ids {
		c.token_arena << id
	}
	val_sp := (u64(ids.len) & u64(0x7F)) | short_cache_val_spill | (u64(off) << 32)
	ext_sp := u64(ids.len)
	c.insert_raw(key, val_sp, ext_sp)
	return true
}
