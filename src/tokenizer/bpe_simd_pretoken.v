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
//   contains '"' before the final byte, starts with a stray UTF-8 continuation byte
//   (0x80..0xBF), or contains an invalid UTF-8 byte sequence / truncated quote closure.
// - quote_closing: legal freetext bytes ending with '"' on a complete UTF-8 boundary.
// - regular: legal freetext bytes not ending with '"'.
pub fn classify_json_freetext_token(tok string) JsonFreetextClass {
	if tok.len == 0 {
		return .disallowed
	}
	last_idx := tok.len - 1
	mut utf8_rem := 0
	mut utf8_min_b := u8(0x80)
	mut utf8_max_b := u8(0xBF)
	for i := 0; i < tok.len; i++ {
		b := tok[i]
		if utf8_rem > 0 {
			if b < utf8_min_b || b > utf8_max_b {
				return .disallowed
			}
			utf8_min_b = 0x80
			utf8_max_b = 0xBF
			utf8_rem--
			continue
		}
		if b < 0x20 || b == `\\` {
			return .disallowed
		}
		if b == `"` && i != last_idx {
			return .disallowed
		}
		if b >= 0x80 {
			if (b & 0xC0) == 0x80 {
				return .disallowed
			}
			if b >= 0xC2 && b <= 0xDF {
				utf8_rem = 1
				utf8_min_b = 0x80
				utf8_max_b = 0xBF
			} else if b >= 0xE0 && b <= 0xEF {
				utf8_rem = 2
				utf8_min_b = if b == 0xE0 { u8(0xA0) } else { u8(0x80) }
				utf8_max_b = if b == 0xED { u8(0x9F) } else { u8(0xBF) }
			} else if b >= 0xF0 && b <= 0xF4 {
				utf8_rem = 3
				utf8_min_b = if b == 0xF0 { u8(0x90) } else { u8(0x80) }
				utf8_max_b = if b == 0xF4 { u8(0x8F) } else { u8(0xBF) }
			} else {
				return .disallowed
			}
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

@[inline]
fn json_freetext_cp_len(tok string, end int) int {
	mut n := 0
	for i := 0; i < end; i++ {
		if (tok[i] & 0xC0) != 0x80 {
			n++
		}
	}
	return n
}

// new_json_freetext_token_cache precomputes cumulative packed u32 bitmasks per token
// RFC 8259 code-point length bucket once at tokenizer load so minLength/maxLength JSON
// string masks compile in O(V/32) bitwise operations.
pub fn new_json_freetext_token_cache(vocab []string) JsonFreetextTokenCache {
	vocab_size := vocab.len
	word_count := (vocab_size + 31) / 32
	mut max_len := 1
	mut classes := []JsonFreetextClass{len: vocab_size, init: .disallowed}
	mut cp_lens := []int{len: vocab_size, init: 0}
	mut residual := []u32{len: word_count, init: u32(0)}

	for id, tok in vocab {
		cls := classify_json_freetext_token(tok)
		classes[id] = cls
		if cls != .disallowed {
			bucket_len := if cls == .quote_closing {
				json_freetext_cp_len(tok, tok.len - 1) + 1
			} else {
				json_freetext_cp_len(tok, tok.len)
			}
			cp_lens[id] = bucket_len
			if bucket_len > max_len {
				max_len = bucket_len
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

	mut reg_backing := []u32{len: (max_len + 1) * word_count, init: u32(0)}
	mut quo_backing := []u32{len: (max_len + 1) * word_count, init: u32(0)}
	mut reg_masks := [][]u32{len: max_len + 1}
	mut quo_masks := [][]u32{len: max_len + 1}
	for l := 0; l <= max_len; l++ {
		off := l * word_count
		reg_masks[l] = reg_backing[off..off + word_count]
		quo_masks[l] = quo_backing[off..off + word_count]
	}

	// Populate exact-length buckets first.
	for id, _ in vocab {
		cls := classes[id]
		if cls == .disallowed {
			continue
		}
		l := cp_lens[id]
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

// 256-byte ASCII class lookup table for branchless 64-byte block classification:
// 0=other, 1=letter, 2=digit, 3=space, 4=wt(\t,\v,\f), 5=nl(\r,\n), 6=non-ASCII, 7=apostrophe
const ascii_class_lut = [
	// 0x00..0x0F
	u8(0),
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	4,
	5,
	4,
	4,
	5,
	0,
	0,
	// 0x10..0x1F
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	// 0x20..0x2F (0x20=' ', 0x27='\'')
	3,
	0,
	0,
	0,
	0,
	0,
	0,
	7,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	0,
	// 0x30..0x3F (0x30..0x39='0'..'9')
	2,
	2,
	2,
	2,
	2,
	2,
	2,
	2,
	2,
	2,
	0,
	0,
	0,
	0,
	0,
	0,
	// 0x40..0x4F (0x41..0x4F='A'..'O')
	0,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	// 0x50..0x5F (0x50..0x5A='P'..'Z')
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	0,
	0,
	0,
	0,
	0,
	// 0x60..0x6F (0x61..0x6F='a'..'o')
	0,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	// 0x70..0x7F (0x70..0x7A='p'..'z')
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	1,
	0,
	0,
	0,
	0,
	0,
	// 0x80..0xFF (non-ASCII)
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
	6,
]!

// classify_ascii_block64_str computes the 7 u64 class bitmasks for up to 64 bytes of a string
// starting at offset, without allocating a byte-slice copy.
@[inline]
pub fn classify_ascii_block64_str(text string, offset int) AsciiClassMasks {
	if offset < 0 || offset >= text.len {
		return AsciiClassMasks{}
	}
	rem := text.len - offset
	blen := if rem > 64 { 64 } else { rem }
	mut masks := [8]u64{}
	unsafe {
		p := text.str + offset
		mut i := 0
		mut bit := u64(1)
		for i + 4 <= blen {
			masks[ascii_class_lut[p[i]]] |= bit
			masks[ascii_class_lut[p[i + 1]]] |= bit << 1
			masks[ascii_class_lut[p[i + 2]]] |= bit << 2
			masks[ascii_class_lut[p[i + 3]]] |= bit << 3
			bit <<= 4
			i += 4
		}
		for i < blen {
			masks[ascii_class_lut[p[i]]] |= bit
			bit <<= 1
			i++
		}
	}
	return AsciiClassMasks{
		l:  masks[1]
		d:  masks[2]
		s:  masks[3]
		wt: masks[4]
		n:  masks[5]
		hi: masks[6]
		ap: masks[7]
	}
}

// compute_carries_before_str builds the 2-byte carry state immediately preceding offset in text.
pub fn compute_carries_before_str(text string, offset int) PretokenCarries {
	mut pl := u64(0)
	mut ps := u64(0)
	mut pwt := u64(0)
	mut po := u64(0)
	mut pws := u64(0)
	mut pd := u64(0)
	mut c2_os := u64(0)

	if offset >= 1 && offset - 1 < text.len {
		pl, ps, pwt, po, pws, pd = byte_class_flags(text[offset - 1])
	}
	if offset >= 2 && offset - 2 < text.len {
		_, s2, _, o2, _, _ := byte_class_flags(text[offset - 2])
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

// decode_utf8_at decodes one UTF-8 rune starting at text[pos] and returns (rune, byte_len).
// Validates continuation bytes, rejects overlong encodings and UTF-16 surrogates.
fn decode_utf8_at(text string, pos int) (rune, int) {
	b0 := text[pos]
	if b0 < 0x80 {
		return rune(b0), 1
	}
	if (b0 & 0xE0) == 0xC0 && pos + 1 < text.len {
		b1 := text[pos + 1]
		if (b1 & 0xC0) == 0x80 {
			cp := (u32(b0 & 0x1F) << 6) | u32(b1 & 0x3F)
			if cp >= 0x80 {
				return rune(cp), 2
			}
		}
		return rune(0xFFFD), 1
	}
	if (b0 & 0xF0) == 0xE0 && pos + 2 < text.len {
		b1 := text[pos + 1]
		b2 := text[pos + 2]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
			cp := (u32(b0 & 0x0F) << 12) | (u32(b1 & 0x3F) << 6) | u32(b2 & 0x3F)
			if cp >= 0x800 && !(cp >= 0xD800 && cp <= 0xDFFF) {
				return rune(cp), 3
			}
		}
		return rune(0xFFFD), 1
	}
	if (b0 & 0xF8) == 0xF0 && pos + 3 < text.len {
		b1 := text[pos + 1]
		b2 := text[pos + 2]
		b3 := text[pos + 3]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
			cp := (u32(b0 & 0x07) << 18) | (u32(b1 & 0x3F) << 12) | (u32(b2 & 0x3F) << 6) | u32(b3 & 0x3F)
			if cp >= 0x10000 && cp <= 0x10FFFF {
				return rune(cp), 4
			}
		}
		return rune(0xFFFD), 1
	}
	return rune(0xFFFD), 1
}

// scalar_advance_token_end computes the exact byte end of the pretoken starting at text[pos],
// matching pretokenize_unicode_marks byte-for-byte.
fn scalar_advance_token_end(text string, pos int) int {
	n := text.len
	if pos >= n {
		return n
	}
	// Branch 1: contractions (?i:'s|'t|'re|'ve|'m|'ll|'d) including U+017F long s.
	if text[pos] == `'` && pos + 1 < n {
		r1, l1 := decode_utf8_at(text, pos + 1)
		if r1 == rune(0x017F) {
			return pos + 1 + l1
		}
		c1 := if r1 >= `A` && r1 <= `Z` { r1 + 32 } else { r1 }
		if c1 == `s` || c1 == `t` || c1 == `m` || c1 == `d` {
			return pos + 1 + l1
		}
		if pos + 1 + l1 < n {
			r2, l2 := decode_utf8_at(text, pos + 1 + l1)
			c2 := if r2 >= `A` && r2 <= `Z` { r2 + 32 } else { r2 }
			if (c1 == `r` && c2 == `e`) || (c1 == `v` && c2 == `e`) || (c1 == `l` && c2 == `l`) {
				return pos + 1 + l1 + l2
			}
		}
	}

	r0, l0 := decode_utf8_at(text, pos)
	// Branch 2: [\p{L}\p{M}]+
	if is_letter_or_mark(r0) {
		mut p := pos + l0
		for p < n {
			rn, ln := decode_utf8_at(text, p)
			if !is_letter_or_mark(rn) {
				break
			}
			p += ln
		}
		return p
	}
	// Branch 3: [^\r\n\p{L}\p{M}\p{N}]?[\p{L}\p{M}]+
	if r0 != `\r` && r0 != `\n` && !is_number(r0) && pos + l0 < n {
		r1, l1 := decode_utf8_at(text, pos + l0)
		if is_letter_or_mark(r1) {
			mut p := pos + l0 + l1
			for p < n {
				rn, ln := decode_utf8_at(text, p)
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
			rn, ln := decode_utf8_at(text, p)
			if !is_punct_excluding_marks(rn) {
				break
			}
			p += ln
		}
		for p < n && (text[p] == `\r` || text[p] == `\n`) {
			p++
		}
		return p
	}
	if r0 == ` ` && pos + l0 < n {
		r1, l1 := decode_utf8_at(text, pos + l0)
		if is_punct_excluding_marks(r1) {
			mut p := pos + l0 + l1
			for p < n {
				rn, ln := decode_utf8_at(text, p)
				if !is_punct_excluding_marks(rn) {
					break
				}
				p += ln
			}
			for p < n && (text[p] == `\r` || text[p] == `\n`) {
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
		rn, ln := decode_utf8_at(text, ws_end)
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

@[inline]
fn is_scalar_bad_trigger(b u8) bool {
	return b >= 0x80 || b == `'` || b == `\r` || b == `\n` || b == `\t` || b == 0x0B || b == 0x0C
}

// pretokenize_word_parallel_spans splits text into zero-copy ByteSpan slices using the
// 64-byte bitmask boundary algebra on clean ASCII runs and scalar fallback on bad zones.
pub fn pretokenize_word_parallel_spans(text string) []ByteSpan {
	if text.len == 0 {
		return []ByteSpan{}
	}
	n := text.len
	mut spans := []ByteSpan{cap: n / 4 + 1}
	mut pos := 0

	for pos < n {
		// Compute a 64-byte block starting at current pos.
		block_start := pos
		rem := n - pos
		blen := if rem >= 64 { 64 } else { rem }
		block_end := block_start + blen
		masks := classify_ascii_block64_str(text, pos)
		carries := compute_carries_before_str(text, pos)
		res := boundary_algebra_block64(masks, carries, blen)

		// Find first bad bit in this block; everything strictly before first_bad
		// can be emitted directly by popping set bits from res.usable via ctz/blsr.
		first_bad := if res.bad == 0 { blen } else { bits.trailing_zeros_64(res.bad) }

		// If the very first byte is bad or there are no clean interior boundaries before first_bad,
		// advance cleanly in scalar mode across the bad token(s) before re-entering the 64B classifier.
		if first_bad <= 1 {
			for {
				end := scalar_advance_token_end(text, pos)
				spans << ByteSpan{
					start: pos
					end:   end
				}
				pos = end
				if pos >= n {
					break
				}
				if pos < block_end {
					if ((res.bad >> u64(pos - block_start)) & u64(1)) == 0 {
						break
					}
				} else if !is_scalar_bad_trigger(text[pos]) {
					break
				}
			}
			continue
		}

		// Collect clean boundaries strictly inside [0, first_bad).
		// Bit 0 is always the start of the current token at `pos`.
		clean_mask := ((u64(1) << u64(first_bad)) - 1)
		mut starts := (res.usable & clean_mask) & (~u64(1))
		if starts == 0 {
			// Single token spans past first_bad; advance in scalar mode across the bad zone.
			for {
				end := scalar_advance_token_end(text, pos)
				spans << ByteSpan{
					start: pos
					end:   end
				}
				pos = end
				if pos >= n {
					break
				}
				if pos < block_end {
					if ((res.bad >> u64(pos - block_start)) & u64(1)) == 0 {
						break
					}
				} else if !is_scalar_bad_trigger(text[pos]) {
					break
				}
			}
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
