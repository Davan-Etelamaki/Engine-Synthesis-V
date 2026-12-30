module tokenizer

import strings

// Cross-tokenizer suffix bridging mode for speculative/heterogeneous tokenizer handoffs.
pub enum CrossBridgeMode {
	hard_reset
	transparent
	prompt_anchored_post_think
}

// Configuration for the 24-head (3 N-gram orders x 8 heads) rolling XOR-multiply-prime-mod hash.
pub struct Ngram24HeadConfig {
pub:
	vocab_size       u32
	pad_token_id     u32
	has_pad_token    bool
	pad_mapped       u32
	dead_token_ids   []u32
	head_multipliers [8]u64
	head_primes      [8]u64
	head_seeds       [8]u64
}

// Result of bridging a trailing UTF-8 token suffix from a source tokenizer to a target tokenizer.
pub struct CrossBridgeResult {
pub:
	bridged_ids                 []u32
	decoded_suffix              string
	source_slice_len            int
	used_shared_vocab_fast_path bool
	anchored_post_think         bool
}

// Result of scanning and sanitizing C0 control bytes, BiDi overrides/isolates, and zero-width chars.
pub struct GlitchSanitizeResult {
pub:
	sanitized          string
	flagged            bool
	c0_count           int
	bidi_count         int
	zero_width_count   int
	flagged_codepoints []u32
}

// Default 24-head N-gram hash config with 8 distinct 64-bit odd multipliers,
// 8 distinct large prime moduli, and 8 per-head mixing seeds.
pub fn default_ngram_24head_config(vocab_size u32) Ngram24HeadConfig {
	return Ngram24HeadConfig{
		vocab_size:       vocab_size
		pad_token_id:     0
		has_pad_token:    false
		pad_mapped:       0
		dead_token_ids:   []u32{}
		head_multipliers: [
			u64(0x9E3779B97F4A7C15),
			u64(0xBF58476D1CE4E5B9),
			u64(0x94D049BB133111EB),
			u64(0xD6E8FEB86659FD93),
			u64(0xA0761D6478BD642F),
			u64(0xE7037ED1A0B428DB),
			u64(0x8EBC6AF09C88C6E3),
			u64(0x589965CC75374CC3),
		]!
		head_primes:      [
			u64(65521),
			u64(65519),
			u64(65497),
			u64(65479),
			u64(65449),
			u64(65447),
			u64(65437),
			u64(65423),
		]!
		head_seeds:       [
			u64(0x243F6A8885A308D3),
			u64(0x13198A2E03707344),
			u64(0xA4093822299F31D0),
			u64(0x082EFA98EC4E6C89),
			u64(0x452821E638D01377),
			u64(0xBE5466CF34E90C6C),
			u64(0xC0AC29B7C97C50DD),
			u64(0x3F84D5B5B5470917),
		]!
	}
}

@[inline]
fn is_ngram_dead_token(tok u32, cfg &Ngram24HeadConfig) bool {
	if cfg.vocab_size > 0 && tok >= cfg.vocab_size {
		return true
	}
	if cfg.has_pad_token && tok == cfg.pad_token_id {
		return true
	}
	for dt in cfg.dead_token_ids {
		if tok == dt {
			return true
		}
	}
	return false
}

// Compute 24-head rolling XOR-multiply-prime-mod 4-gram hash row IDs for each token position.
// Output layout: flat []u32 of length tokens.len * 24, indexed as:
//   out[pos * 24 + order_idx * 8 + head]
// where order_idx 0 = bigram (order 2), 1 = trigram (order 3), 2 = 4-gram (order 4),
// and head in 0..7.
// Enforces causal dead_token propagation: once any earlier token in the causal window
// [pos, pos-1, pos-2, pos-3] is dead/OOB or before sequence start, that order and all
// higher orders map deterministically to cfg.pad_mapped.
pub fn compute_ngram_24head_row_ids(tokens []u32, cfg &Ngram24HeadConfig) ![]u32 {
	mut bad_prime_h := -1
	mut bad_mult_h := -1
	for h := 0; h < 8; h++ {
		if cfg.head_primes[h] == 0 {
			bad_prime_h = h
			break
		}
		if cfg.head_multipliers[h] == 0 {
			bad_mult_h = h
			break
		}
	}
	if bad_prime_h >= 0 {
		return error('ngram_24head: head_primes[${bad_prime_h}] must be > 0')
	}
	if bad_mult_h >= 0 {
		return error('ngram_24head: head_multipliers[${bad_mult_h}] must be > 0')
	}
	if tokens.len == 0 {
		return []u32{}
	}
	mut out := []u32{len: tokens.len * 24, init: cfg.pad_mapped}
	for pos := 0; pos < tokens.len; pos++ {
		t0 := tokens[pos]
		if is_ngram_dead_token(t0, cfg) {
			continue
		}
		has_1 := pos >= 1 && !is_ngram_dead_token(tokens[pos - 1], cfg)
		if !has_1 {
			continue
		}
		t1 := tokens[pos - 1]
		has_2 := pos >= 2 && !is_ngram_dead_token(tokens[pos - 2], cfg)
		t2 := if has_2 { tokens[pos - 2] } else { u32(0) }
		has_3 := has_2 && pos >= 3 && !is_ngram_dead_token(tokens[pos - 3], cfg)
		t3 := if has_3 { tokens[pos - 3] } else { u32(0) }

		base := pos * 24
		for h := 0; h < 8; h++ {
			mult := cfg.head_multipliers[h]
			prime := cfg.head_primes[h]
			mut acc := (u64(t0) ^ cfg.head_seeds[h]) * mult

			// Order 2 (bigram): (t0, t1)
			acc = (acc ^ u64(t1)) * mult
			out[base + h] = u32(acc % prime)

			// Order 3 (trigram): (t0, t1, t2)
			if !has_2 {
				continue
			}
			acc = (acc ^ u64(t2)) * mult
			out[base + 8 + h] = u32(acc % prime)

			// Order 4 (4-gram): (t0, t1, t2, t3)
			if !has_3 {
				continue
			}
			acc = (acc ^ u64(t3)) * mult
			out[base + 16 + h] = u32(acc % prime)
		}
	}
	return out
}

// Trim incomplete leading UTF-8 continuation bytes and incomplete trailing multi-byte
// UTF-8 sequences so cross-tokenizer suffix slices are always valid UTF-8.
fn trim_to_valid_utf8_boundaries(raw string) string {
	if raw.len == 0 {
		return ''
	}
	mut start := 0
	for start < raw.len && (raw[start] & 0xC0) == 0x80 {
		start++
	}
	if start >= raw.len {
		return ''
	}
	mut end := raw.len
	// Inspect up to the last 4 bytes for a truncated UTF-8 lead byte.
	mut back := 0
	for back < 4 && end - 1 - back >= start {
		idx := end - 1 - back
		b := raw[idx]
		if (b & 0x80) == 0 {
			// ASCII byte terminates cleanly.
			break
		}
		if (b & 0xC0) == 0xC0 {
			// Found UTF-8 lead byte; verify expected sequence length.
			expected := if (b & 0xE0) == 0xC0 {
				2
			} else if (b & 0xF0) == 0xE0 {
				3
			} else if (b & 0xF8) == 0xF0 {
				4
			} else {
				0
			}
			actual := end - idx
			if expected == 0 || actual < expected {
				end = idx
			}
			break
		}
		back++
	}
	if end <= start {
		return ''
	}
	return raw[start..end]
}

// Find the canonical lowest token ID in dst_tok whose decoded surface string exactly
// equals the decoded surface string of src_id in src_tok.
// Guarantees deterministic lowest-ID selection when dst_tok contains duplicate pieces.
pub fn match_shared_vocab_canonical_lowest_id(src_tok &BpeTokenizer, dst_tok &BpeTokenizer, src_id u32) ?u32 {
	if src_tok == unsafe { nil } || dst_tok == unsafe { nil } {
		return none
	}
	if src_id !in src_tok.id_to_token {
		return none
	}
	surface := src_tok.decode([src_id])
	if surface.len == 0 {
		return none
	}
	mut found := false
	mut best_id := u32(0)
	// Fast check: exact raw vocab token string match first.
	if raw_tok := src_tok.id_to_token[src_id] {
		if direct_id := dst_tok.vocab[raw_tok] {
			if dst_tok.decode([direct_id]) == surface {
				best_id = direct_id
				found = true
			}
		}
		if added_id := dst_tok.added_tokens[raw_tok] {
			if dst_tok.decode([added_id]) == surface {
				if !found || added_id < best_id {
					best_id = added_id
					found = true
				}
			}
		}
	}
	// Scan dst_tok.id_to_token to guarantee canonical lowest ID across any duplicate encodings.
	for cand_id, _ in dst_tok.id_to_token {
		if found && cand_id >= best_id {
			continue
		}
		if dst_tok.decode([cand_id]) == surface {
			best_id = cand_id
			found = true
		}
	}
	if !found {
		return none
	}
	return best_id
}

fn find_last_think_close_end(s string) int {
	mut best := -1
	for marker in ['[/THINK]', '</think>'] {
		if pos := s.last_index(marker) {
			end_pos := pos + marker.len
			if end_pos > best {
				best = end_pos
			}
		}
	}
	return best
}

// Bridge up to max_suffix_tokens (default 8) trailing tokens across heterogeneous tokenizers
// in one of 3 modes:
//   - .hard_reset: discards prior context at the tokenizer boundary.
//   - .transparent: decodes up to max_suffix_tokens trailing UTF-8 tokens (preferring
//     exact canonical lowest-ID shared-vocab mapping when all tokens match cleanly)
//     and re-encodes with dst_tok.
//   - .prompt_anchored_post_think: anchors strictly after the last [/THINK] or </think>
//     close marker so pre-think reasoning tokens never bleed across the boundary.
pub fn bridge_cross_tokenizer_suffix(src_tok &BpeTokenizer, dst_tok &BpeTokenizer, src_ids []u32, mode CrossBridgeMode, max_suffix_tokens int) CrossBridgeResult {
	if mode == .hard_reset || src_ids.len == 0 || src_tok == unsafe { nil }
		|| dst_tok == unsafe { nil } {
		return CrossBridgeResult{}
	}
	limit := if max_suffix_tokens > 0 { max_suffix_tokens } else { 8 }

	if mode == .prompt_anchored_post_think {
		full_text := src_tok.decode(src_ids)
		after_think := find_last_think_close_end(full_text)
		if after_think >= 0 {
			post_text := trim_to_valid_utf8_boundaries(full_text[after_think..])
			if post_text.len == 0 {
				return CrossBridgeResult{
					anchored_post_think: true
				}
			}
			// Re-tokenize post_text on src_tok to bound strictly to the trailing `limit` tokens
			// from the post-[/THINK] region, then bridge into dst_tok.
			post_src_ids := src_tok.encode_readonly(post_text)
			slice_start := if post_src_ids.len > limit { post_src_ids.len - limit } else { 0 }
			tail_ids := post_src_ids[slice_start..]
			tail_text := trim_to_valid_utf8_boundaries(src_tok.decode(tail_ids))
			if tail_text.len == 0 {
				return CrossBridgeResult{
					source_slice_len:    tail_ids.len
					anchored_post_think: true
				}
			}
			// Attempt shared-vocab canonical lowest-ID fast path on the post-think tail.
			mut mapped := []u32{cap: tail_ids.len}
			mut all_shared := tail_ids.len > 0
			for tid in tail_ids {
				if cid := match_shared_vocab_canonical_lowest_id(src_tok, dst_tok, tid) {
					mapped << cid
				} else {
					all_shared = false
					break
				}
			}
			if all_shared && dst_tok.decode(mapped) == tail_text {
				return CrossBridgeResult{
					bridged_ids:                 mapped
					decoded_suffix:              tail_text
					source_slice_len:            tail_ids.len
					used_shared_vocab_fast_path: true
					anchored_post_think:         true
				}
			}
			return CrossBridgeResult{
				bridged_ids:                 dst_tok.encode_readonly(tail_text)
				decoded_suffix:              tail_text
				source_slice_len:            tail_ids.len
				used_shared_vocab_fast_path: false
				anchored_post_think:         true
			}
		}
	}

	slice_start := if src_ids.len > limit { src_ids.len - limit } else { 0 }
	tail_ids := src_ids[slice_start..]
	raw_tail := src_tok.decode(tail_ids)
	tail_text := trim_to_valid_utf8_boundaries(raw_tail)
	if tail_text.len == 0 {
		return CrossBridgeResult{
			source_slice_len: tail_ids.len
		}
	}
	if tail_text == raw_tail {
		mut mapped := []u32{cap: tail_ids.len}
		mut all_shared := tail_ids.len > 0
		for tid in tail_ids {
			if cid := match_shared_vocab_canonical_lowest_id(src_tok, dst_tok, tid) {
				mapped << cid
			} else {
				all_shared = false
				break
			}
		}
		if all_shared && dst_tok.decode(mapped) == tail_text {
			return CrossBridgeResult{
				bridged_ids:                 mapped
				decoded_suffix:              tail_text
				source_slice_len:            tail_ids.len
				used_shared_vocab_fast_path: true
				anchored_post_think:         false
			}
		}
	}
	return CrossBridgeResult{
		bridged_ids:                 dst_tok.encode_readonly(tail_text)
		decoded_suffix:              tail_text
		source_slice_len:            tail_ids.len
		used_shared_vocab_fast_path: false
		anchored_post_think:         false
	}
}

@[inline]
fn is_flagged_c0_control(b u8) bool {
	if b == `\t` || b == `\n` || b == `\r` {
		return false
	}
	return b <= 0x1B || b == 0x7F
}

@[inline]
fn is_bidi_control_cp(cp u32) bool {
	return (cp >= 0x202A && cp <= 0x202E) || (cp >= 0x2066 && cp <= 0x2069)
}

@[inline]
fn is_zero_width_smuggling_cp(cp u32) bool {
	return (cp >= 0x200B && cp <= 0x200D) || cp == 0xFEFF
}

// Decode a single UTF-8 codepoint starting at s[i], returning (codepoint, byte_len).
// Invalid byte sequences fall back to byte_len=1 with raw byte value.
@[inline]
fn decode_utf8_step(s string, i int) (u32, int) {
	b0 := s[i]
	if b0 < 0x80 {
		return u32(b0), 1
	}
	if (b0 & 0xE0) == 0xC0 && i + 1 < s.len {
		b1 := s[i + 1]
		if (b1 & 0xC0) == 0x80 {
			cp := ((u32(b0 & 0x1F) << 6) | u32(b1 & 0x3F))
			if cp >= 0x80 {
				return cp, 2
			}
		}
	} else if (b0 & 0xF0) == 0xE0 && i + 2 < s.len {
		b1 := s[i + 1]
		b2 := s[i + 2]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 {
			cp := ((u32(b0 & 0x0F) << 12) | (u32(b1 & 0x3F) << 6) | u32(b2 & 0x3F))
			if cp >= 0x800 {
				return cp, 3
			}
		}
	} else if (b0 & 0xF8) == 0xF0 && i + 3 < s.len {
		b1 := s[i + 1]
		b2 := s[i + 2]
		b3 := s[i + 3]
		if (b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 {
			cp := ((u32(b0 & 0x07) << 18) | (u32(b1 & 0x3F) << 12) | (u32(b2 & 0x3F) << 6) | u32(b3 & 0x3F))
			if cp >= 0x10000 && cp <= 0x10FFFF {
				return cp, 4
			}
		}
	}
	return u32(b0), 1
}

// Detect and strip glitch/smuggled control characters from text:
//   - C0 control bytes: 0x00..0x1B and 0x7F (excluding \t, \n, \r)
//   - BiDi override/isolate controls: U+202A..U+202E, U+2066..U+2069
//   - Zero-width smuggling characters: U+200B..U+200D, U+FEFF
pub fn detect_glitch_or_smuggled_tokens(text string) GlitchSanitizeResult {
	if text.len == 0 {
		return GlitchSanitizeResult{}
	}
	// Fast path: pure safe ASCII avoids any allocation.
	mut needs_scan := false
	for i := 0; i < text.len; i++ {
		b := text[i]
		if b >= 0x80 || is_flagged_c0_control(b) {
			needs_scan = true
			break
		}
	}
	if !needs_scan {
		return GlitchSanitizeResult{
			sanitized: text
		}
	}

	max_flagged_codepoints := 256
	mut sb := strings.new_builder(text.len)
	mut c0_cnt := 0
	mut bidi_cnt := 0
	mut zw_cnt := 0
	mut flagged_cps := []u32{}
	mut i := 0
	for i < text.len {
		cp, step := decode_utf8_step(text, i)
		if step == 1 && is_flagged_c0_control(text[i]) {
			c0_cnt++
			if flagged_cps.len < max_flagged_codepoints {
				flagged_cps << cp
			}
			i++
			continue
		}
		if step >= 3 && is_bidi_control_cp(cp) {
			bidi_cnt++
			if flagged_cps.len < max_flagged_codepoints {
				flagged_cps << cp
			}
			i += step
			continue
		}
		if step >= 3 && is_zero_width_smuggling_cp(cp) {
			zw_cnt++
			if flagged_cps.len < max_flagged_codepoints {
				flagged_cps << cp
			}
			i += step
			continue
		}
		for k := 0; k < step; k++ {
			sb.write_u8(text[i + k])
		}
		i += step
	}
	flagged := (c0_cnt + bidi_cnt + zw_cnt) > 0
	return GlitchSanitizeResult{
		sanitized:          if flagged { sb.str() } else { text }
		flagged:            flagged
		c0_count:           c0_cnt
		bidi_count:         bidi_cnt
		zero_width_count:   zw_cnt
		flagged_codepoints: flagged_cps
	}
}
