module grammar

import cognition.dfa
import contracts
import sync
import tokenizer

struct FreetextMaskCacheEntry {
	key            u64
	vocab_len      int
	cache          tokenizer.JsonFreetextTokenCache
	unbounded_mask []u32
}

struct FreetextMaskMemo {
mut:
	mu      sync.Mutex
	entries []FreetextMaskCacheEntry
}

const freetext_mask_memo = &FreetextMaskMemo{}

fn freetext_vocab_fingerprint(vocab []string) u64 {
	mut h := u64(14695981039346656037)
	h ^= u64(vocab.len)
	h *= u64(1099511628211)
	h ^= u64(voidptr(vocab.data))
	h *= u64(1099511628211)
	if vocab.len == 0 {
		return h
	}
	step := if vocab.len <= 128 { 1 } else { vocab.len / 64 }
	for i := 0; i < vocab.len; i += step {
		tok := vocab[i]
		h ^= u64(i)
		h *= u64(1099511628211)
		for b in tok {
			h ^= u64(b)
			h *= u64(1099511628211)
		}
		h ^= u64(0xff)
		h *= u64(1099511628211)
	}
	last := vocab[vocab.len - 1]
	for b in last {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return h
}

fn cached_json_freetext_entry(vocab []string) FreetextMaskCacheEntry {
	key := freetext_vocab_fingerprint(vocab)
	mut memo := unsafe { freetext_mask_memo }
	memo.mu.@lock()
	for e in memo.entries {
		if e.key == key && e.vocab_len == vocab.len {
			memo.mu.unlock()
			return e
		}
	}
	memo.mu.unlock()
	cache := tokenizer.new_json_freetext_token_cache(vocab)
	entry := FreetextMaskCacheEntry{
		key:            key
		vocab_len:      vocab.len
		cache:          cache
		unbounded_mask: cache.shortcut_mask(0, 0, -1)
	}
	memo.mu.@lock()
	for e in memo.entries {
		if e.key == key && e.vocab_len == vocab.len {
			memo.mu.unlock()
			return e
		}
	}
	if memo.entries.len >= 8 {
		memo.entries.delete(0)
	}
	memo.entries << entry
	memo.mu.unlock()
	return entry
}

struct JsonStringLenState {
mut:
	cur_len           int
	esc               bool
	hex_rem           int
	hex_digits        int
	hex_val           u32
	pending_high_surr bool
	utf8_rem          int
	utf8_min_b        u8 = 0x80
	utf8_max_b        u8 = 0xBF
	invalid           bool
}

@[inline]
fn json_hex_nibble(ch u8) u32 {
	if ch >= `0` && ch <= `9` {
		return u32(ch - `0`)
	}
	if ch >= `a` && ch <= `f` {
		return u32(ch - `a` + 10)
	}
	return u32(ch - `A` + 10)
}

@[inline]
fn json_string_step_char(mut st JsonStringLenState, ch u8) bool {
	if st.utf8_rem > 0 {
		if ch < st.utf8_min_b || ch > st.utf8_max_b {
			return false
		}
		st.utf8_min_b = 0x80
		st.utf8_max_b = 0xBF
		st.utf8_rem--
		return true
	}
	if st.hex_rem > 0 {
		if !dfa.is_json_hex_digit(ch) {
			return false
		}
		st.hex_val = (st.hex_val << 4) | json_hex_nibble(ch)
		st.hex_digits++
		st.hex_rem--
		if st.hex_rem == 0 {
			val := st.hex_val
			st.hex_val = 0
			st.hex_digits = 0
			if st.pending_high_surr && val >= 0xDC00 && val <= 0xDFFF {
				// Collapses with preceding high surrogate into a single RFC 8259 code point.
				st.pending_high_surr = false
			} else {
				st.cur_len++
				st.pending_high_surr = val >= 0xD800 && val <= 0xDBFF
			}
		}
		return true
	}
	if st.esc {
		if !dfa.is_valid_json_escape(ch) {
			return false
		}
		st.esc = false
		if ch == `u` {
			st.hex_rem = 4
			st.hex_digits = 0
			st.hex_val = 0
		} else {
			st.pending_high_surr = false
			st.cur_len++
		}
		return true
	}
	if ch == `\\` {
		st.esc = true
		return true
	}
	if ch < 0x20 {
		return false
	}
	st.pending_high_surr = false
	if ch < 0x80 {
		st.cur_len++
		return true
	}
	if (ch & 0xC0) == 0x80 {
		return false
	}
	if ch >= 0xC2 && ch <= 0xDF {
		st.utf8_rem = 1
		st.utf8_min_b = 0x80
		st.utf8_max_b = 0xBF
		st.cur_len++
		return true
	}
	if ch >= 0xE0 && ch <= 0xEF {
		st.utf8_rem = 2
		st.utf8_min_b = if ch == 0xE0 { u8(0xA0) } else { u8(0x80) }
		st.utf8_max_b = if ch == 0xED { u8(0x9F) } else { u8(0xBF) }
		st.cur_len++
		return true
	}
	if ch >= 0xF0 && ch <= 0xF4 {
		st.utf8_rem = 3
		st.utf8_min_b = if ch == 0xF0 { u8(0x90) } else { u8(0x80) }
		st.utf8_max_b = if ch == 0xF4 { u8(0x8F) } else { u8(0xBF) }
		st.cur_len++
		return true
	}
	return false
}

fn json_string_len_state(buf string) JsonStringLenState {
	mut st := JsonStringLenState{}
	for i := 0; i < buf.len; i++ {
		if !json_string_step_char(mut st, buf[i]) {
			st.invalid = true
			return st
		}
	}
	return st
}

// VocabBitmask packs per-token grammar admissibility into 32-bit words (XGrammar style).
// Canonical definition lives in L0 `src/contracts/model_vision_graph_ports.v`.
pub type VocabBitmask = contracts.VocabBitmask

pub fn new_vocab_bitmask(vocab_size int) contracts.VocabBitmask {
	return contracts.new_vocab_bitmask(vocab_size)
}

// compile_json_mask builds a split-vocab bitmask for the current JsonGrammarFsm state:
// context-independent string tokens take the fast path via the tokenizer's precomputed
// freetext class cache (which excludes stray UTF-8 continuation bytes), while
// structural/boundary tokens fall back to the zero-allocation PDA transition probe.
// Note: `dfa.JsonGrammarFsm.feed_byte` does not yet track `utf8_rem`, so stray
// continuation bytes routed to `fsm.allows_token_str` follow the DFA's byte rule until
// the DFA is updated separately.
pub fn compile_json_mask(fsm dfa.JsonGrammarFsm, vocab []string) VocabBitmask {
	mut mask := new_vocab_bitmask(vocab.len)
	fast_str := fsm.in_string && !fsm.escaped && fsm.unicode_hex_rem == 0
	mut fast_mask := []u32{}
	if fast_str {
		fast_mask = cached_json_freetext_entry(vocab).unbounded_mask
	}
	for id, tok in vocab {
		if tok.len == 0 {
			continue
		}
		if fast_str && tokenizer.json_freetext_mask_contains(fast_mask, id) {
			mask.set_allowed(id)
			continue
		}
		if fsm.allows_token_str(tok) {
			mask.set_allowed(id)
		}
	}
	return mask
}

@[inline]
fn allows_post_value_tail_fast(more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string, start_idx int) bool {
	mut seen_comma := false
	mut sfx_pos := suffix_consumed
	for i := start_idx; i < tok.len; i++ {
		ch := tok[i]
		if dfa.is_json_ws(ch) {
			continue
		}
		if more_req {
			if ch == `,` && !seen_comma {
				seen_comma = true
				continue
			}
			return false
		}
		if has_opt && ch == `,` && !seen_comma && sfx_pos == suffix_consumed {
			seen_comma = true
			continue
		}
		if !seen_comma && sfx_pos < active_suffix.len && ch == active_suffix[sfx_pos] {
			sfx_pos++
			continue
		}
		return false
	}
	return true
}

@[inline]
fn allows_template_string_token_fast(in_str_init bool, init_st &JsonStringLenState, min_len int, max_len int, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	if init_st.invalid {
		return false
	}
	eff_min := if min_len < 0 { 0 } else { min_len }
	if max_len >= 0 && (init_st.cur_len > max_len || eff_min > max_len) {
		return false
	}
	mut in_str := in_str_init
	mut st := *init_st
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if in_str {
			if st.hex_rem == 0 && !st.esc && st.utf8_rem == 0 && ch == `"` {
				if st.cur_len < eff_min || (max_len >= 0 && st.cur_len > max_len) {
					return false
				}
				return allows_post_value_tail_fast(more_req, has_opt, active_suffix,
					suffix_consumed, tok, i + 1)
			}
			if !st.esc && st.hex_rem == 0 && ch == `\\` && max_len >= 0 && st.cur_len >= max_len
				&& !st.pending_high_surr {
				return false
			}
			if st.esc && st.hex_rem == 0 && ch == `u` && max_len >= 0 && st.cur_len >= max_len
				&& !st.pending_high_surr {
				return false
			}
			if !json_string_step_char(mut st, ch) {
				return false
			}
			if max_len >= 0 && st.cur_len > max_len {
				return false
			}
			if max_len >= 0 && st.cur_len == max_len && st.pending_high_surr && st.hex_rem > 0 {
				// Only a low surrogate (\uDC00..\uDFFF) fits at the max_len ceiling.
				if st.hex_digits == 1 && (st.hex_val & 0x0f) != 0x0d {
					return false
				}
				if st.hex_digits == 2 && (st.hex_val & 0x0f) < 0x0c {
					return false
				}
			}
		} else {
			if dfa.is_json_ws(ch) {
				continue
			}
			if ch == `"` {
				in_str = true
				continue
			}
			return false
		}
	}
	return true
}

@[inline]
fn allows_template_number_token_fast(init_st &dfa.JsonNumberState, allow_float bool, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	mut st := *init_st
	for i := 0; i < tok.len; i++ {
		ok, ended := st.step_byte(tok[i], allow_float)
		if !ok {
			return false
		}
		if ended {
			return allows_post_value_tail_fast(more_req, has_opt, active_suffix, suffix_consumed,
				tok, i)
		}
	}
	return true
}

// Zero-allocation literal prefix matcher (for `true`, `false`, `null`, or any enum literal).
@[inline]
fn matches_literal_with_tail(target string, buf string, tok string, more_req bool, has_opt bool, active_suffix string, suffix_consumed int) bool {
	if buf.len > target.len {
		return false
	}
	for k := 0; k < buf.len; k++ {
		if buf[k] != target[k] {
			return false
		}
	}
	mut pos := buf.len
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if pos == 0 && dfa.is_json_ws(ch) {
			continue
		}
		if pos < target.len {
			if ch != target[pos] {
				return false
			}
			pos++
			if pos == target.len {
				return allows_post_value_tail_fast(more_req, has_opt, active_suffix,
					suffix_consumed, tok, i + 1)
			}
		} else {
			return allows_post_value_tail_fast(more_req, has_opt, active_suffix, suffix_consumed,
				tok, i)
		}
	}
	return true
}

@[inline]
fn allows_template_boolean_token_fast(trimmed_buf string, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	return matches_literal_with_tail('true', trimmed_buf, tok, more_req, has_opt, active_suffix,
		suffix_consumed)
		|| matches_literal_with_tail('false', trimmed_buf, tok, more_req, has_opt, active_suffix,
			suffix_consumed)
}

@[inline]
fn allows_template_null_token_fast(trimmed_buf string, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	return matches_literal_with_tail('null', trimmed_buf, tok, more_req, has_opt, active_suffix,
		suffix_consumed)
}

@[inline]
fn allows_template_enum_token_fast(trimmed_buf string, enum_vals []string, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	for ev in enum_vals {
		if matches_literal_with_tail(ev, trimmed_buf, tok, more_req, has_opt, active_suffix,
			suffix_consumed) {
			return true
		}
	}
	return false
}

@[inline]
fn allows_template_container_token_fast(init_fsm &dfa.JsonGrammarFsm, open_ch u8, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	mut sub := *init_fsm
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if !sub.started {
			if dfa.is_json_ws(ch) {
				continue
			}
			if ch != open_ch {
				return false
			}
		}
		if !sub.feed_byte(ch) {
			return false
		}
		if sub.complete() {
			return allows_post_value_tail_fast(more_req, has_opt, active_suffix, suffix_consumed,
				tok, i + 1)
		}
	}
	return true
}

// Mask token 0 when `ctrl.active && !ctrl.awaiting_value` (or `ctrl.awaiting_optional_key`).
fn compile_pending_json_mask(ctrl &DynamicTemplateController, vocab []string) VocabBitmask {
	mut mask := new_vocab_bitmask(vocab.len)
	if ctrl.awaiting_optional_key {
		opt_fields := ctrl.remaining_optional_fields()
		rem_sfx := if ctrl.suffix_consumed < ctrl.active_suffix.len {
			ctrl.active_suffix[ctrl.suffix_consumed..]
		} else {
			''
		}
		buf := ctrl.optional_key_buf.trim_left(' \t\r\n')
		for id, tok in vocab {
			if tok.len == 0 {
				continue
			}
			// Allow closing suffix (e.g. `}` or `}}`) when no comma started yet.
			if buf.len == 0 && rem_sfx.len > 0 {
				if matches_literal_with_tail(rem_sfx, '', tok, false, false, '', 0) {
					mask.set_allowed(id)
					continue
				}
			}
			// Allow `,` + `"<opt_key>":` prefix for any remaining optional field.
			mut ok := false
			for f in opt_fields {
				key_lit := ',"' + escape_json_key(f.name) + '":'
				if matches_literal_with_tail(key_lit, buf, tok, false, false, '', 0) {
					ok = true
					break
				}
				if ctrl.comma_emitted {
					no_comma := '"' + escape_json_key(f.name) + '":'
					if matches_literal_with_tail(no_comma, buf, tok, false, false, '', 0) {
						ok = true
						break
					}
				}
			}
			if ok {
				mask.set_allowed(id)
			}
		}
		return mask
	}
	// Pending deterministic prefix before next_fast_forward_chunk() runs (e.g. token 0):
	// allow tokens whose non-whitespace bytes match the expected opening prefix (e.g. `{`).
	mut expected := ''
	if !ctrl.prefix_emitted {
		expected = ctrl.active_prefix
		if expected.ends_with('"') {
			expected = expected[..expected.len - 1]
		}
		if ctrl.field_idx < ctrl.active_fields.len {
			expected += '"' + escape_json_key(ctrl.active_fields[ctrl.field_idx].name) + '":'
		}
	} else if ctrl.field_idx < ctrl.active_fields.len {
		if ctrl.count_emitted_fields() > 0 && !ctrl.comma_emitted {
			expected = ','
		}
		expected += '"' + escape_json_key(ctrl.active_fields[ctrl.field_idx].name) + '":'
	} else if ctrl.suffix_consumed < ctrl.active_suffix.len {
		expected = ctrl.active_suffix[ctrl.suffix_consumed..]
	}
	if expected.len == 0 {
		mask.allow_all()
		return mask
	}
	pre := ctrl.pre_emitted_buf.trim_left(' \t\r\n')
	for id, tok in vocab {
		if tok.len == 0 {
			continue
		}
		// Match `pre + tok` against `expected`, ignoring JSON whitespace outside strings.
		mut ei := 0
		mut in_s := false
		mut ok := true
		for p := 0; p < pre.len; p++ {
			ch := pre[p]
			if !in_s && dfa.is_json_ws(ch) {
				continue
			}
			if ei >= expected.len || ch != expected[ei] {
				ok = false
				break
			}
			if ch == `"` {
				in_s = !in_s
			}
			ei++
		}
		if !ok {
			continue
		}
		for i := 0; i < tok.len; i++ {
			ch := tok[i]
			if !in_s && dfa.is_json_ws(ch) {
				continue
			}
			if ei >= expected.len {
				break
			}
			if ch != expected[ei] {
				ok = false
				break
			}
			if ch == `"` {
				in_s = !in_s
			}
			ei++
		}
		if ok {
			mask.set_allowed(id)
		}
	}
	return mask
}

// compile_template_mask builds a VocabBitmask constrained by the active DynamicTemplateController
// field type and closing boundaries, with all value_buf state hoisted outside the vocab loop.
pub fn compile_template_mask(ctrl &DynamicTemplateController, fsm &dfa.JsonGrammarFsm, vocab []string) VocabBitmask {
	if !ctrl.active {
		if fsm.started {
			return compile_json_mask(*fsm, vocab)
		}
		mut all := new_vocab_bitmask(vocab.len)
		for id, tok in vocab {
			if tok.len > 0 {
				all.set_allowed(id)
			}
		}
		return all
	}
	if ctrl.active_syntax == .qwen_xml {
		mut all := new_vocab_bitmask(vocab.len)
		for id, tok in vocab {
			if tok.len > 0 {
				all.set_allowed(id)
			}
		}
		return all
	}
	if !ctrl.awaiting_value {
		if ctrl.awaiting_optional_key || !ctrl.complete {
			return compile_pending_json_mask(ctrl, vocab)
		}
		return compile_json_mask(*fsm, vocab)
	}
	f := ctrl.current_field() or { return compile_json_mask(*fsm, vocab) }
	mut mask := new_vocab_bitmask(vocab.len)

	// Hoist all loop-invariant state outside the 248k-token vocabulary loop (zero inner allocs!).
	more_req := ctrl.has_more_fields()
	has_opt := ctrl.has_remaining_optional_fields()
	active_suffix := ctrl.active_suffix
	suffix_consumed := ctrl.suffix_consumed
	trimmed_buf := ctrl.value_buf.trim_left(' \t\r\n')
	allow_float := f.field_type == 'number'
	init_num, num_ok := if f.field_type == 'integer' || f.field_type == 'number' {
		dfa.parse_json_number_state(ctrl.value_buf, allow_float)
	} else {
		dfa.JsonNumberState{}, true
	}
	init_container_fsm := if f.field_type == 'array' || f.field_type == 'object' {
		ctrl.value_fsm
	} else {
		dfa.new_json_grammar_fsm()
	}
	is_enum := f.enum_values.len > 0
	mut str_st := if !is_enum && f.field_type == 'string' && ctrl.value_in_string {
		json_string_len_state(ctrl.value_buf)
	} else {
		JsonStringLenState{}
	}
	if ctrl.value_escaped {
		str_st = JsonStringLenState{
			...str_st
			esc: true
		}
	}
	fast_str := !is_enum && f.field_type == 'string' && ctrl.value_in_string && !str_st.invalid
		&& !str_st.esc && str_st.hex_rem == 0 && str_st.utf8_rem == 0 && !(str_st.pending_high_surr
		&& f.max_length >= 0 && str_st.cur_len == f.max_length)
	mut fast_mask := []u32{}
	if fast_str {
		entry := cached_json_freetext_entry(vocab)
		fast_mask = if f.min_length <= 0 && f.max_length < 0 {
			entry.unbounded_mask
		} else {
			entry.cache.shortcut_mask(str_st.cur_len, f.min_length, f.max_length)
		}
	}

	for id, tok in vocab {
		if tok.len == 0 {
			continue
		}
		if fast_str && tokenizer.json_freetext_mask_contains(fast_mask, id) {
			mask.set_allowed(id)
			continue
		}
		mut ok := false
		if is_enum {
			ok = allows_template_enum_token_fast(trimmed_buf, f.enum_values, more_req, has_opt,
				active_suffix, suffix_consumed, tok)
		} else {
			ok = match f.field_type {
				'string' {
					allows_template_string_token_fast(ctrl.value_in_string, &str_st, f.min_length,
						f.max_length, more_req, has_opt, active_suffix, suffix_consumed, tok)
				}
				'integer' {
					num_ok
						&& allows_template_number_token_fast(&init_num, false, more_req, has_opt, active_suffix, suffix_consumed, tok)
				}
				'number' {
					num_ok
						&& allows_template_number_token_fast(&init_num, true, more_req, has_opt, active_suffix, suffix_consumed, tok)
				}
				'boolean' {
					allows_template_boolean_token_fast(trimmed_buf, more_req, has_opt,
						active_suffix, suffix_consumed, tok)
				}
				'null' {
					allows_template_null_token_fast(trimmed_buf, more_req, has_opt, active_suffix,
						suffix_consumed, tok)
				}
				'array' {
					allows_template_container_token_fast(&init_container_fsm, `[`, more_req,
						has_opt, active_suffix, suffix_consumed, tok)
				}
				'object' {
					allows_template_container_token_fast(&init_container_fsm, `{`, more_req,
						has_opt, active_suffix, suffix_consumed, tok)
				}
				else {
					fsm.allows_token_str(tok)
				}
			}
			if !ok && f.nullable && !ctrl.value_in_string && !ctrl.value_started {
				ok = allows_template_null_token_fast(trimmed_buf, more_req, has_opt,
					active_suffix, suffix_consumed, tok)
			} else if !ok && f.nullable && !ctrl.value_in_string && trimmed_buf.starts_with('n') {
				ok = allows_template_null_token_fast(trimmed_buf, more_req, has_opt,
					active_suffix, suffix_consumed, tok)
			}
		}
		if ok {
			mask.set_allowed(id)
		}
	}
	return mask
}

// compile_template_mask_words returns []u32 bitmask words ready for cuda.apply_token_bitmask_f32.
pub fn compile_template_mask_words(ctrl &DynamicTemplateController, fsm &dfa.JsonGrammarFsm, vocab []string) []u32 {
	mask := compile_template_mask(ctrl, fsm, vocab)
	return mask.as_u32_words()
}

// compile_active_mask_words returns packed []u32 bitmask words whenever the controller
// is active on JSON syntax (including token 0 before fast-forward and optional-key selection),
// or an empty slice when inactive/complete/XML.
pub fn compile_active_mask_words(ctrl &DynamicTemplateController, vocab []string) []u32 {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return []u32{}
	}
	empty_fsm := dfa.new_json_grammar_fsm()
	return compile_template_mask_words(ctrl, &empty_fsm, vocab)
}

fn escape_json_key(k string) string {
	mut out := []u8{cap: k.len}
	for i := 0; i < k.len; i++ {
		ch := k[i]
		if ch == `"` || ch == `\\` {
			out << `\\`
		}
		out << ch
	}
	return out.bytestr()
}

fn strip_tool_call_wrappers_for_fsm(chunk string) string {
	mut s := chunk
	if idx := s.index('<tool_call>') {
		s = s[idx + 11..]
	}
	if idx := s.index('</tool_call>') {
		s = s[..idx]
	}
	return s
}

// try_fast_forward_template pulls the next deterministic fast-forward chunk from
// DynamicTemplateController and keeps JsonGrammarFsm synchronized with emitted JSON bytes.
pub fn try_fast_forward_template(mut ctrl DynamicTemplateController, mut fsm dfa.JsonGrammarFsm) string {
	syntax := ctrl.active_syntax
	chunk := if ctrl.factorspec.constraints.len > 0 {
		ctrl.next_speculative_draft()
	} else {
		ctrl.next_fast_forward_chunk()
	}
	if chunk.len > 0 && syntax == .json {
		json_part := strip_tool_call_wrappers_for_fsm(chunk)
		if json_part.len > 0 {
			fsm.feed_str(json_part)
		}
	}
	return chunk
}
