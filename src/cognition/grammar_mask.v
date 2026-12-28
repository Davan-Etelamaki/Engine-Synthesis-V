module cognition

import sync
import tokenizer

struct FreetextMaskCacheEntry {
	key       u64
	vocab_len int
	mask      []u32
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

fn cached_json_freetext_shortcut_mask(vocab []string) []u32 {
	key := freetext_vocab_fingerprint(vocab)
	mut memo := unsafe { freetext_mask_memo }
	memo.mu.@lock()
	for e in memo.entries {
		if e.key == key && e.vocab_len == vocab.len {
			mask := e.mask
			memo.mu.unlock()
			return mask
		}
	}
	memo.mu.unlock()
	cache := tokenizer.new_json_freetext_token_cache(vocab)
	mask := cache.shortcut_mask(0, 0, -1)
	memo.mu.@lock()
	for e in memo.entries {
		if e.key == key && e.vocab_len == vocab.len {
			existing := e.mask
			memo.mu.unlock()
			return existing
		}
	}
	if memo.entries.len >= 8 {
		memo.entries.delete(0)
	}
	memo.entries << FreetextMaskCacheEntry{
		key:       key
		vocab_len: vocab.len
		mask:      mask
	}
	memo.mu.unlock()
	return mask
}

// VocabBitmask packs per-token grammar admissibility into 32-bit words (XGrammar style).
pub struct VocabBitmask {
pub:
	vocab_size int
pub mut:
	words []u32
}

pub fn new_vocab_bitmask(vocab_size int) VocabBitmask {
	n := if vocab_size > 0 { vocab_size } else { 0 }
	n_words := (n + 31) / 32
	return VocabBitmask{
		vocab_size: n
		words:      []u32{len: n_words}
	}
}

pub fn (mut b VocabBitmask) set_allowed(id int) {
	if id < 0 || id >= b.vocab_size {
		return
	}
	b.words[id >> 5] |= u32(1) << u32(id & 31)
}

pub fn (mut b VocabBitmask) clear_allowed(id int) {
	if id < 0 || id >= b.vocab_size {
		return
	}
	b.words[id >> 5] &= ~(u32(1) << u32(id & 31))
}

pub fn (mut b VocabBitmask) allow_all() {
	if b.vocab_size <= 0 || b.words.len == 0 {
		return
	}
	full_words := b.vocab_size >> 5
	for i := 0; i < full_words; i++ {
		b.words[i] = u32(0xffffffff)
	}
	rem := b.vocab_size & 31
	if rem > 0 {
		b.words[full_words] = (u32(1) << u32(rem)) - u32(1)
	}
}

pub fn (b &VocabBitmask) is_allowed(id int) bool {
	if id < 0 || id >= b.vocab_size {
		return false
	}
	return ((b.words[id >> 5] >> u32(id & 31)) & u32(1)) != 0
}

pub fn (b &VocabBitmask) allowed_count() int {
	mut count := 0
	for id := 0; id < b.vocab_size; id++ {
		if b.is_allowed(id) {
			count++
		}
	}
	return count
}

// as_u32_words returns packed 32-bit bitmask words ready for cuda.apply_token_bitmask_f32.
pub fn (b &VocabBitmask) as_u32_words() []u32 {
	return b.words
}

// compile_json_mask builds a split-vocab bitmask for the current JsonGrammarFsm state:
// context-independent string tokens take the fast path via the tokenizer's precomputed
// freetext class cache, while structural/boundary tokens are validated against the
// zero-allocation PDA transition probe.
pub fn compile_json_mask(fsm JsonGrammarFsm, vocab []string) VocabBitmask {
	mut mask := new_vocab_bitmask(vocab.len)
	fast_str := fsm.in_string && !fsm.escaped && fsm.unicode_hex_rem == 0
	mut fast_mask := []u32{}
	if fast_str {
		fast_mask = cached_json_freetext_shortcut_mask(vocab)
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
		if is_json_ws(ch) {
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
fn allows_template_string_token_fast(in_str_init bool, esc_init bool, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	mut in_str := in_str_init
	mut esc := esc_init
	mut hex_rem := 0
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if in_str {
			if hex_rem > 0 {
				if !is_json_hex_digit(ch) {
					return false
				}
				hex_rem--
				continue
			}
			if esc {
				if !is_valid_json_escape(ch) {
					return false
				}
				esc = false
				if ch == `u` {
					hex_rem = 4
				}
				continue
			}
			if ch == `\\` {
				esc = true
				continue
			}
			if ch == `"` {
				return allows_post_value_tail_fast(more_req, has_opt, active_suffix,
					suffix_consumed, tok, i + 1)
			}
			if ch < 0x20 {
				return false
			}
		} else {
			if is_json_ws(ch) {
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
fn allows_template_number_token_fast(init_st &JsonNumberState, allow_float bool, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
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
		if pos == 0 && is_json_ws(ch) {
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
fn allows_template_container_token_fast(init_fsm &JsonGrammarFsm, open_ch u8, more_req bool, has_opt bool, active_suffix string, suffix_consumed int, tok string) bool {
	mut sub := *init_fsm
	for i := 0; i < tok.len; i++ {
		ch := tok[i]
		if !sub.started {
			if is_json_ws(ch) {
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
			if !in_s && is_json_ws(ch) {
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
			if !in_s && is_json_ws(ch) {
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
pub fn compile_template_mask(ctrl &DynamicTemplateController, fsm &JsonGrammarFsm, vocab []string) VocabBitmask {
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
		parse_json_number_state(ctrl.value_buf, allow_float)
	} else {
		JsonNumberState{}, true
	}
	init_container_fsm := if f.field_type == 'array' || f.field_type == 'object' {
		ctrl.value_fsm
	} else {
		new_json_grammar_fsm()
	}
	is_enum := f.enum_values.len > 0
	fast_str := !is_enum && f.field_type == 'string' && ctrl.value_in_string && !ctrl.value_escaped
	mut fast_mask := []u32{}
	if fast_str {
		fast_mask = cached_json_freetext_shortcut_mask(vocab)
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
					allows_template_string_token_fast(ctrl.value_in_string, ctrl.value_escaped,
						more_req, has_opt, active_suffix, suffix_consumed, tok)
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
pub fn compile_template_mask_words(ctrl &DynamicTemplateController, fsm &JsonGrammarFsm, vocab []string) []u32 {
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
	empty_fsm := new_json_grammar_fsm()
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
pub fn try_fast_forward_template(mut ctrl DynamicTemplateController, mut fsm JsonGrammarFsm) string {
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
