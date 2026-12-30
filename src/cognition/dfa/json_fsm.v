module dfa

// JsonNumberState tracks strict RFC 8259 JSON number grammar state (including leading-zero rejection).
pub struct JsonNumberState {
pub mut:
	started          bool
	has_digit        bool
	leading_zero     bool
	has_dot          bool
	has_frac_digit   bool
	has_exp          bool
	exp_sign_allowed bool
	has_exp_digit    bool
}

@[inline]
pub fn (s &JsonNumberState) can_end() bool {
	return s.has_digit && (!s.has_dot || s.has_frac_digit) && (!s.has_exp || s.has_exp_digit)
}

@[inline]
pub fn (s &JsonNumberState) bitmask() u32 {
	mut bits := u32(0)
	if s.started {
		bits |= 1
	}
	if s.has_digit {
		bits |= 2
	}
	if s.leading_zero {
		bits |= 4
	}
	if s.has_dot {
		bits |= 8
	}
	if s.has_frac_digit {
		bits |= 16
	}
	if s.has_exp {
		bits |= 32
	}
	if s.exp_sign_allowed {
		bits |= 64
	}
	if s.has_exp_digit {
		bits |= 128
	}
	return bits
}

// step_byte advances JsonNumberState by one byte. Returns (ok, ended_by_delim).
@[inline]
pub fn (mut s JsonNumberState) step_byte(ch u8, allow_float bool) (bool, bool) {
	if !s.started && is_json_ws(ch) {
		return true, false
	}
	if !s.started && ch == `-` {
		s.started = true
		return true, false
	}
	if ch >= `0` && ch <= `9` {
		if s.has_exp {
			s.has_exp_digit = true
			s.exp_sign_allowed = false
			return true, false
		}
		if s.has_dot {
			s.has_frac_digit = true
			return true, false
		}
		// Reject RFC 8259 leading zero followed by another digit (e.g. `01`, `-01`).
		if s.leading_zero {
			return false, false
		}
		if !s.has_digit && ch == `0` {
			s.leading_zero = true
		}
		s.started = true
		s.has_digit = true
		return true, false
	}
	if allow_float && ch == `.` && s.has_digit && !s.has_dot && !s.has_exp {
		s.has_dot = true
		s.leading_zero = false
		return true, false
	}
	if allow_float && (ch == `e` || ch == `E`) && s.has_digit && (!s.has_dot || s.has_frac_digit)
		&& !s.has_exp {
		s.has_exp = true
		s.exp_sign_allowed = true
		s.leading_zero = false
		return true, false
	}
	if allow_float && (ch == `+` || ch == `-`) && s.exp_sign_allowed {
		s.exp_sign_allowed = false
		return true, false
	}
	if s.can_end() && (ch == `,` || ch == `}` || ch == `]` || is_json_ws(ch)) {
		return true, true
	}
	return false, false
}

pub fn parse_json_number_state(buf string, allow_float bool) (JsonNumberState, bool) {
	mut st := JsonNumberState{}
	for i := 0; i < buf.len; i++ {
		ok, ended := st.step_byte(buf[i], allow_float)
		if !ok || ended {
			return st, false
		}
	}
	return st, true
}

pub fn is_valid_json_number_literal(s string) bool {
	if s.len == 0 {
		return false
	}
	st, ok := parse_json_number_state(s, true)
	return ok && st.can_end()
}

pub enum JsonPdaExpect as u8 {
	expect_root
	expect_obj_key_or_end
	expect_obj_key
	expect_obj_colon
	expect_value
	expect_arr_val_or_end
	expect_comma_or_end
	in_number
	in_literal
	done
}

pub const json_pda_max_depth = 256

// JsonGrammarFsm is a zero-allocation pushdown automaton (PDA) for strict RFC 8259 JSON:
// - Fixed `{`/`[` container stack (matching `{}` vs `[]`, depth <= 256)
// - Strict string escapes (`"\/bfnrt` + 4 hex digits after `\u`) with lone-surrogate rejection
// - Strict number grammar with leading-zero rejection (`01` rejected)
// - Strict literal matching (`true`, `false`, `null`)
pub struct JsonGrammarFsm {
pub mut:
	depth               int
	in_string           bool
	escaped             bool
	started             bool
	stack               [256]u8
	expect              JsonPdaExpect = .expect_root
	string_is_key       bool
	unicode_hex_rem     u8
	unicode_val         u16
	await_low_surrogate u8 // 0=none, 1=expect '\', 2=expect 'u', 3=reading 4 low-surrogate hex digits
	utf8_rem            u8
	utf8_min_b          u8 = 0x80
	utf8_max_b          u8 = 0xBF
	num                 JsonNumberState
	lit_kind            u8 // 1=true, 2=false, 3=null
	lit_pos             u8
}

pub fn new_json_grammar_fsm() JsonGrammarFsm {
	return JsonGrammarFsm{}
}

pub fn (f &JsonGrammarFsm) complete() bool {
	if !f.started || f.in_string || f.escaped || f.unicode_hex_rem > 0
		|| f.await_low_surrogate != 0 || f.utf8_rem != 0 || f.depth != 0 {
		return false
	}
	if f.expect == .done {
		return true
	}
	if f.expect == .in_number {
		return f.num.can_end()
	}
	if f.expect == .in_literal {
		return f.lit_complete()
	}
	return false
}

@[inline]
pub fn is_json_ws(ch u8) bool {
	return ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r`
}

@[inline]
pub fn is_json_hex_digit(ch u8) bool {
	return (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`) || (ch >= `A` && ch <= `F`)
}

@[inline]
fn json_hex_nibble(ch u8) int {
	if ch >= `0` && ch <= `9` {
		return int(ch - `0`)
	}
	if ch >= `a` && ch <= `f` {
		return int(ch - `a` + 10)
	}
	if ch >= `A` && ch <= `F` {
		return int(ch - `A` + 10)
	}
	return -1
}

@[inline]
pub fn is_valid_json_escape(ch u8) bool {
	return ch == `"` || ch == `\\` || ch == `/` || ch == `b` || ch == `f` || ch == `n` || ch == `r`
		|| ch == `t` || ch == `u`
}

@[inline]
pub fn (f &JsonGrammarFsm) lit_target() string {
	return match f.lit_kind {
		1 { 'true' }
		2 { 'false' }
		3 { 'null' }
		else { '' }
	}
}

@[inline]
fn (f &JsonGrammarFsm) lit_complete() bool {
	t := f.lit_target()
	return t.len > 0 && int(f.lit_pos) == t.len
}

@[inline]
fn (mut f JsonGrammarFsm) after_value() {
	if f.depth == 0 {
		f.expect = .done
	} else {
		f.expect = .expect_comma_or_end
	}
}

@[inline]
fn (mut f JsonGrammarFsm) push_container(ch u8) bool {
	if f.depth >= json_pda_max_depth {
		return false
	}
	f.stack[f.depth] = ch
	f.depth++
	f.started = true
	f.expect = if ch == `{` {
		JsonPdaExpect.expect_obj_key_or_end
	} else {
		JsonPdaExpect.expect_arr_val_or_end
	}
	return true
}

@[inline]
fn (mut f JsonGrammarFsm) pop_container(close_ch u8) bool {
	if f.depth <= 0 {
		return false
	}
	open_ch := f.stack[f.depth - 1]
	if (open_ch == `{` && close_ch != `}`) || (open_ch == `[` && close_ch != `]`) {
		return false
	}
	f.depth--
	f.after_value()
	return true
}

@[inline]
fn (mut f JsonGrammarFsm) start_value_byte(ch u8) bool {
	if ch == `{` || ch == `[` {
		return f.push_container(ch)
	}
	if ch == `"` {
		f.started = true
		f.in_string = true
		f.string_is_key = false
		return true
	}
	if ch == `-` || (ch >= `0` && ch <= `9`) {
		f.started = true
		f.expect = .in_number
		f.num = JsonNumberState{}
		ok, _ := f.num.step_byte(ch, true)
		return ok
	}
	if ch == `t` {
		f.started = true
		f.expect = .in_literal
		f.lit_kind = 1
		f.lit_pos = 1
		return true
	}
	if ch == `f` {
		f.started = true
		f.expect = .in_literal
		f.lit_kind = 2
		f.lit_pos = 1
		return true
	}
	if ch == `n` {
		f.started = true
		f.expect = .in_literal
		f.lit_kind = 3
		f.lit_pos = 1
		return true
	}
	return false
}

// feed_byte advances the PDA by a single UTF-8 byte without any heap allocations.
pub fn (mut f JsonGrammarFsm) feed_byte(ch u8) bool {
	if f.in_string {
		if f.utf8_rem > 0 {
			if ch < f.utf8_min_b || ch > f.utf8_max_b {
				return false
			}
			f.utf8_min_b = 0x80
			f.utf8_max_b = 0xBF
			f.utf8_rem--
			return true
		}
		if f.unicode_hex_rem > 0 {
			nib := json_hex_nibble(ch)
			if nib < 0 {
				return false
			}
			// Fail fast on low-surrogate prefix digits (must be 0xDC00..0xDFFF)
			// so json_fsm_allowed_bytes matches feed_byte byte-for-byte.
			if f.await_low_surrogate == 3 {
				if f.unicode_hex_rem == 4 && nib != 0x0d {
					return false
				}
				if f.unicode_hex_rem == 3 && nib < 0x0c {
					return false
				}
			}
			f.unicode_val = (f.unicode_val << 4) | u16(nib)
			f.unicode_hex_rem--
			if f.unicode_hex_rem == 0 {
				cp := f.unicode_val
				f.unicode_val = 0
				if f.await_low_surrogate == 3 {
					if cp < 0xdc00 || cp > 0xdfff {
						return false
					}
					f.await_low_surrogate = 0
				} else if cp >= 0xd800 && cp <= 0xdbff {
					f.await_low_surrogate = 1
				} else if cp >= 0xdc00 && cp <= 0xdfff {
					return false
				}
			}
			return true
		}
		if f.await_low_surrogate == 1 {
			if ch != `\\` {
				return false
			}
			f.await_low_surrogate = 2
			return true
		}
		if f.await_low_surrogate == 2 {
			if ch != `u` {
				return false
			}
			f.await_low_surrogate = 3
			f.unicode_hex_rem = 4
			f.unicode_val = 0
			return true
		}
		if f.escaped {
			if !is_valid_json_escape(ch) {
				return false
			}
			f.escaped = false
			if ch == `u` {
				f.unicode_hex_rem = 4
				f.unicode_val = 0
			}
			return true
		}
		if ch == `\\` {
			f.escaped = true
			return true
		}
		if ch == `"` {
			f.in_string = false
			if f.string_is_key {
				f.string_is_key = false
				f.expect = .expect_obj_colon
			} else {
				f.after_value()
			}
			return true
		}
		if ch < 0x20 {
			return false
		}
		if ch >= 0x80 {
			if (ch & 0xC0) == 0x80 {
				return false
			}
			if ch >= 0xC2 && ch <= 0xDF {
				f.utf8_rem = 1
				f.utf8_min_b = 0x80
				f.utf8_max_b = 0xBF
			} else if ch >= 0xE0 && ch <= 0xEF {
				f.utf8_rem = 2
				f.utf8_min_b = if ch == 0xE0 { u8(0xA0) } else { u8(0x80) }
				f.utf8_max_b = if ch == 0xED { u8(0x9F) } else { u8(0xBF) }
			} else if ch >= 0xF0 && ch <= 0xF4 {
				f.utf8_rem = 3
				f.utf8_min_b = if ch == 0xF0 { u8(0x90) } else { u8(0x80) }
				f.utf8_max_b = if ch == 0xF4 { u8(0x8F) } else { u8(0xBF) }
			} else {
				return false
			}
		}
		return true
	}

	if f.expect == .in_number {
		ok, ended := f.num.step_byte(ch, true)
		if !ok {
			return false
		}
		if !ended {
			return true
		}
		// Number ended at delimiter `ch`; transition to post-value state and re-process `ch`.
		f.after_value()
	} else if f.expect == .in_literal {
		target := f.lit_target()
		if int(f.lit_pos) < target.len {
			if ch == target[f.lit_pos] {
				f.lit_pos++
				if int(f.lit_pos) == target.len {
					f.after_value()
				}
				return true
			}
			return false
		}
		f.after_value()
	}

	if is_json_ws(ch) {
		return true
	}

	match f.expect {
		.expect_root {
			if ch == `{` || ch == `[` {
				return f.push_container(ch)
			}
			return false
		}
		.expect_obj_key_or_end {
			if ch == `}` {
				return f.pop_container(`}`)
			}
			if ch == `"` {
				f.in_string = true
				f.string_is_key = true
				return true
			}
			return false
		}
		.expect_obj_key {
			if ch == `"` {
				f.in_string = true
				f.string_is_key = true
				return true
			}
			return false
		}
		.expect_obj_colon {
			if ch == `:` {
				f.expect = .expect_value
				return true
			}
			return false
		}
		.expect_value {
			return f.start_value_byte(ch)
		}
		.expect_arr_val_or_end {
			if ch == `]` {
				return f.pop_container(`]`)
			}
			return f.start_value_byte(ch)
		}
		.expect_comma_or_end {
			if f.depth <= 0 {
				return false
			}
			top := f.stack[f.depth - 1]
			if ch == `,` {
				f.expect = if top == `{` {
					JsonPdaExpect.expect_obj_key
				} else {
					JsonPdaExpect.expect_value
				}
				return true
			}
			if ch == `}` || ch == `]` {
				return f.pop_container(ch)
			}
			return false
		}
		.done {
			return false
		}
		else {
			return false
		}
	}
}

pub fn (mut f JsonGrammarFsm) feed_str(s string) bool {
	mut probe := *f
	for i := 0; i < s.len; i++ {
		if !probe.feed_byte(s[i]) {
			return false
		}
	}
	unsafe {
		*f = probe
	}
	return true
}

pub fn (f &JsonGrammarFsm) allows_token_str(tok string) bool {
	mut probe := *f
	for i := 0; i < tok.len; i++ {
		if !probe.feed_byte(tok[i]) {
			return false
		}
	}
	return true
}

// pda_state_signature returns a compact 64-bit FNV-1a hash of the full PDA state
// (container stack, expect state, string/escape/unicode state, number/leading_zero state, literal state).
pub fn (f &JsonGrammarFsm) pda_state_signature() u64 {
	mut h := u64(14695981039346656037)
	prime := u64(1099511628211)
	h ^= u64(f.depth)
	h *= prime
	for i := 0; i < f.depth && i < json_pda_max_depth; i++ {
		h ^= u64(f.stack[i])
		h *= prime
	}
	h ^= u64(u8(f.expect))
	h *= prime
	mut flags := u64(0)
	if f.in_string {
		flags |= 1
	}
	if f.escaped {
		flags |= 2
	}
	if f.started {
		flags |= 4
	}
	if f.string_is_key {
		flags |= 8
	}
	flags |= u64(f.unicode_hex_rem) << 4
	flags |= u64(f.lit_kind) << 8
	flags |= u64(f.lit_pos) << 12
	flags |= u64(f.num.bitmask()) << 16
	flags |= u64(f.await_low_surrogate) << 24
	flags |= u64(f.unicode_val) << 28
	if f.utf8_rem > 0 {
		flags |= u64(f.utf8_rem) << 44
		flags |= u64(f.utf8_min_b) << 48
		flags |= u64(f.utf8_max_b) << 56
	}
	h ^= flags
	h *= prime
	return h
}
