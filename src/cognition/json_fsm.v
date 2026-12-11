module cognition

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

pub const json_pda_max_depth = 64

// JsonGrammarFsm is a zero-allocation pushdown automaton (PDA) for strict RFC 8259 JSON:
// - Fixed `{`/`[` container stack (matching `{}` vs `[]`)
// - Strict string escapes (`"\/bfnrt` + 4 hex digits after `\u`)
// - Strict number grammar with leading-zero rejection (`01` rejected)
// - Strict literal matching (`true`, `false`, `null`)
pub struct JsonGrammarFsm {
pub mut:
	depth           int
	in_string       bool
	escaped         bool
	started         bool
	stack           [64]u8
	expect          JsonPdaExpect = .expect_root
	string_is_key   bool
	unicode_hex_rem u8
	num             JsonNumberState
	lit_kind        u8 // 1=true, 2=false, 3=null
	lit_pos         u8
}

pub fn new_json_grammar_fsm() JsonGrammarFsm {
	return JsonGrammarFsm{}
}

pub fn (f &JsonGrammarFsm) complete() bool {
	if !f.started || f.in_string || f.escaped || f.unicode_hex_rem > 0 || f.depth != 0 {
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
fn is_json_ws(ch u8) bool {
	return ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r`
}

@[inline]
fn is_json_hex_digit(ch u8) bool {
	return (ch >= `0` && ch <= `9`) || (ch >= `a` && ch <= `f`) || (ch >= `A` && ch <= `F`)
}

@[inline]
fn is_valid_json_escape(ch u8) bool {
	return ch == `"` || ch == `\\` || ch == `/` || ch == `b` || ch == `f` || ch == `n` || ch == `r`
		|| ch == `t` || ch == `u`
}

@[inline]
fn (f &JsonGrammarFsm) lit_target() string {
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
		if f.unicode_hex_rem > 0 {
			if !is_json_hex_digit(ch) {
				return false
			}
			f.unicode_hex_rem--
			return true
		}
		if f.escaped {
			if !is_valid_json_escape(ch) {
				return false
			}
			f.escaped = false
			if ch == `u` {
				f.unicode_hex_rem = 4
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

pub fn (mut f JsonGrammarFsm) feed_bytes(b []u8) bool {
	mut probe := *f
	for ch in b {
		if !probe.feed_byte(ch) {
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

pub fn (f &JsonGrammarFsm) allows_token_bytes(b []u8) bool {
	mut probe := *f
	for ch in b {
		if !probe.feed_byte(ch) {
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
	h ^= flags
	h *= prime
	return h
}
