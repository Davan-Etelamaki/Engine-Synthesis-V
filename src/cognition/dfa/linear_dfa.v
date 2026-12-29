// Linear-time byte DFA matcher for quantified byte-class regex atoms
// (literals, \d, \w, \s, '.', '[...]', '[^...]', '?', '*', '+').
// Includes subset-constructed table_dfa with lazy Dead memo bitset, reverse DFA
// span recovery, and OnePass capture mode with zero exponential backtracking.
module dfa

const dfa_max_states = 512
pub const dfa_byte_alpha = 256
const dfa_table_atom_threshold = 8
const dfa_table_max_states = 256
const dfa_table_max_dead_words = (dfa_table_max_states + 63) / 64
const dfa_uncomputed_state = -1
const dfa_dead_state = -2
const onepass_max_groups = 16

pub struct ByteClassAtom {
pub mut:
	allowed [256]bool
}

pub fn (a &ByteClassAtom) matches(b u8) bool {
	return a.allowed[b]
}

fn (a &ByteClassAtom) is_empty() bool {
	for b in 0 .. dfa_byte_alpha {
		if a.allowed[b] {
			return false
		}
	}
	return true
}

fn (a &ByteClassAtom) overlaps(other &ByteClassAtom) (bool, u8) {
	for b in 0 .. dfa_byte_alpha {
		if a.allowed[b] && other.allowed[b] {
			return true, u8(b)
		}
	}
	return false, 0
}

fn make_literal_class(b u8) ByteClassAtom {
	mut a := ByteClassAtom{}
	a.allowed[b] = true
	return a
}

fn make_any_class() ByteClassAtom {
	mut a := ByteClassAtom{}
	for i in 0 .. dfa_byte_alpha {
		a.allowed[i] = i != int(`\n`)
	}
	return a
}

pub enum DfaQuant {
	one
	opt
	star
	plus
}

pub struct DfaAtom {
pub:
	cls   ByteClassAtom
	quant DfaQuant
}

// LinearByteDfa executes a compiled sequence of quantified byte-class atoms
// in deterministic linear time using bitset/boolean state simulation or a
// lazily populated table DFA with a dead-state memo bitset.
pub struct LinearByteDfa {
pub:
	atoms         []DfaAtom
	literal       string
	is_one        bool
	use_table     bool
	can_reach     []bool
	has_empty_cls bool
}

// LinearDfaMemo holds a lazy Dead memo bitset across unanchored searches
// so byte offsets proven unable to accept are never re-scanned.
pub struct LinearDfaMemo {
pub mut:
	dead_bits []u64
}

pub fn (mut m LinearDfaMemo) reset(input_len int) {
	words := (input_len + 64) / 64
	if m.dead_bits.len != words {
		m.dead_bits = []u64{len: words}
	} else {
		for i in 0 .. words {
			m.dead_bits[i] = 0
		}
	}
}

@[inline]
pub fn (m &LinearDfaMemo) is_dead(pos int) bool {
	w := pos >> 6
	if pos < 0 || w >= m.dead_bits.len {
		return false
	}
	return (m.dead_bits[w] & (u64(1) << (pos & 63))) != 0
}

@[inline]
pub fn (mut m LinearDfaMemo) mark_dead(pos int) {
	w := pos >> 6
	if pos >= 0 && w < m.dead_bits.len {
		m.dead_bits[w] |= u64(1) << (pos & 63)
	}
}

// TableByteDfa caches lazy subset-constructed DFA transitions and a Dead
// memo bitset for larger linear patterns without any global mutable state.
pub struct TableByteDfa {
pub:
	nfa_atoms      []DfaAtom
	can_reach      []bool
	word_len       int
	max_states     int = dfa_table_max_states
	max_dead_words int = dfa_table_max_dead_words
pub mut:
	num_states int
	accept     []bool
	dead_memo  []u64
	trans      []int
	state_sets [][]u64
	state_map  map[string]int
	truncated  bool
}

fn compute_can_reach(atoms []DfaAtom) ([]bool, bool) {
	n := atoms.len
	mut can_reach := []bool{len: n + 1}
	can_reach[n] = true
	mut has_empty := false
	for i := n - 1; i >= 0; i-- {
		empty := atoms[i].cls.is_empty()
		if empty {
			has_empty = true
		}
		match atoms[i].quant {
			.opt, .star {
				can_reach[i] = can_reach[i + 1]
			}
			.one, .plus {
				can_reach[i] = !empty && can_reach[i + 1]
			}
		}
	}
	return can_reach, has_empty
}

fn parse_byte_class_escape(esc u8) !ByteClassAtom {
	mut cls := ByteClassAtom{}
	match esc {
		`d` {
			for b := int(`0`); b <= int(`9`); b++ {
				cls.allowed[b] = true
			}
		}
		`w` {
			for b := int(`a`); b <= int(`z`); b++ {
				cls.allowed[b] = true
			}
			for b := int(`A`); b <= int(`Z`); b++ {
				cls.allowed[b] = true
			}
			for b := int(`0`); b <= int(`9`); b++ {
				cls.allowed[b] = true
			}
			cls.allowed[`_`] = true
		}
		`s` {
			for b in [u8(` `), `\t`, `\n`, `\r`, 0x0c, 0x0b] {
				cls.allowed[b] = true
			}
		}
		`D`, `W`, `S`, `x`, `n`, `t`, `r` {
			return error('linear_dfa: unsupported escape \\${esc.ascii_str()}')
		}
		else {
			cls = make_literal_class(esc)
		}
	}
	return cls
}

fn parse_dfa_atom_at(pattern string, start int) !(ByteClassAtom, DfaQuant, bool, u8, int) {
	mut i := start
	ch := pattern[i]
	mut cls := ByteClassAtom{}
	mut is_lit_byte := false
	mut lit_b := u8(0)
	if ch == `\\` {
		i++
		if i >= pattern.len {
			return error('linear_dfa: trailing backslash')
		}
		esc := pattern[i]
		i++
		cls = parse_byte_class_escape(esc)!
		if esc !in [`d`, `w`, `s`] {
			is_lit_byte = true
			lit_b = esc
		}
	} else if ch == `.` {
		cls = make_any_class()
		i++
	} else if ch == `[` {
		i++
		mut neg := false
		if i < pattern.len && pattern[i] == `^` {
			neg = true
			i++
		}
		mut closed := false
		for i < pattern.len {
			if pattern[i] == `]` {
				i++
				closed = true
				break
			}
			start_b := pattern[i]
			if i + 2 < pattern.len && pattern[i + 1] == `-` && pattern[i + 2] != `]` {
				end_b := pattern[i + 2]
				if end_b < start_b {
					return error('linear_dfa: reversed class range')
				}
				for b := int(start_b); b <= int(end_b); b++ {
					cls.allowed[b] = true
				}
				i += 3
			} else {
				cls.allowed[start_b] = true
				i++
			}
		}
		if !closed {
			return error('linear_dfa: unterminated character class')
		}
		if neg {
			for b in 0 .. dfa_byte_alpha {
				cls.allowed[b] = !cls.allowed[b]
			}
		}
	} else if ch == `*` || ch == `+` || ch == `?` || ch == `(` || ch == `)` || ch == `{`
		|| ch == `}` || ch == `|` {
		return error('linear_dfa: unsupported metacharacter ${ch.ascii_str()}')
	} else {
		cls = make_literal_class(ch)
		is_lit_byte = true
		lit_b = ch
		i++
	}
	mut quant := DfaQuant.one
	if i < pattern.len {
		match pattern[i] {
			`?` {
				quant = .opt
				i++
			}
			`*` {
				quant = .star
				i++
			}
			`+` {
				quant = .plus
				i++
			}
			else {}
		}
	}
	return cls, quant, is_lit_byte, lit_b, i
}

pub fn compile_simple_byte_dfa(pattern string) !LinearByteDfa {
	if pattern.len == 0 {
		return error('linear_dfa: empty pattern')
	}
	mut atoms := []DfaAtom{}
	mut lit_bytes := []u8{}
	mut all_lit := true
	mut i := 0
	for i < pattern.len {
		cls, quant, is_lit_byte, lit_b, next_i := parse_dfa_atom_at(pattern, i)!
		i = next_i
		if atoms.len >= dfa_max_states {
			return error('linear_dfa: pattern exceeds max states ${dfa_max_states}')
		}
		if is_lit_byte && quant == .one {
			lit_bytes << lit_b
		} else {
			all_lit = false
		}
		atoms << DfaAtom{
			cls:   cls
			quant: quant
		}
	}
	can_reach, has_empty := compute_can_reach(atoms)
	return LinearByteDfa{
		atoms:         atoms
		literal:       if all_lit { lit_bytes.bytestr() } else { '' }
		is_one:        all_lit
		use_table:     !all_lit && atoms.len >= dfa_table_atom_threshold
		can_reach:     can_reach
		has_empty_cls: has_empty
	}
}

pub fn dfa_epsilon_close(atoms []DfaAtom, mut cur []bool) {
	n := atoms.len
	for i := 0; i < n; i++ {
		if cur[i] && (atoms[i].quant == .opt || atoms[i].quant == .star) {
			cur[i + 1] = true
		}
	}
}

fn bitset_key(words []u64) string {
	mut raw := []u8{len: words.len * 8}
	for wi, w in words {
		base := wi * 8
		for bi in 0 .. 8 {
			raw[base + bi] = u8((w >> (bi * 8)) & 0xff)
		}
	}
	return raw.bytestr()
}

fn (mut t TableByteDfa) clear_cache() {
	t.accept.clear()
	t.dead_memo.clear()
	t.trans.clear()
	t.state_sets.clear()
	t.state_map.clear()
	t.num_states = 0
}

fn (mut t TableByteDfa) set_dead_bit(sid int) ! {
	eff_max_states := if t.max_states > 0 { t.max_states } else { dfa_table_max_states }
	eff_max_words := if t.max_dead_words > 0 { t.max_dead_words } else { dfa_table_max_dead_words }
	if sid < 0 || sid >= eff_max_states {
		return error('linear_dfa: dead_memo state ${sid} out of bounds [0, ${eff_max_states})')
	}
	w := sid >> 6
	if w >= eff_max_words {
		return error('linear_dfa: dead_memo word ${w} exceeds max_dead_words ${eff_max_words}')
	}
	for t.dead_memo.len <= w {
		if t.dead_memo.len >= eff_max_words {
			return error('linear_dfa: dead_memo exceeded max_dead_words ${eff_max_words}')
		}
		t.dead_memo << 0
	}
	t.dead_memo[w] |= u64(1) << (sid & 63)
}

pub fn (t &TableByteDfa) is_dead_state(sid int) bool {
	if sid == dfa_dead_state {
		return true
	}
	if sid < 0 || sid >= t.num_states {
		return false
	}
	w := sid >> 6
	if w >= t.dead_memo.len {
		return false
	}
	return (t.dead_memo[w] & (u64(1) << (sid & 63))) != 0
}

pub fn (mut t TableByteDfa) intern_state(words []u64) !int {
	n := t.nfa_atoms.len
	mut any_live := false
	for idx in 0 .. n + 1 {
		if (words[idx >> 6] & (u64(1) << (idx & 63))) != 0 && t.can_reach[idx] {
			any_live = true
			break
		}
	}
	if !any_live {
		return dfa_dead_state
	}
	key := bitset_key(words)
	if existing := t.state_map[key] {
		return existing
	}
	eff_max := if t.max_states > 0 { t.max_states } else { dfa_table_max_states }
	if i64(eff_max) > i64(0x7fffffff) / i64(dfa_byte_alpha) {
		t.truncated = true
		return error('linear_dfa: max_states ${eff_max} overflows transition table size')
	}
	max_trans := i64(eff_max) * i64(dfa_byte_alpha)
	if t.num_states >= eff_max || t.accept.len >= eff_max || t.state_sets.len >= eff_max
		|| t.state_map.len >= eff_max || i64(t.trans.len) + i64(dfa_byte_alpha) > max_trans {
		t.truncated = true
		return error('linear_dfa: table DFA exceeded max_states ${eff_max}')
	}
	sid := t.num_states
	t.num_states++
	t.state_sets << words.clone()
	t.state_map[key] = sid
	t.accept << ((words[n >> 6] & (u64(1) << (n & 63))) != 0)
	for _ in 0 .. dfa_byte_alpha {
		t.trans << dfa_uncomputed_state
	}
	return sid
}

pub fn (d &LinearByteDfa) new_table_dfa() TableByteDfa {
	n := d.atoms.len
	word_len := (n + 64) / 64
	mut t := TableByteDfa{
		nfa_atoms:      d.atoms
		can_reach:      if d.can_reach.len == n + 1 { d.can_reach } else { []bool{len: n + 1, init: true} }
		word_len:       word_len
		max_states:     dfa_table_max_states
		max_dead_words: dfa_table_max_dead_words
		accept:         []bool{}
		dead_memo:      []u64{}
		trans:          []int{}
		state_sets:     [][]u64{}
		state_map:      map[string]int{}
	}
	mut init_bool := []bool{len: n + 1}
	init_bool[0] = true
	dfa_epsilon_close(d.atoms, mut init_bool)
	mut init_words := []u64{len: word_len}
	for i in 0 .. n + 1 {
		if init_bool[i] {
			init_words[i >> 6] |= u64(1) << (i & 63)
		}
	}
	sid := t.intern_state(init_words) or {
		eprintln('[linear_dfa] WARN: ${err}; clearing table DFA cache')
		t.clear_cache()
		t.truncated = true
		return t
	}
	if sid == dfa_dead_state {
		t.set_dead_bit(0) or {
			eprintln('[linear_dfa] WARN: ${err}; clearing table DFA cache')
			t.clear_cache()
			t.truncated = true
		}
	}
	return t
}

fn (mut t TableByteDfa) step_state(sid int, b u8) int {
	if sid == dfa_dead_state || t.is_dead_state(sid) {
		return dfa_dead_state
	}
	off := sid * dfa_byte_alpha + int(b)
	cached := t.trans[off]
	if cached != dfa_uncomputed_state {
		return cached
	}
	n := t.nfa_atoms.len
	cur_words := t.state_sets[sid]
	mut nxt_bool := []bool{len: n + 1}
	mut any_live := false
	for i := 0; i < n; i++ {
		if (cur_words[i >> 6] & (u64(1) << (i & 63))) == 0 {
			continue
		}
		atom := t.nfa_atoms[i]
		if !atom.cls.matches(b) {
			continue
		}
		match atom.quant {
			.one, .opt {
				nxt_bool[i + 1] = true
				any_live = true
			}
			.star, .plus {
				nxt_bool[i] = true
				nxt_bool[i + 1] = true
				any_live = true
			}
		}
	}
	if !any_live {
		t.trans[off] = dfa_dead_state
		return dfa_dead_state
	}
	dfa_epsilon_close(t.nfa_atoms, mut nxt_bool)
	mut nxt_words := []u64{len: t.word_len}
	for i in 0 .. n + 1 {
		if nxt_bool[i] {
			nxt_words[i >> 6] |= u64(1) << (i & 63)
		}
	}
	nxt_sid := t.intern_state(nxt_words) or {
		eprintln('[linear_dfa] WARN: ${err}; clearing table DFA cache for NFA fallback')
		t.clear_cache()
		t.truncated = true
		return dfa_uncomputed_state
	}
	t.trans[off] = nxt_sid
	if nxt_sid == dfa_dead_state {
		return dfa_dead_state
	}
	return nxt_sid
}

// matches_full executes the lazy table DFA; returns (matched, ok). If the
// subset state cap is exceeded, ok is false so callers fall back to NFA.
pub fn (mut t TableByteDfa) matches_full(input string) (bool, bool) {
	if t.truncated {
		return false, false
	}
	if t.num_states == 0 {
		return false, true
	}
	mut sid := 0
	for b in input.bytes() {
		sid = t.step_state(sid, b)
		if sid == dfa_dead_state {
			return false, true
		}
		if sid == dfa_uncomputed_state {
			return false, false
		}
	}
	return t.accept[sid], true
}

fn (d &LinearByteDfa) matches_full_nfa(input string) bool {
	n := d.atoms.len
	if n == 0 {
		return input.len == 0
	}
	mut cur := []bool{len: n + 1}
	mut nxt := []bool{len: n + 1}
	cur[0] = true
	dfa_epsilon_close(d.atoms, mut cur)
	for b in input.bytes() {
		for k in 0 .. n + 1 {
			nxt[k] = false
		}
		mut any_live := false
		for i := 0; i < n; i++ {
			if !cur[i] {
				continue
			}
			atom := d.atoms[i]
			if !atom.cls.matches(b) {
				continue
			}
			match atom.quant {
				.one, .opt {
					nxt[i + 1] = true
					any_live = true
				}
				.star, .plus {
					nxt[i] = true
					nxt[i + 1] = true
					any_live = true
				}
			}
		}
		if !any_live {
			return false
		}
		dfa_epsilon_close(d.atoms, mut nxt)
		for k in 0 .. n + 1 {
			cur[k] = nxt[k]
		}
	}
	return cur[n]
}

// matches_full_table runs the lazy table DFA path explicitly and returns
// (matched, used_table) so callers/tests can verify table dispatch.
pub fn (d &LinearByteDfa) matches_full_table(input string) (bool, bool) {
	if d.is_one {
		return input == d.literal, false
	}
	if d.atoms.len == 0 {
		return input.len == 0, false
	}
	if d.can_reach.len > 0 && !d.can_reach[0] {
		return false, true
	}
	mut tbl := d.new_table_dfa()
	matched, ok := tbl.matches_full(input)
	if !ok {
		return d.matches_full_nfa(input), false
	}
	return matched, true
}

// matches_full runs O(len(input) * len(atoms)) linear-time simulation
// (auto-selecting table_dfa for larger patterns, zero backtracking).
pub fn (d &LinearByteDfa) matches_full(input string) bool {
	if d.is_one {
		return input == d.literal
	}
	if d.can_reach.len > 0 && !d.can_reach[0] {
		return false
	}
	if d.use_table {
		matched, _ := d.matches_full_table(input)
		return matched
	}
	return d.matches_full_nfa(input)
}

// reverse builds the exact reverse-language DFA for L^R.
pub fn (d &LinearByteDfa) reverse() LinearByteDfa {
	if d.is_one {
		mut rev := []u8{len: d.literal.len}
		for i in 0 .. d.literal.len {
			rev[i] = d.literal[d.literal.len - 1 - i]
		}
		return LinearByteDfa{
			atoms:   d.atoms.reverse()
			literal: rev.bytestr()
			is_one:  true
		}
	}
	rev_atoms := d.atoms.reverse()
	can_reach, has_empty := compute_can_reach(rev_atoms)
	return LinearByteDfa{
		atoms:         rev_atoms
		use_table:     rev_atoms.len >= dfa_table_atom_threshold
		can_reach:     can_reach
		has_empty_cls: has_empty
	}
}

// matches_reverse verifies whether input[::-1] belongs to the reverse DFA.
pub fn (d &LinearByteDfa) matches_reverse(input string) bool {
	rev_dfa := d.reverse()
	mut rev_bytes := []u8{len: input.len}
	for i in 0 .. input.len {
		rev_bytes[i] = input[input.len - 1 - i]
	}
	return rev_dfa.matches_full(rev_bytes.bytestr())
}

// find_match_span finds the earliest accepting end position using a forward
// unanchored scan with lazy dead-position memoization, then recovers the
// earliest start offset using the reverse DFA (exact linear time).
pub fn (d &LinearByteDfa) find_match_span(input string, start_at int, mut memo LinearDfaMemo) ?(int, int) {
	if start_at < 0 || start_at > input.len {
		return none
	}
	if d.can_reach.len > 0 && !d.can_reach[0] {
		return none
	}
	if memo.dead_bits.len * 64 < input.len + 1 {
		memo.reset(input.len)
	}
	n := d.atoms.len
	if n == 0 {
		return start_at, start_at
	}
	mut cur := []bool{len: n + 1}
	mut nxt := []bool{len: n + 1}
	mut match_end := -1
	for pos := start_at; pos <= input.len; pos++ {
		if !memo.is_dead(pos) {
			cur[0] = true
			dfa_epsilon_close(d.atoms, mut cur)
		}
		if cur[n] {
			match_end = pos
			break
		}
		if pos == input.len {
			break
		}
		b := input[pos]
		for k in 0 .. n + 1 {
			nxt[k] = false
		}
		mut any_live := false
		for i := 0; i < n; i++ {
			if !cur[i] || !d.atoms[i].cls.matches(b) {
				continue
			}
			match d.atoms[i].quant {
				.one, .opt {
					nxt[i + 1] = true
					any_live = true
				}
				.star, .plus {
					nxt[i] = true
					nxt[i + 1] = true
					any_live = true
				}
			}
		}
		if !any_live {
			memo.mark_dead(pos)
		} else {
			dfa_epsilon_close(d.atoms, mut nxt)
		}
		for k in 0 .. n + 1 {
			cur[k] = nxt[k]
		}
	}
	if match_end < 0 {
		return none
	}
	// Recover earliest start offset by running the reverse DFA backward from match_end.
	rev := d.reverse()
	mut rcur := []bool{len: n + 1}
	mut rnxt := []bool{len: n + 1}
	rcur[0] = true
	dfa_epsilon_close(rev.atoms, mut rcur)
	mut best_start := if rcur[n] { match_end } else { -1 }
	for pos := match_end - 1; pos >= start_at; pos-- {
		b := input[pos]
		for k in 0 .. n + 1 {
			rnxt[k] = false
		}
		mut any_live := false
		for i := 0; i < n; i++ {
			if !rcur[i] || !rev.atoms[i].cls.matches(b) {
				continue
			}
			match rev.atoms[i].quant {
				.one, .opt {
					rnxt[i + 1] = true
					any_live = true
				}
				.star, .plus {
					rnxt[i] = true
					rnxt[i + 1] = true
					any_live = true
				}
			}
		}
		if !any_live {
			break
		}
		dfa_epsilon_close(rev.atoms, mut rnxt)
		if rnxt[n] {
			best_start = pos
		}
		for k in 0 .. n + 1 {
			rcur[k] = rnxt[k]
		}
	}
	if best_start < 0 {
		return none
	}
	return best_start, match_end
}

pub struct OnePassSpan {
pub:
	start   int
	end     int
	matched bool
}

struct OnePassGroupRange {
	start_atom int
	end_atom   int
}

// OnePassDfa enforces compile-time unambiguity across quantified atom boundaries
// and extracts exact capture group spans in a single O(len(input)) pass.
pub struct OnePassDfa {
pub:
	atoms  []DfaAtom
	groups []OnePassGroupRange
}

pub fn compile_onepass_dfa(pattern string) !OnePassDfa {
	if pattern.len == 0 {
		return error('linear_dfa: empty one-pass pattern')
	}
	mut atoms := []DfaAtom{}
	mut groups := []OnePassGroupRange{}
	mut open_group := -1
	mut i := 0
	for i < pattern.len {
		ch := pattern[i]
		if ch == `(` {
			if open_group >= 0 {
				return error('linear_dfa: nested capture groups not supported in one-pass mode')
			}
			if i + 1 < pattern.len && pattern[i + 1] == `?` {
				return error('linear_dfa: group modifiers not supported in one-pass mode')
			}
			if groups.len >= onepass_max_groups {
				return error('linear_dfa: exceeds max one-pass capture groups ${onepass_max_groups}')
			}
			open_group = groups.len
			groups << OnePassGroupRange{
				start_atom: atoms.len
				end_atom:   -1
			}
			i++
			continue
		}
		if ch == `)` {
			if open_group < 0 {
				return error('linear_dfa: unmatched closing parenthesis')
			}
			i++
			if i < pattern.len && pattern[i] in [`*`, `+`, `?`, `{`] {
				return error('linear_dfa: quantified capture groups not supported in one-pass mode')
			}
			groups[open_group] = OnePassGroupRange{
				start_atom: groups[open_group].start_atom
				end_atom:   atoms.len
			}
			open_group = -1
			continue
		}
		cls, quant, _, _, next_i := parse_dfa_atom_at(pattern, i)!
		i = next_i
		if atoms.len >= dfa_max_states {
			return error('linear_dfa: one-pass pattern exceeds max states ${dfa_max_states}')
		}
		atoms << DfaAtom{
			cls:   cls
			quant: quant
		}
	}
	if open_group >= 0 {
		return error('linear_dfa: unclosed capture group')
	}
	// True one-pass proof: no quantified atom may overlap the FIRST set of any
	// subsequent reachable atom after skipping nullable atoms.
	for idx, atom in atoms {
		if atom.quant == .one {
			continue
		}
		for j := idx + 1; j < atoms.len; j++ {
			hit, b := atom.cls.overlaps(&atoms[j].cls)
			if hit {
				return error('linear_dfa: pattern is not one-pass (ambiguous byte 0x${b:02x} between atoms ${idx} and ${j})')
			}
			if atoms[j].quant == .one || atoms[j].quant == .plus {
				break
			}
		}
	}
	return OnePassDfa{
		atoms:  atoms
		groups: groups
	}
}

fn (o &OnePassDfa) mark_group_bounds(atom_idx int, pos int, mut starts []int, mut ends []int) {
	for gi, gr in o.groups {
		if gr.start_atom == atom_idx && starts[gi] < 0 {
			starts[gi] = pos
		}
		if gr.end_atom == atom_idx && starts[gi] >= 0 && ends[gi] < 0 {
			ends[gi] = pos
		}
	}
}

// captures_full matches the full input in one unambiguous O(len(input)) pass.
// Slot 0 is the full match; slots 1..groups.len correspond to parenthesized groups.
pub fn (o &OnePassDfa) captures_full(input string) ?[]OnePassSpan {
	n := o.atoms.len
	mut starts := []int{len: o.groups.len, init: -1}
	mut ends := []int{len: o.groups.len, init: -1}
	mut atom_idx := 0
	mut consumed := 0
	for pos := 0; pos < input.len; pos++ {
		b := input[pos]
		mut advanced := false
		for atom_idx < n {
			o.mark_group_bounds(atom_idx, pos, mut starts, mut ends)
			atom := o.atoms[atom_idx]
			if atom.cls.matches(b) {
				consumed++
				if atom.quant == .one || atom.quant == .opt {
					atom_idx++
					consumed = 0
				}
				advanced = true
				break
			}
			can_skip := atom.quant == .opt || atom.quant == .star
				|| (atom.quant == .plus && consumed > 0)
			if !can_skip {
				return none
			}
			atom_idx++
			consumed = 0
		}
		if !advanced {
			return none
		}
	}
	for atom_idx < n {
		o.mark_group_bounds(atom_idx, input.len, mut starts, mut ends)
		atom := o.atoms[atom_idx]
		can_skip := atom.quant == .opt || atom.quant == .star
			|| (atom.quant == .plus && consumed > 0)
		if !can_skip {
			return none
		}
		atom_idx++
		consumed = 0
	}
	o.mark_group_bounds(n, input.len, mut starts, mut ends)
	mut out := []OnePassSpan{cap: o.groups.len + 1}
	out << OnePassSpan{
		start:   0
		end:     input.len
		matched: true
	}
	for gi in 0 .. o.groups.len {
		s := starts[gi]
		e := ends[gi]
		if s >= 0 && e >= s {
			out << OnePassSpan{
				start:   s
				end:     e
				matched: true
			}
		} else {
			out << OnePassSpan{}
		}
	}
	return out
}

pub fn (o &OnePassDfa) matches_full(input string) bool {
	if _ := o.captures_full(input) {
		return true
	}
	return false
}
