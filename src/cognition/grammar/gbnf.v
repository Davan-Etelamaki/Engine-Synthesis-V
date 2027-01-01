module grammar

import math

pub enum GbnfElemKind {
	char_set
	rule_ref
}

pub struct GbnfElem {
pub:
	kind    GbnfElemKind
	mask    [4]u64
	rule_id int
}

pub struct GbnfRule {
pub:
	name string
pub mut:
	alts [][]GbnfElem
}

pub struct GbnfGrammar {
pub:
	rules    []GbnfRule
	root_id  int
	name_map map[string]int
}

pub struct GbnfPos {
pub:
	rule_id  int
	alt_idx  int
	elem_idx int
}

pub struct GbnfState {
pub:
	stacks [][]GbnfPos
}

const gbnf_max_stacks = 512
const gbnf_max_depth = 128
pub const gr_max_work = 65536

@[inline]
fn gbnf_mask_set(mut m [4]u64, b u8) {
	m[b >> 6] |= u64(1) << u64(b & 63)
}

@[inline]
fn gbnf_mask_has(m [4]u64, b u8) bool {
	return ((m[b >> 6] >> u64(b & 63)) & u64(1)) != 0
}

@[inline]
fn gbnf_mask_invert(m [4]u64) [4]u64 {
	return [~m[0], ~m[1], ~m[2], ~m[3]]!
}

@[inline]
fn gbnf_mask_or(a [4]u64, b [4]u64) [4]u64 {
	return [a[0] | b[0], a[1] | b[1], a[2] | b[2], a[3] | b[3]]!
}

@[inline]
fn is_gbnf_ident_start(ch u8) bool {
	return (ch >= `a` && ch <= `z`) || (ch >= `A` && ch <= `Z`) || ch == `_`
}

@[inline]
fn is_gbnf_ident_char(ch u8) bool {
	return is_gbnf_ident_start(ch) || (ch >= `0` && ch <= `9`) || ch == `-`
}

@[inline]
fn hex_val(ch u8) int {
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

struct GbnfParser {
	src string
mut:
	pos       int
	depth     int
	rules     []GbnfRule
	name_map  map[string]int
	defined   map[int]bool
	synth_seq int
}

fn (mut p GbnfParser) intern_rule(name string) int {
	if id := p.name_map[name] {
		return id
	}
	id := p.rules.len
	p.name_map[name] = id
	p.rules << GbnfRule{
		name: name
		alts: [][]GbnfElem{}
	}
	return id
}

fn (mut p GbnfParser) new_synth_rule(prefix string, alts [][]GbnfElem) int {
	p.synth_seq++
	name := '__${prefix}_${p.synth_seq}'
	id := p.intern_rule(name)
	p.rules[id].alts = alts
	p.defined[id] = true
	return id
}

fn (mut p GbnfParser) skip_ws_and_comments(allow_newlines bool) {
	for p.pos < p.src.len {
		ch := p.src[p.pos]
		if ch == ` ` || ch == `\t` || ch == `\r` {
			p.pos++
			continue
		}
		if allow_newlines && ch == `\n` {
			p.pos++
			continue
		}
		if ch == `#` {
			for p.pos < p.src.len && p.src[p.pos] != `\n` {
				p.pos++
			}
			continue
		}
		break
	}
}

fn (p &GbnfParser) peek_is_rule_def() bool {
	mut i := p.pos
	for i < p.src.len {
		ch := p.src[i]
		if ch == ` ` || ch == `\t` || ch == `\r` || ch == `\n` {
			i++
			continue
		}
		if ch == `#` {
			for i < p.src.len && p.src[i] != `\n` {
				i++
			}
			continue
		}
		break
	}
	if i >= p.src.len || !is_gbnf_ident_start(p.src[i]) {
		return false
	}
	for i < p.src.len && is_gbnf_ident_char(p.src[i]) {
		i++
	}
	for i < p.src.len && (p.src[i] == ` ` || p.src[i] == `\t`) {
		i++
	}
	return i + 2 < p.src.len && p.src[i] == `:` && p.src[i + 1] == `:` && p.src[i + 2] == `=`
}

fn (mut p GbnfParser) parse_ident() !string {
	if p.pos >= p.src.len || !is_gbnf_ident_start(p.src[p.pos]) {
		return error('gbnf: expected identifier at byte ${p.pos}')
	}
	start := p.pos
	for p.pos < p.src.len && is_gbnf_ident_char(p.src[p.pos]) {
		p.pos++
	}
	return p.src[start..p.pos]
}

fn (mut p GbnfParser) parse_escape() !u8 {
	if p.pos >= p.src.len {
		return error('gbnf: unexpected EOF after backslash')
	}
	ch := p.src[p.pos]
	p.pos++
	return match ch {
		`n` {
			u8(`\n`)
		}
		`t` {
			u8(`\t`)
		}
		`r` {
			u8(`\r`)
		}
		`"` {
			u8(`"`)
		}
		`\\` {
			u8(`\\`)
		}
		`]` {
			u8(`]`)
		}
		`-` {
			u8(`-`)
		}
		`x` {
			if p.pos + 2 > p.src.len {
				return error('gbnf: truncated \\x escape at byte ${p.pos}')
			}
			hi := hex_val(p.src[p.pos])
			lo := hex_val(p.src[p.pos + 1])
			if hi < 0 || lo < 0 {
				return error('gbnf: invalid \\x hex escape at byte ${p.pos}')
			}
			p.pos += 2
			u8((hi << 4) | lo)
		}
		else {
			ch
		}
	}
}

fn (mut p GbnfParser) parse_string_literal() ![]GbnfElem {
	// Opening '"' already verified.
	p.pos++
	mut elems := []GbnfElem{}
	for p.pos < p.src.len {
		ch := p.src[p.pos]
		if ch == `"` {
			p.pos++
			return elems
		}
		mut b := ch
		if ch == `\\` {
			p.pos++
			b = p.parse_escape()!
		} else {
			p.pos++
		}
		mut m := [4]u64{}
		gbnf_mask_set(mut m, b)
		elems << GbnfElem{
			kind: .char_set
			mask: m
		}
	}
	return error('gbnf: unterminated string literal')
}

fn (mut p GbnfParser) parse_char_class() !GbnfElem {
	// Opening '[' already verified.
	p.pos++
	mut negated := false
	if p.pos < p.src.len && p.src[p.pos] == `^` {
		negated = true
		p.pos++
	}
	mut mask := [4]u64{}
	mut first := true
	for p.pos < p.src.len {
		if !first && p.src[p.pos] == `]` {
			p.pos++
			if negated {
				mask = gbnf_mask_invert(mask)
			}
			return GbnfElem{
				kind: .char_set
				mask: mask
			}
		}
		first = false
		mut start_b := p.src[p.pos]
		if start_b == `\\` {
			p.pos++
			start_b = p.parse_escape()!
		} else {
			p.pos++
		}
		if p.pos + 1 < p.src.len && p.src[p.pos] == `-` && p.src[p.pos + 1] != `]` {
			p.pos++ // consume '-'
			mut end_b := p.src[p.pos]
			if end_b == `\\` {
				p.pos++
				end_b = p.parse_escape()!
			} else {
				p.pos++
			}
			if end_b < start_b {
				return error('gbnf: reversed char range ${start_b}-${end_b}')
			}
			for b := int(start_b); b <= int(end_b); b++ {
				gbnf_mask_set(mut mask, u8(b))
			}
		} else {
			gbnf_mask_set(mut mask, start_b)
		}
	}
	return error('gbnf: unterminated character class')
}

fn (mut p GbnfParser) parse_atom() ![]GbnfElem {
	if p.pos >= p.src.len {
		return error('gbnf: unexpected EOF in atom')
	}
	ch := p.src[p.pos]
	mut elems := []GbnfElem{}
	if ch == `"` {
		elems = p.parse_string_literal()!
	} else if ch == `[` {
		elems = [p.parse_char_class()!]
	} else if ch == `(` {
		if p.depth >= gbnf_max_depth {
			return error('gbnf: parenthesized group nesting exceeds max depth ${gbnf_max_depth} at byte ${p.pos}')
		}
		p.depth++
		p.pos++
		alts := p.parse_alternation(true)!
		p.depth--
		p.skip_ws_and_comments(true)
		if p.pos >= p.src.len || p.src[p.pos] != `)` {
			return error('gbnf: expected closing ) at byte ${p.pos}')
		}
		p.pos++
		gid := p.new_synth_rule('grp', alts)
		elems = [GbnfElem{
			kind:    .rule_ref
			rule_id: gid
		}]
	} else if is_gbnf_ident_start(ch) {
		name := p.parse_ident()!
		rid := p.intern_rule(name)
		elems = [GbnfElem{
			kind:    .rule_ref
			rule_id: rid
		}]
	} else {
		return error('gbnf: unexpected char `${ch.ascii_str()}` at byte ${p.pos}')
	}

	// Optional postfix quantifier (?, *, +)
	if p.pos < p.src.len {
		q := p.src[p.pos]
		if q == `?` || q == `*` || q == `+` {
			p.pos++
			if elems.len == 0 {
				return elems
			}
			if q == `?` {
				oid := p.new_synth_rule('opt', [elems, []GbnfElem{}])
				return [GbnfElem{
					kind:    .rule_ref
					rule_id: oid
				}]
			} else if q == `*` {
				p.synth_seq++
				sid := p.intern_rule('__star_${p.synth_seq}')
				mut rec := elems.clone()
				rec << GbnfElem{
					kind:    .rule_ref
					rule_id: sid
				}
				p.rules[sid].alts = [rec, []GbnfElem{}]
				p.defined[sid] = true
				return [GbnfElem{
					kind:    .rule_ref
					rule_id: sid
				}]
			} else {
				// E+ ::= E E*
				p.synth_seq++
				sid := p.intern_rule('__star_${p.synth_seq}')
				mut rec := elems.clone()
				rec << GbnfElem{
					kind:    .rule_ref
					rule_id: sid
				}
				p.rules[sid].alts = [rec, []GbnfElem{}]
				p.defined[sid] = true

				mut plus_seq := elems.clone()
				plus_seq << GbnfElem{
					kind:    .rule_ref
					rule_id: sid
				}
				pid := p.new_synth_rule('plus', [plus_seq])
				return [GbnfElem{
					kind:    .rule_ref
					rule_id: pid
				}]
			}
		}
	}
	return elems
}

fn (mut p GbnfParser) parse_sequence(in_group bool) ![]GbnfElem {
	mut seq := []GbnfElem{}
	for {
		p.skip_ws_and_comments(in_group)
		if p.pos >= p.src.len {
			break
		}
		ch := p.src[p.pos]
		if ch == `|` || (in_group && ch == `)`) {
			break
		}
		if !in_group && ch == `\n` {
			if p.peek_is_rule_def() {
				break
			}
			p.skip_ws_and_comments(true)
			if p.pos >= p.src.len || p.src[p.pos] == `|` {
				break
			}
			continue
		}
		if !in_group && is_gbnf_ident_start(ch) && p.peek_is_rule_def() {
			break
		}
		atom_elems := p.parse_atom()!
		for e in atom_elems {
			seq << e
		}
	}
	return seq
}

fn (mut p GbnfParser) parse_alternation(in_group bool) ![][]GbnfElem {
	mut alts := [][]GbnfElem{}
	alts << p.parse_sequence(in_group)!
	for {
		p.skip_ws_and_comments(in_group)
		if p.pos < p.src.len && p.src[p.pos] == `|` {
			p.pos++
			p.skip_ws_and_comments(true)
			alts << p.parse_sequence(in_group)!
		} else {
			break
		}
	}
	return alts
}

pub fn parse_gbnf(src string) !GbnfGrammar {
	vres := validate_ebnf_grammar(src, GrammarLimits{})
	if !vres.ok {
		return error('gbnf: ${vres.err.message}')
	}
	mut p := GbnfParser{
		src:      src
		rules:    []GbnfRule{}
		name_map: map[string]int{}
		defined:  map[int]bool{}
	}
	for {
		p.skip_ws_and_comments(true)
		if p.pos >= p.src.len {
			break
		}
		name := p.parse_ident()!
		p.skip_ws_and_comments(false)
		if p.pos + 3 > p.src.len || p.src[p.pos..p.pos + 3] != '::=' {
			return error('gbnf: expected ::= after rule `${name}` at byte ${p.pos}')
		}
		p.pos += 3
		rid := p.intern_rule(name)
		alts := p.parse_alternation(false)!
		if p.defined[rid] {
			for a in alts {
				p.rules[rid].alts << a
			}
		} else {
			p.rules[rid].alts = alts
			p.defined[rid] = true
		}
	}
	if p.rules.len == 0 {
		return error('gbnf: empty grammar')
	}
	root_id := p.name_map['root'] or { return error('gbnf: missing required `root` rule') }
	for id, rule in p.rules {
		if !p.defined[id] {
			return error('gbnf: undefined rule `${rule.name}`')
		}
	}
	return GbnfGrammar{
		rules:    p.rules
		root_id:  root_id
		name_map: p.name_map
	}
}

fn hash_gbnf_stack(stack []GbnfPos) u64 {
	mut h := u64(0xcbf29ce484222325)
	for pos in stack {
		h ^= u64(pos.rule_id)
		h *= 0x100000001b3
		h ^= u64(pos.alt_idx)
		h *= 0x100000001b3
		h ^= u64(pos.elem_idx)
		h *= 0x100000001b3
	}
	return h
}

fn gbnf_stacks_equal(a []GbnfPos, b []GbnfPos) bool {
	if a.len != b.len {
		return false
	}
	for i := 0; i < a.len; i++ {
		if a[i].rule_id != b[i].rule_id || a[i].alt_idx != b[i].alt_idx
			|| a[i].elem_idx != b[i].elem_idx {
			return false
		}
	}
	return true
}

fn (g &GbnfGrammar) expand_stacks(initial [][]GbnfPos) [][]GbnfPos {
	mut queue := initial.clone()
	mut visited := map[u64][][]GbnfPos{}
	mut out := [][]GbnfPos{}
	mut head := 0
	mut work := 0
	mut truncated := false

	for head < queue.len && out.len < gbnf_max_stacks && work < gr_max_work {
		work++
		st := queue[head]
		head++
		h := hash_gbnf_stack(st)
		mut seen_exact := false
		if bucket := visited[h] {
			for prev in bucket {
				if gbnf_stacks_equal(prev, st) {
					seen_exact = true
					break
				}
			}
		}
		if seen_exact {
			continue
		}
		visited[h] << st

		if st.len == 0 {
			out << st
			continue
		}
		top := st[st.len - 1]
		alt := g.rules[top.rule_id].alts[top.alt_idx]
		if top.elem_idx >= alt.len {
			// Completed current alternative; pop frame.
			if queue.len < gr_max_work {
				popped := st[..st.len - 1].clone()
				queue << popped
			} else {
				truncated = true
			}
			continue
		}
		elem := alt[top.elem_idx]
		if elem.kind == .char_set {
			out << st
			continue
		}
		// Rule reference expansion with tail-call optimization.
		if st.len >= gbnf_max_depth {
			truncated = true
			continue
		}
		target_rule := g.rules[elem.rule_id]
		is_tail := top.elem_idx + 1 >= alt.len
		for a_idx := 0; a_idx < target_rule.alts.len; a_idx++ {
			if queue.len >= gr_max_work {
				truncated = true
				break
			}
			mut next_st := []GbnfPos{cap: st.len + 1}
			for i := 0; i < st.len - 1; i++ {
				next_st << st[i]
			}
			if !is_tail {
				next_st << GbnfPos{
					rule_id:  top.rule_id
					alt_idx:  top.alt_idx
					elem_idx: top.elem_idx + 1
				}
			}
			next_st << GbnfPos{
				rule_id:  elem.rule_id
				alt_idx:  a_idx
				elem_idx: 0
			}
			queue << next_st
		}
	}
	if truncated || (head < queue.len && (out.len >= gbnf_max_stacks || work >= gr_max_work)) {
		eprintln('[gbnf] WARNING: expand_stacks hit safety cap (out=${out.len}/${gbnf_max_stacks}, work=${work}/${gr_max_work}, depth_cap=${gbnf_max_depth})')
	}
	return out
}

pub fn (g &GbnfGrammar) new_state() GbnfState {
	mut init_stacks := [][]GbnfPos{}
	if g.root_id >= 0 && g.root_id < g.rules.len {
		for a_idx := 0; a_idx < g.rules[g.root_id].alts.len; a_idx++ {
			init_stacks << [GbnfPos{
				rule_id:  g.root_id
				alt_idx:  a_idx
				elem_idx: 0
			}]
		}
	}
	return GbnfState{
		stacks: g.expand_stacks(init_stacks)
	}
}

pub fn (g &GbnfGrammar) advance_byte(st GbnfState, b u8) ?GbnfState {
	mut next_raw := [][]GbnfPos{}
	for stack in st.stacks {
		if stack.len == 0 {
			continue
		}
		top := stack[stack.len - 1]
		alt := g.rules[top.rule_id].alts[top.alt_idx]
		if top.elem_idx >= alt.len {
			continue
		}
		elem := alt[top.elem_idx]
		if elem.kind != .char_set || !gbnf_mask_has(elem.mask, b) {
			continue
		}
		mut adv := []GbnfPos{cap: stack.len}
		for i := 0; i < stack.len - 1; i++ {
			adv << stack[i]
		}
		if top.elem_idx + 1 < alt.len {
			adv << GbnfPos{
				rule_id:  top.rule_id
				alt_idx:  top.alt_idx
				elem_idx: top.elem_idx + 1
			}
		}
		next_raw << adv
	}
	if next_raw.len == 0 {
		return none
	}
	return GbnfState{
		stacks: g.expand_stacks(next_raw)
	}
}

pub fn (g &GbnfGrammar) can_accept_token(st GbnfState, tok_bytes []u8) bool {
	if tok_bytes.len == 0 {
		return false
	}
	mut cur := st
	for b in tok_bytes {
		nxt := g.advance_byte(cur, b) or { return false }
		cur = nxt
	}
	return true
}

pub fn (g &GbnfGrammar) is_complete(st GbnfState) bool {
	for stack in st.stacks {
		if stack.len == 0 {
			return true
		}
	}
	return false
}

// Returns packed u32 bitmask matching es_apply_token_bitmask_f32 (bit `id & 31` of word `id >> 5`).
pub fn (g &GbnfGrammar) build_allowed_bitmask(st GbnfState, vocab_strs []string) []u32 {
	n_words := (vocab_strs.len + 31) / 32
	mut words := []u32{len: n_words}
	if vocab_strs.len == 0 || st.stacks.len == 0 {
		return words
	}
	// Precompute union of all valid next first bytes for O(1) rejection.
	mut first_mask := [4]u64{}
	for stack in st.stacks {
		if stack.len == 0 {
			continue
		}
		top := stack[stack.len - 1]
		alt := g.rules[top.rule_id].alts[top.alt_idx]
		if top.elem_idx < alt.len && alt[top.elem_idx].kind == .char_set {
			first_mask = gbnf_mask_or(first_mask, alt[top.elem_idx].mask)
		}
	}
	for id, tok in vocab_strs {
		if tok.len == 0 {
			continue
		}
		if !gbnf_mask_has(first_mask, tok[0]) {
			continue
		}
		if tok.len == 1 || g.can_accept_token(st, tok.bytes()) {
			words[id >> 5] |= u32(1) << u32(id & 31)
		}
	}
	return words
}

// ===== D3-09: gr_forced deterministic forced-token fast path, speculative grammar preview & starvation abort =====

@[inline]
fn gbnf_mask_single_byte(m [4]u64) (u8, bool) {
	mut found := -1
	for wi := 0; wi < 4; wi++ {
		w := m[wi]
		if w == 0 {
			continue
		}
		if (w & (w - 1)) != 0 {
			// More than 1 bit set in this 64-bit word.
			return 0, false
		}
		if found >= 0 {
			// Already found a bit in an earlier word.
			return 0, false
		}
		mut bit := 0
		mut tmp := w
		for (tmp & 1) == 0 {
			tmp >>= 1
			bit++
		}
		found = wi * 64 + bit
	}
	if found < 0 {
		return 0, false
	}
	return u8(found), true
}

fn (g &GbnfGrammar) union_first_byte_mask(st GbnfState) [4]u64 {
	mut first_mask := [4]u64{}
	for stack in st.stacks {
		if stack.len == 0 {
			continue
		}
		top := stack[stack.len - 1]
		alt := g.rules[top.rule_id].alts[top.alt_idx]
		if top.elem_idx < alt.len && alt[top.elem_idx].kind == .char_set {
			first_mask = gbnf_mask_or(first_mask, alt[top.elem_idx].mask)
		}
	}
	return first_mask
}

// gr_forced byte lookahead: advances through every deterministic single-byte transition
// where the grammar is not complete and exactly one next byte is admissible.
pub fn (g &GbnfGrammar) forced_bytes(st GbnfState, max_bytes int) []u8 {
	limit := if max_bytes > 0 { max_bytes } else { 256 }
	mut out := []u8{}
	mut cur := st
	for out.len < limit {
		if g.is_complete(cur) || cur.stacks.len == 0 {
			break
		}
		mask := g.union_first_byte_mask(cur)
		b, ok := gbnf_mask_single_byte(mask)
		if !ok {
			break
		}
		nxt := g.advance_byte(cur, b) or { break }
		out << b
		cur = nxt
	}
	return out
}

// gr_forced deterministic token fast path: greedily packs `forced_bytes` into the longest
// matching vocabulary tokens (or emits the unique allowed token when only one vocab token
// is admissible), returning token IDs that can be committed with zero model forward passes.
pub fn (g &GbnfGrammar) forced_tokens(st GbnfState, vocab_strs []string, max_tokens int) []int {
	limit := if max_tokens > 0 { max_tokens } else { 32 }
	forced := g.forced_bytes(st, limit * 16)
	if forced.len == 0 || vocab_strs.len == 0 {
		return []int{}
	}
	forced_str := forced.bytestr()
	mut tok_ids := []int{}
	mut pos := 0
	for pos < forced_str.len && tok_ids.len < limit {
		rem := forced_str[pos..]
		mut best_id := -1
		mut best_len := 0
		for id, tok in vocab_strs {
			if tok.len > best_len && tok.len <= rem.len && rem.starts_with(tok) {
				best_len = tok.len
				best_id = id
			}
		}
		if best_id < 0 {
			break
		}
		tok_ids << best_id
		pos += best_len
	}
	return tok_ids
}

// Multi-token forked speculative grammar preview: validates a draft token sequence
// against a forked copy of `st` without mutating the committed state, returning
// `(accepted_prefix_len, resulting_state)`.
pub fn (g &GbnfGrammar) preview_draft_tokens(st GbnfState, draft_ids []int, vocab_strs []string) (int, GbnfState) {
	mut cur := st
	mut accepted := 0
	for tid in draft_ids {
		if tid < 0 || tid >= vocab_strs.len {
			break
		}
		tok := vocab_strs[tid]
		if tok.len == 0 {
			break
		}
		mut probe := cur
		mut ok := true
		for i := 0; i < tok.len; i++ {
			nxt := g.advance_byte(probe, tok[i]) or {
				ok = false
				break
			}
			probe = nxt
		}
		if !ok {
			break
		}
		cur = probe
		accepted++
	}
	return accepted, cur
}

// Multi-row forked speculative grammar preview: evaluates multiple candidate draft
// branches from the same grammar state `st` and returns the accepted prefix length
// for each branch.
pub fn (g &GbnfGrammar) preview_draft_branches(st GbnfState, branches [][]int, vocab_strs []string) []int {
	mut out := []int{cap: branches.len}
	for br in branches {
		acc, _ := g.preview_draft_tokens(st, br, vocab_strs)
		out << acc
	}
	return out
}

// Per-slot grammar starvation guard: detects empty masks or consecutive rejected
// steps so a constrained decoding slot aborts cleanly instead of livelocking.
pub struct GrammarStarvationGuard {
pub:
	max_consecutive_rejects int = 16
pub mut:
	consecutive_rejects int
	empty_mask_hits     int
	starved             bool
	reason              string
}

pub fn new_grammar_starvation_guard(max_rejects int) GrammarStarvationGuard {
	return GrammarStarvationGuard{
		max_consecutive_rejects: if max_rejects > 0 { max_rejects } else { 16 }
	}
}

pub fn (mut s GrammarStarvationGuard) observe_mask_words(words []u32) bool {
	if s.starved {
		return true
	}
	mut any_allowed := false
	for w in words {
		if w != 0 {
			any_allowed = true
			break
		}
	}
	if !any_allowed {
		s.empty_mask_hits++
		s.consecutive_rejects++
		s.starved = true
		s.reason = 'empty_allowed_mask'
		return true
	}
	return false
}

pub fn (mut s GrammarStarvationGuard) observe_step(accepted bool) bool {
	if s.starved {
		return true
	}
	if accepted {
		s.consecutive_rejects = 0
		return false
	}
	s.consecutive_rejects++
	if s.consecutive_rejects >= s.max_consecutive_rejects {
		s.starved = true
		s.reason = 'max_consecutive_rejects'
		return true
	}
	return false
}

// ============================================================================
// D3-13: Grammar-guided narrow-state sampler fast path (allowed_ids <= 4096)
// ============================================================================

pub const narrow_grammar_max_allowed = 4096

pub struct NarrowGrammarState {
pub:
	use_narrow  bool
	allowed_ids []int
	vocab_size  int
}

// Extract sorted allowed token IDs from a packed 32-bit bitmask.
// Early-exits into full-vocab bitmask mode as soon as more than
// `narrow_grammar_max_allowed` (4096) tokens are admissible.
pub fn extract_narrow_allowed_ids(mask_words []u32, vocab_size int) NarrowGrammarState {
	if vocab_size <= 0 || mask_words.len == 0 {
		return NarrowGrammarState{
			use_narrow:  false
			allowed_ids: []int{}
			vocab_size:  vocab_size
		}
	}
	mut allowed := []int{cap: 256}
	max_words := (vocab_size + 31) / 32
	n_words := if mask_words.len < max_words { mask_words.len } else { max_words }
	for wi := 0; wi < n_words; wi++ {
		mut w := mask_words[wi]
		if w == 0 {
			continue
		}
		base := wi * 32
		for w != 0 {
			// Isolate lowest set bit via two's complement bit trick.
			lsb := w & (~w + u32(1))
			mut bit := 0
			mut tmp := lsb
			for tmp > 1 {
				tmp >>= 1
				bit++
			}
			tid := base + bit
			if tid < vocab_size {
				if allowed.len >= narrow_grammar_max_allowed {
					return NarrowGrammarState{
						use_narrow:  false
						allowed_ids: []int{}
						vocab_size:  vocab_size
					}
				}
				allowed << tid
			}
			w &= w - u32(1)
		}
	}
	if allowed.len == 0 {
		return NarrowGrammarState{
			use_narrow:  false
			allowed_ids: []int{}
			vocab_size:  vocab_size
		}
	}
	return NarrowGrammarState{
		use_narrow:  true
		allowed_ids: allowed
		vocab_size:  vocab_size
	}
}

// Compute narrow allowed token IDs directly from a GBNF grammar state using
// first-byte prefiltering and early-exit above `narrow_grammar_max_allowed`.
pub fn (g &GbnfGrammar) narrow_allowed_ids(st GbnfState, vocab_strs []string, eos_id int) NarrowGrammarState {
	vocab_size := vocab_strs.len
	if vocab_size <= 0 {
		return NarrowGrammarState{
			use_narrow:  false
			allowed_ids: []int{}
			vocab_size:  0
		}
	}
	first_mask := g.union_first_byte_mask(st)
	complete := g.is_complete(st)
	mut allowed := []int{cap: 256}
	for tid := 0; tid < vocab_size; tid++ {
		mut ok := false
		if tid == eos_id && complete {
			ok = true
		} else {
			tok := vocab_strs[tid]
			if tok.len > 0 && gbnf_mask_has(first_mask, tok[0]) {
				mut cur := st
				ok = true
				for bi := 0; bi < tok.len; bi++ {
					nxt := g.advance_byte(cur, tok[bi]) or {
						ok = false
						break
					}
					cur = nxt
				}
			}
		}
		if ok {
			if allowed.len >= narrow_grammar_max_allowed {
				return NarrowGrammarState{
					use_narrow:  false
					allowed_ids: []int{}
					vocab_size:  vocab_size
				}
			}
			allowed << tid
		}
	}
	if allowed.len == 0 {
		return NarrowGrammarState{
			use_narrow:  false
			allowed_ids: []int{}
			vocab_size:  vocab_size
		}
	}
	return NarrowGrammarState{
		use_narrow:  true
		allowed_ids: allowed
		vocab_size:  vocab_size
	}
}

// Gather only the admissible logits (`<= 4096`) instead of scanning/masking
// the full vocabulary.
pub fn narrow_gather_logits(full_logits []f32, allowed_ids []int) []f32 {
	mut out := []f32{len: allowed_ids.len}
	for i, tid in allowed_ids {
		if tid >= 0 && tid < full_logits.len {
			out[i] = full_logits[tid]
		} else {
			out[i] = f32(-math.max_f32)
		}
	}
	return out
}

// Narrow-state greedy argmax over `ns.allowed_ids` with deterministic lowest-ID tie-break.
pub fn narrow_sample_argmax(full_logits []f32, ns NarrowGrammarState) (int, f32) {
	if !ns.use_narrow || ns.allowed_ids.len == 0 {
		return -1, f32(-math.max_f32)
	}
	mut best_id := -1
	mut best_val := f32(-math.max_f32)
	for tid in ns.allowed_ids {
		if tid < 0 || tid >= full_logits.len {
			continue
		}
		v := full_logits[tid]
		if math.is_nan(f64(v)) {
			continue
		}
		if best_id < 0 || v > best_val || (v == best_val && tid < best_id) {
			best_id = tid
			best_val = v
		}
	}
	return best_id, best_val
}

struct NarrowCand {
	tid   int
	logit f64
	prob  f64
}

// Narrow-state exact FP64 softmax + top_k / min_p / top_p nucleus sampler over
// `<= 4096` gathered logits. Matches full-vocab `-inf` bitmask sampling to FP64
// machine precision while touching only `ns.allowed_ids.len` elements.
pub fn narrow_sample_softmax(full_logits []f32, ns NarrowGrammarState, temperature f32, top_p f32, top_k int, min_p f32, u01 f64) (int, f64) {
	if !ns.use_narrow || ns.allowed_ids.len == 0 {
		return -1, 0.0
	}
	if temperature <= 0.0 {
		id, _ := narrow_sample_argmax(full_logits, ns)
		return id, if id >= 0 { 1.0 } else { 0.0 }
	}
	gathered := narrow_gather_logits(full_logits, ns.allowed_ids)
	inv_temp := 1.0 / f64(temperature)
	mut cands := []NarrowCand{cap: ns.allowed_ids.len}
	mut max_l := -math.max_f64
	for i, tid in ns.allowed_ids {
		if tid < 0 || tid >= full_logits.len {
			continue
		}
		raw := f64(gathered[i])
		if math.is_nan(raw) || math.is_inf(raw, -1) {
			continue
		}
		scaled := raw * inv_temp
		if scaled > max_l {
			max_l = scaled
		}
		cands << NarrowCand{
			tid:   tid
			logit: scaled
			prob:  0.0
		}
	}
	if cands.len == 0 {
		return -1, 0.0
	}
	// Deterministic descending logit sort (lowest tid wins ties).
	cands.sort_with_compare(fn (a &NarrowCand, b &NarrowCand) int {
		if a.logit > b.logit {
			return -1
		}
		if a.logit < b.logit {
			return 1
		}
		if a.tid < b.tid {
			return -1
		}
		if a.tid > b.tid {
			return 1
		}
		return 0
	})
	if top_k > 0 && top_k < cands.len {
		cands = cands[..top_k].clone()
	}
	mut sum_exp := 0.0
	for i := 0; i < cands.len; i++ {
		e := math.exp(cands[i].logit - max_l)
		cands[i] = NarrowCand{
			tid:   cands[i].tid
			logit: cands[i].logit
			prob:  e
		}
		sum_exp += e
	}
	if sum_exp <= 0.0 {
		return cands[0].tid, 1.0
	}
	for i := 0; i < cands.len; i++ {
		cands[i] = NarrowCand{
			tid:   cands[i].tid
			logit: cands[i].logit
			prob:  cands[i].prob / sum_exp
		}
	}
	// Apply min_p relative to top-1 probability (always keep at least 1 token).
	if min_p > 0.0 && min_p < 1.0 && cands.len > 1 {
		thresh := f64(min_p) * cands[0].prob
		mut keep := 1
		for keep < cands.len && cands[keep].prob >= thresh {
			keep++
		}
		cands = cands[..keep].clone()
	}
	// Apply top_p nucleus cutoff (always keep at least 1 token).
	if top_p > 0.0 && top_p < 1.0 && cands.len > 1 {
		mut cum := 0.0
		mut keep := 0
		for i := 0; i < cands.len; i++ {
			cum += cands[i].prob
			keep = i + 1
			if cum >= f64(top_p) {
				break
			}
		}
		if keep < 1 {
			keep = 1
		}
		cands = cands[..keep].clone()
	}
	// Renormalize filtered distribution and draw via inverse CDF.
	mut norm := 0.0
	for c in cands {
		norm += c.prob
	}
	u := if u01 < 0.0 {
		0.0
	} else if u01 >= 1.0 {
		0.999999999999
	} else {
		u01
	}
	target := u * norm
	mut acc := 0.0
	for c in cands {
		acc += c.prob
		if acc >= target {
			return c.tid, c.prob / norm
		}
	}
	last := cands[cands.len - 1]
	return last.tid, last.prob / norm
}
