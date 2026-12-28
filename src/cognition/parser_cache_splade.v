module cognition

import math

pub const default_max_consecutive_whitespaces = u16(12)
pub const default_max_json_array_length = u32(128)

// ============================================================================
// 1. Anti-Degeneration JSON Grammar Caps (Whitespace & Array Length)
// ============================================================================

// JsonDegenerationGuardConfig configures bounds that prevent constrained JSON
// decoding from degenerating into unbounded whitespace or infinite arrays.
pub struct JsonDegenerationGuardConfig {
pub:
	max_consecutive_whitespaces u16 = default_max_consecutive_whitespaces
	max_json_array_length       u32 = default_max_json_array_length
}

// JsonDegenerationGuard tracks consecutive JSON whitespace runs and nested
// JSON array element counts against configured ceilings.
pub struct JsonDegenerationGuard {
pub:
	cfg JsonDegenerationGuardConfig
pub mut:
	consecutive_whitespaces u16
	array_lengths           []u32
	array_caps              []u32
}

// new_json_degeneration_guard creates a fresh anti-degeneration state tracker.
pub fn new_json_degeneration_guard(cfg JsonDegenerationGuardConfig) JsonDegenerationGuard {
	return JsonDegenerationGuard{
		cfg:           cfg
		array_lengths: []u32{}
		array_caps:    []u32{}
	}
}

// is_json_whitespace_byte reports whether b is one of the 4 RFC 8259 JSON
// whitespace bytes: space (0x20), tab (0x09), LF (0x0A), or CR (0x0D).
pub fn is_json_whitespace_byte(b u8) bool {
	return b == 0x20 || b == 0x09 || b == 0x0a || b == 0x0d
}

// effective_array_length_cap computes the active array element ceiling:
// explicit_max_items if >= 0, otherwise max(default_cap, min_items).
pub fn effective_array_length_cap(default_cap u32, explicit_max_items int, min_items int) u32 {
	if explicit_max_items >= 0 {
		return u32(explicit_max_items)
	}
	min_u := if min_items > 0 { u32(min_items) } else { u32(0) }
	return if default_cap >= min_u { default_cap } else { min_u }
}

fn clear_mask_byte(mut m [4]u64, b u8) {
	word := int(b >> 6)
	bit := u64(1) << u64(b & 63)
	m[word] &= ~bit
}

// whitespace_allowed returns true when another JSON whitespace byte is permitted.
pub fn (g &JsonDegenerationGuard) whitespace_allowed() bool {
	return g.consecutive_whitespaces < g.cfg.max_consecutive_whitespaces
}

// array_comma_allowed returns true when the innermost open JSON array has not
// yet reached its element cap.
pub fn (g &JsonDegenerationGuard) array_comma_allowed() bool {
	if g.array_lengths.len == 0 {
		return true
	}
	top := g.array_lengths.len - 1
	return g.array_lengths[top] < g.array_caps[top]
}

// filter_allowed_bytes masks out JSON whitespace bytes once the consecutive
// whitespace ceiling is reached, and masks out ',' (0x2C) once the active
// JSON array reaches its element ceiling.
pub fn (g &JsonDegenerationGuard) filter_allowed_bytes(raw_mask [4]u64) [4]u64 {
	mut out := [raw_mask[0], raw_mask[1], raw_mask[2], raw_mask[3]]!
	if !g.whitespace_allowed() {
		clear_mask_byte(mut out, 0x20)
		clear_mask_byte(mut out, 0x09)
		clear_mask_byte(mut out, 0x0a)
		clear_mask_byte(mut out, 0x0d)
	}
	if !g.array_comma_allowed() {
		clear_mask_byte(mut out, u8(`,`))
	}
	return out
}

// advance_byte updates the consecutive whitespace counter for one emitted byte.
pub fn (mut g JsonDegenerationGuard) advance_byte(b u8) {
	if is_json_whitespace_byte(b) {
		if g.consecutive_whitespaces < max_u16 {
			g.consecutive_whitespaces++
		}
	} else {
		g.consecutive_whitespaces = 0
	}
}

// enter_array pushes a new nested JSON array frame with its effective item cap.
pub fn (mut g JsonDegenerationGuard) enter_array(explicit_max_items int, min_items int) {
	cap_items := effective_array_length_cap(g.cfg.max_json_array_length, explicit_max_items,
		min_items)
	g.array_lengths << u32(0)
	g.array_caps << cap_items
}

// record_array_item increments the innermost array's element count or errors
// if the cap has already been reached.
pub fn (mut g JsonDegenerationGuard) record_array_item() ! {
	if g.array_lengths.len == 0 {
		return error('no active JSON array frame')
	}
	top := g.array_lengths.len - 1
	if g.array_lengths[top] >= g.array_caps[top] {
		return error('JSON array length cap ${g.array_caps[top]} exceeded')
	}
	g.array_lengths[top]++
}

// exit_array pops the innermost JSON array frame.
pub fn (mut g JsonDegenerationGuard) exit_array() ! {
	if g.array_lengths.len == 0 {
		return error('no active JSON array frame to exit')
	}
	g.array_lengths.pop()
	g.array_caps.pop()
}

// ============================================================================
// 2. Prefix-Indexed Immutable Parser States & Compositional Cache Keys
// ============================================================================

// ImmutableParserState represents one persistent node in a speculative token
// prefix tree, enabling O(1) branch selection and rollback without PDA cloning.
pub struct ImmutableParserState {
pub:
	state_id     int
	parent_id    int
	token_id     int
	depth        int
	fsm_state    u64
	allowed_mask [4]u64
	cache_key    string
}

// PrefixParserArena memoizes parser transitions keyed by (parent_id, token_id)
// so shared speculative draft prefixes are evaluated exactly once.
pub struct PrefixParserArena {
pub mut:
	nodes                 []ImmutableParserState
	edge_index            map[u64]int
	transitions_evaluated u64
	cache_hits            u64
}

// new_prefix_parser_arena initializes a persistent prefix-state arena with root
// node 0.
pub fn new_prefix_parser_arena(root_fsm_state u64, root_mask [4]u64, root_cache_key string) PrefixParserArena {
	root := ImmutableParserState{
		state_id:     0
		parent_id:    -1
		token_id:     -1
		depth:        0
		fsm_state:    root_fsm_state
		allowed_mask: root_mask
		cache_key:    root_cache_key
	}
	return PrefixParserArena{
		nodes:      [root]
		edge_index: map[u64]int{}
	}
}

fn prefix_edge_key(parent_id int, token_id int) u64 {
	return (u64(u32(parent_id)) << 32) | u64(u32(token_id))
}

const prefix_parser_arena_max_nodes = 65536

// step advances from parent_id on token_id, returning a memoized child state_id
// if already evaluated or invoking advance_fn once on miss.
pub fn (mut a PrefixParserArena) step(parent_id int, token_id int, advance_fn fn (u64, int) (u64, [4]u64, string)) !int {
	if parent_id < 0 || parent_id >= a.nodes.len {
		return error('parent_id ${parent_id} out of range [0, ${a.nodes.len})')
	}
	ekey := prefix_edge_key(parent_id, token_id)
	if ekey in a.edge_index {
		a.cache_hits++
		return a.edge_index[ekey]
	}
	if a.edge_index.len >= prefix_parser_arena_max_nodes {
		// Defensive reclaim: edge_index is purely a memoization cache; clearing it
		// preserves all external state_id entries in a.nodes.
		a.edge_index.clear()
		return error('PrefixParserArena edge_index cap reached (${prefix_parser_arena_max_nodes})')
	}
	if a.nodes.len >= prefix_parser_arena_max_nodes {
		return error('PrefixParserArena node cap reached (${prefix_parser_arena_max_nodes})')
	}
	parent := a.nodes[parent_id]
	next_fsm, next_mask, next_key := advance_fn(parent.fsm_state, token_id)
	child_id := a.nodes.len
	a.nodes << ImmutableParserState{
		state_id:     child_id
		parent_id:    parent_id
		token_id:     token_id
		depth:        parent.depth + 1
		fsm_state:    next_fsm
		allowed_mask: next_mask
		cache_key:    next_key
	}
	a.edge_index[ekey] = child_id
	a.transitions_evaluated++
	return child_id
}

// rollback_to_depth returns the ancestor state_id at target_depth without
// mutating or cloning any parser state.
pub fn (a &PrefixParserArena) rollback_to_depth(state_id int, target_depth int) !int {
	if state_id < 0 || state_id >= a.nodes.len {
		return error('state_id ${state_id} out of range')
	}
	if target_depth < 0 || target_depth > a.nodes[state_id].depth {
		return error('target_depth ${target_depth} out of range [0, ${a.nodes[state_id].depth}]')
	}
	mut cur := state_id
	for a.nodes[cur].depth > target_depth {
		cur = a.nodes[cur].parent_id
	}
	return cur
}

// state_at retrieves the immutable parser state for state_id.
pub fn (a &PrefixParserArena) state_at(state_id int) !ImmutableParserState {
	if state_id < 0 || state_id >= a.nodes.len {
		return error('state_id ${state_id} out of range')
	}
	return a.nodes[state_id]
}

// compose_union_cache_key builds a deterministic compositional cache key for a
// union of sub-parsers; returns empty string if any child is uncacheable.
pub fn compose_union_cache_key(child_keys []string) string {
	if child_keys.len == 0 {
		return ''
	}
	for k in child_keys {
		if k.len == 0 {
			return ''
		}
	}
	return 'U(' + child_keys.join('|') + ')'
}

// compose_sequence_cache_key builds a deterministic compositional cache key for
// a sequence of sub-parsers; returns empty string if any child is uncacheable.
pub fn compose_sequence_cache_key(child_keys []string) string {
	if child_keys.len == 0 {
		return ''
	}
	for k in child_keys {
		if k.len == 0 {
			return ''
		}
	}
	return 'S(' + child_keys.join(',') + ')'
}

// ============================================================================
// 3. Single-Pass Leftmost-Longest Aho-Corasick & Generational Token Cache
// ============================================================================

// AddedTokenPattern describes one special/added token for Aho-Corasick matching.
pub struct AddedTokenPattern {
pub:
	text     string
	token_id u32
	lstrip   bool
	rstrip   bool
}

// AddedTokenMatch describes a single matched span [start, end) in the input.
pub struct AddedTokenMatch {
pub:
	start      int
	end        int
	pattern_id int
	token_id   u32
}

struct AhoCorasickNode {
mut:
	next     [256]int
	fail     int
	depth    int
	out_pat  int = -1
	dict_out int = -1
}

// AhoCorasickMatcher performs single-pass leftmost-longest added-token matching.
pub struct AhoCorasickMatcher {
pub:
	patterns []AddedTokenPattern
mut:
	nodes []AhoCorasickNode
}

// new_aho_corasick_matcher compiles patterns into a byte-level Aho-Corasick DFA
// with failure and dictionary-suffix links.
pub fn new_aho_corasick_matcher(patterns []AddedTokenPattern) !AhoCorasickMatcher {
	if patterns.len == 0 {
		return error('patterns must be non-empty')
	}
	mut nodes := [AhoCorasickNode{}]
	for idx, pat in patterns {
		if pat.text.len == 0 {
			return error('pattern ${idx} must be non-empty')
		}
		mut cur := 0
		for i in 0 .. pat.text.len {
			b := int(pat.text[i])
			if nodes[cur].next[b] == 0 {
				next_id := nodes.len
				nodes << AhoCorasickNode{
					depth: nodes[cur].depth + 1
				}
				nodes[cur].next[b] = next_id
			}
			cur = nodes[cur].next[b]
		}
		if nodes[cur].out_pat == -1 {
			nodes[cur].out_pat = idx
		}
	}
	// BFS to build failure links, full DFA transitions, and dict-suffix outputs.
	mut queue := []int{cap: nodes.len}
	for b in 0 .. 256 {
		child := nodes[0].next[b]
		if child != 0 {
			nodes[child].fail = 0
			queue << child
		}
	}
	mut qhead := 0
	for qhead < queue.len {
		u := queue[qhead]
		qhead++
		f := nodes[u].fail
		if nodes[u].out_pat != -1 {
			nodes[u].dict_out = nodes[u].out_pat
		} else {
			nodes[u].dict_out = nodes[f].dict_out
		}
		for b in 0 .. 256 {
			v := nodes[u].next[b]
			if v != 0 {
				nodes[v].fail = nodes[f].next[b]
				queue << v
			} else {
				nodes[u].next[b] = nodes[f].next[b]
			}
		}
	}
	return AhoCorasickMatcher{
		patterns: patterns.clone()
		nodes:    nodes
	}
}

// find_all_leftmost_longest scans text and emits non-overlapping matches under
// exact leftmost-longest tie-breaking semantics.
pub fn (m &AhoCorasickMatcher) find_all_leftmost_longest(text string) []AddedTokenMatch {
	mut matches := []AddedTokenMatch{}
	mut i := 0
	mut state := 0
	mut pending_found := false
	mut pending_start := 0
	mut pending_end := 0
	mut pending_pat := -1

	for i < text.len {
		b := int(text[i])
		state = m.nodes[state].next[b]

		// If we already have a pending match and the current automaton prefix
		// can no longer start at or before pending_start, finalize it now.
		if pending_found && (i + 1 - m.nodes[state].depth) > pending_start {
			matches << AddedTokenMatch{
				start:      pending_start
				end:        pending_end
				pattern_id: pending_pat
				token_id:   m.patterns[pending_pat].token_id
			}
			resume := pending_end
			pending_found = false
			pending_pat = -1
			state = 0
			i = resume
			continue
		}

		// Inspect any match ending at i (preferring the longest pattern ending at i).
		pat_id := m.nodes[state].dict_out
		if pat_id != -1 {
			m_len := m.patterns[pat_id].text.len
			m_start := i + 1 - m_len
			m_end := i + 1
			if !pending_found || m_start < pending_start
				|| (m_start == pending_start && m_end > pending_end) {
				pending_found = true
				pending_start = m_start
				pending_end = m_end
				pending_pat = pat_id
			}
		}
		i++

		// At end-of-input, flush any pending match and resume scanning if
		// trailing bytes remain after pending_end.
		if i == text.len && pending_found {
			matches << AddedTokenMatch{
				start:      pending_start
				end:        pending_end
				pattern_id: pending_pat
				token_id:   m.patterns[pending_pat].token_id
			}
			resume := pending_end
			pending_found = false
			pending_pat = -1
			state = 0
			i = resume
		}
	}
	return matches
}

// GenerationalCacheBudget derives power-of-two capacity and load/seed bounds
// from a hard memory byte ceiling.
pub struct GenerationalCacheBudget {
pub:
	total_bytes      u64
	entry_bytes      u64
	capacity         int
	max_load_entries int
	max_seed_entries int
}

// derive_generational_cache_budget sizes a cache table to <= 70% of total_bytes,
// capping seed entries at <= 5/8 of capacity so every generation admits fresh
// entries before hitting the 3/4 load wipe threshold.
pub fn derive_generational_cache_budget(total_bytes u64, entry_bytes u64) !GenerationalCacheBudget {
	if total_bytes == 0 || entry_bytes == 0 {
		return error('total_bytes and entry_bytes must be > 0')
	}
	usable_bytes := (total_bytes * 7) / 10
	raw_slots := usable_bytes / entry_bytes
	if raw_slots < 8 {
		return error('budget too small for minimum 8-slot generational cache')
	}
	mut cap_slots := u64(8)
	for (cap_slots << 1) <= raw_slots {
		cap_slots <<= 1
	}
	cap_i := int(cap_slots)
	return GenerationalCacheBudget{
		total_bytes:      total_bytes
		entry_bytes:      entry_bytes
		capacity:         cap_i
		max_load_entries: (cap_i * 3) / 4
		max_seed_entries: (cap_i * 5) / 8
	}
}

// GenerationalTokenCache is a memory-bounded token cache that performs O(1)
// generational wipes and re-seeding on load-ceiling hits instead of freezing
// or growing RSS past budget.
pub struct GenerationalTokenCache {
pub:
	budget GenerationalCacheBudget
pub mut:
	entries    map[string][]u32
	seeds      map[string][]u32
	generation u64
	wipes      u64
	peak_bytes u64
}

// new_generational_token_cache creates a generational cache adhering to budget.
pub fn new_generational_token_cache(budget GenerationalCacheBudget) GenerationalTokenCache {
	return GenerationalTokenCache{
		budget:     budget
		entries:    map[string][]u32{}
		seeds:      map[string][]u32{}
		generation: 1
		wipes:      0
		peak_bytes: u64(budget.capacity) * budget.entry_bytes
	}
}

// seed registers a hot vocabulary entry to be restored after every generational
// wipe, bounded by budget.max_seed_entries.
pub fn (mut c GenerationalTokenCache) seed(key string, tokens []u32) bool {
	if c.budget.max_seed_entries <= 0 {
		c.seeds.clear()
		return false
	}
	if key !in c.seeds && c.seeds.len >= c.budget.max_seed_entries {
		return false
	}
	c.seeds[key] = tokens.clone()
	c.entries[key] = tokens.clone()
	return true
}

// put inserts a key -> tokens entry. When the 3/4 load ceiling is reached, it
// wipes the generation, re-seeds hot entries, and returns true.
pub fn (mut c GenerationalTokenCache) put(key string, tokens []u32) bool {
	if key in c.entries {
		c.entries[key] = tokens.clone()
		return false
	}
	mut wiped := false
	if c.entries.len >= c.budget.max_load_entries {
		c.entries = map[string][]u32{}
		c.generation++
		c.wipes++
		wiped = true
		for sk, sv in c.seeds {
			c.entries[sk] = sv.clone()
		}
	}
	c.entries[key] = tokens.clone()
	return wiped
}

// get looks up a cached token slice by key.
pub fn (c &GenerationalTokenCache) get(key string) ?[]u32 {
	if key in c.entries {
		return c.entries[key]
	}
	return none
}

// ============================================================================
// 4. SPLADE Monotone log1p-After-Max, Compensated FP32 log1p, F16 Multivector
//    Packing, and Zero-Regex TextPrep Normalization
// ============================================================================

// compensated_log1p_f32 computes log(1 + x) in FP32 without native log1pf or
// catastrophic cancellation for tiny x, while preserving +Inf for validation.
pub fn compensated_log1p_f32(x f32) f32 {
	if math.is_nan(f64(x)) {
		return x
	}
	if math.is_inf(f64(x), 1) {
		return x
	}
	u := f32(1.0) + x
	if u == f32(1.0) {
		return x
	}
	d := u - f32(1.0)
	return f32(math.log(f64(u))) * (x / d)
}

// SparseTermWeight stores one non-zero sparse vocabulary activation.
pub struct SparseTermWeight {
pub:
	token_id int
	weight   f32
}

// pool_splade_max_then_log1p exploits monotonicity of log(1 + ReLU(x)) to
// compute max_t ReLU(z_{t,v}) first and apply compensated_log1p_f32 once per
// active vocabulary term instead of seq_len times.
pub fn pool_splade_max_then_log1p(logits []f32, seq_len int, vocab_size int) ![]SparseTermWeight {
	if seq_len <= 0 || vocab_size <= 0 {
		return error('seq_len and vocab_size must be > 0')
	}
	if logits.len != seq_len * vocab_size {
		return error('logits length ${logits.len} != seq_len * vocab_size (${seq_len * vocab_size})')
	}
	mut out := []SparseTermWeight{}
	for v in 0 .. vocab_size {
		mut max_relu := f32(0.0)
		for t in 0 .. seq_len {
			val := logits[t * vocab_size + v]
			if val > max_relu {
				max_relu = val
			}
		}
		if max_relu > f32(0.0) {
			out << SparseTermWeight{
				token_id: v
				weight:   compensated_log1p_f32(max_relu)
			}
		}
	}
	return out
}

// pool_splade_log1p_then_max_ref computes the unoptimized reference ordering
// max_t log(1 + ReLU(z_{t,v})) for mathematical equivalence verification.
pub fn pool_splade_log1p_then_max_ref(logits []f32, seq_len int, vocab_size int) ![]SparseTermWeight {
	if seq_len <= 0 || vocab_size <= 0 {
		return error('seq_len and vocab_size must be > 0')
	}
	if logits.len != seq_len * vocab_size {
		return error('logits length ${logits.len} != seq_len * vocab_size (${seq_len * vocab_size})')
	}
	mut out := []SparseTermWeight{}
	for v in 0 .. vocab_size {
		mut max_w := f32(0.0)
		for t in 0 .. seq_len {
			val := logits[t * vocab_size + v]
			if val > f32(0.0) {
				w := compensated_log1p_f32(val)
				if w > max_w {
					max_w = w
				}
			}
		}
		if max_w > f32(0.0) {
			out << SparseTermWeight{
				token_id: v
				weight:   max_w
			}
		}
	}
	return out
}

// f32_to_f16_bits converts an IEEE-754 binary32 value to binary16 bits with
// round-to-nearest-even semantics.
pub fn f32_to_f16_bits(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff)
	frac := bits & 0x007fffff

	if exp == 0xff {
		// Inf or NaN
		if frac == 0 {
			return sign | u16(0x7c00)
		}
		return sign | u16(0x7c00) | u16(if (frac >> 13) != 0 { frac >> 13 } else { 1 })
	}
	new_exp := exp - 127 + 15
	if new_exp >= 31 {
		return sign | u16(0x7c00)
	}
	if new_exp <= 0 {
		if new_exp < -10 {
			return sign
		}
		mant := frac | 0x00800000
		shift := u32(14 - new_exp)
		half := u32(1) << (shift - 1)
		rounded := (mant + half + ((mant >> shift) & 1)) >> shift
		return sign | u16(rounded)
	}
	// Normal number with round-to-nearest-even.
	rem := frac & 0x1fff
	mut h_mant := frac >> 13
	if rem > 0x1000 || (rem == 0x1000 && (h_mant & 1) != 0) {
		h_mant++
		if h_mant == 0x400 {
			h_mant = 0
			if new_exp + 1 >= 31 {
				return sign | u16(0x7c00)
			}
			return sign | u16((new_exp + 1) << 10)
		}
	}
	return sign | u16(new_exp << 10) | u16(h_mant)
}

// f16_bits_to_f32 widens IEEE-754 binary16 bits back to binary32.
pub fn f16_bits_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := u32((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)

	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		// Subnormal f16 -> normal f32.
		mut m := frac
		mut e := i32(127 - 14)
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03ff
		return math.f32_from_bits(sign | (u32(e) << 23) | (m << 13))
	}
	if exp == 31 {
		if frac == 0 {
			return math.f32_from_bits(sign | 0x7f800000)
		}
		return math.f32_from_bits(sign | 0x7fc00000 | (frac << 13))
	}
	return math.f32_from_bits(sign | ((exp + 127 - 15) << 23) | (frac << 13))
}

// MultivectorSliceDesc locates one packed F16 multivector item inside a shared
// contiguous host buffer.
pub struct MultivectorSliceDesc {
pub:
	byte_offset int
	byte_len    int
	num_tokens  int
	token_dims  int
}

// PackedF16MultivectorBatch packs variable-length multivector embeddings into
// one shared F16 byte buffer to halve D2H bandwidth and avoid per-item allocs.
pub struct PackedF16MultivectorBatch {
pub mut:
	buffer      []u8
	descriptors []MultivectorSliceDesc
}

// new_packed_f16_multivector_batch creates an empty shared F16 batch container.
pub fn new_packed_f16_multivector_batch() PackedF16MultivectorBatch {
	return PackedF16MultivectorBatch{
		buffer:      []u8{}
		descriptors: []MultivectorSliceDesc{}
	}
}

const packed_f16_mv_max_items = 65536
const packed_f16_mv_max_bytes = 256 * 1024 * 1024

// append_item_f32 converts values (shape [num_tokens, token_dims]) to little-
// endian F16 and appends them into the shared buffer.
pub fn (mut b PackedF16MultivectorBatch) append_item_f32(values []f32, num_tokens int, token_dims int) !MultivectorSliceDesc {
	if num_tokens < 0 || token_dims <= 0 {
		return error('invalid multivector shape (${num_tokens}, ${token_dims})')
	}
	if values.len != num_tokens * token_dims {
		return error('values length ${values.len} != num_tokens * token_dims (${num_tokens * token_dims})')
	}
	byte_offset := b.buffer.len
	byte_len := values.len * 2
	if b.descriptors.len >= packed_f16_mv_max_items || byte_offset + byte_len > packed_f16_mv_max_bytes {
		if b.descriptors.len > packed_f16_mv_max_items {
			b.descriptors.trim(packed_f16_mv_max_items)
		}
		if b.buffer.len > packed_f16_mv_max_bytes {
			b.buffer.trim(packed_f16_mv_max_bytes)
		}
		return error('PackedF16MultivectorBatch capacity exceeded (items=${b.descriptors.len}, bytes=${byte_offset + byte_len})')
	}
	for v in values {
		h := f32_to_f16_bits(v)
		b.buffer << u8(h & 0xff)
		b.buffer << u8((h >> 8) & 0xff)
	}
	desc := MultivectorSliceDesc{
		byte_offset: byte_offset
		byte_len:    byte_len
		num_tokens:  num_tokens
		token_dims:  token_dims
	}
	b.descriptors << desc
	return desc
}

// unpack_item_f32 widens item_idx from the shared F16 buffer back to FP32.
pub fn (b &PackedF16MultivectorBatch) unpack_item_f32(item_idx int) ![]f32 {
	if item_idx < 0 || item_idx >= b.descriptors.len {
		return error('item_idx ${item_idx} out of range [0, ${b.descriptors.len})')
	}
	desc := b.descriptors[item_idx]
	if desc.byte_offset + desc.byte_len > b.buffer.len || desc.byte_len % 2 != 0 {
		return error('corrupt multivector descriptor at index ${item_idx}')
	}
	count := desc.byte_len / 2
	mut out := []f32{len: count}
	for i in 0 .. count {
		off := desc.byte_offset + i * 2
		h := u16(b.buffer[off]) | (u16(b.buffer[off + 1]) << 8)
		out[i] = f16_bits_to_f32(h)
	}
	return out
}

// TextPrepConfig configures query/document prompt normalization and template
// formatting for retrieval and reranking models.
pub struct TextPrepConfig {
pub:
	query_template      string
	doc_template        string
	trim_whitespace     bool = true
	collapse_whitespace bool
}

// format_text_prep_template evaluates a zero-regex single-pass template
// supporting {text}, {instruction}, and literal {{ / }} brace escapes.
pub fn format_text_prep_template(tmpl string, text string, instruction string) !string {
	mut out := []u8{cap: tmpl.len + text.len + instruction.len}
	mut i := 0
	for i < tmpl.len {
		ch := tmpl[i]
		if ch == `{` {
			if i + 1 < tmpl.len && tmpl[i + 1] == `{` {
				out << `{`
				i += 2
				continue
			}
			// Find closing brace.
			mut close := i + 1
			for close < tmpl.len && tmpl[close] != `}` {
				if tmpl[close] == `{` {
					return error('nested unescaped "{" in template at byte ${close}')
				}
				close++
			}
			if close >= tmpl.len {
				return error('unclosed "{" in template at byte ${i}')
			}
			name := tmpl[i + 1..close]
			if name == 'text' {
				out << text.bytes()
			} else if name == 'instruction' {
				out << instruction.bytes()
			} else {
				return error('unknown template placeholder "{${name}}"')
			}
			i = close + 1
			continue
		}
		if ch == `}` {
			if i + 1 < tmpl.len && tmpl[i + 1] == `}` {
				out << `}`
				i += 2
				continue
			}
			return error('unmatched "}" in template at byte ${i}')
		}
		out << ch
		i++
	}
	return out.bytestr()
}

fn collapse_ascii_ws(s string) string {
	mut out := []u8{cap: s.len}
	mut in_ws := false
	for i in 0 .. s.len {
		ch := s[i]
		if ch == ` ` || ch == `\t` || ch == `\n` || ch == `\r` {
			if !in_ws {
				out << ` `
				in_ws = true
			}
		} else {
			out << ch
			in_ws = false
		}
	}
	return out.bytestr()
}

// apply_text_prep normalizes raw_text and formats it with query_template or
// doc_template according to is_query.
pub fn apply_text_prep(cfg TextPrepConfig, is_query bool, raw_text string, instruction string) !string {
	mut norm := raw_text
	if cfg.trim_whitespace {
		norm = norm.trim_space()
	}
	if cfg.collapse_whitespace {
		norm = collapse_ascii_ws(norm)
	}
	tmpl := if is_query { cfg.query_template } else { cfg.doc_template }
	if tmpl.len == 0 {
		return norm
	}
	return format_text_prep_template(tmpl, norm, instruction)
}
