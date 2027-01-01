module grammar

import cognition.dfa
import cognition.parser
import contracts
import sync

// CrossGrammarMaskCache implements XGrammar-2 (arXiv:2601.04426) cross-grammar
// vocabulary bitmask caching: distinct JSON schemas and concurrent requests that
// share an identical canonical sub-grammar state reuse the exact same precomputed
// []u32 vocabulary bitmask without recompiling over the full vocabulary.
@[heap]
pub struct CrossGrammarMaskCache {
pub mut:
	mu            sync.Mutex
	entries       map[string][]u32
	entry_sources map[string]string
	order         []string
	max_entries   int = 512
	gen_cache     parser.GenerationalTokenCache
	has_gen_cache bool
	hits          u64
	misses        u64
	collisions    u64
}

fn new_cross_grammar_mask_cache(max_entries int) &CrossGrammarMaskCache {
	cap := if max_entries > 0 { max_entries } else { 512 }
	mut has_gen := false
	mut gen := parser.GenerationalTokenCache{}
	if budget := parser.derive_generational_cache_budget(u64(cap) * 128, 64) {
		gen = parser.new_generational_token_cache(budget)
		_ = gen.seed('__empty__', []u32{})
		has_gen = true
	}
	return &CrossGrammarMaskCache{
		entries:       map[string][]u32{}
		entry_sources: map[string]string{}
		order:         []string{cap: cap}
		max_entries:   cap
		gen_cache:     gen
		has_gen_cache: has_gen
	}
}

const xgrammar_global_mask_cache = new_cross_grammar_mask_cache(512)

pub fn global_mask_cache() &CrossGrammarMaskCache {
	return xgrammar_global_mask_cache
}

pub fn (mut c CrossGrammarMaskCache) stats() (u64, u64) {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	return c.hits, c.misses
}

pub fn (mut c CrossGrammarMaskCache) clear() {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	c.entries.clear()
	c.entry_sources.clear()
	c.order.clear()
	c.hits = 0
	c.misses = 0
	c.collisions = 0
}

fn (mut c CrossGrammarMaskCache) touch_lru_locked(key string) {
	for i, k in c.order {
		if k == key {
			c.order.delete(i)
			break
		}
	}
	c.order << key
}

fn (mut c CrossGrammarMaskCache) evict_lru_locked() {
	for c.order.len > c.max_entries {
		evict := c.order[0]
		c.order.delete(0)
		c.entries.delete(evict)
		c.entry_sources.delete(evict)
	}
}

pub fn (mut c CrossGrammarMaskCache) get(key string) ?[]u32 {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if words := c.entries[key] {
		c.hits++
		c.touch_lru_locked(key)
		return words.clone()
	}
	c.misses++
	return none
}

pub fn (mut c CrossGrammarMaskCache) get_verified(key string, source_eq string) ?[]u32 {
	if source_eq.len == 0 {
		return c.get(key)
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if words := c.entries[key] {
		stored := c.entry_sources[key] or { '' }
		if stored != source_eq {
			c.collisions++
			c.misses++
			return none
		}
		c.hits++
		c.touch_lru_locked(key)
		return words.clone()
	}
	c.misses++
	return none
}

pub fn (mut c CrossGrammarMaskCache) put(key string, words []u32) {
	if key.len == 0 || c.max_entries <= 0 {
		return
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if key in c.entries {
		c.touch_lru_locked(key)
	} else {
		c.order << key
	}
	c.entries[key] = words.clone()
	c.entry_sources.delete(key)
	c.evict_lru_locked()
}

pub fn (mut c CrossGrammarMaskCache) put_verified(key string, source_eq string, words []u32) {
	if source_eq.len == 0 {
		c.put(key, words)
		return
	}
	if key.len == 0 || c.max_entries <= 0 {
		return
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if key in c.entries {
		c.touch_lru_locked(key)
	} else {
		c.order << key
	}
	c.entries[key] = words.clone()
	c.entry_sources[key] = source_eq
	c.evict_lru_locked()
}

// compute_vocab_signature computes a deterministic 64-bit FNV-1a signature over the
// vocabulary slice so masks are safely isolated per tokenizer vocabulary.
pub fn compute_vocab_signature(vocab_strs []string) u64 {
	mut h := u64(14695981039346656037)
	prime := u64(1099511628211)
	h ^= u64(vocab_strs.len)
	h *= prime
	for s in vocab_strs {
		h ^= u64(s.len)
		h *= prime
		for i := 0; i < s.len; i++ {
			h ^= u64(s[i])
			h *= prime
		}
		h ^= u64(0xff)
		h *= prime
	}
	return h
}

fn number_substate_tag(buf string, allow_float bool) string {
	if buf.len == 0 {
		return '0'
	}
	st, ok := dfa.parse_json_number_state(buf, allow_float)
	if !ok {
		return 'inv'
	}
	return st.bitmask().str()
}

fn hash_enum_values(vals []string) u64 {
	mut h := u64(14695981039346656037)
	prime := u64(1099511628211)
	for v in vals {
		h ^= u64(v.len)
		h *= prime
		for i := 0; i < v.len; i++ {
			h ^= u64(v[i])
			h *= prime
		}
		h ^= u64(0xfe)
		h *= prime
	}
	return h
}

// canonical_mask_cache_key builds a schema-independent sub-grammar key from the
// active DynamicTemplateController state (including full PDA state, leading_zero bit,
// nullable/enum flags, and pending/optional-key state) and vocabulary signature.
pub fn canonical_mask_cache_key(ctrl &DynamicTemplateController, vocab_sig u64) string {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return ''
	}
	if !ctrl.awaiting_value {
		// Pending token-0 or optional-key states are schema-specific; bypass cross-schema key.
		return ''
	}
	f := ctrl.current_field() or { return '' }
	more := ctrl.has_more_fields()
	has_opt := ctrl.has_remaining_optional_fields()
	in_str := if ctrl.value_in_string { '1' } else { '0' }
	esc := if ctrl.value_escaped { '1' } else { '0' }
	started := if ctrl.value_started { '1' } else { '0' }
	more_tag := if more { '1' } else { '0' }
	opt_tag := if has_opt { '1' } else { '0' }
	null_tag := if f.nullable { '1' } else { '0' }
	rem_sfx := if more || ctrl.suffix_consumed >= ctrl.active_suffix.len {
		''
	} else {
		ctrl.active_suffix[ctrl.suffix_consumed..]
	}
	sub := if f.enum_values.len > 0 {
		uk := parser.compose_union_cache_key(f.enum_values)
		'enum:${hash_enum_values(f.enum_values)}:${uk.len}:${ctrl.value_buf.trim_left(' \t\r\n')}'
	} else {
		match f.field_type {
			'integer' { number_substate_tag(ctrl.value_buf, false) }
			'number' { number_substate_tag(ctrl.value_buf, true) }
			'boolean', 'null' { ctrl.value_buf.trim_left(' \t\r\n') }
			'array', 'object' { 'pda:${ctrl.value_fsm.pda_state_signature()}' }
			else {
				if f.nullable && !ctrl.value_in_string {
					ctrl.value_buf.trim_left(' \t\r\n')
				} else {
					''
				}
			}
		}
	}
	is_str_in := f.field_type == 'string' && ctrl.value_in_string
	str_st := if is_str_in { json_string_len_state(ctrl.value_buf) } else { JsonStringLenState{} }
	hx_tag := if is_str_in && str_st.hex_rem > 0 {
		if str_st.pending_high_surr {
			':hx${str_st.hex_rem}:hd${str_st.hex_digits}:hv${str_st.hex_val:x}'
		} else {
			':hx${str_st.hex_rem}'
		}
	} else {
		''
	}
	hs_tag := if is_str_in && str_st.pending_high_surr {
		':hs1'
	} else {
		''
	}
	ur_tag := if is_str_in && str_st.utf8_rem > 0 {
		':ur${str_st.utf8_rem}_${str_st.utf8_min_b:02x}_${str_st.utf8_max_b:02x}'
	} else {
		''
	}
	inv_tag := if is_str_in && str_st.invalid {
		':inv'
	} else {
		''
	}
	constraints := if f.min_length > 0 || f.max_length >= 0 || f.pattern.len > 0 || hx_tag.len > 0
		|| hs_tag.len > 0 || ur_tag.len > 0 || inv_tag.len > 0 {
		mut len_tag := ''
		if f.field_type == 'string' && (f.min_length > 0 || f.max_length >= 0) {
			min_rem := if f.min_length > str_st.cur_len { f.min_length - str_st.cur_len } else { 0 }
			max_rem_tag := if f.max_length < 0 { 'u' } else { '${f.max_length - str_st.cur_len}' }
			len_tag = ':cl${str_st.cur_len}:mr${min_rem}:xr${max_rem_tag}'
		}
		':ml${f.min_length}:xl${f.max_length}${len_tag}${hx_tag}${hs_tag}${ur_tag}${inv_tag}:p${hash_enum_values([f.pattern])}'
	} else {
		''
	}
	base_key := 'json:${f.field_type}:n${null_tag}:s${in_str}:e${esc}:st${started}:d${ctrl.value_depth}:m${more_tag}:o${opt_tag}:sfx=${rem_sfx}:sub=${sub}${constraints}:v=${vocab_sig}'
	return parser.compose_sequence_cache_key([base_key])
}

// compile_active_mask_words_cached_sig computes or fetches the cached active grammar
// bitmask using a caller-supplied precomputed `vocab_sig` (zero per-step vocab hashing).
pub fn compile_active_mask_words_cached_sig(ctrl &DynamicTemplateController, vocab_strs []string, vocab_sig u64) []u32 {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return []u32{}
	}
	mut cache := unsafe { global_mask_cache() }
	return cache.compile_active_mask_words_cached_sig(ctrl, vocab_strs, vocab_sig)
}

fn has_any_allowed_bit(words []u32) bool {
	for w in words {
		if w != 0 {
			return true
		}
	}
	return false
}

fn active_mask_exact_source(ctrl &DynamicTemplateController, key string) string {
	f := ctrl.current_field() or { return key }
	mut enum_enc := []string{cap: f.enum_values.len}
	for ev in f.enum_values {
		enum_enc << '${ev.len}:${ev}'
	}
	return '${key}|enums=${f.enum_values.len}:${enum_enc.join('|')}|pat=${f.pattern.len}:${f.pattern}'
}

pub fn (mut c CrossGrammarMaskCache) compile_active_mask_words_cached_sig(ctrl &DynamicTemplateController, vocab_strs []string, vocab_sig u64) []u32 {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return []u32{}
	}
	key := canonical_mask_cache_key(ctrl, vocab_sig)
	if key.len == 0 {
		return compile_active_mask_words(ctrl, vocab_strs)
	}
	exact_src := active_mask_exact_source(ctrl, key)
	if cached := c.get_verified(key, exact_src) {
		return cached
	}
	words := compile_active_mask_words(ctrl, vocab_strs)
	if !has_any_allowed_bit(words) {
		eprintln('[xgrammar_cache] warn=empty_allowed_mask active_field=${ctrl.field_idx} vocab=${vocab_strs.len}')
	}
	// Cache verified empty masks too under exact_src so unsatisfiable schemas cannot
	// trigger repeated full-vocab recompile DoS on every decode step.
	c.put_verified(key, exact_src, words)
	return words
}

// gbnf_grammar_signature computes a deterministic 64-bit FNV-1a fingerprint over
// a compiled GbnfGrammar so cross-request GBNF mask cache keys stay isolated per grammar.
pub fn gbnf_grammar_signature(g &GbnfGrammar) u64 {
	mut h := u64(14695981039346656037)
	prime := u64(1099511628211)
	h ^= u64(g.root_id)
	h *= prime
	h ^= u64(g.rules.len)
	h *= prime
	for r in g.rules {
		h ^= u64(r.alts.len)
		h *= prime
		for alt in r.alts {
			h ^= u64(alt.len)
			h *= prime
			for el in alt {
				h ^= u64(int(el.kind))
				h *= prime
				if el.kind == .char_set {
					for w in el.mask {
						h ^= w
						h *= prime
					}
				} else {
					h ^= u64(el.rule_id)
					h *= prime
				}
			}
		}
	}
	return h
}

// gbnf_state_cache_key builds a canonical state-keyed cache key for a GbnfState,
// grammar signature, and vocabulary signature.
pub fn gbnf_state_cache_key(st GbnfState, grammar_sig u64, vocab_sig u64) string {
	mut h := u64(14695981039346656037)
	prime := u64(1099511628211)
	h ^= u64(st.stacks.len)
	h *= prime
	for stack in st.stacks {
		h ^= u64(stack.len)
		h *= prime
		for frame in stack {
			h ^= u64(frame.rule_id)
			h *= prime
			h ^= u64(frame.alt_idx)
			h *= prime
			h ^= u64(frame.elem_idx)
			h *= prime
		}
		h ^= u64(0x55aa)
		h *= prime
	}
	return 'gbnf:${grammar_sig:016x}:${h:016x}:v=${vocab_sig:016x}'
}

// single_token_bitmask_words constructs a vocabulary bitmask allowing only `token_id`.
pub fn single_token_bitmask_words(vocab_size int, token_id int) []u32 {
	mut mask := new_vocab_bitmask(vocab_size)
	if token_id >= 0 && token_id < vocab_size {
		mask.set_allowed(token_id)
	}
	return mask.words
}

// compile_gbnf_mask_words_cached computes or retrieves the vocabulary bitmask for
// `(g, st)` using forced-token fast path, CrossGrammarMaskCache, and TokenizerPrefixTree DFS.
fn append_u32_le(mut dst []u8, v int) {
	u := u32(v)
	dst << u8(u & 0xff)
	dst << u8((u >> 8) & 0xff)
	dst << u8((u >> 16) & 0xff)
	dst << u8((u >> 24) & 0xff)
}

fn gbnf_state_exact_key(st GbnfState) string {
	mut sb := []u8{cap: st.stacks.len * 32 + 8}
	for stack in st.stacks {
		append_u32_le(mut sb, stack.len)
		for frame in stack {
			append_u32_le(mut sb, frame.rule_id)
			append_u32_le(mut sb, frame.alt_idx)
			append_u32_le(mut sb, frame.elem_idx)
		}
		sb << u8(0xff)
	}
	return sb.hex()
}

pub fn compile_gbnf_mask_words_cached(g &GbnfGrammar, st GbnfState, trie &TokenizerPrefixTree, vocab_strs []string, grammar_sig u64, vocab_sig u64) []u32 {
	if st.stacks.len == 0 || vocab_strs.len == 0 {
		return []u32{}
	}
	if trie != unsafe { nil } && trie.nodes.len > 0 {
		forced_key := parser.compose_sequence_cache_key(['gbnf_forced', '${grammar_sig:016x}',
			gbnf_state_exact_key(st), '${vocab_sig:016x}'])
		mut cache_f := unsafe { global_mask_cache() }
		if forced_key.len > 0 && cache_f.has_gen_cache {
			cache_f.mu.@lock()
			cached_f := cache_f.gen_cache.get(forced_key)
			cache_f.mu.unlock()
			if cf := cached_f {
				if cf.len == 1 && int(cf[0]) < vocab_strs.len {
					return single_token_bitmask_words(vocab_strs.len, int(cf[0]))
				}
			}
		}
		forced := trie.forced_tokens_gbnf(g, st, 1)
		if forced.len == 1 && forced[0] >= 0 && forced[0] < vocab_strs.len {
			if forced_key.len > 0 && cache_f.has_gen_cache {
				cache_f.mu.@lock()
				_ = cache_f.gen_cache.put(forced_key, [u32(forced[0])])
				cache_f.mu.unlock()
			}
			return single_token_bitmask_words(vocab_strs.len, forced[0])
		}
	}
	gsig := if grammar_sig != 0 { grammar_sig } else { gbnf_grammar_signature(g) }
	key := gbnf_state_cache_key(st, gsig, vocab_sig)
	exact_src := '${g.root_id}:${g.rules.len}:${gbnf_state_exact_key(st)}:${vocab_strs.len}'
	mut cache := unsafe { global_mask_cache() }
	if cached := cache.get_verified(key, exact_src) {
		return cached
	}
	words := if trie != unsafe { nil } && trie.nodes.len > 0 {
		m, _ := trie.compile_gbnf_mask_trie(g, st)
		m.as_u32_words()
	} else {
		g.build_allowed_bitmask(st, vocab_strs)
	}
	mut mask_guard := new_grammar_starvation_guard(1)
	if mask_guard.observe_mask_words(words) {
		eprintln('[xgrammar_cache] warn=${mask_guard.reason} root=${g.root_id} vocab=${vocab_strs.len}')
	}
	// Cache verified empty masks under exact_src to prevent repeated full-vocab recompile
	// DoS on dead-end GBNF states; callers still observe the all-zero mask fail-closed.
	cache.put_verified(key, exact_src, words)
	return words
}

// TagDispatchAction specifies the grammar transition triggered by a TagDispatchRule.
pub type TagDispatchAction = contracts.TagDispatchAction

// TagDispatchRule defines a reusable XGrammar-2 tag-triggered grammar switch.
pub type TagDispatchRule = contracts.TagDispatchRule

// TagDispatchEvent is returned by TagDispatcher.feed when a rule triggers.
pub struct TagDispatchEvent {
pub:
	action       TagDispatchAction
	target_name  string
	tail         string
	in_tool_call bool
	matched      bool
}

// TagDispatcher is a first-class, protocol-reusable tag-triggered grammar switcher
// supporting <think>...</think> suppression, Qwen XML <tool_call><function=NAME>,
// explicit <template:NAME>, and JSON {"name":"NAME" tool-call envelopes.
pub struct TagDispatcher {
pub mut:
	rules              []TagDispatchRule
	watch_buf          string
	in_suppressed      bool
	suppress_close_tag string
	suppress_closed    bool
	in_tool_call       bool
	open_matcher       parser.AhoCorasickMatcher
	has_open_matcher   bool
	fence_tracker      parser.CodeFenceTracker
}

fn (mut d TagDispatcher) rebuild_open_matcher() {
	mut pats := []parser.AddedTokenPattern{cap: d.rules.len}
	for i, r in d.rules {
		if r.open_tag.len > 0 {
			pats << parser.AddedTokenPattern{
				text:     r.open_tag
				token_id: u32(i)
			}
		}
	}
	if pats.len == 0 {
		d.has_open_matcher = false
		return
	}
	if m := parser.new_aho_corasick_matcher(pats) {
		d.open_matcher = m
		d.has_open_matcher = true
	} else {
		d.has_open_matcher = false
	}
}

pub fn new_default_tag_dispatcher() TagDispatcher {
	mut d := TagDispatcher{
		rules: [
			TagDispatchRule{
				open_tag:  '<think>'
				close_tag: '</think>'
				action:    .suppress_until_close
			},
			TagDispatchRule{
				open_tag:  '[THINK]'
				close_tag: '[/THINK]'
				action:    .suppress_until_close
			},
			TagDispatchRule{
				open_tag:           '<function='
				close_tag:          '>'
				action:             .activate_xml_tool
				requires_tool_call: true
			},
			TagDispatchRule{
				open_tag:  '<template:'
				close_tag: '>'
				action:    .activate_template
			},
			TagDispatchRule{
				open_tag:  '"name"'
				close_tag: '"'
				action:    .activate_json_tool
			},
		]
	}
	d.rebuild_open_matcher()
	return d
}

const max_tag_dispatch_rules = 256

pub fn (mut d TagDispatcher) add_rule(rule TagDispatchRule) {
	if d.rules.len >= max_tag_dispatch_rules {
		d.rules.delete(0)
	}
	d.rules << rule
	d.rebuild_open_matcher()
}

pub fn (mut d TagDispatcher) set_suppressed(enabled bool, close_tag string) {
	d.in_suppressed = enabled
	if enabled {
		d.suppress_close_tag = if close_tag.len > 0 { close_tag } else { '</think>' }
		d.suppress_closed = false
	}
}

pub fn (mut d TagDispatcher) reset_buffer() {
	d.watch_buf = ''
	d.fence_tracker = parser.CodeFenceTracker{}
}

fn find_delimited_tag_trigger(buf string, open_tag string, close_tag string, templates map[string]ResponseTemplate) (string, int, int) {
	if open_tag.len == 0 || close_tag.len == 0 {
		return '', -1, -1
	}
	mut pos := 0
	for pos < buf.len {
		idx := buf.index_after(open_tag, pos) or { break }
		end_idx := buf.index_after(close_tag, idx + open_tag.len) or { break }
		candidate := buf[idx + open_tag.len..end_idx].trim_space()
		if candidate in templates {
			return candidate, idx, end_idx + close_tag.len
		}
		pos = end_idx + close_tag.len
	}
	return '', -1, -1
}

// feed ingests a newly emitted text delta and returns a TagDispatchEvent whenever
// a registered tag rule triggers a grammar switch.
pub fn (mut d TagDispatcher) feed(delta string, templates map[string]ResponseTemplate) TagDispatchEvent {
	if delta.len == 0 {
		return TagDispatchEvent{}
	}
	was_in_fence := d.fence_tracker.in_code_block
	now_in_fence := d.fence_tracker.step(delta)
	if was_in_fence || now_in_fence {
		// Suppress tag/directive dispatch while inside triple-backtick markdown fences.
		return TagDispatchEvent{}
	}
	d.watch_buf += delta

	// 1. Handle suppression regions (e.g. <think>...</think>) across chunk boundaries.
	for {
		if d.in_suppressed {
			close_tag := if d.suppress_close_tag.len > 0 {
				d.suppress_close_tag
			} else {
				'</think>'
			}
			if close_idx := d.watch_buf.index(close_tag) {
				d.in_suppressed = false
				d.suppress_closed = true
				d.in_tool_call = false
				d.watch_buf = d.watch_buf[close_idx + close_tag.len..]
				continue
			}
			keep := close_tag.len - 1
			if keep > 0 && d.watch_buf.len > keep {
				d.watch_buf = d.watch_buf[d.watch_buf.len - keep..]
			}
			return TagDispatchEvent{}
		}
		mut best_open := -1
		mut best_rule := TagDispatchRule{}
		if !d.suppress_closed {
			if d.has_open_matcher {
				matches := d.open_matcher.find_all_leftmost_longest(d.watch_buf)
				for m in matches {
					ridx := int(m.token_id)
					if ridx >= 0 && ridx < d.rules.len {
						rule := d.rules[ridx]
						if rule.action == .suppress_until_close {
							if best_open < 0 || m.start < best_open {
								best_open = m.start
								best_rule = rule
							}
						}
					}
				}
			} else {
				for rule in d.rules {
					if rule.action != .suppress_until_close || rule.open_tag.len == 0 {
						continue
					}
					if open_idx := d.watch_buf.index(rule.open_tag) {
						if best_open < 0 || open_idx < best_open {
							best_open = open_idx
							best_rule = rule
						}
					}
				}
			}
		}
		if best_open >= 0 {
			mut earlier_dispatch := false
			if tc_idx := d.watch_buf.index('<tool_call>') {
				if tc_idx < best_open {
					earlier_dispatch = true
				}
			}
			if !earlier_dispatch {
				for drule in d.rules {
					if drule.action == .suppress_until_close || drule.action == .none
						|| drule.open_tag.len == 0 {
						continue
					}
					if d_idx := d.watch_buf.index(drule.open_tag) {
						if d_idx < best_open {
							earlier_dispatch = true
							break
						}
					}
				}
			}
			if !earlier_dispatch {
				d.in_suppressed = true
				d.suppress_close_tag = if best_rule.close_tag.len > 0 {
					best_rule.close_tag
				} else {
					'</think>'
				}
				d.watch_buf = d.watch_buf[best_open + best_rule.open_tag.len..]
				continue
			}
		}
		break
	}

	d.watch_buf = safe_trim_watch_buf(d.watch_buf, 4096, 2048)

	// 2. Process <tool_call> / </tool_call> scopes and evaluate dispatch rules in order.
	for {
		open_tc := d.watch_buf.index('<tool_call>') or { -1 }
		close_tc := d.watch_buf.index('</tool_call>') or { -1 }
		if open_tc >= 0 && (close_tc < 0 || open_tc < close_tc) {
			d.in_tool_call = true
			d.watch_buf = d.watch_buf[open_tc + 11..]
			continue
		}

		scan_buf := if close_tc >= 0 { d.watch_buf[..close_tc] } else { d.watch_buf }

		for rule in d.rules {
			if rule.action == .suppress_until_close || rule.action == .none {
				continue
			}
			if rule.requires_tool_call && !d.in_tool_call {
				continue
			}
			match rule.action {
				.activate_xml_tool, .activate_template {
					name, _, end_pos := find_delimited_tag_trigger(scan_buf, rule.open_tag,
						rule.close_tag, templates)
					if name.len > 0 {
						tail := scan_buf[end_pos..]
						d.watch_buf = ''
						return TagDispatchEvent{
							action:       rule.action
							target_name:  name
							tail:         tail
							in_tool_call: d.in_tool_call
							matched:      true
						}
					}
				}
				.activate_json_tool {
					json_name, match_start, match_end := find_json_name_trigger(scan_buf,
						templates)
					if json_name.len > 0 {
						head := scan_buf[..match_start]
						if d.in_tool_call || has_json_tool_envelope(head) {
							tail := scan_buf[match_end..]
							has_tc := d.in_tool_call || has_unclosed_tool_call_tag(head)
							d.watch_buf = ''
							return TagDispatchEvent{
								action:       .activate_json_tool
								target_name:  json_name
								tail:         tail
								in_tool_call: has_tc
								matched:      true
							}
						}
					}
				}
				.activate_gbnf {
					if rule.open_tag == '<tool_call>' && d.in_tool_call {
						tail := scan_buf
						d.watch_buf = ''
						return TagDispatchEvent{
							action:       .activate_gbnf
							target_name:  rule.close_tag
							tail:         tail
							in_tool_call: true
							matched:      true
						}
					} else if rule.open_tag.len > 0 {
						open_idx := scan_buf.index(rule.open_tag) or { -1 }
						if open_idx >= 0 {
							tail := scan_buf[open_idx + rule.open_tag.len..]
							d.watch_buf = ''
							return TagDispatchEvent{
								action:       .activate_gbnf
								target_name:  rule.close_tag
								tail:         tail
								in_tool_call: d.in_tool_call
								matched:      true
							}
						}
					}
				}
				else {}
			}
		}

		if close_tc >= 0 {
			d.in_tool_call = false
			d.watch_buf = d.watch_buf[close_tc + 12..]
			continue
		}
		break
	}

	return TagDispatchEvent{}
}
