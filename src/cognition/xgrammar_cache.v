module cognition

import sync

// CrossGrammarMaskCache implements XGrammar-2 (arXiv:2601.04426) cross-grammar
// vocabulary bitmask caching: distinct JSON schemas and concurrent requests that
// share an identical canonical sub-grammar state reuse the exact same precomputed
// []u32 vocabulary bitmask without recompiling over the full vocabulary.
@[heap]
pub struct CrossGrammarMaskCache {
pub mut:
	mu             sync.Mutex
	entries        map[string][]u32
	order          []string
	max_entries    int = 512
	hits           u64
	misses         u64
	last_vocab_ptr u64
	last_vocab_len int
	last_vocab_f0  string
	last_vocab_fl  string
	last_vocab_sig u64
}

pub fn new_cross_grammar_mask_cache(max_entries int) &CrossGrammarMaskCache {
	cap := if max_entries > 0 { max_entries } else { 512 }
	return &CrossGrammarMaskCache{
		entries:     map[string][]u32{}
		order:       []string{cap: cap}
		max_entries: cap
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
	c.order.clear()
	c.hits = 0
	c.misses = 0
	c.last_vocab_ptr = 0
	c.last_vocab_len = 0
	c.last_vocab_f0 = ''
	c.last_vocab_fl = ''
	c.last_vocab_sig = 0
}

pub fn (mut c CrossGrammarMaskCache) get(key string) ?[]u32 {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if words := c.entries[key] {
		c.hits++
		// Move key to MRU position in LRU order.
		for i, k in c.order {
			if k == key {
				c.order.delete(i)
				break
			}
		}
		c.order << key
		return words
	}
	c.misses++
	return none
}

pub fn (mut c CrossGrammarMaskCache) put(key string, words []u32) {
	if key.len == 0 {
		return
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	if key in c.entries {
		for i, k in c.order {
			if k == key {
				c.order.delete(i)
				break
			}
		}
	}
	c.entries[key] = words
	c.order << key
	limit := if c.max_entries > 0 { c.max_entries } else { 512 }
	for c.order.len > limit {
		evict := c.order[0]
		c.order.delete(0)
		c.entries.delete(evict)
	}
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

// Backward-compatible alias for compute_vocab_signature.
pub fn vocab_signature(vocab_strs []string) u64 {
	return compute_vocab_signature(vocab_strs)
}

fn (mut c CrossGrammarMaskCache) resolve_vocab_sig(vocab_strs []string) u64 {
	ptr := u64(vocab_strs.data)
	n := vocab_strs.len
	f0 := if n > 0 { vocab_strs[0] } else { '' }
	fl := if n > 0 { vocab_strs[n - 1] } else { '' }
	c.mu.@lock()
	if c.last_vocab_ptr == ptr && c.last_vocab_len == n && c.last_vocab_f0 == f0
		&& c.last_vocab_fl == fl && c.last_vocab_sig != 0 {
		sig := c.last_vocab_sig
		c.mu.unlock()
		return sig
	}
	c.mu.unlock()

	sig := compute_vocab_signature(vocab_strs)
	c.mu.@lock()
	c.last_vocab_ptr = ptr
	c.last_vocab_len = n
	c.last_vocab_f0 = f0
	c.last_vocab_fl = fl
	c.last_vocab_sig = sig
	c.mu.unlock()
	return sig
}

fn number_substate_tag(buf string, allow_float bool) string {
	if buf.len == 0 {
		return '0'
	}
	st, ok := parse_json_number_state(buf, allow_float)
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
		'enum:${hash_enum_values(f.enum_values)}:${ctrl.value_buf.trim_left(' \t\r\n')}'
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
	return 'json:${f.field_type}:n${null_tag}:s${in_str}:e${esc}:st${started}:d${ctrl.value_depth}:m${more_tag}:o${opt_tag}:sfx=${rem_sfx}:sub=${sub}:v=${vocab_sig}'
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

pub fn (mut c CrossGrammarMaskCache) compile_active_mask_words_cached_sig(ctrl &DynamicTemplateController, vocab_strs []string, vocab_sig u64) []u32 {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return []u32{}
	}
	key := canonical_mask_cache_key(ctrl, vocab_sig)
	if key.len == 0 {
		return compile_active_mask_words(ctrl, vocab_strs)
	}
	if cached := c.get(key) {
		return cached
	}
	words := compile_active_mask_words(ctrl, vocab_strs)
	c.put(key, words)
	return words
}

// compile_active_mask_words_cached caches `vocab_sig` by `(vocab_strs.data, vocab_strs.len)`
// so legacy callers also avoid rehashing 248k vocab strings on every decode step.
pub fn compile_active_mask_words_cached(ctrl &DynamicTemplateController, vocab_strs []string) []u32 {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return []u32{}
	}
	mut cache := unsafe { global_mask_cache() }
	return cache.compile_active_mask_words_cached(ctrl, vocab_strs)
}

pub fn (mut c CrossGrammarMaskCache) compile_active_mask_words_cached(ctrl &DynamicTemplateController, vocab_strs []string) []u32 {
	if !ctrl.active || ctrl.complete || ctrl.active_syntax == .qwen_xml {
		return []u32{}
	}
	sig := c.resolve_vocab_sig(vocab_strs)
	return c.compile_active_mask_words_cached_sig(ctrl, vocab_strs, sig)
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
pub fn compile_gbnf_mask_words_cached(g &GbnfGrammar, st GbnfState, trie &TokenizerPrefixTree, vocab_strs []string, grammar_sig u64, vocab_sig u64) []u32 {
	if st.stacks.len == 0 || vocab_strs.len == 0 {
		return []u32{}
	}
	if trie != unsafe { nil } && trie.nodes.len > 0 {
		forced := trie.forced_tokens_gbnf(g, st, 1)
		if forced.len == 1 && forced[0] >= 0 && forced[0] < vocab_strs.len {
			return single_token_bitmask_words(vocab_strs.len, forced[0])
		}
	}
	gsig := if grammar_sig != 0 { grammar_sig } else { gbnf_grammar_signature(g) }
	key := gbnf_state_cache_key(st, gsig, vocab_sig)
	mut cache := unsafe { global_mask_cache() }
	if cached := cache.get(key) {
		return cached
	}
	words := if trie != unsafe { nil } && trie.nodes.len > 0 {
		m, _ := trie.compile_gbnf_mask_trie(g, st)
		m.words
	} else {
		g.build_allowed_bitmask(st, vocab_strs)
	}
	cache.put(key, words)
	return words
}

// TagDispatchAction specifies the grammar transition triggered by a TagDispatchRule.
pub enum TagDispatchAction {
	none
	suppress_until_close
	activate_xml_tool
	activate_template
	activate_json_tool
}

// TagDispatchRule defines a reusable XGrammar-2 tag-triggered grammar switch.
pub struct TagDispatchRule {
pub:
	open_tag           string
	close_tag          string
	action             TagDispatchAction
	requires_tool_call bool
}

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
}

pub fn new_default_tag_dispatcher() TagDispatcher {
	return TagDispatcher{
		rules: [
			TagDispatchRule{
				open_tag:  '<think>'
				close_tag: '</think>'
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
}

pub fn (mut d TagDispatcher) add_rule(rule TagDispatchRule) {
	d.rules << rule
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
	d.watch_buf += delta

	// 1. Handle suppression regions (e.g. <think>...</think>) across chunk boundaries.
	for {
		if d.in_suppressed {
			close_tag := if d.suppress_close_tag.len > 0 { d.suppress_close_tag } else { '</think>' }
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
		mut entered_suppress := false
		for rule in d.rules {
			if rule.action != .suppress_until_close || rule.open_tag.len == 0 {
				continue
			}
			if open_idx := d.watch_buf.index(rule.open_tag) {
				d.in_suppressed = true
				d.suppress_close_tag = if rule.close_tag.len > 0 {
					rule.close_tag
				} else {
					'</think>'
				}
				d.watch_buf = d.watch_buf[open_idx + rule.open_tag.len..]
				entered_suppress = true
				break
			}
		}
		if entered_suppress {
			continue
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
