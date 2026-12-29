// Scope: GBNF grammar compilation, tool canonicalization, and host memory planning integration.
// Targets: JSON key-value bitmasks, arithmetic/quantifier grammar rules, SkillCanon, and planner sizing.
// Invariants: exact character-class masks, error rejection on malformed syntax, and canonical tool schemas.
module integration

import cognition.grammar
import cognition.parser
import planner
import tokenizer

fn feed_gbnf(g &grammar.GbnfGrammar, input string) ?grammar.GbnfState {
	mut st := g.new_state()
	for b in input.bytes() {
		st = g.advance_byte(st, b) or { return none }
	}
	return st
}

fn test_gbnf_json_kv_and_bitmask() {
	src := '
# Simple JSON key-value object grammar
root ::= "{" ws pair ("," ws pair)* "}"
pair ::= string ":" ws value
string ::= "\\"" [^"\\\\\\n]* "\\""
value ::= string | number | "true" | "false"
number ::= "-"? [0-9]+
ws ::= [ \\t\\n]*
'
	g := grammar.parse_gbnf(src) or {
		assert false, 'parse_gbnf failed: ${err}'
		return
	}
	st_ok := feed_gbnf(&g, '{"a": 42, "b": "hi", "c": true}') or {
		assert false, 'valid JSON object rejected'
		return
	}
	assert g.is_complete(st_ok)

	// Incomplete prefix is accepted so far, but not complete.
	st_partial := feed_gbnf(&g, '{"a": 42') or {
		assert false, 'valid prefix rejected'
		return
	}
	assert !g.is_complete(st_partial)
	assert g.can_accept_token(st_partial, '}'.bytes())
	assert g.can_accept_token(st_partial, ', "b": false}'.bytes())
	assert !g.can_accept_token(st_partial, ']'.bytes())

	// Invalid input rejected.
	if _ := feed_gbnf(&g, '[1, 2]') {
		assert false, 'invalid array should have been rejected'
	}

	// Build allowed bitmask across >32 vocab entries to verify multi-word packing.
	st0 := g.new_state()
	mut vocab := []string{len: 40, init: 'bad'}
	vocab[0] = '{'
	vocab[3] = '{"k":'
	vocab[7] = '}'
	vocab[33] = '{"ok": true}'
	vocab[34] = 'nope'
	words := g.build_allowed_bitmask(st0, vocab)
	assert words.len == 2
	// Bit 0 and bit 3 set; bit 7 clear.
	assert ((words[0] >> u32(0)) & u32(1)) == 1
	assert ((words[0] >> u32(3)) & u32(1)) == 1
	assert ((words[0] >> u32(7)) & u32(1)) == 0
	// Second word: id=33 -> word 1 bit 1 set; id=34 -> word 1 bit 2 clear.
	assert ((words[1] >> u32(1)) & u32(1)) == 1
	assert ((words[1] >> u32(2)) & u32(1)) == 0
}

fn test_gbnf_arithmetic_charclass_quantifiers_and_errors() {
	src := '
root ::= expr
expr ::= term ( ("+" | "-") term )*
term ::= [0-9]+ | "(" expr ")"
'
	g := grammar.parse_gbnf(src) or {
		assert false, 'parse_gbnf arithmetic failed: ${err}'
		return
	}
	for valid in ['7', '12+34', '(1+2)-3', '((10+20)-(3+4))'] {
		st := feed_gbnf(&g, valid) or {
			assert false, 'valid arithmetic `${valid}` rejected'
			return
		}
		assert g.is_complete(st), 'expected complete for `${valid}`'
	}
	for invalid in ['', '+1', '1++2', '(1+2', 'abc'] {
		if st := feed_gbnf(&g, invalid) {
			assert !g.is_complete(st), 'invalid arithmetic `${invalid}` should not be complete'
		}
	}

	// Escapes & negated char class.
	esc_src := 'root ::= "a\\tb\\nc" [^0-9]+'
	g_esc := grammar.parse_gbnf(esc_src) or {
		assert false, 'escape grammar failed: ${err}'
		return
	}
	st_e := feed_gbnf(&g_esc, 'a\tb\ncxyz') or {
		assert false, 'escaped input rejected'
		return
	}
	assert g_esc.is_complete(st_e)
	if _ := feed_gbnf(&g_esc, 'a\tb\nc123') {
		assert false, 'negated class [^0-9]+ should reject digits'
	}

	// Error cases: missing root, undefined rule, unterminated string/class.
	if _ := grammar.parse_gbnf('foo ::= "a"') {
		assert false, 'missing root should error'
	}
	if _ := grammar.parse_gbnf('root ::= missing_rule') {
		assert false, 'undefined rule should error'
	}
	if _ := grammar.parse_gbnf('root ::= "unterminated') {
		assert false, 'unterminated string should error'
	}
	if _ := grammar.parse_gbnf('root ::= [a-z') {
		assert false, 'unterminated char class should error'
	}
}

fn test_skillcanon_strip_unique_items_and_canonicalize_tools() {
	raw_schema := '{"type":"object","uniqueItems":true,"properties":{"tags":{"type":"array","uniqueItems":true,"items":{"type":"string"}},"alpha":{"type":"integer"}},"required":["tags"]}'
	clean := parser.strip_unique_items_schema(raw_schema)
	assert !clean.contains('uniqueItems'), 'uniqueItems must be stripped: ${clean}'
	// Keys must be deterministically sorted (properties before required before type; alpha before tags).
	idx_props := clean.index('"properties"') or { -1 }
	idx_req := clean.index('"required"') or { -1 }
	idx_type := clean.index('"type":"object"') or { -1 }
	assert idx_props >= 0 && idx_req > idx_props && idx_type > idx_req
	idx_alpha := clean.index('"alpha"') or { -1 }
	idx_tags := clean.index('"tags"') or { -1 }
	assert idx_alpha >= 0 && idx_tags > idx_alpha

	// Non-JSON / empty inputs pass through unchanged.
	assert parser.strip_unique_items_schema('') == ''
	assert parser.strip_unique_items_schema('not json') == 'not json'

	// canonicalize_tools sorts deterministically by function.name and normalizes parameter schemas.
	tools := [
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'zeta_search'
				description: 'search'
				parameters:  '{"z":1,"uniqueItems":true,"a":2}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'alpha_calc'
				description: 'calc'
				parameters:  '{"properties":{"x":{"type":"array","uniqueItems":true}},"type":"object"}'
			}
		},
		tokenizer.ChatTool{
			function: tokenizer.ChatToolFunction{
				name:        'mid_fetch'
				description: 'fetch'
				parameters:  '{"b":true,"a":false}'
			}
		},
	]
	canon := parser.canonicalize_tools(tools)
	assert canon.len == 3
	assert canon[0].function.name == 'alpha_calc'
	assert canon[1].function.name == 'mid_fetch'
	assert canon[2].function.name == 'zeta_search'
	assert !canon[0].function.parameters.contains('uniqueItems')
	assert !canon[2].function.parameters.contains('uniqueItems')
	assert canon[1].function.parameters == '{"a":false,"b":true}'
	assert canon[2].function.parameters == '{"a":2,"z":1}'
}

fn test_planner_plan_host_memory() {
	// 50 GiB MemAvailable, 20 GiB Cached, 15 GiB PLE file -> 35 GiB effective (< 42 GiB -> offload).
	low_meminfo := 'MemTotal:       67108864 kB\nMemFree:        10485760 kB\nMemAvailable:   52428800 kB\nCached:         20971520 kB\nSwapCached:      1048576 kB\n'
	p_low := planner.plan_host_memory_from_meminfo(low_meminfo, 24.0, u64(15) * (u64(1) << 30))
	assert p_low.mem_available_gib > 49.9 && p_low.mem_available_gib < 50.1
	assert p_low.ple_cached_gib > 14.9 && p_low.ple_cached_gib < 15.1
	assert p_low.effective_avail_gib > 34.9 && p_low.effective_avail_gib < 35.1
	assert p_low.recommend_low_ram_offload == true
	assert p_low.recommended_prefill_rows == 4096

	// 96 GiB MemAvailable, 20 GiB Cached, 15 GiB PLE -> 81 GiB effective (>= 42 GiB -> no offload), 96 GiB VRAM -> 8192 rows.
	hi_meminfo := 'MemTotal:      134217728 kB\nMemAvailable:  100663296 kB\nCached:         20971520 kB\n'
	p_hi := planner.plan_host_memory_from_meminfo(hi_meminfo, 96.0, u64(15) * (u64(1) << 30))
	assert p_hi.effective_avail_gib > 80.9 && p_hi.effective_avail_gib < 81.1
	assert p_hi.recommend_low_ram_offload == false
	assert p_hi.recommended_prefill_rows == 8192

	// PLE file larger than Cached: ple_cached_gib is bounded by Cached.
	p_cap := planner.plan_host_memory_from_meminfo(hi_meminfo, 32.0, u64(40) * (u64(1) << 30))
	assert p_cap.ple_cached_gib > 19.9 && p_cap.ple_cached_gib < 20.1
	assert p_cap.recommended_prefill_rows == 4096

	// Live /proc/meminfo smoke check.
	p_live_32 := planner.plan_host_memory(32.0, u64(1) << 30)
	p_live_48 := planner.plan_host_memory(48.0, 0)
	assert p_live_32.recommended_prefill_rows == 4096
	assert p_live_48.recommended_prefill_rows == 8192
	assert p_live_32.effective_avail_gib <= p_live_32.mem_available_gib + 1e-6
}
