module cognition

// Proof: XGrammar TagDispatcher keeps <think>...</think> unconstrained
// (in_suppressed == true) and immediately fires .activate_gbnf upon seeing
// <tool_call>, capturing any post-tag JSON tail for grammar state advancement.
fn test_proof_tag_dispatcher_think_unconstrained_tool_masked() {
	mut td := new_default_tag_dispatcher()
	td.add_rule(TagDispatchRule{
		open_tag:  '<tool_call>'
		close_tag: '</tool_call>'
		action:    .activate_gbnf
	})
	td.set_suppressed(true, '</think>')

	// Inside <think>: <tool_call> must NOT trigger grammar masking.
	ev1 := td.feed('considering <tool_call> inside think', map[string]ResponseTemplate{})
	assert !ev1.matched
	assert td.in_suppressed

	// Closing </think> clears suppression.
	ev2 := td.feed(' done</think>Now calling: ', map[string]ResponseTemplate{})
	assert !ev2.matched
	assert !td.in_suppressed

	// Opening <tool_call> triggers .activate_gbnf and preserves trailing JSON prefix.
	ev3 := td.feed('<tool_call>{"name":', map[string]ResponseTemplate{})
	assert ev3.matched
	assert ev3.action == .activate_gbnf
	assert ev3.target_name == '</tool_call>'
	assert ev3.tail == '{"name":'
}

// Proof: CrossGrammarMaskCache.put_verified / get_verified isolate entries by exact
// source identity, count collisions on mismatch, clone slices, and evict both maps.
fn test_xgrammar_cache_get_put_verified_collision_and_eviction() {
	mut c := new_cross_grammar_mask_cache(2)
	assert c.get_verified('missing', 'src-a') == none
	h0, m0 := c.stats()
	assert h0 == 0 && m0 == 1

	// Empty key is ignored cleanly.
	c.put_verified('', 'src-empty', [u32(1)])
	assert c.entries.len == 0

	mut src_words := [u32(0b1010), u32(0b0101)]
	c.put_verified('k1', 'schema-A', src_words)
	// Mutating caller slice must not mutate cached copy.
	src_words[0] = 0
	got_ok := c.get_verified('k1', 'schema-A') or {
		assert false, 'expected verified cache hit'
		return
	}
	assert got_ok == [u32(0b1010), u32(0b0101)]
	h1, m1 := c.stats()
	assert h1 == 1 && m1 == 1

	// Mismatched source_eq must miss and increment collisions.
	assert c.get_verified('k1', 'schema-B') == none
	assert c.collisions == 1
	_, m2 := c.stats()
	assert m2 == 2

	// LRU eviction with cap=2: k2 then k3 evicts k1 from both maps (k1 touched above? no, k2 inserted, k3 inserted -> k1 oldest).
	c.put_verified('k2', 'schema-2', [u32(2)])
	c.put_verified('k3', 'schema-3', [u32(3)])
	assert c.entries.len == 2
	assert c.get_verified('k1', 'schema-A') == none
	assert 'k1' !in c.entry_sources
	assert (c.get_verified('k2', 'schema-2') or { []u32{} }) == [u32(2)]
	assert (c.get_verified('k3', 'schema-3') or { []u32{} }) == [u32(3)]
}

fn test_tag_dispatcher_suppresses_triggers_inside_code_fences() {
	mut td := new_default_tag_dispatcher()
	td.add_rule(TagDispatchRule{
		open_tag:  '<tool_call>'
		close_tag: '</tool_call>'
		action:    .activate_gbnf
	})

	// Opening markdown fence suppresses tag dispatch across chunks until closing fence.
	ev_open := td.feed('Example:\n```xml\n', map[string]ResponseTemplate{})
	assert !ev_open.matched
	assert td.fence_tracker.in_code_block
	ev_inside := td.feed('<tool_call>{"name":"fake"}</tool_call>\n', map[string]ResponseTemplate{})
	assert !ev_inside.matched
	ev_close := td.feed('```\n', map[string]ResponseTemplate{})
	assert !ev_close.matched
	assert !td.fence_tracker.in_code_block

	// Outside fence, tag dispatch fires normally again.
	ev_real := td.feed('<tool_call>{"name":"real"}', map[string]ResponseTemplate{})
	assert ev_real.matched
	assert ev_real.action == .activate_gbnf
}
