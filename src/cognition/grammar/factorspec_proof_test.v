// Scope: FactorSpec schema compilation and singleton fast-forward determinism.
// Targets: try_fast_forward_template with const, singleton enum, and equals_field constraints.
// Invariants: independent controllers produce byte-identical fast-forward JSON emissions.
module grammar

import cognition.dfa
import json2

fn test_factorspec_compile_and_singleton_fast_forward_determinism() {
	schema := '{
		"type": "json_schema",
		"json_schema": {
			"name": "order_receipt",
			"schema": {
				"type": "object",
				"properties": {
					"version": { "type": "string", "const": "v2" },
					"status": { "type": "string", "enum": ["confirmed"] },
					"order_id": { "type": "string" },
					"echo_id": { "type": "string", "x-equals-field": "order_id" }
				},
				"required": ["version", "status", "order_id", "echo_id"]
			}
		}
	}'

	rules := compile_factorspec_from_schema(schema)
	assert rules.len == 3

	mut has_const := false
	mut has_singleton := false
	mut has_equals := false
	for r in rules {
		if r.target_field == 'version' && r.kind == .const_val && r.literal == '"v2"' {
			has_const = true
		} else if r.target_field == 'status' && r.kind == .singleton_enum
			&& r.literal == '"confirmed"' {
			has_singleton = true
		} else if r.target_field == 'echo_id' && r.kind == .equals_field
			&& r.source_field == 'order_id' {
			has_equals = true
		}
	}
	assert has_const
	assert has_singleton
	assert has_equals

	// Run two independent controllers through try_fast_forward_template to prove
	// byte-identical singleton fast-forward determinism.
	mut outputs := []string{cap: 2}
	for _ in 0 .. 2 {
		mut ctrl := new_dynamic_template_controller(parse_tools_to_templates(schema))
		ctrl.attach_relational_constraints(rules)
		assert ctrl.activate('order_receipt')
		mut fsm := dfa.new_json_grammar_fsm()

		// Opening fast-forward deterministically emits const + singleton_enum and opens order_id.
		c1 := try_fast_forward_template(mut ctrl, mut fsm)
		assert c1 == '{"version":"v2","status":"confirmed","order_id":"'
		assert ctrl.awaiting_value

		// Model emits dynamic order_id value.
		ctrl.advance_after_model_token('ORD-42"')
		fsm.feed_str('ORD-42"')

		// Relational equals_field deterministically drafts echo_id and closes the JSON object.
		c2 := try_fast_forward_template(mut ctrl, mut fsm)
		assert c2 == ',"echo_id":"ORD-42"}'
		assert ctrl.complete
		assert !ctrl.active
		assert ctrl.factorspec.drafted_chunks > 0
		assert ctrl.factorspec.drafted_bytes > 0

		outputs << (c1 + 'ORD-42"' + c2)
	}

	assert outputs[0] == outputs[1]
	parsed := (json2.decode[json2.Any](outputs[0]) or {
		assert false, 'invalid JSON output: ${outputs[0]}'
		return
	}).as_map()
	assert parsed['version']!.str() == 'v2'
	assert parsed['status']!.str() == 'confirmed'
	assert parsed['order_id']!.str() == 'ORD-42'
	assert parsed['echo_id']!.str() == 'ORD-42'
}

fn test_factorspec_drafted_bytes_cap_halts_field_and_mid_field_drafts() {
	mut d := new_factorspec_drafter([
		RelationalConstraint{
			target_field: 'version'
			kind:         .const_val
			literal:      '"v2"'
		},
		RelationalConstraint{
			target_field: 'created'
			kind:         .date_sep
			literal:      '-'
		},
	])
	d.drafted_bytes = max_factorspec_drafted_bytes - 1
	assert d.draft_for_field('version', 'string') == '"v2"'
	assert d.draft_mid_field('created', '2026') == '-'

	// Exact cap halts both draft_for_field and draft_mid_field (kills >= -> > and || -> &&).
	d.drafted_bytes = max_factorspec_drafted_bytes
	assert d.draft_for_field('version', 'string') == ''
	assert d.draft_mid_field('created', '2026') == ''

	// Empty field_name must short-circuit even with a matching '' rule (kills line 99 & 153 || -> &&).
	empty_target := new_factorspec_drafter([
		RelationalConstraint{
			target_field: ''
			kind:         .const_val
			literal:      '"bad"'
		},
		RelationalConstraint{
			target_field: ''
			kind:         .date_sep
			literal:      '-'
		},
	])
	assert empty_target.draft_for_field('', 'string') == ''
	assert empty_target.draft_mid_field('', '2026') == ''
}
