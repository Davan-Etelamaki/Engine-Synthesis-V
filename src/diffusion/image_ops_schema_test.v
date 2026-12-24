// Scope: Direct unit and mutation-killing tests for src/diffusion/image_ops_schema.v.
// Targets: canonical_image_op_schemas, is_canonical_server_op, is_canonical_editor_op, and stack.align spec.
// Invariants: unique non-empty op definitions, exact case-insensitive lookup, and fail-closed empty/unknown rejection.
module diffusion

fn test_canonical_image_op_schemas_integrity_and_stack_align() {
	schemas := canonical_image_op_schemas()
	assert schemas.len >= 50
	mut seen := map[string]bool{}
	mut found_align := false
	mut server_count := 0
	mut client_count := 0
	for spec in schemas {
		assert spec.op.len > 0
		assert spec.family.len > 0
		assert spec.summary.len > 0
		assert spec.server_exec || spec.client_only
		assert spec.op !in seen, 'duplicate op: ${spec.op}'
		seen[spec.op] = true
		if spec.server_exec {
			server_count++
		}
		if spec.client_only {
			client_count++
		}
		if spec.op == 'stack.align' {
			found_align = true
			assert spec.family == 'stack'
			assert !spec.server_exec
			assert spec.client_only
			assert spec.numeric_params == ['margin']
			assert spec.top_level_fields == ['target', 'h', 'v', 'margin']
		}
	}
	assert found_align
	assert server_count > 0 && client_count > 0
}

fn test_is_canonical_server_op_lookup_and_rejection() {
	assert !is_canonical_server_op('')
	assert !is_canonical_server_op('   ')
	assert !is_canonical_server_op('nonexistent.op')
	assert !is_canonical_server_op('stack.align')
	assert !is_canonical_server_op('stack.create')
	assert is_canonical_server_op('tone.hsl')
	assert is_canonical_server_op('  TONE.HSL  ')
	assert is_canonical_server_op('sel.modify')
}

fn test_is_canonical_editor_op_lookup_and_rejection() {
	assert !is_canonical_editor_op('')
	assert !is_canonical_editor_op(' \t ')
	assert !is_canonical_editor_op('nonexistent.op')
	assert is_canonical_editor_op('tone.hsl')
	assert is_canonical_editor_op('stack.align')
	assert is_canonical_editor_op('  STACK.ALIGN  ')
	assert is_canonical_editor_op('stack.create')
}
