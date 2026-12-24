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

fn test_new_and_updated_canonical_op_schemas() {
	mut by_op := map[string]ImageOpSchemaSpec{}
	for spec in canonical_image_op_schemas() {
		by_op[spec.op] = spec
	}
	for req_op in ['clean.kuwahara', 'clean.median', 'clean.morph', 'clean.freq_heal',
		'clean.preview_png', 'mask.geodesic_feather', 'xform.layout_crop'] {
		assert req_op in by_op, 'missing canonical op: ${req_op}'
		assert by_op[req_op].server_exec, '${req_op} must have server_exec=true'
		assert is_canonical_server_op(req_op)
	}
	assert 'erode' in by_op['clean.morph'].modes
	assert 'dilate' in by_op['clean.morph'].modes
	assert 'sigma' in by_op['clean.morph'].numeric_params
	assert 'blur_radius' in by_op['clean.freq_heal'].numeric_params
	assert 'edge_weight' in by_op['mask.geodesic_feather'].numeric_params
	assert 'margin' in by_op['xform.layout_crop'].numeric_params

	// Updated modes and params on existing ops
	for m in ['guided', 'grabcut', 'geodesic'] {
		assert m in by_op['comp.refine_mask'].modes
	}
	for p in ['iters', 'expand_px', 'feather_px', 'edge_weight'] {
		assert p in by_op['comp.refine_mask'].numeric_params
	}
	for m in ['foreground', 'grabcut', 'sky'] {
		assert m in by_op['sel.subject'].modes
	}
	for p in ['x1', 'y1', 'x2', 'y2'] {
		assert p in by_op['sel.shape'].numeric_params
	}
	for m in ['normal', 'freq_sep', 'frequency'] {
		assert m in by_op['draw.heal'].modes
	}
	for p in ['freq_sep', 'dst_x', 'dst_y', 'blur_radius'] {
		assert p in by_op['draw.heal'].numeric_params
	}
	for p in ['normalized', 'pixel', 'pixels'] {
		assert p in by_op['xform.crop'].numeric_params
	}
	assert 'index' in by_op['stack.reorder'].numeric_params
	assert 'direction' in by_op['stack.reorder'].top_level_fields
}
