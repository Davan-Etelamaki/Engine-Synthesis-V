// Test: Dedicated boundary and contract unit tests for src/server/image_agent_schemas.v.
// Scope: Canonical op/preprocessor schema builders, tool schema JSON web toggles,
//        dimension capping, diffusion model resolution, distilled steps/CFG clamping, and LoRA bounds.
module integration

import diffusion.core
import diffusion.engine
import diffusion.imaging
import diffusion.preproc
import math
import x.json2
import server.image_agent
import server.image_routes

fn test_canonical_agent_op_and_tool_schemas() {
	all_ops := image_agent.canonical_agent_op_names(false)
	sel_ops := image_agent.canonical_agent_op_names(true)
	client_ops := image_agent.canonical_agent_client_op_names()
	assert all_ops.len > sel_ops.len
	assert sel_ops.len > 0
	assert client_ops.len > 0
	for op in sel_ops {
		assert op.starts_with('sel.') || op.starts_with('mask.')
		assert op in all_ops
	}
	assert 'mask.geodesic_feather' in sel_ops
	for op in client_ops {
		assert op !in all_ops
	}

	assert (json2.decode[json2.Any](image_agent.canonical_agent_op_enum_json(false)) or { panic(err) }).as_array().len == all_ops.len
	assert (json2.decode[json2.Any](image_agent.canonical_agent_op_enum_json(true)) or { panic(err) }).as_array().len == sel_ops.len
	assert (json2.decode[json2.Any](image_agent.canonical_agent_client_op_enum_json()) or { panic(err) }).as_array().len == client_ops.len
	pre_arr := (json2.decode[json2.Any](image_agent.canonical_agent_preprocessor_enum_json()) or { panic(err) }).as_array()
	assert pre_arr.len == preproc.all_preprocessors().filter(it.name != 'none').len
	for item in pre_arr {
		assert item.str() != 'none'
	}

	all_ref := image_agent.canonical_agent_op_reference_text(false)
	sel_ref := image_agent.canonical_agent_op_reference_text(true)
	assert all_ref.len > sel_ref.len && sel_ref.len > 0
	assert all_ref.contains('modes=') && all_ref.contains('params=')
	assert !all_ref.contains('modes=)') && !all_ref.contains('modes=;')
	assert !all_ref.contains('params=)') && !all_ref.contains('()')
	assert !sel_ref.contains('tone.hsl')

	s00 := image_agent.image_agent_tool_schemas_json_ex(false, false)
	s10 := image_agent.image_agent_tool_schemas_json_ex(true, false)
	s01 := image_agent.image_agent_tool_schemas_json_ex(false, true)
	s11 := image_agent.image_agent_tool_schemas_json_ex(true, true)
	n00 := (json2.decode[json2.Any](s00) or { panic(err) }).as_array().len
	n10 := (json2.decode[json2.Any](s10) or { panic(err) }).as_array().len
	n01 := (json2.decode[json2.Any](s01) or { panic(err) }).as_array().len
	n11 := (json2.decode[json2.Any](s11) or { panic(err) }).as_array().len
	assert n10 == n00 + 1 && n01 == n00 + 1 && n11 == n00 + 2
	assert !s00.contains('"web_search"') && !s00.contains('"web_fetch"')
	assert s10.contains('"web_search"') && !s10.contains('"web_fetch"')
	assert !s01.contains('"web_search"') && s01.contains('"web_fetch"')
	assert s11.contains('"web_search"') && s11.contains('"web_fetch"')
	// Verify schema parity additions: grain_seed minimum, color description, control_studio docs,
	// run_layer_ops extra props, and run_diffusion_edit extended controls.
	assert s00.contains('"grain_seed":{"type":"integer","minimum":0}')
	assert image_agent.image_agent_op_item_extra_props_json().contains('[r,g,b,a]')
	assert !s00.contains('bg_mode') && !s00.contains('open_export={format,quality}')
	for k in ['"on":', '"source":', '"feather":', '"invert":', '"with":', '"ref":',
		'"controlnets":', '"sampler":', '"scheduler":', '"clip_skip":', '"inpaint_full_res":',
		'"inpaint_fill":', '"mask_feather":', '"invert_mask":', '"nag_scale":'] {
		assert s00.contains(k), 'tool schema missing ${k}'
	}
}

fn test_resolve_agent_edit_dims_capped_boundaries() {
	// Default cap (1536) when max_side <= 0.
	dw0, dh0 := image_agent.resolve_agent_edit_dims_capped(3072, 1536, 'sdxl', 0)
	assert dw0 == 1536 && dh0 == 768
	dwn, dhn := image_agent.resolve_agent_edit_dims_capped(3072, 1536, 'sdxl', -10)
	assert dwn == 1536 && dhn == 768

	// Exact cap equality (longest == cap) and portrait vs landscape longest selection.
	ew, eh := image_agent.resolve_agent_edit_dims_capped(1024, 512, 'sd15', 1024)
	assert ew == 1024 && eh == 512
	pw, ph := image_agent.resolve_agent_edit_dims_capped(512, 2048, 'sd15', 1024)
	assert pw == 256 && ph == 1024
	sqw, sqh := image_agent.resolve_agent_edit_dims_capped(1024, 1024, 'sd15', 1024)
	assert sqw == 1024 && sqh == 1024

	// Cap below or equal to arch stride floors at stride (64 for sdxl, 16 for dit).
	cw1, ch1 := image_agent.resolve_agent_edit_dims_capped(512, 512, 'sdxl', 64)
	assert cw1 == 64 && ch1 == 64
	cw2, ch2 := image_agent.resolve_agent_edit_dims_capped(512, 512, 'sdxl', 32)
	assert cw2 == 64 && ch2 == 64
	cw3, ch3 := image_agent.resolve_agent_edit_dims_capped(512, 512, 'sd35', 100)
	assert cw3 == 96 && ch3 == 96
	cw4, ch4 := image_agent.resolve_agent_edit_dims_capped(500, 300, 'flux', 2048)
	assert cw4 % 16 == 0 && ch4 % 16 == 0 && cw4 == 496 && ch4 == 304
	cw5, ch5 := image_agent.resolve_agent_edit_dims_capped(500, 300, 'qwen_image_21', 2048)
	assert cw5 == 496 && ch5 == 304
	cw6, ch6 := image_agent.resolve_agent_edit_dims_capped(500, 300, 'unknown_arch', 2048)
	assert cw6 % 64 == 0 && ch6 % 64 == 0

	// Non-positive input dimensions bypass aspect scaling and snap cleanly.
	zw, zh := image_agent.resolve_agent_edit_dims_capped(0, 512, 'sdxl', 1024)
	assert zw == 64 && zh == 512
}

fn test_resolve_agent_diffusion_model_boundaries() {
	assert image_agent.normalize_diffusion_model_key('  Foo.SAFETENSORS ') == 'foo'
	assert image_agent.normalize_diffusion_model_key('  Bar_Model ') == 'bar_model'

	mut empty_eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	if _, _ := image_agent.resolve_agent_diffusion_model('', '', &empty_eng) {
		assert false
	} else {
		assert err.msg() == 'no diffusion model is currently loaded.'
	}
	if _, _ := image_agent.resolve_agent_diffusion_model('', 'stale_sess', &empty_eng) {
		assert false
	} else {
		assert err.msg() == 'session active model "stale_sess" is not loaded/available and no diffusion model is currently loaded.'
	}
	if _, _ := image_agent.resolve_agent_diffusion_model('missing_req', '', &empty_eng) {
		assert false
	} else {
		assert err.msg() == 'requested model "missing_req" is not loaded/available and no diffusion model is currently loaded.'
	}

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	canonical := 'UnitTest_XL_Model.safetensors'
	dummy_gen := fn (plan core.WorkflowPlan, seed i64, init_img ?core.DecodedPixels, mask_img ?core.DecodedPixels, refs []core.EncodedImage, strength f32, idx int) !core.EncodedImage {
		return imaging.encode_image([]u8{len: 64 * 64 * 4, init: 255}, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend(canonical, engine.RegisteredBackend{
		arch:        .sdxl
		name:        canonical
		generate_fn: dummy_gen
	}) or { panic(err) }
	_ = eng.load_model(canonical) or { panic(err) }

	m1, a1 := image_agent.resolve_agent_diffusion_model(canonical, '', &eng) or { panic(err) }
	assert m1 == canonical && a1 == 'sdxl'
	m2, a2 := image_agent.resolve_agent_diffusion_model('unittest_xl_model', '', &eng) or { panic(err) }
	assert m2 == canonical && a2 == 'sdxl'
	m3, a3 := image_agent.resolve_agent_diffusion_model('', canonical, &eng) or { panic(err) }
	assert m3 == canonical && a3 == 'sdxl'
	m4, a4 := image_agent.resolve_agent_diffusion_model('', 'unittest_xl_model', &eng) or { panic(err) }
	assert m4 == canonical && a4 == 'sdxl'
	m5, a5 := image_agent.resolve_agent_diffusion_model('', 'stale_unknown', &eng) or { panic(err) }
	assert m5 == canonical && a5 == 'sdxl'
	m6, a6 := image_agent.resolve_agent_diffusion_model('', '', &eng) or { panic(err) }
	assert m6 == canonical && a6 == 'sdxl'
	if _, _ := image_agent.resolve_agent_diffusion_model('not_loaded', '', &eng) {
		assert false
	} else {
		assert err.msg().contains('not_loaded') && err.msg().contains(canonical)
	}
	// Empty normalized key ('.safetensors') must not be indexed in norm_avail.
	eng.register_backend('.safetensors', engine.RegisteredBackend{
		arch:        .sdxl
		name:        '.safetensors'
		generate_fn: dummy_gen
	}) or { panic(err) }
	if _, _ := image_agent.resolve_agent_diffusion_model('.SAFETENSORS', '', &eng) {
		assert false, 'empty normalized key must not match via norm_avail'
	}
}

fn test_resolve_agent_edit_steps_cfg_boundaries() {
	base_defs := image_routes.ImagePresetDefaults{
		steps:        20
		cfg_scale:    7.0
		is_distilled: false
	}
	s_lo, c_lo, cl_lo := image_agent.resolve_agent_edit_steps_cfg({
		'steps':     json2.Any(1)
		'cfg_scale': json2.Any(0.0)
	}, &base_defs)
	assert s_lo == 1 && c_lo == f32(0.0) && !cl_lo
	s_hi, c_hi, cl_hi := image_agent.resolve_agent_edit_steps_cfg({
		'steps':     json2.Any(100)
		'cfg_scale': json2.Any(30.0)
	}, &base_defs)
	assert s_hi == 100 && c_hi == f32(30.0) && !cl_hi

	s_z, c_neg, cl_out1 := image_agent.resolve_agent_edit_steps_cfg({
		'steps':     json2.Any(0)
		'cfg_scale': json2.Any(-0.1)
	}, &base_defs)
	assert s_z == 20 && c_neg == f32(7.0) && cl_out1
	s_ov, c_ov, cl_out2 := image_agent.resolve_agent_edit_steps_cfg({
		'steps':     json2.Any(101)
		'cfg_scale': json2.Any(30.1)
	}, &base_defs)
	assert s_ov == 20 && c_ov == f32(7.0) && cl_out2
	_, c_nan, cl_nan := image_agent.resolve_agent_edit_steps_cfg({ 'cfg_scale': json2.Any(math.nan()) }, &base_defs)
	assert c_nan == f32(7.0) && cl_nan
	_, c_inf, cl_inf := image_agent.resolve_agent_edit_steps_cfg({ 'cfg_scale': json2.Any(math.inf(1)) }, &base_defs)
	assert c_inf == f32(7.0) && cl_inf
	s_null, c_null, cl_null := image_agent.resolve_agent_edit_steps_cfg({
		'steps':     json2.Any(json2.Null{})
		'cfg_scale': json2.Any(json2.Null{})
	}, &base_defs)
	assert s_null == 20 && c_null == f32(7.0) && !cl_null

	d1 := image_routes.ImagePresetDefaults{ steps: 8, cfg_scale: 2.5, is_distilled: true }
	ds1, dc1, dcl1 := image_agent.resolve_agent_edit_steps_cfg({ 'steps': json2.Any(12), 'cfg_scale': json2.Any(3.5) }, &d1)
	assert ds1 == 12 && dc1 == f32(3.5) && !dcl1
	ds2, dc2, dcl2 := image_agent.resolve_agent_edit_steps_cfg({ 'steps': json2.Any(13), 'cfg_scale': json2.Any(3.6) }, &d1)
	assert ds2 == 12 && dc2 == f32(3.5) && dcl2

	d2 := image_routes.ImagePresetDefaults{ steps: 10, cfg_scale: 3.0, is_distilled: true }
	ds3, dc3, dcl3 := image_agent.resolve_agent_edit_steps_cfg({ 'steps': json2.Any(10), 'cfg_scale': json2.Any(4.5) }, &d2)
	assert ds3 == 10 && dc3 == f32(4.5) && !dcl3
	ds4, dc4, dcl4 := image_agent.resolve_agent_edit_steps_cfg({ 'steps': json2.Any(11), 'cfg_scale': json2.Any(4.6) }, &d2)
	assert ds4 == 10 && dc4 == f32(4.5) && dcl4
}

fn test_parse_agent_diffusion_loras_boundaries() {
	empty1 := image_agent.parse_agent_diffusion_loras(map[string]json2.Any{}) or { panic(err) }
	assert empty1.len == 0
	empty2 := image_agent.parse_agent_diffusion_loras({
		'loras': json2.Any(json2.Null{})
	}) or { panic(err) }
	assert empty2.len == 0

	// Exact inclusive bounds: weight/text_weight in [-2, 2], start_step/end_step in [0, 1], start == end.
	valid := image_agent.parse_agent_diffusion_loras({
		'loras': json2.Any([
			json2.Any({
				'name':        json2.Any('  style_a  ')
				'weight':      json2.Any(-2.0)
				'text_weight': json2.Any(2.0)
				'start_step':  json2.Any(0.0)
				'end_step':    json2.Any(0.0)
			}),
			json2.Any({
				'name':        json2.Any('style_b')
				'weight':      json2.Any(2.0)
				'text_weight': json2.Any(-2.0)
				'start_step':  json2.Any(1.0)
				'end_step':    json2.Any(1.0)
			}),
		])
	}) or { panic(err) }
	assert valid.len == 2 && valid[0].name == 'style_a' && valid[1].name == 'style_b'

	bad_cases := [
		{ 'name': json2.Any('   ') },
		{ 'name': json2.Any('a'), 'weight': json2.Any(-2.1) },
		{ 'name': json2.Any('a'), 'weight': json2.Any(2.1) },
		{ 'name': json2.Any('a'), 'text_weight': json2.Any(-2.1) },
		{ 'name': json2.Any('a'), 'text_weight': json2.Any(2.1) },
		{ 'name': json2.Any('a'), 'start_step': json2.Any(-0.1), 'end_step': json2.Any(1.0) },
		{ 'name': json2.Any('a'), 'start_step': json2.Any(1.1), 'end_step': json2.Any(1.0) },
		{ 'name': json2.Any('a'), 'start_step': json2.Any(0.0), 'end_step': json2.Any(-0.1) },
		{ 'name': json2.Any('a'), 'start_step': json2.Any(0.0), 'end_step': json2.Any(1.1) },
		{ 'name': json2.Any('a'), 'start_step': json2.Any(0.6), 'end_step': json2.Any(0.5) },
	]
	for bc in bad_cases {
		if _ := image_agent.parse_agent_diffusion_loras({
			'loras': json2.Any([json2.Any(bc)])
		}) {
			assert false, 'expected error for invalid lora case ${bc}'
		}
	}
}
