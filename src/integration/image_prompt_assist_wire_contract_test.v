// Cross-surface wire-contract tests coupling real server prompt-assist JSON output
// to web/admin.js and web/admin.html on disk. Proves adjust delta keys/polarity,
// cutout_bg typing, mask invert parity, vector text coords, SVG sanitizer parity
// (safe xmlns + local url(#id) vs forbidden tokens), skip_diffusion, region pruning,
// model stride defaults, active_model hydration, UI IDs, and truncated JSON repair.
module integration

import diffusion.ops
import json2
import os
import server.image_routes
import server.infra
import server.prompt_assist

fn wire_format_prompt_assist_response_ex(action string, raw_content string, fallback_prompt string, fallback_neg string, ctx prompt_assist.PromptAssistModelContext, rev prompt_assist.PromptAssistReviewCtx) string {
	_, out := prompt_assist.format_prompt_assist_response_typed(action, raw_content, fallback_prompt, fallback_neg, &ctx, &rev)
	return out
}

fn wc_repo_root() string {
	return os.dir(os.dir(os.dir(@FILE)))
}

fn wc_read_admin_html() string {
	mut parts := [os.read_file(os.join_path(wc_repo_root(), 'web', 'admin.html')) or {
		panic('failed to read web/admin.html: ${err}')
	}]
	mut partials := os.walk_ext(os.join_path(wc_repo_root(), 'web', 'admin', 'partials'), '.html')
	partials.sort()
	assert partials.len > 0, 'no admin html partials found under web/admin/partials'
	for p in partials {
		parts << os.read_file(p) or { panic('failed to read ${p}: ${err}') }
	}
	return parts.join('\n')
}

fn wc_read_admin_js() string {
	mut files := os.walk_ext(os.join_path(wc_repo_root(), 'web', 'admin', 'js'), '.js')
	files.sort()
	assert files.len > 0, 'no admin js modules found under web/admin/js'
	mut parts := []string{cap: files.len}
	for f in files {
		parts << os.read_file(f) or { panic('failed to read ${f}: ${err}') }
	}
	return parts.join('\n')
}

fn wc_extract_top_level_js_fn(src string, header string) string {
	start := if idx := src.index('export ' + header) {
		idx
	} else {
		src.index(header) or { panic('missing JS function header: ${header}') }
	}
	rest := src[start..]
	end_rel := rest.index('\n}') or { panic('missing closing brace for JS function: ${header}') }
	return rest[..end_rel + 2]
}

fn wc_parse_js_string_array(src string, decl string) []string {
	pos := if idx := src.index('export ' + decl) {
		idx + 'export '.len
	} else {
		src.index(decl) or { panic('missing JS array declaration: ${decl}') }
	}
	after := src[pos + decl.len..]
	open := after.index('[') or { panic('missing [ in ${decl}') }
	close := after[open..].index(']') or { panic('missing ] in ${decl}') }
	body := after[open + 1..open + close]
	mut out := []string{}
	mut i := 0
	for i < body.len {
		ch := body[i]
		if ch == `'` || ch == `"` {
			q := ch
			i++
			start := i
			for i < body.len && body[i] != q {
				if body[i] == `\\` && i + 1 < body.len {
					i++
				}
				i++
			}
			out << body[start..i]
		}
		i++
	}
	return out
}

fn wc_build_rich_plan_raw() string {
	safe_svg := '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><linearGradient id="g1"><stop offset="0%" stop-color="#fff"/></linearGradient></defs><rect width="100" height="100" fill="url(#g1)"/></svg>'
	bad_script_svg := '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
	bad_url_svg := '<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" fill="url(http://evil/x)"/></svg>'
	return '{' + '"edit_mode":"inpaint",' + '"skip_diffusion":true,' +
		'"prompt":"crisp editorial portrait with warm gold accent badge",' +
		'"regions":[{"label":"full_canvas","x1":0.0,"y1":0.0,"x2":1.0,"y2":1.0},{"label":"subject","x1":0.25,"y1":0.20,"x2":0.70,"y2":0.85}],' +
		'"mask_params":{"feather":20,"expand":6,"invert_mask":true,"inpaint_fill":"latent_noise","inpaint_full_res":false},' +
		'"mask_shapes":[{"type":"ellipse","cx":0.48,"cy":0.52,"rx":0.22,"ry":0.30}],' +
		'"composite_ops":[' +
		'{"kind":"adjustment","name":"tone_mix","adjust":{"brightness":0,"contrast":0,"saturation":0.25,"hue_deg":15,"exposure":0.25,"gamma":1.25,"blur_px":2.5,"grayscale":0.25,"invert_colors":0.25}},' +
		'{"kind":"adjustment","name":"tone_neutral","adjust":{"brightness":0,"contrast":0,"saturation":0,"hue_deg":0,"exposure":0,"gamma":1.0,"blur_px":0,"grayscale":0,"invert_colors":0}},' +
		'{"kind":"ref","name":"cutout_only","ref":"ref_1","cutout_bg":true,"dst_region":{"x1":0.1,"y1":0.1,"x2":0.4,"y2":0.5}},' +
		'{"kind":"ref","name":"masked_ref","ref":"ref_2","cutout_bg":true,"mask_shapes":[{"type":"rect","x1":0.1,"y1":0.1,"x2":0.9,"y2":0.9}]},' +
		'{"kind":"vector","name":"title_text","shapes":[{"type":"text","text":"EDITION","x1":0.12,"y1":0.34,"fill":"#ffffff","font_size":32,"font_family":"sans-serif"}]},' +
		'{"kind":"svg","name":"safe_badge","svg":${infra.jstr(safe_svg)}},' +
		'{"kind":"svg","name":"bad_script","svg":${infra.jstr(bad_script_svg)}},' +
		'{"kind":"svg","name":"bad_url","svg":${infra.jstr(bad_url_svg)}}' + '],' + '"notes":"wire contract"' +
		'}'
}

fn wc_emit_rich_server_plan() map[string]json2.Any {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	out := wire_format_prompt_assist_response_ex('plan_edit', wc_build_rich_plan_raw(), 'portrait', '',
		ctx, prompt_assist.PromptAssistReviewCtx{})
	m := (json2.decode[json2.Any](out) or { panic('server output invalid JSON: ${err}') }).as_map()
	assert (m['ok'] or { panic('missing ok') }).bool() == true
	return m
}

fn test_wire_contract_server_plan_output_and_defaults() {
	m := wc_emit_rich_server_plan()

	// 1. skip_diffusion preserved.
	assert (m['skip_diffusion'] or { panic('missing skip_diffusion') }).bool() == true

	// 2. Full-canvas [0,0,1,1] region pruned when paired with localized region.
	regions := (m['regions'] or { panic('missing regions') }).as_array()
	assert regions.len == 1, 'expected full-canvas region pruned, got ${regions.len}'
	assert (regions[0].as_map()['label'] or { panic('missing label') }).str() == 'subject'

	// 3. Top-level mask_shapes + mask_params.invert_mask preserved.
	assert (m['mask_shapes'] or { panic('missing mask_shapes') }).as_array().len == 1
	mp := (m['mask_params'] or { panic('missing mask_params') }).as_map()
	assert (mp['invert_mask'] or { panic('missing invert_mask') }).bool() == true

	// 4. Composite ops: 6 kept (tone_mix, tone_neutral, cutout_only, masked_ref, title_text, safe_badge);
	//    2 unsafe SVG layers dropped (bad_script, bad_url).
	comp_ops := (m['composite_ops'] or { panic('missing composite_ops') }).as_array()
	mut by_name := map[string]map[string]json2.Any{}
	for item in comp_ops {
		om := item.as_map()
		nm := (om['name'] or { panic('missing op name') }).str()
		by_name[nm] = om
	}
	assert 'tone_mix' in by_name
	assert 'tone_neutral' in by_name
	assert 'cutout_only' in by_name
	assert 'masked_ref' in by_name
	assert 'title_text' in by_name
	assert 'safe_badge' in by_name
	assert 'bad_script' !in by_name, 'unsafe <script> SVG must be dropped'
	assert 'bad_url' !in by_name, 'unsafe url(http://evil) SVG must be dropped'
	assert comp_ops.len == 6

	// 5. Neutral adjust is omitted; non-default adjust emits all 9 keys with neutral 0 and +0.25.
	assert 'adjust' !in by_name['tone_neutral']
	adj := (by_name['tone_mix']['adjust'] or { panic('missing adjust') }).as_map()
	expected_adj := ['brightness', 'contrast', 'saturation', 'hue_deg', 'exposure', 'gamma', 'blur_px',
		'grayscale', 'invert_colors']
	assert adj.len == expected_adj.len
	for k in expected_adj {
		assert k in adj, 'missing emitted adjust key ${k}'
	}
	assert (adj['brightness'] or { panic('missing') }).f64() == 0.0
	assert (adj['contrast'] or { panic('missing') }).f64() == 0.0
	assert (adj['saturation'] or { panic('missing') }).f64() == 0.25
	assert (adj['exposure'] or { panic('missing') }).f64() == 0.25
	assert (adj['grayscale'] or { panic('missing') }).f64() == 0.25
	assert (adj['invert_colors'] or { panic('missing') }).f64() == 0.25
	assert (adj['hue_deg'] or { panic('missing') }).f64() == 15.0
	assert (adj['gamma'] or { panic('missing') }).f64() == 1.25
	assert (adj['blur_px'] or { panic('missing') }).f64() == 2.5

	// 6. cutout_bg ref op (no mask_shapes) + mask_shapes ref op.
	assert (by_name['cutout_only']['cutout_bg'] or { panic('missing cutout_bg') }).bool() == true
	assert 'mask_shapes' !in by_name['cutout_only']
	assert (by_name['masked_ref']['cutout_bg'] or { panic('missing cutout_bg') }).bool() == true
	assert (by_name['masked_ref']['mask_shapes'] or { panic('missing mask_shapes') }).as_array().len == 1

	// 7. Vector text shape emits x1/y1.
	t_shapes := (by_name['title_text']['shapes'] or { panic('missing shapes') }).as_array()
	assert t_shapes.len == 1
	t0 := t_shapes[0].as_map()
	assert (t0['type'] or { panic('missing type') }).str() == 'text'
	assert (t0['x1'] or { panic('missing x1') }).f64() == 0.12
	assert (t0['y1'] or { panic('missing y1') }).f64() == 0.34

	// 8. Safe SVG retains xmlns and local url(#g1); svg_has_external_url discriminates cleanly.
	kept_svg := (by_name['safe_badge']['svg'] or { panic('missing svg') }).str()
	assert kept_svg.contains('xmlns="http://www.w3.org/2000/svg"')
	assert kept_svg.contains('url(#g1)')
	assert !prompt_assist.svg_has_external_url('fill="url(#g1)"')
	assert prompt_assist.svg_has_external_url('fill="url(http://evil/x)"')
	assert prompt_assist.svg_has_external_url('fill="url(https://evil/x)"')
	assert prompt_assist.svg_has_external_url('fill="url(data:image/svg+xml;base64,aa)"')

	// 9. Stride defaults match architecture family contracts.
	assert image_routes.recommended_image_defaults('AnalogMadness_v7-EXL3-5bit.safetensors', 'sd15').stride_px == 64
	assert image_routes.recommended_image_defaults('CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl').stride_px == 64
	assert image_routes.recommended_image_defaults('Qwen-Image-2.1-Turbo-EXL3-5bit.safetensors', 'qwen_image_21').stride_px == 16
}

fn test_wire_contract_server_keys_match_admin_js_and_html() {
	m := wc_emit_rich_server_plan()
	comp_ops := (m['composite_ops'] or { panic('missing composite_ops') }).as_array()
	mut adj := map[string]json2.Any{}
	mut saw_text_x1 := false
	for item in comp_ops {
		om := item.as_map()
		if (om['name'] or { json2.Any('') }).str() == 'tone_mix' {
			adj = (om['adjust'] or { panic('missing tone_mix.adjust') }).as_map()
		}
		if (om['name'] or { json2.Any('') }).str() == 'title_text' {
			s0 := (om['shapes'] or { panic('missing shapes') }).as_array()[0].as_map()
			saw_text_x1 = 'x1' in s0 && 'y1' in s0
		}
	}
	assert adj.len == 9
	assert saw_text_x1

	admin_js := wc_read_admin_js()
	admin_html := wc_read_admin_html()

	// 1. op.adjust reader & neutral-0 filter math (1 + delta) * 100, never 0% pitch black.
	read_cfg_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioReadLayerColorCfg(op)')
	assert read_cfg_fn.contains('op.adjust')
	filter_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioBuildColorFilter(colorCfg)')
	assert filter_fn.contains('(1 + delta) * 100')
	render_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioRenderLayerOpToCtx(')
	for k in adj.keys() {
		if k in ['exposure', 'gamma'] {
			assert render_fn.contains('col.${k}'), 'imgStudioRenderLayerOpToCtx must read col.${k}'
		} else {
			assert filter_fn.contains('colorCfg.${k}'), 'imgStudioBuildColorFilter must read colorCfg.${k}'
		}
	}

	// 2. cutout_bg: true -> imgStudioAutoCutoutBgCanvas with typeof string guard for mask color.
	assert render_fn.contains("typeof op.cutout_bg === 'string'")
	assert render_fn.contains('op.cutout_bg === true')
	assert render_fn.contains('imgStudioAutoCutoutBgCanvas(')

	// 3. Vector text x1/y1 read from sh.x1 / sh.y1.
	assert render_fn.contains('sh.x1')
	assert render_fn.contains('sh.y1')

	// 4. Top-level mask_shapes + invert_mask: true uses invert: false alongside #img_mask_invert_server.
	apply_plan_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioApplyEditPlan()')
	assert apply_plan_fn.contains('img_mask_invert_server')
	assert apply_plan_fn.contains('invert: false')

	// 5. skip_diffusion handled in imgStudioRunAutoAiEdit.
	auto_edit_fn := wc_extract_top_level_js_fn(admin_js, 'async function imgStudioRunAutoAiEdit()')
	assert auto_edit_fn.contains('r.skip_diffusion === true')

	// 6. active_model + loaded hydrated in imgStudioLoadCatalogs.
	load_cat_fn := wc_extract_top_level_js_fn(admin_js, 'async function imgStudioLoadCatalogs()')
	assert load_cat_fn.contains('imgStudioAssets.active_model')
	assert load_cat_fn.contains('.loaded')

	// 7. Required Image Studio UI element IDs exist in web/admin.html.
	for id in [
		'img_ai_edit_clear_btn',
		'img_ai_edit_restore_orig_btn',
		'img_drawer_layers',
		'img_layer_modal',
		'img_ref_preview_modal',
		'img_mask_invert_server',
	] {
		assert admin_html.contains('id="${id}"'), 'missing required HTML id="${id}" in web/admin.html'
	}
}

fn test_wire_contract_svg_forbidden_tokens_parity() {
	admin_js := wc_read_admin_js()
	client_tokens := wc_parse_js_string_array(admin_js, 'const IMG_STUDIO_SVG_FORBIDDEN_SUBSTRINGS =')
	required_tokens := [
		'<script',
		'<foreignobject',
		'<animate',
		'<set',
		'<image',
		'&#',
		'data:',
		'<?',
		'javascript:',
		'http://',
		'https://',
		'file://',
		'ftp://',
		'//',
		'@import',
		'expression(',
	]
	for tok in required_tokens {
		assert tok in client_tokens, 'client SVG forbidden list missing token: ${tok}'
		probe := '<svg xmlns="http://www.w3.org/2000/svg"><g>${tok}</g></svg>'
		if _ := prompt_assist.sanitize_prompt_assist_svg(probe) {
			assert false, 'server sanitize_prompt_assist_svg failed to reject forbidden token: ${tok}'
		}
	}

	// Both server and client allow xmlns="http://www.w3.org/2000/svg" and local url(#id).
	san_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioSanitizeSvg(rawSvg)')
	assert san_fn.contains("aName === 'xmlns' && aVal === 'http://www.w3.org/2000/svg'")
	assert san_fn.contains("!inner.startsWith('#')")
	safe_svg := '<svg xmlns="http://www.w3.org/2000/svg"><rect fill="url(#g1)"/></svg>'
	kept := prompt_assist.sanitize_prompt_assist_svg(safe_svg) or {
		panic('server must allow xmlns + local url(#g1): ${err}')
	}
	assert kept.contains('url(#g1)')
	if _ := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg"><rect fill="url(http://evil)"/></svg>') {
		assert false, 'server must reject external url(http://evil)'
	}
}

fn test_wire_contract_truncated_llm_json_repair() {
	truncated_tails := [
		'{"edit_mode":"inpaint","prompt":"warm sunlit jacket portrait","regions":[{"label":"jacket","x1":0.2,"y1":0.3,"x2": 0.',
		'{"edit_mode":"inpaint","prompt":"warm sunlit jacket portrait","regions":[{"label":"jacket","x1":0.2,"y1',
		'{"edit_mode":"inpaint","prompt":"warm sunlit jacket portrait","composite_ops":[{"ref":"ref_1"}, "',
	]
	for raw in truncated_tails {
		repaired := prompt_assist.repair_truncated_llm_json_object(raw) or {
			panic('expected truncated JSON recovery for: ${raw}')
		}
		m := (json2.decode[json2.Any](repaired) or { panic('repaired JSON invalid: ${err}') }).as_map()
		assert (m['prompt'] or { panic('missing prompt') }).str() == 'warm sunlit jacket portrait'
	}
	assert prompt_assist.repair_truncated_llm_json_object('not json garbage {{{') == none
	assert prompt_assist.repair_truncated_llm_json_object('{"prompt":"already balanced"}') == none
	assert prompt_assist.repair_truncated_llm_json_object('{"notes":"missing plan content') == none
}

fn test_wire_contract_editor_ops_rules_no_stale_tokens() {
	rules := prompt_assist.prompt_assist_editor_ops_rules()
	assert rules.len > 0
	stale_tokens := [
		'from_color',
		'to_color',
		'from_x',
		'from_y',
		'color_a',
		'color_b',
		'levels_count',
		'stroke_width',
		'block_size',
		'tone.shadows_highlights',
		'fx.unsharp_mask',
		'sel.cutout',
	]
	for tok in stale_tokens {
		hit := rules.contains('${tok},') || rules.contains('${tok}}') || rules.contains('${tok})')
			|| rules.contains('${tok}:') || rules.contains('${tok} ')
		assert !hit, 'prompt_assist_editor_ops_rules() contains stale/nonexistent token: ${tok}'
	}
	for spec in ops.canonical_image_op_schemas() {
		assert rules.contains(spec.op), 'prompt_assist_editor_ops_rules() missing canonical op: ${spec.op}'
	}
	// Reject > 1.0 pixel coordinates in parse_prompt_assist_regions (object and array forms).
	assert prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[{"label":"px","x1":0,"y1":0,"x2":512,"y2":512}]') or {
		panic(err)
	}).len == 0
	assert prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[10,20,300,400]') or { panic(err) }).len == 0
	assert prompt_assist.parse_prompt_assist_regions(json2.decode[json2.Any]('[{"label":"ov","x1":0.1,"y1":0.2,"x2":0.8,"y2":1.3}]') or {
		panic(err)
	}).len == 0
	// mask_shapes gating matches regions when ctx.has_mask && sel.* editor_ops.
	ctx_masked := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors',
		'sdxl', true, [], [])
	ms_with_sel := wire_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"change sky","editor_ops":[{"op":"sel.subject"}],"mask_shapes":[{"type":"rect","x1":0.1,"y1":0.1,"x2":0.5,"y2":0.5}]}',
		'change sky', '', ctx_masked, prompt_assist.PromptAssistReviewCtx{})
	ms_obj := (json2.decode[json2.Any](ms_with_sel) or { panic(err) }).as_map()
	assert (ms_obj['mask_shapes'] or { panic('missing') }).as_array().len == 1
}

fn test_wire_contract_layer_stack_normalizes_pixel_selection_bbox() {
	raw := json2.decode[json2.Any]('{"canvas":{"w":512,"h":512,"turn":1},"selection":{"active":true,"coverage":0.125,"bbox":[64,128,128,256]},"layers":[{"id":"L0","kind":"image","name":"base","vis":true,"opac":1.0,"blend":"normal"}]}') or {
		panic('invalid layer stack json: ${err}')
	}
	out := prompt_assist.parse_prompt_assist_layer_stack(raw)
	assert out.contains('Canvas: 512x512'), 'missing canvas header in: ${out}'
	assert out.contains('bbox=['), 'missing selection bbox in: ${out}'
	assert !out.contains('bbox=[1.00,1.00,1.00,1.00]'), 'pixel selection.bbox must be normalized, not clamped to [1.00,1.00,1.00,1.00]: ${out}'
	bb_idx := out.index('bbox=[') or { panic('missing bbox=[') }
	rest := out[bb_idx + 6..]
	close_idx := rest.index(']') or { panic('missing closing ] for bbox') }
	parts := rest[..close_idx].split(',')
	assert parts.len == 4, 'expected 4 bbox coordinates, got ${parts.len}: ${out}'
	x1 := parts[0].f64()
	y1 := parts[1].f64()
	x2 := parts[2].f64()
	y2 := parts[3].f64()
	assert x1 == 0.13 && y1 == 0.25 && x2 == 0.38 && y2 == 0.75, 'expected normalized [x1,y1,x2,y2] = [0.13,0.25,0.38,0.75], got [${parts.join(',')}] (${out})'
}

fn test_wire_contract_normalize_plan_edit_composite_with_editor_ops() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	norm := prompt_assist.normalize_plan_edit(&prompt_assist.PlanEditRawInput{
		raw_edit_mode:     'composite'
		has_editor_ops:    true
		has_composite_ops: false
	}, &ctx)
	assert norm.edit_mode == 'composite', 'expected edit_mode=composite when has_editor_ops=true, got ${norm.edit_mode}'
}

fn test_wire_contract_normalize_plan_edit_sel_editor_ops_inpaint_and_invert() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	norm := prompt_assist.normalize_plan_edit(&prompt_assist.PlanEditRawInput{
		raw_edit_mode:      'img2img'
		raw_mask_params:    prompt_assist.PlanEditRawMaskParams{
			invert_mask:     true
			has_invert_mask: true
		}
		has_editor_ops:     true
		has_sel_editor_ops: true
	}, &ctx)
	assert norm.edit_mode == 'inpaint', 'expected edit_mode=inpaint when has_sel_editor_ops=true, got ${norm.edit_mode}'
	assert norm.mask_params.invert_mask == true, 'expected invert_mask=true preserved when has_sel_editor_ops=true'
}

fn test_wire_contract_workflow_plan_blocks_early_satisfied() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	raw := '{"satisfied":true,"edit_mode":"composite","skip_diffusion":true,"prompt":"clean sketch","editor_ops":[{"op":"tone.desaturate","target":"L0","mode":"luma"}],"workflow_plan":[{"step":1,"title":"cleanup","status":"done"},{"step":2,"title":"wings","status":"pending"}]}'
	out := wire_format_prompt_assist_response_ex('review_edit', raw, 'angel', '', ctx,
		prompt_assist.PromptAssistReviewCtx{
		pass_index: 1
		max_passes: 5
	})
	m := (json2.decode[json2.Any](out) or { panic('invalid JSON: ${err}') }).as_map()
	assert (m['satisfied'] or { panic('missing satisfied') }).bool() == false, 'expected satisfied forced false while workflow step pending'
	out_final := wire_format_prompt_assist_response_ex('review_edit', raw, 'angel', '', ctx,
		prompt_assist.PromptAssistReviewCtx{
		pass_index: 5
		max_passes: 5
	})
	mf := (json2.decode[json2.Any](out_final) or { panic('invalid JSON: ${err}') }).as_map()
	assert (mf['satisfied'] or { panic('missing satisfied') }).bool() == true, 'expected satisfied true at max_passes'
}

fn test_wire_contract_edit_rules_multi_pass_sketch_and_sel_subject() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	rules := prompt_assist.prompt_assist_edit_rules(&ctx, false, &prompt_assist.PromptAssistReviewCtx{})
	assert rules.contains('tone.desaturate'), 'edit rules must mention tone.desaturate sketch cleanup'
	assert rules.contains('draw.heal'), 'edit rules must mention draw.heal for uneven/heavy lines'
	assert rules.contains('draw.clone'), 'edit rules must mention draw.clone for symmetry'
	assert rules.contains('xform.liquify'), 'edit rules must mention xform.liquify proportion correction'
	assert rules.contains('inpaint'), 'edit rules must mention part-by-part inpaint'
	assert rules.contains('sel.subject'), 'edit rules must mention sel.subject background pass'
	assert rules.contains('invert_mask:true'), 'edit rules must mention invert_mask:true for background pass'
	assert rules.contains('inpaint_fill:"fill_blur"'), 'edit rules must mention fill_blur for background pass'
	assert rules.contains('inpaint_full_res:false'), 'edit rules must mention inpaint_full_res:false for background pass'
	assert rules.contains('op:"svg"'), 'edit rules must mention op:"svg" routing for SVG/vector requests'
}

fn test_wire_contract_editor_ops_svg_sanitization_and_length() {
	mut paths := ''
	for i in 0 .. 12 {
		x := i * 8
		paths += '<path d="M${x} 0 L${x + 4} 20 L${x} 40 Z" fill="#224466"/>'
	}
	long_svg := '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">${paths}</svg>'
	assert long_svg.len > 256, 'test SVG fixture must exceed 256 bytes (got ${long_svg.len})'
	bad_svg := '<svg xmlns="http://www.w3.org/2000/svg"><script>alert(1)</script></svg>'
	raw_str := '[${'{"op":"svg","target":"L0","svg":' + infra.jstr(long_svg) + '}'},${'{"op":"svg","args":{"svg_markup":' + infra.jstr(long_svg) + '}}'},${'{"op":"svg","svg":' + infra.jstr(bad_svg) + '}'},{"op":"svg"}]'
	raw := json2.decode[json2.Any](raw_str) or { panic('invalid test JSON: ${err}') }
	ed_ops := prompt_assist.parse_raw_editor_ops(raw)
	assert ed_ops.len == 2, 'expected 2 valid svg ops kept and 2 invalid dropped, got ${ed_ops.len}'
	args0 := (json2.decode[json2.Any](ed_ops[0].args_json) or { panic('invalid args_json: ${err}') }).as_map()
	got0 := (args0['svg'] or { panic('missing svg field') }).str()
	assert got0 == long_svg, 'expected svg preserved intact without 256-byte truncation (got len=${got0.len}, want ${long_svg.len})'
	args1 := (json2.decode[json2.Any](ed_ops[1].args_json) or { panic('invalid args_json: ${err}') }).as_map()
	got1 := (args1['svg_markup'] or { panic('missing svg_markup field') }).str()
	assert got1 == long_svg, 'expected svg_markup preserved intact without 256-byte truncation (got len=${got1.len}, want ${long_svg.len})'
}

fn test_wire_contract_admin_js_l0_flatten_and_quick_ops() {
	admin_js := wc_read_admin_js()

	// 1. L0 / layer_base alias resolution, point flattening, and target fallback.
	required_snippets := [
		"refLow === 'l0'",
		"refLow === 'layer_base'",
		'imgStudioFlattenPoints',
		'if (!op.layer && op.target)',
	]
	for s in required_snippets {
		assert admin_js.contains(s), 'web/admin.js missing required contract snippet: ${s}'
	}

	// 2. Reject stale/nonexistent quick-op names.
	stale_quick_ops := [
		"'tone.shadows_highlights'",
		"'fx.unsharp_mask'",
		"'sel.cutout'",
	]
	for tok in stale_quick_ops {
		assert !admin_js.contains(tok), 'web/admin.js contains stale/rejected quick-op name: ${tok}'
	}

	// 3. Require real quick-op names.
	real_quick_ops := [
		"'tone.shadow_highlight'",
		"'fx.sharpen'",
		"'sel.subject'",
	]
	for tok in real_quick_ops {
		assert admin_js.contains(tok), 'web/admin.js missing real quick-op name: ${tok}'
	}
}

fn test_wire_contract_current_step_index_emitted() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	body_with := prompt_assist.build_prompt_assist_upstream_body_ex('test-model', 'review_edit', &ctx, 'edit',
		'', 'refine', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{
		workflow_plan_summary: '1. cleanup [active]'
		current_step_index:    2
	})
	assert body_with.contains('Current step index: 2'), 'upstream body must emit Current step index when > 0'
	body_zero := prompt_assist.build_prompt_assist_upstream_body_ex('test-model', 'review_edit', &ctx, 'edit',
		'', 'refine', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{
		workflow_plan_summary: '1. cleanup [active]'
		current_step_index:    0
	})
	assert !body_zero.contains('Current step index:'), 'upstream body must omit Current step index when 0'
}

fn test_extract_upstream_error_code_allowlist_and_privacy() {
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":"rate_limit_exceeded","message":"secret user prompt"}}') == 'rate_limit_exceeded'
	assert prompt_assist.extract_upstream_error_code('{"error":{"type":"invalid_request_error","message":"leaked text"}}') == 'invalid_request_error'
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":"bad code with spaces","type":"fallback.type-1"}}') == 'fallback.type-1'
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":429,"type":"too_many_requests"}}') == '429'
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":null,"type":"server_error"}}') == 'server_error'
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":"../secret","message":"nope"}}') == ''
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":"' + 'a'.repeat(65) + '"}}') == ''
	assert prompt_assist.extract_upstream_error_code('{"error":{"code":"' + 'a'.repeat(64) + '"}}') == 'a'.repeat(64)
	assert prompt_assist.extract_upstream_error_code('raw html 502 secret prompt') == ''
	assert prompt_assist.extract_upstream_error_code('{"error":"plain string secret"}') == ''
	assert prompt_assist.extract_upstream_error_code('["not_an_object"]') == ''
}

fn test_wire_contract_admin_js_drops_full_canvas_ellipse_mask_shape() {
	admin_js := wc_read_admin_js()
	apply_plan_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioApplyEditPlan()')
	assert apply_plan_fn.contains('rawPlanMaskShapes'), 'imgStudioApplyEditPlan must filter rawPlanMaskShapes before applying'
	assert apply_plan_fn.contains("(st === 'ellipse' || st === 'circle')"), 'client filter must check ellipse/circle mask shapes'
	assert apply_plan_fn.contains('Math.PI * rx * ry'), 'client filter must check ellipse area threshold'
	assert apply_plan_fn.contains('>= 0.70'), 'client filter must drop ellipse with area >= 0.70'
	assert apply_plan_fn.contains('(2 * rx) * (2 * ry) >= 0.90'), 'client filter must drop ellipse with bbox >= 0.90'
	assert apply_plan_fn.contains('localizedPlanRegions.length > 0'), 'client filter must drop full-canvas rect only when localizedPlanRegions exist'
	pos_filter := apply_plan_fn.index('const planMaskShapes = rawPlanMaskShapes.filter(') or {
		panic('missing planMaskShapes filter')
	}
	pos_regions := apply_plan_fn.index('const planRegions = (localizedPlanRegions.length > 0 || rawPlanMaskShapes.length > 0)') or {
		panic('missing planRegions fallback')
	}
	assert pos_filter < pos_regions, 'planMaskShapes must be filtered before computing planRegions fallback'
}

fn test_wire_contract_admin_js_round_rect_r_polygon_prune_and_obj_points() {
	admin_js := wc_read_admin_js()

	remap_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioRemapMaskShapesToCrop(')
	assert remap_fn.contains('sh.r !== undefined ? sh.r : sh.radius'), 'imgStudioRemapMaskShapesToCrop must read sh.r with fallback to sh.radius'

	trace_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioTraceMaskShape(')
	assert trace_fn.contains('shape.r !== undefined ? shape.r : shape.radius'), 'imgStudioTraceMaskShape must read shape.r with fallback to shape.radius'

	apply_plan_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioApplyEditPlan()')
	assert apply_plan_fn.contains("st === 'polygon'"), 'imgStudioApplyEditPlan must prune full-canvas polygons'
	assert apply_plan_fn.contains('>= 0.85'), 'imgStudioApplyEditPlan must drop polygon with area >= 0.85'

	flatten_fn := wc_extract_top_level_js_fn(admin_js, 'function imgStudioFlattenPoints(')
	assert flatten_fn.contains('p.x !== undefined && p.y !== undefined'), 'imgStudioFlattenPoints must flatten {x, y} point objects'
	assert flatten_fn.contains('flat.push(vx, vy)'), 'imgStudioFlattenPoints must push numeric vx, vy coords'
}
