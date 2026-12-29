// Exhaustive unit tests for Photoshop-style multi-layer composition schema,
// blend modes, cutout mask shapes, 2D affine transforms, color adjustments,
// vector shape/text layers, top-level mask_shapes, and fail-closed SVG sanitizer.
module integration

import config
import diffusion.ops
import json2
import math
import net.http
import kv.core
import server.http as srv_http
import server.image_routes
import server.prompt_assist

fn layers_format_prompt_assist_response_ex(action string, raw_content string, fallback_prompt string, fallback_neg string, ctx prompt_assist.PromptAssistModelContext, rev prompt_assist.PromptAssistReviewCtx) string {
	_, out := prompt_assist.format_prompt_assist_response_typed(action, raw_content, fallback_prompt, fallback_neg, &ctx, &rev)
	return out
}

fn test_layers_backwards_compat_and_12_layer_merge_cap() {
	// Legacy composite_ops entry parses identically with default layer fields.
	raw_leg := json2.decode[json2.Any]('[{"ref":"face_ok","src_region":[0.2,0.1,0.6,0.5],"dst_region":[0.2,0.1,0.6,0.5],"feather":12,"opacity":0.85,"protect":true}]') or {
		panic(err)
	}
	leg := prompt_assist.parse_raw_composite_ops(raw_leg)
	assert leg.len == 1
	assert leg[0].ref_name == 'face_ok' && leg[0].kind == 'ref' && leg[0].visible == true
	assert leg[0].blend_mode == 'normal' && leg[0].z_index == 0
	assert leg[0].transform.scale_x == 1.0 && leg[0].adjust.gamma == 1.0
	leg_json := prompt_assist.format_composite_ops_json(leg)
	assert leg_json == '{"ref":"face_ok","src_region":{"label":"face_ok","x1":0.2000,"y1":0.1000,"x2":0.6000,"y2":0.5000},"dst_region":{"label":"face_ok","x1":0.2000,"y1":0.1000,"x2":0.6000,"y2":0.5000},"feather":12,"opacity":0.85,"protect":true}'

	// Merging composite_ops + layers enforces max 12 layers total.
	mut c_items := []string{}
	mut l_items := []string{}
	for i := 0; i < 8; i++ {
		c_items << '{"ref":"r${i}"}'
		l_items << '{"kind":"adjustment","name":"adj_${i}","brightness":0.2}'
	}
	dm := (json2.decode[json2.Any]('{"composite_ops":[${c_items.join(',')}],"layers":[${l_items.join(',')}]}') or {
		panic(err)
	}).as_map()
	merged := prompt_assist.parse_comp_ops_and_layers(dm)
	assert merged.len == 12
	assert merged[0].ref_name == 'r0' && merged[8].kind == 'adjustment' && merged[8].name == 'adj_0'
}

fn test_layers_all_blend_modes_transforms_adjust_and_mask_shapes() {
	for mode in prompt_assist.prompt_assist_blend_modes {
		assert prompt_assist.normalize_prompt_assist_blend_mode(mode) == mode
	}
	assert prompt_assist.normalize_prompt_assist_blend_mode('SOFT_LIGHT') == 'soft-light'
	assert prompt_assist.normalize_prompt_assist_blend_mode('bogus_mode') == 'normal'
	assert prompt_assist.sanitize_prompt_assist_layer_name('  Jacket!@# Layer_v2.1  ') == 'Jacket Layer_v2.1'
	assert prompt_assist.sanitize_prompt_assist_layer_name('a'.repeat(120)).len == 64

	// Full rich layer with clamping at every extreme.
	raw := json2.decode[json2.Any]('[{"ref":"jacket_ref","kind":"ref","name":"Red Jacket","visible":false,"z_index":250,"blend_mode":"overlay","mask_shapes":[{"type":"rect","x1":0.1,"y1":0.1,"x2":0.9,"y2":0.9},{"type":"round_rect","x1":0.1,"y1":0.2,"x2":0.8,"y2":0.8,"r":0.9},{"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.3,"ry":0.4},{"type":"polygon","points":[[0.1,0.1],[0.9,0.2],[0.5,0.9]]},{"type":"path","d":"M 0.1 0.1 L 0.9 0.9 Z;alert(1)"}],"mask_feather":99,"mask_invert":true,"cutout_bg":"true","transform":{"scale_x":20.0,"scale_y":0.001,"rotate_deg":720,"skew_x_deg":-90,"skew_y_deg":90,"flip_h":"true","flip_v":true,"offset_x":-5,"offset_y":5,"anchor_x":-1,"anchor_y":2},"adjust":{"brightness":-3,"contrast":3,"saturation":2,"hue_deg":-400,"exposure":9,"gamma":0.01,"blur_px":80,"grayscale":2,"invert_colors":-1}}]') or {
		panic(err)
	}
	parsed_ops := prompt_assist.parse_raw_composite_ops(raw)
	assert parsed_ops.len == 1
	op := parsed_ops[0]
	assert op.name == 'Red Jacket' && op.visible == false && op.z_index == 100
	assert op.blend_mode == 'overlay'
	assert op.mask_shapes.len == 5
	assert op.mask_shapes[1].r == 0.5
	assert !op.mask_shapes[4].d.contains(';') && !op.mask_shapes[4].d.contains('(')
	assert op.mask_feather == 64 && op.mask_invert == true && op.cutout_bg == true
	assert op.transform.scale_x == 8.0 && op.transform.scale_y == 0.05
	assert op.transform.rotate_deg == 360.0 && op.transform.skew_x_deg == -60.0
	assert op.transform.skew_y_deg == 60.0 && op.transform.flip_h && op.transform.flip_v
	assert op.transform.offset_x == -1.0 && op.transform.offset_y == 1.0
	assert op.transform.anchor_x == 0.0 && op.transform.anchor_y == 1.0
	assert op.adjust.brightness == -1.0 && op.adjust.contrast == 1.0
	assert op.adjust.saturation == 1.0 && op.adjust.hue_deg == -180.0
	assert op.adjust.exposure == 3.0 && op.adjust.gamma == 0.2
	assert op.adjust.blur_px == 32.0 && op.adjust.grayscale == 1.0
	assert op.adjust.invert_colors == 0.0

	js := prompt_assist.format_composite_ops_json(parsed_ops)
	assert js.contains('"blend_mode":"overlay"')
	assert js.contains('"cutout_bg":true')
	assert js.contains('"mask_invert":true')
	assert js.contains('"mask_shapes":[')
	assert js.contains('"transform":{')
	assert js.contains('"adjust":{')

	// Polygon with >64 vertices is capped at 64; invalid shapes are dropped.
	mut pts := []string{}
	for i := 0; i < 80; i++ {
		pts << '[0.5,0.5]'
	}
	ms := prompt_assist.parse_prompt_assist_mask_shapes(json2.decode[json2.Any]('[{"type":"polygon","points":[${pts.join(',')}]},{"type":"rect","x1":0.8,"y1":0.1,"x2":0.2,"y2":0.9},{"type":"ellipse","cx":0.5,"cy":0.5,"rx":0,"ry":0.2}]') or {
		panic(err)
	})
	assert ms.len == 1 && ms[0].points.len == 64
}

fn test_layers_vector_shapes_and_css_colors() {
	assert prompt_assist.validate_prompt_assist_css_color('#ff00aa') == '#ff00aa'
	assert prompt_assist.validate_prompt_assist_css_color('#fff') == '#fff'
	assert prompt_assist.validate_prompt_assist_css_color('rgba(255, 0, 128, 0.5)') == 'rgba(255, 0, 128, 0.5)'
	assert prompt_assist.validate_prompt_assist_css_color('none') == 'none'
	assert prompt_assist.validate_prompt_assist_css_color('url(http://evil)') == ''
	assert prompt_assist.validate_prompt_assist_css_color('red;background:url(x)') == ''

	raw := json2.decode[json2.Any]('[{"kind":"vector","name":"badge","shapes":[{"type":"rect","x1":0.1,"y1":0.1,"x2":0.4,"y2":0.4,"fill":"#00ff88","stroke":"rgba(0,0,0,0.5)","stroke_width":100,"opacity":2.0},{"type":"text","x1":0.2,"y1":0.3,"text":"Hello Studio","font_size":500,"font_family":"comic-sans","fill":"#fff"},{"type":"line","x1":0.0,"y1":0.0,"x2":1.0,"y2":1.0,"stroke":"javascript:bad"},{"type":"bogus"}]}]') or {
		panic(err)
	}
	parsed_ops := prompt_assist.parse_raw_composite_ops(raw)
	assert parsed_ops.len == 1 && parsed_ops[0].kind == 'vector' && parsed_ops[0].shapes.len == 3
	s0 := parsed_ops[0].shapes[0]
	assert s0.fill == '#00ff88' && s0.stroke_width == 64.0 && s0.opacity == 1.0
	s1 := parsed_ops[0].shapes[1]
	assert s1.text == 'Hello Studio' && s1.font_size == 256.0 && s1.font_family == 'sans-serif'
	assert parsed_ops[0].shapes[2].stroke == ''
	js := prompt_assist.format_composite_ops_json(parsed_ops)
	assert js.contains('"kind":"vector"')
	assert js.contains('"shapes":[')
	assert js.contains('"text":"Hello Studio"')
}

fn test_layers_svg_sanitizer_xss_ssrf_xxe_and_plan_roundtrip() {
	good_svg := '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><defs><linearGradient id="g1"><stop offset="0%" stop-color="#fff"/></linearGradient><clipPath id="c1"><circle cx="50" cy="50" r="40"/></clipPath></defs><path d="M10 10 L90 90" stroke="#ff0000" fill="url(#g1)" clip-path="url(\'#c1\')"/></svg>'
	san_ok := prompt_assist.sanitize_prompt_assist_svg(good_svg) or { panic(err) }
	assert san_ok == good_svg
	std_svg := '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100"><circle cx="50" cy="50" r="20" fill="#ff0000"/></svg>'
	assert (prompt_assist.sanitize_prompt_assist_svg(std_svg) or { panic(err) }) == std_svg

	bad_svgs := [
		'<svg><a href="#x">x</a></svg>',
		'<svg><use href="#c1"/></svg>',
		'<svg><script>alert(1)</script></svg>',
		'<svg><foreignObject><div>x</div></foreignObject></svg>',
		'<svg><iframe src="x"></iframe></svg>',
		'<svg><object></object></svg>',
		'<svg><embed/></svg>',
		'<svg><link/></svg>',
		'<svg><meta/></svg>',
		'<svg><style>.a{fill:red}</style></svg>',
		'<svg><base/></svg>',
		'<svg><form></form></svg>',
		'<svg><input/></svg>',
		'<svg><audio/></svg>',
		'<svg><video/></svg>',
		'<!DOCTYPE svg><svg></svg>',
		'<!ENTITY xxe "boom"><svg></svg>',
		'<?xml-stylesheet href="x"?><svg></svg>',
		'<svg onload="alert(1)"></svg>',
		'<svg><rect ONCLICK = "evil()"/></svg>',
		'<svg><a href="javascript:alert(1)">x</a></svg>',
		'<svg><a href="vbscript:msgbox(1)">x</a></svg>',
		'<svg><image href="data:text/html,hi"/></svg>',
		'<svg><image href="data:application/xml,hi"/></svg>',
		'<svg><image xlink:href="https://evil.example/a.png"/></svg>',
		'<svg><image href="http://169.254.169.254/latest/meta-data"/></svg>',
		'<svg><image href="file:///etc/passwd"/></svg>',
		'<svg><image href="ftp://evil.example/a"/></svg>',
		'<svg><image href="//evil.example/a.png"/></svg>',
		'<svg><rect fill="url(http://evil)"/></svg>',
		'<svg><rect fill="url(data:image/svg+xml;base64,AAAA)"/></svg>',
		'<svg><rect fill="url(//evil.example/a)"/></svg>',
		'<svg><rect fill="url(other.svg#a)"/></svg>',
		'<svg><rect fill="url(#bad"/></svg>',
		'<svg><rect fill="url(#)"/></svg>',
		'<svg>@import "x";</svg>',
		'<svg><rect fill="expression(1)"/></svg>',
		'<svg><use href="other.svg#id"/></svg>',
		'<svg><use href=unquoted/></svg>',
		'<svg><a href="&#x6a;avascript:alert(1)">x</a></svg>',
		'<svg><animate attributeName="href" to="x"/></svg>',
		'<svg><set attributeName="onload" to="alert(1)"/></svg>',
		'<svg><image href="data:image/svg+xml;base64,PHN2Zz4="/></svg>',
		'<svg><use/href="evil.svg#a"/></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg/evil"></svg>',
		'<svg xmlns="http://www.w3.org/2000/svg"><image href="http://evil/x"/></svg>',
		'prefix<svg></svg>',
		'not an svg at all',
		'<svg>${'a'.repeat(32769)}</svg>',
	]
	for bad in bad_svgs {
		if _ := prompt_assist.sanitize_prompt_assist_svg(bad) {
			assert false, 'expected sanitize_prompt_assist_svg rejection for ${bad[..if bad.len < 60 {
				bad.len
			} else {
				60
			}]}'
		}
	}

	// End-to-end format_prompt_assist_response_ex: drops unsafe SVG layer, keeps safe SVG layer,
	// preserves top-level mask_shapes, forces edit_mode=inpaint, and updates prompt rules template.
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	assert rules.contains('MINIFIED single-line JSON')
	assert rules.contains('"mask_shapes"')
	assert rules.contains('"layers"')
	assert rules.contains('"cutout_bg":true')
	assert rules.contains('30 Photoshop modes')

	bad_svg_esc := '<svg><script>alert(1)</script></svg>'
	good_svg_esc := '<svg viewBox=\\"0 0 100 100\\"><circle cx=\\"50\\" cy=\\"50\\" r=\\"20\\" fill=\\"#ff0000\\"/></svg>'
	resp := layers_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"img2img","prompt":"layered scene","mask_shapes":[{"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.25,"ry":0.3}],"layers":[{"kind":"svg","name":"bad","svg":"${bad_svg_esc}"},{"kind":"svg","name":"dot","svg":"${good_svg_esc}"}]}',
		'base', '', ctx, prompt_assist.PromptAssistReviewCtx{})
	rm := (json2.decode[json2.Any](resp) or { panic(err) }).as_map()
	assert (rm['ok'] or { panic('missing') }).bool() == true
	assert (rm['edit_mode'] or { panic('missing') }).str() == 'inpaint'
	assert (rm['mask_shapes'] or { panic('missing') }).as_array().len == 1
	comps := (rm['composite_ops'] or { panic('missing') }).as_array()
	assert comps.len == 1
	assert (comps[0].as_map()['name'] or { panic('missing') }).str() == 'dot'
	assert (comps[0].as_map()['svg'] or { panic('missing') }).str().contains('<circle')

	// Manual user mask suppresses VLM-predicted top-level mask_shapes.
	mask_ctx := prompt_assist.PromptAssistModelContext{
		...ctx
		has_mask: true
	}
	resp_masked := layers_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"inpaint","prompt":"x","mask_shapes":[{"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.25,"ry":0.3}]}',
		'base', '', mask_ctx, prompt_assist.PromptAssistReviewCtx{})
	rm_masked := (json2.decode[json2.Any](resp_masked) or { panic(err) }).as_map()
	assert (rm_masked['mask_shapes'] or { panic('missing') }).as_array().len == 0
}

fn test_p0_truncated_json_repair_inference_pruning_and_skip_diffusion() {
	// 1. Real captured production truncated JSON payloads repair deterministically.
	samples := [
		'{"edit_mode":"inpaint","prompt":"crimson wool jacket outdoors","regions":[{"label":"jacket","x1":0.2,"y1":0.3,"x2": 0.',
		'{"edit_mode":"inpaint","prompt":"crimson wool jacket outdoors","regions":[{"label":"jacket","x1":0.2,"y1',
		'{"edit_mode":"inpaint","prompt":"crimson wool jacket outdoors","composite_ops":[{"ref":"ref_1"}, "',
		'{"edit_mode":"img2img","prompt":"sunlit alpine ridge with deep blue sky and crisp pine trees',
		'{"edit_mode":"inpaint","prompt":"golden badge on chest","layers":[{"kind":"vector","shapes":[{"type":"rect","x1":0.1,"y1":0.1,"x2":0.2,"y2":0.2}]}], "notes":"trun',
	]
	for raw in samples {
		rep := prompt_assist.repair_truncated_llm_json_object(raw) or {
			panic('expected repair to succeed for ${raw}')
		}
		m := (json2.decode[json2.Any](rep) or { panic(err) }).as_map()
		assert (m['prompt'] or { panic('missing prompt') }).str().len > 0
	}
	// Already balanced JSON returns none; unrecoverable garbage returns none.
	assert prompt_assist.repair_truncated_llm_json_object('{"prompt":"complete"}') == none
	assert prompt_assist.repair_truncated_llm_json_object('not json at all') == none
	assert prompt_assist.repair_truncated_llm_json_object('{"notes":"no plan fields') == none

	// 2. Kind inference, type/layer_type aliases, image/target aliases, text shorthand & x/y.
	inferred := prompt_assist.parse_raw_composite_ops(json2.decode[json2.Any]('[{"type":"adjustment","brightness":0.2,"contrast":-0.1},{"color":{"saturation":0.3}},{"text":"SALE","x":0.15,"y":0.25,"font_size":40},{"image":"ref_1","target":"ref_1","cutout_bg":true},{"shapes":[{"type":"rect","x1":0.1,"y1":0.1,"x2":0.2,"y2":0.2}]}]') or {
		panic(err)
	})
	assert inferred.len == 5
	assert inferred[0].kind == 'adjustment' && inferred[0].adjust.brightness == 0.2
	assert inferred[1].kind == 'adjustment' && inferred[1].adjust.saturation == 0.3
	assert inferred[2].kind == 'text' && inferred[2].shapes.len == 1
	assert inferred[2].shapes[0].text == 'SALE' && inferred[2].shapes[0].x1 == 0.15
	assert inferred[2].shapes[0].y1 == 0.25 && inferred[2].shapes[0].font_size == 40.0
	assert inferred[3].kind == 'ref' && inferred[3].ref_name == 'ref_1' && inferred[3].cutout_bg
	assert inferred[4].kind == 'vector' && inferred[4].shapes.len == 1

	// 3. Full-canvas [0,0,1,1] box is pruned when paired with a localized region.
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	pruned := prompt_assist.normalize_plan_edit(&prompt_assist.PlanEditRawInput{
		regions: [
			prompt_assist.PromptAssistRegion{
				label: 'bg'
				x1:    0.0
				y1:    0.0
				x2:    1.0
				y2:    1.0
			},
			prompt_assist.PromptAssistRegion{
				label: 'jacket'
				x1:    0.2
				y1:    0.3
				x2:    0.6
				y2:    0.8
			},
		]
	}, &ctx)
	assert pruned.regions.len == 1 && pruned.regions[0].label == 'jacket'

	// 4. skip_diffusion round-trips and art-director rules forbid meta-jargon & require minified JSON.
	r_sd := layers_format_prompt_assist_response_ex('plan_edit',
		'{"edit_mode":"composite","skip_diffusion":true,"prompt":"sharp crimson emblem over blue denim","layers":[{"text":"VIP","x":0.2,"y":0.2}]}',
		'base', '', ctx, prompt_assist.PromptAssistReviewCtx{})
	msd := (json2.decode[json2.Any](r_sd) or { panic(err) }).as_map()
	assert (msd['skip_diffusion'] or { panic('missing') }).bool() == true
	rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	assert rules.contains('MINIFIED single-line JSON')
	assert rules.contains('NEVER parrot')
	assert rules.contains('url(#id) allowed')
	assert !rules.contains('0.25,"y1":0.25,"x2":0.75,"y2":0.75')
	body_retry := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', 'plan_edit', &ctx, 'p', '',
		'inst', '', '', '', '', '', &prompt_assist.PromptAssistReviewCtx{
			strict_retry: true
		})
	assert body_retry.contains('MINIFIED single-line RFC 8259 JSON')
	assert body_retry.contains('"reasoning_effort":"none"')
	assert !body_retry.contains('response_format')
}

fn set_image_catalog_snapshot_for_test(mut st image_routes.ImageServerState, snap image_routes.ImageCatalogSnapshot) {
	st.catalog_mu.@lock()
	st.catalog_snap = snap
	st.catalog_mu.unlock()
}

fn test_lock_free_catalog_snapshot_interrupt_epoch_svg_xmlns_and_review_parity() {
	// 1. Lock-free lookup_image_model_arch and catalog endpoints work EVEN while st.mu is held.
	mut st := &image_routes.ImageServerState{}
	mut irh := &image_routes.ImageRoutesHandler{
		image_state: st
	}
	old_snap := image_routes.read_image_catalog_snapshot(mut irh)
	defer {
		set_image_catalog_snapshot_for_test(mut st, old_snap)
	}
	set_image_catalog_snapshot_for_test(mut st, image_routes.ImageCatalogSnapshot{
		enabled:            true
		active_model:       'snap_xl'
		active_arch:        'sdxl'
		model_arches:       {
			'snap_xl': 'sdxl'
			'snap_q':  'qwen_image_21'
		}
		models_json:        '{"models":[{"name":"snap_xl"}]}'
		controlnets_json:   '{"controlnets":[{"name":"cn_canny"}]}'
		preprocessors_json: '{"preprocessors":[{"name":"canny","ready":true}]}'
		loras_json:         '{"loras":[]}'
		embeddings_json:    '{"embeddings":[]}'
		samplers_json:      '{"samplers":[]}'
		presets_json:       '{"presets":[]}'
	})
	st.mu.@lock()
	assert image_routes.lookup_image_model_arch_with_state(mut irh, 'snap_q') == 'qwen_image_21'
	assert image_routes.lookup_image_model_arch_with_state(mut irh, '') == 'sdxl'
	mut pa_lf := &prompt_assist.PromptAssistState{
		read_catalog_snap_fn: fn [mut irh] () prompt_assist.PromptAssistCatalogSnapshot {
			s := image_routes.read_image_catalog_snapshot(mut irh)
			return prompt_assist.PromptAssistCatalogSnapshot{
				enabled:      s.enabled
				active_model: s.active_model
				active_arch:  s.active_arch
				model_arches: s.model_arches.clone()
			}
		}
		infer_arch_fn:        image_routes.infer_image_arch_from_name
	}
	ctx_lf := prompt_assist.resolve_prompt_assist_model_context_with_state(pa_lf, 'snap_xl', '', false, [], [])
	assert ctx_lf.arch == 'sdxl'
	st.mu.unlock()

	// 2. Interrupt epoch increments monotonically on request_image_gen_interrupt().
	e0 := image_routes.get_image_interrupt_epoch(mut irh)
	image_routes.request_image_gen_interrupt(mut irh)
	assert image_routes.get_image_interrupt_epoch(mut irh) == e0 + 1
	image_routes.clear_image_gen_interrupt(mut irh)

	// 3. SVG xmlns with spaces, xmlns:xlink, auto-injection, and svg_markup alias.
	s_sp := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns = "http://www.w3.org/2000/svg" xmlns:xlink = "http://www.w3.org/1999/xlink"><rect width="10" height="10"/></svg>') or {
		panic(err)
	}
	assert s_sp.contains('xmlns:xlink')
	s_inj := prompt_assist.sanitize_prompt_assist_svg('<svg viewBox="0 0 100 100"><circle cx="50" cy="50" r="10"/></svg>') or {
		panic(err)
	}
	assert s_inj.starts_with('<svg xmlns="http://www.w3.org/2000/svg" viewBox=')
	if _ := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns:xlink="http://evil.example/xlink"></svg>') {
		assert false, 'expected unsafe xmlns:xlink rejection'
	}
	ops_alias := prompt_assist.parse_raw_composite_ops(json2.decode[json2.Any]('[{"name":"badge","svg_markup":"<svg viewBox=\\"0 0 10 10\\"><rect width=\\"5\\" height=\\"5\\"/></svg>"}]') or {
		panic(err)
	})
	assert ops_alias.len == 1 && ops_alias[0].kind == 'svg'
	assert ops_alias[0].svg.contains('xmlns="http://www.w3.org/2000/svg"')

	// 4. review_edit with comp_ops.len > 0 and no prompt/regions does NOT force satisfied=true.
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'snap_xl', 'sdxl', false, [], [])
	rev_out := layers_format_prompt_assist_response_ex('review_edit',
		'{"layers":[{"name":"badge","svg_markup":"<svg viewBox=\\"0 0 10 10\\"><rect width=\\"5\\" height=\\"5\\"/></svg>"}]}',
		'', '', ctx, prompt_assist.PromptAssistReviewCtx{
			pass_index: 1
			max_passes: 4
		})
	rm := (json2.decode[json2.Any](rev_out) or { panic(err) }).as_map()
	assert (rm['ok'] or { panic('missing') }).bool() == true
	assert (rm['satisfied'] or { panic('missing') }).bool() == false
	assert (rm['composite_ops'] or { panic('missing') }).as_array().len == 1
}

fn test_editor_ops_protocol_layer_stack_and_30_blend_modes() {
	// 1. All 30 canonical blend modes pass and normalize '_' -> '-'.
	assert prompt_assist.prompt_assist_blend_modes.len == 30
	for m in [
		'normal',
		'dissolve',
		'pass-through',
		'darken',
		'multiply',
		'color-burn',
		'linear-burn',
		'darker-color',
		'lighten',
		'screen',
		'color-dodge',
		'linear-dodge',
		'lighter-color',
		'overlay',
		'soft-light',
		'hard-light',
		'vivid-light',
		'linear-light',
		'pin-light',
		'hard-mix',
		'difference',
		'exclusion',
		'subtract',
		'divide',
		'grain-extract',
		'grain-merge',
		'hue',
		'saturation',
		'color',
		'luminosity',
	] {
		assert prompt_assist.normalize_prompt_assist_blend_mode(m) == m
	}
	assert prompt_assist.normalize_prompt_assist_blend_mode('grain_extract') == 'grain-extract'
	assert prompt_assist.normalize_prompt_assist_blend_mode('linear_dodge') == 'linear-dodge'
	assert prompt_assist.normalize_prompt_assist_blend_mode('not_a_mode') == 'normal'

	// 2. Every single allowlisted op across all 7 families parses cleanly; unknown ops rejected.
	for spec in ops.canonical_image_op_schemas() {
		op_name := spec.op
		args_json := if op_name == 'svg' {
			'{"svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\"></svg>","x":0.5,"y":0.5,"color":"#ff8800","blend":"soft_light"}'
		} else {
			'{"x":0.5,"y":0.5,"color":"#ff8800","blend":"soft_light"}'
		}
		raw_op := json2.decode[json2.Any]('[{"op":"${op_name}","target":"\$last","args":${args_json}}]') or {
			panic(err)
		}
		parsed := prompt_assist.parse_raw_editor_ops(raw_op)
		assert parsed.len == 1 && parsed[0].op == op_name && parsed[0].target == '\$last'
	}
	bare_svg_ops := prompt_assist.parse_raw_editor_ops(json2.decode[json2.Any]('[{"op":"svg"}]') or {
		panic(err)
	})
	assert bare_svg_ops.len == 0
	bad_ops := prompt_assist.parse_raw_editor_ops(json2.decode[json2.Any]('[{"op":"shell.exec","args":{"cmd":"rm"}},{"op":"tone.levels","target":"l2","args":{"gamma":99.0,"in_black":-1.0,"in_white":2.0,"color":"url(http://bad)"}},{"op":"draw.fill","target":"evil_id","args":{"color":"#00ff00","opacity":5.0}}]') or {
		panic(err)
	})
	assert bad_ops.len == 2
	assert bad_ops[0].op == 'tone.levels' && bad_ops[0].target == 'L2'
	assert bad_ops[0].args_json.contains('"gamma":10')
	assert bad_ops[0].args_json.contains('"in_black":0')
	assert bad_ops[0].args_json.contains('"in_white":1')
	assert !bad_ops[0].args_json.contains('url(')
	assert bad_ops[1].op == 'draw.fill' && bad_ops[1].target == ''
	assert bad_ops[1].args_json.contains('"opacity":1')

	// Non-stack `kind` values are preserved (not coerced to 'ref'); amount allows up to 4.0; `ops` alias works.
	k_ops := prompt_assist.parse_editor_ops_from_map((json2.decode[json2.Any]('{"ops":[{"op":"fx.blur","target":"L0","args":{"kind":"motion","radius":6}},{"op":"fx.sharpen","target":"L0","args":{"amount":2.0}},{"op":"tone.white_balance","target":"L0","args":{"temp":0.4,"lightness":-0.2}},{"op":"stack.create","args":{"kind":"adjustment","name":"A1"}}]}') or {
		panic(err)
	}).as_map())
	assert k_ops.len == 4
	assert k_ops[0].args_json.contains('"kind":"motion"')
	assert k_ops[1].args_json.contains('"amount":2')
	assert k_ops[2].args_json.contains('"temp":0.4000')
	assert k_ops[2].args_json.contains('"lightness":-0.2000')
	assert k_ops[3].args_json.contains('"kind":"adjustment"')

	// Cap at 16 ops/turn.
	mut twenty := []string{}
	for i := 0; i < 20; i++ {
		twenty << '{"op":"fx.sharpen","target":"L0","args":{"amount":0.3}}'
	}
	assert prompt_assist.parse_raw_editor_ops(json2.decode[json2.Any]('[${twenty.join(',')}]') or { panic(err) }).len == 16

	// 3. Compact LIVE LAYER STACK parses and injects into BOTH plan_edit and review_edit.
	ls_raw := json2.decode[json2.Any]('{"canvas":{"w":1024,"h":1024,"turn":3},"selection":{"active":true,"coverage":0.42,"bbox":[0.1,0.2,0.7,0.9]},"layers":[{"id":"L0","kind":"image","name":"Base","vis":true,"opac":1.0,"blend":"normal"},{"id":"L1","kind":"adjustment","name":"Warm","vis":true,"opac":0.8,"blend":"soft_light","clip":true,"mask":true,"styles":["drop_shadow"],"bbox":[0.1,0.2,0.7,0.9]}]}') or {
		panic(err)
	}
	ls_txt := prompt_assist.parse_prompt_assist_layer_stack(ls_raw)
	assert ls_txt.contains('LIVE LAYER STACK:')
	assert ls_txt.contains('Canvas: 1024x1024 turn=3')
	assert ls_txt.contains('Selection: active=true cov=0.42 bbox=[0.10,0.20,0.70,0.90]')
	assert ls_txt.contains('L1 [adjustment] "Warm" vis=1 opac=0.80 blend=soft-light clip mask styles=1')
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'snap_xl', 'sdxl', false, [], [])
	rev := prompt_assist.PromptAssistReviewCtx{
		pass_index:          1
		max_passes:          4
		layer_stack_summary: ls_txt
	}
	for act in ['plan_edit', 'review_edit'] {
		body := prompt_assist.build_prompt_assist_upstream_body_ex('workstation', act, &ctx, 'p', '', 'inst',
			'', '', '', '', '', &rev)
		assert body.contains('LIVE LAYER STACK:')
		assert body.contains('STATEFUL EDITOR OPS')
		assert body.contains('Canvas: 1024x1024 turn=3')
		assert body.contains('\\"base_image\\":\\"original\\"')
		assert body.contains('\\"workflow_plan\\":[]')
		assert body.contains('"reasoning_effort":"none"')
		assert !body.contains('response_format')
	}

	// 4. review_edit with editor_ops.len > 0 and no prompt/regions keeps satisfied=false; repair accepts editor_ops.
	rev_out := layers_format_prompt_assist_response_ex('review_edit',
		'{"skip_diffusion":true,"editor_ops":[{"op":"tone.auto_balance","target":"\$last"}]}', '',
		'', ctx, rev)
	rm := (json2.decode[json2.Any](rev_out) or { panic(err) }).as_map()
	assert (rm['ok'] or { panic('missing') }).bool() == true
	assert (rm['satisfied'] or { panic('missing') }).bool() == false
	assert (rm['skip_diffusion'] or { panic('missing') }).bool() == true
	assert (rm['editor_ops'] or { panic('missing') }).as_array().len == 1
	rep := prompt_assist.repair_truncated_llm_json_object('{"skip_diffusion":true,"editor_ops":[{"op":"tone.auto_balance","target":"\$last"},{"op":"fx.vign') or {
		panic('expected repair on editor_ops')
	}
	assert rep.contains('tone.auto_balance')

	// 5. Rules mandate deterministic editor_ops, layer targeting, concrete examples, and schema keys.
	plan_rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	assert plan_rules.contains('TOOL DECISION RULE (MANDATORY)')
	assert plan_rules.contains('Always inspect "LIVE LAYER STACK:" above')
	assert plan_rules.contains('"editor_ops":[]')
	assert plan_rules.contains('"skip_diffusion":false')
	assert plan_rules.contains('"op":"sel.subject","kind":"foreground"')
	assert plan_rules.contains('"op":"draw.text","text":"TITLE"')

	// 6. style.set allows pixel offsets (offset_x/offset_y in [-256, 256]) while xform.basic keeps [-1, 1].
	off_ops := prompt_assist.parse_raw_editor_ops(json2.decode[json2.Any]('[{"op":"style.set","target":"L0","mode":"drop_shadow","offset_x":8,"offset_y":10,"radius":14},{"op":"xform.basic","target":"L0","offset_x":8}]') or {
		panic(err)
	})
	assert off_ops.len == 2
	assert off_ops[0].args_json.contains('"offset_x":8')
	assert off_ops[0].args_json.contains('"offset_y":10')
	assert off_ops[0].args_json.contains('"radius":14')
	assert off_ops[1].args_json.contains('"offset_x":1')

	// 7. /admin and /admin/app.js send strict no-cache Cache-Control headers.
	mut cs := config.new_config_store(config.RuntimeConfig{
		served_name: 'test-model'
	})
	mut pt := core.new_page_table(32, 256, true, true)
	mut ah := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	r_adm := ah.handle(http.Request{
		method: .get
		url:    '/admin'
	})
	assert r_adm.status_code == 200
	assert (r_adm.header.get(.cache_control) or { '' }) == 'no-cache, no-store, must-revalidate'
	r_js := ah.handle(http.Request{
		method: .get
		url:    '/admin/app.js'
	})
	assert r_js.status_code == 200
	assert (r_js.header.get(.cache_control) or { '' }) == 'no-cache, no-store, must-revalidate'

	// 8. raster/mask/fill/group layer kinds preserved without coercion to ref.
	for k in ['raster', 'mask', 'fill', 'group'] {
		assert prompt_assist.normalize_prompt_assist_layer_kind(k) == k
	}
	ls_kinds_raw := json2.decode[json2.Any]('{"canvas":{"w":512,"h":512,"turn":1},"layers":[{"id":"L0","kind":"raster","name":"Base"},{"id":"L1","kind":"mask","name":"Cutout"},{"id":"L2","kind":"fill","name":"Bg"},{"id":"L3","kind":"group","name":"FX"}]}') or {
		panic(err)
	}
	ls_kinds := prompt_assist.parse_prompt_assist_layer_stack(ls_kinds_raw)
	for k in ['[raster]', '[mask]', '[fill]', '[group]'] {
		assert ls_kinds.contains(k)
	}

	// 9. review_edit ALSO includes editor_ops rules, schema keys, and deterministic fix guidance.
	rev_rules := prompt_assist.prompt_assist_review_edit_rules(&ctx, &rev)
	assert rev_rules.contains('TOOL DECISION RULE (MANDATORY)')
	assert rev_rules.contains('STATEFUL EDITOR OPS')
	assert rev_rules.contains('"editor_ops":[]')
	assert rev_rules.contains('"skip_diffusion":false')
	assert rev_rules.contains('instead of running another diffusion pass')
}

fn test_layers_full_canvas_ellipse_dropped_and_localized_kept() {
	raw := json2.decode[json2.Any]('[{"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.6,"ry":0.7},{"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.48,"ry":0.48},{"type":"ellipse","cx":0.45,"cy":0.55,"rx":0.15,"ry":0.20},{"type":"ellipse","rx":0.12,"ry":0.18}]') or {
		panic(err)
	}
	shapes := prompt_assist.parse_prompt_assist_mask_shapes(raw)
	assert shapes.len == 2, 'expected full-canvas ellipses dropped and 2 localized ellipses kept, got ${shapes.len}'
	assert shapes[0].cx == 0.45 && shapes[0].cy == 0.55
	assert shapes[0].rx == 0.15 && shapes[0].ry == 0.20
	assert shapes[1].cx == 0.5 && shapes[1].cy == 0.5, 'omitted ellipse cx/cy must default to 0.5'
	assert shapes[1].rx == 0.12 && shapes[1].ry == 0.18

	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	plan_rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	assert plan_rules.contains('half-width/half-height radii <=0.5')
	assert plan_rules.contains('"type":"ellipse","cx":0.5,"cy":0.5,"rx":0.15,"ry":0.20')
	ops_rules := prompt_assist.prompt_assist_editor_ops_rules()
	assert ops_rules.contains('half-width/half-height radii <=0.5')
}

fn test_clamp_editor_op_number_select_mask_ranges() {
	assert prompt_assist.clamp_editor_op_number('sel.wand', 'tolerance', 24.0) == 24.0
	assert prompt_assist.clamp_editor_op_number('sel.color_range', 'tolerance', 32.0) == 32.0
	assert prompt_assist.clamp_editor_op_number('sel.wand', 'tol', 18.0) == 18.0
	assert prompt_assist.clamp_editor_op_number('fx.blur', 'threshold', 15.0) == 15.0
	assert prompt_assist.clamp_editor_op_number('sel.wand', 'tolerance', 300.0) == 255.0
	assert prompt_assist.clamp_editor_op_number('sel.wand', 'tolerance', -5.0) == 0.0
	assert prompt_assist.clamp_editor_op_number('sel.shape', 'rx', 0.8) == 0.5
	assert prompt_assist.clamp_editor_op_number('sel.shape', 'ry', 0.9) == 0.5
	assert prompt_assist.clamp_editor_op_number('sel.shape', 'rx', 0.15) == 0.15
	assert prompt_assist.clamp_editor_op_number('sel.modify', 'px', 12.0) == 12.0
	assert prompt_assist.clamp_editor_op_number('sel.modify', 'px', 99.0) == 64.0
	assert prompt_assist.clamp_editor_op_number('sel.modify', 'px', -3.0) == 0.0
}

fn test_layers_mask_shapes_circle_xywh_radius_and_full_canvas_polygon() {
	raw := json2.decode[json2.Any]('[' +
		'{"type":"circle","cx":0.4,"cy":0.6,"r":0.15},' +
		'{"type":"rect","x":0.2,"y":0.3,"w":0.4,"h":0.25},' +
		'{"type":"round_rect","x1":0.1,"y1":0.1,"x2":0.5,"y2":0.5,"radius":0.06},' +
		'{"type":"polygon","points":[[0.0,0.0],[1.0,0.0],[1.0,0.95],[0.0,0.95]]},' +
		'{"type":"polygon","points":[[0.2,0.2],[0.5,0.2],[0.35,0.5]]},' +
		'{"type":"rect","x1":0.0,"y1":0.0,"x2":1.0,"y2":1.0}' +
		']') or { panic(err) }
	shapes := prompt_assist.parse_prompt_assist_mask_shapes(raw)
	assert shapes.len == 4, 'expected 4 shapes (full-canvas polygon and rect dropped), got ${shapes.len}'

	assert shapes[0].shape_type == 'ellipse'
	assert shapes[0].cx == 0.4 && shapes[0].cy == 0.6
	assert shapes[0].rx == 0.15 && shapes[0].ry == 0.15

	assert shapes[1].shape_type == 'rect'
	assert math.abs(shapes[1].x1 - 0.2) < 1e-6 && math.abs(shapes[1].y1 - 0.3) < 1e-6
	assert math.abs(shapes[1].x2 - 0.6) < 1e-6 && math.abs(shapes[1].y2 - 0.55) < 1e-6

	assert shapes[2].shape_type == 'round_rect'
	assert math.abs(shapes[2].r - 0.06) < 1e-6

	assert shapes[3].shape_type == 'polygon'
	assert shapes[3].points.len == 3
}

fn test_track_a_skip_diffusion_typed_ok_stack_repair_and_scan_rules() {
	ctx := prompt_assist.resolve_prompt_assist_model_context_with_state(&prompt_assist.PromptAssistState{}, 'CyberRealisticXL-EXL3-5bit.safetensors', 'sdxl',
		false, [], [])
	// 1. skip_diffusion forced false when both editor_ops and composite_ops are empty.
	ok_empty, out_empty := prompt_assist.format_prompt_assist_response_typed('plan_edit',
		'{"edit_mode":"composite","skip_diffusion":true,"prompt":"noop"}', 'base', '', &ctx,
		&prompt_assist.PromptAssistReviewCtx{})
	assert ok_empty == true
	assert ((json2.decode[json2.Any](out_empty) or { panic(err) }).as_map()['skip_diffusion'] or {
		panic('missing')
	}).bool() == false

	// 2. Typed ok=true even when text contains literal '"ok":false'.
	ok_lit, out_lit := prompt_assist.format_prompt_assist_response_typed('plan_edit',
		'{"prompt":"sign reading \\"ok\\":false","notes":"literal check"}', 'base', '', &ctx,
		&prompt_assist.PromptAssistReviewCtx{})
	assert ok_lit == true
	assert out_lit.contains('literal check')

	// 3. Mismatched delimiter stack in repair_truncated_llm_json_object returns none.
	assert prompt_assist.repair_truncated_llm_json_object('{"prompt":"a","regions":[{"x1":0.1]}') == none
	assert prompt_assist.repair_truncated_llm_json_object('{"prompt":"a","regions":[0.1}') == none

	// 4. Scan-to-Art routing & CN defaults present in prompt rules.
	rules := prompt_assist.prompt_assist_plan_edit_rules(&ctx)
	assert rules.contains('SCAN-TO-ART ROUTING:')
	assert rules.contains('scribble')
	assert rules.contains('lineart')
	assert rules.contains('0.65..0.85')
	assert rules.contains('0.60..0.75')
	assert rules.contains('Pony caution')
	assert rules.contains('sketch, pencil, monochrome, paper texture, scan artifacts')
	assert rules.contains('white-on-black')
	assert rules.contains('30 Photoshop modes')

	// 5. preserve_mask_polarity emitted when has_mask=true and no sel.* editor_ops.
	mask_ctx := prompt_assist.PromptAssistModelContext{
		...ctx
		has_mask: true
	}
	_, mp_out := prompt_assist.format_prompt_assist_response_typed('plan_edit',
		'{"edit_mode":"inpaint","prompt":"hat","mask_params":{"invert_mask":true}}', 'base', '',
		&mask_ctx, &prompt_assist.PromptAssistReviewCtx{})
	mp := ((json2.decode[json2.Any](mp_out) or { panic(err) }).as_map()['mask_params'] or {
		panic('missing')
	}).as_map()
	assert (mp['invert_mask'] or { panic('missing') }).bool() == false
	assert (mp['preserve_mask_polarity'] or { panic('missing') }).bool() == true

	// 6. parse_raw_editor_ops accepts params + args and drops non-object bags.
	ed_ops := prompt_assist.parse_raw_editor_ops(json2.decode[json2.Any]('[{"op":"tone.hsl","params":{"saturation":2.5},"args":{"saturation":-0.5,"hue":15}},{"op":"tone.balance","params":"bad"},{"op":"tone.levels","args":[1,2,3]}]') or {
		panic(err)
	})
	assert ed_ops.len == 1
	assert ed_ops[0].args_json.contains('"saturation":1')
	assert ed_ops[0].args_json.contains('"hue":15')

	// 7. parse_raw_editor_ops merges top-level fields not present in params/args.
	merged_ops := prompt_assist.parse_raw_editor_ops(json2.decode[json2.Any]('[{"op":"tone.hsl","params":{"saturation":0.4},"hue":30,"lightness":-0.2}]') or {
		panic(err)
	})
	assert merged_ops.len == 1
	assert merged_ops[0].args_json.contains('"saturation":0.4000')
	assert merged_ops[0].args_json.contains('"hue":30')
	assert merged_ops[0].args_json.contains('"lightness":-0.2000')
}

fn test_clamp_editor_op_number_op_aware_ranges() {
	assert prompt_assist.clamp_editor_op_number('tone.colorize', 'hue', 300.0) == 300.0
	assert prompt_assist.clamp_editor_op_number('tone.colorize', 'hue_deg', 400.0) == 360.0
	assert prompt_assist.clamp_editor_op_number('tone.colorize', 'hue', -10.0) == 0.0
	assert prompt_assist.clamp_editor_op_number('tone.hsl', 'hue', 220.0) == 180.0
	assert prompt_assist.clamp_editor_op_number('xform.liquify', 'strength', -1.5) == -1.5
	assert prompt_assist.clamp_editor_op_number('xform.liquify', 'strength', 3.0) == 2.0
	assert prompt_assist.clamp_editor_op_number('tone.hsl', 'strength', -1.5) == 0.0
	assert prompt_assist.clamp_editor_op_number('fx.sharpen', 'amount', 4.8) == 4.8
	assert prompt_assist.clamp_editor_op_number('fx.sharpen', 'amount', 9.0) == 5.0
	assert prompt_assist.clamp_editor_op_number('fx.vignette', 'amount', 4.8) == 4.0
}

fn test_sanitize_svg_hardening_and_text_double_slash() {
	// xml:base, control byte, and double <svg> root must be rejected.
	if _ := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg" xml:base="http://x"><rect/></svg>') {
		assert false, 'xml:base must be rejected'
	}
	if _ := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg"><text>hi\x01</text></svg>') {
		assert false, 'control byte must be rejected'
	}
	if _ := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg"></svg><svg></svg>') {
		assert false, 'multiple svg roots must be rejected'
	}
	// Protocol-relative URL in href/url() must still be rejected.
	if _ := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg"><use href="//evil.example/x"/></svg>') {
		assert false, 'protocol-relative href must be rejected'
	}
	// Literal // inside <text> must be allowed.
	ok := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg"><text>a // b</text></svg>') or {
		panic(err)
	}
	assert ok.contains('a // b')
}

fn test_repair_truncated_llm_json_strips_incomplete_unicode_escape() {
	trunc := '{"edit_mode":"edit","prompt":"caf\\u00'
	repaired := prompt_assist.repair_truncated_llm_json_object(trunc) or {
		panic('expected repair to succeed')
	}
	decoded := json2.decode[json2.Any](repaired) or { panic(err) }
	m := decoded.as_map()
	assert (m['prompt'] or { panic('missing prompt') }).str() == 'caf'
}

fn test_parse_mask_shapes_ellipse_bbox_coords() {
	raw := json2.decode[json2.Any]('[{"type":"ellipse","x1":0.2,"y1":0.1,"x2":0.8,"y2":0.9},{"type":"ellipse","x1":0.7,"y1":0.6,"x2":0.3,"y2":0.2},{"type":"ellipse","x1":0.0,"y1":0.0,"x2":1.0,"y2":1.0}]') or {
		panic(err)
	}
	ms := prompt_assist.parse_prompt_assist_mask_shapes(raw)
	assert ms.len == 2, 'expected 2 valid ellipses (full-canvas rejected), got ${ms.len}'
	assert math.abs(ms[0].cx - 0.5) < 1e-6 && math.abs(ms[0].cy - 0.5) < 1e-6
	assert math.abs(ms[0].rx - 0.3) < 1e-6 && math.abs(ms[0].ry - 0.4) < 1e-6
	assert math.abs(ms[1].cx - 0.5) < 1e-6 && math.abs(ms[1].cy - 0.4) < 1e-6
	assert math.abs(ms[1].rx - 0.2) < 1e-6 && math.abs(ms[1].ry - 0.2) < 1e-6
}

fn test_sanitize_path_d_preserves_scientific_notation() {
	raw := 'M 1e-3,2.5E+4 L 3.0e2,-4E-1 Z'
	got := prompt_assist.sanitize_prompt_assist_path_d(raw)
	assert got == raw, 'expected scientific notation preserved, got: ${got}'
	stripped := prompt_assist.sanitize_prompt_assist_path_d('M 1e-3 2;alert(1) Z')
	assert stripped.contains('1e-3')
	assert !stripped.contains(';') && !stripped.contains('(')
}

fn test_sanitize_svg_rejects_style_backslash_css_escape() {
	for bad_svg in [
		'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" style="fill:\\75 rl(#grad)"/></svg>',
		"<svg xmlns=\"http://www.w3.org/2000/svg\"><rect width=\"10\" height=\"10\" style='fill:u\\rl(#grad)'/></svg>",
		'<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" style=fill:\\75rl(#grad)/></svg>',
	] {
		if _ := prompt_assist.sanitize_prompt_assist_svg(bad_svg) {
			assert false, 'expected CSS backslash escape in style attribute to be rejected: ${bad_svg}'
		}
	}
	ok := prompt_assist.sanitize_prompt_assist_svg('<svg xmlns="http://www.w3.org/2000/svg"><rect width="10" height="10" style="fill:#ff0000;stroke-width:2"/></svg>') or {
		panic(err)
	}
	assert ok.contains('fill:#ff0000')
}

fn test_clamp_sanitize_and_layer_stack_fallback_regressions() {
	// width/height in [0,1], r in [0,0.5], radii non-negative [0,256], exposure unified [-3,3].
	assert prompt_assist.clamp_editor_op_number('xform.crop', 'width', 1.8) == 1.0
	assert prompt_assist.clamp_editor_op_number('xform.crop', 'height', -0.5) == 0.0
	assert prompt_assist.clamp_editor_op_number('sel.shape', 'r', 0.9) == 0.5
	assert prompt_assist.clamp_editor_op_number('fx.blur', 'radius', -10.0) == 0.0
	assert prompt_assist.clamp_editor_op_number('sel.modify', 'feather', -4.0) == 0.0
	assert prompt_assist.clamp_editor_op_number('tone.balance', 'exposure', 5.0) == 3.0
	assert prompt_assist.clamp_editor_op_number('tone.balance', 'exposure', -5.0) == -3.0
	// sanitize_editor_op_value sanitizes 'with' target layer ID.
	assert (prompt_assist.sanitize_editor_op_value('stack.merge', 'with', json2.Any('l2'), 1) or { '' }) == '"L2"'
	assert prompt_assist.sanitize_editor_op_value('stack.merge', 'with', json2.Any('bad;id'), 1) == none
	// parse_prompt_assist_layer_stack falls back to L{i} when id is empty/null/invalid.
	ls_raw := json2.decode[json2.Any]('{"canvas":{"w":256,"h":256,"turn":1},"layers":[{"id":"","kind":"image","name":"BG"},{"id":null,"kind":"text","name":"T"},{"id":"invalid!","kind":"image","name":"X"}]}') or {
		panic(err)
	}
	ls_txt := prompt_assist.parse_prompt_assist_layer_stack(ls_raw)
	assert ls_txt.contains('- L0 [image]')
	assert ls_txt.contains('- L1 [text]')
	assert ls_txt.contains('- L2 [image]')
}
