// Scope: Payload-contract and negative-path coverage for image agent catalog/region, selection/layer, deterministic/preprocessor/diffusion controls, web tools, and skills endpoints.
// Targets: execute_agent_tool_call_with_ctx, read_image_catalog_snapshot, image_agent_tools deterministic/preprocessor/diffusion/upscale, web tools context gating, load/save/delete agent skills.
// Invariants: every advertised tool result field and nested params echo matches the request; region/mask/selection math is verified against known-pixel oracles; invalid args and engine-gated tools fail closed with structured error codes and payloads.
// Bounds: exact payload/field equality; known-pixel region/mask/selection oracles; errors fail closed with explicit codes.
// Roofline: CPU host-side image ops/tool calls on 64x64 fixtures; wall-clock bounded by unit test timeout.
module integration

import config
import diffusion.imaging
import diffusion.ops
import encoding.base64
import json2
import math
import os
import server.image_agent
import server.image_routes
import server.infra
import server.web_tools

fn payload_make_session(session_id string, rgba []u8, w int, h int) image_agent.ImageAgentSession {
	png := imaging.encode_png(rgba, w, h, 4) or { panic(err) }
	return image_agent.ImageAgentSession{
		session_id:     session_id
		base_width:     w
		base_height:    h
		base_image_b64: base64.encode(png)
		base_rgba:      rgba.clone()
	}
}

fn payload_make_split(w int, h int) []u8 {
	mut rgba := []u8{len: w * h * 4, init: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			if y < h / 2 && x < w / 2 {
				// Top-left: bright red
				rgba[idx] = 240
				rgba[idx + 1] = 20
				rgba[idx + 2] = 20
			} else if y >= h / 2 && x >= w / 2 {
				// Bottom-right: dark blue
				rgba[idx] = 10
				rgba[idx + 1] = 25
				rgba[idx + 2] = 140
			} else {
				// Other quadrants: mid gray
				rgba[idx] = 120
				rgba[idx + 1] = 120
				rgba[idx + 2] = 120
			}
			rgba[idx + 3] = 255
		}
	}
	return rgba
}

fn payload_make_edge(w int, h int) []u8 {
	mut rgba := []u8{len: w * h * 4, init: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			// High-contrast vertical bar and horizontal bar for strong canny edges.
			is_white := (x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4)
			val := if is_white { u8(250) } else { u8(10) }
			rgba[idx] = val
			rgba[idx + 1] = val
			rgba[idx + 2] = val
			rgba[idx + 3] = 255
		}
	}
	return rgba
}

fn payload_decode_obj(raw string) map[string]json2.Any {
	return infra.decode_json_object(raw) or { panic('expected JSON object, got: ${raw} (${err})') }
}

fn payload_expect_ok(out image_agent.ImageAgentToolOutcome, tool string) map[string]json2.Any {
	assert out.ok, '${tool}: expected ok, got error_code=${out.error_code} result=${out.result_json}'
	assert out.error_code == '', '${tool}: ok outcome carried error_code=${out.error_code}'
	assert out.result_json.trim_space().len > 0, '${tool}: empty result_json'
	assert out.summary.trim_space().len > 0, '${tool}: empty summary'
	m := payload_decode_obj(out.result_json)
	assert (m['ok'] or { json2.Any(false) }).bool() == true, '${tool}: result_json ok != true: ${out.result_json}'
	return m
}

fn payload_expect_err(out image_agent.ImageAgentToolOutcome, tool string, code string) map[string]json2.Any {
	assert !out.ok, '${tool}: expected error ${code}, got ok result=${out.result_json}'
	assert out.error_code == code, '${tool}: expected error_code=${code}, got ${out.error_code} (result=${out.result_json})'
	assert out.result_json.trim_space().len > 0, '${tool}: error outcome empty result_json'
	assert out.summary.trim_space().len > 0, '${tool}: error outcome empty summary'
	m := payload_decode_obj(out.result_json)
	assert (m['ok'] or { json2.Any(true) }).bool() == false, '${tool}: error result_json ok != false: ${out.result_json}'
	assert (m['error_code'] or { json2.Any('') }).str() == code, '${tool}: error result_json error_code mismatch: ${out.result_json}'
	return m
}

fn payload_decode_staged_rgba(staged image_agent.ImageAgentStagedLayer, tag string) ([]u8, int, int) {
	dec := image_routes.decode_bounded_image_b64(staged.png_b64, tag) or { panic('${tag}: ${err}') }
	rgba := image_routes.to_rgba_u8(dec) or { panic('${tag}: ${err}') }
	return rgba, dec.width, dec.height
}

fn payload_gray_gradient(w int, h int) []u8 {
	mut base := []u8{len: w * h * 4, init: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			v := u8((x * 5 + y * 3) % 200 + 20)
			base[idx] = v
			base[idx + 1] = v
			base[idx + 2] = v
			base[idx + 3] = 255
		}
	}
	return base
}

fn payload_make_web_ctx(enabled bool, searxng_url string, allowed_nets string) (&web_tools.ServerToolContext, string) {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_all_tools_web_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = enabled
	cfg.searxng_url = searxng_url
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	ctx.web_cfg = web_tools.WebToolsConfig{
		searxng_url:  searxng_url
		allowed_nets: allowed_nets
	}
	return ctx, tmp_dir
}

fn payload_new_wired_agent_env() (&image_routes.ImageRoutesHandler, &image_agent.ImageAgentRouteState) {
	mut img_ref := image_routes.new_image_routes_handler(image_routes.ImageWatchdogOptions{},
		image_agent.AgentSkillsConfig{})
	mut agent_st := &image_agent.ImageAgentRouteState{}
	agent_st.read_catalog_snap_fn = fn [mut img_ref] () image_agent.AgentCatalogSnapshot {
		s := image_routes.read_image_catalog_snapshot(mut img_ref)
		return image_agent.AgentCatalogSnapshot{
			enabled:            s.enabled
			active_model:       s.active_model
			active_arch:        s.active_arch
			model_arches:       s.model_arches.clone()
			models_json:        s.models_json
			controlnets_json:   s.controlnets_json
			loras_json:         s.loras_json
			preprocessors_json: s.preprocessors_json
		}
	}
	agent_st.get_gen_timeout_ms_fn = fn [mut img_ref] () i64 {
		return image_routes.get_image_gen_timeout_ms(mut img_ref)
	}
	agent_st.begin_gen_watchdog_fn = fn [mut img_ref] (timeout_ms i64) {
		image_routes.begin_image_gen_watchdog(mut img_ref, timeout_ms)
	}
	agent_st.end_gen_watchdog_fn = fn [mut img_ref] (failed bool, err_msg string) (bool, bool) {
		return image_routes.end_image_gen_watchdog(mut img_ref, failed, err_msg)
	}
	agent_st.get_interrupt_epoch_fn = fn [mut img_ref] () i64 {
		return image_routes.get_image_interrupt_epoch(mut img_ref)
	}
	agent_st.lookup_model_arch_fn = fn [mut img_ref] (name string) string {
		return image_routes.lookup_image_model_arch_with_state(mut img_ref, name)
	}
	agent_st.decode_selection_mask_fn = image_routes.decode_selection_mask_b64
	agent_st.encode_selection_mask_fn = image_routes.encode_selection_mask_b64
	agent_st.update_catalog_snap_fn = fn [mut img_ref] () {
		if img_ref.image_state != unsafe { nil } {
			image_routes.update_image_catalog_snapshot_locked(img_ref.image_state)
		}
	}
	agent_st.update_health_snap_fn = fn [mut img_ref] () {
		if img_ref.image_state != unsafe { nil } {
			image_routes.update_image_health_snapshot_locked(img_ref.image_state)
		}
	}
	return img_ref, agent_st
}

fn payload_set_catalog_snapshot(mut irh image_routes.ImageRoutesHandler, snap image_routes.ImageCatalogSnapshot) {
	mut st := irh.image_state
	st.catalog_mu.@lock()
	st.catalog_snap = snap
	st.catalog_mu.unlock()
}

fn test_catalog_region_ops_selection_layer_payload_contracts() {
	mut irh, mut agent_st := payload_new_wired_agent_env()
	old_snap := image_routes.read_image_catalog_snapshot(mut irh)
	defer {
		payload_set_catalog_snapshot(mut irh, old_snap)
	}
	payload_set_catalog_snapshot(mut irh, image_routes.ImageCatalogSnapshot{
		enabled:            true
		active_model:       'Mock-SDXL-Base'
		active_arch:        'sdxl'
		model_arches:       {
			'Mock-SDXL-Base': 'sdxl'
		}
		models_json:        '{"models":[{"name":"Mock-SDXL-Base","arch":"sdxl"}]}'
		controlnets_json:   '{"controlnets":[{"name":"cn_canny"}]}'
		loras_json:         '{"loras":[{"name":"lora_detail"}]}'
		preprocessors_json: '{"preprocessors":[{"name":"canny","ready":true}]}'
		presets_json:       '{"presets":[{"name":"default"}]}'
	})
	split := payload_make_split(32, 32)
	mut sess := payload_make_session('all-tools-payload', split, 32, 32)
	sess.active_model = 'Mock-SDXL-Base'
	sess.client_layers_json = '[{"id":"L0","name":"Background","kind":"image","vis":true,"opac":1.0}]'
	sess.client_layers_sum = 'L0 Background (image)'
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// --- list_assets: every advertised payload field ---
	la := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_assets', '{}', epoch, 'pl-la', mut
		nil_ctx)
	la_obj := payload_expect_ok(la, 'list_assets')
	assert la.summary == 'Listed image studio assets'
	assert (la_obj['enabled'] or { json2.Any(false) }).bool() == true
	assert (la_obj['active_model'] or { json2.Any('') }).str() == 'Mock-SDXL-Base'
	assert (la_obj['active_arch'] or { json2.Any('') }).str() == 'sdxl'
	models := ((la_obj['models'] or { json2.Any(map[string]json2.Any{}) }).as_map()['models'] or { json2.Any([]json2.Any{}) }).as_array()
	assert models.len == 1
	assert (models[0].as_map()['name'] or { json2.Any('') }).str() == 'Mock-SDXL-Base'
	assert (models[0].as_map()['arch'] or { json2.Any('') }).str() == 'sdxl'
	controlnets := ((la_obj['controlnets'] or { json2.Any(map[string]json2.Any{}) }).as_map()['controlnets'] or { json2.Any([]json2.Any{}) }).as_array()
	assert controlnets.len == 1 && (controlnets[0].as_map()['name'] or { json2.Any('') }).str() == 'cn_canny'
	loras_arr := ((la_obj['loras'] or { json2.Any(map[string]json2.Any{}) }).as_map()['loras'] or { json2.Any([]json2.Any{}) }).as_array()
	assert loras_arr.len == 1 && (loras_arr[0].as_map()['name'] or { json2.Any('') }).str() == 'lora_detail'
	pre_arr := ((la_obj['preprocessors'] or { json2.Any(map[string]json2.Any{}) }).as_map()['preprocessors'] or { json2.Any([]json2.Any{}) }).as_array()
	assert pre_arr.len == 1 && (pre_arr[0].as_map()['name'] or { json2.Any('') }).str() == 'canny'
	assert (pre_arr[0].as_map()['ready'] or { json2.Any(false) }).bool() == true

	// --- inspect_layer_stack: empty + populated rows ---
	ils0 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_layer_stack', '{}', epoch,
		'pl-ils0', mut nil_ctx)
	ils0_obj := payload_expect_ok(ils0, 'inspect_layer_stack')
	assert ils0.summary == 'Inspected 0 staged layers'
	assert (ils0_obj['base_width'] or { json2.Any(0) }).int() == 32 && (ils0_obj['base_height'] or { json2.Any(0) }).int() == 32
	assert (ils0_obj['has_mask'] or { json2.Any(false) }).bool() == false && (ils0_obj['has_selection'] or { json2.Any(false) }).bool() == false
	assert (ils0_obj['active_model'] or { json2.Any('') }).str() == 'Mock-SDXL-Base'
	assert (ils0_obj['staged_layers'] or { json2.Any([]json2.Any{}) }).as_array().len == 0
	assert (ils0_obj['client_layers'] or { json2.Any([]json2.Any{}) }).as_array().len == 1
	assert (ils0_obj['client_layers_summary'] or { json2.Any('') }).str() == 'L0 Background (image)'
	_ = sess.stage_layer('Payload Layer', 'image', split, 32, 32, 'base') or { panic(err) }
	ils1 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_layer_stack', '{}', epoch,
		'pl-ils1', mut nil_ctx)
	ils1_obj := payload_expect_ok(ils1, 'inspect_layer_stack')
	assert ils1.summary == 'Inspected 1 staged layers'
	row := (ils1_obj['staged_layers'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()
	assert (row['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (row['parent_id'] or { json2.Any('') }).str() == 'base'
	assert (row['label'] or { json2.Any('') }).str() == 'Payload Layer'
	assert (row['kind'] or { json2.Any('') }).str() == 'image'
	assert (row['width'] or { json2.Any(0) }).int() == 32 && (row['height'] or { json2.Any(0) }).int() == 32
	assert (row['committed'] or { json2.Any(false) }).bool() == false
	assert (ils1_obj['client_layers'] or { json2.Any([]json2.Any{}) }).as_array().len == 1

	// --- analyze_image_region: known-red quadrant independent pixel statistics ---
	mut reg_sess := payload_make_session('all-tools-region-payload', split, 32, 32)
	reg := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut reg_sess, 'analyze_image_region',
		'{"layer_id":"base","x1":0.0,"y1":0.0,"x2":0.49,"y2":0.49}', epoch, 'pl-reg', mut
		nil_ctx)
	reg_obj := payload_expect_ok(reg, 'analyze_image_region')
	assert (reg_obj['layer_id'] or { json2.Any('') }).str() == 'base'
	assert (reg_obj['pixels'] or { json2.Any(0) }).int() == 256
	assert math.abs((reg_obj['mean_r'] or { json2.Any(0.0) }).f64() - 240.0) < 0.01
	assert math.abs((reg_obj['mean_g'] or { json2.Any(0.0) }).f64() - 20.0) < 0.01
	assert math.abs((reg_obj['mean_b'] or { json2.Any(0.0) }).f64() - 20.0) < 0.01
	// luma = (r*77 + g*150 + b*29)/256 = 86.171875 -> printed 86.17; int 86.
	assert math.abs((reg_obj['mean_luma'] or { json2.Any(0.0) }).f64() - 86.17) < 0.01
	assert (reg_obj['std_luma'] or { json2.Any(0.0) }).f64() == 0.0
	assert (reg_obj['min_luma'] or { json2.Any(0) }).int() == 86 && (reg_obj['max_luma'] or { json2.Any(0) }).int() == 86
	assert reg.preview_layer_id == 'base' && reg.preview_dims == '32x32'
	assert reg.preview_thumb_b64.len > 0
	assert reg.summary == 'Analyzed region (16x16) on base'
	reg_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut reg_sess, 'analyze_image_region',
		'{"x1":"nope"}', epoch, 'pl-reg-bad', mut nil_ctx)
	payload_expect_err(reg_bad, 'analyze_image_region', 'invalid_region')
	reg_miss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut reg_sess, 'analyze_image_region',
		'{"layer_id":"S999"}', epoch, 'pl-reg-miss', mut nil_ctx)
	miss_obj := payload_expect_err(reg_miss, 'analyze_image_region', 'layer_not_found')
	assert (miss_obj['layer_id'] or { json2.Any('') }).str() == 'S999'
	mut empty_sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-empty-payload'
	}
	reg_empty := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut empty_sess, 'analyze_image_region',
		'{}', epoch, 'pl-reg-empty', mut nil_ctx)
	payload_expect_err(reg_empty, 'analyze_image_region', 'no_image')

	// --- run_deterministic_ops: nested params == top-level == args + payload fields ---
	base := payload_gray_gradient(32, 32)
	mut det_sess := payload_make_session('all-tools-det-payload', base, 32, 32)
	d_nested := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"label":"Nested Levels","ops":[{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.85,"gamma":1.4}}]}',
		epoch, 'pl-det-n', mut nil_ctx)
	dn_obj := payload_expect_ok(d_nested, 'run_deterministic_ops')
	assert (dn_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (dn_obj['width'] or { json2.Any(0) }).int() == 32 && (dn_obj['height'] or { json2.Any(0) }).int() == 32
	assert (dn_obj['applied_count'] or { json2.Any(0) }).int() == 1
	assert (dn_obj['diff_status'] or { json2.Any('') }).str() == 'no_previous_layer', 'first staged layer must report no_previous_layer overall status, got ${(dn_obj['diff_status'] or { json2.Any('') }).str()}'
	assert (dn_obj['mean_abs_diff_vs_base'] or { json2.Any(0.0) }).f64() > 1.0
	assert (dn_obj['mean_abs_diff_vs_base_norm'] or { json2.Any(0.0) }).f64() > 0.0
	assert (dn_obj['prev_diff_status'] or { json2.Any('') }).str() == 'no_previous_layer'
	dn_st := d_nested.staged_layer or { panic('expected staged det layer') }
	assert dn_st.label == 'Nested Levels' && dn_st.kind == 'image'
	dn_rgba, dn_w, dn_h := payload_decode_staged_rgba(dn_st, 'pl_det_nested')
	assert dn_w == 32 && dn_h == 32
	assert dn_rgba != base
	mut det_top_sess := payload_make_session('all-tools-det-top', base, 32, 32)
	d_top := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_top_sess, 'run_deterministic_ops',
		'{"label":"Top Levels","ops":[{"op":"tone.levels","in_black":0.1,"in_white":0.85,"gamma":1.4}]}',
		epoch, 'pl-det-t', mut nil_ctx)
	payload_expect_ok(d_top, 'run_deterministic_ops')
	dt_rgba, _, _ := payload_decode_staged_rgba(d_top.staged_layer or {
		panic('expected staged top layer')
	}, 'pl_det_top')
	assert dt_rgba == dn_rgba, 'top-level params output must equal nested params output'
	mut det_args_sess := payload_make_session('all-tools-det-args', base, 32, 32)
	d_args := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_args_sess, 'run_deterministic_ops',
		'{"label":"Args Levels","ops":[{"op":"tone.levels","args":{"in_black":0.1,"in_white":0.85,"gamma":1.4}}]}',
		epoch, 'pl-det-a', mut nil_ctx)
	payload_expect_ok(d_args, 'run_deterministic_ops')
	da_rgba, _, _ := payload_decode_staged_rgba(d_args.staged_layer or {
		panic('expected staged args layer')
	}, 'pl_det_args')
	assert da_rgba == dn_rgba, 'args-nested params output must equal params output'

	// invalid_op payload fields (dynamic server op count; no hardcoded list)
	mut server_op_n := 0
	mut sel_op_n := 0
	for spec in ops.canonical_image_op_schemas() {
		if spec.server_exec {
			server_op_n++
			if spec.op.starts_with('sel.') || spec.op.starts_with('mask.') {
				sel_op_n++
			}
		}
	}
	det_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"ops":[{"op":"tone.levels"},{"op":"bogus.not_real"}]}', epoch, 'pl-det-bad', mut
		nil_ctx)
	bad_obj := payload_expect_err(det_bad, 'run_deterministic_ops', 'invalid_op')
	assert (bad_obj['index'] or { json2.Any(0) }).int() == 1
	assert (bad_obj['reason'] or { json2.Any('') }).str().trim_space().len > 0
	assert (bad_obj['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array().len == server_op_n
	payload_expect_err(image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{}', epoch, 'pl-det-miss', mut nil_ctx), 'run_deterministic_ops', 'missing_ops')
	payload_expect_err(image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"ops":"nope"}', epoch, 'pl-det-type', mut nil_ctx), 'run_deterministic_ops',
		'invalid_ops')
	payload_expect_err(image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"ops":[]}', epoch, 'pl-det-zero', mut nil_ctx), 'run_deterministic_ops',
		'ops_count_out_of_bounds')
	mut big_ops := []string{cap: 65}
	for i := 0; i < 65; i++ {
		big_ops << '{"op":"tone.levels","params":{"gamma":1.1}}'
	}
	payload_expect_err(image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"ops":[${big_ops.join(',')}]}', epoch, 'pl-det-65', mut nil_ctx),
		'run_deterministic_ops', 'ops_count_out_of_bounds')
	exec_fail := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"ops":[{"op":"xform.liquify","params":{"mode":"bogus"}}]}', epoch, 'pl-det-exec', mut
		nil_ctx)
	exec_fail_obj := payload_expect_err(exec_fail, 'run_deterministic_ops',
		'ops_exec_failed')
	assert (exec_fail_obj['index'] or { json2.Any(0) }).int() == 0
	assert (exec_fail_obj['op'] or { json2.Any('') }).str() == 'xform.liquify'
	assert (exec_fail_obj['reason'] or { json2.Any('') }).str().contains('unsupported')

	// --- run_selection_mask: exact pixel mask values + payload fields ---
	sel_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_selection_mask',
		'{"label":"Center Rect","ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}]}',
		epoch, 'pl-sel', mut nil_ctx)
	sel_obj := payload_expect_ok(sel_ok, 'run_selection_mask')
	assert (sel_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (sel_obj['kind'] or { json2.Any('') }).str() == 'mask'
	assert (sel_obj['selection_active'] or { json2.Any(false) }).bool() == true
	assert math.abs((sel_obj['selection_coverage'] or { json2.Any(0.0) }).f64() - 0.25) < 0.001
	assert (sel_obj['applied_count'] or { json2.Any(0) }).int() == 1
	assert (sel_obj['next_step'] or { json2.Any('') }).str().contains('run_diffusion_edit')
	sel_st := sel_ok.staged_layer or { panic('expected staged mask layer') }
	assert sel_st.kind == 'mask' && sel_st.label == 'Center Rect'
	assert sel_st.width == 32 && sel_st.height == 32
	mask_rgba, mw, mh := payload_decode_staged_rgba(sel_st, 'pl_sel_mask')
	assert mw == 32 && mh == 32
	center_off := (16 * 32 + 16) * 4
	out_off := (2 * 32 + 2) * 4
	assert mask_rgba[center_off] == 255 && mask_rgba[center_off + 1] == 255
		&& mask_rgba[center_off + 2] == 255 && mask_rgba[center_off + 3] == 255
	assert mask_rgba[out_off] == 0 && mask_rgba[out_off + 1] == 0 && mask_rgba[out_off + 2] == 0
		&& mask_rgba[out_off + 3] == 255
	mut mask_on := 0
	for i := 0; i < 32 * 32; i++ {
		if mask_rgba[i * 4] == 255 {
			mask_on++
		}
	}
	assert mask_on == 256, 'expected 16x16 selected mask pixels, got ${mask_on}'
	sel_b64_mask := image_routes.decode_selection_mask_b64(det_sess.selection_b64, 32, 32) or { panic(err) }
	mut sel_b64_on := 0
	for v in sel_b64_mask {
		if v > 0 {
			sel_b64_on++
		}
	}
	assert sel_b64_on == 256, 'session selection_b64 active count ${sel_b64_on} != 256'
	nson := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_selection_mask',
		'{"ops":[{"op":"tone.levels","params":{"gamma":1.2}}]}', epoch, 'pl-sel-non', mut
		nil_ctx)
	nson_obj := payload_expect_err(nson, 'run_selection_mask', 'non_selection_op')
	assert (nson_obj['index'] or { json2.Any(0) }).int() == 0 && (nson_obj['op'] or { json2.Any('') }).str() == 'tone.levels'
	assert (nson_obj['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array().len == sel_op_n
	mut sel_empty_sess := payload_make_session('all-tools-sel-empty-payload', base,
		32, 32)
	sel_empty := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sel_empty_sess, 'run_selection_mask',
		'{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.5,"y":0.5,"w":0.0,"h":0.0}}]}',
		epoch, 'pl-sel-empty', mut nil_ctx)
	empty_sel_obj := payload_expect_err(sel_empty, 'run_selection_mask',
		'empty_selection')
	assert (empty_sel_obj['selection_coverage'] or { json2.Any(0.0) }).f64() == 0.0
	// Wrong-dimension selection mask must fail closed before executing ops.
	wrong_dim := 16
	mut wrong_rgba := []u8{len: wrong_dim * wrong_dim * 4, init: 255}
	wrong_png := imaging.encode_png(wrong_rgba, wrong_dim, wrong_dim, 4) or { panic(err) }
	det_sess.selection_b64 = base64.encode(wrong_png)
	mm := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_deterministic_ops',
		'{"ops":[{"op":"tone.levels","params":{"gamma":1.0}}]}', epoch, 'pl-det-mm', mut
		nil_ctx)
	mm_obj := payload_expect_err(mm, 'run_deterministic_ops', 'selection_mask_mismatch')
	assert (mm_obj['reason'] or { json2.Any('') }).str().contains('dimensions')
	det_sess.selection_b64 = ''

	// --- run_layer_ops: verbatim payload preservation + negative payloads ---
	lay := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops',
		'{"ops":[{"op":"stack.update","target":"L0","opac":0.5,"blend":"multiply","vis":true,"name":"Base","params":{"nested":{"deep":1},"arr":[1,2]}},{"op":"stack.create","kind":"raster","name":"Overlay","params":{"opac":0.25}}]}',
		epoch, 'pl-layer', mut nil_ctx)
	lay_obj := payload_expect_ok(lay, 'run_layer_ops')
	assert (lay_obj['queued'] or { json2.Any(0) }).int() == 2
	assert (lay_obj['emitted'] or { json2.Any(false) }).bool() == true
	assert (lay_obj['note'] or { json2.Any('') }).str().contains('pre-run_layer_ops')
	ui_obj := payload_decode_obj(lay.ui_action_json)
	assert (ui_obj['action'] or { json2.Any('') }).str() == 'run_layer_ops'
	ui_ops := ((ui_obj['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['ops'] or { json2.Any([]json2.Any{}) }).as_array()
	assert ui_ops.len == 2
	o0 := ui_ops[0].as_map()
	assert (o0['op'] or { json2.Any('') }).str() == 'stack.update' && (o0['target'] or { json2.Any('') }).str() == 'L0'
	assert math.abs((o0['opac'] or { json2.Any(0.0) }).f64() - 0.5) < 1e-9
	assert (o0['blend'] or { json2.Any('') }).str() == 'multiply' && (o0['vis'] or { json2.Any(false) }).bool() == true && (o0['name'] or { json2.Any('') }).str() == 'Base'
	assert (((o0['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['nested'] or { json2.Any(map[string]json2.Any{}) }).as_map()['deep'] or { json2.Any(0) }).int() == 1
	assert ((o0['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['arr'] or { json2.Any([]json2.Any{}) }).as_array().len == 2
	o1 := ui_ops[1].as_map()
	assert (o1['op'] or { json2.Any('') }).str() == 'stack.create' && (o1['kind'] or { json2.Any('') }).str() == 'raster'
	assert (o1['name'] or { json2.Any('') }).str() == 'Overlay'
	assert math.abs(((o1['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['opac'] or { json2.Any(0.0) }).f64() - 0.25) < 1e-9
	lo_miss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops', '{}', epoch,
		'pl-lo-miss', mut nil_ctx)
	payload_expect_err(lo_miss, 'run_layer_ops', 'missing_ops')
	payload_expect_err(image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops',
		'{"ops":"not-array"}', epoch, 'pl-lo-type', mut nil_ctx), 'run_layer_ops',
		'invalid_ops')
	lo_zero := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops', '{"ops":[]}',
		epoch, 'pl-lo-zero', mut nil_ctx)
	lo_zero_obj := payload_expect_err(lo_zero, 'run_layer_ops', 'ops_count_out_of_bounds')
	assert (lo_zero_obj['max'] or { json2.Any(0) }).int() == 32
	lo_baditem := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops',
		'{"ops":["not-an-object"]}', epoch, 'pl-lo-item', mut nil_ctx)
	lo_baditem_obj := payload_expect_err(lo_baditem, 'run_layer_ops', 'invalid_layer_op')
	assert (lo_baditem_obj['index'] or { json2.Any(0) }).int() == 0
	assert (lo_baditem_obj['reason'] or { json2.Any('') }).str().contains('must be an object')
	mut client_op_n := 0
	for spec in ops.canonical_image_op_schemas() {
		if !spec.server_exec {
			client_op_n++
		}
	}
	assert (lo_baditem_obj['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array().len == client_op_n
	lo_bogus := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops',
		'{"ops":[{"op":"bogus.layer_op"}]}', epoch, 'pl-lo-bogus', mut nil_ctx)
	lo_bogus_obj := payload_expect_err(lo_bogus, 'run_layer_ops', 'invalid_layer_op')
	assert (lo_bogus_obj['index'] or { json2.Any(0) }).int() == 0
	assert (lo_bogus_obj['op'] or { json2.Any('') }).str() == 'bogus.layer_op'
	assert (lo_bogus_obj['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array().len == client_op_n
	mut too_many := []string{cap: 33}
	for i := 0; i < 33; i++ {
		too_many << '{"op":"stack.duplicate","target":"L0"}'
	}
	lo_33 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'run_layer_ops',
		'{"ops":[${too_many.join(',')}]}', epoch, 'pl-lo-33', mut nil_ctx)
	lo_33_obj := payload_expect_err(lo_33, 'run_layer_ops', 'ops_count_out_of_bounds')
	assert (lo_33_obj['max'] or { json2.Any(0) }).int() == 32

	// --- unknown tool + invalid JSON args payloads ---
	unk := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, '__nonexistent_tool__', '{}', epoch,
		'pl-unk', mut nil_ctx)
	unk_obj := payload_expect_err(unk, '__nonexistent_tool__', 'unknown_tool')
	assert (unk_obj['tool'] or { json2.Any('') }).str() == '__nonexistent_tool__'
	valid_tools := (unk_obj['valid_tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert valid_tools.len == image_agent.image_agent_known_tool_names.len
	mut seen_tools := map[string]bool{}
	for vt in valid_tools {
		seen_tools[vt.str()] = true
	}
	for known in image_agent.image_agent_known_tool_names {
		assert known in seen_tools, 'unknown_tool payload missing known tool ${known}'
	}
	bad_args := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut det_sess, 'list_assets', '{not-json',
		epoch, 'pl-badargs', mut nil_ctx)
	bad_args_obj := payload_expect_err(bad_args, 'list_assets', 'invalid_tool_args')
	assert (bad_args_obj['error_code'] or { json2.Any('') }).str() == 'invalid_tool_args'
	assert bad_args.summary.contains('invalid JSON args')
}

fn test_control_studio_inspect_ask_payload_contracts() {
	mut irh, mut agent_st := payload_new_wired_agent_env()
	split := payload_make_split(16, 16)
	mut sess := payload_make_session('all-tools-ctrl-payload', split, 16, 16)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// control_studio: every allowed control_studio action echoes its result fields + nested params.
	params_json := '{"steps":20,"name":"snap_1","nested":{"a":1},"arr":[1,2,3]}'
	for action in image_agent.image_agent_control_studio_actions {
		out := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
			'{"action":"${action}","params":${params_json}}', epoch, 'pl-cs-${action}', mut
			nil_ctx)
		out_obj := payload_expect_ok(out, 'control_studio')
		assert (out_obj['action'] or { json2.Any('') }).str() == action
		assert (out_obj['emitted'] or { json2.Any(false) }).bool() == true
		if action in ['set_controlnet', 'set_params', 'set_prompt'] {
			assert (out_obj['next_step'] or { json2.Any('') }).str().contains('UI updated')
		} else {
			assert !('next_step' in out_obj), 'unexpected next_step for action ${action}'
		}
		assert out.summary == 'Emitted studio UI action ${action}'
		ui := payload_decode_obj(out.ui_action_json)
		assert (ui['action'] or { json2.Any('') }).str() == action
		up := (ui['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()
		assert (up['steps'] or { json2.Any(0) }).int() == 20
		assert ((up['nested'] or { json2.Any(map[string]json2.Any{}) }).as_map()['a'] or { json2.Any(0) }).int() == 1
		assert (up['arr'] or { json2.Any([]json2.Any{}) }).as_array().len == 3
	}
	// Action normalization: surrounding whitespace + uppercase is lowercased.
	norm := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"  Set_Params  ","params":{"steps":12}}', epoch, 'pl-cs-norm', mut nil_ctx)
	norm_obj := payload_expect_ok(norm, 'control_studio')
	assert (norm_obj['action'] or { json2.Any('') }).str() == 'set_params'
	norm_ui := payload_decode_obj(norm.ui_action_json)
	assert (norm_ui['action'] or { json2.Any('') }).str() == 'set_params'
	// Negative payloads.
	cs_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"exec_js","params":{"code":"alert(1)"}}', epoch, 'pl-cs-bad', mut nil_ctx)
	cs_bad_obj := payload_expect_err(cs_bad, 'control_studio', 'invalid_ui_action')
	assert (cs_bad_obj['action'] or { json2.Any('') }).str() == 'exec_js'
	cs_missing := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio', '{}', epoch,
		'pl-cs-missing', mut nil_ctx)
	cs_missing_obj := payload_expect_err(cs_missing, 'control_studio', 'invalid_ui_action')
	assert (cs_missing_obj['action'] or { json2.Any('') }).str() == ''
	cs_params := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"set_params","params":"not-an-object"}', epoch, 'pl-cs-params', mut
		nil_ctx)
	payload_expect_err(cs_params, 'control_studio', 'invalid_ui_params')

	// inspect_result: base payload fields.
	ir_base := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result', '{"layer_id":"base"}',
		epoch, 'pl-ir-base', mut nil_ctx)
	ir_base_obj := payload_expect_ok(ir_base, 'inspect_result')
	assert ir_base.preview_layer_id == 'base' && ir_base.preview_dims == '16x16'
	assert ir_base.preview_thumb_b64.len > 0
	assert ir_base.preview_ref_thumb_b64.len == 0
	assert (ir_base_obj['layer_id'] or { json2.Any('') }).str() == 'base'
	assert (ir_base_obj['label'] or { json2.Any('') }).str() == 'base'
	assert (ir_base_obj['kind'] or { json2.Any('') }).str() == 'image'
	assert (ir_base_obj['width'] or { json2.Any(0) }).int() == 16 && (ir_base_obj['height'] or { json2.Any(0) }).int() == 16
	assert (ir_base_obj['mean_abs_diff_vs_base'] or { json2.Any(0.0) }).f64() == 0.0
	assert (ir_base_obj['mean_abs_diff_vs_base_norm'] or { json2.Any(0.0) }).f64() == 0.0
	assert (ir_base_obj['diff_status'] or { json2.Any('') }).str() == 'base_reference'
	assert (ir_base_obj['committed'] or { json2.Any(false) }).bool() == true
	assert (ir_base_obj['preview_is_downscaled_thumbnail'] or { json2.Any(false) }).bool() == true
	assert (ir_base_obj['preview_max_dim'] or { json2.Any(0) }).int() == 1400
	assert ir_base.summary == 'Inspected base canvas (16x16)'

	// Staged layer inspect: full diff + preview fields.
	edge16 := payload_make_edge(16, 16)
	_ = sess.stage_layer('Bright', 'image', edge16, 16, 16, 'base') or { panic(err) }
	ir_s1 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result', '{"layer_id":"S1"}',
		epoch, 'pl-ir-s1', mut nil_ctx)
	ir_s1_obj := payload_expect_ok(ir_s1, 'inspect_result')
	assert ir_s1.preview_layer_id == 'S1' && ir_s1.preview_dims == '16x16'
	assert ir_s1.preview_thumb_b64.len > 0 && ir_s1.preview_ref_thumb_b64.len > 0
	assert (ir_s1_obj['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (ir_s1_obj['parent_id'] or { json2.Any('') }).str() == 'base'
	assert (ir_s1_obj['label'] or { json2.Any('') }).str() == 'Bright'
	assert (ir_s1_obj['kind'] or { json2.Any('') }).str() == 'image'
	assert (ir_s1_obj['width'] or { json2.Any(0) }).int() == 16 && (ir_s1_obj['height'] or { json2.Any(0) }).int() == 16
	assert (ir_s1_obj['committed'] or { json2.Any(false) }).bool() == false
	assert (ir_s1_obj['diff_status'] or { json2.Any('') }).str() == 'no_previous_layer', 'first staged layer must report no_previous_layer overall status, got ${(ir_s1_obj['diff_status'] or { json2.Any('') }).str()}'
	assert (ir_s1_obj['mean_abs_diff_vs_base'] or { json2.Any(0.0) }).f64() > 0.0
	assert (ir_s1_obj['mean_abs_diff_vs_base_norm'] or { json2.Any(0.0) }).f64() > 0.0
	assert (ir_s1_obj['prev_diff_status'] or { json2.Any('') }).str() == 'no_previous_layer'
	assert (ir_s1_obj['preview_is_downscaled_thumbnail'] or { json2.Any(false) }).bool() == true
	assert (ir_s1_obj['preview_max_dim'] or { json2.Any(0) }).int() == 1400
	assert ir_s1.summary.contains('Inspected S1')
	// Default (no layer_id) inspects latest staged layer.
	ir_latest := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result', '{}', epoch,
		'pl-ir-latest', mut nil_ctx)
	ir_latest_obj := payload_expect_ok(ir_latest, 'inspect_result')
	assert (ir_latest_obj['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (ir_latest_obj['fallback_used'] or { json2.Any(false) }).bool() == false
	// Missing layer with non-empty session -> fallback to latest staged with explicit flags.
	ir_fb := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result',
		'{"layer_id":"S999"}', epoch, 'pl-ir-fb', mut nil_ctx)
	ir_fb_obj := payload_expect_ok(ir_fb, 'inspect_result')
	assert (ir_fb_obj['fallback_used'] or { json2.Any(false) }).bool() == true
	assert (ir_fb_obj['requested_layer_id'] or { json2.Any('') }).str() == 'S999'
	assert (ir_fb_obj['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert ir_fb.preview_layer_id == 'S1'
	// Empty session missing layer -> error payload.
	mut empty_sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-inspect-empty'
	}
	ir_miss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut empty_sess, 'inspect_result',
		'{"layer_id":"S999"}', epoch, 'pl-ir-miss', mut nil_ctx)
	payload_expect_err(ir_miss, 'inspect_result', 'layer_not_found')

	// ask_user payload/option limits.
	many_opts := '["1","2","3","4","5","6","7","8","9","10"]'
	au_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'ask_user',
		'{"question":"Pick one?","options":${many_opts},"allow_free_text":false}', epoch,
		'pl-au-ok', mut nil_ctx)
	au_obj := payload_expect_ok(au_ok, 'ask_user')
	assert (au_obj['status'] or { json2.Any('') }).str() == 'waiting_user'
	assert au_ok.pause_for_user == true
	assert au_ok.ask_options.len == 8, 'expected 8-option cap, got ${au_ok.ask_options.len}'
	assert au_ok.ask_options[0] == '1' && au_ok.ask_options[7] == '8'
	assert !au_ok.allow_free_text
	assert au_ok.ask_question == 'Pick one?'
	assert au_ok.summary == 'Asking user for clarification'
	au_default := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'ask_user',
		'{"question":"Free?","options":["A",""," B "],"allow_free_text":"yes"}', epoch,
		'pl-au-def', mut nil_ctx)
	au_def_obj := payload_expect_ok(au_default, 'ask_user')
	assert (au_def_obj['status'] or { json2.Any('') }).str() == 'waiting_user'
	assert au_default.allow_free_text == true
	assert au_default.ask_options == ['A', 'B']
	au_miss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'ask_user', '{"question":"   "}',
		epoch, 'pl-au-miss', mut nil_ctx)
	payload_expect_err(au_miss, 'ask_user', 'missing_question')
}

fn test_web_disabled_and_skill_payload_contracts() {
	mut irh, mut agent_st := payload_new_wired_agent_env()
	epoch := image_routes.get_image_interrupt_epoch(mut irh)
	mut sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-skills-payload'
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut disabled_ctx, tmp_disabled := payload_make_web_ctx(false, '', '')
	defer {
		os.rmdir_all(tmp_disabled) or {}
	}
	// Disabled web tools must fail closed with stable error_code + payload.
	ws_dis := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_search', '{"query":"q"}', epoch,
		'pl-ws-dis', mut disabled_ctx)
	ws_dis_obj := payload_expect_err(ws_dis, 'web_search', 'web_tools_disabled')
	assert (ws_dis_obj['error_code'] or { json2.Any('') }).str() == 'web_tools_disabled'
	wf_dis := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_fetch', '{"url":"http://x/"}',
		epoch, 'pl-wf-dis', mut disabled_ctx)
	payload_expect_err(wf_dis, 'web_fetch', 'web_tools_disabled')

	// Enabled but unconfigured backend must enter the enabled path and fail closed.
	mut enabled_ctx, tmp_enabled := payload_make_web_ctx(true, '', '')
	defer {
		os.rmdir_all(tmp_enabled) or {}
	}
	ws_en := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_search', '{"query":"q"}', epoch,
		'pl-ws-en', mut enabled_ctx)
	assert !ws_en.ok, 'web_search with empty searxng_url must fail closed'
	assert ws_en.error_code.len > 0 && ws_en.error_code != 'web_tools_disabled'
	ws_en_obj := payload_decode_obj(ws_en.result_json)
	assert (ws_en_obj['success'] or { json2.Any(false) }).bool() == false
	assert (ws_en_obj['ok'] or { json2.Any(false) }).bool() == false
	assert ws_en.summary.contains('Web search failed:')

	// Skill tools payload contract + negative cases (isolated skills file).
	old_env := os.getenv('ES_AGENT_SKILLS_PATH')
	tmp_path := os.join_path(os.temp_dir(), 'esv_all_tools_skills_payload_${os.getpid()}.json')
	os.rm(tmp_path) or {}
	os.setenv('ES_AGENT_SKILLS_PATH', tmp_path, true)
	old_skills_cfg := agent_st.skills_cfg
	agent_st.skills_cfg = image_agent.AgentSkillsConfig{
		path: tmp_path
	}
	defer {
		agent_st.skills_cfg = old_skills_cfg
		if old_env.len == 0 {
			os.unsetenv('ES_AGENT_SKILLS_PATH')
		} else {
			os.setenv('ES_AGENT_SKILLS_PATH', old_env, true)
		}
		os.rm(tmp_path) or {}
	}
	ls := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_skills', '{}', epoch, 'pl-sk-ls',
		mut nil_ctx)
	ls_obj := payload_expect_ok(ls, 'list_skills')
	skills_arr := (ls_obj['skills'] or { json2.Any([]json2.Any{}) }).as_array()
	assert (ls_obj['count'] or { json2.Any(0) }).int() == skills_arr.len
	assert (ls_obj['count'] or { json2.Any(0) }).int() >= 8
	assert ls.summary == 'Listed ${skills_arr.len} agent skill(s)'
	mut base_ids := map[string]bool{}
	for item in skills_arr {
		sm := item.as_map()
		id := (sm['id'] or { json2.Any('') }).str()
		base_ids[id] = true
		assert (sm['title'] or { json2.Any('') }).str().len > 0 && (sm['summary'] or { json2.Any('') }).str().len > 0
		assert (sm['source'] or { json2.Any('') }).str() == 'base'
	}
	for required_id in ['localized_masked_inpaint', 'background_swap', 'geometry_and_alignment',
		'overlay_text_svg_last', 'final_upscale_detail'] {
		assert required_id in base_ids, 'list_skills missing base skill ${required_id}'
	}
	ls_tag := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_skills', '{"tag":"inpaint"}',
		epoch, 'pl-sk-tag', mut nil_ctx)
	ls_tag_obj := payload_expect_ok(ls_tag, 'list_skills')
	assert (ls_tag_obj['count'] or { json2.Any(0) }).int() == 1
	assert ((ls_tag_obj['skills'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()['id'] or { json2.Any('') }).str() == 'localized_masked_inpaint'

	rs := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'read_skill',
		'{"id":"localized_masked_inpaint"}', epoch, 'pl-sk-read', mut nil_ctx)
	rs_obj := payload_expect_ok(rs, 'read_skill')
	rs_skill := (rs_obj['skill'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (rs_skill['id'] or { json2.Any('') }).str() == 'localized_masked_inpaint'
	assert (rs_skill['title'] or { json2.Any('') }).str() == 'Localized Masked Inpaint'
	assert (rs_skill['body'] or { json2.Any('') }).str().contains('run_selection_mask')
	assert (rs_skill['source'] or { json2.Any('') }).str() == 'base'
	assert (rs_skill['tags'] or { json2.Any([]json2.Any{}) }).as_array().len >= 1
	assert rs.summary == 'Read skill localized_masked_inpaint (base)'
	rs_badid := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'read_skill', '{"id":"../etc"}',
		epoch, 'pl-sk-badid', mut nil_ctx)
	rs_badid_obj := payload_expect_err(rs_badid, 'read_skill', 'invalid_skill_id')
	assert (rs_badid_obj['id'] or { json2.Any('') }).str() == '../etc'
	rs_miss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'read_skill', '{"id":"missing_id"}',
		epoch, 'pl-sk-miss', mut nil_ctx)
	rs_miss_obj := payload_expect_err(rs_miss, 'read_skill', 'skill_not_found')
	assert (rs_miss_obj['id'] or { json2.Any('') }).str() == 'missing_id'
	assert (rs_miss_obj['available_ids'] or { json2.Any([]json2.Any{}) }).as_array().len >= 8

	ss_badscope := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"ok_id","title":"T","summary":"S","body":"B","scope":"bogus"}', epoch,
		'pl-sk-scope', mut nil_ctx)
	ss_badscope_obj := payload_expect_err(ss_badscope, 'save_skill', 'invalid_skill_scope')
	assert (ss_badscope_obj['scope'] or { json2.Any('') }).str() == 'bogus'
	ss_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"ok_id","summary":"S","body":"B"}', epoch, 'pl-sk-bad', mut nil_ctx)
	ss_bad_obj := payload_expect_err(ss_bad, 'save_skill', 'invalid_skill')
	assert (ss_bad_obj['reason'] or { json2.Any('') }).str().trim_space().len > 0
	ss_base := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"background_swap","title":"T","summary":"S","body":"B"}', epoch, 'pl-sk-base',
		mut nil_ctx)
	ss_base_obj := payload_expect_err(ss_base, 'save_skill', 'readonly_base_skill')
	assert (ss_base_obj['id'] or { json2.Any('') }).str() == 'background_swap'

	ss_sess := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"pl_sess_sk","title":"Pl Sess","summary":"Sum","body":"Body text","tags":["alpha","beta"]}',
		epoch, 'pl-sk-ss-sess', mut nil_ctx)
	ss_sess_obj := payload_expect_ok(ss_sess, 'save_skill')
	assert (ss_sess_obj['scope'] or { json2.Any('') }).str() == 'session'
	assert (ss_sess_obj['emitted'] or { json2.Any(false) }).bool() == true
	ss_skill := (ss_sess_obj['skill'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (ss_skill['id'] or { json2.Any('') }).str() == 'pl_sess_sk'
	assert (ss_skill['title'] or { json2.Any('') }).str() == 'Pl Sess'
	assert (ss_skill['summary'] or { json2.Any('') }).str() == 'Sum'
	assert (ss_skill['body'] or { json2.Any('') }).str() == 'Body text'
	assert (ss_skill['source'] or { json2.Any('') }).str() == 'session'
	assert (ss_skill['tags'] or { json2.Any([]json2.Any{}) }).as_array().len == 2
	ss_ui := payload_decode_obj(ss_sess.ui_action_json)
	assert (ss_ui['action'] or { json2.Any('') }).str() == 'save_skill'
	assert ((ss_ui['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['id'] or { json2.Any('') }).str() == 'pl_sess_sk'
	assert sess.client_skills_json.contains('pl_sess_sk')
	assert ss_sess.summary == 'Saved session skill pl_sess_sk'
	ls_sess_filter := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_skills',
		'{"source":"session"}', epoch, 'pl-sk-filter', mut nil_ctx)
	ls_sess_obj := payload_expect_ok(ls_sess_filter, 'list_skills')
	assert (ls_sess_obj['count'] or { json2.Any(0) }).int() == 1
	assert ((ls_sess_obj['skills'] or { json2.Any([]json2.Any{}) }).as_array()[0].as_map()['id'] or { json2.Any('') }).str() == 'pl_sess_sk'

	ss_srv := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"pl_srv_sk","title":"Pl Srv","summary":"S","body":"B","scope":"server"}',
		epoch, 'pl-sk-ss-srv', mut nil_ctx)
	ss_srv_obj := payload_expect_err(ss_srv, 'save_skill', 'forbidden_skill_scope')
	assert (ss_srv_obj['scope'] or { json2.Any('') }).str() == 'server'
	assert ss_srv.ui_action_json.len == 0
	assert image_agent.load_server_agent_skills(mut agent_st).len == 0

	ds_sess := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"pl_sess_sk","scope":"session"}', epoch, 'pl-sk-ds-sess', mut nil_ctx)
	ds_sess_obj := payload_expect_ok(ds_sess, 'delete_skill')
	assert (ds_sess_obj['scope'] or { json2.Any('') }).str() == 'session'
	assert (ds_sess_obj['deleted'] or { json2.Any(false) }).bool() == true
	assert (ds_sess_obj['id'] or { json2.Any('') }).str() == 'pl_sess_sk'
	assert (ds_sess_obj['emitted'] or { json2.Any(false) }).bool() == true
	ds_ui := payload_decode_obj(ds_sess.ui_action_json)
	assert (ds_ui['action'] or { json2.Any('') }).str() == 'delete_skill'
	assert ((ds_ui['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['id'] or { json2.Any('') }).str() == 'pl_sess_sk'
	ds_sess_miss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"pl_sess_sk","scope":"session"}', epoch, 'pl-sk-ds-miss', mut nil_ctx)
	ds_miss_obj := payload_expect_err(ds_sess_miss, 'delete_skill', 'skill_not_found')
	assert (ds_miss_obj['scope'] or { json2.Any('') }).str() == 'session' && (ds_miss_obj['id'] or { json2.Any('') }).str() == 'pl_sess_sk'
	ds_srv := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"pl_srv_sk","scope":"server"}', epoch, 'pl-sk-ds-srv', mut nil_ctx)
	ds_srv_obj := payload_expect_err(ds_srv, 'delete_skill', 'forbidden_skill_scope')
	assert (ds_srv_obj['scope'] or { json2.Any('') }).str() == 'server'
	assert image_agent.load_server_agent_skills(mut agent_st).len == 0
	ds_base := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"localized_masked_inpaint","scope":"session"}', epoch, 'pl-sk-ds-base', mut
		nil_ctx)
	ds_base_obj := payload_expect_err(ds_base, 'delete_skill', 'readonly_base_skill')
	assert (ds_base_obj['id'] or { json2.Any('') }).str() == 'localized_masked_inpaint'
	ds_badid := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"../etc","scope":"session"}', epoch, 'pl-sk-ds-badid', mut nil_ctx)
	ds_badid_obj := payload_expect_err(ds_badid, 'delete_skill', 'invalid_skill_id')
	assert (ds_badid_obj['id'] or { json2.Any('') }).str() == '../etc'
}
