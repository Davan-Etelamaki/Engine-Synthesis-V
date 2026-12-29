// Scope: Ruthless end-to-end behavioral verification for all 19 AI Edit Agent tools + done salvage.
// Targets: execute_agent_tool_call_with_ctx, batch atomic rollback, verify_debt multi-step clearing,
//          json2.Null optional params, alpha-only cutout diff, SVG sanitization, and pixel-level oracles.
// Invariants: real pixel/dimension/state verification on rich multi-color/alpha/masked canvases with zero stubs.
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import math
import net
import os
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.web_tools

fn beh_emit_tool_receipt(tool_name string, test_name string) {
	dir := os.getenv('ESV_BEHAVIORAL_RECEIPT_DIR')
	if dir.len == 0 {
		return
	}
	os.mkdir_all(dir) or { panic('failed to create receipt dir ${dir}: ${err}') }
	path := os.join_path(dir, 'image_agent_tools.receipt')
	mut f := os.open_append(path) or { panic('failed to open receipt ${path}: ${err}') }
	f.writeln('PASS|agent_tool|${tool_name}|${test_name}') or {
		f.close()
		panic('failed to write receipt ${path}: ${err}')
	}
	f.close()
}

fn beh_make_rich_quadrant_rgba(w int, h int) []u8 {
	mut rgba := []u8{len: w * h * 4, init: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			if y < h / 2 && x < w / 2 {
				// Top-left: vivid coral red (235, 45, 35)
				rgba[idx] = 235
				rgba[idx + 1] = 45
				rgba[idx + 2] = 35
			} else if y < h / 2 && x >= w / 2 {
				// Top-right: emerald green (30, 195, 65)
				rgba[idx] = 30
				rgba[idx + 1] = 195
				rgba[idx + 2] = 65
			} else if y >= h / 2 && x < w / 2 {
				// Bottom-left: royal blue (25, 70, 225)
				rgba[idx] = 25
				rgba[idx + 1] = 70
				rgba[idx + 2] = 225
			} else {
				// Bottom-right: warm gold with clipped highlight/shadow patches
				if x >= (3 * w) / 4 && y >= (3 * h) / 4 {
					rgba[idx] = 255
					rgba[idx + 1] = 255
					rgba[idx + 2] = 255
				} else if x < (5 * w) / 8 && y < (5 * h) / 8 {
					rgba[idx] = 0
					rgba[idx + 1] = 0
					rgba[idx + 2] = 0
				} else {
					rgba[idx] = 245
					rgba[idx + 1] = 205
					rgba[idx + 2] = 30
				}
			}
			rgba[idx + 3] = 255
		}
	}
	return rgba
}

fn beh_make_high_contrast_shapes_rgba(w int, h int) []u8 {
	mut rgba := []u8{len: w * h * 4, init: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			in_box := x >= w / 4 && x < (3 * w) / 4 && y >= h / 4 && y < (3 * h) / 4
			if in_box {
				rgba[idx] = 245
				rgba[idx + 1] = 240
				rgba[idx + 2] = 230
			} else {
				rgba[idx] = 15
				rgba[idx + 1] = 20
				rgba[idx + 2] = 30
			}
			rgba[idx + 3] = 255
		}
	}
	return rgba
}

fn beh_make_session(sid string, rgba []u8, w int, h int) image_agent.ImageAgentSession {
	png := imaging.encode_png(rgba, w, h, 4) or { panic('encode_png failed: ${err}') }
	b64 := base64.encode(png)
	return image_agent.ImageAgentSession{
		session_id:         sid
		base_width:         w
		base_height:        h
		base_image_b64:     b64
		original_image_b64: b64
		base_rgba:          rgba.clone()
	}
}

fn beh_decode_obj(raw string) map[string]json2.Any {
	return infra.decode_json_object(raw) or { panic('expected JSON object, got: ${raw} (${err})') }
}

fn beh_decode_b64_rgba(b64 string, tag string) ([]u8, int, int) {
	dec := image_routes.decode_bounded_image_b64(b64, tag) or { panic('${tag}: ${err}') }
	rgba := image_routes.to_rgba_u8(dec) or { panic('${tag}: ${err}') }
	return rgba, dec.width, dec.height
}

fn beh_region_mean_luma(rgba []u8, w int, x0 int, y0 int, x1 int, y1 int) f64 {
	mut sum := 0.0
	mut n := 0
	for y := y0; y < y1; y++ {
		for x := x0; x < x1; x++ {
			idx := (y * w + x) * 4
			sum += 0.299 * f64(rgba[idx]) + 0.587 * f64(rgba[idx + 1]) + 0.114 * f64(rgba[idx + 2])
			n++
		}
	}
	return if n > 0 { sum / f64(n) } else { 0.0 }
}

fn beh_start_loopback_http(handler fn (string) string) !(u16, &net.TcpListener, thread) {
	mut listener := net.listen_tcp(.ip, '127.0.0.1:0')!
	addr := listener.addr()!
	port := addr.port()!
	t := spawn fn (mut l net.TcpListener, h fn (string) string) {
		for {
			mut conn := l.accept() or { break }
			mut buf := []u8{len: 8192}
			n := conn.read(mut buf) or { 0 }
			req := if n > 0 { buf[..n].bytestr() } else { '' }
			resp := h(req)
			conn.write_string(resp) or {}
			conn.close() or {}
		}
	}(mut listener, handler)
	return port, listener, t
}

@[heap]
struct BehMockDiffCapture {
mut:
	calls        int
	prompt       string
	seed         i64
	has_init_img bool
	has_mask_img bool
	strength     f32
	width        int
	height       int
}

fn beh_new_wired_agent_env() (&image_routes.ImageRoutesHandler, &image_agent.ImageAgentRouteState) {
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
	agent_st.preprocess_image_fn = fn [mut img_ref] (img_b64 string, kind core.PreprocessorKind, params core.PreprocParams, entry_epoch i64) !([]u8, string, string) {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return []u8{}, 'image_engine_unavailable', 'image_engine_unavailable'
		}
		if image_routes.get_image_interrupt_epoch(mut img_ref) != entry_epoch {
			return []u8{}, 'cancelled', 'cancelled before preprocess'
		}
		mut st := img_ref.image_state
		st.mu.@lock()
		defer {
			st.mu.unlock()
		}
		enc := st.engine.preprocess_image(img_b64, kind, params) or {
			image_routes.update_image_health_snapshot_locked(st)
			return err
		}
		image_routes.update_image_health_snapshot_locked(st)
		return enc.data, '', ''
	}
	agent_st.image_engine_ready_fn = fn [img_ref] () bool {
		return img_ref.image_state != unsafe { nil } && img_ref.image_state.engine != unsafe { nil }
	}
	agent_st.resolve_diff_model_fn = fn [mut img_ref] (req_m string, sess_m string) (string, string, string, string, string) {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return '', '', '', '[]', 'image_engine_unavailable'
		}
		mut st := img_ref.image_state
		st.mu.@lock()
		defer {
			st.mu.unlock()
		}
		prev := st.engine.health_summary().active_model.trim_space()
		name, arch := image_agent.resolve_agent_diffusion_model(req_m, sess_m, st.engine) or {
			avail := '[${st.engine.list_models().map(infra.jstr(it.name)).join(',')}]'
			return '', '', prev, avail, err.msg()
		}
		return name, arch, prev, '', ''
	}
	agent_st.diffusion_list_loras_fn = fn [img_ref] () []engine.LoraInfo {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return []engine.LoraInfo{}
		}
		return img_ref.image_state.engine.list_loras()
	}
	agent_st.diffusion_list_cns_fn = fn [img_ref] () []engine.ControlNetInfo {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return []engine.ControlNetInfo{}
		}
		return img_ref.image_state.engine.list_controlnets()
	}
	agent_st.diffusion_generate_fn = fn [mut img_ref] (req &core.ImageGenRequest) !engine.ImageGenResult {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return error('image_engine_unavailable')
		}
		return img_ref.image_state.engine.generate(req)!
	}
	agent_st.diffusion_edit_fn = fn [mut img_ref] (req core.ImageEditRequest) !engine.ImageGenResult {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return error('image_engine_unavailable')
		}
		return img_ref.image_state.engine.edit(req)!
	}
	agent_st.diffusion_active_model_fn = fn [img_ref] () string {
		if img_ref.image_state == unsafe { nil } || img_ref.image_state.engine == unsafe { nil } {
			return ''
		}
		return img_ref.image_state.engine.health_summary().active_model
	}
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

fn test_behavioral_catalog_and_layer_stack_rich_state() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	assert image_agent.image_agent_known_tool_names.len == 19
	schemas := image_agent.image_agent_tool_schemas_json_ex(true, true)
	for name in image_agent.image_agent_known_tool_names {
		assert schemas.contains('"name":"${name}"'), 'schema missing known tool ${name}'
	}

	// Preserve and restore owned catalog snapshot.
	old_snap := image_routes.read_image_catalog_snapshot(mut irh)
	defer {
		mut st := irh.image_state
		st.catalog_mu.@lock()
		st.catalog_snap = old_snap
		st.catalog_mu.unlock()
	}
	mut st := irh.image_state
	st.catalog_mu.@lock()
	st.catalog_snap = image_routes.ImageCatalogSnapshot{
		enabled:            true
		active_model:       'Beh-SDXL-Base.safetensors'
		active_arch:        'sdxl'
		models_json:        '{"models":[{"name":"Beh-SDXL-Base.safetensors","arch":"sdxl","loaded":true}]}'
		controlnets_json:   '{"controlnets":[{"name":"cn-canny-sdxl.safetensors","arch":"sdxl"}]}'
		loras_json:         '{"loras":[{"name":"detail-enhancer.safetensors","arch":"sdxl"}]}'
		preprocessors_json: '{"preprocessors":[{"name":"canny","ready":true},{"name":"sobel","ready":true}]}'
	}
	st.catalog_mu.unlock()

	rgba := beh_make_rich_quadrant_rgba(64, 64)
	mut sess := beh_make_session('beh-catalog-stack', rgba, 64, 64)
	sess.active_model = 'Beh-SDXL-Base.safetensors'
	sess.client_undo_depth = 4
	sess.client_redo_depth = 1
	sess.client_snapshot_names = ['initial', 'color_pass']
	sess.client_active_layer_id = 'L1'
	sess.client_layers_json = '[{"id":"L0","name":"Background","kind":"image","visible":true,"opacity":1.0,"blend":"normal","is_base":true},{"id":"L1","name":"Overlay","kind":"image","visible":true,"opacity":0.8,"blend":"multiply","active":true,"has_mask":true}]'
	sess.client_layers_sum = 'L0:Background, L1:Overlay'
	// Attach a real 64x64 mask and stage one layer.
	mask_png := imaging.encode_png(rgba, 64, 64, 4) or { panic(err) }
	sess.mask_b64 = base64.encode(mask_png)
	_ = sess.stage_layer('Warm Grade', 'image', rgba, 64, 64, 'base') or { panic(err) }

	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// 1. list_assets
	la := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_assets', '{}', epoch, 'beh-la', mut
		nil_ctx)
	assert la.ok, 'list_assets failed: ${la.result_json}'
	la_obj := beh_decode_obj(la.result_json)
	assert (la_obj['enabled'] or { json2.Any(false) }).bool() == true
	assert (la_obj['active_model'] or { json2.Any('') }).str() == 'Beh-SDXL-Base.safetensors'
	assert (la_obj['active_arch'] or { json2.Any('') }).str() == 'sdxl'
	assert la.result_json.contains('cn-canny-sdxl.safetensors')
	assert la.result_json.contains('detail-enhancer.safetensors')
	beh_emit_tool_receipt('list_assets', 'test_behavioral_catalog_and_layer_stack_rich_state')

	// 2. inspect_layer_stack
	ils := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_layer_stack', '{}', epoch,
		'beh-ils', mut nil_ctx)
	assert ils.ok, 'inspect_layer_stack failed: ${ils.result_json}'
	ils_obj := beh_decode_obj(ils.result_json)
	assert (ils_obj['base_width'] or { json2.Any(0) }).int() == 64
	assert (ils_obj['base_height'] or { json2.Any(0) }).int() == 64
	assert (ils_obj['has_mask'] or { json2.Any(false) }).bool() == true
	assert (ils_obj['has_selection'] or { json2.Any(true) }).bool() == false
	staged_arr := (ils_obj['staged_layers'] or { json2.Any([]json2.Any{}) }).as_array()
	assert staged_arr.len == 1
	ss_map := (ils_obj['studio_state'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (ss_map['undo_depth'] or { json2.Any(0) }).int() == 4
	assert (ss_map['redo_depth'] or { json2.Any(0) }).int() == 1
	assert (ss_map['working_layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (ss_map['active_layer_id'] or { json2.Any('') }).str() == 'L1'
	beh_emit_tool_receipt('inspect_layer_stack', 'test_behavioral_catalog_and_layer_stack_rich_state')
}

fn test_behavioral_multistep_selection_ops_inspect_analyze_workflow() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	w := 128
	h := 128
	base_rgba := beh_make_rich_quadrant_rgba(w, h)
	mut sess := beh_make_session('beh-multistep', base_rgba, w, h)
	sess.client_layers_json = '[{"id":"L0","name":"Base","kind":"image","visible":true,"opacity":1.0,"blend":"normal","is_base":true}]'
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// Step 1: run_selection_mask on top-left quadrant (x1=0, y1=0, x2=0.5, y2=0.5)
	sel_out := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_selection_mask',
		'{"label":"TL Mask","ops":[{"op":"sel.shape","mode":"rect","params":{"x1":0.0,"y1":0.0,"x2":0.5,"y2":0.5}}]}',
		epoch, 'beh-sel', mut nil_ctx)
	assert sel_out.ok, 'run_selection_mask failed: ${sel_out.result_json}'
	sel_obj := beh_decode_obj(sel_out.result_json)
	assert (sel_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (sel_obj['kind'] or { json2.Any('') }).str() == 'mask'
	assert (sel_obj['selection_active'] or { json2.Any(false) }).bool() == true
	cov := (sel_obj['selection_coverage'] or { json2.Any(0.0) }).f64()
	assert cov > 0.22 && cov < 0.28, 'expected ~0.25 selection coverage, got ${cov}'
	sel_staged := sel_out.staged_layer or { panic('expected staged mask S1') }
	sel_rgba, sw, sh := beh_decode_b64_rgba(sel_staged.png_b64, 'beh_sel_mask')
	assert sw == w && sh == h
	// Verify mask polarity: (16,16) selected (255), (96,96) unselected (0).
	assert sel_rgba[(16 * w + 16) * 4] >= 250
	assert sel_rgba[(96 * w + 96) * 4] <= 5

	// Step 2: run_deterministic_ops restricted to active selection (darken top-left only)
	ops_out := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_deterministic_ops',
		'{"label":"Darken TL","ops":[{"op":"tone.hsl","use_selection":true,"params":{"lightness":-0.45,"saturation":-0.5}}]}',
		epoch, 'beh-ops', mut nil_ctx)
	assert ops_out.ok, 'run_deterministic_ops failed: ${ops_out.result_json}'
	ops_obj := beh_decode_obj(ops_out.result_json)
	assert (ops_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (ops_obj['is_noop'] or { json2.Any(true) }).bool() == false
	assert (ops_obj['changed_pct'] or { json2.Any(0.0) }).f64() > 20.0
	assert (ops_obj['changed_outside_mask_pct'] or { json2.Any(-1.0) }).f64() == 0.0, 'mask leakage detected: ${ops_out.result_json}'
	s2_staged := ops_out.staged_layer or { panic('expected staged S2') }
	s2_rgba, s2w, s2h := beh_decode_b64_rgba(s2_staged.png_b64, 'beh_s2')
	assert s2w == w && s2h == h
	base_tl_luma := beh_region_mean_luma(base_rgba, w, 4, 4, 60, 60)
	s2_tl_luma := beh_region_mean_luma(s2_rgba, w, 4, 4, 60, 60)
	assert s2_tl_luma < base_tl_luma - 20.0, 'expected TL luma drop, base=${base_tl_luma} s2=${s2_tl_luma}'
	// Top-right (emerald green) must remain untouched.
	tr_idx := (20 * w + 96) * 4
	assert s2_rgba[tr_idx] == 30 && s2_rgba[tr_idx + 1] == 195 && s2_rgba[tr_idx + 2] == 65

	// Step 3a: inspect_result with grid=true, grid_step=0.25, diff_overlay=true
	ir_full := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result',
		'{"layer_id":"S2","grid":true,"grid_step":0.25,"diff_overlay":true}', epoch, 'beh-ir-full',
		mut nil_ctx)
	assert ir_full.ok, 'inspect_result full failed: ${ir_full.result_json}'
	ir_obj := beh_decode_obj(ir_full.result_json)
	assert (ir_obj['layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (ir_obj['grid_overlay'] or { json2.Any(false) }).bool() == true
	assert math.abs((ir_obj['grid_step'] or { json2.Any(0.0) }).f64() - 0.25) < 0.01
	assert (ir_obj['diff_overlay_attached'] or { json2.Any(false) }).bool() == true
	assert ir_full.extra_visuals.len >= 1, 'expected diff_overlay visual attachment'
	assert 'fit_critic' in ir_obj, 'missing fit_critic in inspect_result'
	assert 'severity_slots' in ir_obj, 'missing severity_slots in inspect_result'
	assert ir_full.preview_thumb_b64 != s2_staged.thumb_b64, 'grid=true must actually draw onto preview'

	// Step 3b: inspect_result with region=[0,0,0.5,0.5], grid=true, diff_overlay=true
	ir_crop := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result',
		'{"layer_id":"S2","region":[0.0,0.0,0.5,0.5],"grid":true,"diff_overlay":true}', epoch,
		'beh-ir-crop', mut nil_ctx)
	assert ir_crop.ok, 'inspect_result crop failed: ${ir_crop.result_json}'
	crop_obj := beh_decode_obj(ir_crop.result_json)
	assert (crop_obj['crop_width'] or { json2.Any(0) }).int() == 64
	assert (crop_obj['crop_height'] or { json2.Any(0) }).int() == 64
	cm := (crop_obj['coordinate_mapping'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (cm['origin_x'] or { json2.Any(-1) }).int() == 0
	assert (cm['origin_y'] or { json2.Any(-1) }).int() == 0
	assert math.abs((cm['scale_x'] or { json2.Any(0.0) }).f64() - 1.0) < 0.01
	assert 'metrology_passed' in crop_obj
	_, cw, ch := beh_decode_b64_rgba(ir_crop.preview_thumb_b64, 'beh_ir_crop_png')
	assert cw == 64 && ch == 64

	// Step 3c: inspect_result multi-layer sweep
	ir_sweep := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result',
		'{"layer_ids":["base","S2"]}', epoch, 'beh-ir-sweep', mut nil_ctx)
	assert ir_sweep.ok, 'inspect_result sweep failed: ${ir_sweep.result_json}'
	assert ir_sweep.preview_layer_id == 'sweep'

	// Step 4a: analyze_image_region on base with exact RGB sample_point + quality_audit
	an_base := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'analyze_image_region',
		'{"layer_id":"base","region":[0.0,0.0,0.5,0.5],"sample_point":[0.25,0.25],"sample_radius":1}',
		epoch, 'beh-an-base', mut nil_ctx)
	assert an_base.ok, 'analyze_image_region base failed: ${an_base.result_json}'
	an_obj := beh_decode_obj(an_base.result_json)
	assert math.abs((an_obj['mean_r'] or { json2.Any(0.0) }).f64() - 235.0) < 1.0
	assert math.abs((an_obj['mean_g'] or { json2.Any(0.0) }).f64() - 45.0) < 1.0
	assert math.abs((an_obj['mean_b'] or { json2.Any(0.0) }).f64() - 35.0) < 1.0
	sc := (an_obj['sampled_color'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (sc['ok'] or { json2.Any(false) }).bool() == true
	assert (sc['hex'] or { json2.Any('') }).str() == '#EB2D23'
	sc_rgb := (sc['rgb'] or { json2.Any([]json2.Any{}) }).as_array()
	assert sc_rgb.len == 3 && sc_rgb[0].int() == 235 && sc_rgb[1].int() == 45 && sc_rgb[2].int() == 35
	qa := (an_obj['quality_audit'] or { json2.Any(map[string]json2.Any{}) }).as_map()
	assert (qa['ok'] or { json2.Any(false) }).bool() == true
	assert (qa['highlights_clipped_pct'] or { json2.Any(0.0) }).f64() > 5.0
	qa_warns := (qa['warnings'] or { json2.Any([]json2.Any{}) }).as_array()
	mut saw_hi_warn := false
	for wv in qa_warns {
		if wv.str() == 'highlights_clipped' {
			saw_hi_warn = true
		}
	}
	assert saw_hi_warn, 'expected highlights_clipped warning in quality_audit: ${an_base.result_json}'

	// Step 4b: analyze_image_region on S2 verifies untouched TR quadrant exact RGB
	an_s2_tr := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'analyze_image_region',
		'{"layer_id":"S2","region":[0.5,0.0,1.0,0.5],"sample_point":[0.75,0.25],"sample_radius":1}',
		epoch, 'beh-an-s2', mut nil_ctx)
	assert an_s2_tr.ok, 'analyze_image_region S2 failed: ${an_s2_tr.result_json}'
	sc2 := (beh_decode_obj(an_s2_tr.result_json)['sampled_color'] or {
		json2.Any(map[string]json2.Any{})
	}).as_map()
	assert (sc2['hex'] or { json2.Any('') }).str() == '#1EC341'

	// Clear selection mask via sel.modify mode=clear
	clr := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_selection_mask',
		'{"ops":[{"op":"sel.modify","mode":"clear"}]}', epoch, 'beh-sel-clr', mut nil_ctx)
	assert clr.ok && sess.selection_b64.len == 0
	beh_emit_tool_receipt('run_selection_mask', 'test_behavioral_multistep_selection_ops_inspect_analyze_workflow')
	beh_emit_tool_receipt('run_deterministic_ops', 'test_behavioral_multistep_selection_ops_inspect_analyze_workflow')
	beh_emit_tool_receipt('inspect_result', 'test_behavioral_multistep_selection_ops_inspect_analyze_workflow')
	beh_emit_tool_receipt('analyze_image_region', 'test_behavioral_multistep_selection_ops_inspect_analyze_workflow')
}

fn test_behavioral_preprocessor_diffusion_and_upscale() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	mut st_ref := irh.image_state
	st_ref.mu.@lock()
	old_eng := st_ref.engine
	old_enabled := st_ref.enabled
	st_ref.mu.unlock()

	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	model_name := 'Beh-SDXL-Mock.safetensors'
	// Produce a distinct multi-color mock output so pixel diff is guaranteed non-zero.
	mock_out_rgba := beh_make_rich_quadrant_rgba(64, 64)
	mut cap := &BehMockDiffCapture{}
	mock_gen := fn [mut cap, mock_out_rgba] (plan core.WorkflowPlan, seed i64, init_img ?core.DecodedPixels, mask_img ?core.DecodedPixels, refs []core.EncodedImage, strength f32, idx int) !core.EncodedImage {
		cap.calls++
		cap.prompt = plan.prompt
		cap.seed = seed
		cap.has_init_img = init_img != none
		cap.has_mask_img = mask_img != none
		cap.strength = strength
		if plan.stages.len > 0 {
			cap.width = plan.stages[0].width
			cap.height = plan.stages[0].height
		}
		return imaging.encode_image(mock_out_rgba, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend(model_name, engine.RegisteredBackend{
		arch:        .sdxl
		name:        model_name
		generate_fn: mock_gen
	}) or { panic(err) }
	_ = eng.load_model(model_name) or { panic(err) }
	image_routes.configure_image_engine_with_opts(mut irh.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		mut s_restore := irh.image_state
		s_restore.mu.@lock()
		s_restore.engine = old_eng
		s_restore.enabled = old_enabled
		image_routes.update_image_health_snapshot_locked(s_restore)
		image_routes.update_image_catalog_snapshot_locked(s_restore)
		s_restore.mu.unlock()
	}

	shape_rgba := beh_make_high_contrast_shapes_rgba(64, 64)
	mut sess := beh_make_session('beh-pre-diff-up', shape_rgba, 64, 64)
	sess.active_model = model_name
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// 1. run_preprocessor_preview: canny, softedge, lineart real edge detection
	for pre in ['canny', 'softedge', 'lineart'] {
		p_args := if pre == 'lineart' {
			'{"preprocessor":"lineart","gain":4.0}'
		} else {
			'{"preprocessor":"${pre}","low_thresh":0.1,"high_thresh":0.3}'
		}
		p_out := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
			p_args, epoch, 'beh-pre-${pre}', mut nil_ctx)
		assert p_out.ok, 'run_preprocessor_preview(${pre}) failed: ${p_out.result_json}'
		p_st := p_out.staged_layer or { panic('expected staged preview for ${pre}') }
		p_rgba, pw, ph := beh_decode_b64_rgba(p_st.png_b64, 'beh_${pre}')
		assert pw == 64 && ph == 64
		// Verify edges along x=16 boundary vs flat center (32,32) and flat corner (4,4).
		mut edge_max := 0
		for dx := 14; dx <= 18; dx++ {
			v := int(p_rgba[(32 * pw + dx) * 4])
			if v > edge_max {
				edge_max = v
			}
		}
		flat_center := int(p_rgba[(32 * pw + 32) * 4])
		flat_corner := int(p_rgba[(4 * pw + 4) * 4])
		assert edge_max > flat_center + 40 && edge_max > flat_corner + 40, '${pre}: weak edges edge_max=${edge_max} center=${flat_center} corner=${flat_corner}'
	}
	// Invalid preprocessor + invalid threshold range fail closed.
	bad_pre := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"none"}', epoch, 'beh-pre-bad', mut nil_ctx)
	assert !bad_pre.ok && bad_pre.error_code == 'invalid_preprocessor'
	bad_thr := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","low_thresh":0.8,"high_thresh":0.2}', epoch, 'beh-pre-thr', mut
		nil_ctx)
	assert !bad_thr.ok && bad_thr.error_code == 'invalid_threshold'

	// 2. run_diffusion_edit with selection mask, then with ignore_selection=true
	_ = image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_selection_mask',
		'{"ops":[{"op":"sel.shape","mode":"rect","params":{"x1":0.2,"y1":0.2,"x2":0.8,"y2":0.8}}]}', epoch,
		'beh-diff-sel', mut nil_ctx)
	d1 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"watercolor landscape","strength":0.65,"seed":777,"steps":12,"cfg_scale":5.5}',
		epoch, 'beh-diff-1', mut nil_ctx)
	assert d1.ok, 'run_diffusion_edit failed: ${d1.result_json}'
	assert cap.calls == 1 && cap.prompt == 'watercolor landscape' && cap.seed == 777
	assert cap.has_init_img && cap.has_mask_img
	assert math.abs(f64(cap.strength) - 0.65) < 0.01
	d1_obj := beh_decode_obj(d1.result_json)
	assert (d1_obj['is_noop'] or { json2.Any(true) }).bool() == false

	d2 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"global style","ignore_selection":true,"source_layer_id":"base"}', epoch,
		'beh-diff-2', mut nil_ctx)
	assert d2.ok, 'run_diffusion_edit ignore_selection failed: ${d2.result_json}'
	assert cap.calls == 2 && !cap.has_mask_img
	assert (beh_decode_obj(d2.result_json)['source_layer_id'] or { json2.Any('') }).str() == 'base'

	// Error paths for run_diffusion_edit
	d_noprompt := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit', '{}', epoch,
		'beh-diff-np', mut nil_ctx)
	assert !d_noprompt.ok && d_noprompt.error_code == 'missing_prompt'
	d_badsrc := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"x","source_layer_id":"S999"}', epoch, 'beh-diff-bs', mut nil_ctx)
	assert !d_badsrc.ok && d_badsrc.error_code == 'layer_not_found'

	// 3. run_upscale_detail: real 2x lanczos3 + auto_levels + sharpen + CAS + film grain
	assert sess.selection_b64.len > 0
	up := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_upscale_detail',
		'{"scale":2.0,"resampler":"lanczos3","auto_levels":true,"sharpen_amount":0.5,"cas_amount":0.3,"grain_intensity":0.15,"grain_saturation_mix":0.4,"grain_seed":99}',
		epoch, 'beh-up-1', mut nil_ctx)
	assert up.ok, 'run_upscale_detail failed: ${up.result_json}'
	up_obj := beh_decode_obj(up.result_json)
	assert (up_obj['width'] or { json2.Any(0) }).int() == 128
	assert (up_obj['height'] or { json2.Any(0) }).int() == 128
	up_st := up.staged_layer or { panic('expected staged upscale layer') }
	up_rgba, uw, uh := beh_decode_b64_rgba(up_st.png_b64, 'beh_upscale_2x')
	assert uw == 128 && uh == 128
	// Verify real non-constant upscaled pixels and stale selection cleared on dim change.
	assert sess.selection_b64.len == 0, 'dim change must clear stale selection_b64'
	tl_l := beh_region_mean_luma(up_rgba, uw, 8, 8, 56, 56)
	tr_l := beh_region_mean_luma(up_rgba, uw, 72, 8, 120, 56)
	assert math.abs(tl_l - tr_l) > 15.0, 'upscaled quadrants lost color separation'

	// Bicubic 1.5x -> 192x192, plus invalid scale/resampler fail closed
	up2 := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_upscale_detail',
		'{"scale":1.5,"resampler":"bicubic"}', epoch, 'beh-up-2', mut nil_ctx)
	assert up2.ok
	assert (beh_decode_obj(up2.result_json)['width'] or { json2.Any(0) }).int() == 192
	up_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_upscale_detail', '{"scale":5.0}',
		epoch, 'beh-up-bad', mut nil_ctx)
	assert !up_bad.ok && up_bad.error_code == 'invalid_scale'
	beh_emit_tool_receipt('run_preprocessor_preview', 'test_behavioral_preprocessor_diffusion_and_upscale')
	beh_emit_tool_receipt('run_diffusion_edit', 'test_behavioral_preprocessor_diffusion_and_upscale')
	beh_emit_tool_receipt('run_upscale_detail', 'test_behavioral_preprocessor_diffusion_and_upscale')
}

fn test_behavioral_layer_ops_all_12_and_svg_sanitization() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	client_ops := image_agent.canonical_agent_client_op_names()
	assert client_ops.len == 12, 'expected 12 client-only layer ops, got ${client_ops}'
	rgba := beh_make_rich_quadrant_rgba(64, 64)
	mut sess := beh_make_session('beh-layer-ops', rgba, 64, 64)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// Exercise all 12 client-only ops in one validated call.
	all_12_json := '{"ops":[' +
		'{"op":"stack.create","name":"Badge","kind":"image"},' +
		'{"op":"stack.update","target":"L1","visible":true,"opacity":0.85,"blend":"overlay"},' +
		'{"op":"stack.duplicate","target":"L1"},' +
		'{"op":"stack.reorder","target":"L1","direction":"up"},' +
		'{"op":"stack.align","target":"L1","h":"center","v":"middle","margin":0.05},' +
		'{"op":"stack.clip_mask","target":"L1","clip":true},' +
		'{"op":"stack.mask_attach","target":"L1","source":"selection","feather":4,"invert":false},' +
		'{"op":"style.clear","target":"L1"},' +
		'{"op":"draw.text","text":"Studio Pro","x":0.15,"y":0.25,"font_size":36,"color":"#FFCC00"},' +
		'{"op":"svg","svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 100 100\\"><circle cx=\\"50\\" cy=\\"50\\" r=\\"40\\" fill=\\"#00AAFF\\"/></svg>"},' +
		'{"op":"stack.merge","target":"L1","with":"L2"},' +
		'{"op":"stack.delete","target":"L2"}' +
		']}'
	lo_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_layer_ops', all_12_json, epoch,
		'beh-lo-all12', mut nil_ctx)
	assert lo_ok.ok, 'run_layer_ops 12-op batch failed: ${lo_ok.result_json}'
	assert (beh_decode_obj(lo_ok.result_json)['queued'] or { json2.Any(0) }).int() == 12
	assert lo_ok.ui_action_json.contains('"action":"run_layer_ops"')
	assert lo_ok.ui_action_json.contains('"color":"#FFCC00"'), 'draw.text color lost in ui_action_json'
	assert lo_ok.ui_action_json.contains('stack.align')
	assert lo_ok.ui_action_json.contains('stack.mask_attach')

	// SVG XSS sanitization: <script> and onclick must never survive.
	xss_svg := '{"ops":[{"op":"svg","svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 50 50\\"><script>alert(1)</script><rect width=\\"40\\" height=\\"40\\" onclick=\\"evil()\\" fill=\\"#f00\\"/></svg>"}]}'
	lo_xss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_layer_ops', xss_svg, epoch,
		'beh-lo-xss', mut nil_ctx)
	if lo_xss.ok {
		low_ui := lo_xss.ui_action_json.to_lower()
		assert !low_ui.contains('<script'), 'XSS <script> survived SVG sanitizer: ${lo_xss.ui_action_json}'
		assert !low_ui.contains('onclick'), 'XSS onclick survived SVG sanitizer: ${lo_xss.ui_action_json}'
	} else {
		assert lo_xss.error_code == 'invalid_layer_op'
	}

	// SVG SSRF sanitization: external http:// metadata href must never survive.
	ssrf_svg := '{"ops":[{"op":"svg","svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 50 50\\"><image href=\\"http://169.254.169.254/latest/meta-data/\\" width=\\"50\\" height=\\"50\\"/></svg>"}]}'
	lo_ssrf := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_layer_ops', ssrf_svg, epoch,
		'beh-lo-ssrf', mut nil_ctx)
	if lo_ssrf.ok {
		assert !lo_ssrf.ui_action_json.contains('169.254.169.254'), 'SSRF href survived SVG sanitizer'
	} else {
		assert lo_ssrf.error_code == 'invalid_layer_op'
	}

	// Empty draw.text and server-only op rejected fail-closed.
	lo_empty := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_layer_ops',
		'{"ops":[{"op":"draw.text","text":"   "}]}', epoch, 'beh-lo-empty', mut nil_ctx)
	assert !lo_empty.ok && lo_empty.error_code == 'invalid_layer_op'
	lo_srv := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_layer_ops',
		'{"ops":[{"op":"tone.hsl"}]}', epoch, 'beh-lo-srv', mut nil_ctx)
	assert !lo_srv.ok && lo_srv.error_code == 'invalid_layer_op'
	beh_emit_tool_receipt('run_layer_ops', 'test_behavioral_layer_ops_all_12_and_svg_sanitization')
}

fn test_behavioral_control_studio_all_13_and_reject_internal() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	assert image_agent.image_agent_control_studio_actions.len == 13
	old_snap := image_routes.read_image_catalog_snapshot(mut irh)
	defer {
		mut gst := irh.image_state
		gst.catalog_mu.@lock()
		gst.catalog_snap = old_snap
		gst.catalog_mu.unlock()
	}
	mut gst := irh.image_state
	gst.catalog_mu.@lock()
	gst.catalog_snap = image_routes.ImageCatalogSnapshot{
		enabled:      true
		active_model: 'Studio-Model-A.safetensors'
		active_arch:  'sdxl'
		model_arches: {
			'Studio-Model-A.safetensors': 'sdxl'
			'Dirty-Model.safetensors':    'sdxl'
		}
	}
	gst.catalog_mu.unlock()
	rgba := beh_make_rich_quadrant_rgba(64, 64)
	mut sess := beh_make_session('beh-ctrl-studio', rgba, 64, 64)
	sess.selection_b64 = 'dummy_sel'
	sess.mask_b64 = 'dummy_mask'
	sess.canvas_epoch = 2
	sess.stale_tracker.mark_mutated(2)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	cases := [
		'{"action":"set_params","params":{"steps":24,"cfg_scale":6.5,"model":"Studio-Model-A.safetensors"}}',
		'{"action":"set_prompt","params":{"prompt":"cinematic lighting","negative_prompt":"blur"}}',
		'{"action":"set_controlnet","params":{"enabled":true,"model":"cn-canny.safetensors","preprocessor":"canny","weight":0.8,"guidance_start":0.0,"guidance_end":0.9}}',
		'{"action":"apply_scan_to_art","params":{"threshold":128,"denoise":0.2}}',
		'{"action":"toggle_compare","params":{"enabled":true,"mode":"split"}}',
		'{"action":"undo","params":{}}',
		'{"action":"redo","params":{}}',
		'{"action":"flatten","params":{}}',
		'{"action":"clear_mask","params":{}}',
		'{"action":"open_export","params":{"format":"png"}}',
		'{"action":"snapshot_save","params":{"name":"v1_clean"}}',
		'{"action":"snapshot_restore","params":{"name":"v1_clean"}}',
		'{"action":"snapshot_list","params":{}}',
	]
	for idx, payload in cases {
		out := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio', payload, epoch,
			'beh-cs-${idx}', mut nil_ctx)
		assert out.ok, 'control_studio[${idx}] failed: ${out.result_json}'
		assert out.ui_action_json.len > 0, 'control_studio[${idx}] missing ui_action_json'
	}
	// Verify state side effects.
	assert sess.active_model == 'Studio-Model-A.safetensors'
	assert sess.selection_b64 == '' && sess.mask_b64 == ''
	assert 'v1_clean' in sess.client_snapshot_names
	assert !sess.stale_tracker.is_export_stale()
	ov := image_agent.get_agent_studio_overrides(mut agent_st.agent_overrides, sess.session_id)
	assert ov.controlnets.len == 1 && ov.controlnets[0].model == 'cn-canny.safetensors'

	// Clear controlnet override.
	cn_clr := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"set_controlnet","params":{"clear":true}}', epoch, 'beh-cs-cnclr', mut nil_ctx)
	assert cn_clr.ok
	assert image_agent.get_agent_studio_overrides(mut agent_st.agent_overrides, sess.session_id).controlnets.len == 0

	// snapshot_restore with empty name rejected.
	sr_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"snapshot_restore","params":{"name":""}}', epoch, 'beh-cs-srbad', mut nil_ctx)
	assert !sr_bad.ok && sr_bad.error_code == 'invalid_ui_params'

	// Internal actions MUST be rejected by control_studio.
	for forbidden in ['run_layer_ops', 'save_skill'] {
		rej := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
			'{"action":"${forbidden}","params":{}}', epoch, 'beh-cs-rej-${forbidden}', mut nil_ctx)
		assert !rej.ok && rej.error_code == 'invalid_ui_action', 'control_studio must reject internal action ${forbidden}'
	}
	// H2: unknown model, invalid loras, and invalid controlnet weight/range/preprocessor must fail closed.
	bad_m := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"set_params","params":{"model":"NoSuchModel.safetensors"}}', epoch,
		'beh-cs-badm', mut nil_ctx)
	assert !bad_m.ok && bad_m.error_code == 'invalid_ui_params'
	bad_l := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"set_params","params":{"loras":"not-an-array"}}', epoch, 'beh-cs-badl', mut
		nil_ctx)
	assert !bad_l.ok && bad_l.error_code == 'invalid_ui_params'
	bad_cn := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"set_controlnet","params":{"enabled":true,"model":"cn-canny.safetensors","weight":9.9}}',
		epoch, 'beh-cs-badcn', mut nil_ctx)
	assert !bad_cn.ok && bad_cn.error_code == 'invalid_ui_params'
	beh_emit_tool_receipt('control_studio', 'test_behavioral_control_studio_all_13_and_reject_internal')
}

fn test_behavioral_batch_atomic_rollback_extra_layers_and_ui_actions() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	rgba := beh_make_rich_quadrant_rgba(64, 64)
	mut sess := beh_make_session('beh-batch', rgba, 64, 64)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// 1. Multi-step successful batch: stages 2 layers, emits 2 UI actions, clears verify_debt.
	batch_ok_args := '{"atomic":true,"steps":[' +
		'{"tool":"run_selection_mask","arguments":{"label":"B-Mask","ops":[{"op":"sel.shape","mode":"rect","params":{"x1":0.0,"y1":0.0,"x2":0.5,"y2":0.5}}]}},' +
		'{"tool":"run_deterministic_ops","arguments":{"label":"B-Grade","ops":[{"op":"tone.hsl","use_selection":true,"params":{"lightness":0.25}}]}},' +
		'{"tool":"control_studio","arguments":{"action":"set_prompt","params":{"prompt":"crisp"}}},' +
		'{"tool":"run_layer_ops","arguments":{"ops":[{"op":"draw.text","text":"Batch OK","color":"#FFFFFF"}]}},' +
		'{"tool":"inspect_result","arguments":{"diff_overlay":true}}' +
		']}'
	b_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'batch', batch_ok_args, epoch, 'beh-b-ok',
		mut nil_ctx)
	assert b_ok.ok, 'batch ok failed: ${b_ok.result_json}'
	b_ok_obj := beh_decode_obj(b_ok.result_json)
	assert (b_ok_obj['committed_steps'] or { json2.Any(0) }).int() == 5
	assert sess.batch_staged_layers.len == 2, 'expected 2 batch_staged_layers, got ${sess.batch_staged_layers.len}'
	assert b_ok.extra_ui_actions.len == 2, 'expected 2 extra_ui_actions, got ${b_ok.extra_ui_actions.len}'
	assert b_ok.extra_ui_actions[0].contains('"action":"set_prompt"')
	assert b_ok.extra_ui_actions[1].contains('"action":"run_layer_ops"')
	assert sess.verify_debt.open_count() == 0, 'inspect_result inside batch must clear verify_debt'

	// 2. Atomic rollback on runtime step failure (steps 0..4 mutate staged, snapshots, active_model,
	//    controlnet overrides, and session skills before step 5 fails).
	old_snap := image_routes.read_image_catalog_snapshot(mut irh)
	defer {
		mut gst := irh.image_state
		gst.catalog_mu.@lock()
		gst.catalog_snap = old_snap
		gst.catalog_mu.unlock()
	}
	mut gst := irh.image_state
	gst.catalog_mu.@lock()
	gst.catalog_snap = image_routes.ImageCatalogSnapshot{
		enabled:      true
		active_model: 'PreBatch-Model.safetensors'
		active_arch:  'sdxl'
		model_arches: {
			'PreBatch-Model.safetensors': 'sdxl'
			'Dirty-Model.safetensors':    'sdxl'
		}
	}
	gst.catalog_mu.unlock()
	sess.active_model = 'PreBatch-Model.safetensors'
	pre_staged_len := sess.staged.len
	pre_epoch := sess.canvas_epoch
	pre_snaps_len := sess.client_snapshot_names.len
	pre_skills := sess.client_skills_json
	batch_rb_args := '{"atomic":true,"steps":[' +
		'{"tool":"run_deterministic_ops","arguments":{"label":"WillRollback","ops":[{"op":"tone.hsl","params":{"lightness":-0.2}}]}},' +
		'{"tool":"control_studio","arguments":{"action":"snapshot_save","params":{"name":"temp_rollback_snap"}}},' +
		'{"tool":"control_studio","arguments":{"action":"set_params","params":{"model":"Dirty-Model.safetensors"}}},' +
		'{"tool":"control_studio","arguments":{"action":"set_controlnet","params":{"enabled":true,"model":"dirty-cn.safetensors","preprocessor":"canny"}}},' +
		'{"tool":"save_skill","arguments":{"id":"dirty_batch_skill","title":"Dirty","body":"Rollback me","scope":"session"}},' +
		'{"tool":"analyze_image_region","arguments":{"layer_id":"S999"}}' +
		']}'
	b_rb := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'batch', batch_rb_args, epoch, 'beh-b-rb',
		mut nil_ctx)
	assert !b_rb.ok && b_rb.error_code == 'batch_step_failed'
	rb_obj := beh_decode_obj(b_rb.result_json)
	assert (rb_obj['rolled_back'] or { json2.Any(false) }).bool() == true
	assert (rb_obj['committed_steps'] or { json2.Any(-1) }).int() == 0
	assert (rb_obj['failed_index'] or { json2.Any(-1) }).int() == 5
	assert sess.staged.len == pre_staged_len, 'atomic rollback failed to restore staged layers'
	assert sess.canvas_epoch == pre_epoch, 'atomic rollback failed to restore canvas_epoch'
	assert sess.client_snapshot_names.len == pre_snaps_len, 'atomic rollback failed to restore snapshots'
	assert sess.active_model == 'PreBatch-Model.safetensors', 'atomic rollback failed to restore active_model'
	assert sess.client_skills_json == pre_skills, 'atomic rollback failed to restore client_skills_json'
	assert image_agent.get_agent_studio_overrides(mut agent_st.agent_overrides, sess.session_id).controlnets.len == 0, 'atomic rollback failed to restore studio controlnets'
	assert sess.batch_staged_layers.len == 0
	assert b_rb.extra_ui_actions.len == 0

	// 3. Phase-1 upfront validation rejects invalid step before mutating anything.
	b_val := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'batch',
		'{"steps":[{"tool":"run_deterministic_ops","arguments":{"ops":[{"op":"tone.hsl","params":{"lightness":0.1}}]}},{"tool":"nonexistent_tool","arguments":{}}]}',
		epoch, 'beh-b-val', mut nil_ctx)
	assert !b_val.ok && b_val.error_code == 'batch_validation_failed'
	assert sess.staged.len == pre_staged_len
	beh_emit_tool_receipt('batch', 'test_behavioral_batch_atomic_rollback_extra_layers_and_ui_actions')
}

fn test_behavioral_skills_ask_user_web_tools_and_done() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	rgba := beh_make_rich_quadrant_rgba(32, 32)
	mut sess := beh_make_session('beh-skills-web', rgba, 32, 32)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// 1. Skills lifecycle: list_skills, read_skill, save_skill, delete_skill
	ls := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_skills', '{"source":"base"}', epoch,
		'beh-ls', mut nil_ctx)
	assert ls.ok, 'list_skills failed: ${ls.result_json}'
	ls_arr := (beh_decode_obj(ls.result_json)['skills'] or { json2.Any([]json2.Any{}) }).as_array()
	assert ls_arr.len > 0, 'expected at least 1 base skill'
	base_id := (ls_arr[0].as_map()['id'] or { json2.Any('') }).str()
	assert base_id.len > 0

	rs := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'read_skill', '{"id":${infra.jstr(base_id)}}',
		epoch, 'beh-rs', mut nil_ctx)
	assert rs.ok, 'read_skill failed: ${rs.result_json}'
	assert (beh_decode_obj(rs.result_json)['skill'] or { json2.Any(map[string]json2.Any{}) }).as_map()['body'] or {
		json2.Any('')
	}.str().len > 0

	// Save custom session skill, read it back, then delete it.
	ss := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"beh_custom_grade","title":"Beh Custom Grade","summary":"Warm tones","body":"Apply subtle warm balance.","tags":["color","test"],"scope":"session"}',
		epoch, 'beh-ss', mut nil_ctx)
	assert ss.ok, 'save_skill failed: ${ss.result_json}'
	assert ss.ui_action_json.contains('"action":"save_skill"')
	rs_c := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'read_skill', '{"id":"beh_custom_grade"}',
		epoch, 'beh-rsc', mut nil_ctx)
	assert rs_c.ok
	// Overwriting base skill must fail closed.
	ss_base := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":${infra.jstr(base_id)},"title":"Hack","body":"Nope","scope":"session"}', epoch,
		'beh-ss-base', mut nil_ctx)
	assert !ss_base.ok && ss_base.error_code == 'readonly_base_skill'

	ds := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"beh_custom_grade","scope":"session"}', epoch, 'beh-ds', mut nil_ctx)
	assert ds.ok, 'delete_skill failed: ${ds.result_json}'
	rs_gone := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'read_skill', '{"id":"beh_custom_grade"}',
		epoch, 'beh-rsg', mut nil_ctx)
	assert !rs_gone.ok && rs_gone.error_code == 'skill_not_found'
	ds_base := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":${infra.jstr(base_id)},"scope":"session"}', epoch, 'beh-ds-base', mut nil_ctx)
	assert !ds_base.ok && ds_base.error_code == 'readonly_base_skill'

	// 2. ask_user
	au := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'ask_user',
		'{"question":"Which crop ratio?","options":["1:1","16:9"],"allow_free_text":false}', epoch,
		'beh-au', mut nil_ctx)
	assert au.ok && au.pause_for_user
	assert au.ask_question == 'Which crop ratio?'
	assert au.ask_options == ['1:1', '16:9']
	assert !au.allow_free_text
	au_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'ask_user', '{"question":"  "}', epoch,
		'beh-au-bad', mut nil_ctx)
	assert !au_bad.ok && au_bad.error_code == 'missing_question'

	// 3. web_search & web_fetch (disabled + loopback positive + SSRF deny)
	ws_dis := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_search', '{"query":"test"}', epoch,
		'beh-ws-dis', mut nil_ctx)
	assert !ws_dis.ok && ws_dis.error_code == 'web_tools_disabled'

	port, mut listener, t := beh_start_loopback_http(fn (req string) string {
		if req.contains('/search') {
			body := '{"results":[{"title":"Color Theory","url":"http://127.0.0.1/page","content":"Warm complementary palette"}]}'
			return 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		body := '<html><body><h1>Palette Guide</h1><p>Use cobalt and amber.</p></body></html>'
		return 'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
	}) or { panic(err) }
	defer {
		listener.close() or {}
		t.wait()
	}
	tmp_dir := os.join_path(os.temp_dir(), 'esv_beh_web_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = true
	cfg.searxng_url = 'http://127.0.0.1:${port}'
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	mut wctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	wctx.web_cfg = web_tools.WebToolsConfig{
		searxng_url:  'http://127.0.0.1:${port}'
		allowed_nets: '127.0.0.0/8'
	}
	ws_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_search', '{"query":"color theory"}',
		epoch, 'beh-ws-ok', mut wctx)
	assert ws_ok.ok && ws_ok.result_json.contains('Color Theory'), 'web_search failed: ${ws_ok.result_json}'
	wf_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_fetch',
		'{"url":"http://127.0.0.1:${port}/page"}', epoch, 'beh-wf-ok', mut wctx)
	assert wf_ok.ok && wf_ok.result_json.contains('Palette Guide'), 'web_fetch failed: ${wf_ok.result_json}'

	// SSRF default-deny on metadata IP
	wf_ssrf := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'web_fetch',
		'{"url":"http://169.254.169.254/latest/meta-data/"}', epoch, 'beh-wf-ssrf', mut wctx)
	assert !wf_ssrf.ok, 'SSRF metadata fetch must be denied'

	// 4. done salvage request + summary extraction + dispatcher unknown_tool rejection
	salvage := critic.build_agent_salvage_done_request_json('test-vlm', &sess, 'max_turns', [
		'- run_deterministic_ops(S1): not verified (unverified_mutation)',
	])
	assert salvage.contains('"name":"done"') && salvage.contains('unverified_mutation')
	sum := critic.extract_salvage_done_summary(image_agent.AgentTurnStreamResult{
		content:    'working'
		tool_calls: [
			image_agent.ImageAgentToolCall{
				name:      'done'
				arguments: '{"outcome":"partial","summary":"Completed color pass."}'
			},
		]
	})
	assert sum == 'Completed color pass.'
	done_direct := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'done', '{"outcome":"partial","summary":"x"}',
		epoch, 'beh-done-direct', mut nil_ctx)
	assert !done_direct.ok && done_direct.error_code == 'unknown_tool'
	beh_emit_tool_receipt('list_skills', 'test_behavioral_skills_ask_user_web_tools_and_done')
	beh_emit_tool_receipt('read_skill', 'test_behavioral_skills_ask_user_web_tools_and_done')
	beh_emit_tool_receipt('save_skill', 'test_behavioral_skills_ask_user_web_tools_and_done')
	beh_emit_tool_receipt('delete_skill', 'test_behavioral_skills_ask_user_web_tools_and_done')
	beh_emit_tool_receipt('ask_user', 'test_behavioral_skills_ask_user_web_tools_and_done')
	beh_emit_tool_receipt('web_search', 'test_behavioral_skills_ask_user_web_tools_and_done')
	beh_emit_tool_receipt('web_fetch', 'test_behavioral_skills_ask_user_web_tools_and_done')
}

fn test_behavioral_json2_null_optional_params_alpha_cutout_and_verify_debt() {
	mut irh, mut agent_st := beh_new_wired_agent_env()
	w := 64
	h := 64
	base_rgba := beh_make_rich_quadrant_rgba(w, h)
	mut sess := beh_make_session('beh-null-alpha-debt', base_rgba, w, h)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut irh)

	// 1. json2.Null optional params must be accepted cleanly across tools.
	an_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'analyze_image_region',
		'{"region":null,"x1":null,"y1":null,"x2":null,"y2":null,"sample_point":null,"sample_radius":null,"layer_id":null}',
		epoch, 'beh-null-an', mut nil_ctx)
	assert an_null.ok, 'analyze_image_region failed with json2.Null optional params: ${an_null.result_json}'

	ir_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'inspect_result',
		'{"layer_id":null,"region":null,"grid":null,"grid_step":null,"diff_overlay":null,"layer_ids":null}',
		epoch, 'beh-null-ir', mut nil_ctx)
	assert ir_null.ok, 'inspect_result failed with json2.Null optional params: ${ir_null.result_json}'

	up_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_upscale_detail',
		'{"scale":null,"resampler":null,"auto_levels":null,"sharpen_amount":null,"cas_amount":null,"grain_intensity":null,"grain_saturation_mix":null,"grain_seed":null,"label":null}',
		epoch, 'beh-null-up', mut nil_ctx)
	assert up_null.ok, 'run_upscale_detail failed with json2.Null optional params: ${up_null.result_json}'
	assert (beh_decode_obj(up_null.result_json)['width'] or { json2.Any(0) }).int() == 96

	cs_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'control_studio',
		'{"action":"undo","params":null}', epoch, 'beh-null-cs', mut nil_ctx)
	assert cs_null.ok, 'control_studio failed with params:null: ${cs_null.result_json}'

	ls_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_skills',
		'{"tag":null,"source":null}', epoch, 'beh-null-ls', mut nil_ctx)
	assert ls_null.ok, 'list_skills failed with json2.Null optional params: ${ls_null.result_json}'

	au_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'ask_user',
		'{"question":"Continue?","options":[null,"Yes","No"],"allow_free_text":null}', epoch,
		'beh-null-au', mut nil_ctx)
	assert au_null.ok && au_null.ask_options == ['Yes', 'No'] && au_null.allow_free_text

	ss_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'save_skill',
		'{"id":"beh_null_sk","title":"Null Skill","summary":null,"body":"Step 1","tags":null,"scope":null}',
		epoch, 'beh-null-ss', mut nil_ctx)
	assert ss_null.ok, 'save_skill failed with json2.Null optional params: ${ss_null.result_json}'

	ds_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'delete_skill',
		'{"id":"beh_null_sk","scope":null}', epoch, 'beh-null-ds', mut nil_ctx)
	assert ds_null.ok, 'delete_skill failed with json2.Null optional params: ${ds_null.result_json}'

	det_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_deterministic_ops',
		'{"label":null,"ops":[{"op":"tone.hsl","mode":null,"params":{"lightness":0.05}}]}', epoch,
		'beh-null-det', mut nil_ctx)
	assert det_null.ok, 'run_deterministic_ops failed with json2.Null optional params: ${det_null.result_json}'

	bat_null := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'batch',
		'{"atomic":null,"steps":[{"tool":"inspect_layer_stack","arguments":{}}]}', epoch,
		'beh-null-bat', mut nil_ctx)
	assert bat_null.ok, 'batch failed with atomic:null: ${bat_null.result_json}'

	// 2. Alpha-only cutout diff: identical RGB, alpha 255 -> 0 in 24x24 patch MUST have is_noop == false.
	mut sess_a := beh_make_session('beh-alpha-cutout', base_rgba, w, h)
	mut cutout_rgba := base_rgba.clone()
	for y := 8; y < 32; y++ {
		for x := 8; x < 32; x++ {
			cutout_rgba[(y * w + x) * 4 + 3] = 0
		}
	}
	adiff := critic.compute_agent_pixel_diff(base_rgba, cutout_rgba, []u8{}, w, h)
	assert adiff.valid && !adiff.is_noop && adiff.changed_pixels == 576, 'alpha-only cutout falsely flagged as noop'
	assert adiff.has_changed_bbox
	_ = sess_a.stage_layer('Alpha Cutout', 'image', cutout_rgba, w, h, 'base') or { panic(err) }
	ir_alpha := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess_a, 'inspect_result',
		'{"layer_id":"S1","diff_overlay":true}', epoch, 'beh-alpha-ir', mut nil_ctx)
	assert ir_alpha.ok, 'inspect_result on alpha cutout failed: ${ir_alpha.result_json}'
	ir_a_obj := beh_decode_obj(ir_alpha.result_json)
	assert (ir_a_obj['diff_overlay_attached'] or { json2.Any(false) }).bool() == true
	assert (ir_a_obj['is_noop'] or { json2.Any(true) }).bool() == false
	changed_pct := (ir_a_obj['changed_pct'] or { json2.Any(0.0) }).f64()
	// 576 / 4096 = 14.0625%
	assert math.abs(changed_pct - 14.06) < 0.1, 'expected ~14.06% changed_pct, got ${changed_pct}'

	// 3. verify_debt multi-step clearing
	mut debt := critic.AgentVerifyDebtState{}
	debt.record_tool_effect('c1', 'run_deterministic_ops', 'S1', true, false, false, 1)
	debt.record_tool_effect('c2', 'run_upscale_detail', 'S2', true, false, false, 2)
	assert debt.open_count() == 2

	// First completion attempt refused.
	v1 := debt.check_completion(true)
	assert v1.decision == .refuse_verify && v1.status == 'refused' && v1.unverified_lines.len == 2

	// analyze_image_region NEVER clears visual verification debt.
	debt.record_tool_effect('c3', 'analyze_image_region', 'S2', true, false, false, 2)
	assert debt.open_count() == 2

	// Inspecting older layer S1 clears only S1; S2 stays open.
	debt.record_tool_effect('c4', 'inspect_result', 'S1', true, false, false, 2)
	assert debt.open_count() == 1

	// Inspecting latest open layer S2 clears remaining debt and resets refusal_count.
	debt.record_tool_effect('c5', 'inspect_result', 'S2', true, false, false, 2)
	assert debt.open_count() == 0 && debt.refusal_count == 0
	v2 := debt.check_completion(true)
	assert v2.decision == .allow && v2.status == 'completed'

	// Multi-step clearing in one shot: inspecting latest open S4 clears both S3 and S4.
	debt.record_tool_effect('c6', 'run_deterministic_ops', 'S3', true, false, false, 3)
	debt.record_tool_effect('c7', 'run_diffusion_edit', 'S4', true, false, false, 4)
	assert debt.open_count() == 2
	debt.record_tool_effect('c8', 'inspect_result', 'S4', true, false, false, 4)
	assert debt.open_count() == 0
}
