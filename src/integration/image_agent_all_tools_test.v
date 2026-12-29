// Scope: End-to-end executor behavioral coverage for all 19 tools in image_agent_known_tool_names.
// Targets: execute_agent_tool_call_with_ctx across catalog, layer stack, region analysis, ops, selection, preprocessor, diffusion, upscale, UI control, inspect, ask_user, skills library, and web tools.
// Invariants: positive state/pixel mutations verified for every tool, fail-closed error codes on invalid inputs, SSRF default-deny, and zero stub/skip bypasses.
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import net
import os
import kv.core as kv_core
import server.http as srv_http
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.prompt_assist
import server.web_tools

fn ia_at_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn all_tools_bind_agent_env(mut img_ref image_routes.ImageRoutesHandler) &image_agent.ImageAgentRouteState {
	mut agent_st := &image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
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
		return img_ref.image_state.engine.generate(req)!
	}
	agent_st.diffusion_edit_fn = fn [mut img_ref] (req core.ImageEditRequest) !engine.ImageGenResult {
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
	return agent_st
}

fn ia_at_build(model string, reasoning_effort string, s &image_agent.ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.build_agent_upstream_request_json_with_state(mut irh, model, reasoning_effort, s, enable_web_search, enable_web_fetch)
}

fn all_tools_make_session_from_rgba(session_id string, rgba []u8, w int, h int) image_agent.ImageAgentSession {
	png := imaging.encode_png(rgba, w, h, 4) or { panic(err) }
	return image_agent.ImageAgentSession{
		session_id:     session_id
		base_width:     w
		base_height:    h
		base_image_b64: base64.encode(png)
		base_rgba:      rgba.clone()
	}
}

fn all_tools_make_split_rgba(w int, h int) []u8 {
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

fn all_tools_make_edge_rgba(w int, h int) []u8 {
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

fn all_tools_make_mock_gradient(w int, h int) []u8 {
	mut rgba := []u8{len: w * h * 4, init: 255}
	dx := if w > 1 { w - 1 } else { 1 }
	dy := if h > 1 { h - 1 } else { 1 }
	dxy := if w + h > 2 { w + h - 2 } else { 1 }
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			rgba[idx] = u8(60 + (x * 120) / dx)
			rgba[idx + 1] = u8(80 + (y * 120) / dy)
			rgba[idx + 2] = u8(100 + ((x + y) * 100) / dxy)
			rgba[idx + 3] = 255
		}
	}
	return rgba
}

fn all_tools_mean_luma(rgba []u8, w int, h int) f64 {
	total := w * h
	if total <= 0 {
		return 0.0
	}
	mut sum := 0.0
	for i := 0; i < total; i++ {
		idx := i * 4
		sum += 0.299 * f64(rgba[idx]) + 0.587 * f64(rgba[idx + 1]) + 0.114 * f64(rgba[idx + 2])
	}
	return sum / f64(total)
}

fn all_tools_rgb_stats(rgba []u8, w int, h int) (f64, int, int) {
	total := w * h
	if total <= 0 {
		return 0.0, 0, 0
	}
	mean_l := all_tools_mean_luma(rgba, w, h)
	mut var_sum := 0.0
	mut min_rgb := 255
	mut max_rgb := 0
	for i := 0; i < total; i++ {
		idx := i * 4
		r := int(rgba[idx])
		g := int(rgba[idx + 1])
		b := int(rgba[idx + 2])
		luma := 0.299 * f64(r) + 0.587 * f64(g) + 0.114 * f64(b)
		d := luma - mean_l
		var_sum += d * d
		if r < min_rgb {
			min_rgb = r
		}
		if g < min_rgb {
			min_rgb = g
		}
		if b < min_rgb {
			min_rgb = b
		}
		if r > max_rgb {
			max_rgb = r
		}
		if g > max_rgb {
			max_rgb = g
		}
		if b > max_rgb {
			max_rgb = b
		}
	}
	return var_sum / f64(total), min_rgb, max_rgb
}

@[heap]
struct AllToolsMockGenCapture {
mut:
	calls        int
	prompt       string
	seed         i64
	has_init_img bool
	strength     f32
	width        int
	height       int
	loras        []core.LoraUnit
}

fn all_tools_decode_obj(raw string) map[string]json2.Any {
	return infra.decode_json_object(raw) or { panic('expected JSON object, got: ${raw} (${err})') }
}

fn all_tools_expect_ok(out image_agent.ImageAgentToolOutcome, tool string) map[string]json2.Any {
	assert out.ok, '${tool}: expected ok, got error_code=${out.error_code} result=${out.result_json}'
	assert out.error_code == '', '${tool}: ok outcome carried error_code=${out.error_code}'
	assert out.result_json.trim_space().len > 0, '${tool}: empty result_json'
	assert out.summary.trim_space().len > 0, '${tool}: empty summary'
	m := all_tools_decode_obj(out.result_json)
	assert (m['ok'] or { json2.Any(false) }).bool() == true, '${tool}: result_json ok != true: ${out.result_json}'
	return m
}

fn all_tools_expect_err(out image_agent.ImageAgentToolOutcome, tool string, code string) map[string]json2.Any {
	assert !out.ok, '${tool}: expected error ${code}, got ok result=${out.result_json}'
	assert out.error_code == code, '${tool}: expected error_code=${code}, got ${out.error_code} (result=${out.result_json})'
	assert out.result_json.trim_space().len > 0, '${tool}: error outcome empty result_json'
	assert out.summary.trim_space().len > 0, '${tool}: error outcome empty summary'
	m := all_tools_decode_obj(out.result_json)
	assert (m['ok'] or { json2.Any(true) }).bool() == false, '${tool}: error result_json ok != false: ${out.result_json}'
	assert (m['error_code'] or { json2.Any('') }).str() == code, '${tool}: error result_json error_code mismatch: ${out.result_json}'
	return m
}

fn all_tools_decode_staged_rgba(staged image_agent.ImageAgentStagedLayer, tag string) ([]u8, int, int) {
	dec := image_routes.decode_bounded_image_b64(staged.png_b64, tag) or { panic('${tag}: ${err}') }
	rgba := image_routes.to_rgba_u8(dec) or { panic('${tag}: ${err}') }
	return rgba, dec.width, dec.height
}

fn all_tools_make_gray_gradient(w int, h int) []u8 {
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

fn all_tools_start_mock_http(handler fn (string) string) !(u16, &net.TcpListener, thread) {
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

fn all_tools_req_path(req string) string {
	lines := req.split('\r\n')
	if lines.len == 0 {
		return '/'
	}
	parts := lines[0].split(' ')
	if parts.len >= 2 {
		return parts[1]
	}
	return '/'
}

fn all_tools_make_web_ctx(enabled bool, searxng_url string, allowed_nets string) (&web_tools.ServerToolContext, string) {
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

fn all_tools_set_catalog_snapshot(mut st image_routes.ImageServerState, snap image_routes.ImageCatalogSnapshot) {
	st.catalog_mu.@lock()
	st.catalog_snap = snap
	st.catalog_mu.unlock()
}

fn record_tool_cov(trace_path string, tool string) {
	if trace_path.len == 0 {
		return
	}
	mut f := os.open_append(trace_path) or {
		assert false, 'failed to open ES_COV_TRACE_FILE ${trace_path}: ${err}'
		return
	}
	defer {
		f.close()
	}
	f.write_string('TOOL_COV ${tool} ok\n') or {
		assert false, 'failed to write TOOL_COV for ${tool} to ${trace_path}: ${err}'
	}
}

fn test_all_14_tools_covered_list_assets_and_inspect_layer_stack() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	assert image_agent.image_agent_known_tool_names.len == 19
	mut cat_st := &image_routes.ImageServerState{}
	mut cat_irh := &image_routes.ImageRoutesHandler{
		image_state: cat_st
	}
	old_snap := image_routes.read_image_catalog_snapshot(mut cat_irh)
	defer {
		all_tools_set_catalog_snapshot(mut cat_st, old_snap)
	}
	all_tools_set_catalog_snapshot(mut cat_st, image_routes.ImageCatalogSnapshot{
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

	mut sess := all_tools_make_session_from_rgba('all-tools-catalog', all_tools_make_split_rgba(32,
		32), 32, 32)
	sess.active_model = 'Mock-SDXL-Base'
	sess.client_layers_json = '[{"id":"L0","name":"Background","kind":"image","vis":true,"opac":1.0}]'
	sess.client_layers_sum = 'L0 Background (image)'
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut agent_st := all_tools_bind_agent_env(mut cat_irh)
	epoch := image_routes.get_image_interrupt_epoch(mut cat_irh)

	// 1. list_assets
	la := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'list_assets', '{}', epoch, 'req-la', mut
		nil_ctx)
	assert la.ok
	assert la.error_code == ''
	la_obj := all_tools_decode_obj(la.result_json)
	assert (la_obj['enabled'] or { json2.Any(false) }).bool() == true
	assert (la_obj['active_model'] or { json2.Any('') }).str() == 'Mock-SDXL-Base'
	assert (la_obj['active_arch'] or { json2.Any('') }).str() == 'sdxl'
	assert la.result_json.contains('Mock-SDXL-Base')
	assert la.result_json.contains('cn_canny')
	assert la.result_json.contains('canny')
	assert la.result_json.contains('lora_detail')
	record_tool_cov(trace_path, 'list_assets')

	// 2. inspect_layer_stack (with BOTH live client_layers_json AND staged layers S1..S2)
	_ = sess.stage_layer('First Edit', 'image', all_tools_make_split_rgba(32, 32), 32,
		32, 'base') or { panic(err) }
	_ = sess.stage_layer('Second Edit', 'preview', all_tools_make_edge_rgba(32, 32), 32,
		32, 'S1') or { panic(err) }
	ils := ia_at_exec(mut sess, 'inspect_layer_stack', '{}', epoch,
		'req-ils', mut nil_ctx)
	assert ils.ok
	assert ils.summary.contains('2 staged layers')
	ils_obj := all_tools_decode_obj(ils.result_json)
	assert (ils_obj['base_width'] or { json2.Any(0) }).int() == 32
	assert (ils_obj['base_height'] or { json2.Any(0) }).int() == 32
	assert (ils_obj['client_layers_summary'] or { json2.Any('') }).str() == 'L0 Background (image)'
	staged_arr := (ils_obj['staged_layers'] or { json2.Any([]json2.Any{}) }).as_array()
	assert staged_arr.len == 2
	assert (staged_arr[0].as_map()['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (staged_arr[1].as_map()['layer_id'] or { json2.Any('') }).str() == 'S2'
	client_arr := (ils_obj['client_layers'] or { json2.Any([]json2.Any{}) }).as_array()
	assert client_arr.len == 1
	assert (client_arr[0].as_map()['id'] or { json2.Any('') }).str() == 'L0'
	record_tool_cov(trace_path, 'inspect_layer_stack')
}

fn test_analyze_image_region_split_color_and_staged_layer() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	split := all_tools_make_split_rgba(32, 32)
	mut sess := all_tools_make_session_from_rgba('all-tools-region', split, 32, 32)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// 3. analyze_image_region: top-left (bright red) vs bottom-right (dark blue)
	tl := ia_at_exec(mut sess, 'analyze_image_region',
		'{"layer_id":"base","x1":0.0,"y1":0.0,"x2":0.49,"y2":0.49}', epoch, 'req-tl', mut
		nil_ctx)
	assert tl.ok
	tl_obj := all_tools_decode_obj(tl.result_json)
	tl_r := (tl_obj['mean_r'] or { json2.Any(0.0) }).f64()
	tl_b := (tl_obj['mean_b'] or { json2.Any(0.0) }).f64()
	tl_luma := (tl_obj['mean_luma'] or { json2.Any(0.0) }).f64()
	assert tl_r > 235.0 && tl_b < 25.0

	br := ia_at_exec(mut sess, 'analyze_image_region',
		'{"layer_id":"base","x1":0.51,"y1":0.51,"x2":1.0,"y2":1.0}', epoch, 'req-br', mut
		nil_ctx)
	assert br.ok
	br_obj := all_tools_decode_obj(br.result_json)
	br_r := (br_obj['mean_r'] or { json2.Any(0.0) }).f64()
	br_b := (br_obj['mean_b'] or { json2.Any(0.0) }).f64()
	br_luma := (br_obj['mean_luma'] or { json2.Any(0.0) }).f64()
	assert br_r < 20.0 && br_b > 135.0
	assert tl_r != br_r
	assert tl_b != br_b
	assert tl_luma > br_luma

	// Analyze staged layer S1 with distinct uniform green color.
	mut green := []u8{len: 32 * 32 * 4, init: 255}
	for i := 0; i < 32 * 32; i++ {
		green[i * 4] = 10
		green[i * 4 + 1] = 220
		green[i * 4 + 2] = 15
		green[i * 4 + 3] = 255
	}
	_ = sess.stage_layer('Green', 'image', green, 32, 32, 'base') or { panic(err) }
	s1_res := ia_at_exec(mut sess, 'analyze_image_region',
		'{"layer_id":"S1","x1":0.0,"y1":0.0,"x2":1.0,"y2":1.0}', epoch, 'req-s1-reg', mut
		nil_ctx)
	assert s1_res.ok
	s1_obj := all_tools_decode_obj(s1_res.result_json)
	assert (s1_obj['layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (s1_obj['mean_g'] or { json2.Any(0.0) }).f64() > 215.0

	// Error paths: layer_not_found and invalid_region
	miss := ia_at_exec(mut sess, 'analyze_image_region',
		'{"layer_id":"S999"}', epoch, 'req-reg-miss', mut nil_ctx)
	assert !miss.ok && miss.error_code == 'layer_not_found'
	bad_xy := ia_at_exec(mut sess, 'analyze_image_region',
		'{"x1":1.5,"y1":0.0,"x2":1.0,"y2":1.0}', epoch, 'req-reg-bad', mut nil_ctx)
	assert !bad_xy.ok && bad_xy.error_code == 'invalid_region'
	record_tool_cov(trace_path, 'analyze_image_region')
}

fn test_run_deterministic_ops_selection_mask_and_layer_ops() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	mut base := []u8{len: 32 * 32 * 4, init: 255}
	for y := 0; y < 32; y++ {
		for x := 0; x < 32; x++ {
			idx := (y * 32 + x) * 4
			v := u8((x * 5 + y * 3) % 200 + 20)
			base[idx] = v
			base[idx + 1] = v
			base[idx + 2] = v
			base[idx + 3] = 255
		}
	}
	mut sess := all_tools_make_session_from_rgba('all-tools-ops', base, 32, 32)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// 4. run_deterministic_ops: tone.levels directional lift/darken + invalid_op error
	base_luma := all_tools_mean_luma(base, 32, 32)
	det_ok := ia_at_exec(mut sess, 'run_deterministic_ops',
		'{"label":"Levels Boost","ops":[{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.85,"gamma":1.4}}]}',
		epoch, 'req-det-ok', mut nil_ctx)
	assert det_ok.ok
	det_obj := all_tools_decode_obj(det_ok.result_json)
	assert (det_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (det_obj['mean_abs_diff_vs_base'] or { json2.Any(0.0) }).f64() > 1.0
	st1 := det_ok.staged_layer or { panic('expected staged layer S1') }
	assert st1.layer_id == 'S1' && st1.kind == 'image'
	st1_dec := image_routes.decode_bounded_image_b64(st1.png_b64, 'test_levels_lift') or { panic(err) }
	st1_rgba := image_routes.to_rgba_u8(st1_dec) or { panic(err) }
	lift_luma := all_tools_mean_luma(st1_rgba, st1_dec.width, st1_dec.height)
	assert lift_luma > base_luma + 5.0, 'expected levels lift to brighten: base=${base_luma} lift=${lift_luma}'

	mut dark_sess := all_tools_make_session_from_rgba('all-tools-ops-dark', base, 32, 32)
	det_dark := ia_at_exec(mut dark_sess, 'run_deterministic_ops',
		'{"label":"Levels Darken","ops":[{"op":"tone.levels","params":{"in_black":0.2,"in_white":1.0,"gamma":0.6}}]}',
		epoch, 'req-det-dark', mut nil_ctx)
	assert det_dark.ok
	st_dark := det_dark.staged_layer or { panic('expected staged layer dark') }
	dark_dec := image_routes.decode_bounded_image_b64(st_dark.png_b64, 'test_levels_dark') or { panic(err) }
	dark_rgba := image_routes.to_rgba_u8(dark_dec) or { panic(err) }
	dark_luma := all_tools_mean_luma(dark_rgba, dark_dec.width, dark_dec.height)
	assert dark_luma < base_luma - 5.0, 'expected levels darken to lower luma: base=${base_luma} dark=${dark_luma}'

	det_bad := ia_at_exec(mut sess, 'run_deterministic_ops',
		'{"ops":[{"op":"bogus.not_real"}]}', epoch, 'req-det-bad', mut nil_ctx)
	assert !det_bad.ok && det_bad.error_code == 'invalid_op'
	record_tool_cov(trace_path, 'run_deterministic_ops')

	// 5. run_selection_mask: sel.shape positive + non_selection_op + empty_selection
	sel_ok := ia_at_exec(mut sess, 'run_selection_mask',
		'{"label":"Center Rect","ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}]}',
		epoch, 'req-sel-ok', mut nil_ctx)
	assert sel_ok.ok
	sel_obj := all_tools_decode_obj(sel_ok.result_json)
	assert (sel_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (sel_obj['kind'] or { json2.Any('') }).str() == 'mask'
	assert (sel_obj['selection_active'] or { json2.Any(false) }).bool() == true
	assert (sel_obj['selection_coverage'] or { json2.Any(0.0) }).f64() > 0.2
	assert sess.selection_b64.len > 0

	sel_non := ia_at_exec(mut sess, 'run_selection_mask',
		'{"ops":[{"op":"tone.levels","params":{"gamma":1.2}}]}', epoch, 'req-sel-non', mut
		nil_ctx)
	assert !sel_non.ok && sel_non.error_code == 'non_selection_op'

	// Empty selection: zero-sized rectangle / out-of-bounds shape produces 0 coverage.
	mut empty_sel_sess := all_tools_make_session_from_rgba('all-tools-empty-sel', base,
		32, 32)
	sel_empty := ia_at_exec(mut empty_sel_sess, 'run_selection_mask',
		'{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.5,"y":0.5,"w":0.0,"h":0.0}}]}',
		epoch, 'req-sel-empty', mut nil_ctx)
	assert !sel_empty.ok && sel_empty.error_code == 'empty_selection'
	record_tool_cov(trace_path, 'run_selection_mask')

	// 6. run_layer_ops: valid batch + missing_ops + invalid_ops + bounds (0, 33) + invalid_layer_op
	lo_ok := ia_at_exec(mut sess, 'run_layer_ops',
		'{"ops":[{"op":"stack.create","kind":"image","name":"Overlay"},{"op":"stack.update","target":"L0","opac":0.8}]}',
		epoch, 'req-lo-ok', mut nil_ctx)
	assert lo_ok.ok
	assert lo_ok.ui_action_json.contains('"action":"run_layer_ops"')
	assert lo_ok.ui_action_json.contains('stack.create')
	lo_obj := all_tools_decode_obj(lo_ok.result_json)
	assert (lo_obj['queued'] or { json2.Any(0) }).int() == 2

	lo_miss := ia_at_exec(mut sess, 'run_layer_ops', '{}', epoch,
		'req-lo-miss', mut nil_ctx)
	assert !lo_miss.ok && lo_miss.error_code == 'missing_ops'

	lo_type := ia_at_exec(mut sess, 'run_layer_ops', '{"ops":"not-array"}',
		epoch, 'req-lo-type', mut nil_ctx)
	assert !lo_type.ok && lo_type.error_code == 'invalid_ops'

	lo_zero := ia_at_exec(mut sess, 'run_layer_ops', '{"ops":[]}',
		epoch, 'req-lo-zero', mut nil_ctx)
	assert !lo_zero.ok && lo_zero.error_code == 'ops_count_out_of_bounds'

	mut too_many := []string{cap: 33}
	for i := 0; i < 33; i++ {
		too_many << '{"op":"stack.duplicate","target":"L0"}'
	}
	lo_33 := ia_at_exec(mut sess, 'run_layer_ops',
		'{"ops":[${too_many.join(',')}]}', epoch, 'req-lo-33', mut nil_ctx)
	assert !lo_33.ok && lo_33.error_code == 'ops_count_out_of_bounds'

	lo_bad := ia_at_exec(mut sess, 'run_layer_ops',
		'{"ops":[{"op":"tone.levels"}]}', epoch, 'req-lo-bad', mut nil_ctx)
	assert !lo_bad.ok && lo_bad.error_code == 'invalid_layer_op'
	record_tool_cov(trace_path, 'run_layer_ops')
}

fn test_run_preprocessor_preview_diffusion_edit_and_upscale_detail() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	mut st_ref := &image_routes.ImageServerState{}
	st_ref.mu.@lock()
	old_eng := st_ref.engine
	old_enabled := st_ref.enabled
	st_ref.mu.unlock()
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	turbo_name := 'Mock-Qwen-Turbo-EXL3-5bit.safetensors'
	expected_mock_rgba := all_tools_make_mock_gradient(64, 64)
	mut cap := &AllToolsMockGenCapture{}
	mock_gen := fn [mut cap, expected_mock_rgba] (plan core.WorkflowPlan, seed i64, init_img ?core.DecodedPixels, mask_img ?core.DecodedPixels, refs []core.EncodedImage, strength f32, idx int) !core.EncodedImage {
		cap.calls++
		cap.prompt = plan.prompt
		cap.seed = seed
		cap.has_init_img = init_img != none
		cap.strength = strength
		if plan.stages.len > 0 {
			cap.width = plan.stages[0].width
			cap.height = plan.stages[0].height
			cap.loras = plan.stages[0].loras.clone()
		}
		return imaging.encode_image(expected_mock_rgba, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend(turbo_name, engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        turbo_name
		generate_fn: mock_gen
	}) or { panic(err) }
	_ = eng.load_model(turbo_name) or { panic(err) }
	image_routes.configure_image_engine_with_opts(mut st_ref, mut eng, image_routes.ImageWatchdogOptions{})
	mut img_irh := &image_routes.ImageRoutesHandler{
		image_state: st_ref
	}
	mut agent_st := all_tools_bind_agent_env(mut img_irh)
	defer {
		st_ref.mu.@lock()
		st_ref.engine = old_eng
		st_ref.enabled = old_enabled
		image_routes.update_image_health_snapshot_locked(st_ref)
		image_routes.update_image_catalog_snapshot_locked(st_ref)
		st_ref.mu.unlock()
	}

	edge_rgba := all_tools_make_edge_rgba(64, 64)
	mut sess := all_tools_make_session_from_rgba('all-tools-gpu-mock', edge_rgba, 64,
		64)
	sess.active_model = 'mock-qwen-turbo-exl3-5bit'
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	epoch := image_routes.get_image_interrupt_epoch(mut img_irh)

	// 7. run_preprocessor_preview: real canny on high-contrast edge image + invalid error path
	pre_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","low_thresh":0.1,"high_thresh":0.3}', epoch, 'req-pre-ok', mut
		nil_ctx)
	assert pre_ok.ok
	pre_obj := all_tools_decode_obj(pre_ok.result_json)
	assert (pre_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (pre_obj['kind'] or { json2.Any('') }).str() == 'preview'
	assert (pre_obj['preprocessor'] or { json2.Any('') }).str() == 'canny'
	assert (pre_obj['width'] or { json2.Any(0) }).int() == 64
	assert (pre_obj['height'] or { json2.Any(0) }).int() == 64
	assert (pre_obj['next_step'] or { json2.Any('') }).str().contains('Preview staged')
	assert pre_ok.summary == 'Staged canny preview S1'
	pre_st := pre_ok.staged_layer or { panic('expected staged preview S1') }
	pre_dec := image_routes.decode_bounded_image_b64(pre_st.png_b64, 'test_canny') or { panic(err) }
	pre_rgba := image_routes.to_rgba_u8(pre_dec) or { panic(err) }
	assert pre_dec.width == 64 && pre_dec.height == 64
	mut flat_interior_nonzero := 0
	mut flat_exterior_nonzero := 0
	mut edge_band_bright := 0
	for y := 0; y < pre_dec.height; y++ {
		for x := 0; x < pre_dec.width; x++ {
			idx := (y * pre_dec.width + x) * 4
			r := int(pre_rgba[idx])
			g := int(pre_rgba[idx + 1])
			b := int(pre_rgba[idx + 2])
			in_interior := x >= 24 && x < 40 && y >= 24 && y < 40
			in_exterior := x < 8 || x >= 56 || y < 8 || y >= 56
			on_box_edge := (x >= 14 && x <= 50 && y >= 14 && y <= 50)
				&& (x <= 18 || x >= 46 || y <= 18 || y >= 46)
			if in_interior && (r != 0 || g != 0 || b != 0) {
				flat_interior_nonzero++
			}
			if in_exterior && (r != 0 || g != 0 || b != 0) {
				flat_exterior_nonzero++
			}
			if on_box_edge && (r > 200 || g > 200 || b > 200) {
				edge_band_bright++
			}
		}
	}
	assert flat_interior_nonzero == 0, 'expected flat interior black, got ${flat_interior_nonzero} nonzero'
	assert flat_exterior_nonzero == 0, 'expected flat exterior black, got ${flat_exterior_nonzero} nonzero'
	assert edge_band_bright > 0, 'expected box-edge pixels > 200, got 0'

	pre_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"not_a_preproc"}', epoch, 'req-pre-bad', mut nil_ctx)
	pre_bad_obj := all_tools_expect_err(pre_bad, 'run_preprocessor_preview',
		'invalid_preprocessor')
	assert (pre_bad_obj['detail'] or { json2.Any('') }).str().trim_space().len > 0
	assert (pre_bad_obj['reason'] or { json2.Any('') }).str().trim_space().len > 0
	pre_missing := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{}', epoch, 'req-pre-missing', mut nil_ctx)
	pre_missing_obj := all_tools_expect_err(pre_missing, 'run_preprocessor_preview',
		'invalid_preprocessor')
	assert (pre_missing_obj['reason'] or { json2.Any('') }).str().contains('empty or none')
	pre_none := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"none"}', epoch, 'req-pre-none', mut nil_ctx)
	all_tools_expect_err(pre_none, 'run_preprocessor_preview', 'invalid_preprocessor')

	pre_oor := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","low_thresh":50}', epoch, 'req-pre-oor', mut nil_ctx)
	pre_oor_obj := all_tools_expect_err(pre_oor, 'run_preprocessor_preview',
		'invalid_threshold')
	assert (pre_oor_obj['detail'] or { json2.Any('') }).str().contains('[0, 1]')
	assert (pre_oor_obj['reason'] or { json2.Any('') }).str().contains('[0, 1]')

	pre_lt_neg := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","low_thresh":-0.1}', epoch, 'req-pre-lt-neg', mut nil_ctx)
	assert !pre_lt_neg.ok && pre_lt_neg.error_code == 'invalid_threshold'
		&& pre_lt_neg.result_json.contains('[0, 1]')

	pre_ht_hi := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","high_thresh":1.5}', epoch, 'req-pre-ht-hi', mut nil_ctx)
	assert !pre_ht_hi.ok && pre_ht_hi.error_code == 'invalid_threshold'
		&& pre_ht_hi.result_json.contains('[0, 1]')

	pre_lt_gt := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny","low_thresh":0.8,"high_thresh":0.2}', epoch,
		'req-pre-lt-gt', mut nil_ctx)
	pre_lt_gt_obj := all_tools_expect_err(pre_lt_gt, 'run_preprocessor_preview',
		'invalid_threshold')
	assert (pre_lt_gt_obj['reason'] or { json2.Any('') }).str().contains('<=')

	mut empty_pre_sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-pre-empty'
	}
	pre_noimg := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut empty_pre_sess, 'run_preprocessor_preview',
		'{"preprocessor":"canny"}', epoch, 'req-pre-noimg', mut nil_ctx)
	all_tools_expect_err(pre_noimg, 'run_preprocessor_preview', 'no_image')
	record_tool_cov(trace_path, 'run_preprocessor_preview')

	// 8. run_diffusion_edit: model resolution + distilled clamping + forwarded args + pixel match + error paths
	diff_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"add sunset sky","steps":50,"cfg_scale":8.0,"strength":0.6,"seed":7}',
		epoch, 'req-diff-ok', mut nil_ctx)
	assert diff_ok.ok
	diff_obj := all_tools_decode_obj(diff_ok.result_json)
	assert (diff_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (diff_obj['is_distilled'] or { json2.Any(false) }).bool() == true
	assert (diff_obj['params_clamped'] or { json2.Any(false) }).bool() == true
	assert (diff_obj['steps'] or { json2.Any(0) }).int() == 12
	assert (diff_obj['cfg_scale'] or { json2.Any(0.0) }).f64() == 3.5
	assert (diff_obj['diffusion_calls_used'] or { json2.Any(0) }).int() == 1
	assert (diff_obj['seed'] or { json2.Any(0) }).int() == 7
	assert (diff_obj['width'] or { json2.Any(0) }).int() == 64
	assert (diff_obj['height'] or { json2.Any(0) }).int() == 64
	assert (diff_obj['diff_status'] or { json2.Any('') }).str() == 'no_previous_layer', 'first staged layer must report no_previous_layer overall status, got ${(diff_obj['diff_status'] or { json2.Any('') }).str()}'
	assert (diff_obj['mean_abs_diff_vs_base'] or { json2.Any(0.0) }).f64() > 0.0
	assert (diff_obj['mean_abs_diff_vs_base_norm'] or { json2.Any(0.0) }).f64() > 0.0
	assert (diff_obj['prev_diff_status'] or { json2.Any('') }).str() == 'no_previous_layer'
	assert diff_ok.summary == 'Staged diffusion edit S2'
	diff_staged_tmp := diff_ok.staged_layer or { panic('expected staged S2') }
	assert diff_staged_tmp.committed == false
	assert diff_staged_tmp.width == 64 && diff_staged_tmp.height == 64
	assert cap.calls == 1, 'expected mock_gen called once, got ${cap.calls}'
	assert cap.prompt == 'add sunset sky', 'unexpected forwarded prompt: ${cap.prompt}'
	assert cap.seed == 7, 'unexpected forwarded seed: ${cap.seed}'
	assert cap.has_init_img, 'expected init_img != none forwarded to mock_gen'
	assert cap.strength > 0.59 && cap.strength < 0.61, 'unexpected forwarded strength: ${cap.strength}'
	assert cap.width == 64 && cap.height == 64, 'expected default canvas dims 64x64, got ${cap.width}x${cap.height}'

	// Explicit width/height override (e.g. native 1024x1024 from a 64x64 canvas), capped to max_recommended_px.
	mut dim_sess := all_tools_make_session_from_rgba('all-tools-diff-dims', edge_rgba, 64,
		64)
	dim_sess.active_model = 'mock-qwen-turbo-exl3-5bit'
	diff_dim := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut dim_sess, 'run_diffusion_edit',
		'{"prompt":"upscale to native","width":1024,"height":1024,"seed":8,"loras":[{"name":"style_boost","weight":0.75,"text_weight":0.5,"start_step":0.1,"end_step":0.9}]}',
		epoch, 'req-diff-dim', mut nil_ctx)
	assert diff_dim.ok
	assert cap.calls == 2
	assert cap.width == 1024 && cap.height == 1024, 'expected forwarded dims 1024x1024, got ${cap.width}x${cap.height}'
	assert cap.loras.len == 1, 'expected 1 forwarded lora on plan.stages[0].loras, got ${cap.loras.len}'
	assert cap.loras[0].name == 'style_boost'
	assert cap.loras[0].weight > 0.74 && cap.loras[0].weight < 0.76
	assert cap.loras[0].text_weight > 0.49 && cap.loras[0].text_weight < 0.51
	assert cap.loras[0].start_step > 0.09 && cap.loras[0].start_step < 0.11
	assert cap.loras[0].end_step > 0.89 && cap.loras[0].end_step < 0.91

	diff_bad_lora := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut dim_sess, 'run_diffusion_edit',
		'{"prompt":"bad lora","loras":"not-an-array"}', epoch, 'req-diff-bad-lora', mut
		nil_ctx)
	bad_lora_obj := all_tools_expect_err(diff_bad_lora, 'run_diffusion_edit',
		'invalid_loras')
	assert (bad_lora_obj['reason'] or { json2.Any('') }).str().trim_space().len > 0
	assert diff_bad_lora.summary == 'Invalid loras argument'

	diff_oob_lora := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut dim_sess, 'run_diffusion_edit',
		'{"prompt":"bad lora weight","loras":[{"name":"style_boost","weight":3.0}]}',
		epoch, 'req-diff-oob-lora', mut nil_ctx)
	oob_lora_obj := all_tools_expect_err(diff_oob_lora, 'run_diffusion_edit',
		'invalid_loras')
	assert (oob_lora_obj['reason'] or { json2.Any('') }).str().trim_space().len > 0

	diff_bad_w := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut dim_sess, 'run_diffusion_edit',
		'{"prompt":"bad width","width":-1}', epoch, 'req-diff-bad-w', mut nil_ctx)
	bad_w_obj := all_tools_expect_err(diff_bad_w, 'run_diffusion_edit',
		'invalid_dimensions')
	assert (bad_w_obj['field'] or { json2.Any('') }).str() == 'width'
	diff_bad_h := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut dim_sess, 'run_diffusion_edit',
		'{"prompt":"bad height","height":0}', epoch, 'req-diff-bad-h', mut nil_ctx)
	bad_h_obj := all_tools_expect_err(diff_bad_h, 'run_diffusion_edit',
		'invalid_dimensions')
	assert (bad_h_obj['field'] or { json2.Any('') }).str() == 'height'

	// Empty-canvas (0x0, base_image_b64: '') text-to-image defaults to native_base_px (1024x1024).
	mut t2i_sess := image_agent.ImageAgentSession{
		session_id:     'all-tools-t2i-empty'
		active_model:   'mock-qwen-turbo-exl3-5bit'
		base_image_b64: ''
	}
	t2i_ok := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut t2i_sess, 'run_diffusion_edit',
		'{"prompt":"a misty mountain landscape at dawn","seed":9}', epoch, 'req-diff-t2i', mut
		nil_ctx)
	assert t2i_ok.ok, 'expected empty-canvas t2i to succeed, got: ${t2i_ok.result_json}'
	assert cap.calls == 3
	assert !cap.has_init_img, 'expected init_img == none for empty-canvas text-to-image'
	assert cap.width == 1024 && cap.height == 1024, 'expected native_base_px 1024x1024, got ${cap.width}x${cap.height}'
	t2i_st := t2i_ok.staged_layer or { panic('expected staged t2i layer S1') }
	assert t2i_st.layer_id == 'S1'

	sys_prompt := critic.build_agent_system_prompt_ex(&dim_sess, false, false)
	assert sys_prompt.contains('native_base_px='), 'expected native_base_px= in system prompt'
	assert sys_prompt.contains('text-to-image'), 'expected text-to-image note in system prompt'
	assert sys_prompt.contains('<=512px'), 'expected <=512px thumbnail note in system prompt'
	diff_st := diff_ok.staged_layer or { panic('expected staged diffusion S2') }
	diff_dec := image_routes.decode_bounded_image_b64(diff_st.png_b64, 'test_diff_out') or { panic(err) }
	diff_rgba := image_routes.to_rgba_u8(diff_dec) or { panic(err) }
	assert diff_dec.width == 64 && diff_dec.height == 64
	assert diff_rgba == expected_mock_rgba, 'staged diffusion layer pixels did not match mock_gen output'

	diff_miss_p := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"   "}', epoch, 'req-diff-mp', mut nil_ctx)
	all_tools_expect_err(diff_miss_p, 'run_diffusion_edit', 'missing_prompt')

	diff_miss_m := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"make brighter","model":"Unknown-Model"}', epoch, 'req-diff-mm', mut
		nil_ctx)
	miss_m_obj := all_tools_expect_err(diff_miss_m, 'run_diffusion_edit',
		'model_not_loaded')
	assert (miss_m_obj['requested_model'] or { json2.Any('') }).str() == 'Unknown-Model'
	assert (miss_m_obj['loaded_model'] or { json2.Any('') }).str().len > 0
	assert (miss_m_obj['detail'] or { json2.Any('') }).str().trim_space().len > 0
	assert (miss_m_obj['reason'] or { json2.Any('') }).str().trim_space().len > 0
	record_tool_cov(trace_path, 'run_diffusion_edit')

	// 9. run_upscale_detail: lanczos3 AND auto_levels: true vs auto_levels: false
	mut sess_no_al := all_tools_make_session_from_rgba('all-tools-upscale-no-al',
		expected_mock_rgba, 64, 64)
	up_no_al := ia_at_exec(mut sess_no_al, 'run_upscale_detail',
		'{"scale":1.5,"resampler":"lanczos3","auto_levels":false}', epoch, 'req-up-no-al', mut
		nil_ctx)
	assert up_no_al.ok
	up_no_al_st := up_no_al.staged_layer or { panic('expected staged upscale without auto_levels') }
	up_no_al_dec := image_routes.decode_bounded_image_b64(up_no_al_st.png_b64, 'test_up_no_al') or {
		panic(err)
	}
	up_no_al_rgba := image_routes.to_rgba_u8(up_no_al_dec) or { panic(err) }
	assert up_no_al_dec.width == 96 && up_no_al_dec.height == 96
	no_al_var, no_al_min, no_al_max := all_tools_rgb_stats(up_no_al_rgba, up_no_al_dec.width,
		up_no_al_dec.height)
	assert no_al_var > 50.0, 'expected non-trivial pixel variance without auto_levels, got ${no_al_var}'

	up_ok := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"resampler":"lanczos3","auto_levels":true}', epoch, 'req-up-ok', mut
		nil_ctx)
	assert up_ok.ok
	up_obj := all_tools_decode_obj(up_ok.result_json)
	assert (up_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S3'
	assert (up_obj['width'] or { json2.Any(0) }).int() == 96
	assert (up_obj['height'] or { json2.Any(0) }).int() == 96
	assert (up_obj['ok'] or { json2.Any(false) }).bool() == true
	assert up_ok.summary == 'Staged upscale S3 (96x96)'
	up_st := up_ok.staged_layer or { panic('expected staged upscale S3') }
	assert up_st.png_b64.len > 0 && up_st.width == 96 && up_st.height == 96
	up_dec := image_routes.decode_bounded_image_b64(up_st.png_b64, 'test_up_al') or { panic(err) }
	up_rgba := image_routes.to_rgba_u8(up_dec) or { panic(err) }
	assert up_dec.width == 96 && up_dec.height == 96
	al_var, al_min, al_max := all_tools_rgb_stats(up_rgba, up_dec.width, up_dec.height)
	assert al_var > 50.0, 'expected non-trivial pixel variance with auto_levels, got ${al_var}'
	al_range := al_max - al_min
	no_al_range := no_al_max - no_al_min
	assert al_range > no_al_range, 'expected auto_levels range (${al_range}) > non-auto_levels range (${no_al_range})'
	assert al_min <= 1 && al_max >= 254, 'expected auto_levels full stretch [0..255], got [${al_min}..${al_max}]'
	// Negative upscale payloads (validation ordering: scale -> dims -> resampler -> seed/amounts).
	up_bad_scale := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":0}', epoch, 'req-up-scale0', mut nil_ctx)
	all_tools_expect_err(up_bad_scale, 'run_upscale_detail', 'invalid_scale')
	up_bad_scale2 := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":4.5}', epoch, 'req-up-scale45', mut nil_ctx)
	all_tools_expect_err(up_bad_scale2, 'run_upscale_detail', 'invalid_scale')
	up_bad_resampler := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"resampler":"nearest"}', epoch, 'req-up-res', mut nil_ctx)
	all_tools_expect_err(up_bad_resampler, 'run_upscale_detail', 'invalid_resampler')
	up_bad_seed := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"grain_seed":-1}', epoch, 'req-up-seed', mut nil_ctx)
	all_tools_expect_err(up_bad_seed, 'run_upscale_detail', 'invalid_grain_seed')
	up_bad_sharpen := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"sharpen_amount":5.0}', epoch, 'req-up-sharp', mut nil_ctx)
	all_tools_expect_err(up_bad_sharpen, 'run_upscale_detail', 'invalid_sharpen_amount')
	up_bad_cas := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"cas_amount":-0.5}', epoch, 'req-up-cas', mut nil_ctx)
	all_tools_expect_err(up_bad_cas, 'run_upscale_detail', 'invalid_cas_amount')
	up_bad_grain := ia_at_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.5,"grain_intensity":2.0}', epoch, 'req-up-grain', mut nil_ctx)
	all_tools_expect_err(up_bad_grain, 'run_upscale_detail', 'invalid_grain_intensity')
	mut no_img_sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-upscale-noimg'
	}
	up_noimg := ia_at_exec(mut no_img_sess, 'run_upscale_detail',
		'{"scale":1.5}', epoch, 'req-up-noimg', mut nil_ctx)
	all_tools_expect_err(up_noimg, 'run_upscale_detail', 'no_image')
	record_tool_cov(trace_path, 'run_upscale_detail')
}

fn test_control_studio_inspect_result_and_ask_user() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	assert image_agent.image_agent_allowed_ui_actions.len == 16
	mut sess := all_tools_make_session_from_rgba('all-tools-ui', all_tools_make_split_rgba(16,
		16), 16, 16)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// 10. control_studio: ALL 13 allowed UI actions + reject internal & exec_js actions
	for action in image_agent.image_agent_control_studio_actions {
		params_str := if action == 'snapshot_restore' {
			'{"steps":20,"name":"snap_1"}'
		} else {
			'{"steps":20}'
		}
		out := ia_at_exec(mut sess, 'control_studio',
			'{"action":"${action}","params":${params_str}}', epoch, 'req-cs-${action}', mut
			nil_ctx)
		assert out.ok, 'control_studio failed for allowed action ${action}: ${out.result_json}'
		assert out.ui_action_json.contains('"action":"${action}"')
		assert out.ui_action_json.contains('"steps":20')
	}
	for internal_act in ['run_layer_ops', 'save_skill', 'delete_skill', 'exec_js'] {
		cs_bad := ia_at_exec(mut sess, 'control_studio',
			'{"action":"${internal_act}","params":{"code":"alert(1)"}}', epoch, 'req-cs-bad-${internal_act}',
			mut nil_ctx)
		assert !cs_bad.ok && cs_bad.error_code == 'invalid_ui_action'
	}
	record_tool_cov(trace_path, 'control_studio')

	// 11. inspect_result: base, staged S1, fallback on missing with base, and layer_not_found on empty session
	ir_base := ia_at_exec(mut sess, 'inspect_result', '{"layer_id":"base"}',
		epoch, 'req-ir-base', mut nil_ctx)
	assert ir_base.ok
	assert ir_base.preview_layer_id == 'base'
	assert ir_base.preview_thumb_b64.len > 0
	assert ir_base.result_json.contains('"preview_is_downscaled_thumbnail":true')
	assert ir_base.result_json.contains('"preview_max_dim":1400')

	_ = sess.stage_layer('Bright', 'image', all_tools_make_edge_rgba(16, 16), 16, 16,
		'base') or { panic(err) }
	ir_s1 := ia_at_exec(mut sess, 'inspect_result', '{"layer_id":"S1"}',
		epoch, 'req-ir-s1', mut nil_ctx)
	assert ir_s1.ok
	assert ir_s1.preview_layer_id == 'S1'
	assert ir_s1.preview_ref_thumb_b64.len > 0
	assert ir_s1.result_json.contains('"preview_is_downscaled_thumbnail":true')
	assert ir_s1.result_json.contains('"preview_max_dim":1400')
	insp_imgs, _ := critic.build_inspect_visual_attachments(&sess, &ir_s1)
	assert insp_imgs.len == 2
	assert insp_imgs[0].label.contains('Downscaled preview thumbnail')
	assert insp_imgs[0].label.contains('1400px')
	assert insp_imgs[1].label.contains('Downscaled preview thumbnail')
	assert insp_imgs[1].label.contains('1400px')

	ir_fb := ia_at_exec(mut sess, 'inspect_result', '{"layer_id":"S999"}',
		epoch, 'req-ir-fb', mut nil_ctx)
	assert ir_fb.ok
	fb_obj := all_tools_decode_obj(ir_fb.result_json)
	assert (fb_obj['fallback_used'] or { json2.Any(false) }).bool() == true
	assert (fb_obj['requested_layer_id'] or { json2.Any('') }).str() == 'S999'

	mut empty_sess := image_agent.ImageAgentSession{
		session_id: 'empty-inspect'
	}
	ir_miss := ia_at_exec(mut empty_sess, 'inspect_result',
		'{"layer_id":"S999"}', epoch, 'req-ir-miss', mut nil_ctx)
	assert !ir_miss.ok && ir_miss.error_code == 'layer_not_found'
	record_tool_cov(trace_path, 'inspect_result')

	// 12. ask_user: valid question + missing_question
	au_ok := ia_at_exec(mut sess, 'ask_user',
		'{"question":"Keep background warm or cool?","options":["Warm","Cool"],"allow_free_text":false}',
		epoch, 'req-au-ok', mut nil_ctx)
	assert au_ok.ok
	assert au_ok.pause_for_user
	assert au_ok.ask_question == 'Keep background warm or cool?'
	assert au_ok.ask_options == ['Warm', 'Cool']
	assert !au_ok.allow_free_text

	au_miss := ia_at_exec(mut sess, 'ask_user', '{"question":"   "}',
		epoch, 'req-au-miss', mut nil_ctx)
	assert !au_miss.ok && au_miss.error_code == 'missing_question'
	record_tool_cov(trace_path, 'ask_user')
}

fn test_web_search_and_web_fetch_positive_loopback_and_ssrf_deny() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	port, mut listener, srv_thread := all_tools_start_mock_http(fn (req string) string {
		path := all_tools_req_path(req)
		if path.starts_with('/search') {
			body := '{"results":[{"title":"Color Grading Guide","url":"https://example.invalid/guide","content":"Use curves for balanced midtones."}]}'
			return 'HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		if path == '/page' {
			body := '<html><body><h1>Studio Lighting</h1><p>Soft key light reduces harsh shadows across portrait subjects consistently and evenly.</p></body></html>'
			return 'HTTP/1.1 200 OK\r\nContent-Type: text/html\r\nContent-Length: ${body.len}\r\nConnection: close\r\n\r\n${body}'
		}
		return 'HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\nConnection: close\r\n\r\n'
	}) or { panic(err) }
	defer {
		listener.close() or {}
		srv_thread.wait()
	}

	mut sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-web'
	}
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// 13 & 14 positive paths via explicit loopback test allowlist (127.0.0.0/8).
	mut allow_ctx, tmp_dir := all_tools_make_web_ctx(true, 'http://127.0.0.1:${port}',
		'127.0.0.0/8')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	ws_ok := ia_at_exec(mut sess, 'web_search',
		'{"query":"color grading curves"}', epoch, 'req-ws-ok', mut allow_ctx)
	assert ws_ok.ok, 'web_search loopback failed: ${ws_ok.result_json}'
	ws_obj := all_tools_decode_obj(ws_ok.result_json)
	assert (ws_obj['success'] or { json2.Any(false) }).bool() == true
	ws_results := (ws_obj['results'] or { json2.Any([]json2.Any{}) }).as_array()
	assert ws_results.len == 1
	assert (ws_results[0].as_map()['title'] or { json2.Any('') }).str() == 'Color Grading Guide'
	assert (ws_results[0].as_map()['url'] or { json2.Any('') }).str() == 'https://example.invalid/guide'
	assert (ws_results[0].as_map()['snippet'] or { json2.Any('') }).str().contains('curves')
	assert ws_ok.summary == 'Completed web search'
	assert ws_ok.error_code == ''
	record_tool_cov(trace_path, 'web_search')

	wf_ok := ia_at_exec(mut sess, 'web_fetch',
		'{"url":"http://127.0.0.1:${port}/page"}', epoch, 'req-wf-ok', mut allow_ctx)
	assert wf_ok.ok, 'web_fetch loopback failed: ${wf_ok.result_json}'
	wf_obj := all_tools_decode_obj(wf_ok.result_json)
	assert (wf_obj['success'] or { json2.Any(false) }).bool() == true
	assert (wf_obj['content'] or { json2.Any('') }).str().contains('Studio Lighting')
	assert (wf_obj['content'] or { json2.Any('') }).str().contains('Soft key light')
	assert wf_ok.summary == 'Fetched web page'
	assert wf_ok.error_code == ''

	// 404 fetch must fail closed with structured error payload + non-empty summary.
	wf_404 := ia_at_exec(mut sess, 'web_fetch',
		'{"url":"http://127.0.0.1:${port}/missing"}', epoch, 'req-wf-404', mut allow_ctx)
	assert !wf_404.ok, 'web_fetch 404 must not succeed'
	assert wf_404.error_code.trim_space().len > 0, 'web_fetch 404 missing error_code'
	wf_404_obj := all_tools_decode_obj(wf_404.result_json)
	assert (wf_404_obj['success'] or { json2.Any(true) }).bool() == false
	assert wf_404.summary.contains('Web fetch failed:')

	// Unconditional metadata SSRF denial even when loopback is allowlisted.
	wf_meta := ia_at_exec(mut sess, 'web_fetch',
		'{"url":"http://169.254.169.254/latest/meta-data/"}', epoch, 'req-wf-meta', mut
		allow_ctx)
	assert !wf_meta.ok && wf_meta.error_code == 'ssrf_refused'

	// Default-deny loopback when allowed_nets is empty.
	mut deny_ctx, tmp_dir2 := all_tools_make_web_ctx(true, 'http://127.0.0.1:${port}',
		'')
	defer {
		os.rmdir_all(tmp_dir2) or {}
	}
	wf_loop_deny := ia_at_exec(mut sess, 'web_fetch',
		'{"url":"http://127.0.0.1:${port}/page"}', epoch, 'req-wf-deny', mut deny_ctx)
	assert !wf_loop_deny.ok && wf_loop_deny.error_code == 'ssrf_refused'
	record_tool_cov(trace_path, 'web_fetch')
}

fn test_agent_skills_tools_coverage() {
	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	old_env := os.getenv('ES_AGENT_SKILLS_PATH')
	tmp_path := os.join_path(os.temp_dir(), 'esv_all_tools_skills_${os.getpid()}.json')
	os.rm(tmp_path) or {}
	os.setenv('ES_AGENT_SKILLS_PATH', tmp_path, true)
	defer {
		if old_env.len == 0 {
			os.unsetenv('ES_AGENT_SKILLS_PATH')
		} else {
			os.setenv('ES_AGENT_SKILLS_PATH', old_env, true)
		}
		os.rm(tmp_path) or {}
	}

	mut sess := image_agent.ImageAgentSession{
		session_id: 'all-tools-skills'
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// 15. list_skills
	ls := ia_at_exec(mut sess, 'list_skills', '{}', epoch, 'req-sk-ls', mut
		nil_ctx)
	assert ls.ok
	ls_obj := all_tools_decode_obj(ls.result_json)
	assert (ls_obj['count'] or { json2.Any(0) }).int() >= 8
	record_tool_cov(trace_path, 'list_skills')

	// 16. read_skill
	rs := ia_at_exec(mut sess, 'read_skill',
		'{"id":"localized_masked_inpaint"}', epoch, 'req-sk-rs', mut nil_ctx)
	assert rs.ok && rs.result_json.contains('run_selection_mask')
	rs_miss := ia_at_exec(mut sess, 'read_skill', '{"id":"missing_id"}',
		epoch, 'req-sk-rs-miss', mut nil_ctx)
	assert !rs_miss.ok && rs_miss.error_code == 'skill_not_found'
	record_tool_cov(trace_path, 'read_skill')

	// 17. save_skill (session + server)
	ss_sess := ia_at_exec(mut sess, 'save_skill',
		'{"id":"cov_sess_sk","title":"Cov Session","summary":"Test","body":"Body.","scope":"session"}',
		epoch, 'req-sk-ss-sess', mut nil_ctx)
	assert ss_sess.ok && ss_sess.ui_action_json.contains('"action":"save_skill"')
	ss_srv := ia_at_exec(mut sess, 'save_skill',
		'{"id":"cov_srv_sk","title":"Cov Server","summary":"Test","body":"Body.","scope":"server"}',
		epoch, 'req-sk-ss-srv', mut nil_ctx)
	assert !ss_srv.ok && ss_srv.error_code == 'forbidden_skill_scope'
	mut sk_irh := image_agent.ImageAgentRouteState{
		skills_cfg: image_agent.AgentSkillsConfig{
			path: tmp_path
		}
	}
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 0
	record_tool_cov(trace_path, 'save_skill')

	// 18. delete_skill (session + server deny + readonly base deny)
	ds_sess := ia_at_exec(mut sess, 'delete_skill',
		'{"id":"cov_sess_sk","scope":"session"}', epoch, 'req-sk-ds-sess', mut nil_ctx)
	assert ds_sess.ok && ds_sess.ui_action_json.contains('"action":"delete_skill"')
	ds_srv := ia_at_exec(mut sess, 'delete_skill',
		'{"id":"cov_srv_sk","scope":"server"}', epoch, 'req-sk-ds-srv', mut nil_ctx)
	assert !ds_srv.ok && ds_srv.error_code == 'forbidden_skill_scope'
	assert image_agent.load_server_agent_skills(mut sk_irh).len == 0
	ds_base := ia_at_exec(mut sess, 'delete_skill',
		'{"id":"localized_masked_inpaint","scope":"session"}', epoch, 'req-sk-ds-base', mut
		nil_ctx)
	assert !ds_base.ok && ds_base.error_code == 'readonly_base_skill'
	record_tool_cov(trace_path, 'delete_skill')
}

fn test_multimodal_context_pins_original_and_latest_working_image_and_dedups() {
	mut sess := image_agent.ImageAgentSession{
		session_id:         'ctx-pin-both'
		original_thumb_b64: 'ORIG_ANCHOR_B64'
		base_thumb_b64:     'ORIG_ANCHOR_B64'
		staged:             [
			image_agent.ImageAgentStagedLayer{
				layer_id:  'S1'
				kind:      'image'
				thumb_b64: 'LATEST_WORK_S1_B64'
				committed: false
			},
			image_agent.ImageAgentStagedLayer{
				layer_id:  'S2'
				kind:      'mask'
				thumb_b64: 'MASK_FRAME_6'
				committed: false
			},
		]
	}
	sess.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'Edit background'
		images:  [
			image_agent.ImageAgentAttachment{
				b64:   'ORIG_ANCHOR_B64'
				label: 'ORIGINAL source image (before edits):'
			},
			image_agent.ImageAgentAttachment{
				b64:    'PINNED_USER_REF_B64'
				label:  'User reference 1'
				pinned: true
			},
		]
	}
	sess.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'LATEST current image (S1):'
		images:  [
			image_agent.ImageAgentAttachment{
				b64:   'LATEST_WORK_S1_B64'
				label: 'LATEST current image (S1):'
			},
		]
	}
	// Intermediate inspect_result repeats ORIG_ANCHOR_B64 (must be deduplicated).
	sess.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'Grounding check — compare:'
		images:  [
			image_agent.ImageAgentAttachment{
				b64:   'ORIG_ANCHOR_B64'
				label: 'Downscaled preview thumbnail of original reference:'
			},
		]
	}
	// 6 subsequent mask/preview/analyze calls would evict S1 without dual-anchor pinning.
	for i := 1; i <= 6; i++ {
		sess.messages << image_agent.ImageAgentMessage{
			role:    'user'
			content: 'Visual preview mask ${i}:'
			images:  [
				image_agent.ImageAgentAttachment{
					b64:   'MASK_FRAME_${i}'
					label: 'Downscaled preview thumbnail of mask ${i}:'
				},
			]
		}
	}
	req_json := ia_at_build('test-vlm', 'medium', &sess, false, false)
	assert req_json.contains('ORIG_ANCHOR_B64')
	assert req_json.count('ORIG_ANCHOR_B64') == 1
	assert req_json.contains('LATEST_WORK_S1_B64')
	assert req_json.contains('PINNED_USER_REF_B64')
	assert req_json.contains('MASK_FRAME_6')
	assert !req_json.contains('MASK_FRAME_1')
	assert !req_json.contains('MASK_FRAME_2')
	// Total images = 1 pinned ref + image_agent_max_kept_vision_frames (orig + latest + 4 masks).
	assert req_json.count('"type":"image_url"') == critic.image_agent_max_kept_vision_frames + 1
}

fn test_followup_turn_attaches_both_original_and_latest_canvas() {
	mut ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	port := (ln.addr() or { panic(err) }).port() or { panic(err) }
	srv := spawn fn (mut l net.TcpListener) string {
		mut c := l.accept() or { return '' }
		defer {
			c.close() or {}
		}
		mut buf := []u8{len: 8192}
		mut raw := ''
		mut body_out := ''
		for {
			n := c.read(mut buf) or { break }
			if n <= 0 {
				break
			}
			raw += buf[..n].bytestr()
			if hdr_end := raw.index('\r\n\r\n') {
				hdr := raw[..hdr_end]
				mut cl := 0
				for line in hdr.split('\r\n') {
					if line.to_lower().starts_with('content-length:') {
						cl = line.all_after(':').trim_space().int()
					}
				}
				if raw.len - (hdr_end + 4) >= cl {
					body_out = raw[hdr_end + 4..hdr_end + 4 + cl]
					break
				}
			}
		}
		sse := 'data: {"choices":[{"delta":{"content":"Checked both images."},"finish_reason":"stop"}]}\n\ndata: [DONE]\n\n'
		resp := 'HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: ${sse.len}\r\nConnection: close\r\n\r\n${sse}'
		c.write_string(resp) or {}
		return body_out
	}(mut ln)
	defer {
		ln.close() or {}
	}
	mut cs := config.new_config_store(config.RuntimeConfig{ served_name: 'test-model' })
	mut pt := kv_core.new_page_table(32, 256, true, true)
	mut h := srv_http.new_handler(mut cs, mut pt, srv_http.ServerOptions{})
	defer { h.close_resources() }
	prompt_assist.configure_prompt_assist_with_state(mut h.image_st.prompt_assist_st, 'http://127.0.0.1:${port}/v1/chat/completions', 'mock-vlm',
		'', '127.0.0.0/8') or { panic(err) }

	orig_rgba := all_tools_make_split_rgba(16, 16)
	edit_rgba := all_tools_make_edge_rgba(16, 16)
	orig_png := imaging.encode_png(orig_rgba, 16, 16, 4) or { panic(err) }
	edit_png := imaging.encode_png(edit_rgba, 16, 16, 4) or { panic(err) }
	orig_b64 := base64.encode(orig_png)
	edit_b64 := base64.encode(edit_png)
	assert orig_b64 != edit_b64
	req_json := '{"session_id":"ctx_followup_1","user_reply":"Adjust contrast vs original","original_image_b64":"${orig_b64}","image_b64":"${edit_b64}","max_turns":1}'
	req_map := infra.decode_json_object(req_json) or { panic(err) }

	mut pair_ln := net.listen_tcp(.ip, '127.0.0.1:0') or { panic(err) }
	pair_port := (pair_ln.addr() or { panic(err) }).port() or { panic(err) }
	mut client_conn := net.dial_tcp('127.0.0.1:${pair_port}') or { panic(err) }
	mut server_conn := pair_ln.accept() or { panic(err) }
	defer {
		pair_ln.close() or {}
		client_conn.close() or {}
	}
	h.image_agent_st.stream_image_agent_edit_map(req_map, 'req-followup-both', mut server_conn)
	server_conn.close() or {}
	body := srv.wait()
	assert body.len > 0
	assert body.contains('ORIGINAL source image (before edits)')
	assert body.contains('LATEST current canvas (after edits')
	assert body.contains(orig_b64)
	assert body.contains(edit_b64)
}

fn test_inspect_result_defaults_to_latest_image_layer_and_original_ref() {
	mut sess := all_tools_make_session_from_rgba('ctx-inspect-img', all_tools_make_split_rgba(16,
		16), 16, 16)
	sess.original_thumb_b64 = 'TRUE_ORIGINAL_ANCHOR_B64'
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	// Stage S1(image) followed by S2(mask) and S3(preview).
	_ = sess.stage_layer('EditImg', 'image', all_tools_make_edge_rgba(16, 16), 16, 16, 'base') or {
		panic(err)
	}
	_ = sess.stage_layer('SelMask', 'mask', all_tools_make_split_rgba(16, 16), 16, 16, 'S1') or {
		panic(err)
	}
	_ = sess.stage_layer('EdgePrev', 'preview', all_tools_make_split_rgba(16, 16), 16, 16, 'S1') or {
		panic(err)
	}
	out := ia_at_exec(mut sess, 'inspect_result', '{}', epoch, 'req-ir-img', mut
		nil_ctx)
	assert out.ok
	assert out.preview_layer_id == 'S1'
	assert out.preview_ref_thumb_b64 == 'TRUE_ORIGINAL_ANCHOR_B64'

	// When only a mask layer exists (no image layer), empty layer_id falls back to S1(mask).
	mut mask_only := all_tools_make_session_from_rgba('ctx-inspect-mask', all_tools_make_split_rgba(16,
		16), 16, 16)
	_ = mask_only.stage_layer('OnlyMask', 'mask', all_tools_make_edge_rgba(16, 16), 16, 16, 'base') or {
		panic(err)
	}
	out_mask := ia_at_exec(mut mask_only, 'inspect_result', '{}', epoch,
		'req-ir-mask', mut nil_ctx)
	assert out_mask.ok
	assert out_mask.preview_layer_id == 'S1'
}

fn test_trim_agent_messages_retains_both_original_and_latest_working_image() {
	mut sess := image_agent.ImageAgentSession{
		session_id:         'ctx-trim-both'
		original_thumb_b64: 'TRIM_ORIG_B64'
		base_thumb_b64:     'TRIM_ORIG_B64'
		staged:             [
			image_agent.ImageAgentStagedLayer{
				layer_id:  'S1'
				kind:      'image'
				thumb_b64: 'TRIM_LATEST_WORK_B64'
				committed: false
			},
		]
	}
	sess.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'Initial edit request'
		images:  [
			image_agent.ImageAgentAttachment{
				b64:   'TRIM_ORIG_B64'
				label: 'ORIGINAL source image (before edits):'
			},
		]
	}
	sess.messages << image_agent.ImageAgentMessage{
		role:    'assistant'
		content: 'Applied edit'
	}
	sess.messages << image_agent.ImageAgentMessage{
		role:    'user'
		content: 'LATEST current image (S1):'
		images:  [
			image_agent.ImageAgentAttachment{
				b64:   'TRIM_LATEST_WORK_B64'
				label: 'LATEST current image (S1):'
			},
		]
	}
	for i := 0; i < image_agent.image_agent_max_messages + 12; i++ {
		sess.messages << image_agent.ImageAgentMessage{
			role:    if i % 2 == 0 { 'assistant' } else { 'user' }
			content: 'turn_msg_${i}'
		}
	}
	image_agent.trim_agent_messages_locked(mut sess)
	assert sess.messages.len <= image_agent.image_agent_max_messages
	req_json := ia_at_build('test-vlm', 'medium', &sess, false, false)
	assert req_json.contains('TRIM_ORIG_B64')
	assert req_json.contains('TRIM_LATEST_WORK_B64')
}

fn test_edits_since_inspect_tracks_deterministic_ops_and_upscale() {
	mut sess := all_tools_make_session_from_rgba('ctx-edits-cnt', all_tools_make_split_rgba(16, 16),
		16, 16)
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)
	assert sess.edits_since_inspect == 0

	op_out := ia_at_exec(mut sess, 'run_deterministic_ops',
		'{"ops":[{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.85,"gamma":1.4}}]}',
		epoch, 'req-cnt-op', mut nil_ctx)
	assert op_out.ok
	assert sess.edits_since_inspect == 1

	up_out := ia_at_exec(mut sess, 'run_upscale_detail', '{"scale":1.5}',
		epoch, 'req-cnt-up', mut nil_ctx)
	assert up_out.ok
	assert sess.edits_since_inspect == 2

	ir_out := ia_at_exec(mut sess, 'inspect_result', '{}', epoch, 'req-cnt-ir', mut
		nil_ctx)
	assert ir_out.ok
	assert sess.edits_since_inspect == 0

	trace_path := os.getenv('ES_COV_TRACE_FILE').trim_space()
	b_out := ia_at_exec(mut sess, 'batch', '{"steps":[{"tool":"inspect_layer_stack","arguments":{}}]}',
		epoch, 'req-cnt-batch', mut nil_ctx)
	assert b_out.ok
	record_tool_cov(trace_path, 'batch')
}
