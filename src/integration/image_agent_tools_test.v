// Purpose: Dedicated stem-matched unit & boundary tests for src/server/image_agent_tools.v.
// Targets: execute_agent_tool_call_with_ctx, exec_agent_deterministic_ops,
//          inspect_layer_stack, analyze_image_region (bounds + sample_point + quality_audit),
//          run_layer_ops, control_studio, and unit-region coordinate helpers.
module integration

import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.web_tools

fn ia_new_wired_agent_state(mut img_ref image_routes.ImageRoutesHandler) &image_agent.ImageAgentRouteState {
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
	return agent_st
}

fn ia_tools_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn make_tools_test_session(w int, h int) image_agent.ImageAgentSession {
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			rgba[idx] = u8(if x < w / 2 { 40 + x * 4 } else { 180 + (x - w / 2) * 4 })
			rgba[idx + 1] = u8(if y < h / 2 { 60 + y * 4 } else { 140 + (y - h / 2) * 4 })
			rgba[idx + 2] = u8(100)
			rgba[idx + 3] = 255
		}
	}
	png := imaging.encode_png(rgba, w, h, 4) or { panic(err) }
	return image_agent.ImageAgentSession{
		session_id:     'sess-tools-test'
		base_image_b64: base64.encode(png)
		base_rgba:      rgba
		base_width:     w
		base_height:    h
		active_model:   'sdxl-test'
	}
}

fn test_agent_tools_unknown_invalid_and_ask_user() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	bad_json := ia_tools_exec(mut s, 'inspect_layer_stack', '{"broken":', 0, 'r1', mut ctx)
	assert !bad_json.ok && bad_json.error_code == 'invalid_tool_args'

	unk := ia_tools_exec(mut s, 'nonexistent_tool', '{}', 0, 'r2', mut ctx)
	assert !unk.ok && unk.error_code == 'unknown_tool' && unk.result_json.contains('"valid_tools"')

	web := ia_tools_exec(mut s, 'web_search', '{"query":"test"}', 0, 'r3', mut ctx)
	assert !web.ok && web.error_code == 'web_tools_disabled'

	ask_bad := ia_tools_exec(mut s, 'ask_user', '{"question":"  "}', 0, 'r4', mut ctx)
	assert !ask_bad.ok && ask_bad.error_code == 'missing_question'

	ask_ok := ia_tools_exec(mut s, 'ask_user', '{"question":"Crop?","options":["Yes","No"],"allow_free_text":false}', 0, 'r5', mut ctx)
	assert ask_ok.ok && ask_ok.pause_for_user && ask_ok.ask_question == 'Crop?'
	assert ask_ok.ask_options == ['Yes', 'No'] && !ask_ok.allow_free_text
}

fn test_agent_tools_inspect_layer_stack_and_list_assets() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	assets := ia_tools_exec(mut s, 'list_assets', '{}', 0, 'r1', mut ctx)
	assert assets.ok && assets.result_json.contains('"models"') && assets.result_json.contains('"preprocessors"')

	empty_stack := ia_tools_exec(mut s, 'inspect_layer_stack', '{}', 0, 'r2', mut ctx)
	assert empty_stack.ok && empty_stack.summary == 'Inspected 0 staged layers'
	assert empty_stack.result_json.contains('"base_width":16')
	assert empty_stack.result_json.contains('"active_model":"sdxl-test"')
	assert empty_stack.result_json.contains('"has_selection":false')

	_ := s.stage_layer('LayerOne', 'image', s.base_rgba, 16, 16, 'base') or { panic(err) }
	one_stack := ia_tools_exec(mut s, 'inspect_layer_stack', '', 0, 'r3', mut ctx)
	assert one_stack.ok && one_stack.summary == 'Inspected 1 staged layers'
	assert one_stack.result_json.contains('"layer_id":"S1"') && one_stack.result_json.contains('"label":"LayerOne"')
}

fn test_agent_tools_analyze_image_region_bounds_sample_and_quality() {
	mut empty_s := image_agent.ImageAgentSession{ session_id: 'sess-empty' }
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	no_img := ia_tools_exec(mut empty_s, 'analyze_image_region', '{}', 0, 'r0', mut ctx)
	assert !no_img.ok && no_img.error_code == 'no_image'

	mut s := make_tools_test_session(16, 16)
	no_layer := ia_tools_exec(mut s, 'analyze_image_region', '{"layer_id":"S99"}', 0, 'r1', mut ctx)
	assert !no_layer.ok && no_layer.error_code == 'layer_not_found'

	bad_reg := ia_tools_exec(mut s, 'analyze_image_region', '{"region":[0,0,1.5,1]}', 0, 'r2', mut ctx)
	assert !bad_reg.ok && bad_reg.error_code == 'invalid_region'

	bad_x1 := ia_tools_exec(mut s, 'analyze_image_region', '{"x1":-0.1}', 0, 'r3', mut ctx)
	assert !bad_x1.ok && bad_x1.error_code == 'invalid_region'

	bad_sp := ia_tools_exec(mut s, 'analyze_image_region', '{"sample_point":[1.2,0.5]}', 0, 'r4', mut ctx)
	assert !bad_sp.ok && bad_sp.error_code == 'invalid_sample_point'

	ok := ia_tools_exec(mut s, 'analyze_image_region', '{"region":[0.0,0.0,0.5,0.5],"sample_point":[0.25,0.25],"sample_radius":1}', 0, 'r5', mut ctx)
	assert ok.ok && ok.preview_layer_id == 'base' && ok.preview_dims == '16x16' && ok.preview_thumb_b64.len > 0
	assert ok.result_json.contains('"pixels":64') && ok.result_json.contains('"sampled_color":')
	assert ok.result_json.contains('"quality_audit":') && ok.result_json.contains('"std_luma":')

	assert critic.clamp_unit_f64(-0.5, 0.2) == 0.0 && critic.clamp_unit_f64(1.5, 0.2) == 1.0 && critic.clamp_unit_f64(0.4, 0.2) == 0.4
	mut am := map[string]json2.Any{}
	am['x1'] = json2.Any('bad')
	if _ := image_agent.parse_unit_region_coord(am, 'x1', 0.0) {
		assert false
	}
}

fn test_agent_tools_deterministic_ops_and_selection_mask() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	miss := ia_tools_exec(mut s, 'run_deterministic_ops', '{}', 0, 'r1', mut ctx)
	assert !miss.ok && miss.error_code == 'missing_ops'

	non_arr := ia_tools_exec(mut s, 'run_deterministic_ops', '{"ops":"bad"}', 0, 'r2', mut ctx)
	assert !non_arr.ok && non_arr.error_code == 'invalid_ops'

	empty_ops := ia_tools_exec(mut s, 'run_deterministic_ops', '{"ops":[]}', 0, 'r3', mut ctx)
	assert !empty_ops.ok && empty_ops.error_code == 'ops_count_out_of_bounds'

	non_sel := ia_tools_exec(mut s, 'run_selection_mask', '{"ops":[{"op":"tone.levels","params":{"gamma":1.2}}]}', 0, 'r4', mut ctx)
	assert !non_sel.ok && non_sel.error_code == 'non_selection_op'

	sel_ok := ia_tools_exec(mut s, 'run_selection_mask', '{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.0,"y":0.0,"w":0.5,"h":0.5}}]}', 0, 'r5', mut ctx)
	assert sel_ok.ok && s.selection_b64.len > 0 && s.selection_coverage > 0.0
	assert sel_ok.result_json.contains('"kind":"mask"')

	epoch_before := s.canvas_epoch
	edit_ok := ia_tools_exec(mut s, 'run_deterministic_ops', '{"ops":[{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.85,"gamma":1.4}}],"label":"Brighten"}', 0, 'r6', mut ctx)
	assert edit_ok.ok && s.canvas_epoch == epoch_before + 1 && s.edits_since_inspect == 1
	assert edit_ok.result_json.contains('"staged_layer_id":"S2"')

	clr_ok := ia_tools_exec(mut s, 'run_selection_mask', '{"ops":[{"op":"sel.modify","mode":"clear"}]}', 0, 'r7', mut ctx)
	assert clr_ok.ok && s.selection_b64 == '' && s.selection_coverage == 0.0
	assert clr_ok.result_json.contains('"cleared":true')
}

fn test_agent_tools_run_layer_ops_and_control_studio() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	assert ia_tools_exec(mut s, 'run_layer_ops', '{}', 0, 'r1', mut ctx).error_code == 'missing_ops'
	assert ia_tools_exec(mut s, 'run_layer_ops', '{"ops":123}', 0, 'r2', mut ctx).error_code == 'invalid_ops'
	assert ia_tools_exec(mut s, 'run_layer_ops', '{"ops":[]}', 0, 'r3', mut ctx).error_code == 'ops_count_out_of_bounds'
	assert ia_tools_exec(mut s, 'run_layer_ops', '{"ops":[123]}', 0, 'r4', mut ctx).error_code == 'invalid_layer_op'
	assert ia_tools_exec(mut s, 'run_layer_ops', '{"ops":[{"op":"not.a.client.op"}]}', 0, 'r5', mut ctx).error_code == 'invalid_layer_op'

	client_ops := image_agent.canonical_agent_client_op_names()
	assert client_ops.len > 0
	lo_ok := ia_tools_exec(mut s, 'run_layer_ops', '{"ops":[{"op":"${client_ops[0]}"}]}', 0, 'r6', mut ctx)
	assert lo_ok.ok && lo_ok.ui_action_json.contains('"action":"run_layer_ops"') && lo_ok.result_json.contains('"queued":1')

	assert ia_tools_exec(mut s, 'control_studio', '{"action":"bad_action"}', 0, 'r7', mut ctx).error_code == 'invalid_ui_action'
	assert ia_tools_exec(mut s, 'control_studio', '{"action":"clear_mask","params":"bad"}', 0, 'r8', mut ctx).error_code == 'invalid_ui_params'

	s.selection_b64 = 'dummy_sel'
	s.mask_b64 = 'dummy_mask'
	s.selection_coverage = 0.5
	ep := s.canvas_epoch
	cm := ia_tools_exec(mut s, 'control_studio', '{"action":"clear_mask"}', 0, 'r9', mut ctx)
	assert cm.ok && s.selection_b64 == '' && s.mask_b64 == '' && s.selection_coverage == 0.0 && s.canvas_epoch == ep + 1
	assert cm.ui_action_json.contains('"action":"clear_mask"')

	sp := ia_tools_exec(mut s, 'control_studio', '{"action":"set_prompt","params":{"prompt":"sunset"}}', 0, 'r10', mut ctx)
	assert sp.ok && sp.result_json.contains('"next_step"') && sp.ui_action_json.contains('"action":"set_prompt"')
}

fn test_agent_diffusion_edit_controlnets_default_image_and_filtering() {
	mut s := make_tools_test_session(64, 64)
	// Create a distinct original image vs staged working image.
	mut orig_rgba := []u8{len: 64 * 64 * 4, init: 32}
	for i := 0; i < 64 * 64; i++ {
		orig_rgba[i * 4 + 3] = 255
	}
	orig_png := imaging.encode_png(orig_rgba, 64, 64, 4) or { panic(err) }
	orig_b64 := base64.encode(orig_png)
	s.original_image_b64 = orig_b64

	mut staged_rgba := []u8{len: 64 * 64 * 4, init: 200}
	for i := 0; i < 64 * 64; i++ {
		staged_rgba[i * 4 + 3] = 255
	}
	staged := s.stage_layer('WorkingEdit', 'image', staged_rgba, 64, 64, 'base') or { panic(err) }
	assert staged.png_b64.len > 0 && staged.png_b64 != orig_b64

	// 1. Explicit controlnets: skips disabled, empty-model, and zero-weight; defaults empty image_b64
	//    to working image (or original image when source == 'original'); preserves custom image_b64.
	explicit_raw := '{"controlnets":[' +
		'{"enabled":false,"model":"disabled_cn","weight":0.8},' +
		'{"enabled":true,"model":"   ","weight":0.8},' +
		'{"enabled":true,"model":"zero_w_cn","weight":0.0},' +
		'{"enabled":true,"model":"canny_latest","preprocessor":"canny","weight":0.7,"source":"latest"},' +
		'{"enabled":true,"model":"depth_orig","preprocessor":"depth","weight":0.6,"source":"original"},' +
		'{"enabled":true,"model":"custom_cn","preprocessor":"none","weight":0.9,"image_b64":"${orig_b64}"}' +
		']}'
	explicit_map := infra.decode_json_object(explicit_raw) or { panic(err) }
	resolved_exp := image_agent.resolve_agent_diffusion_controlnets(explicit_map, image_agent.AgentStudioSessionOverrides{},
		'', staged.png_b64, orig_b64) or { panic(err) }
	assert resolved_exp.len == 3
	assert resolved_exp[0].model == 'canny_latest' && resolved_exp[0].image_b64 == staged.png_b64
	assert resolved_exp[1].model == 'depth_orig' && resolved_exp[1].image_b64 == orig_b64
	assert resolved_exp[2].model == 'custom_cn' && resolved_exp[2].image_b64 == orig_b64
	for u in resolved_exp {
		core.validate_controlnet_unit(u, .sdxl) or { panic(err) }
	}

	// 2. Inherited from s.client_controlnets_json: skips disabled/empty-model/zero-weight and defaults empty image_b64.
	s.client_controlnets_json = '[{"enabled":false,"model":"off_cn","weight":1.0},{"enabled":true,"model":"","weight":1.0},{"enabled":true,"model":"client_canny","preprocessor":"canny","weight":0.65,"source":"auto"},{"enabled":true,"model":"client_orig","preprocessor":"canny","weight":0.5,"source":"original"}]'
	resolved_cli := image_agent.resolve_agent_diffusion_controlnets(map[string]json2.Any{}, image_agent.AgentStudioSessionOverrides{},
		s.client_controlnets_json, staged.png_b64, orig_b64) or { panic(err) }
	assert resolved_cli.len == 2
	assert resolved_cli[0].model == 'client_canny' && resolved_cli[0].image_b64 == staged.png_b64
	assert resolved_cli[1].model == 'client_orig' && resolved_cli[1].image_b64 == orig_b64

	// 3. End-to-end through exec_agent_diffusion_edit with inherited client_controlnets_json and explicit controlnets:
	//    must NOT fail with "controlnet image_b64 must not be empty".
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	model_a := 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors'
	dummy_gen := fn (plan core.WorkflowPlan, seed i64, init_img ?core.DecodedPixels, mask_img ?core.DecodedPixels, refs []core.EncodedImage, strength f32, idx int) !core.EncodedImage {
		mut out_rgba := []u8{len: 64 * 64 * 4, init: 150}
		for i := 0; i < 64 * 64; i++ {
			out_rgba[i * 4 + 3] = 255
		}
		return imaging.encode_image(out_rgba, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend(model_a, engine.RegisteredBackend{
		arch:        .sdxl
		name:        model_a
		generate_fn: dummy_gen
	}) or { panic(err) }
	_ = eng.load_model(model_a) or { panic(err) }
	mut irh := &image_routes.ImageRoutesHandler{}
	image_routes.configure_image_engine_with_opts(mut irh.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut irh)
	}
	s.active_model = model_a
	mut ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut agent_st := ia_new_wired_agent_state(mut irh)
	// Inherited client_controlnets_json (no image_b64 on client units).
	out_inh := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"enhance lighting"}', image_routes.get_image_interrupt_epoch(mut irh),
		'req-cn-inh', mut ctx)
	assert out_inh.ok, 'inherited controlnets should default image_b64 cleanly, got: ${out_inh.summary}'
	// Explicit controlnets (no image_b64 + disabled unit).
	out_exp := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"enhance edges","controlnets":[{"enabled":false,"model":"skip_me"},{"enabled":true,"model":"canny_unit","preprocessor":"canny","weight":0.6}]}',
		image_routes.get_image_interrupt_epoch(mut irh), 'req-cn-exp', mut ctx)
	assert out_exp.ok, 'explicit controlnets should default image_b64 cleanly, got: ${out_exp.summary}'
}

fn test_agent_diffusion_edit_hot_switches_installed_unloaded_model() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	loaded_model := 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors'
	unloaded_qwen := 'Qwen-Image-Edit-2511-EXL3-5bit.safetensors'
	unloaded_subdir := 'qwen/Qwen-Image-Edit-2511-Subdir-EXL3-5bit.safetensors'
	dummy_gen := fn (plan core.WorkflowPlan, seed i64, init_img ?core.DecodedPixels, mask_img ?core.DecodedPixels, refs []core.EncodedImage, strength f32, idx int) !core.EncodedImage {
		mut out_rgba := []u8{len: 64 * 64 * 4, init: 120}
		for i := 0; i < 64 * 64; i++ {
			out_rgba[i * 4 + 3] = 255
		}
		return imaging.encode_image(out_rgba, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend(loaded_model, engine.RegisteredBackend{
		arch:        .sdxl
		name:        loaded_model
		generate_fn: dummy_gen
	}) or { panic(err) }
	eng.register_backend(unloaded_qwen, engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        unloaded_qwen
		generate_fn: dummy_gen
	}) or { panic(err) }
	eng.register_backend(unloaded_subdir, engine.RegisteredBackend{
		arch:        .qwen_image_21
		name:        unloaded_subdir
		generate_fn: dummy_gen
	}) or { panic(err) }
	// Only loaded_model is currently loaded; Qwen models are installed in catalog but unloaded.
	_ = eng.load_model(loaded_model) or { panic(err) }
	assert eng.health_summary().active_model == loaded_model
	mut irh := &image_routes.ImageRoutesHandler{}
	image_routes.configure_image_engine_with_opts(mut irh.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut irh)
	}

	// 1. Installed-but-unloaded exact match succeeds and hot-switches active model.
	mut s := make_tools_test_session(64, 64)
	s.active_model = loaded_model
	mut ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut agent_st := ia_new_wired_agent_state(mut irh)
	out_qwen := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"change jacket to blue","model":"${unloaded_qwen}"}', image_routes.get_image_interrupt_epoch(mut irh),
		'req-hotswitch-exact', mut ctx)
	assert out_qwen.ok, 'installed unloaded model must hot-switch cleanly, got: ${out_qwen.summary}'
	assert s.active_model == unloaded_qwen
	assert eng.health_summary().active_model == unloaded_qwen

	// 2. Installed-but-unloaded case-insensitive basename match resolves and hot-switches cleanly.
	out_sub := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"add rim light","model":"qwen-image-edit-2511-subdir-exl3-5bit.safetensors"}',
		image_routes.get_image_interrupt_epoch(mut irh), 'req-hotswitch-base', mut ctx)
	assert out_sub.ok, 'installed subdir model basename must hot-switch cleanly, got: ${out_sub.summary}'
	assert s.active_model == unloaded_subdir
	assert eng.health_summary().active_model == unloaded_subdir

	// 3. Genuinely unknown model is rejected fail-closed with model_not_loaded and lists installed models.
	out_bad := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut s, 'run_diffusion_edit',
		'{"prompt":"test","model":"Totally_Unknown_Model_XYZ.safetensors"}',
		image_routes.get_image_interrupt_epoch(mut irh), 'req-unknown-model', mut ctx)
	assert !out_bad.ok && out_bad.error_code == 'model_not_loaded'
	assert out_bad.result_json.contains('"available_models"')
	assert out_bad.result_json.contains(unloaded_qwen)
	assert out_bad.summary.contains(loaded_model) || out_bad.summary.contains(unloaded_qwen)
}

fn test_agent_quant_stem_resolution_models_controlnets_and_loras() {
	// 1. Model tier-3 quant-stem matching (unique vs ambiguous).
	models := [
		engine.ModelInfo{
			name: 'Qwen-Image-Edit-2511-EXL3-5bit.safetensors'
			arch: 'qwen_image_21'
		},
		engine.ModelInfo{
			name: 'Ambig-Model-EXL3-4bit.safetensors'
			arch: 'sdxl'
		},
		engine.ModelInfo{
			name: 'Ambig-Model-EXL3-5bit.safetensors'
			arch: 'sdxl'
		},
	]
	mut avail := map[string]string{}
	mut full_norm := map[string]int{}
	mut base_norm := map[string]int{}
	for i, m in models {
		avail[m.name] = m.arch
		full_norm[image_agent.normalize_diffusion_model_full_key(m.name)] = i
		base_norm[image_agent.normalize_diffusion_model_key(m.name)] = i
	}
	mn, ma := image_agent.match_agent_diffusion_model('Qwen-Image-Edit-2511', models, avail, full_norm, base_norm) or {
		panic('expected quant-stem model match')
	}
	assert mn == 'Qwen-Image-Edit-2511-EXL3-5bit.safetensors' && ma == 'qwen_image_21'
	if _, _ := image_agent.match_agent_diffusion_model('Ambig-Model', models, avail, full_norm, base_norm) {
		assert false, 'ambiguous model quant stem must return none'
	}

	// 2. ControlNet catalog resolution: quant-stem resolves; empty catalog passes through; missing lists available.
	cn_cat := [
		engine.ControlNetInfo{
			name: 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'
			path: '/models/controlnets/Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'
		},
	]
	req_cns := [
		core.ControlNetUnit{
			model:   'Qwen-Image-2.1-Fun-Controlnet-Union'
			enabled: true
			weight:  0.8
		},
	]
	resolved_cns := image_agent.resolve_agent_controlnet_catalog_names(req_cns, cn_cat) or {
		panic('expected controlnet quant-stem match: ${err}')
	}
	assert resolved_cns.len == 1 && resolved_cns[0].model == 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit'
	pass_empty_cns := image_agent.resolve_agent_controlnet_catalog_names(req_cns, []engine.ControlNetInfo{}) or {
		panic(err)
	}
	assert pass_empty_cns[0].model == 'Qwen-Image-2.1-Fun-Controlnet-Union'
	mut cn_err := ''
	image_agent.resolve_agent_controlnet_catalog_names([
		core.ControlNetUnit{
			model:   'NoSuchCN'
			enabled: true
			weight:  0.8
		},
	], cn_cat) or { cn_err = err.msg() }
	assert cn_err.contains('Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit')

	// 3. LoRA catalog resolution: quant-stem resolves; missing lists available.
	lora_cat := [
		engine.LoraInfo{
			name: 'Style-Detail-EXL3-5bit'
			path: '/models/loras/Style-Detail-EXL3-5bit.safetensors'
		},
	]
	resolved_loras := image_agent.resolve_agent_lora_catalog_names([
		core.LoraUnit{
			name:   'Style-Detail'
			weight: 0.7
		},
	], lora_cat) or { panic('expected lora quant-stem match: ${err}') }
	assert resolved_loras.len == 1 && resolved_loras[0].name == 'Style-Detail-EXL3-5bit'
	mut lora_err := ''
	image_agent.resolve_agent_lora_catalog_names([
		core.LoraUnit{
			name:   'NoSuchLora'
			weight: 0.7
		},
	], lora_cat) or { lora_err = err.msg() }
	assert lora_err.contains('Style-Detail-EXL3-5bit')
}
