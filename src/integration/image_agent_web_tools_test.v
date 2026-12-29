// Scope: Canonical web_search and web_fetch wiring inside the image agent session.
// Targets: image_agent_tool_schemas_json_ex, build_agent_upstream_request_json_ex, summarize_agent_tool_call, execute_agent_tool_call_with_ctx.
// Invariants: schema gating by flags, privacy-safe summaries, fail-closed disabled/missing-SearXNG handling, and SSRF refusal.
module integration

import config
import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import os
import server.image_agent
import server.image_agent.critic
import server.image_routes
import server.infra
import server.web_tools

fn ia_wt_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn ia_wt_build(model string, reasoning_effort string, s &image_agent.ImageAgentSession, enable_web_search bool, enable_web_fetch bool) string {
	mut irh := image_agent.ImageAgentRouteState{}
	return image_agent.build_agent_upstream_request_json_with_state(mut irh, model, reasoning_effort, s, enable_web_search, enable_web_fetch)
}

fn make_web_tool_test_cfg(enabled bool, searxng_url string) (config.RuntimeConfig, string) {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_image_agent_web_tools_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = enabled
	cfg.searxng_url = searxng_url
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	return cfg, tmp_dir
}

fn make_web_tool_test_session() image_agent.ImageAgentSession {
	return image_agent.ImageAgentSession{
		session_id: 'web-tool-test'
	}
}

fn find_tool_schema_by_name(raw_json string, name string) ?map[string]json2.Any {
	dec := json2.decode[json2.Any](raw_json) or { return none }
	if dec !is []json2.Any {
		return none
	}
	for item in dec.as_array() {
		if item !is map[string]json2.Any {
			continue
		}
		fn_any := item.as_map()['function'] or { continue }
		if fn_any !is map[string]json2.Any {
			continue
		}
		fm := fn_any.as_map()
		if nv := fm['name'] {
			if nv.str() == name {
				return fm
			}
		}
	}
	return none
}

fn test_image_agent_web_tool_schemas_gated() {
	disabled := image_agent.image_agent_tool_schemas_json_ex(false, false)
	assert find_tool_schema_by_name(disabled, 'web_search') == none
	assert find_tool_schema_by_name(disabled, 'web_fetch') == none

	enabled := image_agent.image_agent_tool_schemas_json_ex(true, true)
	ws := find_tool_schema_by_name(enabled, 'web_search') or {
		assert false, 'web_search schema missing when enabled'
		return
	}
	ws_params := ws['parameters'] or {
		assert false, 'web_search missing parameters'
		return
	}
	ws_props := ws_params.as_map()['properties'] or {
		assert false, 'web_search missing properties'
		return
	}
	assert 'query' in ws_props.as_map()

	wf := find_tool_schema_by_name(enabled, 'web_fetch') or {
		assert false, 'web_fetch schema missing when enabled'
		return
	}
	wf_params := wf['parameters'] or {
		assert false, 'web_fetch missing parameters'
		return
	}
	wf_props := wf_params.as_map()['properties'] or {
		assert false, 'web_fetch missing properties'
		return
	}
	assert 'url' in wf_props.as_map()

	// Ensure summarize_agent_tool_call does not leak raw query strings or URLs.
	ws_sum := image_agent.summarize_agent_tool_call('web_search', '{"query":"private search query"}')
	assert ws_sum == 'Searching the web'
	assert !ws_sum.contains('private')
	wf_sum := image_agent.summarize_agent_tool_call('web_fetch', '{"url":"https://example.invalid/secret"}')
	assert wf_sum == 'Fetching web page'
	assert !wf_sum.contains('example.invalid')
}

fn test_image_agent_web_tools_fail_closed_when_disabled() {
	mut sess := make_web_tool_test_session()
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	ws_nil := ia_wt_exec(mut sess, 'web_search', '{"query":"test"}',
		epoch, 'req-nil-ws', mut nil_ctx)
	assert !ws_nil.ok
	assert ws_nil.error_code == 'web_tools_disabled'

	wf_nil := ia_wt_exec(mut sess, 'web_fetch',
		'{"url":"https://example.invalid/"}', epoch, 'req-nil-wf', mut nil_ctx)
	assert !wf_nil.ok
	assert wf_nil.error_code == 'web_tools_disabled'

	cfg, tmp_dir := make_web_tool_test_cfg(false, '')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut disabled_ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	ws_dis := ia_wt_exec(mut sess, 'web_search', '{"query":"test"}',
		epoch, 'req-dis-ws', mut disabled_ctx)
	assert !ws_dis.ok
	assert ws_dis.error_code == 'web_tools_disabled'

	wf_dis := ia_wt_exec(mut sess, 'web_fetch',
		'{"url":"https://example.invalid/"}', epoch, 'req-dis-wf', mut disabled_ctx)
	assert !wf_dis.ok
	assert wf_dis.error_code == 'web_tools_disabled'
}

fn test_image_agent_web_tools_empty_searxng_and_ssrf_blocked() {
	mut sess := make_web_tool_test_session()
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)

	cfg, tmp_dir := make_web_tool_test_cfg(true, '')
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	ctx.web_cfg = web_tools.WebToolsConfig{
		searxng_url: ''
	}

	ws := ia_wt_exec(mut sess, 'web_search', '{"query":"color theory"}',
		epoch, 'req-empty-searx', mut ctx)
	assert !ws.ok

	wf_loopback := ia_wt_exec(mut sess, 'web_fetch',
		'{"url":"http://127.0.0.1:1/"}', epoch, 'req-ssrf-loop', mut ctx)
	assert !wf_loopback.ok
	assert wf_loopback.error_code == 'ssrf_refused'

	wf_meta := ia_wt_exec(mut sess, 'web_fetch',
		'{"url":"http://169.254.169.254/latest/meta-data/"}', epoch, 'req-ssrf-meta', mut ctx)
	assert !wf_meta.ok
	assert wf_meta.error_code == 'ssrf_refused'
}

fn test_build_agent_upstream_request_json_ex_web_flags() {
	sess := make_web_tool_test_session()
	off_json := ia_wt_build('test', 'medium', &sess, false, false)
	assert !off_json.contains('"name":"web_search"')
	assert !off_json.contains('"name":"web_fetch"')

	on_json := ia_wt_build('test', 'medium', &sess, true, true)
	assert on_json.contains('"name":"web_search"')
	assert on_json.contains('"name":"web_fetch"')
}

fn test_resolve_agent_edit_dims_caps_oversized_and_preserves_aspect() {
	// Oversized SD1.5 canvas downscales preserving aspect ratio and snapping to stride 64.
	sd15_w, sd15_h := image_agent.resolve_agent_edit_dims_capped(2048, 1536, 'sd15', 1024)
	assert sd15_w == 1024
	assert sd15_h == 768
	assert sd15_w % 64 == 0
	assert sd15_h % 64 == 0

	// Smaller SD1.5 canvas is never upscaled.
	small_w, small_h := image_agent.resolve_agent_edit_dims_capped(512, 512, 'sd15', 1024)
	assert small_w == 512
	assert small_h == 512

	// Qwen-Image at its 2048 cap remains unchanged.
	qwen_eq_w, qwen_eq_h := image_agent.resolve_agent_edit_dims_capped(2048, 2048, 'qwen_image_21', 2048)
	assert qwen_eq_w == 2048
	assert qwen_eq_h == 2048

	// Oversized Qwen-Image canvas downscales preserving aspect ratio to 2048x1024.
	qwen_big_w, qwen_big_h := image_agent.resolve_agent_edit_dims_capped(4096, 2048, 'qwen_image_21', 2048)
	assert qwen_big_w == 2048
	assert qwen_big_h == 1024
	assert qwen_big_w % 16 == 0
	assert qwen_big_h % 16 == 0

	// Non-positive max_side falls back conservatively to 1536.
	def_w, def_h := image_agent.resolve_agent_edit_dims_capped(3072, 1536, 'sdxl', 0)
	assert def_w == 1536
	assert def_h == 768
	assert def_w % 64 == 0
	assert def_h % 64 == 0

	// 3-arg wrapper delegates with architecture max_side cap.
	wrap_w, wrap_h := resolve_agent_edit_dims(2048, 1536, 'sd15')
	assert wrap_w == 1024
	assert wrap_h == 768
}

fn resolve_agent_edit_max_side(arch_name string) int {
	return match arch_name.trim_space().to_lower() {
		'sd15' { 1024 }
		'sdxl' { 1536 }
		'sd35', 'flux', 'flux1', 'flux2', 'flux3_klein', 'qwen_image', 'qwen_image_21',
		'qwen_image_v1' {
			2048
		}
		else { 1536 }
	}
}

fn resolve_agent_edit_dims(w int, h int, arch_name string) (int, int) {
	return image_agent.resolve_agent_edit_dims_capped(w, h, arch_name, resolve_agent_edit_max_side(arch_name))
}

fn test_agent_distilled_model_defaults_and_clamping() {
	turbo_model := 'Qwen-Image-2.1-Turbo-EXL3-5bit'
	sess := image_agent.ImageAgentSession{
		session_id:   'turbo-defaults-test'
		active_model: turbo_model
		base_width:   1024
		base_height:  1024
	}
	prompt := critic.build_agent_system_prompt_ex(&sess, false, false)
	assert prompt.contains('steps=8')
	assert prompt.contains('cfg_scale=1.0')
	assert prompt.contains('is_distilled=true')

	turbo_defs := image_routes.recommended_image_defaults(turbo_model, 'qwen_image_21')
	assert turbo_defs.is_distilled
	high_args := {
		'steps':     json2.Any(54)
		'cfg_scale': json2.Any(7.5)
	}
	t_steps, t_cfg, t_clamped := image_agent.resolve_agent_edit_steps_cfg(high_args, &turbo_defs)
	assert t_steps == 12
	assert t_cfg == f32(3.5)
	assert t_clamped

	sdxl_defs := image_routes.recommended_image_defaults('SDXL-Base-1.0', 'sdxl')
	assert !sdxl_defs.is_distilled
	sdxl_args := {
		'steps':     json2.Any(30)
		'cfg_scale': json2.Any(7.0)
	}
	s_steps, s_cfg, s_clamped := image_agent.resolve_agent_edit_steps_cfg(sdxl_args, &sdxl_defs)
	assert s_steps == 30
	assert s_cfg == f32(7.0)
	assert !s_clamped
}

fn test_agent_session_continuity_seeds_original_goal_and_history() {
	// Absent/empty/non-array chat_history returns empty.
	assert image_agent.parse_agent_chat_history(map[string]json2.Any{}).len == 0
	assert image_agent.parse_agent_chat_history({
		'chat_history': json2.Any('not-an-array')
	}).len == 0

	// Keeps only user/assistant with non-empty content, rejects system/tool/empty,
	// and caps to the most recent image_agent_max_history_seed entries.
	mut items := []json2.Any{}
	items << json2.Any({
		'role':    json2.Any('system')
		'content': json2.Any('ignored system message')
	})
	items << json2.Any({
		'role':    json2.Any('tool')
		'content': json2.Any('ignored tool message')
	})
	items << json2.Any({
		'role':    json2.Any('user')
		'content': json2.Any('   ')
	})
	for i := 0; i < image_agent.image_agent_max_history_seed + 5; i++ {
		role := if i % 2 == 0 { 'user' } else { 'assistant' }
		items << json2.Any({
			'role':    json2.Any(role)
			'content': json2.Any('msg_${i}')
		})
	}
	parsed := image_agent.parse_agent_chat_history({
		'chat_history': json2.Any(items)
	})
	assert parsed.len == image_agent.image_agent_max_history_seed
	assert parsed[0].content == 'msg_5'
	assert parsed[parsed.len - 1].content == 'msg_${image_agent.image_agent_max_history_seed + 4}'
	for m in parsed {
		assert m.role in ['user', 'assistant']
	}

	// Oversized history item is safely capped.
	long_text := 'a'.repeat(image_agent.image_agent_max_history_item_chars + 100)
	long_parsed := image_agent.parse_agent_chat_history({
		'chat_history': json2.Any([
			json2.Any({
				'role':    json2.Any('user')
				'content': json2.Any(long_text)
			}),
		])
	})
	assert long_parsed.len == 1
	assert long_parsed[0].content.len == image_agent.image_agent_max_history_item_chars

	// UTF-8 safe truncation avoids splitting a 2-byte character.
	utf8_raw := 'abé'
	assert infra.sanitize_agent_history_text(utf8_raw, 3) == 'ab'

	// build_agent_system_prompt_ex includes Original user goal when set.
	sess := image_agent.ImageAgentSession{
		session_id:    'continuity-test'
		original_goal: 'Brighten the portrait and keep the background crisp'
		base_width:    512
		base_height:   512
	}
	prompt := critic.build_agent_system_prompt_ex(&sess, false, false)
	assert prompt.contains('Earlier goal context (prioritize the latest user message if it changes direction): Brighten the portrait and keep the background crisp.')

	// latest_agent_user_goal_locked falls back to s.original_goal when no user message exists.
	assert critic.latest_agent_user_goal_locked(&sess) == 'Brighten the portrait and keep the background crisp'
}

fn test_resolve_agent_diffusion_model_safetensors_suffix_and_case() {
	mut eng := engine.new_diffusion_engine(engine.DiffusionEngineConfig{})
	canonical := 'RealVisXL_V5.0_Lightning_EXL3-5bit.safetensors'
	dummy_gen := fn (plan core.WorkflowPlan, seed i64, init_img ?core.DecodedPixels, mask_img ?core.DecodedPixels, refs []core.EncodedImage, strength f32, idx int) !core.EncodedImage {
		mut rgba := []u8{len: 64 * 64 * 4, init: 255}
		return imaging.encode_image(rgba, 64, 64, 4, .png, 90, 0)
	}
	eng.register_backend(canonical, engine.RegisteredBackend{
		arch:        .sdxl
		name:        canonical
		generate_fn: dummy_gen
	}) or { panic(err) }
	_ = eng.load_model(canonical) or { panic(err) }

	// Exact match without suffix resolves to canonical .safetensors name and arch.
	m1, a1 := image_agent.resolve_agent_diffusion_model('RealVisXL_V5.0_Lightning_EXL3-5bit', '', &eng) or {
		panic(err)
	}
	assert m1 == canonical
	assert a1 == 'sdxl'

	// Case-insensitive match without suffix resolves to canonical name and arch.
	m2, a2 := image_agent.resolve_agent_diffusion_model('realvisxl_v5.0_lightning_exl3-5bit', '', &eng) or {
		panic(err)
	}
	assert m2 == canonical
	assert a2 == 'sdxl'

	// Unknown model still fails closed with an error naming the loaded model.
	mut failed := false
	mut fail_msg := ''
	if _, _ := image_agent.resolve_agent_diffusion_model('Definitely_Not_A_Model', '', &eng) {
		assert false, 'expected unknown model to fail closed'
	} else {
		failed = true
		fail_msg = err.msg()
	}
	assert failed
	assert fail_msg.contains('Definitely_Not_A_Model')
	assert fail_msg.contains(canonical)

	// Session active model without suffix / wrong case resolves cleanly when requested is empty.
	m3, a3 := image_agent.resolve_agent_diffusion_model('', 'realvisxl_v5.0_lightning_exl3-5bit', &eng) or {
		panic(err)
	}
	assert m3 == canonical
	assert a3 == 'sdxl'

	// Through tool executor, unknown model returns error_code == 'model_not_loaded' naming canonical model.
	mut irh := &image_routes.ImageRoutesHandler{}
	image_routes.configure_image_engine_with_opts(mut irh.image_state, mut eng, image_routes.ImageWatchdogOptions{})
	defer {
		image_routes.clear_image_engine(mut irh)
	}
	enc_png := imaging.encode_png([]u8{len: 64 * 64 * 4, init: 255}, 64, 64, 4) or { panic(err) }
	img_b64 := base64.encode(enc_png)
	mut sess := image_agent.ImageAgentSession{
		session_id:     'suffix-model-res-test'
		base_width:     64
		base_height:    64
		base_image_b64: img_b64
		base_rgba:      []u8{len: 64 * 64 * 4, init: 255}
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut agent_st := &image_agent.ImageAgentRouteState{
		get_interrupt_epoch_fn: fn [mut irh] () i64 {
			return image_routes.get_image_interrupt_epoch(mut irh)
		}
		image_engine_ready_fn:  fn [irh] () bool {
			return irh.image_state != unsafe { nil } && irh.image_state.engine != unsafe { nil }
		}
		resolve_diff_model_fn:  fn [mut irh] (req_m string, sess_m string) (string, string, string, string, string) {
			if irh.image_state == unsafe { nil } || irh.image_state.engine == unsafe { nil } {
				return '', '', '', '[]', 'image_engine_unavailable'
			}
			mut st := irh.image_state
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
	}
	miss_out := image_agent.execute_agent_tool_call_with_state(mut agent_st, mut sess, 'run_diffusion_edit',
		'{"prompt":"brighten","model":"Definitely_Not_A_Model"}', image_routes.get_image_interrupt_epoch(mut irh),
		'req-miss-model', mut nil_ctx)
	assert !miss_out.ok
	assert miss_out.error_code == 'model_not_loaded'
	assert miss_out.summary.contains(canonical)
	mm := infra.decode_json_object(miss_out.result_json) or { panic(err) }
	assert (mm['loaded_model'] or { json2.Any('') }).str() == canonical
}

fn test_agent_schema_and_validation_fixes() {
	schemas := image_agent.image_agent_tool_schemas_json_ex(false, false)
	diff_fn := find_tool_schema_by_name(schemas, 'run_diffusion_edit') or { panic('missing run_diffusion_edit') }
	diff_str := (diff_fn['parameters'] or { json2.Any('') }).as_map()['properties'] or { json2.Any('') }
	strength_prop := diff_str.as_map()['strength'] or { panic('missing strength') }
	assert 'exclusiveMinimum' in strength_prop.as_map()
	assert 'minimum' !in strength_prop.as_map()

	ask_fn := find_tool_schema_by_name(schemas, 'ask_user') or { panic('missing ask_user') }
	ask_opts := ((ask_fn['parameters'] or { json2.Any('') }).as_map()['properties'] or { json2.Any('') }).as_map()['options'] or { panic('missing options') }
	assert (ask_opts.as_map()['maxItems'] or { json2.Any(0) }).int() == 8

	reg_fn := find_tool_schema_by_name(schemas, 'analyze_image_region') or { panic('missing analyze_image_region') }
	reg_props := ((reg_fn['parameters'] or { json2.Any('') }).as_map()['properties'] or { json2.Any('') }).as_map()
	for k in ['x1', 'y1', 'x2', 'y2'] {
		p := (reg_props[k] or { panic('missing ${k}') }).as_map()
		assert (p['minimum'] or { json2.Any(-1) }).int() == 0
		assert (p['maximum'] or { json2.Any(-1) }).int() == 1
	}

	pre_fn := find_tool_schema_by_name(schemas, 'run_preprocessor_preview') or { panic('missing run_preprocessor_preview') }
	pre_props := ((pre_fn['parameters'] or { json2.Any('') }).as_map()['properties'] or { json2.Any('') }).as_map()
	for k in ['dilate_radius', 'threshold', 'low_thresh', 'high_thresh', 'gain', 'blur_radius'] {
		assert k in pre_props
	}

	// resolve_agent_edit_steps_cfg marks was_clamped=true on out-of-range steps/cfg_scale.
	defs := image_routes.recommended_image_defaults('SDXL-Base-1.0', 'sdxl')
	s1, _, c1 := image_agent.resolve_agent_edit_steps_cfg({
		'steps': json2.Any(0)
	}, &defs)
	assert s1 == defs.steps && c1
	s2, _, c2 := image_agent.resolve_agent_edit_steps_cfg({
		'steps': json2.Any(150)
	}, &defs)
	assert s2 == defs.steps && c2
	_, g1, c3 := image_agent.resolve_agent_edit_steps_cfg({
		'cfg_scale': json2.Any(-1.0)
	}, &defs)
	assert g1 == defs.cfg_scale && c3
	_, g2, c4 := image_agent.resolve_agent_edit_steps_cfg({
		'cfg_scale': json2.Any(40.0)
	}, &defs)
	assert g2 == defs.cfg_scale && c4

	// run_upscale_detail: scale: null defaults to 1.5, negative grain_seed & non-numeric sharpen fail closed.
	rgba := []u8{len: 16 * 16 * 4, init: 128}
	png := imaging.encode_png(rgba, 16, 16, 4) or { panic(err) }
	mut sess := image_agent.ImageAgentSession{
		session_id:     'validation-fixes-test'
		base_width:     16
		base_height:    16
		base_image_b64: base64.encode(png)
		base_rgba:      rgba
	}
	mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
	mut ep_irh := &image_routes.ImageRoutesHandler{}
	epoch := image_routes.get_image_interrupt_epoch(mut ep_irh)
	up_ok := ia_wt_exec(mut sess, 'run_upscale_detail',
		'{"scale":null,"resampler":""}', epoch, 'req-up-null', mut nil_ctx)
	assert up_ok.ok
	up_json := infra.decode_json_object(up_ok.result_json) or { panic(err) }
	assert (up_json['width'] or { json2.Any(0) }).int() == 24
	assert (up_json['height'] or { json2.Any(0) }).int() == 24

	up_seed := ia_wt_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.0,"grain_seed":-5}', epoch, 'req-up-seed', mut nil_ctx)
	assert !up_seed.ok && up_seed.error_code == 'invalid_grain_seed'

	up_sh := ia_wt_exec(mut sess, 'run_upscale_detail',
		'{"scale":1.0,"sharpen_amount":"high"}', epoch, 'req-up-sh', mut nil_ctx)
	assert !up_sh.ok && up_sh.error_code == 'invalid_sharpen_amount'

	// analyze_image_region rejects out-of-range and non-numeric coords.
	r_neg := ia_wt_exec(mut sess, 'analyze_image_region',
		'{"x1":-0.1,"y1":0,"x2":1,"y2":1}', epoch, 'req-reg-neg', mut nil_ctx)
	assert !r_neg.ok && r_neg.error_code == 'invalid_region'
	r_over := ia_wt_exec(mut sess, 'analyze_image_region',
		'{"x1":0,"y1":0,"x2":1.2,"y2":1}', epoch, 'req-reg-over', mut nil_ctx)
	assert !r_over.ok && r_over.error_code == 'invalid_region'
	r_str := ia_wt_exec(mut sess, 'analyze_image_region',
		'{"x1":"bad","y1":0,"x2":1,"y2":1}', epoch, 'req-reg-str', mut nil_ctx)
	assert !r_str.ok && r_str.error_code == 'invalid_region'

	// summarize_agent_tool_call reads params sub-map for deterministic ops.
	sum := image_agent.summarize_agent_tool_call('run_deterministic_ops',
		'{"ops":[{"op":"tone.hsl","params":{"saturation":0.25,"region":[0,0,0.5,0.5]}}]}')
	assert sum.contains('saturation=0.25') && sum.contains('[0,0,0.5,0.5]')
}
