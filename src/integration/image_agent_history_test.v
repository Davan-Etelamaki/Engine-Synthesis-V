// Scope: Unit and contract tests for stateless studio_state feedback, enriched client layers,
// sel.modify(clear|none), control_studio(clear_mask|undo|redo), source_layer_id, region alias,
// and run_layer_ops/run_diffusion_edit schema parity.
module integration

import diffusion.imaging
import encoding.base64
import json2
import server.image_agent
import server.image_routes
import server.infra
import server.web_tools

fn ia_hist_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn make_history_test_session(w int, h int, left_rgb [3]u8, right_rgb [3]u8) image_agent.ImageAgentSession {
	mut rgba := []u8{len: w * h * 4}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			c := if x < w / 2 { left_rgb } else { right_rgb }
			rgba[idx] = c[0]
			rgba[idx + 1] = c[1]
			rgba[idx + 2] = c[2]
			rgba[idx + 3] = 255
		}
	}
	png := imaging.encode_png(rgba, w, h, 4) or { panic('encode_png failed: ${err}') }
	b64 := base64.encode(png)
	return image_agent.ImageAgentSession{
		session_id:     'hist_test'
		status:         'running'
		base_image_b64: b64
		base_rgba:      rgba
		base_width:     w
		base_height:    h
	}
}

fn test_parse_agent_client_layers_enriched_and_studio_state() {
	raw_req := '{"layers":[{"id":"L0","name":"Background","kind":"raster","vis":true,"opac":1.0,"blend":"normal","width":64,"height":64,"isBase":true,"active":false},{"id":"L1","label":"Color Grade","kind":"adjustment","visible":true,"opacity":0.65,"blend_mode":"multiply","clip":true,"hasMask":true,"active":true,"agentLayerId":"S1"}]}'
	req_map := infra.decode_json_object(raw_req) or { panic('decode req failed') }
	sum, layers_json := image_agent.parse_agent_client_layers_json(req_map)
	assert sum == '2 client layer(s)'
	dec := json2.decode[json2.Any](layers_json) or { panic('decode layers failed') }
	arr := dec.as_array()
	assert arr.len == 2
	l0 := arr[0].as_map()
	assert (l0['is_base'] or { json2.Any(false) }).bool() == true
	assert (l0['name'] or { json2.Any('') }).str() == 'Background'
	l1 := arr[1].as_map()
	assert (l1['active'] or { json2.Any(false) }).bool() == true
	assert (l1['clip'] or { json2.Any(false) }).bool() == true
	assert (l1['has_mask'] or { json2.Any(false) }).bool() == true
	assert (l1['blend'] or { json2.Any('') }).str() == 'multiply'
	assert (l1['agent_layer_id'] or { json2.Any('') }).str() == 'S1'

	mut sess := make_history_test_session(32, 32, [u8(40), 40, 40]!, [u8(200), 200, 200]!)
	sess.client_layers_sum = sum
	sess.client_layers_json = layers_json
	sess.client_undo_depth = 4
	sess.client_redo_depth = 2
	sess.client_active_layer_id = 'L1'
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	out := ia_hist_exec(mut sess, 'inspect_layer_stack', '{}', 0, 'req1', mut ctx)
	assert out.ok
	res := infra.decode_json_object(out.result_json) or { panic('decode inspect failed') }
	ss := (res['studio_state'] or { panic('missing studio_state') }).as_map()
	assert (ss['state_id'] or { json2.Any('') }).str() == 'canvas_v0'
	assert (ss['undo_depth'] or { json2.Any(0) }).int() == 4
	assert (ss['redo_depth'] or { json2.Any(0) }).int() == 2
	assert (ss['active_layer_id'] or { json2.Any('') }).str() == 'L1'
	assert (ss['working_layer_id'] or { json2.Any('') }).str() == 'base'
	dims := (ss['canvas_dims'] or { panic('missing canvas_dims') }).as_map()
	assert (dims['width'] or { json2.Any(0) }).int() == 32
	assert (dims['height'] or { json2.Any(0) }).int() == 32
	ss_layers := (ss['layers'] or { panic('missing layers') }).as_array()
	assert ss_layers.len == 2

	// Verify run_layer_ops and run_upscale_detail also attach studio_state.
	lops := ia_hist_exec(mut sess, 'run_layer_ops', '{"ops":[{"op":"stack.update","target":"L1","blend":"screen","opac":0.5}]}',
		0, 'req2', mut ctx)
	assert lops.ok
	lops_res := infra.decode_json_object(lops.result_json) or { panic('decode lops failed') }
	assert 'studio_state' in lops_res

	up := ia_hist_exec(mut sess, 'run_upscale_detail', '{"scale":1.5}', 0,
		'req3', mut ctx)
	assert up.ok
	up_res := infra.decode_json_object(up.result_json) or { panic('decode upscale failed') }
	up_ss := (up_res['studio_state'] or { panic('missing studio_state on upscale') }).as_map()
	up_dims := (up_ss['canvas_dims'] or { panic('missing canvas_dims') }).as_map()
	assert (up_dims['width'] or { json2.Any(0) }).int() == 48
	assert (up_ss['working_layer_id'] or { json2.Any('') }).str() == 'S1'
}

fn test_sel_modify_clear_and_none_succeed_without_empty_selection() {
	mut sess := make_history_test_session(32, 32, [u8(20), 20, 20]!, [u8(220), 220, 220]!)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	// First establish a non-empty rectangular selection covering 50% of the canvas.
	sel_out := ia_hist_exec(mut sess, 'run_selection_mask', '{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.0,"y":0.0,"w":0.5,"h":1.0}}]}',
		0, 'r1', mut ctx)
	assert sel_out.ok
	assert sess.selection_b64.len > 0
	assert sess.selection_coverage > 0.45 && sess.selection_coverage < 0.55
	sel_res := infra.decode_json_object(sel_out.result_json) or { panic('decode sel failed') }
	sel_ss := (sel_res['studio_state'] or { panic('missing studio_state') }).as_map()
	sel_mask := (sel_ss['active_mask'] or { panic('missing active_mask') }).as_map()
	assert (sel_mask['has_selection'] or { json2.Any(false) }).bool() == true
	assert (sel_mask['coverage_pct'] or { json2.Any(0.0) }).f64() > 45.0

	// Clear via sel.modify(mode="clear"): must succeed, NOT fail with empty_selection.
	epoch_before := sess.canvas_epoch
	clr_out := ia_hist_exec(mut sess, 'run_selection_mask', '{"ops":[{"op":"sel.modify","mode":"clear"}]}',
		0, 'r2', mut ctx)
	assert clr_out.ok
	assert clr_out.error_code == ''
	assert sess.selection_b64 == ''
	assert sess.selection_coverage == 0.0
	assert sess.canvas_epoch == epoch_before + 1
	clr_res := infra.decode_json_object(clr_out.result_json) or { panic('decode clear failed') }
	assert (clr_res['selection_active'] or { json2.Any(true) }).bool() == false
	assert (clr_res['cleared'] or { json2.Any(false) }).bool() == true
	clr_ss := (clr_res['studio_state'] or { panic('missing studio_state') }).as_map()
	clr_mask := (clr_ss['active_mask'] or { panic('missing active_mask') }).as_map()
	assert (clr_mask['has_selection'] or { json2.Any(true) }).bool() == false
	assert (clr_mask['coverage_pct'] or { json2.Any(1.0) }).f64() == 0.0

	// Also verify mode="none" clears cleanly.
	sel_out2 := ia_hist_exec(mut sess, 'run_selection_mask', '{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.0,"y":0.0,"w":0.5,"h":1.0}}]}',
		0, 'r3', mut ctx)
	assert sel_out2.ok && sess.selection_b64.len > 0
	none_out := ia_hist_exec(mut sess, 'run_selection_mask', '{"ops":[{"op":"sel.modify","mode":"none"}]}',
		0, 'r4', mut ctx)
	assert none_out.ok
	assert sess.selection_b64 == ''
	assert sess.selection_coverage == 0.0
}

fn test_control_studio_clear_mask_and_client_side_undo_redo() {
	mut sess := make_history_test_session(32, 32, [u8(60), 60, 60]!, [u8(180), 180, 180]!)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	// Stage a deterministic edit and set transient masks.
	det_out := ia_hist_exec(mut sess, 'run_deterministic_ops', '{"ops":[{"op":"tone.hsl","params":{"lightness":0.2}}]}',
		0, 'c1', mut ctx)
	assert det_out.ok
	assert sess.staged.len == 1
	sess.selection_b64 = 'dummy_sel'
	sess.mask_b64 = 'dummy_mask'
	sess.selection_coverage = 0.5
	sess.client_undo_depth = 3
	sess.client_redo_depth = 1

	// control_studio(action="clear_mask") must clear transient server masks AND emit ui_action.
	epoch_before := sess.canvas_epoch
	cm_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"clear_mask"}',
		0, 'c2', mut ctx)
	assert cm_out.ok
	assert cm_out.ui_action_json.contains('"action":"clear_mask"')
	assert sess.selection_b64 == ''
	assert sess.mask_b64 == ''
	assert sess.selection_coverage == 0.0
	assert sess.canvas_epoch == epoch_before + 1
	cm_res := infra.decode_json_object(cm_out.result_json) or { panic('decode clear_mask failed') }
	cm_ss := (cm_res['studio_state'] or { panic('missing studio_state') }).as_map()
	cm_mask := (cm_ss['active_mask'] or { panic('missing active_mask') }).as_map()
	assert (cm_mask['has_selection'] or { json2.Any(true) }).bool() == false
	assert (cm_mask['has_user_mask'] or { json2.Any(true) }).bool() == false

	// control_studio(action="undo"|"redo") stays strictly client-side (does NOT mutate sess.staged).
	undo_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"undo"}',
		0, 'c3', mut ctx)
	assert undo_out.ok
	assert undo_out.ui_action_json == '{"action":"undo","params":{}}'
	assert sess.staged.len == 1
	redo_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"redo"}',
		0, 'c4', mut ctx)
	assert redo_out.ok
	assert redo_out.ui_action_json == '{"action":"redo","params":{}}'
	assert sess.staged.len == 1
}

fn test_resolve_source_layer_and_diffusion_args() {
	mut sess := make_history_test_session(32, 32, [u8(10), 10, 10]!, [u8(20), 20, 20]!)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	d1 := ia_hist_exec(mut sess, 'run_deterministic_ops', '{"label":"Bright1","ops":[{"op":"tone.hsl","params":{"lightness":0.4}}]}',
		0, 's1', mut ctx)
	assert d1.ok
	d2 := ia_hist_exec(mut sess, 'run_deterministic_ops', '{"label":"Bright2","ops":[{"op":"tone.hsl","params":{"lightness":0.4}}]}',
		0, 's2', mut ctx)
	assert d2.ok

	// Default resolves to latest staged (S2), 'base' resolves to base, 'S1' resolves to S1.
	_, rgba_def, _, _, id_def := image_agent.resolve_agent_source_layer_locked(mut sess, '') or { panic('${err}') }
	assert id_def == 'S2'
	_, rgba_base, _, _, id_base := image_agent.resolve_agent_source_layer_locked(mut sess, 'base') or { panic('${err}') }
	assert id_base == 'base'
	assert rgba_base[0] == 10
	_, rgba_s1, _, _, id_s1 := image_agent.resolve_agent_source_layer_locked(mut sess, 'S1') or { panic('${err}') }
	assert id_s1 == 'S1'
	assert rgba_s1[0] > rgba_base[0]
	assert rgba_def[0] > rgba_s1[0]

	// Missing source_layer_id fails closed in both helper and run_diffusion_edit.
	if _, _, _, _, _ := image_agent.resolve_agent_source_layer_locked(mut sess, 'S99') {
		assert false, 'expected layer_not_found'
	}
	bad_diff := ia_hist_exec(mut sess, 'run_diffusion_edit', '{"prompt":"test","source_layer_id":"S99"}',
		0, 's3', mut ctx)
	assert !bad_diff.ok
	assert bad_diff.error_code == 'layer_not_found'

	// Verify ignore_selection=true bypasses mask decoding (even with an invalid/mismatched selection_b64).
	sess.selection_b64 = 'not_a_valid_png_b64'
	no_ign := ia_hist_exec(mut sess, 'run_diffusion_edit', '{"prompt":"test"}',
		0, 's4', mut ctx)
	assert !no_ign.ok && no_ign.error_code == 'mask_dimension_mismatch'
	with_ign := ia_hist_exec(mut sess, 'run_diffusion_edit', '{"prompt":"test","ignore_selection":true}',
		0, 's5', mut ctx)
	assert with_ign.error_code != 'mask_dimension_mismatch'
}

fn test_analyze_image_region_alias_and_validation() {
	mut sess := make_history_test_session(32, 32, [u8(20), 20, 20]!, [u8(220), 220, 220]!)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }
	// Left half via region=[0,0,0.5,1] should have mean_luma ~20.
	left_out := ia_hist_exec(mut sess, 'analyze_image_region', '{"region":[0.0,0.0,0.5,1.0]}',
		0, 'a1', mut ctx)
	assert left_out.ok
	left_res := infra.decode_json_object(left_out.result_json) or { panic('decode left failed') }
	assert (left_res['mean_luma'] or { json2.Any(0.0) }).f64() < 25.0

	// Right half via legacy x1,y1,x2,y2 should have mean_luma ~220.
	right_out := ia_hist_exec(mut sess, 'analyze_image_region', '{"x1":0.5,"y1":0.0,"x2":1.0,"y2":1.0}',
		0, 'a2', mut ctx)
	assert right_out.ok
	right_res := infra.decode_json_object(right_out.result_json) or { panic('decode right failed') }
	assert (right_res['mean_luma'] or { json2.Any(0.0) }).f64() > 210.0

	// Invalid region array fails closed.
	bad1 := ia_hist_exec(mut sess, 'analyze_image_region', '{"region":[0.0,0.0,1.5,1.0]}',
		0, 'a3', mut ctx)
	assert !bad1.ok && bad1.error_code == 'invalid_region'
	bad2 := ia_hist_exec(mut sess, 'analyze_image_region', '{"region":[0.0,0.5]}',
		0, 'a4', mut ctx)
	assert !bad2.ok && bad2.error_code == 'invalid_region'

	// Summary helper handles region alias cleanly.
	sum := image_agent.summarize_agent_tool_call('analyze_image_region', '{"region":[0.1,0.2,0.8,0.9]}')
	assert sum == 'analyze_image_region [0.10,0.20,0.80,0.90]'
}

fn test_schemas_expose_layer_ops_diffusion_and_region_fields() {
	raw := image_agent.image_agent_tool_schemas_json_ex(false, false)
	dec := json2.decode[json2.Any](raw) or { panic('schema JSON invalid: ${err}') }
	arr := dec.as_array()
	mut by_name := map[string]map[string]json2.Any{}
	for item in arr {
		fn_obj := (item.as_map()['function'] or { continue }).as_map()
		name := (fn_obj['name'] or { continue }).str()
		by_name[name] = fn_obj
	}
	assert 'run_layer_ops' in by_name
	assert 'run_diffusion_edit' in by_name
	assert 'analyze_image_region' in by_name

	// Verify run_layer_ops exposes all web/admin.js fields + blend enum.
	lops_props := (((by_name['run_layer_ops']['parameters'] or { panic('no params') }).as_map()['properties'] or {
		panic('no props')
	}).as_map()['ops'] or { panic('no ops') }).as_map()['items'] or { panic('no items') }
	item_props := (lops_props.as_map()['properties'] or { panic('no item props') }).as_map()
	for req_key in ['to_index', 'direction', 'blend', 'clip', 'mask_shapes', 'region', 'x', 'y',
		'font_size', 'color', 'vis', 'visible', 'opac', 'opacity'] {
		assert req_key in item_props, 'run_layer_ops missing schema field: ${req_key}'
	}
	blend_enum := (item_props['blend'] or { panic('no blend') }).as_map()['enum'] or {
		panic('blend missing enum')
	}
	assert blend_enum.as_array().len == 27

	// Verify run_diffusion_edit exposes source_layer_id and ignore_selection.
	diff_props := ((by_name['run_diffusion_edit']['parameters'] or { panic('no params') }).as_map()['properties'] or {
		panic('no props')
	}).as_map()
	assert 'source_layer_id' in diff_props
	assert 'ignore_selection' in diff_props

	// Verify analyze_image_region exposes region + x1,y1,x2,y2.
	an_props := ((by_name['analyze_image_region']['parameters'] or { panic('no params') }).as_map()['properties'] or {
		panic('no props')
	}).as_map()
	for k in ['region', 'x1', 'y1', 'x2', 'y2', 'layer_id'] {
		assert k in an_props, 'analyze_image_region missing schema field: ${k}'
	}

	// Verify stack.align fields in run_layer_ops and snapshot actions in control_studio.
	for k in ['h', 'v', 'margin'] {
		assert k in item_props, 'run_layer_ops missing stack.align field: ${k}'
	}
	op_enum := (item_props['op'] or { panic('no op') }).as_map()['enum'] or { panic('no op enum') }
	mut has_stack_align := false
	for v in op_enum.as_array() {
		if v.str() == 'stack.align' {
			has_stack_align = true
		}
	}
	assert has_stack_align, 'run_layer_ops enum missing stack.align'
	ctrl_enum := (((by_name['control_studio']['parameters'] or { panic('no params') }).as_map()['properties'] or {
		panic('no props')
	}).as_map()['action'] or { panic('no action') }).as_map()['enum'] or { panic('no enum') }
	mut ctrl_set := map[string]bool{}
	for v in ctrl_enum.as_array() {
		ctrl_set[v.str()] = true
	}
	for snap_act in ['snapshot_save', 'snapshot_restore', 'snapshot_list'] {
		assert ctrl_set[snap_act], 'control_studio enum missing ${snap_act}'
	}
}

fn test_stack_align_and_snapshot_actions_and_studio_state() {
	req_map := infra.decode_json_object('{"snapshot_names":["before_bg","after_grade","before_bg","bad name!"]}') or {
		panic(err)
	}
	snaps := image_agent.parse_agent_snapshot_names(req_map)
	assert snaps == ['before_bg', 'after_grade', 'bad_name_']

	mut sess := make_history_test_session(32, 32, [u8(40), 40, 40]!, [u8(200), 200, 200]!)
	sess.client_snapshot_names = snaps.clone()
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }

	// stack.align accepted by run_layer_ops.
	align_out := ia_hist_exec(mut sess, 'run_layer_ops', '{"ops":[{"op":"stack.align","target":"L1","h":"center","v":"bottom","margin":0.05}]}',
		0, 'al1', mut ctx)
	assert align_out.ok
	assert align_out.ui_action_json.contains('"op":"stack.align"')

	// snapshot_save / snapshot_restore / snapshot_list accepted by control_studio and studio_state includes snapshot_names.
	save_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"snapshot_save","params":{"name":"final_pass"}}',
		0, 'sn1', mut ctx)
	assert save_out.ok
	assert save_out.ui_action_json.contains('"action":"snapshot_save"')
	save_res := infra.decode_json_object(save_out.result_json) or { panic(err) }
	save_ss := (save_res['studio_state'] or { panic('missing studio_state') }).as_map()
	ss_snaps := (save_ss['snapshot_names'] or { panic('missing snapshot_names') }).as_array()
	assert ss_snaps.len == 4
	assert ss_snaps[3].str() == 'final_pass'

	rest_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"snapshot_restore","params":{"name":"before_bg"}}',
		0, 'sn2', mut ctx)
	assert rest_out.ok && rest_out.ui_action_json.contains('"action":"snapshot_restore"')
	list_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"snapshot_list"}',
		0, 'sn3', mut ctx)
	assert list_out.ok && list_out.ui_action_json.contains('"action":"snapshot_list"')

	// Verify snapshot_names cap at 32 (kills < -> <= mutant on client_snapshot_names.len < 32).
	for i := sess.client_snapshot_names.len; i < 32; i++ {
		sess.client_snapshot_names << 'cap_${i}'
	}
	assert sess.client_snapshot_names.len == 32
	cap_out := ia_hist_exec(mut sess, 'control_studio', '{"action":"snapshot_save","params":{"name":"snap_over_cap"}}',
		0, 'sn4', mut ctx)
	assert cap_out.ok
	assert sess.client_snapshot_names.len == 32
}

fn test_audit_regressions_null_args_studio_state_layer_ops_and_cache() {
	mut sess := make_history_test_session(32, 32, [u8(40), 40, 40]!, [u8(200), 200, 200]!)
	mut ctx := unsafe { &web_tools.ServerToolContext(nil) }

	// 1. json_opt_str / json_opt_i64 treat json2.Null as absent across tools.
	null_m := infra.decode_json_object('{"model":null,"seed":null,"question":null,"layer_id":null}') or {
		panic(err)
	}
	assert image_agent.json_opt_str(null_m, 'model', 'fallback') == 'fallback'
	assert image_agent.json_opt_i64(null_m, 'seed', i64(-1)) == -1
	ask_null := ia_hist_exec(mut sess, 'ask_user', '{"question":null}', 0,
		'nu1', mut ctx)
	assert !ask_null.ok && ask_null.error_code == 'missing_question'
	an_null := ia_hist_exec(mut sess, 'analyze_image_region', '{"layer_id":null}',
		0, 'nu2', mut ctx)
	assert an_null.ok
	ir_null := ia_hist_exec(mut sess, 'inspect_result', '{"layer_id":null}',
		0, 'nu3', mut ctx)
	assert ir_null.ok && ir_null.preview_layer_id == 'base'

	// 2. control_studio strict 13 actions, snapshot_restore.name non-empty, set_params.model & controlnets/loras.
	for bad_act in ['run_layer_ops', 'save_skill', 'delete_skill'] {
		r := ia_hist_exec(mut sess, 'control_studio', '{"action":"${bad_act}"}',
			0, 'cs_bad', mut ctx)
		assert !r.ok && r.error_code == 'invalid_ui_action'
	}
	bad_rest := ia_hist_exec(mut sess, 'control_studio', '{"action":"snapshot_restore","params":{"name":""}}',
		0, 'cs_rest', mut ctx)
	assert !bad_rest.ok && bad_rest.error_code == 'invalid_ui_params'
	mut shared_irh := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
	sp_m := image_agent.execute_agent_tool_call_with_state(mut shared_irh, mut sess, 'control_studio',
		'{"action":"set_params","params":{"model":"TestXL.safetensors","loras":[{"name":"style_a","weight":0.8}]}}',
		0, 'cs_mod', mut ctx)
	assert sp_m.ok && sess.active_model == 'TestXL.safetensors'
	cn_m := image_agent.execute_agent_tool_call_with_state(mut shared_irh, mut sess, 'control_studio',
		'{"action":"set_controlnet","params":{"enabled":true,"model":"cn_canny","preprocessor":"canny","weight":0.75}}',
		0, 'cs_cn', mut ctx)
	assert cn_m.ok
	cn_ss := (infra.decode_json_object(cn_m.result_json) or { panic(err) })['studio_state'] or {
		panic('missing studio_state')
	}
	ss_map := cn_ss.as_map()
	assert (ss_map['active_model'] or { json2.Any('') }).str() == 'TestXL.safetensors'
	assert (ss_map['loras'] or { json2.Any([]json2.Any{}) }).as_array().len == 1
	assert (ss_map['controlnets'] or { json2.Any([]json2.Any{}) }).as_array().len == 1

	// 3. run_layer_ops validates draw.text & sanitizes svg.
	bad_txt := ia_hist_exec(mut sess, 'run_layer_ops', '{"ops":[{"op":"draw.text","text":"   "}]}',
		0, 'lo1', mut ctx)
	assert !bad_txt.ok && bad_txt.error_code == 'invalid_layer_op'
	bad_svg := ia_hist_exec(mut sess, 'run_layer_ops', '{"ops":[{"op":"svg","svg":"<svg><script>alert(1)</script></svg>"}]}',
		0, 'lo2', mut ctx)
	assert !bad_svg.ok && bad_svg.error_code == 'invalid_layer_op'
	ok_svg := ia_hist_exec(mut sess, 'run_layer_ops', '{"ops":[{"op":"svg","svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\" viewBox=\\"0 0 10 10\\"><rect width=\\"10\\" height=\\"10\\" fill=\\"#fff\\"/></svg>"}]}',
		0, 'lo3', mut ctx)
	assert ok_svg.ok

	// 4. list_skills validates source; upscale noop does not bump canvas_epoch; layer_not_found includes available_layer_ids.
	bad_sk := ia_hist_exec(mut sess, 'list_skills', '{"source":"bogus"}', 0,
		'sk1', mut ctx)
	assert !bad_sk.ok && bad_sk.error_code == 'invalid_skill_source'
	ep_before := sess.canvas_epoch
	up_noop := ia_hist_exec(mut sess, 'run_upscale_detail', '{"scale":1.0}',
		0, 'up_noop', mut ctx)
	assert up_noop.ok && sess.canvas_epoch == ep_before
	miss_an := ia_hist_exec(mut sess, 'analyze_image_region', '{"layer_id":"S999"}',
		0, 'miss1', mut ctx)
	assert !miss_an.ok && miss_an.error_code == 'layer_not_found'
	assert miss_an.result_json.contains('"available_layer_ids":["base"')
}
