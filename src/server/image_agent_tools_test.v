// Purpose: Dedicated stem-matched unit & boundary tests for src/server/image_agent_tools.v.
// Targets: execute_agent_tool_call_with_ctx, exec_agent_deterministic_ops,
//          inspect_layer_stack, analyze_image_region (bounds + sample_point + quality_audit),
//          run_layer_ops, control_studio, and unit-region coordinate helpers.
module server

import diffusion
import encoding.base64
import json2

fn make_tools_test_session(w int, h int) ImageAgentSession {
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
	png := diffusion.encode_png(rgba, w, h, 4) or { panic(err) }
	return ImageAgentSession{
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
	mut ctx := unsafe { &ServerToolContext(nil) }
	bad_json := execute_agent_tool_call_with_ctx(mut s, 'inspect_layer_stack', '{"broken":', 0, 'r1', mut ctx)
	assert !bad_json.ok && bad_json.error_code == 'invalid_tool_args'

	unk := execute_agent_tool_call_with_ctx(mut s, 'nonexistent_tool', '{}', 0, 'r2', mut ctx)
	assert !unk.ok && unk.error_code == 'unknown_tool' && unk.result_json.contains('"valid_tools"')

	web := execute_agent_tool_call_with_ctx(mut s, 'web_search', '{"query":"test"}', 0, 'r3', mut ctx)
	assert !web.ok && web.error_code == 'web_tools_disabled'

	ask_bad := execute_agent_tool_call_with_ctx(mut s, 'ask_user', '{"question":"  "}', 0, 'r4', mut ctx)
	assert !ask_bad.ok && ask_bad.error_code == 'missing_question'

	ask_ok := execute_agent_tool_call_with_ctx(mut s, 'ask_user', '{"question":"Crop?","options":["Yes","No"],"allow_free_text":false}', 0, 'r5', mut ctx)
	assert ask_ok.ok && ask_ok.pause_for_user && ask_ok.ask_question == 'Crop?'
	assert ask_ok.ask_options == ['Yes', 'No'] && !ask_ok.allow_free_text
}

fn test_agent_tools_inspect_layer_stack_and_list_assets() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &ServerToolContext(nil) }
	assets := execute_agent_tool_call_with_ctx(mut s, 'list_assets', '{}', 0, 'r1', mut ctx)
	assert assets.ok && assets.result_json.contains('"models"') && assets.result_json.contains('"preprocessors"')

	empty_stack := execute_agent_tool_call_with_ctx(mut s, 'inspect_layer_stack', '{}', 0, 'r2', mut ctx)
	assert empty_stack.ok && empty_stack.summary == 'Inspected 0 staged layers'
	assert empty_stack.result_json.contains('"base_width":16')
	assert empty_stack.result_json.contains('"active_model":"sdxl-test"')
	assert empty_stack.result_json.contains('"has_selection":false')

	_ := s.stage_layer('LayerOne', 'image', s.base_rgba, 16, 16, 'base') or { panic(err) }
	one_stack := execute_agent_tool_call_with_ctx(mut s, 'inspect_layer_stack', '', 0, 'r3', mut ctx)
	assert one_stack.ok && one_stack.summary == 'Inspected 1 staged layers'
	assert one_stack.result_json.contains('"layer_id":"S1"') && one_stack.result_json.contains('"label":"LayerOne"')
}

fn test_agent_tools_analyze_image_region_bounds_sample_and_quality() {
	mut empty_s := ImageAgentSession{ session_id: 'sess-empty' }
	mut ctx := unsafe { &ServerToolContext(nil) }
	no_img := execute_agent_tool_call_with_ctx(mut empty_s, 'analyze_image_region', '{}', 0, 'r0', mut ctx)
	assert !no_img.ok && no_img.error_code == 'no_image'

	mut s := make_tools_test_session(16, 16)
	no_layer := execute_agent_tool_call_with_ctx(mut s, 'analyze_image_region', '{"layer_id":"S99"}', 0, 'r1', mut ctx)
	assert !no_layer.ok && no_layer.error_code == 'layer_not_found'

	bad_reg := execute_agent_tool_call_with_ctx(mut s, 'analyze_image_region', '{"region":[0,0,1.5,1]}', 0, 'r2', mut ctx)
	assert !bad_reg.ok && bad_reg.error_code == 'invalid_region'

	bad_x1 := execute_agent_tool_call_with_ctx(mut s, 'analyze_image_region', '{"x1":-0.1}', 0, 'r3', mut ctx)
	assert !bad_x1.ok && bad_x1.error_code == 'invalid_region'

	bad_sp := execute_agent_tool_call_with_ctx(mut s, 'analyze_image_region', '{"sample_point":[1.2,0.5]}', 0, 'r4', mut ctx)
	assert !bad_sp.ok && bad_sp.error_code == 'invalid_sample_point'

	ok := execute_agent_tool_call_with_ctx(mut s, 'analyze_image_region', '{"region":[0.0,0.0,0.5,0.5],"sample_point":[0.25,0.25],"sample_radius":1}', 0, 'r5', mut ctx)
	assert ok.ok && ok.preview_layer_id == 'base' && ok.preview_dims == '16x16' && ok.preview_thumb_b64.len > 0
	assert ok.result_json.contains('"pixels":64') && ok.result_json.contains('"sampled_color":')
	assert ok.result_json.contains('"quality_audit":') && ok.result_json.contains('"std_luma":')

	assert clamp_unit_f64(-0.5, 0.2) == 0.0 && clamp_unit_f64(1.5, 0.2) == 1.0 && clamp_unit_f64(0.4, 0.2) == 0.4
	mut am := map[string]json2.Any{}
	am['x1'] = json2.Any('bad')
	if _ := parse_unit_region_coord(am, 'x1', 0.0) {
		assert false
	}
}

fn test_agent_tools_deterministic_ops_and_selection_mask() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &ServerToolContext(nil) }
	miss := execute_agent_tool_call_with_ctx(mut s, 'run_deterministic_ops', '{}', 0, 'r1', mut ctx)
	assert !miss.ok && miss.error_code == 'missing_ops'

	non_arr := execute_agent_tool_call_with_ctx(mut s, 'run_deterministic_ops', '{"ops":"bad"}', 0, 'r2', mut ctx)
	assert !non_arr.ok && non_arr.error_code == 'invalid_ops'

	empty_ops := execute_agent_tool_call_with_ctx(mut s, 'run_deterministic_ops', '{"ops":[]}', 0, 'r3', mut ctx)
	assert !empty_ops.ok && empty_ops.error_code == 'ops_count_out_of_bounds'

	non_sel := execute_agent_tool_call_with_ctx(mut s, 'run_selection_mask', '{"ops":[{"op":"tone.levels","params":{"gamma":1.2}}]}', 0, 'r4', mut ctx)
	assert !non_sel.ok && non_sel.error_code == 'non_selection_op'

	sel_ok := execute_agent_tool_call_with_ctx(mut s, 'run_selection_mask', '{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.0,"y":0.0,"w":0.5,"h":0.5}}]}', 0, 'r5', mut ctx)
	assert sel_ok.ok && s.selection_b64.len > 0 && s.selection_coverage > 0.0
	assert sel_ok.result_json.contains('"kind":"mask"')

	epoch_before := s.canvas_epoch
	edit_ok := execute_agent_tool_call_with_ctx(mut s, 'run_deterministic_ops', '{"ops":[{"op":"tone.levels","params":{"in_black":0.1,"in_white":0.85,"gamma":1.4}}],"label":"Brighten"}', 0, 'r6', mut ctx)
	assert edit_ok.ok && s.canvas_epoch == epoch_before + 1 && s.edits_since_inspect == 1
	assert edit_ok.result_json.contains('"staged_layer_id":"S2"')

	clr_ok := execute_agent_tool_call_with_ctx(mut s, 'run_selection_mask', '{"ops":[{"op":"sel.modify","mode":"clear"}]}', 0, 'r7', mut ctx)
	assert clr_ok.ok && s.selection_b64 == '' && s.selection_coverage == 0.0
	assert clr_ok.result_json.contains('"cleared":true')
}

fn test_agent_tools_run_layer_ops_and_control_studio() {
	mut s := make_tools_test_session(16, 16)
	mut ctx := unsafe { &ServerToolContext(nil) }
	assert execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', '{}', 0, 'r1', mut ctx).error_code == 'missing_ops'
	assert execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', '{"ops":123}', 0, 'r2', mut ctx).error_code == 'invalid_ops'
	assert execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', '{"ops":[]}', 0, 'r3', mut ctx).error_code == 'ops_count_out_of_bounds'
	assert execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', '{"ops":[123]}', 0, 'r4', mut ctx).error_code == 'invalid_layer_op'
	assert execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', '{"ops":[{"op":"not.a.client.op"}]}', 0, 'r5', mut ctx).error_code == 'invalid_layer_op'

	client_ops := canonical_agent_client_op_names()
	assert client_ops.len > 0
	lo_ok := execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', '{"ops":[{"op":"${client_ops[0]}"}]}', 0, 'r6', mut ctx)
	assert lo_ok.ok && lo_ok.ui_action_json.contains('"action":"run_layer_ops"') && lo_ok.result_json.contains('"queued":1')

	assert execute_agent_tool_call_with_ctx(mut s, 'control_studio', '{"action":"bad_action"}', 0, 'r7', mut ctx).error_code == 'invalid_ui_action'
	assert execute_agent_tool_call_with_ctx(mut s, 'control_studio', '{"action":"clear_mask","params":"bad"}', 0, 'r8', mut ctx).error_code == 'invalid_ui_params'

	s.selection_b64 = 'dummy_sel'
	s.mask_b64 = 'dummy_mask'
	s.selection_coverage = 0.5
	ep := s.canvas_epoch
	cm := execute_agent_tool_call_with_ctx(mut s, 'control_studio', '{"action":"clear_mask"}', 0, 'r9', mut ctx)
	assert cm.ok && s.selection_b64 == '' && s.mask_b64 == '' && s.selection_coverage == 0.0 && s.canvas_epoch == ep + 1
	assert cm.ui_action_json.contains('"action":"clear_mask"')

	sp := execute_agent_tool_call_with_ctx(mut s, 'control_studio', '{"action":"set_prompt","params":{"prompt":"sunset"}}', 0, 'r10', mut ctx)
	assert sp.ok && sp.result_json.contains('"next_step"') && sp.ui_action_json.contains('"action":"set_prompt"')
}
