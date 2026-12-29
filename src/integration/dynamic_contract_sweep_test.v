// Scope: Zero-hardcoded-list dynamic contract sweep over all canonical image ops and agent tools.
// Targets: ops.canonical_image_op_schemas(), parse_image_op_item, execute_image_ops_batch,
//          image_agent_tool_schemas_json_ex(true, true), image_agent_known_tool_names, execute_agent_tool_call_with_ctx.
// Invariants: fail-closed parsing/execution, non-empty error reasons/codes, zero schema/registry drift,
//             client_only rejection in run_deterministic_ops and acceptance in run_layer_ops.
module integration

import config
import diffusion.imaging
import diffusion.ops
import encoding.base64
import json2
import os
import server.image_agent
import server.image_routes
import server.infra
import server.web_tools

fn ia_dcs_exec(mut s image_agent.ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) image_agent.ImageAgentToolOutcome {
	mut irh := image_agent.ImageAgentRouteState{
		decode_selection_mask_fn: image_routes.decode_selection_mask_b64
		encode_selection_mask_fn: image_routes.encode_selection_mask_b64
	}
	return image_agent.execute_agent_tool_call_with_state(mut irh, mut s, tool_name, args_json, entry_epoch, req_id, mut tool_ctx)
}

fn sweep_make_rgba(w int, h int) []u8 {
	if w <= 0 || h <= 0 {
		return []u8{}
	}
	mut rgba := []u8{len: w * h * 4, init: 255}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			idx := (y * w + x) * 4
			rgba[idx] = u8((x * 255) / (if w > 1 { w - 1 } else { 1 }))
			rgba[idx + 1] = u8((y * 255) / (if h > 1 { h - 1 } else { 1 }))
			rgba[idx + 2] = u8(((x + y) * 127) / (if w + h > 2 { w + h - 2 } else { 1 }))
			rgba[idx + 3] = 255
		}
	}
	return rgba
}

fn sweep_make_session(w int, h int) image_agent.ImageAgentSession {
	rgba := sweep_make_rgba(w, h)
	png := imaging.encode_png(rgba, w, h, 4) or { panic(err) }
	return image_agent.ImageAgentSession{
		session_id:     'sweep_${w}x${h}'
		base_width:     w
		base_height:    h
		base_image_b64: base64.encode(png)
		base_rgba:      rgba
	}
}

fn sweep_make_tool_ctx() (&web_tools.ServerToolContext, string) {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sweep_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = false
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	return web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{}), tmp_dir
}

fn sweep_decode_any(raw string) json2.Any {
	return json2.decode[json2.Any](raw) or { panic('failed to decode JSON: ${raw} (${err})') }
}

fn sweep_parse_tool_schemas() ([]string, map[string][]string, map[string]map[string]string) {
	raw := image_agent.image_agent_tool_schemas_json_ex(true, true)
	root := sweep_decode_any(raw)
	assert root is []json2.Any, 'tool schema root must be a JSON array'
	arr := root.as_array()
	assert arr.len > 0, 'tool schema array must be non-empty'
	mut names := []string{cap: arr.len}
	mut required_by_tool := map[string][]string{}
	mut props_by_tool := map[string]map[string]string{}
	for entry in arr {
		assert entry is map[string]json2.Any, 'tool schema entry must be an object'
		em := entry.as_map()
		fn_any := em['function'] or { panic('tool schema entry missing function object') }
		assert fn_any is map[string]json2.Any, 'tool schema function must be an object'
		fm := fn_any.as_map()
		name_any := fm['name'] or { panic('tool schema function missing name') }
		name := name_any.str().trim_space()
		assert name.len > 0, 'tool schema function has empty name'
		names << name
		mut reqs := []string{}
		mut props := map[string]string{}
		if params_any := fm['parameters'] {
			if params_any is map[string]json2.Any {
				pm := params_any.as_map()
				if req_any := pm['required'] {
					if req_any is []json2.Any {
						for r in req_any.as_array() {
							rs := r.str().trim_space()
							if rs.len > 0 {
								reqs << rs
							}
						}
					}
				}
				if p_any := pm['properties'] {
					if p_any is map[string]json2.Any {
						for pk, pv in p_any.as_map() {
							if pv is map[string]json2.Any {
								pt := (pv.as_map()['type'] or { json2.Any('') }).str().trim_space()
								props[pk] = pt
							}
						}
					}
				}
			}
		}
		required_by_tool[name] = reqs
		props_by_tool[name] = props.clone()
	}
	return names, required_by_tool, props_by_tool
}

fn test_dynamic_sweep_all_server_image_ops() {
	schemas := ops.canonical_image_op_schemas()
	assert schemas.len > 0, 'canonical_image_op_schemas() must be non-empty'
	w, h := 16, 16
	rgba := sweep_make_rgba(w, h)
	rgba_1x1 := sweep_make_rgba(1, 1)
	mut server_count := 0
	for spec in schemas {
		if !spec.server_exec {
			continue
		}
		server_count++
		op_j := infra.jstr(spec.op)

		// 1. Empty params: {}
		empty_raw := sweep_decode_any('{"op":${op_j},"params":{}}')
		if item := image_routes.parse_image_op_item(empty_raw, w, h) {
			res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
				rgba:   rgba
				width:  w
				height: h
				ops:    [item]
			})
			if !res.ok {
				assert res.error_reason.trim_space().len > 0, 'op ${spec.op} empty params failed with empty error_reason'
			} else {
				assert res.error_reason.trim_space().len == 0, 'op ${spec.op} empty params succeeded with non-empty error_reason: ${res.error_reason}'
				assert res.width > 0 && res.height > 0, 'op ${spec.op} empty params returned non-positive dims'
				assert res.rgba.len == res.width * res.height * 4, 'op ${spec.op} empty params rgba len mismatch'
			}
		} else {
			assert err.msg().trim_space().len > 0, 'op ${spec.op} empty params parse error was empty'
		}

		// 2. Wrong-type params: "bad" must fail closed.
		bad_params_raw := sweep_decode_any('{"op":${op_j},"params":"bad"}')
		if _ := image_routes.parse_image_op_item(bad_params_raw, w, h) {
			assert false, 'op ${spec.op} accepted wrong-type params="bad"'
		} else {
			assert err.msg().trim_space().len > 0, 'op ${spec.op} wrong-type params error was empty'
		}

		// 3. Oversized / negative edge numeric params.
		edge_json := '{"op":${op_j},"params":{"radius":-1,"strength":999,"amount":-999,"threshold":999,"opacity":-5}}'
		edge_raw := sweep_decode_any(edge_json)
		if edge_item := image_routes.parse_image_op_item(edge_raw, w, h) {
			res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
				rgba:   rgba
				width:  w
				height: h
				ops:    [edge_item]
			})
			if !res.ok {
				assert res.error_reason.trim_space().len > 0, 'op ${spec.op} edge numerics failed with empty error_reason'
			} else {
				assert res.error_reason.trim_space().len == 0, 'op ${spec.op} edge numerics succeeded with non-empty error_reason: ${res.error_reason}'
				assert res.width > 0 && res.height > 0, 'op ${spec.op} edge numerics returned non-positive dims'
				assert res.rgba.len == res.width * res.height * 4, 'op ${spec.op} edge numerics rgba len mismatch'
			}
		} else {
			assert err.msg().trim_space().len > 0, 'op ${spec.op} edge numerics parse error was empty'
		}

		// 4. Zero-dimension image (0x0) must fail closed with non-empty error_reason or parse error.
		if item_0 := image_routes.parse_image_op_item(empty_raw, 0, 0) {
			res0 := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
				rgba:   []u8{}
				width:  0
				height: 0
				ops:    [item_0]
			})
			assert !res0.ok, 'op ${spec.op} must fail closed on 0x0 image'
			assert res0.error_reason.trim_space().len > 0, 'op ${spec.op} 0x0 failed with empty error_reason'
		} else {
			assert err.msg().trim_space().len > 0, 'op ${spec.op} 0x0 parse error was empty'
		}

		// 5. 1x1 image must either succeed with valid RGBA len or fail closed with non-empty error_reason.
		if item_1 := image_routes.parse_image_op_item(empty_raw, 1, 1) {
			res1 := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
				rgba:   rgba_1x1
				width:  1
				height: 1
				ops:    [item_1]
			})
			if !res1.ok {
				assert res1.error_reason.trim_space().len > 0, 'op ${spec.op} 1x1 failed with empty error_reason'
			} else {
				assert res1.error_reason.trim_space().len == 0, 'op ${spec.op} 1x1 succeeded with non-empty error_reason: ${res1.error_reason}'
				assert res1.width > 0 && res1.height > 0, 'op ${spec.op} 1x1 returned non-positive dims'
				assert res1.rgba.len == res1.width * res1.height * 4, 'op ${spec.op} 1x1 rgba len mismatch'
			}
		} else {
			assert err.msg().trim_space().len > 0, 'op ${spec.op} 1x1 parse error was empty'
		}

		// 6. Nested params vs top-level numeric param parity for ALL numeric_params.
		for pk in spec.numeric_params {
			pk_j := infra.jstr(pk)
			nested_raw := sweep_decode_any('{"op":${op_j},"params":{${pk_j}:0.5}}')
			top_raw := sweep_decode_any('{"op":${op_j},${pk_j}:0.5}')
			nested_item := image_routes.parse_image_op_item(nested_raw, w, h) or {
				assert false, 'op ${spec.op} nested ${pk} failed to parse: ${err}'
				continue
			}
			top_item := image_routes.parse_image_op_item(top_raw, w, h) or {
				assert false, 'op ${spec.op} top-level ${pk} failed to parse: ${err}'
				continue
			}
			assert nested_item.op == top_item.op, 'op ${spec.op} nested vs top-level op mismatch'
			nv := nested_item.params[pk] or {
				assert false, 'op ${spec.op} missing nested param ${pk}'
				continue
			}
			tv := top_item.params[pk] or {
				assert false, 'op ${spec.op} missing top-level param ${pk}'
				continue
			}
			assert nv == tv, 'op ${spec.op} nested (${nv}) != top-level (${tv}) for param ${pk}'
			// Behavioral cross-surface parity: nested and top-level forms must
			// execute to identical pixels/selection (or the same fail-closed error).
			nested_res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
				rgba:   rgba
				width:  w
				height: h
				ops:    [nested_item]
			})
			top_res := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
				rgba:   rgba
				width:  w
				height: h
				ops:    [top_item]
			})
			assert nested_res.ok == top_res.ok, 'op ${spec.op} ${pk}: nested/top-level ok mismatch'
			if nested_res.ok {
				assert nested_res.rgba == top_res.rgba, 'op ${spec.op} ${pk}: nested vs top-level pixels differ'
				assert nested_res.width == top_res.width && nested_res.height == top_res.height, 'op ${spec.op} ${pk}: nested vs top-level dims differ'
				assert nested_res.selection == top_res.selection, 'op ${spec.op} ${pk}: nested vs top-level selection differs'
				// Determinism: repeating the same op yields identical pixels.
				again := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
					rgba:   rgba
					width:  w
					height: h
					ops:    [nested_item]
				})
				assert again.ok && again.rgba == nested_res.rgba, 'op ${spec.op} ${pk}: non-deterministic output'
			} else {
				assert nested_res.error_op_index == top_res.error_op_index, 'op ${spec.op} ${pk}: error_op_index mismatch'
				assert nested_res.error_reason == top_res.error_reason, 'op ${spec.op} ${pk}: error_reason mismatch'
			}
		}
	}
	assert server_count > 0, 'expected at least one server_exec op'
}

fn test_dynamic_sweep_all_client_only_image_ops() {
	schemas := ops.canonical_image_op_schemas()
	mut ctx, tmp_dir := sweep_make_tool_ctx()
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut s := sweep_make_session(16, 16)
	mut client_count := 0
	for spec in schemas {
		if spec.server_exec {
			continue
		}
		client_count++
		extra_req := match spec.op {
			'draw.text' { ',"text":"Sweep"' }
			'svg' { ',"svg":"<svg xmlns=\\"http://www.w3.org/2000/svg\\"><rect width=\\"4\\" height=\\"4\\"/></svg>"' }
			else { '' }
		}
		payload := '{"ops":[{"op":${infra.jstr(spec.op)},"params":{"probe":7,"nested":{"k":1}},"top_flag":true${extra_req}}]}'
		if extra_req.len > 0 {
			missing_req_out := ia_dcs_exec(mut s, 'run_layer_ops',
				'{"ops":[{"op":${infra.jstr(spec.op)}}]}', 0, 'sweep_missing_${client_count}', mut ctx)
			assert !missing_req_out.ok && missing_req_out.error_code == 'invalid_layer_op', 'client_only op ${spec.op} without required field must fail closed with invalid_layer_op'
		}

		det_out := ia_dcs_exec(mut s, 'run_deterministic_ops', payload,
			0, 'sweep_det_${client_count}', mut ctx)
		assert !det_out.ok, 'client_only op ${spec.op} slipped through run_deterministic_ops'
		assert det_out.error_code.trim_space().len > 0, 'client_only op ${spec.op} det reject missing error_code'
		assert det_out.result_json.trim_space().len > 0, 'client_only op ${spec.op} det reject missing result_json'
		det_map := sweep_decode_any(det_out.result_json).as_map()
		assert (det_map['ok'] or { json2.Any(true) }).bool() == false, 'client_only op ${spec.op} det reject payload ok != false'
		assert (det_map['error_code'] or { json2.Any('') }).str() == det_out.error_code, 'client_only op ${spec.op} det reject payload error_code mismatch'
		det_valid := (det_map['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array()
		for vo in det_valid {
			assert vo.str() != spec.op, 'client_only op ${spec.op} must not appear in deterministic valid_ops'
		}

		layer_out := ia_dcs_exec(mut s, 'run_layer_ops', payload,
			0, 'sweep_layer_${client_count}', mut ctx)
		assert layer_out.ok, 'client_only op ${spec.op} rejected by run_layer_ops: ${layer_out.error_code} ${layer_out.result_json}'
		assert layer_out.ui_action_json.contains('"action":"run_layer_ops"'), 'client_only op ${spec.op} missing run_layer_ops ui_action_json: ${layer_out.ui_action_json}'
		layer_res := sweep_decode_any(layer_out.result_json).as_map()
		assert (layer_res['ok'] or { json2.Any(false) }).bool() == true && (layer_res['queued'] or { json2.Any(0) }).int() == 1 && (layer_res['emitted'] or { json2.Any(false) }).bool() == true
		ui := sweep_decode_any(layer_out.ui_action_json).as_map()
		assert (ui['action'] or { json2.Any('') }).str() == 'run_layer_ops'
		emitted_ops := ((ui['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['ops'] or { json2.Any([]json2.Any{}) }).as_array()
		assert emitted_ops.len == 1
		emitted := emitted_ops[0].as_map()
		assert (emitted['op'] or { json2.Any('') }).str() == spec.op
		assert ((emitted['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['probe'] or { json2.Any(0) }).int() == 7, '${spec.op}: nested params not preserved'
		assert (((emitted['params'] or { json2.Any(map[string]json2.Any{}) }).as_map()['nested'] or { json2.Any(map[string]json2.Any{}) }).as_map()['k'] or { json2.Any(0) }).int() == 1, '${spec.op}: deep nested params not preserved'
		assert (emitted['top_flag'] or { json2.Any(false) }).bool() == true, '${spec.op}: top-level field not preserved'
	}
	assert client_count > 0, 'expected at least one client_only op'

	// Unknown layer op carries the full client-only registry in valid_ops.
	mut expected_client_n := 0
	for spec in schemas {
		if !spec.server_exec {
			expected_client_n++
		}
	}
	unk := ia_dcs_exec(mut s, 'run_layer_ops',
		'{"ops":[{"op":"__sweep_not_a_client_op__"}]}', 0, 'sweep_unknown_layer', mut ctx)
	assert !unk.ok
	assert unk.error_code == 'invalid_layer_op', 'unknown layer op error_code=${unk.error_code}'
	unk_map := sweep_decode_any(unk.result_json).as_map()
	assert (unk_map['ok'] or { json2.Any(false) }).bool() == false
	assert (unk_map['op'] or { json2.Any('') }).str() == '__sweep_not_a_client_op__'
	unk_valid := (unk_map['valid_ops'] or { json2.Any([]json2.Any{}) }).as_array()
	assert unk_valid.len == expected_client_n, 'valid_ops len ${unk_valid.len} != ${expected_client_n}'
	mut valid_set := map[string]bool{}
	for vo in unk_valid {
		valid_set[vo.str()] = true
	}
	for spec in schemas {
		if !spec.server_exec {
			assert spec.op in valid_set, 'valid_ops missing client_only op ${spec.op}'
		} else {
			assert spec.op !in valid_set, 'valid_ops leaked server_exec op ${spec.op}'
		}
	}
}

fn test_dynamic_sweep_all_agent_tools() {
	schema_names, required_by_tool, props_by_tool := sweep_parse_tool_schemas()
	for name in schema_names {
		assert name in image_agent.image_agent_known_tool_names, 'schema tool ${name} missing from image_agent_known_tool_names'
	}
	for name in image_agent.image_agent_known_tool_names {
		assert name in schema_names, 'registry tool ${name} missing from image_agent_tool_schemas_json_ex(true, true)'
	}

	mut ctx, tmp_dir := sweep_make_tool_ctx()
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	huge := 'x'.repeat(8192)
	huge_payload := '{"__unknown_extra_sweep_field__":${infra.jstr(huge)}}'

	for tool_name in schema_names {
		mut s := sweep_make_session(16, 16)

		// 1. Invalid JSON must fail closed without panic.
		bad_out := ia_dcs_exec(mut s, tool_name, '{not json', 0,
			'sweep_bad_${tool_name}', mut ctx)
		assert !bad_out.ok, 'tool ${tool_name} accepted invalid JSON'
		assert bad_out.error_code.trim_space().len > 0, 'tool ${tool_name} invalid JSON missing error_code'
		assert bad_out.result_json.trim_space().len > 0, 'tool ${tool_name} invalid JSON missing result_json'

		// 2. Empty object "{}" must fail closed for tools with required fields,
		//    and succeed cleanly with empty error_code for zero-required tools.
		empty_out := ia_dcs_exec(mut s, tool_name, '{}', 0,
			'sweep_empty_${tool_name}', mut ctx)
		reqs := required_by_tool[tool_name] or { []string{} }
		if reqs.len > 0 {
			assert !empty_out.ok, 'tool ${tool_name} with required ${reqs} succeeded on "{}"'
			assert empty_out.error_code.trim_space().len > 0, 'tool ${tool_name} "{}" missing error_code'
			assert empty_out.result_json.trim_space().len > 0, 'tool ${tool_name} "{}" missing result_json'
		} else {
			assert empty_out.ok, 'tool ${tool_name} with no required fields failed on "{}": ${empty_out.error_code} ${empty_out.result_json}'
			assert empty_out.error_code.trim_space().len == 0, 'tool ${tool_name} "{}" succeeded with non-empty error_code: ${empty_out.error_code}'
			assert empty_out.result_json.trim_space().len > 0, 'tool ${tool_name} "{}" returned empty result_json'
		}

		// 3. Unknown extra field / huge string must not panic and must have consistent error_code/result_json.
		huge_out := ia_dcs_exec(mut s, tool_name, huge_payload, 0,
			'sweep_huge_${tool_name}', mut ctx)
		if !huge_out.ok {
			assert huge_out.error_code.trim_space().len > 0, 'tool ${tool_name} huge payload missing error_code'
			assert huge_out.result_json.trim_space().len > 0, 'tool ${tool_name} huge payload missing result_json'
		} else {
			assert huge_out.error_code.trim_space().len == 0, 'tool ${tool_name} huge payload ok=true with non-empty error_code: ${huge_out.error_code}'
			assert huge_out.result_json.trim_space().len > 0, 'tool ${tool_name} huge payload ok=true with empty result_json'
		}

		// 4. Fuzz oversized and wrong-typed KNOWN schema parameters per tool.
		props := (props_by_tool[tool_name] or { map[string]string{} }).clone()
		for pk, ptype in props {
			wrong_val := match ptype {
				'string' { '[]' }
				'number', 'integer' { '"not_a_number"' }
				'boolean' { '"not_a_bool"' }
				'array' { '"not_an_array"' }
				'object' { '"not_an_object"' }
				else { '[]' }
			}
			wrong_payload := '{${infra.jstr(pk)}:${wrong_val}}'
			wrong_out := ia_dcs_exec(mut s, tool_name, wrong_payload, 0,
				'sweep_wt_${tool_name}_${pk}', mut ctx)
			assert wrong_out.result_json.trim_space().len > 0, 'tool ${tool_name}.${pk} wrong-type missing result_json'
			if !wrong_out.ok {
				assert wrong_out.error_code.trim_space().len > 0, 'tool ${tool_name}.${pk} wrong-type missing error_code'
			} else {
				assert wrong_out.error_code.trim_space().len == 0, 'tool ${tool_name}.${pk} wrong-type ok=true with non-empty error_code'
			}
			wrong_map := sweep_decode_any(wrong_out.result_json).as_map()
			assert (wrong_map['ok'] or { json2.Any(true) }).bool() == wrong_out.ok, 'tool ${tool_name}.${pk} wrong-type result_json ok mismatch'
			if !wrong_out.ok {
				assert (wrong_map['error_code'] or { json2.Any('') }).str() == wrong_out.error_code, 'tool ${tool_name}.${pk} wrong-type result_json error_code mismatch'
			}

			big_val := match ptype {
				'string' { infra.jstr(huge) }
				'number', 'integer' { '999999999999' }
				'array' { '[${infra.jstr(huge)}]' }
				else { infra.jstr(huge) }
			}
			big_payload := '{${infra.jstr(pk)}:${big_val}}'
			big_out := ia_dcs_exec(mut s, tool_name, big_payload, 0,
				'sweep_big_${tool_name}_${pk}', mut ctx)
			assert big_out.result_json.trim_space().len > 0, 'tool ${tool_name}.${pk} oversized missing result_json'
			if !big_out.ok {
				assert big_out.error_code.trim_space().len > 0, 'tool ${tool_name}.${pk} oversized missing error_code'
			} else {
				assert big_out.error_code.trim_space().len == 0, 'tool ${tool_name}.${pk} oversized ok=true with non-empty error_code'
			}
			big_map := sweep_decode_any(big_out.result_json).as_map()
			assert (big_map['ok'] or { json2.Any(true) }).bool() == big_out.ok, 'tool ${tool_name}.${pk} oversized result_json ok mismatch'
			if !big_out.ok {
				assert (big_map['error_code'] or { json2.Any('') }).str() == big_out.error_code, 'tool ${tool_name}.${pk} oversized result_json error_code mismatch'
			}
		}
	}

	// 5. Unknown tool name must be rejected fail-closed with error_code == 'unknown_tool'.
	mut s_unk := sweep_make_session(16, 16)
	unk_out := ia_dcs_exec(mut s_unk, '__nonexistent_sweep_tool__', '{}',
		0, 'sweep_unknown', mut ctx)
	assert !unk_out.ok, 'unknown tool succeeded'
	assert unk_out.error_code == 'unknown_tool', 'expected error_code=unknown_tool, got ${unk_out.error_code}'
	assert unk_out.result_json.trim_space().len > 0, 'unknown tool missing result_json'
	unk_map := sweep_decode_any(unk_out.result_json).as_map()
	assert (unk_map['ok'] or { json2.Any(false) }).bool() == false
	assert (unk_map['tool'] or { json2.Any('') }).str() == '__nonexistent_sweep_tool__'
	unk_tools := (unk_map['valid_tools'] or { json2.Any([]json2.Any{}) }).as_array()
	assert unk_tools.len == image_agent.image_agent_known_tool_names.len
	mut unk_set := map[string]bool{}
	for t in unk_tools {
		unk_set[t.str()] = true
	}
	for known in image_agent.image_agent_known_tool_names {
		assert known in unk_set, 'unknown_tool payload missing ${known}'
	}

	// 6. Invalid JSON args payload must be structured and match the outcome.
	mut s_bad := sweep_make_session(16, 16)
	bad_args := ia_dcs_exec(mut s_bad, 'list_assets', '{not json', 0,
		'sweep_bad_args', mut ctx)
	assert !bad_args.ok && bad_args.error_code == 'invalid_tool_args'
	bad_args_map := sweep_decode_any(bad_args.result_json).as_map()
	assert (bad_args_map['ok'] or { json2.Any(false) }).bool() == false
	assert (bad_args_map['error_code'] or { json2.Any('') }).str() == 'invalid_tool_args'
}

fn test_dynamic_sweep_web_tools_enabled_ssrf_deny() {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sweep_web_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = true
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	mut ctx := web_tools.new_server_tool_context_with_cfg(&cfg, &web_tools.WebToolsConfig{})
	ctx.web_cfg = web_tools.WebToolsConfig{
		searxng_url: ''
	}
	mut s := sweep_make_session(16, 16)

	ws_out := ia_dcs_exec(mut s, 'web_search', '{"query":"dynamic sweep"}',
		0, 'sweep_web_search_on', mut ctx)
	assert !ws_out.ok, 'web_search with empty searxng_url should fail closed'
	assert ws_out.error_code != 'web_tools_disabled', 'web_search should enter enabled path'
	assert ws_out.error_code.trim_space().len > 0, 'web_search missing error_code'
	assert ws_out.result_json.trim_space().len > 0, 'web_search missing result_json'

	for ssrf_url in [
		'http://127.0.0.1:1/',
		'http://169.254.169.254/latest/meta-data/',
	] {
		wf_out := ia_dcs_exec(mut s, 'web_fetch',
			'{"url":${infra.jstr(ssrf_url)}}', 0, 'sweep_ssrf', mut ctx)
		assert !wf_out.ok, 'web_fetch must deny SSRF target ${ssrf_url}'
		assert wf_out.error_code == 'ssrf_refused', 'expected ssrf_refused for ${ssrf_url}, got ${wf_out.error_code}'
		assert wf_out.result_json.trim_space().len > 0, 'web_fetch missing result_json for ${ssrf_url}'
	}
	wf_file := ia_dcs_exec(mut s, 'web_fetch',
		'{"url":"file:///etc/passwd"}', 0, 'sweep_ssrf_file', mut ctx)
	assert !wf_file.ok, 'web_fetch must deny file:// scheme'
	assert wf_file.error_code == 'fetch_failed', 'expected fetch_failed for file:// scheme, got ${wf_file.error_code}'
	assert wf_file.result_json.trim_space().len > 0, 'web_fetch missing result_json for file:// scheme'
}

fn sweep_json_equal(a json2.Any, b json2.Any) bool {
	if a is map[string]json2.Any {
		if b !is map[string]json2.Any {
			return false
		}
		am := a.as_map()
		bm := b.as_map()
		if am.len != bm.len {
			return false
		}
		for k, av in am {
			if k !in bm {
				return false
			}
			if !sweep_json_equal(av, bm[k] or { json2.Any('') }) {
				return false
			}
		}
		return true
	}
	if a is []json2.Any {
		if b !is []json2.Any {
			return false
		}
		aa := a.as_array()
		ba := b.as_array()
		if aa.len != ba.len {
			return false
		}
		for i, av in aa {
			if !sweep_json_equal(av, ba[i]) {
				return false
			}
		}
		return true
	}
	if a is bool {
		if b !is bool {
			return false
		}
		return a.bool() == b.bool()
	}
	if a is string {
		if b !is string {
			return false
		}
		return a.str() == b.str()
	}
	if infra.json_is_numeric(a) && infra.json_is_numeric(b) {
		d := a.f64() - b.f64()
		return d > -1e-9 && d < 1e-9
	}
	if a is json2.Null {
		return b is json2.Null
	}
	return false
}

fn sweep_run_op_json(src []u8, w int, h int, op_json string) ops.ImageOpBatchResult {
	raw := sweep_decode_any(op_json)
	item := image_routes.parse_image_op_item(raw, w, h) or { panic('${op_json}: ${err.msg()}') }
	return ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [item]
	})
}

fn sweep_mean_luma(rgba []u8) f64 {
	if rgba.len == 0 {
		return 0.0
	}
	mut sum := 0.0
	for i := 0; i < rgba.len; i += 4 {
		sum += 0.2126 * f64(rgba[i]) + 0.7152 * f64(rgba[i + 1]) + 0.0722 * f64(rgba[i + 2])
	}
	return sum / f64(rgba.len / 4)
}

fn test_dynamic_sweep_known_input_behavioral_oracles() {
	w, h := 16, 16
	src := sweep_make_rgba(w, h)
	// Uniform saturated color for desaturate oracle.
	mut sat := []u8{len: w * h * 4, init: 255}
	for i := 0; i < w * h; i++ {
		sat[i * 4] = 60
		sat[i * 4 + 1] = 120
		sat[i * 4 + 2] = 180
		sat[i * 4 + 3] = 255
	}

	// tone.levels directional brighten oracle.
	lvl := sweep_run_op_json(src, w, h,
		'{"op":"tone.levels","params":{"in_black":0.0,"in_white":1.0,"gamma":1.6}}')
	assert lvl.ok, 'tone.levels failed: ${lvl.error_reason}'
	assert sweep_mean_luma(lvl.rgba) > sweep_mean_luma(src) + 2.0, 'tone.levels gamma>1 must brighten'

	// tone.desaturate luma oracle: uniform saturated -> grayscale r==g==b.
	des := sweep_run_op_json(sat, w, h,
		'{"op":"tone.desaturate","params":{"mode":"luma"}}')
	assert des.ok, 'tone.desaturate failed: ${des.error_reason}'
	for i := 0; i < w * h; i++ {
		off := i * 4
		assert des.rgba[off] == des.rgba[off + 1] && des.rgba[off + 1] == des.rgba[off + 2], 'desaturate not gray at pixel ${i}'
	}

	// tone.quantize levels=2 oracle: at most 2 distinct values per channel.
	quant := sweep_run_op_json(src, w, h,
		'{"op":"tone.quantize","params":{"levels":2}}')
	assert quant.ok, 'tone.quantize failed: ${quant.error_reason}'
	mut seen_r := [256]bool{}
	mut distinct_r := 0
	for i := 0; i < w * h; i++ {
		v := quant.rgba[i * 4]
		if !seen_r[v] {
			seen_r[v] = true
			distinct_r++
		}
	}
	assert distinct_r <= 2, 'tone.quantize levels=2 produced ${distinct_r} distinct red values'

	// fx.pixelate cell_size=4 oracle: blocks constant internally, differing across blocks.
	pix := sweep_run_op_json(src, w, h,
		'{"op":"fx.pixelate","params":{"cell_size":4}}')
	assert pix.ok, 'fx.pixelate failed: ${pix.error_reason}'
	assert pix.rgba[0] == pix.rgba[(3 * w + 3) * 4], 'pixelate cell 0..3 must be uniform'
	assert pix.rgba[(4 * w + 4) * 4] == pix.rgba[(7 * w + 7) * 4], 'pixelate cell 4..7 must be uniform'
	assert pix.rgba[0] != pix.rgba[(4 * w + 4) * 4], 'adjacent pixelate cells must differ on gradient'

	// fx.blur gaussian oracle: reduces luma stddev on textured gradient.
	mut sum_in, mut sum_out := 0.0, 0.0
	mut sq_in, mut sq_out := 0.0, 0.0
	blur := sweep_run_op_json(src, w, h,
		'{"op":"fx.blur","params":{"mode":"gaussian","radius":3.0}}')
	assert blur.ok, 'fx.blur failed: ${blur.error_reason}'
	for i := 0; i < w * h; i++ {
		off := i * 4
		li := 0.2126 * f64(src[off]) + 0.7152 * f64(src[off + 1]) + 0.0722 * f64(src[off + 2])
		lo := 0.2126 * f64(blur.rgba[off]) + 0.7152 * f64(blur.rgba[off + 1]) +
			0.0722 * f64(blur.rgba[off + 2])
		sum_in += li
		sum_out += lo
		sq_in += li * li
		sq_out += lo * lo
	}
	n := f64(w * h)
	var_in := sq_in / n - (sum_in / n) * (sum_in / n)
	var_out := sq_out / n - (sum_out / n) * (sum_out / n)
	assert var_out < var_in, 'fx.blur gaussian must reduce luma variance (in=${var_in}, out=${var_out})'

	// fx.vignette oracle on uniform mid-gray: center brighter than corner.
	mut mid := []u8{len: w * h * 4, init: 128}
	for i := 0; i < w * h; i++ {
		mid[i * 4 + 3] = 255
	}
	vig := sweep_run_op_json(mid, w, h,
		'{"op":"fx.vignette","params":{"amount":1.0}}')
	assert vig.ok, 'fx.vignette failed: ${vig.error_reason}'
	center_off := (8 * w + 8) * 4
	corner_off := 0
	center_l := 0.2126 * f64(vig.rgba[center_off]) + 0.7152 * f64(vig.rgba[center_off + 1]) +
		0.0722 * f64(vig.rgba[center_off + 2])
	corner_l := 0.2126 * f64(vig.rgba[corner_off]) + 0.7152 * f64(vig.rgba[corner_off + 1]) +
		0.0722 * f64(vig.rgba[corner_off + 2])
	assert center_l > corner_l + 10.0, 'fx.vignette must darken corners (center=${center_l}, corner=${corner_l})'

	// xform.basic flip_h independent mirror oracle.
	flip := sweep_run_op_json(src, w, h,
		'{"op":"xform.basic","params":{"mode":"flip_h"}}')
	assert flip.ok, 'xform.basic flip_h failed: ${flip.error_reason}'
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			oo := (y * w + x) * 4
			si := (y * w + (w - 1 - x)) * 4
			assert flip.rgba[oo] == src[si] && flip.rgba[oo + 1] == src[si + 1]
				&& flip.rgba[oo + 2] == src[si + 2], 'flip_h mismatch at ${x},${y}'
		}
	}

	// xform.crop oracle: exact half-size sub-rectangle copy.
	crop := sweep_run_op_json(src, w, h,
		'{"op":"xform.crop","params":{"x":0.0,"y":0.0,"w":0.5,"h":0.5}}')
	assert crop.ok, 'xform.crop failed: ${crop.error_reason}'
	assert crop.width == 8 && crop.height == 8
	for y := 0; y < 8; y++ {
		for x := 0; x < 8; x++ {
			co := (y * 8 + x) * 4
			so := (y * w + x) * 4
			assert crop.rgba[co] == src[so] && crop.rgba[co + 1] == src[so + 1]
				&& crop.rgba[co + 2] == src[so + 2], 'crop pixel mismatch at ${x},${y}'
		}
	}

	// xform.perspective identity quad oracle.
	pers := sweep_run_op_json(src, w, h,
		'{"op":"xform.perspective","params":{"points":[0.0,0.0,1.0,0.0,1.0,1.0,0.0,1.0]}}')
	assert pers.ok, 'xform.perspective failed: ${pers.error_reason}'
	mut diff_sum := 0
	for i := 0; i < src.len; i++ {
		d := int(src[i]) - int(pers.rgba[i])
		diff_sum += if d < 0 { -d } else { d }
	}
	assert f64(diff_sum) / f64(src.len) < 2.0, 'identity perspective altered pixels'

	// sel.shape rect oracle: exact 8x8 selected block (64 pixels), coverage 0.25.
	rect := sweep_run_op_json(src, w, h,
		'{"op":"sel.shape","params":{"mode":"rect","x":0.25,"y":0.25,"w":0.5,"h":0.5}}')
	assert rect.ok, 'sel.shape rect failed: ${rect.error_reason}'
	assert rect.selection_active && rect.selection.len == w * h
	mut on := 0
	for i := 0; i < w * h; i++ {
		if rect.selection[i] > 0 {
			on++
		}
	}
	assert on == 64, 'sel.shape rect expected 64 active pixels, got ${on}'
	assert rect.selection[(4 * w + 4)] > 0, 'sel.shape rect (4,4) should be selected'
	assert rect.selection[(3 * w + 3)] == 0, 'sel.shape rect (3,3) should be unselected'
	assert rect.selection[(12 * w + 12)] == 0, 'sel.shape rect (12,12) should be unselected'
	assert rect.selection_bbox[0] == 4 && rect.selection_bbox[1] == 4
	assert rect.selection_bbox[2] == 8 && rect.selection_bbox[3] == 8
	assert rect.selection_coverage > 0.24 && rect.selection_coverage < 0.26

	// sel.modify invert chained after sel.shape: 256 - 64 = 192 active.
	inv_raw := sweep_decode_any('{"op":"sel.shape","params":{"mode":"rect","x":0.25,"y":0.25,"w":0.5,"h":0.5}}')
	inv_inv := sweep_decode_any('{"op":"sel.modify","params":{"mode":"invert"}}')
	shape_item := image_routes.parse_image_op_item(inv_raw, w, h) or { panic(err.msg()) }
	invert_item := image_routes.parse_image_op_item(inv_inv, w, h) or { panic(err.msg()) }
	chained := ops.execute_image_ops_batch(ops.ImageOpBatchRequest{
		rgba:   src
		width:  w
		height: h
		ops:    [shape_item, invert_item]
	})
	assert chained.ok, 'sel.shape+sel.modify invert failed: ${chained.error_reason}'
	mut inv_on := 0
	for i := 0; i < w * h; i++ {
		if chained.selection[i] > 0 {
			inv_on++
		}
	}
	assert inv_on == 192, 'sel.modify invert expected 192 active pixels, got ${inv_on}'

	// draw.gradient linear oracle: dark start -> bright end along diagonal.
	grad := sweep_run_op_json(src, w, h,
		'{"op":"draw.gradient","params":{"mode":"linear","color":"#000000","color2":"#ffffff","opacity":1.0}}')
	assert grad.ok, 'draw.gradient failed: ${grad.error_reason}'
	start_l := int(grad.rgba[0]) + int(grad.rgba[1]) + int(grad.rgba[2])
	end_off := ((h - 1) * w + (w - 1)) * 4
	end_l := int(grad.rgba[end_off]) + int(grad.rgba[end_off + 1]) + int(grad.rgba[end_off + 2])
	assert start_l < 60, 'draw.gradient start should be near black, got ${start_l}'
	assert end_l > 700, 'draw.gradient end should be near white, got ${end_l}'

	// draw.fill rect full canvas oracle: exact color fill.
	fill := sweep_run_op_json(mid, w, h,
		'{"op":"draw.fill","params":{"color":"#102030","x":0.0,"y":0.0,"w":1.0,"h":1.0,"opacity":1.0}}')
	assert fill.ok, 'draw.fill failed: ${fill.error_reason}'
	assert fill.rgba[0] == 16 && fill.rgba[1] == 32 && fill.rgba[2] == 48, 'draw.fill color mismatch: ${fill.rgba[0]},${fill.rgba[1]},${fill.rgba[2]}'

	// comp.over_linear oracle: fully transparent src falls back to mask_b RGBA.
	mut transparent := []u8{len: w * h * 4}
	mut ref_green := []u8{len: w * h * 4, init: 255}
	for i := 0; i < w * h; i++ {
		ref_green[i * 4] = 0
		ref_green[i * 4 + 1] = 250
		ref_green[i * 4 + 2] = 0
		ref_green[i * 4 + 3] = 255
	}
	ref_b64 := base64.encode(imaging.encode_png(ref_green, w, h, 4) or { panic(err) })
	over := sweep_run_op_json(transparent, w, h,
		'{"op":"comp.over_linear","params":{"color2":"#ff0000","mask_b_b64":"${ref_b64}"}}')
	assert over.ok, 'comp.over_linear failed: ${over.error_reason}'
	assert over.rgba[0] < 20 && over.rgba[1] > 230 && over.rgba[2] < 20, 'comp.over_linear should fall back to mask_b green on alpha=0: ${over.rgba[0]},${over.rgba[1]},${over.rgba[2]}'
}

fn test_dynamic_sweep_tool_positive_payloads_and_error_parity() {
	mut ctx, tmp_dir := sweep_make_tool_ctx()
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	epoch := 0

	// Every tool yields a structured payload on its minimal positive path.
	mut s1 := sweep_make_session(16, 16)
	la := ia_dcs_exec(mut s1, 'list_assets', '{}', epoch, 'sweep_pos_la',
		mut ctx)
	assert la.ok && la.error_code == ''
	la_obj := sweep_decode_any(la.result_json).as_map()
	assert (la_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (la_obj['enabled'] or { json2.Any(false) }) is bool
	assert (la_obj['active_model'] or { json2.Any('') }) is string && (la_obj['active_arch'] or { json2.Any('') }) is string
	assert (la_obj['models'] or { json2.Any(map[string]json2.Any{}) }) is map[string]json2.Any
	assert (la_obj['controlnets'] or { json2.Any(map[string]json2.Any{}) }) is map[string]json2.Any
	assert (la_obj['loras'] or { json2.Any(map[string]json2.Any{}) }) is map[string]json2.Any
	assert (la_obj['preprocessors'] or { json2.Any(map[string]json2.Any{}) }) is map[string]json2.Any
	assert la.summary.contains('Listed')

	ils := ia_dcs_exec(mut s1, 'inspect_layer_stack', '{}', epoch,
		'sweep_pos_ils', mut ctx)
	assert ils.ok
	ils_obj := sweep_decode_any(ils.result_json).as_map()
	assert (ils_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (ils_obj['base_width'] or { json2.Any(0) }).int() == 16 && (ils_obj['base_height'] or { json2.Any(0) }).int() == 16
	assert (ils_obj['staged_layers'] or { json2.Any([]json2.Any{}) }) is []json2.Any
	assert (ils_obj['client_layers'] or { json2.Any([]json2.Any{}) }) is []json2.Any
	assert (ils_obj['has_mask'] or { json2.Any(false) }) is bool && (ils_obj['has_selection'] or { json2.Any(false) }) is bool

	reg := ia_dcs_exec(mut s1, 'analyze_image_region',
		'{"layer_id":"base","x1":0.0,"y1":0.0,"x2":0.5,"y2":0.5}', epoch, 'sweep_pos_reg',
		mut ctx)
	assert reg.ok
	reg_obj := sweep_decode_any(reg.result_json).as_map()
	assert (reg_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (reg_obj['layer_id'] or { json2.Any('') }).str() == 'base'
	assert (reg_obj['pixels'] or { json2.Any(0) }).int() == 64
	assert (reg_obj['mean_r'] or { json2.Any(0.0) }) is f64
	assert (reg_obj['min_luma'] or { json2.Any(0) }).int() <= (reg_obj['max_luma'] or { json2.Any(0) }).int()
	assert reg.preview_thumb_b64.len > 0
	assert reg.preview_layer_id == 'base' && reg.preview_dims == '16x16'

	det := ia_dcs_exec(mut s1, 'run_deterministic_ops',
		'{"ops":[{"op":"tone.levels","params":{"gamma":1.2}}]}', epoch, 'sweep_pos_det', mut
		ctx)
	assert det.ok
	det_obj := sweep_decode_any(det.result_json).as_map()
	assert (det_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (det_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S1'
	assert (det_obj['applied_count'] or { json2.Any(0) }).int() == 1
	assert (det_obj['width'] or { json2.Any(0) }).int() == 16 && (det_obj['height'] or { json2.Any(0) }).int() == 16
	assert (det_obj['diff_status'] or { json2.Any('') }).str() == 'no_previous_layer', 'first staged layer must report no_previous_layer overall status, got ${(det_obj['diff_status'] or { json2.Any('') }).str()}'
	assert (det_obj['mean_abs_diff_vs_base'] or { json2.Any(0.0) }).f64() > 0.0
	assert det.staged_layer != none

	sel := ia_dcs_exec(mut s1, 'run_selection_mask',
		'{"ops":[{"op":"sel.shape","mode":"rect","params":{"x":0.25,"y":0.25,"w":0.5,"h":0.5}}]}',
		epoch, 'sweep_pos_sel', mut ctx)
	assert sel.ok
	sel_obj := sweep_decode_any(sel.result_json).as_map()
	assert (sel_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (sel_obj['kind'] or { json2.Any('') }).str() == 'mask'
	assert (sel_obj['staged_layer_id'] or { json2.Any('') }).str() == 'S2'
	assert (sel_obj['selection_active'] or { json2.Any(false) }).bool() == true
	cov := (sel_obj['selection_coverage'] or { json2.Any(0.0) }).f64()
	assert cov > 0.24 && cov < 0.26

	lay := ia_dcs_exec(mut s1, 'run_layer_ops',
		'{"ops":[{"op":"stack.create","kind":"image","name":"X"}]}', epoch, 'sweep_pos_lay',
		mut ctx)
	assert lay.ok
	lay_obj := sweep_decode_any(lay.result_json).as_map()
	assert (lay_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (lay_obj['queued'] or { json2.Any(0) }).int() == 1
	assert (lay_obj['emitted'] or { json2.Any(false) }).bool() == true
	assert lay.ui_action_json.contains('"action":"run_layer_ops"')

	cs := ia_dcs_exec(mut s1, 'control_studio',
		'{"action":"set_params","params":{"steps":20}}', epoch, 'sweep_pos_cs', mut ctx)
	assert cs.ok
	cs_obj := sweep_decode_any(cs.result_json).as_map()
	assert (cs_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (cs_obj['action'] or { json2.Any('') }).str() == 'set_params'
	assert (cs_obj['emitted'] or { json2.Any(false) }).bool() == true
	assert (cs_obj['next_step'] or { json2.Any('') }).str().contains('UI updated')
	assert cs.ui_action_json.contains('"steps":20')

	ir := ia_dcs_exec(mut s1, 'inspect_result', '{"layer_id":"base"}',
		epoch, 'sweep_pos_ir', mut ctx)
	assert ir.ok
	ir_obj := sweep_decode_any(ir.result_json).as_map()
	assert (ir_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (ir_obj['layer_id'] or { json2.Any('') }).str() == 'base'
	assert (ir_obj['diff_status'] or { json2.Any('') }).str() == 'base_reference'
	assert (ir_obj['preview_max_dim'] or { json2.Any(0) }).int() == 1400
	assert ir.preview_layer_id == 'base' && ir.preview_thumb_b64.len > 0

	au := ia_dcs_exec(mut s1, 'ask_user',
		'{"question":"Q?","options":["A","B"],"allow_free_text":false}', epoch, 'sweep_pos_au',
		mut ctx)
	assert au.ok && au.pause_for_user
	assert au.result_json.contains('"status":"waiting_user"')
	assert au.ask_question == 'Q?' && au.ask_options == ['A', 'B'] && !au.allow_free_text

	up := ia_dcs_exec(mut s1, 'run_upscale_detail', '{"scale":1.5}',
		epoch, 'sweep_pos_up', mut ctx)
	assert up.ok, 'run_upscale_detail failed: ${up.error_code} ${up.result_json}'
	up_obj := sweep_decode_any(up.result_json).as_map()
	assert (up_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (up_obj['width'] or { json2.Any(0) }).int() == 24 && (up_obj['height'] or { json2.Any(0) }).int() == 24

	// Skills lifecycle payloads.
	ls := ia_dcs_exec(mut s1, 'list_skills', '{}', epoch, 'sweep_pos_ls',
		mut ctx)
	assert ls.ok
	ls_obj := sweep_decode_any(ls.result_json).as_map()
	assert (ls_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (ls_obj['count'] or { json2.Any(0) }).int() == (ls_obj['skills'] or { json2.Any([]json2.Any{}) }).as_array().len
	assert (ls_obj['count'] or { json2.Any(0) }).int() >= 8

	rs := ia_dcs_exec(mut s1, 'read_skill',
		'{"id":"localized_masked_inpaint"}', epoch, 'sweep_pos_rs', mut ctx)
	assert rs.ok
	rs_obj := sweep_decode_any(rs.result_json).as_map()
	assert (rs_obj['ok'] or { json2.Any(false) }).bool() == true
	assert ((rs_obj['skill'] or { json2.Any(map[string]json2.Any{}) }).as_map()['id'] or { json2.Any('') }).str() == 'localized_masked_inpaint'

	ss := ia_dcs_exec(mut s1, 'save_skill',
		'{"id":"sweep_pos_skill","title":"T","summary":"S","body":"B","scope":"session"}',
		epoch, 'sweep_pos_ss', mut ctx)
	assert ss.ok
	ss_obj := sweep_decode_any(ss.result_json).as_map()
	assert (ss_obj['ok'] or { json2.Any(false) }).bool() == true
	assert (ss_obj['scope'] or { json2.Any('') }).str() == 'session'
	assert (ss_obj['emitted'] or { json2.Any(false) }).bool() == true
	assert ((ss_obj['skill'] or { json2.Any(map[string]json2.Any{}) }).as_map()['id'] or { json2.Any('') }).str() == 'sweep_pos_skill'
	assert ss.ui_action_json.contains('"action":"save_skill"')

	ds := ia_dcs_exec(mut s1, 'delete_skill',
		'{"id":"sweep_pos_skill","scope":"session"}', epoch, 'sweep_pos_ds', mut ctx)
	assert ds.ok
	ds_obj := sweep_decode_any(ds.result_json).as_map()
	assert (ds_obj['ok'] or { json2.Any(false) }).bool() == true && (ds_obj['deleted'] or { json2.Any(false) }).bool() == true

	// Engine-gated tools must fail closed with image_engine_unavailable payload.
	mut s2 := sweep_make_session(16, 16)
	pre := ia_dcs_exec(mut s2, 'run_preprocessor_preview',
		'{"preprocessor":"canny"}', epoch, 'sweep_pos_pre', mut ctx)
	assert !pre.ok && pre.error_code.len > 0
	pre_obj := sweep_decode_any(pre.result_json).as_map()
	assert (pre_obj['ok'] or { json2.Any(false) }).bool() == false
	assert (pre_obj['error_code'] or { json2.Any('') }).str() == pre.error_code

	diff_edit := ia_dcs_exec(mut s2, 'run_diffusion_edit',
		'{"prompt":"sweep"}', epoch, 'sweep_pos_diff', mut ctx)
	assert !diff_edit.ok && diff_edit.error_code.len > 0
	diff_obj := sweep_decode_any(diff_edit.result_json).as_map()
	assert (diff_obj['ok'] or { json2.Any(false) }).bool() == false
	assert (diff_obj['error_code'] or { json2.Any('') }).str() == diff_edit.error_code

	// Web tools disabled in sweep ctx must yield web_tools_disabled payload.
	mut s3 := sweep_make_session(16, 16)
	ws := ia_dcs_exec(mut s3, 'web_search', '{"query":"q"}', epoch,
		'sweep_pos_ws', mut ctx)
	assert !ws.ok && ws.error_code == 'web_tools_disabled'
	ws_obj := sweep_decode_any(ws.result_json).as_map()
	assert (ws_obj['ok'] or { json2.Any(false) }).bool() == false && (ws_obj['error_code'] or { json2.Any('') }).str() == 'web_tools_disabled'
	wf := ia_dcs_exec(mut s3, 'web_fetch', '{"url":"http://127.0.0.1/"}',
		epoch, 'sweep_pos_wf', mut ctx)
	assert !wf.ok && wf.error_code == 'web_tools_disabled'
	wf_obj := sweep_decode_any(wf.result_json).as_map()
	assert (wf_obj['ok'] or { json2.Any(false) }).bool() == false && (wf_obj['error_code'] or { json2.Any('') }).str() == 'web_tools_disabled'

	// Every tool's wrong-type/oversized payload must echo ok/error_code consistently.
	mut s4 := sweep_make_session(16, 16)
	mut bad_result_json := 0
	for tool_name in image_agent.image_agent_known_tool_names {
		if tool_name == 'list_assets' || tool_name == 'inspect_layer_stack' || tool_name == 'list_skills' {
			continue
		}
		out := ia_dcs_exec(mut s4, tool_name, '{"ops":"not-array","preprocessor":123,"prompt":123,"id":123,"action":123,"question":123,"url":123,"query":123,"layer_id":123,"scale":"bad","scope":123,"options":123}',
			epoch, 'sweep_bad_${tool_name}', mut ctx)
		m := sweep_decode_any(out.result_json).as_map()
		assert (m['ok'] or { json2.Any(true) }).bool() == out.ok, '${tool_name}: result_json ok mismatch'
		if !out.ok {
			assert (m['error_code'] or { json2.Any('') }).str() == out.error_code, '${tool_name}: result_json error_code mismatch'
		}
		bad_result_json++
	}
	assert bad_result_json > 0
}
