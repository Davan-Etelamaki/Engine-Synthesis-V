// Scope: Zero-hardcoded-list dynamic contract sweep over all canonical image ops and agent tools.
// Targets: diffusion.canonical_image_op_schemas(), parse_image_op_item, execute_image_ops_batch,
//          image_agent_tool_schemas_json_ex(true, true), image_agent_known_tool_names, execute_agent_tool_call_with_ctx.
// Invariants: fail-closed parsing/execution, non-empty error reasons/codes, zero schema/registry drift,
//             client_only rejection in run_deterministic_ops and acceptance in run_layer_ops.
module server

import config
import diffusion
import encoding.base64
import json2
import os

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

fn sweep_make_session(w int, h int) ImageAgentSession {
	rgba := sweep_make_rgba(w, h)
	png := diffusion.encode_png(rgba, w, h, 4) or { panic(err) }
	return ImageAgentSession{
		session_id:     'sweep_${w}x${h}'
		base_width:     w
		base_height:    h
		base_image_b64: base64.encode(png)
		base_rgba:      rgba
	}
}

fn sweep_make_tool_ctx() (&ServerToolContext, string) {
	tmp_dir := os.join_path(os.temp_dir(), 'esv_sweep_${os.getpid()}')
	os.mkdir_all(tmp_dir) or {}
	mut cfg := config.RuntimeConfig{}
	cfg.server_tools_enabled = false
	cfg.memory_data_dir = tmp_dir
	cfg.guard_score_mode = 'shadow'
	cfg.image_guard_mode = 'note'
	return new_server_tool_context(cfg), tmp_dir
}

fn sweep_decode_any(raw string) json2.Any {
	return json2.decode[json2.Any](raw) or { panic('failed to decode JSON: ${raw} (${err})') }
}

fn sweep_parse_tool_schemas() ([]string, map[string][]string, map[string]map[string]string) {
	raw := image_agent_tool_schemas_json_ex(true, true)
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
	schemas := diffusion.canonical_image_op_schemas()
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
		op_j := jstr(spec.op)

		// 1. Empty params: {}
		empty_raw := sweep_decode_any('{"op":${op_j},"params":{}}')
		if item := parse_image_op_item(empty_raw, w, h) {
			res := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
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
		if _ := parse_image_op_item(bad_params_raw, w, h) {
			assert false, 'op ${spec.op} accepted wrong-type params="bad"'
		} else {
			assert err.msg().trim_space().len > 0, 'op ${spec.op} wrong-type params error was empty'
		}

		// 3. Oversized / negative edge numeric params.
		edge_json := '{"op":${op_j},"params":{"radius":-1,"strength":999,"amount":-999,"threshold":999,"opacity":-5}}'
		edge_raw := sweep_decode_any(edge_json)
		if edge_item := parse_image_op_item(edge_raw, w, h) {
			res := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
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
		if item_0 := parse_image_op_item(empty_raw, 0, 0) {
			res0 := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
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
		if item_1 := parse_image_op_item(empty_raw, 1, 1) {
			res1 := diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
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
			pk_j := jstr(pk)
			nested_raw := sweep_decode_any('{"op":${op_j},"params":{${pk_j}:0.5}}')
			top_raw := sweep_decode_any('{"op":${op_j},${pk_j}:0.5}')
			nested_item := parse_image_op_item(nested_raw, w, h) or {
				assert false, 'op ${spec.op} nested ${pk} failed to parse: ${err}'
				continue
			}
			top_item := parse_image_op_item(top_raw, w, h) or {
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
		}
	}
	assert server_count > 0, 'expected at least one server_exec op'
}

fn test_dynamic_sweep_all_client_only_image_ops() {
	schemas := diffusion.canonical_image_op_schemas()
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
		payload := '{"ops":[{"op":${jstr(spec.op)}}]}'

		det_out := execute_agent_tool_call_with_ctx(mut s, 'run_deterministic_ops', payload,
			0, 'sweep_det_${client_count}', mut ctx)
		assert !det_out.ok, 'client_only op ${spec.op} slipped through run_deterministic_ops'
		assert det_out.error_code.trim_space().len > 0, 'client_only op ${spec.op} det reject missing error_code'
		assert det_out.result_json.trim_space().len > 0, 'client_only op ${spec.op} det reject missing result_json'

		layer_out := execute_agent_tool_call_with_ctx(mut s, 'run_layer_ops', payload,
			0, 'sweep_layer_${client_count}', mut ctx)
		assert layer_out.ok, 'client_only op ${spec.op} rejected by run_layer_ops: ${layer_out.error_code} ${layer_out.result_json}'
		assert layer_out.ui_action_json.contains('"action":"run_layer_ops"'), 'client_only op ${spec.op} missing run_layer_ops ui_action_json: ${layer_out.ui_action_json}'
	}
	assert client_count > 0, 'expected at least one client_only op'
}

fn test_dynamic_sweep_all_agent_tools() {
	schema_names, required_by_tool, props_by_tool := sweep_parse_tool_schemas()
	for name in schema_names {
		assert name in image_agent_known_tool_names, 'schema tool ${name} missing from image_agent_known_tool_names'
	}
	for name in image_agent_known_tool_names {
		assert name in schema_names, 'registry tool ${name} missing from image_agent_tool_schemas_json_ex(true, true)'
	}

	mut ctx, tmp_dir := sweep_make_tool_ctx()
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	huge := 'x'.repeat(8192)
	huge_payload := '{"__unknown_extra_sweep_field__":${jstr(huge)}}'

	for tool_name in schema_names {
		mut s := sweep_make_session(16, 16)

		// 1. Invalid JSON must fail closed without panic.
		bad_out := execute_agent_tool_call_with_ctx(mut s, tool_name, '{not json', 0,
			'sweep_bad_${tool_name}', mut ctx)
		assert !bad_out.ok, 'tool ${tool_name} accepted invalid JSON'
		assert bad_out.error_code.trim_space().len > 0, 'tool ${tool_name} invalid JSON missing error_code'
		assert bad_out.result_json.trim_space().len > 0, 'tool ${tool_name} invalid JSON missing result_json'

		// 2. Empty object "{}" must fail closed for tools with required fields,
		//    and succeed cleanly with empty error_code for zero-required tools.
		empty_out := execute_agent_tool_call_with_ctx(mut s, tool_name, '{}', 0,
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
		huge_out := execute_agent_tool_call_with_ctx(mut s, tool_name, huge_payload, 0,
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
			wrong_payload := '{${jstr(pk)}:${wrong_val}}'
			wrong_out := execute_agent_tool_call_with_ctx(mut s, tool_name, wrong_payload, 0,
				'sweep_wt_${tool_name}_${pk}', mut ctx)
			assert wrong_out.result_json.trim_space().len > 0, 'tool ${tool_name}.${pk} wrong-type missing result_json'
			if !wrong_out.ok {
				assert wrong_out.error_code.trim_space().len > 0, 'tool ${tool_name}.${pk} wrong-type missing error_code'
			} else {
				assert wrong_out.error_code.trim_space().len == 0, 'tool ${tool_name}.${pk} wrong-type ok=true with non-empty error_code'
			}

			big_val := match ptype {
				'string' { jstr(huge) }
				'number', 'integer' { '999999999999' }
				'array' { '[${jstr(huge)}]' }
				else { jstr(huge) }
			}
			big_payload := '{${jstr(pk)}:${big_val}}'
			big_out := execute_agent_tool_call_with_ctx(mut s, tool_name, big_payload, 0,
				'sweep_big_${tool_name}_${pk}', mut ctx)
			assert big_out.result_json.trim_space().len > 0, 'tool ${tool_name}.${pk} oversized missing result_json'
			if !big_out.ok {
				assert big_out.error_code.trim_space().len > 0, 'tool ${tool_name}.${pk} oversized missing error_code'
			} else {
				assert big_out.error_code.trim_space().len == 0, 'tool ${tool_name}.${pk} oversized ok=true with non-empty error_code'
			}
		}
	}

	// 5. Unknown tool name must be rejected fail-closed with error_code == 'unknown_tool'.
	mut s_unk := sweep_make_session(16, 16)
	unk_out := execute_agent_tool_call_with_ctx(mut s_unk, '__nonexistent_sweep_tool__', '{}',
		0, 'sweep_unknown', mut ctx)
	assert !unk_out.ok, 'unknown tool succeeded'
	assert unk_out.error_code == 'unknown_tool', 'expected error_code=unknown_tool, got ${unk_out.error_code}'
	assert unk_out.result_json.trim_space().len > 0, 'unknown tool missing result_json'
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
	mut ctx := new_server_tool_context(cfg)
	ctx.web_cfg = WebToolsConfig{
		searxng_url: ''
	}
	mut s := sweep_make_session(16, 16)

	ws_out := execute_agent_tool_call_with_ctx(mut s, 'web_search', '{"query":"dynamic sweep"}',
		0, 'sweep_web_search_on', mut ctx)
	assert !ws_out.ok, 'web_search with empty searxng_url should fail closed'
	assert ws_out.error_code != 'web_tools_disabled', 'web_search should enter enabled path'
	assert ws_out.error_code.trim_space().len > 0, 'web_search missing error_code'
	assert ws_out.result_json.trim_space().len > 0, 'web_search missing result_json'

	for ssrf_url in [
		'http://127.0.0.1:1/',
		'http://169.254.169.254/latest/meta-data/',
	] {
		wf_out := execute_agent_tool_call_with_ctx(mut s, 'web_fetch',
			'{"url":${jstr(ssrf_url)}}', 0, 'sweep_ssrf', mut ctx)
		assert !wf_out.ok, 'web_fetch must deny SSRF target ${ssrf_url}'
		assert wf_out.error_code == 'ssrf_refused', 'expected ssrf_refused for ${ssrf_url}, got ${wf_out.error_code}'
		assert wf_out.result_json.trim_space().len > 0, 'web_fetch missing result_json for ${ssrf_url}'
	}
	wf_file := execute_agent_tool_call_with_ctx(mut s, 'web_fetch',
		'{"url":"file:///etc/passwd"}', 0, 'sweep_ssrf_file', mut ctx)
	assert !wf_file.ok, 'web_fetch must deny file:// scheme'
	assert wf_file.error_code == 'fetch_failed', 'expected fetch_failed for file:// scheme, got ${wf_file.error_code}'
	assert wf_file.result_json.trim_space().len > 0, 'web_fetch missing result_json for file:// scheme'
}
