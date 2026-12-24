// Fail-closed tool allowlist and executors for the Agentic Image Edit Session
// (/v1/image/agent/edit & /commit).
module server

import diffusion
import encoding.base64
import json2
import math

fn make_thumb_b64(rgba []u8, w int, h int) string {
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ''
	}
	mut tw := w
	mut th := h
	if tw > image_agent_max_thumb_dim || th > image_agent_max_thumb_dim {
		if tw >= th {
			th = int(math.max(1.0, math.round(f64(h) * f64(image_agent_max_thumb_dim) / f64(w))))
			tw = image_agent_max_thumb_dim
		} else {
			tw = int(math.max(1.0, math.round(f64(w) * f64(image_agent_max_thumb_dim) / f64(h))))
			th = image_agent_max_thumb_dim
		}
	}
	mut src := diffusion.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	resized := if tw != w || th != h {
		diffusion.resize_pixels_with_mode(&src, tw, th, .just_resize)
	} else {
		src
	}
	png := diffusion.encode_png(resized.pixels, resized.width, resized.height, resized.channels) or {
		return ''
	}
	return base64.encode(png)
}

fn (mut s ImageAgentSession) current_working_image() (string, []u8, int, int, string) {
	for i := s.staged.len - 1; i >= 0; i-- {
		st := s.staged[i]
		if !st.committed && st.kind == 'image' && st.png_b64.len > 0 {
			px := decode_bounded_image_b64(st.png_b64, 'agent_staged') or { break }
			rgba := to_rgba_u8(px) or { break }
			return st.png_b64, rgba, px.width, px.height, st.layer_id
		}
	}
	return s.base_image_b64, s.base_rgba, s.base_width, s.base_height, 'base'
}

fn (mut s ImageAgentSession) compact_staged_for_budget(incoming_bytes i64) {
	for s.staged.len >= image_agent_max_staged_layers_per_session
		|| s.staged_bytes + incoming_bytes > image_agent_max_staged_bytes_per_session {
		mut evict_idx, mut committed_n, mut first_c, mut last_u := -1, 0, -1, -1
		for i, st in s.staged {
			if st.committed {
				committed_n++
				if first_c < 0 { first_c = i }
			} else {
				last_u = i
			}
		}
		if first_c >= 0 && committed_n > 1 {
			evict_idx = first_c
		} else {
			for i, st in s.staged {
				if !st.committed && i != last_u {
					evict_idx = i
					break
				}
			}
			if evict_idx < 0 && first_c >= 0
				&& (s.staged.len >= image_agent_max_staged_layers_per_session
					|| s.staged[first_c].size_bytes > 0) {
				evict_idx = first_c
			}
		}
		if evict_idx < 0 { break }
		s.staged.delete(evict_idx)
		mut total := i64(0)
		for st in s.staged { total += st.size_bytes }
		s.staged_bytes = total
	}
}

fn (mut s ImageAgentSession) stage_layer(label string, kind string, rgba []u8, w int, h int, parent_id string) !ImageAgentStagedLayer {
	png := diffusion.encode_png(rgba, w, h, 4) or {
		return error('encode_png_failed')
	}
	png_b64 := base64.encode(png)
	sz := i64(png_b64.len)
	if sz > image_agent_max_staged_bytes_per_session {
		return error('staged_bytes_limit_reached')
	}
	s.compact_staged_for_budget(sz)
	if s.staged.len >= image_agent_max_staged_layers_per_session {
		return error('staged_layer_limit_reached')
	}
	if s.staged_bytes + sz > image_agent_max_staged_bytes_per_session {
		return error('staged_bytes_limit_reached')
	}
	_, prev_rgba, prev_w, prev_h, prev_id := s.current_working_image()
	diff_base, diff_base_status := compute_rgba_diff_info(rgba, w, h, s.base_rgba, s.base_width,
		s.base_height)
	mut diff_prev := -1.0
	mut diff_prev_status := 'no_previous_layer'
	if prev_id != 'base' {
		diff_prev, diff_prev_status = compute_rgba_diff_info(rgba, w, h, prev_rgba, prev_w, prev_h)
	}
	thumb := if kind == 'image' {
		make_agent_preview_b64(rgba, w, h)
	} else {
		make_thumb_b64(rgba, w, h)
	}
	s.staged_seq++
	lid := 'S${s.staged_seq}'
	clean_label := if label.trim_space().len > 0 {
		label.trim_space()
	} else {
		'${kind}_${lid}'
	}
	entry := ImageAgentStagedLayer{
		layer_id:         lid
		parent_id:        parent_id
		label:            clean_label
		kind:             kind
		png_b64:          png_b64
		thumb_b64:        thumb
		width:            w
		height:           h
		size_bytes:       sz
		diff_vs_base:     diff_base
		diff_base_status: diff_base_status
		diff_vs_prev:     diff_prev
		diff_prev_status: diff_prev_status
		prev_width:       prev_w
		prev_height:      prev_h
		committed:        false
	}
	s.staged << entry
	s.staged_bytes += sz
	return entry
}

struct ImageAgentToolOutcome {
	ok                    bool
	result_json           string
	staged_layer          ?ImageAgentStagedLayer
	preview_thumb_b64     string
	preview_layer_id      string
	preview_dims          string
	preview_ref_thumb_b64 string
	extra_visuals         []ImageAgentAttachment
	ui_action_json        string
	extra_ui_actions      []string
	error_code            string
	summary               string
	pause_for_user        bool
	ask_question          string
	ask_options           []string
	allow_free_text       bool = true
}

fn (mut s ImageAgentSession) clear_stale_masks_on_dim_change(new_w int, new_h int, prev_w int, prev_h int) {
	if prev_w > 0 && prev_h > 0 && (new_w != prev_w || new_h != prev_h) {
		s.selection_b64 = ''
		s.selection_coverage = 0.0
	}
	if s.base_width > 0 && s.base_height > 0 && (new_w != s.base_width || new_h != s.base_height) {
		s.mask_b64 = ''
	}
}

fn json_any_is_num(v json2.Any) bool {
	return v !is string && v !is bool && v !is json2.Null && v !is map[string]json2.Any && v !is []json2.Any
}

fn parse_unit_region_coord(args_map map[string]json2.Any, key string, fallback f64) !f64 {
	v := args_map[key] or { return fallback }
	if v is json2.Null { return fallback }
	if !json_any_is_num(v) { return error('non_numeric') }
	val := v.f64()
	if math.is_nan(val) || math.is_inf(val, 0) || val < 0.0 || val > 1.0 {
		return error('out_of_range')
	}
	return val
}

fn clamp_unit_f64(v f64, fallback f64) f64 {
	if math.is_nan(v) || math.is_inf(v, 0) {
		return fallback
	}
	if v < 0.0 {
		return 0.0
	}
	if v > 1.0 {
		return 1.0
	}
	return v
}

fn execute_agent_tool_call_with_ctx(mut s ImageAgentSession, tool_name string, args_json string, entry_epoch i64, req_id string, mut tool_ctx &ServerToolContext) ImageAgentToolOutcome {
	live_trace_record_hit('agent_tool', tool_name)
	coerced_args := coerce_agent_tool_args_json(args_json)
	args_map := if coerced_args.trim_space().len > 0 {
		decode_json_object(coerced_args) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_tool_args'
				result_json: '{"ok":false,"error_code":"invalid_tool_args"}'
				summary:     '${tool_name} invalid JSON args'
			}
		}
	} else {
		map[string]json2.Any{}
	}
	match tool_name {
		'list_assets' {
			snap := read_image_catalog_snapshot()
			res := '{"ok":true,"enabled":${snap.enabled},"active_model":${jstr(snap.active_model)},"active_arch":${jstr(snap.active_arch)},"models":${if snap.models_json.len > 0 {
				snap.models_json
			} else {
				'{"models":[]}'
			}},"controlnets":${if snap.controlnets_json.len > 0 {
				snap.controlnets_json
			} else {
				'{"controlnets":[]}'
			}},"loras":${if snap.loras_json.len > 0 {
				snap.loras_json
			} else {
				'{"loras":[]}'
			}},"preprocessors":${if snap.preprocessors_json.len > 0 {
				snap.preprocessors_json
			} else {
				'{"preprocessors":[]}'
			}}}'
			return ImageAgentToolOutcome{
				ok:          true
				result_json: res
				summary:     'Listed image studio assets'
			}
		}
		'inspect_layer_stack' {
			s.mu.@lock()
			mut rows := []string{cap: s.staged.len}
			for st in s.staged {
				rows << '{"layer_id":${jstr(st.layer_id)},"parent_id":${jstr(st.parent_id)},"label":${jstr(st.label)},"kind":${jstr(st.kind)},"width":${st.width},"height":${st.height},"committed":${st.committed}}'
			}
			studio_state := build_agent_studio_state_json(s)
			res := '{"ok":true,"base_width":${s.base_width},"base_height":${s.base_height},"has_mask":${s.mask_b64.len > 0},"has_selection":${s.selection_b64.len > 0},"active_model":${jstr(s.active_model)},"staged_layers":[${rows.join(',')}],"client_layers":${if s.client_layers_json.len > 0 {
				s.client_layers_json
			} else {
				'[]'
			}},"client_layers_summary":${jstr(s.client_layers_sum)},"studio_state":${studio_state}}'
			staged_len := s.staged.len
			s.mu.unlock()
			return ImageAgentToolOutcome{
				ok:          true
				result_json: res
				summary:     'Inspected ${staged_len} staged layers'
			}
		}
		'analyze_image_region' {
			target_id := json_opt_str(args_map, 'layer_id', '').trim_space()
			s.mu.@lock()
			_, rgba, w, h, lid := resolve_agent_source_layer_locked(mut s, target_id) or {
				avail_ids := agent_valid_layer_ids_json_locked(s)
				s.mu.unlock()
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'layer_not_found'
					result_json: '{"ok":false,"error_code":"layer_not_found","layer_id":${jstr(target_id)},"available_layer_ids":${avail_ids}}'
					summary:     'Layer not found: ${target_id}'
				}
			}
			s.mu.unlock()
			if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'no_image'
					result_json: '{"ok":false,"error_code":"no_image"}'
					summary:     'No image available to analyze'
				}
			}
			x1, y1, x2, y2 := parse_agent_analyze_region(args_map) or {
				detail := sanitize_agent_error_detail(err.msg(), 'invalid_region')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_region'
					result_json: '{"ok":false,"error_code":"invalid_region","detail":${jstr(detail)}}'
					summary:     detail
				}
			}
			px0 := int(math.floor(math.min(x1, x2) * f64(w)))
			py0 := int(math.floor(math.min(y1, y2) * f64(h)))
			px1 := int(math.min(f64(w), math.max(f64(px0 + 1), math.ceil(math.max(x1, x2) * f64(w)))))
			py1 := int(math.min(f64(h), math.max(f64(py0 + 1), math.ceil(math.max(y1, y2) * f64(h)))))
			mut sr, mut sg, mut sb, mut sl := 0.0, 0.0, 0.0, 0.0
			mut sl2 := 0.0
			mut mn := 255
			mut mx := 0
			mut cnt := 0
			for y := py0; y < py1; y++ {
				for x := px0; x < px1; x++ {
					idx := (y * w + x) * 4
					r := int(rgba[idx])
					g := int(rgba[idx + 1])
					b := int(rgba[idx + 2])
					l := f64(r * 77 + g * 150 + b * 29) / 256.0
					sr += f64(r)
					sg += f64(g)
					sb += f64(b)
					sl += l
					sl2 += l * l
					li := int(l)
					if li < mn {
						mn = li
					}
					if li > mx {
						mx = li
					}
					cnt++
				}
			}
			if cnt == 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'empty_region'
					result_json: '{"ok":false,"error_code":"empty_region"}'
					summary:     'Region had zero pixels'
				}
			}
			fc := f64(cnt)
			ml := sl / fc
			variance := math.max(0.0, (sl2 / fc) - (ml * ml))
			std_l := math.sqrt(variance)
			empty_reg := find_largest_empty_region_rgba(rgba, w, h)
			empty_reg_json := if empty_reg.found {
				'[${empty_reg.x0:.4f},${empty_reg.y0:.4f},${empty_reg.x1:.4f},${empty_reg.y1:.4f}]'
			} else {
				'null'
			}
			has_sample, sp_x, sp_y, sp_rad := parse_agent_sample_point(args_map) or {
				detail := sanitize_agent_error_detail(err.msg(), 'invalid_sample_point')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_sample_point'
					result_json: '{"ok":false,"error_code":"invalid_sample_point","detail":${jstr(detail)}}'
					summary:     detail
				}
			}
			sampled_kv := if has_sample {
				',"sampled_color":${sample_agent_image_color_json(rgba, w, h, sp_x, sp_y, sp_rad)}'
			} else {
				''
			}
			quality_audit_json := audit_agent_image_quality_json(rgba, w, h)
			s.mu.@lock()
			cur_layers := parse_client_layers_structs(s.client_layers_json)
			s.mu.unlock()
			fit_report := evaluate_agent_visual_fit(rgba, w, h, cur_layers, []PromptAssistRegion{})
			res := '{"ok":true,"layer_id":${jstr(lid)},"pixels":${cnt},"mean_r":${sr / fc:.2f},"mean_g":${sg / fc:.2f},"mean_b":${sb / fc:.2f},"mean_luma":${ml:.2f},"std_luma":${std_l:.2f},"min_luma":${mn},"max_luma":${mx},"empty_region":${empty_reg_json},"empty_region_area_pct":${empty_reg.area_pct:.2f}${sampled_kv},"quality_audit":${quality_audit_json},"fit_critic":${fit_report.to_json()}}'
			thumb := make_thumb_b64(rgba, w, h)
			return ImageAgentToolOutcome{
				ok:                true
				result_json:       res
				preview_thumb_b64: thumb
				preview_layer_id:  lid
				preview_dims:      '${w}x${h}'
				summary:           'Analyzed region (${px1 - px0}x${py1 - py0}) on ${lid}'
			}
		}
		'run_deterministic_ops' {
			return exec_agent_deterministic_ops(mut s, args_map, false)
		}
		'run_selection_mask' {
			return exec_agent_deterministic_ops(mut s, args_map, true)
		}
		'run_layer_ops' {
			ops_raw := args_map['ops'] or {
				return ImageAgentToolOutcome{ ok: false, error_code: 'missing_ops', result_json: '{"ok":false,"error_code":"missing_ops"}', summary: 'Missing ops array' }
			}
			if ops_raw !is []json2.Any {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_ops', result_json: '{"ok":false,"error_code":"invalid_ops"}', summary: 'ops must be an array' }
			}
			arr := ops_raw.as_array()
			if arr.len == 0 || arr.len > 32 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'ops_count_out_of_bounds', result_json: '{"ok":false,"error_code":"ops_count_out_of_bounds","max":32}', summary: 'ops count out of bounds (1..32)' }
			}
			valid_ops := canonical_agent_client_op_names()
			valid_enum := canonical_agent_client_op_enum_json()
			mut out_ops := []string{cap: arr.len}
			for i, item in arr {
				enc_op := validate_and_encode_agent_layer_op(item, valid_ops) or {
					raw_reason := err.msg()
					if raw_reason.starts_with('unknown_op:') {
						bad_op := raw_reason['unknown_op:'.len..]
						safe_op := sanitize_agent_error_detail(bad_op, 'empty')
						return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_layer_op', result_json: '{"ok":false,"error_code":"invalid_layer_op","index":${i},"op":${jstr(bad_op)},"valid_ops":${valid_enum}}', summary: 'Invalid layer op[${i}]: ${safe_op}' }
					}
					detail := sanitize_agent_error_detail(raw_reason, 'invalid_layer_op')
					return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_layer_op', result_json: '{"ok":false,"error_code":"invalid_layer_op","index":${i},"reason":${jstr(detail)},"valid_ops":${valid_enum}}', summary: 'Invalid layer op[${i}]: ${detail}' }
				}
				out_ops << enc_op
			}
			ui_payload := '{"action":"run_layer_ops","params":{"ops":[${out_ops.join(',')}]}}'
			s.mu.@lock()
			studio_state := build_agent_studio_state_json(s)
			s.mu.unlock()
			return ImageAgentToolOutcome{ ok: true, ui_action_json: ui_payload, result_json: '{"ok":true,"queued":${arr.len},"emitted":true,"note":"Client-only stack mutation queued; subsequent server edits in this turn still see the pre-run_layer_ops image, so run stack/text/svg ops after server pixel edits.","studio_state":${studio_state}}', summary: 'Queued ${arr.len} layer op(s)' }
		}
		'run_preprocessor_preview' {
			return exec_agent_preprocessor_preview(mut s, args_map, entry_epoch)
		}
		'run_diffusion_edit' {
			return exec_agent_diffusion_edit(mut s, args_map, entry_epoch)
		}
		'run_upscale_detail' {
			return exec_agent_upscale_detail(mut s, args_map)
		}
		'control_studio' {
			return exec_agent_control_studio(mut s, args_map)
		}
		'inspect_result' {
			return exec_agent_inspect_result(mut s, args_map)
		}
		'ask_user' {
			q := json_opt_str(args_map, 'question', '').trim_space()
			if q.len == 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'missing_question'
					result_json: '{"ok":false,"error_code":"missing_question"}'
					summary:     'ask_user missing question'
				}
			}
			mut opts := []string{}
			if ov := args_map['options'] {
				if ov is []json2.Any {
					for item in ov.as_array() {
						if opts.len >= 8 {
							break
						}
						if item is json2.Null {
							continue
						}
						txt := item.str().trim_space()
						if txt.len > 0 {
							opts << txt
						}
					}
				}
			}
			allow_ft := if v := args_map['allow_free_text'] {
				if v is bool { v } else { true }
			} else {
				true
			}
			return ImageAgentToolOutcome{
				ok:              true
				result_json:     '{"ok":true,"status":"waiting_user"}'
				summary:         'Asking user for clarification'
				pause_for_user:  true
				ask_question:    q
				ask_options:     opts
				allow_free_text: allow_ft
			}
		}
		'list_skills', 'read_skill', 'save_skill', 'delete_skill' {
			return exec_agent_skill_tool(mut s, tool_name, args_map)
		}
		'batch' {
			return exec_agent_batch_tool(mut s, args_map, entry_epoch, req_id, mut tool_ctx)
		}
		'web_search', 'web_fetch' {
			if voidptr(tool_ctx) == unsafe { nil } || !tool_ctx.enabled {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'web_tools_disabled'
					result_json: '{"ok":false,"error_code":"web_tools_disabled"}'
					summary:     'Web tools are disabled on this server'
				}
			}
			raw := execute_server_tool(mut tool_ctx, req_id, s.session_id, tool_name, args_json)
			mut ok := false
			mut err_code := ''
			mut summary := if tool_name == 'web_search' {
				'Completed web search'
			} else {
				'Fetched web page'
			}
			if parsed := decode_json_object(raw) {
				if sv := parsed['success'] {
					if sv is bool {
						ok = sv
					}
				}
				if !ok {
					if ec := parsed['error_code'] {
						if ec !is json2.Null {
							err_code = ec.str().trim_space()
						}
					}
					if err_code.len == 0 {
						err_code = 'web_tool_failed'
					}
					mut err_detail := err_code
					if ev := parsed['error'] {
						if ev !is json2.Null {
							raw_err := ev.str().trim_space()
							if raw_err.len > 0 {
								err_detail = sanitize_agent_error_detail(raw_err, err_code)
							}
						}
					}
					summary = if tool_name == 'web_search' {
						'Web search failed: ${err_detail}'
					} else {
						'Web fetch failed: ${err_detail}'
					}
				}
			} else {
				err_code = 'invalid_web_tool_response'
				summary = if tool_name == 'web_search' {
					'Web search failed: invalid_web_tool_response'
				} else {
					'Web fetch failed: invalid_web_tool_response'
				}
			}
			return ImageAgentToolOutcome{
				ok:          ok
				error_code:  err_code
				result_json: raw
				summary:     summary
			}
		}
		else {
			safe_tool := sanitize_agent_error_detail(tool_name, 'unknown')
			valid_tools := image_agent_known_tool_names.map(jstr(it)).join(',')
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'unknown_tool'
				result_json: '{"ok":false,"error_code":"unknown_tool","tool":${jstr(tool_name)},"valid_tools":[${valid_tools}]}'
				summary:     'Rejected unknown tool: ${safe_tool}'
			}
		}
	}
}

fn exec_agent_deterministic_ops(mut s ImageAgentSession, args_map map[string]json2.Any, sel_only bool) ImageAgentToolOutcome {
	s.mu.@lock()
	_, rgba, w, h, parent_id := s.current_working_image()
	sel_b64 := s.selection_b64
	active_mask_b64 := if s.selection_b64.len > 0 { s.selection_b64 } else { s.mask_b64 }
	s.mu.unlock()
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	ops_raw := args_map['ops'] or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'missing_ops'
			result_json: '{"ok":false,"error_code":"missing_ops"}'
			summary:     'Missing ops array'
		}
	}
	if ops_raw !is []json2.Any {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_ops'
			result_json: '{"ok":false,"error_code":"invalid_ops"}'
			summary:     'ops must be an array'
		}
	}
	arr := ops_raw.as_array()
	if arr.len == 0 || arr.len > image_ops_max_ops {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'ops_count_out_of_bounds'
			result_json: '{"ok":false,"error_code":"ops_count_out_of_bounds"}'
			summary:     'ops count out of bounds'
		}
	}
	mut ops := []diffusion.ImageOpItem{cap: arr.len}
	mut needs_subject := false
	mut has_sel_op := false
	for i, raw_item in arr {
		parsed := parse_image_op_item(raw_item, w, h) or {
			valid_enum := canonical_agent_op_enum_json(sel_only)
			reason := err.msg()
			repair := repair_agent_ops_on_scratch(arr, w, h)
			fix_kv := if repair.repaired { ',"repair_hint":${jstr(repair.diagnostic)}' } else { '' }
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_op'
				result_json: '{"ok":false,"error_code":"invalid_op","index":${i},"reason":${jstr(reason)}${fix_kv},"valid_ops":${valid_enum}}'
				summary:     'Invalid op[${i}]: ${reason}'
			}
		}
		op_low := parsed.op.to_lower()
		if op_low.starts_with('sel.') || op_low.starts_with('mask.') || op_low == 'comp.refine_mask' {
			has_sel_op = true
		}
		if sel_only && !op_low.starts_with('sel.') && !op_low.starts_with('mask.') {
			valid_enum := canonical_agent_op_enum_json(true)
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'non_selection_op'
				result_json: '{"ok":false,"error_code":"non_selection_op","index":${i},"op":${jstr(parsed.op)},"valid_ops":${valid_enum}}'
				summary:     'op[${i}] (${parsed.op}) is not a sel.*/mask.* op'
			}
		}
		if op_low == 'sel.subject' {
			needs_subject = true
		}
		ops << parsed
	}
	sel := if sel_b64.len > 0 {
		decode_selection_mask_b64(sel_b64, w, h) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'selection_mask_mismatch'
				result_json: '{"ok":false,"error_code":"selection_mask_mismatch","reason":${jstr(err.msg())}}'
				summary:     'Selection mask dimension mismatch'
			}
		}
	} else {
		[]u8{}
	}
	cache_eligible := !sel_only && !has_sel_op
	cache_key, cache_ids := build_alpha_equiv_ops_key(rgba, w, h, sel_b64, parent_id, args_map)
	mut cache_hit := false
	mut res := diffusion.ImageOpBatchResult{}
	if cache_eligible {
		s.mu.@lock()
		if ent, _ := s.op_cache.get(cache_key, cache_ids) {
			res = diffusion.ImageOpBatchResult{
				ok:            true
				rgba:          ent.result_rgba.clone()
				width:         ent.width
				height:        ent.height
				applied_count: ops.len
			}
			cache_hit = true
		}
		s.mu.unlock()
	}
	if !cache_hit {
		res = diffusion.execute_image_ops_batch(diffusion.ImageOpBatchRequest{
			rgba:       rgba
			width:      w
			height:     h
			selection:  sel
			ops:        ops
			subject_fn: if needs_subject { try_neural_subject_mask } else { unsafe { nil } }
		})
		if res.ok && cache_eligible {
			s.mu.@lock()
			s.op_cache.put(cache_key, res.rgba, res.width, res.height, 1)
			s.mu.unlock()
		}
	}
	args_sig := build_agent_op_args_sig(args_map, active_mask_b64)
	if !res.ok {
		err_op := sanitize_agent_error_detail(res.error_op, 'unknown')
		err_reason := sanitize_agent_error_detail(res.error_reason, 'op execution failed')
		idx_str := if res.error_op_index >= 0 { '[${res.error_op_index}]' } else { '' }
		mut warn_kv := ''
		if !sel_only {
			s.mu.@lock()
			rw := check_and_record_failed_op(mut s, 'run_deterministic_ops', args_sig, true)
			s.mu.unlock()
			if rw.len > 0 {
				warn_kv = ',"retry_warning":${jstr(rw)}'
			}
		}
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'ops_exec_failed'
			result_json: '{"ok":false,"error_code":"ops_exec_failed","index":${res.error_op_index},"op":${jstr(err_op)},"reason":${jstr(err_reason)}${warn_kv}}'
			summary:     'Op${idx_str} (${err_op}) failed: ${err_reason}'
		}
	}
	label := json_opt_str(args_map, 'label', if sel_only { 'Selection Mask' } else { 'Ops Edit' })
	if sel_only {
		if is_sel_clear_op_sequence(ops) {
			s.mu.@lock()
			s.selection_b64 = ''
			s.selection_coverage = 0.0
			s.canvas_epoch++
			state_id := s.canvas_state_id()
			studio_state := build_agent_studio_state_json(s)
			s.mu.unlock()
			return ImageAgentToolOutcome{
				ok:          true
				result_json: '{"ok":true,"state_id":${jstr(state_id)},"selection_active":false,"selection_coverage":0.0,"cleared":true,"applied_count":${res.applied_count},"studio_state":${studio_state}}'
				summary:     'Cleared selection mask (${res.applied_count} ops)'
			}
		}
		if !res.selection_active || res.selection_coverage <= 0.0 {
			return ImageAgentToolOutcome{ ok: false, error_code: 'empty_selection', result_json: '{"ok":false,"error_code":"empty_selection","selection_coverage":0}', summary: 'Selection matched 0 pixels' }
		}
		new_sel_b64 := encode_selection_mask_b64(res.selection, res.width, res.height) or {
			detail := sanitize_agent_error_detail(err.msg(), 'selection_encode_failed')
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'selection_encode_failed'
				result_json: '{"ok":false,"error_code":"selection_encode_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
				summary:     'Failed to encode selection mask: ${detail}'
			}
		}
		mut mask_rgba := []u8{len: res.width * res.height * 4}
		for i := 0; i < res.width * res.height; i++ {
			v := if i < res.selection.len { res.selection[i] } else { u8(0) }
			mask_rgba[i * 4] = v
			mask_rgba[i * 4 + 1] = v
			mask_rgba[i * 4 + 2] = v
			mask_rgba[i * 4 + 3] = 255
		}
		s.mu.@lock()
		s.selection_b64 = new_sel_b64
		s.selection_coverage = res.selection_coverage
		staged := s.stage_layer(label, 'mask', mask_rgba, res.width, res.height, parent_id) or {
			s.mu.unlock()
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  err.msg()
				result_json: '{"ok":false,"error_code":${jstr(err.msg())}}'
				summary:     'Failed to stage mask'
			}
		}
		studio_state := build_agent_studio_state_json(s)
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:           true
			staged_layer: staged
			result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"kind":"mask","selection_active":${res.selection_active},"selection_coverage":${res.selection_coverage:.6f},"applied_count":${res.applied_count},"next_step":"Selection mask staged; now apply the edit (e.g. run_diffusion_edit) unless only a mask was requested.","studio_state":${studio_state}}'
			summary:      'Staged mask ${staged.layer_id} (${res.applied_count} ops)'
		}
	}
	mask_rgba := decode_agent_mask_rgba(active_mask_b64, w, h)
	pdiff := if res.width == w && res.height == h {
		compute_agent_pixel_diff(rgba, res.rgba, mask_rgba, w, h)
	} else {
		AgentPixelDiffMetrics{}
	}
	s.mu.@lock()
	base_w := s.base_width
	base_h := s.base_height
	staged := s.stage_layer(label, 'image', res.rgba, res.width, res.height, parent_id) or {
		s.mu.unlock()
		detail := sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())},"detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Failed to stage layer: ${detail}'
		}
	}
	if !pdiff.is_noop {
		s.canvas_epoch++
		s.stale_tracker.mark_mutated(s.canvas_epoch)
		s.edits_since_inspect++
	}
	retry_warn := check_and_record_failed_op(mut s, 'run_deterministic_ops', args_sig, pdiff.is_noop)
	state_id := s.canvas_state_id()
	if res.width != w || res.height != h {
		s.clear_stale_masks_on_dim_change(res.width, res.height, w, h)
	} else if res.selection.len == res.width * res.height {
		s.selection_b64 = encode_selection_mask_b64(res.selection, res.width, res.height) or { s.selection_b64 }
		s.selection_coverage = res.selection_coverage
	} else if is_sel_clear_op_sequence(ops) {
		s.selection_b64 = ''
		s.selection_coverage = 0.0
	}
	studio_state := build_agent_studio_state_json(s)
	s.mu.unlock()
	diff_fields := format_staged_diff_fields_json(&staged, base_w, base_h)
	pdiff_fields := format_agent_pixel_diff_json(&pdiff)
	warn_kv := if retry_warn.len > 0 { ',"retry_warning":${jstr(retry_warn)}' } else { '' }
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"state_id":${jstr(state_id)},"staged_layer_id":${jstr(staged.layer_id)},"width":${staged.width},"height":${staged.height},"applied_count":${res.applied_count},${diff_fields},${pdiff_fields}${warn_kv},"studio_state":${studio_state}}'
		summary:      'Staged ${staged.layer_id} (${res.applied_count} ops)'
	}
}

fn exec_agent_preprocessor_preview(mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64) ImageAgentToolOutcome {
	s.mu.@lock()
	img_b64, _, _, _, parent_id := s.current_working_image()
	s.mu.unlock()
	if img_b64.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	pre_str := json_opt_str(args_map, 'preprocessor', '').trim_space().to_lower()
	if pre_str.len == 0 || pre_str == 'none' {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_preprocessor'
			result_json: '{"ok":false,"error_code":"invalid_preprocessor","detail":"preprocessor must not be empty or none","reason":"preprocessor must not be empty or none"}'
			summary:     'Invalid preprocessor: must not be empty or none'
		}
	}
	kind := diffusion.parse_preprocessor_kind(pre_str) or {
		detail := sanitize_agent_error_detail(err.msg(), 'invalid_preprocessor')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_preprocessor'
			result_json: '{"ok":false,"error_code":"invalid_preprocessor","detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Invalid preprocessor: ${detail}'
		}
	}
	if kind == .none {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_preprocessor'
			result_json: '{"ok":false,"error_code":"invalid_preprocessor","detail":"preprocessor none is not supported","reason":"preprocessor none is not supported"}'
			summary:     'Invalid preprocessor: none'
		}
	}
	defaults_pp := diffusion.PreprocParams{}
	mut low_thresh := defaults_pp.low_thresh
	mut high_thresh := defaults_pp.high_thresh
	if v := args_map['low_thresh'] {
		if v !is json2.Null {
			lt := v.f64()
			if !json_any_is_num(v) || math.is_nan(lt) || math.is_inf(lt, 0) || lt < 0.0 || lt > 1.0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_threshold'
					result_json: '{"ok":false,"error_code":"invalid_threshold","detail":"low_thresh must be a finite number in [0, 1]","reason":"low_thresh must be a finite number in [0, 1]"}'
					summary:     'Invalid low_thresh: must be a finite number in [0, 1]'
				}
			}
			low_thresh = f32(lt)
		}
	}
	if v := args_map['high_thresh'] {
		if v !is json2.Null {
			ht := v.f64()
			if !json_any_is_num(v) || math.is_nan(ht) || math.is_inf(ht, 0) || ht < 0.0 || ht > 1.0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_threshold'
					result_json: '{"ok":false,"error_code":"invalid_threshold","detail":"high_thresh must be a finite number in [0, 1]","reason":"high_thresh must be a finite number in [0, 1]"}'
					summary:     'Invalid high_thresh: must be a finite number in [0, 1]'
				}
			}
			high_thresh = f32(ht)
		}
	}
	if low_thresh > high_thresh {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_threshold'
			result_json: '{"ok":false,"error_code":"invalid_threshold","detail":"low_thresh must be <= high_thresh","reason":"low_thresh must be <= high_thresh"}'
			summary:     'Invalid threshold range: low_thresh must be <= high_thresh'
		}
	}
	params := diffusion.PreprocParams{
		invert:        if v := args_map['invert'] { v.bool() } else { false }
		dilate_radius: if v := args_map['dilate_radius'] {
			if json_any_is_num(v) && v.int() >= 0 { v.int() } else { defaults_pp.dilate_radius }
		} else {
			defaults_pp.dilate_radius
		}
		threshold:     if v := args_map['threshold'] {
			if json_any_is_num(v) && v.int() >= 0 && v.int() <= 255 {
				u8(v.int())
			} else {
				defaults_pp.threshold
			}
		} else {
			defaults_pp.threshold
		}
		low_thresh:    low_thresh
		high_thresh:   high_thresh
		gain:          if v := args_map['gain'] {
			if json_any_is_num(v) && !math.is_nan(v.f64()) && !math.is_inf(v.f64(), 0) && v.f64() > 0.0 {
				f32(v.f64())
			} else {
				defaults_pp.gain
			}
		} else {
			defaults_pp.gain
		}
		blur_radius:   if v := args_map['blur_radius'] {
			if json_any_is_num(v) && v.int() >= 0 { v.int() } else { defaults_pp.blur_radius }
		} else {
			defaults_pp.blur_radius
		}
	}
	mut st := unsafe { global_image_state }
	st.mu.@lock()
	if get_image_interrupt_epoch() != entry_epoch {
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'cancelled'
			result_json: '{"ok":false,"error_code":"cancelled"}'
			summary:     'Cancelled before preprocess'
		}
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'image_engine_unavailable'
			result_json: '{"ok":false,"error_code":"image_engine_unavailable"}'
			summary:     'Image engine unavailable'
		}
	}
	enc := st.engine.preprocess_image(img_b64, kind, params) or {
		detail := sanitize_agent_error_detail(err.msg(), 'preprocess_failed')
		update_image_health_snapshot_locked(st)
		st.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'preprocess_failed'
			result_json: '{"ok":false,"error_code":"preprocess_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Preprocessor failed: ${detail}'
		}
	}
	update_image_health_snapshot_locked(st)
	st.mu.unlock()
	dec := diffusion.decode_image(enc.data) or {
		detail := sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Decode preview failed: ${detail}'
		}
	}
	rgba := to_rgba_u8(dec) or {
		detail := sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Convert preview RGBA failed: ${detail}'
		}
	}
	label := json_opt_str(args_map, 'label', 'Preview: ${pre_str}')
	s.mu.@lock()
	staged := s.stage_layer(label, 'preview', rgba, dec.width, dec.height, parent_id) or {
		s.mu.unlock()
		detail := sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())},"detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Failed to stage preview: ${detail}'
		}
	}
	s.mu.unlock()
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"staged_layer_id":${jstr(staged.layer_id)},"kind":"preview","preprocessor":${jstr(pre_str)},"width":${staged.width},"height":${staged.height},"next_step":"Preview staged; continue with the requested edit unless only a preview was requested."}'
		summary:      'Staged ${pre_str} preview ${staged.layer_id}'
	}
}

fn sanitize_agent_error_detail(raw string, fallback string) string {
	tr := raw.trim_space()
	if tr.len == 0 {
		return fallback
	}
	low := tr.to_lower()
	if low.contains('data:image') || low.contains('base64,') {
		return fallback
	}
	mut out := []u8{cap: if tr.len < 240 { tr.len } else { 240 }}
	for b in tr.bytes() {
		if out.len >= 240 {
			break
		}
		if b >= 0x20 && b != 0x7f {
			out << b
		} else {
			out << ` `
		}
	}
	cleaned := out.bytestr().trim_space()
	return if cleaned.len > 0 { cleaned } else { fallback }
}

fn exec_agent_diffusion_edit(mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64) ImageAgentToolOutcome {
	source_layer_id := json_opt_str(args_map, 'source_layer_id', '').trim_space()
	ignore_selection := if v := args_map['ignore_selection'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	s.mu.@lock()
	if agent_grounding_required(s) {
		blocked := agent_grounding_block_outcome(s)
		s.mu.unlock()
		return blocked
	}
	img_b64, pre_rgba, w, h, parent_id := resolve_agent_source_layer_locked(mut s, source_layer_id) or {
		avail_ids := agent_valid_layer_ids_json_locked(s)
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'layer_not_found'
			result_json: '{"ok":false,"error_code":"layer_not_found","source_layer_id":${jstr(source_layer_id)},"available_layer_ids":${avail_ids}}'
			summary:     'Source layer not found: ${source_layer_id}'
		}
	}
	active_model := s.active_model
	orig_img_b64 := if s.original_image_b64.len > 0 { s.original_image_b64 } else { s.base_image_b64 }
	client_cns_json := s.client_controlnets_json
	chosen_mask := if ignore_selection {
		''
	} else if s.selection_b64.len > 0 {
		s.selection_b64
	} else {
		s.mask_b64
	}
	s.mu.unlock()
	is_t2i := img_b64.len == 0
	if !is_t2i && chosen_mask.len > 0 {
		_ = decode_selection_mask_b64(chosen_mask, w, h) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'mask_dimension_mismatch'
				result_json: '{"ok":false,"error_code":"mask_dimension_mismatch","reason":${jstr(err.msg())}}'
				summary:     'Mask dimensions do not match working image'
			}
		}
	}
	prompt := json_opt_str(args_map, 'prompt', '').trim_space()
	if prompt.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'missing_prompt'
			result_json: '{"ok":false,"error_code":"missing_prompt"}'
			summary:     'Diffusion edit missing prompt'
		}
	}
	mut req_w, mut req_h, mut dim_clamped := w, h, false
	if v := args_map['width'] {
		if v !is json2.Null {
			wv := v.f64()
			if !json_any_is_num(v) || math.is_nan(wv) || math.is_inf(wv, 0) || wv <= 0.0
				|| wv > f64(max_i32) || int(wv) <= 0 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_dimensions', result_json: '{"ok":false,"error_code":"invalid_dimensions","field":"width"}', summary: 'Diffusion edit received invalid width' }
			}
			req_w = int(wv)
			if req_w < 64 {
				req_w = 64
				dim_clamped = true
			}
		}
	}
	if v := args_map['height'] {
		if v !is json2.Null {
			hv := v.f64()
			if !json_any_is_num(v) || math.is_nan(hv) || math.is_inf(hv, 0) || hv <= 0.0
				|| hv > f64(max_i32) || int(hv) <= 0 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_dimensions', result_json: '{"ok":false,"error_code":"invalid_dimensions","field":"height"}', summary: 'Diffusion edit received invalid height' }
			}
			req_h = int(hv)
			if req_h < 64 {
				req_h = 64
				dim_clamped = true
			}
		}
	}
	studio_ov := get_agent_studio_overrides(s.session_id)
	has_req_loras := if lv := args_map['loras'] { lv !is json2.Null } else { false }
	req_loras := if has_req_loras {
		parse_agent_diffusion_loras(args_map) or {
			detail := sanitize_agent_error_detail(err.msg(), 'invalid_loras')
			return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_loras', result_json: '{"ok":false,"error_code":"invalid_loras","reason":${jstr(detail)}}', summary: 'Invalid loras argument' }
		}
	} else {
		studio_ov.loras
	}
	requested_model := json_opt_str(args_map, 'model', '').trim_space()
	mut st := unsafe { global_image_state }
	st.mu.@lock()
	if get_image_interrupt_epoch() != entry_epoch {
		st.mu.unlock()
		return ImageAgentToolOutcome{ ok: false, error_code: 'cancelled', result_json: '{"ok":false,"error_code":"cancelled"}', summary: 'Cancelled before diffusion edit' }
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return ImageAgentToolOutcome{ ok: false, error_code: 'image_engine_unavailable', result_json: '{"ok":false,"error_code":"image_engine_unavailable"}', summary: 'Image engine unavailable' }
	}
	prev_loaded_model := st.engine.health_summary().active_model.trim_space()
	model_name, resolved_arch := resolve_agent_diffusion_model(requested_model, active_model, st.engine) or {
		hs := st.engine.health_summary()
		loaded_model := hs.active_model.trim_space()
		avail_models_json := '[${st.engine.list_models().map(jstr(it.name)).join(',')}]'
		bad_model := if requested_model.len > 0 { requested_model } else { active_model }
		detail := sanitize_agent_error_detail(err.msg(), 'model_not_loaded')
		st.mu.unlock()
		return ImageAgentToolOutcome{ ok: false, error_code: 'model_not_loaded', result_json: '{"ok":false,"error_code":"model_not_loaded","requested_model":${jstr(bad_model)},"loaded_model":${jstr(loaded_model)},"available_models":${avail_models_json},"detail":${jstr(detail)},"reason":${jstr(detail)}}', summary: 'Diffusion edit failed (model_not_loaded): ${detail}' }
	}
	arch_hint := if resolved_arch.len > 0 { resolved_arch } else { lookup_image_model_arch(model_name) }
	defs := recommended_image_defaults(model_name, arch_hint)
	extra := parse_agent_diffusion_extra_opts(args_map, &defs) or {
		detail := sanitize_agent_error_detail(err.msg(), 'invalid_diffusion_params')
		st.mu.unlock()
		return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_diffusion_params', result_json: '{"ok":false,"error_code":"invalid_diffusion_params","reason":${jstr(detail)}}', summary: 'Invalid diffusion params: ${detail}' }
	}
	raw_w := if is_t2i && req_w <= 0 { defs.native_base_px } else { req_w }
	raw_h := if is_t2i && req_h <= 0 { defs.native_base_px } else { req_h }
	edit_w, edit_h := resolve_agent_edit_dims_capped(raw_w, raw_h, arch_hint, defs.max_recommended_px)
	steps, cfg_sc, mut params_clamped := resolve_agent_edit_steps_cfg(args_map, &defs)
	if dim_clamped || extra.params_clamped {
		params_clamped = true
	}
	mut strength := f32(0.70)
	if v := args_map['strength'] {
		if v !is json2.Null {
			sv := f32(v.f64())
			if json_any_is_num(v) && !math.is_nan(f64(sv)) && !math.is_inf(f64(sv), 0) && sv > 0.0 && sv <= 1.0 {
				strength = sv
			} else {
				params_clamped = true
			}
		}
	}
	seed := json_opt_i64(args_map, 'seed', i64(-1))
	neg := json_opt_str(args_map, 'negative_prompt', '')
	mut cn_src_b64 := img_b64
	if cn_src_b64.trim_space().len == 0 && w > 0 && h > 0 && pre_rgba.len >= w * h * 4 {
		if png_bytes := diffusion.encode_png(pre_rgba, w, h, 4) { cn_src_b64 = base64.encode(png_bytes) }
	}
	req_cns := resolve_agent_diffusion_controlnets(args_map, studio_ov, client_cns_json, cn_src_b64, orig_img_b64) or {
		detail := sanitize_agent_error_detail(err.msg(), 'invalid_diffusion_params')
		st.mu.unlock()
		return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_diffusion_params', result_json: '{"ok":false,"error_code":"invalid_diffusion_params","reason":${jstr(detail)}}', summary: 'Invalid controlnet params: ${detail}' }
	}
	base_req := diffusion.ImageGenRequest{
		model:           model_name
		prompt:          prompt
		negative_prompt: neg
		n:               1
		width:           edit_w
		height:          edit_h
		steps:           steps
		cfg_scale:       cfg_sc
		sampler:         extra.sampler
		scheduler:       extra.scheduler
		clip_skip:       extra.clip_skip
		nag_scale:       extra.nag_scale
		seed:            seed
		output_format:   .png
		loras:           req_loras
		controlnets:     req_cns
	}
	args_sig := build_agent_op_args_sig(args_map, chosen_mask)
	timeout_ms := get_image_gen_timeout_ms()
	begin_image_gen_watchdog(timeout_ms)
	res := (if is_t2i {
		st.engine.generate(base_req)
	} else {
		st.engine.edit(diffusion.ImageEditRequest{
			base:             base_req
			image_b64:        img_b64
			mask_b64:         chosen_mask
			strength:         strength
			mask_feather:     extra.mask_feather
			invert_mask:      extra.invert_mask
			inpaint_fill:     extra.inpaint_fill
			inpaint_full_res: extra.inpaint_full_res
		})
	}) or {
		raw_err := err.msg()
		timed_out, cancelled := end_image_gen_watchdog(true, raw_err)
		update_image_health_snapshot_locked(st)
		st.mu.unlock()
		code := if timed_out {
			'image_generation_timeout'
		} else if cancelled {
			'image_generation_cancelled'
		} else {
			'image_edit_failed'
		}
		detail := sanitize_agent_error_detail(raw_err, code)
		s.mu.@lock()
		rw := check_and_record_failed_op(mut s, 'run_diffusion_edit', args_sig, true)
		s.mu.unlock()
		warn_kv := if rw.len > 0 { ',"retry_warning":${jstr(rw)}' } else { '' }
		return ImageAgentToolOutcome{ ok: false, error_code: code, result_json: '{"ok":false,"error_code":${jstr(code)},"detail":${jstr(detail)},"reason":${jstr(detail)}${warn_kv}}', summary: 'Diffusion edit failed (${code}): ${detail}' }
	}
	timed_out, _ := end_image_gen_watchdog(false, '')
	if model_name != prev_loaded_model
		|| st.engine.health_summary().active_model.trim_space() != prev_loaded_model {
		update_image_catalog_snapshot_locked(st)
	} else {
		update_image_health_snapshot_locked(st)
	}
	st.mu.unlock()
	if timed_out || res.images.len == 0 {
		code := if timed_out { 'image_generation_timeout' } else { 'empty_image_result' }
		s.mu.@lock()
		rw := check_and_record_failed_op(mut s, 'run_diffusion_edit', args_sig, true)
		s.mu.unlock()
		warn_kv := if rw.len > 0 { ',"retry_warning":${jstr(rw)}' } else { '' }
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  code
			result_json: '{"ok":false,"error_code":${jstr(code)}${warn_kv}}'
			summary:     'Diffusion edit returned no output'
		}
	}
	dec := diffusion.decode_image(res.images[0].data) or {
		detail := sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Failed to decode diffusion output: ${detail}'
		}
	}
	rgba := to_rgba_u8(dec) or {
		detail := sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Failed to convert diffusion output: ${detail}'
		}
	}
	label := json_opt_str(args_map, 'label', 'Diffusion Edit')
	mask_rgba := decode_agent_mask_rgba(chosen_mask, w, h)
	pdiff := if !is_t2i && dec.width == w && dec.height == h {
		compute_agent_pixel_diff(pre_rgba, rgba, mask_rgba, w, h)
	} else {
		AgentPixelDiffMetrics{}
	}
	s.mu.@lock()
	if model_name.len > 0 && s.active_model != model_name {
		s.active_model = model_name
	}
	base_w := s.base_width
	base_h := s.base_height
	staged := s.stage_layer(label, 'image', rgba, dec.width, dec.height, parent_id) or {
		s.mu.unlock()
		detail := sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())},"detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Failed to stage diffusion output: ${detail}'
		}
	}
	if !pdiff.is_noop {
		s.canvas_epoch++
		s.stale_tracker.mark_mutated(s.canvas_epoch)
		s.edits_since_inspect++
	}
	retry_warn := check_and_record_failed_op(mut s, 'run_diffusion_edit', args_sig, pdiff.is_noop)
	state_id := s.canvas_state_id()
	s.diffusion_calls++
	diff_calls_used := s.diffusion_calls
	s.clear_stale_masks_on_dim_change(dec.width, dec.height, w, h)
	studio_state := build_agent_studio_state_json(s)
	s.mu.unlock()
	diff_fields := format_staged_diff_fields_json(&staged, base_w, base_h)
	pdiff_fields := format_agent_pixel_diff_json(&pdiff)
	warn_kv := if retry_warn.len > 0 { ',"retry_warning":${jstr(retry_warn)}' } else { '' }
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"state_id":${jstr(state_id)},"staged_layer_id":${jstr(staged.layer_id)},"source_layer_id":${jstr(parent_id)},"width":${staged.width},"height":${staged.height},"seed":${res.seed},"steps":${steps},"cfg_scale":${cfg_sc:.2f},"is_distilled":${defs.is_distilled},"params_clamped":${params_clamped},"diffusion_calls_used":${diff_calls_used},${diff_fields},${pdiff_fields}${warn_kv},"studio_state":${studio_state}}'
		summary:      'Staged diffusion edit ${staged.layer_id}'
	}
}

fn exec_agent_upscale_detail(mut s ImageAgentSession, args_map map[string]json2.Any) ImageAgentToolOutcome {
	s.mu.@lock()
	_, rgba, w, h, parent_id := s.current_working_image()
	active_mask_b64 := if s.selection_b64.len > 0 { s.selection_b64 } else { s.mask_b64 }
	s.mu.unlock()
	if w <= 0 || h <= 0 || rgba.len < w * h * 4 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'no_image'
			result_json: '{"ok":false,"error_code":"no_image"}'
			summary:     'No image available'
		}
	}
	scale := if v := args_map['scale'] {
		if v is json2.Null {
			f32(1.5)
		} else if !json_any_is_num(v) {
			f32(-1.0)
		} else {
			f32(v.f64())
		}
	} else {
		f32(1.5)
	}
	if math.is_nan(f64(scale)) || math.is_inf(f64(scale), 0) || scale <= 0.0 || scale > 4.0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_scale'
			result_json: '{"ok":false,"error_code":"invalid_scale"}'
			summary:     'Invalid upscale scale'
		}
	}
	dst_w := int(math.round(f64(w) * f64(scale)))
	dst_h := int(math.round(f64(h) * f64(scale)))
	if dst_w <= 0 || dst_h <= 0 || dst_w > max_postproc_api_dim || dst_h > max_postproc_api_dim
		|| i64(dst_w) * i64(dst_h) > max_postproc_api_pixels {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'target_dims_out_of_bounds'
			result_json: '{"ok":false,"error_code":"target_dims_out_of_bounds"}'
			summary:     'Upscale target dims out of bounds'
		}
	}
	raw_resampler := json_opt_str(args_map, 'resampler', 'lanczos3').trim_space().to_lower()
	resampler := if raw_resampler.len == 0 { 'lanczos3' } else { raw_resampler }
	if resampler != 'lanczos3' && resampler != 'bicubic' {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_resampler'
			result_json: '{"ok":false,"error_code":"invalid_resampler"}'
			summary:     'Unsupported resampler'
		}
	}
	mut grain_seed := u64(42)
	if gs := args_map['grain_seed'] {
		if gs !is json2.Null {
			if !json_any_is_num(gs) || gs.i64() < 0 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_grain_seed', result_json: '{"ok":false,"error_code":"invalid_grain_seed"}', summary: 'Invalid grain_seed' }
			}
			grain_seed = u64(gs.i64())
		}
	}
	mut cur := diffusion.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	if dst_w != w || dst_h != h {
		cur = if resampler == 'bicubic' {
			diffusion.resize_bicubic(&cur, dst_w, dst_h) or {
				detail := sanitize_agent_error_detail(err.msg(), 'resize_failed')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'resize_failed'
					result_json: '{"ok":false,"error_code":"resize_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
					summary:     'Upscale resize failed: ${detail}'
				}
			}
		} else {
			diffusion.resize_lanczos3(&cur, dst_w, dst_h) or {
				detail := sanitize_agent_error_detail(err.msg(), 'resize_failed')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'resize_failed'
					result_json: '{"ok":false,"error_code":"resize_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
					summary:     'Upscale resize failed: ${detail}'
				}
			}
		}
	}
	if auto_lv := args_map['auto_levels'] {
		if auto_lv.bool() {
			cur = diffusion.apply_auto_levels(&cur) or {
				detail := sanitize_agent_error_detail(err.msg(), 'auto_levels_failed')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'auto_levels_failed'
					result_json: '{"ok":false,"error_code":"auto_levels_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}'
					summary:     'Auto levels failed: ${detail}'
				}
			}
		}
	}
	if sh := args_map['sharpen_amount'] {
		if sh !is json2.Null {
			amt := if json_any_is_num(sh) { f32(sh.f64()) } else { f32(-1.0) }
			if math.is_nan(f64(amt)) || math.is_inf(f64(amt), 0) || amt < 0.0 || amt > 4.0 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_sharpen_amount', result_json: '{"ok":false,"error_code":"invalid_sharpen_amount"}', summary: 'Invalid sharpen_amount' }
			}
			if amt > 0.0 {
				cur = diffusion.apply_unsharp_mask(&cur, amt, 1, 0) or {
					detail := sanitize_agent_error_detail(err.msg(), 'sharpen_failed')
					return ImageAgentToolOutcome{ ok: false, error_code: 'sharpen_failed', result_json: '{"ok":false,"error_code":"sharpen_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}', summary: 'Unsharp mask failed: ${detail}' }
				}
			}
		}
	}
	if ca := args_map['cas_amount'] {
		if ca !is json2.Null {
			amt := if json_any_is_num(ca) { f32(ca.f64()) } else { f32(-1.0) }
			if math.is_nan(f64(amt)) || math.is_inf(f64(amt), 0) || amt < 0.0 || amt > 1.0 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_cas_amount', result_json: '{"ok":false,"error_code":"invalid_cas_amount"}', summary: 'Invalid cas_amount' }
			}
			if amt > 0.0 {
				cur = diffusion.apply_cas_sharpen(&cur, amt) or {
					detail := sanitize_agent_error_detail(err.msg(), 'cas_sharpen_failed')
					return ImageAgentToolOutcome{ ok: false, error_code: 'cas_sharpen_failed', result_json: '{"ok":false,"error_code":"cas_sharpen_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}', summary: 'CAS sharpen failed: ${detail}' }
				}
			}
		}
	}
	if gi := args_map['grain_intensity'] {
		if gi !is json2.Null {
			intensity := if json_any_is_num(gi) { f32(gi.f64()) } else { f32(-1.0) }
			if math.is_nan(f64(intensity)) || math.is_inf(f64(intensity), 0) || intensity < 0.0 || intensity > 1.0 {
				return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_grain_intensity', result_json: '{"ok":false,"error_code":"invalid_grain_intensity"}', summary: 'Invalid grain_intensity' }
			}
			if intensity > 0.0 {
				mut sat_mix := f32(0.5)
				if sm := args_map['grain_saturation_mix'] {
					if sm !is json2.Null {
						sv := if json_any_is_num(sm) { f32(sm.f64()) } else { f32(-1.0) }
						if math.is_nan(f64(sv)) || math.is_inf(f64(sv), 0) || sv < 0.0 || sv > 1.0 {
							return ImageAgentToolOutcome{ ok: false, error_code: 'invalid_grain_saturation_mix', result_json: '{"ok":false,"error_code":"invalid_grain_saturation_mix"}', summary: 'Invalid grain_saturation_mix' }
						}
						sat_mix = sv
					}
				}
				cur = diffusion.apply_film_grain(&cur, intensity, sat_mix, grain_seed) or {
					detail := sanitize_agent_error_detail(err.msg(), 'film_grain_failed')
					return ImageAgentToolOutcome{ ok: false, error_code: 'film_grain_failed', result_json: '{"ok":false,"error_code":"film_grain_failed","detail":${jstr(detail)},"reason":${jstr(detail)}}', summary: 'Film grain failed: ${detail}' }
				}
			}
		}
	}
	label := json_opt_str(args_map, 'label', 'Upscale ${dst_w}x${dst_h}')
	mask_rgba := decode_agent_mask_rgba(active_mask_b64, w, h)
	pdiff := if cur.width == w && cur.height == h {
		compute_agent_pixel_diff(rgba, cur.pixels, mask_rgba, w, h)
	} else {
		AgentPixelDiffMetrics{}
	}
	s.mu.@lock()
	staged := s.stage_layer(label, 'image', cur.pixels, cur.width, cur.height, parent_id) or {
		s.mu.unlock()
		detail := sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${jstr(err.msg())},"detail":${jstr(detail)},"reason":${jstr(detail)}}'
			summary:     'Failed to stage upscale: ${detail}'
		}
	}
	if !pdiff.is_noop || cur.width != w || cur.height != h {
		s.canvas_epoch++
		s.stale_tracker.mark_mutated(s.canvas_epoch)
		s.edits_since_inspect++
	}
	state_id := s.canvas_state_id()
	s.clear_stale_masks_on_dim_change(cur.width, cur.height, w, h)
	studio_state := build_agent_studio_state_json(s)
	s.mu.unlock()
	pdiff_fields := format_agent_pixel_diff_json(&pdiff)
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"state_id":${jstr(state_id)},"staged_layer_id":${jstr(staged.layer_id)},"width":${staged.width},"height":${staged.height},${pdiff_fields},"studio_state":${studio_state}}'
		summary:      'Staged upscale ${staged.layer_id} (${staged.width}x${staged.height})'
	}
}
