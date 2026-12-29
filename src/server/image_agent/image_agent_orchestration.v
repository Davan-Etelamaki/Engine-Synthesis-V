// Route-coupled orchestration functions moved up from server.image_agent.critic
// so server.image_agent imports critic strictly one-way with zero cycles.
module image_agent

import diffusion.imaging
import encoding.base64
import json2
import math
import server.image_agent.critic
import server.infra
import server.prompt_assist
import server.web_tools
import server.wire
import sync

// Creates an isolated per-worker read-only snapshot of ImageAgentSession with
// zero shared mutable maps or buffers so concurrent read workers never race on `s`.
fn snapshot_agent_session_for_read_worker(s &ImageAgentSession) ImageAgentSession {
	return ImageAgentSession{
		session_id:             s.session_id
		status:                 s.status
		active_model:           s.active_model
		original_image_b64:     s.original_image_b64
		original_thumb_b64:     s.original_thumb_b64
		base_image_b64:         s.base_image_b64
		base_thumb_b64:         s.base_thumb_b64
		base_width:             s.base_width
		base_height:            s.base_height
		base_rgba:              s.base_rgba.clone()
		mask_b64:               s.mask_b64
		selection_b64:          s.selection_b64
		selection_coverage:     s.selection_coverage
		client_layers_sum:      s.client_layers_sum
		client_layers_json:     s.client_layers_json
		client_skills_json:     s.client_skills_json
		client_undo_depth:       s.client_undo_depth
		client_redo_depth:       s.client_redo_depth
		client_active_layer_id:  s.client_active_layer_id
		client_loras_json:       s.client_loras_json
		client_controlnets_json: s.client_controlnets_json
		client_snapshot_names:   s.client_snapshot_names.clone()
		original_goal:          s.original_goal
		staged:                 s.staged.clone()
		staged_seq:             s.staged_seq
		staged_bytes:           s.staged_bytes
		canvas_epoch:           s.canvas_epoch
		stale_tracker:          s.stale_tracker
	}
}

pub fn execute_agent_read_wave_parallel_with_state(mut irh ImageAgentRouteState, mut s ImageAgentSession, calls []ImageAgentToolCall, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) []ImageAgentToolOutcome {
	if calls.len <= 1 {
		if calls.len == 0 {
			return []ImageAgentToolOutcome{}
		}
		coerced := critic.coerce_agent_tool_args_json(calls[0].arguments)
		return [
			execute_agent_tool_call_with_state(mut irh, mut s, calls[0].name, coerced, entry_epoch,
				req_id, mut tool_ctx),
		]
	}
	s.mu.@lock()
	base_snap := snapshot_agent_session_for_read_worker(s)
	s.mu.unlock()
	mut results := []ImageAgentToolOutcome{len: calls.len}
	mut worker_thumbs := []string{len: calls.len}
	mut worker_sessions := []ImageAgentSession{len: calls.len}
	for i := 0; i < calls.len; i++ {
		worker_sessions[i] = snapshot_agent_session_for_read_worker(&base_snap)
	}
	max_workers := critic.agent_read_wave_max_workers
	mut async_indices := []int{cap: calls.len}
	mut async_args := []string{len: calls.len}
	for i := 0; i < calls.len; i++ {
		tc := calls[i]
		coerced := critic.coerce_agent_tool_args_json(tc.arguments)
		// Serialize web tools that touch shared ServerToolContext on the caller thread.
		if tc.name in ['web_search', 'web_fetch'] {
			results[i] = execute_agent_tool_call_with_state(mut irh, mut worker_sessions[i], tc.name,
				coerced, entry_epoch, req_id, mut tool_ctx)
			continue
		}
		async_args[i] = coerced
		async_indices << i
	}
	if async_indices.len > 0 {
		n_workers := if async_indices.len < max_workers { async_indices.len } else { max_workers }
		jobs := chan int{cap: async_indices.len}
		for idx in async_indices {
			jobs <- idx
		}
		jobs.close()
		mut wg := sync.new_waitgroup()
		wg.add(n_workers)
		for _ in 0 .. n_workers {
			spawn fn (mut irh_ref ImageAgentRouteState, job_ch chan int, call_list []ImageAgentToolCall, args_list []string, ep i64, rid string, mut sessions []ImageAgentSession, mut out_arr []ImageAgentToolOutcome, mut thumb_arr []string, mut w &sync.WaitGroup) {
				defer {
					w.done()
				}
				for {
					idx := <-job_ch or { break }
					mut nil_ctx := &web_tools.ServerToolContext(unsafe { nil })
					out_arr[idx] = execute_agent_tool_call_with_state(mut irh_ref, mut sessions[idx],
						call_list[idx].name, args_list[idx], ep, rid, mut nil_ctx)
					if sessions[idx].base_thumb_b64.len > 0 {
						thumb_arr[idx] = sessions[idx].base_thumb_b64
					}
				}
			}(mut irh, jobs, calls, async_args, entry_epoch, req_id, mut worker_sessions, mut results, mut worker_thumbs, mut
				wg)
		}
		wg.wait()
	}
	// Merge read-side metadata deterministically back onto `s` on the main thread.
	s.mu.@lock()
	for i, tc in calls {
		if tc.name == 'inspect_result' && results[i].ok {
			s.edits_since_inspect = 0
			s.turns_since_inspect = 0
			s.stale_tracker.mark_rendered(s.canvas_epoch)
		}
		if s.base_thumb_b64.len == 0 && worker_thumbs[i].len > 0 {
			s.base_thumb_b64 = worker_thumbs[i]
		}
	}
	s.mu.unlock()
	return results
}

fn exec_agent_batch_tool(mut irh ImageAgentRouteState, mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64, req_id string, mut tool_ctx &web_tools.ServerToolContext) ImageAgentToolOutcome {
	steps_raw := args_map['steps'] or {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'missing_steps'
			result_json: '{"ok":false,"error_code":"missing_steps"}'
			summary:     'batch missing steps array'
		}
	}
	if steps_raw !is []json2.Any {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_steps'
			result_json: '{"ok":false,"error_code":"invalid_steps"}'
			summary:     'batch steps must be an array'
		}
	}
	// Phase 1: Validate all steps atomically before mutating anything.
	validated := critic.validate_agent_batch_steps(steps_raw.as_array()) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'batch_validation_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'batch_validation_failed'
			result_json: '{"ok":false,"error_code":"batch_validation_failed","detail":${wire.jstr(detail)},"committed_steps":0}'
			summary:     'Batch rejected before mutation: ${detail}'
		}
	}
	// Capture isolated savepoint before execution.
	s.mu.@lock()
	sp := capture_agent_savepoint(mut irh, s)
	s.batch_staged_layers = []ImageAgentStagedLayer{}
	s.mu.unlock()
	rollback_on_error := if rv := args_map['atomic'] {
		if rv is bool { rv } else { false }
	} else {
		false
	}
	mut step_results := []string{cap: validated.len}
	mut collected_ui_actions := []string{}
	mut collected_staged := []ImageAgentStagedLayer{}
	mut collected_extra_visuals := []ImageAgentAttachment{}
	mut last_staged := ?ImageAgentStagedLayer(none)
	mut last_preview := ''
	mut last_preview_ref := ''
	mut last_preview_id := ''
	mut last_preview_dims := ''
	mut batch_diffusion_calls := 0
	mut committed := 0
	for i, step in validated {
		out := if blocked := check_agent_tool_guards(mut s, step.tool_name, step.args_json,
			batch_diffusion_calls)
		{
			blocked
		} else {
			exec_out := execute_agent_tool_call_with_state(mut irh, mut s, step.tool_name, step.args_json,
				entry_epoch, req_id, mut tool_ctx)
			if exec_out.ok {
				record_agent_mutating_call_fingerprint(mut s, step.tool_name, step.args_json)
			}
			if should_count_diffusion_attempt(step.tool_name, &exec_out) {
				batch_diffusion_calls++
			}
			exec_out
		}
		is_last := i == validated.len - 1
		step_res_str := if is_last {
			out.result_json
		} else {
			critic.compact_intermediate_batch_result(out.result_json)
		}
		step_results << '{"index":${i},"tool":${wire.jstr(step.tool_name)},"ok":${out.ok},"error_code":${wire.jstr(out.error_code)},"result":${step_res_str}}'
		if !out.ok {
			if rollback_on_error {
				s.mu.@lock()
				restore_agent_savepoint(mut irh, mut s, &sp)
				s.batch_staged_layers = []ImageAgentStagedLayer{}
				s.mu.unlock()
				committed = 0
			} else if collected_staged.len > 0 {
				s.mu.@lock()
				s.batch_staged_layers = collected_staged.clone()
				s.mu.unlock()
			}
			return ImageAgentToolOutcome{
				ok:                    false
				error_code:            'batch_step_failed'
				staged_layer:          if rollback_on_error { ?ImageAgentStagedLayer(none) } else { last_staged }
				preview_thumb_b64:     if rollback_on_error { '' } else { last_preview }
				preview_ref_thumb_b64: if rollback_on_error { '' } else { last_preview_ref }
				preview_layer_id:      if rollback_on_error { '' } else { last_preview_id }
				preview_dims:          if rollback_on_error { '' } else { last_preview_dims }
				extra_visuals:         if rollback_on_error { []ImageAgentAttachment{} } else { collected_extra_visuals }
				extra_ui_actions:      if rollback_on_error { []string{} } else { collected_ui_actions }
				result_json:           '{"ok":false,"error_code":"batch_step_failed","failed_index":${i},"failed_tool":${wire.jstr(step.tool_name)},"committed_steps":${committed},"rolled_back":${rollback_on_error},"steps":[${step_results.join(',')}]}'
				summary:               'Batch failed at step[${i}] (${step.tool_name}): ${out.error_code}'
			}
		}
		// Per-step verification debt tracking.
		s.mu.@lock()
		cur_rev := s.canvas_epoch
		if step.tool_name == 'inspect_result' {
			working_id, _, _ := critic.agent_working_layer_meta_locked(s)
			clear_tid := if out.preview_layer_id.len == 0 || out.preview_layer_id == 'sweep'
				|| out.preview_layer_id == working_id {
				'all'
			} else {
				out.preview_layer_id
			}
			s.verify_debt.record_tool_effect('${req_id}_b${i}', step.tool_name, clear_tid, true,
				false, false, cur_rev)
		} else if critic.is_visual_verify_debt_tool(step.tool_name) {
			if sl := out.staged_layer {
				if sl.kind == 'image' {
					is_noop_step := out.result_json.contains('"is_noop":true')
					s.verify_debt.record_tool_effect('${req_id}_b${i}', step.tool_name, sl.layer_id,
						true, is_noop_step, false, cur_rev)
				}
			}
		}
		s.mu.unlock()
		if out.ui_action_json.len > 0 {
			collected_ui_actions << out.ui_action_json
		}
		for ua in out.extra_ui_actions {
			if ua.len > 0 {
				collected_ui_actions << ua
			}
		}
		committed++
		if sl := out.staged_layer {
			collected_staged << sl
			last_staged = sl
		}
		if out.preview_ref_thumb_b64.len > 0 {
			last_preview_ref = out.preview_ref_thumb_b64
		}
		if out.preview_thumb_b64.len > 0 {
			if last_preview.len > 0 && last_preview != out.preview_thumb_b64 {
				collected_extra_visuals << ImageAgentAttachment{
					b64:   last_preview
					label: 'Batch intermediate preview (${last_preview_id}, ${last_preview_dims}):'
				}
			}
			last_preview = out.preview_thumb_b64
			last_preview_id = out.preview_layer_id
			last_preview_dims = out.preview_dims
		}
		for ev in out.extra_visuals {
			if ev.b64.len > 0 {
				collected_extra_visuals << ev
			}
		}
	}
	if collected_staged.len > 0 {
		s.mu.@lock()
		s.batch_staged_layers = collected_staged.clone()
		s.mu.unlock()
	}
	return ImageAgentToolOutcome{
		ok:                    true
		staged_layer:          last_staged
		preview_thumb_b64:     last_preview
		preview_ref_thumb_b64: last_preview_ref
		preview_layer_id:      last_preview_id
		preview_dims:          last_preview_dims
		extra_visuals:         collected_extra_visuals
		extra_ui_actions:      collected_ui_actions
		result_json:           '{"ok":true,"committed_steps":${committed},"steps":[${step_results.join(',')}]}'
		summary:               'Executed ${committed} batched step(s)'
	}
}

fn exec_agent_inspect_result(mut irh ImageAgentRouteState, mut s ImageAgentSession, args_map map[string]json2.Any) ImageAgentToolOutcome {
	if lids_any := args_map['layer_ids'] {
		if lids_any !is json2.Null {
			if lids_any !is []json2.Any {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_layer_ids'
					result_json: '{"ok":false,"error_code":"invalid_layer_ids"}'
					summary:     'layer_ids must be an array of layer IDs'
				}
			}
			return critic.exec_agent_inspect_layer_sweep(mut s, lids_any.as_array())
		}
	}
	has_region, region_coords := critic.parse_agent_region_array(args_map) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid_region')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_region'
			result_json: '{"ok":false,"error_code":"invalid_region","reason":${wire.jstr(detail)}}'
			summary:     'Invalid inspect_result region: ${detail}'
		}
	}
	want_diff_overlay := if dv := args_map['diff_overlay'] {
		if dv is bool { dv } else { false }
	} else {
		false
	}
	want_grid := if gv := args_map['grid'] {
		if gv is bool { gv } else { false }
	} else {
		false
	}
	mut grid_step := 0.2
	if sv := args_map['grid_step'] {
		if sv !is json2.Null {
			if !infra.json_any_is_num(sv) {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_grid_step'
					result_json: '{"ok":false,"error_code":"invalid_grid_step","reason":"grid_step must be a number in [0.1, 0.5]"}'
					summary:     'Invalid grid_step: must be a number in [0.1, 0.5]'
				}
			}
			v := sv.f64()
			if math.is_nan(v) || math.is_inf(v, 0) || v < 0.1 || v > 0.5 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_grid_step'
					result_json: '{"ok":false,"error_code":"invalid_grid_step","reason":"grid_step must be in [0.1, 0.5]"}'
					summary:     'Invalid grid_step: must be in [0.1, 0.5]'
				}
			}
			grid_step = v
		}
	}
	target_id := critic.json_opt_str(args_map, 'layer_id', '').trim_space()
	mut found := ?ImageAgentStagedLayer(none)
	mut fallback_used := false
	mut base_w := 0
	mut base_h := 0
	mut base_rgba := []u8{}
	mut base_thumb := ''
	mut orig_ref_thumb := ''
	mut orig_img_b64 := ''
	mut mask_b64 := ''
	mut state_id := ''
	mut working_id := ''
	mut avail_ids_json := '[]'
	mut inspected_latest := false
	s.mu.@lock()
	state_id = s.canvas_state_id()
	working_id, _, _ = critic.agent_working_layer_meta_locked(s)
	avail_ids_json = critic.agent_valid_layer_ids_json_locked(s)
	base_w = s.base_width
	base_h = s.base_height
	base_thumb = s.base_thumb_b64
	if base_thumb.len == 0 && s.base_rgba.len >= base_w * base_h * 4 && base_w > 0 && base_h > 0 {
		base_thumb = critic.make_agent_preview_b64(s.base_rgba, base_w, base_h)
		s.base_thumb_b64 = base_thumb
	}
	orig_ref_thumb = critic.original_anchor_thumb_b64(s)
	orig_img_b64 = s.original_image_b64
	mask_b64 = if s.selection_b64.len > 0 { s.selection_b64 } else { s.mask_b64 }
	if target_id.len > 0 {
		for st in s.staged {
			if st.layer_id == target_id {
				found = st
				break
			}
		}
		if target_id != 'base' && found == none && ((base_w > 0 && base_h > 0) || s.staged.len > 0) {
			fallback_used = true
			found = critic.latest_inspectable_staged_layer(s)
		}
	} else if s.staged.len > 0 {
		found = critic.latest_inspectable_staged_layer(s)
	}
	resolved_id := if st := found {
		st.layer_id
	} else if (target_id.len == 0 || target_id == 'base' || fallback_used) && base_w > 0
		&& base_h > 0 {
		'base'
	} else {
		''
	}
	if want_diff_overlay || found == none {
		base_rgba = s.base_rgba.clone()
	}
	inspected_latest = resolved_id.len > 0 && resolved_id == working_id
	if inspected_latest {
		s.edits_since_inspect = 0
		s.turns_since_inspect = 0
	}
	s.mu.unlock()

	mut target_rgba := []u8{}
	mut target_w := 0
	mut target_h := 0
	mut out_layer_id := ''
	mut out_preview_b64 := ''
	mut out_ref_b64 := ''
	mut out_dims := ''
	mut extra_json := ''
	mut extra_visuals := []ImageAgentAttachment{}
	mut base_summary := ''
	mut base_json_body := ''

	if st := found {
		out_layer_id = st.layer_id
		out_preview_b64 = st.thumb_b64
		out_dims = '${st.width}x${st.height}'
		target_rgba, target_w, target_h = critic.decode_staged_layer_rgba(&st)
		out_ref_b64 = if orig_ref_thumb.len > 0 && st.thumb_b64.len > 0
			&& orig_ref_thumb != st.thumb_b64 {
			orig_ref_thumb
		} else {
			''
		}
		diff_fields := critic.format_staged_diff_fields_json(&st, base_w, base_h)
		fb_fields := if fallback_used {
			',"requested_layer_id":${wire.jstr(target_id)},"fallback_used":true'
		} else {
			''
		}
		preview_cap := if st.kind == 'image' {
			critic.image_agent_max_preview_dim
		} else {
			critic.image_agent_max_thumb_dim
		}
		sum_diff := if st.diff_base_status == 'ok' && st.diff_vs_base >= 0.0 {
			'diff=${st.diff_vs_base:.2f}'
		} else {
			st.diff_base_status
		}
		base_summary = 'Inspected ${st.layer_id} (${sum_diff})'
		base_json_body = '"ok":true,"state_id":${wire.jstr(state_id)},"layer_id":${wire.jstr(st.layer_id)},"parent_id":${wire.jstr(st.parent_id)},"label":${wire.jstr(st.label)},"kind":${wire.jstr(st.kind)},"width":${st.width},"height":${st.height},${diff_fields},"committed":${st.committed},"preview_is_downscaled_thumbnail":true,"preview_max_dim":${preview_cap}${fb_fields}'
	} else if (target_id == 'base' || target_id.len == 0 || fallback_used) && base_w > 0 && base_h > 0 {
		out_layer_id = 'base'
		out_preview_b64 = base_thumb
		out_dims = '${base_w}x${base_h}'
		target_rgba = base_rgba.clone()
		target_w = base_w
		target_h = base_h
		diff_status := if target_id == 'base' { 'base_reference' } else { 'no_staged_layer' }
		fb_fields := if fallback_used {
			',"requested_layer_id":${wire.jstr(target_id)},"fallback_used":true'
		} else {
			''
		}
		out_ref_b64 = if orig_ref_thumb.len > 0 && base_thumb.len > 0 && orig_ref_thumb != base_thumb {
			orig_ref_thumb
		} else {
			''
		}
		base_summary = 'Inspected base canvas (${base_w}x${base_h})'
		base_json_body = '"ok":true,"state_id":${wire.jstr(state_id)},"layer_id":"base","label":"base","kind":"image","width":${base_w},"height":${base_h},"mean_abs_diff_vs_base":0.000,"mean_abs_diff_vs_base_norm":0.0000,"mean_abs_diff_vs_prev":null,"mean_abs_diff_vs_prev_norm":null,"diff_status":${wire.jstr(diff_status)},"committed":true,"preview_is_downscaled_thumbnail":true,"preview_max_dim":${critic.image_agent_max_preview_dim}${fb_fields}'
	} else {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'layer_not_found'
			result_json: '{"ok":false,"error_code":"layer_not_found","available_layer_ids":${avail_ids_json}}'
			summary:     'Staged layer not found'
		}
	}

	if has_region {
		crop := critic.crop_agent_region_b64(target_rgba, target_w, target_h, region_coords[0],
			region_coords[1], region_coords[2], region_coords[3]) or {
			detail := infra.sanitize_agent_error_detail(err.msg(), 'crop_failed')
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_region'
				result_json: '{"ok":false,"error_code":"invalid_region","reason":${wire.jstr(detail)}}'
				summary:     'Failed to crop region: ${detail}'
			}
		}
		out_preview_b64 = crop.png_b64
		out_dims = '${crop.crop_w}x${crop.crop_h}'
		extra_json += ',"region":[${region_coords[0]:.4f},${region_coords[1]:.4f},${region_coords[2]:.4f},${region_coords[3]:.4f}],"crop_width":${crop.crop_w},"crop_height":${crop.crop_h},"coordinate_mapping":{"origin_x":${crop.origin_x},"origin_y":${crop.origin_y},"scale_x":${crop.scale_x:.6f},"scale_y":${crop.scale_y:.6f},"formula":"orig = origin + crop * scale"}'
		base_summary += ' [zoom ${crop.crop_w}x${crop.crop_h}]'
	}

	if want_grid {
		mut grid_src_rgba := target_rgba.clone()
		mut grid_w := target_w
		mut grid_h := target_h
		if has_region && out_preview_b64.len > 0 {
			if px_c := imaging.decode_bounded_image_b64(out_preview_b64, 'agent_grid_crop') {
				if rgba_c := imaging.to_rgba_u8(px_c) {
					grid_src_rgba = rgba_c.clone()
					grid_w = px_c.width
					grid_h = px_c.height
				}
			}
		}
		if grid_w > 0 && grid_h > 0 && grid_src_rgba.len >= grid_w * grid_h * 4 {
			gridded := if has_region {
				critic.draw_agent_coord_grid_rgba_bounds(grid_src_rgba, grid_w, grid_h, grid_step,
					math.min(region_coords[0], region_coords[2]),
					math.min(region_coords[1], region_coords[3]),
					math.max(region_coords[0], region_coords[2]),
					math.max(region_coords[1], region_coords[3]))
			} else {
				critic.draw_agent_coord_grid_rgba(grid_src_rgba, grid_w, grid_h, grid_step)
			}
			grid_b64 := if has_region {
				if gpng := imaging.encode_png(gridded, grid_w, grid_h, 4) {
					base64.encode(gpng)
				} else {
					''
				}
			} else {
				critic.make_agent_preview_b64(gridded, grid_w, grid_h)
			}
			if grid_b64.len > 0 {
				out_preview_b64 = grid_b64
				extra_json += ',"grid_overlay":true,"grid_step":${grid_step:.2f}'
				base_summary += ' [grid ${grid_step:.2f}]'
			}
		}
	}

	if want_diff_overlay {
		mut ref_rgba := base_rgba.clone()
		mut ref_w := base_w
		mut ref_h := base_h
		if out_layer_id == 'base' && orig_img_b64.len > 0 {
			if px_o := imaging.decode_bounded_image_b64(orig_img_b64, 'agent_orig_diff') {
				if rgba_o := imaging.to_rgba_u8(px_o) {
					ref_rgba = rgba_o.clone()
					ref_w = px_o.width
					ref_h = px_o.height
				}
			}
		}
		if ref_w > 0 && ref_h > 0 && ref_w == target_w && ref_h == target_h
			&& ref_rgba.len == target_rgba.len {
			overlay_b64 := critic.render_agent_diff_overlay_b64(ref_rgba, target_rgba, target_w, target_h)
			mask_rgba := critic.decode_agent_mask_rgba_with_fn(mask_b64, target_w, target_h, irh.decode_selection_mask_fn)
			pdiff := critic.compute_agent_pixel_diff(ref_rgba, target_rgba, mask_rgba, target_w, target_h)
			_, sev_counts := critic.render_agent_severity_heatmap_rgba(ref_rgba, target_rgba, mask_rgba,
				target_w, target_h)
			if overlay_b64.len > 0 {
				extra_visuals << ImageAgentAttachment{
					b64:   overlay_b64
					label: 'Visual diff heatmap (L_inf > ${critic.image_agent_diff_linf_threshold} highlighted in red/magenta) for ${out_layer_id} vs reference:'
				}
				extra_json += ',"diff_overlay_attached":true,${critic.format_agent_pixel_diff_json(&pdiff)},"severity_slots":{"ok":${sev_counts[0]},"info":${sev_counts[1]},"bridge":${sev_counts[2]},"warning":${sev_counts[3]},"critical":${sev_counts[4]}}'
				if has_region && pdiff.has_changed_bbox {
					met_rep := critic.evaluate_feature_metrology_1to1([
						critic.AgentMetrologyRequirement{
							id:    'inspect_region'
							label: 'inspect_region'
							x0:    region_coords[0]
							y0:    region_coords[1]
							x1:    region_coords[2]
							y1:    region_coords[3]
						},
					], [
						critic.AgentDetectedRegion{
							id: 'changed_bbox'
							x0: pdiff.changed_bbox[0]
							y0: pdiff.changed_bbox[1]
							x1: pdiff.changed_bbox[2]
							y1: pdiff.changed_bbox[3]
						},
					])
					extra_json += ',"metrology_passed":${met_rep.all_passed}'
				}
			} else {
				extra_json += ',"diff_overlay_attached":false,"diff_overlay_status":"encode_failed"'
			}
		} else {
			status := if ref_w <= 0 || ref_h <= 0 { 'no_reference' } else { 'dimension_mismatch' }
			extra_json += ',"diff_overlay_attached":false,"diff_overlay_status":${wire.jstr(status)}'
		}
	}
	s.mu.@lock()
	if inspected_latest {
		s.stale_tracker.mark_rendered(s.canvas_epoch)
	}
	insp_layers := critic.parse_client_layers_structs(s.client_layers_json)
	s.mu.unlock()
	if target_w > 0 && target_h > 0 && target_rgba.len >= target_w * target_h * 4 {
		fit_rep := critic.evaluate_agent_visual_fit(target_rgba, target_w, target_h, insp_layers, []prompt_assist.PromptAssistRegion{})
		extra_json += ',"fit_critic":${fit_rep.to_json()}'
	}

	return ImageAgentToolOutcome{
		ok:                    true
		result_json:           '{${base_json_body}${extra_json}}'
		preview_thumb_b64:     out_preview_b64
		preview_layer_id:      out_layer_id
		preview_dims:          out_dims
		preview_ref_thumb_b64: out_ref_b64
		extra_visuals:         extra_visuals
		summary:               base_summary
	}
}
