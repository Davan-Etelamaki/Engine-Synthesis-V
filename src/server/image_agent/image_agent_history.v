// Stateless studio_state builder and agent tool helpers (source-layer resolution,
// region alias parsing, selection-clear detection, and control_studio execution).
module image_agent
import server.image_agent.critic
import server.infra
import server.prompt_assist
import server.wire

import contracts
import server.web_tools

import diffusion.core
import diffusion.engine
import diffusion.imaging
import diffusion.ops
import json2
import math
import sync

pub const image_agent_control_studio_actions = critic.image_agent_control_studio_actions

pub struct AgentStudioSessionOverrides {
pub mut:
	loras           []core.LoraUnit
	controlnets     []core.ControlNetUnit
	has_controlnets bool
}

pub struct AgentCatalogSnapshot {
pub:
	enabled            bool
	active_model       string
	active_arch        string
	model_arches       map[string]string
	models_json        string
	controlnets_json   string
	loras_json         string
	preprocessors_json string
}

fn read_agent_catalog_snapshot(irh &ImageAgentRouteState) AgentCatalogSnapshot {
	if irh.read_catalog_snap_fn == unsafe { nil } {
		return AgentCatalogSnapshot{}
	}
	return irh.read_catalog_snap_fn()
}

fn agent_interrupt_epoch(irh &ImageAgentRouteState) i64 {
	if irh.get_interrupt_epoch_fn == unsafe { nil } {
		eprintln('[image-agent] warn=interrupt_epoch_hook_unwired')
		return 0
	}
	return irh.get_interrupt_epoch_fn()
}

fn agent_lookup_model_arch(irh &ImageAgentRouteState, model_name string) string {
	if irh.lookup_model_arch_fn == unsafe { nil } {
		return ''
	}
	return irh.lookup_model_arch_fn(model_name)
}

fn agent_decode_selection_mask(irh &ImageAgentRouteState, b64 string, w int, h int) ![]u8 {
	if irh.decode_selection_mask_fn == unsafe { nil } {
		return error('selection_mask_decoder_unwired')
	}
	return irh.decode_selection_mask_fn(b64, w, h)
}

fn agent_encode_selection_mask(irh &ImageAgentRouteState, mask []u8, w int, h int) !string {
	if irh.encode_selection_mask_fn == unsafe { nil } {
		return error('selection_mask_encoder_unwired')
	}
	return irh.encode_selection_mask_fn(mask, w, h)
}

@[heap]
pub struct AgentStudioOverridesStore {
mut:
	mu        sync.Mutex
	by_s      map[string]AgentStudioSessionOverrides
	last_used map[string]u64
	lru_seq   u64
}

@[heap]
pub struct ImageAgentRouteState {
pub mut:
	mu                         sync.Mutex
	infra_st                   &infra.ServerInfraState      = unsafe { nil }
	agent_overrides            &AgentStudioOverridesStore   = new_agent_studio_overrides_store()
	agent_steering             &AgentSteeringHub            = &AgentSteeringHub{}
	agent_skills_lk            &ImageAgentSkillsLock        = new_image_agent_skills_lock()
	upstream_breaker           &UpstreamAvailabilityTracker = &UpstreamAvailabilityTracker{}
	skills_cfg                 AgentSkillsConfig
	blob_offload_dir           string
	read_prompt_assist_cfg_fn  fn () (string, string, string, string)                                  = unsafe { nil }
	web_tools_flags_fn         fn () (bool, bool)                                                      = unsafe { nil }
	web_tools_ctx_fn           fn () &web_tools.ServerToolContext                                      = unsafe { nil }
	split_tool_media_fn        fn (string, string, []string, int) !contracts.SyntheticMediaSplit       = unsafe { nil }
	read_catalog_snap_fn       fn () AgentCatalogSnapshot                                              = unsafe { nil }
	get_gen_timeout_ms_fn      fn () i64                                                               = unsafe { nil }
	begin_gen_watchdog_fn      fn (timeout_ms i64)                                                     = unsafe { nil }
	end_gen_watchdog_fn        fn (failed bool, err_msg string) (bool, bool)                           = unsafe { nil }
	get_interrupt_epoch_fn     fn () i64                                                               = unsafe { nil }
	lookup_model_arch_fn       fn (name string) string                                                 = unsafe { nil }
	decode_selection_mask_fn   fn (b64 string, w int, h int) ![]u8                                     = unsafe { nil }
	encode_selection_mask_fn   fn (mask []u8, w int, h int) !string                                    = unsafe { nil }
	neural_subject_mask_fn     fn ([]u8, int, int) ![]u8                                               = unsafe { nil }
	preprocess_image_fn        fn (string, core.PreprocessorKind, core.PreprocParams, i64) !([]u8, string, string) = unsafe { nil }
	image_engine_ready_fn      fn () bool                                                                = unsafe { nil }
	resolve_diff_model_fn      fn (string, string) (string, string, string, string, string)              = unsafe { nil }
	diffusion_list_loras_fn    fn () []engine.LoraInfo                                                   = unsafe { nil }
	diffusion_list_cns_fn      fn () []engine.ControlNetInfo                                             = unsafe { nil }
	diffusion_generate_fn      fn (&core.ImageGenRequest) !engine.ImageGenResult                         = unsafe { nil }
	diffusion_edit_fn          fn (core.ImageEditRequest) !engine.ImageGenResult                         = unsafe { nil }
	diffusion_active_model_fn  fn () string                                                              = unsafe { nil }
	update_catalog_snap_fn     fn ()                                                                     = unsafe { nil }
	update_health_snap_fn      fn ()                                                                     = unsafe { nil }
}

pub struct AgentSkillsConfig {
pub:
	path       string
	dir_sha256 string
	home_dir   string
}

pub fn new_agent_studio_overrides_store() &AgentStudioOverridesStore {
	return &AgentStudioOverridesStore{}
}

pub fn json_opt_str(m map[string]json2.Any, key string, fallback string) string {
	return critic.json_opt_str(m, key, fallback)
}

pub fn json_opt_i64(m map[string]json2.Any, key string, fallback i64) i64 {
	v := m[key] or { return fallback }
	if v is json2.Null || !infra.json_any_is_num(v) {
		return fallback
	}
	return v.i64()
}

fn evict_studio_overrides_lru_locked(mut store AgentStudioOverridesStore, incoming_sid string) {
	for store.by_s.len >= 256 && incoming_sid !in store.by_s {
		mut oldest_k := ''
		mut oldest_seq := max_u64
		for k, _ in store.by_s {
			lu := store.last_used[k] or { u64(0) }
			if oldest_k.len == 0 || lu < oldest_seq {
				oldest_k = k
				oldest_seq = lu
			}
		}
		if oldest_k.len == 0 {
			break
		}
		store.by_s.delete(oldest_k)
		store.last_used.delete(oldest_k)
	}
}

pub fn get_agent_studio_overrides(mut irh AgentStudioOverridesStore, session_id string) AgentStudioSessionOverrides {
	if session_id.len == 0 {
		return AgentStudioSessionOverrides{}
	}
	mut store := irh
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	if ov := store.by_s[session_id] {
		store.lru_seq++
		store.last_used[session_id] = store.lru_seq
		return AgentStudioSessionOverrides{
			loras:           ov.loras.clone()
			controlnets:     ov.controlnets.clone()
			has_controlnets: ov.has_controlnets
		}
	}
	return AgentStudioSessionOverrides{}
}

fn set_agent_studio_loras(mut irh AgentStudioOverridesStore, session_id string, loras []core.LoraUnit) {
	if session_id.len == 0 {
		return
	}
	mut store := irh
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	evict_studio_overrides_lru_locked(mut store, session_id)
	prev := store.by_s[session_id] or { AgentStudioSessionOverrides{} }
	store.lru_seq++
	store.last_used[session_id] = store.lru_seq
	store.by_s[session_id] = AgentStudioSessionOverrides{
		loras:           loras.clone()
		controlnets:     prev.controlnets.clone()
		has_controlnets: prev.has_controlnets
	}
}

pub fn set_agent_studio_controlnets(mut irh AgentStudioOverridesStore, session_id string, cns []core.ControlNetUnit) {
	if session_id.len == 0 {
		return
	}
	mut store := irh
	store.mu.@lock()
	defer {
		store.mu.unlock()
	}
	evict_studio_overrides_lru_locked(mut store, session_id)
	prev := store.by_s[session_id] or { AgentStudioSessionOverrides{} }
	store.lru_seq++
	store.last_used[session_id] = store.lru_seq
	store.by_s[session_id] = AgentStudioSessionOverrides{
		loras:           prev.loras.clone()
		controlnets:     cns.clone()
		has_controlnets: true
	}
}

fn validate_and_encode_agent_layer_op(item json2.Any, valid_ops []string) !string {
	if item !is map[string]json2.Any {
		return error('op item must be an object')
	}
	om := item.as_map()
	op_name := json_opt_str(om, 'op', '').trim_space()
	if op_name !in valid_ops {
		return error('unknown_op:${op_name}')
	}
	if op_name == 'draw.text' {
		txt := json_opt_str(om, 'text', '').trim_space()
		if txt.len == 0 {
			return error('draw.text requires non-empty text')
		}
		return item.json_str()
	}
	if op_name == 'svg' {
		raw_svg := if 'svg' in om {
			json_opt_str(om, 'svg', '')
		} else {
			json_opt_str(om, 'svg_markup', '')
		}
		if raw_svg.trim_space().len == 0 {
			return error('svg op requires non-empty svg markup')
		}
		san_svg := prompt_assist.sanitize_prompt_assist_svg(raw_svg) or {
			return error('invalid svg markup: ${err.msg()}')
		}
		mut parts := []string{cap: om.len + 1}
		mut wrote_svg := false
		for k, v in om {
			if k == 'svg' || k == 'svg_markup' {
				if !wrote_svg {
					parts << '"svg":${wire.jstr(san_svg)}'
					wrote_svg = true
				}
				continue
			}
			parts << '${wire.jstr(k)}:${v.json_str()}'
		}
		if !wrote_svg {
			parts << '"svg":${wire.jstr(san_svg)}'
		}
		return '{${parts.join(',')}}'
	}
	return item.json_str()
}

fn parse_client_layers_for_studio_state(s &ImageAgentSession) (string, string) {
	raw := s.client_layers_json.trim_space()
	mut active_id := s.client_active_layer_id.trim_space()
	dec := json2.decode[json2.Any](raw) or { return '[]', active_id }
	if dec !is []json2.Any {
		return '[]', active_id
	}
	arr := dec.as_array()
	if arr.len == 0 {
		return '[]', active_id
	}
	mut rows := []string{cap: arr.len}
	for item in arr {
		if item !is map[string]json2.Any {
			continue
		}
		im := item.as_map()
		layer := critic.parse_single_agent_client_layer(im)
		is_active := layer.active || (active_id.len > 0 && layer.id == active_id)
		if is_active && active_id.len == 0 {
			active_id = layer.id
		}
		rows << '{"id":${wire.jstr(layer.id)},"name":${wire.jstr(layer.name)},"kind":${wire.jstr(layer.kind)},"visible":${layer.visible},"opacity":${layer.opacity:.3f},"blend":${wire.jstr(layer.blend)},"active":${is_active},"is_base":${layer.is_base},"is_base_mask":${layer.is_base_mask},"clip":${layer.clip},"has_mask":${layer.has_mask},"agent_layer_id":${wire.jstr(layer.agent_layer_id)}}'
	}
	return '[${rows.join(',')}]', active_id
}

fn build_agent_studio_state_json(mut irh ImageAgentRouteState, s &ImageAgentSession) string {
	working_id, w, h := critic.agent_working_layer_meta_locked(s)
	has_sel := s.selection_b64.len > 0
	has_mask := s.mask_b64.len > 0
	mut cov_pct := if has_sel { s.selection_coverage * 100.0 } else { 0.0 }
	if math.is_nan(cov_pct) || math.is_inf(cov_pct, 0) || cov_pct < 0.0 {
		cov_pct = 0.0
	} else if cov_pct > 100.0 {
		cov_pct = 100.0
	}
	mut staged_rows := []string{cap: s.staged.len}
	for st in s.staged {
		is_active := st.layer_id == working_id
		staged_rows << '{"id":${wire.jstr(st.layer_id)},"label":${wire.jstr(st.label)},"kind":${wire.jstr(st.kind)},"dims":"${st.width}x${st.height}","active":${is_active}}'
	}
	layers_json, active_layer_id := parse_client_layers_for_studio_state(s)
	mut snap_rows := []string{cap: s.client_snapshot_names.len}
	for sn in s.client_snapshot_names {
		snap_rows << wire.jstr(sn)
	}
	snap := read_agent_catalog_snapshot(irh)
	active_model := if s.active_model.len > 0 { s.active_model } else { snap.active_model }
	active_arch := if active_model.len > 0 {
		arch := agent_lookup_model_arch(irh, active_model)
		if arch.len > 0 { arch } else { snap.active_arch }
	} else {
		snap.active_arch
	}
	ov := get_agent_studio_overrides(mut irh.agent_overrides, s.session_id)
	mut lora_rows := []string{cap: ov.loras.len}
	for l in ov.loras {
		lora_rows << '{"name":${wire.jstr(l.name)},"weight":${l.weight:.2f}}'
	}
	mut cn_rows := []string{cap: ov.controlnets.len}
	for cn in ov.controlnets {
		cn_rows << '{"model":${wire.jstr(cn.model)},"preprocessor":${wire.jstr(cn.preprocessor.str())},"weight":${cn.weight:.2f},"guidance_start":${cn.guidance_start:.2f},"guidance_end":${cn.guidance_end:.2f},"enabled":${cn.enabled}}'
	}
	return '{"state_id":${wire.jstr(s.canvas_state_id())},"canvas_epoch":${s.canvas_epoch},"stale_export":${s.stale_tracker.is_export_stale()},"active_model":${wire.jstr(active_model)},"active_arch":${wire.jstr(active_arch)},"loras":[${lora_rows.join(',')}],"controlnets":[${cn_rows.join(',')}],"canvas_dims":{"width":${w},"height":${h}},"working_layer_id":${wire.jstr(working_id)},"active_layer_id":${wire.jstr(active_layer_id)},"active_mask":{"has_selection":${has_sel},"has_user_mask":${has_mask},"coverage_pct":${cov_pct:.2f}},"undo_depth":${s.client_undo_depth},"redo_depth":${s.client_redo_depth},"snapshot_names":[${snap_rows.join(',')}],"staged_stack":[${staged_rows.join(',')}],"layers":${layers_json}}'
}

fn is_sel_clear_op_sequence(op_items []ops.ImageOpItem) bool {
	if op_items.len == 0 {
		return false
	}
	last := op_items[op_items.len - 1]
	return last.op.trim_space().to_lower() == 'sel.modify'
		&& last.mode.trim_space().to_lower() in ['clear', 'none']
}

pub fn resolve_agent_source_layer_locked(mut s ImageAgentSession, source_layer_id string) !(string, []u8, int, int, string) {
	target_id := source_layer_id.trim_space()
	if target_id.len == 0 {
		b64, rgba, w, h, lid := s.current_working_image()
		return b64, rgba.clone(), w, h, lid
	}
	if target_id == 'base' {
		return s.base_image_b64, s.base_rgba.clone(), s.base_width, s.base_height, 'base'
	}
	for st in s.staged {
		if st.layer_id == target_id && st.png_b64.len > 0 {
			px := imaging.decode_bounded_image_b64(st.png_b64, 'agent_source') or {
				return error('layer_decode_failed')
			}
			rgba := imaging.to_rgba_u8(px) or { return error('layer_decode_failed') }
			return st.png_b64, rgba.clone(), px.width, px.height, st.layer_id
		}
	}
	return error('layer_not_found')
}

fn parse_agent_analyze_region(args_map map[string]json2.Any) !(f64, f64, f64, f64) {
	if rv := args_map['region'] {
		if rv !is json2.Null {
			if rv !is []json2.Any {
				return error('invalid region: expected [x0,y0,x1,y1]')
			}
			arr := rv.as_array()
			if arr.len != 4 {
				return error('invalid region: expected 4 numbers [x0,y0,x1,y1]')
			}
			mut coords := [4]f64{}
			for i := 0; i < 4; i++ {
				if !infra.json_any_is_num(arr[i]) {
					return error('invalid region[${i}]: non_numeric')
				}
				val := arr[i].f64()
				if math.is_nan(val) || math.is_inf(val, 0) || val < 0.0 || val > 1.0 {
					return error('invalid region[${i}]: out_of_range')
				}
				coords[i] = val
			}
			return coords[0], coords[1], coords[2], coords[3]
		}
	}
	x1 := parse_unit_region_coord(args_map, 'x1', 0.0) or { return error('invalid region coord x1') }
	y1 := parse_unit_region_coord(args_map, 'y1', 0.0) or { return error('invalid region coord y1') }
	x2 := parse_unit_region_coord(args_map, 'x2', 1.0) or { return error('invalid region coord x2') }
	y2 := parse_unit_region_coord(args_map, 'y2', 1.0) or { return error('invalid region coord y2') }
	return x1, y1, x2, y2
}

fn exec_agent_control_studio(mut irh ImageAgentRouteState, mut s ImageAgentSession, args_map map[string]json2.Any) ImageAgentToolOutcome {
	action := json_opt_str(args_map, 'action', '').trim_space().to_lower()
	if action !in image_agent_control_studio_actions {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_ui_action'
			result_json: '{"ok":false,"error_code":"invalid_ui_action","action":${wire.jstr(action)}}'
			summary:     'Rejected unknown studio UI action'
		}
	}
	mut params_json := '{}'
	mut saved_snap_name := ''
	mut restore_snap_name := ''
	mut switched_model := ''
	mut has_params_map := false
	mut params_map := map[string]json2.Any{}
	if pv := args_map['params'] {
		if pv is map[string]json2.Any {
			has_params_map = true
			params_map = pv.as_map()
			params_json = pv.json_str()
			if action == 'snapshot_save' {
				saved_snap_name = sanitize_agent_snapshot_name(json_opt_str(params_map, 'name', ''))
			} else if action == 'snapshot_restore' {
				restore_snap_name = sanitize_agent_snapshot_name(json_opt_str(params_map, 'name', ''))
			} else if action == 'set_params' {
				switched_model = json_opt_str(params_map, 'model', '').trim_space()
			}
		} else if pv !is json2.Null {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_ui_params'
				result_json: '{"ok":false,"error_code":"invalid_ui_params"}'
				summary:     'control_studio params must be an object'
			}
		}
	}
	if action == 'snapshot_restore' && restore_snap_name.len == 0 {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_ui_params'
			result_json: '{"ok":false,"error_code":"invalid_ui_params","reason":"snapshot_restore requires non-empty params.name"}'
			summary:     'snapshot_restore requires non-empty params.name'
		}
	}
	if has_params_map && action == 'set_params' && switched_model.len > 0 {
		snap := read_agent_catalog_snapshot(irh)
		if snap.model_arches.len > 0 {
			mut cat_models := []engine.ModelInfo{cap: snap.model_arches.len}
			mut avail := map[string]string{}
			mut full_norm := map[string]int{}
			mut base_norm := map[string]int{}
			mut ci := 0
			for m_name, m_arch in snap.model_arches {
				cat_models << engine.ModelInfo{
					name: m_name
					arch: m_arch
				}
				avail[m_name] = m_arch
				fk := normalize_diffusion_model_full_key(m_name)
				if fk.len > 0 && fk !in full_norm {
					full_norm[fk] = ci
				}
				bk := normalize_diffusion_model_key(m_name)
				if bk.len > 0 && bk !in base_norm {
					base_norm[bk] = ci
				}
				ci++
			}
			if matched_name, _ := match_agent_diffusion_model(switched_model, cat_models,
				avail, full_norm, base_norm)
			{
				switched_model = matched_name
			} else {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_ui_params'
					result_json: '{"ok":false,"error_code":"invalid_ui_params","reason":${wire.jstr('unknown model: ' + switched_model)}}'
					summary:     'Unknown model in set_params: ${switched_model}'
				}
			}
		}
	}
	if has_params_map && action == 'set_params' && 'loras' in params_map {
		parsed_loras := parse_agent_diffusion_loras(params_map) or {
			detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid loras')
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_ui_params'
				result_json: '{"ok":false,"error_code":"invalid_ui_params","reason":${wire.jstr(detail)}}'
				summary:     'Invalid loras in set_params: ${detail}'
			}
		}
		set_agent_studio_loras(mut irh.agent_overrides, s.session_id, parsed_loras)
	} else if has_params_map && action == 'set_controlnet' {
		clear_cn := if cv := params_map['clear'] {
			if cv is bool { cv } else { false }
		} else {
			false
		}
		enabled_cn := if ev := params_map['enabled'] {
			if ev is bool { ev } else { true }
		} else {
			true
		}
		cn_model := json_opt_str(params_map, 'model', '').trim_space()
		if clear_cn || !enabled_cn {
			set_agent_studio_controlnets(mut irh.agent_overrides, s.session_id, []core.ControlNetUnit{})
		} else if cn_model.len > 0 {
			parsed_cns := parse_and_resolve_agent_controlnets_json(json2.Any([
				json2.Any(params_map),
			]), '', '') or {
				detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid controlnet params')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_ui_params'
					result_json: '{"ok":false,"error_code":"invalid_ui_params","reason":${wire.jstr(detail)}}'
					summary:     'Invalid controlnet params: ${detail}'
				}
			}
			if parsed_cns.len == 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_ui_params'
					result_json: '{"ok":false,"error_code":"invalid_ui_params","reason":"controlnet weight must be in (0, 4.0]"}'
					summary:     'Invalid controlnet params: weight must be in (0, 4.0]'
				}
			}
			set_agent_studio_controlnets(mut irh.agent_overrides, s.session_id, parsed_cns)
		}
	}
	s.mu.@lock()
	if action == 'clear_mask' {
		s.selection_b64 = ''
		s.mask_b64 = ''
		s.selection_coverage = 0.0
		s.canvas_epoch++
	} else if action == 'open_export' {
		s.stale_tracker.mark_exported(s.canvas_epoch)
	} else if action == 'snapshot_save' && saved_snap_name.len > 0
		&& saved_snap_name !in s.client_snapshot_names {
		if s.client_snapshot_names.len >= 32 {
			s.client_snapshot_names.delete(0)
		}
		s.client_snapshot_names << saved_snap_name
	} else if action == 'set_params' && switched_model.len > 0 {
		s.active_model = switched_model
	}
	studio_state := build_agent_studio_state_json(mut irh, s)
	s.mu.unlock()
	ui_payload := '{"action":${wire.jstr(action)},"params":${params_json}}'
	next_kv := if action in ['set_controlnet', 'set_params', 'set_prompt'] {
		',"next_step":"UI updated; continue if pixel/diffusion edits remain."'
	} else {
		''
	}
	return ImageAgentToolOutcome{
		ok:             true
		ui_action_json: ui_payload
		result_json:    '{"ok":true,"action":${wire.jstr(action)},"emitted":true${next_kv},"studio_state":${studio_state}}'
		summary:        'Emitted studio UI action ${action}'
	}
}

pub fn normalize_agent_tool_call_name_and_id(raw string) (string, string) {
	name := raw.trim_space()
	if name.len == 0 || is_known_agent_tool_name(name) {
		return name, ''
	}
	return contracts.split_bled_call_id_suffix(name, image_agent_known_tool_names)
}

pub fn normalize_agent_tool_call_name(raw string) string {
	clean, _ := normalize_agent_tool_call_name_and_id(raw)
	return clean
}

fn remap_agent_upstream_tool_call_id(raw_id string, mut id_map map[string]string) string {
	trimmed := raw_id.trim_space()
	if trimmed.len == 0 {
		return trimmed
	}
	if mapped := id_map[trimmed] {
		return mapped
	}
	if !trimmed.contains('call_chatcmpl-') {
		return trimmed
	}
	// Mistral-style `[TOOL_CALLS]<name>[CALL_ID]<id>` templates can bleed long hyphenated
	// `call_chatcmpl-<N>_<idx>` IDs into `function.name` on subsequent turns. Remap them
	// deterministically to compact 9-char alphanumeric IDs (`c00000001`) across paired calls.
	next_num := id_map.len + 1
	mapped := 'c${next_num:08d}'
	id_map[trimmed] = mapped
	return mapped
}

fn is_prefix_of_known_agent_tool_name(cand string) bool {
	if cand.len == 0 {
		return false
	}
	for name in image_agent_known_tool_names {
		if name.starts_with(cand) {
			return true
		}
	}
	return false
}

pub fn merge_agent_tool_call_name(cur string, chunk string) string {
	t := chunk.trim_space()
	if t.len == 0 {
		return cur
	}
	if cur.len == 0 {
		return normalize_agent_tool_call_name(t)
	}
	// Never blindly append extra text or call-id boundaries onto an already-complete valid tool name.
	if is_known_agent_tool_name(cur) {
		return cur
	}
	// If concatenating forms a valid prefix of any known tool name (e.g. "save_" + "s" -> "save_s"
	// for "save_skill"), always concatenate so repeated-prefix subword tokens are never dropped.
	if is_prefix_of_known_agent_tool_name(cur + t) {
		return normalize_agent_tool_call_name(cur + t)
	}
	if t == cur {
		return cur
	}
	// Cumulative name streaming (e.g. "inspect_" then "inspect_result").
	if t.starts_with(cur) {
		return normalize_agent_tool_call_name(t)
	}
	// Ignore shorter prefix repeats.
	if cur.starts_with(t) {
		return cur
	}
	return normalize_agent_tool_call_name(cur + t)
}
