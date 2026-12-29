// Preprocessor preview, diffusion edit, and upscale tool executors for the Agentic Image Edit Session.
module image_agent
import server.image_agent.critic
import server.infra
import server.wire

import diffusion.core
import diffusion.engine
import diffusion.imaging
import encoding.base64
import json2
import math
import media

pub fn resolve_agent_controlnet_catalog_names(units []core.ControlNetUnit, catalog []engine.ControlNetInfo) ![]core.ControlNetUnit {
	if units.len == 0 || catalog.len == 0 {
		return units
	}
	mut assets := []media.AssetEntry{cap: catalog.len}
	mut avail := []string{cap: catalog.len}
	for c in catalog {
		assets << media.AssetEntry{
			name: c.name
			path: c.path
		}
		if avail.len < 12 {
			avail << c.name
		}
	}
	mut out := []core.ControlNetUnit{cap: units.len}
	for u in units {
		q := u.model.trim_space()
		matched := engine.match_role_asset_entry(assets, q) or {
			return error('controlnet "${q}" not found in catalog. Available controlnets: [${avail.join(', ')}]')
		}
		out << core.ControlNetUnit{
			...u
			model: matched.name
		}
	}
	return out
}

pub fn resolve_agent_lora_catalog_names(units []core.LoraUnit, catalog []engine.LoraInfo) ![]core.LoraUnit {
	if units.len == 0 || catalog.len == 0 {
		return units
	}
	mut assets := []media.AssetEntry{cap: catalog.len}
	mut avail := []string{cap: catalog.len}
	for l in catalog {
		assets << media.AssetEntry{
			name: l.name
			path: l.path
		}
		if avail.len < 12 {
			avail << l.name
		}
	}
	mut out := []core.LoraUnit{cap: units.len}
	for u in units {
		q := u.name.trim_space()
		matched := engine.match_role_asset_entry(assets, q) or {
			return error('lora "${q}" not found in catalog. Available loras: [${avail.join(', ')}]')
		}
		out << core.LoraUnit{
			...u
			name: matched.name
		}
	}
	return out
}

fn exec_agent_preprocessor_preview(mut irh ImageAgentRouteState, mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64) ImageAgentToolOutcome {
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
	kind := core.parse_preprocessor_kind(pre_str) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid_preprocessor')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_preprocessor'
			result_json: '{"ok":false,"error_code":"invalid_preprocessor","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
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
	defaults_pp := core.PreprocParams{}
	mut low_thresh := defaults_pp.low_thresh
	mut high_thresh := defaults_pp.high_thresh
	if v := args_map['low_thresh'] {
		if v !is json2.Null {
			lt := v.f64()
			if !infra.json_any_is_num(v) || math.is_nan(lt) || math.is_inf(lt, 0) || lt < 0.0 || lt > 1.0 {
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
			if !infra.json_any_is_num(v) || math.is_nan(ht) || math.is_inf(ht, 0) || ht < 0.0 || ht > 1.0 {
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
	params := core.PreprocParams{
		invert:        if v := args_map['invert'] { v.bool() } else { false }
		dilate_radius: if v := args_map['dilate_radius'] {
			if infra.json_any_is_num(v) && v.int() >= 0 { v.int() } else { defaults_pp.dilate_radius }
		} else {
			defaults_pp.dilate_radius
		}
		threshold:     if v := args_map['threshold'] {
			if infra.json_any_is_num(v) && v.int() >= 0 && v.int() <= 255 {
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
			if infra.json_any_is_num(v) && !math.is_nan(v.f64()) && !math.is_inf(v.f64(), 0)
				&& v.f64() > 0.0 {
				f32(v.f64())
			} else {
				defaults_pp.gain
			}
		} else {
			defaults_pp.gain
		}
		blur_radius:   if v := args_map['blur_radius'] {
			if infra.json_any_is_num(v) && v.int() >= 0 { v.int() } else { defaults_pp.blur_radius }
		} else {
			defaults_pp.blur_radius
		}
	}
	if irh.preprocess_image_fn == unsafe { nil } {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'image_engine_unavailable'
			result_json: '{"ok":false,"error_code":"image_engine_unavailable"}'
			summary:     'Image engine unavailable'
		}
	}
	if agent_interrupt_epoch(irh) != entry_epoch {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'cancelled'
			result_json: '{"ok":false,"error_code":"cancelled"}'
			summary:     'Cancelled before preprocess'
		}
	}
	enc_data, err_code, err_detail := irh.preprocess_image_fn(img_b64, kind, params, entry_epoch) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'preprocess_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'preprocess_failed'
			result_json: '{"ok":false,"error_code":"preprocess_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Preprocessor failed: ${detail}'
		}
	}
	if err_code.len > 0 {
		detail := infra.sanitize_agent_error_detail(err_detail, err_code)
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err_code
			result_json: '{"ok":false,"error_code":${wire.jstr(err_code)},"detail":${wire.jstr(detail)}}'
			summary:     'Preprocessor ${err_code}'
		}
	}
	dec := imaging.decode_image(enc_data) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Decode preview failed: ${detail}'
		}
	}
	rgba := imaging.to_rgba_u8(dec) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Convert preview RGBA failed: ${detail}'
		}
	}
	label := json_opt_str(args_map, 'label', 'Preview: ${pre_str}')
	s.mu.@lock()
	staged := s.stage_layer(label, 'preview', rgba, dec.width, dec.height, parent_id) or {
		s.mu.unlock()
		detail := infra.sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${wire.jstr(err.msg())},"detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Failed to stage preview: ${detail}'
		}
	}
	s.mu.unlock()
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"staged_layer_id":${wire.jstr(staged.layer_id)},"kind":"preview","preprocessor":${wire.jstr(pre_str)},"width":${staged.width},"height":${staged.height},"next_step":"Preview staged; continue with the requested edit unless only a preview was requested."}'
		summary:      'Staged ${pre_str} preview ${staged.layer_id}'
	}
}


fn exec_agent_diffusion_edit(mut irh ImageAgentRouteState, mut s ImageAgentSession, args_map map[string]json2.Any, entry_epoch i64) ImageAgentToolOutcome {
	source_layer_id := json_opt_str(args_map, 'source_layer_id', '').trim_space()
	ignore_selection := if v := args_map['ignore_selection'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	s.mu.@lock()
	if critic.agent_grounding_required(s) {
		blocked := critic.agent_grounding_block_outcome(s)
		s.mu.unlock()
		return blocked
	}
	img_b64, pre_rgba, w, h, parent_id := resolve_agent_source_layer_locked(mut s, source_layer_id) or {
		avail_ids := critic.agent_valid_layer_ids_json_locked(s)
		s.mu.unlock()
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'layer_not_found'
			result_json: '{"ok":false,"error_code":"layer_not_found","source_layer_id":${wire.jstr(source_layer_id)},"available_layer_ids":${avail_ids}}'
			summary:     'Source layer not found: ${source_layer_id}'
		}
	}
	active_model := s.active_model
	orig_img_b64 := if s.original_image_b64.len > 0 {
		s.original_image_b64
	} else {
		s.base_image_b64
	}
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
		_ = agent_decode_selection_mask(irh, chosen_mask, w, h) or {
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'mask_dimension_mismatch'
				result_json: '{"ok":false,"error_code":"mask_dimension_mismatch","reason":${wire.jstr(err.msg())}}'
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
			if !infra.json_any_is_num(v) || math.is_nan(wv) || math.is_inf(wv, 0) || wv <= 0.0
				|| wv > f64(max_i32) || int(wv) <= 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_dimensions'
					result_json: '{"ok":false,"error_code":"invalid_dimensions","field":"width"}'
					summary:     'Diffusion edit received invalid width'
				}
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
			if !infra.json_any_is_num(v) || math.is_nan(hv) || math.is_inf(hv, 0) || hv <= 0.0
				|| hv > f64(max_i32) || int(hv) <= 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_dimensions'
					result_json: '{"ok":false,"error_code":"invalid_dimensions","field":"height"}'
					summary:     'Diffusion edit received invalid height'
				}
			}
			req_h = int(hv)
			if req_h < 64 {
				req_h = 64
				dim_clamped = true
			}
		}
	}
	studio_ov := get_agent_studio_overrides(mut irh.agent_overrides, s.session_id)
	has_req_loras := if lv := args_map['loras'] { lv !is json2.Null } else { false }
	raw_req_loras := if has_req_loras {
		parse_agent_diffusion_loras(args_map) or {
			detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid_loras')
			return ImageAgentToolOutcome{
				ok:          false
				error_code:  'invalid_loras'
				result_json: '{"ok":false,"error_code":"invalid_loras","reason":${wire.jstr(detail)}}'
				summary:     'Invalid loras argument'
			}
		}
	} else {
		studio_ov.loras
	}
	requested_model := json_opt_str(args_map, 'model', '').trim_space()
	if irh.resolve_diff_model_fn == unsafe { nil } {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'image_engine_unavailable'
			result_json: '{"ok":false,"error_code":"image_engine_unavailable"}'
			summary:     'Image engine unavailable'
		}
	}
	if agent_interrupt_epoch(irh) != entry_epoch {
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'cancelled'
			result_json: '{"ok":false,"error_code":"cancelled"}'
			summary:     'Cancelled before diffusion edit'
		}
	}
	model_name, resolved_arch, prev_loaded_model, avail_models_json, res_err := irh.resolve_diff_model_fn(requested_model, active_model)
	if res_err.len > 0 {
		bad_model := if requested_model.len > 0 { requested_model } else { active_model }
		detail := infra.sanitize_agent_error_detail(res_err, 'model_not_loaded')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'model_not_loaded'
			result_json: '{"ok":false,"error_code":"model_not_loaded","requested_model":${wire.jstr(bad_model)},"loaded_model":${wire.jstr(prev_loaded_model)},"available_models":${avail_models_json},"detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Diffusion edit failed (model_not_loaded): ${detail}'
		}
	}
	arch_hint := if resolved_arch.len > 0 {
		resolved_arch
	} else {
		agent_lookup_model_arch(irh, model_name)
	}
	defs := core.recommended_image_defaults(model_name, arch_hint)
	extra := parse_agent_diffusion_extra_opts(args_map, &defs) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid_diffusion_params')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_diffusion_params'
			result_json: '{"ok":false,"error_code":"invalid_diffusion_params","reason":${wire.jstr(detail)}}'
			summary:     'Invalid diffusion params: ${detail}'
		}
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
			if infra.json_any_is_num(v) && !math.is_nan(f64(sv)) && !math.is_inf(f64(sv), 0) && sv > 0.0
				&& sv <= 1.0 {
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
		if png_bytes := imaging.encode_png(pre_rgba, w, h, 4) {
			cn_src_b64 = base64.encode(png_bytes)
		}
	}
	mut cn_args_map := args_map.clone()
	if cv := args_map['controlnets'] {
		if cv is []json2.Any {
			mut resolved_items := []json2.Any{cap: cv.as_array().len}
			mut cn_err := ''
			mut cn_err_code := 'invalid_diffusion_params'
			for item in cv.as_array() {
				if item !is map[string]json2.Any {
					resolved_items << item
					continue
				}
				mut cm := item.as_map().clone()
				img_ref := json_opt_str(cm, 'image_b64', '').trim_space()
				src_ref := json_opt_str(cm, 'source', '').trim_space()
				mut layer_ref := ''
				if img_ref.len > 0 && img_ref.len <= 16
					&& (img_ref == 'base' || (img_ref.starts_with('S') && img_ref.len >= 2)) {
					layer_ref = img_ref
				} else if img_ref.len == 0 && src_ref.len > 0
					&& src_ref.to_lower() !in ['original', 'working'] {
					layer_ref = src_ref
				}
				if layer_ref.len > 0 {
					s.mu.@lock()
					l_b64, l_rgba, l_w, l_h, _ := resolve_agent_source_layer_locked(mut s, layer_ref) or {
						avail_ids := critic.agent_valid_layer_ids_json_locked(s)
						s.mu.unlock()
						return ImageAgentToolOutcome{
							ok:          false
							error_code:  'layer_not_found'
							result_json: '{"ok":false,"error_code":"layer_not_found","controlnet_source":${wire.jstr(layer_ref)},"available_layer_ids":${avail_ids}}'
							summary:     'ControlNet source layer not found: ${layer_ref}'
						}
					}
					s.mu.unlock()
					mut resolved_b64 := l_b64
					if resolved_b64.trim_space().len == 0 && l_w > 0 && l_h > 0
						&& l_rgba.len >= l_w * l_h * 4 {
						if png_bytes := imaging.encode_png(l_rgba, l_w, l_h, 4) {
							resolved_b64 = base64.encode(png_bytes)
						}
					}
					if resolved_b64.trim_space().len == 0 {
						cn_err = 'controlnet source layer "${layer_ref}" has no image payload'
						cn_err_code = 'invalid_diffusion_params'
						break
					}
					cm['image_b64'] = json2.Any(resolved_b64)
				}
				resolved_items << json2.Any(cm)
			}
			if cn_err.len > 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  cn_err_code
					result_json: '{"ok":false,"error_code":${wire.jstr(cn_err_code)},"reason":${wire.jstr(cn_err)}}'
					summary:     'Invalid controlnet params: ${cn_err}'
				}
			}
			cn_args_map['controlnets'] = json2.Any(resolved_items)
		}
	}
	raw_req_cns := resolve_agent_diffusion_controlnets(cn_args_map, studio_ov, client_cns_json,
		cn_src_b64, orig_img_b64) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'invalid_diffusion_params')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'invalid_diffusion_params'
			result_json: '{"ok":false,"error_code":"invalid_diffusion_params","reason":${wire.jstr(detail)}}'
			summary:     'Invalid controlnet params: ${detail}'
		}
	}
	req_loras := resolve_agent_lora_catalog_names(raw_req_loras, if irh.diffusion_list_loras_fn != unsafe { nil } {
		irh.diffusion_list_loras_fn()
	} else {
		[]engine.LoraInfo{}
	}) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'lora_not_found')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'lora_not_found'
			result_json: '{"ok":false,"error_code":"lora_not_found","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Diffusion edit failed (lora_not_found): ${detail}'
		}
	}
	req_cns := resolve_agent_controlnet_catalog_names(raw_req_cns, if irh.diffusion_list_cns_fn != unsafe { nil } {
		irh.diffusion_list_cns_fn()
	} else {
		[]engine.ControlNetInfo{}
	}) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'controlnet_not_found')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'controlnet_not_found'
			result_json: '{"ok":false,"error_code":"controlnet_not_found","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Diffusion edit failed (controlnet_not_found): ${detail}'
		}
	}
	base_req := core.ImageGenRequest{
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
	args_sig := critic.build_agent_op_args_sig(args_map, chosen_mask)
	timeout_ms := if irh.get_gen_timeout_ms_fn != unsafe { nil } {
		irh.get_gen_timeout_ms_fn()
	} else {
		i64(300_000)
	}
	if irh.begin_gen_watchdog_fn != unsafe { nil } {
		irh.begin_gen_watchdog_fn(timeout_ms)
	}
	mut res := engine.ImageGenResult{}
	mut has_err := false
	mut raw_err := ''
	if is_t2i {
		if irh.diffusion_generate_fn != unsafe { nil } {
			res = irh.diffusion_generate_fn(&base_req) or {
				has_err = true
				raw_err = err.msg()
				engine.ImageGenResult{}
			}
		} else {
			has_err = true
			raw_err = 'image_engine_unavailable'
		}
	} else {
		if irh.diffusion_edit_fn != unsafe { nil } {
			res = irh.diffusion_edit_fn(core.ImageEditRequest{
				base:             base_req
				image_b64:        img_b64
				mask_b64:         chosen_mask
				strength:         strength
				mask_feather:     extra.mask_feather
				invert_mask:      extra.invert_mask
				inpaint_fill:     extra.inpaint_fill
				inpaint_full_res: extra.inpaint_full_res
			}) or {
				has_err = true
				raw_err = err.msg()
				engine.ImageGenResult{}
			}
		} else {
			has_err = true
			raw_err = 'image_engine_unavailable'
		}
	}
	if has_err {
		timed_out, cancelled := if irh.end_gen_watchdog_fn != unsafe { nil } {
			irh.end_gen_watchdog_fn(true, raw_err)
		} else {
			false, false
		}
		if irh.update_health_snap_fn != unsafe { nil } {
			irh.update_health_snap_fn()
		}
		code := if timed_out {
			'image_generation_timeout'
		} else if cancelled {
			'image_generation_cancelled'
		} else {
			'image_edit_failed'
		}
		detail := infra.sanitize_agent_error_detail(raw_err, code)
		s.mu.@lock()
		rw := critic.check_and_record_failed_op(mut s, 'run_diffusion_edit', args_sig, true)
		s.mu.unlock()
		warn_kv := if rw.len > 0 { ',"retry_warning":${wire.jstr(rw)}' } else { '' }
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  code
			result_json: '{"ok":false,"error_code":${wire.jstr(code)},"detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}${warn_kv}}'
			summary:     'Diffusion edit failed (${code}): ${detail}'
		}
	}
	timed_out, _ := if irh.end_gen_watchdog_fn != unsafe { nil } {
		irh.end_gen_watchdog_fn(false, '')
	} else {
		false, false
	}
	cur_active_model := if irh.diffusion_active_model_fn != unsafe { nil } {
		irh.diffusion_active_model_fn()
	} else {
		''
	}
	if model_name != prev_loaded_model || cur_active_model != prev_loaded_model {
		if irh.update_catalog_snap_fn != unsafe { nil } {
			irh.update_catalog_snap_fn()
		}
	} else if irh.update_health_snap_fn != unsafe { nil } {
		irh.update_health_snap_fn()
	}
	if timed_out || res.images.len == 0 {
		code := if timed_out { 'image_generation_timeout' } else { 'empty_image_result' }
		s.mu.@lock()
		rw := critic.check_and_record_failed_op(mut s, 'run_diffusion_edit', args_sig, true)
		s.mu.unlock()
		warn_kv := if rw.len > 0 { ',"retry_warning":${wire.jstr(rw)}' } else { '' }
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  code
			result_json: '{"ok":false,"error_code":${wire.jstr(code)}${warn_kv}}'
			summary:     'Diffusion edit returned no output'
		}
	}
	dec := imaging.decode_image(res.images[0].data) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Failed to decode diffusion output: ${detail}'
		}
	}
	rgba := imaging.to_rgba_u8(dec) or {
		detail := infra.sanitize_agent_error_detail(err.msg(), 'decode_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  'decode_failed'
			result_json: '{"ok":false,"error_code":"decode_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Failed to convert diffusion output: ${detail}'
		}
	}
	label := json_opt_str(args_map, 'label', 'Diffusion Edit')
	mask_rgba := critic.decode_agent_mask_rgba_with_fn(chosen_mask, w, h, irh.decode_selection_mask_fn)
	pdiff := if !is_t2i && dec.width == w && dec.height == h {
		critic.compute_agent_pixel_diff(pre_rgba, rgba, mask_rgba, w, h)
	} else {
		critic.AgentPixelDiffMetrics{}
	}
	s.mu.@lock()
	if model_name.len > 0 && s.active_model != model_name {
		s.active_model = model_name
	}
	base_w := s.base_width
	base_h := s.base_height
	staged := s.stage_layer(label, 'image', rgba, dec.width, dec.height, parent_id) or {
		s.mu.unlock()
		detail := infra.sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${wire.jstr(err.msg())},"detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
			summary:     'Failed to stage diffusion output: ${detail}'
		}
	}
	if !pdiff.is_noop {
		s.canvas_epoch++
		s.stale_tracker.mark_mutated(s.canvas_epoch)
		s.edits_since_inspect++
	}
	retry_warn := critic.check_and_record_failed_op(mut s, 'run_diffusion_edit', args_sig, pdiff.is_noop)
	state_id := s.canvas_state_id()
	s.diffusion_calls++
	diff_calls_used := s.diffusion_calls
	s.clear_stale_masks_on_dim_change(dec.width, dec.height, w, h)
	studio_state := build_agent_studio_state_json(mut irh, s)
	s.mu.unlock()
	diff_fields := critic.format_staged_diff_fields_json(&staged, base_w, base_h)
	pdiff_fields := critic.format_agent_pixel_diff_json(&pdiff)
	warn_kv := if retry_warn.len > 0 { ',"retry_warning":${wire.jstr(retry_warn)}' } else { '' }
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"state_id":${wire.jstr(state_id)},"staged_layer_id":${wire.jstr(staged.layer_id)},"source_layer_id":${wire.jstr(parent_id)},"width":${staged.width},"height":${staged.height},"seed":${res.seed},"steps":${steps},"cfg_scale":${cfg_sc:.2f},"is_distilled":${defs.is_distilled},"params_clamped":${params_clamped},"diffusion_calls_used":${diff_calls_used},${diff_fields},${pdiff_fields}${warn_kv},"studio_state":${studio_state}}'
		summary:      'Staged diffusion edit ${staged.layer_id}'
	}
}

fn exec_agent_upscale_detail(mut irh ImageAgentRouteState, mut s ImageAgentSession, args_map map[string]json2.Any) ImageAgentToolOutcome {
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
		} else if !infra.json_any_is_num(v) {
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
	if dst_w <= 0 || dst_h <= 0 || dst_w > imaging.max_postproc_api_dim || dst_h > imaging.max_postproc_api_dim
		|| i64(dst_w) * i64(dst_h) > imaging.max_postproc_api_pixels {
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
			if !infra.json_any_is_num(gs) || gs.i64() < 0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_grain_seed'
					result_json: '{"ok":false,"error_code":"invalid_grain_seed"}'
					summary:     'Invalid grain_seed'
				}
			}
			grain_seed = u64(gs.i64())
		}
	}
	mut cur := core.DecodedPixels{
		pixels:   rgba
		width:    w
		height:   h
		channels: 4
	}
	if dst_w != w || dst_h != h {
		cur = if resampler == 'bicubic' {
			imaging.resize_bicubic(&cur, dst_w, dst_h) or {
				detail := infra.sanitize_agent_error_detail(err.msg(), 'resize_failed')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'resize_failed'
					result_json: '{"ok":false,"error_code":"resize_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
					summary:     'Upscale resize failed: ${detail}'
				}
			}
		} else {
			imaging.resize_lanczos3(&cur, dst_w, dst_h) or {
				detail := infra.sanitize_agent_error_detail(err.msg(), 'resize_failed')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'resize_failed'
					result_json: '{"ok":false,"error_code":"resize_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
					summary:     'Upscale resize failed: ${detail}'
				}
			}
		}
	}
	if auto_lv := args_map['auto_levels'] {
		if auto_lv.bool() {
			cur = imaging.apply_auto_levels(&cur) or {
				detail := infra.sanitize_agent_error_detail(err.msg(), 'auto_levels_failed')
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'auto_levels_failed'
					result_json: '{"ok":false,"error_code":"auto_levels_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
					summary:     'Auto levels failed: ${detail}'
				}
			}
		}
	}
	if sh := args_map['sharpen_amount'] {
		if sh !is json2.Null {
			amt := if infra.json_any_is_num(sh) { f32(sh.f64()) } else { f32(-1.0) }
			if math.is_nan(f64(amt)) || math.is_inf(f64(amt), 0) || amt < 0.0 || amt > 4.0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_sharpen_amount'
					result_json: '{"ok":false,"error_code":"invalid_sharpen_amount"}'
					summary:     'Invalid sharpen_amount'
				}
			}
			if amt > 0.0 {
				cur = imaging.apply_unsharp_mask(&cur, amt, 1, 0) or {
					detail := infra.sanitize_agent_error_detail(err.msg(), 'sharpen_failed')
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'sharpen_failed'
						result_json: '{"ok":false,"error_code":"sharpen_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
						summary:     'Unsharp mask failed: ${detail}'
					}
				}
			}
		}
	}
	if ca := args_map['cas_amount'] {
		if ca !is json2.Null {
			amt := if infra.json_any_is_num(ca) { f32(ca.f64()) } else { f32(-1.0) }
			if math.is_nan(f64(amt)) || math.is_inf(f64(amt), 0) || amt < 0.0 || amt > 1.0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_cas_amount'
					result_json: '{"ok":false,"error_code":"invalid_cas_amount"}'
					summary:     'Invalid cas_amount'
				}
			}
			if amt > 0.0 {
				cur = imaging.apply_cas_sharpen(&cur, amt) or {
					detail := infra.sanitize_agent_error_detail(err.msg(), 'cas_sharpen_failed')
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'cas_sharpen_failed'
						result_json: '{"ok":false,"error_code":"cas_sharpen_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
						summary:     'CAS sharpen failed: ${detail}'
					}
				}
			}
		}
	}
	if gi := args_map['grain_intensity'] {
		if gi !is json2.Null {
			intensity := if infra.json_any_is_num(gi) { f32(gi.f64()) } else { f32(-1.0) }
			if math.is_nan(f64(intensity)) || math.is_inf(f64(intensity), 0) || intensity < 0.0
				|| intensity > 1.0 {
				return ImageAgentToolOutcome{
					ok:          false
					error_code:  'invalid_grain_intensity'
					result_json: '{"ok":false,"error_code":"invalid_grain_intensity"}'
					summary:     'Invalid grain_intensity'
				}
			}
			if intensity > 0.0 {
				mut sat_mix := f32(0.5)
				if sm := args_map['grain_saturation_mix'] {
					if sm !is json2.Null {
						sv := if infra.json_any_is_num(sm) { f32(sm.f64()) } else { f32(-1.0) }
						if math.is_nan(f64(sv)) || math.is_inf(f64(sv), 0) || sv < 0.0 || sv > 1.0 {
							return ImageAgentToolOutcome{
								ok:          false
								error_code:  'invalid_grain_saturation_mix'
								result_json: '{"ok":false,"error_code":"invalid_grain_saturation_mix"}'
								summary:     'Invalid grain_saturation_mix'
							}
						}
						sat_mix = sv
					}
				}
				cur = imaging.apply_film_grain(&cur, intensity, sat_mix, grain_seed) or {
					detail := infra.sanitize_agent_error_detail(err.msg(), 'film_grain_failed')
					return ImageAgentToolOutcome{
						ok:          false
						error_code:  'film_grain_failed'
						result_json: '{"ok":false,"error_code":"film_grain_failed","detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
						summary:     'Film grain failed: ${detail}'
					}
				}
			}
		}
	}
	label := json_opt_str(args_map, 'label', 'Upscale ${dst_w}x${dst_h}')
	mask_rgba := critic.decode_agent_mask_rgba_with_fn(active_mask_b64, w, h, irh.decode_selection_mask_fn)
	pdiff := if cur.width == w && cur.height == h {
		critic.compute_agent_pixel_diff(rgba, cur.pixels, mask_rgba, w, h)
	} else {
		critic.AgentPixelDiffMetrics{}
	}
	s.mu.@lock()
	staged := s.stage_layer(label, 'image', cur.pixels, cur.width, cur.height, parent_id) or {
		s.mu.unlock()
		detail := infra.sanitize_agent_error_detail(err.msg(), 'stage_layer_failed')
		return ImageAgentToolOutcome{
			ok:          false
			error_code:  err.msg()
			result_json: '{"ok":false,"error_code":${wire.jstr(err.msg())},"detail":${wire.jstr(detail)},"reason":${wire.jstr(detail)}}'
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
	studio_state := build_agent_studio_state_json(mut irh, s)
	s.mu.unlock()
	pdiff_fields := critic.format_agent_pixel_diff_json(&pdiff)
	return ImageAgentToolOutcome{
		ok:           true
		staged_layer: staged
		result_json:  '{"ok":true,"state_id":${wire.jstr(state_id)},"staged_layer_id":${wire.jstr(staged.layer_id)},"width":${staged.width},"height":${staged.height},${pdiff_fields},"studio_state":${studio_state}}'
		summary:      'Staged upscale ${staged.layer_id} (${staged.width}x${staged.height})'
	}
}
