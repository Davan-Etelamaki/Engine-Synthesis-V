// OpenAI tool schemas and canonical op schema helpers for the Agentic Image Edit Session.
module image_agent
import server.infra
import server.web_tools
import server.wire

import diffusion.core
import diffusion.engine
import diffusion.ops
import diffusion.preproc
import math
import json2

pub fn canonical_agent_op_names(sel_only bool) []string {
	mut out := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if !spec.server_exec {
			continue
		}
		if sel_only && !spec.op.starts_with('sel.') && !spec.op.starts_with('mask.') {
			continue
		}
		out << spec.op
	}
	return out
}

pub fn canonical_agent_op_enum_json(sel_only bool) string {
	names := canonical_agent_op_names(sel_only)
	mut quoted := []string{cap: names.len}
	for name in names {
		quoted << wire.jstr(name)
	}
	return '[${quoted.join(',')}]'
}

pub fn canonical_agent_client_op_names() []string {
	mut out := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if !spec.server_exec {
			out << spec.op
		}
	}
	return out
}

pub fn canonical_agent_client_op_enum_json() string {
	names := canonical_agent_client_op_names()
	mut quoted := []string{cap: names.len}
	for name in names {
		quoted << wire.jstr(name)
	}
	return '[${quoted.join(',')}]'
}

pub fn canonical_agent_preprocessor_enum_json() string {
	infos := preproc.all_preprocessors()
	mut quoted := []string{cap: infos.len}
	for info in infos {
		if info.name.trim_space().to_lower() == 'none' {
			continue
		}
		quoted << wire.jstr(info.name)
	}
	return '[${quoted.join(',')}]'
}

pub fn canonical_agent_op_reference_text(sel_only bool) string {
	mut parts := []string{}
	for spec in ops.canonical_image_op_schemas() {
		if !spec.server_exec {
			continue
		}
		if sel_only && !spec.op.starts_with('sel.') && !spec.op.starts_with('mask.') {
			continue
		}
		mut meta := []string{}
		if spec.modes.len > 0 {
			meta << 'modes=${spec.modes.join('|')}'
		}
		if spec.numeric_params.len > 0 {
			meta << 'params=${spec.numeric_params.join(',')}'
		}
		if meta.len > 0 {
			parts << '${spec.op}(${meta.join(';')})'
		} else {
			parts << spec.op
		}
	}
	return parts.join(', ')
}

pub fn image_agent_op_item_extra_props_json() string {
	return '"color":{"description":"Color as #RGB, #RRGGBB, #RRGGBBAA hex string or [r,g,b,a] 0..255 array."},' +
		'"color2":{"description":"Secondary color as #RGB, #RRGGBB, #RRGGBBAA hex string or [r,g,b,a] 0..255 array."},' +
		'"points":{"type":"array","description":"Normalized [x,y] point list.","items":{"type":"array","items":{"type":"number"}}},' +
		'"strokes":{"type":"array","description":"Brush/liquify stroke list.","items":{"type":"object"}},' +
		'"stops":{"type":"array","description":"Gradient color stops.","items":{"type":"object"}},' +
		'"curve_r":{"type":"array","description":"Red channel curve control points.","items":{"type":"array","items":{"type":"number"}}},' +
		'"curve_g":{"type":"array","description":"Green channel curve control points.","items":{"type":"array","items":{"type":"number"}}},' +
		'"curve_b":{"type":"array","description":"Blue channel curve control points.","items":{"type":"array","items":{"type":"number"}}},' +
		'"mask_b_b64":{"type":"string","description":"Base64 PNG second mask for sel.bool."},' +
		'"invert":{"type":"boolean","description":"Invert selection mask."},' +
		'"contiguous":{"type":"boolean","description":"Restrict magic wand/fill to contiguous pixels."},' +
		'"use_selection":{"type":"boolean","description":"Restrict op execution to the active selection mask."}'
}

pub fn image_agent_tool_schemas_json_ex(enable_web_search bool, enable_web_fetch bool) string {
	det_enum := canonical_agent_op_enum_json(false)
	sel_enum := canonical_agent_op_enum_json(true)
	client_enum := canonical_agent_client_op_enum_json()
	pre_enum := canonical_agent_preprocessor_enum_json()
	extra_op_props := image_agent_op_item_extra_props_json()
	mut web_tail := ''
	web_entries := web_tools.canonical_web_tool_schema_entries(enable_web_search, enable_web_fetch)
	if web_entries.len > 0 {
		web_tail = ',' + web_entries.join(',')
	}
	det_desc := 'Apply deterministic server pixel ops via the canonical op batch executor and stage a new layer. Valid ops: ' +
		canonical_agent_op_reference_text(false) +
		'. Units: normalized [0..1] coordinates/regions, signed [-1..1] tone/color adjustments (e.g. exposure, contrast, saturation, lightness). Each item requires {"op":"<name>"} and accepts optional "mode", extended fields (color, color2, points, strokes, stops, curve_r, curve_g, curve_b, mask_b_b64, invert, contiguous, use_selection), and numeric fields either inside "params" or at top level (e.g. {"op":"tone.hsl","params":{"saturation":0.2}}).'
	sel_desc := 'Build, refine, or clear (sel.modify mode="clear"|"none") a selection mask using canonical sel.* and mask.* ops. Valid ops: ' +
		canonical_agent_op_reference_text(true) +
		'. Units: normalized [0..1] coordinates/regions/points, pixel radii for grow/shrink/feather. Each item requires {"op":"<name>"} and accepts optional "mode", extended fields (color, color2, points, strokes, stops, mask_b_b64, invert, contiguous, use_selection), and numeric fields either inside "params" or at top level.'
	layer_ops_desc := 'Apply live browser layer stack mutations (stack.create, stack.update, stack.delete, stack.reorder, stack.duplicate, stack.merge, stack.clip_mask, stack.mask_attach, stack.align, style.clear, draw.text, svg) on the active client layer stack. Client-only operations are queued to run after server pixel edits.'
	blend_enum := '["normal","dissolve","darken","multiply","color-burn","linear-burn","darker-color","lighten","screen","color-dodge","linear-dodge","lighter-color","overlay","soft-light","hard-light","vivid-light","linear-light","pin-light","hard-mix","difference","exclusion","subtract","divide","hue","saturation","color","luminosity"]'
	ctrl_desc := 'Emit a structured interactive studio UI action to update controls, prompts, ControlNet settings, compare view, client undo/redo history, named snapshots, mask, or export dialog. ' +
		'Model switching uses run_diffusion_edit(model=...) or control_studio(action="set_params", params={"model": ...}). ' +
		'params keys per action: ' +
		'set_params={steps,cfg_scale,strength,sampler,scheduler,seed,model,width,height,clip_skip,batch_size}; ' +
		'set_prompt={prompt,negative_prompt}; ' +
		'set_controlnet={enabled,model,preprocessor,weight,guidance_start,guidance_end,invert,clear}; ' +
		'apply_scan_to_art={threshold,denoise}; ' +
		'toggle_compare={enabled,mode}; ' +
		'undo={}, redo={}, flatten={}, clear_mask={}, open_export={format}; ' +
		'snapshot_save={name}, snapshot_restore={name}, snapshot_list={}.'
	return '[' +
		'{"type":"function","function":{"name":"list_assets","description":"List available diffusion models, ControlNets, LoRAs, and preprocessors with readiness flags.","parameters":{"type":"object","properties":{}}}},' +
		'{"type":"function","function":{"name":"inspect_layer_stack","description":"Inspect the base image dimensions, mask status, client layer summary, client undo/redo depth, and all staged layers in this session.","parameters":{"type":"object","properties":{}}}},' +
		'{"type":"function","function":{"name":"analyze_image_region","description":"Compute RGB/luma mean, std, min, and max statistics for a normalized [0..1] region (via region=[x0,y0,x1,y1] or x1,y1,x2,y2) on base or a staged layer_id, always returning a pre-flight quality_audit (clipped shadows/highlights, color cast, warnings) and optional sampled_color at sample_point [x,y].","parameters":{"type":"object","properties":{"region":{"type":"array","minItems":4,"maxItems":4,"items":{"type":"number","minimum":0,"maximum":1},"description":"Normalized [x0,y0,x1,y1] region in [0..1] (alias for x1,y1,x2,y2)."},"x1":{"type":"number","minimum":0,"maximum":1},"y1":{"type":"number","minimum":0,"maximum":1},"x2":{"type":"number","minimum":0,"maximum":1},"y2":{"type":"number","minimum":0,"maximum":1},"sample_point":{"type":"array","minItems":2,"maxItems":2,"items":{"type":"number","minimum":0,"maximum":1},"description":"Optional normalized [x,y] point in [0..1] to sample exact mean RGB/hex color."},"sample_radius":{"type":"integer","minimum":0,"maximum":8,"description":"Optional pixel radius (0..8, default 1) around sample_point for color averaging."},"layer_id":{"type":"string","description":"Target layer: base or staged layer ID (e.g. S1). Defaults to current working image."}}}}},' +
		'{"type":"function","function":{"name":"run_deterministic_ops","description":${wire.jstr(det_desc)},"parameters":{"type":"object","required":["ops"],"properties":{"label":{"type":"string"},"ops":{"type":"array","minItems":1,"items":{"type":"object","required":["op"],"additionalProperties":true,"properties":{"op":{"type":"string","enum":${det_enum}},"mode":{"type":"string"},"params":{"type":"object"},${extra_op_props}}}}}}}},' +
		'{"type":"function","function":{"name":"run_selection_mask","description":${wire.jstr(sel_desc)},"parameters":{"type":"object","required":["ops"],"properties":{"label":{"type":"string"},"ops":{"type":"array","minItems":1,"items":{"type":"object","required":["op"],"additionalProperties":true,"properties":{"op":{"type":"string","enum":${sel_enum}},"mode":{"type":"string"},"params":{"type":"object"},${extra_op_props}}}}}}}},' +
		'{"type":"function","function":{"name":"run_layer_ops","description":${wire.jstr(layer_ops_desc)},"parameters":{"type":"object","required":["ops"],"properties":{"ops":{"type":"array","minItems":1,"maxItems":32,"items":{"type":"object","required":["op"],"additionalProperties":true,"properties":{"op":{"type":"string","enum":${client_enum}},"target":{"type":"string"},"layer":{"type":"string"},"id":{"type":"string"},"name":{"type":"string"},"kind":{"type":"string"},"vis":{"type":"boolean"},"visible":{"type":"boolean"},"opac":{"type":"number","minimum":0,"maximum":1},"opacity":{"type":"number","minimum":0,"maximum":1},"blend":{"type":"string","enum":${blend_enum}},"clip":{"type":"boolean"},"on":{"type":"boolean"},"source":{"type":"string"},"feather":{"type":"number","minimum":0,"maximum":256},"invert":{"type":"boolean"},"with":{"type":"string"},"ref":{"type":"string"},"to_index":{"type":"integer","minimum":0},"direction":{"type":"string","enum":["up","down"]},"index":{"type":"integer"},"mask_shapes":{"type":"array","items":{"type":"object"}},"region":{"type":"array","minItems":4,"maxItems":4,"items":{"type":"number","minimum":0,"maximum":1}},"h":{"type":"string","enum":["left","center","right"]},"v":{"type":"string","enum":["top","middle","bottom"]},"margin":{"type":"number","minimum":0,"maximum":0.5},"x":{"type":"number","minimum":0,"maximum":1},"y":{"type":"number","minimum":0,"maximum":1},"font_size":{"type":"number","minimum":8,"maximum":256},"color":{"type":"string"},"fill":{"type":"string"},"text":{"type":"string"},"svg":{"type":"string"},"styles":{"type":"array","items":{"type":"object"}}}}}}}}},' +
		'{"type":"function","function":{"name":"run_preprocessor_preview","description":"Run a ControlNet preprocessor (canny, depth, normal, lineart, openpose, seg, etc.) and stage a preview layer.","parameters":{"type":"object","required":["preprocessor"],"properties":{"preprocessor":{"type":"string","enum":${pre_enum}},"label":{"type":"string"},"invert":{"type":"boolean"},"dilate_radius":{"type":"integer","minimum":0},"threshold":{"type":"integer","minimum":0,"maximum":255},"low_thresh":{"type":"number","minimum":0,"maximum":1},"high_thresh":{"type":"number","minimum":0,"maximum":1},"gain":{"type":"number","exclusiveMinimum":0},"blur_radius":{"type":"integer","minimum":0}}}}},' +
		'{"type":"function","function":{"name":"run_diffusion_edit","description":"Run a diffusion edit/inpaint pass using the active or specified model and stage the output layer. Bounds: strength in (0, 1], steps in [1, 100], cfg_scale in [0, 30].","parameters":{"type":"object","required":["prompt"],"properties":{"prompt":{"type":"string"},"negative_prompt":{"type":"string"},"model":{"type":"string"},"label":{"type":"string"},"source_layer_id":{"type":"string","description":"Optional source layer ID to branch from (e.g. base or S1). Defaults to current working image."},"ignore_selection":{"type":"boolean","description":"When true, ignore active selection and user mask for this diffusion pass (global edit)."},"strength":{"type":"number","exclusiveMinimum":0,"maximum":1,"description":"Denoising strength in (0, 1]. Default 0.70."},"steps":{"type":"integer","minimum":1,"maximum":100,"description":"Optional inference steps (omit to use the active model\u0027s recommended default; turbo/hyper/lightning distilled models expect ~4-8 steps and are clamped if over)."},"cfg_scale":{"type":"number","minimum":0,"maximum":30,"description":"Optional CFG scale (omit to use the active model\u0027s recommended default; distilled models use low CFG ~1.0-2.0 and are clamped if over)."},"width":{"type":"integer","minimum":64,"description":"Optional output width in pixels (defaults to current canvas width; snapped to model stride and capped at max_recommended_px)."},"height":{"type":"integer","minimum":64,"description":"Optional output height in pixels (defaults to current canvas height; snapped to model stride and capped at max_recommended_px)."},"seed":{"type":"integer"},"sampler":{"type":"string","description":"Optional sampler override (e.g. euler, euler_a, dpmpp_2m, dpmpp_2m_sde, dpmpp_sde, ddim, heun, lcm)."},"scheduler":{"type":"string","description":"Optional scheduler override (e.g. normal, karras, exponential, sgm_uniform, simple, ddim_uniform, beta, flow_match_turbo)."},"clip_skip":{"type":"integer","minimum":0,"maximum":4,"description":"Optional CLIP skip layer count (0..4)."},"nag_scale":{"type":"number","minimum":0,"maximum":20,"description":"Optional Normalized Attention Guidance scale (0..20)."},"inpaint_full_res":{"type":"boolean","description":"When true, crop and inpaint around the masked region at full resolution."},"inpaint_fill":{"type":"string","enum":["original","fill","fill_blur","latent_noise","latent_nothing"],"description":"Inpaint masked region fill initialization mode."},"mask_feather":{"type":"integer","minimum":0,"maximum":128,"description":"Optional mask feather radius in pixels (0..128, default 4)."},"invert_mask":{"type":"boolean","description":"When true, invert the active inpaint mask polarity."},"loras":{"type":"array","description":"Optional arch-matching LoRA adapters to apply (defaults to active studio LoRAs if omitted).","items":{"type":"object","required":["name"],"properties":{"name":{"type":"string"},"weight":{"type":"number","minimum":-2,"maximum":2},"text_weight":{"type":"number","minimum":-2,"maximum":2},"start_step":{"type":"number","minimum":0,"maximum":1},"end_step":{"type":"number","minimum":0,"maximum":1}}}},"controlnets":{"type":"array","description":"Optional arch-matching ControlNet units to apply (defaults to active studio ControlNets if omitted).","items":{"type":"object","required":["model"],"properties":{"model":{"type":"string"},"preprocessor":{"type":"string"},"source":{"type":"string","description":"Conditioning image source: original, working (default), or a staged layer ID (e.g. base, S1)."},"image_b64":{"type":"string","description":"Optional raw base64 PNG/JPEG conditioning image or a staged layer ID (e.g. base, S1)."},"weight":{"type":"number","minimum":0,"maximum":4},"guidance_start":{"type":"number","minimum":0,"maximum":1},"guidance_end":{"type":"number","minimum":0,"maximum":1},"enabled":{"type":"boolean"}}}}}}}},' +
		'{"type":"function","function":{"name":"run_upscale_detail","description":"Upscale and optionally apply auto-levels, unsharp-mask, CAS sharpening, or film grain, then stage the output layer. Bounds: scale in (0, 4].","parameters":{"type":"object","properties":{"scale":{"type":"number","exclusiveMinimum":0,"maximum":4,"description":"Resize scale factor in (0, 4]. Default 1.5."},"resampler":{"type":"string","enum":["lanczos3","bicubic"]},"auto_levels":{"type":"boolean"},"sharpen_amount":{"type":"number","minimum":0,"maximum":4},"cas_amount":{"type":"number","minimum":0,"maximum":1},"grain_intensity":{"type":"number","minimum":0,"maximum":1},"grain_saturation_mix":{"type":"number","minimum":0,"maximum":1},"grain_seed":{"type":"integer","minimum":0},"label":{"type":"string"}}}}},' +
		'{"type":"function","function":{"name":"control_studio","description":${wire.jstr(ctrl_desc)},"parameters":{"type":"object","required":["action"],"properties":{"action":{"type":"string","enum":["set_params","set_prompt","set_controlnet","apply_scan_to_art","toggle_compare","undo","redo","flatten","clear_mask","open_export","snapshot_save","snapshot_restore","snapshot_list"]},"params":{"type":"object"}}}}},' +
		'{"type":"function","function":{"name":"inspect_result","description":"Inspect visual previews, metadata, and pixel-diff metrics against base and previous layers. Supports optional region [x0,y0,x1,y1] for native-res cropped zoom with inverse coordinate_mapping, grid=true (with optional grid_step in [0.1,0.5]) for a normalized [0..1] coordinate grid overlay, diff_overlay=true for a visual change/mask-leakage heatmap, and layer_ids (e.g. base, S1, S2) for a rapid multi-layer sweep.","parameters":{"type":"object","properties":{"layer_id":{"type":"string","description":"Target layer: base or staged layer ID (e.g. S1). Defaults to latest image layer."},"region":{"type":"array","minItems":4,"maxItems":4,"items":{"type":"number","minimum":0,"maximum":1},"description":"Optional normalized [x0,y0,x1,y1] region for native-res cropped zoom (<=2048px) with inverse coordinate_mapping."},"grid":{"type":"boolean","description":"Overlay a high-contrast normalized [0..1] coordinate grid with edge labels on the returned preview."},"grid_step":{"type":"number","minimum":0.1,"maximum":0.5,"description":"Optional normalized grid spacing in [0.1, 0.5] when grid=true (default 0.2)."},"diff_overlay":{"type":"boolean","description":"Attach a red/magenta visual diff heatmap highlighting changed pixels (L_inf > 24) vs the original/base image."},"layer_ids":{"type":"array","minItems":1,"maxItems":6,"items":{"type":"string"},"description":"Optional list of layer IDs (e.g. base, S1, S2) for a rapid multi-layer visual sweep."}}}}},' +
		'{"type":"function","function":{"name":"ask_user","description":"Pause the session and ask the user a clarifying question with optional quick-reply choices.","parameters":{"type":"object","required":["question"],"properties":{"question":{"type":"string"},"options":{"type":"array","maxItems":8,"description":"Up to 8 quick-reply choices.","items":{"type":"string"}},"allow_free_text":{"type":"boolean"}}}}},' +
		'{"type":"function","function":{"name":"list_skills","description":"List available image editing skills (read-only base, server-persisted, and session skills).","parameters":{"type":"object","properties":{"tag":{"type":"string"},"source":{"type":"string","enum":["base","server","session"]}}}}},' +
		'{"type":"function","function":{"name":"read_skill","description":"Read the full instructions for an image editing skill by ID.","parameters":{"type":"object","required":["id"],"properties":{"id":{"type":"string"}}}}},' +
		'{"type":"function","function":{"name":"save_skill","description":"Save or update a custom skill in sessionStorage (server-scoped skills are managed via the Admin HTTP API only).","parameters":{"type":"object","required":["id","title","body"],"properties":{"id":{"type":"string"},"title":{"type":"string"},"summary":{"type":"string"},"body":{"type":"string"},"tags":{"type":"array","maxItems":10,"items":{"type":"string"}},"scope":{"type":"string","enum":["session"]}}}}},' +
		'{"type":"function","function":{"name":"delete_skill","description":"Delete a custom skill from sessionStorage. Cannot delete base skills; server-scoped skills are managed via the Admin HTTP API only.","parameters":{"type":"object","required":["id"],"properties":{"id":{"type":"string"},"scope":{"type":"string","enum":["session"]}}}}},' +
		'{"type":"function","function":{"name":"batch","description":"Validate all steps upfront (two-phase validate-before-mutate) and execute them sequentially in one round-trip, compacting intermediate inline images to [image omitted].","parameters":{"type":"object","required":["steps"],"properties":{"atomic":{"type":"boolean","description":"Rollback to pre-batch savepoint if any step fails."},"steps":{"type":"array","minItems":1,"maxItems":12,"items":{"type":"object","required":["tool"],"properties":{"tool":{"type":"string"},"arguments":{"type":"object"}}}}}}}}' +
		web_tail +
		']'
}

pub fn resolve_agent_edit_dims_capped(w int, h int, arch_name string, max_side int) (int, int) {
	stride := match arch_name.trim_space().to_lower() {
		'sd35' { core.arch_pixel_stride(.sd35) }
		'flux', 'flux1', 'flux2', 'flux3_klein' { core.arch_pixel_stride(.flux1) }
		'qwen_image', 'qwen_image_21', 'qwen_image_v1' {
			core.arch_pixel_stride(.qwen_image_21)
		}
		'sd15' { core.arch_pixel_stride(.sd15) }
		'sdxl' { core.arch_pixel_stride(.sdxl) }
		else { core.arch_pixel_stride(.sdxl) }
	}
	raw_cap := if max_side > 0 { max_side } else { 1536 }
	cap := if raw_cap >= stride { (raw_cap / stride) * stride } else { stride }
	mut tw := w
	mut th := h
	if tw > 0 && th > 0 {
		longest := if tw >= th { tw } else { th }
		if longest > cap {
			scale := f64(cap) / f64(longest)
			tw = int(math.round(f64(tw) * scale))
			th = int(math.round(f64(th) * scale))
			if tw > cap {
				tw = cap
			}
			if th > cap {
				th = cap
			}
		}
	}
	mut sw := engine.snap_dim_to_stride(tw, stride)
	mut sh := engine.snap_dim_to_stride(th, stride)
	if sw > cap {
		sw = cap
	}
	if sh > cap {
		sh = cap
	}
	return sw, sh
}

fn strip_diffusion_model_ext(low string) string {
	for ext in ['.safetensors', '.gguf', '.ckpt', '.pt', '.bin'] {
		if low.ends_with(ext) {
			return low[..low.len - ext.len]
		}
	}
	return low
}

pub fn normalize_diffusion_model_full_key(name string) string {
	low := name.trim_space().replace('\\', '/').to_lower()
	return strip_diffusion_model_ext(low)
}

pub fn normalize_diffusion_model_key(name string) string {
	mut low := name.trim_space().replace('\\', '/').to_lower()
	if idx := low.last_index('/') {
		low = low[idx + 1..]
	}
	return strip_diffusion_model_ext(low)
}

pub fn match_agent_diffusion_model(query string, models []engine.ModelInfo, avail map[string]string, full_norm map[string]int, base_norm map[string]int) ?(string, string) {
	if arch := avail[query] {
		return query, arch
	}
	fk := normalize_diffusion_model_full_key(query)
	if fk.len > 0 {
		if idx := full_norm[fk] {
			return models[idx].name, models[idx].arch
		}
	}
	bk := normalize_diffusion_model_key(query)
	if bk.len > 0 {
		if idx := base_norm[bk] {
			return models[idx].name, models[idx].arch
		}
	}
	qk := engine.strip_asset_quant_and_ext(query)
	if qk.len > 0 {
		mut match_count := 0
		mut matched_idx := -1
		for i, m in models {
			if engine.strip_asset_quant_and_ext(m.name) == qk
				|| (m.path.trim_space().len > 0 && engine.strip_asset_quant_and_ext(m.path) == qk) {
				match_count++
				matched_idx = i
				if match_count > 1 {
					return none
				}
			}
		}
		if match_count == 1 && matched_idx >= 0 {
			return models[matched_idx].name, models[matched_idx].arch
		}
	}
	return none
}

pub fn resolve_agent_diffusion_model(requested string, session_active string, eng &engine.DiffusionEngine) !(string, string) {
	req_m := requested.trim_space()
	sess_m := session_active.trim_space()
	hs := eng.health_summary()
	loaded_m := hs.active_model.trim_space()
	models := eng.list_models()
	mut avail := map[string]string{}
	mut full_norm := map[string]int{}
	mut base_norm := map[string]int{}
	mut installed_names := []string{cap: models.len}
	for i, m in models {
		avail[m.name] = m.arch
		if installed_names.len < 12 {
			installed_names << m.name
		}
		fk := normalize_diffusion_model_full_key(m.name)
		if fk.len > 0 && fk !in full_norm {
			full_norm[fk] = i
		}
		bk := normalize_diffusion_model_key(m.name)
		if bk.len > 0 && bk !in base_norm {
			base_norm[bk] = i
		}
		if m.path.trim_space().len > 0 {
			pk := normalize_diffusion_model_key(m.path)
			if pk.len > 0 && pk !in base_norm {
				base_norm[pk] = i
			}
		}
	}
	if req_m.len > 0 {
		if matched_name, matched_arch := match_agent_diffusion_model(req_m, models, avail,
			full_norm, base_norm)
		{
			return matched_name, matched_arch
		}
		if loaded_m.len > 0 {
			avail_hint := if installed_names.len > 0 {
				' Installed models: [${installed_names.join(', ')}].'
			} else {
				''
			}
			return error('requested model "${req_m}" is not in installed catalog; currently loaded model is "${loaded_m}".${avail_hint}')
		}
		if installed_names.len > 0 {
			return error('requested model "${req_m}" is not in installed catalog. Installed models: [${installed_names.join(', ')}].')
		}
		return error('requested model "${req_m}" is not loaded/available and no diffusion model is currently loaded.')
	}
	if sess_m.len > 0 {
		if matched_name, matched_arch := match_agent_diffusion_model(sess_m, models, avail,
			full_norm, base_norm)
		{
			return matched_name, matched_arch
		}
	}
	if loaded_m.len > 0 {
		return loaded_m, if arch := avail[loaded_m] { arch } else { hs.active_arch }
	}
	if sess_m.len > 0 {
		return error('session active model "${sess_m}" is not loaded/available and no diffusion model is currently loaded.')
	}
	return error('no diffusion model is currently loaded.')
}

pub fn resolve_agent_edit_steps_cfg(args_map map[string]json2.Any, defs &core.ImagePresetDefaults) (int, f32, bool) {
	mut was_clamped := false
	mut steps := defs.steps
	if v := args_map['steps'] {
		if v !is json2.Null {
			sv := v.int()
			if infra.json_any_is_num(v) && sv >= 1 && sv <= 100 { steps = sv } else { was_clamped = true }
		}
	}
	mut cfg_sc := defs.cfg_scale
	if v := args_map['cfg_scale'] {
		if v !is json2.Null {
			cv := f32(v.f64())
			if infra.json_any_is_num(v) && !math.is_nan(f64(cv)) && !math.is_inf(f64(cv), 0) && cv >= 0.0 && cv <= 30.0 {
				cfg_sc = cv
			} else {
				was_clamped = true
			}
		}
	}
	if defs.is_distilled {
		max_distilled_steps := if defs.steps <= 8 { 12 } else { defs.steps }
		if steps > max_distilled_steps {
			steps = max_distilled_steps
			was_clamped = true
		}
		max_distilled_cfg := if defs.cfg_scale <= 2.5 {
			f32(3.5)
		} else {
			f32(defs.cfg_scale + 1.5)
		}
		if cfg_sc > max_distilled_cfg {
			cfg_sc = max_distilled_cfg
			was_clamped = true
		}
	}
	return steps, cfg_sc, was_clamped
}

pub fn parse_agent_diffusion_loras(args_map map[string]json2.Any) ![]core.LoraUnit {
	raw := args_map['loras'] or { return []core.LoraUnit{} }
	if raw is json2.Null {
		return []core.LoraUnit{}
	}
	units := ops.parse_json_lora_units(raw)!
	mut out := []core.LoraUnit{cap: units.len}
	for u in units {
		name := u.name.trim_space()
		if name.len == 0 {
			return error('lora entry name must not be empty')
		}
		if math.is_nan(f64(u.weight)) || math.is_inf(f64(u.weight), 0) || u.weight < -2.0 || u.weight > 2.0 {
			return error('lora weight out of range [-2, 2]')
		}
		if math.is_nan(f64(u.text_weight)) || math.is_inf(f64(u.text_weight), 0) || u.text_weight < -2.0 || u.text_weight > 2.0 {
			return error('lora text_weight out of range [-2, 2]')
		}
		if math.is_nan(f64(u.start_step)) || math.is_inf(f64(u.start_step), 0) || u.start_step < 0.0 || u.start_step > 1.0 {
			return error('lora start_step out of range [0, 1]')
		}
		if math.is_nan(f64(u.end_step)) || math.is_inf(f64(u.end_step), 0) || u.end_step < 0.0 || u.end_step > 1.0 || u.start_step > u.end_step {
			return error('lora step range invalid')
		}
		out << core.LoraUnit{
			name:        name
			weight:      u.weight
			text_weight: u.text_weight
			start_step:  u.start_step
			end_step:    u.end_step
		}
	}
	return out
}

struct AgentDiffusionExtraOpts {
	sampler          core.SamplerKind
	scheduler        core.SchedulerKind
	clip_skip        int
	nag_scale        f32 = 1.0
	inpaint_full_res bool
	inpaint_fill     core.InpaintFillMode = .original
	mask_feather     int                       = 4
	invert_mask      bool
	params_clamped   bool
}

fn parse_and_resolve_agent_controlnets_json(raw json2.Any, src_img_b64 string, orig_img_b64 string) ![]core.ControlNetUnit {
	if raw !is []json2.Any {
		return error('controlnets must be a JSON array')
	}
	mut out := []core.ControlNetUnit{}
	for item in raw.as_array() {
		if item !is map[string]json2.Any {
			return error('each controlnet entry must be an object')
		}
		m := item.as_map()
		enabled := parse_opt_bool(m, 'enabled', true)!
		if !enabled {
			continue
		}
		model_str := if v := m['model'] {
			if v is json2.Null { '' } else { v.str().trim_space() }
		} else {
			''
		}
		if model_str.len == 0 {
			continue
		}
		parsed := parse_json_controlnet_units(json2.Any([item]))!
		if parsed.len == 0 {
			continue
		}
		unit := parsed[0]
		if !unit.enabled || unit.model.trim_space().len == 0 || unit.weight <= 0.0 {
			continue
		}
		if unit.image_b64.trim_space().len > 0 {
			out << unit
			continue
		}
		src_mode := json_opt_str(m, 'source', '').trim_space().to_lower()
		default_img := if src_mode == 'original' && orig_img_b64.trim_space().len > 0 {
			orig_img_b64
		} else if src_img_b64.trim_space().len > 0 {
			src_img_b64
		} else {
			orig_img_b64
		}
		out << core.ControlNetUnit{
			...unit
			image_b64: default_img
		}
	}
	return out
}

fn normalize_agent_controlnet_units(units []core.ControlNetUnit, src_img_b64 string, orig_img_b64 string) []core.ControlNetUnit {
	mut out := []core.ControlNetUnit{cap: units.len}
	default_img := if src_img_b64.trim_space().len > 0 { src_img_b64 } else { orig_img_b64 }
	for unit in units {
		if !unit.enabled || unit.model.trim_space().len == 0 || unit.weight <= 0.0 {
			continue
		}
		if unit.image_b64.trim_space().len > 0 {
			out << unit
		} else {
			out << core.ControlNetUnit{
				...unit
				image_b64: default_img
			}
		}
	}
	return out
}

pub fn resolve_agent_diffusion_controlnets(args_map map[string]json2.Any, studio_ov AgentStudioSessionOverrides, client_controlnets_json string, src_img_b64 string, orig_img_b64 string) ![]core.ControlNetUnit {
	if cv := args_map['controlnets'] {
		if cv !is json2.Null {
			return parse_and_resolve_agent_controlnets_json(cv, src_img_b64, orig_img_b64)!
		}
	}
	if studio_ov.has_controlnets {
		return normalize_agent_controlnet_units(studio_ov.controlnets, src_img_b64, orig_img_b64)
	}
	trimmed_client := client_controlnets_json.trim_space()
	if trimmed_client.len > 0 {
		if decoded := json2.decode[json2.Any](trimmed_client) {
			if decoded is []json2.Any {
				return parse_and_resolve_agent_controlnets_json(decoded, src_img_b64, orig_img_b64) or {
					[]core.ControlNetUnit{}
				}
			}
		}
	}
	return []core.ControlNetUnit{}
}

fn parse_agent_diffusion_extra_opts(args_map map[string]json2.Any, defs &core.ImagePresetDefaults) !AgentDiffusionExtraOpts {
	mut sampler := defs.sampler
	mut scheduler := defs.scheduler
	mut clamped := false
	samp_str := json_opt_str(args_map, 'sampler', '').trim_space()
	if samp_str.len > 0 {
		sampler = core.parse_sampler_kind(samp_str) or {
			return error('invalid sampler: ${samp_str}')
		}
	}
	sched_str := json_opt_str(args_map, 'scheduler', '').trim_space()
	if sched_str.len > 0 {
		scheduler = core.parse_scheduler_kind(sched_str) or {
			return error('invalid scheduler: ${sched_str}')
		}
	}
	mut clip_skip := 0
	if v := args_map['clip_skip'] {
		if v !is json2.Null {
			if infra.json_any_is_num(v) && v.int() >= 0 && v.int() <= 4 {
				clip_skip = v.int()
			} else {
				clamped = true
			}
		}
	}
	mut nag_scale := f32(1.0)
	if v := args_map['nag_scale'] {
		if v !is json2.Null {
			nv := v.f64()
			if infra.json_any_is_num(v) && !math.is_nan(nv) && !math.is_inf(nv, 0) && nv >= 0.0
				&& nv <= 20.0 {
				nag_scale = f32(nv)
			} else {
				clamped = true
			}
		}
	}
	inpaint_full_res := if v := args_map['inpaint_full_res'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	fill_str := json_opt_str(args_map, 'inpaint_fill', '').trim_space()
	inpaint_fill := if fill_str.len > 0 {
		core.parse_inpaint_fill_mode(fill_str)
	} else {
		core.InpaintFillMode.original
	}
	mut mask_feather := 4
	if v := args_map['mask_feather'] {
		if v !is json2.Null {
			if infra.json_any_is_num(v) && v.int() >= 0 && v.int() <= 128 {
				mask_feather = v.int()
			} else {
				clamped = true
			}
		}
	}
	invert_mask := if v := args_map['invert_mask'] {
		if v is bool { v } else { false }
	} else {
		false
	}
	return AgentDiffusionExtraOpts{
		sampler:          sampler
		scheduler:        scheduler
		clip_skip:        clip_skip
		nag_scale:        nag_scale
		inpaint_full_res: inpaint_full_res
		inpaint_fill:     inpaint_fill
		mask_feather:     mask_feather
		invert_mask:      invert_mask
		params_clamped:   clamped
	}
}
