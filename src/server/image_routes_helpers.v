// Shared HTTP response and request-parsing helpers for image routes.
// Extracted from image_routes.v to keep handler dispatch concise and modular.
module server

import diffusion
import json2
import math
import net.http

fn image_json_resp(status http.Status, body string) http.Response {
	mut resp := json_resp(status, body)
	resp.header.set(.cache_control, 'no-store')
	header_set_custom_logged(mut resp.header, 'X-Image-Stateless', 'true')
	return resp
}

fn image_binary_resp(img diffusion.EncodedImage) http.Response {
	mut hdr := http.Header{}
	hdr.set(.content_type, img.mime_type)
	hdr.set(.content_length, '${img.data.len}')
	hdr.set(.cache_control, 'no-store')
	header_set_custom_logged(mut hdr, 'X-Image-Width', '${img.width}')
	header_set_custom_logged(mut hdr, 'X-Image-Height', '${img.height}')
	header_set_custom_logged(mut hdr, 'X-Image-Seed', '${img.seed}')
	header_set_custom_logged(mut hdr, 'X-Image-Stateless', 'true')
	return http.Response{
		status_code: 200
		header:      hdr
		body:        img.data.bytestr()
	}
}

fn req_accepts_image(req http.Request) bool {
	acc := header_get_opt(req.header, .accept).to_lower()
	return acc.contains('image/png') || acc.contains('image/jpeg') || acc.contains('image/webp')
		|| acc.contains('image/*')
}

fn parse_size_pair(size_raw string, default_w int, default_h int) !(int, int) {
	s := size_raw.trim_space().to_lower()
	if s.len == 0 {
		return default_w, default_h
	}
	sep := if s.contains('x') {
		'x'
	} else if s.contains('*') {
		'*'
	} else {
		return error('invalid size format: ${size_raw}')
	}
	parts := s.split(sep)
	if parts.len != 2 {
		return error('invalid size format: ${size_raw}')
	}
	w := parts[0].trim_space().int()
	h := parts[1].trim_space().int()
	if w <= 0 || h <= 0 {
		return error('invalid size dimensions: ${size_raw}')
	}
	return w, h
}

fn parse_background_mode(raw string) !diffusion.BackgroundMode {
	s := raw.trim_space().to_lower()
	return match s {
		'', 'opaque', 'auto' { .opaque }
		'transparent', 'rgba' { .transparent }
		else { error('unsupported background mode: ${raw}') }
	}
}

fn parse_a1111_sampler_name(raw string) diffusion.SamplerKind {
	s := raw.trim_space().to_lower()
	if (s.contains('dpm++') || s.contains('dpmpp')) && s.contains('sde') {
		return .dpmpp_2m_sde
	}
	if s.contains('dpm++') || s.contains('dpmpp') {
		return .dpmpp_2m
	}
	if s.contains('ddim') {
		return .ddim
	}
	if s.contains('unipc') {
		return .unipc
	}
	if s.contains('heun') {
		return .heun
	}
	if s.contains('euler a') || s.contains('euler_a') || s.contains('ancestral') {
		return .euler_a
	}
	return .euler
}

fn parse_json_lora_units(any json2.Any) ![]diffusion.LoraUnit {
	if any !is []json2.Any {
		return error('loras must be a JSON array')
	}
	mut out := []diffusion.LoraUnit{}
	for item in any.as_array() {
		if item !is map[string]json2.Any {
			return error('each lora entry must be an object')
		}
		m := item.as_map()
		name := (m['name'] or { return error('lora entry missing name') }).str()
		weight := if 'weight' in m {
			parse_opt_f32(m, 'weight', f32(1.0))!
		} else if 'scale' in m {
			parse_opt_f32(m, 'scale', f32(1.0))!
		} else {
			f32(1.0)
		}
		text_w := parse_opt_f32(m, 'text_weight', weight)!
		start_s := parse_opt_f32(m, 'start_step', f32(0.0))!
		end_s := parse_opt_f32(m, 'end_step', f32(1.0))!
		mut block_weights := []f32{}
		if bw_any := m['block_weights'] {
			if bw_any !is json2.Null {
				if bw_any !is []json2.Any {
					return error('lora block_weights must be a JSON array')
				}
				for bw_item in bw_any.as_array() {
					if !json_is_numeric(bw_item) {
						return error('lora block_weights entries must be finite numbers')
					}
					bw_v := f32(bw_item.f64())
					if math.is_nan(f64(bw_v)) || math.is_inf(f64(bw_v), 0) || bw_v < f32(-4.0)
						|| bw_v > f32(4.0) {
						return error('lora block_weights entries must be finite in [-4.0, 4.0], got ${bw_v}')
					}
					block_weights << bw_v
				}
			}
		}
		out << diffusion.LoraUnit{
			name:          name
			weight:        weight
			text_weight:   text_w
			start_step:    start_s
			end_step:      end_s
			block_weights: block_weights
		}
	}
	return out
}

fn parse_cn_ramp_pair(m map[string]json2.Any) !(f32, f32) {
	ramp_in := parse_opt_f32(m, 'ramp_in', f32(0.0))!
	ramp_out := parse_opt_f32(m, 'ramp_out', f32(0.0))!
	if ramp_in < 0.0 || ramp_in > 1.0 || ramp_out < 0.0 || ramp_out > 1.0 {
		return error('controlnet ramp_in/ramp_out must be finite in [0.0, 1.0]')
	}
	return ramp_in, ramp_out
}

fn normalize_wave_alias_map(m map[string]json2.Any) map[string]json2.Any {
	has_dd := 'soft_blend' !in m && 'differential_diffusion' in m
	has_fu := 'spectral_balance' !in m && 'freeu' in m
	has_sag := 'blur_contrast' !in m && 'sag' in m
	if !has_dd && !has_fu && !has_sag {
		return m
	}
	mut out := m.clone()
	if has_dd {
		out['soft_blend'] = m['differential_diffusion'] or { json2.Null{} }
	}
	if has_fu {
		out['spectral_balance'] = m['freeu'] or { json2.Null{} }
	}
	if has_sag {
		out['blur_contrast'] = m['sag'] or { json2.Null{} }
	}
	return out
}

fn parse_multipart_adapters(fields map[string]string) !([]diffusion.AdapterSpec, []diffusion.AdapterSpec, []diffusion.AdapterSpec) {
	mut t2i := []diffusion.AdapterSpec{}
	if s := fields['t2i_adapters'] {
		if s.len > 0 {
			t2i = parse_json_adapter_specs(json2.decode[json2.Any](s)!, 't2i_adapters', false)!
		}
	}
	mut ipa := []diffusion.AdapterSpec{}
	if s := fields['ip_adapters'] {
		if s.len > 0 {
			ipa = parse_json_adapter_specs(json2.decode[json2.Any](s)!, 'ip_adapters', false)!
		}
	}
	mut clora := []diffusion.AdapterSpec{}
	if s := fields['control_lora'] {
		if s.len > 0 {
			clora = parse_json_adapter_specs(json2.decode[json2.Any](s)!, 'control_lora', true)!
		}
	}
	return t2i, ipa, clora
}

struct ParsedEditOptions {
	strength                 f32
	mask_feather             int
	mask_expand              int
	invert_mask              bool
	inpaint_fill             diffusion.InpaintFillMode
	inpaint_full_res         bool
	inpaint_full_res_padding int
	latent_feather_px        int = -1
	paste_feather_px         int = -1
	context_expand_pixels    int
	context_expand_factor    f32
}

fn parse_strict_inpaint_fill(raw string) !diffusion.InpaintFillMode {
	s := raw.trim_space().to_lower()
	if s !in ['', 'original', 'fill_blur', 'fill', 'blur', 'latent_noise', 'noise'] {
		return error('invalid inpaint_fill: ${raw} (expected original, fill_blur, or latent_noise)')
	}
	return diffusion.parse_inpaint_fill_mode(raw)
}

fn validate_edit_option_bounds(opts &ParsedEditOptions) !ParsedEditOptions {
	if math.is_nan(f64(opts.strength)) || math.is_inf(f64(opts.strength), 0)
		|| opts.strength <= 0.0 || opts.strength > 1.0 {
		return error('strength must be finite in (0.0, 1.0], got ${opts.strength}')
	}
	if opts.mask_feather < 0 || opts.mask_feather > 64 {
		return error('mask_feather=${opts.mask_feather} out of bounds [0, 64]')
	}
	if opts.mask_expand < -64 || opts.mask_expand > 64 {
		return error('mask_expand=${opts.mask_expand} out of bounds [-64, 64]')
	}
	if opts.inpaint_full_res_padding < 0 || opts.inpaint_full_res_padding > 256 {
		return error('inpaint_full_res_padding=${opts.inpaint_full_res_padding} out of bounds [0, 256]')
	}
	if opts.latent_feather_px < -1 || opts.latent_feather_px > 128 {
		return error('latent_feather_px=${opts.latent_feather_px} out of bounds [-1, 128]')
	}
	if opts.paste_feather_px < -1 || opts.paste_feather_px > 128 {
		return error('paste_feather_px=${opts.paste_feather_px} out of bounds [-1, 128]')
	}
	if opts.context_expand_pixels < 0 || opts.context_expand_pixels > 512 {
		return error('context_expand_pixels=${opts.context_expand_pixels} out of bounds [0, 512]')
	}
	if math.is_nan(f64(opts.context_expand_factor)) || math.is_inf(f64(opts.context_expand_factor), 0)
		|| opts.context_expand_factor < 0.0 || opts.context_expand_factor > 4.0 {
		return error('context_expand_factor=${opts.context_expand_factor} out of bounds [0.0, 4.0]')
	}
	return *opts
}

fn parse_json_edit_options(m map[string]json2.Any, has_mask bool, is_sdapi bool) !ParsedEditOptions {
	preset_opt := if v := m['task_mode'] {
		if v is json2.Null { ?diffusion.TaskModePreset(none) } else { diffusion.resolve_task_mode_preset(v.str()) }
	} else { ?diffusion.TaskModePreset(none) }
	default_strength := if p := preset_opt { p.strength } else if has_mask { f32(0.85) } else { f32(0.75) }
	strength := if is_sdapi {
		parse_opt_f32(m, 'denoising_strength', default_strength)!
	} else {
		parse_opt_f32(m, 'strength', default_strength)!
	}
	def_feather := if p := preset_opt { p.paste_feather_px } else { 4 }
	feather := if is_sdapi {
		if 'mask_blur' in m { parse_opt_int(m, 'mask_blur', def_feather)! } else { parse_opt_int(m, 'mask_feather', def_feather)! }
	} else {
		parse_opt_int(m, 'mask_feather', def_feather)!
	}
	expand := parse_opt_int(m, 'mask_expand', if p := preset_opt { p.dilation_px } else { 0 })!
	invert := if is_sdapi {
		if v := m['inpainting_mask_invert'] {
			if v is bool { v.bool() } else { v.int() != 0 }
		} else {
			parse_opt_bool(m, 'invert_mask', false)!
		}
	} else {
		parse_opt_bool(m, 'invert_mask', false)!
	}
	fill_raw := if is_sdapi {
		if v := m['inpainting_fill'] {
			if v is json2.Null {
				'original'
			} else if json_is_numeric(v) {
				match v.int() {
					0 { 'fill_blur' }
					2 { 'latent_noise' }
					else { 'original' }
				}
			} else {
				v.str()
			}
		} else if v := m['inpaint_fill'] {
			if v is json2.Null { 'original' } else { v.str() }
		} else {
			'original'
		}
	} else if v := m['inpaint_fill'] {
		if v is json2.Null { 'original' } else { v.str() }
	} else {
		'original'
	}
	fill := if 'inpaint_fill' !in m && 'inpainting_fill' !in m {
		if p := preset_opt { p.inpaint_fill } else { parse_strict_inpaint_fill(fill_raw)! }
	} else {
		parse_strict_inpaint_fill(fill_raw)!
	}
	full_res := parse_opt_bool(m, 'inpaint_full_res', if p := preset_opt { p.full_res } else { false })!
	full_res_pad := parse_opt_int(m, 'inpaint_full_res_padding', if p := preset_opt { p.expand_px } else { 32 })!
	lat_fea := parse_opt_int(m, 'latent_feather_px', if p := preset_opt { p.latent_feather_px } else { -1 })!
	paste_fea := parse_opt_int(m, 'paste_feather_px', if p := preset_opt { p.paste_feather_px } else { -1 })!
	ctx_px := parse_opt_int(m, 'context_expand_pixels', if p := preset_opt { p.expand_px } else { 0 })!
	ctx_fac := parse_opt_f32(m, 'context_expand_factor', if p := preset_opt { p.expand_factor } else { f32(0.0) })!
	return validate_edit_option_bounds(&ParsedEditOptions{
		strength:                 strength
		mask_feather:             feather
		mask_expand:              expand
		invert_mask:              invert
		inpaint_fill:             fill
		inpaint_full_res:         full_res
		inpaint_full_res_padding: full_res_pad
		latent_feather_px:        lat_fea
		paste_feather_px:         paste_fea
		context_expand_pixels:    ctx_px
		context_expand_factor:    ctx_fac
	})
}

fn parse_multipart_edit_options(fields map[string]string, has_mask bool) !ParsedEditOptions {
	preset_opt := if tm := fields['task_mode'] {
		if tm.len > 0 { diffusion.resolve_task_mode_preset(tm) } else { ?diffusion.TaskModePreset(none) }
	} else { ?diffusion.TaskModePreset(none) }
	default_strength := if p := preset_opt { p.strength } else if has_mask { f32(0.85) } else { f32(0.75) }
	strength := multipart_opt_f32(fields, 'strength', default_strength)!
	feather := multipart_opt_int(fields, 'mask_feather', if p := preset_opt { p.paste_feather_px } else { 4 })
	expand := multipart_opt_int(fields, 'mask_expand', if p := preset_opt { p.dilation_px } else { 0 })
	inv_s := (fields['invert_mask'] or { '' }).to_lower()
	invert := inv_s == 'true' || inv_s == '1'
	fill := if 'inpaint_fill' !in fields {
		if p := preset_opt { p.inpaint_fill } else { diffusion.InpaintFillMode.original }
	} else {
		parse_strict_inpaint_fill(fields['inpaint_fill'] or { 'original' })!
	}
	full_res := if fr_raw := fields['inpaint_full_res'] {
		fr_s := fr_raw.to_lower()
		fr_s == 'true' || fr_s == '1'
	} else if p := preset_opt { p.full_res } else { false }
	full_res_pad := multipart_opt_int(fields, 'inpaint_full_res_padding', if p := preset_opt { p.expand_px } else { 32 })
	lat_fea := multipart_opt_int(fields, 'latent_feather_px', if p := preset_opt { p.latent_feather_px } else { -1 })
	paste_fea := multipart_opt_int(fields, 'paste_feather_px', if p := preset_opt { p.paste_feather_px } else { -1 })
	ctx_px := multipart_opt_int(fields, 'context_expand_pixels', if p := preset_opt { p.expand_px } else { 0 })
	ctx_fac := multipart_opt_f32(fields, 'context_expand_factor', if p := preset_opt { p.expand_factor } else { f32(0.0) })!
	return validate_edit_option_bounds(&ParsedEditOptions{
		strength:                 strength
		mask_feather:             feather
		mask_expand:              expand
		invert_mask:              invert
		inpaint_fill:             fill
		inpaint_full_res:         full_res
		inpaint_full_res_padding: full_res_pad
		latent_feather_px:        lat_fea
		paste_feather_px:         paste_fea
		context_expand_pixels:    ctx_px
		context_expand_factor:    ctx_fac
	})
}

fn build_edit_req_from_opts(eff_base &diffusion.ImageGenRequest, image_b64 string, mask_b64 string, eopts &ParsedEditOptions, resize_mode diffusion.EditResizeMode, eff_refs []string) diffusion.ImageEditRequest {
	return diffusion.ImageEditRequest{
		base:                     *eff_base
		image_b64:                image_b64
		mask_b64:                 mask_b64
		strength:                 eopts.strength
		mask_feather:             eopts.mask_feather
		mask_expand:              eopts.mask_expand
		invert_mask:              eopts.invert_mask
		inpaint_fill:             eopts.inpaint_fill
		inpaint_full_res:         eopts.inpaint_full_res
		inpaint_full_res_padding: eopts.inpaint_full_res_padding
		resize_mode:              resize_mode
		reference_images_b64:     eff_refs
		latent_feather_px:        eopts.latent_feather_px
		paste_feather_px:         eopts.paste_feather_px
		context_expand_pixels:    eopts.context_expand_pixels
		context_expand_factor:    eopts.context_expand_factor
	}
}

fn parse_json_embedding_units(any json2.Any) ![]diffusion.EmbeddingUnit {
	if any !is []json2.Any {
		return error('embeddings must be a JSON array')
	}
	mut out := []diffusion.EmbeddingUnit{}
	for item in any.as_array() {
		if item is string {
			out << diffusion.EmbeddingUnit{
				name:   item.str()
				weight: 1.0
			}
			continue
		}
		if item !is map[string]json2.Any {
			return error('each embedding entry must be a string or object')
		}
		m := item.as_map()
		name := (m['name'] or { return error('embedding entry missing name') }).str()
		weight := if v := m['weight'] { f32(v.f64()) } else { f32(1.0) }
		out << diffusion.EmbeddingUnit{
			name:   name
			weight: weight
		}
	}
	return out
}

fn parse_stage_kind(raw string) !diffusion.StageKind {
	return match raw.trim_space().to_lower() {
		'', 'txt2img' { .txt2img }
		'img2img' { .img2img }
		'hires_refine', 'hires' { .hires_refine }
		'inpaint' { .inpaint }
		'upscale' { .upscale }
		else { error('unknown stage kind: ${raw}') }
	}
}
