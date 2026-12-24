module server

import diffusion
import json2

struct WaveGenParams {
	variation_seed     i64 = -1
	variation_strength f32
	guidance_clamp     diffusion.GuidanceClampConfig
	blur_contrast      diffusion.BlurContrastGuidanceConfig
	spectral_balance   diffusion.SpectralBalanceConfig
	token_merge_ratio  f32
	color_match        string
	regional_zones     []diffusion.PromptZone
	reference_guide    diffusion.ReferenceGuideConfig
	attribute_cutoff   diffusion.AttributeCutoff
}

fn parse_guidance_clamp_cfg(m map[string]json2.Any) !diffusion.GuidanceClampConfig {
	if raw := m['guidance_clamp'] {
		if raw is map[string]json2.Any {
			cm := raw.as_map()
			en := parse_opt_bool(cm, 'enabled', true)!
			ms := parse_opt_f32(cm, 'mimic_scale', f32(0.0))!
			pct := parse_opt_f32(cm, 'percentile', f32(0.99))!
			return diffusion.GuidanceClampConfig{
				enabled:     en && ms > 0.0
				mimic_scale: f64(ms)
				percentile:  f64(pct)
			}
		} else if raw !is json2.Null {
			return error('guidance_clamp must be a JSON object')
		}
	}
	ms := parse_opt_f32(m, 'mimic_scale', f32(0.0))!
	pct := parse_opt_f32(m, 'percentile', f32(0.99))!
	if ms > 0.0 {
		return diffusion.GuidanceClampConfig{
			enabled:     true
			mimic_scale: f64(ms)
			percentile:  f64(pct)
		}
	}
	return diffusion.GuidanceClampConfig{}
}

fn parse_blur_contrast_cfg(m map[string]json2.Any) !diffusion.BlurContrastGuidanceConfig {
	if raw := m['blur_contrast'] {
		if raw is map[string]json2.Any {
			bm := raw.as_map()
			sc := parse_opt_f32(bm, 'scale', f32(0.0))!
			rad := parse_opt_int(bm, 'blur_radius', 1)!
			th := parse_opt_f32(bm, 'thresh', f32(0.5))!
			return diffusion.BlurContrastGuidanceConfig{
				scale:       f64(sc)
				blur_radius: rad
				thresh:      f64(th)
			}
		} else if raw !is json2.Null {
			return error('blur_contrast must be a JSON object')
		}
	}
	sc := parse_opt_f32(m, 'blur_contrast_scale', f32(0.0))!
	if sc > 0.0 {
		rad := parse_opt_int(m, 'blur_contrast_radius', 1)!
		th := parse_opt_f32(m, 'blur_contrast_thresh', f32(0.5))!
		return diffusion.BlurContrastGuidanceConfig{
			scale:       f64(sc)
			blur_radius: rad
			thresh:      f64(th)
		}
	}
	return diffusion.BlurContrastGuidanceConfig{}
}

fn parse_spectral_balance_cfg(m map[string]json2.Any) !diffusion.SpectralBalanceConfig {
	if raw := m['spectral_balance'] {
		if raw is map[string]json2.Any {
			sm := raw.as_map()
			return diffusion.SpectralBalanceConfig{
				b1: parse_opt_f32(sm, 'b1', f32(1.0))!
				b2: parse_opt_f32(sm, 'b2', f32(1.0))!
				s1: parse_opt_f32(sm, 's1', f32(1.0))!
				s2: parse_opt_f32(sm, 's2', f32(1.0))!
			}
		} else if raw !is json2.Null {
			return error('spectral_balance must be a JSON object')
		}
	}
	return diffusion.SpectralBalanceConfig{}
}

fn parse_soft_blend_cfg(m map[string]json2.Any) !diffusion.SoftBlendConfig {
	if raw := m['soft_blend'] {
		if raw is json2.Null {
			return diffusion.SoftBlendConfig{}
		}
		if raw is bool {
			return diffusion.SoftBlendConfig{
				enabled: raw.bool()
			}
		}
		if raw is map[string]json2.Any {
			sm := raw.as_map()
			return diffusion.SoftBlendConfig{
				enabled:               parse_opt_bool(sm, 'enabled', true)!
				schedule_bias:         parse_opt_f32(sm, 'schedule_bias', f32(1.0))!
				preservation_strength: parse_opt_f32(sm, 'preservation_strength', f32(0.5))!
				transition_contrast:   parse_opt_f32(sm, 'transition_contrast', f32(0.0))!
			}
		}
		return error('soft_blend must be a bool or JSON object')
	}
	return diffusion.SoftBlendConfig{}
}

const max_multipart_parts = 32
const max_multipart_boundary_len = 70
const max_tiled_upscale_tile_count = 256
const max_tiled_upscale_min_tile = 64

fn parse_tiled_upscale_cfg(m map[string]json2.Any) !diffusion.TiledUpscaleConfig {
	if raw := m['tiled_upscale'] {
		if raw is json2.Null {
			return diffusion.TiledUpscaleConfig{}
		}
		if raw is map[string]json2.Any {
			tm := raw.as_map()
			enabled := parse_opt_bool(tm, 'enabled', true)!
			scale := parse_opt_f32(tm, 'scale', f32(2.0))!
			tile_size := parse_opt_int(tm, 'tile_size', 768)!
			overlap := parse_opt_int(tm, 'overlap', 96)!
			denoise := parse_opt_f32(tm, 'denoise', f32(0.35))!
			seam_pass := parse_opt_bool(tm, 'seam_pass', false)!
			if enabled {
				if scale <= 0.0 || scale > 8.0 {
					return error('tiled_upscale.scale must be finite in (0.0, 8.0]')
				}
				if tile_size < max_tiled_upscale_min_tile || tile_size > 4096 {
					return error('tiled_upscale.tile_size must be in [${max_tiled_upscale_min_tile}, 4096]')
				}
				if overlap < 0 || overlap > tile_size / 2 {
					return error('tiled_upscale.overlap must be in [0, tile_size/2]')
				}
				if denoise < 0.0 || denoise > 1.0 {
					return error('tiled_upscale.denoise must be finite in [0.0, 1.0]')
				}
			}
			return diffusion.TiledUpscaleConfig{
				enabled:   enabled
				scale:     scale
				tile_size: tile_size
				overlap:   overlap
				denoise:   denoise
				seam_pass: seam_pass
			}
		}
		return error('tiled_upscale must be a JSON object')
	}
	return diffusion.TiledUpscaleConfig{}
}

fn parse_regional_zones_cfg(m map[string]json2.Any) ![]diffusion.PromptZone {
	raw := m['regional_zones'] or { return []diffusion.PromptZone{} }
	if raw is json2.Null {
		return []diffusion.PromptZone{}
	}
	if raw !is []json2.Any {
		return error('regional_zones must be a JSON array')
	}
	arr := raw.as_array()
	mut zones := []diffusion.PromptZone{cap: arr.len}
	for idx, item in arr {
		if item !is map[string]json2.Any {
			return error('regional_zones[${idx}] must be a JSON object')
		}
		zm := item.as_map()
		prompt := if pv := zm['prompt'] {
			if pv is json2.Null { '' } else { pv.str() }
		} else {
			''
		}
		zones << diffusion.PromptZone{
			x1:      parse_opt_f32(zm, 'x1', f32(0.0))!
			y1:      parse_opt_f32(zm, 'y1', f32(0.0))!
			x2:      parse_opt_f32(zm, 'x2', f32(1.0))!
			y2:      parse_opt_f32(zm, 'y2', f32(1.0))!
			prompt:  prompt
			weight:  parse_opt_f32(zm, 'weight', f32(1.0))!
			feather: parse_opt_f32(zm, 'feather', f32(0.05))!
		}
	}
	return zones
}

fn parse_reference_guide_cfg(m map[string]json2.Any) !diffusion.ReferenceGuideConfig {
	raw := m['reference_guide'] or { return diffusion.ReferenceGuideConfig{} }
	if raw is json2.Null {
		return diffusion.ReferenceGuideConfig{}
	}
	if raw !is map[string]json2.Any {
		return error('reference_guide must be a JSON object')
	}
	rm := raw.as_map()
	return diffusion.ReferenceGuideConfig{
		weight:         parse_opt_f32(rm, 'weight', f32(0.0))!
		style_fidelity: parse_opt_f32(rm, 'style_fidelity', f32(0.5))!
	}
}

fn parse_attribute_cutoff_cfg(m map[string]json2.Any) !diffusion.AttributeCutoff {
	raw := m['attribute_cutoff'] or { return diffusion.AttributeCutoff{} }
	if raw is json2.Null {
		return diffusion.AttributeCutoff{}
	}
	if raw !is map[string]json2.Any {
		return error('attribute_cutoff must be a JSON object')
	}
	am := raw.as_map()
	mut targets := []string{}
	if tv := am['targets'] {
		if tv is []json2.Any {
			for item in tv.as_array() {
				targets << item.str()
			}
		} else if tv !is json2.Null {
			return error('attribute_cutoff.targets must be a string array')
		}
	}
	pad := if pv := am['padding'] {
		if pv is json2.Null { '_' } else { pv.str() }
	} else {
		'_'
	}
	return diffusion.AttributeCutoff{
		targets: targets
		padding: pad
		weight:  parse_opt_f32(am, 'weight', f32(1.0))!
	}
}

fn parse_wave_gen_params(m map[string]json2.Any) !WaveGenParams {
	var_seed := if v := m['variation_seed'] {
		if v is json2.Null {
			i64(-1)
		} else if json_is_numeric(v) {
			v.i64()
		} else {
			return error('variation_seed must be an integer')
		}
	} else {
		i64(-1)
	}
	var_str := parse_opt_f32(m, 'variation_strength', f32(0.0))!
	cm := (if v := m['color_match'] {
		if v is json2.Null { '' } else { v.str() }
	} else {
		''
	}).trim_space().to_lower()
	return WaveGenParams{
		variation_seed:     var_seed
		variation_strength: var_str
		guidance_clamp:     parse_guidance_clamp_cfg(m)!
		blur_contrast:      parse_blur_contrast_cfg(m)!
		spectral_balance:   parse_spectral_balance_cfg(m)!
		token_merge_ratio:  parse_opt_f32(m, 'token_merge_ratio', f32(0.0))!
		color_match:        cm
		regional_zones:     parse_regional_zones_cfg(m)!
		reference_guide:    parse_reference_guide_cfg(m)!
		attribute_cutoff:   parse_attribute_cutoff_cfg(m)!
	}
}

fn apply_wave_params_to_gen_req(base &diffusion.ImageGenRequest, m map[string]json2.Any) !diffusion.ImageGenRequest {
	wp := parse_wave_gen_params(m)!
	return diffusion.ImageGenRequest{
		...(*base)
		variation_seed:     wp.variation_seed
		variation_strength: wp.variation_strength
		guidance_clamp:     wp.guidance_clamp
		blur_contrast:      wp.blur_contrast
		spectral_balance:   wp.spectral_balance
		token_merge_ratio:  wp.token_merge_ratio
		color_match:        wp.color_match
		regional_zones:     wp.regional_zones
		reference_guide:    wp.reference_guide
		attribute_cutoff:   wp.attribute_cutoff
	}
}

fn apply_wave_opts_to_edit_req(base &diffusion.ImageEditRequest, m map[string]json2.Any) !diffusion.ImageEditRequest {
	return diffusion.ImageEditRequest{
		...(*base)
		soft_blend:    parse_soft_blend_cfg(m)!
		tiled_upscale: parse_tiled_upscale_cfg(m)!
	}
}

struct MultipartPart {
	name     string
	filename string
	body     []u8
}

fn extract_multipart_boundary(content_type string) !string {
	for seg in content_type.split(';') {
		t := seg.trim_space()
		if t.to_lower().starts_with('boundary=') {
			mut b := t[9..].trim_space()
			if b.len >= 2 && b[0] == `"` && b[b.len - 1] == `"` {
				b = b[1..b.len - 1]
			}
			if b.len == 0 {
				return error('empty multipart boundary')
			}
			return b
		}
	}
	return error('missing multipart boundary in Content-Type')
}

fn parse_multipart_form(body string, content_type string) ![]MultipartPart {
	boundary := extract_multipart_boundary(content_type)!
	if boundary.len == 0 || boundary.len > max_multipart_boundary_len {
		return error('multipart boundary length ${boundary.len} out of bounds [1, ${max_multipart_boundary_len}]')
	}
	first_delim := '--${boundary}'
	mid_delim := '\r\n--${boundary}'
	mut pos := 0
	if body.starts_with(first_delim) {
		pos = first_delim.len
	} else if idx := body.index(mid_delim) {
		pos = idx + mid_delim.len
	} else {
		return error('malformed multipart body: boundary not found')
	}
	mut parts := []MultipartPart{}
	mut saw_close := false
	for pos < body.len {
		if parts.len >= max_multipart_parts {
			return error('multipart request exceeds maximum part count (${max_multipart_parts})')
		}
		if body[pos..].starts_with('--') {
			saw_close = true
			break
		}
		if !body[pos..].starts_with('\r\n') {
			return error('malformed multipart body: expected CRLF after boundary')
		}
		pos += 2
		next_rel := body.index_after(mid_delim, pos) or {
			return error('malformed multipart body: missing closing boundary')
		}
		part_raw := body[pos..next_rel]
		pos = next_rel + mid_delim.len
		hdr_end := part_raw.index('\r\n\r\n') or {
			return error('malformed multipart part: missing header separator')
		}
		hdr_txt := part_raw[..hdr_end]
		payload := part_raw[hdr_end + 4..]
		mut name := ''
		mut filename := ''
		for line in hdr_txt.split('\r\n') {
			if line.to_lower().starts_with('content-disposition:') {
				for seg in line.split(';') {
					ts := seg.trim_space()
					tl := ts.to_lower()
					if tl.starts_with('name=') {
						name = ts[5..].trim('"')
					} else if tl.starts_with('filename=') {
						filename = ts[9..].trim('"')
					}
				}
			}
		}
		if name.len > 0 {
			parts << MultipartPart{
				name:     name
				filename: filename
				body:     payload.bytes()
			}
		}
	}
	if !saw_close {
		return error('malformed multipart body: missing closing boundary terminator')
	}
	return parts
}
