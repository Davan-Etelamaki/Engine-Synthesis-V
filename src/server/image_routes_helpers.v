// Shared HTTP response and request-parsing helpers for image routes.
// Extracted from image_routes.v to keep handler dispatch concise and modular.
module server

import diffusion
import json2
import net.http

fn image_json_resp(status http.Status, body string) http.Response {
	mut resp := json_resp(status, body)
	resp.header.set(.cache_control, 'no-store')
	resp.header.set_custom('X-Image-Stateless', 'true') or {}
	return resp
}

fn image_binary_resp(img diffusion.EncodedImage) http.Response {
	mut hdr := http.Header{}
	hdr.set(.content_type, img.mime_type)
	hdr.set(.content_length, '${img.data.len}')
	hdr.set(.cache_control, 'no-store')
	hdr.set_custom('X-Image-Width', '${img.width}') or {}
	hdr.set_custom('X-Image-Height', '${img.height}') or {}
	hdr.set_custom('X-Image-Seed', '${img.seed}') or {}
	hdr.set_custom('X-Image-Stateless', 'true') or {}
	return http.Response{
		status_code: 200
		header:      hdr
		body:        img.data.bytestr()
	}
}

fn req_accepts_image(req http.Request) bool {
	acc := (req.header.get(.accept) or { '' }).to_lower()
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
		weight := if v := m['weight'] { f32(v.f64()) } else { f32(1.0) }
		text_w := if v := m['text_weight'] { f32(v.f64()) } else { weight }
		start_s := if v := m['start_step'] { f32(v.f64()) } else { f32(0.0) }
		end_s := if v := m['end_step'] { f32(v.f64()) } else { f32(1.0) }
		out << diffusion.LoraUnit{
			name:        name
			weight:      weight
			text_weight: text_w
			start_step:  start_s
			end_step:    end_s
		}
	}
	return out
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
