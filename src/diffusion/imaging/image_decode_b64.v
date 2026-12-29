// Bounded base64 image, RGBA conversion, and selection-mask decoding helpers
// shared by diffusion tooling, image_agent, and image_routes.
module imaging

import diffusion.core

pub const max_postproc_api_dim = 8192
pub const max_postproc_api_pixels = i64(8192) * 8192

pub fn decode_bounded_image_b64(raw_b64 string, label string) !core.DecodedPixels {
	_, raw_bytes := decode_base64_image(raw_b64)!
	px := decode_image(raw_bytes)!
	if px.width <= 0 || px.height <= 0 || px.width > max_postproc_api_dim
		|| px.height > max_postproc_api_dim
		|| i64(px.width) * i64(px.height) > max_postproc_api_pixels {
		return error('${label}: image dimensions ${px.width}x${px.height} exceed ${max_postproc_api_dim}x${max_postproc_api_dim} cap')
	}
	return px
}

pub fn to_rgba_u8(px core.DecodedPixels) ![]u8 {
	n := px.width * px.height
	if px.channels == 4 {
		return px.pixels
	}
	if px.channels == 3 {
		mut out := []u8{len: n * 4}
		for i := 0; i < n; i++ {
			out[i * 4] = px.pixels[i * 3]
			out[i * 4 + 1] = px.pixels[i * 3 + 1]
			out[i * 4 + 2] = px.pixels[i * 3 + 2]
			out[i * 4 + 3] = 255
		}
		return out
	}
	if px.channels == 1 {
		mut out := []u8{len: n * 4}
		for i := 0; i < n; i++ {
			v := px.pixels[i]
			out[i * 4] = v
			out[i * 4 + 1] = v
			out[i * 4 + 2] = v
			out[i * 4 + 3] = 255
		}
		return out
	}
	return error('unsupported channel count: ${px.channels}')
}

pub fn decode_selection_mask_b64(raw_b64 string, expected_w int, expected_h int) ![]u8 {
	if raw_b64.trim_space().len == 0 {
		return []u8{}
	}
	px := decode_bounded_image_b64(raw_b64, 'selection')!
	if px.width != expected_w || px.height != expected_h {
		return error('selection mask dimensions ${px.width}x${px.height} != image ${expected_w}x${expected_h}')
	}
	n := expected_w * expected_h
	mut out := []u8{len: n}
	if px.channels == 1 {
		return px.pixels
	}
	for i := 0; i < n; i++ {
		out[i] = px.pixels[i * px.channels]
	}
	return out
}
