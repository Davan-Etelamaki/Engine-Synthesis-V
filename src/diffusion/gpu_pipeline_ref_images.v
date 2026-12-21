// Multi-reference latent guidance helpers shared across Qwen-Image 2.1 and
// SD/SDXL/FLUX denoising pipelines. Decodes and letterbox-pads reference images
// to 3-channel RGB without stretching and computes finite element-wise mean latents.
module diffusion

import math

pub const max_reference_images = 4

// blend_reference_latents_f32 returns the element-wise uniform mean across
// base_lat (when non-empty) and every latent in extra_lats. Fails closed on
// empty inputs, mismatched lengths, or non-finite values.
pub fn blend_reference_latents_f32(base_lat []f32, extra_lats [][]f32) ![]f32 {
	mut expected := 0
	mut count := 0
	if base_lat.len > 0 {
		expected = base_lat.len
		count = 1
	}
	for i, el in extra_lats {
		if el.len == 0 {
			return error('blend_reference_latents_f32: extra_lats[${i}] is empty')
		}
		if expected == 0 {
			expected = el.len
		} else if el.len != expected {
			return error('blend_reference_latents_f32: extra_lats[${i}] len ${el.len} != expected ${expected}')
		}
		count++
	}
	if count == 0 || expected == 0 {
		return error('blend_reference_latents_f32: requires at least one non-empty latent')
	}
	mut acc := []f64{len: expected}
	if base_lat.len > 0 {
		for j := 0; j < expected; j++ {
			v := f64(base_lat[j])
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('blend_reference_latents_f32: non-finite value in base_lat at ${j}')
			}
			acc[j] += v
		}
	}
	for i, el in extra_lats {
		for j := 0; j < expected; j++ {
			v := f64(el[j])
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('blend_reference_latents_f32: non-finite value in extra_lats[${i}] at ${j}')
			}
			acc[j] += v
		}
	}
	inv := f64(1.0) / f64(count)
	mut out := []f32{len: expected}
	for j := 0; j < expected; j++ {
		val := acc[j] * inv
		if math.is_nan(val) || math.is_inf(val, 0) {
			return error('blend_reference_latents_f32: non-finite output at ${j}')
		}
		out[j] = f32(val)
	}
	return out
}

fn decode_resize_ref_rgb(ref_b64 string, target_w int, target_h int) !DecodedPixels {
	_, raw := decode_base64_image(ref_b64)!
	px := decode_image(raw)!
	rgb_src := normalize_init_image_rgb(&px, px.width, px.height)!
	return resize_pixels_for_edit_mode(&rgb_src, target_w, target_h, .pad, [u8(0), 0, 0, 0]!, true)
}

fn validate_reference_images_b64(refs []string) ! {
	if refs.len > max_reference_images {
		return error('reference_images_b64 exceeds maximum of ${max_reference_images} images (got ${refs.len})')
	}
	for i, b64 in refs {
		if b64.trim_space().len == 0 {
			return error('reference_images_b64[${i}] must be non-empty')
		}
	}
}
