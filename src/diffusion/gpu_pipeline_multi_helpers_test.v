// Unit tests for multi-reference latent blending and reference image validation.
// Verifies uniform element-wise averaging across base + extra latents and
// fail-closed rejection of empty, mismatched, or non-finite inputs.
module diffusion

import math

fn test_blend_reference_latents_f32() {
	// Single base latent returns exact copy.
	single := blend_reference_latents_f32([f32(1.0), -2.0, 3.5], [][]f32{}) or { panic(err) }
	assert single == [f32(1.0), -2.0, 3.5]

	// Base + 2 extra latents returns uniform mean.
	mean3 := blend_reference_latents_f32([f32(1.0), 2.0, 3.0], [
		[f32(4.0), 5.0, 6.0],
		[f32(7.0), 8.0, 9.0],
	]) or { panic(err) }
	assert math.abs(f64(mean3[0]) - 4.0) < 1e-6
	assert math.abs(f64(mean3[1]) - 5.0) < 1e-6
	assert math.abs(f64(mean3[2]) - 6.0) < 1e-6

	// Empty base + extra latents works cleanly.
	no_base := blend_reference_latents_f32([]f32{}, [
		[f32(2.0), 6.0],
		[f32(4.0), 10.0],
	]) or { panic(err) }
	assert math.abs(f64(no_base[0]) - 3.0) < 1e-6
	assert math.abs(f64(no_base[1]) - 8.0) < 1e-6

	// Empty everything fails closed.
	if _ := blend_reference_latents_f32([]f32{}, [][]f32{}) {
		assert false, 'expected empty input error'
	}
	// Empty extra latent entry fails closed.
	if _ := blend_reference_latents_f32([f32(1.0)], [[]f32{}]) {
		assert false, 'expected empty extra_lats error'
	}
	// Mismatched length fails closed.
	if _ := blend_reference_latents_f32([f32(1.0), 2.0], [[f32(1.0)]]) {
		assert false, 'expected length mismatch error'
	}
	// Non-finite values fail closed.
	if _ := blend_reference_latents_f32([f32(math.nan()), 1.0], [[f32(1.0), 2.0]]) {
		assert false, 'expected NaN base_lat error'
	}
	if _ := blend_reference_latents_f32([f32(1.0), 2.0], [[f32(math.inf(1)), 2.0]]) {
		assert false, 'expected Inf extra_lats error'
	}
	// validate_reference_images_b64 enforces <= 4 non-empty images.
	validate_reference_images_b64(['a', 'b', 'c', 'd']) or { panic(err) }
	if _ := validate_reference_images_b64(['a', 'b', 'c', 'd', 'e']) {
		assert false, 'expected >4 reference_images_b64 error'
	}
	if _ := validate_reference_images_b64(['a', '  ']) {
		assert false, 'expected blank reference_images_b64 error'
	}
}
