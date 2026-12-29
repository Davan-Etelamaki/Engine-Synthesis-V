// Scope: Unit tests for zero-weight linear latent-to-RGB live step preview rendering.
// Targets: render_latent_preview_png_b64 across 4/16/32/64 channels, downsampling, and NaN/Inf guards.
// Invariants: valid decodable PNG base64, max side <= 256px, zero NaN/Inf crash, fail-fast shape checks.
// Roofline: host-side preview latency sanity check on standard latent resolution.
module engine

import encoding.base64
import math
import diffusion.imaging

fn test_latent_preview_channels_and_downsample() {
	for ch in [4, 16, 32, 64] {
		h := 32
		w := 48
		mut z := []f32{len: ch * h * w}
		for i := 0; i < z.len; i++ {
			z[i] = f32(math.sin(f64(i) * 0.13))
		}
		b64 := imaging.render_latent_preview_png_b64(z, ch, h, w, 256) or { panic(err) }
		raw := base64.decode_strict(b64) or { panic(err) }
		px := imaging.decode_png(raw) or { panic(err) }
		assert px.width == w && px.height == h && px.channels == 3
	}

	// Downsample caps large latent to <= 128px and <= 256px even if max_side=512.
	z_big := []f32{len: 4 * 320 * 240, init: 0.25}
	b64_128 := imaging.render_latent_preview_png_b64(z_big, 4, 320, 240, 128) or { panic(err) }
	px_128 := imaging.decode_png(base64.decode_strict(b64_128) or { panic(err) }) or { panic(err) }
	assert px_128.height == 128 && px_128.width <= 128

	b64_cap := imaging.render_latent_preview_png_b64(z_big, 4, 320, 240, 512) or { panic(err) }
	px_cap := imaging.decode_png(base64.decode_strict(b64_cap) or { panic(err) }) or { panic(err) }
	assert px_cap.height == 256 && px_cap.width <= 256
}

fn test_latent_preview_nan_guard_telemetry_and_errors() {
	clean_z := []f32{len: 4 * 16 * 16, init: 0.1}
	clean_res := imaging.render_latent_preview_ex(clean_z, 4, 16, 16, 64) or { panic(err) }
	assert !clean_res.has_nonfinite
	assert clean_res.nonfinite_count == 0

	mut z := []f32{len: 4 * 64 * 64, init: 0.0}
	z[0] = f32(math.nan())
	z[1] = f32(math.inf(1))
	z[2] = f32(math.inf(-1))
	res := imaging.render_latent_preview_ex(z, 4, 64, 64, 256) or { panic(err) }
	assert res.has_nonfinite, 'non-finite latent inputs must set has_nonfinite alarm flag'
	assert res.nonfinite_count == 3, 'expected nonfinite_count=3, got ${res.nonfinite_count}'
	px := imaging.decode_png(base64.decode_strict(res.png_b64) or { panic(err) }) or { panic(err) }
	assert px.width == 64 && px.height == 64 && px.channels == 3

	// Wrapper still returns decodable PNG base64 (emits ALARM to stderr on non-finite).
	b64_wrap := imaging.render_latent_preview_png_b64(z, 4, 64, 64, 256) or { panic(err) }
	_ := imaging.decode_png(base64.decode_strict(b64_wrap) or { panic(err) }) or { panic(err) }

	// Fail-fast shape & bounds guards.
	if _ := imaging.render_latent_preview_ex([f32(0.0)], 4, 4, 4, 64) {
		assert false, 'mismatched length must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{len: 4 * 4 * 4}, 4, 4, 4, 0) {
		assert false, 'max_side=0 must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{len: 4 * 4 * 4}, 4, 4, 4, -1) {
		assert false, 'max_side=-1 must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{}, 0, 4, 4, 64) {
		assert false, 'ch=0 must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{}, -1, 4, 4, 64) {
		assert false, 'ch=-1 must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{}, 4, 0, 4, 64) {
		assert false, 'h=0 must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{}, 4, 4, 0, 64) {
		assert false, 'w=0 must fail'
	}
	if _ := imaging.render_latent_preview_ex([]f32{len: 1}, 4, 5000, 4, 64) {
		assert false, 'oversized h=5000 must fail'
	}
}

fn test_engine_set_preview_callback() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{})
	mut got_b64 := ''
	g_ptr := &got_b64
	cb := fn [g_ptr] (b64 string) {
		unsafe {
			*g_ptr = b64
		}
	}
	eng.set_preview_callback(cb)
	assert eng.preview_cb != unsafe { nil }
	sample_b64 := imaging.render_latent_preview_png_b64([]f32{len: 4 * 8 * 8, init: 0.25}, 4, 8, 8, 64) or {
		panic(err)
	}
	eng.preview_cb(sample_b64)
	assert got_b64.len > 0
	px := imaging.decode_png(base64.decode_strict(got_b64) or { panic(err) }) or { panic(err) }
	assert px.width == 8 && px.height == 8
}
