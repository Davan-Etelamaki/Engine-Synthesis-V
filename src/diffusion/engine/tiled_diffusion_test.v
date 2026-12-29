// Scope: Unit tests for overlapping tile planning, seam-pass shifting, raised-cosine weights, and blending.
// Targets: build_tile_plan, build_seam_tile_plan, raised_cosine_tile_weight, run_tiled_upscale_pixels_with_spec.
// Invariants: full canvas coverage (w_sum > 0), exact constant preservation, smooth seams, fail-fast bounds.
// Roofline: host-side float32 blending reference across single-tile, multi-tile, and odd dimensions.
module engine

import math
import diffusion.core

fn test_build_tile_plan_coverage_and_seam_shift() {
	// Single-tile fast path when image fits inside tile_size.
	single := core.build_tile_plan(128, 96, 256, 32) or { panic(err) }
	assert single.tiles.len == 1
	assert single.tiles[0].x == 0 && single.tiles[0].y == 0
	assert single.tiles[0].w == 128 && single.tiles[0].h == 96

	// Multi-tile odd canvas guarantees every pixel covered by >= 1 tile.
	w := 500
	h := 370
	plan := core.build_tile_plan(w, h, 200, 40) or { panic(err) }
	assert plan.tiles.len > 1
	mut cov := []int{len: w * h}
	for t in plan.tiles {
		assert t.x >= 0 && t.y >= 0 && t.x + t.w <= w && t.y + t.h <= h
		for ly := 0; ly < t.h; ly++ {
			for lx := 0; lx < t.w; lx++ {
				cov[(t.y + ly) * w + (t.x + lx)]++
			}
		}
	}
	for p in cov {
		assert p >= 1
	}

	// Half-shift seam plan produces shifted interior tile starts and covers all pixels.
	seam := core.build_seam_tile_plan(w, h, 200, 40) or { panic(err) }
	assert seam.tiles.len >= plan.tiles.len
	mut saw_shifted := false
	for t in seam.tiles {
		if t.x == 80 || t.y == 80 {
			saw_shifted = true
		}
	}
	assert saw_shifted
	mut seam_cov := []int{len: w * h}
	for t in seam.tiles {
		for ly := 0; ly < t.h; ly++ {
			for lx := 0; lx < t.w; lx++ {
				seam_cov[(t.y + ly) * w + (t.x + lx)]++
			}
		}
	}
	for p in seam_cov {
		assert p >= 1
	}
}

fn test_raised_cosine_weights_and_blend_invariants() {
	ws := core.raised_cosine_tile_weight(64, 48, 12, 8)
	assert ws.len == 64 * 48
	for v in ws {
		assert v > 0.0 && v <= 1.0
	}
	// Center plateau equals exact 1.0; left/right edge symmetry holds.
	assert math.abs(f64(ws[24 * 64 + 32]) - 1.0) < 1e-6
	assert math.abs(f64(ws[24 * 64 + 0]) - f64(ws[24 * 64 + 63])) < 1e-6
	assert ws[24 * 64 + 0] < ws[24 * 64 + 6]
	assert ws[24 * 64 + 6] < ws[24 * 64 + 12]

	// Constant-image blend is exact across overlapping tiles.
	// Constant canvas across overlapping tiles must reproduce exact constant values via streaming blend.
	const_src := core.DecodedPixels{
		pixels:   []u8{len: 96 * 80 * 3, init: 123}
		width:    96
		height:   80
		channels: 3
	}
	const_cfg := core.TiledUpscaleConfig{
		enabled:   true
		scale:     1.0
		tile_size: 48
		overlap:   16
		seam_pass: false
	}
	const_pass := fn (tile core.DecodedPixels, spec core.TileSpec) !core.DecodedPixels {
		_ = spec
		return tile
	}
	blended := run_tiled_upscale_pixels_with_spec(&const_src, const_cfg, const_pass) or {
		panic(err)
	}
	assert blended.width == 96 && blended.height == 80 && blended.channels == 3
	for v in blended.pixels {
		assert v == 123
	}

	// Overlapping distinct tiles produce smooth monotonic ramp in overlap band (no hard seam step).
	ramp_src := core.DecodedPixels{
		pixels:   []u8{len: 80 * 16 * 3, init: 0}
		width:    80
		height:   16
		channels: 3
	}
	ramp_cfg := core.TiledUpscaleConfig{
		enabled:   true
		scale:     1.0
		tile_size: 48
		overlap:   16
		seam_pass: false
	}
	ramp_pass := fn (tile core.DecodedPixels, spec core.TileSpec) !core.DecodedPixels {
		val := if spec.x == 0 { u8(0) } else { u8(255) }
		return core.DecodedPixels{
			pixels:   []u8{len: tile.width * tile.height * 3, init: val}
			width:    tile.width
			height:   tile.height
			channels: 3
		}
	}
	smooth := run_tiled_upscale_pixels_with_spec(&ramp_src, ramp_cfg, ramp_pass) or {
		panic(err)
	}
	row := 8 * 80 * 3
	assert smooth.pixels[row + 0] == 0
	assert smooth.pixels[row + 79 * 3] == 255
	for x := 32; x < 47; x++ {
		assert smooth.pixels[row + x * 3] <= smooth.pixels[row + (x + 1) * 3]
	}
}

fn test_tile_plan_and_blend_fail_fast_guards() {
	mut bad_ov := false
	_ := core.build_tile_plan(64, 64, 32, 32) or {
		bad_ov = true
		core.TilePlan{}
	}
	assert bad_ov

	mut bad_dim := false
	_ := core.build_tile_plan(0, 64, 32, 8) or {
		bad_dim = true
		core.TilePlan{}
	}
	assert bad_dim

	// Uncovered pixel must fail fast in streaming finalize_tile_canvas.
	gap_base := core.DecodedPixels{
		pixels:   []u8{len: 32 * 16 * 3}
		width:    32
		height:   16
		channels: 3
	}
	mut gap_err := false
	_ := finalize_tile_canvas([]f32{len: 32 * 16 * 3}, []f32{len: 32 * 16}, &gap_base, 32, 16,
		3, false) or {
		gap_err = true
		core.DecodedPixels{}
	}
	assert gap_err

	// Non-positive / NaN channel mismatch must fail fast in run_tiled_upscale_pixels_with_spec.
	ok_src := core.DecodedPixels{
		pixels:   []u8{len: 16 * 16 * 3}
		width:    16
		height:   16
		channels: 3
	}
	bad_ch_pass := fn (tile core.DecodedPixels, spec core.TileSpec) !core.DecodedPixels {
		_ = spec
		return core.DecodedPixels{
			pixels:   []u8{len: tile.width * tile.height * 4}
			width:    tile.width
			height:   tile.height
			channels: 4
		}
	}
	mut ch_err := false
	_ := run_tiled_upscale_pixels_with_spec(&ok_src, core.TiledUpscaleConfig{
		enabled:   true
		scale:     1.0
		tile_size: 16
		overlap:   0
	}, bad_ch_pass) or {
		ch_err = true
		core.DecodedPixels{}
	}
	assert ch_err
}

fn test_run_tiled_upscale_pixels_with_seam_pass() {
	// Coordinate-encoded non-uniform gradient source (64x64) -> 2x upscale (128x128).
	mut src_px := []u8{len: 64 * 64 * 3}
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			off := (y * 64 + x) * 3
			src_px[off] = u8(x * 4)
			src_px[off + 1] = u8(y * 4)
			src_px[off + 2] = u8((x + y) * 2)
		}
	}
	src := core.DecodedPixels{
		pixels:   src_px
		width:    64
		height:   64
		channels: 3
	}
	cfg_no_seam := core.TiledUpscaleConfig{
		enabled:   true
		scale:     2.0
		tile_size: 64
		overlap:   16
		denoise:   0.35
		seam_pass: false
	}
	cfg_seam := core.TiledUpscaleConfig{
		enabled:   true
		scale:     2.0
		tile_size: 64
		overlap:   16
		denoise:   0.35
		seam_pass: true
	}
	mut calls_no_seam := 0
	c0_ptr := &calls_no_seam
	pass_count0 := fn [c0_ptr] (tile core.DecodedPixels) !core.DecodedPixels {
		unsafe {
			*c0_ptr += 1
		}
		return tile
	}
	out0 := run_tiled_upscale_pixels(&src, cfg_no_seam, pass_count0) or { panic(err) }
	assert out0.width == 128 && out0.height == 128 && out0.channels == 3
	assert calls_no_seam > 1
	// Gradient orientation check: right side brighter in R, bottom side brighter in G.
	assert out0.pixels[(10 * 128 + 110) * 3] > out0.pixels[(10 * 128 + 10) * 3] + 150
	assert out0.pixels[(110 * 128 + 10) * 3 + 1] > out0.pixels[(10 * 128 + 10) * 3 + 1] + 150

	// Seam pass invokes additional shifted tiles and smoothly blends tile-dependent bias.
	mut calls_seam := 0
	cs_ptr := &calls_seam
	pass_bias := fn [cs_ptr] (tile core.DecodedPixels) !core.DecodedPixels {
		mut bias := 0
		unsafe {
			bias = if *cs_ptr % 2 == 0 { 20 } else { -20 }
			*cs_ptr += 1
		}
		mut p := tile.pixels.clone()
		for i := 0; i < p.len; i++ {
			v := int(p[i]) + bias
			p[i] = u8(if v < 0 {
				0
			} else if v > 255 {
				255
			} else {
				v
			})
		}
		return core.DecodedPixels{
			pixels:   p
			width:    tile.width
			height:   tile.height
			channels: tile.channels
		}
	}
	out_s := run_tiled_upscale_pixels(&src, cfg_seam, pass_bias) or { panic(err) }
	assert calls_seam > calls_no_seam, 'seam_pass must run extra tiles (${calls_seam} vs ${calls_no_seam})'
	// Adjacent jump inside overlap region must stay far below the raw 40-level tile bias step.
	mut max_jump := 0
	for x := 48; x < 64; x++ {
		d := int(math.abs(f64(out_s.pixels[(64 * 128 + x + 1) * 3]) - f64(out_s.pixels[(64 * 128 + x) * 3])))
		if d > max_jump {
			max_jump = d
		}
	}
	assert max_jump < 20, 'tile bias seam not smoothly blended: max_jump=${max_jump}'

	// Error propagation and invalid scale guards fail fast.
	for bad_scale in [f32(0.0), f32(-1.0), f32(9.0), f32(math.nan())] {
		if _ := run_tiled_upscale_pixels(&src, core.TiledUpscaleConfig{
			enabled:   true
			scale:     bad_scale
			tile_size: 64
			overlap:   16
		}, pass_count0) {
			assert false, 'invalid scale ${bad_scale} must fail fast'
		}
	}
	pass_err := fn (_tile core.DecodedPixels) !core.DecodedPixels {
		return error('injected tile failure')
	}
	if _ := run_tiled_upscale_pixels(&src, cfg_no_seam, pass_err) {
		assert false, 'pass_fn error must propagate'
	}

	// Direct run_tiled_upscale_pixels_with_spec coverage verifying TileSpec bounds.
	mut spec_calls := 0
	mut sc_ptr := &spec_calls
	pass_spec := fn [sc_ptr] (tile core.DecodedPixels, spec core.TileSpec) !core.DecodedPixels {
		assert spec.w == tile.width && spec.h == tile.height
		assert spec.x >= 0 && spec.y >= 0
		unsafe {
			*sc_ptr += 1
		}
		return tile
	}
	out_spec := run_tiled_upscale_pixels_with_spec(&src, cfg_no_seam, pass_spec) or { panic(err) }
	assert out_spec.width == 128 && out_spec.height == 128
	expected_plan := core.build_tile_plan(128, 128, cfg_no_seam.tile_size, cfg_no_seam.overlap)!
	assert spec_calls == expected_plan.tiles.len
}
