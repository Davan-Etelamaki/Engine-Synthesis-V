// Tests for dirty-region tiled edit graph geometry, halo propagation,
// tile grid/mip key generation, and Extended Difference of Gaussians (xdog)
// preprocessing including flat-image, stroke-polarity, inversion, and
// fail-closed parameter validation checks.
module diffusion

import math

fn test_inflate_and_intersect_rect() {
	bounds := RectI{
		x: 0
		y: 0
		w: 100
		h: 80
	}
	r := RectI{
		x: 5
		y: 4
		w: 20
		h: 10
	}
	infl := inflate_rect(r, 8, bounds)
	assert infl == RectI{
		x: 0
		y: 0
		w: 33
		h: 22
	}
	assert intersect_rect(RectI{ x: 0, y: 0, w: 10, h: 10 }, RectI{ x: 10, y: 0, w: 5, h: 5 }).w == 0
	assert !rects_overlap(RectI{ x: 0, y: 0, w: 10, h: 10 }, RectI{ x: 10, y: 0, w: 5, h: 5 })
	assert rects_overlap(RectI{ x: 0, y: 0, w: 10, h: 10 }, RectI{ x: 9, y: 9, w: 5, h: 5 })
	u := union_rect(RectI{ x: 2, y: 3, w: 4, h: 5 }, RectI{ x: 10, y: 1, w: 2, h: 4 })
	assert u == RectI{
		x: 2
		y: 1
		w: 10
		h: 7
	}
	assert inflate_rect(RectI{ x: 0, y: 0, w: 0, h: 10 }, 4, bounds) == RectI{}
	// Disjoint on X axis only (overlapping Y) must clamp to empty RectI{}.
	assert inflate_rect(RectI{ x: 120, y: 10, w: 10, h: 10 }, 4, bounds) == RectI{}
	// Disjoint on Y axis only (overlapping X) must clamp to empty RectI{}.
	assert inflate_rect(RectI{ x: 10, y: 100, w: 10, h: 10 }, 4, bounds) == RectI{}
	// Negative pad shrinking width to <= 0 while height stays > 0 must clamp to empty RectI{}.
	assert inflate_rect(RectI{ x: 10, y: 10, w: 6, h: 20 }, -4, bounds) == RectI{}
}

fn test_coalesce_dirty_rects() {
	rects := [
		RectI{ x: 0, y: 0, w: 10, h: 10 },
		RectI{ x: 10, y: 0, w: 10, h: 10 },
		RectI{ x: 50, y: 50, w: 10, h: 10 },
		RectI{ x: 55, y: 52, w: 8, h: 8 },
		RectI{ x: 0, y: 0, w: 0, h: 5 },
	]
	merged := coalesce_dirty_rects(rects, 10)
	assert merged.len == 2
	assert merged[0] == RectI{
		x: 0
		y: 0
		w: 20
		h: 10
	}
	assert merged[1] == RectI{
		x: 50
		y: 50
		w: 13
		h: 10
	}
	capped := coalesce_dirty_rects(merged, 1)
	assert capped.len == 1
	assert capped[0] == RectI{
		x: 0
		y: 0
		w: 63
		h: 60
	}
}

fn test_dirty_propagate_halo_and_revs() {
	bounds := RectI{
		x: 0
		y: 0
		w: 128
		h: 128
	}
	nodes := [
		EditNode{
			id:        1
			kind:      .source_layer
			parent_id: 0
			op_name:   'base'
			region:    RectI{ x: 20, y: 20, w: 16, h: 16 }
			halo_px:   2
		},
		EditNode{
			id:        2
			kind:      .adjustment
			parent_id: 1
			op_name:   'blur'
			region:    bounds
			halo_px:   4
		},
		EditNode{
			id:        3
			kind:      .blend_compose
			parent_id: 2
			op_name:   'compose'
			region:    bounds
			halo_px:   1
		},
	]
	mut tracker := DirtyTracker{
		node_rev: map[u64]u64{}
	}
	out := dirty_propagate(nodes, 1, bounds, mut tracker)
	// Total halo: 2 (node 1) + 4 (node 2) + 1 (node 3) = 7 px on each side.
	assert out.len == 1
	assert out[0] == RectI{
		x: 13
		y: 13
		w: 30
		h: 30
	}
	assert tracker.node_rev[1] == 1
	assert tracker.node_rev[2] == 1
	assert tracker.node_rev[3] == 1
	assert tracker.dirty_rects.len == 1
	assert tracker.dirty_rects[0] == out[0]
	assert tracker.drift_guard.initialized
	assert tracker.last_drift_report.pass_index == 1
	assert tracker.last_drift_report.edit_delta > 0.0
	assert tracker.clamped_strength >= tracker.drift_guard.cfg.quantiles.strength_min

	// Empty-region root produces coalesced.len == 0 and leaves drift_guard uninitialized.
	mut empty_tracker := DirtyTracker{
		node_rev: map[u64]u64{}
	}
	empty_out := dirty_propagate([
		EditNode{
			id:        10
			kind:      .source_layer
			parent_id: 0
			op_name:   'empty'
			region:    RectI{ x: 0, y: 0, w: 0, h: 0 }
		},
	], 10, bounds, mut empty_tracker)
	assert empty_out.len == 0
	assert !empty_tracker.drift_guard.initialized
}

fn test_tile_keys_for_rect_grid_and_mip() {
	keys0 := tile_keys_for_rect(RectI{ x: 0, y: 0, w: 64, h: 64 }, 32, 0, 7, 0xabcd)
	assert keys0.len == 4
	assert keys0[0] == TileKey{
		node_id:   7
		node_hash: 0xabcd
		tile_x:    0
		tile_y:    0
		mip_level: 0
	}
	assert keys0[3] == TileKey{
		node_id:   7
		node_hash: 0xabcd
		tile_x:    1
		tile_y:    1
		mip_level: 0
	}
	// Mip level 1 halves coordinates: [0,64) -> [0,32), fits in 1 tile of size 32.
	keys1 := tile_keys_for_rect(RectI{ x: 0, y: 0, w: 64, h: 64 }, 32, 1, 7, 0xabcd)
	assert keys1.len == 1
	assert keys1[0].mip_level == 1
	assert keys1[0].tile_x == 0
	assert keys1[0].tile_y == 0
	// Boundary-straddling rect [31, 33) x [0, 1) touches tiles (0,0) and (1,0).
	keys_straddle := tile_keys_for_rect(RectI{ x: 31, y: 0, w: 2, h: 1 }, 32, 0, 9, 0x1234)
	assert keys_straddle.len == 2
	assert keys_straddle[0].tile_x == 0
	assert keys_straddle[1].tile_x == 1
	assert tile_keys_for_rect(RectI{ x: 0, y: 0, w: 0, h: 10 }, 32, 0, 1, 1).len == 0
	assert tile_keys_for_rect(RectI{ x: 0, y: 0, w: 10, h: 10 }, 0, 0, 1, 1).len == 0
	assert tile_keys_for_rect(RectI{ x: 0, y: 0, w: 10, h: 10 }, 32, -1, 1, 1).len == 0
}

fn test_apply_xdog_rgb_flat_and_stroke_polarity() {
	w := 24
	h := 24
	mut flat := []u8{len: w * h * 3}
	for i in 0 .. flat.len {
		flat[i] = 200
	}
	flat_out := apply_xdog_rgb(flat, w, h, 0.8, 1.6, 20.0, 0.01, 10.0, false) or {
		panic('unexpected xdog error on flat image: ${err}')
	}
	for b in flat_out {
		assert b == 0
	}

	// Dark vertical stroke on white canvas produces bright stroke on black canvas.
	mut img := []u8{len: w * h * 3}
	for i in 0 .. img.len {
		img[i] = 255
	}
	for y in 0 .. h {
		for x in 11 .. 13 {
			base := (y * w + x) * 3
			img[base] = 0
			img[base + 1] = 0
			img[base + 2] = 0
		}
	}
	stroke_out := apply_xdog_rgb(img, w, h, 0.8, 1.6, 20.0, 0.01, 10.0, false) or {
		panic('unexpected xdog error on stroke image: ${err}')
	}
	inv_out := apply_xdog_rgb(img, w, h, 0.8, 1.6, 20.0, 0.01, 10.0, true) or {
		panic('unexpected xdog error on inverted stroke image: ${err}')
	}
	center := (12 * w + 12) * 3
	corner := 0
	assert stroke_out[center] > 180
	assert stroke_out[corner] < 10
	// Inverted output flips polarity.
	assert inv_out[center] < 75
	assert inv_out[corner] > 245
	// Check exact complement within rounding tolerance.
	assert int(math.abs(f64(int(stroke_out[center]) + int(inv_out[center]) - 255))) <= 1
}

fn test_apply_xdog_rgb_invalid_params_fail_closed() {
	rgb := []u8{len: 4 * 4 * 3}
	if _ := apply_xdog_rgb(rgb, 0, 4, 0.8, 1.6, 20.0, 0.01, 10.0, false) {
		assert false, 'expected error for w=0'
	}
	if _ := apply_xdog_rgb(rgb, 4, 4, 0.0, 1.6, 20.0, 0.01, 10.0, false) {
		assert false, 'expected error for sigma=0'
	}
	if _ := apply_xdog_rgb(rgb, 4, 4, 0.8, 1.0, 20.0, 0.01, 10.0, false) {
		assert false, 'expected error for k<=1'
	}
	if _ := apply_xdog_rgb(rgb, 4, 4, 0.8, 1.6, 20.0, 0.01, 0.0, false) {
		assert false, 'expected error for phi<=0'
	}
	if _ := apply_xdog_rgb(rgb, 4, 4, f32(math.nan()), 1.6, 20.0, 0.01, 10.0, false) {
		assert false, 'expected error for NaN sigma'
	}
	if _ := apply_xdog_rgb(rgb[..10], 4, 4, 0.8, 1.6, 20.0, 0.01, 10.0, false) {
		assert false, 'expected error for mismatched byte length'
	}
}
