module diffusion

import math

const max_tile_image_dim = 16384
const min_tile_span = 8
const max_tile_span = 4096
const max_tile_count = 256

// TileSpec describes a single axis-aligned tile window inside a full canvas.
pub struct TileSpec {
pub:
	x     int
	y     int
	w     int
	h     int
	pad_x int
	pad_y int
}

// TilePlan holds the deterministic grid of overlapping tiles covering an image.
pub struct TilePlan {
pub:
	width     int
	height    int
	tile_size int
	overlap   int
	tiles     []TileSpec
}

fn validate_tile_params(img_w int, img_h int, tile_size int, overlap int, label string) ! {
	if img_w <= 0 || img_h <= 0 || img_w > max_tile_image_dim || img_h > max_tile_image_dim {
		return error('${label}: invalid image dims ${img_w}x${img_h} (expected [1, ${max_tile_image_dim}])')
	}
	if tile_size < min_tile_span || tile_size > max_tile_span {
		return error('${label}: tile_size=${tile_size} out of bounds [${min_tile_span}, ${max_tile_span}]')
	}
	max_overlap := tile_size / 2
	if overlap < 0 || overlap >= tile_size || overlap > max_overlap {
		return error('${label}: overlap=${overlap} must be in [0, ${max_overlap}]')
	}
	stride := tile_size - overlap
	min_stride := if tile_size / 4 > 1 { tile_size / 4 } else { 1 }
	if stride < min_stride {
		return error('${label}: stride=${stride} below minimum ${min_stride} for tile_size=${tile_size}')
	}
}

fn compute_axis_starts(total int, span int, stride int) []int {
	if total <= span {
		return [0]
	}
	mut starts := []int{}
	mut pos := 0
	for pos + span < total {
		starts << pos
		pos += stride
	}
	last := total - span
	if starts.len == 0 || starts[starts.len - 1] != last {
		starts << last
	}
	return starts
}

fn compute_seam_axis_starts(total int, span int, stride int) []int {
	if total <= span {
		return [0]
	}
	half := if stride > 1 { stride / 2 } else { 1 }
	mut starts := []int{cap: (total / stride) + 3}
	starts << 0
	mut pos := half
	for pos + span < total {
		if pos != starts[starts.len - 1] {
			starts << pos
		}
		pos += stride
	}
	last := total - span
	if last != starts[starts.len - 1] {
		starts << last
	}
	return starts
}

fn assemble_tile_plan(img_w int, img_h int, tile_size int, overlap int, xs []int, ys []int) !TilePlan {
	tile_count := i64(xs.len) * i64(ys.len)
	if tile_count <= 0 || tile_count > i64(max_tile_count) {
		return error('assemble_tile_plan: tile count ${tile_count} exceeds cap ${max_tile_count}')
	}
	pad_x_val := if img_w > tile_size { overlap } else { 0 }
	pad_y_val := if img_h > tile_size { overlap } else { 0 }
	mut tiles := []TileSpec{cap: int(tile_count)}
	for ty in ys {
		th := if ty + tile_size <= img_h { tile_size } else { img_h - ty }
		for tx in xs {
			tw := if tx + tile_size <= img_w { tile_size } else { img_w - tx }
			px := if pad_x_val < tw { pad_x_val } else { tw - 1 }
			py := if pad_y_val < th { pad_y_val } else { th - 1 }
			tiles << TileSpec{
				x:     tx
				y:     ty
				w:     tw
				h:     th
				pad_x: if px > 0 { px } else { 0 }
				pad_y: if py > 0 { py } else { 0 }
			}
		}
	}
	return TilePlan{
		width:     img_w
		height:    img_h
		tile_size: tile_size
		overlap:   overlap
		tiles:     tiles
	}
}

// build_tile_plan partitions img_w x img_h into overlapping tile windows with
// guaranteed full coverage of every pixel in the canvas.
pub fn build_tile_plan(img_w int, img_h int, tile_size int, overlap int) !TilePlan {
	validate_tile_params(img_w, img_h, tile_size, overlap, 'build_tile_plan')!
	stride := tile_size - overlap
	xs := compute_axis_starts(img_w, tile_size, stride)
	ys := compute_axis_starts(img_h, tile_size, stride)
	return assemble_tile_plan(img_w, img_h, tile_size, overlap, xs, ys)!
}

// build_seam_tile_plan builds a half-shifted overlapping tile plan whose interior
// plateaus straddle the tile boundaries of build_tile_plan for seam refinement.
pub fn build_seam_tile_plan(img_w int, img_h int, tile_size int, overlap int) !TilePlan {
	validate_tile_params(img_w, img_h, tile_size, overlap, 'build_seam_tile_plan')!
	stride := tile_size - overlap
	xs := compute_seam_axis_starts(img_w, tile_size, stride)
	ys := compute_seam_axis_starts(img_h, tile_size, stride)
	return assemble_tile_plan(img_w, img_h, tile_size, overlap, xs, ys)!
}

fn raised_cosine_axis_weights(size int, overlap int) []f64 {
	mut w := []f64{len: size, init: 1.0}
	if size <= 0 || overlap <= 0 {
		return w
	}
	ov := if overlap * 2 > size { size / 2 } else { overlap }
	if ov <= 0 {
		return w
	}
	for i := 0; i < ov; i++ {
		// Half-sample offset keeps every weight strictly > 0 while preserving C1 symmetry.
		t := (f64(i) + 0.5) / f64(ov)
		val := 0.5 - 0.5 * math.cos(math.pi * t)
		w[i] = val
		w[size - 1 - i] = val
	}
	return w
}

// raised_cosine_tile_weight returns a separable tw*th raised-cosine blending window.
// Every returned weight is strictly positive so single-tile edges never divide by zero.
pub fn raised_cosine_tile_weight(tw int, th int, overlap_x int, overlap_y int) []f32 {
	if tw <= 0 || th <= 0 {
		return []f32{}
	}
	wx := raised_cosine_axis_weights(tw, overlap_x)
	wy := raised_cosine_axis_weights(th, overlap_y)
	mut out := []f32{len: tw * th}
	for y := 0; y < th; y++ {
		ry := wy[y]
		row := y * tw
		for x := 0; x < tw; x++ {
			out[row + x] = f32(ry * wx[x])
		}
	}
	return out
}
