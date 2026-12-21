module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels.h>

// RGBA u8 GPU image-ops C ABI declarations (interleaved [h, w, 4], optional u8 [h, w] mask).
// Argument order and widths match kernels/include/es_kernels.h (i32 for int32_t).
fn C.es_diff_img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, params_24 &f32, lut_rgb_768 &u8, stream voidptr) i32
fn C.es_diff_img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, radius f32, amount f32, threshold f32, angle_deg f32, stream voidptr) i32
fn C.es_diff_img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, lut_rgb_768 &u8, stream voidptr) i32
fn C.es_diff_img_warp_rgba_u8(src &u8, dst &u8, w i32, h i32, mode i32, inv_h_9 &f32, strokes_7n &f32, num_strokes i32, stream voidptr) i32
fn C.es_diff_img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w i32, h i32, mode i32, params_8 &f32, stream voidptr) i32
fn C.es_diff_img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, pts_2n &f32, num_pts i32, stream voidptr) i32

// diff_img_tone_rgba_u8 applies levels, curve LUT, white balance, shadows/highlights,
// color balance, vibrance, HSL, and bitmask tone ops on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, params_24 &f32, lut_rgb_768 &u8, stream Stream) int {
	return C.es_diff_img_tone_rgba_u8(src, dst, mask, i32(w), i32(h), params_24, lut_rgb_768,
		stream)
}

// diff_img_blur_sharpen_rgba_u8 runs Gaussian (0), motion (1), surface/bilateral (2),
// or unsharp mask (3) filtering on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, mode int, radius f32, amount f32, threshold f32, angle_deg f32, stream Stream) int {
	return C.es_diff_img_blur_sharpen_rgba_u8(src, dst, mask, i32(w), i32(h), i32(mode),
		radius, amount, threshold, angle_deg, stream)
}

// diff_img_fx_rgba_u8 runs vignette (0), grain (1), pixelate (2), gradient_map (3),
// drop_shadow (4), outer_glow (5), or stroke (6) on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, mode int, params_12 &f32, lut_rgb_768 &u8, stream Stream) int {
	return C.es_diff_img_fx_rgba_u8(src, dst, mask, i32(w), i32(h), i32(mode), params_12,
		lut_rgb_768, stream)
}

// diff_img_warp_rgba_u8 runs perspective homography (0) or liquify strokes (1)
// on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_warp_rgba_u8(src &u8, dst &u8, w int, h int, mode int, inv_h_9 &f32, strokes_7n &f32, num_strokes int, stream Stream) int {
	return C.es_diff_img_warp_rgba_u8(src, dst, i32(w), i32(h), i32(mode), inv_h_9, strokes_7n,
		i32(num_strokes), stream)
}

// diff_img_select_morph_u8 runs color_range (0), invert (1), grow (2), shrink (3),
// feather (4), border (5), union (6), subtract (7), or intersect (8) on u8 [h, w] masks.
pub fn diff_img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w int, h int, mode int, params_8 &f32, stream Stream) int {
	return C.es_diff_img_select_morph_u8(rgba, mask_a, mask_b, dst_mask, i32(w), i32(h),
		i32(mode), params_8, stream)
}

// diff_img_retouch_rgba_u8 runs brush (0), eraser (1), clone (2), heal (3), dodge (4),
// burn (5), gradient (6), or solid_fill (7) on RGBA u8 [h, w, 4] buffers.
pub fn diff_img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w int, h int, mode int, params_12 &f32, pts_2n &f32, num_pts int, stream Stream) int {
	return C.es_diff_img_retouch_rgba_u8(src, dst, mask, i32(w), i32(h), i32(mode), params_12,
		pts_2n, i32(num_pts), stream)
}
