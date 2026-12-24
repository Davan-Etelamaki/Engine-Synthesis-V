module cuda

#flag -I @VMODROOT/kernels/include
#flag -I @VMODROOT/kernels/cuda
#include <ops/image_synth_ops.cuh>

// Image-synthesis GPU kernel C ABI declarations matching kernels/cuda/ops/image_synth_ops.cuh.
fn C.es_patchmatch_vote_f32(src_rgb &f32, nnf_xy &i32, nnf_dist &f32, mask &u8, dst_rgb &f32, w i32, h i32, patch_radius i32, weight_sigma f32, stream voidptr) int
fn C.es_jbu_mask_upsample_f32(low_mask &f32, guide_rgb &f32, out_mask &f32, low_w i32, low_h i32, high_w i32, high_h i32, radius i32, sigma_spatial f32, sigma_range f32, stream voidptr) int
fn C.es_geodesic_feather_step_f32(dist_in &f32, guide_rgb &f32, seed_mask &u8, dist_out &f32, w i32, h i32, spatial_step f32, color_weight f32, stream voidptr) int
fn C.es_premul_area_downscale_u8(src_rgba &u8, dst_rgba &u8, src_w i32, src_h i32, dst_w i32, dst_h i32, stream voidptr) int
fn C.es_lindeberg_gauss_sep_f32(src &f32, tmp &f32, dst &f32, w i32, h i32, channels i32, sigma f32, radius i32, stream voidptr) int

// patchmatch_vote_f32 runs parallel gather-based patch voting accumulation on [h, w, 3] RGB f32.
pub fn patchmatch_vote_f32(src_rgb &f32, nnf_xy &i32, nnf_dist &f32, mask &u8, dst_rgb &f32, w int, h int, patch_radius int, weight_sigma f32, stream Stream) int {
	$if cuda ? {
		return C.es_patchmatch_vote_f32(src_rgb, nnf_xy, nnf_dist, mask, dst_rgb, i32(w),
			i32(h), i32(patch_radius), weight_sigma, stream)
	} $else {
		return es_err_unsupported
	}
}

// jbu_mask_upsample_f32 runs uniform-window-skipping Joint-Bilateral Mask Upsampling.
pub fn jbu_mask_upsample_f32(low_mask &f32, guide_rgb &f32, out_mask &f32, low_w int, low_h int, high_w int, high_h int, radius int, sigma_spatial f32, sigma_range f32, stream Stream) int {
	$if cuda ? {
		return C.es_jbu_mask_upsample_f32(low_mask, guide_rgb, out_mask, i32(low_w), i32(low_h),
			i32(high_w), i32(high_h), i32(radius), sigma_spatial, sigma_range, stream)
	} $else {
		return es_err_unsupported
	}
}

// geodesic_feather_step_f32 runs one parallel gradient-weighted 8-connected geodesic relaxation step.
pub fn geodesic_feather_step_f32(dist_in &f32, guide_rgb &f32, seed_mask &u8, dist_out &f32, w int, h int, spatial_step f32, color_weight f32, stream Stream) int {
	$if cuda ? {
		return C.es_geodesic_feather_step_f32(dist_in, guide_rgb, seed_mask, dist_out,
			i32(w), i32(h), spatial_step, color_weight, stream)
	} $else {
		return es_err_unsupported
	}
}

// premul_area_downscale_u8 runs premultiplied-alpha exact box-area downscaling for RGBA8 images.
pub fn premul_area_downscale_u8(src_rgba &u8, dst_rgba &u8, src_w int, src_h int, dst_w int, dst_h int, stream Stream) int {
	$if cuda ? {
		return C.es_premul_area_downscale_u8(src_rgba, dst_rgba, i32(src_w), i32(src_h),
			i32(dst_w), i32(dst_h), stream)
	} $else {
		return es_err_unsupported
	}
}

// lindeberg_gauss_sep_f32 runs separable exact discrete scale-space Gaussian convolution (H + V).
pub fn lindeberg_gauss_sep_f32(src &f32, tmp &f32, dst &f32, w int, h int, channels int, sigma f32, radius int, stream Stream) int {
	$if cuda ? {
		return C.es_lindeberg_gauss_sep_f32(src, tmp, dst, i32(w), i32(h), i32(channels),
			sigma, i32(radius), stream)
	} $else {
		return es_err_unsupported
	}
}
