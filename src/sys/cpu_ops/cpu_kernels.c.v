// Pure-V-typed L1 subpackage wrapping the portable multi-threaded CPU kernel C
// fallbacks (es_img_*, es_preproc_*, es_cpu_*) so tiny sys callers avoid linking them.
module cpu_ops

#flag -I @VMODROOT/kernels/include
#flag @VMODROOT/kernels/cpu/es_image_ops_cpu.c
#flag @VMODROOT/kernels/cpu/es_preproc_kernels.c
#flag @VMODROOT/kernels/cpu/es_cpu_kernels.c
#include <es_image_ops_cpu.h>
#include <es_preproc_kernels.h>
#include <es_cpu_kernels.h>

// Image-ops RGBA u8 CPU fallback (kernels/include/es_image_ops_cpu.h).
fn C.es_img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, params_24 &f32, lut_rgb_768 &u8) i32
fn C.es_img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, radius f32, amount f32, threshold f32, angle_deg f32) i32
fn C.es_img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, lut_rgb_768 &u8) i32
fn C.es_img_warp_rgba_u8(src &u8, dst &u8, w i32, h i32, mode i32, inv_h_9 &f32, strokes_7n &f32, num_strokes i32) i32
fn C.es_img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w i32, h i32, mode i32, params_8 &f32) i32
fn C.es_img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, pts_2n &f32, num_pts i32) i32

// Preprocessor neural kernels (kernels/include/es_preproc_kernels.h).
fn C.es_preproc_linear_f32(x &f32, rows i32, in_dim i32, w &f32, bias &f32, out_dim i32, out &f32) i32
fn C.es_preproc_conv2d_nchw_f32(x &f32, c_in i32, h i32, w i32, weight &f32, bias &f32, c_out i32, kh i32, kw i32, stride i32, pad i32, groups i32, out &f32) i32
fn C.es_preproc_conv_transpose2d_nchw_f32(x &f32, c_in i32, h i32, w i32, weight &f32, bias &f32, c_out i32, kh i32, kw i32, stride i32, pad i32, out &f32) i32
fn C.es_preproc_mhsa_f32(q &f32, q_stride i32, k &f32, k_stride i32, v &f32, v_stride i32, n_q i32, n_kv i32, dim i32, num_heads i32, out &f32) i32
fn C.es_preproc_im2col_nhwc_f32(x_g &f32, in_g i32, h i32, w i32, oh i32, ow i32, kh i32, kw i32, stride i32, pad i32, col0 i32, nc i32, col_t &f32) i32
fn C.es_preproc_transpose_add_bias_f32(y_t &f32, nc i32, out_g i32, bias_g &f32, col0 i32, out_hw i32, out_g_buf &f32) i32
fn C.es_preproc_col2im_nhwc_f32(col_t &f32, h i32, w i32, c_out i32, oh i32, ow i32, kh i32, kw i32, stride i32, pad i32, bias &f32, out &f32) i32

// Core CPU GEMV/argmax/invsqrt kernels (kernels/include/es_cpu_kernels.h).
fn C.es_cpu_bf16_gemv(w &u16, x &f32, out &f32, out_d i32, in_d i32)
fn C.es_cpu_bf16_argmax(w &u16, x &f32, out_d i32, in_d i32) i32
fn C.es_cpu_fast_invsqrt_f32(x f32) f32

pub fn img_tone_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, params_24 &f32, lut_rgb_768 &u8) i32 {
	return C.es_img_tone_rgba_u8(src, dst, mask, w, h, params_24, lut_rgb_768)
}

pub fn img_blur_sharpen_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, radius f32, amount f32, threshold f32, angle_deg f32) i32 {
	return C.es_img_blur_sharpen_rgba_u8(src, dst, mask, w, h, mode, radius, amount, threshold,
		angle_deg)
}

pub fn img_fx_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, lut_rgb_768 &u8) i32 {
	return C.es_img_fx_rgba_u8(src, dst, mask, w, h, mode, params_12, lut_rgb_768)
}

pub fn img_warp_rgba_u8(src &u8, dst &u8, w i32, h i32, mode i32, inv_h_9 &f32, strokes_7n &f32, num_strokes i32) i32 {
	return C.es_img_warp_rgba_u8(src, dst, w, h, mode, inv_h_9, strokes_7n, num_strokes)
}

pub fn img_select_morph_u8(rgba &u8, mask_a &u8, mask_b &u8, dst_mask &u8, w i32, h i32, mode i32, params_8 &f32) i32 {
	return C.es_img_select_morph_u8(rgba, mask_a, mask_b, dst_mask, w, h, mode, params_8)
}

pub fn img_retouch_rgba_u8(src &u8, dst &u8, mask &u8, w i32, h i32, mode i32, params_12 &f32, pts_2n &f32, num_pts i32) i32 {
	return C.es_img_retouch_rgba_u8(src, dst, mask, w, h, mode, params_12, pts_2n, num_pts)
}

pub fn preproc_linear_f32(x &f32, rows i32, in_dim i32, w &f32, bias &f32, out_dim i32, out &f32) i32 {
	return C.es_preproc_linear_f32(x, rows, in_dim, w, bias, out_dim, out)
}

pub fn preproc_conv2d_nchw_f32(x &f32, c_in i32, h i32, w i32, weight &f32, bias &f32, c_out i32, kh i32, kw i32, stride i32, pad i32, groups i32, out &f32) i32 {
	return C.es_preproc_conv2d_nchw_f32(x, c_in, h, w, weight, bias, c_out, kh, kw, stride,
		pad, groups, out)
}

pub fn preproc_conv_transpose2d_nchw_f32(x &f32, c_in i32, h i32, w i32, weight &f32, bias &f32, c_out i32, kh i32, kw i32, stride i32, pad i32, out &f32) i32 {
	return C.es_preproc_conv_transpose2d_nchw_f32(x, c_in, h, w, weight, bias, c_out, kh, kw,
		stride, pad, out)
}

pub fn preproc_mhsa_f32(q &f32, q_stride i32, k &f32, k_stride i32, v &f32, v_stride i32, n_q i32, n_kv i32, dim i32, num_heads i32, out &f32) i32 {
	return C.es_preproc_mhsa_f32(q, q_stride, k, k_stride, v, v_stride, n_q, n_kv, dim,
		num_heads, out)
}

pub fn preproc_im2col_nhwc_f32(x_g &f32, in_g i32, h i32, w i32, oh i32, ow i32, kh i32, kw i32, stride i32, pad i32, col0 i32, nc i32, col_t &f32) i32 {
	return C.es_preproc_im2col_nhwc_f32(x_g, in_g, h, w, oh, ow, kh, kw, stride, pad, col0,
		nc, col_t)
}

pub fn preproc_transpose_add_bias_f32(y_t &f32, nc i32, out_g i32, bias_g &f32, col0 i32, out_hw i32, out_g_buf &f32) i32 {
	return C.es_preproc_transpose_add_bias_f32(y_t, nc, out_g, bias_g, col0, out_hw, out_g_buf)
}

pub fn preproc_col2im_nhwc_f32(col_t &f32, h i32, w i32, c_out i32, oh i32, ow i32, kh i32, kw i32, stride i32, pad i32, bias &f32, out &f32) i32 {
	return C.es_preproc_col2im_nhwc_f32(col_t, h, w, c_out, oh, ow, kh, kw, stride, pad, bias,
		out)
}

pub fn cpu_bf16_gemv(w &u16, x &f32, out &f32, out_d i32, in_d i32) {
	C.es_cpu_bf16_gemv(w, x, out, out_d, in_d)
}

pub fn cpu_bf16_argmax(w &u16, x &f32, out_d i32, in_d i32) i32 {
	return C.es_cpu_bf16_argmax(w, x, out_d, in_d)
}

pub fn cpu_fast_invsqrt_f32(x f32) f32 {
	return C.es_cpu_fast_invsqrt_f32(x)
}
