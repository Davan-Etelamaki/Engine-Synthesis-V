module cuda

#flag -I @VMODROOT/kernels/include
#include <es_kernels/kv_cache.h>
#include <es_kernels/ops.h>

fn C.es_aqua_kv_predict_f16(x_a_f16 voidptr, x_b_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, out_f16 voidptr, num_tokens i32, d_in_a i32, d_in_b i32, d_out i32, stream voidptr) int
fn C.es_aqua_kv_quant_residual_2bit(y_f16 voidptr, y_pred_f16 voidptr, out_codes &u8, out_scales &f32, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max i32, stream voidptr) int
fn C.es_aqua_kv_dequant_reconstruct_f16(codes &u8, scales &f32, y_pred_f16 voidptr, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max i32, stream voidptr) int
fn C.es_aqua_kv_anchor_4bit_quant_f16(y_f16 voidptr, out_codes &u8, out_scales &f32, out_mins &f32, num_tokens i32, dim i32, group_size i32, stream voidptr) int
fn C.es_aqua_kv_anchor_4bit_dequant_f16(codes &u8, scales &f32, mins &f32, out_y_f16 voidptr, num_tokens i32, dim i32, group_size i32, stream voidptr) int
fn C.es_aqua_kv_fused_predict_dequant_f16(x_prev_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, codes &u8, scales &f32, mins &f32, out_rec_f16 voidptr, num_tokens i32, d_in i32, d_out i32, group_size i32, mode i32, stream voidptr) int
fn C.es_sgf_rerope_slots_f16(k_f16 voidptr, d_delta_pos &f32, n_slots i32, n_kv_heads i32, head_dim i32, rot_dim i32, rope_theta f32, yarn_factor f32, stream voidptr) int
fn C.es_apply_penalties_f32(logits &f32, history &i32, hist_lens &i32, rows i32, vocab_size i32, hist_stride i32, rep_penalty f32, freq_penalty f32, pres_penalty f32, stream voidptr) int

pub fn aqua_kv_predict_f16(x_a_f16 voidptr, x_b_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, out_f16 voidptr, num_tokens i32, d_in_a i32, d_in_b i32, d_out i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_predict_f16(x_a_f16, x_b_f16, weight_f16, bias_f16, out_f16, num_tokens, d_in_a, d_in_b, d_out, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_quant_residual_2bit(y_f16 voidptr, y_pred_f16 voidptr, out_codes &u8, out_scales &f32, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max bool, stream Stream) int {
	$if cuda ? {
		flag := if use_lloyd_max { i32(1) } else { i32(0) }
		return C.es_aqua_kv_quant_residual_2bit(y_f16, y_pred_f16, out_codes, out_scales, out_rec_f16, num_tokens, dim, group_size, flag, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_dequant_reconstruct_f16(codes &u8, scales &f32, y_pred_f16 voidptr, out_rec_f16 voidptr, num_tokens i32, dim i32, group_size i32, use_lloyd_max bool, stream Stream) int {
	$if cuda ? {
		flag := if use_lloyd_max { i32(1) } else { i32(0) }
		return C.es_aqua_kv_dequant_reconstruct_f16(codes, scales, y_pred_f16, out_rec_f16, num_tokens, dim, group_size, flag, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_anchor_4bit_quant_f16(y_f16 voidptr, out_codes &u8, out_scales &f32, out_mins &f32, num_tokens i32, dim i32, group_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_anchor_4bit_quant_f16(y_f16, out_codes, out_scales, out_mins, num_tokens, dim, group_size, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_anchor_4bit_dequant_f16(codes &u8, scales &f32, mins &f32, out_y_f16 voidptr, num_tokens i32, dim i32, group_size i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_anchor_4bit_dequant_f16(codes, scales, mins, out_y_f16, num_tokens, dim, group_size, stream)
	} $else {
		return -1
	}
}

pub fn aqua_kv_fused_predict_dequant_f16(x_prev_f16 voidptr, weight_f16 voidptr, bias_f16 voidptr, codes &u8, scales &f32, mins &f32, out_rec_f16 voidptr, num_tokens i32, d_in i32, d_out i32, group_size i32, mode i32, stream Stream) int {
	$if cuda ? {
		return C.es_aqua_kv_fused_predict_dequant_f16(x_prev_f16, weight_f16, bias_f16, codes, scales, mins, out_rec_f16, num_tokens, d_in, d_out, group_size, mode, stream)
	} $else {
		return -1
	}
}

pub fn sgf_rerope_slots_f16(k_f16 voidptr, d_delta_pos &f32, n_slots i32, n_kv_heads i32, head_dim i32, rot_dim i32, rope_theta f32, yarn_factor f32, stream Stream) int {
	$if cuda ? {
		return C.es_sgf_rerope_slots_f16(k_f16, d_delta_pos, n_slots, n_kv_heads, head_dim, rot_dim,
			rope_theta, yarn_factor, stream)
	} $else {
		return -1
	}
}

pub fn apply_penalties_f32(logits &f32, history &i32, hist_lens &i32, rows i32, vocab_size i32, hist_stride i32, rep_penalty f32, freq_penalty f32, pres_penalty f32, stream Stream) int {
	$if cuda ? {
		return C.es_apply_penalties_f32(logits, history, hist_lens, rows, vocab_size, hist_stride,
			rep_penalty, freq_penalty, pres_penalty, stream)
	} $else {
		return -1
	}
}
