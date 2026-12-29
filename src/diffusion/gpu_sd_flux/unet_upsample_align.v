module gpu_sd_flux

import cuda
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// crop_nchw_bf16_gpu copies the top-left (dst_h, dst_w) window of every [batch, channels]
// NCHW BF16 plane on device using checked byte arithmetic and stream-ordered async copies.
pub fn crop_nchw_bf16_gpu(d_src voidptr, d_dst voidptr, batch int, channels int, src_h int, src_w int, dst_h int, dst_w int, stream cuda.Stream) ! {
	if d_src == unsafe { nil } || d_dst == unsafe { nil } {
		return error('crop_nchw_bf16_gpu: d_src and d_dst must be non-nil')
	}
	if batch <= 0 || channels <= 0 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 {
		return error('crop_nchw_bf16_gpu: invalid dims b=${batch} c=${channels} src=${src_h}x${src_w} dst=${dst_h}x${dst_w}')
	}
	if dst_h > src_h || dst_w > src_w {
		return error('crop_nchw_bf16_gpu: dst ${dst_h}x${dst_w} exceeds src ${src_h}x${src_w}')
	}
	if d_src == d_dst && (dst_h != src_h || dst_w != src_w) {
		return error('crop_nchw_bf16_gpu: in-place crop is unsupported')
	}
	planes := core.checked_mul_u64(u64(batch), u64(channels))!
	src_pitch := core.checked_mul_u64(u64(src_w), 2)!
	dst_pitch := core.checked_mul_u64(u64(dst_w), 2)!
	src_plane_bytes := core.checked_mul_u64(u64(src_h), src_pitch)!
	dst_plane_bytes := core.checked_mul_u64(u64(dst_h), dst_pitch)!
	total_src_bytes := core.checked_mul_u64(planes, src_plane_bytes)!
	_ = core.checked_mul_u64(planes, dst_plane_bytes)!
	if dst_h == src_h && dst_w == src_w {
		if d_src == d_dst {
			return
		}
		d2_check_rc(cuda.memcpy_async(d_dst, d_src, total_src_bytes,
			cuda.cuda_memcpy_device_to_device, stream), 'crop_nchw_bf16_gpu.identity')!
		return
	}
	if dst_w == src_w {
		for p := u64(0); p < planes; p++ {
			sp := unsafe { voidptr(u64(d_src) + p * src_plane_bytes) }
			dp := unsafe { voidptr(u64(d_dst) + p * dst_plane_bytes) }
			d2_check_rc(cuda.memcpy_async(dp, sp, dst_plane_bytes,
				cuda.cuda_memcpy_device_to_device, stream), 'crop_nchw_bf16_gpu.plane_h')!
		}
		return
	}
	for p := u64(0); p < planes; p++ {
		sp := unsafe { voidptr(u64(d_src) + p * src_plane_bytes) }
		dp := unsafe { voidptr(u64(d_dst) + p * dst_plane_bytes) }
		d2_check_rc(cuda.memcpy_2d_async(dp, dst_pitch, sp, src_pitch, dst_pitch, u64(dst_h),
			cuda.cuda_memcpy_device_to_device, stream), 'crop_nchw_bf16_gpu.plane_2d')!
	}
}

// maybe_crop_upsample_bf16_gpu aligns a 2x-upsampled NCHW BF16 GPU tensor to
// (target_h, target_w) before the upsample conv, allocating from scope only if a crop
// is actually required (zero overhead for aligned stride-64 inputs).
pub fn maybe_crop_upsample_bf16_gpu(mut scope gpu_weights.GpuBufScope, d_up voidptr, batch int, channels int, up_h int, up_w int, target_h int, target_w int, stream cuda.Stream, ctx_label string) !(voidptr, int, int) {
	need_crop := cpu_arch.check_upsample_target_dims(up_h, up_w, target_h, target_w, ctx_label)!
	if !need_crop {
		return d_up, up_h, up_w
	}
	planes := core.checked_mul_u64(u64(batch), u64(channels))!
	hw := core.checked_mul_u64(u64(target_h), u64(target_w))!
	dst_bytes := core.checked_mul_u64(core.checked_mul_u64(planes, hw)!, 2)!
	d_dst := scope.alloc(dst_bytes)!
	crop_nchw_bf16_gpu(d_up, d_dst, batch, channels, up_h, up_w, target_h, target_w, stream)!
	return d_dst, target_h, target_w
}

fn unet_batched_groupnorm_gpu(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, prefix string, d_x voidptr, ch int, hw int, num_groups int, eps f32, with_silu bool, stream cuda.Stream) !voidptr {
	d_g := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.gamma', '${prefix}.weight'],
		i64(ch), stream)!
	d_b := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.beta', '${prefix}.bias'], i64(ch),
		stream)!
	d_out := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(2 * ch), u64(hw))!, 2)!)!
	gpu_weights.groupnorm_silu_bf16(d_x, d_g, d_b, d_out, 2, ch, hw, num_groups, eps, with_silu, stream)!
	return d_out
}

pub fn unet_batched_conv2d_bf16(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, key string, d_x voidptr, h_in int, w_in int, stride_h int, stride_w int, pad_h int, pad_w int, d_extra_bias voidptr, stream cuda.Stream) !(voidptr, int, int, int) {
	w_key := if '${key}.weight' in w.dense_tensors { '${key}.weight' } else { key }
	b_key := '${key}.bias'
	buf := w.dense_tensors[w_key] or {
		return error('gpu_unet_fast: missing conv weight ${w_key}')
	}
	if buf.shape.len != 4 && buf.shape.len != 2 {
		return error('gpu_unet_fast: conv weight ${w_key} must have rank 4 or 2, got ${buf.shape.len}')
	}
	out_ch := int(buf.shape[0])
	in_ch := int(buf.shape[1])
	kh := if buf.shape.len == 4 { int(buf.shape[2]) } else { 1 }
	kw := if buf.shape.len == 4 { int(buf.shape[3]) } else { 1 }
	h_out, w_out := unet_conv2d_dims(h_in, w_in, kh, kw, stride_h, stride_w, pad_h, pad_w)!
	d_w := d2_require_bf16_ptr(mut w, mut scope, w_key, i64(out_ch) * i64(in_ch) * i64(kh) * i64(kw),
		stream)!
	mut d_b := d2_optional_bf16_ptr(mut w, mut scope, b_key, i64(out_ch), stream)!
	if d_extra_bias != unsafe { nil } {
		d_comb := scope.alloc(u64(out_ch) * 2)!
		if d_b != unsafe { nil } {
			d2_check_rc(cuda.diff_add_bias_bf16(d_b, d_extra_bias, d_comb, 1, out_ch, 0, 1.0,
				stream), 'unet_b2.conv.bias_add(${key})')!
		} else {
			d2_check_rc(cuda.memcpy_async(d_comb, d_extra_bias, u64(out_ch) * 2,
				cuda.cuda_memcpy_device_to_device, stream), 'unet_b2.conv.bias_copy(${key})')!
		}
		d_b = d_comb
	}
	d_out := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(2 * out_ch), u64(h_out))!,
		core.checked_mul_u64(u64(w_out), 2)!)!)!
	gpu_weights.conv2d_bf16(d_x, d_w, d_b, d_out, 2, in_ch, h_in, w_in, out_ch, kh, kw, stride_h,
		stride_w, pad_h, pad_w, stream)!
	return d_out, out_ch, h_out, w_out
}
