module diffusion

import cuda

// check_upsample_target_dims verifies that a 2x-upsampled feature map (up_h, up_w) can be
// aligned to the upcoming skip connection (target_h, target_w) via top-left crop of at most
// 1 pixel per axis. Returns false on exact match, true when cropping is required, and fails
// closed on non-positive dims, undersized upsample outputs, or deltas > 1.
pub fn check_upsample_target_dims(up_h int, up_w int, target_h int, target_w int, ctx_label string) !bool {
	if up_h <= 0 || up_w <= 0 || target_h <= 0 || target_w <= 0 {
		return error('${ctx_label}: invalid upsample/skip dims ${up_h}x${up_w} vs ${target_h}x${target_w}')
	}
	if up_h == target_h && up_w == target_w {
		return false
	}
	dh := up_h - target_h
	dw := up_w - target_w
	if dh < 0 || dw < 0 || dh > 1 || dw > 1 {
		return error('${ctx_label}: upsample spatial mismatch ${up_h}x${up_w} vs skip ${target_h}x${target_w}')
	}
	return true
}

// crop_nchw_f32_cpu copies the top-left (dst_h, dst_w) window of every [batch, channels]
// NCHW plane from src into a new tightly packed []f32 buffer.
pub fn crop_nchw_f32_cpu(src []f32, batch int, channels int, src_h int, src_w int, dst_h int, dst_w int) ![]f32 {
	if batch <= 0 || channels <= 0 || src_h <= 0 || src_w <= 0 || dst_h <= 0 || dst_w <= 0 {
		return error('crop_nchw_f32_cpu: invalid dims b=${batch} c=${channels} src=${src_h}x${src_w} dst=${dst_h}x${dst_w}')
	}
	if dst_h > src_h || dst_w > src_w {
		return error('crop_nchw_f32_cpu: dst ${dst_h}x${dst_w} exceeds src ${src_h}x${src_w}')
	}
	planes := checked_mul_u64(u64(batch), u64(channels))!
	src_plane := checked_mul_u64(u64(src_h), u64(src_w))!
	dst_plane := checked_mul_u64(u64(dst_h), u64(dst_w))!
	expected_src := checked_mul_u64(planes, src_plane)!
	expected_dst := checked_mul_u64(planes, dst_plane)!
	if u64(src.len) != expected_src {
		return error('crop_nchw_f32_cpu: src len ${src.len} != expected ${expected_src}')
	}
	if dst_h == src_h && dst_w == src_w {
		return src.clone()
	}
	mut dst := []f32{len: int(expected_dst)}
	for p := u64(0); p < planes; p++ {
		s_base := int(p * src_plane)
		d_base := int(p * dst_plane)
		for r := 0; r < dst_h; r++ {
			s_off := s_base + r * src_w
			d_off := d_base + r * dst_w
			for col := 0; col < dst_w; col++ {
				dst[d_off + col] = src[s_off + col]
			}
		}
	}
	return dst
}

// maybe_crop_upsample_f32_cpu aligns a 2x-upsampled NCHW f32 tensor to (target_h, target_w)
// using exact top-left crop (equivalent to nearest-neighbor interpolation to target size
// when target = 2*in - 1 or 2*in).
pub fn maybe_crop_upsample_f32_cpu(src []f32, batch int, channels int, up_h int, up_w int, target_h int, target_w int, ctx_label string) !([]f32, int, int) {
	need_crop := check_upsample_target_dims(up_h, up_w, target_h, target_w, ctx_label)!
	if !need_crop {
		return src, up_h, up_w
	}
	cropped := crop_nchw_f32_cpu(src, batch, channels, up_h, up_w, target_h, target_w)!
	return cropped, target_h, target_w
}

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
	planes := checked_mul_u64(u64(batch), u64(channels))!
	src_pitch := checked_mul_u64(u64(src_w), 2)!
	dst_pitch := checked_mul_u64(u64(dst_w), 2)!
	src_plane_bytes := checked_mul_u64(u64(src_h), src_pitch)!
	dst_plane_bytes := checked_mul_u64(u64(dst_h), dst_pitch)!
	total_src_bytes := checked_mul_u64(planes, src_plane_bytes)!
	_ = checked_mul_u64(planes, dst_plane_bytes)!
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
pub fn maybe_crop_upsample_bf16_gpu(mut scope GpuBufScope, d_up voidptr, batch int, channels int, up_h int, up_w int, target_h int, target_w int, stream cuda.Stream, ctx_label string) !(voidptr, int, int) {
	need_crop := check_upsample_target_dims(up_h, up_w, target_h, target_w, ctx_label)!
	if !need_crop {
		return d_up, up_h, up_w
	}
	planes := checked_mul_u64(u64(batch), u64(channels))!
	hw := checked_mul_u64(u64(target_h), u64(target_w))!
	dst_bytes := checked_mul_u64(checked_mul_u64(planes, hw)!, 2)!
	d_dst := scope.alloc(dst_bytes)!
	crop_nchw_bf16_gpu(d_up, d_dst, batch, channels, up_h, up_w, target_h, target_w, stream)!
	return d_dst, target_h, target_w
}
