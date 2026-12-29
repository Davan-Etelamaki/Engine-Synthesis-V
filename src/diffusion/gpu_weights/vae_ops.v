module gpu_weights

import cuda
import diffusion.core

// assert_finite_bf16 runs the GPU NaN/Inf scan on a BF16 device buffer and fails
// if any element is non-finite or the kernel launch/transfer fails.
pub fn assert_finite_bf16(x voidptr, n i64, d_nonfinite_count &int, stream cuda.Stream) ! {
	if n < 0 {
		return error('assert_finite_bf16: negative element count ${n}')
	}
	if n == 0 {
		return
	}
	if x == unsafe { nil } {
		return error('assert_finite_bf16: x pointer is nil for n=${n}')
	}
	if d_nonfinite_count == unsafe { nil } {
		return error('assert_finite_bf16: d_nonfinite_count pointer is nil')
	}
	rc_zero := cuda.memset_async(voidptr(d_nonfinite_count), 0, u64(sizeof(int)), stream)
	if rc_zero != 0 {
		return error('assert_finite_bf16: memset failed rc=${rc_zero}')
	}
	rc := cuda.diff_check_finite_bf16(x, n, unsafe { &i32(d_nonfinite_count) }, stream)
	if rc != 0 {
		return error('assert_finite_bf16: es_diff_check_finite_bf16 failed rc=${rc}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('assert_finite_bf16: stream sync failed rc=${rc_sync}')
	}
	mut host_count := int(0)
	rc_cpy := cuda.memcpy_sync(voidptr(&host_count), voidptr(d_nonfinite_count), u64(sizeof(int)),
		cuda.cuda_memcpy_device_to_host)
	if rc_cpy != 0 {
		return error('assert_finite_bf16: D2H copy failed rc=${rc_cpy}')
	}
	if host_count != 0 {
		return error('assert_finite_bf16: detected ${host_count} non-finite BF16 elements (n=${n})')
	}
}

// reset_nonfinite_count asynchronously zeroes the device non-finite accumulator.
pub fn reset_nonfinite_count(d_nonfinite_count &int, stream cuda.Stream) ! {
	if d_nonfinite_count == unsafe { nil } {
		return error('reset_nonfinite_count: d_nonfinite_count pointer is nil')
	}
	rc_zero := cuda.memset_async(voidptr(d_nonfinite_count), 0, u64(sizeof(int)), stream)
	if rc_zero != 0 {
		return error('reset_nonfinite_count: memset failed rc=${rc_zero}')
	}
}

// check_finite_bf16_accum atomically accumulates the NaN/Inf count of x[0..n)
// into d_nonfinite_count with zero memset and zero stream synchronization.
pub fn check_finite_bf16_accum(x voidptr, n i64, d_nonfinite_count &int, stream cuda.Stream) ! {
	if n < 0 {
		return error('check_finite_bf16_accum: negative element count ${n}')
	}
	if n == 0 {
		return
	}
	if x == unsafe { nil } {
		return error('check_finite_bf16_accum: x pointer is nil for n=${n}')
	}
	if d_nonfinite_count == unsafe { nil } {
		return error('check_finite_bf16_accum: d_nonfinite_count pointer is nil')
	}
	rc := cuda.diff_check_finite_bf16_accum(x, n, unsafe { &i32(d_nonfinite_count) }, stream)
	if rc != 0 {
		return error('check_finite_bf16_accum: es_diff_check_finite_bf16_accum failed rc=${rc}')
	}
}

// flush_nonfinite_count performs a single stream sync and D2H readback of
// d_nonfinite_count, failing loudly if any accumulated check detected NaN/Inf.
pub fn flush_nonfinite_count(d_nonfinite_count &int, label string, stream cuda.Stream) ! {
	if d_nonfinite_count == unsafe { nil } {
		return error('flush_nonfinite_count(${label}): d_nonfinite_count pointer is nil')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('flush_nonfinite_count(${label}): stream sync failed rc=${rc_sync}')
	}
	mut host_count := int(0)
	rc_cpy := cuda.memcpy_sync(voidptr(&host_count), voidptr(d_nonfinite_count), u64(sizeof(int)),
		cuda.cuda_memcpy_device_to_host)
	if rc_cpy != 0 {
		return error('flush_nonfinite_count(${label}): D2H copy failed rc=${rc_cpy}')
	}
	if host_count != 0 {
		return error('${label}: detected ${host_count} accumulated non-finite BF16 elements')
	}
}

// groupnorm_silu_bf16 runs NCHW BF16 GroupNorm with optional fused SiLU activation.
pub fn groupnorm_silu_bf16(x voidptr, gamma voidptr, beta voidptr, out voidptr, n int, c int, hw int, num_groups int, eps f32, apply_silu bool, stream cuda.Stream) ! {
	if x == unsafe { nil } || out == unsafe { nil } {
		return error('groupnorm_silu_bf16: x and out must be non-nil')
	}
	if n <= 0 || c <= 0 || hw <= 0 || num_groups <= 0 {
		return error('groupnorm_silu_bf16: invalid dims n=${n} c=${c} hw=${hw} groups=${num_groups}')
	}
	if c % num_groups != 0 {
		return error('groupnorm_silu_bf16: c=${c} not divisible by num_groups=${num_groups}')
	}
	if eps <= 0.0 || !core.is_finite_f32(eps) {
		return error('groupnorm_silu_bf16: invalid eps=${eps}')
	}
	silu_flag := if apply_silu { 1 } else { 0 }
	rc := cuda.diff_groupnorm_silu_bf16(x, gamma, beta, out, n, c, hw, num_groups, eps,
		silu_flag, stream)
	if rc != 0 {
		return error('groupnorm_silu_bf16: es_diff_groupnorm_silu_bf16 failed rc=${rc}')
	}
}

// conv2d_bf16 runs NCHW BF16 2D convolution with optional per-output-channel bias.
pub fn conv2d_bf16(x voidptr, weight voidptr, bias voidptr, out voidptr, n int, c_in int, h_in int, w_in int, c_out int, kh int, kw int, stride_h int, stride_w int, pad_h int, pad_w int, stream cuda.Stream) ! {
	if x == unsafe { nil } || weight == unsafe { nil } || out == unsafe { nil } {
		return error('conv2d_bf16: x, weight, and out must be non-nil')
	}
	if n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || kh <= 0 || kw <= 0 {
		return error('conv2d_bf16: invalid tensor or kernel dims')
	}
	if stride_h <= 0 || stride_w <= 0 || pad_h < 0 || pad_w < 0 {
		return error('conv2d_bf16: invalid stride (${stride_h},${stride_w}) or pad (${pad_h},${pad_w})')
	}
	if h_in + 2 * pad_h < kh || w_in + 2 * pad_w < kw {
		return error('conv2d_bf16: kernel (${kh}x${kw}) exceeds padded input')
	}
	rc := cuda.diff_conv2d_bf16(x, weight, bias, out, n, c_in, h_in, w_in, c_out, kh, kw,
		stride_h, stride_w, pad_h, pad_w, stream)
	if rc != 0 {
		return error('conv2d_bf16: es_diff_conv2d_bf16 failed rc=${rc}')
	}
}

// upsample2d_nearest_bf16 runs integer-factor nearest-neighbor 2D upsampling on NCHW BF16 data.
pub fn upsample2d_nearest_bf16(x voidptr, out voidptr, n int, c int, h_in int, w_in int, scale int, stream cuda.Stream) ! {
	if x == unsafe { nil } || out == unsafe { nil } {
		return error('upsample2d_nearest_bf16: x and out must be non-nil')
	}
	if n <= 0 || c <= 0 || h_in <= 0 || w_in <= 0 || scale <= 0 {
		return error('upsample2d_nearest_bf16: invalid dims n=${n} c=${c} h=${h_in} w=${w_in} scale=${scale}')
	}
	rc := cuda.diff_upsample2d_nearest_bf16(x, out, n, c, h_in, w_in, scale, stream)
	if rc != 0 {
		return error('upsample2d_nearest_bf16: es_diff_upsample2d_nearest_bf16 failed rc=${rc}')
	}
}

// channel_norm_bf16 applies per-channel affine normalization (inverse=false) or
// denormalization (inverse=true) on NCHW BF16 latents using FP32 mean and std vectors.
pub fn channel_norm_bf16(x voidptr, mean &f32, std &f32, out voidptr, n int, c int, hw int, inverse bool, stream cuda.Stream) ! {
	if x == unsafe { nil } || mean == unsafe { nil } || std == unsafe { nil }
		|| out == unsafe { nil } {
		return error('channel_norm_bf16: x, mean, std, and out must be non-nil')
	}
	if n <= 0 || c <= 0 || hw <= 0 {
		return error('channel_norm_bf16: invalid dims n=${n} c=${c} hw=${hw}')
	}
	inv_flag := if inverse { 1 } else { 0 }
	rc := cuda.diff_channel_norm_bf16(x, mean, std, out, n, c, hw, inv_flag, stream)
	if rc != 0 {
		return error('channel_norm_bf16: es_diff_channel_norm_bf16 failed rc=${rc}')
	}
}

// rmsnorm_2d_gamma_bf16 runs NCHW BF16 channel-wise RMSNorm across C (gamma-only,
// no beta, broadcast over n and hw) with optional fused SiLU and finite assertion.
pub fn rmsnorm_2d_gamma_bf16(x voidptr, gamma voidptr, out voidptr, n int, c int, hw int, eps f32, apply_silu bool, d_nonfinite_count &int, stream cuda.Stream) ! {
	if x == unsafe { nil } || gamma == unsafe { nil } || out == unsafe { nil } {
		return error('rmsnorm_2d_gamma_bf16: x, gamma, and out must be non-nil')
	}
	if d_nonfinite_count == unsafe { nil } {
		return error('rmsnorm_2d_gamma_bf16: d_nonfinite_count must be non-nil')
	}
	if n <= 0 || c <= 0 || hw <= 0 {
		return error('rmsnorm_2d_gamma_bf16: invalid dims n=${n} c=${c} hw=${hw}')
	}
	if eps <= 0.0 || !core.is_finite_f32(eps) {
		return error('rmsnorm_2d_gamma_bf16: invalid eps=${eps}')
	}
	silu_flag := if apply_silu { 1 } else { 0 }
	rc := cuda.diff_rmsnorm_2d_gamma_bf16(x, gamma, out, n, c, hw, eps, silu_flag, stream)
	if rc != 0 {
		return error('rmsnorm_2d_gamma_bf16: es_diff_rmsnorm_2d_gamma_bf16 failed rc=${rc}')
	}
	assert_finite_bf16(out, i64(n) * i64(c) * i64(hw), d_nonfinite_count, stream)!
}

// rmsnorm_2d_gamma_bf16_deferred runs NCHW BF16 channel-wise RMSNorm across C
// with optional fused SiLU and accumulates non-finite counts into
// d_nonfinite_count with zero memset and zero stream synchronization.
// Caller must reset d_nonfinite_count once at entry and flush once at exit.
pub fn rmsnorm_2d_gamma_bf16_deferred(x voidptr, gamma voidptr, out voidptr, n int, c int, hw int, eps f32, apply_silu bool, d_nonfinite_count &int, stream cuda.Stream) ! {
	if x == unsafe { nil } || gamma == unsafe { nil } || out == unsafe { nil } {
		return error('rmsnorm_2d_gamma_bf16_deferred: x, gamma, and out must be non-nil')
	}
	if d_nonfinite_count == unsafe { nil } {
		return error('rmsnorm_2d_gamma_bf16_deferred: d_nonfinite_count must be non-nil')
	}
	if n <= 0 || c <= 0 || hw <= 0 {
		return error('rmsnorm_2d_gamma_bf16_deferred: invalid dims n=${n} c=${c} hw=${hw}')
	}
	if eps <= 0.0 || !core.is_finite_f32(eps) {
		return error('rmsnorm_2d_gamma_bf16_deferred: invalid eps=${eps}')
	}
	silu_flag := if apply_silu { 1 } else { 0 }
	rc := cuda.diff_rmsnorm_2d_gamma_bf16(x, gamma, out, n, c, hw, eps, silu_flag, stream)
	if rc != 0 {
		return error('rmsnorm_2d_gamma_bf16_deferred: es_diff_rmsnorm_2d_gamma_bf16 failed rc=${rc}')
	}
	check_finite_bf16_accum(out, i64(n) * i64(c) * i64(hw), d_nonfinite_count, stream)!
}
