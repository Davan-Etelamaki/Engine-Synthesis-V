module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights

// gvk_f32_to_bf16 converts FP32 to IEEE BF16 with round-to-nearest-even.
fn gvk_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

// gvk_bf16_to_f32 widens IEEE BF16 to FP32.
fn gvk_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

struct GvkBufSlot {
mut:
	ptr    voidptr
	cap    u64
	stream cuda.Stream
}

fn (mut s GvkBufSlot) ensure(bytes u64) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	if s.ptr != unsafe { nil } && s.cap >= bytes {
		return s.ptr
	}
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'GvkBufSlot.ensure')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
	p := cuda.malloc_device(bytes)!
	s.ptr = p
	s.cap = bytes
	return p
}

fn (mut s GvkBufSlot) ensure_nchw(c int, h int, w int) !(voidptr, u64) {
	if c <= 0 || h <= 0 || w <= 0 {
		return error('gpu_vae_kl: invalid NCHW dims c=${c} h=${h} w=${w}')
	}
	elems := core.checked_mul_u64(core.checked_mul_u64(u64(c), u64(h))!, u64(w))!
	bytes := core.checked_mul_u64(elems, u64(2))!
	p := s.ensure(bytes)!
	return p, bytes
}

fn (mut s GvkBufSlot) free() {
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'GvkBufSlot.free')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
}

pub struct GvkScratch {
pub mut:
	ping   GvkBufSlot
	pong   GvkBufSlot
	n1     GvkBufSlot
	c1     GvkBufSlot
	n2     GvkBufSlot
	sc     GvkBufSlot
	mean   GvkBufSlot
	std    GvkBufSlot
	attn_q GvkBufSlot
	attn_k GvkBufSlot
	attn_v GvkBufSlot
	attn_o GvkBufSlot
	attn_s GvkBufSlot
}

fn (mut sc GvkScratch) slot_ensure_nchw(idx int, c int, h int, w int) !(voidptr, u64) {
	if idx == 0 {
		return sc.ping.ensure_nchw(c, h, w)
	}
	return sc.pong.ensure_nchw(c, h, w)
}

pub fn (mut sc GvkScratch) slot_ptr(idx int) voidptr {
	if idx == 0 {
		return sc.ping.ptr
	}
	return sc.pong.ptr
}

fn (mut sc GvkScratch) set_stream(stream cuda.Stream) {
	mut slots := [&sc.ping, &sc.pong, &sc.n1, &sc.c1, &sc.n2, &sc.sc, &sc.mean, &sc.std,
		&sc.attn_q, &sc.attn_k, &sc.attn_v, &sc.attn_o, &sc.attn_s]
	for mut s in slots {
		s.stream = stream
	}
}

pub fn (mut sc GvkScratch) free() {
	sc.ping.free()
	sc.pong.free()
	sc.n1.free()
	sc.c1.free()
	sc.n2.free()
	sc.sc.free()
	sc.mean.free()
	sc.std.free()
	sc.attn_q.free()
	sc.attn_k.free()
	sc.attn_v.free()
	sc.attn_o.free()
	sc.attn_s.free()
}

// gvk_sync_h2d uploads host bytes to device on stream and synchronizes.
fn gvk_sync_h2d(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if bytes == 0 {
		return
	}
	rc := cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		return error('${label}: H2D memcpy failed rc=${rc}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('${label}: stream sync after H2D failed rc=${rc_sync}')
	}
}

// gvk_sync_d2h synchronizes stream and downloads device bytes to host.
fn gvk_sync_d2h(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if bytes == 0 {
		return
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('${label}: stream sync before D2H failed rc=${rc_sync}')
	}
	rc := cuda.memcpy_sync(dst, src, bytes, cuda.cuda_memcpy_device_to_host)
	if rc != 0 {
		return error('${label}: D2H memcpy failed rc=${rc}')
	}
}

// gvk_find_dense finds the first matching dense tensor among candidate keys.
fn gvk_find_dense(w &gpu_weights.GpuModelWeights, candidates []string) ?gpu_weights.GpuTensorBuf {
	for k in candidates {
		if buf := w.dense_tensors[k] {
			return buf
		}
	}
	return none
}

// gvk_require_dense resolves a required dense tensor from candidate keys or fails loudly.
fn gvk_require_dense(w &gpu_weights.GpuModelWeights, candidates []string, label string) !gpu_weights.GpuTensorBuf {
	if buf := gvk_find_dense(w, candidates) {
		if buf.dev_ptr == unsafe { nil } {
			return error('gpu_vae_kl: dense tensor ${buf.name} (${label}) has nil dev_ptr')
		}
		return buf
	}
	return error('gpu_vae_kl: missing required tensor for ${label} (tried: ${candidates.join(', ')})')
}

// gvk_tensor_as_bf16 converts a dense GPU tensor to BF16 if needed.
// Returns (ptr, must_free).
fn gvk_tensor_as_bf16(buf &gpu_weights.GpuTensorBuf, expected_elems u64, label string, stream cuda.Stream) !(voidptr, bool) {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_vae_kl: tensor ${buf.name} (${label}) has nil dev_ptr')
	}
	dt := buf.dtype.trim_space().to_upper()
	elem_bytes := match dt {
		'BF16', 'BFLOAT16', 'F16', 'FP16', 'FLOAT16' { u64(2) }
		'F32', 'FP32', 'FLOAT32' { u64(4) }
		else {
			return error('gpu_vae_kl: unsupported dtype ${buf.dtype} for ${buf.name} (${label})')
		}
	}
	need := core.checked_mul_u64(expected_elems, elem_bytes)!
	if buf.bytes < need {
		return error('gpu_vae_kl: tensor ${buf.name} (${label}) too small (${buf.bytes} < ${need})')
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr, false
	}
	out_bytes := core.checked_mul_u64(expected_elems, u64(2))!
	d_bf16 := cuda.malloc_device(out_bytes)!
	if dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16' {
		rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_bf16, i64(expected_elems), 1, stream)
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('gpu_vae_kl: F16->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
		}
		return d_bf16, true
	}
	rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, i64(expected_elems), 1, stream)
	if rc != 0 {
		cuda.free_device(d_bf16)
		return error('gpu_vae_kl: F32->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
	}
	return d_bf16, true
}

// gvk_conv2d runs a named 2D convolution on GPU BF16 tensors with optional bias.
fn gvk_conv2d(w &gpu_weights.GpuModelWeights, key_prefix string, x_ptr voidptr, out_ptr voidptr, c_in int, h_in int, w_in int, c_out int, kh int, kw int, stride int, pad int, stream cuda.Stream) ! {
	w_buf := gvk_require_dense(w, ['${key_prefix}.weight'], '${key_prefix}.weight')!
	w_elems := core.checked_mul_u64(core.checked_mul_u64(u64(c_out), u64(c_in))!, u64(kh * kw))!
	w_bf16, free_w := gvk_tensor_as_bf16(&w_buf, w_elems, '${key_prefix}.weight', stream)!
	defer {
		if free_w && w_bf16 != unsafe { nil } {
			cuda.free_device(w_bf16)
		}
	}
	mut b_bf16 := voidptr(unsafe { nil })
	mut free_b := false
	defer {
		if free_b && b_bf16 != unsafe { nil } {
			cuda.free_device(b_bf16)
		}
	}
	if b_buf := gvk_find_dense(w, ['${key_prefix}.bias']) {
		bp, mb := gvk_tensor_as_bf16(&b_buf, u64(c_out), '${key_prefix}.bias', stream)!
		b_bf16 = bp
		free_b = mb
	}
	gpu_weights.conv2d_bf16(x_ptr, w_bf16, b_bf16, out_ptr, 1, c_in, h_in, w_in, c_out, kh, kw,
		stride, stride, pad, pad, stream)!
}

// gvk_groupnorm_silu runs GroupNorm (+ optional SiLU) from named gamma/beta tensors.
fn gvk_groupnorm_silu(w &gpu_weights.GpuModelWeights, key_prefix string, x_ptr voidptr, out_ptr voidptr, c int, h int, w_sp int, groups int, eps f32, apply_silu bool, stream cuda.Stream) ! {
	g_buf := gvk_require_dense(w, ['${key_prefix}.weight'], '${key_prefix}.weight')!
	b_buf := gvk_require_dense(w, ['${key_prefix}.bias'], '${key_prefix}.bias')!
	g_bf16, free_g := gvk_tensor_as_bf16(&g_buf, u64(c), '${key_prefix}.weight', stream)!
	defer {
		if free_g && g_bf16 != unsafe { nil } {
			cuda.free_device(g_bf16)
		}
	}
	b_bf16, free_b := gvk_tensor_as_bf16(&b_buf, u64(c), '${key_prefix}.bias', stream)!
	defer {
		if free_b && b_bf16 != unsafe { nil } {
			cuda.free_device(b_bf16)
		}
	}
	gpu_weights.groupnorm_silu_bf16(x_ptr, g_bf16, b_bf16, out_ptr, 1, c, h * w_sp, groups, eps,
		apply_silu, stream)!
}

// gvk_infer_conv_out_ch extracts out_channels from a conv weight tensor shape [c_out, c_in, ...].
fn gvk_infer_conv_out_ch(w &gpu_weights.GpuModelWeights, key_prefix string) !int {
	buf := gvk_require_dense(w, ['${key_prefix}.weight'], '${key_prefix}.weight')!
	if buf.shape.len < 1 || buf.shape[0] <= 0 {
		return error('gpu_vae_kl: invalid weight shape for ${buf.name}: ${buf.shape}')
	}
	return int(buf.shape[0])
}

// gvk_conv2d_cached runs a named 2D convolution on GPU BF16 tensors with optional bias,
// caching any F16/F32->BF16 weight casts on w.bf16_cache (freed by free_gpu_weights).
fn gvk_conv2d_cached(mut w gpu_weights.GpuModelWeights, key_prefix string, x_ptr voidptr, out_ptr voidptr, c_in int, h_in int, w_in int, c_out int, kh int, kw int, stride int, pad int, stream cuda.Stream) ! {
	w_buf := gvk_require_dense(&w, ['${key_prefix}.weight'], '${key_prefix}.weight')!
	w_elems := core.checked_mul_u64(core.checked_mul_u64(u64(c_out), u64(c_in))!, u64(kh * kw))!
	w_bf16 := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &w_buf, false, w_elems, '${key_prefix}.weight',
		stream)!
	mut b_bf16 := voidptr(unsafe { nil })
	if b_buf := gvk_find_dense(&w, ['${key_prefix}.bias']) {
		b_bf16 = gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &b_buf, false, u64(c_out),
			'${key_prefix}.bias', stream)!
	}
	gpu_weights.conv2d_bf16(x_ptr, w_bf16, b_bf16, out_ptr, 1, c_in, h_in, w_in, c_out, kh, kw,
		stride, stride, pad, pad, stream)!
}

// gvk_groupnorm_silu_cached runs GroupNorm (+ optional SiLU) caching any F16/F32->BF16
// gamma/beta casts on w.bf16_cache (freed by free_gpu_weights).
fn gvk_groupnorm_silu_cached(mut w gpu_weights.GpuModelWeights, key_prefix string, x_ptr voidptr, out_ptr voidptr, c int, h int, w_sp int, groups int, eps f32, apply_silu bool, stream cuda.Stream) ! {
	g_buf := gvk_require_dense(&w, ['${key_prefix}.weight'], '${key_prefix}.weight')!
	b_buf := gvk_require_dense(&w, ['${key_prefix}.bias'], '${key_prefix}.bias')!
	g_bf16 := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &g_buf, false, u64(c), '${key_prefix}.weight',
		stream)!
	b_bf16 := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &b_buf, false, u64(c), '${key_prefix}.bias',
		stream)!
	gpu_weights.groupnorm_silu_bf16(x_ptr, g_bf16, b_bf16, out_ptr, 1, c, h * w_sp, groups, eps,
		apply_silu, stream)!
}

// gvk_run_resnet executes one GroupNorm-SiLU-Conv3x3-GroupNorm-SiLU-Conv3x3 + shortcut ResNet block
// using persistent per-call scratch buffers, writing the result into sc.slot(out_slot).
fn gvk_run_resnet(mut w gpu_weights.GpuModelWeights, prefix string, x_ptr voidptr, c_in int, c_out int, h int, w_sp int, groups int, eps f32, mut sc GvkScratch, out_slot int, stream cuda.Stream) ! {
	if c_in % groups != 0 || c_out % groups != 0 {
		return error('gpu_vae_kl: resnet ${prefix} channels (${c_in}->${c_out}) not divisible by groups=${groups}')
	}
	d_n1, _ := sc.n1.ensure_nchw(c_in, h, w_sp)!
	gvk_groupnorm_silu_cached(mut w, '${prefix}.norm1', x_ptr, d_n1, c_in, h, w_sp, groups,
		eps, true, stream)!

	d_c1, _ := sc.c1.ensure_nchw(c_out, h, w_sp)!
	gvk_conv2d_cached(mut w, '${prefix}.conv1', d_n1, d_c1, c_in, h, w_sp, c_out, 3, 3,
		1, 1, stream)!

	d_n2, _ := sc.n2.ensure_nchw(c_out, h, w_sp)!
	gvk_groupnorm_silu_cached(mut w, '${prefix}.norm2', d_c1, d_n2, c_out, h, w_sp, groups,
		eps, true, stream)!

	d_out, _ := sc.slot_ensure_nchw(out_slot, c_out, h, w_sp)!
	gvk_conv2d_cached(mut w, '${prefix}.conv2', d_n2, d_out, c_out, h, w_sp, c_out, 3, 3,
		1, 1, stream)!

	if c_in != c_out {
		sc_prefix := if gvk_find_dense(&w, ['${prefix}.conv_shortcut.weight']) != none {
			'${prefix}.conv_shortcut'
		} else {
			'${prefix}.nin_shortcut'
		}
		d_sc, _ := sc.sc.ensure_nchw(c_out, h, w_sp)!
		gvk_conv2d_cached(mut w, sc_prefix, x_ptr, d_sc, c_in, h, w_sp, c_out, 1, 1, 1, 0,
			stream)!
		rc_add := cuda.diff_add_bias_bf16(d_out, d_sc, d_out, 1, c_out * h * w_sp, 0,
			f32(1.0), stream)
		if rc_add != 0 {
			return error('gpu_vae_kl: resnet ${prefix} shortcut add failed rc=${rc_add}')
		}
	} else {
		rc_add := cuda.diff_add_bias_bf16(d_out, x_ptr, d_out, 1, c_out * h * w_sp, 0,
			f32(1.0), stream)
		if rc_add != 0 {
			return error('gpu_vae_kl: resnet ${prefix} residual add failed rc=${rc_add}')
		}
	}
}

// gvk_resolve_attn_keys returns (norm_prefix, q_prefix, k_prefix, v_prefix, proj_prefix)
// supporting both diffusers (group_norm, to_q, to_k, to_v, to_out.0) and LDM/vae_kl naming.
fn gvk_resolve_attn_keys(w &gpu_weights.GpuModelWeights, prefix string) !(string, string, string, string, string) {
	norm_p := if gvk_find_dense(w, ['${prefix}.group_norm.weight']) != none {
		'${prefix}.group_norm'
	} else if gvk_find_dense(w, ['${prefix}.norm.weight']) != none {
		'${prefix}.norm'
	} else {
		return error('gpu_vae_kl: missing attention norm under ${prefix}')
	}
	q_p := if gvk_find_dense(w, ['${prefix}.to_q.weight']) != none {
		'${prefix}.to_q'
	} else if gvk_find_dense(w, ['${prefix}.q.weight']) != none {
		'${prefix}.q'
	} else {
		return error('gpu_vae_kl: missing attention q projection under ${prefix}')
	}
	k_p := if gvk_find_dense(w, ['${prefix}.to_k.weight']) != none {
		'${prefix}.to_k'
	} else if gvk_find_dense(w, ['${prefix}.k.weight']) != none {
		'${prefix}.k'
	} else {
		return error('gpu_vae_kl: missing attention k projection under ${prefix}')
	}
	v_p := if gvk_find_dense(w, ['${prefix}.to_v.weight']) != none {
		'${prefix}.to_v'
	} else if gvk_find_dense(w, ['${prefix}.v.weight']) != none {
		'${prefix}.v'
	} else {
		return error('gpu_vae_kl: missing attention v projection under ${prefix}')
	}
	o_p := if gvk_find_dense(w, ['${prefix}.to_out.0.weight']) != none {
		'${prefix}.to_out.0'
	} else if gvk_find_dense(w, ['${prefix}.proj_out.weight']) != none {
		'${prefix}.proj_out'
	} else if gvk_find_dense(w, ['${prefix}.proj.weight']) != none {
		'${prefix}.proj'
	} else {
		return error('gpu_vae_kl: missing attention output projection under ${prefix}')
	}
	return norm_p, q_p, k_p, v_p, o_p
}

// gvk_run_mid_attn executes spatial single-head self-attention for AutoencoderKL mid_block
// entirely on device using diff_transpose_2d_bf16, diff_gqa_sdpa_bf16 (C <= 256) or
// cuBLAS QK^T + diff_softmax_rows_bf16 + PV (C > 256), and GvkScratch arena slots.
pub fn gvk_run_mid_attn(w &gpu_weights.GpuModelWeights, prefix string, x_ptr voidptr, c int, h int, w_sp int, groups int, eps f32, mut sc GvkScratch, out_slot int, stream cuda.Stream) ! {
	norm_p, q_p, k_p, v_p, o_p := gvk_resolve_attn_keys(w, prefix)!
	hw64 := core.checked_mul_u64(u64(h), u64(w_sp))!
	if hw64 == 0 || hw64 > u64(max_i32) {
		return error('gpu_vae_kl: invalid mid_attn spatial area ${hw64}')
	}
	hw := int(hw64)
	chw64 := core.checked_mul_u64(u64(c), hw64)!
	if chw64 == 0 || chw64 > u64(max_i32) {
		return error('gpu_vae_kl: mid_attn tensor size ${chw64} exceeds i32 range')
	}
	chw_bytes := core.checked_mul_u64(chw64, u64(2))!

	d_nx, _ := sc.n1.ensure_nchw(c, h, w_sp)!
	gvk_groupnorm_silu(w, norm_p, x_ptr, d_nx, c, h, w_sp, groups, eps, false, stream)!

	d_q, _ := sc.c1.ensure_nchw(c, h, w_sp)!
	d_k, _ := sc.n2.ensure_nchw(c, h, w_sp)!
	d_v, _ := sc.sc.ensure_nchw(c, h, w_sp)!
	gvk_conv2d(w, q_p, d_nx, d_q, c, h, w_sp, c, 1, 1, 1, 0, stream)!
	gvk_conv2d(w, k_p, d_nx, d_k, c, h, w_sp, c, 1, 1, 1, 0, stream)!
	gvk_conv2d(w, v_p, d_nx, d_v, c, h, w_sp, c, 1, 1, 1, 0, stream)!

	// Transpose [C, HW] -> [HW, C] on device via tiled CUDA kernel (zero host bounce).
	d_qt := sc.attn_q.ensure(chw_bytes)!
	d_kt := sc.attn_k.ensure(chw_bytes)!
	d_attn_t := sc.attn_o.ensure(chw_bytes)!
	rc_qt := cuda.diff_transpose_2d_bf16(d_q, d_qt, i32(c), i32(hw), stream)
	rc_kt := cuda.diff_transpose_2d_bf16(d_k, d_kt, i32(c), i32(hw), stream)
	if rc_qt != 0 || rc_kt != 0 {
		return error('gpu_vae_kl: mid_attn Q/K transpose failed (${rc_qt},${rc_kt})')
	}
	sm_scale := f32(1.0 / math.sqrt(f64(c)))

	if c <= 256 {
		d_vt := sc.attn_v.ensure(chw_bytes)!
		rc_vt := cuda.diff_transpose_2d_bf16(d_v, d_vt, i32(c), i32(hw), stream)
		if rc_vt != 0 {
			return error('gpu_vae_kl: mid_attn V transpose failed rc=${rc_vt}')
		}
		rc_sdpa := cuda.diff_gqa_sdpa_bf16(d_qt, d_kt, d_vt, d_attn_t, hw, hw, 1, 1, c, 0,
			sm_scale, stream)
		if rc_sdpa != 0 {
			return error('gpu_vae_kl: mid_attn diff_gqa_sdpa_bf16 failed rc=${rc_sdpa}')
		}
	} else {
		// On-device single-head attention for C > 256: S = Q_t @ K_t^T, fused scaled softmax, P @ V_c^T.
		s_elems := core.checked_mul_u64(hw64, hw64)!
		s_bytes := core.checked_mul_u64(s_elems, u64(2))!
		d_scores := sc.attn_s.ensure(s_bytes)!
		rc_mm := cuda.diff_linear_bf16(d_qt, d_kt, unsafe { nil }, d_scores, hw, c, hw, stream)
		if rc_mm != 0 {
			return error('gpu_vae_kl: mid_attn QK^T failed rc=${rc_mm}')
		}
		rc_sm := cuda.diff_softmax_rows_bf16(d_scores, unsafe { nil }, d_scores, i32(hw),
			i32(hw), 1, sm_scale, stream)
		if rc_sm != 0 {
			return error('gpu_vae_kl: mid_attn softmax failed rc=${rc_sm}')
		}
		// d_v is already [C, HW], so diff_linear_bf16 computes P[HW, HW] @ V_c[C, HW]^T -> [HW, C].
		rc_pv := cuda.diff_linear_bf16(d_scores, d_v, unsafe { nil }, d_attn_t, hw, hw, c,
			stream)
		if rc_pv != 0 {
			return error('gpu_vae_kl: mid_attn PV failed rc=${rc_pv}')
		}
	}

	// Transpose [HW, C] -> [C, HW] on device into sc.n1.
	d_attn, _ := sc.n1.ensure_nchw(c, h, w_sp)!
	rc_ot := cuda.diff_transpose_2d_bf16(d_attn_t, d_attn, i32(hw), i32(c), stream)
	if rc_ot != 0 {
		return error('gpu_vae_kl: mid_attn output transpose failed rc=${rc_ot}')
	}

	d_out, _ := sc.slot_ensure_nchw(out_slot, c, h, w_sp)!
	gvk_conv2d(w, o_p, d_attn, d_out, c, h, w_sp, c, 1, 1, 1, 0, stream)!
	rc_add := cuda.diff_add_bias_bf16(d_out, x_ptr, d_out, 1, int(chw64), 0, f32(1.0), stream)
	if rc_add != 0 {
		return error('gpu_vae_kl: mid_attn residual add failed rc=${rc_add}')
	}
}

// gvk_scale_latents_gpu applies affine scaling on device using diff_channel_norm_bf16.
// decode (inverse=true):  z / scaling_factor + shift_factor.
// encode (inverse=false): (z - shift_factor) * scaling_factor.
fn gvk_scale_latents_gpu(x_ptr voidptr, out_ptr voidptr, zc int, hw int, scaling_factor f32, shift_factor f32, inverse bool, mut sc GvkScratch, stream cuda.Stream) ! {
	if !core.is_finite_f32(scaling_factor) || scaling_factor <= 0.0 || !core.is_finite_f32(shift_factor) {
		return error('gpu_vae_kl: invalid scaling_factor=${scaling_factor} or shift_factor=${shift_factor}')
	}
	inv_sc := f32(1.0 / f64(scaling_factor))
	mean_host := []f32{len: zc, init: shift_factor}
	std_host := []f32{len: zc, init: inv_sc}
	vec_bytes := core.checked_mul_u64(u64(zc), u64(4))!
	d_mean := sc.mean.ensure(vec_bytes)!
	d_std := sc.std.ensure(vec_bytes)!
	rc_m := cuda.memcpy_async(d_mean, mean_host.data, vec_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_m != 0 {
		return error('vae_kl.mean_h2d: H2D memcpy failed rc=${rc_m}')
	}
	rc_s := cuda.memcpy_async(d_std, std_host.data, vec_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_s != 0 {
		return error('vae_kl.std_h2d: H2D memcpy failed rc=${rc_s}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('vae_kl.stats_h2d: stream sync after H2D failed rc=${rc_sync}')
	}
	gpu_weights.channel_norm_bf16(x_ptr, unsafe { &f32(d_mean) }, unsafe { &f32(d_std) }, out_ptr, 1, zc,
		hw, inverse, stream)!
}

fn gvk_read_stats_f32(buf &gpu_weights.GpuTensorBuf, expected int, label string, stream cuda.Stream) ![]f32 {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_vae_kl: ${label} has nil dev_ptr')
	}
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'F32' || dt == 'FP32' || dt == 'FLOAT32' {
		bytes := core.checked_mul_u64(u64(expected), u64(4))!
		if buf.bytes < bytes {
			return error('gpu_vae_kl: ${label} too small (${buf.bytes} < ${bytes})')
		}
		mut out := []f32{len: expected}
		gvk_sync_d2h(out.data, buf.dev_ptr, bytes, stream, label)!
		return out
	}
	d_bf16, free_b := gvk_tensor_as_bf16(buf, u64(expected), label, stream)!
	defer {
		if free_b && d_bf16 != unsafe { nil } {
			cuda.free_device(d_bf16)
		}
	}
	mut h_bf16 := []u16{len: expected}
	gvk_sync_d2h(h_bf16.data, d_bf16, u64(expected) * 2, stream, label)!
	mut out := []f32{len: expected}
	for i := 0; i < expected; i++ {
		out[i] = gvk_bf16_to_f32(h_bf16[i])
	}
	return out
}

// gvk_bn_scale_latents_gpu applies AutoencoderKLFlux2 running batch-norm stats on device.
// decode (inverse=true):  z * sqrt(var + eps) + mean.
// encode (inverse=false): (z - mean) / sqrt(var + eps).
fn gvk_bn_scale_latents_gpu(w &gpu_weights.GpuModelWeights, x_ptr voidptr, out_ptr voidptr, zc int, hw int, eps f32, inverse bool, mut sc GvkScratch, stream cuda.Stream) ! {
	if !core.is_finite_f32(eps) || eps <= 0.0 {
		return error('gpu_vae_kl: invalid batch_norm_eps=${eps}')
	}
	mean_buf := gvk_require_dense(w, ['bn.running_mean', 'vae.bn.running_mean'], 'bn.running_mean')!
	var_buf := gvk_require_dense(w, ['bn.running_var', 'vae.bn.running_var'], 'bn.running_var')!
	mean_f32 := gvk_read_stats_f32(&mean_buf, zc, 'vae_kl.bn_mean_d2h', stream)!
	var_f32 := gvk_read_stats_f32(&var_buf, zc, 'vae_kl.bn_var_d2h', stream)!
	mut std_f32 := []f32{len: zc}
	eps64 := f64(eps)
	for i := 0; i < zc; i++ {
		va := f64(var_f32[i])
		if !core.is_finite_f32(mean_f32[i]) || math.is_nan(va) || math.is_inf(va, 0) || va < 0.0 {
			return error('gpu_vae_kl: invalid bn running stats at channel ${i}')
		}
		std_f32[i] = f32(math.sqrt(va + eps64))
	}
	vec_bytes := core.checked_mul_u64(u64(zc), u64(4))!
	d_mean := sc.mean.ensure(vec_bytes)!
	d_std := sc.std.ensure(vec_bytes)!
	rc_m := cuda.memcpy_async(d_mean, mean_f32.data, vec_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_m != 0 {
		return error('vae_kl.bn_mean_h2d: H2D memcpy failed rc=${rc_m}')
	}
	rc_s := cuda.memcpy_async(d_std, std_f32.data, vec_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_s != 0 {
		return error('vae_kl.bn_std_h2d: H2D memcpy failed rc=${rc_s}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('vae_kl.bn_stats_h2d: stream sync after H2D failed rc=${rc_sync}')
	}
	gpu_weights.channel_norm_bf16(x_ptr, unsafe { &f32(d_mean) }, unsafe { &f32(d_std) }, out_ptr, 1, zc,
		hw, inverse, stream)!
}

// gvk_bn_scale_flux2_patchified runs 2x2 patchify -> 128ch BN -> 2x2 unpatchify when
// Flux.2 BN stats have 4*z_channels (128), or direct BN when stats match z_channels.
fn gvk_bn_scale_flux2_or_direct(w &gpu_weights.GpuModelWeights, x_ptr voidptr, out_ptr voidptr, zc int, h int, w_dim int, eps f32, inverse bool, mut sc GvkScratch, stream cuda.Stream) ! {
	mean_buf := gvk_require_dense(w, ['bn.running_mean', 'vae.bn.running_mean'], 'bn.running_mean')!
	stat_c := if mean_buf.shape.len > 0 { int(mean_buf.shape[0]) } else { zc }
	if stat_c == zc * 4 && h % 2 == 0 && w_dim % 2 == 0 {
		elems := zc * h * w_dim
		bytes := core.checked_mul_u64(u64(elems), u64(2))!
		mut h_bf16 := []u16{len: elems}
		gvk_sync_d2h(h_bf16.data, x_ptr, bytes, stream, 'vae_kl.f2_bn_d2h')!
		mut h_f32 := []f32{len: elems}
		for i, bv in h_bf16 {
			h_f32[i] = gvk_bf16_to_f32(bv)
		}
		packed, pc, ph, pw := cpu_arch.vae_kl_flux2_patchify_2x2(h_f32, zc, h, w_dim)!
		var_buf := gvk_require_dense(w, ['bn.running_var', 'vae.bn.running_var'], 'bn.running_var')!
		mean_f32 := gvk_read_stats_f32(&mean_buf, pc, 'vae_kl.f2_bn_mean', stream)!
		var_f32 := gvk_read_stats_f32(&var_buf, pc, 'vae_kl.f2_bn_var', stream)!
		normed := cpu_arch.vae_kl_flux2_bn_normalize(packed, mean_f32, var_f32, pc, ph, pw, eps, inverse)!
		unpacked, _, _, _ := cpu_arch.vae_kl_flux2_unpatchify_2x2(normed, pc, ph, pw)!
		for i, fv in unpacked {
			h_bf16[i] = gvk_f32_to_bf16(fv)
		}
		gvk_sync_h2d(out_ptr, h_bf16.data, bytes, stream, 'vae_kl.f2_bn_h2d')!
		return
	}
	gvk_bn_scale_latents_gpu(w, x_ptr, out_ptr, zc, h * w_dim, eps, inverse, mut sc, stream)!
}

fn gvk_resnet_pfx(stage_block string, bi int, ri int) string {
	return '${stage_block}.${bi}.resnets.${ri}'
}

fn gvk_resample_pfx(stage_block string, bi int, sub string) string {
	return '${stage_block}.${bi}.${sub}.0.conv'
}

fn gvk_has_weight_key(w &gpu_weights.GpuModelWeights, pfx string, suffix string) bool {
	return gvk_find_dense(w, ['${pfx}.${suffix}']) != none
}

fn gvk_conv2_key(rn_pfx string) string {
	return '${rn_pfx}.conv2'
}

// gvk_decode_single_tile runs the full AutoencoderKL GPU decoder on one latent tile
// [1, z_channels, lat_h, lat_w] and returns CHW FP32 pixels, out_c, out_h, out_w.
fn gvk_decode_single_tile(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.VaeKlConfig, d_latent_bf16 voidptr, lat_h int, lat_w int, d_nonfinite &int, mut sc GvkScratch, stream cuda.Stream) !([]f32, int, int, int) {
	zc := cfg.z_channels
	g := cfg.norm_num_groups
	eps := cfg.norm_eps
	mid_ch := cfg.block_out_channels[cfg.block_out_channels.len - 1]

	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!
	gpu_weights.check_finite_bf16_accum(d_latent_bf16, i64(zc) * i64(lat_h) * i64(lat_w), d_nonfinite,
		stream)!

	mut cur_slot := 0
	d_z, _ := sc.slot_ensure_nchw(cur_slot, zc, lat_h, lat_w)!
	if cfg.batch_norm_eps > 0.0 {
		if gvk_find_dense(&w, ['bn.running_mean', 'vae.bn.running_mean']) == none
			|| gvk_find_dense(&w, ['bn.running_var', 'vae.bn.running_var']) == none {
			return error('gpu_vae_kl_decode: batch_norm_eps=${cfg.batch_norm_eps} requires bn.running_mean and bn.running_var')
		}
		gvk_bn_scale_flux2_or_direct(&w, d_latent_bf16, d_z, zc, lat_h, lat_w, cfg.batch_norm_eps,
			true, mut sc, stream)!
	} else {
		gvk_scale_latents_gpu(d_latent_bf16, d_z, zc, lat_h * lat_w, cfg.scaling_factor,
			cfg.shift_factor, true, mut sc, stream)!
	}

	if gvk_find_dense(&w, ['post_quant_conv.weight']) != none {
		next_slot := 1 - cur_slot
		d_pq, _ := sc.slot_ensure_nchw(next_slot, zc, lat_h, lat_w)!
		gvk_conv2d_cached(mut w, 'post_quant_conv', sc.slot_ptr(cur_slot), d_pq, zc, lat_h,
			lat_w, zc, 1, 1, 1, 0, stream)!
		cur_slot = next_slot
	}

	mut ch_h := lat_h
	mut ch_w := lat_w
	mut cur_c := mid_ch
	{
		next_slot := 1 - cur_slot
		d_in, _ := sc.slot_ensure_nchw(next_slot, mid_ch, ch_h, ch_w)!
		gvk_conv2d_cached(mut w, 'decoder.conv_in', sc.slot_ptr(cur_slot), d_in, zc, ch_h,
			ch_w, mid_ch, 3, 3, 1, 1, stream)!
		cur_slot = next_slot
	}

	// Mid block: resnets.0 -> attentions.0 -> resnets.1.
	{
		next_slot := 1 - cur_slot
		gvk_run_resnet(mut w, 'decoder.mid_block.resnets.0', sc.slot_ptr(cur_slot), cur_c,
			cur_c, ch_h, ch_w, g, eps, mut sc, next_slot, stream)!
		cur_slot = next_slot
	}
	{
		next_slot := 1 - cur_slot
		gvk_run_mid_attn(&w, 'decoder.mid_block.attentions.0', sc.slot_ptr(cur_slot), cur_c,
			ch_h, ch_w, g, eps, mut sc, next_slot, stream)!
		cur_slot = next_slot
	}
	{
		next_slot := 1 - cur_slot
		gvk_run_resnet(mut w, 'decoder.mid_block.resnets.1', sc.slot_ptr(cur_slot), cur_c,
			cur_c, ch_h, ch_w, g, eps, mut sc, next_slot, stream)!
		cur_slot = next_slot
	}

	// Up blocks (all resnets + optional 2x nearest upsample + 3x3 conv).
	for bi := 0; bi < cfg.block_out_channels.len; bi++ {
		target_ch := cfg.block_out_channels[cfg.block_out_channels.len - 1 - bi]
		// Support both vae_kl.v (layers_per_block) and diffusers (layers_per_block + 1) checkpoints.
		max_ri := cfg.layers_per_block + 1
		mut ran := 0
		for ri := 0; ri < max_ri; ri++ {
			rn_pfx := gvk_resnet_pfx('decoder.up_blocks', bi, ri)
			if ri >= cfg.layers_per_block && !gvk_has_weight_key(&w, rn_pfx, 'norm1.weight') {
				break
			}
			out_ch := gvk_infer_conv_out_ch(&w, gvk_conv2_key(rn_pfx)) or { target_ch }
			next_slot := 1 - cur_slot
			gvk_run_resnet(mut w, rn_pfx, sc.slot_ptr(cur_slot), cur_c, out_ch, ch_h, ch_w,
				g, eps, mut sc, next_slot, stream)!
			cur_slot = next_slot
			cur_c = out_ch
			ran++
		}
		if ran < cfg.layers_per_block {
			return error('gpu_vae_kl: decoder.up_blocks.${bi} found ${ran} resnets, expected at least ${cfg.layers_per_block}')
		}
		up_pfx := gvk_resample_pfx('decoder.up_blocks', bi, 'upsamplers')
		if gvk_has_weight_key(&w, up_pfx, 'weight') {
			up_h := ch_h * 2
			up_w := ch_w * 2
			up_slot := 1 - cur_slot
			d_nn, _ := sc.slot_ensure_nchw(up_slot, cur_c, up_h, up_w)!
			gpu_weights.upsample2d_nearest_bf16(sc.slot_ptr(cur_slot), d_nn, 1, cur_c, ch_h, ch_w, 2,
				stream)!
			cur_slot = up_slot
			conv_slot := 1 - cur_slot
			d_uc, _ := sc.slot_ensure_nchw(conv_slot, cur_c, up_h, up_w)!
			gvk_conv2d_cached(mut w, up_pfx, sc.slot_ptr(cur_slot), d_uc, cur_c, up_h, up_w,
				cur_c, 3, 3, 1, 1, stream)!
			cur_slot = conv_slot
			ch_h = up_h
			ch_w = up_w
		}
	}

	d_no, _ := sc.n1.ensure_nchw(cur_c, ch_h, ch_w)!
	gvk_groupnorm_silu_cached(mut w, 'decoder.conv_norm_out', sc.slot_ptr(cur_slot), d_no,
		cur_c, ch_h, ch_w, g, eps, true, stream)!

	out_c := cfg.out_channels
	d_out, out_bytes := sc.n2.ensure_nchw(out_c, ch_h, ch_w)!
	gvk_conv2d_cached(mut w, 'decoder.conv_out', d_no, d_out, cur_c, ch_h, ch_w, out_c, 3,
		3, 1, 1, stream)!
	gpu_weights.check_finite_bf16_accum(d_out, i64(out_c) * i64(ch_h) * i64(ch_w), d_nonfinite, stream)!
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_vae_kl_decode', stream)!

	mut host_bf16 := []u16{len: out_c * ch_h * ch_w}
	// flush_nonfinite_count above already synchronized stream.
	rc_d2h := cuda.memcpy_sync(host_bf16.data, d_out, out_bytes, cuda.cuda_memcpy_device_to_host)
	if rc_d2h != 0 {
		return error('vae_kl.decode_d2h: D2H memcpy failed rc=${rc_d2h}')
	}
	mut out_f32 := []f32{len: host_bf16.len}
	for i, bv in host_bf16 {
		out_f32[i] = gvk_bf16_to_f32(bv)
	}
	return out_f32, out_c, ch_h, ch_w
}

// gpu_vae_kl_decode executes the full AutoencoderKL GPU decoder (4-ch SD1.5/SDXL and
// 16-ch Flux/SD3.5) with scaling/shift reversal, optional post_quant_conv, mid_block
// resnets+attention, all up_blocks, conv_norm_out+SiLU, conv_out, and automatic tiled
// feather blending for large resolutions.
// Returns (chw_f32, out_channels, out_h, out_w).
pub fn gpu_vae_kl_decode(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.VaeKlConfig, d_latent_bf16 voidptr, lat_h int, lat_w int, d_nonfinite &int, stream cuda.Stream) !([]f32, int, int, int) {
	if cfg == unsafe { nil } || d_latent_bf16 == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_vae_kl_decode: cfg, d_latent_bf16, and d_nonfinite must be non-nil')
	}
	if lat_h <= 0 || lat_w <= 0 || cfg.z_channels <= 0 || cfg.block_out_channels.len == 0 {
		return error('gpu_vae_kl_decode: invalid dims lat=${lat_h}x${lat_w} zc=${cfg.z_channels}')
	}
	ds := cfg.spatial_downsample
	mid_ch := cfg.block_out_channels[cfg.block_out_channels.len - 1]
	mut lat_tile := if cfg.sample_tile_size > 0 && ds > 0 {
		cfg.sample_tile_size / ds
	} else {
		0
	}
	mut lat_ov := if cfg.tile_overlap > 0 && ds > 0 {
		cfg.tile_overlap / ds
	} else {
		0
	}
	// Bound mid-attention matrix size when channels > 256 (64x64 -> 4096^2 BF16 = 32 MiB).
	if mid_ch > 256 && (lat_tile == 0 || lat_tile > 64) {
		lat_tile = 64
		if lat_ov >= lat_tile || lat_ov <= 0 {
			lat_ov = 8
		}
	}
	mut sc := GvkScratch{}
	sc.set_stream(stream)
	defer {
		sc.free()
	}
	if lat_tile <= 0 || (lat_h <= lat_tile && lat_w <= lat_tile) {
		return gvk_decode_single_tile(mut w, cfg, d_latent_bf16, lat_h, lat_w, d_nonfinite,
			mut sc, stream)
	}

	zc := cfg.z_channels
	lat_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(zc), u64(lat_h))!, u64(lat_w * 2))!
	mut lat_host := []u16{len: zc * lat_h * lat_w}
	gvk_sync_d2h(lat_host.data, d_latent_bf16, lat_bytes, stream, 'vae_kl.decode_tiled.lat_d2h')!

	tlh := if lat_tile < lat_h { lat_tile } else { lat_h }
	tlw := if lat_tile < lat_w { lat_tile } else { lat_w }
	if lat_ov >= tlh || lat_ov >= tlw {
		lat_ov = 0
	}
	ys := cpu_arch.vae_kl_tile_starts(lat_h, tlh, lat_ov)
	xs := cpu_arch.vae_kl_tile_starts(lat_w, tlw, lat_ov)
	oc := cfg.out_channels
	out_h := lat_h * ds
	out_w := lat_w * ds
	pix_ov := lat_ov * ds
	mut acc := []f64{len: oc * out_h * out_w}
	mut wsum := []f64{len: out_h * out_w}

	tile_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(zc), u64(tlh))!, u64(tlw * 2))!
	d_tile := cuda.malloc_device(tile_bytes)!
	defer {
		cuda.free_device(d_tile)
	}
	mut tile_host := []u16{len: zc * tlh * tlw}

	for yi, ly0 in ys {
		for xi, lx0 in xs {
			for ch := 0; ch < zc; ch++ {
				for dy := 0; dy < tlh; dy++ {
					src := (ch * lat_h + ly0 + dy) * lat_w + lx0
					dst := (ch * tlh + dy) * tlw
					copy(mut tile_host[dst..dst + tlw], lat_host[src..src + tlw])
				}
			}
			gvk_sync_h2d(d_tile, tile_host.data, tile_bytes, stream, 'vae_kl.decode_tiled.h2d')!
			pix_tile, _, tph, tpw := gvk_decode_single_tile(mut w, cfg, d_tile, tlh, tlw,
				d_nonfinite, mut sc, stream)!
			py0 := ly0 * ds
			px0 := lx0 * ds
			for dy := 0; dy < tph; dy++ {
				for dx := 0; dx < tpw; dx++ {
					bw := cpu_arch.vae_kl_blend_weight(dy, dx, tph, tpw, pix_ov, yi > 0, yi < ys.len - 1,
						xi > 0, xi < xs.len - 1)
					wsum[(py0 + dy) * out_w + (px0 + dx)] += bw
					for ch := 0; ch < oc; ch++ {
						acc[(ch * out_h + py0 + dy) * out_w + (px0 + dx)] += bw * f64(pix_tile[(ch * tph + dy) * tpw + dx])
					}
				}
			}
		}
	}

	mut out := []f32{len: oc * out_h * out_w}
	for i := 0; i < out_h * out_w; i++ {
		if wsum[i] <= 0.0 {
			return error('gpu_vae_kl_decode: uncovered pixel at ${i}')
		}
		inv := 1.0 / wsum[i]
		for ch := 0; ch < oc; ch++ {
			out[ch * out_h * out_w + i] = f32(acc[ch * out_h * out_w + i] * inv)
		}
	}
	cpu_arch.vae_kl_assert_finite(out, 'gpu_vae_kl_decode.tiled_out')!
	return out, oc, out_h, out_w
}

// gvk_encode_single_tile runs the full AutoencoderKL GPU encoder on one CHW BF16 image tile.
// Returns (scaled_latents_f32, lat_w, lat_h).
fn gvk_encode_single_tile(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.VaeKlConfig, chw_bf16 []u16, width int, height int, d_nonfinite &int, mut sc GvkScratch, stream cuda.Stream) !([]f32, int, int) {
	in_c := cfg.in_channels
	g := cfg.norm_num_groups
	eps := cfg.norm_eps
	base_ch := cfg.block_out_channels[0]

	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!

	d_in, in_bytes := sc.n1.ensure_nchw(in_c, height, width)!
	gvk_sync_h2d(d_in, chw_bf16.data, in_bytes, stream, 'vae_kl.encode.in_h2d')!

	mut ch_h := height
	mut ch_w := width
	mut cur_c := base_ch
	mut cur_slot := 0
	d_init, _ := sc.slot_ensure_nchw(cur_slot, base_ch, ch_h, ch_w)!
	gvk_conv2d_cached(mut w, 'encoder.conv_in', d_in, d_init, in_c, ch_h, ch_w, base_ch, 3,
		3, 1, 1, stream)!

	for bi, target_ch in cfg.block_out_channels {
		for ri := 0; ri < cfg.layers_per_block; ri++ {
			rn_pfx := gvk_resnet_pfx('encoder.down_blocks', bi, ri)
			out_ch := gvk_infer_conv_out_ch(&w, gvk_conv2_key(rn_pfx)) or { target_ch }
			next_slot := 1 - cur_slot
			gvk_run_resnet(mut w, rn_pfx, sc.slot_ptr(cur_slot), cur_c, out_ch, ch_h, ch_w,
				g, eps, mut sc, next_slot, stream)!
			cur_slot = next_slot
			cur_c = out_ch
		}
		ds_pfx := gvk_resample_pfx('encoder.down_blocks', bi, 'downsamplers')
		if gvk_has_weight_key(&w, ds_pfx, 'weight') {
			dh := (ch_h + 2 * 1 - 3) / 2 + 1
			dw := (ch_w + 2 * 1 - 3) / 2 + 1
			next_slot := 1 - cur_slot
			d_ds, _ := sc.slot_ensure_nchw(next_slot, cur_c, dh, dw)!
			gvk_conv2d_cached(mut w, ds_pfx, sc.slot_ptr(cur_slot), d_ds, cur_c, ch_h, ch_w,
				cur_c, 3, 3, 2, 1, stream)!
			cur_slot = next_slot
			ch_h = dh
			ch_w = dw
		}
	}

	{
		next_slot := 1 - cur_slot
		gvk_run_resnet(mut w, 'encoder.mid_block.resnets.0', sc.slot_ptr(cur_slot), cur_c,
			cur_c, ch_h, ch_w, g, eps, mut sc, next_slot, stream)!
		cur_slot = next_slot
	}
	{
		next_slot := 1 - cur_slot
		gvk_run_mid_attn(&w, 'encoder.mid_block.attentions.0', sc.slot_ptr(cur_slot), cur_c,
			ch_h, ch_w, g, eps, mut sc, next_slot, stream)!
		cur_slot = next_slot
	}
	{
		next_slot := 1 - cur_slot
		gvk_run_resnet(mut w, 'encoder.mid_block.resnets.1', sc.slot_ptr(cur_slot), cur_c,
			cur_c, ch_h, ch_w, g, eps, mut sc, next_slot, stream)!
		cur_slot = next_slot
	}

	d_no, _ := sc.n1.ensure_nchw(cur_c, ch_h, ch_w)!
	gvk_groupnorm_silu_cached(mut w, 'encoder.conv_norm_out', sc.slot_ptr(cur_slot), d_no,
		cur_c, ch_h, ch_w, g, eps, true, stream)!

	moments_c := 2 * cfg.z_channels
	{
		next_slot := 1 - cur_slot
		d_mom, _ := sc.slot_ensure_nchw(next_slot, moments_c, ch_h, ch_w)!
		gvk_conv2d_cached(mut w, 'encoder.conv_out', d_no, d_mom, cur_c, ch_h, ch_w, moments_c,
			3, 3, 1, 1, stream)!
		cur_slot = next_slot
	}

	if gvk_find_dense(&w, ['quant_conv.weight']) != none {
		next_slot := 1 - cur_slot
		d_qc, _ := sc.slot_ensure_nchw(next_slot, moments_c, ch_h, ch_w)!
		gvk_conv2d_cached(mut w, 'quant_conv', sc.slot_ptr(cur_slot), d_qc, moments_c, ch_h,
			ch_w, moments_c, 1, 1, 1, 0, stream)!
		cur_slot = next_slot
	}

	// Mean slice = first z_channels of moments, scaled by Flux.2 BN stats or affine factor.
	zc := cfg.z_channels
	d_scaled, scaled_bytes := sc.n2.ensure_nchw(zc, ch_h, ch_w)!
	if cfg.batch_norm_eps > 0.0 {
		if gvk_find_dense(&w, ['bn.running_mean', 'vae.bn.running_mean']) == none
			|| gvk_find_dense(&w, ['bn.running_var', 'vae.bn.running_var']) == none {
			return error('gpu_vae_kl_encode: batch_norm_eps=${cfg.batch_norm_eps} requires bn.running_mean and bn.running_var')
		}
		gvk_bn_scale_flux2_or_direct(&w, sc.slot_ptr(cur_slot), d_scaled, zc, ch_h, ch_w,
			cfg.batch_norm_eps, false, mut sc, stream)!
	} else {
		gvk_scale_latents_gpu(sc.slot_ptr(cur_slot), d_scaled, zc, ch_h * ch_w, cfg.scaling_factor,
			cfg.shift_factor, false, mut sc, stream)!
	}
	gpu_weights.check_finite_bf16_accum(d_scaled, i64(zc) * i64(ch_h) * i64(ch_w), d_nonfinite, stream)!
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_vae_kl_encode', stream)!

	mut host_bf16 := []u16{len: zc * ch_h * ch_w}
	// flush_nonfinite_count above already synchronized stream.
	rc_d2h := cuda.memcpy_sync(host_bf16.data, d_scaled, scaled_bytes, cuda.cuda_memcpy_device_to_host)
	if rc_d2h != 0 {
		return error('vae_kl.encode_d2h: D2H memcpy failed rc=${rc_d2h}')
	}
	mut out_f32 := []f32{len: host_bf16.len}
	for i, bv in host_bf16 {
		out_f32[i] = gvk_bf16_to_f32(bv)
	}
	return out_f32, ch_w, ch_h
}

// gpu_vae_kl_encode executes the full AutoencoderKL GPU encoder on DecodedPixels
// (converting HWC u8 [0,255] to CHW BF16 [-1,1]), running all down_blocks, mid_block,
// conv_norm_out+SiLU, conv_out, optional quant_conv, and latent affine scaling.
// Returns (scaled_latents_chw_f32, lat_w, lat_h) matching AutoencoderKL.encode.
pub fn gpu_vae_kl_encode(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch.VaeKlConfig, img &core.DecodedPixels, d_nonfinite &int, stream cuda.Stream) !([]f32, int, int) {
	if cfg == unsafe { nil } || img == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_vae_kl_encode: cfg, img, and d_nonfinite must be non-nil')
	}
	if img.width <= 0 || img.height <= 0 || img.channels != cfg.in_channels {
		return error('gpu_vae_kl_encode: invalid image ${img.width}x${img.height}x${img.channels} (expected c=${cfg.in_channels})')
	}
	ds := cfg.spatial_downsample
	if ds <= 0 || img.width % ds != 0 || img.height % ds != 0 {
		return error('gpu_vae_kl_encode: dims ${img.width}x${img.height} must be divisible by ${ds}')
	}
	hw := img.width * img.height
	if img.pixels.len != hw * img.channels {
		return error('gpu_vae_kl_encode: pixel buffer len ${img.pixels.len} != ${hw * img.channels}')
	}
	mut chw_bf16 := []u16{len: img.channels * hw}
	for i := 0; i < hw; i++ {
		for ch := 0; ch < img.channels; ch++ {
			v := f32(img.pixels[i * img.channels + ch]) / f32(127.5) - f32(1.0)
			chw_bf16[ch * hw + i] = gvk_f32_to_bf16(v)
		}
	}

	mid_ch := cfg.block_out_channels[cfg.block_out_channels.len - 1]
	mut tile_size := cfg.sample_tile_size
	mut overlap := cfg.tile_overlap
	if mid_ch > 256 && (tile_size == 0 || tile_size > 64 * ds) {
		tile_size = 64 * ds
		if overlap >= tile_size || overlap <= 0 || overlap % ds != 0 {
			overlap = 8 * ds
		}
	}
	mut sc := GvkScratch{}
	sc.set_stream(stream)
	defer {
		sc.free()
	}
	if tile_size <= 0 || (img.width <= tile_size && img.height <= tile_size) {
		return gvk_encode_single_tile(mut w, cfg, chw_bf16, img.width, img.height, d_nonfinite,
			mut sc, stream)
	}

	tw := if tile_size < img.width { tile_size } else { img.width }
	th := if tile_size < img.height { tile_size } else { img.height }
	if overlap >= tw || overlap >= th || overlap % ds != 0 {
		overlap = 0
	}
	ys := cpu_arch.vae_kl_tile_starts(img.height, th, overlap)
	xs := cpu_arch.vae_kl_tile_starts(img.width, tw, overlap)
	lat_w := img.width / ds
	lat_h := img.height / ds
	lat_ov := overlap / ds
	zc := cfg.z_channels
	mut acc := []f64{len: zc * lat_h * lat_w}
	mut wsum := []f64{len: lat_h * lat_w}
	mut tile := []u16{len: cfg.in_channels * th * tw}

	for yi, y0 in ys {
		for xi, x0 in xs {
			for ch := 0; ch < cfg.in_channels; ch++ {
				for dy := 0; dy < th; dy++ {
					src := (ch * img.height + y0 + dy) * img.width + x0
					dst := (ch * th + dy) * tw
					copy(mut tile[dst..dst + tw], chw_bf16[src..src + tw])
				}
			}
			lat_tile, tlw, tlh := gvk_encode_single_tile(mut w, cfg, tile, tw, th, d_nonfinite,
				mut sc, stream)!
			ly0 := y0 / ds
			lx0 := x0 / ds
			for dy := 0; dy < tlh; dy++ {
				for dx := 0; dx < tlw; dx++ {
					bw := cpu_arch.vae_kl_blend_weight(dy, dx, tlh, tlw, lat_ov, yi > 0, yi < ys.len - 1,
						xi > 0, xi < xs.len - 1)
					wsum[(ly0 + dy) * lat_w + (lx0 + dx)] += bw
					for ch := 0; ch < zc; ch++ {
						acc[(ch * lat_h + ly0 + dy) * lat_w + (lx0 + dx)] += bw * f64(lat_tile[(ch * tlh + dy) * tlw + dx])
					}
				}
			}
		}
	}
	mut out := []f32{len: zc * lat_h * lat_w}
	for i := 0; i < lat_h * lat_w; i++ {
		if wsum[i] <= 0.0 {
			return error('gpu_vae_kl_encode: uncovered latent pixel at ${i}')
		}
		inv := 1.0 / wsum[i]
		for ch := 0; ch < zc; ch++ {
			out[ch * lat_h * lat_w + i] = f32(acc[ch * lat_h * lat_w + i] * inv)
		}
	}
	cpu_arch.vae_kl_assert_finite(out, 'gpu_vae_kl_encode.tiled_out')!
	return out, lat_w, lat_h
}
