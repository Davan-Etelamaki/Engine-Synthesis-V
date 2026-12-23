// Scope: End-to-end GPU FFI verification for all 20 diffusion CUDA kernel wrappers.
// Targets: VAE, DiT, LoRA hot-swap, sampler, finite-check, and ControlNet preprocessor bindings.
// Invariants: finite outputs, bit-exact LoRA baseline restore, NaN/Inf detection count, and numerical parity.
// Roofline: small functional test shapes exercising launch ABI, memory safety, and cleanup.
module cuda

import math

fn diff_f32_to_bf16_bits(x f32) u16 {
	u := math.f32_bits(x)
	// Round-to-nearest-even from FP32 to BF16 while preserving NaN payload.
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	rounding_bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + rounding_bias) >> 16)
}

fn diff_bf16_bits_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn diff_alloc_dev(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	return p
}

fn diff_h2d(dst voidptr, src voidptr, bytes u64, stream Stream) {
	assert memcpy_async(dst, src, bytes, cuda_memcpy_host_to_device, stream) == 0
}

fn diff_d2h(dst voidptr, src voidptr, bytes u64, stream Stream) {
	assert stream_synchronize(stream) == 0
	assert memcpy_sync(dst, src, bytes, cuda_memcpy_device_to_host) == 0
}

fn diff_device_to_host(dst voidptr, src voidptr, bytes u64, stream Stream) {
	diff_d2h(dst, src, bytes, stream)
}

fn diff_make_step_rgb_host(h int, w int) []u8 {
	mut img := []u8{len: h * w * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			base := (y * w + x) * 3
			val := if x >= w / 2 { u8(255) } else { u8(0) }
			img[base] = val
			img[base + 1] = val
			img[base + 2] = val
		}
	}
	return img
}

fn diff_assert_all_finite_u16_bf16(buf []u16) {
	for i, b in buf {
		v := diff_bf16_bits_to_f32(b)
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0), 'non-finite BF16 at idx=${i}: bits=0x${b:04x}'
	}
}

fn test_diff_check_finite_bf16_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		n := 64
		mut h_vals := []u16{len: n}
		for i in 0 .. n {
			h_vals[i] = diff_f32_to_bf16_bits(f32(i - 32) * 0.25)
		}
		d_x := diff_alloc_dev(u64(n * 2))
		d_cnt := diff_alloc_dev(u64(sizeof(int)))
		defer {
			free_device(d_x)
			free_device(d_cnt)
		}

		// Clean buffer must report zero non-finite elements.
		diff_h2d(d_x, h_vals.data, u64(n * 2), stream)
		assert memset_async(d_cnt, 0, u64(sizeof(int)), stream) == 0
		assert diff_check_finite_bf16(d_x, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		mut h_cnt := int(-1)
		diff_device_to_host(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 0

		// Inject one NaN and one +Inf and verify exact count == 2.
		h_vals[7] = u16(0x7fc0)
		h_vals[42] = u16(0x7f80)
		diff_h2d(d_x, h_vals.data, u64(n * 2), stream)
		assert memset_async(d_cnt, 0, u64(sizeof(int)), stream) == 0
		assert diff_check_finite_bf16(d_x, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		diff_device_to_host(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 2
	}
}

fn test_diff_check_finite_bf16_accum_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		n := 64
		mut h_clean := []u16{len: n}
		for i in 0 .. n {
			h_clean[i] = diff_f32_to_bf16_bits(f32(i - 32) * 0.25)
		}
		mut h_nans := h_clean.clone()
		h_nans[3] = u16(0x7fc0)
		h_nans[17] = u16(0x7ff8)
		h_nans[61] = u16(0xffc1)
		mut h_infs := h_clean.clone()
		h_infs[0] = u16(0x7f80)
		h_infs[63] = u16(0xff80)

		d_clean := diff_alloc_dev(u64(n * 2))
		d_nans := diff_alloc_dev(u64(n * 2))
		d_infs := diff_alloc_dev(u64(n * 2))
		d_cnt := diff_alloc_dev(u64(sizeof(int)))
		defer {
			free_device(d_clean)
			free_device(d_nans)
			free_device(d_infs)
			free_device(d_cnt)
		}

		diff_h2d(d_clean, h_clean.data, u64(n * 2), stream)
		diff_h2d(d_nans, h_nans.data, u64(n * 2), stream)
		diff_h2d(d_infs, h_infs.data, u64(n * 2), stream)

		// Invalid-arg guard must reject n <= 0.
		assert diff_check_finite_bf16_accum(d_clean, 0, unsafe { &int(d_cnt) }, stream) != 0

		// Stepwise accumulation: clean -> 0, +3 NaNs -> 3, +2 Infs -> 5.
		assert memset_async(d_cnt, 0, u64(sizeof(int)), stream) == 0
		assert diff_check_finite_bf16_accum(d_clean, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		mut h_cnt := int(-1)
		diff_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 0

		assert diff_check_finite_bf16_accum(d_nans, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		diff_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 3

		assert diff_check_finite_bf16_accum(d_infs, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		diff_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 5

		// Single-sync deferred batch: zero once, launch clean + 3 NaNs + 2 Infs, read once -> 5.
		assert memset_async(d_cnt, 0, u64(sizeof(int)), stream) == 0
		assert diff_check_finite_bf16_accum(d_clean, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		assert diff_check_finite_bf16_accum(d_nans, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		assert diff_check_finite_bf16_accum(d_infs, i64(n), unsafe { &int(d_cnt) }, stream) == 0
		h_cnt = -1
		diff_d2h(&h_cnt, d_cnt, u64(sizeof(int)), stream)
		assert h_cnt == 5
	}
}

fn test_diff_vae_ops_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		// 1. GroupNorm + SiLU
		n := 1
		c := 4
		h_in := 4
		w_in := 4
		hw := h_in * w_in
		numel := n * c * hw
		mut h_x := []u16{len: numel}
		for i in 0 .. numel {
			h_x[i] = diff_f32_to_bf16_bits(f32((i % 7) - 3) * 0.5)
		}
		mut h_gamma := []u16{len: c, init: diff_f32_to_bf16_bits(1.0)}
		mut h_beta := []u16{len: c, init: diff_f32_to_bf16_bits(0.0)}

		d_x := diff_alloc_dev(u64(numel * 2))
		d_gamma := diff_alloc_dev(u64(c * 2))
		d_beta := diff_alloc_dev(u64(c * 2))
		d_gn := diff_alloc_dev(u64(numel * 2))
		defer {
			free_device(d_x)
			free_device(d_gamma)
			free_device(d_beta)
			free_device(d_gn)
		}
		diff_h2d(d_x, h_x.data, u64(numel * 2), stream)
		diff_h2d(d_gamma, h_gamma.data, u64(c * 2), stream)
		diff_h2d(d_beta, h_beta.data, u64(c * 2), stream)

		assert diff_groupnorm_silu_bf16(d_x, d_gamma, d_beta, d_gn, n, c, hw, 2, 1e-5, 0,
			stream) == 0
		mut h_gn := []u16{len: numel}
		diff_d2h(h_gn.data, d_gn, u64(numel * 2), stream)
		diff_assert_all_finite_u16_bf16(h_gn)

		assert diff_groupnorm_silu_bf16(d_x, d_gamma, d_beta, d_gn, n, c, hw, 2, 1e-5, 1,
			stream) == 0
		mut h_gns := []u16{len: numel}
		diff_d2h(h_gns.data, d_gn, u64(numel * 2), stream)
		diff_assert_all_finite_u16_bf16(h_gns)
		mut silu_differs := false
		for i in 0 .. numel {
			if h_gns[i] != h_gn[i] {
				silu_differs = true
				break
			}
		}
		assert silu_differs

		// 2. Conv2d 1x1 identity with bias=0.25
		c_out := c
		mut h_w := []u16{len: c_out * c}
		for i in 0 .. c {
			h_w[i * c + i] = diff_f32_to_bf16_bits(1.0)
		}
		mut h_b := []u16{len: c_out, init: diff_f32_to_bf16_bits(0.25)}
		d_w := diff_alloc_dev(u64(h_w.len * 2))
		d_b := diff_alloc_dev(u64(h_b.len * 2))
		d_conv := diff_alloc_dev(u64(numel * 2))
		defer {
			free_device(d_w)
			free_device(d_b)
			free_device(d_conv)
		}
		diff_h2d(d_w, h_w.data, u64(h_w.len * 2), stream)
		diff_h2d(d_b, h_b.data, u64(h_b.len * 2), stream)
		assert diff_conv2d_bf16(d_x, d_w, d_b, d_conv, n, c, h_in, w_in, c_out, 1, 1, 1, 1,
			0, 0, stream) == 0
		mut h_conv := []u16{len: numel}
		diff_d2h(h_conv.data, d_conv, u64(numel * 2), stream)
		for i in 0 .. numel {
			want := diff_bf16_bits_to_f32(h_x[i]) + 0.25
			got := diff_bf16_bits_to_f32(h_conv[i])
			assert math.abs(f64(got - want)) < 0.05
		}

		// 3. Upsample2d nearest (scale=2)
		scale := 2
		up_elems := n * c * (h_in * scale) * (w_in * scale)
		d_up := diff_alloc_dev(u64(up_elems * 2))
		defer {
			free_device(d_up)
		}
		assert diff_upsample2d_nearest_bf16(d_x, d_up, n, c, h_in, w_in, scale, stream) == 0
		mut h_up := []u16{len: up_elems}
		diff_d2h(h_up.data, d_up, u64(up_elems * 2), stream)
		for ch in 0 .. c {
			for y in 0 .. h_in {
				for x in 0 .. w_in {
					src_b := h_x[ch * hw + y * w_in + x]
					for dy in 0 .. scale {
						for dx in 0 .. scale {
							oy := y * scale + dy
							ox := x * scale + dx
							assert h_up[ch * (h_in * scale * w_in * scale) + oy * (w_in * scale) + ox] == src_b
						}
					}
				}
			}
		}

		// 4. Channel norm forward + inverse roundtrip
		h_mean := [f32(0.5), -0.5, 0.25, -0.25]
		h_std := [f32(2.0), 1.5, 0.5, 4.0]
		d_mean := diff_alloc_dev(u64(c * 4))
		d_std := diff_alloc_dev(u64(c * 4))
		d_norm := diff_alloc_dev(u64(numel * 2))
		d_rt := diff_alloc_dev(u64(numel * 2))
		defer {
			free_device(d_mean)
			free_device(d_std)
			free_device(d_norm)
			free_device(d_rt)
		}
		diff_h2d(d_mean, h_mean.data, u64(c * 4), stream)
		diff_h2d(d_std, h_std.data, u64(c * 4), stream)
		assert unsafe {
			diff_channel_norm_bf16(d_x, &f32(d_mean), &f32(d_std), d_norm, n, c, hw, 0,
				stream)
		} == 0
		assert unsafe {
			diff_channel_norm_bf16(d_norm, &f32(d_mean), &f32(d_std), d_rt, n, c, hw,
				1, stream)
		} == 0
		mut h_rt := []u16{len: numel}
		diff_d2h(h_rt.data, d_rt, u64(numel * 2), stream)
		for i in 0 .. numel {
			want := diff_bf16_bits_to_f32(h_x[i])
			got := diff_bf16_bits_to_f32(h_rt[i])
			assert math.abs(f64(got - want)) < 0.05
		}
	}
}

fn test_diff_dit_ops_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		// 1. AdaLN modulate + gated residual
		rows := 4
		dim := 16
		numel := rows * dim
		mut h_x := []u16{len: numel}
		mut h_res := []u16{len: numel}
		mut h_shift := []u16{len: numel}
		mut h_scale := []u16{len: numel}
		mut h_gate := []u16{len: numel}
		for i in 0 .. numel {
			h_x[i] = diff_f32_to_bf16_bits(f32((i % 5) - 2) * 0.5)
			h_res[i] = diff_f32_to_bf16_bits(1.0)
			h_shift[i] = diff_f32_to_bf16_bits(0.1)
			h_scale[i] = diff_f32_to_bf16_bits(0.25)
			h_gate[i] = diff_f32_to_bf16_bits(0.5)
		}
		d_x := diff_alloc_dev(u64(numel * 2))
		d_res := diff_alloc_dev(u64(numel * 2))
		d_shift := diff_alloc_dev(u64(numel * 2))
		d_scale := diff_alloc_dev(u64(numel * 2))
		d_gate := diff_alloc_dev(u64(numel * 2))
		d_out := diff_alloc_dev(u64(numel * 2))
		defer {
			free_device(d_x)
			free_device(d_res)
			free_device(d_shift)
			free_device(d_scale)
			free_device(d_gate)
			free_device(d_out)
		}
		diff_h2d(d_x, h_x.data, u64(numel * 2), stream)
		diff_h2d(d_res, h_res.data, u64(numel * 2), stream)
		diff_h2d(d_shift, h_shift.data, u64(numel * 2), stream)
		diff_h2d(d_scale, h_scale.data, u64(numel * 2), stream)
		diff_h2d(d_gate, h_gate.data, u64(numel * 2), stream)

		assert diff_adaln_modulate_bf16(d_x, d_shift, d_scale, d_out, rows, dim, 1e-5, stream) == 0
		mut h_ada := []u16{len: numel}
		diff_d2h(h_ada.data, d_out, u64(numel * 2), stream)
		diff_assert_all_finite_u16_bf16(h_ada)

		assert diff_gated_residual_bf16(d_res, d_x, d_gate, d_out, rows, dim, stream) == 0
		mut h_gr := []u16{len: numel}
		diff_d2h(h_gr.data, d_out, u64(numel * 2), stream)
		for i in 0 .. numel {
			want := 1.0 + 0.5 * diff_bf16_bits_to_f32(h_x[i])
			got := diff_bf16_bits_to_f32(h_gr[i])
			assert math.abs(f64(got - want)) < 0.05
		}

		// 2. 3D M-RoPE: zero position is identity, non-zero changes values.
		seq_len := 4
		num_heads := 2
		head_dim := 16
		qk_elems := seq_len * num_heads * head_dim
		mut h_qk := []u16{len: qk_elems}
		for i in 0 .. qk_elems {
			h_qk[i] = diff_f32_to_bf16_bits(f32((i % 11) + 1) * 0.1)
		}
		h_pos_zero := []i32{len: seq_len * 3}
		h_pos_nz := [i32(0), 0, 0, 1, 2, 3, 2, 1, 0, 3, 0, 2]
		d_qk := diff_alloc_dev(u64(qk_elems * 2))
		d_pos := diff_alloc_dev(u64(seq_len * 3) * u64(sizeof(i32)))
		defer {
			free_device(d_qk)
			free_device(d_pos)
		}
		diff_h2d(d_qk, h_qk.data, u64(qk_elems * 2), stream)
		diff_h2d(d_pos, h_pos_zero.data, u64(seq_len * 3) * u64(sizeof(i32)), stream)
		assert unsafe {
			diff_mrope_3d_bf16(d_qk, &int(d_pos), seq_len, num_heads, head_dim, 4, 6, 6,
				10000.0, stream)
		} == 0
		mut h_qk_id := []u16{len: qk_elems}
		diff_d2h(h_qk_id.data, d_qk, u64(qk_elems * 2), stream)
		for i in 0 .. qk_elems {
			assert math.abs(f64(diff_bf16_bits_to_f32(h_qk_id[i]) - diff_bf16_bits_to_f32(h_qk[i]))) < 0.02
		}

		diff_h2d(d_qk, h_qk.data, u64(qk_elems * 2), stream)
		diff_h2d(d_pos, h_pos_nz.data, u64(seq_len * 3) * u64(sizeof(i32)), stream)
		assert unsafe {
			diff_mrope_3d_bf16(d_qk, &int(d_pos), seq_len, num_heads, head_dim, 4, 6, 6,
				10000.0, stream)
		} == 0
		mut h_qk_rot := []u16{len: qk_elems}
		diff_d2h(h_qk_rot.data, d_qk, u64(qk_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_qk_rot)
		assert h_qk_rot != h_qk

		// 3. Causal MMDiT SDPA (bidirectional and causal prefix)
		sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
		d_q := diff_alloc_dev(u64(qk_elems * 2))
		d_k := diff_alloc_dev(u64(qk_elems * 2))
		d_v := diff_alloc_dev(u64(qk_elems * 2))
		d_sdpa := diff_alloc_dev(u64(qk_elems * 2))
		defer {
			free_device(d_q)
			free_device(d_k)
			free_device(d_v)
			free_device(d_sdpa)
		}
		mut h_v := []u16{len: qk_elems}
		for i in 0 .. qk_elems {
			h_v[i] = diff_f32_to_bf16_bits(f32(i % 9) * 0.125)
		}
		diff_h2d(d_q, h_qk.data, u64(qk_elems * 2), stream)
		diff_h2d(d_k, h_qk.data, u64(qk_elems * 2), stream)
		diff_h2d(d_v, h_v.data, u64(qk_elems * 2), stream)

		assert diff_causal_mmdit_sdpa_bf16(d_q, d_k, d_v, d_sdpa, seq_len, seq_len, num_heads,
			head_dim, 0, sm_scale, stream) == 0
		mut h_bidir := []u16{len: qk_elems}
		diff_d2h(h_bidir.data, d_sdpa, u64(qk_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_bidir)

		assert diff_causal_mmdit_sdpa_bf16(d_q, d_k, d_v, d_sdpa, seq_len, seq_len, num_heads,
			head_dim, seq_len, sm_scale, stream) == 0
		mut h_causal := []u16{len: qk_elems}
		diff_d2h(h_causal.data, d_sdpa, u64(qk_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_causal)

		// Verify causality: perturbing the last KV token must not alter token 0 output.
		mut h_v_pert := h_v.clone()
		last_base := (seq_len - 1) * num_heads * head_dim
		for i in last_base .. qk_elems {
			h_v_pert[i] = diff_f32_to_bf16_bits(5.0)
		}
		diff_h2d(d_v, h_v_pert.data, u64(qk_elems * 2), stream)
		assert diff_causal_mmdit_sdpa_bf16(d_q, d_k, d_v, d_sdpa, seq_len, seq_len, num_heads,
			head_dim, seq_len, sm_scale, stream) == 0
		mut h_causal_p := []u16{len: qk_elems}
		diff_d2h(h_causal_p.data, d_sdpa, u64(qk_elems * 2), stream)
		for i in 0 .. num_heads * head_dim {
			assert h_causal_p[i] == h_causal[i]
		}
	}
}

fn test_diff_lora_hotswap_nondestructive_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		rows := 4
		in_dim := 16
		out_dim := 16
		rank := 4
		out_elems := rows * out_dim
		x_elems := rows * in_dim
		a_elems := rank * in_dim
		b_elems := out_dim * rank

		mut h_x := []u16{len: x_elems}
		mut h_base := []u16{len: out_elems}
		mut h_a1 := []u16{len: a_elems}
		mut h_b1 := []u16{len: b_elems}
		mut h_a2 := []u16{len: a_elems}
		mut h_b2 := []u16{len: b_elems}
		for i in 0 .. x_elems {
			h_x[i] = diff_f32_to_bf16_bits(f32((i % 7) + 1) * 0.25)
		}
		for i in 0 .. out_elems {
			h_base[i] = diff_f32_to_bf16_bits(f32(i % 13) * 0.1 - 0.5)
		}
		for i in 0 .. a_elems {
			h_a1[i] = diff_f32_to_bf16_bits(0.1)
			h_a2[i] = diff_f32_to_bf16_bits(-0.15)
		}
		for i in 0 .. b_elems {
			h_b1[i] = diff_f32_to_bf16_bits(0.2)
			h_b2[i] = diff_f32_to_bf16_bits(0.35)
		}

		d_x := diff_alloc_dev(u64(x_elems * 2))
		d_base := diff_alloc_dev(u64(out_elems * 2))
		d_work := diff_alloc_dev(u64(out_elems * 2))
		d_a1 := diff_alloc_dev(u64(a_elems * 2))
		d_b1 := diff_alloc_dev(u64(b_elems * 2))
		d_a2 := diff_alloc_dev(u64(a_elems * 2))
		d_b2 := diff_alloc_dev(u64(b_elems * 2))
		d_tmp := diff_alloc_dev(u64(rows * rank * 4))
		defer {
			free_device(d_x)
			free_device(d_base)
			free_device(d_work)
			free_device(d_a1)
			free_device(d_b1)
			free_device(d_a2)
			free_device(d_b2)
			free_device(d_tmp)
		}

		diff_h2d(d_x, h_x.data, u64(x_elems * 2), stream)
		diff_h2d(d_base, h_base.data, u64(out_elems * 2), stream)
		diff_h2d(d_a1, h_a1.data, u64(a_elems * 2), stream)
		diff_h2d(d_b1, h_b1.data, u64(b_elems * 2), stream)
		diff_h2d(d_a2, h_a2.data, u64(a_elems * 2), stream)
		diff_h2d(d_b2, h_b2.data, u64(b_elems * 2), stream)

		// Apply LoRA A on a copy of baseline.
		assert memcpy_async(d_work, d_base, u64(out_elems * 2), cuda_memcpy_device_to_device,
			stream) == 0
		assert unsafe {
			diff_lora_apply_bf16(d_x, d_work, d_a1, d_b1, &f32(d_tmp), rows, in_dim,
				out_dim, rank, 0.5, stream)
		} == 0
		mut h_out_a := []u16{len: out_elems}
		diff_d2h(h_out_a.data, d_work, u64(out_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_out_a)
		assert h_out_a != h_base

		// Restore baseline copy, apply LoRA B.
		assert memcpy_async(d_work, d_base, u64(out_elems * 2), cuda_memcpy_device_to_device,
			stream) == 0
		assert unsafe {
			diff_lora_apply_bf16(d_x, d_work, d_a2, d_b2, &f32(d_tmp), rows, in_dim,
				out_dim, rank, 0.5, stream)
		} == 0
		mut h_out_b := []u16{len: out_elems}
		diff_d2h(h_out_b.data, d_work, u64(out_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_out_b)
		assert h_out_b != h_base
		assert h_out_b != h_out_a

		// Restore baseline copy with no LoRA -> exact bit-for-bit equality with original baseline.
		assert memcpy_async(d_work, d_base, u64(out_elems * 2), cuda_memcpy_device_to_device,
			stream) == 0
		mut h_restored := []u16{len: out_elems}
		diff_d2h(h_restored.data, d_work, u64(out_elems * 2), stream)
		assert h_restored == h_base
	}
}

fn test_diff_sampler_ops_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		n := 64
		mut h_uncond := []f32{len: n}
		mut h_cond := []f32{len: n}
		mut h_prev := []f32{len: n}
		for i in 0 .. n {
			h_uncond[i] = f32(i) * 0.05 - 1.0
			h_cond[i] = f32(i) * 0.1 - 0.5
			h_prev[i] = f32(n - i) * 0.02
		}
		bytes := u64(n * 4)
		d_uncond := diff_alloc_dev(bytes)
		d_cond := diff_alloc_dev(bytes)
		d_prev := diff_alloc_dev(bytes)
		d_out := diff_alloc_dev(bytes)
		defer {
			free_device(d_uncond)
			free_device(d_cond)
			free_device(d_prev)
			free_device(d_out)
		}
		diff_h2d(d_uncond, h_uncond.data, bytes, stream)
		diff_h2d(d_cond, h_cond.data, bytes, stream)
		diff_h2d(d_prev, h_prev.data, bytes, stream)

		// CFG combine with rescale_phi = 0.0
		gs := f32(3.5)
		assert unsafe {
			diff_cfg_combine_f32(&f32(d_uncond), &f32(d_cond), &f32(d_out), i64(n), gs,
				0.0, stream)
		} == 0
		mut h_out := []f32{len: n}
		diff_d2h(h_out.data, d_out, bytes, stream)
		for i in 0 .. n {
			want := h_uncond[i] + gs * (h_cond[i] - h_uncond[i])
			assert math.abs(f64(h_out[i] - want)) < 1e-4
		}

		// CFG combine with rescale_phi > 0.0
		assert unsafe {
			diff_cfg_combine_f32(&f32(d_uncond), &f32(d_cond), &f32(d_out), i64(n), gs,
				0.7, stream)
		} == 0
		mut h_cfg_rs := []f32{len: n}
		diff_d2h(h_cfg_rs.data, d_out, bytes, stream)
		for i in 0 .. n {
			assert !math.is_nan(f64(h_cfg_rs[i])) && !math.is_inf(f64(h_cfg_rs[i]), 0)
		}

		// Flow Euler step: out = x + dt * pred
		dt := f32(-0.25)
		assert unsafe {
			diff_flow_euler_step_f32(&f32(d_uncond), &f32(d_cond), &f32(d_out), i64(n),
				dt, stream)
		} == 0
		diff_d2h(h_out.data, d_out, bytes, stream)
		for i in 0 .. n {
			want := h_uncond[i] + dt * h_cond[i]
			assert math.abs(f64(h_out[i] - want)) < 1e-5
		}

		// DPM++ 2M step: out = c_x * x + c_cur * d_cur + c_prev * d_prev
		c_x := f32(0.9)
		c_cur := f32(-0.15)
		c_prev := f32(0.05)
		assert unsafe {
			diff_dpmpp_2m_step_f32(&f32(d_uncond), &f32(d_cond), &f32(d_prev), &f32(d_out),
				i64(n), c_x, c_cur, c_prev, stream)
		} == 0
		diff_d2h(h_out.data, d_out, bytes, stream)
		for i in 0 .. n {
			want := c_x * h_uncond[i] + c_cur * h_cond[i] + c_prev * h_prev[i]
			assert math.abs(f64(h_out[i] - want)) < 1e-5
		}
	}
}

fn test_diff_preproc_ops_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		h := 16
		w := 16
		bytes := u64(h * w * 3)
		scratch_bytes := u64(h * w * 3 * 4)
		h_in := diff_make_step_rgb_host(h, w)

		d_in := diff_alloc_dev(bytes)
		d_out := diff_alloc_dev(bytes)
		d_scratch := diff_alloc_dev(scratch_bytes)
		defer {
			free_device(d_in)
			free_device(d_out)
			free_device(d_scratch)
		}
		diff_h2d(d_in, h_in.data, bytes, stream)

		mut h_out := []u8{len: h * w * 3}

		// Canny
		assert unsafe {
			diff_preproc_canny_u8(&u8(d_in), &u8(d_out), &f32(d_scratch), h, w, 0.1, 0.3,
				stream)
		} == 0
		diff_d2h(h_out.data, d_out, bytes, stream)
		mut canny_edges := 0
		for i in 0 .. h * w {
			if h_out[i * 3] > 0 {
				canny_edges++
			}
		}
		assert canny_edges > 0

		// Scribble (normal and inverted) on step edge: flat interior vs edge boundary.
		assert unsafe {
			diff_preproc_scribble_u8(&u8(d_in), &u8(d_out), h, w, 0, 1, 128, stream)
		} == 0
		diff_d2h(h_out.data, d_out, bytes, stream)
		assert h_out[(8 * w + 1) * 3] == 0
		assert h_out[(8 * w + w / 2) * 3] == 255
		assert unsafe {
			diff_preproc_scribble_u8(&u8(d_in), &u8(d_out), h, w, 1, 1, 128, stream)
		} == 0
		diff_d2h(h_out.data, d_out, bytes, stream)
		assert h_out[(8 * w + 1) * 3] == 255
		assert h_out[(8 * w + w / 2) * 3] == 0

		// Softedge (mode 0 = Scharr mag) and lineart (mode 1 = DoG) both respond to step edges.
		assert unsafe {
			diff_preproc_softedge_u8(&u8(d_in), &u8(d_out), h, w, 2.0, 0, stream)
		} == 0
		mut h_se := []u8{len: h * w * 3}
		diff_d2h(h_se.data, d_out, bytes, stream)
		assert h_se[(8 * w + w / 2) * 3] > h_se[(8 * w + 1) * 3]

		assert unsafe {
			diff_preproc_softedge_u8(&u8(d_in), &u8(d_out), h, w, 2.0, 1, stream)
		} == 0
		mut h_la := []u8{len: h * w * 3}
		diff_d2h(h_la.data, d_out, bytes, stream)
		assert h_la[(8 * w + w / 2) * 3] > h_la[(8 * w + 1) * 3]

		// Tile
		assert unsafe {
			diff_preproc_tile_u8(&u8(d_in), &u8(d_out), h, w, 1, stream)
		} == 0
		diff_d2h(h_out.data, d_out, bytes, stream)
		mid := h_out[(8 * w + w / 2) * 3]
		assert mid > 0 && mid < 255
	}
}

fn test_diff_new_ops_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		assert is_cuda_enabled()
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer {
			stream_destroy(stream)
		}

		// 1. Channel-wise RMSNorm 2D + gamma + optional SiLU.
		n := 1
		c := 4
		hw := 16
		rn_elems := n * c * hw
		mut h_x := []u16{len: rn_elems}
		for i in 0 .. rn_elems {
			h_x[i] = diff_f32_to_bf16_bits(f32((i % 7) - 3) * 0.5)
		}
		h_gamma := []u16{len: c, init: diff_f32_to_bf16_bits(1.25)}
		d_x := diff_alloc_dev(u64(rn_elems * 2))
		d_g := diff_alloc_dev(u64(c * 2))
		d_o := diff_alloc_dev(u64(rn_elems * 2))
		defer {
			free_device(d_x)
			free_device(d_g)
			free_device(d_o)
		}
		diff_h2d(d_x, h_x.data, u64(rn_elems * 2), stream)
		diff_h2d(d_g, h_gamma.data, u64(c * 2), stream)
		assert diff_rmsnorm_2d_gamma_bf16(d_x, d_g, d_o, n, c, hw, -1e-5, 0, stream) != 0
		assert diff_rmsnorm_2d_gamma_bf16(d_x, d_g, d_o, n, c, hw, 1e-5, 0, stream) == 0
		mut h_rn := []u16{len: rn_elems}
		diff_d2h(h_rn.data, d_o, u64(rn_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_rn)
		assert diff_rmsnorm_2d_gamma_bf16(d_x, d_g, d_o, n, c, hw, 1e-5, 1, stream) == 0
		mut h_rns := []u16{len: rn_elems}
		diff_d2h(h_rns.data, d_o, u64(rn_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_rns)
		assert h_rns != h_rn

		// 2. 4D M-RoPE ([4, 4, 4, 4]): zero position is identity, non-zero rotates.
		seq_len := 4
		num_heads := 2
		head_dim := 16
		qk_elems := seq_len * num_heads * head_dim
		mut h_qk := []u16{len: qk_elems}
		for i in 0 .. qk_elems {
			h_qk[i] = diff_f32_to_bf16_bits(f32((i % 11) + 1) * 0.1)
		}
		h_pos0 := []i32{len: seq_len * 4}
		h_pos_nz := [i32(0), 0, 0, 0, 1, 2, 3, 1, 2, 1, 0, 3, 0, 3, 2, 1]
		d_qk := diff_alloc_dev(u64(qk_elems * 2))
		d_pos := diff_alloc_dev(u64(seq_len * 4) * u64(sizeof(i32)))
		defer {
			free_device(d_qk)
			free_device(d_pos)
		}
		diff_h2d(d_qk, h_qk.data, u64(qk_elems * 2), stream)
		diff_h2d(d_pos, h_pos0.data, u64(seq_len * 4) * u64(sizeof(i32)), stream)
		assert unsafe {
			diff_mrope_4d_bf16(d_qk, &int(d_pos), seq_len, num_heads, head_dim, 3, 5, 4,
				4, 10000.0, stream)
		} != 0
		assert unsafe {
			diff_mrope_4d_bf16(d_qk, &int(d_pos), seq_len, num_heads, head_dim, 4, 4, 4,
				4, 10000.0, stream)
		} == 0
		mut h_qk_id := []u16{len: qk_elems}
		diff_d2h(h_qk_id.data, d_qk, u64(qk_elems * 2), stream)
		for i in 0 .. qk_elems {
			assert math.abs(f64(diff_bf16_bits_to_f32(h_qk_id[i]) - diff_bf16_bits_to_f32(h_qk[i]))) < 0.02
		}
		diff_h2d(d_qk, h_qk.data, u64(qk_elems * 2), stream)
		diff_h2d(d_pos, h_pos_nz.data, u64(seq_len * 4) * u64(sizeof(i32)), stream)
		assert unsafe {
			diff_mrope_4d_bf16(d_qk, &int(d_pos), seq_len, num_heads, head_dim, 4, 4, 4,
				4, 10000.0, stream)
		} == 0
		mut h_qk_rot := []u16{len: qk_elems}
		diff_d2h(h_qk_rot.data, d_qk, u64(qk_elems * 2), stream)
		diff_assert_all_finite_u16_bf16(h_qk_rot)
		assert h_qk_rot != h_qk

		// 3. BF16 <-> FP16 cast roundtrip on exact dyadic values + invalid dir check.
		cn := 19
		mut h_src := []u16{len: cn}
		for i in 0 .. cn {
			h_src[i] = diff_f32_to_bf16_bits(f32(i - 9) * 0.5)
		}
		d_src := diff_alloc_dev(u64(cn * 2))
		d_mid := diff_alloc_dev(u64(cn * 2))
		d_dst := diff_alloc_dev(u64(cn * 2))
		defer {
			free_device(d_src)
			free_device(d_mid)
			free_device(d_dst)
		}
		diff_h2d(d_src, h_src.data, u64(cn * 2), stream)
		assert diff_cast_bf16_f16(d_src, d_mid, i64(cn), 2, stream) != 0
		assert diff_cast_bf16_f16(d_src, d_mid, i64(cn), 0, stream) == 0
		assert diff_cast_bf16_f16(d_mid, d_dst, i64(cn), 1, stream) == 0
		mut h_rt := []u16{len: cn}
		diff_d2h(h_rt.data, d_dst, u64(cn * 2), stream)
		assert h_rt == h_src
	}
}

fn test_diff_extended_graph_and_interleaved_mrope_gpu() {
	$if !cuda ? {
		assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v: compile with -d cuda'
	}
	$if cuda ? {
		stream := stream_create_non_blocking()
		assert stream != unsafe { nil }
		defer { stream_destroy(stream) }

		// 1. diff_rmsnorm_bf16 (with and without residual)
		rows := 2
		dim := 4
		n := rows * dim
		h_x := [diff_f32_to_bf16_bits(1.0), diff_f32_to_bf16_bits(2.0), diff_f32_to_bf16_bits(3.0), diff_f32_to_bf16_bits(4.0),
			diff_f32_to_bf16_bits(-1.0), diff_f32_to_bf16_bits(0.5), diff_f32_to_bf16_bits(1.5), diff_f32_to_bf16_bits(-2.0)]
		h_w := [diff_f32_to_bf16_bits(1.0), diff_f32_to_bf16_bits(1.0), diff_f32_to_bf16_bits(1.0), diff_f32_to_bf16_bits(1.0)]
		d_x := diff_alloc_dev(u64(n * 2))
		d_w := diff_alloc_dev(u64(dim * 2))
		d_out := diff_alloc_dev(u64(n * 2))
		d_res := diff_alloc_dev(u64(n * 2))
		defer {
			free_device(d_x)
			free_device(d_w)
			free_device(d_out)
			free_device(d_res)
		}
		diff_h2d(d_x, h_x.data, u64(n * 2), stream)
		diff_h2d(d_w, h_w.data, u64(dim * 2), stream)
		assert diff_rmsnorm_bf16(d_x, d_w, unsafe { nil }, unsafe { nil }, d_out, rows, dim, 1e-6, 0, stream) == 0
		mut h_out := []u16{len: n}
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		diff_assert_all_finite_u16_bf16(h_out)
		rms0 := math.sqrt((1.0 + 4.0 + 9.0 + 16.0) / 4.0 + 1e-6)
		assert math.abs(f64(diff_bf16_bits_to_f32(h_out[0])) - 1.0 / rms0) < 0.02

		// 2. diff_rmsnorm_per_head_bf16
		diff_h2d(d_res, h_x.data, u64(n * 2), stream)
		assert diff_rmsnorm_per_head_bf16(d_res, d_w, rows, 1, dim, 1e-6, stream) == 0
		diff_d2h(h_out.data, d_res, u64(n * 2), stream)
		assert math.abs(f64(diff_bf16_bits_to_f32(h_out[3])) - 4.0 / rms0) < 0.02

		// 3. diff_layernorm_bf16
		h_beta := [u16(0), 0, 0, 0]
		d_beta := diff_alloc_dev(u64(dim * 2))
		defer { free_device(d_beta) }
		diff_h2d(d_beta, h_beta.data, u64(dim * 2), stream)
		assert diff_layernorm_bf16(d_x, d_w, d_beta, d_out, rows, dim, 1e-5, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		diff_assert_all_finite_u16_bf16(h_out)
		mut row_mean := 0.0
		for j in 0 .. dim {
			row_mean += f64(diff_bf16_bits_to_f32(h_out[j]))
		}
		assert math.abs(row_mean) < 0.05

		// 4. diff_swiglu_bf16
		assert diff_swiglu_bf16(d_x, d_x, d_out, rows, dim, 0, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		want_sw0 := (1.0 / (1.0 + math.exp(-1.0))) * 1.0
		assert math.abs(f64(diff_bf16_bits_to_f32(h_out[0])) - want_sw0) < 0.02

		// 5. diff_act_bf16 (SiLU)
		assert diff_act_bf16(d_x, d_out, i64(n), 0, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		assert math.abs(f64(diff_bf16_bits_to_f32(h_out[0])) - want_sw0) < 0.02

		// 6. diff_add_bias_bf16 (broadcast b)
		assert diff_add_bias_bf16(d_x, d_w, d_out, rows, dim, 1, 2.0, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		assert math.abs(f64(diff_bf16_bits_to_f32(h_out[0])) - 3.0) < 0.02

		// 7. diff_sinusoidal_embed_bf16 (flip_sin_to_cos=0 -> [sin, cos])
		assert diff_sinusoidal_embed_bf16(0.5, d_out, dim, 10000.0, 1.0, 0, stream) == 0
		mut h_emb := []u16{len: dim}
		diff_d2h(h_emb.data, d_out, u64(dim * 2), stream)
		diff_assert_all_finite_u16_bf16(h_emb)
		assert math.abs(f64(diff_bf16_bits_to_f32(h_emb[0])) - math.sin(0.5)) < 0.02

		// 8. diff_embed_lookup_bf16
		h_ids := [i32(1), i32(0)]
		d_ids := diff_alloc_dev(u64(h_ids.len) * u64(sizeof(i32)))
		defer { free_device(d_ids) }
		diff_h2d(d_ids, h_ids.data, u64(h_ids.len) * u64(sizeof(i32)), stream)
		assert unsafe { diff_embed_lookup_bf16(&int(d_ids), d_x, d_out, 2, dim, 2, stream) } == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		assert h_out[0] == h_x[4] && h_out[4] == h_x[0]

		// 9. diff_cast_bf16_f32 round-trip
		d_f32 := diff_alloc_dev(u64(n * 4))
		defer { free_device(d_f32) }
		assert diff_cast_bf16_f32(d_x, d_f32, i64(n), 0, stream) == 0
		assert diff_cast_bf16_f32(d_f32, d_out, i64(n), 1, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		assert h_out == h_x

		// 10. diff_linear_bf16 (identity-like 4x4 weight = diag(1))
		mut h_eye := []u16{len: dim * dim}
		for i in 0 .. dim {
			h_eye[i * dim + i] = diff_f32_to_bf16_bits(1.0)
		}
		d_eye := diff_alloc_dev(u64(dim * dim * 2))
		defer { free_device(d_eye) }
		diff_h2d(d_eye, h_eye.data, u64(dim * dim * 2), stream)
		assert diff_linear_bf16(d_x, d_eye, unsafe { nil }, d_out, rows, dim, dim, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		for i in 0 .. n {
			assert math.abs(f64(diff_bf16_bits_to_f32(h_out[i]) - diff_bf16_bits_to_f32(h_x[i]))) < 0.02
		}

		// 11. diff_gqa_sdpa_bf16 (2 Q heads, 1 KV head, head_dim=4)
		assert diff_gqa_sdpa_bf16(d_x, d_x, d_x, d_out, rows, rows, 1, 1, dim, 0, 0.5, stream) == 0
		diff_d2h(h_out.data, d_out, u64(n * 2), stream)
		diff_assert_all_finite_u16_bf16(h_out)

		// 12. diff_mrope_3d_interleaved_bf16 & diff_mrope_4d_interleaved_bf16 vs reference
		seq_r := 2
		hd_r := 8
		rn := seq_r * hd_r
		mut h_qr := []u16{len: rn}
		for i in 0 .. rn {
			h_qr[i] = diff_f32_to_bf16_bits(f32(i + 1) * 0.25)
		}
		d_qr := diff_alloc_dev(u64(rn * 2))
		d_p3 := diff_alloc_dev(u64(seq_r * 3) * u64(sizeof(i32)))
		d_p4 := diff_alloc_dev(u64(seq_r * 4) * u64(sizeof(i32)))
		defer {
			free_device(d_qr)
			free_device(d_p3)
			free_device(d_p4)
		}
		hp3 := [i32(0), 0, 0, 1, 2, 3]
		hp4 := [i32(0), 0, 0, 0, 1, 2, 3, 1]
		diff_h2d(d_p3, hp3.data, u64(hp3.len) * u64(sizeof(i32)), stream)
		diff_h2d(d_p4, hp4.data, u64(hp4.len) * u64(sizeof(i32)), stream)

		diff_h2d(d_qr, h_qr.data, u64(rn * 2), stream)
		assert unsafe { diff_mrope_3d_interleaved_bf16(d_qr, &int(d_p3), seq_r, 1, hd_r, 2, 2, 4, 10000.0, stream) } == 0
		mut h_r3 := []u16{len: rn}
		diff_d2h(h_r3.data, d_qr, u64(rn * 2), stream)
		diff_assert_all_finite_u16_bf16(h_r3)
		// Token 0 (pos=0,0,0) unchanged; token 1 rotated at interleaved pair (0,1) by angle=1.0
		assert math.abs(f64(diff_bf16_bits_to_f32(h_r3[0]) - diff_bf16_bits_to_f32(h_qr[0]))) < 0.02
		x0 := f64(diff_bf16_bits_to_f32(h_qr[8]))
		x1 := f64(diff_bf16_bits_to_f32(h_qr[9]))
		assert math.abs(f64(diff_bf16_bits_to_f32(h_r3[8])) - (x0 * math.cos(1.0) - x1 * math.sin(1.0))) < 0.03
		assert math.abs(f64(diff_bf16_bits_to_f32(h_r3[9])) - (x0 * math.sin(1.0) + x1 * math.cos(1.0))) < 0.03

		diff_h2d(d_qr, h_qr.data, u64(rn * 2), stream)
		assert unsafe { diff_mrope_4d_interleaved_bf16(d_qr, &int(d_p4), seq_r, 1, hd_r, 2, 2, 2, 2, 10000.0, stream) } == 0
		mut h_r4 := []u16{len: rn}
		diff_d2h(h_r4.data, d_qr, u64(rn * 2), stream)
		diff_assert_all_finite_u16_bf16(h_r4)
		assert math.abs(f64(diff_bf16_bits_to_f32(h_r4[8])) - (x0 * math.cos(1.0) - x1 * math.sin(1.0))) < 0.03
		assert math.abs(f64(diff_bf16_bits_to_f32(h_r4[9])) - (x0 * math.sin(1.0) + x1 * math.cos(1.0))) < 0.03
	}
}
