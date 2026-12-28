// Qwen4 GDN v2 decode parity/determinism, L1 coherency, PDL pipeline,
// and full 13-kernel cross-path parity GPU verification.
module cuda

import math

// Qwen4 Gated DeltaNet (GDN) GPU Verification Suite.
//
// Scope:
//   Gated DeltaNet v2 state-recurrence decode kernels, fused RMSNorm/Hadamard
//   epilogues, checkpointed multi-token state updates, deltalog step updates,
//   in-place QK convolution, PDL pipelines, and cross-path parity across all
//   13 GDN kernels.
//
// Covered FFI ops:
//   gdn_step_v2_f16state*, gdn_deltalog_step_f16state*,
//   gdn_gated_rmsnorm_suh_had_v2_f16, gdn_qk_conv_*, gdn_prefill*,
//   gdn_unwrite*, gdn_suffix_replay*, gdn_staged*.
//
// Invariants:
//   - Law 33 NaN/sentinel pre-poisoning and OOB canary checks on outputs.
//   - Independent CPU FP32 reference and/or cross-path parity bounds.
//   - CUDA Graph replay determinism and L1 coherency on mutated inputs.

// --- Shared helpers (ffi_waves40_94_parity_gpu_test.v) ---

fn q4gdn_w95_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4gdn_w95_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

fn q4gdn_w95_rand_f32(mut seed []u64, scale f32) f32 {
	seed[0] = seed[0] * u64(6364136223846793005) + u64(1442695040888963407)
	u := f32((seed[0] >> 40) & 0xffffff) / f32(0x1000000)
	return (u * 2.0 - 1.0) * scale
}

// =============================================================================
// GDN parity proofs (from ffi_waves40_94_parity_gpu_test.v)
// =============================================================================

fn test_gdn_v2_decode_vt128_fused_norm_had_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	bsz := 8
	seqlen := 1
	k_heads := 16
	v_heads := 32
	head_dim := 128
	q_dim := k_heads * head_dim
	k_dim := k_heads * head_dim
	v_dim := v_heads * head_dim
	qkv_width := q_dim + k_dim + v_dim
	slots := 8
	num_layers := 1
	norm_eps := f32(1e-6)
	canary_n := 64
	canary_h := q4gdn_w95_f32_to_f16(f32(13.5))

	mut seed := [u64(0x97979797DEADBEEF)]
	mut h_qkv := []u16{len: bsz * qkv_width}
	for i in 0 .. h_qkv.len {
		h_qkv[i] = q4gdn_w95_f32_to_f16(q4gdn_w95_rand_f32(mut seed, 0.3))
	}
	mut h_conv_w := []u16{len: qkv_width * 4}
	for i in 0 .. h_conv_w.len {
		h_conv_w[i] = q4gdn_w95_f32_to_f16(q4gdn_w95_rand_f32(mut seed, 0.25))
	}
	mut h_a := []u16{len: bsz * v_heads}
	mut h_b := []u16{len: bsz * v_heads}
	for i in 0 .. bsz * v_heads {
		h_a[i] = q4gdn_w95_f32_to_f16(q4gdn_w95_rand_f32(mut seed, 0.5))
		h_b[i] = q4gdn_w95_f32_to_f16(q4gdn_w95_rand_f32(mut seed, 0.5))
	}
	mut h_a_log := []f32{len: v_heads}
	mut h_dt_bias := []f32{len: v_heads}
	for i in 0 .. v_heads {
		h_a_log[i] = q4gdn_w95_rand_f32(mut seed, 0.2)
		h_dt_bias[i] = q4gdn_w95_rand_f32(mut seed, 0.2)
	}
	mut h_z := []u16{len: bsz * v_dim}
	for i in 0 .. h_z.len {
		h_z[i] = q4gdn_w95_f32_to_f16(q4gdn_w95_rand_f32(mut seed, 0.5))
	}
	mut h_norm_w := []u16{len: head_dim}
	for i in 0 .. head_dim {
		h_norm_w[i] = q4gdn_w95_f32_to_f16(f32(1.0) + q4gdn_w95_rand_f32(mut seed, 0.1))
	}
	mut h_suh := []u16{len: v_dim}
	for i in 0 .. v_dim {
		h_suh[i] = if (i & 1) == 0 { q4gdn_w95_f32_to_f16(1.0) } else { q4gdn_w95_f32_to_f16(-1.0) }
	}
	h_slots := [i32(0), 1, 2, 3, 4, 5, 6, 7]

	conv_st_bytes := u64(slots * num_layers * qkv_width * 4) * 2
	ssm_st_bytes := u64(slots * num_layers * v_heads * head_dim * head_dim) * 2
	out_elems := bsz * v_dim

	d_qkv := malloc_device(u64(h_qkv.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_conv_st := malloc_device(conv_st_bytes) or {
		assert false, '${err}'
		return
	}
	d_ssm_st := malloc_device(ssm_st_bytes) or {
		assert false, '${err}'
		return
	}
	d_a := malloc_device(u64(h_a.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_b := malloc_device(u64(h_b.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_a_log := malloc_device(u64(h_a_log.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_dt_bias := malloc_device(u64(h_dt_bias.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_slots := malloc_device(u64(h_slots.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_z := malloc_device(u64(h_z.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_suh := malloc_device(u64(h_suh.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_out_y := malloc_device(u64(out_elems) * 2) or {
		assert false, '${err}'
		return
	}
	d_out_had := malloc_device(u64(out_elems + canary_n) * 2) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_qkv)
		free_device(d_conv_w)
		free_device(d_conv_st)
		free_device(d_ssm_st)
		free_device(d_a)
		free_device(d_b)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_slots)
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out_y)
		free_device(d_out_had)
	}

	assert memcpy_sync(d_qkv, h_qkv.data, u64(h_qkv.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a, h_a.data, u64(h_a.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_b, h_b.data, u64(h_b.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a_log, h_a_log.data, u64(h_a_log.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt_bias, h_dt_bias.data, u64(h_dt_bias.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_slots, h_slots.data, u64(h_slots.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device) == 0

	mut h_init_had := []u16{len: out_elems + canary_n}
	for c in 0 .. canary_n {
		h_init_had[out_elems + c] = canary_h
	}
	mut first_had := []u16{len: out_elems + canary_n}
	mut cur_had := []u16{len: out_elems + canary_n}
	mut h_out_y := []u16{len: out_elems}

	for iter in 0 .. 5 {
		assert memset_async(d_conv_st, 0, conv_st_bytes, stream) == 0
		assert memset_async(d_ssm_st, 0, ssm_st_bytes, stream) == 0
		assert memcpy_sync(d_out_had, h_init_had.data, u64(h_init_had.len) * 2, cuda_memcpy_host_to_device) == 0
		out_y_arg := if iter == 0 { d_out_y } else { unsafe { nil } }
		rc := gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, unsafe { nil }, d_conv_st,
			d_ssm_st, unsafe { nil }, unsafe { nil }, d_a, d_b, d_a_log, d_dt_bias,
			unsafe { &i32(d_slots) }, out_y_arg, d_z, d_norm_w, d_suh, d_out_had, norm_eps, 0,
			i32(bsz), i32(seqlen), i32(k_heads), i32(head_dim), i32(v_heads), i32(head_dim),
			i32(num_layers), i32(slots), 2, 0, 0, stream)
		assert rc == 0, 'gdn_step_v2_f16state_fused_norm_had failed iter=${iter}: rc=${rc}'
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(cur_had.data, d_out_had, u64(cur_had.len) * 2, cuda_memcpy_device_to_host) == 0
		for c in 0 .. canary_n {
			assert cur_had[out_elems + c] == canary_h, 'gdn_v2_decode canary corrupted at ${c}'
		}
		if iter == 0 {
			first_had = cur_had.clone()
			assert memcpy_sync(h_out_y.data, d_out_y, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
			// Verify CPU FP32 RMSNorm + SiLU + FWHT-128 on h_out_y matches cur_had
			had_scale := 1.0 / math.sqrt(128.0)
			mut max_err := f64(0.0)
			for b in 0 .. bsz {
				for h in 0 .. v_heads {
					base := b * v_dim + h * head_dim
					mut sq := f64(0.0)
					mut v := []f64{len: 128}
					for d in 0 .. 128 {
						yv := f64(q4gdn_w95_f16_to_f32(h_out_y[base + d]))
						sq += yv * yv
					}
					inv_rms := 1.0 / math.sqrt(sq / 128.0 + f64(norm_eps))
					for d in 0 .. 128 {
						yv := f64(q4gdn_w95_f16_to_f32(h_out_y[base + d]))
						zv := f64(q4gdn_w95_f16_to_f32(h_z[base + d]))
						wv := f64(q4gdn_w95_f16_to_f32(h_norm_w[d]))
						sv := f64(q4gdn_w95_f16_to_f32(h_suh[h * 128 + d]))
						silu := zv / (1.0 + math.exp(-zv))
						v[d] = (yv * inv_rms) * ((wv * sv) * silu)
					}
					// In-place FWHT-128
					mut step := 1
					for step < 128 {
						mut i := 0
						for i < 128 {
							for j in 0 .. step {
								a0 := v[i + j]
								b0 := v[i + j + step]
								v[i + j] = a0 + b0
								v[i + j + step] = a0 - b0
							}
							i += step * 2
						}
						step *= 2
					}
					for d in 0 .. 128 {
						ref := v[d] * had_scale
						got := f64(q4gdn_w95_f16_to_f32(cur_had[base + d]))
						err := math.abs(got - ref)
						if err > max_err {
							max_err = err
						}
					}
				}
			}
			assert max_err < 5e-3, 'gdn_v2_decode V_TILE=128 fused_norm_had parity failed: max_err=${max_err}'
		} else {
			for i in 0 .. out_elems {
				assert cur_had[i] == first_had[i], 'gdn_v2_decode V_TILE=128 non-deterministic at iter=${iter} idx=${i}'
			}
		}
	}
}

// Wave 124: Mandatory GPU parity & 10x bit-exact determinism proof for
// gdn_step_v2_f16state_fused_norm_had V_TILE=64 path at bsz=8 (512 CTAs).

fn test_gpu_gdn_v2_decode_v64_rows8_parity_and_determinism() {
	bsz := 8
	num_k_heads := 16
	head_k_dim := 128
	num_v_heads := 32
	head_v_dim := 128
	group_factor := num_v_heads / num_k_heads
	width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	v_dim := num_v_heads * head_v_dim
	conv_k := 4
	slots := bsz

	mut h_qkv := []u16{len: bsz * width}
	for i in 0 .. h_qkv.len {
		h_qkv[i] = q4gdn_w95_f32_to_f16(f32(((i * 19 + 7) % 29) - 14) * f32(0.03))
	}
	mut h_conv_w := []u16{len: width * conv_k}
	for i in 0 .. h_conv_w.len {
		h_conv_w[i] = q4gdn_w95_f32_to_f16(f32(((i * 13 + 3) % 17) - 8) * f32(0.02))
	}
	mut h_conv_b := []u16{len: width}
	for i in 0 .. h_conv_b.len {
		h_conv_b[i] = q4gdn_w95_f32_to_f16(f32(((i * 5 + 1) % 11) - 5) * f32(0.01))
	}
	mut h_a := []u16{len: bsz * num_v_heads}
	mut h_b := []u16{len: bsz * num_v_heads}
	for i in 0 .. h_a.len {
		h_a[i] = q4gdn_w95_f32_to_f16(f32(((i * 7 + 2) % 13) - 6) * f32(0.05))
		h_b[i] = q4gdn_w95_f32_to_f16(f32(((i * 11 + 5) % 15) - 7) * f32(0.05))
	}
	mut h_alog := []f32{len: num_v_heads}
	mut h_dt := []f32{len: num_v_heads}
	for i in 0 .. num_v_heads {
		h_alog[i] = f32(-1.5) + f32(i) * f32(0.02)
		h_dt[i] = f32(0.1) + f32(i % 5) * f32(0.05)
	}
	mut h_z := []u16{len: bsz * v_dim}
	for i in 0 .. h_z.len {
		h_z[i] = q4gdn_w95_f32_to_f16(f32(((i * 23 + 11) % 31) - 15) * f32(0.04))
	}
	mut h_norm_w := []u16{len: head_v_dim}
	for i in 0 .. head_v_dim {
		h_norm_w[i] = q4gdn_w95_f32_to_f16(f32(1.0) + f32((i % 7) - 3) * f32(0.03))
	}
	mut h_suh := []u16{len: v_dim}
	for i in 0 .. v_dim {
		h_suh[i] = if (i & 1) == 0 {
			q4gdn_w95_f32_to_f16(f32(1.0))
		} else {
			q4gdn_w95_f32_to_f16(f32(-1.0))
		}
	}
	mut h_conv_init := []u16{len: slots * width * conv_k}
	for i in 0 .. h_conv_init.len {
		h_conv_init[i] = q4gdn_w95_f32_to_f16(f32(((i * 17 + 3) % 23) - 11) * f32(0.015))
	}
	ssm_elems := slots * num_v_heads * head_k_dim * head_v_dim
	mut h_ssm_init := []u16{len: ssm_elems}
	for i in 0 .. h_ssm_init.len {
		h_ssm_init[i] = q4gdn_w95_f32_to_f16(f32(((i * 29 + 1) % 19) - 9) * f32(0.005))
	}
	mut h_slots := []i32{len: bsz}
	for i in 0 .. bsz {
		h_slots[i] = i32(i)
	}

	d_qkv := malloc_device(u64(h_qkv.len) * 2) or { panic(err) }
	d_cw := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
	d_cb := malloc_device(u64(h_conv_b.len) * 2) or { panic(err) }
	d_a := malloc_device(u64(h_a.len) * 2) or { panic(err) }
	d_b := malloc_device(u64(h_b.len) * 2) or { panic(err) }
	d_alog := malloc_device(u64(h_alog.len) * 4) or { panic(err) }
	d_dt := malloc_device(u64(h_dt.len) * 4) or { panic(err) }
	d_z := malloc_device(u64(h_z.len) * 2) or { panic(err) }
	d_nw := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_conv := malloc_device(u64(h_conv_init.len) * 2) or { panic(err) }
	d_ssm := malloc_device(u64(h_ssm_init.len) * 2) or { panic(err) }
	d_slots := malloc_device(u64(bsz) * 4) or { panic(err) }
	d_y_scr := malloc_device(u64(bsz * v_dim) * 2) or { panic(err) }
	d_out := malloc_device(u64(bsz * v_dim) * 2) or { panic(err) }
	defer {
		free_device(d_qkv)
		free_device(d_cw)
		free_device(d_cb)
		free_device(d_a)
		free_device(d_b)
		free_device(d_alog)
		free_device(d_dt)
		free_device(d_z)
		free_device(d_nw)
		free_device(d_suh)
		free_device(d_conv)
		free_device(d_ssm)
		free_device(d_slots)
		free_device(d_y_scr)
		free_device(d_out)
	}
	assert memcpy_sync(d_qkv, h_qkv.data, u64(h_qkv.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cb, h_conv_b.data, u64(h_conv_b.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a, h_a.data, u64(h_a.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_b, h_b.data, u64(h_b.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_alog, h_alog.data, u64(h_alog.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt, h_dt.data, u64(h_dt.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_nw, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_slots, h_slots.data, u64(bsz) * 4, cuda_memcpy_host_to_device) == 0

	// 10x determinism check at bsz=8 (V_TILE=64 path).
	mut first_out := []u16{}
	for iter in 0 .. 10 {
		assert memcpy_sync(d_conv, h_conv_init.data, u64(h_conv_init.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ssm, h_ssm_init.data, u64(h_ssm_init.len) * 2, cuda_memcpy_host_to_device) == 0
		rc := gdn_step_v2_f16state_fused_norm_had(d_qkv, d_cw, d_cb, d_conv, d_ssm, unsafe { nil }, unsafe { nil },
			d_a, d_b, d_alog, d_dt, &i32(d_slots), d_y_scr, d_z, d_nw, d_suh, d_out,
			f32(1e-6), 0, i32(bsz), 1, i32(num_k_heads), i32(head_k_dim), i32(num_v_heads), i32(head_v_dim),
			1, i32(slots), i32(group_factor), 0, 0, Stream{})
		assert rc == 0, 'gdn_step_v2_f16state_fused_norm_had bsz=8 failed: rc=${rc}'
		mut cur_out := []u16{len: bsz * v_dim}
		assert memcpy_sync(cur_out.data, d_out, u64(cur_out.len) * 2, cuda_memcpy_device_to_host) == 0
		if iter == 0 {
			first_out = cur_out.clone()
		} else {
			for i in 0 .. cur_out.len {
				assert cur_out[i] == first_out[i], 'gdn V_TILE=64 non-deterministic iter=${iter} i=${i}'
			}
		}
	}

	// Parity vs bsz=1 per-row reference (V_TILE=16/32 path).
	assert memcpy_sync(d_conv, h_conv_init.data, u64(h_conv_init.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ssm, h_ssm_init.data, u64(h_ssm_init.len) * 2, cuda_memcpy_host_to_device) == 0
	for r in 0 .. bsz {
		rc_r := gdn_step_v2_f16state_fused_norm_had(unsafe { &u8(d_qkv) + uint(r * width * 2) }, d_cw, d_cb, d_conv, d_ssm, unsafe { nil }, unsafe { nil },
			unsafe { &u8(d_a) + uint(r * num_v_heads * 2) },
			unsafe { &u8(d_b) + uint(r * num_v_heads * 2) },
			d_alog, d_dt, unsafe { &i32(&u8(d_slots) + uint(r * 4)) },
			unsafe { &u8(d_y_scr) + uint(r * v_dim * 2) },
			unsafe { &u8(d_z) + uint(r * v_dim * 2) },
			d_nw, d_suh,
			unsafe { &u8(d_out) + uint(r * v_dim * 2) },
			f32(1e-6), 0, 1, 1, i32(num_k_heads), i32(head_k_dim), i32(num_v_heads), i32(head_v_dim),
			1, i32(slots), i32(group_factor), 0, 0, Stream{})
		assert rc_r == 0, 'gdn_step_v2_f16state_fused_norm_had bsz=1 ref failed r=${r}: rc=${rc_r}'
	}
	mut ref_out := []u16{len: bsz * v_dim}
	assert memcpy_sync(ref_out.data, d_out, u64(ref_out.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. ref_out.len {
		diff := math.abs(f64(q4gdn_w95_f16_to_f32(first_out[i])) - f64(q4gdn_w95_f16_to_f32(ref_out[i])))
		assert diff <= 0.01, 'gdn V_TILE=64 parity mismatch i=${i}: diff=${diff}'
	}
}

fn test_gpu_gdn_v2_decode_mutated_qkv_l1_coherency() {
	num_k_heads := 2
	head_k_dim := 128
	num_v_heads := 4
	head_v_dim := 128
	group_factor := 2
	slots := 4
	max_bsz := 4
	qkv_width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	out_dim := num_v_heads * head_v_dim
	conv_elems := slots * qkv_width * 4
	ssm_elems := slots * num_v_heads * head_k_dim * head_v_dim

	mut seed := u32(0x1440BEEF)
	mut h_qkv1 := []u16{len: max_bsz * qkv_width}
	mut h_qkv2 := []u16{len: max_bsz * qkv_width}
	for i in 0 .. h_qkv1.len {
		seed = seed * 1664525 + 1013904223
		h_qkv1[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
		seed = seed * 1664525 + 1013904223
		h_qkv2[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
	}
	mut h_conv_w := []u16{len: qkv_width * 4}
	for i in 0 .. h_conv_w.len {
		seed = seed * 1664525 + 1013904223
		h_conv_w[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_ab := []u16{len: max_bsz * num_v_heads}
	for i in 0 .. h_ab.len {
		h_ab[i] = q4gdn_w95_f32_to_f16(0.1)
	}
	mut h_alog := []f32{len: num_v_heads, init: -0.5}
	mut h_dt := []f32{len: num_v_heads, init: 0.1}
	mut h_slots := []i32{len: max_bsz, init: i32(index)}
	mut h_z := []u16{len: max_bsz * out_dim}
	for i in 0 .. h_z.len {
		h_z[i] = q4gdn_w95_f32_to_f16(0.5)
	}
	mut h_norm_w := []u16{len: head_v_dim, init: q4gdn_w95_f32_to_f16(1.0)}
	mut h_suh := []u16{len: out_dim, init: q4gdn_w95_f32_to_f16(1.0)}

	d_qkv := malloc_device(u64(h_qkv1.len) * 2) or { panic(err) }
	d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
	d_base_conv := malloc_device(u64(conv_elems) * 2) or { panic(err) }
	d_base_ssm := malloc_device(u64(ssm_elems) * 2) or { panic(err) }
	d_stage_conv := malloc_device(u64(conv_elems) * 2) or { panic(err) }
	d_stage_ssm := malloc_device(u64(ssm_elems) * 2) or { panic(err) }
	d_a := malloc_device(u64(h_ab.len) * 2) or { panic(err) }
	d_b := malloc_device(u64(h_ab.len) * 2) or { panic(err) }
	d_alog := malloc_device(u64(h_alog.len) * 4) or { panic(err) }
	d_dt := malloc_device(u64(h_dt.len) * 4) or { panic(err) }
	d_slots := malloc_device(u64(h_slots.len) * 4) or { panic(err) }
	d_z := malloc_device(u64(h_z.len) * 2) or { panic(err) }
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_out := malloc_device(u64(max_bsz * out_dim) * 2) or { panic(err) }
	defer {
		free_device(d_qkv)
		free_device(d_conv_w)
		free_device(d_base_conv)
		free_device(d_base_ssm)
		free_device(d_stage_conv)
		free_device(d_stage_ssm)
		free_device(d_a)
		free_device(d_b)
		free_device(d_alog)
		free_device(d_dt)
		free_device(d_slots)
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out)
	}
	h_zero_conv := []u16{len: conv_elems}
	h_zero_ssm := []u16{len: ssm_elems}
	assert memcpy_sync(d_base_conv, h_zero_conv.data, u64(conv_elems) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_base_ssm, h_zero_ssm.data, u64(ssm_elems) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a, h_ab.data, u64(h_ab.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_b, h_ab.data, u64(h_ab.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_alog, h_alog.data, u64(h_alog.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt, h_dt.data, u64(h_dt.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_slots, h_slots.data, u64(h_slots.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device) == 0

	for bsz in [1, 4] {
		n_out := bsz * out_dim
		assert memcpy_sync(d_qkv, h_qkv1.data, u64(bsz * qkv_width) * 2, cuda_memcpy_host_to_device) == 0
		assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, unsafe { nil }, d_base_conv,
			d_base_ssm, d_stage_conv, d_stage_ssm, d_a, d_b, d_alog, d_dt, &i32(d_slots),
			unsafe { nil }, d_z, d_norm_w, d_suh, d_out, f32(1e-6), 0, i32(bsz), 1, i32(num_k_heads),
			i32(head_k_dim), i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor),
			0, 1, Stream{}) == 0
		mut out1 := []u16{len: n_out}
		assert memcpy_sync(out1.data, d_out, u64(n_out) * 2, cuda_memcpy_device_to_host) == 0

		assert memcpy_sync(d_qkv, h_qkv2.data, u64(bsz * qkv_width) * 2, cuda_memcpy_host_to_device) == 0
		mut first_out2 := []u16{}
		for iter in 0 .. 10 {
			assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, unsafe { nil }, d_base_conv,
				d_base_ssm, d_stage_conv, d_stage_ssm, d_a, d_b, d_alog, d_dt, &i32(d_slots),
				unsafe { nil }, d_z, d_norm_w, d_suh, d_out, f32(1e-6), 0, i32(bsz), 1, i32(num_k_heads),
				i32(head_k_dim), i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor),
				0, 1, Stream{}) == 0
			mut cur := []u16{len: n_out}
			assert memcpy_sync(cur.data, d_out, u64(n_out) * 2, cuda_memcpy_device_to_host) == 0
			if iter == 0 {
				first_out2 = cur.clone()
				mut any_diff := false
				for i in 0 .. n_out {
					assert !math.is_nan(f64(q4gdn_w95_f16_to_f32(first_out2[i])))
					if first_out2[i] != out1[i] {
						any_diff = true
					}
				}
				assert any_diff, 'gdn_v2_decode mutated-QKV returned identical output (possible stale L1) bsz=${bsz}'
			} else {
				for i in 0 .. n_out {
					assert cur[i] == first_out2[i], 'gdn_v2_decode non-deterministic bsz=${bsz} iter=${iter} i=${i}'
				}
			}
		}
	}
}

fn test_gpu_gdn_v2_decode_v128_prod_shape_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	num_k_heads := 16
	head_k_dim := 128
	num_v_heads := 32
	head_v_dim := 128
	group_factor := 2
	slots := 8
	max_bsz := 8
	qkv_width := 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
	out_dim := num_v_heads * head_v_dim
	conv_elems := slots * qkv_width * 4
	ssm_elems := slots * num_v_heads * head_k_dim * head_v_dim

	mut seed := u32(0x1560CAFE)
	mut h_qkv := []u16{len: max_bsz * qkv_width}
	for i in 0 .. h_qkv.len {
		seed = seed * 1664525 + 1013904223
		h_qkv[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.4)
	}
	mut h_conv_w := []u16{len: qkv_width * 4}
	for i in 0 .. h_conv_w.len {
		seed = seed * 1664525 + 1013904223
		h_conv_w[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.25)
	}
	mut h_a := []u16{len: max_bsz * num_v_heads}
	mut h_b := []u16{len: max_bsz * num_v_heads}
	for i in 0 .. h_a.len {
		seed = seed * 1664525 + 1013904223
		h_a[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.3)
		seed = seed * 1664525 + 1013904223
		h_b[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.3)
	}
	mut h_alog := []f32{len: num_v_heads, init: -0.5}
	mut h_dt := []f32{len: num_v_heads, init: 0.1}
	mut h_slots := []i32{len: max_bsz, init: i32(index)}
	mut h_z := []u16{len: max_bsz * out_dim}
	for i in 0 .. h_z.len {
		seed = seed * 1664525 + 1013904223
		h_z[i] = q4gdn_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
	}
	mut h_norm_w := []u16{len: head_v_dim, init: q4gdn_w95_f32_to_f16(1.0)}
	mut h_suh := []u16{len: out_dim, init: q4gdn_w95_f32_to_f16(1.0)}

	d_qkv := malloc_device(u64(h_qkv.len) * 2) or { panic(err) }
	d_conv_w := malloc_device(u64(h_conv_w.len) * 2) or { panic(err) }
	d_base_conv := malloc_device(u64(conv_elems) * 2) or { panic(err) }
	d_base_ssm := malloc_device(u64(ssm_elems) * 2) or { panic(err) }
	d_stage_conv := malloc_device(u64(conv_elems) * 2) or { panic(err) }
	d_stage_ssm := malloc_device(u64(ssm_elems) * 2) or { panic(err) }
	d_a := malloc_device(u64(h_a.len) * 2) or { panic(err) }
	d_b := malloc_device(u64(h_b.len) * 2) or { panic(err) }
	d_alog := malloc_device(u64(h_alog.len) * 4) or { panic(err) }
	d_dt := malloc_device(u64(h_dt.len) * 4) or { panic(err) }
	d_slots := malloc_device(u64(h_slots.len) * 4) or { panic(err) }
	d_z := malloc_device(u64(h_z.len) * 2) or { panic(err) }
	d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err) }
	d_suh := malloc_device(u64(h_suh.len) * 2) or { panic(err) }
	d_out := malloc_device(u64(max_bsz * out_dim) * 2) or { panic(err) }
	defer {
		free_device(d_qkv)
		free_device(d_conv_w)
		free_device(d_base_conv)
		free_device(d_base_ssm)
		free_device(d_stage_conv)
		free_device(d_stage_ssm)
		free_device(d_a)
		free_device(d_b)
		free_device(d_alog)
		free_device(d_dt)
		free_device(d_slots)
		free_device(d_z)
		free_device(d_norm_w)
		free_device(d_suh)
		free_device(d_out)
	}

	h_zero_conv := []u16{len: conv_elems}
	h_zero_ssm := []u16{len: ssm_elems}
	assert memcpy_sync(d_base_conv, h_zero_conv.data, u64(conv_elems) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_base_ssm, h_zero_ssm.data, u64(ssm_elems) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_qkv, h_qkv.data, u64(h_qkv.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_conv_w, h_conv_w.data, u64(h_conv_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a, h_a.data, u64(h_a.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_b, h_b.data, u64(h_b.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_alog, h_alog.data, u64(h_alog.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt, h_dt.data, u64(h_dt.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_slots, h_slots.data, u64(h_slots.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_z, h_z.data, u64(h_z.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(h_suh.len) * 2, cuda_memcpy_host_to_device) == 0

	// Reference: bsz=1 (V_TILE=16 or 32)
	assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, unsafe { nil }, d_base_conv,
		d_base_ssm, d_stage_conv, d_stage_ssm, d_a, d_b, d_alog, d_dt, &i32(d_slots),
		unsafe { nil }, d_z, d_norm_w, d_suh, d_out, f32(1e-6), 0, 1, 1, i32(num_k_heads),
		i32(head_k_dim), i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor),
		0, 1, Stream{}) == 0
	mut ref_row0 := []u16{len: out_dim}
	assert memcpy_sync(ref_row0.data, d_out, u64(out_dim) * 2, cuda_memcpy_device_to_host) == 0

	// Check bsz=4 and bsz=8 (V_TILE=128 on sm_89 128 SMs) row-0 parity + 10x determinism on bsz=8
	for bsz in [4, 8] {
		n_out := bsz * out_dim
		iters := if bsz == 8 { 10 } else { 1 }
		mut first_out := []u16{}
		for iter in 0 .. iters {
			assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_conv_w, unsafe { nil }, d_base_conv,
				d_base_ssm, d_stage_conv, d_stage_ssm, d_a, d_b, d_alog, d_dt, &i32(d_slots),
				unsafe { nil }, d_z, d_norm_w, d_suh, d_out, f32(1e-6), 0, i32(bsz), 1, i32(num_k_heads),
				i32(head_k_dim), i32(num_v_heads), i32(head_v_dim), 1, i32(slots), i32(group_factor),
				0, 1, Stream{}) == 0
			mut cur := []u16{len: n_out}
			assert memcpy_sync(cur.data, d_out, u64(n_out) * 2, cuda_memcpy_device_to_host) == 0
			if iter == 0 {
				first_out = cur.clone()
				mut max_diff := f32(0.0)
				mut any_nz := false
				for i in 0 .. out_dim {
					v_ref := q4gdn_w95_f16_to_f32(ref_row0[i])
					v_cur := q4gdn_w95_f16_to_f32(cur[i])
					assert !math.is_nan(f64(v_cur)) && !math.is_inf(f64(v_cur), 0)
					if math.abs(f64(v_cur)) > 1e-4 {
						any_nz = true
					}
					d := f32(math.abs(f64(v_cur - v_ref)))
					if d > max_diff {
						max_diff = d
					}
				}
				assert any_nz, 'gdn_v2_decode V_TILE=128 produced all-zero output bsz=${bsz}'
				assert max_diff <= 1e-2, 'gdn_v2_decode V_TILE=128 row0 parity failed bsz=${bsz} max_diff=${max_diff}'
			} else {
				for i in 0 .. n_out {
					assert cur[i] == first_out[i], 'gdn_v2_decode V_TILE=128 non-deterministic bsz=${bsz} iter=${iter} i=${i}'
				}
			}
		}
	}
}

// Wave 191 proof: End-to-end pipelined GDN layer chain
//   gemv_exl3_had_dual_ab (min_tiles=8) -> gdn_step_v2_f16state_fused_norm_had (late es_pdl_wait)
//   -> gemv_exl3_had (out_proj sk=8, suh=nil)
// across bpw={2, 3, 4}, cb={0, 1}, bsz={1, 4, 8}, NaN-poisoned scratch & output
// buffers before every launch, and 2 mutated-input steps, asserting 100% bit-exact
// equality between synchronized reference, pipelined PDL, and CUDA-graph replay.

fn test_gpu_wave191_gdn_pdl_pipeline_and_splitk_min8_proof() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}
	max_bsz := 8
	hidden := 2560
	k_heads := 16
	k_dim := 128
	v_heads := 32
	v_dim := 128
	group_factor := 2
	qkv_dim := 2 * k_heads * k_dim + v_heads * v_dim // 8192
	z_dim := v_heads * v_dim // 4096

	// Weights for in_proj (qkv + z + a + b) and out_proj
	qkv_tiles := (hidden / 16) * (qkv_dim / 16)
	z_tiles := (hidden / 16) * (z_dim / 16)
	out_tiles := (z_dim / 16) * (hidden / 16)
	mut h_suh_h := []u16{len: hidden, init: q4gdn_w95_f32_to_f16(0.05)}
	mut h_svh_qkv := []u16{len: qkv_dim, init: q4gdn_w95_f32_to_f16(0.05)}
	mut h_svh_z := []u16{len: z_dim, init: q4gdn_w95_f32_to_f16(0.05)}
	mut h_svh_h := []u16{len: hidden, init: q4gdn_w95_f32_to_f16(0.05)}
	mut h_wa := []u16{len: v_heads * hidden, init: q4gdn_w95_f32_to_f16(0.005)}
	mut h_wb := []u16{len: v_heads * hidden, init: q4gdn_w95_f32_to_f16(0.005)}
	mut h_cw := []u16{len: qkv_dim * 4, init: q4gdn_w95_f32_to_f16(0.25)}
	mut h_cb := []u16{len: qkv_dim, init: q4gdn_w95_f32_to_f16(0.0)}
	mut h_alog := []f32{len: v_heads, init: f32(-1.5)}
	mut h_dt := []f32{len: v_heads, init: f32(0.1)}
	mut h_nw := []u16{len: v_dim, init: q4gdn_w95_f32_to_f16(1.0)}
	mut h_suh_out := []u16{len: z_dim, init: q4gdn_w95_f32_to_f16(0.05)}

	d_suh_h := unsafe { malloc(u64(hidden) * 2) }
	defer { unsafe { free(d_suh_h) } }
	d_svh_qkv := unsafe { malloc(u64(qkv_dim) * 2) }
	defer { unsafe { free(d_svh_qkv) } }
	d_svh_z := unsafe { malloc(u64(z_dim) * 2) }
	defer { unsafe { free(d_svh_z) } }
	d_svh_h := unsafe { malloc(u64(hidden) * 2) }
	defer { unsafe { free(d_svh_h) } }
	d_wa := unsafe { malloc(u64(h_wa.len) * 2) }
	defer { unsafe { free(d_wa) } }
	d_wb := unsafe { malloc(u64(h_wb.len) * 2) }
	defer { unsafe { free(d_wb) } }
	d_cw := unsafe { malloc(u64(h_cw.len) * 2) }
	defer { unsafe { free(d_cw) } }
	d_cb := unsafe { malloc(u64(h_cb.len) * 2) }
	defer { unsafe { free(d_cb) } }
	d_alog := unsafe { malloc(u64(v_heads) * 4) }
	defer { unsafe { free(d_alog) } }
	d_dt := unsafe { malloc(u64(v_heads) * 4) }
	defer { unsafe { free(d_dt) } }
	d_nw := unsafe { malloc(u64(v_dim) * 2) }
	defer { unsafe { free(d_nw) } }
	d_suh_out := unsafe { malloc(u64(z_dim) * 2) }
	defer { unsafe { free(d_suh_out) } }

	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_qkv, h_svh_qkv.data, u64(qkv_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_z, h_svh_z.data, u64(z_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wa, h_wa.data, u64(h_wa.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wb, h_wb.data, u64(h_wb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw, h_cw.data, u64(h_cw.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cb, h_cb.data, u64(h_cb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_alog, h_alog.data, u64(v_heads) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt, h_dt.data, u64(v_heads) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_nw, h_nw.data, u64(v_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_out, h_suh_out.data, u64(z_dim) * 2, cuda_memcpy_host_to_device) == 0

	conv_elems := max_bsz * qkv_dim * 4
	ssm_elems := max_bsz * v_heads * k_dim * v_dim
	qkv_bytes := u64(max_bsz * qkv_dim) * 2
	z_bytes := u64(max_bsz * z_dim) * 2
	ab_bytes := u64(max_bsz * v_heads) * 2
	out_bytes := u64(max_bsz * hidden) * 2
	d_x0 := unsafe { malloc(out_bytes) }
	defer { unsafe { free(d_x0) } }
	d_x1 := unsafe { malloc(out_bytes) }
	defer { unsafe { free(d_x1) } }
	d_qkv := unsafe { malloc(qkv_bytes) }
	defer { unsafe { free(d_qkv) } }
	d_z := unsafe { malloc(z_bytes) }
	defer { unsafe { free(d_z) } }
	d_a := unsafe { malloc(ab_bytes) }
	defer { unsafe { free(d_a) } }
	d_b := unsafe { malloc(ab_bytes) }
	defer { unsafe { free(d_b) } }
	d_conv := unsafe { malloc(u64(conv_elems) * 2) }
	defer { unsafe { free(d_conv) } }
	d_ssm := unsafe { malloc(u64(ssm_elems) * 2) }
	defer { unsafe { free(d_ssm) } }
	d_y_scr := unsafe { malloc(z_bytes) }
	defer { unsafe { free(d_y_scr) } }
	d_up := unsafe { malloc(z_bytes) }
	defer { unsafe { free(d_up) } }
	d_out := unsafe { malloc(out_bytes) }
	defer { unsafe { free(d_out) } }
	d_slots := unsafe { malloc(u64(max_bsz) * 4) }
	defer { unsafe { free(d_slots) } }

	mut h_x0 := []u16{len: max_bsz * hidden}
	mut h_x1 := []u16{len: max_bsz * hidden}
	for i in 0 .. h_x0.len {
		h_x0[i] = q4gdn_w95_f32_to_f16(f32(((i * 17 + 1) % 31) - 15) * 0.03)
		h_x1[i] = q4gdn_w95_f32_to_f16(f32(((i * 23 + 9) % 37) - 18) * 0.03)
	}
	mut h_slots := []i32{len: max_bsz}
	for i in 0 .. max_bsz {
		h_slots[i] = i32(i)
	}
	assert memcpy_sync(d_x0, h_x0.data, u64(h_x0.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_x1, h_x1.data, u64(h_x1.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_slots, h_slots.data, u64(max_bsz) * 4, cuda_memcpy_host_to_device) == 0

	for bpw_val in [2, 3, 4] {
		bpw := i32(bpw_val)
		tile_u32 := 8 * bpw_val
		mut h_wqkv := []u32{len: qkv_tiles * tile_u32, init: u32(0x12345678 ^ (bpw_val * 0x11111111))}
		mut h_wz := []u32{len: z_tiles * tile_u32, init: u32(0x87654321 ^ (bpw_val * 0x22222222))}
		mut h_wout := []u32{len: out_tiles * tile_u32, init: u32(0x2468ACE0 ^ (bpw_val * 0x33333333))}
		d_wqkv := unsafe { malloc(u64(h_wqkv.len) * 4) }
		d_wz := unsafe { malloc(u64(h_wz.len) * 4) }
		d_wout := unsafe { malloc(u64(h_wout.len) * 4) }
		assert memcpy_sync(d_wqkv, h_wqkv.data, u64(h_wqkv.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_wz, h_wz.data, u64(h_wz.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_wout, h_wout.data, u64(h_wout.len) * 4, cuda_memcpy_host_to_device) == 0

		for cb_val in [0, 1] {
			cb := i32(cb_val)
			for bsz in [1, 4, 8] {
				out_elems := bsz * hidden
				cur_ssm := bsz * v_heads * k_dim * v_dim

				// Mode A: synchronized after every kernel, NaN-poisoned scratch & output
				assert memset_async(d_conv, 0, u64(conv_elems) * 2, stream) == 0
				assert memset_async(d_ssm, 0, u64(ssm_elems) * 2, stream) == 0
				assert memset_async(d_qkv, 0xFF, qkv_bytes, stream) == 0
				assert memset_async(d_z, 0xFF, z_bytes, stream) == 0
				assert memset_async(d_a, 0xFF, ab_bytes, stream) == 0
				assert memset_async(d_b, 0xFF, ab_bytes, stream) == 0
				assert memset_async(d_y_scr, 0xFF, z_bytes, stream) == 0
				assert memset_async(d_up, 0xFF, z_bytes, stream) == 0
				assert memset_async(d_out, 0xFF, out_bytes, stream) == 0
				assert stream_synchronize(stream) == 0
				for step in 0 .. 2 {
					dx := if step == 0 { d_x0 } else { d_x1 }
					assert gemv_exl3_had_dual_ab(dx, d_wqkv, d_suh_h, d_svh_qkv, d_qkv, i32(qkv_dim), bpw, d_wz, d_suh_h, d_svh_z, d_z, i32(z_dim), bpw, d_wa, d_a, i32(v_heads), d_wb, d_b, i32(v_heads), i32(bsz), i32(hidden), cb, stream) == 0
					assert stream_synchronize(stream) == 0
					assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_cw, d_cb, d_conv, d_ssm, unsafe { nil }, unsafe { nil }, d_a, d_b, d_alog, d_dt, &i32(d_slots), d_y_scr, d_z, d_nw, d_suh_out, d_up, f32(1e-6), 0, i32(bsz), 1, i32(k_heads), i32(k_dim), i32(v_heads), i32(v_dim), 1, i32(max_bsz), i32(group_factor), 0, 0, stream) == 0
					assert stream_synchronize(stream) == 0
					assert gemv_exl3_had(d_up, d_wout, unsafe { nil }, d_svh_h, unsafe { nil }, d_out, i32(bsz), i32(z_dim), i32(hidden), bpw, cb, stream) == 0
					assert stream_synchronize(stream) == 0
				}
				mut ref_out := []u16{len: out_elems}
				mut ref_ssm := []u16{len: cur_ssm}
				assert memcpy_sync(ref_out.data, d_out, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(ref_ssm.data, d_ssm, u64(cur_ssm) * 2, cuda_memcpy_device_to_host) == 0

				// Mode B: fully pipelined PDL (zero stream_synchronize between kernels/steps)
				assert memset_async(d_conv, 0, u64(conv_elems) * 2, stream) == 0
				assert memset_async(d_ssm, 0, u64(ssm_elems) * 2, stream) == 0
				assert memset_async(d_qkv, 0xFF, qkv_bytes, stream) == 0
				assert memset_async(d_z, 0xFF, z_bytes, stream) == 0
				assert memset_async(d_a, 0xFF, ab_bytes, stream) == 0
				assert memset_async(d_b, 0xFF, ab_bytes, stream) == 0
				assert memset_async(d_y_scr, 0xFF, z_bytes, stream) == 0
				assert memset_async(d_up, 0xFF, z_bytes, stream) == 0
				assert memset_async(d_out, 0xFF, out_bytes, stream) == 0
				for step in 0 .. 2 {
					dx := if step == 0 { d_x0 } else { d_x1 }
					assert gemv_exl3_had_dual_ab(dx, d_wqkv, d_suh_h, d_svh_qkv, d_qkv, i32(qkv_dim), bpw, d_wz, d_suh_h, d_svh_z, d_z, i32(z_dim), bpw, d_wa, d_a, i32(v_heads), d_wb, d_b, i32(v_heads), i32(bsz), i32(hidden), cb, stream) == 0
					assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_cw, d_cb, d_conv, d_ssm, unsafe { nil }, unsafe { nil }, d_a, d_b, d_alog, d_dt, &i32(d_slots), d_y_scr, d_z, d_nw, d_suh_out, d_up, f32(1e-6), 0, i32(bsz), 1, i32(k_heads), i32(k_dim), i32(v_heads), i32(v_dim), 1, i32(max_bsz), i32(group_factor), 0, 0, stream) == 0
					assert gemv_exl3_had(d_up, d_wout, unsafe { nil }, d_svh_h, unsafe { nil }, d_out, i32(bsz), i32(z_dim), i32(hidden), bpw, cb, stream) == 0
				}
				assert stream_synchronize(stream) == 0
				mut got_out := []u16{len: out_elems}
				mut got_ssm := []u16{len: cur_ssm}
				assert memcpy_sync(got_out.data, d_out, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
				assert memcpy_sync(got_ssm.data, d_ssm, u64(cur_ssm) * 2, cuda_memcpy_device_to_host) == 0

				for i in 0 .. out_elems {
					fv := f64(q4gdn_w95_f16_to_f32(got_out[i]))
					assert !math.is_nan(fv) && !math.is_inf(fv, 0), 'gdn pdl pipeline non-finite bpw=${bpw} cb=${cb} bsz=${bsz} i=${i}'
					assert got_out[i] == ref_out[i], 'gdn pdl pipeline out_proj mismatch bpw=${bpw} cb=${cb} bsz=${bsz} i=${i}: got=${got_out[i]} ref=${ref_out[i]}'
				}
				for i in 0 .. cur_ssm {
					assert got_ssm[i] == ref_ssm[i], 'gdn pdl pipeline ssm_state mismatch bpw=${bpw} cb=${cb} bsz=${bsz} i=${i}'
				}

				// Mode C: CUDA-graph capture+replay bit-exactness with NaN-poisoned scratch & output
				if cb_val == 0 {
					mut g := Graph{}
					mut ge := GraphExec{}
					assert stream_begin_capture(stream) == 0
					for step in 0 .. 2 {
						dx := if step == 0 { d_x0 } else { d_x1 }
						assert gemv_exl3_had_dual_ab(dx, d_wqkv, d_suh_h, d_svh_qkv, d_qkv, i32(qkv_dim), bpw, d_wz, d_suh_h, d_svh_z, d_z, i32(z_dim), bpw, d_wa, d_a, i32(v_heads), d_wb, d_b, i32(v_heads), i32(bsz), i32(hidden), cb, stream) == 0
						assert gdn_step_v2_f16state_fused_norm_had(d_qkv, d_cw, d_cb, d_conv, d_ssm, unsafe { nil }, unsafe { nil }, d_a, d_b, d_alog, d_dt, &i32(d_slots), d_y_scr, d_z, d_nw, d_suh_out, d_up, f32(1e-6), 0, i32(bsz), 1, i32(k_heads), i32(k_dim), i32(v_heads), i32(v_dim), 1, i32(max_bsz), i32(group_factor), 0, 0, stream) == 0
						assert gemv_exl3_had(d_up, d_wout, unsafe { nil }, d_svh_h, unsafe { nil }, d_out, i32(bsz), i32(z_dim), i32(hidden), bpw, cb, stream) == 0
					}
					assert stream_end_capture_and_instantiate(stream, &g, &ge) == 0
					assert memset_async(d_conv, 0, u64(conv_elems) * 2, stream) == 0
					assert memset_async(d_ssm, 0, u64(ssm_elems) * 2, stream) == 0
					assert memset_async(d_qkv, 0xFF, qkv_bytes, stream) == 0
					assert memset_async(d_z, 0xFF, z_bytes, stream) == 0
					assert memset_async(d_a, 0xFF, ab_bytes, stream) == 0
					assert memset_async(d_b, 0xFF, ab_bytes, stream) == 0
					assert memset_async(d_y_scr, 0xFF, z_bytes, stream) == 0
					assert memset_async(d_up, 0xFF, z_bytes, stream) == 0
					assert memset_async(d_out, 0xFF, out_bytes, stream) == 0
					assert graph_launch(ge, stream) == 0
					assert stream_synchronize(stream) == 0
					mut graph_out := []u16{len: out_elems}
					mut graph_ssm := []u16{len: cur_ssm}
					assert memcpy_sync(graph_out.data, d_out, u64(out_elems) * 2, cuda_memcpy_device_to_host) == 0
					assert memcpy_sync(graph_ssm.data, d_ssm, u64(cur_ssm) * 2, cuda_memcpy_device_to_host) == 0
					graph_destroy_pair(g, ge)
					for i in 0 .. out_elems {
						assert graph_out[i] == ref_out[i], 'gdn pdl graph out_proj mismatch bpw=${bpw} cb=${cb} bsz=${bsz} i=${i}'
					}
					for i in 0 .. cur_ssm {
						assert graph_ssm[i] == ref_ssm[i], 'gdn pdl graph ssm_state mismatch bpw=${bpw} cb=${cb} bsz=${bsz} i=${i}'
					}
				}
			}
		}
		unsafe { free(d_wqkv) }
		unsafe { free(d_wz) }
		unsafe { free(d_wout) }
	}
}

// --- Shared helpers (ffi_full_coverage_gpu_test.v) ---

fn q4gdn_fc_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	frac := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

fn q4gdn_fc_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	frac := u32(h & 0x03ff)
	if exp == 0 {
		if frac == 0 {
			return math.f32_from_bits(sign)
		}
		mut f := f32(frac) / f32(1024.0)
		f *= f32(math.pow(2.0, -14.0))
		return if sign != 0 { -f } else { f }
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (frac << 13))
	}
	e := u32(exp - 15 + 127) << 23
	return math.f32_from_bits(sign | e | (frac << 13))
}

fn q4gdn_fc_is_finite(v f32) bool {
	return !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
}

fn q4gdn_fc_poison_f32(n int) []f32 {
	nan_val := math.f32_from_bits(u32(0x7fc0dead))
	return []f32{len: n, init: nan_val}
}

fn q4gdn_fc_poison_u16(n int) []u16 {
	return []u16{len: n, init: u16(0x7e01)} // FP16/BF16 NaN sentinel
}

fn q4gdn_fc_alloc_copy_u16(host []u16) voidptr {
	bytes := u64(host.len) * 2
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return d
}

fn q4gdn_fc_alloc_copy_f32(host []f32) &f32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &f32(d) }
}

fn q4gdn_fc_alloc_copy_i32(host []i32) &i32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &i32(d) }
}

fn q4gdn_fc_alloc_zero(bytes u64, stream Stream) voidptr {
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memset_async(d, 0, bytes, stream) != 0 {
		panic('memset_async failed')
	}
	return d
}

// =============================================================================
// All 13 GDN kernels cross-path parity (from ffi_full_coverage_gpu_test.v)
// =============================================================================

fn test_gpu_fc_gdn_all_13_kernels_and_cross_path_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	// 23. gdn_fold_bg_copy (exact byte-for-byte copy into poisoned dst)
	copy_n := 512
	mut h_csrc := []f32{len: copy_n}
	for i in 0 .. copy_n {
		h_csrc[i] = f32(i) * 0.25 - 10.0
	}
	d_csrc := q4gdn_fc_alloc_copy_f32(h_csrc)
	d_cdst := q4gdn_fc_alloc_copy_f32(q4gdn_fc_poison_f32(copy_n))
	defer {
		free_device(voidptr(d_csrc))
		free_device(voidptr(d_cdst))
	}
	assert gdn_fold_bg_copy(voidptr(d_cdst), voidptr(d_csrc), u64(copy_n) * 4, 4, voidptr(stream)) == 0
	assert stream_synchronize(stream) == 0
	mut h_cdst := []f32{len: copy_n}
	assert memcpy_sync(h_cdst.data, voidptr(d_cdst), u64(copy_n) * 4, 2) == 0
	for i in 0 .. copy_n {
		assert h_cdst[i] == h_csrc[i], 'gdn_fold_bg_copy mismatch at ${i}'
	}

	// Shared GDN v2 test dimensions (production-aligned head dims: dk=128, dv=128)
	nk := i32(2)
	dk := i32(128)
	nv := i32(2)
	dv := i32(128)
	gf := i32(1)
	nlayers := i32(1)
	slots := i32(2)
	bsz := i32(2)
	seqlen := i32(3)
	qkv_dim := int(2 * nk * dk + nv * dv) // 768
	v_dim := int(nv * dv) // 256
	// GDN v2 conv_state stride is conv_per_ls = qkv_dim * GDN_K (GDN_K == 4).
	conv_state_elems := int(slots) * int(nlayers) * 4 * qkv_dim
	ssm_state_elems := int(slots) * int(nlayers) * int(nv) * int(dk) * int(dv)
	ssm_scale_elems := int(slots) * int(nlayers) * int(nv) * int(dk) * (int(dv) / 16)

	mut h_qkv := []u16{len: int(bsz * seqlen) * qkv_dim}
	for i in 0 .. h_qkv.len {
		h_qkv[i] = q4gdn_fc_f32_to_f16(f32((i % 13) - 6) * 0.05)
	}
	mut h_cw := []u16{len: qkv_dim * 4, init: q4gdn_fc_f32_to_f16(0.25)}
	mut h_cb := []u16{len: qkv_dim, init: q4gdn_fc_f32_to_f16(0.01)}
	mut h_ap := []u16{len: int(bsz * seqlen) * int(nv), init: q4gdn_fc_f32_to_f16(0.1)}
	mut h_bp := []u16{len: int(bsz * seqlen) * int(nv), init: q4gdn_fc_f32_to_f16(0.2)}
	mut h_alog := []f32{len: int(nv), init: f32(-1.0)}
	mut h_dt := []f32{len: int(nv), init: f32(0.05)}
	h_slots := [i32(0), i32(1)]

	d_qkv := q4gdn_fc_alloc_copy_u16(h_qkv)
	d_cw := q4gdn_fc_alloc_copy_u16(h_cw)
	d_cb := q4gdn_fc_alloc_copy_u16(h_cb)
	d_ap := q4gdn_fc_alloc_copy_u16(h_ap)
	d_bp := q4gdn_fc_alloc_copy_u16(h_bp)
	d_alog := q4gdn_fc_alloc_copy_f32(h_alog)
	d_dt := q4gdn_fc_alloc_copy_f32(h_dt)
	d_slots := q4gdn_fc_alloc_copy_i32(h_slots)

	d_bconv := q4gdn_fc_alloc_zero(u64(conv_state_elems) * 2, stream)
	d_bssm := q4gdn_fc_alloc_zero(u64(ssm_state_elems) * 4, stream)
	d_sconv := q4gdn_fc_alloc_zero(u64(conv_state_elems) * 2, stream)
	d_sssm := q4gdn_fc_alloc_zero(u64(ssm_state_elems) * 4, stream)
	d_keep_qkv := q4gdn_fc_alloc_zero(u64(bsz * seqlen) * u64(qkv_dim) * 2, stream)
	d_keep_a := q4gdn_fc_alloc_zero(u64(bsz * seqlen) * u64(nv) * 2, stream)
	d_keep_b := q4gdn_fc_alloc_zero(u64(bsz * seqlen) * u64(nv) * 2, stream)
	d_chist := q4gdn_fc_alloc_zero(u64(bsz) * 3 * u64(qkv_dim) * 2, stream)
	d_out := q4gdn_fc_alloc_copy_u16(q4gdn_fc_poison_u16(int(bsz * seqlen) * v_dim))
	defer {
		free_device(d_qkv)
		free_device(d_cw)
		free_device(d_cb)
		free_device(d_ap)
		free_device(d_bp)
		free_device(voidptr(d_alog))
		free_device(voidptr(d_dt))
		free_device(voidptr(d_slots))
		free_device(d_bconv)
		free_device(d_bssm)
		free_device(d_sconv)
		free_device(d_sssm)
		free_device(d_keep_qkv)
		free_device(d_keep_a)
		free_device(d_keep_b)
		free_device(d_chist)
		free_device(d_out)
	}

	// 24. gdn_prefill_kh_direct_v2
	assert gdn_prefill_kh_direct_v2(d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_slots, d_out, bsz, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, 0, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_out_pf := []u16{len: int(bsz * seqlen) * v_dim}
	assert memcpy_sync(h_out_pf.data, d_out, u64(h_out_pf.len) * 2, 2) == 0
	for i in 0 .. h_out_pf.len {
		assert q4gdn_fc_is_finite(q4gdn_fc_f16_to_f32(h_out_pf[i])), 'gdn_prefill_kh_direct_v2 non-finite at ${i}'
	}

	// 25, 26, 27, 28: gdn_proj_keep_capture_v2, gdn_proj_replay_v2, gdn_proj_keep_capture_batch_v2, gdn_proj_replay_many_v2
	assert memset_async(d_bconv, 0, u64(conv_state_elems) * 2, stream) == 0
	assert memset_async(d_bssm, 0, u64(ssm_state_elems) * 4, stream) == 0
	assert gdn_proj_keep_capture_v2(d_qkv, d_ap, d_bp, d_bconv, d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_slots, 0, seqlen, nk, dk, nv, dv, nlayers, slots, 0, stream) == 0
	assert gdn_proj_replay_v2(d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_cw, d_cb, voidptr(d_alog), voidptr(d_dt), d_bconv, d_bssm, d_slots, 0, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0
	assert gdn_proj_keep_capture_batch_v2(d_qkv, d_ap, d_bp, d_bconv, d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_slots, 0, bsz, seqlen, nk, dk, nv, dv, nlayers, slots, 0, stream) == 0
	d_keep_arr := q4gdn_fc_alloc_copy_i32([seqlen, seqlen])
	defer { free_device(voidptr(d_keep_arr)) }
	assert gdn_proj_replay_many_v2(d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_cw, d_cb, voidptr(d_alog), voidptr(d_dt), d_bconv, d_bssm, d_slots, d_keep_arr, bsz, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0

	// 29, 30: gdn_step_proj_keep_v2 & gdn_step_proj_keep_batch_v2
	assert memset_async(d_bconv, 0, u64(conv_state_elems) * 2, stream) == 0
	assert memset_async(d_bssm, 0, u64(ssm_state_elems) * 4, stream) == 0
	assert memcpy_sync(d_out, q4gdn_fc_poison_u16(int(bsz * seqlen) * v_dim).data, u64(bsz * seqlen) * u64(v_dim) * 2, 1) == 0
	assert gdn_step_proj_keep_v2(d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm, d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_slots, d_out, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0
	assert gdn_step_proj_keep_batch_v2(d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_sconv, d_sssm, d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_slots, d_out, bsz, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_out_pk := []u16{len: int(bsz * seqlen) * v_dim}
	assert memcpy_sync(h_out_pk.data, d_out, u64(h_out_pk.len) * 2, 2) == 0
	for i in 0 .. h_out_pk.len {
		assert q4gdn_fc_is_finite(q4gdn_fc_f16_to_f32(h_out_pk[i])), 'gdn_step_proj_keep_batch_v2 non-finite at ${i}'
	}

	// 31, 32, 33: gdn_step_v2_fp8s_state, gdn_step_v2_fp8s_state_fused_norm_had, gdn_step_v2_int8state_fused_norm_had
	d_ssm_q := q4gdn_fc_alloc_zero(u64(ssm_state_elems), stream)
	d_ssm_qs := q4gdn_fc_alloc_zero(u64(ssm_state_elems), stream)
	d_ssm_sc := q4gdn_fc_alloc_zero(u64(ssm_scale_elems) * 4, stream)
	d_ssm_scs := q4gdn_fc_alloc_zero(u64(ssm_scale_elems) * 4, stream)
	d_ssm_err := q4gdn_fc_alloc_zero(u64(ssm_state_elems) / 2 + 64, stream)
	d_ssm_errs := q4gdn_fc_alloc_zero(u64(ssm_state_elems) / 2 + 64, stream)
	d_z := q4gdn_fc_alloc_copy_u16([]u16{len: int(bsz) * v_dim, init: q4gdn_fc_f32_to_f16(0.5)})
	d_nw := q4gdn_fc_alloc_copy_u16([]u16{len: int(dv), init: q4gdn_fc_f32_to_f16(1.0)})
	d_suh := q4gdn_fc_alloc_copy_u16([]u16{len: v_dim, init: q4gdn_fc_f32_to_f16(1.0)})
	d_ohad := q4gdn_fc_alloc_copy_u16(q4gdn_fc_poison_u16(int(bsz) * v_dim))
	defer {
		free_device(d_ssm_q)
		free_device(d_ssm_qs)
		free_device(d_ssm_sc)
		free_device(d_ssm_scs)
		free_device(d_ssm_err)
		free_device(d_ssm_errs)
		free_device(d_z)
		free_device(d_nw)
		free_device(d_suh)
		free_device(d_ohad)
	}
	assert gdn_step_v2_fp8s_state(d_qkv, d_cw, d_cb, d_bconv, d_ssm_q, d_ssm_sc, d_sconv, d_ssm_qs, d_ssm_scs, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_slots, d_out, bsz, 1, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, 1, 0, stream) == 0
	assert gdn_step_v2_fp8s_state_fused_norm_had(d_qkv, d_cw, d_cb, d_bconv, d_ssm_q, d_ssm_sc, d_sconv, d_ssm_qs, d_ssm_scs, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_slots, d_out, d_z, d_nw, d_suh, d_ohad, f32(1e-6), 0, bsz, 1, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, 1, 0, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_ohad_fp8 := []u16{len: int(bsz) * v_dim}
	assert memcpy_sync(h_ohad_fp8.data, d_ohad, u64(h_ohad_fp8.len) * 2, 2) == 0
	for i in 0 .. h_ohad_fp8.len {
		assert q4gdn_fc_is_finite(q4gdn_fc_f16_to_f32(h_ohad_fp8[i])), 'gdn fp8s_state_fused_norm_had non-finite at ${i}'
	}
	assert memset_async(d_ssm_q, 0, u64(ssm_state_elems), stream) == 0
	assert memset_async(d_ssm_sc, 0, u64(ssm_scale_elems) * 4, stream) == 0
	assert memcpy_sync(d_ohad, q4gdn_fc_poison_u16(int(bsz) * v_dim).data, u64(int(bsz) * v_dim) * 2, 1) == 0
	assert gdn_step_v2_int8state_fused_norm_had(d_qkv, d_cw, d_cb, d_bconv, d_ssm_q, d_ssm_sc, d_ssm_err, d_sconv, d_ssm_qs, d_ssm_scs, d_ssm_errs, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_slots, d_out, d_z, d_nw, d_suh, d_ohad, f32(1e-6), 0, bsz, 1, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_ohad := []u16{len: int(bsz) * v_dim}
	assert memcpy_sync(h_ohad.data, d_ohad, u64(h_ohad.len) * 2, 2) == 0
	for i in 0 .. h_ohad.len {
		assert q4gdn_fc_is_finite(q4gdn_fc_f16_to_f32(h_ohad[i])), 'gdn fused_norm_had non-finite at ${i}'
	}

	// 34, 35: gdn_tree_verify_strahler_v2 & gdn_tree_keep_commit_v2 (linear chain parent=[-1, 0, 1])
	d_par := q4gdn_fc_alloc_copy_i32([i32(-1), i32(0), i32(1)])
	d_acc_nodes := q4gdn_fc_alloc_copy_i32([i32(0), i32(1), i32(2)])
	defer {
		free_device(voidptr(d_par))
		free_device(voidptr(d_acc_nodes))
	}
	assert memset_async(d_bconv, 0, u64(conv_state_elems) * 2, stream) == 0
	assert memset_async(d_bssm, 0, u64(ssm_state_elems) * 4, stream) == 0
	assert memcpy_sync(d_out, q4gdn_fc_poison_u16(int(seqlen) * v_dim).data, u64(seqlen) * u64(v_dim) * 2, 1) == 0
	assert gdn_tree_verify_strahler_v2(d_qkv, d_cw, d_cb, d_bconv, d_bssm, d_ap, d_bp, voidptr(d_alog), voidptr(d_dt), d_par, d_slots, 0, d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_out, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0
	assert gdn_tree_keep_commit_v2(d_keep_qkv, d_keep_a, d_keep_b, d_chist, d_cw, d_cb, voidptr(d_alog), voidptr(d_dt), d_bconv, d_bssm, d_acc_nodes, d_slots, 0, seqlen, nk, dk, nv, dv, nlayers, slots, gf, 0, 0, stream) == 0
	assert stream_synchronize(stream) == 0
	mut h_tree_out := []u16{len: int(seqlen) * v_dim}
	assert memcpy_sync(h_tree_out.data, d_out, u64(h_tree_out.len) * 2, 2) == 0
	for i in 0 .. h_tree_out.len {
		assert q4gdn_fc_is_finite(q4gdn_fc_f16_to_f32(h_tree_out[i])), 'gdn_tree_verify_strahler_v2 non-finite at ${i}'
	}
}
