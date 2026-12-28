module cuda

import math

// Qwen4 DFlash2 & Speculative Drafting GPU Verification Suite.
//
// Scope:
//   DFlash2 elementwise/embed/BF16-cast kernels, dynamic conv residual RMSNorm,
//   batched KV projection & KV ring append, select-chain banded vocab remap,
//   and KV tap / selector cross-coverage.
//
// Covered FFI ops:
//   dflash2_*, dflash2_cast_bf16_to_f16, dflash2_dynamic_conv_bf16,
//   dflash2_embed_block_bf16, dflash2_kv_ring_append*_bf16,
//   dflash2_apply_presence_penalty_f16.
//
// Invariants:
//   - Law 33 NaN/sentinel pre-poisoning and OOB canary guards.
//   - Independent CPU reference parity with relative L2 bounds.
//   - CUDA Graph replay safety across draft block shapes.

// --- Shared helpers (ffi_wave236a_gpu_test.v) ---

fn q4df_w236a_f32_to_bf16(v f32) u16 {
	bits := math.f32_bits(v)
	rounding := u32(0x7FFF) + ((bits >> 16) & u32(1))
	return u16((bits + rounding) >> 16)
}

fn q4df_w236a_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

// =============================================================================
// DFlash batched KV proj & ring append (from ffi_wave236a_gpu_test.v)
// =============================================================================

fn test_wave252b_dflash_batched_kv_proj_and_ring_append_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	n_layers := 5
	bsz := 1
	eff_new := 4
	rows := bsz * eff_new
	k_dim := 256
	num_kv_heads := 2
	head_dim := 64
	kv_dim := num_kv_heads * head_dim
	ring_cap := 16
	ring_elems := ring_cap * kv_dim
	rope_theta := f32(10000.0)
	rms_eps := f32(1e-6)

	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	mut h_x := []u16{len: rows * k_dim}
	for i in 0 .. h_x.len {
		v := f32(((i * 17 + 3) % 19) - 9) * f32(0.0625)
		h_x[i] = q4df_w236a_f32_to_bf16(v)
	}
	d_x := malloc_device(u64(h_x.len) * 2) or { panic('malloc d_x failed') }
	defer { free_device(d_x) }
	assert memcpy_async(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device, stream) == 0

	h_slots := [i32(0)]
	h_pos := [i32(3)]
	d_slots := malloc_device(4) or { panic('malloc d_slots failed') }
	d_pos := malloc_device(4) or { panic('malloc d_pos failed') }
	defer {
		free_device(d_slots)
		free_device(d_pos)
	}
	assert memcpy_async(d_slots, h_slots.data, 4, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_pos, h_pos.data, 4, cuda_memcpy_host_to_device, stream) == 0

	mut h_poison_kv := []u16{len: rows * kv_dim, init: u16(0x7FC0)}
	mut h_poison_ring := []u16{len: ring_elems, init: u16(0x7FC0)}

	mut k_ws := []voidptr{len: n_layers, init: unsafe { nil }}
	mut v_ws := []voidptr{len: n_layers, init: unsafe { nil }}
	mut k_norm_ws := []voidptr{len: n_layers, init: unsafe { nil }}
	mut k_outs := []voidptr{len: n_layers, init: unsafe { nil }}
	mut v_outs := []voidptr{len: n_layers, init: unsafe { nil }}
	mut k_rings_ref := []voidptr{len: n_layers, init: unsafe { nil }}
	mut v_rings_ref := []voidptr{len: n_layers, init: unsafe { nil }}
	mut k_rings_fused := []voidptr{len: n_layers, init: unsafe { nil }}
	mut v_rings_fused := []voidptr{len: n_layers, init: unsafe { nil }}

	d_k_ref_tmp := malloc_device(u64(rows * kv_dim) * 2) or { panic('malloc d_k_ref_tmp failed') }
	d_v_ref_tmp := malloc_device(u64(rows * kv_dim) * 2) or { panic('malloc d_v_ref_tmp failed') }
	defer {
		free_device(d_k_ref_tmp)
		free_device(d_v_ref_tmp)
	}

	for li in 0 .. n_layers {
		mut h_wk := []u16{len: kv_dim * k_dim}
		mut h_wv := []u16{len: kv_dim * k_dim}
		mut h_kn := []u16{len: head_dim}
		for i in 0 .. h_wk.len {
			h_wk[i] = q4df_w236a_f32_to_bf16(f32(((i + li * 31) % 13) - 6) * f32(0.0625))
			h_wv[i] = q4df_w236a_f32_to_bf16(f32(((i * 3 + li * 19) % 11) - 5) * f32(0.0625))
		}
		for i in 0 .. head_dim {
			h_kn[i] = q4df_w236a_f32_to_bf16(f32(1.0) + f32((i + li) % 5) * f32(0.0625))
		}
		k_ws[li] = malloc_device(u64(h_wk.len) * 2) or { panic('malloc k_w failed') }
		v_ws[li] = malloc_device(u64(h_wv.len) * 2) or { panic('malloc v_w failed') }
		k_norm_ws[li] = malloc_device(u64(head_dim) * 2) or { panic('malloc k_norm_w failed') }
		k_outs[li] = malloc_device(u64(rows * kv_dim) * 2) or { panic('malloc k_out failed') }
		v_outs[li] = malloc_device(u64(rows * kv_dim) * 2) or { panic('malloc v_out failed') }
		k_rings_ref[li] = malloc_device(u64(ring_elems) * 2) or { panic('malloc k_ring_ref failed') }
		v_rings_ref[li] = malloc_device(u64(ring_elems) * 2) or { panic('malloc v_ring_ref failed') }
		k_rings_fused[li] = malloc_device(u64(ring_elems) * 2) or { panic('malloc k_ring_fused failed') }
		v_rings_fused[li] = malloc_device(u64(ring_elems) * 2) or { panic('malloc v_ring_fused failed') }

		assert memcpy_async(k_ws[li], h_wk.data, u64(h_wk.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(v_ws[li], h_wv.data, u64(h_wv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(k_norm_ws[li], h_kn.data, u64(head_dim) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(k_outs[li], h_poison_kv.data, u64(h_poison_kv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(v_outs[li], h_poison_kv.data, u64(h_poison_kv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(k_rings_ref[li], h_poison_ring.data, u64(h_poison_ring.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(v_rings_ref[li], h_poison_ring.data, u64(h_poison_ring.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(k_rings_fused[li], h_poison_ring.data, u64(h_poison_ring.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(v_rings_fused[li], h_poison_ring.data, u64(h_poison_ring.len) * 2, cuda_memcpy_host_to_device, stream) == 0
	}
	defer {
		for li in 0 .. n_layers {
			free_device(k_ws[li])
			free_device(v_ws[li])
			free_device(k_norm_ws[li])
			free_device(k_outs[li])
			free_device(v_outs[li])
			free_device(k_rings_ref[li])
			free_device(v_rings_ref[li])
			free_device(k_rings_fused[li])
			free_device(v_rings_fused[li])
		}
	}

	// Unfused reference path: 5 * (2 gemv_dense + 1 dflash2_kv_ring_append_bf16)
	for li in 0 .. n_layers {
		assert memcpy_async(d_k_ref_tmp, h_poison_kv.data, u64(h_poison_kv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(d_v_ref_tmp, h_poison_kv.data, u64(h_poison_kv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		assert gemv_dense(d_x, k_ws[li], d_k_ref_tmp, i32(rows), i32(k_dim), i32(kv_dim), 1, stream) == 0
		assert gemv_dense(d_x, v_ws[li], d_v_ref_tmp, i32(rows), i32(k_dim), i32(kv_dim), 1, stream) == 0
		assert dflash2_kv_ring_append_bf16(d_k_ref_tmp, d_v_ref_tmp, k_rings_ref[li], v_rings_ref[li],
			k_norm_ws[li], &i32(d_slots), &i32(d_pos), bsz, eff_new, num_kv_heads, head_dim,
			ring_cap, rope_theta, rms_eps, stream) == 0
	}

	// Fused Wave 252B path: 1 batched_kv_proj + 1 kv_ring_append_multi
	assert gemv_dense_bf16_batched_kv_proj(d_x, &k_ws[0], &v_ws[0], &k_outs[0], &v_outs[0],
		i32(n_layers), i32(rows), i32(k_dim), i32(kv_dim), stream) == 0
	assert dflash2_kv_ring_append_multi_bf16(&k_outs[0], &v_outs[0], &k_rings_fused[0],
		&v_rings_fused[0], &k_norm_ws[0], n_layers, &i32(d_slots), &i32(d_pos), bsz, eff_new,
		num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, stream) == 0

	mut h_kr_ref := [][]u16{len: n_layers, init: []u16{len: ring_elems}}
	mut h_vr_ref := [][]u16{len: n_layers, init: []u16{len: ring_elems}}
	mut h_kr_fus := [][]u16{len: n_layers, init: []u16{len: ring_elems}}
	mut h_vr_fus := [][]u16{len: n_layers, init: []u16{len: ring_elems}}
	for li in 0 .. n_layers {
		assert memcpy_async(h_kr_ref[li].data, k_rings_ref[li], u64(ring_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(h_vr_ref[li].data, v_rings_ref[li], u64(ring_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(h_kr_fus[li].data, k_rings_fused[li], u64(ring_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
		assert memcpy_async(h_vr_fus[li].data, v_rings_fused[li], u64(ring_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
	}
	assert stream_synchronize(stream) == 0

	for li in 0 .. n_layers {
		for t in 0 .. eff_new {
			p := (int(h_pos[0]) + t) % ring_cap
			base := p * kv_dim
			for d in 0 .. kv_dim {
				idx := base + d
				assert h_kr_fus[li][idx] != u16(0x7FC0), 'wave252b k_ring[${li}][${idx}] still poisoned'
				assert h_vr_fus[li][idx] != u16(0x7FC0), 'wave252b v_ring[${li}][${idx}] still poisoned'
				dk := q4df_w236a_bf16_to_f32(h_kr_fus[li][idx]) - q4df_w236a_bf16_to_f32(h_kr_ref[li][idx])
				dv := q4df_w236a_bf16_to_f32(h_vr_fus[li][idx]) - q4df_w236a_bf16_to_f32(h_vr_ref[li][idx])
				assert (if dk < 0 { -dk } else { dk }) <= f32(2e-2), 'wave252b k_ring[${li}][${idx}] mismatch: dk=${dk}'
				assert (if dv < 0 { -dv } else { dv }) <= f32(2e-2), 'wave252b v_ring[${li}][${idx}] mismatch: dv=${dv}'
			}
		}
	}

	// CUDA graph capture + NaN-poisoned replay determinism
	assert stream_begin_capture(stream) == 0
	assert gemv_dense_bf16_batched_kv_proj(d_x, &k_ws[0], &v_ws[0], &k_outs[0], &v_outs[0],
		i32(n_layers), i32(rows), i32(k_dim), i32(kv_dim), stream) == 0
	assert dflash2_kv_ring_append_multi_bf16(&k_outs[0], &v_outs[0], &k_rings_fused[0],
		&v_rings_fused[0], &k_norm_ws[0], n_layers, &i32(d_slots), &i32(d_pos), bsz, eff_new,
		num_kv_heads, head_dim, ring_cap, rope_theta, rms_eps, stream) == 0
	mut gr := Graph(unsafe { nil })
	mut ex := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	mut h_kr_rep := []u16{len: ring_elems}
	mut h_vr_rep := []u16{len: ring_elems}
	for rep in 0 .. 5 {
		for li in 0 .. n_layers {
			assert memcpy_async(k_outs[li], h_poison_kv.data, u64(h_poison_kv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(v_outs[li], h_poison_kv.data, u64(h_poison_kv.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(k_rings_fused[li], h_poison_ring.data, u64(h_poison_ring.len) * 2, cuda_memcpy_host_to_device, stream) == 0
			assert memcpy_async(v_rings_fused[li], h_poison_ring.data, u64(h_poison_ring.len) * 2, cuda_memcpy_host_to_device, stream) == 0
		}
		assert graph_launch(ex, stream) == 0
		for li in 0 .. n_layers {
			assert memcpy_async(h_kr_rep.data, k_rings_fused[li], u64(ring_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert memcpy_async(h_vr_rep.data, v_rings_fused[li], u64(ring_elems) * 2, cuda_memcpy_device_to_host, stream) == 0
			assert stream_synchronize(stream) == 0
			for t in 0 .. eff_new {
				p := (int(h_pos[0]) + t) % ring_cap
				base := p * kv_dim
				for d in 0 .. kv_dim {
					idx := base + d
					assert h_kr_rep[idx] == h_kr_fus[li][idx], 'wave252b graph rep ${rep} k_ring[${li}][${idx}] mismatch'
					assert h_vr_rep[idx] == h_vr_fus[li][idx], 'wave252b graph rep ${rep} v_ring[${li}][${idx}] mismatch'
				}
			}
		}
	}
}

// --- Shared helpers (ffi_full_coverage_gpu_test.v) ---

fn q4df_fc_f32_to_f16(v f32) u16 {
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

fn q4df_fc_f16_to_f32(h u16) f32 {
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

fn q4df_fc_f32_to_bf16(v f32) u16 {
	bits := math.f32_bits(v)
	// Round-to-nearest-even
	lsb := (bits >> 16) & 1
	rounded := bits + u32(0x7fff) + lsb
	return u16(rounded >> 16)
}

fn q4df_fc_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn q4df_fc_is_finite(v f32) bool {
	return !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
}

fn q4df_fc_poison_f32(n int) []f32 {
	nan_val := math.f32_from_bits(u32(0x7fc0dead))
	return []f32{len: n, init: nan_val}
}

fn q4df_fc_poison_u16(n int) []u16 {
	return []u16{len: n, init: u16(0x7e01)} // FP16/BF16 NaN sentinel
}

fn q4df_fc_poison_i32(n int) []i32 {
	return []i32{len: n, init: i32(-999999)}
}

fn q4df_fc_alloc_copy_u16(host []u16) voidptr {
	bytes := u64(host.len) * 2
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return d
}

fn q4df_fc_alloc_copy_f32(host []f32) &f32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &f32(d) }
}

fn q4df_fc_alloc_copy_i32(host []i32) &i32 {
	bytes := u64(host.len) * 4
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memcpy_sync(d, host.data, bytes, 1) != 0 {
		panic('memcpy_sync H2D failed')
	}
	return unsafe { &i32(d) }
}

fn q4df_fc_alloc_zero(bytes u64, stream Stream) voidptr {
	d := malloc_device(bytes) or { panic('malloc_device(${bytes}) failed: ${err}') }
	if memset_async(d, 0, bytes, stream) != 0 {
		panic('memset_async failed')
	}
	return d
}

// =============================================================================
// DFlash2 full cross-coverage (from ffi_full_coverage_gpu_test.v)
// =============================================================================

fn test_gpu_fc_dflash2_elementwise_and_embed_kernels() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	// 1. dflash2_cast_bf16_to_f16
	n := 256
	mut h_bf16 := []u16{len: n}
	for i in 0 .. n {
		h_bf16[i] = q4df_fc_f32_to_bf16(f32(i - 128) * 0.125)
	}
	d_src_bf16 := q4df_fc_alloc_copy_u16(h_bf16)
	d_dst_f16 := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(n))
	defer {
		free_device(d_src_bf16)
		free_device(d_dst_f16)
	}
	rc_cast := dflash2_cast_bf16_to_f16(d_src_bf16, d_dst_f16, i32(n), stream)
	assert rc_cast == 0
	assert stream_synchronize(stream) == 0
	mut h_out_f16 := []u16{len: n}
	assert memcpy_sync(h_out_f16.data, d_dst_f16, u64(n) * 2, 2) == 0
	for i in 0 .. n {
		got := q4df_fc_f16_to_f32(h_out_f16[i])
		want := q4df_fc_bf16_to_f32(h_bf16[i])
		assert q4df_fc_is_finite(got) && math.abs(f64(got - want)) <= 0.02, 'cast mismatch at ${i}: got=${got} want=${want}'
	}

	// 2. dflash2_residual_add_bf16
	mut h_a := []u16{len: n}
	mut h_b := []u16{len: n}
	for i in 0 .. n {
		h_a[i] = q4df_fc_f32_to_bf16(f32(i) * 0.05 - 3.0)
		h_b[i] = q4df_fc_f32_to_bf16(f32(i % 17) * 0.1 - 0.5)
	}
	d_a := q4df_fc_alloc_copy_u16(h_a)
	d_b := q4df_fc_alloc_copy_u16(h_b)
	defer {
		free_device(d_a)
		free_device(d_b)
	}
	rc_add := dflash2_residual_add_bf16(d_a, d_b, i32(n), stream)
	assert rc_add == 0
	assert stream_synchronize(stream) == 0
	mut h_sum := []u16{len: n}
	assert memcpy_sync(h_sum.data, d_a, u64(n) * 2, 2) == 0
	for i in 0 .. n {
		got := q4df_fc_bf16_to_f32(h_sum[i])
		want := q4df_fc_bf16_to_f32(h_a[i]) + q4df_fc_bf16_to_f32(h_b[i])
		assert q4df_fc_is_finite(got) && math.abs(f64(got - want)) <= 0.05, 'res_add mismatch at ${i}'
	}

	// 3. dflash2_swiglu_bf16 (rows=4, inter_dim=64)
	rows := 4
	inter := 64
	mut h_gate := []u16{len: rows * inter}
	mut h_up := []u16{len: rows * inter}
	for i in 0 .. rows * inter {
		h_gate[i] = q4df_fc_f32_to_bf16(f32((i % 19) - 9) * 0.2)
		h_up[i] = q4df_fc_f32_to_bf16(f32((i % 13) - 6) * 0.25)
	}
	d_gate := q4df_fc_alloc_copy_u16(h_gate)
	d_up := q4df_fc_alloc_copy_u16(h_up)
	d_swi := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(rows * inter))
	defer {
		free_device(d_gate)
		free_device(d_up)
		free_device(d_swi)
	}
	rc_swi := dflash2_swiglu_bf16(d_gate, d_up, d_swi, i32(rows), i32(inter), stream)
	assert rc_swi == 0
	assert stream_synchronize(stream) == 0
	mut h_swi := []u16{len: rows * inter}
	assert memcpy_sync(h_swi.data, d_swi, u64(rows * inter) * 2, 2) == 0
	for i in 0 .. rows * inter {
		g := f64(q4df_fc_bf16_to_f32(h_gate[i]))
		u := f64(q4df_fc_bf16_to_f32(h_up[i]))
		want := (g / (1.0 + math.exp(-g))) * u
		got := f64(q4df_fc_bf16_to_f32(h_swi[i]))
		assert q4df_fc_is_finite(f32(got)) && math.abs(got - want) <= 0.05, 'swiglu mismatch at ${i}: got=${got} want=${want}'
	}

	// 4. dflash2_apply_presence_penalty_f16 (rows=2, eff_vocab=32)
	p_rows := 2
	eff_v := 32
	mut h_logits := []u16{len: p_rows * eff_v}
	for i in 0 .. h_logits.len {
		h_logits[i] = q4df_fc_f32_to_f16(2.0 + f32(i % 7) * 0.25)
	}
	h_uids := [i32(3), i32(11), i32(25)]
	h_cnt := [i32(3)]
	h_pen := [f32(1.5)]
	d_logits := q4df_fc_alloc_copy_u16(h_logits)
	d_uids := q4df_fc_alloc_copy_i32(h_uids)
	d_cnt := q4df_fc_alloc_copy_i32(h_cnt)
	d_pen := q4df_fc_alloc_copy_f32(h_pen)
	defer {
		free_device(d_logits)
		free_device(voidptr(d_uids))
		free_device(voidptr(d_cnt))
		free_device(voidptr(d_pen))
	}
	rc_pp := dflash2_apply_presence_penalty_f16(d_logits, d_uids, d_cnt, d_pen, i32(p_rows), i32(eff_v), i32(0), stream)
	assert rc_pp == 0
	assert stream_synchronize(stream) == 0
	mut h_logits_out := []u16{len: p_rows * eff_v}
	assert memcpy_sync(h_logits_out.data, d_logits, u64(p_rows * eff_v) * 2, 2) == 0
	for r in 0 .. p_rows {
		for v in 0 .. eff_v {
			orig := q4df_fc_f16_to_f32(h_logits[r * eff_v + v])
			got := q4df_fc_f16_to_f32(h_logits_out[r * eff_v + v])
			want := if v == 3 || v == 11 || v == 25 { orig - 1.5 } else { orig }
			assert math.abs(f64(got - want)) <= 0.02, 'presence_penalty mismatch r=${r} v=${v}: got=${got} want=${want}'
		}
	}

	// 5. dflash2_embed_block_bf16 (bsz=2, block_size=4, hidden_dim=32, vocab=16)
	eb_bsz := 2
	eb_bs := 4
	eb_h := 32
	eb_v := 16
	mask_id := i32(15)
	mut h_emb := []u16{len: eb_v * eb_h}
	for t in 0 .. eb_v {
		for d in 0 .. eb_h {
			h_emb[t * eb_h + d] = q4df_fc_f32_to_f16(f32(t + 1) * 0.1 + f32(d) * 0.01)
		}
	}
	h_roots := [i32(2), i32(7)]
	d_roots := q4df_fc_alloc_copy_i32(h_roots)
	d_emb := q4df_fc_alloc_copy_u16(h_emb)
	d_eb_out := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(eb_bsz * eb_bs * eb_h))
	defer {
		free_device(voidptr(d_roots))
		free_device(d_emb)
		free_device(d_eb_out)
	}
	rc_eb := dflash2_embed_block_bf16(d_roots, mask_id, d_emb, d_eb_out, eb_bsz, eb_bs, eb_h, eb_v, stream)
	assert rc_eb == 0
	assert stream_synchronize(stream) == 0
	mut h_eb_out := []u16{len: eb_bsz * eb_bs * eb_h}
	assert memcpy_sync(h_eb_out.data, d_eb_out, u64(h_eb_out.len) * 2, 2) == 0
	for b in 0 .. eb_bsz {
		for pos in 0 .. eb_bs {
			tok := if pos == 0 { int(h_roots[b]) } else { int(mask_id) }
			for d in 0 .. eb_h {
				got := q4df_fc_bf16_to_f32(h_eb_out[(b * eb_bs + pos) * eb_h + d])
				want := q4df_fc_f16_to_f32(h_emb[tok * eb_h + d])
				assert q4df_fc_is_finite(got) && math.abs(f64(got - want)) <= 0.03, 'embed_block mismatch b=${b} pos=${pos} d=${d}'
			}
		}
	}
}

fn test_gpu_fc_dflash2_conv_kv_tap_and_selectors() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	// 6. dflash2_dynamic_conv_bf16 (bsz=2, block_size=4, hidden_dim=64, group_size=16, kernel_size=3, side=0)
	bsz := 2
	bs := 4
	hdim := 64
	gsize := 16
	ksz := 3
	n_groups := hdim / gsize
	mut h_xin := []u16{len: bsz * bs * hdim}
	for i in 0 .. h_xin.len {
		h_xin[i] = q4df_fc_f32_to_bf16(f32((i % 11) - 5) * 0.1)
	}
	mut h_base_k := []u16{len: hdim * ksz}
	for i in 0 .. h_base_k.len {
		h_base_k[i] = q4df_fc_f32_to_bf16(0.25)
	}
	// dyn_proj_out has 2 sides (side 0 and side 1) of [bsz * bs * n_groups * ksz]
	mut h_dyn := []u16{len: 2 * bsz * bs * n_groups * ksz}
	for i in 0 .. h_dyn.len {
		h_dyn[i] = q4df_fc_f32_to_bf16(0.05)
	}
	d_xin := q4df_fc_alloc_copy_u16(h_xin)
	d_base_k := q4df_fc_alloc_copy_u16(h_base_k)
	d_dyn := q4df_fc_alloc_copy_u16(h_dyn)
	d_cv_out := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(bsz * bs * hdim))
	defer {
		free_device(d_xin)
		free_device(d_base_k)
		free_device(d_dyn)
		free_device(d_cv_out)
	}
	rc_cv := dflash2_dynamic_conv_bf16(d_xin, d_base_k, d_dyn, d_cv_out, bsz, bs, hdim, gsize, ksz, 0, stream)
	assert rc_cv == 0
	assert stream_synchronize(stream) == 0
	mut h_cv_out := []u16{len: bsz * bs * hdim}
	assert memcpy_sync(h_cv_out.data, d_cv_out, u64(h_cv_out.len) * 2, 2) == 0
	mut non_zero_cv := 0
	for i in 0 .. h_cv_out.len {
		v := q4df_fc_bf16_to_f32(h_cv_out[i])
		assert q4df_fc_is_finite(v), 'dynamic_conv non-finite at ${i}'
		if math.abs(f64(v)) > 1e-4 {
			non_zero_cv++
		}
	}
	assert non_zero_cv > 0, 'dynamic_conv produced all zeros'

	// 7. dflash2_kv_ring_append_bf16 (bsz=2, n_new=2, num_kv_heads=2, head_dim=64, ring_cap=8)
	n_new := 2
	n_kvh := 2
	hd := 64
	rcap := 8
	kv_new_elems := bsz * n_new * n_kvh * hd
	kv_ring_elems := 4 * rcap * n_kvh * hd
	mut h_kn := []u16{len: kv_new_elems}
	mut h_vn := []u16{len: kv_new_elems}
	for i in 0 .. kv_new_elems {
		h_kn[i] = q4df_fc_f32_to_bf16(f32((i % 7) - 3) * 0.2 + 0.1)
		h_vn[i] = q4df_fc_f32_to_bf16(f32((i % 5) - 2) * 0.3 + 0.05)
	}
	mut h_knw := []u16{len: hd, init: q4df_fc_f32_to_bf16(1.0)}
	h_sids := [i32(0), i32(1)]
	h_rpos := [i32(0), i32(2)]
	d_kn := q4df_fc_alloc_copy_u16(h_kn)
	d_vn := q4df_fc_alloc_copy_u16(h_vn)
	d_kr := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(kv_ring_elems))
	d_vr := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(kv_ring_elems))
	d_knw := q4df_fc_alloc_copy_u16(h_knw)
	d_sids := q4df_fc_alloc_copy_i32(h_sids)
	d_rpos := q4df_fc_alloc_copy_i32(h_rpos)
	defer {
		free_device(d_kn)
		free_device(d_vn)
		free_device(d_kr)
		free_device(d_vr)
		free_device(d_knw)
		free_device(voidptr(d_sids))
		free_device(voidptr(d_rpos))
	}
	rc_kvr := dflash2_kv_ring_append_bf16(d_kn, d_vn, d_kr, d_vr, d_knw, d_sids, d_rpos, bsz, n_new, n_kvh, hd, rcap, f32(10000.0), f32(1e-6), stream)
	assert rc_kvr == 0
	assert stream_synchronize(stream) == 0
	mut h_kr_out := []u16{len: kv_ring_elems}
	mut h_vr_out := []u16{len: kv_ring_elems}
	assert memcpy_sync(h_kr_out.data, d_kr, u64(kv_ring_elems) * 2, 2) == 0
	assert memcpy_sync(h_vr_out.data, d_vr, u64(kv_ring_elems) * 2, 2) == 0
	// Check slot 0 positions 0..1 were written with finite values (no longer NaN poison)
	for pos in 0 .. n_new {
		for hh in 0 .. n_kvh {
			for d in 0 .. hd {
				idx := ((0 * rcap + pos) * n_kvh + hh) * hd + d
				assert q4df_fc_is_finite(q4df_fc_bf16_to_f32(h_kr_out[idx])), 'k_ring NaN at ${idx}'
				assert q4df_fc_is_finite(q4df_fc_bf16_to_f32(h_vr_out[idx])), 'v_ring NaN at ${idx}'
			}
		}
	}

	// 8. dflash2_tap_hc_mean_bf16 (bsz=2, rows=1, num_streams=4, hidden_dim=32, tap_slot=1, num_taps=2)
	th_bsz := 2
	th_rows := 1
	th_ns := 4
	th_hd := 32
	th_ntaps := 2
	mut h_streams := []f32{len: th_bsz * th_rows * th_ns * th_hd}
	for r in 0 .. th_bsz * th_rows {
		for s in 0 .. th_ns {
			for d in 0 .. th_hd {
				h_streams[(r * th_ns + s) * th_hd + d] = f32(r + 1) * 0.5 + f32(s) * 0.25 + f32(d) * 0.01
			}
		}
	}
	d_streams := q4df_fc_alloc_copy_f32(h_streams)
	d_tap_out := q4df_fc_alloc_copy_u16(q4df_fc_poison_u16(th_bsz * th_ntaps * th_hd))
	defer {
		free_device(voidptr(d_streams))
		free_device(d_tap_out)
	}
	rc_tap := dflash2_tap_hc_mean_bf16(d_streams, unsafe { nil }, d_tap_out, th_bsz, th_rows, th_ns, th_hd, 1, th_ntaps, stream)
	assert rc_tap == 0
	assert stream_synchronize(stream) == 0
	mut h_tap_out := []u16{len: th_bsz * th_ntaps * th_hd}
	assert memcpy_sync(h_tap_out.data, d_tap_out, u64(h_tap_out.len) * 2, 2) == 0
	for r in 0 .. th_bsz * th_rows {
		for d in 0 .. th_hd {
			mut sum := f32(0.0)
			for s in 0 .. th_ns {
				sum += h_streams[(r * th_ns + s) * th_hd + d]
			}
			want := sum / f32(th_ns)
			got := q4df_fc_bf16_to_f32(h_tap_out[(r * th_ntaps + 1) * th_hd + d])
			assert q4df_fc_is_finite(got) && math.abs(f64(got - want)) <= 0.03, 'tap_hc_mean mismatch r=${r} d=${d}: got=${got} want=${want}'
		}
	}

	// 9, 10, 11. dflash2_select_chain_bf16, dflash2_select_chain_f16, dflash2_select_tree_bf16
	sel_bsz := 1
	sel_bs := 4
	sel_v := 32
	sel_rank := 8
	sel_topk := 4
	mut h_log_f32 := []f32{len: sel_bsz * sel_bs * sel_v}
	mut h_log_f16 := []u16{len: sel_bsz * sel_bs * sel_v}
	for p in 0 .. sel_bs {
		for v in 0 .. sel_v {
			val := if v == (p + 3) { f32(6.0) } else { f32(0.1) * f32(v % 5) }
			h_log_f32[p * sel_v + v] = val
			h_log_f16[p * sel_v + v] = q4df_fc_f32_to_f16(val)
		}
	}
	mut h_ph := []u16{len: sel_bsz * sel_bs * sel_rank, init: q4df_fc_f32_to_bf16(0.1)}
	mut h_cb := []u16{len: sel_v * sel_rank, init: q4df_fc_f32_to_bf16(0.1)}
	h_rt := [i32(1)]
	d_log_f32 := q4df_fc_alloc_copy_f32(h_log_f32)
	d_log_f16 := q4df_fc_alloc_copy_u16(h_log_f16)
	d_ph := q4df_fc_alloc_copy_u16(h_ph)
	d_pcb := q4df_fc_alloc_copy_u16(h_cb)
	d_scb := q4df_fc_alloc_copy_u16(h_cb)
	d_rt := q4df_fc_alloc_copy_i32(h_rt)
	d_out_tok := q4df_fc_alloc_copy_i32(q4df_fc_poison_i32(sel_bsz * sel_bs))
	d_out_prob := q4df_fc_alloc_copy_f32(q4df_fc_poison_f32(sel_bsz * sel_bs))
	d_out_sq := q4df_fc_alloc_copy_f32(q4df_fc_poison_f32(sel_bsz * sel_bs))
	d_scratch := q4df_fc_alloc_zero(65536, stream)
	defer {
		free_device(voidptr(d_log_f32))
		free_device(d_log_f16)
		free_device(d_ph)
		free_device(d_pcb)
		free_device(d_scb)
		free_device(voidptr(d_rt))
		free_device(voidptr(d_out_tok))
		free_device(voidptr(d_out_prob))
		free_device(voidptr(d_out_sq))
		free_device(d_scratch)
	}
	rc_scb := dflash2_select_chain_bf16(d_log_f32, d_ph, d_pcb, d_scb, d_rt, d_out_tok, d_out_prob, d_out_sq, sel_bsz, sel_bs, sel_v, sel_rank, sel_topk, stream)
	assert rc_scb == 0
	assert stream_synchronize(stream) == 0
	mut h_tok_b := []i32{len: sel_bs}
	mut h_prob_b := []f32{len: sel_bs}
	assert memcpy_sync(h_tok_b.data, voidptr(d_out_tok), u64(sel_bs) * 4, 2) == 0
	assert memcpy_sync(h_prob_b.data, voidptr(d_out_prob), u64(sel_bs) * 4, 2) == 0
	for p in 0 .. sel_bs - 1 {
		pos := p + 1
		assert h_tok_b[p] == i32(pos + 3), 'select_chain_bf16 idx=${p} pos=${pos} got=${h_tok_b[p]} want=${pos + 3}'
		assert q4df_fc_is_finite(h_prob_b[p]) && h_prob_b[p] > 0.5
	}

	// Re-poison and run dflash2_select_chain_f16
	assert memcpy_sync(voidptr(d_out_tok), q4df_fc_poison_i32(sel_bs).data, u64(sel_bs) * 4, 1) == 0
	rc_scf := dflash2_select_chain_f16(d_log_f16, d_ph, d_pcb, d_scb, d_rt, d_out_tok, d_out_prob, d_out_sq, sel_bsz, sel_bs, sel_v, sel_rank, sel_topk, 1, d_scratch, stream)
	assert rc_scf == 0
	assert stream_synchronize(stream) == 0
	mut h_tok_f := []i32{len: sel_bs}
	assert memcpy_sync(h_tok_f.data, voidptr(d_out_tok), u64(sel_bs) * 4, 2) == 0
	for p in 0 .. sel_bs - 1 {
		pos := p + 1
		assert h_tok_f[p] == i32(pos + 3), 'select_chain_f16 idx=${p} pos=${pos} got=${h_tok_f[p]} want=${pos + 3}'
	}

	// dflash2_select_tree_bf16 & dflash2_select_tree_f16_mapped (#43)
	max_nodes := 8
	d_ttok := q4df_fc_alloc_copy_i32(q4df_fc_poison_i32(max_nodes))
	d_tpar := q4df_fc_alloc_copy_i32(q4df_fc_poison_i32(max_nodes))
	d_tscr := q4df_fc_alloc_copy_f32(q4df_fc_poison_f32(max_nodes))
	d_tcnt := q4df_fc_alloc_copy_i32([i32(0)])
	mut h_vmap := []i32{len: sel_v}
	for v in 0 .. sel_v {
		h_vmap[v] = i32(v)
	}
	d_vmap := q4df_fc_alloc_copy_i32(h_vmap)
	defer {
		free_device(voidptr(d_ttok))
		free_device(voidptr(d_tpar))
		free_device(voidptr(d_tscr))
		free_device(voidptr(d_tcnt))
		free_device(voidptr(d_vmap))
	}
	rc_st := dflash2_select_tree_bf16(d_log_f32, d_ph, d_pcb, d_scb, i32(1), d_ttok, d_tpar, d_tscr, unsafe { &int(voidptr(d_tcnt)) }, sel_bs, sel_v, sel_rank, sel_topk, max_nodes, 2, stream)
	assert rc_st == 0
	assert stream_synchronize(stream) == 0
	mut h_tcnt := [i32(0)]
	assert memcpy_sync(h_tcnt.data, voidptr(d_tcnt), 4, 2) == 0
	assert h_tcnt[0] >= 2 && h_tcnt[0] <= max_nodes, 'select_tree_bf16 count=${h_tcnt[0]}'

	// Re-poison and run dflash2_select_tree_f16_mapped
	assert memcpy_sync(voidptr(d_ttok), q4df_fc_poison_i32(max_nodes).data, u64(max_nodes) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_tpar), q4df_fc_poison_i32(max_nodes).data, u64(max_nodes) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_tscr), q4df_fc_poison_f32(max_nodes).data, u64(max_nodes) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_tcnt), [i32(0)].data, 4, 1) == 0
	rc_stm := dflash2_select_tree_f16_mapped(d_log_f16, d_ph, d_pcb, d_scb, i32(1), d_vmap, d_ttok, d_tpar, d_tscr, unsafe { &int(voidptr(d_tcnt)) }, sel_bs, sel_v, sel_v, sel_rank, sel_topk, max_nodes, 2, 1, d_scratch, stream)
	assert rc_stm == 0
	assert stream_synchronize(stream) == 0
	mut h_tcnt_m := [i32(0)]
	mut h_ttok_m := []i32{len: max_nodes}
	mut h_tscr_m := []f32{len: max_nodes}
	assert memcpy_sync(h_tcnt_m.data, voidptr(d_tcnt), 4, 2) == 0
	assert memcpy_sync(h_ttok_m.data, voidptr(d_ttok), u64(max_nodes) * 4, 2) == 0
	assert memcpy_sync(h_tscr_m.data, voidptr(d_tscr), u64(max_nodes) * 4, 2) == 0
	assert h_tcnt_m[0] >= 2 && h_tcnt_m[0] <= max_nodes, 'select_tree_f16_mapped count=${h_tcnt_m[0]}'
	for i in 0 .. int(h_tcnt_m[0]) {
		assert h_ttok_m[i] >= 0 && h_ttok_m[i] < i32(sel_v), 'select_tree_f16_mapped bad tok at ${i}: ${h_ttok_m[i]}'
		assert q4df_fc_is_finite(h_tscr_m[i]), 'select_tree_f16_mapped non-finite score at ${i}'
	}
}

// =============================================================================
// Source section: ffi_wave206c_gpu_test.v
// =============================================================================

fn w206c_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xFF) - 127 + 15
	mant := bits & 0x007FFFFF
	if exp <= 0 {
		if exp < -10 {
			return sign
		}
		m := (mant | 0x00800000) >> u32(1 - exp + 13)
		return sign | u16(m)
	}
	if exp >= 31 {
		return sign | u16(0x7C00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn w206c_f32_to_bf16(v f32) u16 {
	return u16(math.f32_bits(v) >> 16)
}

fn test_wave206c_dflash2_select_chain_banded_vocab_remap() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	defer {
		stream_destroy(stream)
	}

	bsz := 1
	block_size := 4
	n_draft := block_size - 1
	eff_vocab := 98688
	full_vocab := 248320
	band1_base := 98304
	band1_offset := 149632
	sel_rank := 8
	sel_topk := 4
	has_root_row := 0
	canary_n := 16
	canary_i32 := i32(0x13572468)
	canary_f32 := f32(54321.125)
	poison_i32 := i32(-999999)
	nan_f := f32(math.nan())

	// Target band-1 indices in [98304..98687] that must remap to [247936..248319].
	band1_targets := [band1_base + 0, band1_base + 191, band1_base + 383]
	mut h_logits_f16 := []u16{len: n_draft * eff_vocab, init: w206c_f32_to_f16(0.0)}
	for p in 0 .. n_draft {
		h_logits_f16[p * eff_vocab + band1_targets[p]] = w206c_f32_to_f16(12.0)
	}

	h_ph := []u16{len: bsz * block_size * sel_rank, init: w206c_f32_to_bf16(0.1)}
	h_cb := []u16{len: full_vocab * sel_rank, init: w206c_f32_to_bf16(0.05)}
	h_rt := [i32(42)]

	mut h_tok_poison := []i32{len: n_draft + canary_n, init: poison_i32}
	mut h_prob_poison := []f32{len: n_draft + canary_n, init: nan_f}
	mut h_sq_poison := []f32{len: n_draft + canary_n, init: nan_f}
	for c in 0 .. canary_n {
		h_tok_poison[n_draft + c] = canary_i32
		h_prob_poison[n_draft + c] = canary_f32
		h_sq_poison[n_draft + c] = canary_f32
	}

	d_logits_f16 := malloc_device(u64(h_logits_f16.len) * 2) or { panic(err) }
	d_ph := malloc_device(u64(h_ph.len) * 2) or { panic(err) }
	d_pcb := malloc_device(u64(h_cb.len) * 2) or { panic(err) }
	d_scb := malloc_device(u64(h_cb.len) * 2) or { panic(err) }
	d_rt := malloc_device(u64(h_rt.len) * 4) or { panic(err) }
	d_out_tok := malloc_device(u64(n_draft + canary_n) * 4) or { panic(err) }
	d_out_prob := malloc_device(u64(n_draft + canary_n) * 4) or { panic(err) }
	d_out_sq := malloc_device(u64(n_draft + canary_n) * 4) or { panic(err) }
	d_scratch := malloc_device(65536) or { panic(err) }
	defer {
		free_device(d_logits_f16)
		free_device(d_ph)
		free_device(d_pcb)
		free_device(d_scb)
		free_device(d_rt)
		free_device(d_out_tok)
		free_device(d_out_prob)
		free_device(d_out_sq)
		free_device(d_scratch)
	}

	assert memcpy_sync(d_logits_f16, h_logits_f16.data, u64(h_logits_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ph, h_ph.data, u64(h_ph.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_pcb, h_cb.data, u64(h_cb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_scb, h_cb.data, u64(h_cb.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_rt, h_rt.data, u64(h_rt.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memset_async(d_scratch, 0, 65536, stream) == 0

	// Law 33: poison outputs before eager launch.
	assert memcpy_sync(d_out_tok, h_tok_poison.data, u64(h_tok_poison.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out_prob, h_prob_poison.data, u64(h_prob_poison.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out_sq, h_sq_poison.data, u64(h_sq_poison.len) * 4, cuda_memcpy_host_to_device) == 0

	rc_eager := unsafe {
		dflash2_select_chain_f16_mapped(d_logits_f16, d_ph, d_pcb, d_scb, &i32(d_rt),
			nil, &i32(d_out_tok), &f32(d_out_prob), &f32(d_out_sq), bsz, block_size,
			eff_vocab, full_vocab, sel_rank, sel_topk, has_root_row, d_scratch, stream)
	}
	assert rc_eager == 0, 'wave206c eager dflash2_select_chain_f16_mapped failed: rc=${rc_eager}'
	assert stream_synchronize(stream) == 0

	mut eager_tok := []i32{len: n_draft + canary_n}
	mut eager_prob := []f32{len: n_draft + canary_n}
	mut eager_sq := []f32{len: n_draft + canary_n}
	assert memcpy_sync(eager_tok.data, d_out_tok, u64(eager_tok.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(eager_prob.data, d_out_prob, u64(eager_prob.len) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(eager_sq.data, d_out_sq, u64(eager_sq.len) * 4, cuda_memcpy_device_to_host) == 0

	for c in 0 .. canary_n {
		assert eager_tok[n_draft + c] == canary_i32, 'wave206c eager tok canary corrupted c=${c}'
		assert eager_prob[n_draft + c] == canary_f32, 'wave206c eager prob canary corrupted c=${c}'
		assert eager_sq[n_draft + c] == canary_f32, 'wave206c eager sq canary corrupted c=${c}'
	}
	for p in 0 .. n_draft {
		want_tok := i32(band1_targets[p] + band1_offset)
		assert eager_tok[p] == want_tok, 'wave206c band-1 remap failed p=${p}: got=${eager_tok[p]} want=${want_tok}'
		assert !math.is_nan(eager_prob[p]) && !math.is_inf(eager_prob[p], 0) && eager_prob[p] > 0.5, 'wave206c band-1 prob invalid p=${p}: prob=${eager_prob[p]}'
		assert !math.is_nan(eager_sq[p]) && !math.is_inf(eager_sq[p], 0) && eager_sq[p] > 0.0, 'wave206c band-1 sum_sq invalid p=${p}: sq=${eager_sq[p]}'
	}

	// 3 consecutive CUDA-graph replays asserting bit-exactness with eager output.
	assert stream_begin_capture(stream) == 0
	rc_cap := unsafe {
		dflash2_select_chain_f16_mapped(d_logits_f16, d_ph, d_pcb, d_scb, &i32(d_rt),
			nil, &i32(d_out_tok), &f32(d_out_prob), &f32(d_out_sq), bsz, block_size,
			eff_vocab, full_vocab, sel_rank, sel_topk, has_root_row, d_scratch, stream)
	}
	assert rc_cap == 0, 'wave206c graph capture failed: rc=${rc_cap}'
	mut gr := Graph(unsafe { nil })
	mut ex := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	defer {
		graph_destroy_pair(gr, ex)
	}

	for rep in 0 .. 3 {
		assert memcpy_sync(d_out_tok, h_tok_poison.data, u64(h_tok_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out_prob, h_prob_poison.data, u64(h_prob_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out_sq, h_sq_poison.data, u64(h_sq_poison.len) * 4, cuda_memcpy_host_to_device) == 0
		assert graph_launch(ex, stream) == 0
		assert stream_synchronize(stream) == 0

		mut g_tok := []i32{len: n_draft + canary_n}
		mut g_prob := []f32{len: n_draft + canary_n}
		mut g_sq := []f32{len: n_draft + canary_n}
		assert memcpy_sync(g_tok.data, d_out_tok, u64(g_tok.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(g_prob.data, d_out_prob, u64(g_prob.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(g_sq.data, d_out_sq, u64(g_sq.len) * 4, cuda_memcpy_device_to_host) == 0

		for c in 0 .. canary_n {
			assert g_tok[n_draft + c] == canary_i32, 'wave206c graph tok canary corrupted rep=${rep} c=${c}'
			assert g_prob[n_draft + c] == canary_f32, 'wave206c graph prob canary corrupted rep=${rep} c=${c}'
			assert g_sq[n_draft + c] == canary_f32, 'wave206c graph sq canary corrupted rep=${rep} c=${c}'
		}
		for p in 0 .. n_draft {
			assert g_tok[p] == eager_tok[p], 'wave206c graph tok mismatch rep=${rep} p=${p}'
			assert math.f32_bits(g_prob[p]) == math.f32_bits(eager_prob[p]), 'wave206c graph prob mismatch rep=${rep} p=${p}'
			assert math.f32_bits(g_sq[p]) == math.f32_bits(eager_sq[p]), 'wave206c graph sq mismatch rep=${rep} p=${p}'
		}
	}
}

// =============================================================================
// Source section: ffi_wave209a_gpu_test.v
// =============================================================================

const w209a_bf16_nan = u16(0x7fc0)
const w209a_canary = u16(0x5a5a)
const w209a_canary_len = 64

fn w209a_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	return u16((u + u32(0x7fff) + ((u >> 16) & u32(1))) >> 16)
}

fn w209a_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn w209a_rel_l2_bf16(a []u16, b []u16) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i in 0 .. a.len {
		va := f64(w209a_bf16_to_f32(a[i]))
		vb := f64(w209a_bf16_to_f32(b[i]))
		d := va - vb
		num += d * d
		den += vb * vb
	}
	if den <= 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn test_wave209a_dflash2_dynamic_conv_res_rmsnorm_bf16_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer { stream_destroy(stream) }

	hdim := 2048
	gsize := 16
	ksz := 2
	n_groups := hdim / gsize
	eps := f32(1e-6)

	for bs in [1, 4, 8] {
		bsz := 1
		n_elems := bsz * bs * hdim
		total_with_canary := n_elems + w209a_canary_len

		mut h_xin := []u16{len: n_elems}
		mut h_res_init := []u16{len: total_with_canary}
		mut h_norm_w := []u16{len: hdim}
		mut h_base_k := []u16{len: 2 * ksz * hdim}
		mut h_dyn := []u16{len: bsz * bs * 2 * ksz * n_groups}
		for i in 0 .. n_elems {
			h_xin[i] = w209a_f32_to_bf16(f32(((i * 17 + 3) % 29) - 14) * 0.05)
			h_res_init[i] = w209a_f32_to_bf16(f32(((i * 13 + 7) % 23) - 11) * 0.07)
		}
		for i in n_elems .. total_with_canary {
			h_res_init[i] = w209a_canary
		}
		for i in 0 .. hdim {
			h_norm_w[i] = w209a_f32_to_bf16(0.75 + f32(i % 19) * 0.02)
		}
		for i in 0 .. h_base_k.len {
			h_base_k[i] = w209a_f32_to_bf16(f32(((i * 7 + 1) % 15) - 7) * 0.04)
		}
		for i in 0 .. h_dyn.len {
			h_dyn[i] = w209a_f32_to_bf16(f32(((i * 11 + 5) % 13) - 6) * 0.03)
		}

		// Poison norm_out with BF16 NaN (Law 33) + trailing canaries
		mut h_poison := []u16{len: total_with_canary, init: w209a_bf16_nan}
		for i in n_elems .. total_with_canary {
			h_poison[i] = w209a_canary
		}

		d_xin := malloc_device(u64(h_xin.len) * 2) or { panic(err.msg()) }
		d_base_k := malloc_device(u64(h_base_k.len) * 2) or { panic(err.msg()) }
		d_dyn := malloc_device(u64(h_dyn.len) * 2) or { panic(err.msg()) }
		d_norm_w := malloc_device(u64(h_norm_w.len) * 2) or { panic(err.msg()) }
		d_res_fused := malloc_device(u64(total_with_canary) * 2) or { panic(err.msg()) }
		d_out_fused := malloc_device(u64(total_with_canary) * 2) or { panic(err.msg()) }
		d_conv_ref := malloc_device(u64(n_elems) * 2) or { panic(err.msg()) }
		d_res_ref := malloc_device(u64(n_elems) * 2) or { panic(err.msg()) }
		d_out_ref := malloc_device(u64(n_elems) * 2) or { panic(err.msg()) }

		assert memcpy_sync(d_xin, h_xin.data, u64(h_xin.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_base_k, h_base_k.data, u64(h_base_k.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dyn, h_dyn.data, u64(h_dyn.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_norm_w, h_norm_w.data, u64(h_norm_w.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_res_fused, h_res_init.data, u64(total_with_canary) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_out_fused, h_poison.data, u64(total_with_canary) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_res_ref, h_res_init.data, u64(n_elems) * 2, cuda_memcpy_host_to_device) == 0

		// Unfused reference: dynamic_conv(side=1) + rmsnorm_f16(add_residual=1, dtype=2)
		assert dflash2_dynamic_conv_bf16(d_xin, d_base_k, d_dyn, d_conv_ref, bsz, bs, hdim, gsize, ksz, 1, stream) == 0
		assert rmsnorm_f16(d_conv_ref, d_norm_w, d_res_ref, d_out_ref, i32(bsz * bs), i32(hdim), eps, 1, 2, stream) == 0

		// Fused kernel under test
		assert dflash2_dynamic_conv_res_rmsnorm_bf16(d_xin, d_base_k, d_dyn, d_res_fused, d_norm_w, d_out_fused, bsz, bs, hdim, gsize, ksz, 1, eps, stream) == 0
		assert stream_synchronize(stream) == 0

		mut h_res_ref_out := []u16{len: n_elems}
		mut h_out_ref_out := []u16{len: n_elems}
		mut h_res_fused_out := []u16{len: total_with_canary}
		mut h_out_fused_out := []u16{len: total_with_canary}
		assert memcpy_sync(h_res_ref_out.data, d_res_ref, u64(n_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_out_ref_out.data, d_out_ref, u64(n_elems) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_res_fused_out.data, d_res_fused, u64(total_with_canary) * 2, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_out_fused_out.data, d_out_fused, u64(total_with_canary) * 2, cuda_memcpy_device_to_host) == 0

		// Check trailing canaries intact
		for i in n_elems .. total_with_canary {
			assert h_res_fused_out[i] == w209a_canary, 'residual_io canary clobbered at ${i} (rows=${bs})'
			assert h_out_fused_out[i] == w209a_canary, 'norm_out canary clobbered at ${i} (rows=${bs})'
		}
		// Check finite (Law 33 NaN poison overwritten) and parity rel_l2 < 5e-3
		for i in 0 .. n_elems {
			assert !math.is_nan(f64(w209a_bf16_to_f32(h_out_fused_out[i]))), 'NaN left in norm_out at ${i} (rows=${bs})'
		}
		rel_res := w209a_rel_l2_bf16(h_res_fused_out[..n_elems], h_res_ref_out)
		rel_out := w209a_rel_l2_bf16(h_out_fused_out[..n_elems], h_out_ref_out)
		assert rel_res < 5e-3, 'residual rel_l2=${rel_res} >= 5e-3 (rows=${bs})'
		assert rel_out < 5e-3, 'norm_out rel_l2=${rel_out} >= 5e-3 (rows=${bs})'

		// 3x bit-exact CUDA graph replays
		assert stream_begin_capture(stream) == 0
		assert dflash2_dynamic_conv_res_rmsnorm_bf16(d_xin, d_base_k, d_dyn, d_res_fused, d_norm_w, d_out_fused, bsz, bs, hdim, gsize, ksz, 1, eps, stream) == 0
		mut gr := Graph(unsafe { nil })
		mut ex := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
		assert ex != unsafe { nil }
		for _ in 0 .. 3 {
			assert memcpy_sync(d_res_fused, h_res_init.data, u64(total_with_canary) * 2, cuda_memcpy_host_to_device) == 0
			assert memcpy_sync(d_out_fused, h_poison.data, u64(total_with_canary) * 2, cuda_memcpy_host_to_device) == 0
			assert graph_launch(ex, stream) == 0
			assert stream_synchronize(stream) == 0
			mut h_res_g := []u16{len: total_with_canary}
			mut h_out_g := []u16{len: total_with_canary}
			assert memcpy_sync(h_res_g.data, d_res_fused, u64(total_with_canary) * 2, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(h_out_g.data, d_out_fused, u64(total_with_canary) * 2, cuda_memcpy_device_to_host) == 0
			for i in 0 .. total_with_canary {
				assert h_res_g[i] == h_res_fused_out[i], 'graph replay residual mismatch at ${i} (rows=${bs})'
				assert h_out_g[i] == h_out_fused_out[i], 'graph replay norm_out mismatch at ${i} (rows=${bs})'
			}
		}
		graph_destroy_pair(gr, ex)

		free_device(d_xin)
		free_device(d_base_k)
		free_device(d_dyn)
		free_device(d_norm_w)
		free_device(d_res_fused)
		free_device(d_out_fused)
		free_device(d_conv_ref)
		free_device(d_res_ref)
		free_device(d_out_ref)
	}
}
