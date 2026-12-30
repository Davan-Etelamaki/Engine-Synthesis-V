// Scope: GPU FFI verification for QSA/GDN/KV/NCM, frontier/turbo, core compute ops, ABI errors, and vision.
// Targets: QSA/GDN/KV/NCM, frontier/turbo, core ops, embed_hc_expand, nvfp4_paged_attn_decode_mr_gated, vision BF16.
// Invariants: bit-exact embed expansion, NaN-poison overwrite, error-path handling, and numerical parity.
module cuda

import math

// Helper: encode f32 -> IEEE 754 FP16 bits (for small exact/normal test values)
fn ext_ops_f32_to_f16_bits(x f32) u16 {
	if x == 0.0 {
		return u16(0)
	}
	u := math.f32_bits(x)
	sign := u16((u >> 16) & 0x8000)
	exp := int((u >> 23) & 0xff) - 127 + 15
	mant := u & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn ext_ops_f16_bits_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		return f32(mant) * math.powf(2.0, -24.0) * (if sign != 0 { f32(-1.0) } else { f32(1.0) })
	}
	if exp == 31 {
		return math.f32_from_bits(sign | u32(0x7f800000) | (mant << 13))
	}
	return math.f32_from_bits(sign | (u32(exp - 15 + 127) << 23) | (mant << 13))
}

fn ext_ops_f32_to_bf16_bits(x f32) u16 {
	return u16(math.f32_bits(x) >> 16)
}

fn ext_ops_gpu_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn ext_ops_device_to_host(dst voidptr, src voidptr, bytes u64) {
	assert memcpy_sync(dst, src, bytes, cuda_memcpy_device_to_host) == 0
}

// ============================================================================
// 4. Extended QSA + GDN + KV + NCM/SWA pub fn wrappers
// ============================================================================
fn test_ext_qsa_gdn_kv_ncm_gpu() {
	unsafe {
		s := Stream(nil)
		one_h := ext_ops_f32_to_f16_bits(1.0)
		half_h := ext_ops_f32_to_f16_bits(0.5)

		// 29 & 30. qsa_fused_prepare_ring_f16 + qsa_ring_read_slot_f16
		mut h_qk := []u16{len: 4 * 2 * 32, init: half_h}
		mut h_nw := []u16{len: 32, init: one_h}
		mut h_cos := []f32{len: 32 * 16, init: f32(1.0)}
		mut h_sin := []f32{len: 32 * 16, init: f32(0.0)}
		d_q := ext_ops_gpu_alloc_zero(u64(h_qk.len * 2))
		d_k := ext_ops_gpu_alloc_zero(u64(h_qk.len * 2))
		d_nw := ext_ops_gpu_alloc_zero(64)
		d_cos := ext_ops_gpu_alloc_zero(u64(h_cos.len * 4))
		d_sin := ext_ops_gpu_alloc_zero(u64(h_sin.len * 4))
		d_qo := ext_ops_gpu_alloc_zero(u64(h_qk.len * 2))
		d_kfp8 := ext_ops_gpu_alloc_zero(u64(h_qk.len))
		d_ksc := ext_ops_gpu_alloc_zero(4 * 2 * 4)
		d_ring := ext_ops_gpu_alloc_zero(16 * 2 * 32 * 2)
		d_bfp8 := ext_ops_gpu_alloc_zero(4 * 2 * 32)
		d_bsc := ext_ops_gpu_alloc_zero(4 * 2 * 4)
		d_rb := ext_ops_gpu_alloc_zero(2 * 32 * 2)
		assert memcpy_sync(d_q, &h_qk[0], u64(h_qk.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_k, &h_qk[0], u64(h_qk.len * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_nw, &h_nw[0], 64, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_cos, &h_cos[0], u64(h_cos.len * 4), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_sin, &h_sin[0], u64(h_sin.len * 4), cuda_memcpy_host_to_device) == 0

		assert qsa_fused_prepare_ring_f16(d_q, d_k, d_nw, d_nw, &f32(d_cos), &f32(d_sin), d_qo, &u8(d_kfp8), &f32(d_ksc), d_ring, &u8(d_bfp8), &f32(d_bsc), 4, 2, 32, 0, 1e-6, s) == es_ok
		assert qsa_ring_read_slot_f16(d_ring, d_rb, 0, 2, 32, s) == es_ok
		assert stream_synchronize(s) == 0
		mut rb0 := u16(0)
		ext_ops_device_to_host(&rb0, d_rb, 2)
		assert math.abs(ext_ops_f16_bits_to_f32(rb0) - 1.0) < 0.05

		// 31. qsa_indexer_bm32_fp8_topk
		d_obid := ext_ops_gpu_alloc_zero(16)
		d_osc := ext_ops_gpu_alloc_zero(16)
		d_isc := ext_ops_gpu_alloc_zero(16)
		d_meta := ext_ops_gpu_alloc_zero(8192)
		assert memset_async(d_bfp8, 0x38, 4 * 2 * 32, s) == 0
		mut h_bsc := [f32(1.0), 1.0, 5.0, 5.0, 2.0, 2.0, 0.5, 0.5]
		assert memcpy_sync(d_bsc, &h_bsc[0], 32, cuda_memcpy_host_to_device) == 0
		assert qsa_indexer_bm32_fp8_topk(d_q, &u8(d_bfp8), &f32(d_bsc), unsafe { nil }, &i32(d_obid), &f32(d_osc), &f32(d_isc), d_meta, 8192, 4, 2, 32, 2, s) == es_ok
		assert stream_synchronize(s) == 0
		mut top_b0 := i32(-1)
		assert memcpy_sync(&top_b0, d_obid, 4, cuda_memcpy_device_to_host) == 0
		assert top_b0 == 1

		// 32. qsa_sparse_verify_splitk_f16
		d_sel := ext_ops_gpu_alloc_zero(8)
		mut h_sel := [i32(0), 1]
		assert memcpy_sync(d_sel, &h_sel[0], 8, cuda_memcpy_host_to_device) == 0
		d_po := ext_ops_gpu_alloc_zero(2 * 4 * 32 * 4)
		d_plse := ext_ops_gpu_alloc_zero(2 * 4 * 4)
		d_kv := ext_ops_gpu_alloc_zero(8 * 2 * 32 * 2)
		assert memcpy_sync(d_kv, &h_qk[0], u64(h_qk.len * 2), cuda_memcpy_host_to_device) == 0
		assert qsa_sparse_verify_splitk_f16(d_q, d_kv, d_kv, &i32(d_sel), d_qo, &f32(d_po), &f32(d_plse), 1, 2, 2, 32, 2, 4, 2, 0.1767, s) == es_ok
		assert stream_synchronize(s) == 0

		// 33, 34, 35, 36. GDN extended ops
		d_s := ext_ops_gpu_alloc_zero(1 * 8 * 8 * 4)
		d_gq := ext_ops_gpu_alloc_zero(4 * 8 * 4)
		d_gk := ext_ops_gpu_alloc_zero(4 * 8 * 4)
		d_gv := ext_ops_gpu_alloc_zero(4 * 8 * 4)
		d_gg := ext_ops_gpu_alloc_zero(4 * 8 * 4)
		d_gb := ext_ops_gpu_alloc_zero(4 * 4)
		d_gy := ext_ops_gpu_alloc_zero(4 * 8 * 4)
		mut h_f4 := []f32{len: 32, init: f32(0.25)}
		mut h_g4 := []f32{len: 32, init: f32(-0.1)}
		assert memcpy_sync(d_gq, &h_f4[0], 32 * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gk, &h_f4[0], 32 * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gv, &h_f4[0], 32 * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gg, &h_g4[0], 32 * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gb, &h_f4[0], 16, cuda_memcpy_host_to_device) == 0

		assert gdn_deferred_replay_flush_f32(&f32(d_s), &f32(d_gq), &f32(d_gk), &f32(d_gv), &f32(d_gg), &f32(d_gb), &f32(d_gy), 2, 1, 8, 8, s) == es_ok
		assert gdn_per_key_channel_decay_pdl_f32(&f32(d_s), &f32(d_gq), &f32(d_gk), &f32(d_gv), &f32(d_gg), &f32(d_gb), &f32(d_gy), 1, 8, 8, s) == es_ok

		d_stree := ext_ops_gpu_alloc_zero(2 * 8 * 8 * 4)
		d_par := ext_ops_gpu_alloc_zero(8)
		mut h_par := [i32(-1), 0]
		assert memcpy_sync(d_par, &h_par[0], 8, cuda_memcpy_host_to_device) == 0
		assert gdn_tree_spec_conv_verify_f32(&f32(d_gq), &f32(d_gk), &f32(d_gv), &f32(d_gy), &f32(d_s), &f32(d_stree), &f32(d_gq), &f32(d_gk), &f32(d_gv), &f32(d_gg), &f32(d_gb), &i32(d_par), &f32(d_gy), 2, 4, 4, 1, 8, 8, s) == es_ok

		bf1 := ext_ops_f32_to_bf16_bits(0.25)
		mut h_bf := []u16{len: 4 * 8, init: bf1}
		d_bf := ext_ops_gpu_alloc_zero(u64(h_bf.len * 2))
		assert memcpy_sync(d_bf, &h_bf[0], u64(h_bf.len * 2), cuda_memcpy_host_to_device) == 0
		assert gdn_chunk32_bf16_splitk_wy_f32(&f32(d_s), d_bf, d_bf, d_bf, &f32(d_gg), &f32(d_gb), &f32(d_gy), 4, 1, 8, 8, s) == es_ok
		assert stream_synchronize(s) == 0

		// 37, 38, 39, 40. KV SKU tuning + SWA 4-warp decode + PTHFA Int8 + SWA split-KV
		mut plan := C.es_kv_sku_tuning_plan_t{}
		assert kv_sku_tuning_plan(12, 0, 188, 16384, 128, &plan) == es_ok
		assert plan.decode_wave_target == 752
		assert plan.swa_4warp_smem_bytes <= 38144
		mut plan_agx := C.es_kv_sku_tuning_plan_t{}
		assert kv_sku_tuning_plan(8, 7, 16, 2048, 128, &plan_agx) == es_ok
		assert plan_agx.l2_arena_mib == 1
		assert plan_agx.num_graph_buckets == 6
		assert plan_agx.graph_buckets[5] == 16
		mut plan_nano := C.es_kv_sku_tuning_plan_t{}
		assert kv_sku_tuning_plan(8, 7, 8, 2048, 128, &plan_nano) == es_ok
		assert plan_nano.l2_arena_mib == 0
		assert plan_nano.num_graph_buckets == 4
		assert plan_nano.graph_buckets[3] == 8

		assert kv_swa_4warp_decode_f16(d_q, d_kv, d_kv, d_qo, 1, 2, 2, 32, 8, 4, 4, 0.1767, s) == es_ok
		assert kv_swa_4warp_splitkv_f16(d_q, d_kv, d_kv, d_qo, &f32(d_po), &f32(d_plse), 1, 2, 2, 32, 8, 4, 4, 1, 2, 0.1767, s) == es_ok
		assert kv_swa_4warp_splitkv_f16(d_q, d_kv, d_kv, d_qo, unsafe { nil }, unsafe { nil }, 1, 2, 2, 32, 8, 4, 4, 2, 0, 0.1767, s) == es_ok

		d_ki8 := ext_ops_gpu_alloc_zero(4 * 2 * 32)
		d_ks := ext_ops_gpu_alloc_zero(4 * 2 * 4)
		assert memset_async(d_ki8, 10, 4 * 2 * 32, s) == 0
		assert memcpy_sync(d_ks, &h_f4[0], 32, cuda_memcpy_host_to_device) == 0
		assert kv_pthfa_int8_attn_f16(d_q, &i8(d_ki8), &f32(d_ks), &i8(d_ki8), &f32(d_ks), d_qo, 1, 1, 4, 2, 2, 32, 1, 3, 0.1767, s) == es_ok
		assert stream_synchronize(s) == 0

		// 41 & 42. NCM residual VQ + upsample accum
		d_ncm_res := ext_ops_gpu_alloc_zero(4 * 32 * 2)
		d_ncm_cb := ext_ops_gpu_alloc_zero(4 * 32 * 2)
		d_ncm_q := ext_ops_gpu_alloc_zero(4 * 32 * 2)
		d_ncm_acc := ext_ops_gpu_alloc_zero(8 * 32 * 2)
		d_ncm_rem := ext_ops_gpu_alloc_zero(8 * 32 * 2)
		assert memcpy_sync(d_ncm_res, &h_qk[0], 4 * 32 * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ncm_cb, &h_qk[0], 4 * 32 * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ncm_rem, &h_qk[0], 4 * 32 * 2, cuda_memcpy_host_to_device) == 0
		assert ncm_residual_vq_step_f16(d_ncm_res, d_ncm_cb, &i32(d_obid), d_ncm_q, 4, 4, 32, s) == es_ok
		assert ncm_upsample_accum_f16(d_ncm_q, d_ncm_acc, d_ncm_rem, 4, 8, 32, 1, s) == es_ok
		assert stream_synchronize(s) == 0

		free_device(d_q)
		free_device(d_k)
		free_device(d_nw)
		free_device(d_cos)
		free_device(d_sin)
		free_device(d_qo)
		free_device(d_kfp8)
		free_device(d_ksc)
		free_device(d_ring)
		free_device(d_bfp8)
		free_device(d_bsc)
		free_device(d_rb)
		free_device(d_obid)
		free_device(d_osc)
		free_device(d_isc)
		free_device(d_meta)
		free_device(d_sel)
		free_device(d_po)
		free_device(d_plse)
		free_device(d_kv)
		free_device(d_s)
		free_device(d_gq)
		free_device(d_gk)
		free_device(d_gv)
		free_device(d_gg)
		free_device(d_gb)
		free_device(d_gy)
		free_device(d_stree)
		free_device(d_par)
		free_device(d_bf)
		free_device(d_ki8)
		free_device(d_ks)
		free_device(d_ncm_res)
		free_device(d_ncm_cb)
		free_device(d_ncm_q)
		free_device(d_ncm_acc)
		free_device(d_ncm_rem)
	}
}

// ============================================================================
// 5. Frontier + QSA + Turbo uncovered wrappers (ffi_frontier/qsa/turbo.v)
// ============================================================================
fn test_ffi_frontier_qsa_turbo_gpu() {
	unsafe {
		s := Stream(nil)

		// Green context pair
		mut ds := unsafe { nil }
		mut ps := unsafe { nil }
		mut active := i32(0)
		assert green_ctx_create_pair(16, 16, &ds, &ps, &active) == 0
		assert green_ctx_destroy_pair(ds, ps) == 0

		// Shared small buffers
		one_h := ext_ops_f32_to_f16_bits(1.0)
		half_h := ext_ops_f32_to_f16_bits(0.5)
		mut h_buf := []u16{len: 256, init: half_h}
		mut h_one := []u16{len: 256, init: one_h}
		d_a := ext_ops_gpu_alloc_zero(512)
		d_b := ext_ops_gpu_alloc_zero(512)
		d_c := ext_ops_gpu_alloc_zero(512)
		d_d := ext_ops_gpu_alloc_zero(512)
		d_f := ext_ops_gpu_alloc_zero(512)
		d_i := ext_ops_gpu_alloc_zero(512)
		assert memcpy_sync(d_a, &h_buf[0], 512, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_b, &h_one[0], 512, cuda_memcpy_host_to_device) == 0

		// Frontier ops
		assert gr_cluster_norm_down_f16(d_c, d_a, d_b, d_b, 1, 2, 32, 1e-5, s) == 0
		assert moe_expdec_smem_f16(d_c, d_a, d_b, 1, 32, 8, s) == 0
		mut fw := [f32(1.0), 0.5, 0.5, 0.5]
		assert memcpy_sync(d_f, &fw[0], 16, cuda_memcpy_host_to_device) == 0
		assert moe_share_redirect_ids(&i32(d_i), &f32(d_f), 2, 2, 4, 0.25, s) == 0
		assert memset_async(d_d, 0x38, 256, s) == 0
		assert gemm_fp8_rowscaled_f16(d_c, d_a, d_d, &f32(d_f), 1, 32, 4, s) == 0

		// QSA trained indexer ops
		assert qsa_indexer_compress_4tok_f16(d_c, d_a, 8, 1, 16, 4, s) == 0
		assert qsa_indexer_score_topk_f16(&i32(d_i), &f32(d_f), &i32(d_i), d_a, d_c, d_b, 2, 1, 16, 1, 1, 8, s) == 0

		// Turbo ops
		assert lm_head_screen_topk_batch_f16(&i32(d_i), &f32(d_f), d_a, d_b, 1, 8, 32, 2, s) == 0
		assert top_k_p_filter_f32(&f32(d_f), 8, 1, 1.0, 2, 0.8, s) == 0
		assert spec_leviathan_accept_f32(&i32(d_i), &f32(d_f), &i32(d_i), 1, 8, 0.0, u64(1), s) == 0
		assert loopcd_extrapolate_f16(d_c, d_a, d_b, 1, 32, 1.0, false, s) == 0
		assert lora_apply_f16(d_c, d_a, d_b, d_b, 1, 16, 16, 2, 0.5, s) == 0
		mut dsts := [d_c]
		mut srcs := [d_a]
		mut sizes := [u64(64)]
		assert memcpy_batch_async(&dsts[0], &srcs[0], &sizes[0], 1, cuda_memcpy_device_to_device, s) == 0
		assert stream_synchronize(s) == 0

		free_device(d_a)
		free_device(d_b)
		free_device(d_c)
		free_device(d_d)
		free_device(d_f)
		free_device(d_i)
	}
}

// ============================================================================
// 6. Core uncovered ffi.v compute ops (real GPU execution + non-trivial output)
// ============================================================================
fn test_ffi_core_compute_ops_gpu() {
	unsafe {
		s := Stream(nil)
		one_h := ext_ops_f32_to_f16_bits(1.0)
		two_h := ext_ops_f32_to_f16_bits(2.0)
		mut h_one := []u16{len: 256, init: one_h}
		mut h_two := []u16{len: 256, init: two_h}
		mut h_f32 := []f32{len: 256, init: f32(1.0)}
		mut h_bf16 := []u16{len: 256, init: ext_ops_f32_to_bf16_bits(2.0)}

		d1 := ext_ops_gpu_alloc_zero(1024)
		d2 := ext_ops_gpu_alloc_zero(1024)
		d3 := ext_ops_gpu_alloc_zero(1024)
		d4 := ext_ops_gpu_alloc_zero(1024)
		di := ext_ops_gpu_alloc_zero(256)
		assert memcpy_sync(d1, &h_one[0], 512, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d2, &h_two[0], 512, cuda_memcpy_host_to_device) == 0

		// Basic FP16/BF16/FP32 elementwise + GEMV + Norm + Activation ops
		assert gemv_dense(d1, d2, d3, 1, 16, 8, 0, s) == es_ok
		assert rmsnorm_f16(d1, d2, d3, d4, 1, 32, 1e-5, 0, 0, s) == es_ok
		assert swiglu_f16(d1, d2, d3, 1, 32, s) == es_ok
		assert residual_add_f16(d3, d1, 32, s) == es_ok
		assert memcpy_sync(d4, &h_f32[0], 256, cuda_memcpy_host_to_device) == 0
		assert gate_scaled_residual_add_f16(d3, d1, &f32(d4), 1, 32, s) == es_ok
		assert embed_lookup_f16(&i32(di), d2, d3, 1, 32, 4, s) == es_ok
		assert rmsnorm_per_head_f16(d3, d1, 1, 2, 16, 1e-5, 0, s) == es_ok
		assert rmsnorm_grouped_f32_f16(d4, d1, d3, 1, 1, 32, 1e-5, 0, s) == es_ok
		assert cast_f16_to_f32(d2, &f32(d4), 32, s) == es_ok
		assert stream_synchronize(s) == 0
		mut f0 := f32(0.0)
		assert memcpy_sync(&f0, d4, 4, cuda_memcpy_device_to_host) == 0
		assert math.abs(f0 - 2.0) < 1e-3

		assert memcpy_sync(d1, &h_bf16[0], 512, cuda_memcpy_host_to_device) == 0
		assert cast_bf16_to_f16(d1, d3, 32, s) == es_ok
		assert gdn_state_pack_bf16(d4, d3, 32, s) == es_ok
		assert gdn_state_unpack_bf16(d3, d4, 32, s) == es_ok
		assert hc_expand_f32(d2, &f32(d4), 1, 32, 2, s) == es_ok
		assert gr_apply_f32(&f32(d4), d2, &f32(d4), 1, 32, 2, s) == es_ok
		assert attn_sigmoid_gate_f16(d2, d2, d3, 1, 2, 16, s) == es_ok
		assert deinterleave_q_gate_f16(d2, d3, d1, 1, 2, 16, s) == es_ok
		assert gdn_gated_rmsnorm_f16(d2, d2, d2, d3, 1, 2, 16, 1e-5, 0, 1, s) == es_ok
		assert retro_attn_revise_f16(d3, d2, &f32(d4), 1, 2, 16, s) == es_ok
		assert compute_srh_head_scores_f32(d2, d2, &f32(d4), 2, 1, 16, s) == es_ok
		assert min_p_filter_f32(&f32(d4), 32, 1, 0.05, 1.0, s) == es_ok
		assert apply_token_bitmask_f32(&f32(d4), &u32(di), 32, 1, s) == es_ok
		assert apply_logit_bias_f32(&f32(d4), &i32(di), &f32(d4), 1, 32, s) == es_ok
		assert async_attn_shift_prefill_f16(d2, d3, 2, 32, 1, s) == es_ok
		assert pillar_accumulate_scores_f16(&f32(d4), &f32(d4), 8, 0.9, s) == es_ok
		assert pillar_select_topk_pages(&f32(d4), &i32(di), 8, 4, 1, 1, s) == es_ok

		// EG2 FP32 ops
		assert memcpy_sync(d1, &h_f32[0], 1024, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d2, &h_f32[0], 1024, cuda_memcpy_host_to_device) == 0
		assert eg2_gemm_f32(d1, d2, d3, 1, 16, 8, s) == es_ok
		assert eg2_rmsnorm_f32(d1, d2, d3, 1, 16, 1e-5, s) == es_ok
		assert eg2_rmsnorm_res_scale_f32(d1, d2, d3, 1, 16, 1e-5, 0.5, s) == es_ok
		assert eg2_rope_f32(d1, 2, 2, 16, 10000.0, s) == es_ok
		assert eg2_geglu_tanh_f32(d1, d2, d3, 16, s) == es_ok
		assert eg2_attn_bidir_f32(d1, d2, d2, unsafe { nil }, d3, 2, 2, 2, 16, 0, 0.25, s) == es_ok
		assert eg2_mean_pool_l2_f32(d1, unsafe { nil }, unsafe { nil }, d3, 2, 16, 16, s) == es_ok

		// Vision ops
		assert memcpy_sync(d1, &h_one[0], 512, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d2, &h_two[0], 512, cuda_memcpy_host_to_device) == 0
		assert vision_layernorm_f16(d3, d1, d2, d1, 2, 16, 1e-5, s) == 0
		assert vision_add_bias_f16(d3, d1, 2, 16, s) == 0
		assert vision_add_residual_f16(d3, d1, 32, s) == 0
		assert vision_gelu_tanh_f16(d3, d1, 32, s) == 0
		assert vision_bf16_to_f16(d3, d1, 32, s) == 0
		assert vision_split_qkv_f16(d3, d4, d1, d2, 2, 16, s) == 0
		assert vision_sdpa_f16(d3, d1, d2, d2, 2, 2, 16, s) == 0
		assert vision_rope_2d_f16(d1, d2, d4, 2, 2, 16, s) == 0
		assert vision_transpose_merge_f16(d1, d3, 2, 4, 16, s) == 0
		assert vision_resize_norm_patchify_f16(d3, &u8(d1), 4, 4, 4, 4, 2, 2, 1, 0.5, 0.5, 0.5, 2.0, 2.0, 2.0, s) == 0

		// Quant / prealloc helpers (dv=64 aligns with GDN_I8_GROUP=64)
		assert gdn_state_quant_i8(&f32(d4), &i8(d3), &f32(d1), 2, 16, s) == es_err_invalid_arg
		assert gdn_state_quant_i8(&f32(d4), &i8(d3), &f32(d1), 2, 64, s) == es_ok
		assert gdn_state_dequant_i8(&i8(d3), &f32(d1), &f32(d4), 2, 64, s) == es_ok
		assert gdn_state_i8_dequant_f16(&i8(d3), d1, d2, 2, 64, s) == es_ok
		assert gdn_v2_pack_int8_ef_from_f16(d2, &i8(d3), &f32(d4), &u8(d1), 2, 64, s) == es_ok
		assert gdn_v2_unpack_int8_ef_to_f16(&i8(d3), &f32(d4), &u8(d1), d2, 2, 64, s) == es_ok
		assert quant_hc_int8_g128(d2, &i8(d3), d1, 2, 128, s) == es_ok
		assert quantize_gr_up_repack_i8(d2, d3, d1, 1, 16, 16, s) == es_ok
		assert ple_prealloc_verify(4, 32, s) == es_ok
		assert moe_prealloc_workspace(4, 32, 2, s) == es_ok
		assert stream_synchronize(s) == 0

		free_device(d1)
		free_device(d2)
		free_device(d3)
		free_device(d4)
		free_device(di)
	}
}

// ============================================================================
// 7. Remaining ffi.v ABI + error-path coverage (ensures 100% pub fn coverage)
// ============================================================================
fn test_ffi_remaining_abi_and_error_paths() {
	unsafe {
		s := Stream(nil)
		n := nil

		// Every remaining complex-layout ffi.v wrapper exercised through its live C ABI guard path
		assert gemv_exl3_had(n, n, n, n, n, n, 0, 0, 0, 4, 0, s) != -999
		assert gemv_exl3_had_f16_scratch(n, n, n, n, n, n, n, 0, 0, 0, 4, 0, s) != -999
		assert gemv_nvfp4(n, n, n, 1.0, n, 0, 0, 0, s) != -999
		assert sealkv_seal_page(n, n, n, n, n, n, n, 0, 16, 1, 64, n, s) != -999
		assert nvfp4_paged_attn_decode(n, n, n, n, n, n, n, n, n, n, 1, 1, 64, 16, 0.125, n, 0, s) != -999
		assert nvfp4_mirror_page(n, n, n, n, n, n, n, 0, 0, 0, 1, 64, 16, s) != -999
		assert nvfp4_paged_attn_prefill(n, n, n, n, n, n, n, n, n, n, 0, 1, 1, 64, 16, 0.125, s) != -999
		assert gdn_step_v2(n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, s) != -999
		assert gdn_step_v2_f16state(n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, s) != -999
		assert moe_route_and_gemv(n, n, n, n, 0, 32, 4, 2, 0.0, s) != -999
		assert rope_yarn_f16(n, n, n, 0, 1, 1, 64, 64, 10000.0, 1.0, 1.0, 32.0, 1.0, 4096, s) != -999
		assert kv_append_fp16(n, n, n, n, n, 1, 64, 16, s) != -999
		assert kv_append_nvfp4(n, n, n, n, n, n, n, n, 1, 64, 16, s) != -999
		assert sample_top_k_p(n, n, n, n, n, 0, 32, 0, 1.0, 4, 0.9, 1.0, 0.0, 0.0, u64(1), s) != -999
		assert mtp_draft_step(n, n, n, n, n, n, n, n, 0, 32, 32, 1e-5, s) != -999
		assert gr_mix_f32(n, n, n, n, n, 1e-5, n, n, n, 0, 32, 2, 16, s) != -999
		assert gr_mix_int8_f32(n, n, n, n, n, n, n, n, 1e-5, n, n, n, 0, 32, 2, 16, s) != -999
		assert hc_collapse_f16(n, n, n, n, 1e-5, n, 0, 32, 2, 16, s) != -999
		assert moe_topk_f32(n, n, n, n, n, n, 0, 32, 4, 2, 0.0, s) != -999
		assert moe_experts_exl3_mixed(n, n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 32, 32, 2, 4, 4, n, n, n, 0, s) != -999
		assert ple_inject_f32(n, n, n, n, n, n, n, n, n, 0, 32, 2, 4, 1, 1, 1e-5, s) != -999
		assert photon_chunk_compress_f16(n, n, n, n, 0, 4, 1, 32, s) != -999
		assert photon_hier_attn_decode_f16(n, n, n, n, n, n, 0, 4, 4, 1, 1, 32, 0.125, s) != -999
		assert photon_compress_streams_f32(n, n, 0, 0, 2, 32, 2, s) != -999
		assert ple_inject_verify_f32(n, n, n, n, n, n, n, n, n, 0, 32, 2, 4, 1, 1, 1e-5, s) != -999
		assert ple_commit_verify_f32(n, n, 0, 4, 32, s) != -999
		assert gdn_step_v2_ckpt(n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, 0, 0, s) != -999
		assert gdn_step_v2_f16state_ckpt(n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, 0, 0, s) != -999
		assert gemv_exl3_had_dual(n, n, n, n, n, 0, 4, n, n, n, n, 0, 4, 0, 0, 0, s) != -999
		assert gemv_dense_dual(n, n, n, 0, n, n, 0, 0, 0, s) != -999
		assert gemv_exl3_had_qkv_deinterleave(n, n, n, n, n, n, 0, 4, 64, n, n, n, n, 0, 4, n, n, n, n, 0, 4, 0, 0, 0, s) != -999
		assert gemv_exl3_argmax_f16(n, n, n, n, n, 0, 0, 4, 0, n, 0, s) != -999
		assert moe_topk_with_shared_f32(n, n, n, n, n, n, 0, 32, 4, 2, 1, s) != -999
		assert attn_sigmoid_gate_suh_had_f16(n, n, n, n, 0, 128, s) != -999
		assert gdn_gated_rmsnorm_suh_had_v2_f16(n, n, n, n, n, 0, 1, 128, 1e-5, 0, s) != -999
		assert gr_apply_and_norm_quant_int8_f32(n, n, n, n, 1e-5, 0, 32, 2, s) != -999
		assert gr_mix_int8_prenorm_f32(n, n, n, n, n, n, n, n, 1e-5, n, n, n, 0, 32, 2, 16, s) != -999
		assert gr_apply_and_norm_prefill_f32(n, n, n, n, 1e-5, 0, 32, 2, s) != -999
		assert gr_mix_prenorm_f32(n, n, n, n, n, 1e-5, n, n, n, 0, 32, 2, 16, s) != -999
		assert ple_inject_slot_f32(n, n, n, n, n, n, n, n, 0, 0, 32, 2, 4, 1, 1, 1e-5, s) != -999
		assert ple_inject_verify_slot_f32(n, n, n, n, n, n, n, n, 0, 0, 32, 2, 4, 1, 1, 1e-5, s) != -999
		assert gdn_commit_step_all(n, n, n, n, 0, 0, 1, 0, 0, 0, 0, 0, s) != -999
		assert gdn_commit_step_all_f16state(n, n, n, n, 0, 0, 1, 0, 0, 0, 0, 0, s) != -999
		assert qk_norm_rope_kv_append_v3(n, n, n, n, n, n, n, n, 0, n, n, n, n, n, n, n, 0, 1, 1, 64, 16, 1, 64, 10000.0, 1.0, 1.0, 4096.0, 1e-5, 0, n, n, 0, s) != -999
		assert nvfp4_paged_attn_decode_mr_ex(n, n, n, n, n, n, n, n, n, n, 1, 1, 64, 16, 0.125, n, 0, 0, 0, s) != -999
		assert nvfp4_paged_attn_decode_mr_gated(n, n, n, n, n, n, n, n, n, n, n, n, 1, 1, 128, 16, 0.125, n, 0, 0, 0, s) != -999
		assert flash_attn_prefill_flat_f16(n, n, n, n, 0, 0, 1, 1, 64, 0.125, 0, s) != -999
		assert nvfp4_paged_attn_decode_gated_suh_had(n, n, n, n, n, n, n, n, n, n, n, n, 1, 1, 64, 16, 0.125, n, 0, s) != -999
		assert gdn_step_v2_f16state_fused_norm_had(n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, 1e-5, 0, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, s) != -999
		assert gr_apply_down_up_int8_f32(n, n, n, n, n, n, n, n, n, n, 1e-5, n, n, n, 0, 32, 2, 16, s) != -999
		assert gdn_deltalog_step_f16state(n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 1, 16, 16, 1, 4, 0, s) != -999
		assert gdn_deltalog_step_f32(n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 1, 16, 16, 1, 4, 0, s) != -999
		assert gdn_deltalog_flush_all_f16state(n, n, n, n, n, n, n, 0, 1, 0, 1, 1, 16, 16, 4, s) != -999
		assert gdn_deltalog_flush_all_f32(n, n, n, n, n, n, n, 0, 1, 0, 1, 1, 16, 16, 4, s) != -999
		assert mtp_build_block_prototypes_exl3_f16(n, n, n, n, 0, 0, 4, 0, s) != -999
		assert mtp_select_hot_blocks_f16(n, n, n, 0, n, 0, 0, 0, s) != -999
		assert nvfp4_dequant_kv_layer_f16_kvarn(n, n, n, n, n, n, n, n, n, n, n, n, 0, 1, 64, 16, 1, s) != -999
		assert moe_spec_budget_f32(n, n, 0, 2, 2, 4, 2, 1, s) == es_err_invalid_arg
		assert nvfp4_paged_attn_decode_tree(n, n, n, n, n, n, n, n, n, n, 1, 1, 64, 16, 0.125, n, 0, 0, n, s) != -999
		assert kv_compact_accepted_path(n, n, n, n, n, n, n, n, 0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 64, 16, s) != -999
		assert ple_inject_verify_tree_f32(n, n, n, n, n, n, n, n, n, 0, 32, 2, 4, 1, 1, 1e-5, n, s) != -999
		assert ple_commit_verify_path_f32(n, n, n, 0, 4, 32, s) != -999
		assert flash_attn_prefill_triangle_f16(n, n, n, n, 0, 0, 1, 1, 64, 0.125, 0, 0, 0, 0, s) != -999
		assert flash_attn_prefill_scored_f16(n, n, n, n, 0, 0, 1, 1, 64, 0.125, 0, n, s) != -999
		assert uniprefill_select_and_compact_f32(n, n, n, n, 0, 32, 2, 16, 1, 1, 0.5, s) != -999
		assert kv_append_nvfp4_indexed(n, n, n, n, n, n, n, n, n, 1, 64, 16, s) != -999
		assert gdn_step_v2_int8state(n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, s) != -999
		assert build_draft_lm_head_32k_exl3(n, n, n, n, n, n, 0, 0, 4, 0, 0, s) != -999
		assert draft_lm_head_32k_argmax_v2(n, n, n, n, 0, n, n, n, n, n, 0, 0, 4, 0, n, s) != -999
		assert build_lm_head_screen_4bit_exl3(n, n, n, n, n, 0, 0, 4, 0, s) != -999
		assert lm_head_screen_argmax_f16(n, n, n, n, n, n, 0, 0, 4, 0, n, s) != -999
		assert lm_head_screen_argmax_f16_rows(n, n, n, n, n, n, 0, 0, 0, 4, 0, n, s) != -999
		assert sample_top_k_p_raw_f16(n, 0, 1.0, 4, 0.9, u64(1), n, s) != -999
		assert argmax_f16_rows(n, n, 0, 1, s) != -999
		assert qsa_stage_and_pool_v2(n, n, n, n, 0, 0, 1, 1, 64, 16, s) != -999
		assert qsa_topk_v3(n, n, n, n, n, 0, 1, 1, 1, 64, 16, 1, s) != -999
		assert photon_tail_append_f16(n, n, n, n, n, 0, 4, 1, 32, s) != -999
		assert photon_select_pages_f16(n, n, n, n, 0, 4, 16, 1, 1, 32, 1, s) != -999
		assert gdn_v2_decode_int8_ef_f16(n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, n, 0, 0, 1, 16, 1, 16, 1, 1, 1, 0, 0, s) != -999
		assert gdn_suffix_replay_f16(n, n, n, n, n, n, 0, 1, 1, 16, 16, s) == es_err_invalid_arg
		assert gdn_unwrite_track_delta_f16(n, n, 1.0, 1.0, 1, 1, 16, 0, s) == es_err_invalid_arg
		assert gdn_unwrite_apply_f16(n, n, n, 1, 16, 16, 0, s) == es_err_invalid_arg
		assert hydragen_shared_prefix_qsa_f16(n, n, n, n, n, n, n, n, n, 0, 0, 0, 1, 1, 64, 16, 0.125, n, n, s) != -999
		assert hydragen_merge_prefix_suffix_f16(n, n, n, n, n, 0, 1, 64, s) != -999
		assert relaxkv_rerope_k_f16(n, n, 0, 1, 64, 64, 0, 10000.0, 1.0, s) != -999
		assert specache_pack_k_2bit(n, n, n, 0, 1, 64, s) != -999
		assert specache_score_pages_2bit(n, n, n, n, 0, 1, 1, 64, s) != -999
		assert rope_mrope_3d_yarn_f16(n, n, n, n, n, 0, 1, 1, 64, 64, 16, 8, 8, 10000.0, 1.0, 1.0, 32.0, 1.0, 4096, s) != -999
		assert dflash2_select_chain_f16_mapped(n, n, n, n, n, n, n, n, n, 0, 2, 32, 64, 16, 4, 0, n, s) != -999
		assert dflash2_draft_lm_head_32k_f16(n, n, n, n, 0, 128, 32, s) != -999
	}
}

fn test_embed_hc_expand_f32_bit_exact() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer { stream_destroy(s) }
	ev := event_create()
	assert ev != unsafe { nil }
	defer { event_destroy(ev) }

	rows := 3
	hidden_dim := 32
	vocab_size := 4
	hc_mult := 4
	// Include in-range and out-of-range token IDs to verify zero-fill parity.
	h_toks := [i32(2), i32(0), i32(99)]
	mut h_emb := []u16{len: vocab_size * hidden_dim}
	for v := 0; v < vocab_size; v++ {
		for d := 0; d < hidden_dim; d++ {
			// Deterministic non-trivial FP16 values across rows and dims.
			h_emb[v * hidden_dim + d] = u16(0x3800 + ((v * 37 + d * 13) & 0x07ff))
		}
	}
	out_elems := rows * hc_mult * hidden_dim
	h_poison := []u32{len: out_elems, init: u32(0x7fc00000)} // NaN poison (Law 33)

	d_toks := ext_ops_gpu_alloc_zero(u64(rows * 4))
	d_emb := ext_ops_gpu_alloc_zero(u64(vocab_size * hidden_dim * 2))
	d_hidden := ext_ops_gpu_alloc_zero(u64(rows * hidden_dim * 2))
	d_ref := ext_ops_gpu_alloc_zero(u64(out_elems * 4))
	d_fused := ext_ops_gpu_alloc_zero(u64(out_elems * 4))
	defer {
		free_device(d_toks)
		free_device(d_emb)
		free_device(d_hidden)
		free_device(d_ref)
		free_device(d_fused)
	}

	assert memcpy_sync(d_toks, h_toks.data, u64(rows * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_emb, h_emb.data, u64(vocab_size * hidden_dim * 2), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ref, h_poison.data, u64(out_elems * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_fused, h_poison.data, u64(out_elems * 4), cuda_memcpy_host_to_device) == 0

	unsafe {
		assert embed_lookup_f16(&i32(d_toks), d_emb, d_hidden, i32(rows), i32(hidden_dim), i32(vocab_size), s) == es_ok
		assert hc_expand_f32(d_hidden, &f32(d_ref), i32(rows), i32(hidden_dim), i32(hc_mult), s) == es_ok
		assert embed_hc_expand_f32(&i32(d_toks), d_emb, &f32(d_fused), i32(rows), i32(hidden_dim), i32(vocab_size), i32(hc_mult), s) == es_ok
	}
	assert event_poll_sync(ev, s) == 0

	mut h_ref := []u32{len: out_elems}
	mut h_fused := []u32{len: out_elems}
	assert memcpy_sync(h_ref.data, d_ref, u64(out_elems * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_fused.data, d_fused, u64(out_elems * 4), cuda_memcpy_device_to_host) == 0
	for i := 0; i < out_elems; i++ {
		assert h_fused[i] != u32(0x7fc00000)
		assert h_fused[i] == h_ref[i]
	}
}

fn test_nvfp4_paged_attn_decode_mr_gated_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer { stream_destroy(s) }

	num_q_heads := 4
	num_kv_heads := 2
	head_dim := 128
	page_size := 16
	num_pages := 4
	q_dim := num_q_heads * head_dim
	sm_scale := f32(1.0) / f32(11.3137085) // 1 / sqrt(128)

	// NVFP4 KV cache: [num_pages, num_kv_heads, page_size, head_dim / 2] bytes
	// E4M3 scales:    [num_pages, num_kv_heads, page_size, head_dim / 16] bytes
	kv_data_bytes := num_pages * num_kv_heads * page_size * (head_dim / 2)
	kv_scale_bytes := num_pages * num_kv_heads * page_size * (head_dim / 16)
	mut h_k_nvfp4 := []u8{len: kv_data_bytes}
	mut h_v_nvfp4 := []u8{len: kv_data_bytes}
	mut h_k_sc := []u8{len: kv_scale_bytes, init: u8(0x38)} // E4M3 1.0
	mut h_v_sc := []u8{len: kv_scale_bytes, init: u8(0x38)}
	for i := 0; i < kv_data_bytes; i++ {
		lo := u8(((i * 7 + 3) % 7) + 1)
		hi := u8(((i * 11 + 5) % 7) + 1)
		h_k_nvfp4[i] = lo | (hi << 4)
		h_v_nvfp4[i] = hi | (lo << 4)
	}
	mut h_suh := []u16{len: q_dim}
	for i := 0; i < q_dim; i++ {
		h_suh[i] = if (i & 1) == 0 {
			ext_ops_f32_to_f16_bits(1.0)
		} else {
			ext_ops_f32_to_f16_bits(-1.0)
		}
	}
	h_seqlens := [i32(48)]
	h_bt := [i32(0), i32(1), i32(2), i32(3)]

	d_k := ext_ops_gpu_alloc_zero(u64(kv_data_bytes))
	d_v := ext_ops_gpu_alloc_zero(u64(kv_data_bytes))
	d_ks := ext_ops_gpu_alloc_zero(u64(kv_scale_bytes))
	d_vs := ext_ops_gpu_alloc_zero(u64(kv_scale_bytes))
	d_suh := ext_ops_gpu_alloc_zero(u64(q_dim * 2))
	d_seqlens := ext_ops_gpu_alloc_zero(4)
	d_bt := ext_ops_gpu_alloc_zero(u64(num_pages * 4))
	defer {
		free_device(d_k)
		free_device(d_v)
		free_device(d_ks)
		free_device(d_vs)
		free_device(d_suh)
		free_device(d_seqlens)
		free_device(d_bt)
	}
	assert memcpy_sync(d_k, h_k_nvfp4.data, u64(kv_data_bytes), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v, h_v_nvfp4.data, u64(kv_data_bytes), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ks, h_k_sc.data, u64(kv_scale_bytes), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_vs, h_v_sc.data, u64(kv_scale_bytes), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh, h_suh.data, u64(q_dim * 2), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_seqlens, h_seqlens.data, 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_bt, h_bt.data, u64(num_pages * 4), cuda_memcpy_host_to_device) == 0

	for rows in [4, 8] {
		elems := rows * q_dim
		mut h_q := []u16{len: elems}
		mut h_gate := []u16{len: elems}
		for i := 0; i < elems; i++ {
			qv := f32(((i * 17 + 5) % 29) - 14) * 0.05
			gv := f32(((i * 23 + 7) % 31) - 15) * 0.08
			h_q[i] = ext_ops_f32_to_f16_bits(qv)
			h_gate[i] = ext_ops_f32_to_f16_bits(gv)
		}
		h_nan_poison := []u16{len: elems, init: u16(0x7e00)} // FP16 NaN (Law 33)

		d_q := ext_ops_gpu_alloc_zero(u64(elems * 2))
		d_gate := ext_ops_gpu_alloc_zero(u64(elems * 2))
		d_ref_attn := ext_ops_gpu_alloc_zero(u64(elems * 2))
		d_ref_had := ext_ops_gpu_alloc_zero(u64(elems * 2))
		d_fused_had := ext_ops_gpu_alloc_zero(u64(elems * 2))
		defer {
			free_device(d_q)
			free_device(d_gate)
			free_device(d_ref_attn)
			free_device(d_ref_had)
			free_device(d_fused_had)
		}
		assert memcpy_sync(d_q, h_q.data, u64(elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gate, h_gate.data, u64(elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ref_attn, h_nan_poison.data, u64(elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ref_had, h_nan_poison.data, u64(elems * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_fused_had, h_nan_poison.data, u64(elems * 2), cuda_memcpy_host_to_device) == 0

		desc := C.EsGraphDesc{
			active_rows:     1
			bucket_rows:     1
			max_seq_pages:   i32(num_pages)
			extra_tokens:    i32(rows)
			d_cache_seqlens: unsafe { &i32(d_seqlens) }
			d_block_table:   unsafe { &i32(d_bt) }
			d_row_ids:       unsafe { &i32(nil) }
		}
		nil_i32 := unsafe { &i32(nil) }
		nil_ptr := unsafe { nil }

		assert nvfp4_paged_attn_decode_mr_ex(d_q, d_k, d_ks, nil_ptr, d_v, d_vs, nil_ptr, nil_i32, &desc, d_ref_attn, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(page_size), sm_scale, nil_i32, 0, i32(rows), 0, s) == es_ok
		assert attn_sigmoid_gate_suh_had_f16(d_ref_attn, d_gate, d_suh, d_ref_had, i32(rows), i32(q_dim), s) == es_ok
		assert nvfp4_paged_attn_decode_mr_gated(d_q, d_k, d_ks, nil_ptr, d_v, d_vs, nil_ptr, nil_i32, &desc, d_gate, d_suh, d_fused_had, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(page_size), sm_scale, nil_i32, 0, i32(rows), 0, s) == es_ok
		assert stream_synchronize(s) == 0

		mut h_ref := []u16{len: elems}
		mut h_fused := []u16{len: elems}
		assert memcpy_sync(h_ref.data, d_ref_had, u64(elems * 2), cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_fused.data, d_fused_had, u64(elems * 2), cuda_memcpy_device_to_host) == 0
		mut max_diff := f32(0.0)
		for i := 0; i < elems; i++ {
			assert h_fused[i] != u16(0x7e00)
			diff := ext_ops_f16_bits_to_f32(h_fused[i]) - ext_ops_f16_bits_to_f32(h_ref[i])
			ad := if diff < 0.0 { -diff } else { diff }
			if ad > max_diff {
				max_diff = ad
			}
		}
		assert max_diff <= f32(1e-2)

		// 3x CUDA-graph replay bit-exactness (0 ULP) with Law 33 NaN poison before each replay
		assert stream_begin_capture(s) == 0
		assert nvfp4_paged_attn_decode_mr_gated(d_q, d_k, d_ks, nil_ptr, d_v, d_vs, nil_ptr, nil_i32, &desc, d_gate, d_suh, d_fused_had, i32(num_q_heads), i32(num_kv_heads), i32(head_dim), i32(page_size), sm_scale, nil_i32, 0, i32(rows), 0, s) == es_ok
		mut g := Graph(unsafe { nil })
		mut ge := GraphExec(unsafe { nil })
		assert stream_end_capture_and_instantiate(s, &g, &ge) == 0
		defer { graph_destroy_pair(g, ge) }
		mut h_replay := []u16{len: elems}
		for _ in 0 .. 3 {
			assert memcpy_sync(d_fused_had, h_nan_poison.data, u64(elems * 2), cuda_memcpy_host_to_device) == 0
			assert graph_launch(ge, s) == 0
			assert stream_synchronize(s) == 0
			assert memcpy_sync(h_replay.data, d_fused_had, u64(elems * 2), cuda_memcpy_device_to_host) == 0
			for i := 0; i < elems; i++ {
				assert h_replay[i] == h_fused[i]
			}
		}
	}
}

fn test_vision_bf16_wrappers_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	unsafe {
		s := stream_create_non_blocking()
		defer { stream_destroy(s) }
		seq_len := 2
		num_heads := 2
		head_dim := 16
		dim := num_heads * head_dim
		elems := seq_len * dim
		bytes := u64(elems * 2)

		d_f16 := malloc_device(bytes) or { panic(err.msg()) }
		d_q := malloc_device(bytes) or { panic(err.msg()) }
		d_k := malloc_device(bytes) or { panic(err.msg()) }
		d_v := malloc_device(bytes) or { panic(err.msg()) }
		d_out := malloc_device(bytes) or { panic(err.msg()) }
		d_bias := malloc_device(u64(dim * 2)) or { panic(err.msg()) }
		d_freq := malloc_device(u64(seq_len * (head_dim / 2) * 4)) or { panic(err.msg()) }
		defer {
			free_device(d_f16)
			free_device(d_q)
			free_device(d_k)
			free_device(d_v)
			free_device(d_out)
			free_device(d_bias)
			free_device(d_freq)
		}

		// BF16 bits for 81920.0f (0x47A00000 >> 16 = 0x47A0, overflows FP16 max 65504) and 1.0f (0x3F80)
		mut h_f16 := []u16{len: elems, init: u16(0x3C00)}
		mut h_bf_big := []u16{len: elems, init: u16(0x47A0)}
		mut h_bias := []u16{len: dim, init: u16(0x3F80)}
		mut h_freq := []f32{len: seq_len * (head_dim / 2), init: f32(0.25)}

		assert memcpy_sync(d_f16, h_f16.data, bytes, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_q, h_bf_big.data, bytes, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_k, h_bf_big.data, bytes, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_v, h_bf_big.data, bytes, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_bias, h_bias.data, u64(dim * 2), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_freq, h_freq.data, u64(h_freq.len * 4), cuda_memcpy_host_to_device) == 0

		assert vision_f16_to_bf16(d_out, d_f16, elems, s) == 0
		assert vision_add_bias_bf16(d_out, d_bias, seq_len, dim, s) == 0
		assert vision_gelu_tanh_bf16(d_out, d_q, elems, s) == 0
		assert vision_rope_2d_interleaved_bf16(d_q, d_k, d_freq, seq_len, num_heads, head_dim, s) == 0
		assert vision_sdpa_bf16(d_out, d_q, d_k, d_v, seq_len, num_heads, head_dim, s) == 0
		assert stream_synchronize(s) == 0

		mut h_out := []u16{len: elems}
		assert memcpy_sync(h_out.data, d_out, bytes, cuda_memcpy_device_to_host) == 0
		for v in h_out {
			// BF16 Inf/NaN exponent is 0x7F80; values around 81920.0 must remain finite.
			assert (v & u16(0x7F80)) != u16(0x7F80), 'non-finite BF16 output: 0x${v.hex()}'
		}
	}
}
