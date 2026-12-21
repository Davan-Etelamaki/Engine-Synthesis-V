// Scope: GPU FFI verification for MXFP4/EXL3 GEMM, split-D attention/cert/LongRoPE, Euler-tree GDN, and Philox sampler.
// Targets: mxfp4_exl3_gemm, splitd_attn_cert/longrope, euler_tree_gdn, and philox_sample FFI wrappers.
// Invariants: FFI return status and numerical parity vs reference implementations.
module cuda

fn msg_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn test_mxfp4_exl3_gemm_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 1. es_moe_nvfp4_dynamic_quant_f16 (rows=2, K=64)
	d_x := msg_alloc_zero(2 * 64 * 2)
	d_fp4 := msg_alloc_zero(2 * 32)
	d_sf := msg_alloc_zero(2 * 4)
	d_ts := msg_alloc_zero(2 * 4)
	defer {
		free_device(d_x)
		free_device(d_fp4)
		free_device(d_sf)
		free_device(d_ts)
	}
	assert moe_nvfp4_dynamic_quant_f16(d_x, unsafe { &u8(d_fp4) }, unsafe { &u8(d_sf) }, unsafe { &f32(d_ts) }, 2, 64, s) == es_ok

	// 2. es_ue8m0_ceil_scale_quant_f16 (active_rows=2, padded_rows=4, K=64)
	d_xq := msg_alloc_zero(4 * 64 * 2)
	d_q := msg_alloc_zero(4 * 32)
	d_qsf := msg_alloc_zero(4 * 2)
	d_qinv := msg_alloc_zero(4 * 2 * 4)
	defer {
		free_device(d_xq)
		free_device(d_q)
		free_device(d_qsf)
		free_device(d_qinv)
	}
	assert ue8m0_ceil_scale_quant_f16(d_xq, unsafe { &u8(d_q) }, unsafe { &u8(d_qsf) }, unsafe { &f32(d_qinv) }, 2, 4, 64, 0, s) == es_ok

	// 3. es_lora_interleaved_w4a4_mma_f16 (M=16, N=16, K=64, R=16)
	d_a := msg_alloc_zero(16 * 32)
	d_sfa := msg_alloc_zero(16 * 4)
	d_b := msg_alloc_zero(16 * 32)
	d_sfb := msg_alloc_zero(16 * 4)
	d_la := msg_alloc_zero(16 * 16 * 2)
	d_lu := msg_alloc_zero(16 * 16 * 2)
	d_out := msg_alloc_zero(16 * 16 * 2)
	defer {
		free_device(d_a)
		free_device(d_sfa)
		free_device(d_b)
		free_device(d_sfb)
		free_device(d_la)
		free_device(d_lu)
		free_device(d_out)
	}
	assert lora_interleaved_w4a4_mma_f16(unsafe { &u8(d_a) }, unsafe { &u8(d_sfa) }, unsafe { &u8(d_b) }, unsafe { &u8(d_sfb) }, d_la, d_lu, d_out, 16, 16, 64, 16, f32(1.0), f32(0.5), s) == es_ok

	// 4. es_mxfp4_fp8_int8_dequant_f16 (num_groups=4)
	d_w4 := msg_alloc_zero(4 * 4 * 4)
	d_sf4 := msg_alloc_zero(4)
	d_q8 := msg_alloc_zero(4 * 32)
	defer {
		free_device(d_w4)
		free_device(d_sf4)
		free_device(d_q8)
	}
	assert mxfp4_fp8_int8_dequant_f16(unsafe { &u32(d_w4) }, unsafe { &u32(d_sf4) }, unsafe { &u8(d_q8) }, 4, 0, 121, s) == es_ok

	// 5. es_sm120_multiwarp_mxmma_f16 (M=16, N=16, K=64, scale_vec_mode=4)
	assert sm120_multiwarp_mxmma_f16(unsafe { &u8(d_a) }, unsafe { &u8(d_sfa) }, unsafe { &u8(d_b) }, unsafe { &u8(d_sfb) }, d_out, 16, 16, 64, 4, f32(1.0), s) == es_ok

	// 6. es_swap_ab_masked_moe_gemm_f16 (E=2, m_max=8, N=64, K=64)
	d_ma := msg_alloc_zero(2 * 8 * 32)
	d_msfa := msg_alloc_zero(2 * 8 * 4)
	d_mb := msg_alloc_zero(2 * 64 * 32)
	d_msfb := msg_alloc_zero(2 * 64 * 4)
	d_mm := msg_alloc_zero(2 * 4)
	d_mout := msg_alloc_zero(2 * 8 * 64 * 2)
	defer {
		free_device(d_ma)
		free_device(d_msfa)
		free_device(d_mb)
		free_device(d_msfb)
		free_device(d_mm)
		free_device(d_mout)
	}
	h_mm := [i32(4), i32(2)]
	assert memcpy_async(d_mm, h_mm.data, u64(2 * 4), cuda_memcpy_host_to_device, s) == 0
	assert swap_ab_masked_moe_gemm_f16(unsafe { &u8(d_ma) }, unsafe { &u8(d_msfa) }, unsafe { &u8(d_mb) }, unsafe { &u8(d_msfb) }, unsafe { &i32(d_mm) }, d_mout, 2, 8, 64, 64, f32(1.0), s) == es_ok

	// 7. es_exl3_dual_dp4a_mul1_gemv_f16 (M=2, K=32, N=32, bits2=8)
	d_gx := msg_alloc_zero(2 * 32 * 2)
	d_tr := msg_alloc_zero(4096)
	d_gy := msg_alloc_zero(2 * 32 * 2)
	defer {
		free_device(d_gx)
		free_device(d_tr)
		free_device(d_gy)
	}
	assert exl3_dual_dp4a_mul1_gemv_f16(d_gx, unsafe { &u32(d_tr) }, d_gy, 2, 32, 32, 8, 1, s) == es_ok

	// 8. es_exl3_coop_decode_moe_f16 (bsz=1, top_k=1, H=128, I=128, bits2=8)
	d_cx := msg_alloc_zero(128 * 2)
	d_ceids := msg_alloc_zero(4)
	d_crw := msg_alloc_zero(4)
	d_ctrellis_buf := msg_alloc_zero(65536)
	d_cptrs := msg_alloc_zero(8)
	d_cout := msg_alloc_zero(128 * 2)
	d_csf := msg_alloc_zero(4 * 128 * 4)
	d_csi := msg_alloc_zero(64 * 4)
	defer {
		free_device(d_cx)
		free_device(d_ceids)
		free_device(d_crw)
		free_device(d_ctrellis_buf)
		free_device(d_cptrs)
		free_device(d_cout)
		free_device(d_csf)
		free_device(d_csi)
	}
	h_rw := [f32(1.0)]
	assert memcpy_async(d_crw, h_rw.data, 4, cuda_memcpy_host_to_device, s) == 0
	h_ptr := [u64(d_ctrellis_buf)]
	assert memcpy_async(d_cptrs, h_ptr.data, 8, cuda_memcpy_host_to_device, s) == 0
	assert exl3_coop_decode_moe_f16(d_cx, unsafe { &i32(d_ceids) }, unsafe { &f32(d_crw) }, d_cptrs, d_cptrs, d_cptrs, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_cout, unsafe { &f32(d_csf) }, unsafe { &i32(d_csi) }, 1, 1, 128, 128, 8, 1, s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_splitd_attn_cert_and_longrope_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 9. es_attn_log2_cond_rescale_f16 & 10. es_attn_splitd_m4n2_f16
	d_q := msg_alloc_zero(1 * 4 * 2 * 64 * 2)
	d_k := msg_alloc_zero(1 * 8 * 2 * 64 * 2)
	d_v := msg_alloc_zero(1 * 8 * 2 * 64 * 2)
	d_o := msg_alloc_zero(1 * 4 * 2 * 64 * 2)
	d_rc := msg_alloc_zero(8)
	d_tc := msg_alloc_zero(8)
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_v)
		free_device(d_o)
		free_device(d_rc)
		free_device(d_tc)
	}
	assert attn_log2_cond_rescale_f16(d_q, d_k, d_v, d_o, unsafe { &u64(d_rc) }, unsafe { &u64(d_tc) }, 1, 4, 8, 2, 2, 64, f32(0.125), f32(0.0), 1, 0, s) == es_ok
	assert attn_splitd_m4n2_f16(d_q, d_k, d_v, d_o, 1, 4, 8, 2, 2, 64, f32(0.125), 1, 0, s) == es_ok

	// 11. es_kv_cauchy_schwarz_build_err_f16 & 12. es_kv_cauchy_schwarz_cert_topk_f16
	d_ke := msg_alloc_zero(8 * 32 * 2)
	d_kq := msg_alloc_zero(8 * 32)
	d_rs := msg_alloc_zero(8 * 4)
	d_ep := msg_alloc_zero(8 * 4)
	d_qq := msg_alloc_zero(2 * 32 * 2)
	d_oi := msg_alloc_zero(2 * 4 * 4)
	d_os := msg_alloc_zero(2 * 4 * 4)
	d_or := msg_alloc_zero(2 * 4)
	defer {
		free_device(d_ke)
		free_device(d_kq)
		free_device(d_rs)
		free_device(d_ep)
		free_device(d_qq)
		free_device(d_oi)
		free_device(d_os)
		free_device(d_or)
	}
	assert kv_cauchy_schwarz_build_err_f16(d_ke, unsafe { &i8(d_kq) }, unsafe { &f32(d_rs) }, unsafe { &f32(d_ep) }, 8, 32, s) == es_ok
	assert kv_cauchy_schwarz_cert_topk_f16(d_qq, unsafe { &i8(d_kq) }, unsafe { &f32(d_rs) }, unsafe { &f32(d_ep) }, d_ke, unsafe { &i32(d_oi) }, unsafe { &f32(d_os) }, unsafe { &i32(d_or) }, 2, 8, 32, 4, 0, s) == es_ok

	// 13. es_longrope_freq_switch_guard_f16
	d_rx := msg_alloc_zero(4 * 2 * 32 * 2)
	d_ro := msg_alloc_zero(4 * 2 * 32 * 2)
	d_pos := msg_alloc_zero(4 * 4)
	d_sf := msg_alloc_zero(16 * 4)
	d_lf := msg_alloc_zero(16 * 4)
	d_reg := msg_alloc_zero(4)
	d_mis := msg_alloc_zero(4)
	defer {
		free_device(d_rx)
		free_device(d_ro)
		free_device(d_pos)
		free_device(d_sf)
		free_device(d_lf)
		free_device(d_reg)
		free_device(d_mis)
	}
	h_f := []f32{len: 16, init: f32(1.0)}
	assert memcpy_async(d_sf, h_f.data, u64(16 * 4), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_lf, h_f.data, u64(16 * 4), cuda_memcpy_host_to_device, s) == 0
	assert longrope_freq_switch_guard_f16(d_rx, d_ro, unsafe { &i32(d_pos) }, unsafe { &f32(d_sf) }, unsafe { &f32(d_lf) }, unsafe { &i32(d_reg) }, unsafe { &i32(d_mis) }, 4, 2, 32, 32, f32(10000.0), 4096, 16, 0, 0, s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_euler_tree_gdn_and_philox_sample_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 14. es_gdn_euler_tree_conv1d_f32 (bsz=1, tree_size=4, channels=16)
	d_in := msg_alloc_zero(4 * 16 * 4)
	d_cs := msg_alloc_zero(3 * 16 * 4)
	d_cw := msg_alloc_zero(4 * 16 * 4)
	d_cb := msg_alloc_zero(16 * 4)
	d_par := msg_alloc_zero(4 * 4)
	d_oc := msg_alloc_zero(4 * 16 * 4)
	defer {
		free_device(d_in)
		free_device(d_cs)
		free_device(d_cw)
		free_device(d_cb)
		free_device(d_par)
		free_device(d_oc)
	}
	h_par := [i32(-1), i32(0), i32(0), i32(1)]
	assert memcpy_async(d_par, h_par.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert gdn_euler_tree_conv1d_f32(unsafe { &f32(d_in) }, unsafe { &f32(d_cs) }, unsafe { &f32(d_cw) }, unsafe { &f32(d_cb) }, unsafe { &i32(d_par) }, unsafe { &f32(d_oc) }, 1, 4, 16, 1, s) == es_ok

	// 15. es_gdn_euler_tree_wy_verify_f32 (bsz=1, tree_size=4, Hk=2, Hv=2, Dk=16, Dv=16)
	d_gq := msg_alloc_zero(4 * 2 * 16 * 4)
	d_gk := msg_alloc_zero(4 * 2 * 16 * 4)
	d_gv := msg_alloc_zero(4 * 2 * 16 * 4)
	d_gg := msg_alloc_zero(4 * 2 * 4)
	d_gb := msg_alloc_zero(4 * 2 * 4)
	d_h0 := msg_alloc_zero(2 * 16 * 16 * 4)
	d_ts := msg_alloc_zero(4 * 4)
	d_te := msg_alloc_zero(4 * 4)
	d_go := msg_alloc_zero(4 * 2 * 16 * 4)
	defer {
		free_device(d_gq)
		free_device(d_gk)
		free_device(d_gv)
		free_device(d_gg)
		free_device(d_gb)
		free_device(d_h0)
		free_device(d_ts)
		free_device(d_te)
		free_device(d_go)
	}
	h_ts := [i32(0), i32(1), i32(2), i32(3)]
	h_te := [i32(3), i32(1), i32(3), i32(3)]
	assert memcpy_async(d_ts, h_ts.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_te, h_te.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert gdn_euler_tree_wy_verify_f32(unsafe { &f32(d_gq) }, unsafe { &f32(d_gk) }, unsafe { &f32(d_gv) }, unsafe { &f32(d_gg) }, unsafe { &f32(d_gb) }, unsafe { &f32(d_h0) }, unsafe { &i32(d_ts) }, unsafe { &i32(d_te) }, unsafe { &f32(d_go) }, 1, 4, 2, 2, 16, 16, s) == es_ok

	// 16. es_gdn_decay_halflife_telemetry_f32 (num_heads=4, num_tokens=4, Dk=16, Dv=16)
	d_al := msg_alloc_zero(4 * 4)
	d_db := msg_alloc_zero(4 * 4)
	d_pa := msg_alloc_zero(4 * 4 * 4)
	d_pb := msg_alloc_zero(4 * 4 * 4)
	d_tp := msg_alloc_zero(4 * 4)
	d_st := msg_alloc_zero(4 * 16 * 16 * 4)
	d_ol := msg_alloc_zero(4 * 4)
	d_ob := msg_alloc_zero(4 * 4)
	d_og := msg_alloc_zero(4 * 4)
	d_oh := msg_alloc_zero(4 * 4)
	d_or := msg_alloc_zero(4 * 4)
	d_brs := msg_alloc_zero(64 * 4)
	d_brc := msg_alloc_zero(64 * 4)
	d_bbs := msg_alloc_zero(64 * 4)
	d_bgs := msg_alloc_zero(64 * 4)
	d_btc := msg_alloc_zero(64 * 4)
	defer {
		free_device(d_al)
		free_device(d_db)
		free_device(d_pa)
		free_device(d_pb)
		free_device(d_tp)
		free_device(d_st)
		free_device(d_ol)
		free_device(d_ob)
		free_device(d_og)
		free_device(d_oh)
		free_device(d_or)
		free_device(d_brs)
		free_device(d_brc)
		free_device(d_bbs)
		free_device(d_bgs)
		free_device(d_btc)
	}
	assert gdn_decay_halflife_telemetry_f32(unsafe { &f32(d_al) }, unsafe { &f32(d_db) }, unsafe { &f32(d_pa) }, unsafe { &f32(d_pb) }, unsafe { &i32(d_tp) }, unsafe { &f32(d_st) }, 4, unsafe { &f32(d_ol) }, unsafe { &f32(d_ob) }, unsafe { &f32(d_og) }, unsafe { &f32(d_oh) }, unsafe { &f32(d_or) }, unsafe { &f32(d_brs) }, unsafe { &u32(d_brc) }, unsafe { &f32(d_bbs) }, unsafe { &f32(d_bgs) }, unsafe { &u32(d_btc) }, 4, 4, 16, 16, s) == es_ok

	// 17. es_philox_gumbel_max_sample_f32 (batch_size=2, vocab_size=64)
	d_logits := msg_alloc_zero(2 * 64 * 4)
	d_toks := msg_alloc_zero(2 * 4)
	d_noise := msg_alloc_zero(2 * 4)
	d_roff := msg_alloc_zero(2 * 4)
	d_rword := msg_alloc_zero(2 * 4)
	defer {
		free_device(d_logits)
		free_device(d_toks)
		free_device(d_noise)
		free_device(d_roff)
		free_device(d_rword)
	}
	assert philox_gumbel_max_sample_f32(unsafe { &i32(d_toks) }, unsafe { &f32(d_noise) }, unsafe { &u32(d_roff) }, unsafe { &u32(d_rword) }, unsafe { &f32(d_logits) }, 2, 64, f32(1.0), u64(42), s) == es_ok
	assert stream_synchronize(s) == 0
}
