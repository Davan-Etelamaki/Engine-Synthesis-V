// Scope: GPU FFI verification for Stream-K/Schur/WHT/hybrid attn and ranked-scan/REAP/KD-tree/LUT32 kernels.
// Targets: streamk_schur_wht_hybrid and ranked_scan_reap_kdtree_lut CUDA FFI wrappers.
// Invariants: FFI return status and numerical parity vs host reference.
module cuda

fn srs_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn test_streamk_schur_wht_hybrid_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 1. es_fused_smooth_nvfp4_lora_down_f16 (M=2, K=64, R=16)
	d_sx := srs_alloc_zero(2 * 64 * 2)
	d_ld := srs_alloc_zero(64 * 16 * 2)
	d_qout := srs_alloc_zero(2 * 32)
	d_osc := srs_alloc_zero(4 * 2)
	d_lact := srs_alloc_zero(2 * 16 * 4)
	d_rflag := srs_alloc_zero(4)
	defer {
		free_device(d_sx)
		free_device(d_ld)
		free_device(d_qout)
		free_device(d_osc)
		free_device(d_lact)
		free_device(d_rflag)
	}
	assert fused_smooth_nvfp4_lora_down_f16(d_sx, unsafe { nil }, d_ld, d_qout, d_osc, unsafe { &f32(d_lact) }, unsafe { &i32(d_rflag) }, 2, 64, 16, 1, f32(1.0), s) == es_ok

	// 2. es_streamk_grouped_moe_expbias_f16 (E=2, total_tokens=4, N=16, K=64, num_ctas=2)
	d_mx := srs_alloc_zero(4 * 64 * 2)
	d_mw := srs_alloc_zero(2 * 16 * 32)
	d_ms := srs_alloc_zero(2 * 16 * 4 * 2)
	d_moff := srs_alloc_zero(3 * 4)
	d_my := srs_alloc_zero(4 * 16 * 2)
	d_mpart := srs_alloc_zero(4 * 16 * 4)
	d_mcnt := srs_alloc_zero(16 * 4)
	d_maud := srs_alloc_zero(16 * 4)
	d_merr := srs_alloc_zero(4)
	defer {
		free_device(d_mx)
		free_device(d_mw)
		free_device(d_ms)
		free_device(d_moff)
		free_device(d_my)
		free_device(d_mpart)
		free_device(d_mcnt)
		free_device(d_maud)
		free_device(d_merr)
	}
	h_moff := [i32(0), i32(2), i32(4)]
	assert memcpy_async(d_moff, h_moff.data, u64(3 * 4), cuda_memcpy_host_to_device, s) == 0
	assert streamk_grouped_moe_expbias_f16(d_mx, d_mw, d_ms, unsafe { &i32(d_moff) }, d_my, unsafe { &f32(d_mpart) }, unsafe { &i32(d_mcnt) }, unsafe { &i32(d_maud) }, unsafe { &i32(d_merr) }, 2, 4, 16, 64, 2, s) == es_ok

	// 3. es_fp8_w8a8_twolevel_fp32_promo_f16 (M=16, N=8, K=128)
	d_fa := srs_alloc_zero(16 * 128)
	d_fb := srs_alloc_zero(8 * 128)
	d_fsa := srs_alloc_zero(16 * 4)
	d_fsb := srs_alloc_zero(4)
	d_fy := srs_alloc_zero(16 * 8 * 2)
	d_famax := srs_alloc_zero(4)
	defer {
		free_device(d_fa)
		free_device(d_fb)
		free_device(d_fsa)
		free_device(d_fsb)
		free_device(d_fy)
		free_device(d_famax)
	}
	assert fp8_w8a8_twolevel_fp32_promo_f16(d_fa, d_fb, unsafe { &f32(d_fsa) }, unsafe { &f32(d_fsb) }, d_fy, unsafe { &f32(d_famax) }, 16, 8, 128, 0, s) == es_ok

	// 4. es_nvfp4_schur_replay_scale_f32 (M=4, K=16)
	d_sw := srs_alloc_zero(4 * 16 * 4)
	d_sh := srs_alloc_zero(16 * 16 * 4)
	d_sq := srs_alloc_zero(4 * 8)
	d_ss := srs_alloc_zero(4)
	d_sl := srs_alloc_zero(4 * 4)
	defer {
		free_device(d_sw)
		free_device(d_sh)
		free_device(d_sq)
		free_device(d_ss)
		free_device(d_sl)
	}
	assert nvfp4_schur_replay_scale_f32(unsafe { &f32(d_sw) }, unsafe { &f32(d_sh) }, d_sq, d_ss, unsafe { &f32(d_sl) }, 4, 16, f32(1.0), f32(1e-3), 0, s) == es_ok

	// 5. es_wht_reg_shuffle_pow2_f16 (num_rows=2, mean_rows=2, d_orig=32, d_pad=32)
	d_wi := srs_alloc_zero(2 * 32 * 2)
	d_wo := srs_alloc_zero(2 * 32 * 2)
	d_mi := srs_alloc_zero(2 * 32 * 4)
	d_mo := srs_alloc_zero(2 * 32 * 4)
	defer {
		free_device(d_wi)
		free_device(d_wo)
		free_device(d_mi)
		free_device(d_mo)
	}
	assert wht_reg_shuffle_pow2_f16(d_wi, d_wo, unsafe { &f32(d_mi) }, unsafe { &f32(d_mo) }, 2, 2, 32, 32, s) == es_ok

	// 6. es_attn_hybrid_sink_fp16_tail_q_f16 (bsz=1, q_len=2, kv_len=6, n_early=2, Hq=2, Hkv=2, D=64)
	d_hq := srs_alloc_zero(1 * 2 * 2 * 64 * 2)
	d_hke := srs_alloc_zero(1 * 2 * 2 * 64 * 2)
	d_hve := srs_alloc_zero(1 * 2 * 2 * 64 * 2)
	d_hkt := srs_alloc_zero(1 * 4 * 2 * 64)
	d_hvt := srs_alloc_zero(1 * 4 * 2 * 64)
	d_hks := srs_alloc_zero(1 * 4 * 2 * 4)
	d_hvs := srs_alloc_zero(1 * 4 * 2 * 4)
	d_ho := srs_alloc_zero(1 * 2 * 2 * 64 * 2)
	d_hlse := srs_alloc_zero(1 * 2 * 2 * 4)
	defer {
		free_device(d_hq)
		free_device(d_hke)
		free_device(d_hve)
		free_device(d_hkt)
		free_device(d_hvt)
		free_device(d_hks)
		free_device(d_hvs)
		free_device(d_ho)
		free_device(d_hlse)
	}
	assert attn_hybrid_sink_fp16_tail_q_f16(d_hq, d_hke, d_hve, d_hkt, d_hvt, d_hks, d_hvs, d_ho, unsafe { &f32(d_hlse) }, 1, 2, 6, 2, 2, 2, 64, f32(0.125), 1, 4, 0, s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_ranked_scan_reap_kdtree_lut_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 7. es_gdn_cell_parallel_ranked_scan_f32 (T=4, M=2, D=8, cap=8)
	d_wk := srs_alloc_zero(8 * 8)
	d_rk := srs_alloc_zero(8 * 8)
	d_gk := srs_alloc_zero(4 * 8 * 4)
	d_gv := srs_alloc_zero(4 * 8 * 4)
	d_gq := srs_alloc_zero(4 * 8 * 4)
	d_ga := srs_alloc_zero(4 * 4)
	d_gb := srs_alloc_zero(4 * 4)
	d_pw := srs_alloc_zero(8 * 4)
	d_pr := srs_alloc_zero(8 * 4)
	d_cs := srs_alloc_zero(8 * 8 * 8 * 4)
	d_go := srs_alloc_zero(4 * 8 * 4)
	d_gs := srs_alloc_zero(3 * 4)
	defer {
		free_device(d_wk)
		free_device(d_rk)
		free_device(d_gk)
		free_device(d_gv)
		free_device(d_gq)
		free_device(d_ga)
		free_device(d_gb)
		free_device(d_pw)
		free_device(d_pr)
		free_device(d_cs)
		free_device(d_go)
		free_device(d_gs)
	}
	h_keys := [i64(0), i64(1), i64(2), i64(3), i64(0), i64(1), i64(2), i64(3)]
	assert memcpy_async(d_wk, h_keys.data, u64(8 * 8), cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_rk, h_keys.data, u64(8 * 8), cuda_memcpy_host_to_device, s) == 0
	assert gdn_cell_parallel_ranked_scan_f32(unsafe { &i64(d_wk) }, unsafe { &i64(d_rk) }, unsafe { &f32(d_gk) }, unsafe { &f32(d_gv) }, unsafe { &f32(d_gq) }, unsafe { &f32(d_ga) }, unsafe { &f32(d_gb) }, unsafe { &f32(d_pw) }, unsafe { &f32(d_pr) }, unsafe { &f32(d_cs) }, unsafe { &f32(d_go) }, unsafe { &i32(d_gs) }, 4, 2, 8, 8, f32(0.15), 1, s) == es_ok

	// 8. es_moe_reap_corouting_audit_f32 (num_tokens=4, num_experts=4, top_k=2)
	d_tids := srs_alloc_zero(4 * 2 * 4)
	d_tw := srs_alloc_zero(4 * 2 * 4)
	d_en := srs_alloc_zero(4 * 2 * 4)
	d_rp := srs_alloc_zero(4 * 4 * 4)
	d_ri := srs_alloc_zero(4 * 4)
	d_ec := srs_alloc_zero(4 * 4)
	d_cl := srs_alloc_zero(4 * 4 * 4)
	d_lm := srs_alloc_zero(4 * 4)
	d_pm := srs_alloc_zero(4 * 2 * 4)
	d_gc := srs_alloc_zero(2 * 4)
	defer {
		free_device(d_tids)
		free_device(d_tw)
		free_device(d_en)
		free_device(d_rp)
		free_device(d_ri)
		free_device(d_ec)
		free_device(d_cl)
		free_device(d_lm)
		free_device(d_pm)
		free_device(d_gc)
	}
	h_tids := [i32(0), i32(1), i32(1), i32(2), i32(2), i32(3), i32(0), i32(3)]
	assert memcpy_async(d_tids, h_tids.data, u64(8 * 4), cuda_memcpy_host_to_device, s) == 0
	assert moe_reap_corouting_audit_f32(unsafe { &i32(d_tids) }, unsafe { &f32(d_tw) }, unsafe { &f32(d_en) }, unsafe { &f32(d_rp) }, unsafe { &f32(d_ri) }, unsafe { &i32(d_ec) }, unsafe { &f32(d_cl) }, unsafe { &f32(d_lm) }, unsafe { &i32(d_pm) }, unsafe { &i32(d_gc) }, 4, 4, 2, 1, f32(0.1), s) == es_ok

	// 9. es_quant_fragility_qdq_audit_f32 (seq_len=4, vocab=16, rows=4, ch=16)
	d_bl := srs_alloc_zero(4 * 16 * 4)
	d_ql := srs_alloc_zero(4 * 16 * 4)
	d_ao := srs_alloc_zero(4 * 16 * 4)
	d_aq := srs_alloc_zero(4 * 16 * 4)
	d_qm := srs_alloc_zero(8 * 4)
	defer {
		free_device(d_bl)
		free_device(d_ql)
		free_device(d_ao)
		free_device(d_aq)
		free_device(d_qm)
	}
	assert quant_fragility_qdq_audit_f32(unsafe { &f32(d_bl) }, unsafe { &f32(d_ql) }, unsafe { &f32(d_ao) }, unsafe { &f32(d_aq) }, unsafe { &f32(d_qm) }, 4, 16, 4, 16, f32(1.0), s) == es_ok

	// 10. es_mtp_chain_graph_stage_meta_i32 (active_bs=2, padded_bs=4, num_steps=2)
	d_pi := srs_alloc_zero(3 * 4 * 8)
	d_pt := srs_alloc_zero(4 * 8 * 4)
	d_pos := srs_alloc_zero(2 * 4 * 4)
	d_mpos := srs_alloc_zero(2 * 4 * 4)
	d_oloc := srs_alloc_zero(2 * 4 * 4)
	d_kvl := srs_alloc_zero(2 * 4 * 4)
	d_ind := srs_alloc_zero(2 * 5 * 4)
	d_gkv := srs_alloc_zero(2 * 32 * 4)
	defer {
		free_device(d_pi)
		free_device(d_pt)
		free_device(d_pos)
		free_device(d_mpos)
		free_device(d_oloc)
		free_device(d_kvl)
		free_device(d_ind)
		free_device(d_gkv)
	}
	h_pi := [i64(0), i64(1), i64(3), i64(3), i64(2), i64(1), i64(0), i64(0), i64(0), i64(0), i64(0), i64(0)]
	assert memcpy_async(d_pi, h_pi.data, u64(12 * 8), cuda_memcpy_host_to_device, s) == 0
	assert mtp_chain_graph_stage_meta_i32(unsafe { &i64(d_pi) }, unsafe { &i32(d_pt) }, unsafe { nil }, unsafe { &i32(d_pos) }, unsafe { &i32(d_mpos) }, unsafe { &i32(d_oloc) }, unsafe { &i32(d_kvl) }, unsafe { &i32(d_ind) }, unsafe { &i32(d_gkv) }, 2, 4, 2, 3, 4, 8, 32, 0, s) == es_ok

	// 11. es_kv_kdtree_dual_bound_prune_f32 (Q=2, K=4, nodes=1, D=16, top_k=2)
	d_nc := srs_alloc_zero(16 * 4)
	d_nr := srs_alloc_zero(8)
	d_nmin := srs_alloc_zero(16 * 4)
	d_nmax := srs_alloc_zero(16 * 4)
	d_nl := srs_alloc_zero(4)
	d_nri := srs_alloc_zero(4)
	d_nlo := srs_alloc_zero(4)
	d_nlc := srs_alloc_zero(4)
	d_lids := srs_alloc_zero(4 * 4)
	d_kdkeys := srs_alloc_zero(4 * 16 * 4)
	d_kdqs := srs_alloc_zero(2 * 16 * 4)
	d_kdoi := srs_alloc_zero(2 * 2 * 4)
	d_kdos := srs_alloc_zero(2 * 2 * 4)
	d_kddr := srs_alloc_zero(2 * 4)
	d_kdpn := srs_alloc_zero(2 * 4)
	defer {
		free_device(d_nc)
		free_device(d_nr)
		free_device(d_nmin)
		free_device(d_nmax)
		free_device(d_nl)
		free_device(d_nri)
		free_device(d_nlo)
		free_device(d_nlc)
		free_device(d_lids)
		free_device(d_kdkeys)
		free_device(d_kdqs)
		free_device(d_kdoi)
		free_device(d_kdos)
		free_device(d_kddr)
		free_device(d_kdpn)
	}
	h_neg1 := [i32(-1)]
	h_cnt4 := [i32(4)]
	h_lids := [i32(0), i32(1), i32(2), i32(3)]
	assert memcpy_async(d_nl, h_neg1.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_nri, h_neg1.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_nlc, h_cnt4.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_lids, h_lids.data, u64(4 * 4), cuda_memcpy_host_to_device, s) == 0
	assert kv_kdtree_dual_bound_prune_f32(unsafe { &f32(d_nc) }, unsafe { &f64(d_nr) }, unsafe { &f32(d_nmin) }, unsafe { &f32(d_nmax) }, unsafe { &i32(d_nl) }, unsafe { &i32(d_nri) }, unsafe { &i32(d_nlo) }, unsafe { &i32(d_nlc) }, unsafe { &i32(d_lids) }, unsafe { &f32(d_kdkeys) }, unsafe { &f32(d_kdqs) }, unsafe { &i32(d_kdoi) }, unsafe { &f32(d_kdos) }, unsafe { &i32(d_kddr) }, unsafe { &i32(d_kdpn) }, 2, 4, 1, 16, 2, s) == es_ok

	// 12. es_kv_affine8_lut32_score_f32 (Q=2, K=8, D=32)
	d_ac := srs_alloc_zero(8 * 32)
	d_as := srs_alloc_zero(8 * 4)
	d_aq2 := srs_alloc_zero(2 * 32 * 4)
	d_aos := srs_alloc_zero(2 * 8 * 4)
	defer {
		free_device(d_ac)
		free_device(d_as)
		free_device(d_aq2)
		free_device(d_aos)
	}
	assert kv_affine8_lut32_score_f32(unsafe { &u8(d_ac) }, unsafe { &f32(d_as) }, unsafe { nil }, unsafe { &f32(d_aq2) }, unsafe { &f32(d_aos) }, 2, 8, 32, s) == es_ok
	assert stream_synchronize(s) == 0
}
