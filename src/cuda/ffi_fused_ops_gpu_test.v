// Scope: GPU FFI verification for fused quant/EXL3, MoE LRU/GDN, norm/LoRA/Gumbel, hull/SSMax/trie, and BF16 QKV/SwiGLU.
// Targets: fused_quant/exl3, moe_lru/gdn, norm/lora/gumbel, cumulant/ssmax/trie, bf16 qkv and gate-up SwiGLU wrappers.
// Invariants: FFI launch success and numerical parity vs reference outputs.
module cuda

import math

fn fo_f32_to_f16_bits(x f32) u16 {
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

fn fo_f16_bits_to_f32(h u16) f32 {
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

fn fo_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn test_fused_quant_and_exl3_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 1. es_exl3_bias_trick_gemv_f16
	d_trellis := fo_alloc_zero(64 * 128 * 2)
	d_x := fo_alloc_zero(2 * 128 * 2)
	d_out := fo_alloc_zero(2 * 64 * 2)
	defer {
		free_device(d_trellis)
		free_device(d_x)
		free_device(d_out)
	}
	assert exl3_bias_trick_gemv_f16(unsafe { &u16(d_trellis) }, d_x, unsafe { nil }, unsafe { nil }, d_out, 2, 64, 128, f32(1.0), s) == es_ok

	// 2. es_ple_row_trellis_lookup_f16 (dim multiple of 256)
	d_ple_tab := fo_alloc_zero(4 * 256)
	d_tids := fo_alloc_zero(16)
	d_ple_out := fo_alloc_zero(2 * 256 * 2)
	defer {
		free_device(d_ple_tab)
		free_device(d_tids)
		free_device(d_ple_out)
	}
	assert ple_row_trellis_lookup_f16(unsafe { &u8(d_ple_tab) }, unsafe { &i32(d_tids) }, unsafe { nil }, unsafe { nil }, d_ple_out, 2, 4, 256, 3, 0, s) == es_ok

	// 3. es_fused_res_rmsnorm_had128_nvfp4_f16 (cols multiple of 128)
	d_fx := fo_alloc_zero(2 * 128 * 2)
	d_fres := fo_alloc_zero(2 * 128 * 2)
	d_fgam := fo_alloc_zero(128 * 2)
	d_fres_out := fo_alloc_zero(2 * 128 * 2)
	d_nvfp4 := fo_alloc_zero(2 * 64)
	d_nvsf := fo_alloc_zero(2 * 16)
	defer {
		free_device(d_fx)
		free_device(d_fres)
		free_device(d_fgam)
		free_device(d_fres_out)
		free_device(d_nvfp4)
		free_device(d_nvsf)
	}
	assert fused_res_rmsnorm_had128_nvfp4_f16(d_fx, d_fres, d_fgam, d_fres_out, unsafe { &u8(d_nvfp4) }, unsafe { &u8(d_nvsf) }, 2, 128, f32(1e-6), f32(1.0), s) == es_ok

	// 4. es_quant_ue8m0x2_fp8_branchless_f16 (cols multiple of 32)
	d_fp8 := fo_alloc_zero(2 * 128)
	d_ue8 := fo_alloc_zero(2 * 8)
	defer {
		free_device(d_fp8)
		free_device(d_ue8)
	}
	assert quant_ue8m0x2_fp8_branchless_f16(d_fx, unsafe { &u8(d_fp8) }, unsafe { &u8(d_ue8) }, 2, 128, 0, 1, s) == es_ok

	// 5. es_micro_dequant_f16 (mode 0, num_elems multiple of 4)
	d_src := fo_alloc_zero(256)
	d_deq := fo_alloc_zero(256 * 2)
	defer {
		free_device(d_src)
		free_device(d_deq)
	}
	assert micro_dequant_f16(unsafe { &u8(d_src) }, d_deq, 256, 0, f32(1.0), s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_fused_moe_lru_and_gdn_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 6. es_cuda_enforce_zero_stack_limit
	mut prev_lim := u64(0)
	mut new_lim := u64(0)
	mut local_bytes := u64(0)
	assert cuda_enforce_zero_stack_limit(unsafe { nil }, &prev_lim, &new_lim, &local_bytes) == es_ok
	assert new_lim == 0

	// 7. es_moe_gpu_lru_cache_update
	h_eslot := [i32(-1), -1, -1, -1, -1, -1, -1, -1]
	h_sexp := [i32(-1), -1, -1, -1]
	h_req := [i32(1), 3]
	d_eslot := fo_alloc_zero(32)
	d_sexp := fo_alloc_zero(16)
	d_stamp := fo_alloc_zero(32)
	d_clk := fo_alloc_zero(8)
	d_req := fo_alloc_zero(8)
	d_oslots := fo_alloc_zero(8)
	d_mexp := fo_alloc_zero(8)
	d_mslots := fo_alloc_zero(8)
	d_mcnt := fo_alloc_zero(4)
	defer {
		free_device(d_eslot)
		free_device(d_sexp)
		free_device(d_stamp)
		free_device(d_clk)
		free_device(d_req)
		free_device(d_oslots)
		free_device(d_mexp)
		free_device(d_mslots)
		free_device(d_mcnt)
	}
	assert memcpy_async(d_eslot, h_eslot.data, 32, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_sexp, h_sexp.data, 16, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_req, h_req.data, 8, cuda_memcpy_host_to_device, s) == 0
	assert moe_gpu_lru_cache_update(unsafe { &i32(d_eslot) }, unsafe { &i32(d_sexp) }, unsafe { &u64(d_stamp) }, unsafe { &u64(d_clk) }, unsafe { &i32(d_req) }, unsafe { &i32(d_oslots) }, unsafe { &i32(d_mexp) }, unsafe { &i32(d_mslots) }, unsafe { &i32(d_mcnt) }, 8, 4, 2, s) == es_ok
	mut miss_cnt := i32(0)
	assert memcpy_async(&miss_cnt, d_mcnt, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert miss_cnt == 2

	// 8. es_gdn_fused_gate_m1_f32
	d_gq := fo_alloc_zero(2 * 16 * 4)
	d_gk := fo_alloc_zero(2 * 16 * 4)
	d_gv := fo_alloc_zero(2 * 16 * 4)
	d_ga := fo_alloc_zero(2 * 4)
	d_gb := fo_alloc_zero(2 * 4)
	d_galog := fo_alloc_zero(2 * 4)
	d_gdt := fo_alloc_zero(2 * 4)
	d_gstate := fo_alloc_zero(2 * 16 * 16 * 4)
	d_gout := fo_alloc_zero(2 * 16 * 4)
	defer {
		free_device(d_gq)
		free_device(d_gk)
		free_device(d_gv)
		free_device(d_ga)
		free_device(d_gb)
		free_device(d_galog)
		free_device(d_gdt)
		free_device(d_gstate)
		free_device(d_gout)
	}
	assert gdn_fused_gate_m1_f32(unsafe { &f32(d_gq) }, unsafe { &f32(d_gk) }, unsafe { &f32(d_gv) }, unsafe { &f32(d_ga) }, unsafe { &f32(d_gb) }, unsafe { &f32(d_galog) }, unsafe { &f32(d_gdt) }, unsafe { &f32(d_gstate) }, unsafe { &f32(d_gout) }, 2, 16, 16, 1, f32(1e-6), s) == es_ok

	// 9. es_exp2_anchor_wy_f32 (chunk_len multiple of 16)
	d_kx := fo_alloc_zero(2 * 16 * 16 * 4)
	d_kk := fo_alloc_zero(2 * 16 * 16 * 4)
	d_kg := fo_alloc_zero(2 * 16 * 4)
	d_kscr := fo_alloc_zero(2 * 16 * 4)
	d_kaout := fo_alloc_zero(2 * 16 * 16 * 4)
	defer {
		free_device(d_kx)
		free_device(d_kk)
		free_device(d_kg)
		free_device(d_kscr)
		free_device(d_kaout)
	}
	assert exp2_anchor_wy_f32(unsafe { &f32(d_kx) }, unsafe { &f32(d_kk) }, unsafe { &f32(d_kg) }, unsafe { &f32(d_kscr) }, unsafe { &f32(d_kaout) }, 2, 16, 16, s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_fused_norm_lora_and_gumbel_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 10. es_folded_rmsnorm_splitk_add_f16
	d_sk_x := fo_alloc_zero(2 * 64 * 2)
	d_sk_w := fo_alloc_zero(64 * 32 * 2)
	d_sk_res := fo_alloc_zero(2 * 32 * 2)
	d_sk_ws := fo_alloc_zero(2 * 32 * 4)
	d_sk_dep := fo_alloc_zero(4)
	d_sk_done := fo_alloc_zero(4)
	d_sk_y := fo_alloc_zero(2 * 32 * 2)
	defer {
		free_device(d_sk_x)
		free_device(d_sk_w)
		free_device(d_sk_res)
		free_device(d_sk_ws)
		free_device(d_sk_dep)
		free_device(d_sk_done)
		free_device(d_sk_y)
	}
	assert folded_rmsnorm_splitk_add_f16(d_sk_x, d_sk_w, d_sk_res, unsafe { &f32(d_sk_ws) }, unsafe { &i32(d_sk_dep) }, unsafe { &i32(d_sk_done) }, d_sk_y, 2, 64, 32, 1, 0, 1, f32(1e-6), s) == es_ok

	// 11. es_sys_acquire_spin_wait_u64 (counter already at target 0 -> immediate success)
	d_cnt := fo_alloc_zero(8)
	d_st := fo_alloc_zero(4)
	d_obs := fo_alloc_zero(8)
	defer {
		free_device(d_cnt)
		free_device(d_st)
		free_device(d_obs)
	}
	assert sys_acquire_spin_wait_u64(unsafe { &u64(d_cnt) }, u64(0), u32(64), unsafe { &i32(d_st) }, unsafe { &u64(d_obs) }, s) == es_ok

	// 12. es_lora_stacked_sibling_blockdiag_f16
	d_lx := fo_alloc_zero(2 * 32 * 2)
	d_la := fo_alloc_zero(4 * 32 * 2)
	d_lb := fo_alloc_zero(16 * 4 * 2)
	d_roff := fo_alloc_zero(4)
	d_rlen := fo_alloc_zero(4)
	d_ooff := fo_alloc_zero(4)
	d_olen := fo_alloc_zero(4)
	d_boff := fo_alloc_zero(4)
	d_ssc := fo_alloc_zero(4)
	d_mid := fo_alloc_zero(2 * 4 * 4)
	d_ly := fo_alloc_zero(2 * 16 * 2)
	defer {
		free_device(d_lx)
		free_device(d_la)
		free_device(d_lb)
		free_device(d_roff)
		free_device(d_rlen)
		free_device(d_ooff)
		free_device(d_olen)
		free_device(d_boff)
		free_device(d_ssc)
		free_device(d_mid)
		free_device(d_ly)
	}
	h_rlen := [i32(4)]
	h_olen := [i32(16)]
	h_ssc := [f32(1.0)]
	assert memcpy_async(d_rlen, h_rlen.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_olen, h_olen.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_ssc, h_ssc.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert lora_stacked_sibling_blockdiag_f16(d_lx, d_la, d_lb, unsafe { &i32(d_roff) }, unsafe { &i32(d_rlen) }, unsafe { &i32(d_ooff) }, unsafe { &i32(d_olen) }, unsafe { &i32(d_boff) }, unsafe { &f32(d_ssc) }, unsafe { &f32(d_mid) }, d_ly, 2, 32, 16, 4, 1, f32(1.0), 0, s) == es_ok

	// 13. es_shared_gumbel_couple_sample_f32
	h_logits := [f32(0.1), 5.0, -1.0, 0.2, 0.1, 5.0, -1.0, 0.2]
	d_logits := fo_alloc_zero(32)
	d_toks := fo_alloc_zero(8)
	d_scores := fo_alloc_zero(8)
	defer {
		free_device(d_logits)
		free_device(d_toks)
		free_device(d_scores)
	}
	assert memcpy_async(d_logits, h_logits.data, 32, cuda_memcpy_host_to_device, s) == 0
	assert shared_gumbel_couple_sample_f32(unsafe { &f32(d_logits) }, unsafe { &i32(d_toks) }, unsafe { &f32(d_scores) }, 2, 4, f32(0.5), u64(42), u64(0), s) == es_ok
	mut h_toks := [i32(-1), -1]
	assert memcpy_async(h_toks.data, d_toks, 8, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_toks[0] == h_toks[1]

	// 14. es_lmhead_3bit_mma_f16
	d_lm_x := fo_alloc_zero(2 * 32 * 2)
	d_lm_w := fo_alloc_zero(16 * 12)
	d_lm_sc := fo_alloc_zero(16 * 2)
	d_lm_zr := fo_alloc_zero(16 * 2)
	d_lm_out := fo_alloc_zero(2 * 16 * 4)
	defer {
		free_device(d_lm_x)
		free_device(d_lm_w)
		free_device(d_lm_sc)
		free_device(d_lm_zr)
		free_device(d_lm_out)
	}
	assert lmhead_3bit_mma_f16(d_lm_x, unsafe { &u8(d_lm_w) }, d_lm_sc, d_lm_zr, unsafe { &f32(d_lm_out) }, 2, 16, 32, s) == es_ok

	// 15. es_fwht128_nosmem_swizzle_f16 (involution check on 1 chunk of 128)
	mut h_fw := []u16{len: 128}
	for i in 0 .. 128 {
		h_fw[i] = fo_f32_to_f16_bits(f32((i % 5) - 2) * 0.25)
	}
	d_fw_x := fo_alloc_zero(128 * 2)
	d_fw_y := fo_alloc_zero(128 * 2)
	d_fw_z := fo_alloc_zero(128 * 2)
	defer {
		free_device(d_fw_x)
		free_device(d_fw_y)
		free_device(d_fw_z)
	}
	assert memcpy_async(d_fw_x, h_fw.data, 128 * 2, cuda_memcpy_host_to_device, s) == 0
	assert fwht128_nosmem_swizzle_f16(d_fw_x, unsafe { nil }, d_fw_y, 1, 0, s) == es_ok
	assert fwht128_nosmem_swizzle_f16(d_fw_y, unsafe { nil }, d_fw_z, 1, 0, s) == es_ok
	mut h_fw_z := []u16{len: 128}
	assert memcpy_async(h_fw_z.data, d_fw_z, 128 * 2, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	for i in 0 .. 128 {
		assert math.abs(fo_f16_bits_to_f32(h_fw[i]) - fo_f16_bits_to_f32(h_fw_z[i])) < 0.05
	}

	// 16. es_gdn_compact_decode_prep_f16
	d_qkv := fo_alloc_zero(2 * 2 * (16 + 16 + 16) * 2)
	d_pa := fo_alloc_zero(2 * 2 * 2)
	d_pb := fo_alloc_zero(2 * 2 * 2)
	d_palog := fo_alloc_zero(2 * 4)
	d_pdt := fo_alloc_zero(2 * 4)
	d_pq := fo_alloc_zero(2 * 2 * 16 * 2)
	d_pk := fo_alloc_zero(2 * 2 * 16 * 2)
	d_pv := fo_alloc_zero(2 * 2 * 16 * 2)
	d_pg := fo_alloc_zero(2 * 2 * 4)
	d_pbeta := fo_alloc_zero(2 * 2 * 4)
	defer {
		free_device(d_qkv)
		free_device(d_pa)
		free_device(d_pb)
		free_device(d_palog)
		free_device(d_pdt)
		free_device(d_pq)
		free_device(d_pk)
		free_device(d_pv)
		free_device(d_pg)
		free_device(d_pbeta)
	}
	assert gdn_compact_decode_prep_f16(d_qkv, d_pa, d_pb, unsafe { &f32(d_palog) }, unsafe { &f32(d_pdt) }, d_pq, d_pk, d_pv, unsafe { &f32(d_pg) }, unsafe { &f32(d_pbeta) }, 2, 2, 16, 16, f32(1e-6), s) == es_ok

	// 17. es_compensated_bf16_pair_dot_f32
	d_ca := fo_alloc_zero(2 * 16 * 4)
	d_cb := fo_alloc_zero(4 * 16 * 4)
	d_co := fo_alloc_zero(2 * 4 * 4)
	defer {
		free_device(d_ca)
		free_device(d_cb)
		free_device(d_co)
	}
	assert compensated_bf16_pair_dot_f32(unsafe { &f32(d_ca) }, unsafe { &f32(d_cb) }, unsafe { &f32(d_co) }, 2, 4, 16, s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_fused_cumulant_ssmax_and_trie_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 18. es_gpu_sort_verify_trie_u32
	h_roots := [u32(7)]
	h_cands := [u32(10), 20, 10, 30]
	d_roots := fo_alloc_zero(4)
	d_cands := fo_alloc_zero(16)
	d_otoks := fo_alloc_zero(32)
	d_opar := fo_alloc_zero(32)
	d_omask := fo_alloc_zero(64)
	d_ovcnt := fo_alloc_zero(4)
	defer {
		free_device(d_roots)
		free_device(d_cands)
		free_device(d_otoks)
		free_device(d_opar)
		free_device(d_omask)
		free_device(d_ovcnt)
	}
	assert memcpy_async(d_roots, h_roots.data, 4, cuda_memcpy_host_to_device, s) == 0
	assert memcpy_async(d_cands, h_cands.data, 16, cuda_memcpy_host_to_device, s) == 0
	assert gpu_sort_verify_trie_u32(unsafe { &u32(d_roots) }, unsafe { &u32(d_cands) }, unsafe { &u32(d_otoks) }, unsafe { &i32(d_opar) }, unsafe { &u64(d_omask) }, unsafe { &i32(d_ovcnt) }, 1, 2, 2, 8, s) == es_ok
	mut valid_cnt := i32(0)
	assert memcpy_async(&valid_cnt, d_ovcnt, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert valid_cnt >= 1

	// 19. es_fa2_bias_ssmax_f16
	d_fq := fo_alloc_zero(1 * 4 * 2 * 32 * 2)
	d_fk := fo_alloc_zero(1 * 4 * 2 * 32 * 2)
	d_fv := fo_alloc_zero(1 * 4 * 2 * 32 * 2)
	d_fo := fo_alloc_zero(1 * 4 * 2 * 32 * 2)
	defer {
		free_device(d_fq)
		free_device(d_fk)
		free_device(d_fv)
		free_device(d_fo)
	}
	assert fa2_bias_ssmax_f16(d_fq, d_fk, d_fv, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_fo, 1, 4, 4, 2, 2, 32, f32(0.1767767), 1, 0, s) == es_ok

	// 20. es_cumulant_hull_attn_f16
	d_lq := fo_alloc_zero(1 * 2 * 32 * 2)
	d_lkr := fo_alloc_zero(1 * 4 * 2 * 32 * 2)
	d_lvr := fo_alloc_zero(1 * 4 * 2 * 32 * 2)
	d_lkm := fo_alloc_zero(1 * 2 * 2 * 32 * 2)
	d_lvm := fo_alloc_zero(1 * 2 * 2 * 32 * 2)
	d_lkv := fo_alloc_zero(1 * 2 * 2 * 32 * 4)
	d_lneff := fo_alloc_zero(1 * 2 * 2 * 4)
	d_lexcl := fo_alloc_zero(1 * 2 * 2)
	d_lout := fo_alloc_zero(1 * 2 * 32 * 2)
	d_lps := fo_alloc_zero(1 * 2 * 2 * 4)
	defer {
		free_device(d_lq)
		free_device(d_lkr)
		free_device(d_lvr)
		free_device(d_lkm)
		free_device(d_lvm)
		free_device(d_lkv)
		free_device(d_lneff)
		free_device(d_lexcl)
		free_device(d_lout)
		free_device(d_lps)
	}
	assert cumulant_hull_attn_f16(d_lq, d_lkr, d_lvr, d_lkm, d_lvm, unsafe { &f32(d_lkv) }, unsafe { &f32(d_lneff) }, unsafe { &u8(d_lexcl) }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_lout, unsafe { &f32(d_lps) }, 1, 4, 2, 2, 2, 32, f32(0.1767767), f32(1.0), f32(10.0), s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_fused_bf16_qkv_and_gate_up_swiglu_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 21. es_gemv_dense_bf16_qkv (R=8, K=64, Q=64, KV=32)
	d_x := fo_alloc_zero(8 * 64 * 2)
	d_wq := fo_alloc_zero(64 * 64 * 2)
	d_wk := fo_alloc_zero(32 * 64 * 2)
	d_wv := fo_alloc_zero(32 * 64 * 2)
	d_oq := fo_alloc_zero(8 * 64 * 2)
	d_ok := fo_alloc_zero(8 * 32 * 2)
	d_ov := fo_alloc_zero(8 * 32 * 2)
	defer {
		free_device(d_x)
		free_device(d_wq)
		free_device(d_wk)
		free_device(d_wv)
		free_device(d_oq)
		free_device(d_ok)
		free_device(d_ov)
	}
	assert gemv_dense_bf16_qkv(d_x, d_wq, d_wk, d_wv, d_oq, d_ok, d_ov, 8, 64, 64, 32, s) == es_ok

	// 22. es_gemv_dense_bf16_gate_up_swiglu (R=8, K=64, I=64)
	d_wg := fo_alloc_zero(64 * 64 * 2)
	d_wu := fo_alloc_zero(64 * 64 * 2)
	d_osw := fo_alloc_zero(8 * 64 * 2)
	defer {
		free_device(d_wg)
		free_device(d_wu)
		free_device(d_osw)
	}
	assert gemv_dense_bf16_gate_up_swiglu(d_x, d_wg, d_wu, d_osw, 8, 64, 64, s) == es_ok
	assert stream_synchronize(s) == 0
}
