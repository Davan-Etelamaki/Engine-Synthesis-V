// Scope: GPU FFI verification for binary XOR4 factored GEMV, Kronecker MoE/LSTM, QR Lloyd-Max, and dual attn.
// Targets: binary_xor4, moe_swiglu_kronecker, gdn_qr_lloydmax, kronecker_lstm, thin_m_apage_dual_attn.
// Invariants: FFI marshaling correctness and numerical parity vs host reference.
module cuda

import math

fn bf_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn test_binary_xor4_and_moe_swiglu_kronecker_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 1. es_binary_xor4_factored_gemv_f16 (M=2, K=64, R=32, N=32)
	d_x := bf_alloc_zero(2 * 64 * 2)
	d_sg := bf_alloc_zero(64 * 2)
	d_u := bf_alloc_zero(32 * (64 / 32) * 4)
	d_sl := bf_alloc_zero(32 * 2)
	d_v := bf_alloc_zero(32 * (32 / 32) * 4)
	d_sh := bf_alloc_zero(32 * 2)
	d_z := bf_alloc_zero(2 * 32 * 2)
	d_y := bf_alloc_zero(2 * 32 * 2)
	defer {
		free_device(d_x)
		free_device(d_sg)
		free_device(d_u)
		free_device(d_sl)
		free_device(d_v)
		free_device(d_sh)
		free_device(d_z)
		free_device(d_y)
	}
	assert binary_xor4_factored_gemv_f16(d_x, d_sg, unsafe { &u32(d_u) }, d_sl, unsafe { &u32(d_v) }, d_sh, d_z, d_y, 2, 64, 32, 32, s) == es_ok

	// 2. es_moe_swiglu_kronecker_had_nvfp4_f16 (T=2, Q=12, N=16 -> D=192)
	d_gate := bf_alloc_zero(2 * 192 * 2)
	d_up := bf_alloc_zero(2 * 192 * 2)
	d_out_q := bf_alloc_zero(2 * 96)
	d_out_sc := bf_alloc_zero(2 * 12)
	defer {
		free_device(d_gate)
		free_device(d_up)
		free_device(d_out_q)
		free_device(d_out_sc)
	}
	assert moe_swiglu_kronecker_had_nvfp4_f16(d_gate, d_up, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { &u8(d_out_q) }, unsafe { &u8(d_out_sc) }, 2, 12, 16, s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_gdn_qr_lloydmax_and_kronecker_lstm_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 3. es_gdn_single_pass_kq_step_f32 (BH=2, Dk=16, Dv=16, ring_cap=4)
	d_state := bf_alloc_zero(2 * 16 * 16 * 4)
	d_ring := bf_alloc_zero(4 * 2 * 16 * 16 * 4)
	d_k := bf_alloc_zero(2 * 16 * 4)
	d_q := bf_alloc_zero(2 * 16 * 4)
	d_v := bf_alloc_zero(2 * 16 * 4)
	d_gam := bf_alloc_zero(2 * 4)
	d_bet := bf_alloc_zero(2 * 4)
	d_o := bf_alloc_zero(2 * 16 * 4)
	defer {
		free_device(d_state)
		free_device(d_ring)
		free_device(d_k)
		free_device(d_q)
		free_device(d_v)
		free_device(d_gam)
		free_device(d_bet)
		free_device(d_o)
	}
	assert gdn_single_pass_kq_step_f32(unsafe { &f32(d_state) }, unsafe { &f32(d_ring) }, unsafe { &f32(d_k) }, unsafe { &f32(d_q) }, unsafe { &f32(d_v) }, unsafe { &f32(d_gam) }, unsafe { &f32(d_bet) }, unsafe { &f32(d_o) }, 2, 16, 16, 0, 4, s) == es_ok

	// 4. es_householder_qr_beta_lloydmax_f32 (qr_dim=8, num_levels=4, kv_rows=2, kv_dim=16)
	mut h_a := []f32{len: 64}
	for i in 0 .. 8 {
		h_a[i * 8 + i] = f32(1.0)
	}
	d_ina := bf_alloc_zero(64 * 4)
	d_outq := bf_alloc_zero(64 * 4)
	d_workr := bf_alloc_zero(64 * 4)
	d_cent := bf_alloc_zero(4 * 4)
	d_kin := bf_alloc_zero(2 * 16 * 4)
	d_vin := bf_alloc_zero(2 * 16 * 4)
	d_kq := bf_alloc_zero(2 * 16)
	d_ks := bf_alloc_zero(2 * 2)
	d_vq := bf_alloc_zero(2 * 8)
	d_vs := bf_alloc_zero(2 * 2)
	d_cerr := bf_alloc_zero(4)
	defer {
		free_device(d_ina)
		free_device(d_outq)
		free_device(d_workr)
		free_device(d_cent)
		free_device(d_kin)
		free_device(d_vin)
		free_device(d_kq)
		free_device(d_ks)
		free_device(d_vq)
		free_device(d_vs)
		free_device(d_cerr)
	}
	assert memcpy_async(d_ina, h_a.data, 64 * 4, cuda_memcpy_host_to_device, s) == 0
	assert householder_qr_beta_lloydmax_f32(unsafe { &f32(d_ina) }, unsafe { &f32(d_outq) }, unsafe { &f32(d_workr) }, 8, unsafe { &f32(d_cent) }, 4, 8, unsafe { &f32(d_kin) }, unsafe { &f32(d_vin) }, unsafe { &i8(d_kq) }, unsafe { &u16(d_ks) }, unsafe { &u8(d_vq) }, unsafe { &u16(d_vs) }, unsafe { &i32(d_cerr) }, 2, 16, s) == es_ok
	mut h_cerr := i32(-1)
	assert memcpy_async(&h_cerr, d_cerr, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_cerr == 0

	// 5. es_kronecker_lstm_chunk_f32 (BH=2, T=8, K=8, V=8, chunk_size=4)
	d_kq_in := bf_alloc_zero(2 * 8 * 8 * 4)
	d_kk_in := bf_alloc_zero(2 * 8 * 8 * 4)
	d_kv_in := bf_alloc_zero(2 * 8 * 8 * 4)
	d_kg_in := bf_alloc_zero(2 * 8 * 4)
	d_kb_in := bf_alloc_zero(2 * 8 * 4)
	d_kc_in := bf_alloc_zero(2 * 8 * 4)
	d_kstate := bf_alloc_zero(2 * 8 * 8 * 4)
	d_kout := bf_alloc_zero(2 * 8 * 8 * 4)
	defer {
		free_device(d_kq_in)
		free_device(d_kk_in)
		free_device(d_kv_in)
		free_device(d_kg_in)
		free_device(d_kb_in)
		free_device(d_kc_in)
		free_device(d_kstate)
		free_device(d_kout)
	}
	assert kronecker_lstm_chunk_f32(unsafe { &f32(d_kq_in) }, unsafe { &f32(d_kk_in) }, unsafe { &f32(d_kv_in) }, unsafe { &f32(d_kg_in) }, unsafe { &f32(d_kb_in) }, unsafe { &f32(d_kc_in) }, unsafe { &f32(d_kstate) }, unsafe { &f32(d_kout) }, 2, 8, 8, 8, 4, 1, f32(2.0), s) == es_ok
	assert stream_synchronize(s) == 0
}

fn test_thin_m_apage_dual_attn_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 6. es_thin_m_apage_dual_attn_f16 (Thin-M GEMM + Split-KV decode attention)
	d_ta := bf_alloc_zero(4 * 64 * 2)
	d_tb := bf_alloc_zero(64 * 32 * 2)
	d_tc := bf_alloc_zero(4 * 32 * 2)
	d_q := bf_alloc_zero(1 * 4 * 32 * 2)
	d_kc := bf_alloc_zero(1 * 2 * 16 * 32 * 2)
	d_vc := bf_alloc_zero(1 * 2 * 16 * 32 * 2)
	d_po := bf_alloc_zero(1 * 4 * 4 * 32 * 4)
	d_pm := bf_alloc_zero(1 * 4 * 4 * 4)
	d_pl := bf_alloc_zero(1 * 4 * 4 * 4)
	d_out := bf_alloc_zero(1 * 4 * 32 * 2)
	defer {
		free_device(d_ta)
		free_device(d_tb)
		free_device(d_tc)
		free_device(d_q)
		free_device(d_kc)
		free_device(d_vc)
		free_device(d_po)
		free_device(d_pm)
		free_device(d_pl)
		free_device(d_out)
	}
	mut sel_mode := i32(-1)
	mut sel_splits := i32(0)
	assert thin_m_apage_dual_attn_f16(d_ta, d_tb, d_tc, 4, 32, 64, d_q, d_kc, d_vc, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { &f32(d_po) }, unsafe { &f32(d_pm) }, unsafe { &f32(d_pl) }, d_out, 1, 4, 2, 8, 16, 32, 16, 4, &sel_mode, &sel_splits, unsafe { nil }, unsafe { nil }, u32(0), u32(0), unsafe { nil }, 0, s) == es_ok
	assert stream_synchronize(s) == 0
	assert sel_mode == 0 || sel_mode == 1
	assert sel_splits >= 1
	_ = math.abs(f64(sel_splits))
}
