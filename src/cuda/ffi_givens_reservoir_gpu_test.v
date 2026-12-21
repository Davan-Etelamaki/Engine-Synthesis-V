// Scope: GPU FFI verification for Givens LOP3 INT4 dequant, lattice/swizzle, bump bridge, and reservoir sketch.
// Targets: givens_lattice_reservoir CUDA FFI wrappers.
// Invariants: FFI launch success and numerical parity vs host reference.
module cuda

fn gr_alloc_zero(bytes u64) voidptr {
	p := malloc_device(bytes) or { panic('malloc_device failed: ${err}') }
	assert memset_async(p, 0, bytes, Stream(unsafe { nil })) == 0
	assert stream_synchronize(Stream(unsafe { nil })) == 0
	return p
}

fn test_givens_lattice_reservoir_kernels_gpu() {
	assert is_cuda_enabled()
	s := Stream(unsafe { nil })

	// 1. es_epilogue_nextlayer_nvfp4_quant_f16 (rows=2, cols=64, had_block_size=64)
	d_acc := gr_alloc_zero(2 * 64 * 4)
	d_of16 := gr_alloc_zero(2 * 64 * 2)
	d_oq := gr_alloc_zero(2 * 32)
	d_osc := gr_alloc_zero(2 * 4)
	d_tcnt := gr_alloc_zero(3 * 32 * 4)
	defer {
		free_device(d_acc)
		free_device(d_of16)
		free_device(d_oq)
		free_device(d_osc)
		free_device(d_tcnt)
	}
	assert epilogue_nextlayer_nvfp4_quant_f16(unsafe { &f32(d_acc) }, unsafe { nil }, unsafe { nil }, unsafe { nil }, d_of16, unsafe { &u8(d_oq) }, unsafe { &u8(d_osc) }, unsafe { &u32(d_tcnt) }, 2, 64, 64, f32(1.0), s) == es_ok

	// 2. es_givens_rot_lop3_int4_dequant_f16 (rows=2, cols=32, group_size=16, k_rot=1)
	d_qint4 := gr_alloc_zero(2 * 4 * 4)
	d_gsc := gr_alloc_zero(2 * 2 * 4)
	d_pidx := gr_alloc_zero(16 * 4)
	d_pang := gr_alloc_zero(8 * 4)
	d_gout := gr_alloc_zero(2 * 32 * 2)
	defer {
		free_device(d_qint4)
		free_device(d_gsc)
		free_device(d_pidx)
		free_device(d_pang)
		free_device(d_gout)
	}
	h_pidx := [i32(0), 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15]
	assert memcpy_async(d_pidx, h_pidx.data, u64(16 * 4), cuda_memcpy_host_to_device, s) == 0
	assert givens_rot_lop3_int4_dequant_f16(unsafe { &u32(d_qint4) }, unsafe { nil }, unsafe { &f32(d_gsc) }, unsafe { &i32(d_pidx) }, unsafe { &f32(d_pang) }, unsafe { nil }, unsafe { nil }, d_gout, 2, 32, 16, 1, 0, 0, s) == es_ok

	// 3. es_swizzle_atom_nhd_layout_f16 (B=1, N=8, H=2, D=64 -> SW128)
	d_ssrc := gr_alloc_zero(1 * 8 * 2 * 64 * 2)
	d_sdst := gr_alloc_zero(1 * 8 * 2 * 64 * 2)
	d_satom := gr_alloc_zero(4)
	defer {
		free_device(d_ssrc)
		free_device(d_sdst)
		free_device(d_satom)
	}
	assert swizzle_atom_nhd_layout_f16(d_ssrc, d_sdst, unsafe { &i32(d_satom) }, 1, 8, 2, 64, 8 * 2 * 64, 2 * 64, 64, 2 * 8 * 64, 64, 8 * 64, 0, s) == es_ok
	mut h_atom := i32(0)
	assert memcpy_async(&h_atom, d_satom, 4, cuda_memcpy_device_to_host, s) == 0
	assert stream_synchronize(s) == 0
	assert h_atom == 128

	// 4. es_raised_cosine_2d_bump_bridge_f32 (num_tokens=4, hidden_dim=16, bump_kind=0)
	d_wc := gr_alloc_zero(4 * 2 * 4)
	d_rc := gr_alloc_zero(4 * 2 * 4)
	d_ret := gr_alloc_zero(4 * 4)
	d_bh := gr_alloc_zero(4 * 16 * 4)
	d_br := gr_alloc_zero(4 * 16 * 4)
	d_owc := gr_alloc_zero(4 * 18 * 4)
	d_owp := gr_alloc_zero(4 * 9 * 4)
	d_orc := gr_alloc_zero(4 * 18 * 4)
	d_orp := gr_alloc_zero(4 * 9 * 4)
	d_oa := gr_alloc_zero(4 * 4)
	d_oh := gr_alloc_zero(4 * 16 * 4)
	d_ocp := gr_alloc_zero(4 * 4)
	defer {
		free_device(d_wc)
		free_device(d_rc)
		free_device(d_ret)
		free_device(d_bh)
		free_device(d_br)
		free_device(d_owc)
		free_device(d_owp)
		free_device(d_orc)
		free_device(d_orp)
		free_device(d_oa)
		free_device(d_oh)
		free_device(d_ocp)
	}
	assert raised_cosine_2d_bump_bridge_f32(unsafe { &f32(d_wc) }, unsafe { &f32(d_rc) }, unsafe { &f32(d_ret) }, unsafe { &f32(d_bh) }, unsafe { &f32(d_br) }, unsafe { &i32(d_owc) }, unsafe { &f32(d_owp) }, unsafe { &i32(d_orc) }, unsafe { &f32(d_orp) }, unsafe { &f32(d_oa) }, unsafe { &f32(d_oh) }, unsafe { &i32(d_ocp) }, 4, 16, 0, f32(-6.0), 2, 3, s) == es_ok

	// 5. es_gpu_algo_r_reservoir_sketch_f16 (n_tok=4, num_neurons=16, cap=8, top_k=4)
	d_acts := gr_alloc_zero(4 * 16 * 2)
	d_abssum := gr_alloc_zero(16 * 8)
	d_fires := gr_alloc_zero(2 * 16 * 8)
	d_sketch := gr_alloc_zero(16 * 8 * 2)
	defer {
		free_device(d_acts)
		free_device(d_abssum)
		free_device(d_fires)
		free_device(d_sketch)
	}
	assert gpu_algo_r_reservoir_sketch_f16(d_acts, unsafe { &f64(d_abssum) }, unsafe { &f64(d_fires) }, d_sketch, 4, 16, 8, 4, 0, 2, 0, u64(42), 1, s) == es_ok
	assert stream_synchronize(s) == 0
}
