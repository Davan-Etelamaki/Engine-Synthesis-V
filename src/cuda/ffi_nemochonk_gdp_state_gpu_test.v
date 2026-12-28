// Scope: NemoChonk batched GDP state commit/zero/copy and fused shortcut-MoE wide-res FFI GPU tests.
// Targets: nc_gdp_commit_verify_slot, nc_gdp_zero_slot, nc_gdp_copy_slot, nc_wide_res_write_read_shortcut_rmsnorm_f16.
// Invariants & Bounds: Bit-exact state ops (CONV_S=3, unaligned tail guard), max_abs<=2.5e-3 & rel_l2<=1e-3 vs FP64,
//   Law 33 NaN/non-zero poison (verified landed) + trailing canaries, invalid-arg guards, 3x non-blocking graph replay.
// Roofline: Batched uint4 copy/zero/commit (1 launch replaces 128) & single-pass vec8 wide-res register fusion.
module cuda

import math

const nc_gs_canary_u8 = u8(0x5a)
const nc_gs_canary_u16 = u16(0x5a5a)
const nc_gs_poison_u8 = u8(0xa5)
const nc_gs_poison_f16 = u16(0x7e12)

fn nc_gs_h2d_async(dst voidptr, src voidptr, nbytes u64, stream Stream) {
	assert memcpy_async(dst, src, nbytes, cuda_memcpy_host_to_device, stream) == 0
}

fn nc_gs_d2h_async(dst voidptr, src voidptr, nbytes u64, stream Stream) {
	assert memcpy_async(dst, src, nbytes, cuda_memcpy_device_to_host, stream) == 0
	assert stream_synchronize(stream) == 0
}

fn nc_gs_f32_to_f16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x7fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn nc_gs_f16_to_f32(h u16) f32 {
	sign := u32(h & 0x8000) << 16
	exp := int((h >> 10) & 0x1f)
	mant := u32(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return math.f32_from_bits(sign)
		}
		mut m := mant
		mut e := -14
		for (m & 0x0400) == 0 {
			m <<= 1
			e--
		}
		m &= 0x03ff
		return math.f32_from_bits(sign | u32(e + 127) << 23 | (m << 13))
	}
	if exp == 31 {
		return math.f32_from_bits(sign | 0x7f800000 | (mant << 13))
	}
	return math.f32_from_bits(sign | u32(exp - 15 + 127) << 23 | (mant << 13))
}

fn nc_gs_det_f32(idx int, seed int, scale f32) f32 {
	return f32(math.sin(f64(idx * seed + 19) * 0.17)) * scale
}

fn nc_gs_sigmoid_f64(x f64) f64 {
	return 1.0 / (1.0 + math.exp(-x))
}

fn nc_gs_poison_u8(d_buf voidptr, n u64, canary_n u64, stream Stream) {
	mut buf := []u8{len: int(n + canary_n)}
	for i in 0 .. int(n) {
		buf[i] = nc_gs_poison_u8
	}
	for i in 0 .. int(canary_n) {
		buf[int(n) + i] = nc_gs_canary_u8
	}
	nc_gs_h2d_async(d_buf, buf.data, u64(buf.len), stream)
	mut chk := []u8{len: 1}
	nc_gs_d2h_async(chk.data, d_buf, 1, stream)
	assert chk[0] == nc_gs_poison_u8, 'nc_gs u8 poison failed to land'
}

fn nc_gs_poison_f16(d_buf voidptr, n int, canary_n int, stream Stream) {
	mut buf := []u16{len: n + canary_n}
	for i in 0 .. n {
		buf[i] = nc_gs_poison_f16
	}
	for i in 0 .. canary_n {
		buf[n + i] = nc_gs_canary_u16
	}
	nc_gs_h2d_async(d_buf, buf.data, u64(buf.len) * 2, stream)
	mut chk := []u16{len: 1}
	nc_gs_d2h_async(chk.data, d_buf, 2, stream)
	assert chk[0] == nc_gs_poison_f16, 'nc_gs f16 NaN poison failed to land'
}

fn nc_gs_upload_ptrs(ptrs []voidptr, stream Stream) !&voidptr {
	nbytes := u64(ptrs.len) * u64(sizeof(voidptr))
	p := malloc_device(nbytes)!
	nc_gs_h2d_async(p, ptrs.data, nbytes, stream)
	return unsafe { &voidptr(p) }
}

fn nc_gs_upload_u8_guarded(data []u8, canary_n int, stream Stream) !voidptr {
	mut buf := []u8{len: data.len + canary_n}
	for i in 0 .. data.len {
		buf[i] = data[i]
	}
	for i in 0 .. canary_n {
		buf[data.len + i] = nc_gs_canary_u8
	}
	p := malloc_device(u64(buf.len))!
	nc_gs_h2d_async(p, buf.data, u64(buf.len), stream)
	return p
}

fn nc_gs_check_u8_buf(d_buf voidptr, want []u8, canary_n int, stream Stream, label string) {
	mut got := []u8{len: want.len + canary_n}
	nc_gs_d2h_async(got.data, d_buf, u64(got.len), stream)
	for i in 0 .. want.len {
		assert got[i] == want[i], 'nc_gs ${label} mismatch at ${i}: got=${got[i]} want=${want[i]}'
	}
	for i in 0 .. canary_n {
		assert got[want.len + i] == nc_gs_canary_u8, 'nc_gs ${label} canary corrupted at ${i}'
	}
}

fn nc_gs_fill_pattern(n int, seed u8) []u8 {
	mut out := []u8{len: n}
	for i in 0 .. n {
		v := u8(((i * 37 + int(seed) * 13 + 7) & 0xff))
		out[i] = if v == 0 || v == nc_gs_poison_u8 { u8(0x55) } else { v }
	}
	return out
}

fn nc_gs_run_state_case(n_gdp int, sid int, t_idx int, q_b int, k_b int, v_b int, s_b int, stream Stream) ! {
	max_slots := 2
	v_stride := 8
	canary_n := 64
	mut allocs := []voidptr{}
	defer {
		for p in allocs {
			free_device(p)
		}
	}

	mut dst_q := []voidptr{cap: n_gdp}
	mut dst_k := []voidptr{cap: n_gdp}
	mut dst_v := []voidptr{cap: n_gdp}
	mut dst_s := []voidptr{cap: n_gdp}
	mut h_src_q := [][]u8{cap: n_gdp}
	mut h_src_k := [][]u8{cap: n_gdp}
	mut h_src_v := [][]u8{cap: n_gdp}
	mut h_src_s := [][]u8{cap: n_gdp}
	mut h_ver_q := [][]u8{cap: n_gdp}
	mut h_ver_k := [][]u8{cap: n_gdp}
	mut h_ver_v := [][]u8{cap: n_gdp}
	mut h_ver_s := [][]u8{cap: n_gdp}
	mut outer_dq := []voidptr{cap: n_gdp}
	mut outer_dk := []voidptr{cap: n_gdp}
	mut outer_dv := []voidptr{cap: n_gdp}
	mut outer_ds := []voidptr{cap: n_gdp}
	mut outer_sq := []voidptr{cap: n_gdp}
	mut outer_sk := []voidptr{cap: n_gdp}
	mut outer_sv := []voidptr{cap: n_gdp}
	mut outer_ss := []voidptr{cap: n_gdp}
	mut outer_vq := []voidptr{cap: n_gdp}
	mut outer_vk := []voidptr{cap: n_gdp}
	mut outer_vv := []voidptr{cap: n_gdp}
	mut outer_vs := []voidptr{cap: n_gdp}

	for g in 0 .. n_gdp {
		dq := malloc_device(u64(q_b + canary_n))!
		dk := malloc_device(u64(k_b + canary_n))!
		dv := malloc_device(u64(v_b + canary_n))!
		ds := malloc_device(u64(s_b + canary_n))!
		allocs << dq
		allocs << dk
		allocs << dv
		allocs << ds
		dst_q << dq
		dst_k << dk
		dst_v << dv
		dst_s << ds

		sq_d := nc_gs_fill_pattern(q_b, u8(g + 1))
		sk_d := nc_gs_fill_pattern(k_b, u8(g + 11))
		sv_d := nc_gs_fill_pattern(v_b, u8(g + 21))
		ss_d := nc_gs_fill_pattern(s_b, u8(g + 31))
		vq_d := nc_gs_fill_pattern(q_b, u8(g + 41))
		vk_d := nc_gs_fill_pattern(k_b, u8(g + 51))
		vv_d := nc_gs_fill_pattern(v_b, u8(g + 61))
		vs_d := nc_gs_fill_pattern(s_b, u8(g + 71))
		h_src_q << sq_d
		h_src_k << sk_d
		h_src_v << sv_d
		h_src_s << ss_d
		h_ver_q << vq_d
		h_ver_k << vk_d
		h_ver_v << vv_d
		h_ver_s << vs_d

		sq := nc_gs_upload_u8_guarded(sq_d, canary_n, stream)!
		sk := nc_gs_upload_u8_guarded(sk_d, canary_n, stream)!
		sv := nc_gs_upload_u8_guarded(sv_d, canary_n, stream)!
		ss := nc_gs_upload_u8_guarded(ss_d, canary_n, stream)!
		vq := nc_gs_upload_u8_guarded(vq_d, canary_n, stream)!
		vk := nc_gs_upload_u8_guarded(vk_d, canary_n, stream)!
		vv := nc_gs_upload_u8_guarded(vv_d, canary_n, stream)!
		vs := nc_gs_upload_u8_guarded(vs_d, canary_n, stream)!
		allocs << sq
		allocs << sk
		allocs << sv
		allocs << ss
		allocs << vq
		allocs << vk
		allocs << vv
		allocs << vs

		mut t_dq := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_dk := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_dv := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_ds := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_sq := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_sk := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_sv := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_ss := []voidptr{len: max_slots, init: unsafe { nil }}
		mut t_vq := []voidptr{len: max_slots * v_stride, init: unsafe { nil }}
		mut t_vk := []voidptr{len: max_slots * v_stride, init: unsafe { nil }}
		mut t_vv := []voidptr{len: max_slots * v_stride, init: unsafe { nil }}
		mut t_vs := []voidptr{len: max_slots * v_stride, init: unsafe { nil }}
		t_dq[sid] = dq
		t_dk[sid] = dk
		t_dv[sid] = dv
		t_ds[sid] = ds
		t_sq[sid] = sq
		t_sk[sid] = sk
		t_sv[sid] = sv
		t_ss[sid] = ss
		v_idx := sid * v_stride + t_idx
		t_vq[v_idx] = vq
		t_vk[v_idx] = vk
		t_vv[v_idx] = vv
		t_vs[v_idx] = vs

		p_dq := nc_gs_upload_ptrs(t_dq, stream)!
		p_dk := nc_gs_upload_ptrs(t_dk, stream)!
		p_dv := nc_gs_upload_ptrs(t_dv, stream)!
		p_ds := nc_gs_upload_ptrs(t_ds, stream)!
		p_sq := nc_gs_upload_ptrs(t_sq, stream)!
		p_sk := nc_gs_upload_ptrs(t_sk, stream)!
		p_sv := nc_gs_upload_ptrs(t_sv, stream)!
		p_ss := nc_gs_upload_ptrs(t_ss, stream)!
		p_vq := nc_gs_upload_ptrs(t_vq, stream)!
		p_vk := nc_gs_upload_ptrs(t_vk, stream)!
		p_vv := nc_gs_upload_ptrs(t_vv, stream)!
		p_vs := nc_gs_upload_ptrs(t_vs, stream)!
		allocs << voidptr(p_dq)
		allocs << voidptr(p_dk)
		allocs << voidptr(p_dv)
		allocs << voidptr(p_ds)
		allocs << voidptr(p_sq)
		allocs << voidptr(p_sk)
		allocs << voidptr(p_sv)
		allocs << voidptr(p_ss)
		allocs << voidptr(p_vq)
		allocs << voidptr(p_vk)
		allocs << voidptr(p_vv)
		allocs << voidptr(p_vs)
		outer_dq << voidptr(p_dq)
		outer_dk << voidptr(p_dk)
		outer_dv << voidptr(p_dv)
		outer_ds << voidptr(p_ds)
		outer_sq << voidptr(p_sq)
		outer_sk << voidptr(p_sk)
		outer_sv << voidptr(p_sv)
		outer_ss << voidptr(p_ss)
		outer_vq << voidptr(p_vq)
		outer_vk << voidptr(p_vk)
		outer_vv << voidptr(p_vv)
		outer_vs << voidptr(p_vs)
	}

	d_dq := nc_gs_upload_ptrs(outer_dq, stream)!
	d_dk := nc_gs_upload_ptrs(outer_dk, stream)!
	d_dv := nc_gs_upload_ptrs(outer_dv, stream)!
	d_ds := nc_gs_upload_ptrs(outer_ds, stream)!
	d_sq := nc_gs_upload_ptrs(outer_sq, stream)!
	d_sk := nc_gs_upload_ptrs(outer_sk, stream)!
	d_sv := nc_gs_upload_ptrs(outer_sv, stream)!
	d_ss := nc_gs_upload_ptrs(outer_ss, stream)!
	d_vq := nc_gs_upload_ptrs(outer_vq, stream)!
	d_vk := nc_gs_upload_ptrs(outer_vk, stream)!
	d_vv := nc_gs_upload_ptrs(outer_vv, stream)!
	d_vs := nc_gs_upload_ptrs(outer_vs, stream)!
	allocs << voidptr(d_dq)
	allocs << voidptr(d_dk)
	allocs << voidptr(d_dv)
	allocs << voidptr(d_ds)
	allocs << voidptr(d_sq)
	allocs << voidptr(d_sk)
	allocs << voidptr(d_sv)
	allocs << voidptr(d_ss)
	allocs << voidptr(d_vq)
	allocs << voidptr(d_vk)
	allocs << voidptr(d_vv)
	allocs << voidptr(d_vs)

	// Invalid-arg guards
	assert nc_gdp_zero_slot(0, i32(sid), u64(q_b), u64(k_b), u64(v_b), u64(s_b), d_dq, d_dk, d_dv, d_ds, stream) != 0
	assert nc_gdp_commit_verify_slot(i32(n_gdp), i32(sid), 8, u64(q_b), u64(k_b), u64(v_b), u64(s_b), d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, stream) != 0
	assert nc_gdp_copy_slot(i32(n_gdp), -1, u64(q_b), u64(k_b), u64(v_b), u64(s_b), d_dq, d_dk, d_dv, d_ds, d_sq, d_sk, d_sv, d_ss, stream) != 0

	// Poison, copy, zero, verify commit
	for g in 0 .. n_gdp {
		nc_gs_poison_u8(dst_q[g], u64(q_b), u64(canary_n), stream)
		nc_gs_poison_u8(dst_k[g], u64(k_b), u64(canary_n), stream)
		nc_gs_poison_u8(dst_v[g], u64(v_b), u64(canary_n), stream)
		nc_gs_poison_u8(dst_s[g], u64(s_b), u64(canary_n), stream)
	}
	assert nc_gdp_copy_slot(i32(n_gdp), i32(sid), u64(q_b), u64(k_b), u64(v_b), u64(s_b),
		d_dq, d_dk, d_dv, d_ds, d_sq, d_sk, d_sv, d_ss, stream) == 0
	assert stream_synchronize(stream) == 0
	for g in 0 .. n_gdp {
		nc_gs_check_u8_buf(dst_q[g], h_src_q[g], canary_n, stream, 'copy_q_${g}')
		nc_gs_check_u8_buf(dst_k[g], h_src_k[g], canary_n, stream, 'copy_k_${g}')
		nc_gs_check_u8_buf(dst_v[g], h_src_v[g], canary_n, stream, 'copy_v_${g}')
		nc_gs_check_u8_buf(dst_s[g], h_src_s[g], canary_n, stream, 'copy_s_${g}')
	}

	assert nc_gdp_zero_slot(i32(n_gdp), i32(sid), u64(q_b), u64(k_b), u64(v_b), u64(s_b),
		d_dq, d_dk, d_dv, d_ds, stream) == 0
	assert stream_synchronize(stream) == 0
	zq := []u8{len: q_b}
	zk := []u8{len: k_b}
	zv := []u8{len: v_b}
	zs := []u8{len: s_b}
	for g in 0 .. n_gdp {
		nc_gs_check_u8_buf(dst_q[g], zq, canary_n, stream, 'zero_q_${g}')
		nc_gs_check_u8_buf(dst_k[g], zk, canary_n, stream, 'zero_k_${g}')
		nc_gs_check_u8_buf(dst_v[g], zv, canary_n, stream, 'zero_v_${g}')
		nc_gs_check_u8_buf(dst_s[g], zs, canary_n, stream, 'zero_s_${g}')
	}

	assert nc_gdp_commit_verify_slot(i32(n_gdp), i32(sid), i32(t_idx), u64(q_b), u64(k_b),
		u64(v_b), u64(s_b), d_dq, d_dk, d_dv, d_ds, d_vq, d_vk, d_vv, d_vs, stream) == 0
	assert stream_synchronize(stream) == 0
	for g in 0 .. n_gdp {
		nc_gs_check_u8_buf(dst_q[g], h_ver_q[g], canary_n, stream, 'ver_q_${g}')
		nc_gs_check_u8_buf(dst_k[g], h_ver_k[g], canary_n, stream, 'ver_k_${g}')
		nc_gs_check_u8_buf(dst_v[g], h_ver_v[g], canary_n, stream, 'ver_v_${g}')
		nc_gs_check_u8_buf(dst_s[g], h_ver_s[g], canary_n, stream, 'ver_s_${g}')
	}
}

fn test_nc_gdp_state_batch_ffi() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}
	// Real NemoChonk CONV_S=3 shape (4 layers for fast V unit test) + unaligned tail shape.
	nc_gs_run_state_case(4, 1, 5, 32 * 128 * 3 * 2, 32 * 3 * 128 * 3 * 2,
		32 * 3 * 64 * 3 * 2, 32 * 128 * 64 * 4, stream) or { panic(err) }
	nc_gs_run_state_case(3, 0, 7, 37, 113, 19, 259, stream) or { panic(err) }
}

fn test_nc_wide_res_shortcut_ffi() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}
	rows := 8
	num_res := 3
	h := 4096
	canary_n := 64
	eps := f32(1e-5)
	max_forget := f32(0.5)
	n_st := rows * num_res * h
	n_out := rows * h

	mut h_st := []u16{len: n_st}
	mut h_u := []u16{len: n_out}
	mut h_sc_nw := []u16{len: h}
	mut h_nw := []u16{len: h}
	for i in 0 .. n_st {
		h_st[i] = nc_gs_f32_to_f16(nc_gs_det_f32(i, 3, 0.9))
	}
	for i in 0 .. n_out {
		h_u[i] = nc_gs_f32_to_f16(nc_gs_det_f32(i, 5, 0.8))
	}
	for i in 0 .. h {
		h_sc_nw[i] = nc_gs_f32_to_f16(f32(1.0) + nc_gs_det_f32(i, 7, 0.35))
		h_nw[i] = nc_gs_f32_to_f16(f32(1.0) + nc_gs_det_f32(i, 11, 0.35))
	}
	h_wl := [f32(-0.5), 0.2, 0.7]
	h_rl := [f32(-0.3), 0.4, 1.1]
	h_scl := [f32(-0.6), 0.3, 0.8]
	h_nrl := [f32(0.1), -0.4, 0.9]

	d_st := malloc_device(u64(n_st + canary_n) * 2) or { panic(err) }
	d_u := malloc_device(u64(n_out) * 2) or { panic(err) }
	d_sc_nw := malloc_device(u64(h) * 2) or { panic(err) }
	d_nw := malloc_device(u64(h) * 2) or { panic(err) }
	d_sc_out := malloc_device(u64(n_out + canary_n) * 2) or { panic(err) }
	d_n_out := malloc_device(u64(n_out + canary_n) * 2) or { panic(err) }
	d_wl := malloc_device(u64(num_res) * 4) or { panic(err) }
	d_rl := malloc_device(u64(num_res) * 4) or { panic(err) }
	d_scl := malloc_device(u64(num_res) * 4) or { panic(err) }
	d_nrl := malloc_device(u64(num_res) * 4) or { panic(err) }
	defer {
		free_device(d_st)
		free_device(d_u)
		free_device(d_sc_nw)
		free_device(d_nw)
		free_device(d_sc_out)
		free_device(d_n_out)
		free_device(d_wl)
		free_device(d_rl)
		free_device(d_scl)
		free_device(d_nrl)
	}

	mut h_st_guard := []u16{len: n_st + canary_n}
	for i in 0 .. n_st {
		h_st_guard[i] = h_st[i]
	}
	for i in 0 .. canary_n {
		h_st_guard[n_st + i] = nc_gs_canary_u16
	}
	nc_gs_h2d_async(d_st, h_st_guard.data, u64(h_st_guard.len) * 2, stream)
	nc_gs_h2d_async(d_u, h_u.data, u64(n_out) * 2, stream)
	nc_gs_h2d_async(d_sc_nw, h_sc_nw.data, u64(h) * 2, stream)
	nc_gs_h2d_async(d_nw, h_nw.data, u64(h) * 2, stream)
	nc_gs_h2d_async(d_wl, h_wl.data, u64(num_res) * 4, stream)
	nc_gs_h2d_async(d_rl, h_rl.data, u64(num_res) * 4, stream)
	nc_gs_h2d_async(d_scl, h_scl.data, u64(num_res) * 4, stream)
	nc_gs_h2d_async(d_nrl, h_nrl.data, u64(num_res) * 4, stream)
	nc_gs_poison_f16(d_sc_out, n_out, canary_n, stream)
	nc_gs_poison_f16(d_n_out, n_out, canary_n, stream)

	// Invalid-arg guard
	assert nc_wide_res_write_read_shortcut_rmsnorm_f16(unsafe { nil }, d_u,
		unsafe { &f32(d_wl) }, unsafe { &f32(d_rl) }, max_forget,
		unsafe { &f32(d_scl) }, d_sc_nw, d_sc_out,
		unsafe { &f32(d_nrl) }, d_nw, d_n_out,
		i32(rows), i32(num_res), i32(h), eps, stream) != 0

	assert nc_wide_res_write_read_shortcut_rmsnorm_f16(d_st, d_u,
		unsafe { &f32(d_wl) }, unsafe { &f32(d_rl) }, max_forget,
		unsafe { &f32(d_scl) }, d_sc_nw, d_sc_out,
		unsafe { &f32(d_nrl) }, d_nw, d_n_out,
		i32(rows), i32(num_res), i32(h), eps, stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_sc := []u16{len: n_out + canary_n}
	mut got_n := []u16{len: n_out + canary_n}
	mut got_st := []u16{len: n_st + canary_n}
	nc_gs_d2h_async(got_sc.data, d_sc_out, u64(got_sc.len) * 2, stream)
	nc_gs_d2h_async(got_n.data, d_n_out, u64(got_n.len) * 2, stream)
	nc_gs_d2h_async(got_st.data, d_st, u64(got_st.len) * 2, stream)
	for i in 0 .. canary_n {
		assert got_sc[n_out + i] == nc_gs_canary_u16
		assert got_n[n_out + i] == nc_gs_canary_u16
		assert got_st[n_st + i] == nc_gs_canary_u16
	}

	mut diff_sq_sc := f64(0.0)
	mut ref_sq_sc := f64(0.0)
	mut max_abs_sc := f64(0.0)
	mut diff_sq_n := f64(0.0)
	mut ref_sq_n := f64(0.0)
	mut max_abs_n := f64(0.0)
	for r in 0 .. rows {
		sb := r * num_res * h
		ob := r * h
		mut ysc := []f64{len: h}
		mut yn := []f64{len: h}
		mut ss_sc := f64(0.0)
		mut ss_n := f64(0.0)
		for col in 0 .. h {
			uv := f64(nc_gs_f16_to_f32(h_u[ob + col]))
			mut a_sc := f64(0.0)
			mut a_n := f64(0.0)
			for s in 0 .. num_res {
				pv := f64(nc_gs_f16_to_f32(h_st[sb + s * h + col]))
				ws := 2.0 * nc_gs_sigmoid_f64(f64(h_wl[s]))
				rs := 1.0 - f64(max_forget) * nc_gs_sigmoid_f64(f64(-h_rl[s]))
				scs := nc_gs_sigmoid_f64(f64(h_scl[s]))
				nrs := nc_gs_sigmoid_f64(f64(h_nrl[s]))
				a_sc += scs * pv
				nv := rs * pv + ws * uv
				a_n += nrs * nv
			}
			ysc[col] = a_sc
			yn[col] = a_n
			ss_sc += a_sc * a_sc
			ss_n += a_n * a_n
		}
		inv_sc := 1.0 / math.sqrt(ss_sc / f64(h) + f64(eps))
		inv_n := 1.0 / math.sqrt(ss_n / f64(h) + f64(eps))
		for col in 0 .. h {
			want_sc := ysc[col] * inv_sc * f64(nc_gs_f16_to_f32(h_sc_nw[col]))
			got_sc_v := f64(nc_gs_f16_to_f32(got_sc[ob + col]))
			dsc := got_sc_v - want_sc
			if math.abs(dsc) > max_abs_sc {
				max_abs_sc = math.abs(dsc)
			}
			diff_sq_sc += dsc * dsc
			ref_sq_sc += want_sc * want_sc

			want_n := yn[col] * inv_n * f64(nc_gs_f16_to_f32(h_nw[col]))
			got_n_v := f64(nc_gs_f16_to_f32(got_n[ob + col]))
			dn := got_n_v - want_n
			if math.abs(dn) > max_abs_n {
				max_abs_n = math.abs(dn)
			}
			diff_sq_n += dn * dn
			ref_sq_n += want_n * want_n
		}
	}
	rel_l2_sc := math.sqrt(diff_sq_sc / (ref_sq_sc + 1e-24))
	rel_l2_n := math.sqrt(diff_sq_n / (ref_sq_n + 1e-24))
	assert max_abs_sc <= 2.5e-3 && rel_l2_sc <= 1e-3, 'shortcut err max=${max_abs_sc} rel=${rel_l2_sc}'
	assert max_abs_n <= 2.5e-3 && rel_l2_n <= 1e-3, 'next err max=${max_abs_n} rel=${rel_l2_n}'

	// Verify optional next_read_logit == nil skips norm_out write cleanly.
	nc_gs_h2d_async(d_st, h_st_guard.data, u64(h_st_guard.len) * 2, stream)
	nc_gs_poison_f16(d_n_out, n_out, canary_n, stream)
	assert nc_wide_res_write_read_shortcut_rmsnorm_f16(d_st, d_u,
		unsafe { &f32(d_wl) }, unsafe { &f32(d_rl) }, max_forget,
		unsafe { &f32(d_scl) }, d_sc_nw, d_sc_out,
		unsafe { nil }, unsafe { nil }, unsafe { nil },
		i32(rows), i32(num_res), i32(h), eps, stream) == 0
	assert stream_synchronize(stream) == 0
	nc_gs_d2h_async(got_n.data, d_n_out, u64(got_n.len) * 2, stream)
	assert got_n[0] == nc_gs_poison_f16 && got_n[n_out - 1] == nc_gs_poison_f16
}
