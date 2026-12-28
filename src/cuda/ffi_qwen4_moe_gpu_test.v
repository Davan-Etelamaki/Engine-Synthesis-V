// Qwen4 MoE router top-k, mixed/uniform EXL3 expert parity, ksplit epilogue,
// L1 coherency, rows8 determinism, and down-decode b3 GPU verification.
module cuda

import math

// --- Shared RNG helper (ffi_waves40_94_parity_gpu_test.v) ---

struct Q4moeW95Rng {
mut:
	state u64
}

fn (mut r Q4moeW95Rng) next_f32() f32 {
	r.state = r.state * 6364136223846793005 + 1442695040888963407
	// Map to [-1.0, 1.0]
	u := u32((r.state >> 33) & 0x7fffffff)
	return (f32(u) / f32(0x7fffffff)) * 2.0 - 1.0
}

// --- Shared helpers (ffi_waves40_94_parity_gpu_test.v) ---

fn q4moe_w95_f32_to_f16(v f32) u16 {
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

fn q4moe_w95_f16_to_f32(h u16) f32 {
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

// =============================================================================
// MoE parity & determinism proofs (from ffi_waves40_94_parity_gpu_test.v)
// =============================================================================

fn test_gpu_moe_router_topk_parity_rows_1_to_8() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	hidden_dim := 2560
	num_experts := 512
	top_k := 8
	max_rows := 16

	mut rng := Q4moeW95Rng{ state: u64(0x95b2c0de87654321) }
	mut h_x := []u16{len: max_rows * hidden_dim}
	mut h_x_f := []f32{len: max_rows * hidden_dim}
	for i in 0 .. h_x.len {
		v := rng.next_f32() * 0.25
		h_x[i] = q4moe_w95_f32_to_f16(v)
		h_x_f[i] = q4moe_w95_f16_to_f32(h_x[i])
	}
	mut h_w := []u16{len: num_experts * hidden_dim}
	mut h_w_f := []f32{len: num_experts * hidden_dim}
	for i in 0 .. h_w.len {
		v := rng.next_f32() * 0.1
		h_w[i] = q4moe_w95_f32_to_f16(v)
		h_w_f[i] = q4moe_w95_f16_to_f32(h_w[i])
	}
	mut h_sgw := []u16{len: hidden_dim}
	mut h_sgw_f := []f32{len: hidden_dim}
	for i in 0 .. hidden_dim {
		v := rng.next_f32() * 0.1
		h_sgw[i] = q4moe_w95_f32_to_f16(v)
		h_sgw_f[i] = q4moe_w95_f16_to_f32(h_sgw[i])
	}

	d_x := malloc_device(u64(h_x.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_w := malloc_device(u64(h_w.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_sgw := malloc_device(u64(h_sgw.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_ids := &i32(malloc_device(u64(max_rows * (top_k + 1)) * 4) or {
		assert false, '${err}'
		return
	})
	d_wts := &f32(malloc_device(u64(max_rows * (top_k + 1)) * 4) or {
		assert false, '${err}'
		return
	})
	d_sg := &f32(malloc_device(u64(max_rows) * 4) or {
		assert false, '${err}'
		return
	})
	defer {
		free_device(d_x)
		free_device(d_w)
		free_device(d_sgw)
		free_device(voidptr(d_ids))
		free_device(voidptr(d_wts))
		free_device(voidptr(d_sg))
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, h_w.data, u64(h_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sgw, h_sgw.data, u64(h_sgw.len) * 2, cuda_memcpy_host_to_device) == 0

	// Compute CPU FP32 reference top-K and shared gate per row
	mut ref_ids := [][]i32{len: max_rows}
	mut ref_wts := [][]f32{len: max_rows}
	mut ref_sg := []f32{len: max_rows}
	for r in 0 .. max_rows {
		mut logits := []f32{len: num_experts}
		mut max_l := f32(-1e30)
		for e in 0 .. num_experts {
			mut acc := f32(0.0)
			for k in 0 .. hidden_dim {
				acc += h_x_f[r * hidden_dim + k] * h_w_f[e * hidden_dim + k]
			}
			logits[e] = acc
			if acc > max_l {
				max_l = acc
			}
		}
		mut sum_exp := f64(0.0)
		mut probs := []f32{len: num_experts}
		for e in 0 .. num_experts {
			p := math.exp(f64(logits[e] - max_l))
			probs[e] = f32(p)
			sum_exp += p
		}
		for e in 0 .. num_experts {
			probs[e] = f32(f64(probs[e]) / sum_exp)
		}
		mut chosen := []i32{len: top_k}
		mut chosen_w := []f32{len: top_k}
		mut used := []bool{len: num_experts}
		mut wsum := f32(0.0)
		for j in 0 .. top_k {
			mut best_e := -1
			mut best_p := f32(-1.0)
			for e in 0 .. num_experts {
				if !used[e] && probs[e] > best_p {
					best_p = probs[e]
					best_e = e
				}
			}
			used[best_e] = true
			chosen[j] = i32(best_e)
			chosen_w[j] = best_p
			wsum += best_p
		}
		for j in 0 .. top_k {
			chosen_w[j] /= wsum
		}
		ref_ids[r] = chosen
		ref_wts[r] = chosen_w

		mut sg_acc := f32(0.0)
		for k in 0 .. hidden_dim {
			sg_acc += h_x_f[r * hidden_dim + k] * h_sgw_f[k]
		}
		ref_sg[r] = f32(1.0 / (1.0 + math.exp(-f64(sg_acc))))
	}

	test_rows := [1, 2, 4, 8]
	for rows in test_rows {
		rc := moe_topk_with_shared_f32(d_x, d_w, d_sgw, d_ids, d_wts, d_sg, i32(rows),
			i32(hidden_dim), i32(num_experts), i32(top_k), 1, stream)
		assert rc == 0, 'moe_topk_with_shared_f32 failed for rows=${rows}: rc=${rc}'
		assert stream_synchronize(stream) == 0

		mut h_ids := []i32{len: rows * (top_k + 1)}
		mut h_wts := []f32{len: rows * (top_k + 1)}
		mut h_sg := []f32{len: rows}
		assert memcpy_sync(h_ids.data, voidptr(d_ids), u64(h_ids.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_wts.data, voidptr(d_wts), u64(h_wts.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(h_sg.data, voidptr(d_sg), u64(h_sg.len) * 4, cuda_memcpy_device_to_host) == 0

		for r in 0 .. rows {
			// Check shared gate sigmoid match
			dsg := math.abs(h_sg[r] - ref_sg[r])
			assert dsg < 5e-3, 'router shared_gate mismatch rows=${rows} r=${r}: gpu=${h_sg[r]} ref=${ref_sg[r]}'
			// Check top-K weights sum to 1.0 and every top-K expert matches reference set
			mut w_sum := f32(0.0)
			for j in 0 .. top_k {
				eid := h_ids[r * (top_k + 1) + j]
				wt := h_wts[r * (top_k + 1) + j]
				w_sum += wt
				assert eid >= 0 && eid < num_experts, 'invalid expert id ${eid}'
				mut found := false
				for jj in 0 .. top_k {
					if ref_ids[r][jj] == eid {
						found = true
						dw := math.abs(wt - ref_wts[r][jj])
						assert dw < 5e-3, 'router weight mismatch rows=${rows} r=${r} eid=${eid}: gpu=${wt} ref=${ref_wts[r][jj]}'
						break
					}
				}
				assert found, 'router top-K expert mismatch rows=${rows} r=${r} gpu_eid=${eid} not in ref=${ref_ids[r]}'
			}
			assert math.abs(w_sum - 1.0) < 2e-3, 'router top-K weights do not sum to 1: ${w_sum}'
		}
	}

	// 10x back-to-back determinism check for rows=8 (pipelined on stream, no sync between calls)
	{
		rows := 8
		mut base_ids := []i32{len: rows * (top_k + 1)}
		mut base_wts := []f32{len: rows * (top_k + 1)}
		mut base_sg := []f32{len: rows}
		assert moe_topk_with_shared_f32(d_x, d_w, d_sgw, d_ids, d_wts, d_sg, i32(rows),
			i32(hidden_dim), i32(num_experts), i32(top_k), 1, stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(base_ids.data, voidptr(d_ids), u64(base_ids.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(base_wts.data, voidptr(d_wts), u64(base_wts.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(base_sg.data, voidptr(d_sg), u64(base_sg.len) * 4, cuda_memcpy_device_to_host) == 0
		for _ in 0 .. 10 {
			assert moe_topk_with_shared_f32(d_x, d_w, d_sgw, d_ids, d_wts, d_sg, i32(rows),
				i32(hidden_dim), i32(num_experts), i32(top_k), 1, stream) == 0
		}
		assert stream_synchronize(stream) == 0
		mut cur_ids := []i32{len: rows * (top_k + 1)}
		mut cur_wts := []f32{len: rows * (top_k + 1)}
		mut cur_sg := []f32{len: rows}
		assert memcpy_sync(cur_ids.data, voidptr(d_ids), u64(cur_ids.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(cur_wts.data, voidptr(d_wts), u64(cur_wts.len) * 4, cuda_memcpy_device_to_host) == 0
		assert memcpy_sync(cur_sg.data, voidptr(d_sg), u64(cur_sg.len) * 4, cuda_memcpy_device_to_host) == 0
		for i in 0 .. base_ids.len {
			assert cur_ids[i] == base_ids[i], 'router determinism id mismatch idx=${i}: ${cur_ids[i]} != ${base_ids[i]}'
			assert cur_wts[i] == base_wts[i], 'router determinism wt mismatch idx=${i}: ${cur_wts[i]} != ${base_wts[i]}'
		}
		for i in 0 .. base_sg.len {
			assert cur_sg[i] == base_sg[i], 'router determinism sg mismatch idx=${i}: ${cur_sg[i]} != ${base_sg[i]}'
		}
	}
}

// Wave 104 proof: End-to-end moe_experts_exl3_mixed rows={1, 4, 8} parity (row 0),
// 5x bit-exact determinism, and canary OOB proof.

fn test_gpu_moe_experts_exl3_mixed_rows1_4_8_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	num_exp := 8
	hidden_dim := 512
	inter_dim := 256
	top_k := 4
	bpw := 3
	cb := 2
	canary_n := 64
	canary_h := u16(0xBEEF)
	max_rows := 16

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, Stream{}) == 0

	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.31 + 0.1) * 0.4)
			h_x[r * hidden_dim + d] = q4moe_w95_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r + k * 2) % num_exp)
			h_wts[r * top_k + k] = f32(0.15 + f64(k) * 0.05)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = q4moe_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = q4moe_w95_f32_to_f16(f32(0.05 + f64(i % 13) * 0.01))
	}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_svh_h[i] = q4moe_w95_f32_to_f16(f32(0.04 + f64(i % 11) * 0.01))
	}
	mut h_gu := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut rng := u32(0x55AA1234)
	for i in 0 .. h_gu.len {
		rng = rng * u32(1664525) + u32(1013904223)
		h_gu[i] = rng
	}
	for i in 0 .. h_dn.len {
		rng = rng * u32(1664525) + u32(1013904223)
		h_dn[i] = rng
	}

	d_x := malloc_device(u64(h_x.len) * 2) or {
		assert false, '${err}'
		return
	}
	d_ids := malloc_device(u64(h_ids.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_wts := malloc_device(u64(h_wts.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or {
		assert false, '${err}'
		return
	}
	d_svh_i := malloc_device(u64(inter_dim) * 2) or {
		assert false, '${err}'
		return
	}
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or {
		assert false, '${err}'
		return
	}
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or {
		assert false, '${err}'
		return
	}
	d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or {
		assert false, '${err}'
		return
	}
	d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or {
		assert false, '${err}'
		return
	}
	d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or {
		assert false, '${err}'
		return
	}
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or {
		assert false, '${err}'
		return
	}
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or {
		assert false, '${err}'
		return
	}
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or {
		assert false, '${err}'
		return
	}
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or {
		assert false, '${err}'
		return
	}
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_svh_i)
		free_device(d_svh_h)
		free_device(d_gu_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_ptrs_gu)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_svh_h)
	}
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	mut ref_r0 := []u16{}
	for rows in [1, 3, 4, 8, 11, 16] {
		out_elems := rows * hidden_dim
		mut h_init := []u16{len: out_elems + canary_n, init: canary_h}
		mut first_out := []u16{}
		for iter in 0 .. 10 {
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
				d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
				bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, Stream{})
			assert rc == 0, 'moe_experts_exl3_mixed failed for rows=${rows}: rc=${rc}'
			mut cur := []u16{len: out_elems + canary_n}
			assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur[out_elems + c] == canary_h, 'moe_experts_exl3_mixed canary corrupted at rows=${rows} c=${c}'
			}
			if iter == 0 {
				first_out = cur.clone()
				if rows == 1 {
					ref_r0 = cur[0..hidden_dim].clone()
				} else {
					for d in 0 .. hidden_dim {
						v1 := f64(q4moe_w95_f16_to_f32(ref_r0[d]))
						vr := f64(q4moe_w95_f16_to_f32(cur[d]))
						assert !math.is_nan(vr) && !math.is_inf(vr, 0), 'moe_experts_exl3_mixed NaN/Inf at rows=${rows} d=${d}'
						assert math.abs(vr - v1) <= 0.05, 'moe_experts_exl3_mixed row0 parity failed at rows=${rows} d=${d}: got=${vr} ref=${v1}'
					}
				}
			} else {
				for i in 0 .. out_elems {
					assert cur[i] == first_out[i], 'moe_experts_exl3_mixed non-deterministic at rows=${rows} iter=${iter} idx=${i}'
				}
			}
		}
	}
}

fn test_gpu_moe_topk_with_shared_rows1_4_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	hidden_dim := 2560
	num_experts := 256
	top_k := 8
	stride := top_k + 1
	max_rows := 4

	mut h_x := []u16{len: max_rows * hidden_dim}
	mut h_w := []u16{len: num_experts * hidden_dim}
	mut h_sw := []u16{len: hidden_dim}
	for i in 0 .. h_x.len {
		h_x[i] = q4moe_w95_f32_to_f16(f32(((i * 17 + 5) % 29) - 14) * 0.03125)
	}
	for i in 0 .. h_w.len {
		h_w[i] = q4moe_w95_f32_to_f16(f32(((i * 13 + 7) % 23) - 11) * 0.015625)
	}
	for i in 0 .. h_sw.len {
		h_sw[i] = q4moe_w95_f32_to_f16(f32(((i * 11 + 3) % 19) - 9) * 0.015625)
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_w := malloc_device(u64(h_w.len) * 2) or { panic(err) }
	d_sw := malloc_device(u64(h_sw.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(max_rows * stride) * 4) or { panic(err) }
	d_wts := malloc_device(u64(max_rows * stride) * 4) or { panic(err) }
	d_sg := malloc_device(u64(max_rows) * 4) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_w)
		free_device(d_sw)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}

	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, h_w.data, u64(h_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sw, h_sw.data, u64(h_sw.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4] {
		mut first_ids := []i32{}
		mut first_wts := []f32{}
		mut first_sg := []f32{}
		for iter in 0 .. 10 {
			rc := moe_topk_with_shared_f32(d_x, d_w, d_sw, &i32(d_ids), &f32(d_wts), &f32(d_sg),
				i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, Stream{})
			assert rc == 0, 'moe_topk_with_shared_f32 failed rows=${rows}: rc=${rc}'
			mut cur_ids := []i32{len: rows * stride}
			mut cur_wts := []f32{len: rows * stride}
			mut cur_sg := []f32{len: rows}
			assert memcpy_sync(cur_ids.data, d_ids, u64(cur_ids.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_wts.data, d_wts, u64(cur_wts.len) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_sg.data, d_sg, u64(cur_sg.len) * 4, cuda_memcpy_device_to_host) == 0
			if iter == 0 {
				first_ids = cur_ids.clone()
				first_wts = cur_wts.clone()
				first_sg = cur_sg.clone()
				for r in 0 .. rows {
					mut wsum := f64(0.0)
					for k in 0 .. top_k {
						eid := first_ids[r * stride + k]
						w := f64(first_wts[r * stride + k])
						assert eid >= 0 && eid < num_experts, 'invalid expert id ${eid}'
						assert !math.is_nan(w) && w >= 0.0, 'invalid weight ${w}'
						wsum += w
					}
					assert math.abs(wsum - 1.0) <= 1e-2, 'unnormalized topk weights rows=${rows} r=${r}: sum=${wsum}'
					assert first_ids[r * stride + top_k] == num_experts, 'shared expert slot mismatch'
				}
			} else {
				for i in 0 .. cur_ids.len {
					assert cur_ids[i] == first_ids[i], 'moe_topk_with_shared_f32 ids non-deterministic rows=${rows} iter=${iter} i=${i}'
					assert cur_wts[i] == first_wts[i], 'moe_topk_with_shared_f32 wts non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
				for r in 0 .. rows {
					assert cur_sg[r] == first_sg[r], 'moe_topk_with_shared_f32 sg non-deterministic rows=${rows} iter=${iter} r=${r}'
				}
			}
		}
	}
}

// Wave 130 proof: End-to-end moe_experts_exl3_mixed at Qwen3.8-Flash-Next prod shape
// (hidden_dim=2560, inter_dim=512, top_k=9, bpw=3, cb=2) exercising zero-atomic PDL-chained
// moe_exl3_gu_ksplit_epilogue_kernel + launch_moe_det_reduce_f16_to_f16 for rows={1, 4, 8}.

fn test_gpu_moe_ksplit_epilogue_prod_shape() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	num_exp := 16
	hidden_dim := 2560
	inter_dim := 512
	top_k := 9
	bpw := 3
	cb := 2
	canary_n := 64
	canary_h := u16(0xBEEF)
	max_rows := 8

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, Stream{}) == 0

	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw)
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw)

	mut h_x := []u16{len: max_rows * hidden_dim}
	for r in 0 .. max_rows {
		for d in 0 .. hidden_dim {
			v := f32(math.sin(f64(d) * 0.013 + f64(r) * 0.29 + 0.15) * 0.03)
			h_x[r * hidden_dim + d] = q4moe_w95_f32_to_f16(v)
		}
	}
	mut h_ids := []i32{len: max_rows * top_k}
	mut h_wts := []f32{len: max_rows * top_k}
	for r in 0 .. max_rows {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * 3 + k * 2) % num_exp)
			h_wts[r * top_k + k] = f32(0.08 + f64(k) * 0.02)
		}
	}
	mut h_suh_h := []u16{len: hidden_dim}
	mut h_svh_i := []u16{len: inter_dim}
	mut h_svh_h := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		h_suh_h[i] = q4moe_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		h_svh_h[i] = q4moe_w95_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
	}
	for i in 0 .. inter_dim {
		h_svh_i[i] = q4moe_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
	}

	mut h_gu := []u32{len: num_exp * gu_u32}
	mut h_dn := []u32{len: num_exp * dn_u32}
	mut seed := u32(0x9E3779B9)
	for i in 0 .. h_gu.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_gu[i] = seed
	}
	for i in 0 .. h_dn.len {
		seed = seed * u32(1664525) + u32(1013904223)
		h_dn[i] = seed
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
	d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
	d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or { panic(err) }
	d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
	d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_suh_h)
		free_device(d_svh_i)
		free_device(d_svh_h)
		free_device(d_gu_all)
		free_device(d_dn_all)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_ptrs_gu)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_suh_h)
		free_device(d_ptrs_svh_i)
		free_device(d_ptrs_svh_h)
	}
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0

	mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
	mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
	for e in 0 .. num_exp {
		h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(gu_u32) * 4) }
		h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
		h_ptrs_suh_h[e] = d_suh_h
		h_ptrs_svh_i[e] = d_svh_i
		h_ptrs_svh_h[e] = d_svh_h
	}
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	mut ref_r0 := []u16{}
	for rows in [1, 4, 8] {
		out_elems := rows * hidden_dim
		mut h_init := []u16{len: out_elems + canary_n, init: canary_h}
		mut first_out := []u16{}
		for iter in 0 .. 10 {
			assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
			rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
				&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
				d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
				bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, Stream{})
			assert rc == 0, 'moe prod shape failed rows=${rows}: rc=${rc}'
			mut cur := []u16{len: out_elems + canary_n}
			assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
			for c in 0 .. canary_n {
				assert cur[out_elems + c] == canary_h, 'moe prod shape canary corrupted rows=${rows} c=${c}'
			}
			if iter == 0 {
				first_out = cur.clone()
				if rows == 1 {
					ref_r0 = cur[0..hidden_dim].clone()
				} else {
					for d in 0 .. hidden_dim {
						v1 := f64(q4moe_w95_f16_to_f32(ref_r0[d]))
						vr := f64(q4moe_w95_f16_to_f32(cur[d]))
						assert !math.is_nan(vr) && !math.is_inf(vr, 0), 'moe prod shape NaN/Inf rows=${rows} d=${d}'
						assert math.abs(vr - v1) <= 0.05 + 0.015 * math.abs(v1), 'moe prod shape row0 parity failed rows=${rows} d=${d}: got=${vr} ref=${v1}'
					}
				}
			} else {
				for i in 0 .. out_elems {
					assert cur[i] == first_out[i], 'moe prod shape non-deterministic rows=${rows} iter=${iter} idx=${i}'
				}
			}
		}
	}
}

fn test_gpu_moe_topk_mutated_x_l1_coherency() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	hidden_dim := 2560
	num_experts := 512
	top_k := 8
	out_stride := top_k + 1
	max_rows := 8

	mut seed := u32(0x1430CAFE)
	mut h_x1 := []u16{len: max_rows * hidden_dim}
	mut h_x2 := []u16{len: max_rows * hidden_dim}
	for i in 0 .. h_x1.len {
		seed = seed * 1664525 + 1013904223
		h_x1[i] = q4moe_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
		seed = seed * 1664525 + 1013904223
		h_x2[i] = q4moe_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.5)
	}
	mut h_w := []u16{len: num_experts * hidden_dim}
	for i in 0 .. h_w.len {
		seed = seed * 1664525 + 1013904223
		h_w[i] = q4moe_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}
	mut h_sgw := []u16{len: hidden_dim}
	for i in 0 .. hidden_dim {
		seed = seed * 1664525 + 1013904223
		h_sgw[i] = q4moe_w95_f32_to_f16((f32(i32((seed >> 16) & 0xFFFF) - 32768) / 32768.0) * 0.1)
	}

	d_x := malloc_device(u64(max_rows * hidden_dim) * 2) or { panic(err) }
	d_w := malloc_device(u64(num_experts * hidden_dim) * 2) or { panic(err) }
	d_sgw := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_ids := malloc_device(u64(max_rows * out_stride) * 4) or { panic(err) }
	d_wts := malloc_device(u64(max_rows * out_stride) * 4) or { panic(err) }
	d_sg := malloc_device(u64(max_rows) * 4) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_w)
		free_device(d_sgw)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_sg)
	}
	assert memcpy_sync(d_w, h_w.data, u64(h_w.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_sgw, h_sgw.data, u64(h_sgw.len) * 2, cuda_memcpy_host_to_device) == 0

	for rows in [1, 4, 8] {
		n_out := rows * out_stride
		assert memcpy_sync(d_x, h_x1.data, u64(rows * hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert moe_topk_with_shared_f32(d_x, d_w, d_sgw, &i32(d_ids), &f32(d_wts), &f32(d_sg),
			i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, Stream{}) == 0
		mut ids1 := []i32{len: n_out}
		assert memcpy_sync(ids1.data, d_ids, u64(n_out) * 4, cuda_memcpy_device_to_host) == 0

		// Overwrite d_x in-place at identical GPU address with X2 and verify no stale L1 read + 10x determinism.
		assert memcpy_sync(d_x, h_x2.data, u64(rows * hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
		mut first_ids2 := []i32{}
		mut first_wts2 := []f32{}
		for iter in 0 .. 10 {
			assert moe_topk_with_shared_f32(d_x, d_w, d_sgw, &i32(d_ids), &f32(d_wts), &f32(d_sg),
				i32(rows), i32(hidden_dim), i32(num_experts), i32(top_k), 1, Stream{}) == 0
			mut cur_ids := []i32{len: n_out}
			mut cur_wts := []f32{len: n_out}
			assert memcpy_sync(cur_ids.data, d_ids, u64(n_out) * 4, cuda_memcpy_device_to_host) == 0
			assert memcpy_sync(cur_wts.data, d_wts, u64(n_out) * 4, cuda_memcpy_device_to_host) == 0
			if iter == 0 {
				first_ids2 = cur_ids.clone()
				first_wts2 = cur_wts.clone()
				mut any_diff := false
				for i in 0 .. n_out {
					if first_ids2[i] != ids1[i] {
						any_diff = true
						break
					}
				}
				assert any_diff, 'moe_topk_with_shared_f32 mutated-X returned identical IDs (possible stale L1) rows=${rows}'
			} else {
				for i in 0 .. n_out {
					assert cur_ids[i] == first_ids2[i], 'moe_topk_with_shared_f32 ids non-deterministic rows=${rows} iter=${iter} i=${i}'
					assert cur_wts[i] == first_wts2[i], 'moe_topk_with_shared_f32 wts non-deterministic rows=${rows} iter=${iter} i=${i}'
				}
			}
		}
	}
}

fn test_gpu_moe_experts_exl3_prod_shape_rows8_determinism() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	hidden_dim := 2560
	inter_dim := 512
	top_k := 8
	num_exp := 64
	bpw := 3
	cb := 0
	rows_max := 8
	gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * 8 * bpw
	dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * 8 * bpw

	mut h_x := []u16{len: rows_max * hidden_dim}
	for i in 0 .. h_x.len {
		h_x[i] = q4moe_w95_f32_to_f16(f32(((i * 11 + 3) % 19) - 9) * 0.03125)
	}
	mut h_gu := []u32{len: gu_u32, init: u32(0x13572468)}
	mut h_dn := []u32{len: dn_u32, init: u32(0x24681357)}
	mut h_one_h := []u16{len: hidden_dim, init: q4moe_w95_f32_to_f16(1.0)}
	mut h_one_i := []u16{len: inter_dim, init: q4moe_w95_f32_to_f16(1.0)}
	mut h_ids := []i32{len: rows_max * top_k}
	mut h_wts := []f32{len: rows_max * top_k}
	for r in 0 .. rows_max {
		for k in 0 .. top_k {
			h_ids[r * top_k + k] = i32((r * top_k + k) % num_exp)
			h_wts[r * top_k + k] = f32(1.0 / f64(top_k))
		}
	}

	d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
	d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
	d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
	d_gu := malloc_device(u64(gu_u32) * 4) or { panic(err) }
	d_dn := malloc_device(u64(dn_u32) * 4) or { panic(err) }
	d_one_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
	d_one_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
	d_scratch := malloc_device(u64(rows_max * top_k * inter_dim) * 2) or { panic(err) }
	d_out := malloc_device(u64(rows_max * hidden_dim) * 2) or { panic(err) }
	d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	d_ptrs_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
	defer {
		free_device(d_x)
		free_device(d_ids)
		free_device(d_wts)
		free_device(d_gu)
		free_device(d_dn)
		free_device(d_one_h)
		free_device(d_one_i)
		free_device(d_scratch)
		free_device(d_out)
		free_device(d_ptrs_gu)
		free_device(d_ptrs_dn)
		free_device(d_ptrs_h)
		free_device(d_ptrs_i)
	}
	mut h_ptrs_gu := []voidptr{len: num_exp, init: d_gu}
	mut h_ptrs_dn := []voidptr{len: num_exp, init: d_dn}
	mut h_ptrs_h := []voidptr{len: num_exp, init: d_one_h}
	mut h_ptrs_i := []voidptr{len: num_exp, init: d_one_i}
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gu, h_gu.data, u64(gu_u32) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dn, h_dn.data, u64(dn_u32) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_one_h, h_one_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_one_i, h_one_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_h, h_ptrs_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ptrs_i, h_ptrs_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

	// Reference: rows=1 for row 0 with 10x bit-exact determinism (dn_split_k=1 path)
	mut ref_r0 := []u16{}
	for iter in 0 .. 10 {
		assert moe_experts_exl3_mixed(d_x, unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) },
			unsafe { &voidptr(d_ptrs_gu) }, unsafe { &voidptr(d_ptrs_h) }, unsafe { &voidptr(d_ptrs_i) },
			unsafe { &voidptr(d_ptrs_gu) }, unsafe { &voidptr(d_ptrs_h) }, unsafe { &voidptr(d_ptrs_i) },
			unsafe { &voidptr(d_ptrs_dn) }, unsafe { &voidptr(d_ptrs_i) }, unsafe { &voidptr(d_ptrs_h) },
			d_scratch, d_out, 1, hidden_dim, inter_dim, top_k,
			bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, Stream{}) == 0
		mut cur_r0 := []u16{len: hidden_dim}
		assert memcpy_sync(cur_r0.data, d_out, u64(hidden_dim) * 2, cuda_memcpy_device_to_host) == 0
		if iter == 0 {
			ref_r0 = cur_r0.clone()
		} else {
			for d in 0 .. hidden_dim {
				assert cur_r0[d] == ref_r0[d], 'prod-shape rows=1 non-deterministic iter=${iter} d=${d}'
			}
		}
	}

	// Prod-shape rows=8 (64 distinct expert pairs) 10x bit-exact determinism + row0 parity
	mut first_out := []u16{}
	for iter in 0 .. 10 {
		assert moe_experts_exl3_mixed(d_x, unsafe { &i32(d_ids) }, unsafe { &f32(d_wts) },
			unsafe { &voidptr(d_ptrs_gu) }, unsafe { &voidptr(d_ptrs_h) }, unsafe { &voidptr(d_ptrs_i) },
			unsafe { &voidptr(d_ptrs_gu) }, unsafe { &voidptr(d_ptrs_h) }, unsafe { &voidptr(d_ptrs_i) },
			unsafe { &voidptr(d_ptrs_dn) }, unsafe { &voidptr(d_ptrs_i) }, unsafe { &voidptr(d_ptrs_h) },
			d_scratch, d_out, rows_max, hidden_dim, inter_dim, top_k,
			bpw, bpw, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, Stream{}) == 0
		mut cur := []u16{len: rows_max * hidden_dim}
		assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
		if iter == 0 {
			first_out = cur.clone()
			for d in 0 .. hidden_dim {
				v1 := f64(q4moe_w95_f16_to_f32(ref_r0[d]))
				vr := f64(q4moe_w95_f16_to_f32(cur[d]))
				assert !math.is_nan(vr) && !math.is_inf(vr, 0)
				assert math.abs(vr - v1) <= 0.05 + 0.005 * math.abs(v1), 'prod-shape rows=8 row0 parity d=${d}: got=${vr} ref=${v1}'
			}
		} else {
			for i in 0 .. cur.len {
				assert cur[i] == first_out[i], 'prod-shape rows=8 non-deterministic iter=${iter} i=${i}'
			}
		}
	}
}

// Wave 164 proof: moe_exl3_down_accum_kernel<3, 2, 2, true> (moe_dn_b3_wnt8_pipelined STACK:0)
// at Qwen3.8-Flash-Next prod shape (hidden_dim=2560, inter_dim=640, top_k=8, bpw=3, cb=2):
// rows=1 decode vs rows=4 grouped parity, non-zero finite check, canary OOB, and 10x bit-exact determinism.

fn test_gpu_moe_exl3_down_decode_b3_parity() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	num_exp := 16
	hidden_dim := 2560
	inter_dim := 640
	top_k := 8
	bpw := 3
	cb := 2
	canary_n := 64
	canary_h := u16(0xBEEF)
	max_rows := 8

	assert moe_prealloc_workspace(max_rows, hidden_dim, top_k, Stream{}) == 0

	for bpw_loop in [3, 4] {
		bpw_cur := bpw_loop
		_ = bpw
		gu_u32 := (hidden_dim / 16) * (inter_dim / 16) * (8 * bpw_cur)
		dn_u32 := (inter_dim / 16) * (hidden_dim / 16) * (8 * bpw_cur)

		mut h_x := []u16{len: max_rows * hidden_dim}
		for r in 0 .. max_rows {
			for d in 0 .. hidden_dim {
				v := f32(math.sin(f64(d) * 0.017 + f64(r) * 0.31 + 0.11) * 0.03)
				h_x[r * hidden_dim + d] = q4moe_w95_f32_to_f16(v)
			}
		}
		mut h_ids := []i32{len: max_rows * top_k}
		mut h_wts := []f32{len: max_rows * top_k}
		for r in 0 .. max_rows {
			for k in 0 .. top_k {
				h_ids[r * top_k + k] = i32((r * 5 + k * 3) % num_exp)
				h_wts[r * top_k + k] = f32(0.10 + f64(k) * 0.015)
			}
		}
		mut h_suh_h := []u16{len: hidden_dim}
		mut h_svh_i := []u16{len: inter_dim}
		mut h_svh_h := []u16{len: hidden_dim}
		for i in 0 .. hidden_dim {
			h_suh_h[i] = q4moe_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
			h_svh_h[i] = q4moe_w95_f32_to_f16(if (i & 2) == 0 { f32(1.0) } else { f32(-1.0) })
		}
		for i in 0 .. inter_dim {
			h_svh_i[i] = q4moe_w95_f32_to_f16(if (i & 1) == 0 { f32(1.0) } else { f32(-1.0) })
		}

		mut h_gu := []u32{len: num_exp * gu_u32}
		mut h_dn := []u32{len: num_exp * dn_u32}
		mut seed := u32(0x164B3D01)
		for i in 0 .. h_gu.len {
			seed = seed * u32(1664525) + u32(1013904223)
			h_gu[i] = seed
		}
		for i in 0 .. h_dn.len {
			seed = seed * u32(1664525) + u32(1013904223)
			h_dn[i] = seed
		}

		d_x := malloc_device(u64(h_x.len) * 2) or { panic(err) }
		d_ids := malloc_device(u64(h_ids.len) * 4) or { panic(err) }
		d_wts := malloc_device(u64(h_wts.len) * 4) or { panic(err) }
		d_suh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
		d_svh_i := malloc_device(u64(inter_dim) * 2) or { panic(err) }
		d_svh_h := malloc_device(u64(hidden_dim) * 2) or { panic(err) }
		d_gu_all := malloc_device(u64(h_gu.len) * 4) or { panic(err) }
		d_dn_all := malloc_device(u64(h_dn.len) * 4) or { panic(err) }
		d_scratch := malloc_device(u64(max_rows * top_k * inter_dim) * 4) or { panic(err) }
		d_out := malloc_device(u64(max_rows * hidden_dim + canary_n) * 2) or { panic(err) }
		d_ptrs_gu := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
		d_ptrs_dn := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
		d_ptrs_suh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
		d_ptrs_svh_i := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
		d_ptrs_svh_h := malloc_device(u64(num_exp) * sizeof(voidptr)) or { panic(err) }
		defer {
			free_device(d_x)
			free_device(d_ids)
			free_device(d_wts)
			free_device(d_suh_h)
			free_device(d_svh_i)
			free_device(d_svh_h)
			free_device(d_gu_all)
			free_device(d_dn_all)
			free_device(d_scratch)
			free_device(d_out)
			free_device(d_ptrs_gu)
			free_device(d_ptrs_dn)
			free_device(d_ptrs_suh_h)
			free_device(d_ptrs_svh_i)
			free_device(d_ptrs_svh_h)
		}

		assert memcpy_sync(d_x, h_x.data, u64(h_x.len) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ids, h_ids.data, u64(h_ids.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_wts, h_wts.data, u64(h_wts.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_suh_h, h_suh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh_i, h_svh_i.data, u64(inter_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_svh_h, h_svh_h.data, u64(hidden_dim) * 2, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_gu_all, h_gu.data, u64(h_gu.len) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_dn_all, h_dn.data, u64(h_dn.len) * 4, cuda_memcpy_host_to_device) == 0

		mut h_ptrs_gu := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_dn := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_suh_h := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_svh_i := []voidptr{len: num_exp, init: unsafe { nil }}
		mut h_ptrs_svh_h := []voidptr{len: num_exp, init: unsafe { nil }}
		for e in 0 .. num_exp {
			h_ptrs_gu[e] = unsafe { voidptr(&u8(d_gu_all) + u64(e) * u64(gu_u32) * 4) }
			h_ptrs_dn[e] = unsafe { voidptr(&u8(d_dn_all) + u64(e) * u64(dn_u32) * 4) }
			h_ptrs_suh_h[e] = d_suh_h
			h_ptrs_svh_i[e] = d_svh_i
			h_ptrs_svh_h[e] = d_svh_h
		}
		assert memcpy_sync(d_ptrs_gu, h_ptrs_gu.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ptrs_dn, h_ptrs_dn.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ptrs_suh_h, h_ptrs_suh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ptrs_svh_i, h_ptrs_svh_i.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(d_ptrs_svh_h, h_ptrs_svh_h.data, u64(num_exp) * sizeof(voidptr), cuda_memcpy_host_to_device) == 0

		mut ref_r0 := []u16{}
		for rows in [1, 4, 8] {
			out_elems := rows * hidden_dim
			mut h_init := []u16{len: out_elems + canary_n, init: canary_h}
			mut first_out := []u16{}
			for iter in 0 .. 10 {
				assert memcpy_sync(d_out, h_init.data, u64(h_init.len) * 2, cuda_memcpy_host_to_device) == 0
				rc := moe_experts_exl3_mixed(d_x, &i32(d_ids), &f32(d_wts),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_gu), &voidptr(d_ptrs_suh_h), &voidptr(d_ptrs_svh_i),
					&voidptr(d_ptrs_dn), &voidptr(d_ptrs_svh_i), &voidptr(d_ptrs_svh_h),
					d_scratch, d_out, rows, hidden_dim, inter_dim, top_k,
					bpw_cur, bpw_cur, unsafe { nil }, unsafe { nil }, unsafe { nil }, cb, Stream{})
				assert rc == 0, 'moe_dn_b3 prod shape failed bpw=${bpw_cur} rows=${rows}: rc=${rc}'
				mut cur := []u16{len: out_elems + canary_n}
				assert memcpy_sync(cur.data, d_out, u64(cur.len) * 2, cuda_memcpy_device_to_host) == 0
				for c in 0 .. canary_n {
					assert cur[out_elems + c] == canary_h, 'moe_dn_b3 canary corrupted rows=${rows} c=${c}'
				}
				if iter == 0 {
					first_out = cur.clone()
					mut nonzero := 0
					for d in 0 .. hidden_dim {
						v := f64(q4moe_w95_f16_to_f32(cur[d]))
						assert !math.is_nan(v) && !math.is_inf(v, 0), 'moe_dn_b3 NaN/Inf rows=${rows} d=${d}'
						if math.abs(v) > 1e-6 {
							nonzero++
						}
					}
					assert nonzero > hidden_dim / 2, 'moe_dn_b3 output mostly zero rows=${rows}: nonzero=${nonzero}'
					if rows == 1 {
						ref_r0 = cur[0..hidden_dim].clone()
					} else {
						for d in 0 .. hidden_dim {
							v1 := f64(q4moe_w95_f16_to_f32(ref_r0[d]))
							vr := f64(q4moe_w95_f16_to_f32(cur[d]))
							assert math.abs(vr - v1) <= 0.05 + 0.015 * math.abs(v1), 'moe_dn_b3 row0 parity failed rows=${rows} d=${d}: got=${vr} ref=${v1}'
						}
					}
				} else {
					for i in 0 .. out_elems {
						assert cur[i] == first_out[i], 'moe_dn_b3 non-deterministic bpw=${bpw_cur} rows=${rows} iter=${iter} idx=${i}'
					}
				}
			}
		}
	}
}
