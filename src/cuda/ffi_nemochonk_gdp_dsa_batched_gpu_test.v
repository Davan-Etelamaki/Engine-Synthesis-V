// NemoChonk GDP-3 and DSA batched/verify dpos, FP64 indexer top-k all-paths,
// 192-CTA WY prefill, real-dim sparse attention, and scratch prewarm GPU tests.
// Invariants: NaN/sentinel poisoning, trailing canaries, CPU FP32/FP64 parity.
module cuda

import math

fn nc_gd_det_f32(idx int, seed int, scale f32) f32 {
	return f32(math.sin(f64(idx * seed + 17) * 0.13)) * scale
}

fn nc_gd_f32_to_f16(v f32) u16 {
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

fn nc_gd_f16_to_f32(h u16) f32 {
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

fn nc_gd_rel_l2_f32(got []f32, want []f32, n int, label string) f64 {
	mut diff_sq := f64(0.0)
	mut ref_sq := f64(0.0)
	for i in 0 .. n {
		g := f64(got[i])
		w := f64(want[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'nc_gd ${label} non-finite at idx=${i}'
		d := g - w
		diff_sq += d * d
		ref_sq += w * w
	}
	if ref_sq == 0.0 {
		return math.sqrt(diff_sq)
	}
	return math.sqrt(diff_sq / ref_sq)
}

fn nc_gd_upload_f16(vals []f32) !voidptr {
	mut h := []u16{len: vals.len}
	for i, v in vals {
		h[i] = nc_gd_f32_to_f16(v)
	}
	nbytes := u64(h.len) * 2
	p := malloc_device(nbytes)!
	assert memcpy_sync(p, h.data, nbytes, 1) == 0
	return p
}

fn nc_gd_upload_ptr_table(ptrs []voidptr) !&voidptr {
	nbytes := u64(ptrs.len) * u64(sizeof(voidptr))
	p := malloc_device(nbytes)!
	assert memcpy_sync(p, ptrs.data, nbytes, 1) == 0
	return unsafe { &voidptr(p) }
}

fn nc_gd_dsa_sparse_attn_cpu_ref(
	q_f16 []u16,
	k_f16 []u16,
	v_f16 []u16,
	idx_topk []i32,
	rows int,
	kv_len int,
	q_heads int,
	kv_heads int,
	head_dim int,
	topk int,
	sm_scale f32,
	q_pos_offset int,
) []f32 {
	mut out := []f32{len: rows * q_heads * head_dim}
	heads_per_kv := q_heads / kv_heads
	for r in 0 .. rows {
		causal_limit := q_pos_offset + r
		for qh in 0 .. q_heads {
			kvh := qh / heads_per_kv
			q_base := (r * q_heads + qh) * head_dim
			mut scores := []f64{}
			mut t_list := []int{}
			if kv_len <= topk {
				end_t := if causal_limit + 1 < kv_len { causal_limit + 1 } else { kv_len }
				for t in 0 .. end_t {
					k_base := (t * kv_heads + kvh) * head_dim
					mut dot := f64(0.0)
					for d in 0 .. head_dim {
						dot += f64(nc_gd_f16_to_f32(q_f16[q_base + d])) * f64(nc_gd_f16_to_f32(k_f16[k_base + d]))
					}
					scores << dot * f64(sm_scale)
					t_list << t
				}
			} else {
				for j in 0 .. topk {
					t := int(idx_topk[r * topk + j])
					if t < 0 || t >= kv_len || t > causal_limit {
						continue
					}
					k_base := (t * kv_heads + kvh) * head_dim
					mut dot := f64(0.0)
					for d in 0 .. head_dim {
						dot += f64(nc_gd_f16_to_f32(q_f16[q_base + d])) * f64(nc_gd_f16_to_f32(k_f16[k_base + d]))
					}
					scores << dot * f64(sm_scale)
					t_list << t
				}
			}
			if scores.len == 0 {
				continue
			}
			mut max_s := scores[0]
			for s in scores {
				if s > max_s {
					max_s = s
				}
			}
			mut sum_e := f64(0.0)
			mut exps := []f64{len: scores.len}
			for i, s in scores {
				e := math.exp(s - max_s)
				exps[i] = e
				sum_e += e
			}
			for d in 0 .. head_dim {
				mut acc := f64(0.0)
				for i, t in t_list {
					v_base := (t * kv_heads + kvh) * head_dim
					acc += exps[i] * f64(nc_gd_f16_to_f32(v_f16[v_base + d]))
				}
				out[q_base + d] = f32(acc / sum_e)
			}
		}
	}
	return out
}

fn nc_gd_run_dsa_sparse_attn_case(
	rows int,
	kv_len int,
	q_heads int,
	kv_heads int,
	head_dim int,
	topk int,
	q_pos_offset int,
	idx_topk []i32,
	label string,
) {
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))
	mut q_f16 := []u16{len: rows * q_heads * head_dim}
	for i in 0 .. q_f16.len {
		q_f16[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i) * 0.07) * 0.6))
	}
	mut k_f16 := []u16{len: kv_len * kv_heads * head_dim}
	mut v_f16 := []u16{len: kv_len * kv_heads * head_dim}
	for i in 0 .. k_f16.len {
		k_f16[i] = nc_gd_f32_to_f16(f32(math.cos(f64(i) * 0.05) * 0.6))
		v_f16[i] = nc_gd_f32_to_f16(f32(math.sin(f64(i) * 0.09 + 0.3) * 0.5))
	}

	ref_out := nc_gd_dsa_sparse_attn_cpu_ref(q_f16, k_f16, v_f16, idx_topk, rows, kv_len,
		q_heads, kv_heads, head_dim, topk, sm_scale, q_pos_offset)

	canary_len := 16
	out_elems := rows * q_heads * head_dim
	mut out_poison := []u16{len: out_elems + canary_len, init: u16(0x7e00)}
	for i in 0 .. canary_len {
		out_poison[out_elems + i] = u16(0x5a5a)
	}

	d_q := malloc_device(u64(q_f16.len) * 2) or { panic(err) }
	defer { free_device(d_q) }
	d_k := malloc_device(u64(k_f16.len) * 2) or { panic(err) }
	defer { free_device(d_k) }
	d_v := malloc_device(u64(v_f16.len) * 2) or { panic(err) }
	defer { free_device(d_v) }
	d_idx := malloc_device(u64(idx_topk.len) * 4) or { panic(err) }
	defer { free_device(d_idx) }
	d_out := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
	defer { free_device(d_out) }

	assert memcpy_sync(d_q, q_f16.data, u64(q_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k, k_f16.data, u64(k_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v, v_f16.data, u64(v_f16.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_idx, idx_topk.data, u64(idx_topk.len) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	stream := Stream(unsafe { nil })
	rc := unsafe {
		nc_dsa_sparse_attn_f16(d_q, d_k, d_v, &i32(d_idx), d_out, i32(rows), i32(kv_len),
			i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, i32(q_pos_offset),
			stream)
	}
	assert rc == 0, 'nc_dsa_sparse_attn_f16 (${label}) failed rc=${rc}'
	assert stream_synchronize(stream) == 0

	mut got_u16 := []u16{len: out_poison.len}
	assert memcpy_sync(got_u16.data, d_out, u64(got_u16.len) * 2, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_len {
		assert got_u16[out_elems + i] == u16(0x5a5a), 'dsa_sparse_attn (${label}) canary corrupted at ${i}'
	}

	mut got_f32 := []f32{len: out_elems}
	for i in 0 .. out_elems {
		got_f32[i] = nc_gd_f16_to_f32(got_u16[i])
	}
	err_l2 := nc_gd_rel_l2_f32(got_f32, ref_out, out_elems, 'dsa_sparse_attn_${label}')
	assert err_l2 < 5e-3, 'dsa_sparse_attn (${label}) rel_l2=${err_l2}'
}

struct NcGdScoredIdx {
	score f64
	idx   int
}

fn nc_gd_dsa_indexer_topk_cpu_fp64(
	q_idx []u16,
	k_idx []u16,
	w_idx []u16,
	row int,
	kv_len int,
	q_pos_offset int,
	h_idx int,
	d_idx int,
	topk int,
) ([]i32, []f64) {
	causal_pos := q_pos_offset + row
	max_valid := if causal_pos + 1 < kv_len { causal_pos + 1 } else { kv_len }
	valid_len := if max_valid > 0 { max_valid } else { 0 }
	mut out_idx := []i32{len: topk, init: i32(-1)}
	mut out_scores := []f64{len: valid_len}
	if valid_len <= topk {
		for i in 0 .. valid_len {
			out_idx[i] = i32(i)
		}
		return out_idx, out_scores
	}
	weights_scale := 1.0 / math.sqrt(f64(d_idx * h_idx))
	mut ws := []f64{len: h_idx}
	for h in 0 .. h_idx {
		ws[h] = f64(nc_gd_f16_to_f32(w_idx[row * h_idx + h])) * weights_scale
	}
	q_base := row * h_idx * d_idx
	mut items := []NcGdScoredIdx{len: valid_len}
	for j in 0 .. valid_len {
		k_base := j * d_idx
		mut score := f64(0.0)
		for h in 0 .. h_idx {
			mut dot := f64(0.0)
			qh_base := q_base + h * d_idx
			for d in 0 .. d_idx {
				dot += f64(nc_gd_f16_to_f32(q_idx[qh_base + d])) * f64(nc_gd_f16_to_f32(k_idx[k_base + d]))
			}
			if dot > 0.0 {
				score += ws[h] * dot
			}
		}
		out_scores[j] = score
		items[j] = NcGdScoredIdx{
			score: score
			idx:   j
		}
	}
	items.sort_with_compare(fn (a &NcGdScoredIdx, b &NcGdScoredIdx) int {
		if a.score > b.score {
			return -1
		}
		if a.score < b.score {
			return 1
		}
		if a.idx < b.idx {
			return -1
		}
		if a.idx > b.idx {
			return 1
		}
		return 0
	})
	for i in 0 .. topk {
		out_idx[i] = i32(items[i].idx)
	}
	return out_idx, out_scores
}

fn nc_gd_verify_indexer_topk_case(
	num_queries int,
	kv_len int,
	q_pos_offset int,
	h_idx int,
	d_idx int,
	topk int,
	test_batched_dpos bool,
	label string,
) {
	stream := Stream(unsafe { nil })
	canary_n := 16
	canary_i32 := i32(0x5a5a5a5a)

	mut q_h := []u16{len: num_queries * h_idx * d_idx}
	mut k_h := []u16{len: kv_len * d_idx}
	mut w_h := []u16{len: num_queries * h_idx}
	for i in 0 .. q_h.len {
		q_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 7, 0.55) + f32(0.15))
	}
	for i in 0 .. k_h.len {
		k_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 11, 0.5) + f32(0.05))
	}
	// Plant distinct strong positive keys across all tiles when valid_len > 4096
	if kv_len > 4096 {
		planted := [17, 1024, 2500, 3800, 4150]
		for rank, pj in planted {
			if pj < kv_len {
				boost := f32(3.5 - f32(rank) * 0.4)
				for d in 0 .. d_idx {
					q0 := nc_gd_f16_to_f32(q_h[d])
					k_h[pj * d_idx + d] = nc_gd_f32_to_f16(q0 * boost)
				}
			}
		}
	}
	for i in 0 .. w_h.len {
		w_h[i] = nc_gd_f32_to_f16(f32(0.35 + f64(i % h_idx) * 0.17))
	}

	out_elems := num_queries * topk
	mut out_poison := []i32{len: out_elems + canary_n, init: i32(-777)}
	for i in 0 .. canary_n {
		out_poison[out_elems + i] = canary_i32
	}

	d_q := malloc_device(u64(q_h.len) * 2) or { panic(err) }
	d_k := malloc_device(u64(k_h.len) * 2) or { panic(err) }
	d_w := malloc_device(u64(w_h.len) * 2) or { panic(err) }
	d_out := unsafe { &i32(malloc_device(u64(out_poison.len) * 4) or { panic(err) }) }
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_w)
		free_device(voidptr(d_out))
	}
	assert memcpy_sync(d_q, q_h.data, u64(q_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k, k_h.data, u64(k_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_w, w_h.data, u64(w_h.len) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_out), out_poison.data, u64(out_poison.len) * 4, cuda_memcpy_host_to_device) == 0

	if !test_batched_dpos {
		assert nc_dsa_indexer_topk_f16(d_q, d_k, d_w, d_out, i32(num_queries), i32(kv_len),
			i32(q_pos_offset), i32(h_idx), i32(d_idx), i32(topk), stream) == 0
	} else {
		mut sids := []i32{len: num_queries, init: i32(0)}
		mut dpos_h := []i32{len: num_queries}
		for r in 0 .. num_queries {
			dpos_h[r] = i32(q_pos_offset + r)
		}
		k_tbl := [d_k]
		d_sids := unsafe { &i32(malloc_device(u64(num_queries) * 4) or { panic(err) }) }
		d_pos := unsafe { &i32(malloc_device(u64(num_queries) * 4) or { panic(err) }) }
		d_ktbl := unsafe { &voidptr(malloc_device(u64(sizeof(voidptr))) or { panic(err) }) }
		defer {
			free_device(voidptr(d_sids))
			free_device(voidptr(d_pos))
			free_device(voidptr(d_ktbl))
		}
		assert memcpy_sync(voidptr(d_sids), sids.data, u64(num_queries) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(voidptr(d_pos), dpos_h.data, u64(num_queries) * 4, cuda_memcpy_host_to_device) == 0
		assert memcpy_sync(voidptr(d_ktbl), k_tbl.data, u64(sizeof(voidptr)), cuda_memcpy_host_to_device) == 0
		assert nc_dsa_indexer_topk_batched_dpos_f16(d_q, d_ktbl, d_w, d_out, d_sids, d_pos,
			i32(num_queries), i32(h_idx), i32(d_idx), i32(topk), stream) == 0
	}
	assert stream_synchronize(stream) == 0

	mut got := []i32{len: out_poison.len}
	assert memcpy_sync(got.data, voidptr(d_out), u64(got.len) * 4, cuda_memcpy_device_to_host) == 0
	for i in 0 .. canary_n {
		assert got[out_elems + i] == canary_i32, 'indexer_topk (${label}) canary corrupted at ${i}'
	}

	for r in 0 .. num_queries {
		ref_idx, ref_scores := nc_gd_dsa_indexer_topk_cpu_fp64(q_h, k_h, w_h, r, kv_len,
			q_pos_offset, h_idx, d_idx, topk)
		base := r * topk
		causal_pos := q_pos_offset + r
		max_valid := if causal_pos + 1 < kv_len { causal_pos + 1 } else { kv_len }
		valid_len := if max_valid > 0 { max_valid } else { 0 }
		if valid_len <= topk {
			for i in 0 .. topk {
				assert got[base + i] == ref_idx[i], 'indexer_topk (${label}) fast-exit r=${r} i=${i}: got=${got[base + i]} want=${ref_idx[i]}'
			}
		} else {
			// Verify no duplicates, valid bounds, exact index parity (allowing tie-swap within 1e-4 FP32 score eps)
			mut seen := map[int]bool{}
			for i in 0 .. topk {
				g := int(got[base + i])
				w := int(ref_idx[i])
				assert g >= 0 && g < valid_len, 'indexer_topk (${label}) out of range r=${r} i=${i}: got=${g} valid_len=${valid_len}'
				assert !seen[g], 'indexer_topk (${label}) duplicate idx r=${r} i=${i}: idx=${g}'
				seen[g] = true
				if g != w {
					gap := math.abs(ref_scores[g] - ref_scores[w])
					assert gap < 1e-4, 'indexer_topk (${label}) r=${r} i=${i}: got=${g}(s=${ref_scores[g]}) want=${w}(s=${ref_scores[w]}) gap=${gap}'
				}
			}
			// Specifically verify all 5 planted winners across all 3 tiles made top-k when kv_len > 4096
			if kv_len > 4096 && r == 0 {
				for pj in [17, 1024, 2500, 3800, 4150] {
					assert seen[pj], 'indexer_topk (${label}) dropped planted key idx=${pj} across >4096 tile boundary!'
				}
			}
		}
	}
}

fn test_nemochonk_dsa_indexer_topk_all_paths_fp64_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	// 1. valid_len <= topk fast-exit (exact 0..valid_len-1 + -1 pad) at real topk=2048
	nc_gd_verify_indexer_topk_case(4, 256, 10, 4, 128, 2048, false, 'fast_exit_topk2048')
	nc_gd_verify_indexer_topk_case(3, 128, 5, 4, 128, 2048, true, 'dpos_fast_exit_topk2048')

	// 2. valid_len > topk: uint4 aligned path (d_idx=128, h_idx=4)
	nc_gd_verify_indexer_topk_case(2, 300, 296, 4, 128, 64, false, 'uint4_aligned')
	nc_gd_verify_indexer_topk_case(2, 300, 296, 4, 128, 64, true, 'dpos_uint4_aligned')

	// 3. valid_len > topk: half2 aligned path (d_idx=126, h_idx=3)
	nc_gd_verify_indexer_topk_case(2, 200, 198, 3, 126, 32, false, 'half2_aligned')
	nc_gd_verify_indexer_topk_case(2, 200, 198, 3, 126, 32, true, 'dpos_half2_aligned')

	// 4. valid_len > topk: scalar tail path (d_idx=127, h_idx=2)
	nc_gd_verify_indexer_topk_case(2, 200, 198, 2, 127, 32, false, 'scalar_tail')
	nc_gd_verify_indexer_topk_case(2, 200, 198, 2, 127, 32, true, 'dpos_scalar_tail')

	// 5. valid_len > 4096 tiling check (3 full TILE_K=2048 / SORT_N=4096 iterations!)
	nc_gd_verify_indexer_topk_case(1, 4200, 4199, 4, 128, 128, false, 'tiled_gt4096')
	nc_gd_verify_indexer_topk_case(1, 4200, 4199, 4, 128, 128, true, 'dpos_tiled_gt4096')

	// 6. Real NemoChonk topk=2048 with valid_len > topk
	nc_gd_verify_indexer_topk_case(1, 2200, 2199, 4, 128, 2048, false, 'real_topk2048_gt')
}

fn test_nemochonk_gdp_wy_192cta_and_dsa_sparse_attn_real_dims_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })

	// 1. GDP-3 WY 192-CTA stage3 check: h_v=24 * NC_WY_DV_SPLITS(8) = 192 CTAs at seq_len=64, d_k=128, d_v=64
	batch := 1
	seq_len := 64
	h_v := 24
	d_k := 128
	d_v := 64
	n_hh := 3
	conv_k := 4
	conv_s := 3
	canary_n := 16
	canary_u16 := u16(0x5a5a)

	q_n := batch * seq_len * h_v * d_k
	k_n := batch * seq_len * h_v * n_hh * d_k
	v_n := batch * seq_len * h_v * n_hh * d_v
	beta_n := batch * seq_len * h_v * n_hh
	decay_n := batch * seq_len * h_v
	gate_n := batch * seq_len * h_v * d_v
	cw_q_n := h_v * d_k * conv_k
	cw_k_n := h_v * n_hh * d_k * conv_k
	cw_v_n := h_v * n_hh * d_v * conv_k
	onorm_n := h_v * d_v
	cs_q_n := batch * h_v * d_k * conv_s
	cs_k_n := batch * h_v * n_hh * d_k * conv_s
	cs_v_n := batch * h_v * n_hh * d_v * conv_s
	ssm_n := batch * h_v * d_v * d_k
	out_n := batch * seq_len * h_v * d_v

	mut q_h := []u16{len: q_n}
	mut k_h := []u16{len: k_n}
	mut v_h := []u16{len: v_n}
	mut beta_h := []u16{len: beta_n}
	mut decay_h := []u16{len: decay_n}
	mut gate_h := []u16{len: gate_n}
	mut cw_q_h := []u16{len: cw_q_n}
	mut cw_k_h := []u16{len: cw_k_n}
	mut cw_v_h := []u16{len: cw_v_n}
	mut onorm_h := []u16{len: onorm_n}
	mut a_log_h := []f32{len: h_v}
	mut dt_bias_h := []f32{len: h_v}
	mut cs_q_init := []u16{len: cs_q_n}
	mut cs_k_init := []u16{len: cs_k_n}
	mut cs_v_init := []u16{len: cs_v_n}
	mut ssm_init := []f32{len: ssm_n}
	for i in 0 .. q_n {
		q_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 7, 0.42))
	}
	for i in 0 .. k_n {
		k_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 11, 0.42))
	}
	for i in 0 .. v_n {
		v_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 13, 0.38))
	}
	for i in 0 .. beta_n {
		beta_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 5, 1.1) - f32(0.45))
	}
	for i in 0 .. decay_n {
		decay_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 3, 0.55) - f32(1.4))
	}
	for i in 0 .. gate_n {
		gate_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 17, 0.48))
	}
	for i in 0 .. cw_q_n {
		cw_q_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 19, 0.22))
	}
	for i in 0 .. cw_k_n {
		cw_k_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 23, 0.22))
	}
	for i in 0 .. cw_v_n {
		cw_v_h[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 29, 0.22))
	}
	for i in 0 .. onorm_n {
		onorm_h[i] = nc_gd_f32_to_f16(f32(0.9) + nc_gd_det_f32(i, 31, 0.15))
	}
	for h in 0 .. h_v {
		a_log_h[h] = f32(-1.4) + f32(h) * f32(0.05)
		dt_bias_h[h] = f32(-0.5) + f32(h) * f32(0.03)
	}
	for i in 0 .. cs_q_n {
		cs_q_init[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 37, 0.28))
	}
	for i in 0 .. cs_k_n {
		cs_k_init[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 41, 0.28))
	}
	for i in 0 .. cs_v_n {
		cs_v_init[i] = nc_gd_f32_to_f16(nc_gd_det_f32(i, 43, 0.28))
	}
	for i in 0 .. ssm_n {
		ssm_init[i] = nc_gd_det_f32(i, 47, 0.06)
	}

	mut out_poison := []u16{len: out_n + canary_n, init: u16(0x7e00)}
	for i in 0 .. canary_n {
		out_poison[out_n + i] = canary_u16
	}

	d_q := malloc_device(u64(q_n) * 2) or { panic(err) }
	d_k_buf := malloc_device(u64(k_n) * 2) or { panic(err) }
	d_v_buf := malloc_device(u64(v_n) * 2) or { panic(err) }
	d_beta := malloc_device(u64(beta_n) * 2) or { panic(err) }
	d_decay := malloc_device(u64(decay_n) * 2) or { panic(err) }
	d_gate := malloc_device(u64(gate_n) * 2) or { panic(err) }
	d_cw_q := malloc_device(u64(cw_q_n) * 2) or { panic(err) }
	d_cw_k := malloc_device(u64(cw_k_n) * 2) or { panic(err) }
	d_cw_v := malloc_device(u64(cw_v_n) * 2) or { panic(err) }
	d_onorm := malloc_device(u64(onorm_n) * 2) or { panic(err) }
	d_a_log := malloc_device(u64(h_v) * 4) or { panic(err) }
	d_dt_bias := malloc_device(u64(h_v) * 4) or { panic(err) }
	d_cs_q_ref := malloc_device(u64(cs_q_n) * 2) or { panic(err) }
	d_cs_k_ref := malloc_device(u64(cs_k_n) * 2) or { panic(err) }
	d_cs_v_ref := malloc_device(u64(cs_v_n) * 2) or { panic(err) }
	d_ssm_ref := malloc_device(u64(ssm_n) * 4) or { panic(err) }
	d_out_ref := malloc_device(u64(out_n) * 2) or { panic(err) }
	d_cs_q_wy := malloc_device(u64(cs_q_n) * 2) or { panic(err) }
	d_cs_k_wy := malloc_device(u64(cs_k_n) * 2) or { panic(err) }
	d_cs_v_wy := malloc_device(u64(cs_v_n) * 2) or { panic(err) }
	d_ssm_wy := malloc_device(u64(ssm_n) * 4) or { panic(err) }
	d_out_wy := malloc_device(u64(out_poison.len) * 2) or { panic(err) }
	defer {
		free_device(d_q)
		free_device(d_k_buf)
		free_device(d_v_buf)
		free_device(d_beta)
		free_device(d_decay)
		free_device(d_gate)
		free_device(d_cw_q)
		free_device(d_cw_k)
		free_device(d_cw_v)
		free_device(d_onorm)
		free_device(d_a_log)
		free_device(d_dt_bias)
		free_device(d_cs_q_ref)
		free_device(d_cs_k_ref)
		free_device(d_cs_v_ref)
		free_device(d_ssm_ref)
		free_device(d_out_ref)
		free_device(d_cs_q_wy)
		free_device(d_cs_k_wy)
		free_device(d_cs_v_wy)
		free_device(d_ssm_wy)
		free_device(d_out_wy)
	}
	assert memcpy_sync(d_q, q_h.data, u64(q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k_buf, k_h.data, u64(k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v_buf, v_h.data, u64(v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_beta, beta_h.data, u64(beta_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_decay, decay_h.data, u64(decay_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_gate, gate_h.data, u64(gate_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw_q, cw_q_h.data, u64(cw_q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw_k, cw_k_h.data, u64(cw_k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cw_v, cw_v_h.data, u64(cw_v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_onorm, onorm_h.data, u64(onorm_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_a_log, a_log_h.data, u64(h_v) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dt_bias, dt_bias_h.data, u64(h_v) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_q_ref, cs_q_init.data, u64(cs_q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_k_ref, cs_k_init.data, u64(cs_k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_v_ref, cs_v_init.data, u64(cs_v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ssm_ref, ssm_init.data, u64(ssm_n) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_q_wy, cs_q_init.data, u64(cs_q_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_k_wy, cs_k_init.data, u64(cs_k_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_cs_v_wy, cs_v_init.data, u64(cs_v_n) * 2, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_ssm_wy, ssm_init.data, u64(ssm_n) * 4, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_out_wy, out_poison.data, u64(out_poison.len) * 2, cuda_memcpy_host_to_device) == 0

	for t in 0 .. seq_len {
		q_p := unsafe { voidptr(&u8(d_q) + u64(t * h_v * d_k) * 2) }
		k_p := unsafe { voidptr(&u8(d_k_buf) + u64(t * h_v * n_hh * d_k) * 2) }
		v_p := unsafe { voidptr(&u8(d_v_buf) + u64(t * h_v * n_hh * d_v) * 2) }
		b_p := unsafe { voidptr(&u8(d_beta) + u64(t * h_v * n_hh) * 2) }
		dc_p := unsafe { voidptr(&u8(d_decay) + u64(t * h_v) * 2) }
		g_p := unsafe { voidptr(&u8(d_gate) + u64(t * h_v * d_v) * 2) }
		o_p := unsafe { voidptr(&u8(d_out_ref) + u64(t * h_v * d_v) * 2) }
		assert nc_gdp_step_f16(q_p, k_p, v_p, b_p, dc_p, g_p, d_cw_q, d_cw_k, d_cw_v,
			unsafe { &f32(d_a_log) }, unsafe { &f32(d_dt_bias) }, d_onorm, d_cs_q_ref, d_cs_k_ref,
			d_cs_v_ref, unsafe { &f32(d_ssm_ref) }, o_p, i32(batch), i32(1), i32(h_v), i32(d_k),
			i32(d_v), stream) == 0
	}
	assert nc_gdp_step_f16(d_q, d_k_buf, d_v_buf, d_beta, d_decay, d_gate, d_cw_q, d_cw_k, d_cw_v,
		unsafe { &f32(d_a_log) }, unsafe { &f32(d_dt_bias) }, d_onorm, d_cs_q_wy, d_cs_k_wy,
		d_cs_v_wy, unsafe { &f32(d_ssm_wy) }, d_out_wy, i32(batch), i32(seq_len), i32(h_v),
		i32(d_k), i32(d_v), stream) == 0
	assert stream_synchronize(stream) == 0

	mut got_out_ref := []u16{len: out_n}
	mut got_out_wy := []u16{len: out_poison.len}
	mut got_ssm_ref := []f32{len: ssm_n}
	mut got_ssm_wy := []f32{len: ssm_n}
	mut got_cs_q_ref := []u16{len: cs_q_n}
	mut got_cs_q_wy := []u16{len: cs_q_n}
	mut got_cs_k_ref := []u16{len: cs_k_n}
	mut got_cs_k_wy := []u16{len: cs_k_n}
	mut got_cs_v_ref := []u16{len: cs_v_n}
	mut got_cs_v_wy := []u16{len: cs_v_n}
	assert memcpy_sync(got_out_ref.data, d_out_ref, u64(out_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_out_wy.data, d_out_wy, u64(got_out_wy.len) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_ssm_ref.data, d_ssm_ref, u64(ssm_n) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_ssm_wy.data, d_ssm_wy, u64(ssm_n) * 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_q_ref.data, d_cs_q_ref, u64(cs_q_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_q_wy.data, d_cs_q_wy, u64(cs_q_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_k_ref.data, d_cs_k_ref, u64(cs_k_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_k_wy.data, d_cs_k_wy, u64(cs_k_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_v_ref.data, d_cs_v_ref, u64(cs_v_n) * 2, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(got_cs_v_wy.data, d_cs_v_wy, u64(cs_v_n) * 2, cuda_memcpy_device_to_host) == 0

	for i in 0 .. canary_n {
		assert got_out_wy[out_n + i] == canary_u16, 'gdp 192-CTA wy canary corrupted at ${i}'
	}
	assert got_cs_q_wy == got_cs_q_ref, 'gdp 192-CTA wy conv_state_q mismatch'
	assert got_cs_k_wy == got_cs_k_ref, 'gdp 192-CTA wy conv_state_k mismatch'
	assert got_cs_v_wy == got_cs_v_ref, 'gdp 192-CTA wy conv_state_v mismatch'

	mut max_out_diff := f32(0.0)
	for i in 0 .. out_n {
		g := nc_gd_f16_to_f32(got_out_wy[i])
		w := nc_gd_f16_to_f32(got_out_ref[i])
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'gdp 192-CTA wy out non-finite at ${i}'
		d := f32(math.abs(f64(g - w)))
		if d > max_out_diff {
			max_out_diff = d
		}
	}
	assert max_out_diff < 5e-3, 'gdp 192-CTA wy out max_diff=${max_out_diff}'

	mut max_ssm_diff := f32(0.0)
	for i in 0 .. ssm_n {
		g := got_ssm_wy[i]
		w := got_ssm_ref[i]
		assert !math.is_nan(g) && !math.is_inf(g, 0), 'gdp 192-CTA wy ssm non-finite at ${i}'
		d := f32(math.abs(f64(g - w)))
		if d > max_ssm_diff {
			max_ssm_diff = d
		}
	}
	assert max_ssm_diff < 5e-3, 'gdp 192-CTA wy ssm max_diff=${max_ssm_diff}'

	// 2. DSA sparse/TC FlashAttn: prefill seq_len=64 at head_dim=128 & head_dim=256 + decode seq_len=1
	idx_dummy_64 := []i32{len: 64 * 16, init: i32(-1)}
	nc_gd_run_dsa_sparse_attn_case(64, 64, 16, 1, 128, 2048, 0, idx_dummy_64, 'tc_prefill_64_hd128')
	nc_gd_run_dsa_sparse_attn_case(64, 64, 16, 1, 256, 2048, 0, idx_dummy_64, 'tc_prefill_64_hd256')
	idx_dummy_1 := []i32{len: 16, init: i32(-1)}
	nc_gd_run_dsa_sparse_attn_case(1, 64, 16, 1, 256, 2048, 63, idx_dummy_1, 'decode1_dense_hd256')
	idx_sparse_1 := [
		i32(0), 5, 11, 17, 23, 29, 31, 41, 47, 53, 59, 63, -1, 64, 100, -1,
	]
	nc_gd_run_dsa_sparse_attn_case(1, 64, 16, 1, 256, 16, 63, idx_sparse_1, 'decode1_sparse_hd256')
}

fn test_nemochonk_gdp_step_batched_f16_parity_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })

	bsz := 4
	max_slots := 4
	h_v := 2
	d_k := 128
	d_v := 64
	n_hh := 3
	conv_k := 4
	conv_s := 3
	slot_ids := [i32(2), i32(0), i32(3), i32(1)]

	mut q_host := []f32{len: bsz * h_v * d_k}
	mut k_host := []f32{len: bsz * h_v * n_hh * d_k}
	mut v_host := []f32{len: bsz * h_v * n_hh * d_v}
	mut beta_host := []f32{len: bsz * h_v * n_hh}
	mut decay_host := []f32{len: bsz * h_v}
	mut gate_host := []f32{len: bsz * h_v * d_v}
	for i := 0; i < q_host.len; i++ {
		q_host[i] = f32(((i * 17) % 19) - 9) * 0.05
	}
	for i := 0; i < k_host.len; i++ {
		k_host[i] = f32(((i * 13) % 17) - 8) * 0.05
	}
	for i := 0; i < v_host.len; i++ {
		v_host[i] = f32(((i * 11) % 15) - 7) * 0.05
	}
	for i := 0; i < beta_host.len; i++ {
		beta_host[i] = f32((i % 5) - 2) * 0.2
	}
	for i := 0; i < decay_host.len; i++ {
		decay_host[i] = f32((i % 7) - 3) * 0.1
	}
	for i := 0; i < gate_host.len; i++ {
		gate_host[i] = f32(((i * 7) % 11) - 5) * 0.1
	}

	cw_q := nc_gd_upload_f16([]f32{len: h_v * d_k * conv_k, init: 0.25}) or { panic(err) }
	cw_k := nc_gd_upload_f16([]f32{len: h_v * n_hh * d_k * conv_k, init: 0.25}) or { panic(err) }
	cw_v := nc_gd_upload_f16([]f32{len: h_v * n_hh * d_v * conv_k, init: 0.25}) or { panic(err) }
	o_norm := nc_gd_upload_f16([]f32{len: h_v * d_v, init: 1.0}) or { panic(err) }
	d_a_log := unsafe { &f32(malloc_device(u64(h_v) * 4) or { panic(err) }) }
	d_dt_bias := unsafe { &f32(malloc_device(u64(h_v) * 4) or { panic(err) }) }
	h_a_log := []f32{len: h_v, init: -0.5}
	h_dt_bias := []f32{len: h_v, init: 0.1}
	assert memcpy_sync(voidptr(d_a_log), h_a_log.data, u64(h_v) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_dt_bias), h_dt_bias.data, u64(h_v) * 4, 1) == 0

	d_q_buf := nc_gd_upload_f16(q_host) or { panic(err) }
	d_k_buf := nc_gd_upload_f16(k_host) or { panic(err) }
	d_v_buf := nc_gd_upload_f16(v_host) or { panic(err) }
	d_beta := nc_gd_upload_f16(beta_host) or { panic(err) }
	d_decay := nc_gd_upload_f16(decay_host) or { panic(err) }
	d_gate := nc_gd_upload_f16(gate_host) or { panic(err) }

	cq_bytes := u64(h_v * d_k * conv_s * 2)
	ck_bytes := u64(h_v * n_hh * d_k * conv_s * 2)
	cv_bytes := u64(h_v * n_hh * d_v * conv_s * 2)
	ss_bytes := u64(h_v * d_v * d_k * 4)

	mut ref_cq := []voidptr{cap: max_slots}
	mut ref_ck := []voidptr{cap: max_slots}
	mut ref_cv := []voidptr{cap: max_slots}
	mut ref_ss := []&f32{cap: max_slots}
	mut bat_cq := []voidptr{cap: max_slots}
	mut bat_ck := []voidptr{cap: max_slots}
	mut bat_cv := []voidptr{cap: max_slots}
	mut bat_ss := []voidptr{cap: max_slots}
	for _ in 0 .. max_slots {
		rcq := malloc_device(cq_bytes) or { panic(err) }
		rck := malloc_device(ck_bytes) or { panic(err) }
		rcv := malloc_device(cv_bytes) or { panic(err) }
		rss := malloc_device(ss_bytes) or { panic(err) }
		assert memset_async(rcq, 0, cq_bytes, stream) == 0
		assert memset_async(rck, 0, ck_bytes, stream) == 0
		assert memset_async(rcv, 0, cv_bytes, stream) == 0
		assert memset_async(rss, 0, ss_bytes, stream) == 0
		ref_cq << rcq
		ref_ck << rck
		ref_cv << rcv
		ref_ss << unsafe { &f32(rss) }

		bcq := malloc_device(cq_bytes) or { panic(err) }
		bck := malloc_device(ck_bytes) or { panic(err) }
		bcv := malloc_device(cv_bytes) or { panic(err) }
		bss := malloc_device(ss_bytes) or { panic(err) }
		assert memset_async(bcq, 0, cq_bytes, stream) == 0
		assert memset_async(bck, 0, ck_bytes, stream) == 0
		assert memset_async(bcv, 0, cv_bytes, stream) == 0
		assert memset_async(bss, 0, ss_bytes, stream) == 0
		bat_cq << bcq
		bat_ck << bck
		bat_cv << bcv
		bat_ss << bss
	}

	d_cq_ptrs := nc_gd_upload_ptr_table(bat_cq) or { panic(err) }
	d_ck_ptrs := nc_gd_upload_ptr_table(bat_ck) or { panic(err) }
	d_cv_ptrs := nc_gd_upload_ptr_table(bat_cv) or { panic(err) }
	d_ss_ptrs := nc_gd_upload_ptr_table(bat_ss) or { panic(err) }
	d_sids := unsafe { &i32(malloc_device(u64(bsz) * 4) or { panic(err) }) }
	assert memcpy_sync(voidptr(d_sids), slot_ids.data, u64(bsz) * 4, 1) == 0

	out_bytes := u64(bsz * h_v * d_v * 2)
	d_out_ref := malloc_device(out_bytes) or { panic(err) }
	d_out_bat := malloc_device(out_bytes) or { panic(err) }

	for b := 0; b < bsz; b++ {
		sid := int(slot_ids[b])
		q_p := unsafe { voidptr(u64(d_q_buf) + u64(b * h_v * d_k) * 2) }
		k_p := unsafe { voidptr(u64(d_k_buf) + u64(b * h_v * n_hh * d_k) * 2) }
		v_p := unsafe { voidptr(u64(d_v_buf) + u64(b * h_v * n_hh * d_v) * 2) }
		bt_p := unsafe { voidptr(u64(d_beta) + u64(b * h_v * n_hh) * 2) }
		dc_p := unsafe { voidptr(u64(d_decay) + u64(b * h_v) * 2) }
		gt_p := unsafe { voidptr(u64(d_gate) + u64(b * h_v * d_v) * 2) }
		o_p := unsafe { voidptr(u64(d_out_ref) + u64(b * h_v * d_v) * 2) }
		assert nc_gdp_step_f16(q_p, k_p, v_p, bt_p, dc_p, gt_p, cw_q, cw_k, cw_v, d_a_log,
			d_dt_bias, o_norm, ref_cq[sid], ref_ck[sid], ref_cv[sid], ref_ss[sid], o_p, 1, 1,
			i32(h_v), i32(d_k), i32(d_v), stream) == 0
	}

	assert nc_gdp_step_batched_f16(d_q_buf, d_k_buf, d_v_buf, d_beta, d_decay, d_gate, cw_q, cw_k,
		cw_v, d_a_log, d_dt_bias, o_norm, d_cq_ptrs, d_ck_ptrs, d_cv_ptrs, d_ss_ptrs, d_out_bat,
		d_sids, i32(bsz), i32(h_v), i32(d_k), i32(d_v), stream) == 0
	assert stream_synchronize(stream) == 0

	mut h_ref := []u16{len: bsz * h_v * d_v}
	mut h_bat := []u16{len: bsz * h_v * d_v}
	assert memcpy_sync(h_ref.data, d_out_ref, out_bytes, 2) == 0
	assert memcpy_sync(h_bat.data, d_out_bat, out_bytes, 2) == 0
	for i := 0; i < h_ref.len; i++ {
		diff := math.abs(nc_gd_f16_to_f32(h_ref[i]) - nc_gd_f16_to_f32(h_bat[i]))
		assert diff < 1e-4
	}
}

fn test_nemochonk_dsa_batched_dpos_parity_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })

	bsz := 4
	max_slots := 4
	kv_cap := 16
	q_heads := 4
	kv_heads := 1
	head_dim := 64
	kv_dim := kv_heads * head_dim
	h_idx := 4
	d_idx := 128
	topk := 4
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))

	slot_ids := [i32(3), i32(1), i32(0), i32(2)]
	positions := [i32(2), i32(5), i32(1), i32(6)]

	kv_cache_bytes := u64(kv_cap * kv_dim * 2)
	idx_cache_bytes := u64(kv_cap * d_idx * 2)
	mut k_caches := []voidptr{cap: max_slots}
	mut v_caches := []voidptr{cap: max_slots}
	mut ik_caches := []voidptr{cap: max_slots}
	for s := 0; s < max_slots; s++ {
		mut kh := []f32{len: kv_cap * kv_dim}
		mut vh := []f32{len: kv_cap * kv_dim}
		mut ikh := []f32{len: kv_cap * d_idx}
		for i := 0; i < kh.len; i++ {
			kh[i] = f32(((i + s * 7) % 13) - 6) * 0.1
			vh[i] = f32(((i + s * 5) % 11) - 5) * 0.1
		}
		for i := 0; i < ikh.len; i++ {
			ikh[i] = f32(((i + s * 3) % 9) - 4) * 0.1
		}
		k_caches << nc_gd_upload_f16(kh) or { panic(err) }
		v_caches << nc_gd_upload_f16(vh) or { panic(err) }
		ik_caches << nc_gd_upload_f16(ikh) or { panic(err) }
	}
	d_k_ptrs := nc_gd_upload_ptr_table(k_caches) or { panic(err) }
	d_v_ptrs := nc_gd_upload_ptr_table(v_caches) or { panic(err) }
	d_ik_ptrs := nc_gd_upload_ptr_table(ik_caches) or { panic(err) }

	mut k_in_h := []f32{len: bsz * kv_dim}
	mut v_in_h := []f32{len: bsz * kv_dim}
	mut ik_in_h := []f32{len: bsz * d_idx}
	mut iq_h := []f32{len: bsz * h_idx * d_idx}
	mut iw_h := []f32{len: bsz * h_idx}
	mut q_h := []f32{len: bsz * q_heads * head_dim}
	for i := 0; i < k_in_h.len; i++ {
		k_in_h[i] = f32(((i * 3) % 11) - 5) * 0.15
		v_in_h[i] = f32(((i * 5) % 13) - 6) * 0.15
	}
	for i := 0; i < ik_in_h.len; i++ {
		ik_in_h[i] = f32(((i * 7) % 17) - 8) * 0.1
	}
	for i := 0; i < iq_h.len; i++ {
		iq_h[i] = f32(((i * 11) % 19) - 9) * 0.1
	}
	for i := 0; i < iw_h.len; i++ {
		iw_h[i] = 1.0
	}
	for i := 0; i < q_h.len; i++ {
		q_h[i] = f32(((i * 13) % 17) - 8) * 0.1
	}

	d_k_in := nc_gd_upload_f16(k_in_h) or { panic(err) }
	d_v_in := nc_gd_upload_f16(v_in_h) or { panic(err) }
	d_ik_in := nc_gd_upload_f16(ik_in_h) or { panic(err) }
	d_iq := nc_gd_upload_f16(iq_h) or { panic(err) }
	d_iw := nc_gd_upload_f16(iw_h) or { panic(err) }
	d_q := nc_gd_upload_f16(q_h) or { panic(err) }

	d_sids := unsafe { &i32(malloc_device(u64(bsz) * 4) or { panic(err) }) }
	d_pos := unsafe { &i32(malloc_device(u64(bsz) * 4) or { panic(err) }) }
	assert memcpy_sync(voidptr(d_sids), slot_ids.data, u64(bsz) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_pos), positions.data, u64(bsz) * 4, 1) == 0

	// 1. Batched KV append
	assert nc_dsa_kv_append_batched_dpos_f16(d_k_in, d_v_in, d_ik_in, d_k_ptrs, d_v_ptrs,
		d_ik_ptrs, d_sids, d_pos, i32(bsz), i32(kv_dim), i32(d_idx), i32(kv_cap), stream) == 0

	// 2. Batched indexer topk vs single-slot reference
	d_topk_bat := unsafe { &i32(malloc_device(u64(bsz * topk) * 4) or { panic(err) }) }
	d_topk_ref := unsafe { &i32(malloc_device(u64(bsz * topk) * 4) or { panic(err) }) }
	assert nc_dsa_indexer_topk_batched_dpos_f16(d_iq, d_ik_ptrs, d_iw, d_topk_bat, d_sids, d_pos,
		i32(bsz), i32(h_idx), i32(d_idx), i32(topk), stream) == 0
	for b := 0; b < bsz; b++ {
		sid := int(slot_ids[b])
		pos := positions[b]
		iq_p := unsafe { voidptr(u64(d_iq) + u64(b * h_idx * d_idx) * 2) }
		iw_p := unsafe { voidptr(u64(d_iw) + u64(b * h_idx) * 2) }
		tk_p := unsafe { &i32(u64(d_topk_ref) + u64(b * topk) * 4) }
		assert nc_dsa_indexer_topk_f16(iq_p, ik_caches[sid], iw_p, tk_p, 1, pos + 1, pos,
			i32(h_idx), i32(d_idx), i32(topk), stream) == 0
	}

	// 3. Batched sparse attention vs single-slot reference
	out_bytes := u64(bsz * q_heads * head_dim * 2)
	d_out_bat := malloc_device(out_bytes) or { panic(err) }
	d_out_ref := malloc_device(out_bytes) or { panic(err) }
	assert nc_dsa_sparse_attn_batched_dpos_f16(d_q, d_k_ptrs, d_v_ptrs, d_topk_bat, d_out_bat,
		d_sids, d_pos, i32(bsz), i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale,
		stream) == 0
	for b := 0; b < bsz; b++ {
		sid := int(slot_ids[b])
		pos := positions[b]
		q_p := unsafe { voidptr(u64(d_q) + u64(b * q_heads * head_dim) * 2) }
		tk_p := unsafe { &i32(u64(d_topk_ref) + u64(b * topk) * 4) }
		o_p := unsafe { voidptr(u64(d_out_ref) + u64(b * q_heads * head_dim) * 2) }
		assert nc_dsa_sparse_attn_f16(q_p, k_caches[sid], v_caches[sid], tk_p, o_p, 1, pos + 1,
			i32(q_heads), i32(kv_heads), i32(head_dim), i32(topk), sm_scale, pos, stream) == 0
	}
	assert stream_synchronize(stream) == 0

	mut h_tk_bat := []i32{len: bsz * topk}
	mut h_tk_ref := []i32{len: bsz * topk}
	assert memcpy_sync(h_tk_bat.data, voidptr(d_topk_bat), u64(bsz * topk) * 4, 2) == 0
	assert memcpy_sync(h_tk_ref.data, voidptr(d_topk_ref), u64(bsz * topk) * 4, 2) == 0
	for i := 0; i < h_tk_bat.len; i++ {
		assert h_tk_bat[i] == h_tk_ref[i]
	}

	mut h_out_bat := []u16{len: bsz * q_heads * head_dim}
	mut h_out_ref := []u16{len: bsz * q_heads * head_dim}
	assert memcpy_sync(h_out_bat.data, d_out_bat, out_bytes, 2) == 0
	assert memcpy_sync(h_out_ref.data, d_out_ref, out_bytes, 2) == 0
	for i := 0; i < h_out_bat.len; i++ {
		diff := math.abs(nc_gd_f16_to_f32(h_out_bat[i]) - nc_gd_f16_to_f32(h_out_ref[i]))
		assert diff < 1e-4
	}
	_ = kv_cache_bytes
	_ = idx_cache_bytes
}

fn test_nemochonk_gdp_step_verify_dpos_parity_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := Stream(unsafe { nil })
	stride := 4
	max_slots := 2
	sid := 1
	h_v := 4
	d_k := 128
	d_v := 64
	n_hh := 3
	conv_k := 4
	conv_s := 3

	mut q_h := []f32{len: stride * h_v * d_k}
	mut k_h := []f32{len: stride * h_v * n_hh * d_k}
	mut v_h := []f32{len: stride * h_v * n_hh * d_v}
	mut beta_h := []f32{len: stride * h_v * n_hh}
	mut decay_h := []f32{len: stride * h_v}
	mut gate_h := []f32{len: stride * h_v * d_v}
	mut cw_q_h := []f32{len: h_v * d_k * conv_k}
	mut cw_k_h := []f32{len: h_v * n_hh * d_k * conv_k}
	mut cw_v_h := []f32{len: h_v * n_hh * d_v * conv_k}
	mut a_log_h := []f32{len: h_v}
	mut dt_bias_h := []f32{len: h_v}
	mut o_norm_h := []f32{len: h_v * d_v}

	for i := 0; i < q_h.len; i++ {
		q_h[i] = f32(((i * 7) % 13) - 6) * 0.08
	}
	for i := 0; i < k_h.len; i++ {
		k_h[i] = f32(((i * 5) % 11) - 5) * 0.08
	}
	for i := 0; i < v_h.len; i++ {
		v_h[i] = f32(((i * 3) % 9) - 4) * 0.08
	}
	for i := 0; i < beta_h.len; i++ {
		beta_h[i] = f32((i % 7) - 3) * 0.25
	}
	for i := 0; i < decay_h.len; i++ {
		decay_h[i] = f32((i % 5) - 2) * 0.2
	}
	for i := 0; i < gate_h.len; i++ {
		gate_h[i] = f32(((i * 11) % 15) - 7) * 0.1
	}
	for i := 0; i < cw_q_h.len; i++ {
		cw_q_h[i] = f32(((i * 3) % 7) - 3) * 0.15
	}
	for i := 0; i < cw_k_h.len; i++ {
		cw_k_h[i] = f32(((i * 5) % 7) - 3) * 0.15
	}
	for i := 0; i < cw_v_h.len; i++ {
		cw_v_h[i] = f32(((i * 7) % 7) - 3) * 0.15
	}
	for i := 0; i < h_v; i++ {
		a_log_h[i] = -1.5 + f32(i) * 0.1
		dt_bias_h[i] = -0.3 + f32(i) * 0.05
	}
	for i := 0; i < o_norm_h.len; i++ {
		o_norm_h[i] = 0.8 + f32(i % 5) * 0.1
	}

	d_q := nc_gd_upload_f16(q_h) or { panic(err) }
	d_k_in := nc_gd_upload_f16(k_h) or { panic(err) }
	d_v_in := nc_gd_upload_f16(v_h) or { panic(err) }
	d_beta := nc_gd_upload_f16(beta_h) or { panic(err) }
	d_decay := nc_gd_upload_f16(decay_h) or { panic(err) }
	d_gate := nc_gd_upload_f16(gate_h) or { panic(err) }
	d_cw_q := nc_gd_upload_f16(cw_q_h) or { panic(err) }
	d_cw_k := nc_gd_upload_f16(cw_k_h) or { panic(err) }
	d_cw_v := nc_gd_upload_f16(cw_v_h) or { panic(err) }
	d_o_norm := nc_gd_upload_f16(o_norm_h) or { panic(err) }
	d_a_log := unsafe { &f32(malloc_device(u64(h_v) * 4) or { panic(err) }) }
	d_dt_bias := unsafe { &f32(malloc_device(u64(h_v) * 4) or { panic(err) }) }
	assert memcpy_sync(voidptr(d_a_log), a_log_h.data, u64(h_v) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_dt_bias), dt_bias_h.data, u64(h_v) * 4, 1) == 0

	cq_bytes := u64(h_v * d_k * conv_s * 2)
	ck_bytes := u64(h_v * n_hh * d_k * conv_s * 2)
	cv_bytes := u64(h_v * n_hh * d_v * conv_s * 2)
	ssm_bytes := u64(h_v * d_v * d_k * 4)

	mut cq_ref := malloc_device(cq_bytes) or { panic(err) }
	mut ck_ref := malloc_device(ck_bytes) or { panic(err) }
	mut cv_ref := malloc_device(cv_bytes) or { panic(err) }
	mut ssm_ref := unsafe { &f32(malloc_device(ssm_bytes) or { panic(err) }) }
	assert memset_async(cq_ref, 0, cq_bytes, stream) == 0
	assert memset_async(ck_ref, 0, ck_bytes, stream) == 0
	assert memset_async(cv_ref, 0, cv_bytes, stream) == 0
	assert memset_async(voidptr(ssm_ref), 0, ssm_bytes, stream) == 0

	mut cq_slots := []voidptr{len: max_slots, init: unsafe { nil }}
	mut ck_slots := []voidptr{len: max_slots, init: unsafe { nil }}
	mut cv_slots := []voidptr{len: max_slots, init: unsafe { nil }}
	mut ssm_slots := []voidptr{len: max_slots, init: unsafe { nil }}
	for s := 0; s < max_slots; s++ {
		cq_slots[s] = malloc_device(cq_bytes) or { panic(err) }
		ck_slots[s] = malloc_device(ck_bytes) or { panic(err) }
		cv_slots[s] = malloc_device(cv_bytes) or { panic(err) }
		ssm_slots[s] = malloc_device(ssm_bytes) or { panic(err) }
		assert memset_async(cq_slots[s], 0, cq_bytes, stream) == 0
		assert memset_async(ck_slots[s], 0, ck_bytes, stream) == 0
		assert memset_async(cv_slots[s], 0, cv_bytes, stream) == 0
		assert memset_async(ssm_slots[s], 0, ssm_bytes, stream) == 0
	}
	d_cq_ptrs := nc_gd_upload_ptr_table(cq_slots) or { panic(err) }
	d_ck_ptrs := nc_gd_upload_ptr_table(ck_slots) or { panic(err) }
	d_cv_ptrs := nc_gd_upload_ptr_table(cv_slots) or { panic(err) }
	d_ssm_ptrs := nc_gd_upload_ptr_table(ssm_slots) or { panic(err) }

	mut vcq_tbl := []voidptr{len: max_slots * 8, init: unsafe { nil }}
	mut vck_tbl := []voidptr{len: max_slots * 8, init: unsafe { nil }}
	mut vcv_tbl := []voidptr{len: max_slots * 8, init: unsafe { nil }}
	mut vssm_tbl := []voidptr{len: max_slots * 8, init: unsafe { nil }}
	for t := 0; t < stride; t++ {
		vcq_tbl[sid * 8 + t] = malloc_device(cq_bytes) or { panic(err) }
		vck_tbl[sid * 8 + t] = malloc_device(ck_bytes) or { panic(err) }
		vcv_tbl[sid * 8 + t] = malloc_device(cv_bytes) or { panic(err) }
		vssm_tbl[sid * 8 + t] = malloc_device(ssm_bytes) or { panic(err) }
	}
	d_vcq_ptrs := nc_gd_upload_ptr_table(vcq_tbl) or { panic(err) }
	d_vck_ptrs := nc_gd_upload_ptr_table(vck_tbl) or { panic(err) }
	d_vcv_ptrs := nc_gd_upload_ptr_table(vcv_tbl) or { panic(err) }
	d_vssm_ptrs := nc_gd_upload_ptr_table(vssm_tbl) or { panic(err) }

	sids := [i32(sid), i32(sid), i32(sid), i32(sid)]
	d_sids := unsafe { &i32(malloc_device(u64(stride) * 4) or { panic(err) }) }
	assert memcpy_sync(voidptr(d_sids), sids.data, u64(stride) * 4, 1) == 0

	out_bytes := u64(stride * h_v * d_v * 2)
	d_out_ref := malloc_device(out_bytes) or { panic(err) }
	d_out_ver := malloc_device(out_bytes) or { panic(err) }

	assert nc_gdp_step_verify_dpos_f16(d_q, d_k_in, d_v_in, d_beta, d_decay, d_gate, d_cw_q,
		d_cw_k, d_cw_v, d_a_log, d_dt_bias, d_o_norm, d_cq_ptrs, d_ck_ptrs, d_cv_ptrs, d_ssm_ptrs,
		d_vcq_ptrs, d_vck_ptrs, d_vcv_ptrs, d_vssm_ptrs, d_out_ver, d_sids, i32(stride), i32(h_v),
		i32(d_k), i32(d_v), stream) == 0

	mut h_ssm_ref := []f32{len: h_v * d_v * d_k}
	mut h_ssm_ver := []f32{len: h_v * d_v * d_k}
	mut h_cq_ref := []u16{len: h_v * d_k * conv_s}
	mut h_cq_ver := []u16{len: h_v * d_k * conv_s}
	for t := 0; t < stride; t++ {
		q_p := unsafe { voidptr(u64(d_q) + u64(t * h_v * d_k) * 2) }
		k_p := unsafe { voidptr(u64(d_k_in) + u64(t * h_v * n_hh * d_k) * 2) }
		v_p := unsafe { voidptr(u64(d_v_in) + u64(t * h_v * n_hh * d_v) * 2) }
		b_p := unsafe { voidptr(u64(d_beta) + u64(t * h_v * n_hh) * 2) }
		dc_p := unsafe { voidptr(u64(d_decay) + u64(t * h_v) * 2) }
		g_p := unsafe { voidptr(u64(d_gate) + u64(t * h_v * d_v) * 2) }
		o_p := unsafe { voidptr(u64(d_out_ref) + u64(t * h_v * d_v) * 2) }
		assert nc_gdp_step_f16(q_p, k_p, v_p, b_p, dc_p, g_p, d_cw_q, d_cw_k, d_cw_v, d_a_log,
			d_dt_bias, d_o_norm, cq_ref, ck_ref, cv_ref, ssm_ref, o_p, 1, 1, i32(h_v), i32(d_k),
			i32(d_v), stream) == 0
		assert stream_synchronize(stream) == 0
		assert memcpy_sync(h_ssm_ref.data, voidptr(ssm_ref), ssm_bytes, 2) == 0
		assert memcpy_sync(h_ssm_ver.data, vssm_tbl[sid * 8 + t], ssm_bytes, 2) == 0
		for i := 0; i < h_ssm_ref.len; i++ {
			assert math.abs(h_ssm_ref[i] - h_ssm_ver[i]) < 1e-4
		}
		assert memcpy_sync(h_cq_ref.data, cq_ref, cq_bytes, 2) == 0
		assert memcpy_sync(h_cq_ver.data, vcq_tbl[sid * 8 + t], cq_bytes, 2) == 0
		for i := 0; i < h_cq_ref.len; i++ {
			assert h_cq_ref[i] == h_cq_ver[i]
		}
	}

	// Verify live ssm_slots[sid] matches final checkpoint vssm_tbl[sid*8 + stride-1]
	// bit-exactly and matches the sequential reference state h_ssm_ref (not frozen at 0).
	mut h_ssm_live := []f32{len: h_v * d_v * d_k}
	assert memcpy_sync(h_ssm_live.data, ssm_slots[sid], ssm_bytes, 2) == 0
	mut ssm_nonzero := false
	for i := 0; i < h_ssm_live.len; i++ {
		if h_ssm_live[i] != 0.0 {
			ssm_nonzero = true
		}
		assert math.f32_bits(h_ssm_live[i]) == math.f32_bits(h_ssm_ver[i]), 'ssm_slots[${sid}][${i}] != vssm_tbl[${sid * 8 + stride - 1}][${i}]'
		assert math.abs(h_ssm_live[i] - h_ssm_ref[i]) < 1e-4, 'ssm_slots[${sid}][${i}] != sequential ref'
	}
	assert ssm_nonzero, 'ssm_slots[${sid}] stayed frozen at zero after verify'

	mut h_out_ref := []u16{len: stride * h_v * d_v}
	mut h_out_ver := []u16{len: stride * h_v * d_v}
	assert memcpy_sync(h_out_ref.data, d_out_ref, out_bytes, 2) == 0
	assert memcpy_sync(h_out_ver.data, d_out_ver, out_bytes, 2) == 0
	for i := 0; i < h_out_ref.len; i++ {
		diff := math.abs(nc_gd_f16_to_f32(h_out_ref[i]) - nc_gd_f16_to_f32(h_out_ver[i]))
		assert diff < 1e-4
	}
}

fn test_nemochonk_dsa_prewarm_scratch_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	assert nc_dsa_indexer_prewarm_scratch(0, stream) != 0, 'indexer prewarm accepted batch=0'
	assert nc_dsa_indexer_prewarm_scratch(65, stream) != 0, 'indexer prewarm accepted batch=65'
	assert nc_dsa_indexer_prewarm_scratch(8, stream) == 0, 'indexer prewarm failed for batch=8'

	assert nc_dsa_attn_prewarm_scratch(0, 32, 256, stream) != 0, 'attn prewarm accepted batch=0'
	assert nc_dsa_attn_prewarm_scratch(8, 32, 64, stream) != 0, 'attn prewarm accepted hd=64'
	assert nc_dsa_attn_prewarm_scratch(8, 32, 256, stream) == 0, 'attn prewarm failed for 8x32x256'
	assert stream_synchronize(stream) == 0
}

fn test_nemochonk_gdp_wy_unwrite_tree_batched_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }
	defer {
		stream_destroy(stream)
	}

	// 1. nc_gdp_wy_prewarm_scratch
	assert nc_gdp_wy_prewarm_scratch(0, 16, 4, stream) == es_err_invalid_arg
	assert nc_gdp_wy_prewarm_scratch(2, 16, 4, stream) == es_ok

	// 2. nc_gdp_step_verify_dpos_batched_f16 (B=2, stride=2, h_v=4, d_k=128, d_v=64)
	bsz := 2
	stride := 2
	h_v := 4
	d_k := 128
	d_v := 64
	n_hh := 3
	conv_k := 4
	conv_s := 3
	total_rows := bsz * stride
	d_q := nc_gd_upload_f16([]f32{len: total_rows * h_v * d_k, init: 0.05}) or { panic(err) }
	d_k_in := nc_gd_upload_f16([]f32{len: total_rows * h_v * n_hh * d_k, init: 0.04}) or { panic(err) }
	d_v_in := nc_gd_upload_f16([]f32{len: total_rows * h_v * n_hh * d_v, init: 0.03}) or { panic(err) }
	d_beta := nc_gd_upload_f16([]f32{len: total_rows * h_v * n_hh, init: 0.1}) or { panic(err) }
	d_decay := nc_gd_upload_f16([]f32{len: total_rows * h_v, init: -0.1}) or { panic(err) }
	d_gate := nc_gd_upload_f16([]f32{len: total_rows * h_v * d_v, init: 0.1}) or { panic(err) }
	d_cw_q := nc_gd_upload_f16([]f32{len: h_v * d_k * conv_k, init: 0.05}) or { panic(err) }
	d_cw_k := nc_gd_upload_f16([]f32{len: h_v * n_hh * d_k * conv_k, init: 0.05}) or { panic(err) }
	d_cw_v := nc_gd_upload_f16([]f32{len: h_v * n_hh * d_v * conv_k, init: 0.05}) or { panic(err) }
	d_o_norm := nc_gd_upload_f16([]f32{len: h_v * d_v, init: 1.0}) or { panic(err) }
	d_a_log := unsafe { &f32(malloc_device(u64(h_v) * 4) or { panic(err) }) }
	d_dt_bias := unsafe { &f32(malloc_device(u64(h_v) * 4) or { panic(err) }) }
	a_log_h := []f32{len: h_v, init: -1.0}
	dt_h := []f32{len: h_v, init: -0.2}
	assert memcpy_sync(voidptr(d_a_log), a_log_h.data, u64(h_v) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_dt_bias), dt_h.data, u64(h_v) * 4, 1) == 0
	cq_b := u64(h_v * d_k * conv_s * 2)
	ck_b := u64(h_v * n_hh * d_k * conv_s * 2)
	cv_b := u64(h_v * n_hh * d_v * conv_s * 2)
	ssm_b := u64(h_v * d_v * d_k * 4)
	mut cq_s := []voidptr{len: bsz, init: unsafe { nil }}
	mut ck_s := []voidptr{len: bsz, init: unsafe { nil }}
	mut cv_s := []voidptr{len: bsz, init: unsafe { nil }}
	mut ss_s := []voidptr{len: bsz, init: unsafe { nil }}
	mut vcq := []voidptr{len: bsz * 8, init: unsafe { nil }}
	mut vck := []voidptr{len: bsz * 8, init: unsafe { nil }}
	mut vcv := []voidptr{len: bsz * 8, init: unsafe { nil }}
	mut vss := []voidptr{len: bsz * 8, init: unsafe { nil }}
	for s := 0; s < bsz; s++ {
		cq_s[s] = malloc_device(cq_b) or { panic(err) }
		ck_s[s] = malloc_device(ck_b) or { panic(err) }
		cv_s[s] = malloc_device(cv_b) or { panic(err) }
		ss_s[s] = malloc_device(ssm_b) or { panic(err) }
		assert memset_async(cq_s[s], 0, cq_b, stream) == 0
		assert memset_async(ck_s[s], 0, ck_b, stream) == 0
		assert memset_async(cv_s[s], 0, cv_b, stream) == 0
		assert memset_async(ss_s[s], 0, ssm_b, stream) == 0
		for t := 0; t < stride; t++ {
			vcq[s * 8 + t] = malloc_device(cq_b) or { panic(err) }
			vck[s * 8 + t] = malloc_device(ck_b) or { panic(err) }
			vcv[s * 8 + t] = malloc_device(cv_b) or { panic(err) }
			vss[s * 8 + t] = malloc_device(ssm_b) or { panic(err) }
		}
	}
	d_cq := nc_gd_upload_ptr_table(cq_s) or { panic(err) }
	d_ck := nc_gd_upload_ptr_table(ck_s) or { panic(err) }
	d_cv := nc_gd_upload_ptr_table(cv_s) or { panic(err) }
	d_ss := nc_gd_upload_ptr_table(ss_s) or { panic(err) }
	d_vcq := nc_gd_upload_ptr_table(vcq) or { panic(err) }
	d_vck := nc_gd_upload_ptr_table(vck) or { panic(err) }
	d_vcv := nc_gd_upload_ptr_table(vcv) or { panic(err) }
	d_vss := nc_gd_upload_ptr_table(vss) or { panic(err) }
	sids := [i32(0), i32(1)]
	d_sids := unsafe { &i32(malloc_device(u64(bsz) * 4) or { panic(err) }) }
	assert memcpy_sync(voidptr(d_sids), sids.data, u64(bsz) * 4, 1) == 0
	d_out := malloc_device(u64(total_rows * h_v * d_v * 2)) or { panic(err) }
	assert nc_gdp_step_verify_dpos_batched_f16(d_q, d_k_in, d_v_in, d_beta, d_decay, d_gate,
		d_cw_q, d_cw_k, d_cw_v, d_a_log, d_dt_bias, d_o_norm, d_cq, d_ck, d_cv, d_ss,
		d_vcq, d_vck, d_vcv, d_vss, d_out, d_sids, i32(bsz), 1, i32(stride),
		i32(h_v), i32(d_k), i32(d_v), stream) == es_ok

	// 3. nc_gdp_unwrite_rank3m_f32 (rollback m=2 + gamma<2^-8 checkpoint fallback check)
	m_steps := 2
	d_uw_ssm := unsafe { &f32(malloc_device(ssm_b) or { panic(err) }) }
	d_uw_ckpt := unsafe { &f32(malloc_device(ssm_b) or { panic(err) }) }
	d_uw_u := unsafe { &f32(malloc_device(u64(m_steps * h_v * n_hh * d_v * 4)) or { panic(err) }) }
	d_uw_k := unsafe { &f32(malloc_device(u64(m_steps * h_v * n_hh * d_k * 4)) or { panic(err) }) }
	d_uw_g := unsafe { &f32(malloc_device(u64(m_steps * h_v * 4)) or { panic(err) }) }
	d_uw_fb := unsafe { &i32(malloc_device(u64(h_v * 4)) or { panic(err) }) }
	assert memset_async(voidptr(d_uw_ssm), 0, ssm_b, stream) == 0
	assert memset_async(voidptr(d_uw_ckpt), 0, ssm_b, stream) == 0
	assert memset_async(voidptr(d_uw_u), 0, u64(m_steps * h_v * n_hh * d_v * 4), stream) == 0
	assert memset_async(voidptr(d_uw_k), 0, u64(m_steps * h_v * n_hh * d_k * 4), stream) == 0
	g_ok := []f32{len: m_steps * h_v, init: 0.9}
	assert memcpy_sync(voidptr(d_uw_g), g_ok.data, u64(g_ok.len) * 4, 1) == 0
	assert nc_gdp_unwrite_rank3m_f32(d_uw_ssm, d_uw_u, d_uw_k, d_uw_g, d_uw_ckpt, d_uw_fb,
		1, i32(m_steps), i32(h_v), i32(d_k), i32(d_v), f32(1.0 / 256.0), stream) == es_ok
	assert nc_gdp_unwrite_rank3m_f32(unsafe { &f32(nil) }, d_uw_u, d_uw_k, d_uw_g, d_uw_ckpt,
		d_uw_fb, 1, i32(m_steps), i32(h_v), i32(d_k), i32(d_v), 0.0, stream) == es_err_invalid_arg

	// 4. nc_gdp_wy_tree_verify_f16 ([2,1] tree: parents=[-1,0,0,1])
	num_nodes := 4
	d_tq := nc_gd_upload_f16([]f32{len: num_nodes * h_v * d_k, init: 0.05}) or { panic(err) }
	d_tk := nc_gd_upload_f16([]f32{len: num_nodes * h_v * n_hh * d_k, init: 0.05}) or { panic(err) }
	d_tv := nc_gd_upload_f16([]f32{len: num_nodes * h_v * n_hh * d_v, init: 0.05}) or { panic(err) }
	d_tb := nc_gd_upload_f16([]f32{len: num_nodes * h_v * n_hh, init: 0.2}) or { panic(err) }
	d_tg := unsafe { &f32(malloc_device(u64(num_nodes * h_v * 4)) or { panic(err) }) }
	d_tp := unsafe { &i32(malloc_device(u64(num_nodes * 4)) or { panic(err) }) }
	d_tout := malloc_device(u64(num_nodes * h_v * d_v * 2)) or { panic(err) }
	tg_h := []f32{len: num_nodes * h_v, init: -0.05}
	tp_h := [i32(-1), 0, 0, 1]
	assert memcpy_sync(voidptr(d_tg), tg_h.data, u64(tg_h.len) * 4, 1) == 0
	assert memcpy_sync(voidptr(d_tp), tp_h.data, u64(tp_h.len) * 4, 1) == 0
	assert nc_gdp_wy_tree_verify_f16(d_tq, d_tk, d_tv, d_tb, d_tg, d_uw_ckpt, d_tp, d_tout,
		unsafe { &f32(nil) }, 1, i32(num_nodes), i32(h_v), i32(d_k), i32(d_v), stream) == es_ok
	assert nc_gdp_wy_tree_verify_f16(d_tq, d_tk, d_tv, d_tb, d_tg, d_uw_ckpt, d_tp, d_tout,
		unsafe { &f32(nil) }, 1, 17, i32(h_v), i32(d_k), i32(d_v), stream) == es_err_invalid_arg
	assert stream_synchronize(stream) == 0
}
