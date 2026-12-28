// Scope: Real `-d cuda` GPU proofs for all 8 WP-10b exports in src/cuda/ffi_qsa.v.
// Targets: kv_hot_cache_step_u32, kv_nvfp4_pack_row128, kv_spec_splitk_attn_128,
//   moe_lat8_dot_225bpw, kv_flash_decode_6tier_f32, gdn_pingpong_b2_f32,
//   common_dual_argmax_f32, kv_wavefront_mask_f32.
// Invariants: fail-closed CUDA check, invalid-arg guards, NaN/sentinel poison + 256 B OOB
//   canaries, D2H readbacks vs independent FP64 CPU oracles, real GPU sabotage arms.
// Roofline: pending runtime execution after Step 3 `make build-cuda` relinks bin/libes_kernels.so.
module cuda

import math

const qsa_test_can_f32 = 64 // 64 * 4 B = 256 B head & tail canary
const qsa_test_can_val = f32(-98765.5)
const qsa_test_can_bytes = 256
const qsa_test_can_byte = u8(0xc3)
const qsa_test_assoc_ways = 4
const qsa_test_admit_protect_decode = u32(1)
const qsa_test_admit_writeback_dma = u32(0x100)

struct QsaTestRng {
mut:
	state u32
}

fn (mut r QsaTestRng) next_u32() u32 {
	mut x := r.state
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	r.state = x
	return x
}

fn (mut r QsaTestRng) next_f32(lo f32, hi f32) f32 {
	u := f32(r.next_u32() & u32(0x00ffffff)) / f32(0x01000000)
	return lo + (hi - lo) * u
}

fn qsa_test_finite(x f32) bool {
	return (math.f32_bits(x) & u32(0x7f800000)) != u32(0x7f800000)
}

fn qsa_test_poison_f32(n int) []f32 {
	mut buf := []f32{len: n + 2 * qsa_test_can_f32, init: f32(math.nan())}
	for c := 0; c < qsa_test_can_f32; c++ {
		buf[c] = qsa_test_can_val
		buf[qsa_test_can_f32 + n + c] = qsa_test_can_val
	}
	return buf
}

fn qsa_test_check_canaries_f32(buf []f32, n int, label string) {
	assert buf.len == n + 2 * qsa_test_can_f32, '${label}: unexpected buffer len ${buf.len}'
	for c := 0; c < qsa_test_can_f32; c++ {
		assert buf[c] == qsa_test_can_val, '${label}: head canary corrupted at ${c}'
		assert buf[qsa_test_can_f32 + n + c] == qsa_test_can_val, '${label}: tail canary corrupted at ${c}'
	}
}

fn qsa_test_ptr_add_f32(p voidptr, elems int) &f32 {
	return unsafe { &f32(u64(p) + u64(elems * 4)) }
}

fn qsa_test_ptr_add_u8(p voidptr, bytes int) &u8 {
	return unsafe { &u8(u64(p) + u64(bytes)) }
}

fn qsa_test_ptr_add_i32(p voidptr, elems int) &i32 {
	return unsafe { &i32(u64(p) + u64(elems * 4)) }
}

fn qsa_test_pack_lut32_8(coords [8]i32) u32 {
	mut w := u32(0)
	for i := 0; i < 8; i++ {
		w |= (u32(coords[i]) & u32(0x0f)) << u32(4 * i)
	}
	return w
}

fn qsa_test_unpack_lut32_coord(word u32, i int) i32 {
	v := int((word >> u32(4 * i)) & u32(0x0f))
	return if v >= 8 { i32(v - 16) } else { i32(v) }
}

fn qsa_test_gdn_b1_oracle(src_m []f64, mut dst_m []f64, q []f64, k []f64, v []f64, decay []f64, beta []f64, mut out_y []f64, heads int, dim int) {
	for h := 0; h < heads; h++ {
		vo := h * dim
		for vc := 0; vc < dim; vc++ {
			co := (h * dim + vc) * dim
			mut kv := f64(0.0)
			for i := 0; i < dim; i++ {
				ds := src_m[co + i] * decay[h]
				dst_m[co + i] = ds
				kv += ds * k[vo + i]
			}
			delta := (v[vo + vc] - kv) * beta[h]
			mut y := f64(0.0)
			for i := 0; i < dim; i++ {
				ns := dst_m[co + i] + delta * k[vo + i]
				dst_m[co + i] = ns
				y += ns * q[vo + i]
			}
			out_y[vo + vc] = y
		}
	}
}

fn test_kv_hot_cache_step_u32_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	// Invalid-arg fail-closed checks.
	assert kv_hot_cache_step_u32(unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 1, 1, 0, 0, 0, 0, 0, 0, s) == es_err_invalid_arg
	bad_ptr := unsafe { &u32(u64(0x10)) }
	assert kv_hot_cache_step_u32(bad_ptr, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil }, unsafe { nil },
		unsafe { nil }, bad_ptr, 1, 1, -1, 0, 0, 0, 0, 0, s) == es_err_invalid_arg

	sets := 4
	pin := 2
	slots := pin + sets * qsa_test_assoc_ways
	vec4 := 8
	row_u32s := vec4 * 4
	total_u32s := slots * row_u32s
	can_i32 := qsa_test_can_f32
	can_i32_val := i32(0x5a5a5a5a)

	d_tags := malloc_device(u64(slots * 4)) or { panic(err) }
	d_dirty := malloc_device(4) or { panic(err) }
	d_pbm := malloc_device(4) or { panic(err) }
	d_pcnt := malloc_device(4) or { panic(err) }
	d_pslots := malloc_device(u64(8 * 4)) or { panic(err) }
	d_pblks := malloc_device(u64(8 * 4)) or { panic(err) }
	d_reqs := malloc_device(u64(2 * 4)) or { panic(err) }
	d_oslots := malloc_device(u64((2 + 2 * can_i32) * 4)) or { panic(err) }
	d_oprom := malloc_device(u64((2 + 2 * can_i32) * 4)) or { panic(err) }
	d_src := malloc_device(u64(total_u32s * 4)) or { panic(err) }
	defer {
		free_device(d_tags)
		free_device(d_dirty)
		free_device(d_pbm)
		free_device(d_pcnt)
		free_device(d_pslots)
		free_device(d_pblks)
		free_device(d_reqs)
		free_device(d_oslots)
		free_device(d_oprom)
		free_device(d_src)
	}
	mut h_mapped_raw := unsafe { nil }
	mut d_mapped_raw := unsafe { nil }
	assert host_alloc_mapped(&h_mapped_raw, &d_mapped_raw, u64(total_u32s * 4)) == es_ok
	assert h_mapped_raw != unsafe { nil } && d_mapped_raw != unsafe { nil }
	defer {
		free_host_pinned(h_mapped_raw)
	}

	mut h_src := []u32{len: total_u32s}
	for i := 0; i < total_u32s; i++ {
		h_src[i] = u32(0x11000000 + i)
	}
	mut h_reqs := [u32(1), 9]
	mut h_poison_i32 := []i32{len: 2 + 2 * can_i32, init: i32(-777)}
	for c := 0; c < can_i32; c++ {
		h_poison_i32[c] = can_i32_val
		h_poison_i32[can_i32 + 2 + c] = can_i32_val
	}
	mut mapped_u32 := unsafe { &u32(h_mapped_raw) }
	for i := 0; i < total_u32s; i++ {
		unsafe {
			mapped_u32[i] = u32(0xa5a5a5a5)
		}
	}
	assert memset_async(d_tags, 0, u64(slots * 4), s) == 0
	assert memset_async(d_dirty, 0, 4, s) == 0
	assert memset_async(d_pbm, 0, 4, s) == 0
	assert memset_async(d_pcnt, 0, 4, s) == 0
	assert memcpy_sync(d_reqs, h_reqs.data, u64(2 * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_src, h_src.data, u64(total_u32s * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_oslots, h_poison_i32.data, u64(h_poison_i32.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_oprom, h_poison_i32.data, u64(h_poison_i32.len * 4), cuda_memcpy_host_to_device) == 0

	admit_mode := qsa_test_admit_protect_decode | qsa_test_admit_writeback_dma
	assert kv_hot_cache_step_u32(unsafe { &u32(d_tags) }, unsafe { &u32(d_dirty) },
		unsafe { &u32(d_pbm) }, unsafe { &i32(d_pcnt) }, unsafe { &i32(d_pslots) },
		unsafe { &u32(d_pblks) }, unsafe { &u32(d_src) }, unsafe { &u32(d_mapped_raw) },
		qsa_test_ptr_add_i32(d_oslots, can_i32), qsa_test_ptr_add_i32(d_oprom, can_i32),
		unsafe { &u32(d_reqs) }, 2, i32(sets), i32(pin), 1, 1, 8, u32(vec4), admit_mode, s) == es_ok
	assert stream_synchronize(s) == 0

	mut h_oslots := []i32{len: h_poison_i32.len}
	mut h_oprom := []i32{len: h_poison_i32.len}
	mut h_pcnt := i32(-1)
	mut h_dirty := u32(99)
	assert memcpy_sync(h_oslots.data, d_oslots, u64(h_oslots.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_oprom.data, d_oprom, u64(h_oprom.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(&h_pcnt, d_pcnt, 4, cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(&h_dirty, d_dirty, 4, cuda_memcpy_device_to_host) == 0
	for c := 0; c < can_i32; c++ {
		assert h_oslots[c] == can_i32_val && h_oslots[can_i32 + 2 + c] == can_i32_val
		assert h_oprom[c] == can_i32_val && h_oprom[can_i32 + 2 + c] == can_i32_val
	}
	assert h_oslots[can_i32] == 1
	assert h_oslots[can_i32 + 1] >= i32(pin) && h_oslots[can_i32 + 1] < i32(slots)
	assert h_oprom[can_i32] == 1 && h_oprom[can_i32 + 1] == 1
	assert h_pcnt == 2 && h_dirty == u32(0)
	slot0 := int(h_oslots[can_i32])
	for j := 0; j < row_u32s; j++ {
		got := unsafe { mapped_u32[slot0 * row_u32s + j] }
		assert got == h_src[slot0 * row_u32s + j], 'DMA mismatch at ${j}'
	}

	// Repeat check (dedup negative control): re-stepping block 1 must not re-promote or bump pcnt.
	mut h_rep := [u32(1)]
	assert memcpy_sync(d_reqs, h_rep.data, 4, cuda_memcpy_host_to_device) == 0
	assert kv_hot_cache_step_u32(unsafe { &u32(d_tags) }, unsafe { &u32(d_dirty) },
		unsafe { &u32(d_pbm) }, unsafe { &i32(d_pcnt) }, unsafe { &i32(d_pslots) },
		unsafe { &u32(d_pblks) }, unsafe { &u32(d_src) }, unsafe { &u32(d_mapped_raw) },
		qsa_test_ptr_add_i32(d_oslots, can_i32), qsa_test_ptr_add_i32(d_oprom, can_i32),
		unsafe { &u32(d_reqs) }, 1, i32(sets), i32(pin), 1, 1, 8, u32(vec4), admit_mode, s) == es_ok
	assert stream_synchronize(s) == 0
	assert memcpy_sync(h_oprom.data, d_oprom, u64(h_oprom.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(&h_pcnt, d_pcnt, 4, cuda_memcpy_device_to_host) == 0
	assert h_oprom[can_i32] == 0 && h_pcnt == 2
}

fn test_kv_nvfp4_pack_row128_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	assert kv_nvfp4_pack_row128(unsafe { nil }, unsafe { nil }, unsafe { nil }, 16, 0, s) == es_err_invalid_arg
	rows := 16
	n := rows * 128
	mut rng := QsaTestRng{
		state: u32(0x10b42)
	}
	mut h_key := []f32{len: n}
	mut h_quiet := []f32{len: n}
	for i := 0; i < n; i++ {
		h_key[i] = rng.next_f32(-2.0, 2.0)
		h_quiet[i] = rng.next_f32(-1e-3, 1e-3)
	}
	d_src := malloc_device(u64(n * 4)) or { panic(err) }
	d_dec := malloc_device(u64((n + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	d_p72 := malloc_device(u64(rows * 72)) or { panic(err) }
	d_p76 := malloc_device(u64(rows * 76)) or { panic(err) }
	defer {
		free_device(d_src)
		free_device(d_dec)
		free_device(d_p72)
		free_device(d_p76)
	}
	poison := qsa_test_poison_f32(n)
	assert memcpy_sync(d_src, h_key.data, u64(n * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dec, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert kv_nvfp4_pack_row128(unsafe { &f32(d_src) }, d_p72, qsa_test_ptr_add_f32(d_dec,
		qsa_test_can_f32), i32(rows), 0, s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_d72 := []f32{len: poison.len}
	assert memcpy_sync(h_d72.data, d_dec, u64(h_d72.len * 4), cuda_memcpy_device_to_host) == 0
	qsa_test_check_canaries_f32(h_d72, n, 'nvfp4_72')

	assert memcpy_sync(d_src, h_quiet.data, u64(n * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dec, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert kv_nvfp4_pack_row128(unsafe { &f32(d_src) }, d_p76, qsa_test_ptr_add_f32(d_dec,
		qsa_test_can_f32), i32(rows), 1, s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_d76 := []f32{len: poison.len}
	assert memcpy_sync(h_d76.data, d_dec, u64(h_d76.len * 4), cuda_memcpy_device_to_host) == 0
	qsa_test_check_canaries_f32(h_d76, n, 'nvfp4_76')

	mut n72 := f64(0.0)
	mut d72 := f64(0.0)
	mut n76 := f64(0.0)
	mut d76 := f64(0.0)
	for i := 0; i < n; i++ {
		g72 := h_d72[qsa_test_can_f32 + i]
		g76 := h_d76[qsa_test_can_f32 + i]
		assert qsa_test_finite(g72) && qsa_test_finite(g76)
		e72 := f64(g72 - h_key[i])
		e76 := f64(g76 - h_quiet[i])
		n72 += e72 * e72
		d72 += f64(h_key[i]) * f64(h_key[i])
		n76 += e76 * e76
		d76 += f64(h_quiet[i]) * f64(h_quiet[i])
	}
	assert math.sqrt(n72 / (d72 + 1e-24)) < 0.2
	assert math.sqrt(n76 / (d76 + 1e-24)) < 0.2

	// Real GPU sabotage: negate input key vector and re-run; output must diverge.
	mut h_neg := []f32{len: n}
	for i := 0; i < n; i++ {
		h_neg[i] = -h_key[i]
	}
	assert memcpy_sync(d_src, h_neg.data, u64(n * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_dec, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert kv_nvfp4_pack_row128(unsafe { &f32(d_src) }, d_p72, qsa_test_ptr_add_f32(d_dec,
		qsa_test_can_f32), i32(rows), 0, s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_sab := []f32{len: poison.len}
	assert memcpy_sync(h_sab.data, d_dec, u64(h_sab.len * 4), cuda_memcpy_device_to_host) == 0
	mut sab_num := f64(0.0)
	for i := 0; i < n; i++ {
		e := f64(h_sab[qsa_test_can_f32 + i] - h_key[i])
		sab_num += e * e
	}
	assert math.sqrt(sab_num / (d72 + 1e-24)) > 1.0
}

fn test_kv_spec_splitk_attn_128_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	blks := 16
	btok := 4
	toks := blks * btok
	mut h_q := []f32{len: 128, init: f32(0.25)}
	mut h_k := []f32{len: toks * 128, init: f32(0.0)}
	mut h_v := []f32{len: toks * 128, init: f32(1.0)}
	for d := 0; d < 128; d++ {
		h_k[d] = 1.0
		h_v[d] = f32(2.0) + f32(0.01) * f32(d)
		h_k[128 + d] = -1.0
		h_v[128 + d] = 999.0
	}
	d_q := malloc_device(u64(128 * 4)) or { panic(err) }
	d_k := malloc_device(u64(h_k.len * 4)) or { panic(err) }
	d_v := malloc_device(u64(h_v.len * 4)) or { panic(err) }
	d_full := malloc_device(u64((128 + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	d_skip := malloc_device(u64((128 + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	d_vskip := malloc_device(4) or { panic(err) }
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_v)
		free_device(d_full)
		free_device(d_skip)
		free_device(d_vskip)
	}
	poison := qsa_test_poison_f32(128)
	assert memcpy_sync(d_q, h_q.data, u64(128 * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k, h_k.data, u64(h_k.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v, h_v.data, u64(h_v.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_full, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_skip, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0

	assert kv_spec_splitk_attn_128(unsafe { &f32(d_q) }, unsafe { &f32(d_k) }, unsafe { &f32(d_v) },
		qsa_test_ptr_add_f32(d_full, qsa_test_can_f32), unsafe { &i32(d_vskip) }, i32(blks),
		i32(btok), 3, 1.0, 1, s) == es_err_invalid_arg
	assert kv_spec_splitk_attn_128(unsafe { &f32(d_q) }, unsafe { &f32(d_k) }, unsafe { &f32(d_v) },
		qsa_test_ptr_add_f32(d_full, qsa_test_can_f32), unsafe { &i32(d_vskip) }, i32(blks),
		i32(btok), 2048, 1.0, 1, s) == es_err_invalid_arg
	assert kv_spec_splitk_attn_128(unsafe { &f32(d_q) }, unsafe { &f32(d_k) }, unsafe { &f32(d_v) },
		qsa_test_ptr_add_f32(d_full, qsa_test_can_f32), unsafe { &i32(d_vskip) }, i32(blks), 0, 4,
		1.0, 1, s) == es_err_invalid_arg

	assert kv_spec_splitk_attn_128(unsafe { &f32(d_q) }, unsafe { &f32(d_k) }, unsafe { &f32(d_v) },
		qsa_test_ptr_add_f32(d_full, qsa_test_can_f32), unsafe { nil }, i32(blks), i32(btok), 4,
		1.0, 0, s) == es_ok
	assert kv_spec_splitk_attn_128(unsafe { &f32(d_q) }, unsafe { &f32(d_k) }, unsafe { &f32(d_v) },
		qsa_test_ptr_add_f32(d_skip, qsa_test_can_f32), unsafe { &i32(d_vskip) }, i32(blks),
		i32(btok), 4, 1.0, 1, s) == es_ok
	assert stream_synchronize(s) == 0

	mut h_full := []f32{len: poison.len}
	mut h_skip := []f32{len: poison.len}
	mut h_vskip := i32(0)
	assert memcpy_sync(h_full.data, d_full, u64(h_full.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(h_skip.data, d_skip, u64(h_skip.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(&h_vskip, d_vskip, 4, cuda_memcpy_device_to_host) == 0
	qsa_test_check_canaries_f32(h_full, 128, 'splitk_full')
	qsa_test_check_canaries_f32(h_skip, 128, 'splitk_skip')

	// Independent FP64 attention oracle.
	mut scores := []f64{len: toks}
	mut m_max := f64(-1e300)
	for tok := 0; tok < toks; tok++ {
		mut sc := f64(0.0)
		for d := 0; d < 128; d++ {
			sc += f64(h_q[d]) * f64(h_k[tok * 128 + d])
		}
		scores[tok] = sc
		if sc > m_max {
			m_max = sc
		}
	}
	mut den := f64(0.0)
	mut ref_o := []f64{len: 128, init: f64(0.0)}
	for tok := 0; tok < toks; tok++ {
		w := math.exp(scores[tok] - m_max)
		den += w
		for d := 0; d < 128; d++ {
			ref_o[d] += w * f64(h_v[tok * 128 + d])
		}
	}
	for d := 0; d < 128; d++ {
		gf := h_full[qsa_test_can_f32 + d]
		gs := h_skip[qsa_test_can_f32 + d]
		assert qsa_test_finite(gf) && qsa_test_finite(gs)
		rv := ref_o[d] / den
		assert math.abs(f64(gf) - rv) < 1e-5
		assert math.abs(f64(gs) - rv) < 1e-5
	}
	assert h_vskip > 0
}

fn test_moe_lat8_dot_225bpw_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	rows := 256
	n_blks := 32
	mut h_lut := [
		qsa_test_pack_lut32_8([i32(0), 0, 0, 0, 0, 0, 0, 0]!),
		qsa_test_pack_lut32_8([i32(1), 1, 1, 1, 1, 1, 1, 1]!),
		qsa_test_pack_lut32_8([i32(-1), -1, -1, -1, -1, -1, -1, -1]!),
		qsa_test_pack_lut32_8([i32(2), 2, 0, 0, 0, 0, 0, 0]!),
	]
	assert qsa_test_unpack_lut32_coord(h_lut[2], 0) == -1
	// Pack EsLat8Block64 as exact 18 bytes: 8 x u16 LE codes + 1 x u16 LE FP16 scale (0.25 = 0x3400).
	mut h_blks := []u8{len: rows * n_blks * 18}
	for r := 0; r < rows; r++ {
		for b := 0; b < n_blks; b++ {
			base := (r * n_blks + b) * 18
			for g := 0; g < 8; g++ {
				code := u16((r + b + g) & 3)
				h_blks[base + g * 2] = u8(code & 0xff)
				h_blks[base + g * 2 + 1] = u8(code >> 8)
			}
			h_blks[base + 16] = u8(0x00)
			h_blks[base + 17] = u8(0x34)
		}
	}
	mut rng := QsaTestRng{
		state: u32(0x225b0)
	}
	mut h_x := []f32{len: n_blks * 64}
	for i := 0; i < h_x.len; i++ {
		h_x[i] = rng.next_f32(-1.0, 1.0)
	}
	mut ref_y := []f64{len: rows, init: f64(0.0)}
	for r := 0; r < rows; r++ {
		mut acc := f64(0.0)
		for b := 0; b < n_blks; b++ {
			for g := 0; g < 8; g++ {
				w := h_lut[(r + b + g) & 3]
				for i := 0; i < 8; i++ {
					acc += f64(qsa_test_unpack_lut32_coord(w, i)) * 0.25 * f64(h_x[b * 64 + g * 8 + i])
				}
			}
		}
		ref_y[r] = acc
	}
	d_blks := malloc_device(u64(h_blks.len)) or { panic(err) }
	d_lut := malloc_device(u64(h_lut.len * 4)) or { panic(err) }
	d_x := malloc_device(u64(h_x.len * 4)) or { panic(err) }
	d_y := malloc_device(u64((rows + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	defer {
		free_device(d_blks)
		free_device(d_lut)
		free_device(d_x)
		free_device(d_y)
	}
	poison := qsa_test_poison_f32(rows)
	assert memcpy_sync(d_blks, h_blks.data, u64(h_blks.len), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_lut, h_lut.data, u64(h_lut.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_x, h_x.data, u64(h_x.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_y, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0

	assert moe_lat8_dot_225bpw(d_blks, unsafe { &u32(d_lut) }, 0, unsafe { &f32(d_x) },
		qsa_test_ptr_add_f32(d_y, qsa_test_can_f32), i32(rows), i32(n_blks), s) == es_err_invalid_arg
	assert moe_lat8_dot_225bpw(d_blks, unsafe { &u32(d_lut) }, 257, unsafe { &f32(d_x) },
		qsa_test_ptr_add_f32(d_y, qsa_test_can_f32), i32(rows), i32(n_blks), s) == es_err_invalid_arg
	assert moe_lat8_dot_225bpw(d_blks, unsafe { &u32(d_lut) }, u32(h_lut.len), unsafe { &f32(d_x) },
		qsa_test_ptr_add_f32(d_y, qsa_test_can_f32), i32(rows), i32(n_blks), s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_y := []f32{len: poison.len}
	assert memcpy_sync(h_y.data, d_y, u64(h_y.len * 4), cuda_memcpy_device_to_host) == 0
	qsa_test_check_canaries_f32(h_y, rows, 'moe_lat8')
	for r := 0; r < rows; r++ {
		got := h_y[qsa_test_can_f32 + r]
		assert qsa_test_finite(got)
		assert math.abs(f64(got) - ref_y[r]) < 1e-4
	}
	// Real GPU sabotage: corrupt lut32[1], re-poison, re-run kernel.
	mut h_lut_sab := h_lut.clone()
	h_lut_sab[1] ^= u32(0xff)
	assert memcpy_sync(d_lut, h_lut_sab.data, u64(h_lut_sab.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_y, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert moe_lat8_dot_225bpw(d_blks, unsafe { &u32(d_lut) }, u32(h_lut_sab.len),
		unsafe { &f32(d_x) }, qsa_test_ptr_add_f32(d_y, qsa_test_can_f32), i32(rows), i32(n_blks),
		s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_y_sab := []f32{len: poison.len}
	assert memcpy_sync(h_y_sab.data, d_y, u64(h_y_sab.len * 4), cuda_memcpy_device_to_host) == 0
	mut max_sab := f64(0.0)
	for r := 0; r < rows; r++ {
		d := math.abs(f64(h_y_sab[qsa_test_can_f32 + r]) - ref_y[r])
		if d > max_sab {
			max_sab = d
		}
	}
	assert max_sab > 1e-2
}

fn test_kv_flash_decode_6tier_f32_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	seq := 128
	hd := 128
	mut rng := QsaTestRng{
		state: u32(0x10b22)
	}
	mut h_q := []f32{len: hd}
	mut h_k := []f32{len: seq * hd}
	mut h_v := []f32{len: seq * hd}
	for i := 0; i < hd; i++ {
		h_q[i] = rng.next_f32(-0.5, 0.5)
	}
	for i := 0; i < seq * hd; i++ {
		h_k[i] = rng.next_f32(-0.5, 0.5)
		h_v[i] = rng.next_f32(-1.0, 1.0)
	}
	sm := f32(1.0 / math.sqrt(f64(hd)))
	mut sc := []f64{len: seq}
	mut mx := f64(-1e300)
	for t := 0; t < seq; t++ {
		mut a := f64(0.0)
		for d := 0; d < hd; d++ {
			a += f64(h_q[d]) * f64(sm) * f64(h_k[t * hd + d])
		}
		sc[t] = a
		if a > mx {
			mx = a
		}
	}
	mut ref_o := []f64{len: hd, init: f64(0.0)}
	mut den := f64(0.0)
	for t := 0; t < seq; t++ {
		w := math.exp(sc[t] - mx)
		den += w
		for d := 0; d < hd; d++ {
			ref_o[d] += w * f64(h_v[t * hd + d])
		}
	}
	d_q := malloc_device(u64(hd * 4)) or { panic(err) }
	d_k := malloc_device(u64(h_k.len * 4)) or { panic(err) }
	d_v := malloc_device(u64(h_v.len * 4)) or { panic(err) }
	d_o := malloc_device(u64((hd + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	defer {
		free_device(d_q)
		free_device(d_k)
		free_device(d_v)
		free_device(d_o)
	}
	poison := qsa_test_poison_f32(hd)
	assert memcpy_sync(d_q, h_q.data, u64(hd * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_k, h_k.data, u64(h_k.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_v, h_v.data, u64(h_v.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_o, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert kv_flash_decode_6tier_f32(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, qsa_test_ptr_add_f32(d_o, qsa_test_can_f32), i32(seq), i32(hd), 7,
		sm, s) == es_err_invalid_arg
	assert kv_flash_decode_6tier_f32(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, qsa_test_ptr_add_f32(d_o, qsa_test_can_f32), i32(seq), i32(hd), 6,
		f32(math.nan()), s) == es_err_invalid_arg
	assert kv_flash_decode_6tier_f32(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, qsa_test_ptr_add_f32(d_o, qsa_test_can_f32), i32(seq), i32(hd), 6,
		f32(math.inf(1)), s) == es_err_invalid_arg
	assert kv_flash_decode_6tier_f32(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, qsa_test_ptr_add_f32(d_o, qsa_test_can_f32), i32(seq), i32(hd), 6,
		sm, s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_o := []f32{len: poison.len}
	assert memcpy_sync(h_o.data, d_o, u64(h_o.len * 4), cuda_memcpy_device_to_host) == 0
	qsa_test_check_canaries_f32(h_o, hd, 'flash_decode_6tier')
	for d := 0; d < hd; d++ {
		got := h_o[qsa_test_can_f32 + d]
		assert qsa_test_finite(got)
		assert math.abs(f64(got) - ref_o[d] / den) < 1e-5
	}
	// Real GPU sabotage: negate V and re-run.
	mut h_v_sab := []f32{len: h_v.len}
	for i := 0; i < h_v.len; i++ {
		h_v_sab[i] = -h_v[i]
	}
	assert memcpy_sync(d_v, h_v_sab.data, u64(h_v_sab.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_o, poison.data, u64(poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert kv_flash_decode_6tier_f32(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, qsa_test_ptr_add_f32(d_o, qsa_test_can_f32), i32(seq), i32(hd), 6,
		sm, s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_o_sab := []f32{len: poison.len}
	assert memcpy_sync(h_o_sab.data, d_o, u64(h_o_sab.len * 4), cuda_memcpy_device_to_host) == 0
	mut max_sab := f64(0.0)
	for d := 0; d < hd; d++ {
		e := math.abs(f64(h_o_sab[qsa_test_can_f32 + d]) - ref_o[d] / den)
		if e > max_sab {
			max_sab = e
		}
	}
	assert max_sab > 1e-2
}

fn test_gdn_pingpong_b2_f32_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	heads := 4
	dim := 64
	sn := heads * dim * dim
	vn := heads * dim
	mut rng := QsaTestRng{
		state: u32(0x9d11b2)
	}
	mut hm0 := []f32{len: sn}
	mut hq0 := []f32{len: vn}
	mut hk0 := []f32{len: vn}
	mut hv0 := []f32{len: vn}
	mut hq1 := []f32{len: vn}
	mut hk1 := []f32{len: vn}
	mut hv1 := []f32{len: vn}
	mut hd0 := []f32{len: heads}
	mut hb0 := []f32{len: heads}
	mut hd1 := []f32{len: heads}
	mut hb1 := []f32{len: heads}
	for i := 0; i < sn; i++ {
		hm0[i] = rng.next_f32(-0.4, 0.4)
	}
	for i := 0; i < vn; i++ {
		hq0[i] = rng.next_f32(-0.3, 0.3)
		hk0[i] = rng.next_f32(-0.2, 0.2)
		hv0[i] = rng.next_f32(-0.5, 0.5)
		hq1[i] = rng.next_f32(-0.3, 0.3)
		hk1[i] = rng.next_f32(-0.2, 0.2)
		hv1[i] = rng.next_f32(-0.5, 0.5)
	}
	for h := 0; h < heads; h++ {
		hd0[h] = rng.next_f32(0.85, 0.99)
		hb0[h] = rng.next_f32(0.05, 0.35)
		hd1[h] = rng.next_f32(0.85, 0.99)
		hb1[h] = rng.next_f32(0.05, 0.35)
	}
	mut dm0 := []f64{len: sn}
	mut dm1 := []f64{len: sn}
	mut dm2 := []f64{len: sn}
	mut dq0 := []f64{len: vn}
	mut dk0 := []f64{len: vn}
	mut dv0 := []f64{len: vn}
	mut dq1 := []f64{len: vn}
	mut dk1 := []f64{len: vn}
	mut dv1 := []f64{len: vn}
	mut dd0 := []f64{len: heads}
	mut db0 := []f64{len: heads}
	mut dd1 := []f64{len: heads}
	mut db1 := []f64{len: heads}
	mut dy0 := []f64{len: vn}
	mut dy1 := []f64{len: vn}
	for i := 0; i < sn; i++ {
		dm0[i] = f64(hm0[i])
	}
	for i := 0; i < vn; i++ {
		dq0[i] = f64(hq0[i])
		dk0[i] = f64(hk0[i])
		dv0[i] = f64(hv0[i])
		dq1[i] = f64(hq1[i])
		dk1[i] = f64(hk1[i])
		dv1[i] = f64(hv1[i])
	}
	for h := 0; h < heads; h++ {
		dd0[h] = f64(hd0[h])
		db0[h] = f64(hb0[h])
		dd1[h] = f64(hd1[h])
		db1[h] = f64(hb1[h])
	}
	qsa_test_gdn_b1_oracle(dm0, mut dm1, dq0, dk0, dv0, dd0, db0, mut dy0, heads, dim)
	qsa_test_gdn_b1_oracle(dm1, mut dm2, dq1, dk1, dv1, dd1, db1, mut dy1, heads, dim)

	gm0 := malloc_device(u64(sn * 4)) or { panic(err) }
	gm1 := malloc_device(u64((sn + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	gm2 := malloc_device(u64((sn + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	gq0 := malloc_device(u64(vn * 4)) or { panic(err) }
	gk0 := malloc_device(u64(vn * 4)) or { panic(err) }
	gv0 := malloc_device(u64(vn * 4)) or { panic(err) }
	gq1 := malloc_device(u64(vn * 4)) or { panic(err) }
	gk1 := malloc_device(u64(vn * 4)) or { panic(err) }
	gv1 := malloc_device(u64(vn * 4)) or { panic(err) }
	gd0 := malloc_device(u64(heads * 4)) or { panic(err) }
	gb0 := malloc_device(u64(heads * 4)) or { panic(err) }
	gd1 := malloc_device(u64(heads * 4)) or { panic(err) }
	gb1 := malloc_device(u64(heads * 4)) or { panic(err) }
	gy0 := malloc_device(u64((vn + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	gy1 := malloc_device(u64((vn + 2 * qsa_test_can_f32) * 4)) or { panic(err) }
	defer {
		free_device(gm0)
		free_device(gm1)
		free_device(gm2)
		free_device(gq0)
		free_device(gk0)
		free_device(gv0)
		free_device(gq1)
		free_device(gk1)
		free_device(gv1)
		free_device(gd0)
		free_device(gb0)
		free_device(gd1)
		free_device(gb1)
		free_device(gy0)
		free_device(gy1)
	}
	ps := qsa_test_poison_f32(sn)
	pv := qsa_test_poison_f32(vn)
	assert memcpy_sync(gm0, hm0.data, u64(sn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gm1, ps.data, u64(ps.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gm2, ps.data, u64(ps.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gq0, hq0.data, u64(vn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gk0, hk0.data, u64(vn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gv0, hv0.data, u64(vn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gq1, hq1.data, u64(vn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gk1, hk1.data, u64(vn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gv1, hv1.data, u64(vn * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gd0, hd0.data, u64(heads * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gb0, hb0.data, u64(heads * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gd1, hd1.data, u64(heads * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gb1, hb1.data, u64(heads * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gy0, pv.data, u64(pv.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gy1, pv.data, u64(pv.len * 4), cuda_memcpy_host_to_device) == 0

	assert gdn_pingpong_b2_f32(unsafe { &f32(gm0) }, qsa_test_ptr_add_f32(gm1, qsa_test_can_f32),
		qsa_test_ptr_add_f32(gm2, qsa_test_can_f32), unsafe { &f32(gq0) }, unsafe { &f32(gk0) },
		unsafe { &f32(gv0) }, unsafe { &f32(gq1) }, unsafe { &f32(gk1) }, unsafe { &f32(gv1) },
		unsafe { &f32(gd0) }, unsafe { &f32(gb0) }, unsafe { &f32(gd1) }, unsafe { &f32(gb1) },
		qsa_test_ptr_add_f32(gy0, qsa_test_can_f32), qsa_test_ptr_add_f32(gy1, qsa_test_can_f32),
		i32(heads), 63, s) == es_err_invalid_arg
	assert gdn_pingpong_b2_f32(unsafe { &f32(gm0) }, qsa_test_ptr_add_f32(gm1, qsa_test_can_f32),
		qsa_test_ptr_add_f32(gm2, qsa_test_can_f32), unsafe { &f32(gq0) }, unsafe { &f32(gk0) },
		unsafe { &f32(gv0) }, unsafe { &f32(gq1) }, unsafe { &f32(gk1) }, unsafe { &f32(gv1) },
		unsafe { &f32(gd0) }, unsafe { &f32(gb0) }, unsafe { &f32(gd1) }, unsafe { &f32(gb1) },
		qsa_test_ptr_add_f32(gy0, qsa_test_can_f32), qsa_test_ptr_add_f32(gy1, qsa_test_can_f32),
		i32(heads), i32(dim), s) == es_ok
	assert stream_synchronize(s) == 0

	mut om1 := []f32{len: ps.len}
	mut om2 := []f32{len: ps.len}
	mut oy0 := []f32{len: pv.len}
	mut oy1 := []f32{len: pv.len}
	assert memcpy_sync(om1.data, gm1, u64(om1.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(om2.data, gm2, u64(om2.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(oy0.data, gy0, u64(oy0.len * 4), cuda_memcpy_device_to_host) == 0
	assert memcpy_sync(oy1.data, gy1, u64(oy1.len * 4), cuda_memcpy_device_to_host) == 0
	qsa_test_check_canaries_f32(om1, sn, 'gdn_m1')
	qsa_test_check_canaries_f32(om2, sn, 'gdn_m2')
	qsa_test_check_canaries_f32(oy0, vn, 'gdn_y0')
	qsa_test_check_canaries_f32(oy1, vn, 'gdn_y1')
	for i := 0; i < sn; i++ {
		assert qsa_test_finite(om1[qsa_test_can_f32 + i]) && qsa_test_finite(om2[qsa_test_can_f32 + i])
		assert math.abs(f64(om1[qsa_test_can_f32 + i]) - dm1[i]) < 1e-5
		assert math.abs(f64(om2[qsa_test_can_f32 + i]) - dm2[i]) < 1e-5
	}
	for i := 0; i < vn; i++ {
		assert qsa_test_finite(oy0[qsa_test_can_f32 + i]) && qsa_test_finite(oy1[qsa_test_can_f32 + i])
		assert math.abs(f64(oy0[qsa_test_can_f32 + i]) - dy0[i]) < 1e-5
		assert math.abs(f64(oy1[qsa_test_can_f32 + i]) - dy1[i]) < 1e-5
	}

	// Real GPU sabotage: flip beta0[0] sign and re-run.
	mut hb0_sab := hb0.clone()
	hb0_sab[0] = -hb0_sab[0]
	assert memcpy_sync(gb0, hb0_sab.data, u64(heads * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(gm2, ps.data, u64(ps.len * 4), cuda_memcpy_host_to_device) == 0
	assert gdn_pingpong_b2_f32(unsafe { &f32(gm0) }, qsa_test_ptr_add_f32(gm1, qsa_test_can_f32),
		qsa_test_ptr_add_f32(gm2, qsa_test_can_f32), unsafe { &f32(gq0) }, unsafe { &f32(gk0) },
		unsafe { &f32(gv0) }, unsafe { &f32(gq1) }, unsafe { &f32(gk1) }, unsafe { &f32(gv1) },
		unsafe { &f32(gd0) }, unsafe { &f32(gb0) }, unsafe { &f32(gd1) }, unsafe { &f32(gb1) },
		qsa_test_ptr_add_f32(gy0, qsa_test_can_f32), qsa_test_ptr_add_f32(gy1, qsa_test_can_f32),
		i32(heads), i32(dim), s) == es_ok
	assert stream_synchronize(s) == 0
	mut om2_sab := []f32{len: ps.len}
	assert memcpy_sync(om2_sab.data, gm2, u64(om2_sab.len * 4), cuda_memcpy_device_to_host) == 0
	mut max_sab := f64(0.0)
	for i := 0; i < sn; i++ {
		e := math.abs(f64(om2_sab[qsa_test_can_f32 + i]) - dm2[i])
		if e > max_sab {
			max_sab = e
		}
	}
	assert max_sab > 1e-2
}

fn test_common_dual_argmax_f32_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	vocab := 1025
	mut hl0 := []f32{len: vocab, init: f32(-10.0)}
	mut hl1 := []f32{len: vocab, init: f32(-20.0)}
	hl0[17] = -1.5
	hl0[999] = -1.5
	hl0[5] = f32(math.nan())
	hl1[300] = 4.25
	hl1[1023] = 4.25
	hl1[1024] = f32(math.nan())

	dl0 := malloc_device(u64(vocab * 4)) or { panic(err) }
	dl1 := malloc_device(u64(vocab * 4)) or { panic(err) }
	can_i32 := qsa_test_can_f32
	can_v := i32(0x5a5a5a5a)
	dpair := malloc_device(u64((2 + 2 * can_i32) * 4)) or { panic(err) }
	defer {
		free_device(dl0)
		free_device(dl1)
		free_device(dpair)
	}
	mut pair_poison := []i32{len: 2 + 2 * can_i32, init: i32(-999)}
	for c := 0; c < can_i32; c++ {
		pair_poison[c] = can_v
		pair_poison[can_i32 + 2 + c] = can_v
	}
	assert memcpy_sync(dl0, hl0.data, u64(vocab * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(dl1, hl1.data, u64(vocab * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(dpair, pair_poison.data, u64(pair_poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert common_dual_argmax_f32(unsafe { &f32(dl0) }, unsafe { &f32(dl1) }, 0,
		qsa_test_ptr_add_i32(dpair, can_i32), s) == es_err_invalid_arg
	assert common_dual_argmax_f32(unsafe { &f32(dl0) }, unsafe { &f32(dl1) }, i32(vocab),
		qsa_test_ptr_add_i32(dpair, can_i32), s) == es_ok
	assert stream_synchronize(s) == 0
	mut hpair := []i32{len: pair_poison.len}
	assert memcpy_sync(hpair.data, dpair, u64(hpair.len * 4), cuda_memcpy_device_to_host) == 0
	for c := 0; c < can_i32; c++ {
		assert hpair[c] == can_v && hpair[can_i32 + 2 + c] == can_v
	}
	assert hpair[can_i32] == 17 && hpair[can_i32 + 1] == 300

	// Real GPU sabotage: inject higher logits at [42, 777] and verify flip.
	hl0[42] = 99.0
	hl1[777] = 99.0
	assert memcpy_sync(dl0, hl0.data, u64(vocab * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(dl1, hl1.data, u64(vocab * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(dpair, pair_poison.data, u64(pair_poison.len * 4), cuda_memcpy_host_to_device) == 0
	assert common_dual_argmax_f32(unsafe { &f32(dl0) }, unsafe { &f32(dl1) }, i32(vocab),
		qsa_test_ptr_add_i32(dpair, can_i32), s) == es_ok
	assert stream_synchronize(s) == 0
	assert memcpy_sync(hpair.data, dpair, u64(hpair.len * 4), cuda_memcpy_device_to_host) == 0
	assert hpair[can_i32] == 42 && hpair[can_i32 + 1] == 777
}

fn test_kv_wavefront_mask_f32_gpu() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	s := stream_create_non_blocking()
	assert s != unsafe { nil }
	defer {
		stream_destroy(s)
	}
	blocks := 6
	dim := 4
	h_seed := [f32(1.0), 0.0, 0.0, 0.0]
	h_keys := [
		f32(1.0), 0.0, 0.0, 0.0,
		f32(0.7), 0.7, 0.0, 0.0,
		f32(0.5), 0.866, 0.0, 0.0,
		f32(0.0), 0.0, 0.0, 0.0,
		f32(math.nan()), 1.0, 0.0, 0.0,
		f32(math.inf(1)), 0.0, 0.0, 0.0,
	]
	expect := [u8(1), 1, 0, 0, 0, 0]
	d_seed := malloc_device(u64(dim * 4)) or { panic(err) }
	d_keys := malloc_device(u64(h_keys.len * 4)) or { panic(err) }
	d_mask := malloc_device(u64(blocks + 2 * qsa_test_can_bytes)) or { panic(err) }
	defer {
		free_device(d_seed)
		free_device(d_keys)
		free_device(d_mask)
	}
	mut poison := []u8{len: blocks + 2 * qsa_test_can_bytes, init: u8(0xa5)}
	for c := 0; c < qsa_test_can_bytes; c++ {
		poison[c] = qsa_test_can_byte
		poison[qsa_test_can_bytes + blocks + c] = qsa_test_can_byte
	}
	assert memcpy_sync(d_seed, h_seed.data, u64(dim * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_keys, h_keys.data, u64(h_keys.len * 4), cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(d_mask, poison.data, u64(poison.len), cuda_memcpy_host_to_device) == 0

	assert kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		qsa_test_ptr_add_u8(d_mask, qsa_test_can_bytes), i32(blocks), i32(dim), 1.5,
		s) == es_err_invalid_arg
	assert kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		qsa_test_ptr_add_u8(d_mask, qsa_test_can_bytes), i32(blocks), i32(dim), f32(math.nan()),
		s) == es_err_invalid_arg
	assert kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		qsa_test_ptr_add_u8(d_mask, qsa_test_can_bytes), i32(blocks), i32(dim), 0.65,
		s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_out := []u8{len: poison.len}
	assert memcpy_sync(h_out.data, d_mask, u64(h_out.len), cuda_memcpy_device_to_host) == 0
	for c := 0; c < qsa_test_can_bytes; c++ {
		assert h_out[c] == qsa_test_can_byte && h_out[qsa_test_can_bytes + blocks + c] == qsa_test_can_byte
	}
	for b := 0; b < blocks; b++ {
		assert h_out[qsa_test_can_bytes + b] == expect[b]
	}

	// Real GPU sabotage: lower coh_tau to 0.45 -> block 2 (sim=0.50) flips 0 -> 1.
	assert memcpy_sync(d_mask, poison.data, u64(poison.len), cuda_memcpy_host_to_device) == 0
	assert kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		qsa_test_ptr_add_u8(d_mask, qsa_test_can_bytes), i32(blocks), i32(dim), 0.45,
		s) == es_ok
	assert stream_synchronize(s) == 0
	mut h_sab := []u8{len: poison.len}
	assert memcpy_sync(h_sab.data, d_mask, u64(h_sab.len), cuda_memcpy_device_to_host) == 0
	assert h_sab[qsa_test_can_bytes + 2] == u8(1)
	assert h_sab[qsa_test_can_bytes + 3] == u8(0)
	assert h_sab[qsa_test_can_bytes + 4] == u8(0)
	assert h_sab[qsa_test_can_bytes + 5] == u8(0)
}
