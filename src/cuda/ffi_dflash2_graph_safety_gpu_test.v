// Scope: GPU FFI CUDA graph capture/replay safety test for DFlash2 split-K kernels.
// Targets: dflash2 split-K graph captured at bsz=1 surviving subsequent bsz=8 growth.
// Invariants: graph launch succeeds cleanly with no illegal memory access or workspace aliasing;
//             output D2H readback matches an independent CPU oracle (RMSNorm + half-split RoPE +
//             causal/bidirectional sliding softmax attention) for bsz=1/6/8 and replayed graph;
//             NaN-poisoned output buffers are fully overwritten; invalid arguments fail closed.
// Roofline: single ring_cap=2048 split-K launch family; O(bsz * block^2 * heads * head_dim) CPU oracle.
module cuda

import math

fn df12_bf16_to_f32(h u16) f32 {
	return math.f32_from_bits(u32(h) << 16)
}

fn df12_f32_to_bf16(v f32) u16 {
	u := math.f32_bits(v)
	if (u & 0x7f800000) == 0x7f800000 {
		if (u & 0x007fffff) != 0 {
			return u16((u >> 16) | 0x0040)
		}
		return u16(u >> 16)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn df12_finite(x f32) bool {
	u := math.f32_bits(x)
	return (u & 0x7f800000) != 0x7f800000
}

// Independent CPU oracle for es_dflash2_bidir_sliding_attn_bf16.
// Layout matches the launcher: q_in [bsz, block, num_q_heads, hd]; k/v_block [bsz, block, num_kv_heads, hd];
// k_ring/v_ring [slot, ring_cap, num_kv_heads, hd]; norm weights [hd]. The ring entries in this test
// are stored at positions idx (pos0=32, ctx_lens=32) and are already normalized+RoPE'd.
fn df12_norm_rope(src []u16, weight []u16, off int, t int, head_dim int, half int, rope_c []f32,
	rope_s []f32, rms_eps f32) []f32 {
	mut dst := []f32{len: head_dim}
	mut sq := f32(0.0)
	for d in 0 .. head_dim {
		v := df12_bf16_to_f32(src[off + d])
		dst[d] = v
		sq += v * v
	}
	rms_inv := f32(1.0 / math.sqrt(f64(sq / f32(head_dim) + rms_eps)))
	for d in 0 .. head_dim {
		dst[d] = dst[d] * rms_inv * df12_bf16_to_f32(weight[d])
	}
	for i in 0 .. half {
		x0 := dst[i]
		x1 := dst[i + half]
		c := rope_c[t * half + i]
		s := rope_s[t * half + i]
		dst[i] = x0 * c - x1 * s
		dst[i + half] = x1 * c + x0 * s
	}
	return dst
}

fn df12_oracle(bsz int, block_size int, num_q_heads int, num_kv_heads int, head_dim int, ctx_lens int,
	base_pos int, rope_theta f32, rms_eps f32, q []u16, kb []u16, vb []u16, qn []u16, kn []u16,
	kr []u16, vr []u16) []f32 {
	ring_ctx := ctx_lens
	mut out := []f32{len: bsz * block_size * num_q_heads * head_dim}
	gqa := num_q_heads / num_kv_heads
	scale := f32(1.0 / math.sqrt(f64(head_dim)))
	half := head_dim / 2
	mut rope_c := []f32{len: block_size * half}
	mut rope_s := []f32{len: block_size * half}
	for t in 0 .. block_size {
		pos := base_pos + t
		for i in 0 .. half {
			angle := f32(pos) * math.powf(rope_theta, f32(-2.0 * f32(i) / f32(head_dim)))
			rope_c[t * half + i] = f32(math.cos(f64(angle)))
			rope_s[t * half + i] = f32(math.sin(f64(angle)))
		}
	}
	row_elems := num_kv_heads * head_dim
	for b in 0 .. bsz {
		for qt in 0 .. block_size {
			for qh in 0 .. num_q_heads {
				kvh := qh / gqa
				qoff := ((b * block_size + qt) * num_q_heads + qh) * head_dim
				qv := df12_norm_rope(q, qn, qoff, qt, head_dim, half, rope_c, rope_s, rms_eps)
				mut kvecs := [][]f32{cap: ring_ctx + block_size}
				mut vvecs := [][]f32{cap: ring_ctx + block_size}
				for idx in 0 .. ring_ctx {
					roff := ((b * ring_ctx + idx) * row_elems) + kvh * head_dim
					mut kv := []f32{len: head_dim}
					mut vv := []f32{len: head_dim}
					for d in 0 .. head_dim {
						kv[d] = df12_bf16_to_f32(kr[roff + d])
						vv[d] = df12_bf16_to_f32(vr[roff + d])
					}
					kvecs << kv
					vvecs << vv
				}
				for kt in 0 .. block_size {
					ko := (b * block_size + kt) * row_elems + kvh * head_dim
					kv := df12_norm_rope(kb, kn, ko, kt, head_dim, half, rope_c, rope_s, rms_eps)
					mut vv := []f32{len: head_dim}
					for d in 0 .. head_dim {
						vv[d] = df12_bf16_to_f32(vb[ko + d])
					}
					kvecs << kv
					vvecs << vv
				}
				nk := kvecs.len
				mut m := f32(-1e30)
				mut l := f32(0.0)
				mut acc := []f32{len: head_dim}
				for j in 0 .. nk {
					mut dot := f32(0.0)
					for d in 0 .. head_dim {
						dot += qv[d] * kvecs[j][d]
					}
					score := dot * scale
					m_new := if score > m { score } else { m }
					alpha := if m <= -1e29 { f32(0.0) } else { f32(math.exp(f64(m - m_new))) }
					beta := f32(math.exp(f64(score - m_new)))
					l = l * alpha + beta
					m = m_new
					for d in 0 .. head_dim {
						acc[d] = acc[d] * alpha + beta * vvecs[j][d]
					}
				}
				inv_l := if l > 0 { f32(1.0) / l } else { f32(0.0) }
				for d in 0 .. head_dim {
					out[qoff + d] = acc[d] * inv_l
				}
			}
		}
	}
	return out
}

fn df12_assert_parity(got_u16 []u16, ref []f32, n int, label string) {
	assert got_u16.len >= n
	mut max_abs := 0.0
	mut err_sq := 0.0
	mut ref_sq := 0.0
	for i in 0 .. n {
		g := df12_bf16_to_f32(got_u16[i])
		assert df12_finite(g), '${label}: non-finite GPU output at ${i}: bits=0x${got_u16[i]:04x}'
		assert df12_finite(ref[i]), '${label}: non-finite oracle at ${i}'
		diff := f64(g) - f64(ref[i])
		ad := math.abs(diff)
		if ad > max_abs {
			max_abs = ad
		}
		err_sq += diff * diff
		ref_sq += f64(ref[i]) * f64(ref[i])
	}
	denom := if ref_sq > 1e-12 { math.sqrt(ref_sq) } else { 1.0 }
	rel_l2 := math.sqrt(err_sq) / denom
	assert max_abs < 0.03, '${label}: max_abs=${max_abs:.6f} >= 0.03'
	assert rel_l2 < 0.02, '${label}: rel_l2=${rel_l2:.6f} >= 0.02'
}

fn test_gpu_dflash2_splitk_graph_bsz1_survives_bsz8_growth() {
	assert is_cuda_enabled() && device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	stream := stream_create_non_blocking()
	assert stream != unsafe { nil }, 'stream_create_non_blocking returned nil'
	defer {
		stream_destroy(stream)
	}

	max_bsz := 8
	block_size := 8
	num_q_heads := 32
	num_kv_heads := 8
	head_dim := 128
	ring_cap := 2048
	rope_theta := f32(1000000.0)
	rms_eps := f32(1e-6)
	ctx_lens := 32
	base_pos := 32
	row_elems := num_kv_heads * head_dim

	rc_pre := dflash2_prealloc_splitk_scratch(max_bsz, block_size, num_q_heads, head_dim,
		ring_cap, stream)
	assert rc_pre == 0, 'dflash2_prealloc_splitk_scratch failed: rc=${rc_pre}'

	q_elems := max_bsz * block_size * num_q_heads * head_dim
	kv_elems := max_bsz * block_size * row_elems
	ring_ctx_elems := max_bsz * ctx_lens * row_elems
	q_bytes := u64(q_elems) * 2
	kv_block_bytes := u64(kv_elems) * 2
	kv_ring_bytes := u64(max_bsz * ring_cap * row_elems) * 2
	norm_bytes := u64(head_dim) * 2
	meta_bytes := u64(max_bsz) * 4

	d_q := malloc_device(q_bytes) or { assert false, '${err}'; return }
	d_kb := malloc_device(kv_block_bytes) or { assert false, '${err}'; return }
	d_vb := malloc_device(kv_block_bytes) or { assert false, '${err}'; return }
	d_kr := malloc_device(kv_ring_bytes) or { assert false, '${err}'; return }
	d_vr := malloc_device(kv_ring_bytes) or { assert false, '${err}'; return }
	d_qn := malloc_device(norm_bytes) or { assert false, '${err}'; return }
	d_kn := malloc_device(norm_bytes) or { assert false, '${err}'; return }
	d_out := malloc_device(q_bytes) or { assert false, '${err}'; return }
	d_slots := &i32(malloc_device(meta_bytes) or { assert false, '${err}'; return })
	d_ctx := &i32(malloc_device(meta_bytes) or { assert false, '${err}'; return })
	d_bpos := &i32(malloc_device(meta_bytes) or { assert false, '${err}'; return })
	defer {
		free_device(d_q)
		free_device(d_kb)
		free_device(d_vb)
		free_device(d_kr)
		free_device(d_vr)
		free_device(d_qn)
		free_device(d_kn)
		free_device(d_out)
		free_device(voidptr(d_slots))
		free_device(voidptr(d_ctx))
		free_device(voidptr(d_bpos))
	}

	// Deterministic non-zero inputs (no all-zero/degenerate tensors).
	mut h_q := []u16{len: q_elems}
	for i in 0 .. q_elems {
		v := f32(math.sin(f64(i) * 0.013 + 0.7)) * 0.6 + f32(math.cos(f64(i) * 0.0071)) * 0.25
		h_q[i] = df12_f32_to_bf16(v)
	}
	mut h_kb := []u16{len: kv_elems}
	mut h_vb := []u16{len: kv_elems}
	for i in 0 .. kv_elems {
		vk := f32(math.sin(f64(i) * 0.019 + 1.1)) * 0.7 + f32(math.cos(f64(i) * 0.011)) * 0.2
		vv := f32(math.cos(f64(i) * 0.017 + 0.3)) * 0.55 - f32(math.sin(f64(i) * 0.009)) * 0.3
		h_kb[i] = df12_f32_to_bf16(vk)
		h_vb[i] = df12_f32_to_bf16(vv)
	}
	mut h_qn := []u16{len: head_dim}
	mut h_kn := []u16{len: head_dim}
	for i in 0 .. head_dim {
		h_qn[i] = df12_f32_to_bf16(f32(0.8) + f32(math.sin(f64(i) * 0.11)) * 0.2)
		h_kn[i] = df12_f32_to_bf16(f32(0.9) + f32(math.cos(f64(i) * 0.07)) * 0.15)
	}
	mut h_kr := []u16{len: ring_ctx_elems}
	mut h_vr := []u16{len: ring_ctx_elems}
	for i in 0 .. ring_ctx_elems {
		vk := f32(math.sin(f64(i) * 0.023 + 2.0)) * 0.5 + f32(math.cos(f64(i) * 0.005)) * 0.25
		vv := f32(math.cos(f64(i) * 0.029 + 1.7)) * 0.45 + f32(math.sin(f64(i) * 0.003)) * 0.2
		h_kr[i] = df12_f32_to_bf16(vk)
		h_vr[i] = df12_f32_to_bf16(vv)
	}

	// Poison device buffers and upload inputs. Ring buffer is zeroed, then the 32 live
	// context rows per slot are uploaded at slot * ring_cap * row_elems.
	assert memset_async(d_kr, 0, kv_ring_bytes, stream) == 0
	assert memset_async(d_vr, 0, kv_ring_bytes, stream) == 0
	assert memcpy_async(d_q, h_q.data, q_bytes, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_kb, h_kb.data, kv_block_bytes, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_vb, h_vb.data, kv_block_bytes, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_qn, h_qn.data, norm_bytes, cuda_memcpy_host_to_device, stream) == 0
	assert memcpy_async(d_kn, h_kn.data, norm_bytes, cuda_memcpy_host_to_device, stream) == 0
	slot_ctx_bytes := u64(ctx_lens * row_elems) * 2
	ring_slot_stride := u64(ring_cap * row_elems) * 2
	for slot in 0 .. max_bsz {
		src_off := slot * ctx_lens * row_elems
		mut hk_slot := []u16{len: ctx_lens * row_elems}
		mut hv_slot := []u16{len: ctx_lens * row_elems}
		for i in 0 .. ctx_lens * row_elems {
			hk_slot[i] = h_kr[src_off + i]
			hv_slot[i] = h_vr[src_off + i]
		}
		dk_ptr := unsafe { voidptr(u64(d_kr) + u64(slot) * ring_slot_stride) }
		dv_ptr := unsafe { voidptr(u64(d_vr) + u64(slot) * ring_slot_stride) }
		assert memcpy_async(dk_ptr, hk_slot.data, slot_ctx_bytes, cuda_memcpy_host_to_device, stream) == 0
		assert memcpy_async(dv_ptr, hv_slot.data, slot_ctx_bytes, cuda_memcpy_host_to_device, stream) == 0
	}
	mut h_slots := [i32(0), 1, 2, 3, 4, 5, 6, 7]
	mut h_ctx := [i32(32), 32, 32, 32, 32, 32, 32, 32]
	mut h_bpos := [i32(32), 32, 32, 32, 32, 32, 32, 32]
	assert memcpy_sync(voidptr(d_slots), h_slots.data, meta_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_ctx), h_ctx.data, meta_bytes, cuda_memcpy_host_to_device) == 0
	assert memcpy_sync(voidptr(d_bpos), h_bpos.data, meta_bytes, cuda_memcpy_host_to_device) == 0
	assert stream_synchronize(stream) == 0

	// Compute independent oracles for bsz=1 and bsz=8.
	oracle1 := df12_oracle(1, block_size, num_q_heads, num_kv_heads, head_dim, ctx_lens, base_pos,
		rope_theta, rms_eps, h_q, h_kb, h_vb, h_qn, h_kn, h_kr, h_vr)
	oracle8 := df12_oracle(8, block_size, num_q_heads, num_kv_heads, head_dim, ctx_lens, base_pos,
		rope_theta, rms_eps, h_q, h_kb, h_vb, h_qn, h_kn, h_kr, h_vr)
	n1 := block_size * num_q_heads * head_dim

	// NaN poison for output buffer: bf16 0x7fc0 is NaN.
	mut h_poison := []u16{len: q_elems, init: u16(0x7fc0)}
	assert memcpy_sync(d_out, h_poison.data, q_bytes, cuda_memcpy_host_to_device) == 0

	// 1. Warmup bsz=1 eager + D2H parity check.
	rc_w := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_w == 0, 'bsz=1 warmup failed: rc=${rc_w}'
	assert stream_synchronize(stream) == 0
	mut h_out := []u16{len: q_elems}
	assert memcpy_sync(h_out.data, d_out, q_bytes, cuda_memcpy_device_to_host) == 0
	df12_assert_parity(h_out[..n1], oracle1, n1, 'bsz1_eager')
	// Poisoned tail (lanes 1..7) must remain untouched for bsz=1.
	assert h_out[n1] == u16(0x7fc0), 'bsz=1 kernel overran into lane 1 output'

	// 2. Capture bsz=1 CUDA graph.
	assert stream_begin_capture(stream) == 0
	rc_cap := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_cap == 0, 'bsz=1 capture launch failed: rc=${rc_cap}'
	mut gr := Graph(unsafe { nil })
	mut ex := GraphExec(unsafe { nil })
	assert stream_end_capture_and_instantiate(stream, &gr, &ex) == 0
	assert gr != unsafe { nil } && ex != unsafe { nil }
	defer {
		graph_destroy_pair(gr, ex)
	}

	// 3. Run bsz=6 and bsz=8 eager (previously freed the bsz=1 split-K scratch buffer).
	for bsz in [6, 8] {
		assert memcpy_sync(d_out, h_poison.data, q_bytes, cuda_memcpy_host_to_device) == 0
		rc_b := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
			d_ctx, d_bpos, d_out, bsz, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
			rope_theta, rms_eps, stream)
		assert rc_b == 0, 'bsz=${bsz} eager launch failed: rc=${rc_b}'
		rc_s := stream_synchronize(stream)
		assert rc_s == 0, 'bsz=${bsz} stream_synchronize failed: rc=${rc_s}'
		assert memcpy_sync(h_out.data, d_out, q_bytes, cuda_memcpy_device_to_host) == 0
		nb := bsz * n1
		for i in 0 .. nb {
			assert h_out[i] != u16(0x7fc0), 'bsz=${bsz}: output still NaN poison at ${i}'
		}
		if bsz == 8 {
			df12_assert_parity(h_out[..nb], oracle8, nb, 'bsz8_eager')
		} else {
			// bsz=6 must match the first 6 lanes of the bsz=8 oracle.
			mut oracle6 := []f32{len: nb}
			for i in 0 .. nb {
				oracle6[i] = oracle8[i]
			}
			df12_assert_parity(h_out[..nb], oracle6, nb, 'bsz6_eager')
		}
	}

	// 4. Replay captured bsz=1 graph after bsz=8 grew/reallocated scratch. Poison the
	//    entire output buffer with NaN first; replay must overwrite lane 0 with oracle output.
	assert memcpy_sync(d_out, h_poison.data, q_bytes, cuda_memcpy_host_to_device) == 0
	rc_gl := graph_launch(ex, stream)
	assert rc_gl == 0, 'bsz=1 graph_launch failed: rc=${rc_gl}'
	rc_sync := stream_synchronize(stream)
	assert rc_sync == 0, 'bsz=1 graph replay stream_synchronize failed (UAF IMA): rc=${rc_sync}'
	assert memcpy_sync(h_out.data, d_out, q_bytes, cuda_memcpy_device_to_host) == 0
	df12_assert_parity(h_out[..n1], oracle1, n1, 'bsz1_graph_replay')
	for i in n1 .. q_elems {
		assert h_out[i] == u16(0x7fc0), 'graph replay wrote past bsz=1 output at ${i}'
	}

	// 5. Negative/fail-closed argument validation (CUDA invalid-value is non-zero).
	rc_zero := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 0, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_zero != 0, 'bsz=0 must fail closed, got rc=0'
	rc_theta := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		f32(0.0), rms_eps, stream)
	assert rc_theta != 0, 'rope_theta=0 must fail closed, got rc=0'
	rc_nil := dflash2_bidir_sliding_attn_bf16(unsafe { nil }, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn,
		d_slots, d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_nil != 0, 'nil q_in must fail closed, got rc=0'
	rc_mismatch := dflash2_bidir_sliding_attn_bf16(d_q, d_kb, d_vb, d_kr, d_vr, d_qn, d_kn, d_slots,
		d_ctx, d_bpos, d_out, 1, block_size, num_q_heads, num_kv_heads + 1, head_dim, ring_cap,
		rope_theta, rms_eps, stream)
	assert rc_mismatch != 0, 'non-divisible head ratio must fail closed, got rc=0'
}
