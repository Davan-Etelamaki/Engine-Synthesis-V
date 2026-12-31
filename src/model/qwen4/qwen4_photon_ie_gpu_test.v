module qwen4

// Scope: Qwen4 PHOTON inclusion-exclusion per-layer buffer lifecycle, aliasing guards, and GPU parity.
// Targets: ensure_photon_fine_ring, clear_photon_fine_rings,
//   ensure_photon_lse_total, ensure_photon_log_m_eff, malloc_device_reclaim,
//   photon_tail_append_f16, photon_lse_compress_f16, photon_lse_hier_attn_f16,
//   photon_inclusion_exclusion_sub_f16, Qwen4Arenas.close.
// Invariants: lse_total, log_m_eff, fine ring, and pillar_ema_scores occupy disjoint allocations;
//   per-layer fine rings do not bleed; wrapped circular fine rings match exact FP64 oracle;
//   growth preserves valid prefix chunks without promoting unpopulated tail; zero OOB/NaN.

import cuda
import loader.manifest
import math
import model.qwen4.runtime as q4rt

const photon_ie_nan_f16 = u16(0x7fc0)
const photon_ie_nan_f32_bits = u32(0x7fc00000)
const photon_ie_canary_f16 = u16(0x52a5)
const photon_ie_canary_f32_bits = u32(0x4d5a3c91)

fn pie_f32_to_f16(x f32) u16 {
	bits := math.f32_bits(x)
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	h_mant := (mant + 0x00001000) >> 13
	if h_mant >= 0x0400 {
		if exp + 1 >= 31 {
			return sign | u16(0x7c00)
		}
		return sign | (u16(exp + 1) << 10)
	}
	return sign | (u16(exp) << 10) | u16(h_mant)
}

fn pie_f16_to_f64(h u16) f64 {
	sign := if (h & 0x8000) != 0 { -1.0 } else { 1.0 }
	exp := int((h >> 10) & 0x1f)
	mant := int(h & 0x03ff)
	if exp == 0 {
		if mant == 0 {
			return 0.0
		}
		return sign * math.ldexp(f64(mant), -24)
	}
	if exp == 31 {
		if mant == 0 {
			return sign * math.inf(1)
		}
		return math.nan()
	}
	return sign * math.ldexp(f64(1024 + mant), exp - 25)
}

// Overflow-safe interval disjointness check mirroring qwen4_layers.v.
fn pie_disjoint_ranges(a_ptr voidptr, a_cap u64, b_ptr voidptr, b_cap u64) bool {
	if a_ptr == unsafe { nil } || b_ptr == unsafe { nil } || a_cap == 0 || b_cap == 0 {
		return false
	}
	a := u64(a_ptr)
	b := u64(b_ptr)
	return (a < b && b - a >= a_cap) || (b < a && a - b >= b_cap)
}

fn pie_cpu_attn_oracle_head(q []f64, k_coarse []f64, v_coarse []f64, log_m_eff []f64, coarse_start int, coarse_end int, k_fine []f64, v_fine []f64, fine_start int, fine_len int, qh int, num_q_heads int, num_kv_heads int, head_dim int, sm_scale f64) ([]f64, f64) {
	gqa := num_q_heads / num_kv_heads
	kvh := qh / gqa
	q_off := qh * head_dim
	kv_stride := num_kv_heads * head_dim
	kvh_off := kvh * head_dim
	mut m := -1e300
	mut scores_c := []f64{len: coarse_end - coarse_start}
	for t := coarse_start; t < coarse_end; t++ {
		mut dot := 0.0
		tok_off := t * kv_stride + kvh_off
		for d := 0; d < head_dim; d++ {
			dot += q[q_off + d] * k_coarse[tok_off + d]
		}
		s := dot * sm_scale + log_m_eff[t * num_kv_heads + kvh]
		scores_c[t - coarse_start] = s
		if s > m {
			m = s
		}
	}
	mut scores_f := []f64{len: fine_len}
	for t := 0; t < fine_len; t++ {
		mut dot := 0.0
		tok_off := (fine_start + t) * kv_stride + kvh_off
		for d := 0; d < head_dim; d++ {
			dot += q[q_off + d] * k_fine[tok_off + d]
		}
		s := dot * sm_scale
		scores_f[t] = s
		if s > m {
			m = s
		}
	}
	mut z := 0.0
	mut out := []f64{len: head_dim, init: 0.0}
	for t := coarse_start; t < coarse_end; t++ {
		w := math.exp(scores_c[t - coarse_start] - m)
		z += w
		tok_off := t * kv_stride + kvh_off
		for d := 0; d < head_dim; d++ {
			out[d] += w * v_coarse[tok_off + d]
		}
	}
	for t := 0; t < fine_len; t++ {
		w := math.exp(scores_f[t] - m)
		z += w
		tok_off := (fine_start + t) * kv_stride + kvh_off
		for d := 0; d < head_dim; d++ {
			out[d] += w * v_fine[tok_off + d]
		}
	}
	for d := 0; d < head_dim; d++ {
		out[d] /= z
	}
	return out, m + math.log(z)
}

fn pie_cpu_lse_compress_oracle(k_fine []f64, v_fine []f64, num_chunks int, chunk_size int, num_kv_heads int, head_dim int, sm_scale f64) ([]f64, []f64, []f64) {
	kv_stride := num_kv_heads * head_dim
	mut kc := []f64{len: num_chunks * kv_stride, init: 0.0}
	mut vc := []f64{len: num_chunks * kv_stride, init: 0.0}
	mut lme := []f64{len: num_chunks * num_kv_heads, init: 0.0}
	for c := 0; c < num_chunks; c++ {
		for kvh := 0; kvh < num_kv_heads; kvh++ {
			kvh_off := kvh * head_dim
			mut scores := []f64{len: chunk_size}
			mut m := -1e300
			for t := 0; t < chunk_size; t++ {
				tok_off := (c * chunk_size + t) * kv_stride + kvh_off
				mut sq := 0.0
				for d := 0; d < head_dim; d++ {
					kf := k_fine[tok_off + d]
					sq += kf * kf
				}
				s := math.sqrt(sq) * sm_scale
				scores[t] = s
				if s > m {
					m = s
				}
			}
			mut z := 0.0
			for t := 0; t < chunk_size; t++ {
				z += math.exp(scores[t] - m)
			}
			mut h := 0.0
			out_off := c * kv_stride + kvh_off
			for t := 0; t < chunk_size; t++ {
				p := math.exp(scores[t] - m) / z
				if p > 1e-30 {
					h += -p * math.log(p)
				}
				tok_off := (c * chunk_size + t) * kv_stride + kvh_off
				for d := 0; d < head_dim; d++ {
					kc[out_off + d] += p * k_fine[tok_off + d]
					vc[out_off + d] += p * v_fine[tok_off + d]
				}
			}
			max_h := math.log(f64(chunk_size))
			lme[c * num_kv_heads + kvh] = math.min(math.max(h, 0.0), max_h)
		}
	}
	return kc, vc, lme
}

fn test_qwen4_photon_ie_distinct_buffers_growth_reclaim_and_close_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	// Overflow-safe disjointness rejects zero caps and wrap-around near max_u64.
	hi_a := unsafe { voidptr((~u64(0)) - u64(16)) }
	hi_b := unsafe { voidptr((~u64(0)) - u64(8)) }
	assert !pie_disjoint_ranges(hi_a, 32, hi_b, 32)
	assert !pie_disjoint_ranges(hi_a, 0, hi_b, 32)
	assert pie_disjoint_ranges(unsafe { voidptr(u64(0x1000)) }, 64, unsafe { voidptr(u64(0x1040)) }, 64)

	mut a := &q4rt.Qwen4Arenas{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				hidden_size: 256
			}
		}
		streams:  cuda.new_stream_pair()
	}
	a.cfg.page_size = 256
	a.cfg.max_seq_len = 2048
	a.kv_bufs.kv_num_layers = 2

	// Invalid / zero args fail closed across all three Photon allocators.
	assert !a.ensure_photon_lse_total(0, 1, 8)
	assert !a.ensure_photon_lse_total(2, 0, 8)
	assert !a.ensure_photon_log_m_eff(2, 4, 2, 5)
	assert !a.ensure_photon_fine_ring(0, 2, 64)
	assert !a.ensure_photon_fine_ring(32, 0, 64)

	assert a.ensure_photon_lse_total(2, 1, 8)
	assert a.ensure_photon_log_m_eff(2, 4, 2, 0)
	assert a.ensure_photon_fine_ring(32, 2, 64)
	assert a.ensure_pillar_buffers(8)

	// Distinct, non-overlapping device allocations across all four buffers.
	lse_ptr := voidptr(a.kv_bufs.photon_lse_total)
	lme_ptr := voidptr(a.kv_bufs.photon_log_m_eff)
	fine_ptr := a.kv_bufs.photon_fine_k_ring
	pil_ptr := voidptr(a.kv_bufs.pillar_ema_scores)
	assert pie_disjoint_ranges(lse_ptr, a.kv_bufs.photon_lse_cap, lme_ptr, a.kv_bufs.photon_log_m_eff_cap)
	assert pie_disjoint_ranges(lse_ptr, a.kv_bufs.photon_lse_cap, fine_ptr, a.kv_bufs.photon_fine_cap)
	assert pie_disjoint_ranges(lse_ptr, a.kv_bufs.photon_lse_cap, pil_ptr, u64(a.kv_bufs.pillar_cap_pages) * 4)
	assert pie_disjoint_ranges(lme_ptr, a.kv_bufs.photon_log_m_eff_cap, pil_ptr, u64(a.kv_bufs.pillar_cap_pages) * 4)
	assert a.kv_bufs.photon_lse_layer_stride >= u64(8 * 4)
	assert a.kv_bufs.photon_fine_layer_stride >= u64(32 * 2 * 64 * 2)
	assert a.kv_bufs.photon_fine_cap == a.kv_bufs.photon_fine_layer_stride * 4
	assert a.kv_bufs.photon_log_m_eff_stride == u64(4 * 2 * 4)
	assert a.kv_bufs.photon_log_m_eff_valid_chunks == [0, 0]

	// Per-layer LSE growth: rows=1, nq=8 (32B -> 256B/layer) -> rows=1, nq=128 (512B/layer).
	old_lse_stride := a.kv_bufs.photon_lse_layer_stride
	assert a.ensure_photon_lse_total(2, 1, 128)
	assert a.kv_bufs.photon_lse_layer_stride > old_lse_stride
	assert a.kv_bufs.photon_lse_cap == a.kv_bufs.photon_lse_layer_stride * 2
	assert pie_disjoint_ranges(voidptr(a.kv_bufs.photon_lse_total), a.kv_bufs.photon_lse_cap, lme_ptr, a.kv_bufs.photon_log_m_eff_cap)

	// Per-layer valid_chunks preservation: layer 0 has 3 valid chunks, layer 1 has 1 valid chunk.
	// Growing with preserve_chunks=2 must yield [2, 1] and keep unpopulated tail zeroed.
	mut h_init := []f32{len: 2 * 4 * 2}
	for i := 0; i < h_init.len; i++ {
		h_init[i] = f32(i + 1) * f32(0.125)
	}
	assert a.streams.dma_h2d_sync(lme_ptr, h_init.data, u64(h_init.len * 4)) == 0
	a.kv_bufs.photon_log_m_eff_valid_chunks[0] = 3
	a.kv_bufs.photon_log_m_eff_valid_chunks[1] = 1
	assert a.ensure_photon_log_m_eff(2, 32, 2, 2)
	assert a.kv_bufs.photon_log_m_eff_stride == u64(32 * 2 * 4)
	assert a.kv_bufs.photon_log_m_eff_valid_chunks == [2, 1]
	mut h_grown := []f32{len: 2 * 32 * 2, init: f32(-99.0)}
	assert a.streams.dma_d2h_sync(h_grown.data, voidptr(a.kv_bufs.photon_log_m_eff), u64(h_grown.len * 4)) == 0
	for li := 0; li < 2; li++ {
		keep_e := a.kv_bufs.photon_log_m_eff_valid_chunks[li] * 2
		for e := 0; e < keep_e; e++ {
			want := h_init[li * 8 + e]
			got := h_grown[li * 64 + e]
			assert math.abs(got - want) <= f32(1e-6), 'prefix mismatch l=${li} e=${e}: got=${got} want=${want}'
		}
		for e := keep_e; e < 64; e++ {
			assert h_grown[li * 64 + e] == f32(0.0), 'tail not zeroed l=${li} e=${e}'
		}
	}

	// Owner-slot clamp and clear update photon_log_m_eff_valid_chunks.
	a.kv_bufs.photon_owner_slot = 0
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: a
	}
	sb.set_photon_coarse_len(0, 1)
	assert a.kv_bufs.photon_log_m_eff_valid_chunks == [1, 1]
	sb.set_photon_coarse_len(0, 0)
	assert a.kv_bufs.photon_log_m_eff_valid_chunks == [0, 0]

	// Per-layer fine ring isolation + clear_photon_fine_rings().
	elem_per_tok := 2 * 64
	mut h_l0 := []u16{len: elem_per_tok, init: u16(0x3c00)} // 1.0
	mut h_l1 := []u16{len: elem_per_tok, init: u16(0xc000)} // -2.0
	d_ksrc := cuda.malloc_device(u64(elem_per_tok * 2)) or { panic(err) }
	d_vsrc := cuda.malloc_device(u64(elem_per_tok * 2)) or { panic(err) }
	d_pos := cuda.malloc_device(4) or { panic(err) }
	defer {
		cuda.free_device(d_ksrc)
		cuda.free_device(d_vsrc)
		cuda.free_device(d_pos)
	}
	h_pos := [i32(5)]
	assert a.streams.dma_h2d_sync(d_pos, h_pos.data, 4) == 0
	assert a.streams.dma_h2d_sync(d_ksrc, h_l0.data, u64(elem_per_tok * 2)) == 0
	assert a.streams.dma_h2d_sync(d_vsrc, h_l0.data, u64(elem_per_tok * 2)) == 0
	lk0 := a.kv_bufs.photon_fine_k_ring
	lv0 := a.kv_bufs.photon_fine_v_ring
	lk1 := unsafe { voidptr(u64(lk0) + a.kv_bufs.photon_fine_layer_stride) }
	lv1 := unsafe { voidptr(u64(lv0) + a.kv_bufs.photon_fine_layer_stride) }
	assert cuda.photon_tail_append_f16(d_ksrc, d_vsrc, lk0, lv0, unsafe { &i32(d_pos) }, 1, 32, 2, 64, a.streams.compute) == cuda.es_ok
	assert a.streams.dma_h2d_sync(d_ksrc, h_l1.data, u64(elem_per_tok * 2)) == 0
	assert a.streams.dma_h2d_sync(d_vsrc, h_l1.data, u64(elem_per_tok * 2)) == 0
	assert cuda.photon_tail_append_f16(d_ksrc, d_vsrc, lk1, lv1, unsafe { &i32(d_pos) }, 1, 32, 2, 64, a.streams.compute) == cuda.es_ok
	assert cuda.stream_synchronize(a.streams.compute) == 0
	mut h_r0 := []u16{len: elem_per_tok}
	mut h_r1 := []u16{len: elem_per_tok}
	off_tok5 := u64(5 * elem_per_tok * 2)
	assert a.streams.dma_d2h_sync(h_r0.data, unsafe { voidptr(u64(lk0) + off_tok5) }, u64(elem_per_tok * 2)) == 0
	assert a.streams.dma_d2h_sync(h_r1.data, unsafe { voidptr(u64(lk1) + off_tok5) }, u64(elem_per_tok * 2)) == 0
	for i := 0; i < elem_per_tok; i++ {
		assert h_r0[i] == u16(0x3c00), 'layer 0 fine ring corrupted at ${i}'
		assert h_r1[i] == u16(0xc000), 'layer 1 fine ring corrupted at ${i}'
	}
	a.clear_photon_fine_rings()
	assert cuda.stream_synchronize(a.streams.compute) == 0
	assert a.streams.dma_d2h_sync(h_r0.data, unsafe { voidptr(u64(lk0) + off_tok5) }, u64(elem_per_tok * 2)) == 0
	assert a.streams.dma_d2h_sync(h_r1.data, unsafe { voidptr(u64(lk1) + off_tok5) }, u64(elem_per_tok * 2)) == 0
	for i := 0; i < elem_per_tok; i++ {
		assert h_r0[i] == 0 && h_r1[i] == 0, 'clear_photon_fine_rings left stale data at ${i}'
	}

	// Grow reject when preserve_chunks > 0 on a fresh empty arena (no shared live stream handles).
	mut empty_a := &q4rt.Qwen4Arenas{
		streams: cuda.StreamPair{}
	}
	assert !empty_a.ensure_photon_log_m_eff(2, 8, 2, 1)

	// malloc_device_reclaim clears all Photon buffers on OOM without leaving dangling pointers.
	a.kv_bufs.photon_coarse_len[0] = 4
	if _ := a.malloc_device_reclaim(u64(1) << 50) {
		assert false, 'impossible 1 PiB allocation must fail'
	}
	assert a.kv_bufs.photon_fine_k_ring == unsafe { nil }
	assert a.kv_bufs.photon_fine_v_ring == unsafe { nil }
	assert a.kv_bufs.photon_fine_cap == 0
	assert a.kv_bufs.photon_fine_layer_stride == 0
	assert a.kv_bufs.photon_tail_cap == 0
	assert a.kv_bufs.photon_lse_total == unsafe { nil }
	assert a.kv_bufs.photon_lse_cap == 0
	assert a.kv_bufs.photon_lse_layer_stride == 0
	assert a.kv_bufs.photon_log_m_eff == unsafe { nil }
	assert a.kv_bufs.photon_log_m_eff_cap == 0
	assert a.kv_bufs.photon_log_m_eff_stride == 0
	assert a.kv_bufs.photon_log_m_eff_valid_chunks.len == 0
	assert a.kv_bufs.photon_coarse_len[0] == 0

	// Re-allocate and verify close() frees all owned Photon buffers cleanly.
	assert a.ensure_photon_lse_total(2, 1, 8)
	assert a.ensure_photon_log_m_eff(2, 4, 2, 0)
	assert a.ensure_photon_fine_ring(32, 2, 64)
	a.close()
	assert a.kv_bufs.photon_lse_total == unsafe { nil }
	assert a.kv_bufs.photon_lse_cap == 0
	assert a.kv_bufs.photon_lse_layer_stride == 0
	assert a.kv_bufs.photon_log_m_eff == unsafe { nil }
	assert a.kv_bufs.photon_log_m_eff_cap == 0
	assert a.kv_bufs.photon_log_m_eff_stride == 0
	assert a.kv_bufs.photon_log_m_eff_valid_chunks.len == 0
	assert a.kv_bufs.photon_fine_k_ring == unsafe { nil }
	assert a.kv_bufs.photon_fine_cap == 0
	assert a.kv_bufs.photon_fine_layer_stride == 0
	assert a.kv_bufs.pillar_ema_scores == unsafe { nil }
}

fn test_qwen4_photon_ie_wrapped_ring_parity_and_pillar_isolation_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 1
	num_chunks := 5
	chunk_size := 16
	overlap_chunks := 2
	total_toks := num_chunks * chunk_size // 80 > tail_cap=32 to force circular wrap!
	fine_len := overlap_chunks * chunk_size // 32
	tail_cap := fine_len
	nq := 4
	nkv := 2
	hd := 64
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))
	canary_n := 8

	mut h_q16 := []u16{len: rows * nq * hd}
	mut h_q64 := []f64{len: rows * nq * hd}
	for i := 0; i < h_q16.len; i++ {
		val := f32(math.sin(f64(i) * 0.13 + 0.4) * 0.6 + math.cos(f64(i) * 0.07) * 0.25)
		h_q16[i] = pie_f32_to_f16(val)
		h_q64[i] = pie_f16_to_f64(h_q16[i])
	}
	kv_elems := total_toks * nkv * hd
	mut h_k16 := []u16{len: kv_elems}
	mut h_v16 := []u16{len: kv_elems}
	mut h_k64 := []f64{len: kv_elems}
	mut h_v64 := []f64{len: kv_elems}
	mut h_pos := []i32{len: total_toks}
	for t := 0; t < total_toks; t++ {
		h_pos[t] = i32(t)
		for h := 0; h < nkv; h++ {
			for d := 0; d < hd; d++ {
				idx := (t * nkv + h) * hd + d
				amp := 0.3 + 0.25 * f64((t % chunk_size) == 3 || (t % chunk_size) == 9) + 0.1 * f64(h)
				kv := f32(amp * math.sin(f64(idx) * 0.051 + f64(t) * 0.19))
				vv := f32(0.5 * math.cos(f64(idx) * 0.043 - f64(t) * 0.11) + 0.2 * math.sin(f64(h + 1) * f64(d) * 0.17))
				h_k16[idx] = pie_f32_to_f16(kv)
				h_v16[idx] = pie_f32_to_f16(vv)
				h_k64[idx] = pie_f16_to_f64(h_k16[idx])
				h_v64[idx] = pie_f16_to_f64(h_v16[idx])
			}
		}
	}
	// Fine start = 80 - 32 = 48 (wrapped ring holds {64..79} at slots 0..15 and {48..63} at slots 16..31).
	fine_start := total_toks - fine_len
	coarse_elems := num_chunks * nkv * hd
	fine_elems := fine_len * nkv * hd
	lme_elems := num_chunks * nkv
	lse_elems := rows * nq
	out_elems := rows * nq * hd
	pillar_elems := 16

	d_q := cuda.malloc_device(u64(out_elems * 2)) or { panic(err) }
	d_kall := cuda.malloc_device(u64(kv_elems * 2)) or { panic(err) }
	d_vall := cuda.malloc_device(u64(kv_elems * 2)) or { panic(err) }
	d_pos := cuda.malloc_device(u64(total_toks * 4)) or { panic(err) }
	d_kf := cuda.malloc_device(u64(fine_elems * 2)) or { panic(err) }
	d_vf := cuda.malloc_device(u64(fine_elems * 2)) or { panic(err) }
	d_kc := cuda.malloc_device(u64((coarse_elems + canary_n) * 2)) or { panic(err) }
	d_vc := cuda.malloc_device(u64((coarse_elems + canary_n) * 2)) or { panic(err) }
	d_lme := cuda.malloc_device(u64((lme_elems + canary_n) * 4)) or { panic(err) }
	d_out := cuda.malloc_device(u64((out_elems + canary_n) * 2)) or { panic(err) }
	d_lse := cuda.malloc_device(u64((lse_elems + canary_n) * 4)) or { panic(err) }
	d_pillar := cuda.malloc_device(u64(pillar_elems * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_q)
		cuda.free_device(d_kall)
		cuda.free_device(d_vall)
		cuda.free_device(d_pos)
		cuda.free_device(d_kf)
		cuda.free_device(d_vf)
		cuda.free_device(d_kc)
		cuda.free_device(d_vc)
		cuda.free_device(d_lme)
		cuda.free_device(d_out)
		cuda.free_device(d_lse)
		cuda.free_device(d_pillar)
	}
	assert pie_disjoint_ranges(d_lse, u64((lse_elems + canary_n) * 4), d_lme, u64((lme_elems + canary_n) * 4))
	assert pie_disjoint_ranges(d_lse, u64((lse_elems + canary_n) * 4), d_pillar, u64(pillar_elems * 4))
	assert pie_disjoint_ranges(d_lme, u64((lme_elems + canary_n) * 4), d_pillar, u64(pillar_elems * 4))

	mut h_kc_init := []u16{len: coarse_elems + canary_n, init: photon_ie_nan_f16}
	mut h_vc_init := []u16{len: coarse_elems + canary_n, init: photon_ie_nan_f16}
	mut h_out_init := []u16{len: out_elems + canary_n, init: photon_ie_nan_f16}
	mut h_lme_init := []u32{len: lme_elems + canary_n, init: photon_ie_nan_f32_bits}
	mut h_lse_init := []u32{len: lse_elems + canary_n, init: photon_ie_nan_f32_bits}
	for i := 0; i < canary_n; i++ {
		h_kc_init[coarse_elems + i] = photon_ie_canary_f16
		h_vc_init[coarse_elems + i] = photon_ie_canary_f16
		h_out_init[out_elems + i] = photon_ie_canary_f16
		h_lme_init[lme_elems + i] = photon_ie_canary_f32_bits
		h_lse_init[lse_elems + i] = photon_ie_canary_f32_bits
	}
	mut h_pillar_sentinel := []u32{len: pillar_elems}
	for i := 0; i < pillar_elems; i++ {
		h_pillar_sentinel[i] = math.f32_bits(f32(i + 1) * f32(0.375))
	}

	assert sp.dma_h2d_sync(d_q, h_q16.data, u64(h_q16.len * 2)) == 0
	assert sp.dma_h2d_sync(d_kall, h_k16.data, u64(h_k16.len * 2)) == 0
	assert sp.dma_h2d_sync(d_vall, h_v16.data, u64(h_v16.len * 2)) == 0
	assert sp.dma_h2d_sync(d_pos, h_pos.data, u64(h_pos.len * 4)) == 0
	assert sp.dma_h2d_sync(d_kc, h_kc_init.data, u64(h_kc_init.len * 2)) == 0
	assert sp.dma_h2d_sync(d_vc, h_vc_init.data, u64(h_vc_init.len * 2)) == 0
	assert sp.dma_h2d_sync(d_lme, h_lme_init.data, u64(h_lme_init.len * 4)) == 0
	assert sp.dma_h2d_sync(d_out, h_out_init.data, u64(h_out_init.len * 2)) == 0
	assert sp.dma_h2d_sync(d_lse, h_lse_init.data, u64(h_lse_init.len * 4)) == 0
	assert sp.dma_h2d_sync(d_pillar, h_pillar_sentinel.data, u64(h_pillar_sentinel.len * 4)) == 0

	// Populate circular ring sequentially in chunk_size=16 batches (<= tail_cap=32) across all 80 tokens (2.5 wraps)
	// so slots 0..15 deterministically hold tokens 64..79 and slots 16..31 hold tokens 48..63.
	tok_bytes := u64(nkv * hd * 2)
	for base := 0; base < total_toks; base += chunk_size {
		d_kb := unsafe { voidptr(u64(d_kall) + u64(base) * tok_bytes) }
		d_vb := unsafe { voidptr(u64(d_vall) + u64(base) * tok_bytes) }
		d_pb := unsafe { &i32(u64(d_pos) + u64(base) * 4) }
		assert cuda.photon_tail_append_f16(d_kb, d_vb, d_kf, d_vf, d_pb, i32(chunk_size), i32(tail_cap), i32(nkv), i32(hd), sp.compute) == cuda.es_ok
	}
	// Execute exact production sequence: LSE compress -> coarse-only hier attn -> inclusion-exclusion sub.
	assert cuda.photon_lse_compress_f16(d_kall, d_vall, unsafe { nil }, d_kc, d_vc, unsafe { &f32(d_lme) }, i32(num_chunks), i32(chunk_size), i32(nkv), i32(hd), sm_scale, sp.compute) == cuda.es_ok
	assert cuda.photon_lse_hier_attn_f16(d_q, unsafe { nil }, unsafe { nil }, d_kc, d_vc, unsafe { &f32(d_lme) }, d_out, unsafe { &f32(d_lse) }, i32(rows), i32(0), i32(num_chunks), i32(nq), i32(nkv), i32(hd), sm_scale, sp.compute) == cuda.es_ok
	chunk_bytes := u64(nkv * hd * 2)
	ov_chunks := num_chunks - overlap_chunks
	d_kc_ov := unsafe { voidptr(u64(d_kc) + u64(ov_chunks) * chunk_bytes) }
	d_vc_ov := unsafe { voidptr(u64(d_vc) + u64(ov_chunks) * chunk_bytes) }
	d_lme_ov := unsafe { &f32(u64(d_lme) + u64(ov_chunks * nkv * 4)) }
	assert cuda.photon_inclusion_exclusion_sub_f16(d_q, d_out, unsafe { &f32(d_lse) }, d_kc_ov, d_vc_ov, d_lme_ov, d_kf, d_vf, i32(rows), i32(overlap_chunks), i32(fine_len), i32(nq), i32(nkv), i32(hd), sm_scale, sp.compute) == cuda.es_ok
	assert cuda.stream_synchronize(sp.compute) == 0

	mut h_kc_out := []u16{len: coarse_elems + canary_n}
	mut h_vc_out := []u16{len: coarse_elems + canary_n}
	mut h_lme_out := []u32{len: lme_elems + canary_n}
	mut h_out_got := []u16{len: out_elems + canary_n}
	mut h_lse_got := []u32{len: lse_elems + canary_n}
	mut h_pillar_after := []u32{len: pillar_elems}
	assert sp.dma_d2h_sync(h_kc_out.data, d_kc, u64(h_kc_out.len * 2)) == 0
	assert sp.dma_d2h_sync(h_vc_out.data, d_vc, u64(h_vc_out.len * 2)) == 0
	assert sp.dma_d2h_sync(h_lme_out.data, d_lme, u64(h_lme_out.len * 4)) == 0
	assert sp.dma_d2h_sync(h_out_got.data, d_out, u64(h_out_got.len * 2)) == 0
	assert sp.dma_d2h_sync(h_lse_got.data, d_lse, u64(h_lse_got.len * 4)) == 0
	assert sp.dma_d2h_sync(h_pillar_after.data, d_pillar, u64(h_pillar_after.len * 4)) == 0

	for i := 0; i < canary_n; i++ {
		assert h_kc_out[coarse_elems + i] == photon_ie_canary_f16
		assert h_vc_out[coarse_elems + i] == photon_ie_canary_f16
		assert h_out_got[out_elems + i] == photon_ie_canary_f16
		assert h_lme_out[lme_elems + i] == photon_ie_canary_f32_bits
		assert h_lse_got[lse_elems + i] == photon_ie_canary_f32_bits
	}
	for i := 0; i < pillar_elems; i++ {
		assert h_pillar_after[i] == h_pillar_sentinel[i], 'pillar_ema_scores mutated at ${i}'
	}

	ref_kc, ref_vc, ref_lme := pie_cpu_lse_compress_oracle(h_k64, h_v64, num_chunks, chunk_size, nkv, hd, f64(sm_scale))
	max_h := math.log(f64(chunk_size))
	mut got_kc64 := []f64{len: coarse_elems}
	mut got_vc64 := []f64{len: coarse_elems}
	mut got_lme64 := []f64{len: lme_elems}
	mut lme_max_abs := 0.0
	for i := 0; i < lme_elems; i++ {
		assert h_lme_out[i] != photon_ie_nan_f32_bits
		v := f64(math.f32_from_bits(h_lme_out[i]))
		assert !math.is_nan(v) && !math.is_inf(v, 0)
		assert v >= 0.0 && v <= max_h + 1e-5
		got_lme64[i] = v
		lme_max_abs = math.max(lme_max_abs, math.abs(v - ref_lme[i]))
	}
	assert lme_max_abs <= 1e-3, 'log_m_eff max_abs=${lme_max_abs}'
	mut comp_max_abs := 0.0
	for i := 0; i < coarse_elems; i++ {
		assert h_kc_out[i] != photon_ie_nan_f16 && h_vc_out[i] != photon_ie_nan_f16
		got_kc64[i] = pie_f16_to_f64(h_kc_out[i])
		got_vc64[i] = pie_f16_to_f64(h_vc_out[i])
		comp_max_abs = math.max(comp_max_abs, math.abs(got_kc64[i] - ref_kc[i]))
		comp_max_abs = math.max(comp_max_abs, math.abs(got_vc64[i] - ref_vc[i]))
	}
	assert comp_max_abs <= 5e-3, 'compress centroid max_abs=${comp_max_abs}'

	// Wrapped ring holds {48..79} permuted; rows=1 softmax must match exact Coarse[0..3) + Fine[48..80).
	mut diff_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	mut nonzero_out := false
	for qh := 0; qh < nq; qh++ {
		ref_o, ref_lse := pie_cpu_attn_oracle_head(h_q64, got_kc64, got_vc64, got_lme64, 0, ov_chunks, h_k64, h_v64, fine_start, fine_len, qh, nq, nkv, hd, f64(sm_scale))
		assert h_lse_got[qh] != photon_ie_nan_f32_bits
		got_lse := f64(math.f32_from_bits(h_lse_got[qh]))
		assert !math.is_nan(got_lse) && !math.is_inf(got_lse, 0)
		assert math.abs(got_lse - ref_lse) <= 5e-3, 'lse mismatch qh=${qh}: got=${got_lse} ref=${ref_lse}'
		for d := 0; d < hd; d++ {
			idx := qh * hd + d
			assert h_out_got[idx] != photon_ie_nan_f16
			got_v := pie_f16_to_f64(h_out_got[idx])
			assert !math.is_nan(got_v) && !math.is_inf(got_v, 0)
			if got_v != 0.0 {
				nonzero_out = true
			}
			diff := got_v - ref_o[d]
			diff_sq += diff * diff
			ref_sq += ref_o[d] * ref_o[d]
			if math.abs(diff) > max_abs {
				max_abs = math.abs(diff)
			}
		}
	}
	assert nonzero_out, 'photon IE wrapped-ring output must be non-zero'
	rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-30))
	assert rel_l2 <= 0.01, 'photon IE wrapped-ring rel_l2=${rel_l2} (max_abs=${max_abs})'
	assert max_abs <= 0.01, 'photon IE wrapped-ring max_abs=${max_abs} (rel_l2=${rel_l2})'
}

fn test_qwen4_photon_decode_range_step1_boundary_and_hd128_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	// Decode step-1 off-by-rows boundary: kv_len=80, rows=1 -> total_kv_wv=81, tail_cap=32 -> fine_start=49.
	// 80 - 49 = 31 (not a multiple of 16), so photon_decode_range must refuse IE.
	ok_unaligned, fl_u, fs_u, ov_u := photon_decode_range(81, 32, 5, 1)
	assert !ok_unaligned && fl_u == 32 && fs_u == 49 && ov_u == -1
	// Aligned disjoint union: kv_len=95, rows=1 -> total_kv_wv=96, coarse_len=4 (64 tokens) -> overlap=0.
	ok_disj, fl_d, fs_d, ov_d := photon_decode_range(96, 32, 4, 1)
	assert ok_disj && fl_d == 32 && fs_d == 64 && ov_d == 0
	// Gap (fine_start=65 > coarse_tokens=64) must fail closed.
	ok_gap, _, _, _ := photon_decode_range(97, 32, 4, 1)
	assert !ok_gap
	// Multi-row decode must fail closed.
	ok_mr, _, _, _ := photon_decode_range(96, 32, 6, 2)
	assert !ok_mr
	// Aligned overlap at decode step-1: kv_len=95, rows=1 -> total_kv_wv=96, coarse_len=6 (96 tokens) -> overlap=2.
	ok_ov, fl_o, fs_o, ov_o := photon_decode_range(96, 32, 6, 1)
	assert ok_ov && fl_o == 32 && fs_o == 64 && ov_o == 2

	// Verify exact IE parity with head_dim=128 and wrapped ring holding {64..95} against Coarse[0..4) + Fine[64..96).
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	rows := 1
	num_chunks := 6
	chunk_size := 16
	total_toks := num_chunks * chunk_size // 96
	fine_len := fl_o // 32
	fine_start := fs_o // 64
	overlap_chunks := ov_o // 2
	nq := 4
	nkv := 2
	hd := 128
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))

	mut h_q16 := []u16{len: rows * nq * hd}
	mut h_q64 := []f64{len: rows * nq * hd}
	for i := 0; i < h_q16.len; i++ {
		h_q16[i] = pie_f32_to_f16(f32(math.cos(f64(i) * 0.09 + 0.2) * 0.5))
		h_q64[i] = pie_f16_to_f64(h_q16[i])
	}
	kv_elems := total_toks * nkv * hd
	mut h_k16 := []u16{len: kv_elems}
	mut h_v16 := []u16{len: kv_elems}
	mut h_k64 := []f64{len: kv_elems}
	mut h_v64 := []f64{len: kv_elems}
	mut h_pos := []i32{len: total_toks}
	for t := 0; t < total_toks; t++ {
		h_pos[t] = i32(t)
		for h := 0; h < nkv; h++ {
			for d := 0; d < hd; d++ {
				idx := (t * nkv + h) * hd + d
				amp := 0.25 + 0.2 * f64((t % 16) == 5)
				h_k16[idx] = pie_f32_to_f16(f32(amp * math.sin(f64(idx) * 0.037 + f64(t) * 0.13)))
				h_v16[idx] = pie_f32_to_f16(f32(0.45 * math.cos(f64(idx) * 0.029 - f64(t) * 0.07)))
				h_k64[idx] = pie_f16_to_f64(h_k16[idx])
				h_v64[idx] = pie_f16_to_f64(h_v16[idx])
			}
		}
	}
	coarse_elems := num_chunks * nkv * hd
	fine_elems := fine_len * nkv * hd
	lme_elems := num_chunks * nkv
	d_q := cuda.malloc_device(u64(rows * nq * hd * 2)) or { panic(err) }
	d_kall := cuda.malloc_device(u64(kv_elems * 2)) or { panic(err) }
	d_vall := cuda.malloc_device(u64(kv_elems * 2)) or { panic(err) }
	d_pos := cuda.malloc_device(u64(total_toks * 4)) or { panic(err) }
	d_kf := cuda.malloc_device(u64(fine_elems * 2)) or { panic(err) }
	d_vf := cuda.malloc_device(u64(fine_elems * 2)) or { panic(err) }
	d_kc := cuda.malloc_device(u64(coarse_elems * 2)) or { panic(err) }
	d_vc := cuda.malloc_device(u64(coarse_elems * 2)) or { panic(err) }
	d_lme := cuda.malloc_device(u64(lme_elems * 4)) or { panic(err) }
	d_out := cuda.malloc_device(u64(rows * nq * hd * 2)) or { panic(err) }
	d_lse := cuda.malloc_device(u64(rows * nq * 4)) or { panic(err) }
	defer {
		cuda.free_device(d_q)
		cuda.free_device(d_kall)
		cuda.free_device(d_vall)
		cuda.free_device(d_pos)
		cuda.free_device(d_kf)
		cuda.free_device(d_vf)
		cuda.free_device(d_kc)
		cuda.free_device(d_vc)
		cuda.free_device(d_lme)
		cuda.free_device(d_out)
		cuda.free_device(d_lse)
	}
	assert sp.dma_h2d_sync(d_q, h_q16.data, u64(h_q16.len * 2)) == 0
	assert sp.dma_h2d_sync(d_kall, h_k16.data, u64(h_k16.len * 2)) == 0
	assert sp.dma_h2d_sync(d_vall, h_v16.data, u64(h_v16.len * 2)) == 0
	assert sp.dma_h2d_sync(d_pos, h_pos.data, u64(h_pos.len * 4)) == 0
	tok_bytes := u64(nkv * hd * 2)
	for base := 0; base < total_toks; base += chunk_size {
		d_kb := unsafe { voidptr(u64(d_kall) + u64(base) * tok_bytes) }
		d_vb := unsafe { voidptr(u64(d_vall) + u64(base) * tok_bytes) }
		d_pb := unsafe { &i32(u64(d_pos) + u64(base) * 4) }
		assert cuda.photon_tail_append_f16(d_kb, d_vb, d_kf, d_vf, d_pb, i32(chunk_size), i32(fine_len), i32(nkv), i32(hd), sp.compute) == cuda.es_ok
	}
	assert cuda.photon_lse_compress_f16(d_kall, d_vall, unsafe { nil }, d_kc, d_vc, unsafe { &f32(d_lme) }, i32(num_chunks), i32(chunk_size), i32(nkv), i32(hd), sm_scale, sp.compute) == cuda.es_ok
	assert cuda.photon_lse_hier_attn_f16(d_q, unsafe { nil }, unsafe { nil }, d_kc, d_vc, unsafe { &f32(d_lme) }, d_out, unsafe { &f32(d_lse) }, i32(rows), i32(0), i32(num_chunks), i32(nq), i32(nkv), i32(hd), sm_scale, sp.compute) == cuda.es_ok
	ov_chunks := num_chunks - overlap_chunks
	d_kc_ov := unsafe { voidptr(u64(d_kc) + u64(ov_chunks) * tok_bytes) }
	d_vc_ov := unsafe { voidptr(u64(d_vc) + u64(ov_chunks) * tok_bytes) }
	d_lme_ov := unsafe { &f32(u64(d_lme) + u64(ov_chunks * nkv * 4)) }
	assert cuda.photon_inclusion_exclusion_sub_f16(d_q, d_out, unsafe { &f32(d_lse) }, d_kc_ov, d_vc_ov, d_lme_ov, d_kf, d_vf, i32(rows), i32(overlap_chunks), i32(fine_len), i32(nq), i32(nkv), i32(hd), sm_scale, sp.compute) == cuda.es_ok
	assert cuda.stream_synchronize(sp.compute) == 0

	mut h_kc_out := []u16{len: coarse_elems}
	mut h_vc_out := []u16{len: coarse_elems}
	mut h_lme_out := []f32{len: lme_elems}
	mut h_out_got := []u16{len: rows * nq * hd}
	mut h_lse_got := []f32{len: rows * nq}
	assert sp.dma_d2h_sync(h_kc_out.data, d_kc, u64(coarse_elems * 2)) == 0
	assert sp.dma_d2h_sync(h_vc_out.data, d_vc, u64(coarse_elems * 2)) == 0
	assert sp.dma_d2h_sync(h_lme_out.data, d_lme, u64(lme_elems * 4)) == 0
	assert sp.dma_d2h_sync(h_out_got.data, d_out, u64(h_out_got.len * 2)) == 0
	assert sp.dma_d2h_sync(h_lse_got.data, d_lse, u64(h_lse_got.len * 4)) == 0
	mut got_kc64 := []f64{len: coarse_elems}
	mut got_vc64 := []f64{len: coarse_elems}
	mut got_lme64 := []f64{len: lme_elems}
	for i := 0; i < coarse_elems; i++ {
		got_kc64[i] = pie_f16_to_f64(h_kc_out[i])
		got_vc64[i] = pie_f16_to_f64(h_vc_out[i])
	}
	for i := 0; i < lme_elems; i++ {
		got_lme64[i] = f64(h_lme_out[i])
	}
	mut diff_sq := 0.0
	mut ref_sq := 0.0
	mut max_abs := 0.0
	for qh := 0; qh < nq; qh++ {
		ref_o, ref_lse := pie_cpu_attn_oracle_head(h_q64, got_kc64, got_vc64, got_lme64, 0, ov_chunks, h_k64, h_v64, fine_start, fine_len, qh, nq, nkv, hd, f64(sm_scale))
		assert math.abs(f64(h_lse_got[qh]) - ref_lse) <= 5e-3
		for d := 0; d < hd; d++ {
			got_v := pie_f16_to_f64(h_out_got[qh * hd + d])
			assert !math.is_nan(got_v) && !math.is_inf(got_v, 0)
			diff := got_v - ref_o[d]
			diff_sq += diff * diff
			ref_sq += ref_o[d] * ref_o[d]
			if math.abs(diff) > max_abs {
				max_abs = math.abs(diff)
			}
		}
	}
	rel_l2 := math.sqrt(diff_sq / math.max(ref_sq, 1e-30))
	assert rel_l2 <= 0.01 && max_abs <= 0.01, 'hd128 step1 rel_l2=${rel_l2} max_abs=${max_abs}'
}
