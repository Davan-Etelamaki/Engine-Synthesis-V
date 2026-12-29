// Scope: Live GPU-vs-CPU differential parity CLI (--verify-kernels) for WP-10b CUDA exports.
// Targets: cuda.{kv_hot_cache_step_u32, kv_nvfp4_pack_row128, kv_spec_splitk_attn_128,
//   moe_lat8_dot_225bpw, kv_flash_decode_6tier_f32, gdn_pingpong_b2_f32,
//   common_dual_argmax_f32, kv_wavefront_mask_f32}, model.{gdn_optimistic_b2_cpu, gdn_parareal_step_cpu}.
// Invariants: fail-closed CUDA check, non-zero inputs, NaN poison + 256 B canaries, D2H readbacks,
//   strict bounded error vs CPU FP64/reference oracles, non-zero exit on any mismatch.
// Roofline: diagnostic CLI measuring per-kernel wall latency (ms) and error norms.
module infra

import cuda
import math
import model.cpu
import time

pub struct KernelSelftestEntry {
pub:
	name       string
	passed     bool
	latency_ms f64
	max_abs    f64
	rel_l2     f64
	detail     string
}

pub struct KernelSelftestReport {
pub:
	passed  int
	failed  int
	entries []KernelSelftestEntry
}

const kst_can_f32 = 64 // 256 B head & tail canary
const kst_can_val = f32(-98765.5)
const kst_can_bytes = 256
const kst_can_byte = u8(0xc3)

struct KstRng {
mut:
	state u32
}

fn (mut r KstRng) next_f32(lo f32, hi f32) f32 {
	mut x := r.state
	x ^= x << 13
	x ^= x >> 17
	x ^= x << 5
	r.state = x
	return lo + (hi - lo) * (f32(x & u32(0x00ffffff)) / f32(0x01000000))
}

fn kst_finite(x f32) bool {
	return (math.f32_bits(x) & u32(0x7f800000)) != u32(0x7f800000)
}

fn kst_poison_f32(n int) []f32 {
	mut buf := []f32{len: n + 2 * kst_can_f32, init: f32(math.nan())}
	for c := 0; c < kst_can_f32; c++ {
		buf[c] = kst_can_val
		buf[kst_can_f32 + n + c] = kst_can_val
	}
	return buf
}

fn kst_check_canaries_f32(buf []f32, n int, label string) ! {
	if buf.len != n + 2 * kst_can_f32 {
		return error('${label}: bad buffer len ${buf.len}')
	}
	for c := 0; c < kst_can_f32; c++ {
		if buf[c] != kst_can_val || buf[kst_can_f32 + n + c] != kst_can_val {
			return error('${label}: canary corrupted at ${c}')
		}
	}
}

fn kst_ptr_f32(p voidptr, elems int) &f32 {
	return unsafe { &f32(u64(p) + u64(elems * 4)) }
}

fn kst_ptr_i32(p voidptr, elems int) &i32 {
	return unsafe { &i32(u64(p) + u64(elems * 4)) }
}

fn kst_ptr_u8(p voidptr, bytes int) &u8 {
	return unsafe { &u8(u64(p) + u64(bytes)) }
}

fn kst_pack_lut32(coords [8]i32) u32 {
	mut w := u32(0)
	for i := 0; i < 8; i++ {
		w |= (u32(coords[i]) & u32(0x0f)) << u32(4 * i)
	}
	return w
}

fn kst_unpack_lut32(word u32, i int) i32 {
	v := int((word >> u32(4 * i)) & u32(0x0f))
	return if v >= 8 { i32(v - 16) } else { i32(v) }
}

fn kst_memcpy(dst voidptr, src voidptr, bytes u64, kind int) ! {
	rc := cuda.memcpy_sync(dst, src, bytes, kind)
	if rc != 0 {
		return error('cuda.memcpy_sync failed: rc=${rc} bytes=${bytes} kind=${kind}')
	}
}

fn kst_entry_err(name string, msg string) KernelSelftestEntry {
	return KernelSelftestEntry{
		name:    name
		passed:  false
		max_abs: math.inf(1)
		rel_l2:  math.inf(1)
		detail:  msg
	}
}

fn kst_hot_cache_step() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_hot_cache_step failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
	}
	sets := 4
	pin := 2
	slots := pin + sets * 4
	vec4 := 8
	row_u32s := vec4 * 4
	total_u32s := slots * row_u32s
	d_tags := cuda.malloc_device(u64(slots * 4))!
	d_dirty := cuda.malloc_device(4)!
	d_pbm := cuda.malloc_device(4)!
	d_pcnt := cuda.malloc_device(4)!
	d_pslots := cuda.malloc_device(32)!
	d_pblks := cuda.malloc_device(32)!
	d_reqs := cuda.malloc_device(8)!
	d_oslots := cuda.malloc_device(u64((2 + 2 * kst_can_f32) * 4))!
	d_oprom := cuda.malloc_device(u64((2 + 2 * kst_can_f32) * 4))!
	d_src := cuda.malloc_device(u64(total_u32s * 4))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (hot_cache) rc=${rc_sync}')
		}
		cuda.free_device(d_tags)
		cuda.free_device(d_dirty)
		cuda.free_device(d_pbm)
		cuda.free_device(d_pcnt)
		cuda.free_device(d_pslots)
		cuda.free_device(d_pblks)
		cuda.free_device(d_reqs)
		cuda.free_device(d_oslots)
		cuda.free_device(d_oprom)
		cuda.free_device(d_src)
	}
	mut h_map := unsafe { nil }
	mut d_map := unsafe { nil }
	if cuda.host_alloc_mapped(&h_map, &d_map, u64(total_u32s * 4)) != cuda.es_ok {
		return error('host_alloc_mapped failed')
	}
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free_host_pinned (hot_cache) rc=${rc_sync}')
		}
		cuda.free_host_pinned(h_map)
	}
	mut h_src := []u32{len: total_u32s}
	mut map_u32 := unsafe { &u32(h_map) }
	for i := 0; i < total_u32s; i++ {
		h_src[i] = u32(0x11000000 + i)
		unsafe {
			map_u32[i] = u32(0xa5a5a5a5)
		}
	}
	mut h_reqs := [u32(1), 9]
	mut p_i32 := []i32{len: 2 + 2 * kst_can_f32, init: i32(-777)}
	can_v := i32(0x5a5a5a5a)
	for c := 0; c < kst_can_f32; c++ {
		p_i32[c] = can_v
		p_i32[kst_can_f32 + 2 + c] = can_v
	}
	if cuda.memset_async(d_tags, 0, u64(slots * 4), s) != 0
		|| cuda.memset_async(d_dirty, 0, 4, s) != 0
		|| cuda.memset_async(d_pbm, 0, 4, s) != 0
		|| cuda.memset_async(d_pcnt, 0, 4, s) != 0 {
		return error('memset_async failed')
	}
	kst_memcpy(d_reqs, h_reqs.data, 8, cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_src, h_src.data, u64(total_u32s * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_oslots, p_i32.data, u64(p_i32.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_oprom, p_i32.data, u64(p_i32.len * 4), cuda.cuda_memcpy_host_to_device)!
	admit := u32(1) | u32(0x100)
	sw := time.new_stopwatch()
	rc := cuda.kv_hot_cache_step_u32(unsafe { &u32(d_tags) }, unsafe { &u32(d_dirty) },
		unsafe { &u32(d_pbm) }, unsafe { &i32(d_pcnt) }, unsafe { &i32(d_pslots) },
		unsafe { &u32(d_pblks) }, unsafe { &u32(d_src) }, unsafe { &u32(d_map) },
		kst_ptr_i32(d_oslots, kst_can_f32), kst_ptr_i32(d_oprom, kst_can_f32),
		unsafe { &u32(d_reqs) }, 2, i32(sets), i32(pin), 1, 1, 8, u32(vec4), admit, s)
	if rc != cuda.es_ok || cuda.stream_synchronize(s) != 0 {
		return error('kv_hot_cache_step_u32 rc=${rc}')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut h_oslots := []i32{len: p_i32.len}
	mut h_oprom := []i32{len: p_i32.len}
	mut h_pcnt := i32(-1)
	mut h_dirty := u32(99)
	kst_memcpy(h_oslots.data, d_oslots, u64(h_oslots.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(h_oprom.data, d_oprom, u64(h_oprom.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(&h_pcnt, d_pcnt, 4, cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(&h_dirty, d_dirty, 4, cuda.cuda_memcpy_device_to_host)!
	for c := 0; c < kst_can_f32; c++ {
		if h_oslots[c] != can_v || h_oslots[kst_can_f32 + 2 + c] != can_v
			|| h_oprom[c] != can_v || h_oprom[kst_can_f32 + 2 + c] != can_v {
			return error('canary corrupted at ${c}')
		}
	}
	slot0 := int(h_oslots[kst_can_f32])
	slot1 := int(h_oslots[kst_can_f32 + 1])
	mut dma_mismatch := 0
	for j := 0; j < row_u32s; j++ {
		if unsafe { map_u32[slot0 * row_u32s + j] } != h_src[slot0 * row_u32s + j] {
			dma_mismatch++
		}
	}
	ok := slot0 == 1 && slot1 >= pin && slot1 < slots && h_oprom[kst_can_f32] == 1
		&& h_oprom[kst_can_f32 + 1] == 1 && h_pcnt == 2 && h_dirty == 0 && dma_mismatch == 0
	return KernelSelftestEntry{
		name:       'kv_hot_cache_step_u32'
		passed:     ok
		latency_ms: lat_ms
		max_abs:    f64(dma_mismatch)
		rel_l2:     0.0
		detail:     'slots=[${slot0},${slot1}] pcnt=${h_pcnt} dirty=${h_dirty}'
	}
}

fn kst_nvfp4_pack() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_nvfp4_pack failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
	}
	rows := 16
	n := rows * 128
	mut rng := KstRng{ state: u32(0x10b42) }
	mut h_key := []f32{len: n}
	mut h_quiet := []f32{len: n}
	for i := 0; i < n; i++ {
		h_key[i] = rng.next_f32(-2.0, 2.0)
		h_quiet[i] = rng.next_f32(-1e-3, 1e-3)
	}
	d_src := cuda.malloc_device(u64(n * 4))!
	d_dec := cuda.malloc_device(u64((n + 2 * kst_can_f32) * 4))!
	d_p72 := cuda.malloc_device(u64(rows * 72))!
	d_p76 := cuda.malloc_device(u64(rows * 76))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (nvfp4) rc=${rc_sync}')
		}
		cuda.free_device(d_src)
		cuda.free_device(d_dec)
		cuda.free_device(d_p72)
		cuda.free_device(d_p76)
	}
	poison := kst_poison_f32(n)
	kst_memcpy(d_src, h_key.data, u64(n * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_dec, poison.data, u64(poison.len * 4), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.kv_nvfp4_pack_row128(unsafe { &f32(d_src) }, d_p72, kst_ptr_f32(d_dec, kst_can_f32),
		i32(rows), 0, s) != cuda.es_ok || cuda.stream_synchronize(s) != 0 {
		return error('kv_nvfp4_pack_row128(mode=0) failed')
	}
	mut h_d72 := []f32{len: poison.len}
	kst_memcpy(h_d72.data, d_dec, u64(h_d72.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_check_canaries_f32(h_d72, n, 'nvfp4_72')!
	kst_memcpy(d_src, h_quiet.data, u64(n * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_dec, poison.data, u64(poison.len * 4), cuda.cuda_memcpy_host_to_device)!
	if cuda.kv_nvfp4_pack_row128(unsafe { &f32(d_src) }, d_p76, kst_ptr_f32(d_dec, kst_can_f32),
		i32(rows), 1, s) != cuda.es_ok || cuda.stream_synchronize(s) != 0 {
		return error('kv_nvfp4_pack_row128(mode=1) failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut h_d76 := []f32{len: poison.len}
	kst_memcpy(h_d76.data, d_dec, u64(h_d76.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_check_canaries_f32(h_d76, n, 'nvfp4_76')!
	mut n72 := 0.0
	mut d72 := 0.0
	mut n76 := 0.0
	mut d76 := 0.0
	mut max_abs := 0.0
	for i := 0; i < n; i++ {
		g72 := h_d72[kst_can_f32 + i]
		g76 := h_d76[kst_can_f32 + i]
		if !kst_finite(g72) || !kst_finite(g76) {
			return error('non-finite nvfp4 decoded value at ${i}')
		}
		e72 := math.abs(f64(g72 - h_key[i]))
		e76 := math.abs(f64(g76 - h_quiet[i]))
		max_abs = math.max(max_abs, math.max(e72, e76))
		n72 += e72 * e72
		d72 += f64(h_key[i]) * f64(h_key[i])
		n76 += e76 * e76
		d76 += f64(h_quiet[i]) * f64(h_quiet[i])
	}
	r72 := math.sqrt(n72 / (d72 + 1e-24))
	r76 := math.sqrt(n76 / (d76 + 1e-24))
	rel := math.max(r72, r76)
	return KernelSelftestEntry{
		name:       'kv_nvfp4_pack_row128'
		passed:     rel < 0.2
		latency_ms: lat_ms
		max_abs:    max_abs
		rel_l2:     rel
		detail:     'rel72=${r72:.4f} rel76=${r76:.4f}'
	}
}

fn kst_spec_splitk_attn() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_spec_splitk_attn failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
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
	d_q := cuda.malloc_device(u64(128 * 4))!
	d_k := cuda.malloc_device(u64(h_k.len * 4))!
	d_v := cuda.malloc_device(u64(h_v.len * 4))!
	d_out := cuda.malloc_device(u64((128 + 2 * kst_can_f32) * 4))!
	d_vskip := cuda.malloc_device(4)!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (splitk) rc=${rc_sync}')
		}
		cuda.free_device(d_q)
		cuda.free_device(d_k)
		cuda.free_device(d_v)
		cuda.free_device(d_out)
		cuda.free_device(d_vskip)
	}
	poison := kst_poison_f32(128)
	kst_memcpy(d_q, h_q.data, 512, cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_k, h_k.data, u64(h_k.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_v, h_v.data, u64(h_v.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_out, poison.data, u64(poison.len * 4), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.kv_spec_splitk_attn_128(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, kst_ptr_f32(d_out, kst_can_f32), unsafe { &i32(d_vskip) },
		i32(blks), i32(btok), 4, 1.0, 1, s) != cuda.es_ok || cuda.stream_synchronize(s) != 0 {
		return error('kv_spec_splitk_attn_128 failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut h_out := []f32{len: poison.len}
	mut h_vskip := i32(0)
	kst_memcpy(h_out.data, d_out, u64(h_out.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(&h_vskip, d_vskip, 4, cuda.cuda_memcpy_device_to_host)!
	kst_check_canaries_f32(h_out, 128, 'splitk_attn')!
	mut scores := []f64{len: toks}
	mut mx := f64(-1e300)
	for tok := 0; tok < toks; tok++ {
		mut sc := 0.0
		for d := 0; d < 128; d++ {
			sc += f64(h_q[d]) * f64(h_k[tok * 128 + d])
		}
		scores[tok] = sc
		if sc > mx {
			mx = sc
		}
	}
	mut den := 0.0
	mut ref_o := []f64{len: 128}
	for tok := 0; tok < toks; tok++ {
		w := math.exp(scores[tok] - mx)
		den += w
		for d := 0; d < 128; d++ {
			ref_o[d] += w * f64(h_v[tok * 128 + d])
		}
	}
	mut max_abs := 0.0
	mut num := 0.0
	mut rden := 0.0
	for d := 0; d < 128; d++ {
		got := h_out[kst_can_f32 + d]
		if !kst_finite(got) {
			return error('non-finite splitk output at ${d}')
		}
		rv := ref_o[d] / den
		e := math.abs(f64(got) - rv)
		max_abs = math.max(max_abs, e)
		num += e * e
		rden += rv * rv
	}
	rel := math.sqrt(num / (rden + 1e-24))
	return KernelSelftestEntry{
		name:       'kv_spec_splitk_attn_128'
		passed:     max_abs < 1e-5 && h_vskip > 0
		latency_ms: lat_ms
		max_abs:    max_abs
		rel_l2:     rel
		detail:     'v_skipped=${h_vskip}'
	}
}

fn kst_moe_lat8_dot() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_moe_lat8_dot failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
	}
	rows := 64
	n_blks := 8
	h_lut := [
		kst_pack_lut32([i32(0), 0, 0, 0, 0, 0, 0, 0]!),
		kst_pack_lut32([i32(1), 1, 1, 1, 1, 1, 1, 1]!),
		kst_pack_lut32([i32(-1), -1, -1, -1, -1, -1, -1, -1]!),
		kst_pack_lut32([i32(2), 2, 0, 0, 0, 0, 0, 0]!),
	]
	mut h_blks := []u8{len: rows * n_blks * 18}
	for r := 0; r < rows; r++ {
		for b := 0; b < n_blks; b++ {
			base := (r * n_blks + b) * 18
			for g := 0; g < 8; g++ {
				code := u16((r + b + g) & 3)
				h_blks[base + g * 2] = u8(code & 0xff)
				h_blks[base + g * 2 + 1] = u8(code >> 8)
			}
			h_blks[base + 16] = 0x00
			h_blks[base + 17] = 0x34 // FP16 0.25
		}
	}
	mut rng := KstRng{ state: u32(0x225b0) }
	mut h_x := []f32{len: n_blks * 64}
	for i := 0; i < h_x.len; i++ {
		h_x[i] = rng.next_f32(-1.0, 1.0)
	}
	d_blks := cuda.malloc_device(u64(h_blks.len))!
	d_lut := cuda.malloc_device(u64(h_lut.len * 4))!
	d_x := cuda.malloc_device(u64(h_x.len * 4))!
	d_y := cuda.malloc_device(u64((rows + 2 * kst_can_f32) * 4))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (moe_lat8) rc=${rc_sync}')
		}
		cuda.free_device(d_blks)
		cuda.free_device(d_lut)
		cuda.free_device(d_x)
		cuda.free_device(d_y)
	}
	poison := kst_poison_f32(rows)
	kst_memcpy(d_blks, h_blks.data, u64(h_blks.len), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_lut, h_lut.data, u64(h_lut.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_x, h_x.data, u64(h_x.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_y, poison.data, u64(poison.len * 4), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.moe_lat8_dot_225bpw(d_blks, unsafe { &u32(d_lut) }, u32(h_lut.len),
		unsafe { &f32(d_x) }, kst_ptr_f32(d_y, kst_can_f32), i32(rows), i32(n_blks), s) != cuda.es_ok
		|| cuda.stream_synchronize(s) != 0 {
		return error('moe_lat8_dot_225bpw failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut h_y := []f32{len: poison.len}
	kst_memcpy(h_y.data, d_y, u64(h_y.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_check_canaries_f32(h_y, rows, 'moe_lat8')!
	mut max_abs := 0.0
	mut num := 0.0
	mut den := 0.0
	for r := 0; r < rows; r++ {
		mut acc := 0.0
		for b := 0; b < n_blks; b++ {
			for g := 0; g < 8; g++ {
				w := h_lut[(r + b + g) & 3]
				for i := 0; i < 8; i++ {
					acc += f64(kst_unpack_lut32(w, i)) * 0.25 * f64(h_x[b * 64 + g * 8 + i])
				}
			}
		}
		got := h_y[kst_can_f32 + r]
		if !kst_finite(got) {
			return error('non-finite lat8 output at row ${r}')
		}
		e := math.abs(f64(got) - acc)
		max_abs = math.max(max_abs, e)
		num += e * e
		den += acc * acc
	}
	rel := math.sqrt(num / (den + 1e-24))
	return KernelSelftestEntry{
		name:       'moe_lat8_dot_225bpw'
		passed:     max_abs < 1e-4
		latency_ms: lat_ms
		max_abs:    max_abs
		rel_l2:     rel
		detail:     'rows=${rows} blocks=${n_blks}'
	}
}

fn kst_flash_decode_6tier() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_flash_decode_6tier failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
	}
	seq := 128
	hd := 128
	mut rng := KstRng{ state: u32(0x10b22) }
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
	d_q := cuda.malloc_device(u64(hd * 4))!
	d_k := cuda.malloc_device(u64(h_k.len * 4))!
	d_v := cuda.malloc_device(u64(h_v.len * 4))!
	d_o := cuda.malloc_device(u64((hd + 2 * kst_can_f32) * 4))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (flash_decode) rc=${rc_sync}')
		}
		cuda.free_device(d_q)
		cuda.free_device(d_k)
		cuda.free_device(d_v)
		cuda.free_device(d_o)
	}
	poison := kst_poison_f32(hd)
	kst_memcpy(d_q, h_q.data, u64(hd * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_k, h_k.data, u64(h_k.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_v, h_v.data, u64(h_v.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_o, poison.data, u64(poison.len * 4), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.kv_flash_decode_6tier_f32(unsafe { &f32(d_q) }, unsafe { &f32(d_k) },
		unsafe { &f32(d_v) }, kst_ptr_f32(d_o, kst_can_f32), i32(seq), i32(hd), 6, sm, s) != cuda.es_ok
		|| cuda.stream_synchronize(s) != 0 {
		return error('kv_flash_decode_6tier_f32 failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut h_o := []f32{len: poison.len}
	kst_memcpy(h_o.data, d_o, u64(h_o.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_check_canaries_f32(h_o, hd, 'flash_decode_6tier')!
	mut sc := []f64{len: seq}
	mut mx := f64(-1e300)
	for t := 0; t < seq; t++ {
		mut a := 0.0
		for d := 0; d < hd; d++ {
			a += f64(h_q[d]) * f64(sm) * f64(h_k[t * hd + d])
		}
		sc[t] = a
		if a > mx {
			mx = a
		}
	}
	mut den := 0.0
	mut ref_o := []f64{len: hd}
	for t := 0; t < seq; t++ {
		w := math.exp(sc[t] - mx)
		den += w
		for d := 0; d < hd; d++ {
			ref_o[d] += w * f64(h_v[t * hd + d])
		}
	}
	mut max_abs := 0.0
	mut num := 0.0
	mut rden := 0.0
	for d := 0; d < hd; d++ {
		got := h_o[kst_can_f32 + d]
		if !kst_finite(got) {
			return error('non-finite flash_decode output at ${d}')
		}
		rv := ref_o[d] / den
		e := math.abs(f64(got) - rv)
		max_abs = math.max(max_abs, e)
		num += e * e
		rden += rv * rv
	}
	rel := math.sqrt(num / (rden + 1e-24))
	return KernelSelftestEntry{
		name:       'kv_flash_decode_6tier_f32'
		passed:     max_abs < 1e-5
		latency_ms: lat_ms
		max_abs:    max_abs
		rel_l2:     rel
		detail:     'seq=${seq} hd=${hd} tiers=6'
	}
}

fn kst_gdn_pingpong_b2() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_gdn_pingpong_b2 failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
	}
	heads := 4
	dim := 64
	sn := heads * dim * dim
	vn := heads * dim
	mut rng := KstRng{ state: u32(0x9d11b2) }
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
	gm0 := cuda.malloc_device(u64(sn * 4))!
	gm1 := cuda.malloc_device(u64((sn + 2 * kst_can_f32) * 4))!
	gm2 := cuda.malloc_device(u64((sn + 2 * kst_can_f32) * 4))!
	gq0 := cuda.malloc_device(u64(vn * 4))!
	gk0 := cuda.malloc_device(u64(vn * 4))!
	gv0 := cuda.malloc_device(u64(vn * 4))!
	gq1 := cuda.malloc_device(u64(vn * 4))!
	gk1 := cuda.malloc_device(u64(vn * 4))!
	gv1 := cuda.malloc_device(u64(vn * 4))!
	gd0 := cuda.malloc_device(u64(heads * 4))!
	gb0 := cuda.malloc_device(u64(heads * 4))!
	gd1 := cuda.malloc_device(u64(heads * 4))!
	gb1 := cuda.malloc_device(u64(heads * 4))!
	gy0 := cuda.malloc_device(u64((vn + 2 * kst_can_f32) * 4))!
	gy1 := cuda.malloc_device(u64((vn + 2 * kst_can_f32) * 4))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (gdn_pingpong) rc=${rc_sync}')
		}
		cuda.free_device(gm0)
		cuda.free_device(gm1)
		cuda.free_device(gm2)
		cuda.free_device(gq0)
		cuda.free_device(gk0)
		cuda.free_device(gv0)
		cuda.free_device(gq1)
		cuda.free_device(gk1)
		cuda.free_device(gv1)
		cuda.free_device(gd0)
		cuda.free_device(gb0)
		cuda.free_device(gd1)
		cuda.free_device(gb1)
		cuda.free_device(gy0)
		cuda.free_device(gy1)
	}
	ps := kst_poison_f32(sn)
	pv := kst_poison_f32(vn)
	kst_memcpy(gm0, hm0.data, u64(sn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gm1, ps.data, u64(ps.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gm2, ps.data, u64(ps.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gq0, hq0.data, u64(vn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gk0, hk0.data, u64(vn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gv0, hv0.data, u64(vn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gq1, hq1.data, u64(vn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gk1, hk1.data, u64(vn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gv1, hv1.data, u64(vn * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gd0, hd0.data, u64(heads * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gb0, hb0.data, u64(heads * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gd1, hd1.data, u64(heads * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gb1, hb1.data, u64(heads * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gy0, pv.data, u64(pv.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(gy1, pv.data, u64(pv.len * 4), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.gdn_pingpong_b2_f32(unsafe { &f32(gm0) }, kst_ptr_f32(gm1, kst_can_f32),
		kst_ptr_f32(gm2, kst_can_f32), unsafe { &f32(gq0) }, unsafe { &f32(gk0) },
		unsafe { &f32(gv0) }, unsafe { &f32(gq1) }, unsafe { &f32(gk1) }, unsafe { &f32(gv1) },
		unsafe { &f32(gd0) }, unsafe { &f32(gb0) }, unsafe { &f32(gd1) }, unsafe { &f32(gb1) },
		kst_ptr_f32(gy0, kst_can_f32), kst_ptr_f32(gy1, kst_can_f32), i32(heads), i32(dim),
		s) != cuda.es_ok || cuda.stream_synchronize(s) != 0 {
		return error('gdn_pingpong_b2_f32 failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut om1 := []f32{len: ps.len}
	mut om2 := []f32{len: ps.len}
	mut oy0 := []f32{len: pv.len}
	mut oy1 := []f32{len: pv.len}
	kst_memcpy(om1.data, gm1, u64(om1.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(om2.data, gm2, u64(om2.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(oy0.data, gy0, u64(oy0.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_memcpy(oy1.data, gy1, u64(oy1.len * 4), cuda.cuda_memcpy_device_to_host)!
	kst_check_canaries_f32(om1, sn, 'gdn_m1')!
	kst_check_canaries_f32(om2, sn, 'gdn_m2')!
	kst_check_canaries_f32(oy0, vn, 'gdn_y0')!
	kst_check_canaries_f32(oy1, vn, 'gdn_y1')!
	// Differential parity directly against gdn_optimistic_b2_cpu (every row) and gdn_parareal_step_cpu (row 0,0).
	mut max_abs := 0.0
	mut num := 0.0
	mut den := 0.0
	mut pr_iters := 0
	for h := 0; h < heads; h++ {
		vo := h * dim
		k0 := hk0[vo..vo + dim].clone()
		q0 := hq0[vo..vo + dim].clone()
		k1 := hk1[vo..vo + dim].clone()
		q1 := hq1[vo..vo + dim].clone()
		for vc := 0; vc < dim; vc++ {
			co := (h * dim + vc) * dim
			m0_row := hm0[co..co + dim].clone()
			opt := cpu.gdn_optimistic_b2_cpu(m0_row, k0, q0, hv0[vo + vc], hd0[h], hb0[h], k1, q1,
				hv1[vo + vc], hd1[h], hb1[h])!
			ey0 := math.abs(f64(oy0[kst_can_f32 + vo + vc] - opt.y0))
			ey1 := math.abs(f64(oy1[kst_can_f32 + vo + vc] - opt.y1))
			max_abs = math.max(max_abs, math.max(ey0, ey1))
			num += ey0 * ey0 + ey1 * ey1
			den += f64(opt.y0) * f64(opt.y0) + f64(opt.y1) * f64(opt.y1)
			for i := 0; i < dim; i++ {
				g1 := om1[kst_can_f32 + co + i]
				g2 := om2[kst_can_f32 + co + i]
				if !kst_finite(g1) || !kst_finite(g2) {
					return error('non-finite GDN output at h=${h} vc=${vc} i=${i}')
				}
				e1 := math.abs(f64(g1 - opt.m1_recovered[i]))
				e2 := math.abs(f64(g2 - opt.m2[i]))
				max_abs = math.max(max_abs, math.max(e1, e2))
				num += e1 * e1 + e2 * e2
				den += f64(opt.m1_recovered[i]) * f64(opt.m1_recovered[i]) + f64(opt.m2[i]) * f64(opt.m2[i])
			}
			if h == 0 && vc == 0 {
				pr_ys, pr_m2, iters := cpu.gdn_parareal_step_cpu(m0_row, [k0, k1], [q0, q1],
					[hv0[vo], hv1[vo]], [hd0[h], hd1[h]], [hb0[h], hb1[h]], 8, 1e-6)!
				pr_iters = iters
				max_abs = math.max(max_abs, math.abs(f64(oy1[kst_can_f32 + vo] - pr_ys[1])))
				for i := 0; i < dim; i++ {
					max_abs = math.max(max_abs, math.abs(f64(om2[kst_can_f32 + co + i] - pr_m2[i])))
				}
			}
		}
	}
	rel := math.sqrt(num / (den + 1e-24))
	return KernelSelftestEntry{
		name:       'gdn_pingpong_b2_f32'
		passed:     max_abs < 1e-5 && pr_iters >= 1
		latency_ms: lat_ms
		max_abs:    max_abs
		rel_l2:     rel
		detail:     'heads=${heads} dim=${dim} parareal_iters=${pr_iters}'
	}
}

fn kst_dual_argmax() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_dual_argmax failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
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
	dl0 := cuda.malloc_device(u64(vocab * 4))!
	dl1 := cuda.malloc_device(u64(vocab * 4))!
	dpair := cuda.malloc_device(u64((2 + 2 * kst_can_f32) * 4))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (dual_argmax) rc=${rc_sync}')
		}
		cuda.free_device(dl0)
		cuda.free_device(dl1)
		cuda.free_device(dpair)
	}
	mut p_i32 := []i32{len: 2 + 2 * kst_can_f32, init: i32(-999)}
	can_v := i32(0x5a5a5a5a)
	for c := 0; c < kst_can_f32; c++ {
		p_i32[c] = can_v
		p_i32[kst_can_f32 + 2 + c] = can_v
	}
	kst_memcpy(dl0, hl0.data, u64(vocab * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(dl1, hl1.data, u64(vocab * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(dpair, p_i32.data, u64(p_i32.len * 4), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.common_dual_argmax_f32(unsafe { &f32(dl0) }, unsafe { &f32(dl1) }, i32(vocab),
		kst_ptr_i32(dpair, kst_can_f32), s) != cuda.es_ok || cuda.stream_synchronize(s) != 0 {
		return error('common_dual_argmax_f32 failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut hpair := []i32{len: p_i32.len}
	kst_memcpy(hpair.data, dpair, u64(hpair.len * 4), cuda.cuda_memcpy_device_to_host)!
	for c := 0; c < kst_can_f32; c++ {
		if hpair[c] != can_v || hpair[kst_can_f32 + 2 + c] != can_v {
			return error('dual_argmax canary corrupted at ${c}')
		}
	}
	ok := hpair[kst_can_f32] == 17 && hpair[kst_can_f32 + 1] == 300
	return KernelSelftestEntry{
		name:       'common_dual_argmax_f32'
		passed:     ok
		latency_ms: lat_ms
		max_abs:    if ok { 0.0 } else { 1.0 }
		rel_l2:     0.0
		detail:     'pair=[${hpair[kst_can_f32]},${hpair[kst_can_f32 + 1]}]'
	}
}

fn kst_wavefront_mask() !KernelSelftestEntry {
	s := cuda.stream_create_non_blocking()
	if s == unsafe { nil } {
		return error('kst_wavefront_mask failed to create non-blocking CUDA stream')
	}
	defer {
		cuda.stream_destroy(s)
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
	d_seed := cuda.malloc_device(u64(dim * 4))!
	d_keys := cuda.malloc_device(u64(h_keys.len * 4))!
	d_mask := cuda.malloc_device(u64(blocks + 2 * kst_can_bytes))!
	defer {
		rc_sync := cuda.stream_synchronize(s)
		if rc_sync != 0 {
			eprintln('[verify-kernels] WARN: stream_synchronize before free (wavefront) rc=${rc_sync}')
		}
		cuda.free_device(d_seed)
		cuda.free_device(d_keys)
		cuda.free_device(d_mask)
	}
	mut poison := []u8{len: blocks + 2 * kst_can_bytes, init: u8(0xa5)}
	for c := 0; c < kst_can_bytes; c++ {
		poison[c] = kst_can_byte
		poison[kst_can_bytes + blocks + c] = kst_can_byte
	}
	kst_memcpy(d_seed, h_seed.data, u64(dim * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_keys, h_keys.data, u64(h_keys.len * 4), cuda.cuda_memcpy_host_to_device)!
	kst_memcpy(d_mask, poison.data, u64(poison.len), cuda.cuda_memcpy_host_to_device)!
	sw := time.new_stopwatch()
	if cuda.kv_wavefront_mask_f32(unsafe { &f32(d_seed) }, unsafe { &f32(d_keys) },
		kst_ptr_u8(d_mask, kst_can_bytes), i32(blocks), i32(dim), f32(0.65), s) != cuda.es_ok
		|| cuda.stream_synchronize(s) != 0 {
		return error('kv_wavefront_mask_f32 failed')
	}
	lat_ms := f64(sw.elapsed().microseconds()) / 1000.0
	mut h_out := []u8{len: poison.len}
	kst_memcpy(h_out.data, d_mask, u64(h_out.len), cuda.cuda_memcpy_device_to_host)!
	for c := 0; c < kst_can_bytes; c++ {
		if h_out[c] != kst_can_byte || h_out[kst_can_bytes + blocks + c] != kst_can_byte {
			return error('wavefront canary corrupted at ${c}')
		}
	}
	mut mismatches := 0
	for b := 0; b < blocks; b++ {
		if h_out[kst_can_bytes + b] != expect[b] {
			mismatches++
		}
	}
	return KernelSelftestEntry{
		name:       'kv_wavefront_mask_f32'
		passed:     mismatches == 0
		latency_ms: lat_ms
		max_abs:    f64(mismatches)
		rel_l2:     0.0
		detail:     'blocks=${blocks} mismatches=${mismatches}'
	}
}

fn fmt_sci3(v f64) string {
	if math.is_nan(v) {
		return 'nan'
	}
	if math.is_inf(v, 1) {
		return 'inf'
	}
	if math.is_inf(v, -1) {
		return '-inf'
	}
	if v == 0.0 {
		return '0.000e+00'
	}
	sign := if v < 0.0 { '-' } else { '' }
	av := math.abs(v)
	mut exp := int(math.floor(math.log10(av)))
	mut mant := av / math.pow(10.0, f64(exp))
	if mant >= 10.0 {
		mant /= 10.0
		exp++
	} else if mant < 1.0 {
		mant *= 10.0
		exp--
	}
	mut scaled := int(math.round(mant * 1000.0))
	if scaled >= 10000 {
		scaled /= 10
		exp++
	}
	int_part := scaled / 1000
	frac_part := scaled % 1000
	es := if exp < 0 { '-' } else { '+' }
	ae := if exp < 0 { -exp } else { exp }
	return '${sign}${int_part}.${frac_part:03d}e${es}${ae:02d}'
}

pub fn run_kernel_selftest() !KernelSelftestReport {
	if !cuda.is_cuda_enabled() || cuda.device_count() <= 0 {
		return error('verify-kernels requires an active CUDA build and >= 1 GPU device')
	}
	entries := [
		kst_hot_cache_step() or { kst_entry_err('kv_hot_cache_step_u32', err.msg()) },
		kst_nvfp4_pack() or { kst_entry_err('kv_nvfp4_pack_row128', err.msg()) },
		kst_spec_splitk_attn() or { kst_entry_err('kv_spec_splitk_attn_128', err.msg()) },
		kst_moe_lat8_dot() or { kst_entry_err('moe_lat8_dot_225bpw', err.msg()) },
		kst_flash_decode_6tier() or { kst_entry_err('kv_flash_decode_6tier_f32', err.msg()) },
		kst_gdn_pingpong_b2() or { kst_entry_err('gdn_pingpong_b2_f32', err.msg()) },
		kst_dual_argmax() or { kst_entry_err('common_dual_argmax_f32', err.msg()) },
		kst_wavefront_mask() or { kst_entry_err('kv_wavefront_mask_f32', err.msg()) },
	]
	mut passed := 0
	mut failed := 0
	for e in entries {
		status := if e.passed { 'PASS' } else { 'FAIL' }
		println('[verify-kernels] ${status} name=${e.name} latency_ms=${e.latency_ms:.3f} max_abs=${fmt_sci3(e.max_abs)} rel_l2=${fmt_sci3(e.rel_l2)} detail="${e.detail}"')
		if e.passed {
			passed++
		} else {
			failed++
		}
	}
	println('{"verify_kernels":{"passed":${passed},"failed":${failed}}}')
	if failed > 0 {
		return error('verify-kernels failed ${failed}/${entries.len} checks')
	}
	return KernelSelftestReport{
		passed:  passed
		failed:  failed
		entries: entries
	}
}
