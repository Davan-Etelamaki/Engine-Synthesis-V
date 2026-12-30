// Scope: GPU test for NemoChonk multi-row speculative verify sampling with bitmask, bias, and Leviathan early-reject/NaN guards.
// Targets: nc_verify_sample_rows, sample_nemochonk_logits_gpu_to, apply_nc_row_modifiers_f32, sample_nemochonk_leviathan_to, validate_nc_forward_out_tokens.
// Invariants: sample_n stays >1 under bitmask/bias; Leviathan early reject writes bonus + -1 tail accepted by validator; all-NaN bonus fails closed; 256 B canaries intact.
module nemochonk

import cuda
import model.qwen4.infra
import model.qwen4.runtime as q4rt

fn nc_vb_f32_to_f16(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn nc_vb_fill_canaries(mut buf []u8, can_bytes int, fill u8) {
	for i := 0; i < can_bytes; i++ {
		buf[i] = fill
		buf[buf.len - can_bytes + i] = fill
	}
}

fn nc_vb_read_tokens_checked(stream cuda.Stream, d_arena voidptr, sample_n int, can_bytes int, can_val u8) []i32 {
	assert cuda.stream_synchronize(stream) == 0
	total_b := can_bytes + sample_n * 4 + can_bytes
	mut host := []u8{len: total_b}
	assert cuda.memcpy_sync(voidptr(host.data), d_arena, u64(total_b),
		cuda.cuda_memcpy_device_to_host) == 0
	for i := 0; i < can_bytes; i++ {
		assert host[i] == can_val, 'pre-canary corrupted at byte ${i}'
		assert host[can_bytes + sample_n * 4 + i] == can_val, 'post-canary corrupted at byte ${i}'
	}
	mut out := []i32{len: sample_n}
	for r := 0; r < sample_n; r++ {
		off := can_bytes + r * 4
		u := u32(host[off]) | (u32(host[off + 1]) << 8) | (u32(host[off + 2]) << 16) | (u32(host[off + 3]) << 24)
		out[r] = i32(u)
	}
	return out
}

fn nc_vb_poison_arena(stream cuda.Stream, d_arena voidptr, sample_n int, can_bytes int, can_val u8) {
	total_b := can_bytes + sample_n * 4 + can_bytes
	mut host := []u8{len: total_b}
	nc_vb_fill_canaries(mut host, can_bytes, can_val)
	for r := 0; r < sample_n; r++ {
		off := can_bytes + r * 4
		sentinel := u32(0xfffffcf7) // -777
		host[off + 0] = u8(sentinel & 0xff)
		host[off + 1] = u8((sentinel >> 8) & 0xff)
		host[off + 2] = u8((sentinel >> 16) & 0xff)
		host[off + 3] = u8((sentinel >> 24) & 0xff)
	}
	assert cuda.memcpy_sync(d_arena, voidptr(host.data), u64(total_b),
		cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.stream_synchronize(stream) == 0
}

fn test_nemochonk_verify_multirow_bitmask_and_bias_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rows := 4
	vocab := 64
	bm_words := (vocab + 31) / 32
	can_bytes := 256
	can_val := u8(0xa5)
	sample_n := nc_verify_sample_rows(rows, rows)
	assert sample_n == 4

	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	f16_bytes := u64(rows * vocab * 2)
	f32_bytes := u64(vocab * 4)
	arena_bytes := u64(can_bytes + sample_n * 4 + can_bytes)
	d_f16 := cuda.malloc_device(f16_bytes) or {
		assert false, 'malloc_device(f16) failed: ${err}'
		return
	}
	d_f32 := cuda.malloc_device(f32_bytes) or {
		cuda.free_device(d_f16)
		assert false, 'malloc_device(f32) failed: ${err}'
		return
	}
	d_arena := cuda.malloc_device(arena_bytes) or {
		cuda.free_device(d_f32)
		cuda.free_device(d_f16)
		assert false, 'malloc_device(arena) failed: ${err}'
		return
	}
	mut m := NemoChonkEngine{
		ptrs:     &q4rt.ArenaScratchPtrs{}
		bias:     &infra.LogitBiasState{}
		aux_ring: &infra.AuxH2dRing{}
		streams:  cuda.StreamPair{
			compute: stream
		}
	}
	m.nc.scratch.logits_f16_buf = d_f16
	m.nc.scratch.logits_f32_buf = unsafe { &f32(d_f32) }
	d_out := unsafe { &i32(u64(d_arena) + u64(can_bytes)) }
	defer {
		_ := cuda.stream_synchronize(stream)
		if m.ptrs.d_bitmask != unsafe { nil } {
			cuda.free_device(voidptr(m.ptrs.d_bitmask))
		}
		if m.bias.d_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.bias.d_ids))
		}
		if m.bias.d_deltas != unsafe { nil } {
			cuda.free_device(voidptr(m.bias.d_deltas))
		}
		if m.bias.ids_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.bias.ids_pinned)
		}
		if m.bias.deltas_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.bias.deltas_pinned)
		}
		for i := 0; i < m.aux_ring.pinned.len; i++ {
			if m.aux_ring.pinned[i] != unsafe { nil } {
				cuda.free_host_pinned(m.aux_ring.pinned[i])
			}
			if m.aux_ring.ev[i] != unsafe { nil } {
				cuda.event_destroy(m.aux_ring.ev[i])
			}
		}
		cuda.free_device(d_arena)
		cuda.free_device(d_f32)
		cuda.free_device(d_f16)
		cuda.stream_destroy(stream)
	}

	// Non-zero FP16 logits: row r peaks unmasked at 5+r; target_r has +2.0 and decoy has -1.0.
	targets := [17, 23, 39, 51]
	mut h_f16 := []u16{len: rows * vocab}
	for r := 0; r < rows; r++ {
		for v := 0; v < vocab; v++ {
			base := f32(-1.5) + f32(v % 7) * f32(0.1)
			h_f16[r * vocab + v] = nc_vb_f32_to_f16(base)
		}
		h_f16[r * vocab + (5 + r)] = nc_vb_f32_to_f16(f32(6.0))
		h_f16[r * vocab + targets[r]] = nc_vb_f32_to_f16(f32(2.0))
		decoy := (targets[r] + 1) % vocab
		h_f16[r * vocab + decoy] = nc_vb_f32_to_f16(f32(-1.0))
	}
	assert cuda.memcpy_sync(d_f16, voidptr(h_f16.data), f16_bytes,
		cuda.cuda_memcpy_host_to_device) == 0

	// 1. Control without bitmask or bias: all 4 rows pick unmasked peak 5+r.
	base_batch := infra.ForwardBatch{
		sample_last_n: sample_n
		temperature:   0.0
		rep_penalty:   1.0
		top_p:         1.0
		want_logprobs: false
	}
	nc_vb_poison_arena(stream, d_arena, sample_n, can_bytes, can_val)
	m.sample_nemochonk_logits_gpu_to(sample_n, vocab, &base_batch, d_out,
		unsafe { &f32(nil) }, 0, stream) or {
		assert false, 'control sample_nemochonk_logits_gpu_to failed: ${err}'
		return
	}
	ctrl_toks := nc_vb_read_tokens_checked(stream, d_arena, sample_n, can_bytes, can_val)
	assert ctrl_toks.len == sample_n
	assert ctrl_toks == [i32(5), 6, 7, 8]

	// 2. Per-row token_bitmask (want_logprobs=false, candidate_token_ids=[]):
	//    every row must select its own allowed target rather than 5+r or collapsing to len=1.
	mut bitmask := []u32{len: sample_n * bm_words, init: u32(0)}
	for r := 0; r < sample_n; r++ {
		t := targets[r]
		d := (t + 1) % vocab
		bitmask[r * bm_words + (t >> 5)] |= u32(1) << u32(t & 31)
		bitmask[r * bm_words + (d >> 5)] |= u32(1) << u32(d & 31)
	}
	mask_batch := infra.ForwardBatch{
		sample_last_n:       sample_n
		temperature:         0.0
		rep_penalty:         1.0
		top_p:               1.0
		want_logprobs:       false
		candidate_token_ids: []u32{}
		token_bitmask:       bitmask
	}
	nc_vb_poison_arena(stream, d_arena, sample_n, can_bytes, can_val)
	m.sample_nemochonk_logits_gpu_to(sample_n, vocab, &mask_batch, d_out,
		unsafe { &f32(nil) }, 0, stream) or {
		assert false, 'bitmask sample_nemochonk_logits_gpu_to failed: ${err}'
		return
	}
	mask_toks := nc_vb_read_tokens_checked(stream, d_arena, sample_n, can_bytes, can_val)
	assert mask_toks.len == sample_n
	assert mask_toks == [i32(17), 23, 39, 51]

	// 3. Logit bias alone (want_logprobs=false): boosts token 42 above every row's 6.0 peak.
	bias_batch := infra.ForwardBatch{
		sample_last_n: sample_n
		temperature:   0.0
		rep_penalty:   1.0
		top_p:         1.0
		want_logprobs: false
		logit_bias:    {
			42: f32(25.0)
		}
	}
	nc_vb_poison_arena(stream, d_arena, sample_n, can_bytes, can_val)
	m.sample_nemochonk_logits_gpu_to(sample_n, vocab, &bias_batch, d_out,
		unsafe { &f32(nil) }, 0, stream) or {
		assert false, 'bias sample_nemochonk_logits_gpu_to failed: ${err}'
		return
	}
	bias_toks := nc_vb_read_tokens_checked(stream, d_arena, sample_n, can_bytes, can_val)
	assert bias_toks.len == sample_n
	assert bias_toks == [i32(42), 42, 42, 42]

	// 4. Combined bitmask + logit_bias on a masked-out token (42): -inf + 50.0 stays masked.
	combo_batch := infra.ForwardBatch{
		sample_last_n:       sample_n
		temperature:         0.0
		rep_penalty:         1.0
		top_p:               1.0
		want_logprobs:       false
		candidate_token_ids: []u32{}
		token_bitmask:       bitmask
		logit_bias:          {
			42: f32(50.0)
		}
	}
	nc_vb_poison_arena(stream, d_arena, sample_n, can_bytes, can_val)
	m.sample_nemochonk_logits_gpu_to(sample_n, vocab, &combo_batch, d_out,
		unsafe { &f32(nil) }, 0, stream) or {
		assert false, 'combo sample_nemochonk_logits_gpu_to failed: ${err}'
		return
	}
	combo_toks := nc_vb_read_tokens_checked(stream, d_arena, sample_n, can_bytes, can_val)
	assert combo_toks.len == sample_n
	assert combo_toks == [i32(17), 23, 39, 51]
}

fn test_nemochonk_leviathan_early_reject_tail_and_nan_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	rows := 4
	vocab := 64
	can_bytes := 256
	can_val := u8(0xa5)

	stream := cuda.stream_create_non_blocking()
	assert stream != unsafe { nil }
	f16_bytes := u64(rows * vocab * 2)
	f32_bytes := u64(vocab * 4)
	arena_bytes := u64(can_bytes + rows * 4 + can_bytes)
	d_f16 := cuda.malloc_device(f16_bytes) or {
		cuda.stream_destroy(stream)
		assert false, 'malloc_device(f16) failed: ${err}'
		return
	}
	d_f32 := cuda.malloc_device(f32_bytes) or {
		cuda.free_device(d_f16)
		cuda.stream_destroy(stream)
		assert false, 'malloc_device(f32) failed: ${err}'
		return
	}
	d_arena := cuda.malloc_device(arena_bytes) or {
		cuda.free_device(d_f32)
		cuda.free_device(d_f16)
		cuda.stream_destroy(stream)
		assert false, 'malloc_device(arena) failed: ${err}'
		return
	}
	mut m := NemoChonkEngine{
		ptrs:     &q4rt.ArenaScratchPtrs{}
		bias:     &infra.LogitBiasState{}
		aux_ring: &infra.AuxH2dRing{}
		streams:  cuda.StreamPair{
			compute: stream
		}
	}
	m.cfg.spec_leviathan_enabled = true
	m.nc.scratch.logits_f16_buf = d_f16
	m.nc.scratch.logits_f32_buf = unsafe { &f32(d_f32) }
	d_out := unsafe { &i32(u64(d_arena) + u64(can_bytes)) }
	defer {
		_ := cuda.stream_synchronize(stream)
		if m.ptrs.d_lev_draft != unsafe { nil } {
			cuda.free_device(voidptr(m.ptrs.d_lev_draft))
		}
		if m.ptrs.d_lev_acc != unsafe { nil } {
			cuda.free_device(voidptr(m.ptrs.d_lev_acc))
		}
		if m.ptrs.d_bitmask != unsafe { nil } {
			cuda.free_device(voidptr(m.ptrs.d_bitmask))
		}
		if m.bias.d_ids != unsafe { nil } {
			cuda.free_device(voidptr(m.bias.d_ids))
		}
		if m.bias.d_deltas != unsafe { nil } {
			cuda.free_device(voidptr(m.bias.d_deltas))
		}
		if m.bias.ids_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.bias.ids_pinned)
		}
		if m.bias.deltas_pinned != unsafe { nil } {
			cuda.free_host_pinned(m.bias.deltas_pinned)
		}
		for i := 0; i < m.aux_ring.pinned.len; i++ {
			if m.aux_ring.pinned[i] != unsafe { nil } {
				cuda.free_host_pinned(m.aux_ring.pinned[i])
			}
			if m.aux_ring.ev[i] != unsafe { nil } {
				cuda.event_destroy(m.aux_ring.ev[i])
			}
		}
		cuda.free_device(d_arena)
		cuda.free_device(d_f32)
		cuda.free_device(d_f16)
		cuda.stream_destroy(stream)
	}

	// Case A: early rejection at row 0; draft0=5 has logit -100 while token 17 has +10.
	draft_toks := [i32(5), 6, 7]
	mut h_f16 := []u16{len: rows * vocab}
	for r := 0; r < rows; r++ {
		for v := 0; v < vocab; v++ {
			h_f16[r * vocab + v] = nc_vb_f32_to_f16(f32(-10.0) + f32(v % 5) * f32(0.1))
		}
		h_f16[r * vocab + 17] = nc_vb_f32_to_f16(f32(10.0))
	}
	h_f16[int(draft_toks[0])] = nc_vb_f32_to_f16(f32(-100.0))
	assert cuda.memcpy_sync(d_f16, voidptr(h_f16.data), f16_bytes,
		cuda.cuda_memcpy_host_to_device) == 0

	lev_batch := infra.ForwardBatch{
		is_prefill:          false
		sample_last_n:       rows
		temperature:         0.7
		rep_penalty:         1.0
		top_p:               1.0
		verify_draft_tokens: draft_toks
	}
	assert m.can_nc_leviathan_verify(rows, &lev_batch, 0, unsafe { &f32(nil) })
	nc_vb_poison_arena(stream, d_arena, rows, can_bytes, can_val)
	lev_meta := m.sample_nemochonk_leviathan_to(rows, vocab, &lev_batch, d_out, stream) or {
		assert false, 'early-reject sample_nemochonk_leviathan_to failed: ${err}'
		return
	}
	assert lev_meta.leviathan_used
	assert lev_meta.leviathan_accepted == 0
	assert lev_meta.leviathan_bonus >= 0
	assert lev_meta.leviathan_bonus != draft_toks[0]
	out_tokens := nc_vb_read_tokens_checked(stream, d_arena, rows, can_bytes, can_val)
	assert out_tokens.len == rows
	assert out_tokens[0] == lev_meta.leviathan_bonus
	assert out_tokens[1] == -1
	assert out_tokens[2] == -1
	assert out_tokens[3] == -1
	validate_nc_forward_out_tokens(out_tokens, lev_meta) or {
		assert false, 'validate_nc_forward_out_tokens rejected valid early-reject output: ${err}'
	}

	// Case B: all-NaN bonus row 0 (FP16 quiet NaN 0x7e00) must fail closed on sentinel -1.
	for v := 0; v < vocab; v++ {
		h_f16[v] = u16(0x7e00)
	}
	assert cuda.memcpy_sync(d_f16, voidptr(h_f16.data), f16_bytes,
		cuda.cuda_memcpy_host_to_device) == 0
	nc_vb_poison_arena(stream, d_arena, rows, can_bytes, can_val)
	mut nan_err := ''
	if _ := m.sample_nemochonk_leviathan_to(rows, vocab, &lev_batch, d_out, stream) {
		assert false, 'all-NaN bonus row must fail closed'
	} else {
		nan_err = err.msg()
	}
	assert nan_err.contains('invalid bonus sentinel token -1'), 'unexpected error: ${nan_err}'
	nan_toks := nc_vb_read_tokens_checked(stream, d_arena, rows, can_bytes, can_val)
	assert nan_toks[0] == -1
	assert nan_toks[1] == -1
	assert nan_toks[2] == -1
	assert nan_toks[3] == -1
}
