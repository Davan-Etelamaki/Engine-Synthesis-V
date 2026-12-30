module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.gpu_weights

// gct_f32_to_bf16 converts an FP32 value to IEEE BF16 with round-to-nearest-even.
fn gct_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

// gct_bf16_to_f32 widens an IEEE BF16 bit pattern to FP32.
fn gct_bf16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

// gct_checked_bf16_bytes computes checked byte size for rows * cols BF16 elements.
fn gct_checked_bf16_bytes(rows int, cols int) !u64 {
	if rows <= 0 || cols <= 0 {
		return error('gpu_te_clip_t5: invalid dims rows=${rows} cols=${cols}')
	}
	elems := core.checked_mul_u64(u64(rows), u64(cols))!
	return core.checked_mul_u64(elems, u64(2))!
}

// gct_alloc_bf16 allocates a BF16 device buffer for rows * cols elements.
fn gct_alloc_bf16(rows int, cols int) !(voidptr, u64) {
	bytes := gct_checked_bf16_bytes(rows, cols)!
	ptr := cuda.malloc_device(bytes)!
	return ptr, bytes
}

// gct_ptr_off returns base + byte_off.
fn gct_ptr_off(base voidptr, byte_off u64) voidptr {
	return unsafe { voidptr(u64(base) + byte_off) }
}

// gct_sync_h2d uploads host bytes to device on stream and synchronizes.
fn gct_sync_h2d(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if bytes == 0 {
		return
	}
	rc := cuda.memcpy_async(dst, src, bytes, cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		return error('${label}: H2D memcpy failed rc=${rc}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('${label}: stream sync after H2D failed rc=${rc_sync}')
	}
}

// gct_sync_d2h synchronizes stream and downloads device bytes to host.
fn gct_sync_d2h(dst voidptr, src voidptr, bytes u64, stream cuda.Stream, label string) ! {
	if bytes == 0 {
		return
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('${label}: stream sync before D2H failed rc=${rc_sync}')
	}
	rc := cuda.memcpy_sync(dst, src, bytes, cuda.cuda_memcpy_device_to_host)
	if rc != 0 {
		return error('${label}: D2H memcpy failed rc=${rc}')
	}
}

// gct_dtype_upper returns normalized uppercase dtype string.
fn gct_dtype_upper(dtype string) string {
	return dtype.trim_space().to_upper()
}

// gct_find_dense finds the first matching dense tensor among candidate keys.
fn gct_find_dense(w &gpu_weights.GpuModelWeights, candidates []string) ?gpu_weights.GpuTensorBuf {
	for k in candidates {
		if buf := w.dense_tensors[k] {
			return buf
		}
	}
	return none
}

// gct_require_dense resolves a required dense tensor from candidate keys or fails loudly.
fn gct_require_dense(w &gpu_weights.GpuModelWeights, candidates []string, label string) !gpu_weights.GpuTensorBuf {
	if buf := gct_find_dense(w, candidates) {
		if buf.dev_ptr == unsafe { nil } {
			return error('gpu_te_clip_t5: dense tensor ${buf.name} (${label}) has nil dev_ptr')
		}
		return buf
	}
	return error('gpu_te_clip_t5: missing required dense tensor for ${label} (tried: ${candidates.join(', ')})')
}

// gct_find_exl3 finds the first matching EXL3 quantized linear layer among candidate keys.
fn gct_find_exl3(w &gpu_weights.GpuModelWeights, candidates []string) ?gpu_weights.GpuExl3Layer {
	for k in candidates {
		if layer := w.exl3_layers[k] {
			return layer
		}
	}
	return none
}

// gct_prefixed_keys prepends prefix (if non-empty) ahead of unprefixed candidates.
fn gct_prefixed_keys(prefix string, suffixes []string) []string {
	clean := prefix.trim_space().trim_right('.')
	mut out := []string{cap: suffixes.len * 2}
	if clean.len > 0 {
		for s in suffixes {
			out << '${clean}.${s}'
		}
	}
	for s in suffixes {
		out << s
	}
	return out
}

// gct_tensor_as_bf16 ensures a dense tensor is available in BF16 on device.
// Returns (ptr, must_free). Caller must free ptr when must_free is true.
fn gct_tensor_as_bf16(buf &gpu_weights.GpuTensorBuf, expected_elems u64, label string, stream cuda.Stream) !(voidptr, bool) {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_te_clip_t5: tensor ${buf.name} (${label}) has nil dev_ptr')
	}
	dt := gct_dtype_upper(buf.dtype)
	elem_bytes := match dt {
		'BF16', 'BFLOAT16', 'F16', 'FP16', 'FLOAT16' { u64(2) }
		'F32', 'FP32', 'FLOAT32' { u64(4) }
		else {
			return error('gpu_te_clip_t5: unsupported dtype ${buf.dtype} for ${buf.name} (${label})')
		}
	}
	need_bytes := core.checked_mul_u64(expected_elems, elem_bytes)!
	if buf.bytes < need_bytes {
		return error('gpu_te_clip_t5: tensor ${buf.name} (${label}) too small (${buf.bytes} < ${need_bytes})')
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr, false
	}
	out_bytes := core.checked_mul_u64(expected_elems, u64(2))!
	d_bf16 := cuda.malloc_device(out_bytes)!
	if dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16' {
		rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_bf16, i64(expected_elems), 1, stream)
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('gpu_te_clip_t5: F16->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
		}
		return d_bf16, true
	}
	rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, i64(expected_elems), 1, stream)
	if rc != 0 {
		cuda.free_device(d_bf16)
		return error('gpu_te_clip_t5: F32->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
	}
	return d_bf16, true
}

struct GctBufSlot {
mut:
	ptr    voidptr
	cap    u64
	stream cuda.Stream
}

fn (mut s GctBufSlot) ensure_on_stream(bytes u64, stream cuda.Stream) !voidptr {
	if stream != unsafe { nil } {
		s.stream = stream
	}
	if bytes == 0 {
		return unsafe { nil }
	}
	if s.ptr != unsafe { nil } && s.cap >= bytes {
		return s.ptr
	}
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'GctBufSlot.ensure')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
	p := cuda.malloc_device(bytes)!
	s.ptr = p
	s.cap = bytes
	return p
}

fn (mut s GctBufSlot) free() {
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'GctBufSlot.free')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
}

struct GctCastScratch {
mut:
	cast_w    GctBufSlot
	cast_b    GctBufSlot
	cast_ln_w GctBufSlot
	cast_ln_b GctBufSlot
}

fn (mut sc GctCastScratch) set_stream(stream cuda.Stream) {
	sc.cast_w.stream = stream
	sc.cast_b.stream = stream
	sc.cast_ln_w.stream = stream
	sc.cast_ln_b.stream = stream
}

fn (mut sc GctCastScratch) free() {
	sc.cast_w.free()
	sc.cast_b.free()
	sc.cast_ln_w.free()
	sc.cast_ln_b.free()
}

// gct_tensor_as_bf16_into ensures a dense tensor is available in BF16 on device,
// casting F16/F32 into the caller-provided grow-only scratch slot (zero per-layer churn).
fn gct_tensor_as_bf16_into(buf &gpu_weights.GpuTensorBuf, expected_elems u64, label string, mut slot GctBufSlot, stream cuda.Stream) !voidptr {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_te_clip_t5: tensor ${buf.name} (${label}) has nil dev_ptr')
	}
	dt := gct_dtype_upper(buf.dtype)
	elem_bytes := match dt {
		'BF16', 'BFLOAT16', 'F16', 'FP16', 'FLOAT16' { u64(2) }
		'F32', 'FP32', 'FLOAT32' { u64(4) }
		else {
			return error('gpu_te_clip_t5: unsupported dtype ${buf.dtype} for ${buf.name} (${label})')
		}
	}
	need_bytes := core.checked_mul_u64(expected_elems, elem_bytes)!
	if buf.bytes < need_bytes {
		return error('gpu_te_clip_t5: tensor ${buf.name} (${label}) too small (${buf.bytes} < ${need_bytes})')
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr
	}
	out_bytes := core.checked_mul_u64(expected_elems, u64(2))!
	d_bf16 := slot.ensure_on_stream(out_bytes, stream)!
	if dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16' {
		rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_bf16, i64(expected_elems), 1, stream)
		if rc != 0 {
			return error('gpu_te_clip_t5: F16->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
		}
		return d_bf16
	}
	rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, i64(expected_elems), 1, stream)
	if rc != 0 {
		return error('gpu_te_clip_t5: F32->BF16 cast failed for ${buf.name} (${label}) rc=${rc}')
	}
	return d_bf16
}

// gct_run_linear runs either an EXL3 quantized linear layer or a dense linear
// layer (with optional bias) into BF16 out[rows, out_dim].
fn gct_run_linear(mut w gpu_weights.GpuModelWeights, prefix string, base_keys []string, x_bf16 voidptr, out_bf16 voidptr, rows int, in_dim int, out_dim int, require_bias bool, label string, mut cast_sc GctCastScratch, stream cuda.Stream) ! {
	if rows <= 0 || in_dim <= 0 || out_dim <= 0 {
		return error('gpu_te_clip_t5: invalid linear dims (${rows}, ${in_dim}, ${out_dim}) for ${label}')
	}
	layer_keys := gct_prefixed_keys(prefix, base_keys)
	mut bias_keys := []string{cap: layer_keys.len}
	for k in layer_keys {
		bias_keys << '${k}.bias'
	}
	mut wt_keys := []string{cap: layer_keys.len * 2}
	for k in layer_keys {
		wt_keys << '${k}.weight'
		wt_keys << k
	}

	mut d_bias := voidptr(unsafe { nil })
	if b_buf := gct_find_dense(w, bias_keys) {
		d_bias = gct_tensor_as_bf16_into(&b_buf, u64(out_dim), '${label}.bias', mut cast_sc.cast_b,
			stream)!
	} else if require_bias {
		return error('gpu_te_clip_t5: missing required bias for ${label} (tried: ${bias_keys.join(', ')})')
	}

	if exl := gct_find_exl3(w, layer_keys) {
		gpu_weights.gpu_linear_bf16(x_bf16, exl, none, out_bf16, rows, in_dim, out_dim, mut w,
			[]gpu_weights.GpuLoraAdapter{}, stream)!
		if d_bias != unsafe { nil } {
			rc := cuda.diff_add_bias_bf16(out_bf16, d_bias, out_bf16, rows, out_dim, 1,
				f32(1.0), stream)
			if rc != 0 {
				return error('gpu_te_clip_t5: bias add failed for ${label} rc=${rc}')
			}
		}
		return
	}

	w_buf := gct_require_dense(w, wt_keys, '${label}.weight')!
	w_elems := core.checked_mul_u64(u64(out_dim), u64(in_dim))!
	w_bf16 := gct_tensor_as_bf16_into(&w_buf, w_elems, '${label}.weight', mut cast_sc.cast_w,
		stream)!
	rc := cuda.diff_linear_bf16(x_bf16, w_bf16, d_bias, out_bf16, rows, in_dim, out_dim, stream)
	if rc != 0 {
		return error('gpu_te_clip_t5: diff_linear_bf16 failed for ${label} rc=${rc}')
	}
}

// gct_validate_token_ids checks non-empty token_ids and vocab bounds.
fn gct_validate_token_ids(token_ids []int, vocab_size int, label string) ! {
	if token_ids.len == 0 {
		return error('${label}: token_ids must not be empty')
	}
	for i, tid in token_ids {
		if tid < 0 || tid >= vocab_size {
			return error('${label}: token_id[${i}]=${tid} out of vocab range [0, ${vocab_size})')
		}
	}
}

// gct_embed_and_patch looks up BF16 token embeddings on GPU via diff_embed_lookup_bf16
// and immutably splices any validated PromptEmbeddingPatch vectors into a new buffer.
// Never mutates the base embedding table. Returns (dev_ptr, out_seq_len, out_bytes).
fn gct_embed_and_patch(embed_bf16 voidptr, vocab_size int, hidden_dim int, token_ids []int, emb_patch &core.PromptEmbeddingPatch, label string, stream cuda.Stream) !(voidptr, int, u64) {
	base_len := token_ids.len
	mut ids32 := []i32{len: base_len}
	for i, tid in token_ids {
		ids32[i] = i32(tid)
	}
	ids_bytes := core.checked_mul_u64(u64(ids32.len), u64(sizeof(i32)))!
	d_ids := cuda.malloc_device(ids_bytes)!
	defer {
		cuda.free_device(d_ids)
	}
	gct_sync_h2d(d_ids, ids32.data, ids_bytes, stream, '${label}.ids')!

	d_base, base_bytes := gct_alloc_bf16(base_len, hidden_dim)!
	mut keep_base := false
	defer {
		if !keep_base && d_base != unsafe { nil } {
			cuda.free_device(d_base)
		}
	}
	rc_lu := cuda.diff_embed_lookup_bf16(unsafe { &i32(d_ids) }, embed_bf16, d_base, base_len,
		hidden_dim, vocab_size, stream)
	if rc_lu != 0 {
		return error('${label}: diff_embed_lookup_bf16 failed rc=${rc_lu}')
	}

	if emb_patch == unsafe { nil } || emb_patch.slices.len == 0 {
		keep_base = true
		return d_base, base_len, base_bytes
	}
	if emb_patch.hidden_dim != hidden_dim {
		return error('${label}: textual inversion hidden dim mismatch patch=${emb_patch.hidden_dim} encoder=${hidden_dim}')
	}

	mut positions := []int{len: emb_patch.slices.len}
	mut base_bf16 := []u16{len: base_len * hidden_dim}
	gct_sync_d2h(base_bf16.data, d_base, base_bytes, stream, '${label}.base_embeds')!
	mut base_f32 := []f32{len: base_bf16.len}
	for i, bv in base_bf16 {
		base_f32[i] = gct_bf16_to_f32(bv)
	}
	for i, sl in emb_patch.slices {
		if sl.hidden_dim != hidden_dim {
			return error('${label}: textual inversion slice ${sl.trigger} dim mismatch got=${sl.hidden_dim} expected=${hidden_dim}')
		}
		if sl.num_tokens <= 0 || sl.vectors.len != sl.num_tokens * hidden_dim {
			return error('${label}: textual inversion slice ${sl.trigger} invalid vector length ${sl.vectors.len}')
		}
		if !core.is_finite_f32(sl.weight) {
			return error('${label}: textual inversion slice ${sl.trigger} has non-finite weight')
		}
		cpu_arch_te.te_assert_all_finite(sl.vectors, '${label}.ti_slice.${sl.trigger}')!
		mut p := sl.token_pos
		if p < 0 {
			p = 0
		} else if p > base_len {
			p = base_len
		}
		positions[i] = p
	}
	spliced_f32, spliced_len := cpu_arch_te.te_splice_slices_at_positions(base_f32, base_len, hidden_dim,
		emb_patch.slices, positions)!
	mut spliced_bf16 := []u16{len: spliced_f32.len}
	for i, fv in spliced_f32 {
		spliced_bf16[i] = gct_f32_to_bf16(fv)
	}
	d_out, out_bytes := gct_alloc_bf16(spliced_len, hidden_dim)!
	gct_sync_h2d(d_out, spliced_bf16.data, out_bytes, stream, '${label}.spliced_embeds') or {
		cuda.free_device(d_out)
		return err
	}
	return d_out, spliced_len, out_bytes
}

// gct_clip_ln_keys builds candidate dense tensor keys for a CLIP LayerNorm parameter.
fn gct_clip_ln_keys(prefix string, li int, norm_idx int, param string) []string {
	return gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.layer_norm${norm_idx}.${param}',
		'encoder.layers.${li}.layer_norm${norm_idx}.${param}',
		'layers.${li}.layer_norm${norm_idx}.${param}',
		'layer_norm${norm_idx}.${param}',
		'ln${norm_idx}.${param}',
	])
}

// gct_clip_run_layer executes one causal CLIP transformer layer on device BF16 buffers.
fn gct_clip_run_layer(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch_te.ClipEncoderConfig, prefix string, li int, x_ptr voidptr, norm_ptr voidptr, q_ptr voidptr, k_ptr voidptr, v_ptr voidptr, attn_ptr voidptr, fc1_ptr voidptr, seq_len int, mut cast_sc GctCastScratch, stream cuda.Stream) ! {
	h := cfg.hidden_size
	nh := cfg.num_heads
	hd := cfg.head_dim
	inter := cfg.intermediate_size
	eps := cfg.layer_norm_eps
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))
	tag := 'clip.layer[${li}]'

	ln1_w_buf := gct_require_dense(w, gct_clip_ln_keys(prefix, li, 1, 'weight'), '${tag}.ln1_w')!
	ln1_b_buf := gct_require_dense(w, gct_clip_ln_keys(prefix, li, 1, 'bias'), '${tag}.ln1_b')!
	ln1_w := gct_tensor_as_bf16_into(&ln1_w_buf, u64(h), '${tag}.ln1_w', mut cast_sc.cast_ln_w,
		stream)!
	ln1_b := gct_tensor_as_bf16_into(&ln1_b_buf, u64(h), '${tag}.ln1_b', mut cast_sc.cast_ln_b,
		stream)!
	rc_ln1 := cuda.diff_layernorm_bf16(x_ptr, ln1_w, ln1_b, norm_ptr, seq_len, h, eps, stream)
	if rc_ln1 != 0 {
		return error('gpu_clip_encode_prompt: ${tag} ln1 failed rc=${rc_ln1}')
	}

	q_keys := gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.self_attn.q_proj',
		'encoder.layers.${li}.self_attn.q_proj',
		'layers.${li}.self_attn.q_proj',
		'self_attn.q_proj',
	])
	k_keys := gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.self_attn.k_proj',
		'encoder.layers.${li}.self_attn.k_proj',
		'layers.${li}.self_attn.k_proj',
		'self_attn.k_proj',
	])
	v_keys := gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.self_attn.v_proj',
		'encoder.layers.${li}.self_attn.v_proj',
		'layers.${li}.self_attn.v_proj',
		'self_attn.v_proj',
	])
	o_keys := gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.self_attn.out_proj',
		'encoder.layers.${li}.self_attn.out_proj',
		'layers.${li}.self_attn.out_proj',
		'self_attn.out_proj',
	])
	gct_run_linear(mut w, '', q_keys, norm_ptr, q_ptr, seq_len, h, h, true, '${tag}.q_proj',
		mut cast_sc, stream)!
	gct_run_linear(mut w, '', k_keys, norm_ptr, k_ptr, seq_len, h, h, true, '${tag}.k_proj',
		mut cast_sc, stream)!
	gct_run_linear(mut w, '', v_keys, norm_ptr, v_ptr, seq_len, h, h, true, '${tag}.v_proj',
		mut cast_sc, stream)!

	rc_sdpa := cuda.diff_gqa_sdpa_bf16(q_ptr, k_ptr, v_ptr, attn_ptr, seq_len, seq_len, nh,
		nh, hd, 1, sm_scale, stream)
	if rc_sdpa != 0 {
		return error('gpu_clip_encode_prompt: ${tag} causal SDPA failed rc=${rc_sdpa}')
	}

	gct_run_linear(mut w, '', o_keys, attn_ptr, norm_ptr, seq_len, h, h, true, '${tag}.out_proj',
		mut cast_sc, stream)!
	rc_r1 := cuda.diff_add_bias_bf16(x_ptr, norm_ptr, x_ptr, seq_len, h, 0, f32(1.0), stream)
	if rc_r1 != 0 {
		return error('gpu_clip_encode_prompt: ${tag} attn residual add failed rc=${rc_r1}')
	}

	ln2_w_buf := gct_require_dense(w, gct_clip_ln_keys(prefix, li, 2, 'weight'), '${tag}.ln2_w')!
	ln2_b_buf := gct_require_dense(w, gct_clip_ln_keys(prefix, li, 2, 'bias'), '${tag}.ln2_b')!
	ln2_w := gct_tensor_as_bf16_into(&ln2_w_buf, u64(h), '${tag}.ln2_w', mut cast_sc.cast_ln_w,
		stream)!
	ln2_b := gct_tensor_as_bf16_into(&ln2_b_buf, u64(h), '${tag}.ln2_b', mut cast_sc.cast_ln_b,
		stream)!
	rc_ln2 := cuda.diff_layernorm_bf16(x_ptr, ln2_w, ln2_b, norm_ptr, seq_len, h, eps, stream)
	if rc_ln2 != 0 {
		return error('gpu_clip_encode_prompt: ${tag} ln2 failed rc=${rc_ln2}')
	}

	fc1_keys := gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.mlp.fc1',
		'encoder.layers.${li}.mlp.fc1',
		'layers.${li}.mlp.fc1',
		'mlp.fc1',
	])
	fc2_keys := gct_prefixed_keys(prefix, [
		'text_model.encoder.layers.${li}.mlp.fc2',
		'encoder.layers.${li}.mlp.fc2',
		'layers.${li}.mlp.fc2',
		'mlp.fc2',
	])
	gct_run_linear(mut w, '', fc1_keys, norm_ptr, fc1_ptr, seq_len, h, inter, true,
		'${tag}.fc1', mut cast_sc, stream)!
	act_kind := if cfg.quick_gelu { 2 } else { 1 }
	rc_act := cuda.diff_act_bf16(fc1_ptr, fc1_ptr, i64(seq_len) * i64(inter), act_kind, stream)
	if rc_act != 0 {
		return error('gpu_clip_encode_prompt: ${tag} act(${act_kind}) failed rc=${rc_act}')
	}
	gct_run_linear(mut w, '', fc2_keys, fc1_ptr, norm_ptr, seq_len, inter, h, true,
		'${tag}.fc2', mut cast_sc, stream)!
	rc_r2 := cuda.diff_add_bias_bf16(x_ptr, norm_ptr, x_ptr, seq_len, h, 0, f32(1.0), stream)
	if rc_r2 != 0 {
		return error('gpu_clip_encode_prompt: ${tag} mlp residual add failed rc=${rc_r2}')
	}
}

// gct_count_nonfinite_diag recounts non-finite BF16 elements for a single buffer on
// the error path (returns -1 if the diagnostic recount itself fails).
fn gct_count_nonfinite_diag(ptr voidptr, elems i64, d_nonfinite &int, stream cuda.Stream) int {
	if ptr == unsafe { nil } || d_nonfinite == unsafe { nil } || elems <= 0 {
		return 0
	}
	gpu_weights.reset_nonfinite_count(d_nonfinite, stream) or { return -1 }
	gpu_weights.check_finite_bf16_accum(ptr, elems, d_nonfinite, stream) or { return -1 }
	if cuda.stream_synchronize(stream) != 0 {
		return -1
	}
	mut host_count := int(0)
	if cuda.memcpy_sync(voidptr(&host_count), voidptr(d_nonfinite), u64(sizeof(int)),
		cuda.cuda_memcpy_device_to_host) != 0 {
		return -1
	}
	return host_count
}

// gct_format_clip_nonfinite_error formats diagnostic context when CLIP detects non-finite output.
pub fn gct_format_clip_nonfinite_error(base_msg string, hidden_nf int, pooled_nf int, clip_skip int, use_penultimate bool, need_pooled bool, seq_len int, eos_pos int, h int, pooled_dim int) string {
	return '${base_msg} (hidden_nf=${hidden_nf} pooled_nf=${pooled_nf} clip_skip=${clip_skip} use_penultimate=${use_penultimate} need_pooled=${need_pooled} seq_len=${seq_len} eos_pos=${eos_pos} h=${h} pooled_dim=${pooled_dim})'
}

// gpu_clip_encode_prompt_ext executes causal CLIP-L / CLIP-G text encoding on GPU
// with optional clip_skip / penultimate un-normed hidden-state capture for SDXL/SD3.5.
// When need_pooled is true, pooled output runs through final_layer_norm(eos) (+ optional text_projection).
// When need_pooled is false, d_pooled is skipped (returned as empty GpuTensorBuf) and any layers
// after target_layer are skipped when capturing an earlier hidden state.
pub fn gpu_clip_encode_prompt_ext(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch_te.ClipEncoderConfig, token_ids []int, emb_patch &core.PromptEmbeddingPatch, prefix string, clip_skip int, use_penultimate bool, need_pooled bool, d_nonfinite &int, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, gpu_weights.GpuTensorBuf) {
	if cfg == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_clip_encode_prompt: cfg and d_nonfinite must be non-nil')
	}
	cpu_arch_te.clip_validate_config(cfg)!
	gct_validate_token_ids(token_ids, cfg.vocab_size, 'gpu_clip_encode_prompt')!

	h := cfg.hidden_size
	inter := cfg.intermediate_size
	max_pos := cfg.max_position_embeddings

	tok_emb_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'text_model.embeddings.token_embedding.weight',
		'embeddings.token_embedding.weight',
		'token_embedding.weight',
	]), 'clip.token_embedding')!
	tok_emb_bf16, free_tok_emb := gct_tensor_as_bf16(&tok_emb_buf, core.checked_mul_u64(u64(cfg.vocab_size),
		u64(h))!, 'clip.token_embedding', stream)!
	defer {
		if free_tok_emb && tok_emb_bf16 != unsafe { nil } {
			cuda.free_device(tok_emb_bf16)
		}
	}

	pos_emb_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'text_model.embeddings.position_embedding.weight',
		'embeddings.position_embedding.weight',
		'position_embedding.weight',
	]), 'clip.position_embedding')!
	pos_emb_bf16, free_pos_emb := gct_tensor_as_bf16(&pos_emb_buf, core.checked_mul_u64(u64(max_pos),
		u64(h))!, 'clip.position_embedding', stream)!
	defer {
		if free_pos_emb && pos_emb_bf16 != unsafe { nil } {
			cuda.free_device(pos_emb_bf16)
		}
	}

	d_spliced, spliced_len, _ := gct_embed_and_patch(tok_emb_bf16, cfg.vocab_size, h, token_ids,
		emb_patch, 'gpu_clip_encode_prompt', stream)!
	defer {
		cuda.free_device(d_spliced)
	}

	// Match CPU reference EOS tracking (first eos_token_id, shifted by inserted TI slices).
	mut eos_pos := token_ids.len - 1
	for i, tid in token_ids {
		if u32(tid) == cfg.eos_token_id {
			eos_pos = i
			break
		}
	}
	if emb_patch != unsafe { nil } && emb_patch.slices.len > 0 {
		mut shift := 0
		for sl in emb_patch.slices {
			if sl.token_pos <= eos_pos {
				shift += sl.num_tokens
			}
		}
		eos_pos += shift
	}

	mut seq_len := spliced_len
	d_x, x_bytes := gct_alloc_bf16(if seq_len > max_pos { max_pos } else { seq_len }, h)!
	mut own_x := true
	defer {
		if own_x && d_x != unsafe { nil } {
			cuda.free_device(d_x)
		}
	}
	row_bytes := gct_checked_bf16_bytes(1, h)!
	if seq_len > max_pos {
		prefix_bytes := gct_checked_bf16_bytes(max_pos - 1, h)!
		rc_p := cuda.memcpy_async(d_x, d_spliced, prefix_bytes, cuda.cuda_memcpy_device_to_device,
			stream)
		if rc_p != 0 {
			return error('gpu_clip_encode_prompt: cap prefix copy failed rc=${rc_p}')
		}
		src_last := gct_ptr_off(d_spliced, core.checked_mul_u64(u64(spliced_len - 1), row_bytes)!)
		dst_last := gct_ptr_off(d_x, prefix_bytes)
		rc_e := cuda.memcpy_async(dst_last, src_last, row_bytes, cuda.cuda_memcpy_device_to_device,
			stream)
		if rc_e != 0 {
			return error('gpu_clip_encode_prompt: cap EOS copy failed rc=${rc_e}')
		}
		seq_len = max_pos
		eos_pos = max_pos - 1
	} else {
		rc_c := cuda.memcpy_async(d_x, d_spliced, x_bytes, cuda.cuda_memcpy_device_to_device,
			stream)
		if rc_c != 0 {
			return error('gpu_clip_encode_prompt: embed copy failed rc=${rc_c}')
		}
	}
	if eos_pos < 0 || eos_pos >= seq_len {
		eos_pos = seq_len - 1
	}

	// Add positional embeddings [0..seq_len).
	rc_pos := cuda.diff_add_bias_bf16(d_x, pos_emb_bf16, d_x, seq_len, h, 0, f32(1.0), stream)
	if rc_pos != 0 {
		return error('gpu_clip_encode_prompt: position embedding add failed rc=${rc_pos}')
	}

	d_norm, _ := gct_alloc_bf16(seq_len, h)!
	defer {
		cuda.free_device(d_norm)
	}
	d_q, _ := gct_alloc_bf16(seq_len, h)!
	defer {
		cuda.free_device(d_q)
	}
	d_k, _ := gct_alloc_bf16(seq_len, h)!
	defer {
		cuda.free_device(d_k)
	}
	d_v, _ := gct_alloc_bf16(seq_len, h)!
	defer {
		cuda.free_device(d_v)
	}
	d_attn, _ := gct_alloc_bf16(seq_len, h)!
	defer {
		cuda.free_device(d_attn)
	}
	d_fc1, _ := gct_alloc_bf16(seq_len, inter)!
	defer {
		cuda.free_device(d_fc1)
	}

	mut cast_sc := GctCastScratch{}
	cast_sc.set_stream(stream)
	defer {
		cast_sc.free()
	}
	capture_layer := use_penultimate || clip_skip >= 2
	mut target_layer := -1
	if capture_layer {
		skip_n := if clip_skip >= 2 { clip_skip } else { 2 }
		target_layer = cfg.num_layers - skip_n
		if target_layer < 0 {
			target_layer = 0
		} else if target_layer >= cfg.num_layers {
			target_layer = cfg.num_layers - 1
		}
	}
	mut d_captured := voidptr(unsafe { nil })
	mut own_captured := false
	defer {
		if own_captured && d_captured != unsafe { nil } {
			cuda.free_device(d_captured)
		}
	}
	for li := 0; li < cfg.num_layers; li++ {
		if capture_layer && !need_pooled && li > target_layer {
			break
		}
		gct_clip_run_layer(mut w, cfg, prefix, li, d_x, d_norm, d_q, d_k, d_v, d_attn,
			d_fc1, seq_len, mut cast_sc, stream)!
		if capture_layer && li == target_layer {
			dc, _ := gct_alloc_bf16(seq_len, h)!
			d_captured = dc
			own_captured = true
			rc_cap := cuda.memcpy_async(d_captured, d_x, x_bytes, cuda.cuda_memcpy_device_to_device,
				stream)
			if rc_cap != 0 {
				return error('gpu_clip_encode_prompt: layer ${li} hidden capture failed rc=${rc_cap}')
			}
		}
	}

	need_final_ln_on_x := need_pooled || !capture_layer
	// SD1.5 clip_skip>=2 (use_penultimate=false) applies final_layer_norm to the skipped
	// hidden state; SDXL/SD3.5 (use_penultimate=true) keep raw penultimate states.
	need_final_ln_on_cap := capture_layer && !use_penultimate && d_captured != unsafe { nil }
	if need_final_ln_on_x || need_final_ln_on_cap {
		final_ln_w_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
			'text_model.final_layer_norm.weight',
			'final_layer_norm.weight',
		]), 'clip.final_layer_norm.weight')!
		final_ln_b_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
			'text_model.final_layer_norm.bias',
			'final_layer_norm.bias',
		]), 'clip.final_layer_norm.bias')!
		fln_w, free_fln_w := gct_tensor_as_bf16(&final_ln_w_buf, u64(h), 'clip.final_ln_w',
			stream)!
		defer {
			if free_fln_w && fln_w != unsafe { nil } {
				cuda.free_device(fln_w)
			}
		}
		fln_b, free_fln_b := gct_tensor_as_bf16(&final_ln_b_buf, u64(h), 'clip.final_ln_b',
			stream)!
		defer {
			if free_fln_b && fln_b != unsafe { nil } {
				cuda.free_device(fln_b)
			}
		}
		if need_final_ln_on_x {
			rc_fln := cuda.diff_layernorm_bf16(d_x, fln_w, fln_b, d_x, seq_len, h,
				cfg.layer_norm_eps, stream)
			if rc_fln != 0 {
				return error('gpu_clip_encode_prompt: final_layer_norm failed rc=${rc_fln}')
			}
		}
		if capture_layer && !use_penultimate && d_captured != unsafe { nil } {
			rc_cap_fln := cuda.diff_layernorm_bf16(d_captured, fln_w, fln_b, d_captured, seq_len,
				h, cfg.layer_norm_eps, stream)
			if rc_cap_fln != 0 {
				return error('gpu_clip_encode_prompt: final_layer_norm on clip_skip layer failed rc=${rc_cap_fln}')
			}
		}
	}

	mut d_eos := voidptr(unsafe { nil })
	mut own_eos := false
	defer {
		if own_eos && d_eos != unsafe { nil } {
			cuda.free_device(d_eos)
		}
	}
	mut d_pooled := voidptr(unsafe { nil })
	mut pooled_bytes := u64(0)
	mut pooled_dim := 0
	mut own_pooled := false
	defer {
		if own_pooled && d_pooled != unsafe { nil } {
			cuda.free_device(d_pooled)
		}
	}
	if need_pooled {
		de, eos_bytes := gct_alloc_bf16(1, h)!
		d_eos = de
		own_eos = true
		eos_src := gct_ptr_off(d_x, core.checked_mul_u64(u64(eos_pos), row_bytes)!)
		rc_eos := cuda.memcpy_async(d_eos, eos_src, row_bytes, cuda.cuda_memcpy_device_to_device,
			stream)
		if rc_eos != 0 {
			return error('gpu_clip_encode_prompt: EOS row extract failed rc=${rc_eos}')
		}
		if cfg.has_projection {
			pooled_dim = cfg.projection_dim
			dp, pb := gct_alloc_bf16(1, pooled_dim)!
			d_pooled = dp
			pooled_bytes = pb
			own_pooled = true
			proj_keys := gct_prefixed_keys(prefix, [
				'text_projection',
				'text_model.text_projection',
				'text_projection.weight',
			])
			gct_run_linear(mut w, '', proj_keys, d_eos, d_pooled, 1, h, pooled_dim, false,
				'clip.text_projection', mut cast_sc, stream)!
		} else {
			pooled_bytes = eos_bytes
			pooled_dim = h
			d_pooled = unsafe { d_eos }
		}
	}

	d_hidden_out := if capture_layer && d_captured != unsafe { nil } {
		d_captured
	} else {
		d_x
	}
	hidden_elems := i64(seq_len) * i64(h)
	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!
	gpu_weights.check_finite_bf16_accum(d_hidden_out, hidden_elems, d_nonfinite, stream)!
	if need_pooled {
		gpu_weights.check_finite_bf16_accum(d_pooled, i64(pooled_dim), d_nonfinite, stream)!
	}
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_clip_encode_prompt', stream) or {
		hidden_nf := gct_count_nonfinite_diag(d_hidden_out, hidden_elems, d_nonfinite, stream)
		pooled_nf := if need_pooled {
			gct_count_nonfinite_diag(d_pooled, i64(pooled_dim), d_nonfinite, stream)
		} else {
			0
		}
		return error(gct_format_clip_nonfinite_error(err.msg(), hidden_nf, pooled_nf, clip_skip,
			use_penultimate, need_pooled, seq_len, eos_pos, h, pooled_dim))
	}

	hidden_buf := gpu_weights.GpuTensorBuf{
		name:    'clip_hidden_states'
		dev_ptr: d_hidden_out
		bytes:   x_bytes
		dtype:   'BF16'
		shape:   [i64(seq_len), i64(h)]
	}
	pooled_buf := if need_pooled {
		gpu_weights.GpuTensorBuf{
			name:    'clip_pooled_output'
			dev_ptr: d_pooled
			bytes:   pooled_bytes
			dtype:   'BF16'
			shape:   [i64(1), i64(pooled_dim)]
		}
	} else {
		gpu_weights.GpuTensorBuf{}
	}
	if capture_layer && d_captured != unsafe { nil } {
		own_captured = false
	} else {
		own_x = false
	}
	if need_pooled {
		if cfg.has_projection {
			own_pooled = false
		} else {
			own_eos = false
		}
	}
	return hidden_buf, pooled_buf
}

// gct_t5_attention_with_rel_bias computes bidirectional unscaled T5 attention
// softmax(Q @ K^T + pos_bias) @ V entirely on device using diff_transpose_2d_bf16,
// cuBLAS BF16 TensorCore matmuls, and diff_softmax_rows_bf16 (zero host bounces).
fn gct_t5_attention_with_rel_bias(q_ptr voidptr, k_ptr voidptr, v_ptr voidptr, attn_ptr voidptr, d_pos_bias voidptr, seq_len int, num_heads int, head_dim int, d_qh voidptr, d_kh voidptr, d_vht voidptr, d_scores voidptr, d_attn_h voidptr, stream cuda.Stream) ! {
	inner := num_heads * head_dim
	q_row_pitch := core.checked_mul_u64(u64(inner), u64(2))!
	h_row_bytes := core.checked_mul_u64(u64(head_dim), u64(2))!
	head_qk_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(seq_len), u64(head_dim))!, u64(2))!
	head_s_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(seq_len), u64(seq_len))!, u64(2))!

	// Transpose full V [seq_len, inner] -> [inner, seq_len] on device!
	// Because inner = num_heads * head_dim, row (hi*head_dim + d) is already
	// contiguous length seq_len, matching [num_heads, head_dim, seq_len] layout exactly.
	rc_vt := cuda.diff_transpose_2d_bf16(v_ptr, d_vht, i32(seq_len), i32(inner), stream)
	if rc_vt != 0 {
		return error('gpu_t5_encode_prompt: V transpose failed rc=${rc_vt}')
	}

	// Pack Q and K into contiguous [num_heads, seq_len, head_dim] buffers and run Q_h @ K_h^T + bias + softmax.
	for hi := 0; hi < num_heads; hi++ {
		src_off := core.checked_mul_u64(u64(hi * head_dim), u64(2))!
		qh_dst := gct_ptr_off(d_qh, core.checked_mul_u64(u64(hi), head_qk_bytes)!)
		kh_dst := gct_ptr_off(d_kh, core.checked_mul_u64(u64(hi), head_qk_bytes)!)
		rc_q := cuda.memcpy_2d_async(qh_dst, h_row_bytes, gct_ptr_off(q_ptr, src_off),
			q_row_pitch, h_row_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
		if rc_q != 0 {
			return error('gpu_t5_encode_prompt: Q head pack failed rc=${rc_q}')
		}
		rc_k := cuda.memcpy_2d_async(kh_dst, h_row_bytes, gct_ptr_off(k_ptr, src_off),
			q_row_pitch, h_row_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
		if rc_k != 0 {
			return error('gpu_t5_encode_prompt: K head pack failed rc=${rc_k}')
		}
		s_dst := gct_ptr_off(d_scores, core.checked_mul_u64(u64(hi), head_s_bytes)!)
		rc_mm := cuda.diff_linear_bf16(qh_dst, kh_dst, unsafe { nil }, s_dst, seq_len,
			head_dim, seq_len, stream)
		if rc_mm != 0 {
			return error('gpu_t5_encode_prompt: T5 QK^T failed head=${hi} rc=${rc_mm}')
		}
		pb_dst := gct_ptr_off(d_pos_bias, core.checked_mul_u64(u64(hi), head_s_bytes)!)
		rc_sm := cuda.diff_softmax_rows_bf16(s_dst, pb_dst, s_dst, i32(seq_len), i32(seq_len),
			i32(seq_len), f32(1.0), stream)
		if rc_sm != 0 {
			return error('gpu_t5_encode_prompt: T5 fused bias+softmax failed head=${hi} rc=${rc_sm}')
		}
		vht_src := gct_ptr_off(d_vht, core.checked_mul_u64(u64(hi), head_qk_bytes)!)
		ah_dst := gct_ptr_off(d_attn_h, core.checked_mul_u64(u64(hi), head_qk_bytes)!)
		rc_pv := cuda.diff_linear_bf16(s_dst, vht_src, unsafe { nil }, ah_dst, seq_len,
			seq_len, head_dim, stream)
		if rc_pv != 0 {
			return error('gpu_t5_encode_prompt: T5 PV failed head=${hi} rc=${rc_pv}')
		}
		rc_sc := cuda.memcpy_2d_async(gct_ptr_off(attn_ptr, src_off), q_row_pitch, ah_dst,
			h_row_bytes, h_row_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device, stream)
		if rc_sc != 0 {
			return error('gpu_t5_encode_prompt: attn head scatter failed rc=${rc_sc}')
		}
	}
}

pub const t5_max_rel_bias_cache_entries = 16

fn gct_t5_rel_bias_sync_streams(stream cuda.Stream, owning_stream cuda.Stream, label string) {
	if stream != unsafe { nil } {
		core.sync_stream_log(stream, label)
	}
	if owning_stream != unsafe { nil } && owning_stream != stream {
		core.sync_stream_log(owning_stream, label)
	}
}

pub fn gct_t5_rel_bias_cache_put(mut w gpu_weights.GpuModelWeights, cache_key string, dev_ptr voidptr, pb_bytes u64, nh int, seq_len int, stream cuda.Stream) {
	if existing := w.t5_rel_bias_cache[cache_key] {
		if existing.dev_ptr != unsafe { nil } && existing.dev_ptr != dev_ptr {
			gct_t5_rel_bias_sync_streams(stream, w.fp8_stream, 't5.rel_bias_cache.replace')
			cuda.free_device(existing.dev_ptr)
		}
		if w.total_vram_bytes >= existing.bytes {
			w.total_vram_bytes -= existing.bytes
		} else {
			w.total_vram_bytes = 0
		}
	} else if w.t5_rel_bias_cache.len >= t5_max_rel_bias_cache_entries {
		mut evict_key := ''
		for k, _ in w.t5_rel_bias_cache {
			evict_key = k
			break
		}
		if evict_key.len > 0 {
			if ev := w.t5_rel_bias_cache[evict_key] {
				if ev.dev_ptr != unsafe { nil } {
					gct_t5_rel_bias_sync_streams(stream, w.fp8_stream, 't5.rel_bias_cache.evict')
					cuda.free_device(ev.dev_ptr)
				}
				if w.total_vram_bytes >= ev.bytes {
					w.total_vram_bytes -= ev.bytes
				} else {
					w.total_vram_bytes = 0
				}
			}
			w.t5_rel_bias_cache.delete(evict_key)
		}
	}
	w.t5_rel_bias_cache[cache_key] = gpu_weights.GpuTensorBuf{
		name:    cache_key
		dev_ptr: dev_ptr
		bytes:   pb_bytes
		dtype:   'BF16'
		shape:   [i64(nh), i64(seq_len), i64(seq_len)]
	}
	w.total_vram_bytes = core.checked_add_u64(w.total_vram_bytes, pb_bytes) or { w.total_vram_bytes }
}

// gct_t5_get_or_cache_rel_bias builds or returns a cached [num_heads, seq_len, seq_len]
// BF16 relative position bias buffer keyed by (rel_key, seq_len, num_heads, num_buckets, max_dist).
fn gct_t5_get_or_cache_rel_bias(mut w gpu_weights.GpuModelWeights, rel_buf &gpu_weights.GpuTensorBuf, cfg &cpu_arch_te.T5EncoderConfig, seq_len int, stream cuda.Stream) !voidptr {
	nh := cfg.num_heads
	nb := cfg.rel_bias_num_buckets
	cache_key := '${rel_buf.name}:${seq_len}:${nh}:${nb}:${cfg.rel_bias_max_distance}'
	pb_elems := core.checked_mul_u64(core.checked_mul_u64(u64(nh), u64(seq_len))!, u64(seq_len))!
	pb_bytes := core.checked_mul_u64(pb_elems, u64(2))!
	if cached := w.t5_rel_bias_cache[cache_key] {
		if cached.dev_ptr != unsafe { nil } && cached.bytes >= pb_bytes {
			return cached.dev_ptr
		}
	}
	pos_bias_bf16 := gct_t5_build_rel_bias_bf16(rel_buf, cfg, seq_len, stream)!
	d_pos_bias := cuda.malloc_device(pb_bytes)!
	gct_sync_h2d(d_pos_bias, pos_bias_bf16.data, pb_bytes, stream, 't5.pos_bias_h2d') or {
		cuda.free_device(d_pos_bias)
		return err
	}
	if w.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		w.fp8_stream = stream
	}
	gct_t5_rel_bias_cache_put(mut w, cache_key, d_pos_bias, pb_bytes, nh, seq_len, stream)
	return d_pos_bias
}

// gct_t5_build_rel_bias_bf16 builds [num_heads, seq_len, seq_len] BF16 relative position
// bias tensor matching text_encoder_clip_t5.v.
fn gct_t5_build_rel_bias_bf16(rel_buf &gpu_weights.GpuTensorBuf, cfg &cpu_arch_te.T5EncoderConfig, seq_len int, stream cuda.Stream) ![]u16 {
	nh := cfg.num_heads
	nb := cfg.rel_bias_num_buckets
	expected := nb * nh
	rb_bf16_ptr, free_rb := gct_tensor_as_bf16(rel_buf, u64(expected), 't5.rel_bias', stream)!
	defer {
		if free_rb && rb_bf16_ptr != unsafe { nil } {
			cuda.free_device(rb_bf16_ptr)
		}
	}
	rb_bytes := core.checked_mul_u64(u64(expected), u64(2))!
	mut rb_host := []u16{len: expected}
	gct_sync_d2h(rb_host.data, rb_bf16_ptr, rb_bytes, stream, 't5.rel_bias_d2h')!

	// Support both [num_buckets, num_heads] (HF T5 standard) layouts.
	mut out := []u16{len: nh * seq_len * seq_len}
	for qi := 0; qi < seq_len; qi++ {
		for ki := 0; ki < seq_len; ki++ {
			b := cpu_arch_te.te_relative_position_bucket(ki - qi, nb, cfg.rel_bias_max_distance)
			for hi := 0; hi < nh; hi++ {
				out[(hi * seq_len + qi) * seq_len + ki] = rb_host[b * nh + hi]
			}
		}
	}
	return out
}

// gct_t5_run_layer executes one bidirectional T5 encoder layer (RMSNorm, relative-bias
// self-attention, residual, RMSNorm, GeGLU wi_0/wi_1 -> wo, residual).
fn gct_t5_run_layer(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch_te.T5EncoderConfig, prefix string, li int, x_ptr voidptr, norm_ptr voidptr, q_ptr voidptr, k_ptr voidptr, v_ptr voidptr, attn_ptr voidptr, g0_ptr voidptr, g1_ptr voidptr, d_pos_bias voidptr, d_qh voidptr, d_kh voidptr, d_vht voidptr, d_scores voidptr, d_attn_h voidptr, seq_len int, mut cast_sc GctCastScratch, stream cuda.Stream) ! {
	h := cfg.hidden_size
	nh := cfg.num_heads
	hd := cfg.head_dim
	inner := nh * hd
	inter := cfg.intermediate_size
	eps := cfg.rms_eps
	tag := 't5.layer[${li}]'

	ln1_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'encoder.block.${li}.layer.0.layer_norm.weight',
		'block.${li}.layer.0.layer_norm.weight',
		'layers.${li}.layer.0.layer_norm.weight',
	]), '${tag}.ln1_w')!
	ln1_w := gct_tensor_as_bf16_into(&ln1_buf, u64(h), '${tag}.ln1_w', mut cast_sc.cast_ln_w,
		stream)!
	rc_ln1 := cuda.diff_rmsnorm_bf16(x_ptr, ln1_w, unsafe { nil }, unsafe { nil }, norm_ptr,
		seq_len, h, eps, 0, stream)
	if rc_ln1 != 0 {
		return error('gpu_t5_encode_prompt: ${tag} ln1 failed rc=${rc_ln1}')
	}

	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.0.SelfAttention.q',
		'block.${li}.layer.0.SelfAttention.q',
		'layers.${li}.layer.0.SelfAttention.q',
	], norm_ptr, q_ptr, seq_len, h, inner, false, '${tag}.q', mut cast_sc, stream)!
	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.0.SelfAttention.k',
		'block.${li}.layer.0.SelfAttention.k',
		'layers.${li}.layer.0.SelfAttention.k',
	], norm_ptr, k_ptr, seq_len, h, inner, false, '${tag}.k', mut cast_sc, stream)!
	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.0.SelfAttention.v',
		'block.${li}.layer.0.SelfAttention.v',
		'layers.${li}.layer.0.SelfAttention.v',
	], norm_ptr, v_ptr, seq_len, h, inner, false, '${tag}.v', mut cast_sc, stream)!

	gct_t5_attention_with_rel_bias(q_ptr, k_ptr, v_ptr, attn_ptr, d_pos_bias, seq_len, nh,
		hd, d_qh, d_kh, d_vht, d_scores, d_attn_h, stream)!

	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.0.SelfAttention.o',
		'block.${li}.layer.0.SelfAttention.o',
		'layers.${li}.layer.0.SelfAttention.o',
	], attn_ptr, norm_ptr, seq_len, inner, h, false, '${tag}.o', mut cast_sc, stream)!
	rc_r1 := cuda.diff_add_bias_bf16(x_ptr, norm_ptr, x_ptr, seq_len, h, 0, f32(1.0), stream)
	if rc_r1 != 0 {
		return error('gpu_t5_encode_prompt: ${tag} attn residual failed rc=${rc_r1}')
	}

	ln2_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'encoder.block.${li}.layer.1.layer_norm.weight',
		'block.${li}.layer.1.layer_norm.weight',
		'layers.${li}.layer.1.layer_norm.weight',
	]), '${tag}.ln2_w')!
	ln2_w := gct_tensor_as_bf16_into(&ln2_buf, u64(h), '${tag}.ln2_w', mut cast_sc.cast_ln_w,
		stream)!
	rc_ln2 := cuda.diff_rmsnorm_bf16(x_ptr, ln2_w, unsafe { nil }, unsafe { nil }, norm_ptr,
		seq_len, h, eps, 0, stream)
	if rc_ln2 != 0 {
		return error('gpu_t5_encode_prompt: ${tag} ln2 failed rc=${rc_ln2}')
	}

	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.1.DenseReluDense.wi_0',
		'block.${li}.layer.1.DenseReluDense.wi_0',
		'layers.${li}.layer.1.DenseReluDense.wi_0',
	], norm_ptr, g0_ptr, seq_len, h, inter, false, '${tag}.wi_0', mut cast_sc, stream)!
	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.1.DenseReluDense.wi_1',
		'block.${li}.layer.1.DenseReluDense.wi_1',
		'layers.${li}.layer.1.DenseReluDense.wi_1',
	], norm_ptr, g1_ptr, seq_len, h, inter, false, '${tag}.wi_1', mut cast_sc, stream)!
	rc_sw := cuda.diff_swiglu_bf16(g0_ptr, g1_ptr, g0_ptr, seq_len, inter, 1, stream)
	if rc_sw != 0 {
		return error('gpu_t5_encode_prompt: ${tag} GeGLU failed rc=${rc_sw}')
	}
	gct_run_linear(mut w, prefix, [
		'encoder.block.${li}.layer.1.DenseReluDense.wo',
		'block.${li}.layer.1.DenseReluDense.wo',
		'layers.${li}.layer.1.DenseReluDense.wo',
	], g0_ptr, norm_ptr, seq_len, inter, h, false, '${tag}.wo', mut cast_sc, stream)!
	rc_r2 := cuda.diff_add_bias_bf16(x_ptr, norm_ptr, x_ptr, seq_len, h, 0, f32(1.0), stream)
	if rc_r2 != 0 {
		return error('gpu_t5_encode_prompt: ${tag} mlp residual failed rc=${rc_r2}')
	}
}

// gpu_t5_encode_prompt executes full-graph bidirectional T5-XXL encoding on GPU
// (EXL3 or dense BF16/F16/F32 weights) with shared embedding lookup, immutable TI
// splicing, RMSNorm, relative-position-bias self-attention, GeGLU FFN, and final
// RMSNorm. Returns hidden_bf16 [seq_len, hidden_size]. Caller frees dev_ptr.
pub fn gpu_t5_encode_prompt(mut w gpu_weights.GpuModelWeights, cfg &cpu_arch_te.T5EncoderConfig, token_ids []int, emb_patch &core.PromptEmbeddingPatch, prefix string, d_nonfinite &int, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	if cfg == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_t5_encode_prompt: cfg and d_nonfinite must be non-nil')
	}
	cpu_arch_te.t5_validate_config(cfg)!
	gct_validate_token_ids(token_ids, cfg.vocab_size, 'gpu_t5_encode_prompt')!

	h := cfg.hidden_size
	nh := cfg.num_heads
	hd := cfg.head_dim
	inner := nh * hd
	inter := cfg.intermediate_size

	emb_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'shared.weight',
		'encoder.embed_tokens.weight',
		'embed_tokens.weight',
	]), 't5.shared')!
	emb_bf16 := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &emb_buf, false,
		core.checked_mul_u64(u64(cfg.vocab_size), u64(h))!, 't5.shared', stream)!

	rel_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight',
		'block.0.layer.0.SelfAttention.relative_attention_bias.weight',
		'layers.0.layer.0.SelfAttention.relative_attention_bias.weight',
		'relative_attention_bias.weight',
	]), 't5.relative_attention_bias')!

	d_spliced, spliced_len, _ := gct_embed_and_patch(emb_bf16, cfg.vocab_size, h, token_ids,
		emb_patch, 'gpu_t5_encode_prompt', stream)!
	defer {
		cuda.free_device(d_spliced)
	}

	seq_len := if spliced_len > cfg.max_length { cfg.max_length } else { spliced_len }
	d_x, x_bytes := gct_alloc_bf16(seq_len, h)!
	mut own_x := true
	defer {
		if own_x && d_x != unsafe { nil } {
			cuda.free_device(d_x)
		}
	}
	rc_cx := cuda.memcpy_async(d_x, d_spliced, x_bytes, cuda.cuda_memcpy_device_to_device, stream)
	if rc_cx != 0 {
		return error('gpu_t5_encode_prompt: input copy failed rc=${rc_cx}')
	}

	d_pos_bias := gct_t5_get_or_cache_rel_bias(mut w, &rel_buf, cfg, seq_len, stream)!

	d_norm, _ := gct_alloc_bf16(seq_len, h)!
	defer {
		cuda.free_device(d_norm)
	}
	d_q, _ := gct_alloc_bf16(seq_len, inner)!
	defer {
		cuda.free_device(d_q)
	}
	d_k, _ := gct_alloc_bf16(seq_len, inner)!
	defer {
		cuda.free_device(d_k)
	}
	d_v, _ := gct_alloc_bf16(seq_len, inner)!
	defer {
		cuda.free_device(d_v)
	}
	d_attn, _ := gct_alloc_bf16(seq_len, inner)!
	defer {
		cuda.free_device(d_attn)
	}
	d_g0, _ := gct_alloc_bf16(seq_len, inter)!
	defer {
		cuda.free_device(d_g0)
	}
	d_g1, _ := gct_alloc_bf16(seq_len, inter)!
	defer {
		cuda.free_device(d_g1)
	}
	d_qh, _ := gct_alloc_bf16(nh * seq_len, hd)!
	defer {
		cuda.free_device(d_qh)
	}
	d_kh, _ := gct_alloc_bf16(nh * seq_len, hd)!
	defer {
		cuda.free_device(d_kh)
	}
	d_vht, _ := gct_alloc_bf16(nh * hd, seq_len)!
	defer {
		cuda.free_device(d_vht)
	}
	d_scores, _ := gct_alloc_bf16(nh * seq_len, seq_len)!
	defer {
		cuda.free_device(d_scores)
	}
	d_attn_h, _ := gct_alloc_bf16(nh * seq_len, hd)!
	defer {
		cuda.free_device(d_attn_h)
	}

	mut cast_sc := GctCastScratch{}
	cast_sc.set_stream(stream)
	defer {
		cast_sc.free()
	}
	for li := 0; li < cfg.num_layers; li++ {
		gct_t5_run_layer(mut w, cfg, prefix, li, d_x, d_norm, d_q, d_k, d_v, d_attn, d_g0,
			d_g1, d_pos_bias, d_qh, d_kh, d_vht, d_scores, d_attn_h, seq_len, mut cast_sc,
			stream)!
	}

	final_ln_buf := gct_require_dense(w, gct_prefixed_keys(prefix, [
		'encoder.final_layer_norm.weight',
		'final_layer_norm.weight',
	]), 't5.final_layer_norm.weight')!
	fln_w := gpu_weights.gpu_weights_get_or_cache_bf16_buf(mut w, &final_ln_buf, false, u64(h),
		't5.final_ln_w', stream)!
	rc_fln := cuda.diff_rmsnorm_bf16(d_x, fln_w, unsafe { nil }, unsafe { nil }, d_x, seq_len,
		h, cfg.rms_eps, 0, stream)
	if rc_fln != 0 {
		return error('gpu_t5_encode_prompt: final_layer_norm failed rc=${rc_fln}')
	}

	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!
	gpu_weights.check_finite_bf16_accum(d_x, i64(seq_len) * i64(h), d_nonfinite, stream)!
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_t5_encode_prompt', stream) or {
		return error('${err.msg()} (seq_len=${seq_len} h=${h} num_layers=${cfg.num_layers} dense=${w.dense_tensors.len} exl3=${w.exl3_layers.len})')
	}
	out_buf := gpu_weights.GpuTensorBuf{
		name:    't5_hidden_states'
		dev_ptr: d_x
		bytes:   x_bytes
		dtype:   'BF16'
		shape:   [i64(seq_len), i64(h)]
	}
	own_x = false
	return out_buf
}
