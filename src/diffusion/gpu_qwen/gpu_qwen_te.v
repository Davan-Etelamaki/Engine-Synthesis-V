// Full-graph GPU Qwen3-VL / Qwen2.5-VL text encoder execution over EXL3 or dense
// BF16/F16/F32 safetensors weights with Qwen chat template, immutable per-request
// Textual Inversion splicing, optional Q/K per-head RMSNorm, 3D mRoPE, causal GQA
// FlashAttention, and SwiGLU MLP across all configured transformer layers.
module gpu_qwen

import cuda
import math
import tokenizer
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.gpu_weights

fn qte_f32_to_bf16(x f32) u16 {
	u := math.f32_bits(x)
	if (u & 0x7f800000) == 0x7f800000 && (u & 0x007fffff) != 0 {
		return u16((u >> 16) | 0x0040)
	}
	bias := u32(0x00007fff) + ((u >> 16) & 1)
	return u16((u + bias) >> 16)
}

fn qte_check_rc(rc int, label string) ! {
	if rc != 0 {
		return error('gpu_qwen_te: ${label} failed rc=${rc}')
	}
}

fn qte_tensor_elem_count(buf &gpu_weights.GpuTensorBuf) !i64 {
	if buf.shape.len == 0 {
		return error('gpu_qwen_te: tensor ${buf.name} has empty shape')
	}
	mut total := i64(1)
	for d in buf.shape {
		if d <= 0 {
			return error('gpu_qwen_te: tensor ${buf.name} has non-positive dim ${d} in shape ${buf.shape}')
		}
		if total > max_i64 / d {
			return error('gpu_qwen_te: tensor ${buf.name} element count overflow')
		}
		total *= d
	}
	return total
}

struct QteBufSlot {
mut:
	ptr    voidptr
	cap    u64
	stream cuda.Stream
}

fn (mut s QteBufSlot) ensure_on_stream(bytes u64, stream cuda.Stream) !voidptr {
	if bytes == 0 {
		return unsafe { nil }
	}
	prev := s.stream
	if s.ptr != unsafe { nil } && s.cap >= bytes {
		if prev != unsafe { nil } && stream != prev {
			core.sync_stream_log(prev, 'QteBufSlot.ensure_on_stream')
		}
		s.stream = stream
		return s.ptr
	}
	if s.ptr != unsafe { nil } {
		if prev != unsafe { nil } {
			core.sync_stream_log(prev, 'QteBufSlot.ensure_on_stream')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
		s.stream = unsafe { nil }
	}
	p := cuda.malloc_device(bytes)!
	s.ptr = p
	s.cap = bytes
	s.stream = stream
	return p
}

fn (mut s QteBufSlot) free() {
	if s.ptr != unsafe { nil } {
		if s.stream != unsafe { nil } {
			core.sync_stream_log(s.stream, 'QteBufSlot.free')
		}
		cuda.free_device(s.ptr)
		s.ptr = unsafe { nil }
		s.cap = 0
	}
	s.stream = unsafe { nil }
}

struct QteScratch {
mut:
	cast_w QteBufSlot
	cast_b QteBufSlot
	cast_n QteBufSlot
	norm   QteBufSlot
	q      QteBufSlot
	k      QteBufSlot
	v      QteBufSlot
	attn   QteBufSlot
	proj   QteBufSlot
	gate   QteBufSlot
	up     QteBufSlot
	act    QteBufSlot
}

fn (mut sc QteScratch) free() {
	sc.cast_w.free()
	sc.cast_b.free()
	sc.cast_n.free()
	sc.norm.free()
	sc.q.free()
	sc.k.free()
	sc.v.free()
	sc.attn.free()
	sc.proj.free()
	sc.gate.free()
	sc.up.free()
	sc.act.free()
}

// qte_to_bf16_into returns a BF16 device pointer for buf, casting F16/F32 into
// the caller-provided grow-only scratch slot (zero per-layer malloc/free churn).
fn qte_to_bf16_into(buf &gpu_weights.GpuTensorBuf, mut slot QteBufSlot, stream cuda.Stream) !voidptr {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_qwen_te: tensor ${buf.name} dev_ptr is nil')
	}
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr
	}
	elems := qte_tensor_elem_count(buf)!
	bf16_bytes := core.checked_mul_u64(u64(elems), u64(2))!
	d_out := slot.ensure_on_stream(bf16_bytes, stream)!
	match dt {
		'F16', 'FP16', 'FLOAT16' {
			rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_out, elems, 1, stream)
			if rc != 0 {
				return error('gpu_qwen_te: F16->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out
		}
		'F32', 'FLOAT32' {
			rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_out, elems, 1, stream)
			if rc != 0 {
				return error('gpu_qwen_te: F32->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out
		}
		else {
			return error('gpu_qwen_te: unsupported tensor dtype ${buf.dtype} for ${buf.name}')
		}
	}
}

// qte_to_bf16_device returns a BF16 device pointer for buf, casting F16/F32 on
// GPU when needed. Caller frees the returned pointer iff must_free is true.
fn qte_to_bf16_device(buf &gpu_weights.GpuTensorBuf, stream cuda.Stream) !(voidptr, bool) {
	if buf.dev_ptr == unsafe { nil } {
		return error('gpu_qwen_te: tensor ${buf.name} dev_ptr is nil')
	}
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr, false
	}
	elems := qte_tensor_elem_count(buf)!
	bf16_bytes := core.checked_mul_u64(u64(elems), u64(2))!
	d_out := cuda.malloc_device(bf16_bytes)!
	match dt {
		'F16', 'FP16', 'FLOAT16' {
			rc := cuda.diff_cast_bf16_f16(buf.dev_ptr, d_out, elems, 1, stream)
			if rc != 0 {
				cuda.free_device(d_out)
				return error('gpu_qwen_te: F16->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out, true
		}
		'F32', 'FLOAT32' {
			rc := cuda.diff_cast_bf16_f32(buf.dev_ptr, d_out, elems, 1, stream)
			if rc != 0 {
				cuda.free_device(d_out)
				return error('gpu_qwen_te: F32->BF16 cast failed for ${buf.name} rc=${rc}')
			}
			return d_out, true
		}
		else {
			cuda.free_device(d_out)
			return error('gpu_qwen_te: unsupported tensor dtype ${buf.dtype} for ${buf.name}')
		}
	}
}

fn qte_upload_f32_as_bf16(vals []f32, stream cuda.Stream) !(voidptr, u64) {
	if vals.len == 0 {
		return error('gpu_qwen_te: cannot upload empty BF16 vector')
	}
	cpu_arch_te.assert_all_finite_f32(vals, 'gpu_qwen_te.h2d_bf16')!
	mut bf16 := []u16{len: vals.len}
	for i, v in vals {
		bf16[i] = qte_f32_to_bf16(v)
	}
	bytes := core.checked_mul_u64(u64(bf16.len), u64(2))!
	dev_ptr := cuda.malloc_device(bytes)!
	rc := cuda.memcpy_async(dev_ptr, unsafe { voidptr(bf16.data) }, bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		cuda.free_device(dev_ptr)
		return error('gpu_qwen_te: H2D BF16 upload failed rc=${rc}')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		cuda.free_device(dev_ptr)
		return error('gpu_qwen_te: stream sync after H2D BF16 upload failed rc=${rc_sync}')
	}
	return dev_ptr, bytes
}

fn qte_resolve_prefix(w &gpu_weights.GpuModelWeights, te_cfg &cpu_arch_te.QwenTextEncoderConfig) !string {
	candidates := if te_cfg.preset == .qwen3_vl_8b || te_cfg.preset == .qwen3_vl_4b {
		['model.language_model', 'model']
	} else {
		['model', 'model.language_model']
	}
	for p in candidates {
		if '${p}.embed_tokens.weight' in w.dense_tensors {
			return p
		}
	}
	for p in candidates {
		if '${p}.norm.weight' in w.dense_tensors {
			return p
		}
	}
	return error('gpu_qwen_te: missing embed_tokens.weight under model.language_model.* or model.*')
}

fn qte_require_norm_bf16(w &gpu_weights.GpuModelWeights, key string, expected_dim int, mut slot QteBufSlot, stream cuda.Stream) !voidptr {
	buf := w.dense_tensors[key] or {
		return error('gpu_qwen_te: missing required norm tensor ${key}')
	}
	elems := qte_tensor_elem_count(&buf)!
	if elems != i64(expected_dim) {
		return error('gpu_qwen_te: norm tensor ${key} len mismatch: got ${elems}, expected ${expected_dim}')
	}
	return qte_to_bf16_into(&buf, mut slot, stream)
}

fn qte_optional_norm_bf16(w &gpu_weights.GpuModelWeights, key string, expected_dim int, mut slot QteBufSlot, stream cuda.Stream) !(voidptr, bool) {
	buf := w.dense_tensors[key] or { return unsafe { nil }, false }
	elems := qte_tensor_elem_count(&buf)!
	if elems != i64(expected_dim) {
		return error('gpu_qwen_te: optional norm tensor ${key} len mismatch: got ${elems}, expected ${expected_dim}')
	}
	ptr := qte_to_bf16_into(&buf, mut slot, stream)!
	return ptr, true
}

fn qte_linear_bf16(mut w gpu_weights.GpuModelWeights, base_name string, x voidptr, out voidptr, rows int, k_dim int, n_dim int, mut sc QteScratch, stream cuda.Stream) ! {
	bias_key := '${base_name}.bias'
	mut d_bias := voidptr(unsafe { nil })
	if b_buf := w.dense_tensors[bias_key] {
		b_elems := qte_tensor_elem_count(&b_buf)!
		if b_elems != i64(n_dim) {
			return error('gpu_qwen_te: bias ${bias_key} len mismatch: got ${b_elems}, expected ${n_dim}')
		}
		d_bias = qte_to_bf16_into(&b_buf, mut sc.cast_b, stream)!
	}

	if exl3 := w.exl3_layers[base_name] {
		gpu_weights.gpu_linear_bf16(x, exl3, none, out, rows, k_dim, n_dim, mut w, []gpu_weights.GpuLoraAdapter{},
			stream)!
		if d_bias != unsafe { nil } {
			rc := cuda.diff_add_bias_bf16(out, d_bias, out, rows, n_dim, 1, 1.0, stream)
			qte_check_rc(rc, 'diff_add_bias_bf16(${bias_key})')!
		}
		return
	}

	w_key := '${base_name}.weight'
	dense_buf := if b := w.dense_tensors[w_key] {
		b
	} else if b2 := w.dense_tensors[base_name] {
		b2
	} else {
		return error('gpu_qwen_te: missing linear layer ${base_name} (neither EXL3 nor dense ${w_key})')
	}
	if dense_buf.shape.len == 2 {
		if int(dense_buf.shape[0]) != n_dim || int(dense_buf.shape[1]) != k_dim {
			return error('gpu_qwen_te: dense weight ${dense_buf.name} shape ${dense_buf.shape} != [${n_dim}, ${k_dim}]')
		}
	} else {
		elems := qte_tensor_elem_count(&dense_buf)!
		expected := i64(n_dim) * i64(k_dim)
		if elems != expected {
			return error('gpu_qwen_te: dense weight ${dense_buf.name} elems ${elems} != ${expected}')
		}
	}
	d_w := qte_to_bf16_into(&dense_buf, mut sc.cast_w, stream)!
	rc := cuda.diff_linear_bf16(x, d_w, d_bias, out, rows, k_dim, n_dim, stream)
	qte_check_rc(rc, 'diff_linear_bf16(${base_name})')!
}

fn qte_prefix_matches(full []u32, prefix []u32) bool {
	if prefix.len == 0 || full.len < prefix.len {
		return false
	}
	for i := 0; i < prefix.len; i++ {
		if full[i] != prefix[i] {
			return false
		}
	}
	return true
}

// qte_tokenize_prompt_with_drop_ex tokenizes the Qwen chat template, drops only the
// architecture-appropriate prefix (retaining "<|im_start|>user\n" for Qwen-Image 2.1),
// resolves segment-based Textual Inversion positions, and returns (ids, drop_idx, pos).
pub fn qte_tokenize_prompt_with_drop_ex(tok &tokenizer.BpeTokenizer, prompt string, emb_patch &core.PromptEmbeddingPatch, vocab_size int, is_qwen21 bool) !([]int, int, []int) {
	if vocab_size <= 0 {
		return error('gpu_qwen_te: vocab_size must be positive, got ${vocab_size}')
	}
	if tok == unsafe { nil } {
		return error('gpu_qwen_te: tokenizer is required (nil tokenizer rejected in production path)')
	}
	drop_pfx, kept_user_pfx, suffix := cpu_arch_te.qwen_te_template_parts(is_qwen21)
	drop_ids := tok.encode_readonly(drop_pfx)
	user_ids := if kept_user_pfx.len > 0 { tok.encode_readonly(kept_user_pfx) } else { []u32{} }
	suffix_ids := tok.encode_readonly(suffix)
	mut full_pfx_ids := []u32{cap: drop_ids.len + user_ids.len}
	full_pfx_ids << drop_ids
	full_pfx_ids << user_ids

	if emb_patch != unsafe { nil } && emb_patch.segments.len > 0 {
		body_ids, tok_positions := emb_patch.resolve_token_positions(fn [tok] (s string) []u32 {
			return tok.encode_readonly(s)
		}, full_pfx_ids.len)
		mut combined := []u32{cap: full_pfx_ids.len + body_ids.len + suffix_ids.len}
		combined << full_pfx_ids
		combined << body_ids
		combined << suffix_ids
		ids := cpu_arch_te.qte_validate_and_cast_ids(combined, vocab_size)!
		if drop_pfx.len > 0 && (drop_ids.len == 0 || drop_ids.len >= ids.len) {
			return error('gpu_qwen_te: invalid template drop_idx=${drop_ids.len} for tokenized len=${ids.len}')
		}
		drop_idx := drop_ids.len
		return ids, drop_idx, tok_positions
	}

	templated := '${drop_pfx}${kept_user_pfx}${prompt}${suffix}'
	raw_ids := tok.encode_readonly(templated)
	mut combined := raw_ids.clone()
	if !qte_prefix_matches(raw_ids, full_pfx_ids) {
		body_ids := tok.encode_readonly(prompt)
		combined = []u32{cap: full_pfx_ids.len + body_ids.len + suffix_ids.len}
		combined << full_pfx_ids
		combined << body_ids
		combined << suffix_ids
	}
	ids := cpu_arch_te.qte_validate_and_cast_ids(combined, vocab_size)!
	if drop_pfx.len > 0 && (drop_ids.len == 0 || drop_ids.len >= ids.len) {
		return error('gpu_qwen_te: invalid template drop_idx=${drop_ids.len} for tokenized len=${ids.len}')
	}
	drop_idx := drop_ids.len
	return ids, drop_idx, []int{}
}

struct QteRowSource {
	is_base  bool
	base_idx int
	slice_i  int
	tok_off  int
	pos_w    int
}

// qte_build_input_embeddings_device gathers token embeddings via GPU lookup and
// applies any immutable per-request PromptEmbeddingPatch splice without mutating
// base embedding weights. Returns owned (d_hidden_bf16, bytes, seq_len, pos_3d_host, eff_drop_idx).
fn qte_build_input_embeddings_device(embed_buf &gpu_weights.GpuTensorBuf, token_ids []int, hidden_dim int, vocab_size int, emb_patch &core.PromptEmbeddingPatch, resolved_positions []int, drop_idx int, stream cuda.Stream) !(voidptr, u64, int, []int, int) {
	if token_ids.len == 0 {
		return error('gpu_qwen_te: token_ids must not be empty')
	}
	if embed_buf.shape.len != 2 {
		return error('gpu_qwen_te: embed_tokens must be 2D, got shape ${embed_buf.shape}')
	}
	if int(embed_buf.shape[1]) != hidden_dim {
		return error('gpu_qwen_te: embed_tokens hidden dim mismatch: got ${embed_buf.shape[1]}, expected ${hidden_dim}')
	}
	if int(embed_buf.shape[0]) < vocab_size {
		return error('gpu_qwen_te: embed_tokens vocab rows ${embed_buf.shape[0]} < vocab_size ${vocab_size}')
	}
	for i, tid in token_ids {
		if tid < 0 || tid >= vocab_size {
			return error('gpu_qwen_te: token_ids[${i}]=${tid} out of vocab range [0, ${vocab_size})')
		}
	}

	d_embed_w, free_embed := qte_to_bf16_device(embed_buf, stream)!
	defer {
		if free_embed {
			core.sync_stream_log(stream, 'gpu_qwen_te.build_input_embeddings.d_embed_w')
			cuda.free_device(d_embed_w)
		}
	}

	mut tok_ids32 := []i32{len: token_ids.len}
	for i, tid in token_ids {
		tok_ids32[i] = i32(tid)
	}
	tok_id_bytes := core.checked_mul_u64(u64(tok_ids32.len), u64(sizeof(i32)))!
	d_tok_ids := cuda.malloc_device(tok_id_bytes)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_te.build_input_embeddings.d_tok_ids')
		cuda.free_device(d_tok_ids)
	}
	rc_tok := cuda.memcpy_async(d_tok_ids, unsafe { voidptr(tok_ids32.data) }, tok_id_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	qte_check_rc(rc_tok, 'token_ids H2D copy')!

	base_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(token_ids.len), u64(hidden_dim))!,
		u64(2))!
	d_base := cuda.malloc_device(base_bytes)!
	mut transfer_base := false
	defer {
		if !transfer_base {
			core.sync_stream_log(stream, 'gpu_qwen_te.build_input_embeddings.d_base')
			cuda.free_device(d_base)
		}
	}
	rc_lk := cuda.diff_embed_lookup_bf16(unsafe { &i32(d_tok_ids) }, d_embed_w, d_base,
		token_ids.len, hidden_dim, vocab_size, stream)
	qte_check_rc(rc_lk, 'diff_embed_lookup_bf16')!

	has_patch := emb_patch != unsafe { nil } && emb_patch.slices.len > 0
	if !has_patch {
		mut pos_3d := []int{len: token_ids.len * 3}
		for s := 0; s < token_ids.len; s++ {
			pos_3d[s * 3 + 0] = s
			pos_3d[s * 3 + 1] = s
			pos_3d[s * 3 + 2] = s
		}
		transfer_base = true
		return d_base, base_bytes, token_ids.len, pos_3d, drop_idx
	}

	if emb_patch.hidden_dim != hidden_dim {
		return error('gpu_qwen_te: textual inversion patch hidden_dim mismatch: got ${emb_patch.hidden_dim}, expected ${hidden_dim}')
	}
	mut plan := []QteRowSource{cap: token_ids.len + 16}
	for i := 0; i < token_ids.len; i++ {
		plan << QteRowSource{
			is_base:  true
			base_idx: i
			pos_w:    i
		}
	}
	use_resolved := resolved_positions.len == emb_patch.slices.len
	mut slice_targets := []int{len: emb_patch.slices.len}
	for si, sl in emb_patch.slices {
		if sl.hidden_dim != hidden_dim {
			return error('gpu_qwen_te: TI slice ${sl.trigger} hidden_dim mismatch: got ${sl.hidden_dim}, expected ${hidden_dim}')
		}
		exp_ti_elems := core.checked_mul_u64(u64(sl.num_tokens), u64(hidden_dim))!
		if sl.num_tokens <= 0 || u64(sl.vectors.len) != exp_ti_elems {
			return error('gpu_qwen_te: TI slice ${sl.trigger} invalid vector shape')
		}
		cpu_arch_te.assert_all_finite_f32(sl.vectors, 'ti.${sl.trigger}')!
		mut raw_pos := if use_resolved { resolved_positions[si] } else { sl.token_pos }
		if raw_pos < 0 {
			raw_pos = 0
		} else if raw_pos > token_ids.len {
			raw_pos = token_ids.len
		}
		slice_targets[si] = raw_pos
	}
	// Resolve insertion point against original base token indices so multi-slice
	// insertions and prefix drop_idx shifts never interfere with each other.
	mut eff_drop := drop_idx
	for si, sl in emb_patch.slices {
		target_base := slice_targets[si]
		mut insert_at := plan.len
		for i, row in plan {
			if row.is_base && row.base_idx >= target_base {
				insert_at = i
				break
			}
		}
		anchor := if insert_at < plan.len { plan[insert_at].pos_w } else { plan.len }
		mut next_plan := []QteRowSource{cap: plan.len + sl.num_tokens}
		for i := 0; i < insert_at; i++ {
			next_plan << plan[i]
		}
		for ti := 0; ti < sl.num_tokens; ti++ {
			next_plan << QteRowSource{
				is_base: false
				slice_i: si
				tok_off: ti
				pos_w:   anchor + ti
			}
		}
		for i := insert_at; i < plan.len; i++ {
			r := plan[i]
			next_plan << QteRowSource{
				is_base:  r.is_base
				base_idx: r.base_idx
				slice_i:  r.slice_i
				tok_off:  r.tok_off
				pos_w:    r.pos_w + sl.num_tokens
			}
		}
		if drop_idx > 0 && target_base < drop_idx {
			eff_drop += sl.num_tokens
		}
		plan = next_plan.clone()
	}

	// Upload each TI slice vector buffer once to device BF16.
	mut slice_ptrs := []voidptr{len: emb_patch.slices.len, init: unsafe { nil }}
	defer {
		if emb_patch.slices.len > 0 {
			core.sync_stream_log(stream, 'qte_build_input_embeddings_device.slice_ptrs')
		}
		for p in slice_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(p)
			}
		}
	}
	for si, sl in emb_patch.slices {
		sp, _ := qte_upload_f32_as_bf16(sl.vectors, stream)!
		slice_ptrs[si] = sp
	}

	seq_len := plan.len
	row_bytes := core.checked_mul_u64(u64(hidden_dim), u64(2))!
	out_bytes := core.checked_mul_u64(u64(seq_len), row_bytes)!
	d_out := cuda.malloc_device(out_bytes)!
	mut transfer_out := false
	defer {
		if !transfer_out {
			core.sync_stream_log(stream, 'qte_build_input_embeddings_device.d_out_err')
			cuda.free_device(d_out)
		}
	}

	mut pos_3d := []int{len: seq_len * 3}
	for r, item in plan {
		dst_ptr := gpu_weights.gpu_ptr_add(d_out, u64(r) * row_bytes)
		src_ptr := if item.is_base {
			gpu_weights.gpu_ptr_add(d_base, u64(item.base_idx) * row_bytes)
		} else {
			gpu_weights.gpu_ptr_add(slice_ptrs[item.slice_i], u64(item.tok_off) * row_bytes)
		}
		rc_cp := cuda.memcpy_async(dst_ptr, src_ptr, row_bytes,
			cuda.cuda_memcpy_device_to_device, stream)
		qte_check_rc(rc_cp, 'TI splice D2D copy row=${r}')!
		pos_3d[r * 3 + 0] = item.pos_w
		pos_3d[r * 3 + 1] = item.pos_w
		pos_3d[r * 3 + 2] = item.pos_w
	}
	transfer_out = true
	return d_out, out_bytes, seq_len, pos_3d, eff_drop
}

fn gpu_qwen_encode_tokens_impl(mut te_weights gpu_weights.GpuModelWeights, te_cfg &cpu_arch_te.QwenTextEncoderConfig, token_ids []int, emb_patch &core.PromptEmbeddingPatch, resolved_positions []int, drop_idx int, tap_layers []int, d_nonfinite &int, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, int, int) {
	if stream == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_qwen_te: stream and d_nonfinite must be non-nil')
	}
	te_cfg.validate()!
	want_taps := tap_layers.len > 0
	for tl in tap_layers {
		if tl < 1 || tl > te_cfg.num_hidden_layers {
			return error('gpu_qwen_te: tap layer ${tl} out of [1, ${te_cfg.num_hidden_layers}]')
		}
	}
	prefix := qte_resolve_prefix(&te_weights, te_cfg)!
	embed_key := '${prefix}.embed_tokens.weight'
	embed_buf := te_weights.dense_tensors[embed_key] or {
		return error('gpu_qwen_te: missing required embedding table ${embed_key}')
	}

	h := te_cfg.hidden_size
	inter := te_cfg.intermediate_size
	n_q := te_cfg.num_attention_heads
	n_kv := te_cfg.num_key_value_heads
	hd := te_cfg.head_dim
	q_dim := n_q * hd
	kv_dim := n_kv * hd
	eps := f32(te_cfg.rms_norm_eps)
	theta := f32(te_cfg.rope_theta)
	sm_scale := f32(1.0 / math.sqrt(f64(hd)))

	d_hidden, hidden_bytes, seq_len, pos_3d_host, eff_drop := qte_build_input_embeddings_device(&embed_buf,
		token_ids, h, te_cfg.vocab_size, emb_patch, resolved_positions, drop_idx, stream)!
	mut transfer_hidden := false
	defer {
		if !transfer_hidden {
			core.sync_stream_log(stream, 'gpu_qwen_encode_tokens_impl.d_hidden_err')
			cuda.free_device(d_hidden)
		}
	}
	mut d_tapped := voidptr(unsafe { nil })
	mut tapped_bytes := u64(0)
	mut concat_dim := h
	mut transfer_tapped := false
	if want_taps {
		concat_dim = tap_layers.len * h
		tapped_bytes = core.checked_mul_u64(core.checked_mul_u64(u64(seq_len), u64(concat_dim))!,
			u64(2))!
		d_tapped = cuda.malloc_device(tapped_bytes)!
	}
	defer {
		if !transfer_tapped && d_tapped != unsafe { nil } {
			core.sync_stream_log(stream, 'gpu_qwen_encode_tokens_impl.d_tapped_err')
			cuda.free_device(d_tapped)
		}
	}
	row_bytes := core.checked_mul_u64(u64(h), u64(2))!
	tapped_row_bytes := core.checked_mul_u64(u64(concat_dim), u64(2))!

	hidden_elems := i64(seq_len) * i64(h)
	gpu_weights.reset_nonfinite_count(d_nonfinite, stream)!
	gpu_weights.check_finite_bf16_accum(d_hidden, hidden_elems, d_nonfinite, stream)!

	mut pos32 := []i32{len: pos_3d_host.len}
	for i, pv in pos_3d_host {
		pos32[i] = i32(pv)
	}
	pos_bytes := core.checked_mul_u64(u64(pos32.len), u64(sizeof(i32)))!
	d_pos := cuda.malloc_device(pos_bytes)!
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_encode_tokens_impl.d_pos')
		cuda.free_device(d_pos)
	}
	rc_pos := cuda.memcpy_async(d_pos, unsafe { voidptr(pos32.data) }, pos_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	qte_check_rc(rc_pos, 'pos_3d H2D copy')!

	q_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(seq_len), u64(q_dim))!, u64(2))!
	kv_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(seq_len), u64(kv_dim))!, u64(2))!
	inter_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(seq_len), u64(inter))!, u64(2))!

	mut sc := QteScratch{}
	defer {
		core.sync_stream_log(stream, 'gpu_qwen_encode_tokens_impl.sc')
		sc.free()
	}
	d_norm := sc.norm.ensure_on_stream(hidden_bytes, stream)!
	d_q := sc.q.ensure_on_stream(q_bytes, stream)!
	d_k := sc.k.ensure_on_stream(kv_bytes, stream)!
	d_v := sc.v.ensure_on_stream(kv_bytes, stream)!
	d_attn := sc.attn.ensure_on_stream(q_bytes, stream)!
	d_proj := sc.proj.ensure_on_stream(hidden_bytes, stream)!
	d_gate := sc.gate.ensure_on_stream(inter_bytes, stream)!
	d_up := sc.up.ensure_on_stream(inter_bytes, stream)!
	d_act := sc.act.ensure_on_stream(inter_bytes, stream)!

	for l := 0; l < te_cfg.num_hidden_layers; l++ {
		lbase := '${prefix}.layers.${l}'

		d_in_norm := qte_require_norm_bf16(&te_weights, '${lbase}.input_layernorm.weight',
			h, mut sc.cast_n, stream)!
		rc_n1 := cuda.diff_rmsnorm_bf16(d_hidden, d_in_norm, unsafe { nil }, unsafe { nil },
			d_norm, seq_len, h, eps, 0, stream)
		qte_check_rc(rc_n1, 'layer.${l}.input_layernorm')!

		qte_linear_bf16(mut te_weights, '${lbase}.self_attn.q_proj', d_norm, d_q, seq_len,
			h, q_dim, mut sc, stream)!
		qte_linear_bf16(mut te_weights, '${lbase}.self_attn.k_proj', d_norm, d_k, seq_len,
			h, kv_dim, mut sc, stream)!
		qte_linear_bf16(mut te_weights, '${lbase}.self_attn.v_proj', d_norm, d_v, seq_len,
			h, kv_dim, mut sc, stream)!

		// Optional per-head Q/K RMSNorm (present in Qwen3-VL checkpoints).
		d_qn, has_qn := qte_optional_norm_bf16(&te_weights, '${lbase}.self_attn.q_norm.weight',
			hd, mut sc.cast_n, stream)!
		if has_qn {
			rc_qn := cuda.diff_rmsnorm_per_head_bf16(d_q, d_qn, seq_len, n_q, hd, eps,
				stream)
			qte_check_rc(rc_qn, 'layer.${l}.q_norm')!
		}
		d_kn, has_kn := qte_optional_norm_bf16(&te_weights, '${lbase}.self_attn.k_norm.weight',
			hd, mut sc.cast_n, stream)!
		if has_kn {
			rc_kn := cuda.diff_rmsnorm_per_head_bf16(d_k, d_kn, seq_len, n_kv, hd, eps,
				stream)
			qte_check_rc(rc_kn, 'layer.${l}.k_norm')!
		}

		// Qwen3-VL / Qwen2.5-VL text encoder uses global split-half rotate_half
		// pairing (p, p + hd/2) with inv_freq = theta^(-2p/hd). The existing
		// es_diff_mrope_3d_bf16 kernel partitions into 3 independent sub-RoPE blocks
		// (matching DiT, not VL text encoder), so for 1D text tokens (t == h == w)
		// we MUST pass (hd, 0, 0) to stay bit-exact with HuggingFace Qwen3-VL/2.5-VL.
		// Multimodal tokens with distinct (t, h, w) require a dedicated VL-mRoPE kernel.
		sec_t := te_cfg.mrope_section[0] * 2
		sec_h := te_cfg.mrope_section[1] * 2
		sec_w := te_cfg.mrope_section[2] * 2
		if sec_t + sec_h + sec_w != hd {
			return error('gpu_qwen_te: mrope_section*2 sum (${sec_t + sec_h + sec_w}) != head_dim (${hd})')
		}
		if te_cfg.preset == .qwen3_vl_8b || te_cfg.preset == .qwen3_vl_4b
			|| te_cfg.preset == .qwen2_5_vl_7b {
			gpu_weights.mrope_3d_bf16(d_q, unsafe { &int(d_pos) }, seq_len, n_q, hd, hd, 0, 0, theta,
				stream)!
			gpu_weights.mrope_3d_bf16(d_k, unsafe { &int(d_pos) }, seq_len, n_kv, hd, hd, 0, 0, theta,
				stream)!
		} else {
			gpu_weights.mrope_3d_interleaved_bf16(d_q, unsafe { &int(d_pos) }, seq_len, n_q, hd, hd, 0, 0,
				theta, stream)!
			gpu_weights.mrope_3d_interleaved_bf16(d_k, unsafe { &int(d_pos) }, seq_len, n_kv, hd, hd, 0, 0,
				theta, stream)!
		}

		rc_sdpa := cuda.diff_gqa_sdpa_bf16(d_q, d_k, d_v, d_attn, seq_len, seq_len, n_q,
			n_kv, hd, 1, sm_scale, stream)
		qte_check_rc(rc_sdpa, 'layer.${l}.gqa_sdpa')!

		qte_linear_bf16(mut te_weights, '${lbase}.self_attn.o_proj', d_attn, d_proj, seq_len,
			q_dim, h, mut sc, stream)!
		rc_res1 := cuda.diff_add_bias_bf16(d_hidden, d_proj, d_hidden, seq_len, h, 0, 1.0,
			stream)
		qte_check_rc(rc_res1, 'layer.${l}.attn_residual')!

		d_post_norm := qte_require_norm_bf16(&te_weights, '${lbase}.post_attention_layernorm.weight',
			h, mut sc.cast_n, stream)!
		rc_n2 := cuda.diff_rmsnorm_bf16(d_hidden, d_post_norm, unsafe { nil }, unsafe { nil },
			d_norm, seq_len, h, eps, 0, stream)
		qte_check_rc(rc_n2, 'layer.${l}.post_attention_layernorm')!

		qte_linear_bf16(mut te_weights, '${lbase}.mlp.gate_proj', d_norm, d_gate, seq_len,
			h, inter, mut sc, stream)!
		qte_linear_bf16(mut te_weights, '${lbase}.mlp.up_proj', d_norm, d_up, seq_len,
			h, inter, mut sc, stream)!
		rc_sw := cuda.diff_swiglu_bf16(d_gate, d_up, d_act, seq_len, inter, 0, stream)
		qte_check_rc(rc_sw, 'layer.${l}.swiglu')!
		qte_linear_bf16(mut te_weights, '${lbase}.mlp.down_proj', d_act, d_proj, seq_len,
			inter, h, mut sc, stream)!
		rc_res2 := cuda.diff_add_bias_bf16(d_hidden, d_proj, d_hidden, seq_len, h, 0, 1.0,
			stream)
		qte_check_rc(rc_res2, 'layer.${l}.mlp_residual')!

		// Periodic fail-fast non-finite check to pinpoint offending layer index.
		if (l + 1) % 4 == 0 || l + 1 == te_cfg.num_hidden_layers {
			gpu_weights.check_finite_bf16_accum(d_hidden, hidden_elems, d_nonfinite, stream)!
			gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_qwen_te.layer_${l}', stream)!
		}

		if want_taps {
			layer_idx := l + 1
			for ti, tl in tap_layers {
				if tl == layer_idx {
					dst_col := gpu_weights.gpu_ptr_add(d_tapped, core.checked_mul_u64(u64(ti), row_bytes)!)
					rc_tap := cuda.memcpy_2d_async(dst_col, tapped_row_bytes, d_hidden,
						row_bytes, row_bytes, u64(seq_len), cuda.cuda_memcpy_device_to_device,
						stream)
					qte_check_rc(rc_tap, 'layer.${l}.tap_copy_${ti}')!
				}
			}
		}
	}

	if want_taps {
		gpu_weights.check_finite_bf16_accum(d_tapped, i64(seq_len) * i64(concat_dim), d_nonfinite, stream)!
		gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_qwen_te_tapped', stream)!
		transfer_tapped = true
		return gpu_weights.GpuTensorBuf{
			name:    'prompt_embeds_tapped'
			dev_ptr: d_tapped
			bytes:   tapped_bytes
			dtype:   'BF16'
			shape:   [i64(seq_len), i64(concat_dim)]
		}, seq_len, eff_drop
	}

	// Qwen-Image 2.1 (Qwen3-VL-8B) neutralizes text_model.norm via forward hook.
	if te_cfg.preset != .qwen3_vl_8b {
		d_final_norm := qte_require_norm_bf16(&te_weights, '${prefix}.norm.weight', h,
			mut sc.cast_n, stream)!
		rc_fn := cuda.diff_rmsnorm_bf16(d_hidden, d_final_norm, unsafe { nil }, unsafe { nil },
			d_norm, seq_len, h, eps, 0, stream)
		qte_check_rc(rc_fn, 'final_norm')!

		rc_cp := cuda.memcpy_async(d_hidden, d_norm, hidden_bytes,
			cuda.cuda_memcpy_device_to_device, stream)
		qte_check_rc(rc_cp, 'final_norm D2D copy')!
	}

	gpu_weights.check_finite_bf16_accum(d_hidden, hidden_elems, d_nonfinite, stream)!
	gpu_weights.flush_nonfinite_count(d_nonfinite, 'gpu_qwen_te', stream)!
	transfer_hidden = true
	return gpu_weights.GpuTensorBuf{
		name:    'prompt_embeds'
		dev_ptr: d_hidden
		bytes:   hidden_bytes
		dtype:   'BF16'
		shape:   [i64(seq_len), i64(h)]
	}, seq_len, eff_drop
}

pub fn gpu_qwen_encode_tokens_device_ex(mut te_weights gpu_weights.GpuModelWeights, te_cfg &cpu_arch_te.QwenTextEncoderConfig, token_ids []int, emb_patch &core.PromptEmbeddingPatch, resolved_positions []int, drop_idx int, d_nonfinite &int, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, int, int) {
	return gpu_qwen_encode_tokens_impl(mut te_weights, te_cfg, token_ids, emb_patch,
		resolved_positions, drop_idx, []int{}, d_nonfinite, stream)
}

fn qte_slice_drop_rows_bf16(full_buf gpu_weights.GpuTensorBuf, full_len int, dim int, eff_drop int, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, int) {
	if eff_drop <= 0 || eff_drop >= full_len {
		return full_buf, full_len
	}
	out_len := full_len - eff_drop
	row_bytes := core.checked_mul_u64(u64(dim), u64(2))!
	src_off := core.checked_mul_u64(u64(eff_drop), row_bytes)!
	out_bytes := core.checked_mul_u64(u64(out_len), row_bytes)!
	d_out := cuda.malloc_device(out_bytes) or {
		cuda.free_device(full_buf.dev_ptr)
		return err
	}
	src_ptr := gpu_weights.gpu_ptr_add(full_buf.dev_ptr, src_off)
	rc := cuda.memcpy_async(d_out, src_ptr, out_bytes, cuda.cuda_memcpy_device_to_device, stream)
	sync_rc := cuda.stream_synchronize(stream)
	cuda.free_device(full_buf.dev_ptr)
	if rc != 0 {
		cuda.free_device(d_out)
		return error('gpu_qwen_te: drop_idx=${eff_drop} D2D slice failed rc=${rc}')
	}
	if sync_rc != 0 {
		cuda.free_device(d_out)
		return error('gpu_qwen_te: drop_idx=${eff_drop} stream sync failed rc=${sync_rc}')
	}
	return gpu_weights.GpuTensorBuf{
		name:    full_buf.name
		dev_ptr: d_out
		bytes:   out_bytes
		dtype:   'BF16'
		shape:   [i64(out_len), i64(dim)]
	}, out_len
}

// gpu_qwen_encode_prompt_device tokenizes prompt with the Qwen-VL chat template
// (default-DENY if tok is nil), resolves segment-based Textual Inversion positions
// immune to drop_idx shifts, executes the full GPU transformer graph, drops the
// template system/user prefix tokens, and returns an owned BF16 GpuTensorBuf.
pub fn gpu_qwen_encode_prompt_device(mut te_weights gpu_weights.GpuModelWeights, te_cfg &cpu_arch_te.QwenTextEncoderConfig, tok &tokenizer.BpeTokenizer, prompt string, emb_patch &core.PromptEmbeddingPatch, d_nonfinite &int, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, int) {
	is_qwen21 := te_cfg.preset == .qwen3_vl_8b
	token_ids, drop_idx, resolved_positions := qte_tokenize_prompt_with_drop_ex(tok, prompt,
		emb_patch, te_cfg.vocab_size, is_qwen21)!
	full_buf, full_len, eff_drop := gpu_qwen_encode_tokens_device_ex(mut te_weights, te_cfg,
		token_ids, emb_patch, resolved_positions, drop_idx, d_nonfinite, stream)!
	return qte_slice_drop_rows_bf16(full_buf, full_len, te_cfg.hidden_size, eff_drop, stream)
}

// gpu_qwen_encode_tokens_tapped_device runs full-graph GPU Qwen3-VL encoding and
// concatenates 1-indexed hidden states for tap_layers along the feature axis.
pub fn gpu_qwen_encode_tokens_tapped_device(mut te_weights gpu_weights.GpuModelWeights, te_cfg &cpu_arch_te.QwenTextEncoderConfig, token_ids []int, emb_patch &core.PromptEmbeddingPatch, resolved_positions []int, drop_idx int, tap_layers []int, d_nonfinite &int, stream cuda.Stream) !(gpu_weights.GpuTensorBuf, int) {
	full_buf, full_len, eff_drop := gpu_qwen_encode_tokens_impl(mut te_weights, te_cfg,
		token_ids, emb_patch, resolved_positions, drop_idx, tap_layers, d_nonfinite, stream)!
	concat_dim := tap_layers.len * te_cfg.hidden_size
	return qte_slice_drop_rows_bf16(full_buf, full_len, concat_dim, eff_drop, stream)
}
