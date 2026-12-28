module diffusion

import cuda

// GpuLoraAdapter describes a device-resident non-destructive low-rank adapter
// overlay applied as out += scale * ((x @ A^T) @ B^T) in BF16.
pub struct GpuLoraAdapter {
pub:
	a_mat          voidptr
	b_mat          voidptr
	in_dim         int
	out_dim        int
	rank           int
	scale          f32
	tmp_rank       &f32 = unsafe { nil }
	tmp_rank_bytes u64
}

// GpuRunStats tracks execution counters across GPU runner invocations.
pub struct GpuRunStats {
pub mut:
	steps         u64
	linear_calls  u64
	lora_calls    u64
	finite_checks u64
}

fn gpu_align_up_u64(val u64, align u64) u64 {
	if align <= 1 {
		return val
	}
	return (val + align - 1) & ~(align - 1)
}

fn gpu_ptr_add(base voidptr, offset u64) voidptr {
	return unsafe { voidptr(u64(base) + offset) }
}

fn validate_gpu_lora_adapter(ad &GpuLoraAdapter, k_dim int, n_dim int) ! {
	validate_gpu_lora_adapter_rows(ad, 1, k_dim, n_dim)!
}

fn validate_gpu_lora_adapter_rows(ad &GpuLoraAdapter, rows int, k_dim int, n_dim int) ! {
	if ad.a_mat == unsafe { nil } || ad.b_mat == unsafe { nil } || ad.tmp_rank == unsafe { nil } {
		return error('gpu_linear_bf16: lora adapter pointers must be non-nil')
	}
	if ad.in_dim != k_dim || ad.out_dim != n_dim {
		return error('gpu_linear_bf16: lora dim mismatch (${ad.in_dim}x${ad.out_dim}) != (${k_dim}x${n_dim})')
	}
	if ad.rank <= 0 {
		return error('gpu_linear_bf16: lora rank must be > 0, got ${ad.rank}')
	}
	_ = checked_mul_u64(u64(ad.in_dim), u64(ad.rank))!
	_ = checked_mul_u64(u64(ad.rank), u64(ad.out_dim))!
	need_tmp_elems := checked_mul_u64(u64(rows), u64(ad.rank))!
	need_tmp_bytes := checked_mul_u64(need_tmp_elems, u64(sizeof(f32)))!
	if ad.tmp_rank_bytes > 0 && ad.tmp_rank_bytes < need_tmp_bytes {
		return error('gpu_linear_bf16: lora tmp_rank buffer too small (${ad.tmp_rank_bytes} < ${need_tmp_bytes})')
	}
	if !is_finite_f32(ad.scale) {
		return error('gpu_linear_bf16: lora scale must be finite, got ${ad.scale}')
	}
}

fn checked_elem_bytes_2(a int, b int) !u64 {
	if a <= 0 || b <= 0 {
		return error('invalid positive dims (${a}, ${b})')
	}
	elems := checked_mul_u64(u64(a), u64(b))!
	return checked_mul_u64(elems, u64(2))!
}

fn ensure_fp8_scale_buf(mut ws GpuModelWeights, min_bytes u64, stream cuda.Stream) !voidptr {
	if ws.fp8_scale_buf != unsafe { nil } && min_bytes <= ws.fp8_scale_bytes {
		return ws.fp8_scale_buf
	}
	new_ptr := cuda.malloc_device(min_bytes)!
	old_ptr := ws.fp8_scale_buf
	old_bytes := ws.fp8_scale_bytes
	if old_ptr != unsafe { nil } {
		if stream != unsafe { nil } {
			rc := cuda.stream_synchronize(stream)
			if rc != 0 {
				cuda.free_device(new_ptr)
				return error('ensure_fp8_scale_buf: stream sync failed before free rc=${rc}')
			}
		}
		cuda.free_device(old_ptr)
		if ws.total_vram_bytes >= old_bytes {
			ws.total_vram_bytes -= old_bytes
		} else {
			ws.total_vram_bytes = 0
		}
	}
	ws.fp8_scale_buf = new_ptr
	ws.fp8_scale_bytes = min_bytes
	ws.fp8_unit_cached = false
	ws.total_vram_bytes += min_bytes
	return new_ptr
}

fn fp8_resolve_row_scales(d &GpuTensorBuf, n_dim int, mut ws GpuModelWeights, stream cuda.Stream) !voidptr {
	if n_dim <= 0 {
		return error('gpu_linear_bf16: invalid n_dim=${n_dim} for FP8 scale resolution')
	}
	scale_bytes := checked_mul_u64(u64(n_dim), u64(sizeof(f32)))!
	cache_key := if d.name.len > 0 { '${d.name}:${n_dim}' } else { '' }
	if cache_key.len > 0 {
		if cached := ws.fp8_row_scale_cache[cache_key] {
			if cached.dev_ptr != unsafe { nil } && cached.bytes >= scale_bytes {
				return cached.dev_ptr
			}
		}
	}
	base := if d.name.ends_with('.weight') {
		d.name.all_before_last('.weight')
	} else {
		d.name
	}
	cands := if d.name.len > 0 {
		['${d.name}_scale', '${base}.weight_scale', '${base}.scale_weight', '${base}.scale']
	} else {
		[]string{}
	}
	mut alloc_ptr := voidptr(unsafe { nil })
	mut committed := false
	defer {
		if !committed && alloc_ptr != unsafe { nil } {
			cuda.free_device(alloc_ptr)
		}
	}
	for key in cands {
		if sc := ws.dense_tensors[key] {
			dt := sc.dtype.trim_space().to_upper()
			if sc.dev_ptr == unsafe { nil } || (dt != 'F32' && dt != 'FP32' && dt != 'FLOAT32') {
				return error('gpu_linear_bf16: FP8 scale tensor ${key} must be non-nil F32, got ${sc.dtype}')
			}
			if sc.bytes >= scale_bytes {
				return sc.dev_ptr
			}
			if sc.bytes == u64(sizeof(f32)) {
				// Read the scalar once per weight key and cache the broadcast [n_dim] device buffer.
				mut s0 := f32(0.0)
				if cuda.stream_synchronize(stream) != 0 {
					return error('gpu_linear_bf16: stream sync failed reading scalar scale ${key}')
				}
				if cuda.memcpy_sync(voidptr(&s0), sc.dev_ptr, u64(sizeof(f32)),
					cuda.cuda_memcpy_device_to_host) != 0 {
					return error('gpu_linear_bf16: D2H copy failed reading scalar scale ${key}')
				}
				if !is_finite_f32(s0) {
					return error('gpu_linear_bf16: non-finite scalar FP8 scale ${s0} for ${key}')
				}
				if cache_key.len > 0 {
					s_ptr := cuda.malloc_device(scale_bytes)!
					alloc_ptr = s_ptr
					if cuda.diff_broadcast_f32(unsafe { &f32(s_ptr) }, s0, i64(n_dim), stream) != 0 {
						return error('gpu_linear_bf16: diff_broadcast_f32 failed for scalar scale ${key}')
					}
					if ws.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
						ws.fp8_stream = stream
					}
					ws.fp8_row_scale_cache[cache_key] = GpuTensorBuf{
						name:    cache_key
						dev_ptr: s_ptr
						bytes:   scale_bytes
						dtype:   'F32'
						shape:   [i64(n_dim)]
					}
					committed = true
					ws.total_vram_bytes = checked_add_u64(ws.total_vram_bytes, scale_bytes) or {
						ws.total_vram_bytes
					}
					return s_ptr
				}
				s_ptr := ensure_fp8_scale_buf(mut ws, scale_bytes, stream)!
				ws.fp8_unit_cached = false
				ws.fp8_stream = stream
				if cuda.diff_broadcast_f32(unsafe { &f32(s_ptr) }, s0, i64(n_dim), stream) != 0 {
					return error('gpu_linear_bf16: diff_broadcast_f32 failed for scalar scale ${key}')
				}
				return s_ptr
			}
			return error('gpu_linear_bf16: FP8 scale tensor ${key} byte size ${sc.bytes} != 4 or >= ${scale_bytes}')
		}
	}
	if !ws.allow_unscaled_fp8 {
		return error('gpu_linear_bf16: missing required FP8 scale tensor for ${d.name} (tried: ${cands.join(', ')})')
	}
	// Explicit opt-in unscaled FP8 checkpoint policy (e.g. verified RealFlux EXL3 flux1).
	unit_key := '__unit_fp8_scale__:${n_dim}'
	if cached := ws.fp8_row_scale_cache[unit_key] {
		if cached.dev_ptr != unsafe { nil } && cached.bytes >= scale_bytes {
			return cached.dev_ptr
		}
	}
	s_ptr := cuda.malloc_device(scale_bytes)!
	alloc_ptr = s_ptr
	if cuda.diff_broadcast_f32(unsafe { &f32(s_ptr) }, f32(1.0), i64(n_dim), stream) != 0 {
		return error('gpu_linear_bf16: diff_broadcast_f32 failed for unscaled FP8 policy buffer (${d.name})')
	}
	if ws.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		ws.fp8_stream = stream
	}
	ws.fp8_row_scale_cache[unit_key] = GpuTensorBuf{
		name:    unit_key
		dev_ptr: s_ptr
		bytes:   scale_bytes
		dtype:   'F32'
		shape:   [i64(n_dim)]
	}
	committed = true
	ws.total_vram_bytes = checked_add_u64(ws.total_vram_bytes, scale_bytes) or {
		ws.total_vram_bytes
	}
	return s_ptr
}

fn gpu_pack_svdquant_w4_layer(mut ws GpuModelWeights, key string, w_bf16 voidptr, n_dim int, k_dim int, group_size int, symmetric bool, stream cuda.Stream) !GpuSvdQuantLayer {
	if w_bf16 == unsafe { nil } {
		return error('gpu_pack_svdquant_w4_layer(${key}): w_bf16 must be non-nil')
	}
	if n_dim <= 0 || k_dim <= 0 || group_size <= 0 {
		return error('gpu_pack_svdquant_w4_layer(${key}): invalid dims n=${n_dim} k=${k_dim} group_size=${group_size}')
	}
	if (group_size & 31) != 0 || (k_dim % group_size) != 0 {
		return error('gpu_pack_svdquant_w4_layer(${key}): group_size=${group_size} must be multiple of 32 dividing k=${k_dim}')
	}
	num_groups := k_dim / group_size
	w_packed_bytes := checked_mul_u64(u64(n_dim), u64(k_dim / 2))!
	w_scale_bytes := checked_mul_u64(checked_mul_u64(u64(n_dim), u64(num_groups))!,
		u64(sizeof(f32)))!

	base := svdquant_base_name(key)
	mut l1_ptr := voidptr(unsafe { nil })
	mut l2_ptr := voidptr(unsafe { nil })
	mut rank := 0
	l1_key := '${base}.lowrank_a'
	l2_key := '${base}.lowrank_b'
	has_l1 := l1_key in ws.dense_tensors
	has_l2 := l2_key in ws.dense_tensors
	if has_l1 != has_l2 {
		return error('gpu_pack_svdquant_w4_layer(${key}): lowrank_a and lowrank_b must both be present or both absent')
	}
	if has_l1 {
		l1_buf := ws.dense_tensors[l1_key] or {
			return error('gpu_pack_svdquant_w4_layer(${key}): missing ${l1_key}')
		}
		l2_buf := ws.dense_tensors[l2_key] or {
			return error('gpu_pack_svdquant_w4_layer(${key}): missing ${l2_key}')
		}
		l1_row_bytes := checked_mul_u64(u64(k_dim), u64(2))!
		if l1_buf.dev_ptr == unsafe { nil } || l2_buf.dev_ptr == unsafe { nil }
			|| !is_bf16_dtype_exact(l1_buf.dtype) || !is_bf16_dtype_exact(l2_buf.dtype)
			|| l1_buf.bytes == 0 || (l1_buf.bytes % l1_row_bytes) != 0 {
			return error('gpu_pack_svdquant_w4_layer(${key}): invalid lowrank buffers ${l1_key}/${l2_key}')
		}
		rank_u64 := l1_buf.bytes / l1_row_bytes
		need_l2 := checked_mul_u64(checked_mul_u64(rank_u64, u64(n_dim))!, u64(2))!
		if rank_u64 == 0 || l2_buf.bytes != need_l2 {
			return error('gpu_pack_svdquant_w4_layer(${key}): ${l2_key} bytes=${l2_buf.bytes} != ${need_l2}')
		}
		l1_ptr = l1_buf.dev_ptr
		l2_ptr = l2_buf.dev_ptr
		rank = int(rank_u64)
	}

	d_packed := cuda.malloc_device(w_packed_bytes)!
	mut d_scale := voidptr(unsafe { nil })
	mut d_zero := voidptr(unsafe { nil })
	mut committed := false
	mut pack_launched := false
	defer {
		if !committed {
			if pack_launched && stream != unsafe { nil } {
				sync_stream_log(stream, 'gpu_pack_svdquant_w4_layer.cleanup')
			}
			if d_zero != unsafe { nil } {
				cuda.free_device(d_zero)
			}
			if d_scale != unsafe { nil } {
				cuda.free_device(d_scale)
			}
			if d_packed != unsafe { nil } {
				cuda.free_device(d_packed)
			}
		}
	}
	d_scale = cuda.malloc_device(w_scale_bytes)!
	if !symmetric {
		d_zero = cuda.malloc_device(w_scale_bytes)!
	}
	rc := cuda.diff_svdquant_pack_w4(w_bf16, unsafe { &u8(d_packed) },
		unsafe { &f32(d_scale) }, unsafe { &f32(d_zero) }, i32(n_dim), i32(k_dim),
		i32(group_size), stream)
	if rc != 0 {
		return error('gpu_pack_svdquant_w4_layer(${key}): cuda.diff_svdquant_pack_w4 failed rc=${rc}')
	}
	pack_launched = true
	mut total := checked_add_u64(w_packed_bytes, w_scale_bytes)!
	if !symmetric {
		total = checked_add_u64(total, w_scale_bytes)!
	}
	if old := ws.svdquant_layers[key] {
		if old.owns_buffers {
			if stream != unsafe { nil } {
				rc_sync := cuda.stream_synchronize(stream)
				if rc_sync != 0 {
					return error('upload_svdquant_layer: stream_synchronize before replacing ${key} failed rc=${rc_sync}')
				}
			}
			if old.w_packed != unsafe { nil } {
				cuda.free_device(voidptr(old.w_packed))
			}
			if old.w_scale != unsafe { nil } {
				cuda.free_device(voidptr(old.w_scale))
			}
			if old.w_zero != unsafe { nil } {
				cuda.free_device(voidptr(old.w_zero))
			}
			if ws.total_vram_bytes >= old.total_bytes {
				ws.total_vram_bytes -= old.total_bytes
			} else {
				ws.total_vram_bytes = 0
			}
		}
	}
	if ws.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		ws.fp8_stream = stream
	}
	layer := GpuSvdQuantLayer{
		name:         key
		w_packed:     unsafe { &u8(d_packed) }
		w_scale:      unsafe { &f32(d_scale) }
		w_zero:       unsafe { &f32(d_zero) }
		l1_bf16:      l1_ptr
		l2_bf16:      l2_ptr
		bias_bf16:    unsafe { nil }
		in_features:  k_dim
		out_features: n_dim
		group_size:   group_size
		rank:         rank
		symmetric:    symmetric
		total_bytes:  total
		owns_buffers: true
	}
	ws.svdquant_layers[key] = layer
	committed = true
	ws.total_vram_bytes = checked_add_u64(ws.total_vram_bytes, total) or { ws.total_vram_bytes }
	return layer
}

fn gpu_run_svdquant_w4a4_bf16(x_bf16 voidptr, layer &GpuSvdQuantLayer, out_bf16 voidptr, rows int, fuse_bias bool, mut ws GpuModelWeights, stream cuda.Stream) ! {
	k_dim := layer.in_features
	n_dim := layer.out_features
	validate_svdquant_layer(layer, k_dim, n_dim)!
	num_groups := k_dim / layer.group_size
	x_packed_bytes := checked_mul_u64(u64(rows), u64(k_dim / 2))!
	x_scale_bytes := checked_mul_u64(checked_mul_u64(u64(rows), u64(num_groups))!,
		u64(sizeof(f32)))!
	x_zero_bytes := if !layer.symmetric { x_scale_bytes } else { u64(0) }
	tmp_lr_bytes := if layer.rank > 0 {
		checked_mul_u64(checked_mul_u64(u64(rows), u64(layer.rank))!, u64(sizeof(f32)))!
	} else {
		u64(0)
	}
	xp_al := gpu_align_up_u64(x_packed_bytes, 256)
	xs_al := gpu_align_up_u64(x_scale_bytes, 256)
	xz_al := gpu_align_up_u64(x_zero_bytes, 256)
	lr_al := gpu_align_up_u64(tmp_lr_bytes, 256)
	total_ws := checked_add_u64(checked_add_u64(xp_al, xs_al)!, checked_add_u64(xz_al, lr_al)!)!
	base_ptr := ensure_gpu_workspace_on_stream(mut ws, total_ws, stream)!
	x_packed_scratch := unsafe { &u8(base_ptr) }
	x_scale_scratch := unsafe { &f32(gpu_ptr_add(base_ptr, xp_al)) }
	x_zero_scratch := if !layer.symmetric {
		unsafe { &f32(gpu_ptr_add(base_ptr, xp_al + xs_al)) }
	} else {
		unsafe { &f32(nil) }
	}
	tmp_lr_scratch := if layer.rank > 0 {
		unsafe { &f32(gpu_ptr_add(base_ptr, xp_al + xs_al + xz_al)) }
	} else {
		unsafe { &f32(nil) }
	}
	bias_ptr := if fuse_bias { layer.bias_bf16 } else { voidptr(unsafe { nil }) }
	sym_flag := if layer.symmetric { i32(1) } else { i32(0) }
	rc := cuda.diff_svdquant_w4a4_bf16(x_bf16, layer.w_packed, layer.w_scale, layer.w_zero,
		layer.l1_bf16, layer.l2_bf16, bias_ptr, out_bf16, x_packed_scratch,
		x_scale_scratch, x_zero_scratch, tmp_lr_scratch, i32(rows), i32(n_dim), i32(k_dim),
		i32(layer.group_size), i32(layer.rank), sym_flag, stream)
	if rc != 0 {
		return error('gpu_linear_bf16: cuda.diff_svdquant_w4a4_bf16(${layer.name}) failed rc=${rc}')
	}
}

// svdquant_quant_shared_act_w4 dynamically quantizes a shared BF16 activation
// buffer [rows, k_dim] into group-scaled INT4 nibbles/scales/zeros in ws's
// bounded scratch buffer via cuda.diff_svdquant_quant_act_w4. Returns immediately
// with nil pointers when ws.svdquant_layers is empty (zero overhead when unused
// and zero double-quantization on the hot gpu_run_svdquant_w4a4_bf16 path).
@[unsafe]
fn svdquant_quant_shared_act_w4(x_bf16 voidptr, rows int, k_dim int, group_size int, symmetric bool, mut ws GpuModelWeights, stream cuda.Stream) !(&u8, &f32, &f32) {
	if ws.svdquant_layers.len == 0 {
		return unsafe { nil }, unsafe { nil }, unsafe { nil }
	}
	if x_bf16 == unsafe { nil } || rows <= 0 || k_dim <= 0 || group_size <= 0
		|| (group_size & 31) != 0 || (k_dim % group_size) != 0 {
		return error('svdquant_quant_shared_act_w4: invalid args rows=${rows} k=${k_dim} group_size=${group_size}')
	}
	num_groups := k_dim / group_size
	xp_bytes := checked_mul_u64(u64(rows), u64(k_dim / 2))!
	xs_bytes := checked_mul_u64(checked_mul_u64(u64(rows), u64(num_groups))!,
		u64(sizeof(f32)))!
	xz_bytes := if !symmetric { xs_bytes } else { u64(0) }
	xp_al := gpu_align_up_u64(xp_bytes, 256)
	xs_al := gpu_align_up_u64(xs_bytes, 256)
	xz_al := gpu_align_up_u64(xz_bytes, 256)
	total_ws := checked_add_u64(checked_add_u64(xp_al, xs_al)!, xz_al)!
	base_ptr := ensure_gpu_workspace_on_stream(mut ws, total_ws, stream)!
	x_packed := unsafe { &u8(base_ptr) }
	x_scale := unsafe { &f32(gpu_ptr_add(base_ptr, xp_al)) }
	x_zero := if !symmetric {
		unsafe { &f32(gpu_ptr_add(base_ptr, xp_al + xs_al)) }
	} else {
		unsafe { &f32(nil) }
	}
	rc := cuda.diff_svdquant_quant_act_w4(x_bf16, x_packed, x_scale, x_zero, i32(rows),
		i32(k_dim), i32(group_size), stream)
	if rc != 0 {
		return error('svdquant_quant_shared_act_w4: cuda.diff_svdquant_quant_act_w4 failed rc=${rc}')
	}
	return x_packed, x_scale, x_zero
}

// exl3_get_or_cache_had_bf16 returns a device-resident [n_dim, k_dim] BF16
// weight matrix with suh/svh FWHT-128 folded in, eliminating repeated trellis
// reconstruction across denoising steps. Stored in ws.bf16_cache so
// free_gpu_weights synchronizes ws.fp8_stream and frees every buffer cleanly.
// Returns nil when unsupported, VRAM headroom (< 8 GiB) is insufficient,
// the 4 GiB per-runtime EXL3 cache cap would be exceeded, or any CUDA
// allocation/kernel call fails so the caller falls back cleanly to
// exl3_linear_forward_f16_gpu.
fn exl3_get_or_cache_had_bf16(layer &GpuExl3Layer, k_dim int, n_dim int, mut ws GpuModelWeights, stream cuda.Stream) voidptr {
	if !cuda.is_cuda_enabled() || layer.trellis == unsafe { nil }
		|| layer.suh == unsafe { nil } || layer.svh == unsafe { nil } {
		return unsafe { nil }
	}
	if !exl3_dequant_cache_supported(layer.bits, layer.codebook_id, k_dim, n_dim) {
		return unsafe { nil }
	}
	cache_key := exl3_dequant_cache_key(layer.trellis, layer.suh, layer.svh, k_dim, n_dim,
		layer.bits, layer.codebook_id)
	if cached := ws.bf16_cache[cache_key] {
		if cached.dev_ptr != unsafe { nil } {
			return cached.dev_ptr
		}
	}
	mut current_cached_bytes := u64(0)
	for k, buf in ws.bf16_cache {
		if k.starts_with('__exl3_had_bf16__:') {
			current_cached_bytes = checked_add_u64(current_cached_bytes, buf.bytes) or {
				return unsafe { nil }
			}
		}
	}
	free_b, _ := cuda.mem_info_bytes() or { return unsafe { nil } }
	if !exl3_dequant_cache_can_fit(free_b, current_cached_bytes, k_dim, n_dim) {
		return unsafe { nil }
	}
	elems := checked_mul_u64(u64(k_dim), u64(n_dim)) or { return unsafe { nil } }
	f32_bytes := checked_mul_u64(elems, u64(4)) or { return unsafe { nil } }
	bf16_bytes := checked_mul_u64(elems, u64(2)) or { return unsafe { nil } }
	d_f32 := cuda.malloc_device(f32_bytes) or { return unsafe { nil } }
	d_bf16 := cuda.malloc_device(bf16_bytes) or {
		cuda.free_device(d_f32)
		return unsafe { nil }
	}
	rc_dq := cuda.eg2_dequant_exl3_had_f32(layer.trellis, layer.suh, layer.svh, d_f32, k_dim,
		n_dim, layer.bits, layer.codebook_id, stream)
	if rc_dq != 0 {
		sync_stream_log(stream, 'exl3_get_or_cache_had_bf16.dequant_err')
		cuda.free_device(d_bf16)
		cuda.free_device(d_f32)
		return unsafe { nil }
	}
	rc_cast := cuda.diff_cast_bf16_f32(d_f32, d_bf16, i64(elems), 1, stream)
	if rc_cast != 0 {
		sync_stream_log(stream, 'exl3_get_or_cache_had_bf16.cast_err')
		cuda.free_device(d_bf16)
		cuda.free_device(d_f32)
		return unsafe { nil }
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		cuda.free_device(d_bf16)
		cuda.free_device(d_f32)
		return unsafe { nil }
	}
	cuda.free_device(d_f32)
	if ws.fp8_stream == unsafe { nil } && stream != unsafe { nil } {
		ws.fp8_stream = stream
	}
	ws.bf16_cache[cache_key] = GpuTensorBuf{
		name:    cache_key
		dev_ptr: d_bf16
		bytes:   bf16_bytes
		dtype:   'BF16'
		shape:   [i64(n_dim), i64(k_dim)]
	}
	ws.total_vram_bytes = checked_add_u64(ws.total_vram_bytes, bf16_bytes) or {
		ws.total_vram_bytes
	}
	ws.exl3_had_cache_bytes = checked_add_u64(ws.exl3_had_cache_bytes, bf16_bytes) or {
		ws.exl3_had_cache_bytes
	}
	return d_bf16
}

// gpu_linear_bf16 executes a BF16 linear layer (out_bf16 = x_bf16 @ W^T) using
// an EXL3 quantized layer, an SVDQuant W4A4 layer (.qweight/INT4/W4/SVDQUANT),
// or a dense FP16/BF16/F8_E4M3 weight tensor, followed by non-destructive overlay
// of zero or more LoRA adapters.
pub fn gpu_linear_bf16(x_bf16 voidptr, exl3 ?GpuExl3Layer, dense ?GpuTensorBuf, out_bf16 voidptr, rows int, k_dim int, n_dim int, mut ws GpuModelWeights, loras []GpuLoraAdapter, stream cuda.Stream) ! {
	if x_bf16 == unsafe { nil } || out_bf16 == unsafe { nil } {
		return error('gpu_linear_bf16: x_bf16 and out_bf16 must be non-nil')
	}
	if rows <= 0 || k_dim <= 0 || n_dim <= 0 {
		return error('gpu_linear_bf16: invalid dims rows=${rows} k=${k_dim} n=${n_dim}')
	}
	has_exl3 := exl3 != none
	has_dense := dense != none
	if has_exl3 == has_dense {
		return error('gpu_linear_bf16: exactly one of exl3 or dense weight source must be provided')
	}
	for ad in loras {
		validate_gpu_lora_adapter_rows(&ad, rows, k_dim, n_dim)!
	}

	x_f16_bytes := checked_elem_bytes_2(rows, k_dim)!
	y_f16_bytes := checked_elem_bytes_2(rows, n_dim)!
	x_f16_aligned := gpu_align_up_u64(x_f16_bytes, 256)
	y_f16_aligned := gpu_align_up_u64(y_f16_bytes, 256)

	if layer := exl3 {
		if layer.trellis == unsafe { nil } {
			return error('gpu_linear_bf16: exl3 layer ${layer.name} trellis pointer is nil')
		}
		if layer.in_features != k_dim || layer.out_features != n_dim {
			return error('gpu_linear_bf16: exl3 layer ${layer.name} dims (${layer.in_features}x${layer.out_features}) != (${k_dim}x${n_dim})')
		}
		cached_w_bf16 := exl3_get_or_cache_had_bf16(&layer, k_dim, n_dim, mut ws, stream)
		if cached_w_bf16 != unsafe { nil } {
			rc := cuda.diff_linear_bf16(x_bf16, cached_w_bf16, unsafe { nil }, out_bf16, rows,
				k_dim, n_dim, stream)
			if rc != 0 {
				return error('gpu_linear_bf16: cached EXL3 diff_linear_bf16(${layer.name}) failed rc=${rc}')
			}
		} else if layer.suh != unsafe { nil } && layer.svh != unsafe { nil }
			&& exl3_dequant_cache_supported(layer.bits, layer.codebook_id, k_dim, n_dim) {
			// Transient BF16 dequant in reusable workspace: zero persistent VRAM growth
			// and full BF16 dynamic range (avoids FP16 overflow on T5-XXL activations).
			w_elems := checked_mul_u64(u64(k_dim), u64(n_dim))!
			w_f32_bytes := checked_mul_u64(w_elems, u64(4))!
			w_bf16_bytes := checked_mul_u64(w_elems, u64(2))!
			w_f32_al := gpu_align_up_u64(w_f32_bytes, 256)
			w_bf16_al := gpu_align_up_u64(w_bf16_bytes, 256)
			total_ws := checked_add_u64(w_f32_al, w_bf16_al)!
			base_ptr := ensure_gpu_workspace_on_stream(mut ws, total_ws, stream)!
			d_w_f32 := base_ptr
			d_w_bf16 := gpu_ptr_add(d_w_f32, w_f32_al)
			rc_dq := cuda.eg2_dequant_exl3_had_f32(layer.trellis, layer.suh, layer.svh,
				d_w_f32, k_dim, n_dim, layer.bits, layer.codebook_id, stream)
			if rc_dq != 0 {
				return error('gpu_linear_bf16: transient eg2_dequant_exl3_had_f32(${layer.name}) failed rc=${rc_dq}')
			}
			rc_cast := cuda.diff_cast_bf16_f32(d_w_f32, d_w_bf16, i64(w_elems), 1, stream)
			if rc_cast != 0 {
				return error('gpu_linear_bf16: transient diff_cast_bf16_f32(${layer.name}) failed rc=${rc_cast}')
			}
			rc := cuda.diff_linear_bf16(x_bf16, d_w_bf16, unsafe { nil }, out_bf16, rows,
				k_dim, n_dim, stream)
			if rc != 0 {
				return error('gpu_linear_bf16: transient EXL3 diff_linear_bf16(${layer.name}) failed rc=${rc}')
			}
		} else {
			work_x_bytes := checked_elem_bytes_2(rows, k_dim)!
			w_f16_bytes := checked_elem_bytes_2(k_dim, n_dim)!
			row_exp_bytes := checked_mul_u64(u64(rows), u64(sizeof(i32)))!
			work_x_aligned := gpu_align_up_u64(work_x_bytes, 256)
			w_f16_aligned := gpu_align_up_u64(w_f16_bytes, 256)
			row_exp_aligned := gpu_align_up_u64(row_exp_bytes, 256)
			total_ws := checked_add_u64(checked_add_u64(x_f16_aligned, y_f16_aligned)!,
				checked_add_u64(checked_add_u64(work_x_aligned, w_f16_aligned)!, row_exp_aligned)!)!
			base_ptr := ensure_gpu_workspace_on_stream(mut ws, total_ws, stream)!
			x_f16 := base_ptr
			y_f16 := gpu_ptr_add(x_f16, x_f16_aligned)
			work_x := gpu_ptr_add(y_f16, y_f16_aligned)
			w_f16_scratch := gpu_ptr_add(work_x, work_x_aligned)
			d_row_exp := unsafe { &i32(gpu_ptr_add(w_f16_scratch, w_f16_aligned)) }

			rc_pre := cuda.diff_bf16_to_f16_row_prescale(x_bf16, x_f16, d_row_exp, i32(rows),
				i32(k_dim), stream)
			if rc_pre != 0 {
				return error('gpu_linear_bf16: diff_bf16_to_f16_row_prescale(${layer.name}) failed rc=${rc_pre}')
			}
			desc := Exl3LinearDesc{
				name:            layer.name
				bits_per_weight: layer.bits
				codebook_id:     layer.codebook_id
				in_features:     layer.in_features
				out_features:    layer.out_features
				has_suh:         layer.suh != unsafe { nil }
				has_svh:         layer.svh != unsafe { nil }
			}
			rc := exl3_linear_forward_f16_gpu(&desc, x_f16, layer.trellis, layer.suh, layer.svh,
				work_x, w_f16_scratch, y_f16, rows, stream)
			if rc != 0 {
				return error('gpu_linear_bf16: exl3_linear_forward_f16_gpu(${layer.name}) failed rc=${rc}')
			}
			rc_un := cuda.diff_f16_to_bf16_row_unscale(y_f16, out_bf16, d_row_exp, i32(rows),
				i32(n_dim), stream)
			if rc_un != 0 {
				return error('gpu_linear_bf16: diff_f16_to_bf16_row_unscale(${layer.name}) failed rc=${rc_un}')
			}
		}
	} else if d := dense {
		if d.dev_ptr == unsafe { nil } {
			return error('gpu_linear_bf16: dense tensor ${d.name} dev_ptr is nil')
		}
		dtype_up := d.dtype.trim_space().to_upper()
		is_fp8 := dtype_up == 'F8_E4M3' || dtype_up == 'FP8' || dtype_up == 'FP8_E4M3'
		is_svdquant := d.name.ends_with('.qweight') || dtype_up == 'INT4' || dtype_up == 'W4'
			|| dtype_up == 'SVDQUANT' || dtype_up == 'SVDQUANT_W4'
		if is_svdquant {
			layer := resolve_svdquant_layer(&ws, &d, k_dim, n_dim)!
			gpu_run_svdquant_w4a4_bf16(x_bf16, &layer, out_bf16, rows, false, mut ws, stream)!
		} else if is_fp8 {
			w_fp8_bytes := checked_mul_u64(u64(k_dim), u64(n_dim))!
			if d.bytes < w_fp8_bytes {
				return error('gpu_linear_bf16: FP8 dense tensor ${d.name} too small (${d.bytes} < ${w_fp8_bytes})')
			}
			s_ptr := fp8_resolve_row_scales(&d, n_dim, mut ws, stream)!
			if ws.use_native_fp8_gemm {
				x_fp8_bytes := checked_mul_u64(u64(rows), u64(k_dim))!
				x_scale_bytes := checked_mul_u64(u64(rows), u64(sizeof(f32)))!
				x_fp8_al := gpu_align_up_u64(x_fp8_bytes, 256)
				x_scale_al := gpu_align_up_u64(x_scale_bytes, 256)
				total_ws := checked_add_u64(x_fp8_al, x_scale_al)!
				base_ptr := ensure_gpu_workspace_on_stream(mut ws, total_ws, stream)!
				x_fp8_scratch := unsafe { &u8(base_ptr) }
				x_scale_scratch := unsafe { &f32(gpu_ptr_add(base_ptr, x_fp8_al)) }
				rc := cuda.diff_linear_fp8_e4m3_bf16(x_bf16, unsafe { &u8(d.dev_ptr) },
					unsafe { &f32(s_ptr) }, unsafe { nil }, out_bf16, x_fp8_scratch,
					x_scale_scratch, i32(rows), i32(k_dim), i32(n_dim), i32(0), stream)
				if rc != 0 {
					return error('gpu_linear_bf16: cuda.diff_linear_fp8_e4m3_bf16(${d.name}) failed rc=${rc}')
				}
			} else {
				rc := cuda.gemv_dense_bf16_fp8(x_bf16, unsafe { &u8(d.dev_ptr) },
					unsafe { &f32(s_ptr) }, out_bf16, i32(rows), i32(k_dim), i32(n_dim),
					stream)
				if rc != 0 {
					return error('gpu_linear_bf16: cuda.gemv_dense_bf16_fp8(${d.name}) failed rc=${rc}')
				}
			}
		} else {
			w_bytes := checked_elem_bytes_2(k_dim, n_dim)!
			if d.bytes < w_bytes {
				return error('gpu_linear_bf16: dense tensor ${d.name} too small (${d.bytes} < ${w_bytes})')
			}
			is_bf16 := dtype_up == 'BF16' || dtype_up == 'BFLOAT16'
			is_f16 := dtype_up == 'F16' || dtype_up == 'FP16' || dtype_up == 'FLOAT16'
			if is_bf16 {
				if ws.svdquant_group_size > 0 && (ws.svdquant_group_size & 31) == 0
					&& (k_dim % ws.svdquant_group_size) == 0 {
					mut use_cached := false
					mut sq_layer := GpuSvdQuantLayer{}
					if cached := ws.svdquant_layers[d.name] {
						if cached.in_features == k_dim && cached.out_features == n_dim
							&& cached.group_size == ws.svdquant_group_size {
							sq_layer = cached
							use_cached = true
						}
					}
					if !use_cached {
						sq_layer = gpu_pack_svdquant_w4_layer(mut ws, d.name, d.dev_ptr,
							n_dim, k_dim, ws.svdquant_group_size, true, stream)!
					}
					gpu_run_svdquant_w4a4_bf16(x_bf16, &sq_layer, out_bf16, rows, false,
						mut ws, stream)!
				} else {
					// Native BF16 TensorCore cuBLAS GEMM (FP32 compute) with zero workspace
					// allocation and zero BF16->F16->BF16 rounding loss.
					rc := cuda.diff_linear_bf16(x_bf16, d.dev_ptr, unsafe { nil }, out_bf16,
						rows, k_dim, n_dim, stream)
					if rc != 0 {
						return error('gpu_linear_bf16: cuda.diff_linear_bf16(${d.name}) failed rc=${rc}')
					}
				}
			} else if is_f16 {
				row_exp_bytes := checked_mul_u64(u64(rows), u64(sizeof(i32)))!
				row_exp_aligned := gpu_align_up_u64(row_exp_bytes, 256)
				total_ws := checked_add_u64(checked_add_u64(x_f16_aligned, y_f16_aligned)!,
					row_exp_aligned)!
				base_ptr := ensure_gpu_workspace_on_stream(mut ws, total_ws, stream)!
				x_f16 := base_ptr
				y_f16 := gpu_ptr_add(x_f16, x_f16_aligned)
				d_row_exp := unsafe { &i32(gpu_ptr_add(y_f16, y_f16_aligned)) }

				rc_pre := cuda.diff_bf16_to_f16_row_prescale(x_bf16, x_f16, d_row_exp,
					i32(rows), i32(k_dim), stream)
				if rc_pre != 0 {
					return error('gpu_linear_bf16: diff_bf16_to_f16_row_prescale(${d.name}) failed rc=${rc_pre}')
				}
				rc := cuda.gemv_dense(x_f16, d.dev_ptr, y_f16, i32(rows), i32(k_dim),
					i32(n_dim), 0, stream)
				if rc != 0 {
					return error('gpu_linear_bf16: cuda.gemv_dense(${d.name}) failed rc=${rc}')
				}
				rc_un := cuda.diff_f16_to_bf16_row_unscale(y_f16, out_bf16, d_row_exp,
					i32(rows), i32(n_dim), stream)
				if rc_un != 0 {
					return error('gpu_linear_bf16: diff_f16_to_bf16_row_unscale(${d.name}) failed rc=${rc_un}')
				}
			} else {
				return error('gpu_linear_bf16: unsupported dense dtype ${d.dtype} for ${d.name}')
			}
		}
	}

	for ad in loras {
		if ad.scale == 0.0 {
			continue
		}
		if ad.tmp_rank_bytes > 0 {
			rc_lora := cuda.diff_lora_apply_bf16_checked(x_bf16, out_bf16, ad.a_mat, ad.b_mat,
				voidptr(ad.tmp_rank), ad.tmp_rank_bytes, i32(rows), i32(k_dim), i32(n_dim),
				i32(ad.rank), ad.scale, stream)
			if rc_lora != 0 {
				return error('gpu_linear_bf16: diff_lora_apply_bf16_checked failed rc=${rc_lora} (rows=${rows} rank=${ad.rank} tmp_bytes=${ad.tmp_rank_bytes})')
			}
		} else {
			lora_apply_bf16(x_bf16, out_bf16, ad.a_mat, ad.b_mat, ad.tmp_rank, rows, k_dim,
				n_dim, ad.rank, ad.scale, stream)!
		}
	}
}

// gpu_dit_attention_block runs AdaLN modulation, 3D or 4D multi-axis RoPE on Q/K,
// causal-prefix MMDiT SDPA, gated residual addition, and post-block finite assertion.
pub fn gpu_dit_attention_block(x_bf16 voidptr, shift_bf16 voidptr, scale_bf16 voidptr, gate_bf16 voidptr, norm_out_bf16 voidptr, q_bf16 voidptr, k_bf16 voidptr, v_bf16 voidptr, attn_out_bf16 voidptr, out_bf16 voidptr, pos_buf &int, is_4d bool, rope_dims []int, theta f32, seq_len int, kv_len int, num_heads int, head_dim int, causal_prefix_len int, eps f32, sm_scale f32, d_nonfinite &int, stream cuda.Stream) ! {
	if x_bf16 == unsafe { nil } || shift_bf16 == unsafe { nil } || scale_bf16 == unsafe { nil }
		|| gate_bf16 == unsafe { nil } || norm_out_bf16 == unsafe { nil }
		|| q_bf16 == unsafe { nil } || k_bf16 == unsafe { nil } || v_bf16 == unsafe { nil }
		|| attn_out_bf16 == unsafe { nil } || out_bf16 == unsafe { nil } {
		return error('gpu_dit_attention_block: tensor pointers must be non-nil')
	}
	if pos_buf == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_dit_attention_block: pos_buf and d_nonfinite must be non-nil')
	}
	if seq_len <= 0 || kv_len < seq_len || num_heads <= 0 || head_dim <= 0 {
		return error('gpu_dit_attention_block: invalid dims seq=${seq_len} kv=${kv_len} heads=${num_heads} head_dim=${head_dim}')
	}
	expected_axes := if is_4d { 4 } else { 3 }
	if rope_dims.len != expected_axes {
		return error('gpu_dit_attention_block: expected ${expected_axes} rope_dims entries, got ${rope_dims.len}')
	}
	dim := num_heads * head_dim
	adaln_modulate_bf16(x_bf16, shift_bf16, scale_bf16, norm_out_bf16, seq_len, dim, eps,
		stream)!
	if is_4d {
		mrope_4d_bf16(q_bf16, pos_buf, seq_len, num_heads, head_dim, rope_dims[0], rope_dims[1],
			rope_dims[2], rope_dims[3], theta, stream)!
		mrope_4d_bf16(k_bf16, pos_buf, kv_len, num_heads, head_dim, rope_dims[0], rope_dims[1],
			rope_dims[2], rope_dims[3], theta, stream)!
	} else {
		mrope_3d_bf16(q_bf16, pos_buf, seq_len, num_heads, head_dim, rope_dims[0], rope_dims[1],
			rope_dims[2], theta, stream)!
		mrope_3d_bf16(k_bf16, pos_buf, kv_len, num_heads, head_dim, rope_dims[0], rope_dims[1],
			rope_dims[2], theta, stream)!
	}
	causal_mmdit_sdpa_bf16(q_bf16, k_bf16, v_bf16, attn_out_bf16, seq_len, kv_len, num_heads,
		head_dim, causal_prefix_len, sm_scale, stream)!
	gated_residual_bf16(x_bf16, attn_out_bf16, gate_bf16, out_bf16, seq_len, dim, stream)!
	assert_finite_bf16(out_bf16, i64(seq_len) * i64(dim), d_nonfinite, stream)!
}

// gpu_unet_resnet_step runs GroupNorm+SiLU, 3x3 same-padded Conv2D, optional 2x
// nearest-neighbor upsampling, and a post-step finite assertion on NCHW BF16 buffers.
// Rejects non-nil skip_res explicitly until a dedicated BF16 residual-add kernel is supplied.
pub fn gpu_unet_resnet_step(x_bf16 voidptr, gamma voidptr, beta voidptr, norm_out voidptr, w_conv voidptr, b_conv voidptr, conv_out voidptr, skip_res voidptr, up_out voidptr, n int, c_in int, h_in int, w_in int, c_out int, num_groups int, eps f32, do_upsample bool, d_nonfinite &int, stream cuda.Stream) ! {
	if x_bf16 == unsafe { nil } || norm_out == unsafe { nil } || w_conv == unsafe { nil }
		|| conv_out == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_unet_resnet_step: x_bf16, norm_out, w_conv, conv_out, and d_nonfinite must be non-nil')
	}
	if skip_res != unsafe { nil } {
		return error('gpu_unet_resnet_step: skip_res residual add requires a BF16 elementwise add kernel')
	}
	if do_upsample && up_out == unsafe { nil } {
		return error('gpu_unet_resnet_step: up_out must be non-nil when do_upsample is true')
	}
	if n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 || num_groups <= 0 {
		return error('gpu_unet_resnet_step: invalid dims n=${n} c_in=${c_in} h=${h_in} w=${w_in} c_out=${c_out} groups=${num_groups}')
	}
	hw := h_in * w_in
	groupnorm_silu_bf16(x_bf16, gamma, beta, norm_out, n, c_in, hw, num_groups, eps, true,
		stream)!
	conv2d_bf16(norm_out, w_conv, b_conv, conv_out, n, c_in, h_in, w_in, c_out, 3, 3,
		1, 1, 1, 1, stream)!
	if do_upsample {
		upsample2d_nearest_bf16(conv_out, up_out, n, c_out, h_in, w_in, 2, stream)!
		assert_finite_bf16(up_out, i64(n) * i64(c_out) * i64(h_in * 2) * i64(w_in * 2),
			d_nonfinite, stream)!
	} else {
		assert_finite_bf16(conv_out, i64(n) * i64(c_out) * i64(hw), d_nonfinite, stream)!
	}
}

// gpu_qwen21_vae_stage executes one Qwen-Image 2.1 VAE stage: optional 64-channel
// latent inverse denormalization, gamma-only per-channel RMSNorm (+ optional SiLU),
// 3x3 same-padded Conv2D, optional 2x nearest upsample, and finite assertion.
pub fn gpu_qwen21_vae_stage(x_bf16 voidptr, gamma voidptr, norm_out voidptr, w_conv voidptr, b_conv voidptr, conv_out voidptr, mean &f32, std &f32, up_out voidptr, n int, c_in int, h_in int, w_in int, c_out int, eps f32, apply_silu bool, do_upsample bool, do_channel_denorm bool, d_nonfinite &int, stream cuda.Stream) ! {
	if x_bf16 == unsafe { nil } || gamma == unsafe { nil } || norm_out == unsafe { nil }
		|| w_conv == unsafe { nil } || conv_out == unsafe { nil } || d_nonfinite == unsafe { nil } {
		return error('gpu_qwen21_vae_stage: required pointers must be non-nil')
	}
	if do_channel_denorm && (mean == unsafe { nil } || std == unsafe { nil }) {
		return error('gpu_qwen21_vae_stage: mean and std must be non-nil when do_channel_denorm is true')
	}
	if do_upsample && up_out == unsafe { nil } {
		return error('gpu_qwen21_vae_stage: up_out must be non-nil when do_upsample is true')
	}
	if n <= 0 || c_in <= 0 || h_in <= 0 || w_in <= 0 || c_out <= 0 {
		return error('gpu_qwen21_vae_stage: invalid dims n=${n} c_in=${c_in} h=${h_in} w=${w_in} c_out=${c_out}')
	}
	hw := h_in * w_in
	if do_channel_denorm {
		elems := checked_mul_u64(checked_mul_u64(u64(n), u64(c_in))!, u64(hw))!
		denorm_bytes := checked_mul_u64(elems, u64(2))!
		d_denorm := cuda.malloc_device(denorm_bytes)!
		defer {
			sync_stream_log(stream, 'gpu_qwen21_vae_stage.d_denorm_defer')
			cuda.free_device(d_denorm)
		}
		channel_norm_bf16(x_bf16, mean, std, d_denorm, n, c_in, hw, true, stream)!
		rmsnorm_2d_gamma_bf16(d_denorm, gamma, norm_out, n, c_in, hw, eps, apply_silu,
			d_nonfinite, stream)!
	} else {
		rmsnorm_2d_gamma_bf16(x_bf16, gamma, norm_out, n, c_in, hw, eps, apply_silu,
			d_nonfinite, stream)!
	}
	conv2d_bf16(norm_out, w_conv, b_conv, conv_out, n, c_in, h_in, w_in, c_out, 3, 3,
		1, 1, 1, 1, stream)!
	if do_upsample {
		upsample2d_nearest_bf16(conv_out, up_out, n, c_out, h_in, w_in, 2, stream)!
		assert_finite_bf16(up_out, i64(n) * i64(c_out) * i64(h_in * 2) * i64(w_in * 2),
			d_nonfinite, stream)!
	} else {
		assert_finite_bf16(conv_out, i64(n) * i64(c_out) * i64(hw), d_nonfinite, stream)!
	}
}

// gpu_denoise_step_f32 runs CFG combination followed by either a first-order
// Flow-Match Euler step or a second-order DPM++ 2M multistep update in FP32.
pub fn gpu_denoise_step_f32(x &f32, uncond &f32, cond &f32, cfg_out &f32, d_prev &f32, next_x &f32, n i64, guidance_scale f32, rescale_phi f32, dt f32, use_dpmpp bool, c_x f32, c_cur f32, c_prev f32, stream cuda.Stream) ! {
	if x == unsafe { nil } || uncond == unsafe { nil } || cond == unsafe { nil }
		|| cfg_out == unsafe { nil } || next_x == unsafe { nil } {
		return error('gpu_denoise_step_f32: required FP32 pointers must be non-nil')
	}
	if n <= 0 {
		return error('gpu_denoise_step_f32: invalid n=${n}')
	}
	cfg_combine_f32(uncond, cond, cfg_out, n, guidance_scale, rescale_phi, stream)!
	if use_dpmpp {
		dpmpp_2m_step_f32(x, cfg_out, d_prev, next_x, n, c_x, c_cur, c_prev, stream)!
	} else {
		flow_euler_step_f32(x, cfg_out, next_x, n, dt, stream)!
	}
}

// gpu_preprocess_control executes a ControlNet RGB8 preprocessor on GPU when
// CUDA is enabled and the kind has a GPU kernel, falling back cleanly to CPU
// for .none, .invert, .threshold, .mlsd, .xdog, .normal, .depth, .openpose, .seg,
// or CPU-only builds.
pub fn gpu_preprocess_control(kind PreprocessorKind, rgb_in []u8, h int, w int, params &PreprocParams, stream cuda.Stream) ![]u8 {
	if h <= 0 || w <= 0 {
		return error('gpu_preprocess_control: invalid image dims ${w}x${h}')
	}
	img_len := h * w * 3
	if rgb_in.len != img_len {
		return error('gpu_preprocess_control: expected ${img_len} RGB bytes, got ${rgb_in.len}')
	}
	if kind in [.none, .invert, .threshold, .mlsd, .xdog, .normal, .depth, .openpose, .seg]
		|| !cuda.is_cuda_enabled() {
		return preprocess_rgb_cpu(kind, rgb_in, h, w, params)
	}
	img_bytes := u64(img_len)
	d_in := cuda.malloc_device(img_bytes)!
	defer {
		sync_stream_log(stream, 'gpu_preprocess_control.d_in_defer')
		cuda.free_device(d_in)
	}
	d_out := cuda.malloc_device(img_bytes)!
	defer {
		sync_stream_log(stream, 'gpu_preprocess_control.d_out_defer')
		cuda.free_device(d_out)
	}
	mut d_scratch := voidptr(unsafe { nil })
	if kind == .canny {
		sc_len := preproc_canny_scratch_len(h, w)!
		d_scratch = cuda.malloc_device(checked_mul_u64(u64(sc_len), u64(sizeof(f32)))!)!
	}
	defer {
		if d_scratch != unsafe { nil } {
			sync_stream_log(stream, 'gpu_preprocess_control.d_scratch_defer')
			cuda.free_device(d_scratch)
		}
	}
	rc_h2d := cuda.memcpy_async(d_in, rgb_in.data, img_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_h2d != 0 {
		return error('gpu_preprocess_control(${kind}): H2D copy failed rc=${rc_h2d}')
	}
	preprocess_rgb_gpu(kind, unsafe { &u8(d_in) }, unsafe { &u8(d_out) }, unsafe { &f32(d_scratch) },
		h, w, params, stream)!
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('gpu_preprocess_control(${kind}): stream sync failed rc=${rc_sync}')
	}
	mut rgb_out := []u8{len: img_len}
	rc_d2h := cuda.memcpy_sync(rgb_out.data, d_out, img_bytes, cuda.cuda_memcpy_device_to_host)
	if rc_d2h != 0 {
		return error('gpu_preprocess_control(${kind}): D2H copy failed rc=${rc_d2h}')
	}
	return rgb_out
}
