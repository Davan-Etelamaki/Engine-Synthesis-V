module multimodal

import contracts
import cuda
import encoding.binary
import sync

// ---- GPU Vision Tower Encoder (27-layer Qwen3-VL / Qwen4Exp / Qwen4Moe) ----

pub struct VisionEncoder {
pub:
	model_dir string
	manifest  contracts.VisionTensorSource = contracts.EmptyVisionTensorSource{}
	vidx      VisionTensorIndex
	vcfg      VisionModelConfig
pub mut:
	gpu_stream    cuda.Stream
	gpu_arena     VisionGpuArena
	device_ptrs   map[string]voidptr // non-owned pointers into the model 'weights' arena; never freed by close()
	cache         MultimodalCache
	encoder_cache VisionEncoderCache = new_vision_encoder_cache(64, 512 * 1024 * 1024)
	pos_embed_sha &PosEmbedShaCache  = new_pos_embed_sha_cache()
	gpu_mu        &sync.Mutex        = sync.new_mutex()
}

pub fn new_vision_encoder(model_dir string, manifest contracts.VisionTensorSource, vidx VisionTensorIndex, fallback_out_hidden int, cache_mb int) VisionEncoder {
	mut vcfg := load_vision_model_config(model_dir, fallback_out_hidden)
	if vidx.find_tensor('vision_encoder.patch_conv.weight') != none {
		if !vcfg.is_pixtral {
			apply_pixtral_defaults(mut vcfg)
			vcfg.add_pre_mm_projector_layer_norm = vidx.find_tensor('pre_mm_projector_norm.weight') != none
			vcfg.projector_gelu_tanh = true
		}
		vcfg.is_pixtral = true
		vcfg.key_prefix = 'vision_encoder'
	} else if vidx.find_tensor('model.visual.patch_embed.proj.weight') != none
		|| vidx.find_tensor('model.visual.pos_embed.weight') != none {
		vcfg.key_prefix = 'model.visual'
	} else if vidx.find_tensor('visual.patch_embed.proj.weight') != none
		|| vidx.find_tensor('visual.pos_embed.weight') != none {
		vcfg.key_prefix = 'visual'
	}
	raw_mb := if cache_mb > 0 { cache_mb / 2 } else { 0 }
	enc_cache_mb := if cache_mb > 0 { cache_mb - raw_mb } else { 0 }
	enc_cache := if enc_cache_mb > 0 {
		new_vision_encoder_cache(64, u64(enc_cache_mb) * 1024 * 1024)
	} else {
		new_vision_encoder_cache_disabled()
	}
	return VisionEncoder{
		model_dir:     model_dir
		manifest:      manifest
		vidx:          vidx
		vcfg:          vcfg
		gpu_stream:    cuda.stream_create_non_blocking()
		gpu_mu:        sync.new_mutex()
		encoder_cache: enc_cache
		cache:         new_multimodal_cache(ImagePatchConfig{
			enabled:         raw_mb > 0
			sysmem_cache_mb: raw_mb
			patch_size:      vcfg.patch_size
		})
	}
}

// evict_caches_for_pressure evicts all unpinned entries (total_pinned_rows == 0)
// from encoder_cache and unpinned raw/embed/video entries from cache atomically.
// Lock order: encoder_cache.gate_mu -> encoder_cache.mu -> cache.mu.
// MultimodalCache never acquires encoder_cache locks, so this order is deadlock-free.
pub fn (mut v VisionEncoder) evict_caches_for_pressure() int {
	v.encoder_cache.gate_mu.lock()
	defer {
		v.encoder_cache.gate_mu.unlock()
	}
	v.encoder_cache.mu.lock()
	defer {
		v.encoder_cache.mu.unlock()
	}
	enc_evicted, pinned_hashes := v.encoder_cache.evict_unpinned_entries_unlocked()
	mm_evicted := v.cache.evict_unpinned_entries(pinned_hashes)
	return enc_evicted + mm_evicted
}

pub fn (mut ve VisionEncoder) close() {
	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	if ve.gpu_stream != unsafe { nil } && cuda.is_cuda_enabled() {
		rc := cuda.stream_synchronize(ve.gpu_stream)
		if rc != 0 {
			eprintln('[vision] WARN: stream_synchronize in close() failed: rc=${rc}')
		}
	}
	ve.gpu_arena.free_all(ve.gpu_stream)
	if ve.gpu_stream != unsafe { nil } {
		cuda.stream_destroy(ve.gpu_stream)
		ve.gpu_stream = unsafe { nil }
	}
}

// set_device_weights records non-owned VRAM pointers from ShardLoader.device_ptrs
// for tensors present in ve.vidx.tensors. Pointers remain owned by the model's
// 'weights' arena and are never freed by VisionEncoder.close().
pub fn (mut ve VisionEncoder) set_device_weights(ptrs map[string]voidptr) {
	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	mut pinned := map[string]voidptr{}
	for name, ptr in ptrs {
		if ptr == unsafe { nil } {
			continue
		}
		if name in ve.vidx.tensors {
			pinned[name] = ptr
		}
	}
	ve.device_ptrs = pinned
}

fn (ve &VisionEncoder) pinned_bf16_ptr(name string) voidptr {
	if !ve.vcfg.is_pixtral || !contracts.is_native_bf16_vision_tensor(name) {
		return unsafe { nil }
	}
	loc := ve.find_loc(name) or { return unsafe { nil } }
	if loc.meta.dtype != 'BF16' {
		return unsafe { nil }
	}
	return ve.device_ptrs[name] or { unsafe { nil } }
}

fn (ve &VisionEncoder) pinned_f16_ptr(name string) voidptr {
	if ve.vcfg.is_pixtral || contracts.is_native_bf16_vision_tensor(name) {
		return unsafe { nil }
	}
	loc := ve.find_loc(name) or { return unsafe { nil } }
	if loc.meta.dtype != 'F16' && loc.meta.dtype != contracts.fitq_decoded_dtype {
		return unsafe { nil }
	}
	if loc.meta.dtype == contracts.fitq_decoded_dtype && (loc.meta.length % 2) != 0 {
		return unsafe { nil }
	}
	return ve.device_ptrs[name] or { unsafe { nil } }
}

fn (ve &VisionEncoder) resolve_bf16_ptr(name string, dst voidptr, cap u64, stream cuda.Stream) !voidptr {
	p := ve.pinned_bf16_ptr(name)
	if p != unsafe { nil } {
		return p
	}
	if loc := ve.find_loc(name) {
		if loc.meta.dtype == contracts.fitq_decoded_dtype {
			pf16 := ve.device_ptrs[name] or {
				return error('FITQ_DECODED vision tensor ${name} has no preloaded f16 device pointer')
			}
			if pf16 == unsafe { nil } || (loc.meta.length % 2) != 0 {
				return error('FITQ_DECODED vision tensor ${name} has invalid preloaded pointer/length')
			}
			if u64(loc.meta.length) > cap {
				return error('vision weight scratch overflow for ${name}: need ${loc.meta.length}, cap ${cap}')
			}
			rc := cuda.vision_f16_to_bf16(dst, pf16, int(loc.meta.length / 2), stream)
			if rc != 0 {
				return error('vision_f16_to_bf16 failed for FITQ_DECODED ${name}: rc=${rc}')
			}
			return dst
		}
	}
	ve.load_dense_bf16_into(name, dst, cap, stream)!
	return dst
}

fn (ve &VisionEncoder) resolve_f16_ptr(name string, dst voidptr, cap u64, stream cuda.Stream) !voidptr {
	p := ve.pinned_f16_ptr(name)
	if p != unsafe { nil } {
		return p
	}
	ve.load_dense_f16_into(name, dst, cap, stream)!
	return dst
}

fn (ve &VisionEncoder) resolve_optional_bf16_ptr(name string, dst voidptr, cap u64, stream cuda.Stream) !voidptr {
	if _ := ve.find_loc(name) {
		return ve.resolve_bf16_ptr(name, dst, cap, stream)!
	}
	return unsafe { nil }
}

fn (ve &VisionEncoder) resolve_optional_f16_ptr(name string, dst voidptr, cap u64, stream cuda.Stream) !voidptr {
	if _ := ve.find_loc(name) {
		return ve.resolve_f16_ptr(name, dst, cap, stream)!
	}
	return unsafe { nil }
}

fn (ve &VisionEncoder) find_loc(name string) ?contracts.VisionTensorLoc {
	if loc := ve.vidx.find_tensor(name) {
		return loc
	}
	return ve.manifest.find_tensor(name)
}

fn (ve &VisionEncoder) load_tensor_f32_host(name string) ![]f32 {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
	if loc.meta.dtype == contracts.fitq_decoded_dtype && !cuda.is_cuda_enabled() {
		return error('FITQ_DECODED vision tensor ${name} requires CUDA preloaded f16 pointer; raw payload read refused')
	}
	if cuda.is_cuda_enabled() {
		p := ve.pinned_f16_ptr(name)
		if p != unsafe { nil } && loc.meta.length > 0 && (loc.meta.length % 2) == 0 {
			n := int(loc.meta.length / 2)
			mut h_f16 := []u16{len: n}
			rc := cuda.memcpy_async(h_f16.data, p, loc.meta.length, cuda.cuda_memcpy_device_to_host, ve.gpu_stream)
			if rc != 0 {
				return error('D2H copy failed for pinned vision tensor ${name}: rc=${rc}')
			}
			rc_s := cuda.stream_synchronize(ve.gpu_stream)
			if rc_s != 0 {
				return error('stream_synchronize failed after D2H for pinned vision tensor ${name}: rc=${rc_s}')
			}
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				out[i] = f16_bits_to_f32(h_f16[i])
			}
			return out
		}
	}
	if loc.meta.dtype == contracts.fitq_decoded_dtype {
		return error('FITQ_DECODED vision tensor ${name} requires a preloaded CUDA f16 device pointer; raw payload read refused')
	}
	raw := ve.manifest.read_bytes(loc)!
	match loc.meta.dtype {
		'F32' {
			n := raw.len / 4
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				out[i] = unsafe { *(&f32(&bits)) }
			}
			return out
		}
		'BF16' {
			n := raw.len / 2
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				b := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				out[i] = bf16_bits_to_f32(b)
			}
			return out
		}
		'F16' {
			n := raw.len / 2
			mut out := []f32{len: n}
			for i := 0; i < n; i++ {
				h := binary.little_endian_u16(raw[i * 2..i * 2 + 2])
				out[i] = f16_bits_to_f32(h)
			}
			return out
		}
		else {
			return error('unsupported vision tensor dtype ${loc.meta.dtype} for ${name}')
		}
	}
}

struct VisionWeightScratch {
mut:
	w_buf       voidptr
	w_cap       u64
	w_recon     voidptr
	w_recon_cap u64
	aux1        voidptr
	aux1_cap    u64
	aux2        voidptr
	aux2_cap    u64
	pad_x       voidptr
	pad_x_cap   u64
	pad_y       voidptr
	pad_y_cap   u64
}

fn (mut ws VisionWeightScratch) free_all() {
	cuda.free_device(ws.w_buf)
	cuda.free_device(ws.w_recon)
	cuda.free_device(ws.aux1)
	cuda.free_device(ws.aux2)
	cuda.free_device(ws.pad_x)
	cuda.free_device(ws.pad_y)
	ws.w_buf = unsafe { nil }
	ws.w_recon = unsafe { nil }
	ws.w_recon_cap = 0
	ws.aux1 = unsafe { nil }
	ws.aux2 = unsafe { nil }
	ws.pad_x = unsafe { nil }
	ws.pad_x_cap = 0
	ws.pad_y = unsafe { nil }
	ws.pad_y_cap = 0
}

fn (ve &VisionEncoder) load_dense_f16_into(name string, dst voidptr, cap u64, stream cuda.Stream) ! {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
	if loc.meta.dtype == contracts.fitq_decoded_dtype {
		return error('FITQ_DECODED vision tensor ${name} has no preloaded f16 device pointer; raw payload read refused')
	}
	raw := ve.manifest.read_bytes(loc)!
	match loc.meta.dtype {
		'F16' {
			if u64(raw.len) > cap {
				return error('vision weight scratch overflow for ${name}: need ${raw.len}, cap ${cap}')
			}
			rc := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('H2D copy failed for ${name}: rc=${rc}')
			}
		}
		'BF16' {
			if u64(raw.len) > cap {
				return error('vision weight scratch overflow for ${name}: need ${raw.len}, cap ${cap}')
			}
			n := raw.len / 2
			rc_c := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
			if rc_c != 0 {
				return error('H2D BF16 copy failed for ${name}: rc=${rc_c}')
			}
			// In-place 1:1 BF16 -> FP16 conversion (both 2 bytes/elem, no extra buffer or sync).
			rc_k := cuda.vision_bf16_to_f16(dst, dst, n, stream)
			if rc_k != 0 {
				return error('vision_bf16_to_f16 failed for ${name}: rc=${rc_k}')
			}
		}
		'F32' {
			n := raw.len / 4
			bytes := u64(n) * 2
			if bytes > cap {
				return error('vision weight scratch overflow for ${name}: need ${bytes}, cap ${cap}')
			}
			mut h_f16 := []u16{len: n}
			for i := 0; i < n; i++ {
				bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				v := unsafe { *(&f32(&bits)) }
				h_f16[i] = f32_to_f16_bits(v)
			}
			rc := cuda.memcpy_async(dst, h_f16.data, bytes, cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('H2D F32->F16 copy failed for ${name}: rc=${rc}')
			}
		}
		else {
			return error('unsupported vision weight dtype ${loc.meta.dtype} for ${name}')
		}
	}
}

fn f32_to_bf16_bits_rn(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	if (bits & 0x7F800000) == 0x7F800000 && (bits & 0x007FFFFF) != 0 {
		return u16((bits >> 16) | 0x0040)
	}
	rounding_bias := u32(0x00007FFF) + ((bits >> 16) & u32(1))
	return u16((bits + rounding_bias) >> 16)
}

fn (ve &VisionEncoder) load_dense_bf16_into(name string, dst voidptr, cap u64, stream cuda.Stream) ! {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
	if loc.meta.dtype == contracts.fitq_decoded_dtype {
		return error('FITQ_DECODED vision tensor ${name} has no preloaded f16 device pointer; raw payload read refused')
	}
	raw := ve.manifest.read_bytes(loc)!
	match loc.meta.dtype {
		'BF16' {
			if u64(raw.len) > cap {
				return error('vision weight scratch overflow for ${name}: need ${raw.len}, cap ${cap}')
			}
			rc := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('H2D BF16 copy failed for ${name}: rc=${rc}')
			}
		}
		'F16' {
			if u64(raw.len) > cap {
				return error('vision weight scratch overflow for ${name}: need ${raw.len}, cap ${cap}')
			}
			n := raw.len / 2
			rc_c := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
			if rc_c != 0 {
				return error('H2D F16 copy failed for ${name}: rc=${rc_c}')
			}
			rc_k := cuda.vision_f16_to_bf16(dst, dst, n, stream)
			if rc_k != 0 {
				return error('vision_f16_to_bf16 failed for ${name}: rc=${rc_k}')
			}
		}
		'F32' {
			n := raw.len / 4
			bytes := u64(n) * 2
			if bytes > cap {
				return error('vision weight scratch overflow for ${name}: need ${bytes}, cap ${cap}')
			}
			mut h_bf16 := []u16{len: n}
			for i := 0; i < n; i++ {
				bits := binary.little_endian_u32(raw[i * 4..i * 4 + 4])
				v := unsafe { *(&f32(&bits)) }
				h_bf16[i] = f32_to_bf16_bits_rn(v)
			}
			rc := cuda.memcpy_async(dst, h_bf16.data, bytes, cuda.cuda_memcpy_host_to_device, stream)
			if rc != 0 {
				return error('H2D F32->BF16 copy failed for ${name}: rc=${rc}')
			}
		}
		else {
			return error('unsupported vision weight dtype ${loc.meta.dtype} for ${name}')
		}
	}
}

fn (ve &VisionEncoder) run_vision_linear_bf16_gpu(base_name string, x_dev voidptr, y_dev voidptr, rows int, k_dim int, n_dim int, mut ws VisionWeightScratch, stream cuda.Stream) ! {
	q := ve.manifest.resolve_quant_tensor(base_name) or {
		return error('vision linear weight not found: ${base_name}')
	}
	if q.fmt == .exl3 {
		return error('EXL3 quantized linear unsupported in native BF16 vision path for ${base_name}')
	}
	w_ptr := ve.resolve_bf16_ptr('${base_name}.weight', ws.w_buf, ws.w_cap, stream)!
	rc := cuda.gemv_dense(x_dev, w_ptr, y_dev, i32(rows), i32(k_dim), i32(n_dim), 1, stream)
	if rc != 0 {
		return error('gemv_dense(bf16) failed for ${base_name} (${rows}x${k_dim}->${n_dim}): rc=${rc}')
	}
	b_ptr := ve.resolve_optional_bf16_ptr('${base_name}.bias', ws.aux1, ws.aux1_cap, stream)!
	if b_ptr != unsafe { nil } {
		rc_b := cuda.vision_add_bias_bf16(y_dev, b_ptr, rows, n_dim, stream)
		if rc_b != 0 {
			return error('vision_add_bias_bf16 failed for ${base_name}: rc=${rc_b}')
		}
	}
}

fn (ve &VisionEncoder) upload_raw_into(loc contracts.VisionTensorLoc, dst voidptr, cap u64, stream cuda.Stream) ! {
	raw := ve.manifest.read_bytes(loc)!
	if u64(raw.len) > cap {
		return error('vision raw scratch overflow: need ${raw.len}, cap ${cap}')
	}
	rc := cuda.memcpy_async(dst, raw.data, u64(raw.len), cuda.cuda_memcpy_host_to_device, stream)
	if rc != 0 {
		return error('H2D raw upload failed: rc=${rc}')
	}
}

fn (ve &VisionEncoder) run_vision_linear_gpu(base_name string, x_dev voidptr, y_dev voidptr, work_x_dev voidptr, rows int, k_dim int, n_dim int, mut ws VisionWeightScratch, stream cuda.Stream) ! {
	q := ve.manifest.resolve_quant_tensor(base_name) or {
		return error('vision linear weight not found: ${base_name}')
	}
	if q.fmt == .exl3 {
		pinned_w := if !ve.vcfg.is_pixtral {
			ve.device_ptrs[q.weight.meta.name] or { unsafe { nil } }
		} else {
			unsafe { nil }
		}
		w_ptr := if pinned_w != unsafe { nil } {
			pinned_w
		} else {
			ve.upload_raw_into(q.weight, ws.w_buf, ws.w_cap, stream)!
			ws.w_buf
		}
		mut d_suh := voidptr(unsafe { nil })
		if suh_loc := q.suh {
			d_suh = ve.resolve_f16_ptr(suh_loc.meta.name, ws.aux1, ws.aux1_cap, stream)!
		}
		mut d_svh := voidptr(unsafe { nil })
		if svh_loc := q.svh {
			d_svh = ve.resolve_f16_ptr(svh_loc.meta.name, ws.aux2, ws.aux2_cap, stream)!
		}
		k_pad := if q.weight.meta.shape.len >= 2 { int(q.weight.meta.shape[0]) * 16 } else { k_dim }
		n_pad := if q.weight.meta.shape.len >= 2 { int(q.weight.meta.shape[1]) * 16 } else { n_dim }

		use_pad_x, use_pad_y := ws.ensure_exl3_scratch(rows, k_dim, k_pad, n_dim, n_pad, base_name, stream)!
		if use_pad_x {
			x_pad_bytes := u64(rows) * u64(k_pad) * 2
			rc_ms := cuda.memset_async(ws.pad_x, 0, x_pad_bytes, stream)
			if rc_ms != 0 {
				return error('memset_async(pad_x) failed for ${base_name}: rc=${rc_ms}')
			}
			rc_px := cuda.memcpy_2d_async(ws.pad_x, u64(k_pad) * 2, x_dev, u64(k_dim) * 2, u64(k_dim) * 2, u64(rows), cuda.cuda_memcpy_device_to_device, stream)
			if rc_px != 0 {
				return error('memcpy_2d_async(pad_x) failed for ${base_name}: rc=${rc_px}')
			}
		}
		x_in := if use_pad_x { ws.pad_x } else { x_dev }
		y_out := if use_pad_y { ws.pad_y } else { y_dev }

		desc := contracts.Exl3LinearDesc{
			name:            base_name
			bits_per_weight: q.bits_per_weight
			codebook_id:     q.codebook_id
			in_features:     k_pad
			out_features:    n_pad
			has_suh:         d_suh != unsafe { nil }
			has_svh:         d_svh != unsafe { nil }
		}
		is_exlr8, val_rc := contracts.validate_exl3_linear_launch(&desc, rows, x_in != unsafe { nil },
			w_ptr != unsafe { nil }, d_suh != unsafe { nil }, d_svh != unsafe { nil },
			work_x_dev != unsafe { nil }, ws.w_recon != unsafe { nil }, y_out != unsafe { nil })
		rc := if val_rc != 0 {
			val_rc
		} else if is_exlr8 {
			cuda.exlr8_gemv_had_f16_scratch(x_in, w_ptr, d_suh, d_svh, work_x_dev, ws.w_recon, y_out,
				i32(rows), i32(k_pad), i32(n_pad), i32(desc.bits_per_weight), i32(desc.codebook_id),
				i32(0), stream)
		} else {
			cuda.gemv_exl3_had_f16_scratch(x_in, w_ptr, d_suh, d_svh, work_x_dev, ws.w_recon, y_out,
				i32(rows), i32(k_pad), i32(n_pad), i32(desc.bits_per_weight), i32(desc.codebook_id),
				stream)
		}
		if rc != 0 {
			return error('gemv_exl3_had_f16_scratch failed for ${base_name} (${rows}x${k_pad}->${n_pad}): rc=${rc}')
		}
		if n_pad > n_dim {
			rc_py := cuda.memcpy_2d_async(y_dev, u64(n_dim) * 2, ws.pad_y, u64(n_pad) * 2, u64(n_dim) * 2, u64(rows), cuda.cuda_memcpy_device_to_device, stream)
			if rc_py != 0 {
				return error('memcpy_2d_async(pad_y) failed for ${base_name}: rc=${rc_py}')
			}
		}
	} else {
		w_ptr := ve.resolve_f16_ptr('${base_name}.weight', ws.w_buf, ws.w_cap, stream)!
		rc := cuda.gemv_dense(x_dev, w_ptr, y_dev, i32(rows), i32(k_dim), i32(n_dim), 0, stream)
		if rc != 0 {
			return error('gemv_dense failed for ${base_name} (${rows}x${k_dim}->${n_dim}): rc=${rc}')
		}
	}

	b_ptr := ve.resolve_optional_f16_ptr('${base_name}.bias', ws.aux1, ws.aux1_cap, stream)!
	if b_ptr != unsafe { nil } {
		rc_b := cuda.vision_add_bias_f16(y_dev, b_ptr, rows, n_dim, stream)
		if rc_b != 0 {
			return error('vision_add_bias_f16 failed for ${base_name}: rc=${rc_b}')
		}
	}
}

fn (mut ve VisionEncoder) cached_encoder_tokens_for_hit(cached EncodedImageTokens, img_hash u64, content_key string) !EncodedImageTokens {
	if !ve.encoder_cache.register_image_alias(img_hash, content_key) {
		return error('VisionEncoderCache alias registration failed for image ${img_hash:x}')
	}
	if cached.img_hash == img_hash {
		return cached
	}
	return encoded_image_tokens_with_hash(cached, img_hash)
}

// cache_raw_image records the owned raw image bytes in the live MultimodalCache
// raw-image tier keyed by the config/model/precision-bound content digest, reusing
// an existing raw entry (and validating its token count) when the same raw image is
// encoded again. A raw-tier rejection (e.g. over sysmem budget) is non-fatal to the
// token embedding path and is reported as a structured warning.
fn (mut ve VisionEncoder) cache_raw_image(raw []u8, result EncodedImageTokens, vcfg VisionModelConfig) ! {
	precision := if vcfg.is_pixtral { 'bf16' } else { 'fp16' }
	raw_key := vision_image_content_digest(ve.model_dir, precision, raw, vcfg)
	mut present := false
	if prev_tokens := ve.cache.get_image_tokens(raw_key) {
		if _ := ve.cache.get_image_ptr(raw_key) {
			ve.cache.release_image_ptr(raw_key)
			if prev_tokens != result.num_tokens {
				return error('multimodal raw image cache token mismatch for key ${raw_key}: cached=${prev_tokens} encoded=${result.num_tokens}')
			}
			present = true
		}
	}
	if !present {
		if !ve.cache.insert_owned_image(raw_key, result.num_tokens, raw) {
			eprintln('[vision] WARN: multimodal raw image cache rejected key=${raw_key} bytes=${raw.len}')
			return
		}
	}
	ve.cache.register_raw_key_hash(raw_key, result.img_hash)
}

fn vision_embed_cache_key_for_vcfg(raw []u8, vcfg VisionModelConfig, default_max_pixels int) (u64, bool) {
	cfg_hash := vision_cache_config_hash(vcfg)
	raw_sha := compute_image_sha256_hex(raw)
	digest := sha256_hex_text('raw=${raw_sha}|cfg=${cfg_hash}')
	mut h := u64(0)
	for i := 0; i < 16 && i < digest.len; i++ {
		c := digest[i]
		nib := if c >= `0` && c <= `9` {
			u64(c - `0`)
		} else if c >= `a` && c <= `f` {
			u64(c - `a` + 10)
		} else {
			u64(0)
		}
		h = (h << 4) | nib
	}
	if h == 0 {
		h = 1
	}
	return h, vcfg.max_pixels == default_max_pixels
}

pub fn (mut ve VisionEncoder) encode_image_gpu(url string) !EncodedImageTokens {
	return ve.encode_image_gpu_with_max_pixels(url, 0)
}

// encode_image_gpu_with_max_pixels encodes a single image URL with an optional
// per-call max_pixels override without mutating ve.vcfg (thread-safe).
// When max_pixels differs from ve.vcfg.max_pixels, the MultimodalCache key is
// mixed with the full vcfg digest so differently resized entries never collide.
pub fn (mut ve VisionEncoder) encode_image_gpu_with_max_pixels(url string, max_pixels int) !EncodedImageTokens {
	mut vcfg := ve.vcfg
	if max_pixels > 0 {
		vcfg.max_pixels = max_pixels
	}
	use_default_key := vcfg.max_pixels == ve.vcfg.max_pixels
	// Zero-transfer hash-only image reference (`es-sha256:<64-hex>`): resolve directly
	// from MultimodalCache without network fetch, base64 decode, or GPU ViT execution.
	if use_default_key {
		if sha_hex := parse_content_sha256_ref(url) {
			if cached := ve.cache.get_embeds_by_sha256(sha_hex) {
				if cached.img_hash == 0 || !ve.encoder_cache.ensure_image_tokens_resident(cached) {
					return error('es-sha256:${sha_hex} cached tokens cannot be pinned in VisionEncoderCache')
				}
				return cached
			}
			return error('es-sha256:${sha_hex} not found in multimodal cache (cache miss; resend full image)')
		}
	}
	if url.trim_space().to_lower().starts_with('es-sha256:') {
		if !use_default_key {
			return error('es-sha256 reference cannot be combined with per-request max_pixels override')
		}
		return error('malformed es-sha256 image reference: expected 64 hex characters')
	}

	mime, raw := fetch_image_bytes(url)!
	img_hash, register_sha := vision_embed_cache_key_for_vcfg(raw, vcfg, ve.vcfg.max_pixels)
	sha_hex := compute_image_sha256_hex(raw)
	if cached := ve.cache.get_embeds(img_hash) {
		if cached.img_hash != img_hash {
			return error('multimodal cache token identity mismatch for image ${img_hash:x}')
		}
		if !ve.encoder_cache.ensure_image_tokens_resident(cached) {
			return error('multimodal cached tokens cannot be pinned in VisionEncoderCache for image ${img_hash:x}')
		}
		if register_sha {
			ve.cache.register_sha256(sha_hex, img_hash)
		}
		ve.cache_raw_image(raw, cached, vcfg)!
		return cached
	}
	if !cuda.is_cuda_enabled() {
		return error('VisionEncoder.encode_image_gpu requires CUDA build')
	}
	if !ve.vidx.has_vision() {
		return error('model has no vision tower tensors')
	}

	// Decode and validate geometry outside ve.gpu_mu to avoid serializing CPU image work.
	img := decode_image_bytes_with_stream(mime, raw, 0, 0, unsafe { nil })!
	ps := vcfg.patch_size
	tp := if vcfg.temporal_patch_size > 0 { vcfg.temporal_patch_size } else { 2 }
	merge := vcfg.spatial_merge_size
	if ps <= 0 {
		return error('invalid vision patch_size: ${ps}')
	}
	if merge <= 0 {
		return error('invalid vision spatial_merge_size: ${merge}')
	}
	factor := ps * merge
	eff_min, eff_max := effective_min_max_pixels(vcfg)
	new_h, new_w := qwen2_smart_resize(img.height, img.width, factor, eff_min, eff_max)!
	grid_t := 1
	grid_h := new_h / ps
	grid_w := new_w / ps
	validate_vision_geometry(vcfg, grid_t, grid_h, grid_w)!
	inv_std := validate_vision_inv_std(vcfg.image_std)!
	patch_dim := 3 * tp * ps * ps
	seq_len := grid_t * grid_h * grid_w

	identity := vision_cache_identity_digest(ve.model_dir, if vcfg.is_pixtral {
		'bf16'
	} else {
		'fp16'
	}, vcfg)

	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	stream := ve.gpu_stream
	mut stream_synced := false
	d_patches := ve.gpu_arena.ensure_patches(u64(seq_len) * u64(patch_dim) * 2, stream)!
	defer {
		if !stream_synced {
			rc_sync_dp := cuda.stream_synchronize(stream)
			if rc_sync_dp != 0 {
				eprintln('[vision] WARN: stream_synchronize after vision error failed: rc=${rc_sync_dp}')
			} else {
				stream_synced = true
			}
		}
	}

	// Prefer fused GPU bicubic resize + normalize + spatial-merge patchify kernel,
	// skipping the redundant CPU bicubic pass when GPU patchify succeeds.
	mut gpu_patchified := false
	if img.rgb.len == img.width * img.height * 3 {
		d_rgb := cuda.malloc_device(u64(img.rgb.len)) or { unsafe { nil } }
		if d_rgb != unsafe { nil } {
			defer {
				if !stream_synced {
					rc_sync_rgb := cuda.stream_synchronize(stream)
					if rc_sync_rgb != 0 {
						eprintln('[vision] WARN: stream_synchronize before free(d_rgb) failed: rc=${rc_sync_rgb}')
					} else {
						stream_synced = true
					}
				}
				cuda.free_device(d_rgb)
			}
			if cuda.memcpy_async(d_rgb, img.rgb.data, u64(img.rgb.len), cuda.cuda_memcpy_host_to_device, stream) == 0 {
				rc_rp := cuda.vision_resize_norm_patchify_f16(d_patches, unsafe { &u8(d_rgb) }, img.height, img.width, new_h, new_w,
					ps, merge, tp,
					vcfg.image_mean[0], vcfg.image_mean[1], vcfg.image_mean[2],
					inv_std[0], inv_std[1], inv_std[2], stream)
				if rc_rp == 0 {
					gpu_patchified = true
				}
			}
		}
	}
	mut content_key := ''
	mut cpu_patches_f16 := []u16{}
	if !gpu_patchified {
		patches_f16, _, pre_gh, pre_gw := preprocess_qwen3_vl_image(img, vcfg)!
		if pre_gh != grid_h || pre_gw != grid_w {
			return error('vision preprocess geometry mismatch: ${pre_gh}x${pre_gw} vs ${grid_h}x${grid_w}')
		}
		content_key = vision_image_content_key(identity, grid_h, grid_w, patches_f16, vcfg)
		cpu_patches_f16 = patches_f16.clone()
	} else {
		mut gpu_patches_f16 := []u16{len: seq_len * patch_dim}
		if cuda.memcpy_async(gpu_patches_f16.data, d_patches, u64(gpu_patches_f16.len) * 2, cuda.cuda_memcpy_device_to_host, stream) != 0 {
			return error('D2H copy failed for GPU-patchified vision patches')
		}
		rc_sync_pk := cuda.stream_synchronize(stream)
		if rc_sync_pk != 0 {
			return error('stream_synchronize failed reading GPU-patchified vision patches: rc=${rc_sync_pk}')
		}
		stream_synced = true
		content_key = vision_image_content_key(identity, grid_h, grid_w, gpu_patches_f16, vcfg)
	}
	if cached_enc := ve.encoder_cache.get(content_key) {
		hit := ve.cached_encoder_tokens_for_hit(cached_enc, img_hash, content_key)!
		ok_ins := if register_sha {
			ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, hit)
		} else {
			ve.cache.insert_embeds(img_hash, hit)
		}
		if !ok_ins {
			return error('multimodal embedding cache rejected cached encoder tokens for image ${img_hash:x}')
		}
		ve.cache_raw_image(raw, hit, vcfg)!
		return hit
	}
	if !gpu_patchified {
		if cuda.memcpy_async(d_patches, cpu_patches_f16.data, u64(cpu_patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
			return error('H2D copy failed for vision patches')
		}
		stream_synced = false
	}

	result := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, img_hash, stream)!
	stream_synced = true
	if result.img_hash != img_hash {
		return error('encode_image_gpu: token img_hash ${result.img_hash} != raw content hash ${img_hash}')
	}
	if !ve.encoder_cache.put(content_key, result) {
		return error('VisionEncoderCache put failed for image ${img_hash:x}')
	}
	ok_ins := if register_sha {
		ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, result)
	} else {
		ve.cache.insert_embeds(img_hash, result)
	}
	if !ok_ins {
		return error('multimodal embedding cache rejected encoded tokens for image ${img_hash:x}')
	}
	ve.cache_raw_image(raw, result, vcfg)!
	return result
}

fn (mut ve VisionEncoder) encode_pixtral_patches_gpu(d_patches voidptr, grid_t int, grid_h int, grid_w int, img_hash u64, stream cuda.Stream) !EncodedImageTokens {
	vcfg := ve.vcfg
	pfx := vcfg.key_prefix
	seq_len := grid_t * grid_h * grid_w
	h_dim := vcfg.hidden_size
	inter_dim := vcfg.intermediate_size
	num_heads := vcfg.num_heads
	head_dim := vcfg.head_dim
	merge := vcfg.spatial_merge_size
	validate_vision_geometry(vcfg, grid_t, grid_h, grid_w)!
	merge_sq := merge * merge
	num_tokens := seq_len / merge_sq
	merge_hidden := h_dim * merge_sq
	mut out_h := vcfg.out_hidden_size
	mut adapter_dim := out_h
	if q := ve.manifest.resolve_quant_tensor('vision_language_adapter.w_in') {
		if q.weight.meta.shape.len >= 2 {
			out_dim := if q.fmt == .exl3 {
				int(q.weight.meta.shape[1]) * 16
			} else {
				int(q.weight.meta.shape[0])
			}
			if out_dim > 0 {
				adapter_dim = out_dim
			}
		}
	}
	if q := ve.manifest.resolve_quant_tensor('vision_language_adapter.w_out') {
		if q.weight.meta.shape.len >= 2 {
			out_dim := if q.fmt == .exl3 {
				int(q.weight.meta.shape[1]) * 16
			} else {
				int(q.weight.meta.shape[0])
			}
			if out_dim > 0 {
				out_h = out_dim
			}
		}
	}
	patch_dim := 3 * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size
	inv_freq_f32 := pixtral_position_embedding_grid_2d(grid_t, grid_h, grid_w, head_dim, merge, vcfg.rope_theta)

	mut max_work_dim := h_dim
	if inter_dim > max_work_dim {
		max_work_dim = inter_dim
	}
	if merge_hidden > max_work_dim {
		max_work_dim = merge_hidden
	}
	if patch_dim > max_work_dim {
		max_work_dim = patch_dim
	}
	if adapter_dim > max_work_dim {
		max_work_dim = adapter_dim
	}
	max_work_dim = ((max_work_dim + 127) / 128) * 128

	d_hidden := ve.gpu_arena.d_hidden.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_hidden')!
	d_norm := ve.gpu_arena.d_norm.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_norm')!
	d_q := ve.gpu_arena.d_q.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_q')!
	d_k := ve.gpu_arena.d_k.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_k')!
	d_v := ve.gpu_arena.d_v.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_v')!
	d_attn_out := ve.gpu_arena.d_attn_out.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_attn_out')!
	d_proj_out := ve.gpu_arena.d_proj_out.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'pix.d_proj_out')!
	mlp_elems := if u64(seq_len) * u64(inter_dim) > u64(num_tokens) * u64(adapter_dim) {
		u64(seq_len) * u64(inter_dim)
	} else {
		u64(num_tokens) * u64(adapter_dim)
	}
	d_mlp_gate := ve.gpu_arena.d_mlp_gate.ensure(mlp_elems * 2, stream, 'pix.d_mlp_gate')!
	d_mlp_up := ve.gpu_arena.d_mlp_up.ensure(u64(seq_len) * u64(inter_dim) * 2, stream, 'pix.d_mlp_up')!
	d_mlp_act := ve.gpu_arena.d_mlp_act.ensure(mlp_elems * 2, stream, 'pix.d_mlp_act')!
	_ = ve.gpu_arena.d_work_x.ensure(u64(seq_len) * u64(max_work_dim) * 2, stream, 'pix.d_work_x')!
	d_inv_freq := ve.gpu_arena.d_inv_freq.ensure(u64(inv_freq_f32.len) * 4, stream, 'pix.d_inv_freq')!
	d_merger_out := ve.gpu_arena.d_merger_out.ensure(u64(num_tokens) * u64(out_h) * 2, stream, 'pix.d_merger_out')!
	d_merger_f16 := ve.gpu_arena.d_merger_f16.ensure(u64(num_tokens) * u64(out_h) * 2, stream, 'pix.d_merger_f16')!
	d_patches_bf16 := ve.gpu_arena.d_patches_bf16.ensure(u64(seq_len) * u64(patch_dim) * 2, stream, 'pix.d_patches_bf16')!

	mut max_w_bytes := u64(merge_hidden) * u64(h_dim) * 2
	cand_w := [
		u64(inter_dim) * u64(h_dim) * 2,
		u64(patch_dim) * u64(h_dim) * 2,
		u64(adapter_dim) * u64(h_dim) * 2,
		u64(adapter_dim) * u64(out_h) * 2,
	]
	for cw in cand_w {
		if cw > max_w_bytes {
			max_w_bytes = cw
		}
	}
	for _, loc in ve.vidx.tensors {
		if loc.meta.length > max_w_bytes {
			max_w_bytes = loc.meta.length
		}
	}
	mut max_vec_dim := max_work_dim
	if out_h > max_vec_dim {
		max_vec_dim = out_h
	}
	max_vec_bytes := u64(((max_vec_dim + 127) / 128) * 128) * 2

	ve.gpu_arena.ensure_ws(max_w_bytes, max_vec_bytes, stream)!
	mut ws := &ve.gpu_arena.ws
	mut pix_synced := false
	defer {
		if !pix_synced {
			rc_sd := cuda.stream_synchronize(stream)
			if rc_sd != 0 {
				eprintln('[vision] WARN: stream_synchronize before pixtral exit failed: rc=${rc_sd}')
			}
		}
	}

	if cuda.memcpy_async(d_inv_freq, inv_freq_f32.data, u64(inv_freq_f32.len) * 4, cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for pixtral inv_freq')
	}

	// 0. Upcast normalized FP16 input patches to native BF16 out-of-place.
	rc_p2bf := cuda.vision_f16_to_bf16(d_patches_bf16, d_patches, seq_len * patch_dim, stream)
	if rc_p2bf != 0 {
		return error('vision_f16_to_bf16 failed for pixtral patches: rc=${rc_p2bf}')
	}

	// 1. patch_conv: [seq_len, 588] -> [seq_len, 2048] (native BF16, no pos_embed)
	ve.run_vision_linear_bf16_gpu('${pfx}.patch_conv', d_patches_bf16, d_hidden, seq_len, patch_dim, h_dim, mut ws, stream)!

	// 2. ln_pre (BF16 RMSNorm, unit_offset=2 uses raw BF16 weight without +1 shift)
	ln_pre_w := ve.resolve_bf16_ptr('${pfx}.ln_pre.weight', ws.aux1, ws.aux1_cap, stream)!
	rc_lnp := cuda.rmsnorm_f16(d_hidden, ln_pre_w, unsafe { nil }, d_norm, i32(seq_len), i32(h_dim), vcfg.layernorm_eps, 0, 2, stream)
	if rc_lnp != 0 {
		return error('${pfx}.ln_pre(bf16) failed: rc=${rc_lnp}')
	}
	rc_cp_pre := cuda.memcpy_async(d_hidden, d_norm, u64(seq_len) * u64(h_dim) * 2, cuda.cuda_memcpy_device_to_device, stream)
	if rc_cp_pre != 0 {
		return error('D2D copy after ${pfx}.ln_pre failed: rc=${rc_cp_pre}')
	}

	// 3. Transformer layers in native BF16 (RMSNorm + wq/wk/wv + 2D RoPE + bidirectional SDPA + wo + SwiGLU FFN)
	for layer := 0; layer < vcfg.depth; layer++ {
		blk := '${pfx}.transformer.layers.${layer}'

		attn_norm_w := ve.resolve_bf16_ptr('${blk}.attention_norm.weight', ws.aux1, ws.aux1_cap, stream)!
		rc_an := cuda.rmsnorm_f16(d_hidden, attn_norm_w, unsafe { nil }, d_norm, i32(seq_len), i32(h_dim), vcfg.layernorm_eps, 0, 2, stream)
		if rc_an != 0 {
			return error('${blk}.attention_norm(bf16) failed: rc=${rc_an}')
		}

		ve.run_vision_linear_bf16_gpu('${blk}.attention.wq', d_norm, d_q, seq_len, h_dim, h_dim, mut ws, stream)!
		ve.run_vision_linear_bf16_gpu('${blk}.attention.wk', d_norm, d_k, seq_len, h_dim, h_dim, mut ws, stream)!
		ve.run_vision_linear_bf16_gpu('${blk}.attention.wv', d_norm, d_v, seq_len, h_dim, h_dim, mut ws, stream)!

		rc_rp := cuda.vision_rope_2d_interleaved_bf16(d_q, d_k, d_inv_freq, seq_len, num_heads, head_dim, stream)
		if rc_rp != 0 {
			return error('${blk}.attention.rope_2d_interleaved_bf16 failed: rc=${rc_rp}')
		}
		rc_sd := cuda.vision_sdpa_bf16(d_attn_out, d_q, d_k, d_v, seq_len, num_heads, head_dim, stream)
		if rc_sd != 0 {
			return error('${blk}.attention.sdpa_bf16 failed: rc=${rc_sd}')
		}

		ve.run_vision_linear_bf16_gpu('${blk}.attention.wo', d_attn_out, d_proj_out, seq_len, h_dim, h_dim, mut ws, stream)!
		rc_r1 := cuda.dflash2_residual_add_bf16(d_hidden, d_proj_out, i32(seq_len * h_dim), stream)
		if rc_r1 != 0 {
			return error('${blk}.attention.residual(bf16) failed: rc=${rc_r1}')
		}

		ffn_norm_w := ve.resolve_bf16_ptr('${blk}.ffn_norm.weight', ws.aux1, ws.aux1_cap, stream)!
		rc_fn := cuda.rmsnorm_f16(d_hidden, ffn_norm_w, unsafe { nil }, d_norm, i32(seq_len), i32(h_dim), vcfg.layernorm_eps, 0, 2, stream)
		if rc_fn != 0 {
			return error('${blk}.ffn_norm(bf16) failed: rc=${rc_fn}')
		}

		ve.run_vision_linear_bf16_gpu('${blk}.feed_forward.w1', d_norm, d_mlp_gate, seq_len, h_dim, inter_dim, mut ws, stream)!
		ve.run_vision_linear_bf16_gpu('${blk}.feed_forward.w3', d_norm, d_mlp_up, seq_len, h_dim, inter_dim, mut ws, stream)!
		rc_sw := cuda.dflash2_swiglu_bf16(d_mlp_gate, d_mlp_up, d_mlp_act, i32(seq_len), i32(inter_dim), stream)
		if rc_sw != 0 {
			return error('${blk}.feed_forward.swiglu(bf16) failed: rc=${rc_sw}')
		}
		ve.run_vision_linear_bf16_gpu('${blk}.feed_forward.w2', d_mlp_act, d_proj_out, seq_len, inter_dim, h_dim, mut ws, stream)!
		rc_r2 := cuda.dflash2_residual_add_bf16(d_hidden, d_proj_out, i32(seq_len * h_dim), stream)
		if rc_r2 != 0 {
			return error('${blk}.feed_forward.residual(bf16) failed: rc=${rc_r2}')
		}
	}

	// 4. Optional pre_mm_projector_norm -> patch_merger.merging_layer -> vision_language_adapter (w_in -> gelu_tanh -> w_out)
	if vcfg.add_pre_mm_projector_layer_norm {
		pmn_w := ve.resolve_bf16_ptr('pre_mm_projector_norm.weight', ws.aux1, ws.aux1_cap, stream)!
		rc_pmn := cuda.rmsnorm_f16(d_hidden, pmn_w, unsafe { nil }, d_norm, i32(seq_len), i32(h_dim), vcfg.layernorm_eps, 0, 2, stream)
		if rc_pmn != 0 {
			return error('pre_mm_projector_norm(bf16) failed: rc=${rc_pmn}')
		}
	} else {
		rc_cp := cuda.memcpy_async(d_norm, d_hidden, u64(seq_len) * u64(h_dim) * 2, cuda.cuda_memcpy_device_to_device, stream)
		if rc_cp != 0 {
			return error('D2D copy before patch_merger failed: rc=${rc_cp}')
		}
	}

	// d_norm is in [num_tokens, merge_sq, h_dim]; transpose each slice to [h_dim, merge_sq]
	// (16-bit bitwise copy, BF16-safe). Reuse d_hidden (dead after pre_mm_projector_norm).
	d_merged_t := d_hidden
	rc_tm := cuda.vision_transpose_merge_f16(d_norm, d_merged_t, i32(num_tokens), i32(merge_sq), i32(h_dim), stream)
	if rc_tm != 0 {
		return error('patch_merger.transpose_merge failed: rc=${rc_tm}')
	}
	ve.run_vision_linear_bf16_gpu('patch_merger.merging_layer', d_merged_t, d_proj_out, num_tokens, merge_hidden, h_dim, mut ws, stream)!
	ve.run_vision_linear_bf16_gpu('vision_language_adapter.w_in', d_proj_out, d_mlp_gate, num_tokens, h_dim, adapter_dim, mut ws, stream)!
	rc_ga := cuda.vision_gelu_tanh_bf16(d_mlp_act, d_mlp_gate, num_tokens * adapter_dim, stream)
	if rc_ga != 0 {
		return error('vision_language_adapter.gelu_tanh_bf16 failed: rc=${rc_ga}')
	}
	ve.run_vision_linear_bf16_gpu('vision_language_adapter.w_out', d_mlp_act, d_merger_out, num_tokens, adapter_dim, out_h, mut ws, stream)!

	// Cast only the final projected embeddings BF16 -> FP16 out-of-place before D2H copy.
	rc_bf2f := cuda.vision_bf16_to_f16(d_merger_f16, d_merger_out, num_tokens * out_h, stream)
	if rc_bf2f != 0 {
		return error('vision_bf16_to_f16 failed for pixtral vision adapter output: rc=${rc_bf2f}')
	}

	mut embeds_f16 := []u16{len: num_tokens * out_h}
	if cuda.memcpy_async(embeds_f16.data, d_merger_f16, u64(embeds_f16.len) * 2, cuda.cuda_memcpy_device_to_host, stream) != 0 {
		return error('D2H copy failed for pixtral vision adapter output')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('stream_synchronize failed after pixtral vision tower: rc=${rc_sync}')
	}
	pix_synced = true

	// Fail-fast finiteness guard before returning embeddings across the multimodal handoff.
	for i, v in embeds_f16 {
		if (v & 0x7C00) == 0x7C00 {
			return error('pixtral vision encoder produced non-finite FP16 embedding at index ${i} (bits=0x${v.hex()})')
		}
	}

	return EncodedImageTokens{
		embeds_f16:  embeds_f16
		num_tokens:  num_tokens
		hidden_size: out_h
		grid_t:      grid_t
		grid_h:      grid_h
		grid_w:      grid_w
		img_hash:    img_hash
	}
}
