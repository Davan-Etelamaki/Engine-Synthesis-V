module multimodal

import cuda
import diffusion
import encoding.binary
import loader
import sync

// ---- GPU Vision Tower Encoder (27-layer Qwen3-VL / Qwen4Exp / Qwen4Moe) ----

pub struct VisionEncoder {
pub:
	model_dir string
	manifest  loader.ModelManifest
	vidx      VisionTensorIndex
	vcfg      VisionModelConfig
pub mut:
	gpu_stream    cuda.Stream
	gpu_arena     VisionGpuArena
	device_ptrs   map[string]voidptr // non-owned pointers into the model 'weights' arena; never freed by close()
	cache         MultimodalCache
	encoder_cache VisionEncoderCache = new_vision_encoder_cache(64, 512 * 1024 * 1024)
	gpu_mu        &sync.Mutex        = sync.new_mutex()
}

pub fn new_vision_encoder(model_dir string, manifest loader.ModelManifest, vidx VisionTensorIndex, fallback_out_hidden int, cache_mb int) VisionEncoder {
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
	enc_cache_bytes := if cache_mb > 0 {
		u64(cache_mb) * 1024 * 1024
	} else {
		u64(512) * 1024 * 1024
	}
	return VisionEncoder{
		model_dir:     model_dir
		manifest:      manifest
		vidx:          vidx
		vcfg:          vcfg
		gpu_stream:    cuda.stream_create_non_blocking()
		gpu_mu:        sync.new_mutex()
		encoder_cache: new_vision_encoder_cache(64, enc_cache_bytes)
		cache:         new_multimodal_cache(ImagePatchConfig{
			enabled:         cache_mb > 0
			sysmem_cache_mb: cache_mb
			patch_size:      vcfg.patch_size
		})
	}
}

pub fn (mut ve VisionEncoder) close() {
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
	if !ve.vcfg.is_pixtral || !loader.is_native_bf16_vision_tensor(name) {
		return unsafe { nil }
	}
	loc := ve.find_loc(name) or { return unsafe { nil } }
	if loc.meta.dtype != 'BF16' {
		return unsafe { nil }
	}
	return ve.device_ptrs[name] or { unsafe { nil } }
}

fn (ve &VisionEncoder) pinned_f16_ptr(name string) voidptr {
	if ve.vcfg.is_pixtral || loader.is_native_bf16_vision_tensor(name) {
		return unsafe { nil }
	}
	loc := ve.find_loc(name) or { return unsafe { nil } }
	if loc.meta.dtype != 'F16' && loc.meta.dtype != 'BF16' {
		return unsafe { nil }
	}
	return ve.device_ptrs[name] or { unsafe { nil } }
}

fn (ve &VisionEncoder) resolve_bf16_ptr(name string, dst voidptr, cap u64, stream cuda.Stream) !voidptr {
	p := ve.pinned_bf16_ptr(name)
	if p != unsafe { nil } {
		return p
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

fn (ve &VisionEncoder) find_loc(name string) ?loader.TensorLoc {
	if loc := ve.vidx.find_tensor(name) {
		return loc
	}
	return ve.manifest.find_tensor(name)
}

fn (ve &VisionEncoder) load_tensor_f32_host(name string) ![]f32 {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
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
	raw := loader.read_tensor_loc_bytes(loc)!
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
	ws.pad_y = unsafe { nil }
}

fn (ve &VisionEncoder) load_dense_f16_into(name string, dst voidptr, cap u64, stream cuda.Stream) ! {
	loc := ve.find_loc(name) or { return error('vision tensor not found: ${name}') }
	raw := loader.read_tensor_loc_bytes(loc)!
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
	raw := loader.read_tensor_loc_bytes(loc)!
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

fn (ve &VisionEncoder) upload_raw_into(loc loader.TensorLoc, dst voidptr, cap u64, stream cuda.Stream) ! {
	raw := loader.read_tensor_loc_bytes(loc)!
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

		mut use_pad_x := false
		if k_pad > k_dim {
			x_pad_bytes := u64(rows) * u64(k_pad) * 2
			if ws.pad_x == unsafe { nil } || ws.pad_x_cap < x_pad_bytes {
				if ws.pad_x != unsafe { nil } {
					rc_sx := cuda.stream_synchronize(stream)
					if rc_sx != 0 {
						return error('stream_synchronize before free(pad_x) failed for ${base_name}: rc=${rc_sx}')
					}
					cuda.free_device(ws.pad_x)
				}
				ws.pad_x = cuda.malloc_device(x_pad_bytes)!
				ws.pad_x_cap = x_pad_bytes
			}
			rc_ms := cuda.memset_async(ws.pad_x, 0, x_pad_bytes, stream)
			if rc_ms != 0 {
				return error('memset_async(pad_x) failed for ${base_name}: rc=${rc_ms}')
			}
			rc_px := cuda.memcpy_2d_async(ws.pad_x, u64(k_pad) * 2, x_dev, u64(k_dim) * 2, u64(k_dim) * 2, u64(rows), cuda.cuda_memcpy_device_to_device, stream)
			if rc_px != 0 {
				return error('memcpy_2d_async(pad_x) failed for ${base_name}: rc=${rc_px}')
			}
			use_pad_x = true
		}
		x_in := if use_pad_x { ws.pad_x } else { x_dev }

		mut use_pad_y := false
		if n_pad > n_dim {
			y_pad_bytes := u64(rows) * u64(n_pad) * 2
			if ws.pad_y == unsafe { nil } || ws.pad_y_cap < y_pad_bytes {
				if ws.pad_y != unsafe { nil } {
					rc_sy := cuda.stream_synchronize(stream)
					if rc_sy != 0 {
						return error('stream_synchronize before free(pad_y) failed for ${base_name}: rc=${rc_sy}')
					}
					cuda.free_device(ws.pad_y)
				}
				ws.pad_y = cuda.malloc_device(y_pad_bytes)!
				ws.pad_y_cap = y_pad_bytes
			}
			use_pad_y = true
		}
		y_out := if use_pad_y { ws.pad_y } else { y_dev }

		recon_bytes := u64(k_pad) * u64(n_pad) * 2
		if ws.w_recon == unsafe { nil } || ws.w_recon_cap < recon_bytes {
			if ws.w_recon != unsafe { nil } {
				rc_sr := cuda.stream_synchronize(stream)
				if rc_sr != 0 {
					return error('stream_synchronize before free(w_recon) failed for ${base_name}: rc=${rc_sr}')
				}
				cuda.free_device(ws.w_recon)
			}
			ws.w_recon = cuda.malloc_device(recon_bytes)!
			ws.w_recon_cap = recon_bytes
		}

		desc := diffusion.Exl3LinearDesc{
			name:            base_name
			bits_per_weight: q.bits_per_weight
			codebook_id:     q.codebook_id
			in_features:     k_pad
			out_features:    n_pad
			has_suh:         d_suh != unsafe { nil }
			has_svh:         d_svh != unsafe { nil }
		}
		rc := diffusion.exl3_linear_forward_f16_gpu(&desc, x_in, w_ptr, d_suh, d_svh, work_x_dev, ws.w_recon, y_out, rows, stream)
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

pub fn (mut ve VisionEncoder) encode_image_gpu(url string) !EncodedImageTokens {
	// Zero-transfer hash-only image reference (`es-sha256:<64-hex>`): resolve directly
	// from MultimodalCache without network fetch, base64 decode, or GPU ViT execution.
	if sha_hex := parse_content_sha256_ref(url) {
		if cached := ve.cache.get_embeds_by_sha256(sha_hex) {
			return cached
		}
		return error('es-sha256:${sha_hex} not found in multimodal cache (cache miss; resend full image)')
	}
	if url.trim_space().to_lower().starts_with('es-sha256:') {
		return error('malformed es-sha256 image reference: expected 64 hex characters')
	}

	mime, raw := fetch_image_bytes(url)!
	img_hash := fnv1a_hash_bytes(raw)
	sha_hex := compute_image_sha256_hex(raw)
	if cached := ve.cache.get_embeds(img_hash) {
		ve.cache.register_sha256(sha_hex, img_hash)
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
	vcfg := ve.vcfg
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

	// Check content-hash VisionEncoderCache before locking GPU or launching vision tower.
	content_key := vision_patch_content_hash_with_config(grid_h, grid_w, img.rgb, vcfg)
	if cached_enc := ve.encoder_cache.get(content_key) {
		ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, cached_enc)
		return cached_enc
	}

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

	// Prefer fused GPU bicubic resize + normalize + spatial-merge patchify kernel.
	mut gpu_patchified := false
	mut patch_content_key := content_key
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
	if !gpu_patchified {
		patches_f16, _, _, _ := preprocess_qwen3_vl_image(img, vcfg)!
		patch_content_key = vision_patch_f16_content_hash_with_config(grid_h, grid_w, patches_f16, vcfg)
		if cached_enc := ve.encoder_cache.get(patch_content_key) {
			ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, cached_enc)
			return cached_enc
		}
		if cuda.memcpy_async(d_patches, patches_f16.data, u64(patches_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
			return error('H2D copy failed for vision patches')
		}
	}

	result := ve.encode_device_patches_gpu(d_patches, grid_t, grid_h, grid_w, img_hash, stream)!
	stream_synced = true
	ve.encoder_cache.put(content_key, result)
	if patch_content_key != content_key {
		ve.encoder_cache.put(patch_content_key, result)
	}
	ve.cache.insert_embeds_with_sha256(img_hash, sha_hex, result)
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

fn (mut ve VisionEncoder) encode_device_patches_gpu(d_patches voidptr, grid_t int, grid_h int, grid_w int, img_hash u64, stream cuda.Stream) !EncodedImageTokens {
	if ve.vcfg.is_pixtral {
		return ve.encode_pixtral_patches_gpu(d_patches, grid_t, grid_h, grid_w, img_hash, stream)
	}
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
	out_h := vcfg.out_hidden_size
	patch_dim := 3 * vcfg.temporal_patch_size * vcfg.patch_size * vcfg.patch_size

	pos_table_f32 := ve.load_tensor_f32_host('${pfx}.pos_embed.weight')!
	pos_emb_f16 := fast_pos_embed_interpolate(pos_table_f32, vcfg.num_position_embeddings, h_dim, merge, grid_t, grid_h, grid_w)
	inv_freq_f32 := qwen2_position_embedding_grid_2d(grid_t, grid_h, grid_w, head_dim, merge, vcfg.rope_theta)

	// Allocate temporary GPU scratch buffers — freed via defer so steady-state VRAM overhead is 0 MiB.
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
	// Round up to multiple of 128 for EXL3 FWHT-128 work_x
	max_work_dim = ((max_work_dim + 127) / 128) * 128

	d_hidden := ve.gpu_arena.d_hidden.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_hidden')!
	d_norm := ve.gpu_arena.d_norm.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_norm')!
	d_qkv := ve.gpu_arena.d_qkv.ensure(u64(seq_len) * u64(3 * h_dim) * 2, stream, 'vit.d_qkv')!
	d_q := ve.gpu_arena.d_q.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_q')!
	d_k := ve.gpu_arena.d_k.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_k')!
	d_v := ve.gpu_arena.d_v.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_v')!
	d_attn_out := ve.gpu_arena.d_attn_out.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_attn_out')!
	d_proj_out := ve.gpu_arena.d_proj_out.ensure(u64(seq_len) * u64(h_dim) * 2, stream, 'vit.d_proj_out')!
	mlp_mid_elems := if u64(seq_len) * u64(inter_dim) > u64(num_tokens) * u64(merge_hidden) {
		u64(seq_len) * u64(inter_dim)
	} else {
		u64(num_tokens) * u64(merge_hidden)
	}
	d_mlp_mid := ve.gpu_arena.d_mlp_mid.ensure(mlp_mid_elems * 2, stream, 'vit.d_mlp_mid')!
	d_work_x := ve.gpu_arena.d_work_x.ensure(u64(seq_len) * u64(max_work_dim) * 2, stream, 'vit.d_work_x')!
	d_inv_freq := ve.gpu_arena.d_inv_freq.ensure(u64(inv_freq_f32.len) * 4, stream, 'vit.d_inv_freq')!
	d_merger_out := ve.gpu_arena.d_merger_out.ensure(u64(num_tokens) * u64(out_h) * 2, stream, 'vit.d_merger_out')!

	// Reuse persistent grow-only weight scratch buffer + aux norm/bias/scale buffers on VisionEncoder.
	mut max_w_bytes := u64(merge_hidden) * u64(merge_hidden) * 2
	cand_w := [
		u64(inter_dim) * u64(h_dim) * 2,
		u64(3 * h_dim) * u64(h_dim) * 2,
		u64(patch_dim) * u64(h_dim) * 2,
		u64(merge_hidden) * u64(out_h) * 2,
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
	if 3 * h_dim > max_vec_dim {
		max_vec_dim = 3 * h_dim
	}
	if out_h > max_vec_dim {
		max_vec_dim = out_h
	}
	max_vec_bytes := u64(((max_vec_dim + 127) / 128) * 128) * 2

	ve.gpu_arena.ensure_ws(max_w_bytes, max_vec_bytes, stream)!
	mut ws := &ve.gpu_arena.ws
	defer {
		rc_sync := cuda.stream_synchronize(stream)
		if rc_sync != 0 {
			eprintln('vision_encoder: stream_synchronize failed in encode_device_patches_gpu defer: rc=${rc_sync}')
		}
	}

	// Upload 2D RoPE angles
	if cuda.memcpy_async(d_inv_freq, inv_freq_f32.data, u64(inv_freq_f32.len) * 4, cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for vision inv_freq')
	}

	// 1. patch_embed.proj: [seq_len, 1536] -> [seq_len, 1152] + bias
	ve.run_vision_linear_gpu('${pfx}.patch_embed.proj', d_patches, d_hidden, d_work_x, seq_len, patch_dim, h_dim, mut ws, stream)!

	// 2. pos_embed bilinear interpolation + residual add
	if cuda.memcpy_async(d_norm, pos_emb_f16.data, u64(pos_emb_f16.len) * 2, cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for vision pos_embed')
	}
	rc_pos := cuda.vision_add_residual_f16(d_hidden, d_norm, seq_len * h_dim, stream)
	if rc_pos != 0 {
		return error('vision_add_residual_f16 (pos_embed) failed: rc=${rc_pos}')
	}

	// 3. ViT transformer blocks (zero per-tensor malloc/free/sync inside loop)
	// Also capture DeepStack intermediate visual taps when configured.
	mut deepstack_layers := []int{}
	mut deepstack_features := [][]u16{}
	for layer := 0; layer < vcfg.depth; layer++ {
		blk := '${pfx}.blocks.${layer}'

		// norm1
		n1_w := ve.resolve_f16_ptr('${blk}.norm1.weight', ws.aux1, ws.aux1_cap, stream)!
		n1_b := ve.resolve_optional_f16_ptr('${blk}.norm1.bias', ws.aux2, ws.aux2_cap, stream)!
		rc_n1 := cuda.vision_layernorm_f16(d_norm, d_hidden, n1_w, n1_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
		if rc_n1 != 0 {
			return error('${blk}.norm1 failed: rc=${rc_n1}')
		}

		// QKV projection (fused attn.qkv OR separate q_proj/k_proj/v_proj)
		if _ := ve.manifest.resolve_quant_tensor('${blk}.attn.qkv') {
			ve.run_vision_linear_gpu('${blk}.attn.qkv', d_norm, d_qkv, d_work_x, seq_len, h_dim, 3 * h_dim, mut ws, stream)!
			rc_sp := cuda.vision_split_qkv_f16(d_q, d_k, d_v, d_qkv, seq_len, h_dim, stream)
			if rc_sp != 0 {
				return error('${blk}.attn.split_qkv failed: rc=${rc_sp}')
			}
		} else {
			ve.run_vision_linear_gpu('${blk}.attn.q_proj', d_norm, d_q, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
			ve.run_vision_linear_gpu('${blk}.attn.k_proj', d_norm, d_k, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
			ve.run_vision_linear_gpu('${blk}.attn.v_proj', d_norm, d_v, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
		}

		// 2D Vision RoPE + Bidirectional SDPA
		rc_rp := cuda.vision_rope_2d_f16(d_q, d_k, d_inv_freq, seq_len, num_heads, head_dim, stream)
		if rc_rp != 0 {
			return error('${blk}.attn.rope_2d failed: rc=${rc_rp}')
		}
		rc_sd := cuda.vision_sdpa_f16(d_attn_out, d_q, d_k, d_v, seq_len, num_heads, head_dim, stream)
		if rc_sd != 0 {
			return error('${blk}.attn.sdpa failed: rc=${rc_sd}')
		}

		// Attention output projection + residual
		ve.run_vision_linear_gpu('${blk}.attn.proj', d_attn_out, d_proj_out, d_work_x, seq_len, h_dim, h_dim, mut ws, stream)!
		rc_r1 := cuda.vision_add_residual_f16(d_hidden, d_proj_out, seq_len * h_dim, stream)
		if rc_r1 != 0 {
			return error('${blk}.attn.residual failed: rc=${rc_r1}')
		}

		// norm2
		n2_w := ve.resolve_f16_ptr('${blk}.norm2.weight', ws.aux1, ws.aux1_cap, stream)!
		n2_b := ve.resolve_optional_f16_ptr('${blk}.norm2.bias', ws.aux2, ws.aux2_cap, stream)!
		rc_n2 := cuda.vision_layernorm_f16(d_norm, d_hidden, n2_w, n2_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
		if rc_n2 != 0 {
			return error('${blk}.norm2 failed: rc=${rc_n2}')
		}

		// MLP: linear_fc1 -> gelu_tanh -> linear_fc2 + residual
		ve.run_vision_linear_gpu('${blk}.mlp.linear_fc1', d_norm, d_mlp_mid, d_work_x, seq_len, h_dim, inter_dim, mut ws, stream)!
		rc_g := cuda.vision_gelu_tanh_f16(d_mlp_mid, d_mlp_mid, seq_len * inter_dim, stream)
		if rc_g != 0 {
			return error('${blk}.mlp.gelu_tanh failed: rc=${rc_g}')
		}
		ve.run_vision_linear_gpu('${blk}.mlp.linear_fc2', d_mlp_mid, d_proj_out, d_work_x, seq_len, inter_dim, h_dim, mut ws, stream)!
		rc_r2 := cuda.vision_add_residual_f16(d_hidden, d_proj_out, seq_len * h_dim, stream)
		if rc_r2 != 0 {
			return error('${blk}.mlp.residual failed: rc=${rc_r2}')
		}
		// DeepStack intermediate visual feature tap (D2-09).
		tap_idx := should_tap_deepstack_layer(vcfg, layer)
		if tap_idx >= 0 {
			ds_pfx := '${pfx}.deepstack_merger_list.${tap_idx}'
			if ve.find_loc('${ds_pfx}.norm.weight') == none {
				return error('missing configured DeepStack tap weight: ${ds_pfx}.norm.weight (layer=${layer}, tap_idx=${tap_idx})')
			}
			ds_w := ve.resolve_f16_ptr('${ds_pfx}.norm.weight', ws.aux1, ws.aux1_cap, stream)!
			ds_b := ve.resolve_optional_f16_ptr('${ds_pfx}.norm.bias', ws.aux2, ws.aux2_cap, stream)!
			rc_dsn := cuda.vision_layernorm_f16(d_norm, d_hidden, ds_w, ds_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
			if rc_dsn != 0 {
				return error('deepstack[${tap_idx}].norm failed: rc=${rc_dsn}')
			}
			ve.run_vision_linear_gpu('${ds_pfx}.linear_fc1', d_norm, d_mlp_mid, d_work_x, num_tokens, merge_hidden, merge_hidden, mut ws, stream)!
			rc_dsg := cuda.vision_gelu_tanh_f16(d_mlp_mid, d_mlp_mid, num_tokens * merge_hidden, stream)
			if rc_dsg != 0 {
				return error('deepstack[${tap_idx}].gelu_tanh failed: rc=${rc_dsg}')
			}
			ve.run_vision_linear_gpu('${ds_pfx}.linear_fc2', d_mlp_mid, d_merger_out, d_work_x, num_tokens, merge_hidden, out_h, mut ws, stream)!
			mut ds_host := []u16{len: num_tokens * out_h}
			if cuda.memcpy_async(ds_host.data, d_merger_out, u64(ds_host.len) * 2, cuda.cuda_memcpy_device_to_host, stream) != 0 {
				return error('D2H copy failed for DeepStack tap ${tap_idx}')
			}
			deepstack_layers << layer
			deepstack_features << ds_host
		}
	}

	// 4. Patch merger (use_postshuffle_norm = False: norm on hidden_size=1152 BEFORE reshaping [N/4, 4608])
	mn_w := ve.resolve_f16_ptr('${pfx}.merger.norm.weight', ws.aux1, ws.aux1_cap, stream)!
	mn_b := ve.resolve_optional_f16_ptr('${pfx}.merger.norm.bias', ws.aux2, ws.aux2_cap, stream)!
	rc_mn := cuda.vision_layernorm_f16(d_norm, d_hidden, mn_w, mn_b, seq_len, h_dim, vcfg.layernorm_eps, stream)
	if rc_mn != 0 {
		return error('merger.norm failed: rc=${rc_mn}')
	}

	// d_norm is already in spatial-merge order [num_tokens, merge_sq * h_dim] = [N/4, 4608]
	ve.run_vision_linear_gpu('${pfx}.merger.linear_fc1', d_norm, d_mlp_mid, d_work_x, num_tokens, merge_hidden, merge_hidden, mut ws, stream)!
	rc_mg := cuda.vision_gelu_tanh_f16(d_mlp_mid, d_mlp_mid, num_tokens * merge_hidden, stream)
	if rc_mg != 0 {
		return error('merger.gelu_tanh failed: rc=${rc_mg}')
	}
	ve.run_vision_linear_gpu('${pfx}.merger.linear_fc2', d_mlp_mid, d_merger_out, d_work_x, num_tokens, merge_hidden, out_h, mut ws, stream)!

	// Copy [num_tokens, out_hidden_size] FP16 embeddings back to host
	mut embeds_f16 := []u16{len: num_tokens * out_h}
	if cuda.memcpy_async(embeds_f16.data, d_merger_out, u64(embeds_f16.len) * 2, cuda.cuda_memcpy_device_to_host, stream) != 0 {
		return error('D2H copy failed for vision merger output')
	}
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('stream_synchronize failed after vision tower: rc=${rc_sync}')
	}
	for ei, bits in embeds_f16 {
		if (bits & 0x7C00) == 0x7C00 {
			return error('vision merger embeds_f16 contains non-finite FP16 value at index ${ei} (bits=0x${bits.hex()})')
		}
	}
	for di, ds_buf in deepstack_features {
		for ei, bits in ds_buf {
			if (bits & 0x7C00) == 0x7C00 {
				return error('vision deepstack_features[${di}] contains non-finite FP16 value at index ${ei} (bits=0x${bits.hex()})')
			}
		}
	}

	return EncodedImageTokens{
		embeds_f16:         embeds_f16
		num_tokens:         num_tokens
		hidden_size:        out_h
		grid_t:             grid_t
		grid_h:             grid_h
		grid_w:             grid_w
		img_hash:           img_hash
		deepstack_layers:   deepstack_layers
		deepstack_features: deepstack_features
	}
}

// Packed multi-image ViT batching entry point using VitPackedInputLayout and VisionEncoderCache.
pub fn (mut ve VisionEncoder) encode_images_packed_gpu(imgs []DecodedImage, precision VitComputePrecision) ![]EncodedImageTokens {
	// Honor VitComputePrecision explicitly instead of ignoring it.
	match precision {
		.fp8_e4m3 {
			return error('unsupported: VisionEncoder precision fp8_e4m3 has no GPU ViT backend')
		}
		.bf16 {
			if !ve.vcfg.is_pixtral {
				return error('unsupported: VisionEncoder precision bf16 requires BF16 Pixtral vision tower')
			}
		}
		.fp16 {
			if ve.vcfg.is_pixtral {
				return error('unsupported: VisionEncoder Pixtral vision tower runs native bf16, not fp16')
			}
		}
	}
	layout := build_vit_packed_layout(imgs, ve.vcfg, precision)!
	out_h := ve.vcfg.out_hidden_size
	mut slice_keys := []u64{len: layout.slices.len}
	mut cached_results := []?EncodedImageTokens{len: layout.slices.len}
	mut all_hits := true
	for i, sl in layout.slices {
		p_start := sl.patch_offset * layout.patch_dim
		p_end := (sl.patch_offset + sl.patch_len) * layout.patch_dim
		key := vision_patch_f16_content_hash_with_config(sl.grid_h, sl.grid_w, layout.packed_patches_f16[p_start..p_end], ve.vcfg)
		slice_keys[i] = key
		if hit := ve.encoder_cache.get(key) {
			cached_results[i] = hit
		} else {
			all_hits = false
		}
	}
	if all_hits {
		mut packed_embeds := []u16{cap: layout.total_merged_tokens * out_h}
		mut resolved := []EncodedImageTokens{cap: layout.slices.len}
		for item in cached_results {
			if tok := item {
				packed_embeds << tok.embeds_f16
				resolved << tok
			}
		}
		mut out := slice_packed_output(layout, packed_embeds, out_h)!
		for i := 0; i < out.len && i < resolved.len; i++ {
			out[i] = EncodedImageTokens{
				embeds_f16:         out[i].embeds_f16
				num_tokens:         out[i].num_tokens
				hidden_size:        out[i].hidden_size
				grid_t:             out[i].grid_t
				grid_h:             out[i].grid_h
				grid_w:             out[i].grid_w
				img_hash:           out[i].img_hash
				deepstack_layers:   resolved[i].deepstack_layers.clone()
				deepstack_features: resolved[i].deepstack_features.clone()
			}
		}
		return out
	}
	if !cuda.is_cuda_enabled() {
		return error('VisionEncoder.encode_images_packed_gpu requires CUDA build')
	}
	if !ve.vidx.has_vision() {
		return error('model has no vision tower tensors')
	}
	ve.gpu_mu.lock()
	defer {
		ve.gpu_mu.unlock()
	}
	stream := ve.gpu_stream
	patch_bytes := u64(layout.packed_patches_f16.len) * 2
	d_patches := ve.gpu_arena.ensure_patches(patch_bytes, stream)!
	defer {
		rc_sync := cuda.stream_synchronize(stream)
		if rc_sync != 0 {
			eprintln('vision_encoder: stream_synchronize failed in encode_images_packed_gpu defer: rc=${rc_sync}')
		}
	}
	if cuda.memcpy_async(d_patches, layout.packed_patches_f16.data, patch_bytes,
		cuda.cuda_memcpy_host_to_device, stream) != 0 {
		return error('H2D copy failed for packed vision patches')
	}
	mut packed_embeds := []u16{cap: layout.total_merged_tokens * out_h}
	mut resolved := []EncodedImageTokens{cap: layout.slices.len}
	for i, sl in layout.slices {
		if hit := cached_results[i] {
			packed_embeds << hit.embeds_f16
			resolved << hit
			continue
		}
		patch_byte_off := u64(sl.patch_offset) * u64(layout.patch_dim) * 2
		d_slice := voidptr(u64(d_patches) + patch_byte_off)
		tok := ve.encode_device_patches_gpu(d_slice, sl.grid_t, sl.grid_h, sl.grid_w, sl.img_hash, stream)!
		ve.encoder_cache.put(slice_keys[i], tok)
		packed_embeds << tok.embeds_f16
		resolved << tok
	}
	mut out := slice_packed_output(layout, packed_embeds, out_h)!
	for i := 0; i < out.len && i < resolved.len; i++ {
		out[i] = EncodedImageTokens{
			embeds_f16:         out[i].embeds_f16
			num_tokens:         out[i].num_tokens
			hidden_size:        out[i].hidden_size
			grid_t:             out[i].grid_t
			grid_h:             out[i].grid_h
			grid_w:             out[i].grid_w
			img_hash:           out[i].img_hash
			deepstack_layers:   resolved[i].deepstack_layers.clone()
			deepstack_features: resolved[i].deepstack_features.clone()
		}
	}
	return out
}
