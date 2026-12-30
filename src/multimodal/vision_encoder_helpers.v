module multimodal

import contracts
import crypto.sha256
import cuda
import os
import sync

const pos_embed_cache_max_entries = 4
const pos_embed_cache_max_bytes = u64(64 * 1024 * 1024)
const pos_embed_sha_cache_max_entries = 64

struct PosEmbedStatSha {
	stat_sig    string
	content_sha string
}

struct PosEmbedShaCache {
mut:
	mu      sync.Mutex
	entries map[string]PosEmbedStatSha
}

fn new_pos_embed_sha_cache() &PosEmbedShaCache {
	return &PosEmbedShaCache{
		entries: map[string]PosEmbedStatSha{}
	}
}

fn (mut c PosEmbedShaCache) get_or_compute(name string, stat_sig string, ve &VisionEncoder, loc contracts.VisionTensorLoc) ?string {
	c.mu.@lock()
	if cached := c.entries[name] {
		if cached.stat_sig == stat_sig {
			c.mu.unlock()
			return cached.content_sha
		}
	}
	c.mu.unlock()
	raw := ve.manifest.read_bytes(loc) or {
		eprintln('[vision] WARN: pos_embed sha read_bytes failed for ${name}: ${err}')
		return none
	}
	content_sha := sha256.sum(raw).hex()
	c.mu.@lock()
	if c.entries.len >= pos_embed_sha_cache_max_entries && name !in c.entries {
		c.entries.clear()
	}
	c.entries[name] = PosEmbedStatSha{
		stat_sig:    stat_sig
		content_sha: content_sha
	}
	c.mu.unlock()
	return content_sha
}

struct PosEmbedCacheEntry {
	key   string
	bytes u64
	data  []f32
}

struct PosEmbedHostCache {
mut:
	mu          sync.Mutex
	entries     []PosEmbedCacheEntry
	total_bytes u64
}

const g_pos_embed_cache = &PosEmbedHostCache{}

fn pos_embed_cache_ref() &PosEmbedHostCache {
	return unsafe { g_pos_embed_cache }
}

fn (mut c PosEmbedHostCache) get_entry_clone(key string) ?[]f32 {
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	for i, entry in c.entries {
		if entry.key == key {
			cloned := entry.data.clone()
			if i + 1 < c.entries.len {
				hit := c.entries[i]
				c.entries.delete(i)
				c.entries << hit
			}
			return cloned
		}
	}
	return none
}

fn (mut c PosEmbedHostCache) put_entry(key string, data []f32, max_entries int, max_bytes u64) []f32 {
	entry_bytes := u64(data.len) * 4
	if max_entries <= 0 || max_bytes == 0 || entry_bytes == 0 || entry_bytes > max_bytes {
		return data
	}
	c.mu.@lock()
	defer {
		c.mu.unlock()
	}
	for i, entry in c.entries {
		if entry.key == key {
			cloned := entry.data.clone()
			if i + 1 < c.entries.len {
				hit := c.entries[i]
				c.entries.delete(i)
				c.entries << hit
			}
			return cloned
		}
	}
	for c.entries.len > 0 && (c.entries.len >= max_entries || c.total_bytes + entry_bytes > max_bytes) {
		ev := c.entries[0]
		c.entries.delete(0)
		if c.total_bytes >= ev.bytes {
			c.total_bytes -= ev.bytes
		} else {
			c.total_bytes = 0
		}
	}
	c.entries << PosEmbedCacheEntry{
		key:   key
		bytes: entry_bytes
		data:  data.clone()
	}
	c.total_bytes += entry_bytes
	return data
}

fn (ve &VisionEncoder) interpolate_pos_embed_cached(name string, vcfg VisionModelConfig, grid_t int, grid_h int, grid_w int) ![]u16 {
	mut cache_key := ''
	if loc := ve.find_loc(name) {
		pinned_on_gpu := cuda.is_cuda_enabled() && ve.pinned_f16_ptr(name) != unsafe { nil }
		if !pinned_on_gpu && loc.shard_path.len > 0 && loc.meta.dtype != contracts.fitq_decoded_dtype
			&& loc.meta.length > 0 && loc.meta.length <= pos_embed_cache_max_bytes {
			if st := os.stat(loc.shard_path) {
				stat_sig := '${loc.shard_path}|${st.dev}|${st.inode}|${st.size}|${st.mtime}|${loc.data_offset}|${loc.meta.offset}|${loc.meta.length}|${loc.meta.dtype}'
				mut content_sha := ''
				if ve.pos_embed_sha != unsafe { nil } {
					mut sc := ve.pos_embed_sha
					content_sha = sc.get_or_compute(name, stat_sig, ve, loc) or { '' }
				} else if raw := ve.manifest.read_bytes(loc) {
					content_sha = sha256.sum(raw).hex()
				}
				if content_sha.len > 0 {
					cache_key = '${ve.model_dir}|${name}|${stat_sig}|${vcfg.num_position_embeddings}|${vcfg.hidden_size}|${content_sha}'
				}
			}
		}
	}
	if cache_key.len == 0 {
		pos_table_f32 := ve.load_tensor_f32_host(name)!
		return fast_pos_embed_interpolate(pos_table_f32, vcfg.num_position_embeddings,
			vcfg.hidden_size, vcfg.spatial_merge_size, grid_t, grid_h, grid_w)
	}
	mut cache := pos_embed_cache_ref()
	if hit_data := cache.get_entry_clone(cache_key) {
		return fast_pos_embed_interpolate(hit_data, vcfg.num_position_embeddings,
			vcfg.hidden_size, vcfg.spatial_merge_size, grid_t, grid_h, grid_w)
	}
	loaded_f32 := ve.load_tensor_f32_host(name)!
	pos_table_f32 := cache.put_entry(cache_key, loaded_f32, pos_embed_cache_max_entries, pos_embed_cache_max_bytes)
	return fast_pos_embed_interpolate(pos_table_f32, vcfg.num_position_embeddings,
		vcfg.hidden_size, vcfg.spatial_merge_size, grid_t, grid_h, grid_w)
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

	pos_emb_f16 := ve.interpolate_pos_embed_cached('${pfx}.pos_embed.weight', vcfg, grid_t, grid_h, grid_w)!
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
// encode_images_gpu is the production multi-image encode entry point: it fetches and
// decodes the URL list, serves MultimodalCache hits in order, and runs the packed batched
// vision tower encode for all cache misses.
pub fn (mut ve VisionEncoder) encode_images_gpu(urls []string) ![]EncodedImageTokens {
	if urls.len == 0 {
		return error('VisionEncoder.encode_images_gpu requires at least one image url')
	}
	if urls.len == 1 {
		return [ve.encode_image_gpu(urls[0])!]
	}
	if !cuda.is_cuda_enabled() {
		return error('VisionEncoder.encode_images_gpu requires CUDA build')
	}
	if !ve.vidx.has_vision() {
		return error('model has no vision tower tensors')
	}
	mut resolved := []?EncodedImageTokens{len: urls.len}
	mut hashes := []u64{len: urls.len}
	mut shas := []string{len: urls.len}
	mut missing_imgs := []DecodedImage{cap: urls.len}
	mut missing_hashes := []u64{cap: urls.len}
	mut missing_idx := []int{cap: urls.len}
	for i, url in urls {
		if sha_hex := parse_content_sha256_ref(url) {
			if cached := ve.cache.get_embeds_by_sha256(sha_hex) {
				if cached.img_hash == 0 || !ve.encoder_cache.ensure_image_tokens_resident(cached) {
					return error('es-sha256:${sha_hex} cached tokens cannot be pinned in VisionEncoderCache')
				}
				resolved[i] = cached
				continue
			}
			return error('es-sha256:${sha_hex} not found in multimodal cache (cache miss; resend full image)')
		}
		if url.trim_space().to_lower().starts_with('es-sha256:') {
			return error('malformed es-sha256 image reference: expected 64 hex characters')
		}
		mime, raw := fetch_image_bytes(url)!
		img_hash, _ := vision_embed_cache_key_for_vcfg(raw, ve.vcfg, ve.vcfg.max_pixels)
		sha_hex := compute_image_sha256_hex(raw)
		hashes[i] = img_hash
		shas[i] = sha_hex
		if cached := ve.cache.get_embeds(img_hash) {
			if cached.img_hash != img_hash {
				return error('multimodal cache token identity mismatch for image ${img_hash:x}')
			}
			if !ve.encoder_cache.ensure_image_tokens_resident(cached) {
				return error('multimodal cached tokens cannot be pinned in VisionEncoderCache for image ${img_hash:x}')
			}
			ve.cache.register_sha256(sha_hex, img_hash)
			resolved[i] = cached
			continue
		}
		img := decode_image_bytes_with_stream(mime, raw, 0, 0, unsafe { nil })!
		missing_idx << i
		missing_imgs << img
		missing_hashes << img_hash
	}
	if missing_imgs.len > 0 {
		precision := if ve.vcfg.is_pixtral {
			VitComputePrecision.bf16
		} else {
			VitComputePrecision.fp16
		}
		encoded := ve.encode_images_packed_gpu_with_hashes(missing_imgs, precision, missing_hashes)!
		if encoded.len != missing_imgs.len {
			return error('encode_images_gpu: packed encode returned ${encoded.len} results for ${missing_imgs.len} images')
		}
		for j, tok in encoded {
			idx := missing_idx[j]
			// Single-image encode_image_gpu identifies tokens by fnv1a(raw-file-bytes); the
			// multi-image path must expose the exact same identity so cache lookups and
			// pin_rows_for_image(entry.img_hash) resolve identically for the same image.
			if tok.img_hash != hashes[idx] {
				return error('encode_images_gpu: packed encode returned img_hash ${tok.img_hash} != content hash ${hashes[idx]}')
			}
			resolved[idx] = tok
			if !ve.cache.insert_embeds_with_sha256(hashes[idx], shas[idx], tok) {
				return error('multimodal embedding cache rejected packed tokens for image ${hashes[idx]:x}')
			}
		}
	}
	mut out := []EncodedImageTokens{cap: urls.len}
	for item in resolved {
		tok := item or { return error('encode_images_gpu: missing encoded image result') }
		out << tok
	}
	return out
}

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
	mut slice_keys := []string{len: layout.slices.len}
	mut cached_results := []?EncodedImageTokens{len: layout.slices.len}
	mut all_hits := true
	prec_name := match precision {
		.fp16 { 'fp16' }
		.bf16 { 'bf16' }
		.fp8_e4m3 { 'fp8_e4m3' }
	}
	packed_identity := vision_cache_identity_digest(ve.model_dir, prec_name, ve.vcfg)
	for i, sl in layout.slices {
		p_start := sl.patch_offset * layout.patch_dim
		p_end := (sl.patch_offset + sl.patch_len) * layout.patch_dim
		key := vision_image_content_key(packed_identity, sl.grid_h, sl.grid_w, layout.packed_patches_f16[p_start..p_end], ve.vcfg)
		slice_keys[i] = key
		if hit := ve.encoder_cache.get(key) {
			if !ve.encoder_cache.register_image_alias(sl.img_hash, key) {
				return error('VisionEncoderCache packed alias registration failed for slice ${i}')
			}
			cached_results[i] = if hit.img_hash == sl.img_hash {
				hit
			} else {
				encoded_image_tokens_with_hash(hit, sl.img_hash)
			}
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
		if !ve.encoder_cache.put(slice_keys[i], tok) {
			return error('VisionEncoderCache packed put failed for slice ${i}')
		}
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

// encode_images_packed_gpu_with_hashes runs the core packed encoder and rewrites
// each token's caller-visible identity to the raw-file content hash, registering the
// raw identity as an additional alias of the exact content-key entry (never touching
// sibling entries that share decoded pixels).
fn (mut ve VisionEncoder) encode_images_packed_gpu_with_hashes(imgs []DecodedImage, precision VitComputePrecision, img_hashes []u64) ![]EncodedImageTokens {
	encoded := ve.encode_images_packed_gpu(imgs, precision)!
	if img_hashes.len == 0 {
		return encoded
	}
	if img_hashes.len != encoded.len {
		return error('encode_images_packed_gpu: hash batch len ${img_hashes.len} does not match image count ${encoded.len}')
	}
	layout := build_vit_packed_layout(imgs, ve.vcfg, precision)!
	if layout.slices.len != encoded.len {
		return error('encode_images_packed_gpu: layout slice count ${layout.slices.len} does not match image count ${encoded.len}')
	}
	prec_name := match precision {
		.fp16 { 'fp16' }
		.bf16 { 'bf16' }
		.fp8_e4m3 { 'fp8_e4m3' }
	}
	packed_identity := vision_cache_identity_digest(ve.model_dir, prec_name, ve.vcfg)
	mut out := []EncodedImageTokens{cap: encoded.len}
	for i, tok in encoded {
		new_hash := img_hashes[i]
		if new_hash == 0 {
			return error('encode_images_packed_gpu: zero content hash for image ${i}')
		}
		sl := layout.slices[i]
		p_start := sl.patch_offset * layout.patch_dim
		p_end := (sl.patch_offset + sl.patch_len) * layout.patch_dim
		key := vision_image_content_key(packed_identity, sl.grid_h, sl.grid_w, layout.packed_patches_f16[p_start..p_end], ve.vcfg)
		if !ve.encoder_cache.register_image_alias(new_hash, key) {
			return error('encode_images_packed_gpu: failed to register raw identity ${new_hash:x} for content key')
		}
		if tok.img_hash == new_hash {
			out << tok
			continue
		}
		rewritten := EncodedImageTokens{
			embeds_f16:         tok.embeds_f16
			num_tokens:         tok.num_tokens
			hidden_size:        tok.hidden_size
			grid_t:             tok.grid_t
			grid_h:             tok.grid_h
			grid_w:             tok.grid_w
			img_hash:           new_hash
			embeddings:         tok.embeddings
			deepstack_layers:   tok.deepstack_layers
			deepstack_features: tok.deepstack_features
		}
		out << rewritten
	}
	return out
}
