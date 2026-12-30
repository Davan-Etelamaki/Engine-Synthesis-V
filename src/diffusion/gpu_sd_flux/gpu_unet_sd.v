module gpu_sd_flux

import cuda
import math
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_weights
import diffusion.guidance

// GpuClassicControlNet binds a device-resident Classic ControlNet weight bundle
// and its hint-encoder conv strides to a named ControlNet unit.
pub struct GpuClassicControlNet {
pub:
	name         string
	hint_strides []int
	weights      &gpu_weights.GpuModelWeights = unsafe { nil }
	loras_by_key map[string][]gpu_weights.GpuLoraAdapter
}

// GpuUnetCrossKvCache caches static UNet cross-attention (attn2.to_k / attn2.to_v)
// projections for a single request's d_context tensor across denoising steps.
// Strictly per-request: always release via free() (defer) before request exit.
@[heap]
pub struct GpuUnetCrossKvCache {
pub mut:
	weights_ptr       voidptr
	weights_epoch     u64
	fwd_weights_ptr   voidptr
	fwd_weights_epoch u64
	ctx_ptr           voidptr
	ctx_len           int
	ctx_hash          u64
	fwd_ctx_hash      u64
	lora_epoch        u64
	stream            cuda.Stream
	k_by_key          map[string]voidptr
	v_by_key          map[string]voidptr
	arena             gpu_weights.GpuBufScope
	hits              u64
	misses            u64
}

// free releases all device-resident cross-attention K/V projections owned by c.
// Safe to call repeatedly (idempotent).
pub fn (mut c GpuUnetCrossKvCache) free() {
	if c.stream != unsafe { nil } {
		core.sync_stream_log(c.stream, 'GpuUnetCrossKvCache.free')
	}
	c.arena.free_all()
	c.k_by_key.clear()
	c.v_by_key.clear()
	c.weights_ptr = unsafe { nil }
	c.weights_epoch = 0
	c.fwd_weights_ptr = unsafe { nil }
	c.fwd_weights_epoch = 0
	c.ctx_ptr = unsafe { nil }
	c.ctx_len = 0
	c.ctx_hash = 0
	c.fwd_ctx_hash = 0
	c.lora_epoch = 0
	c.stream = unsafe { nil }
	c.hits = 0
	c.misses = 0
}

// GpuSdUnetForwardParams collects device-resident inputs, optional LoRAs, and
// optional Classic Multi-ControlNet units for a full-graph SDXL/SD1.5 UNet pass.
pub struct GpuSdUnetForwardParams {
pub:
	d_latent         voidptr
	width            int
	height           int
	sigma            f32
	d_context        voidptr
	ctx_len          int
	d_pooled         voidptr
	micro_cond       cpu_arch.SdxlMicroCond
	d_out_eps        voidptr
	step_frac        f32
	loras_by_key     map[string][]gpu_weights.GpuLoraAdapter
	control_units    []core.ControlNetUnit
	control_hints    []voidptr
	hint_h           int
	hint_w           int
	controlnets      []GpuClassicControlNet
	cross_kv         &GpuUnetCrossKvCache = unsafe { nil }
	d_nonfinite      &int                 = unsafe { nil }
	pag_perturb_mid  bool
	spectral_balance core.SpectralBalanceConfig
	tome_ratio       f32
}

// GpuControlNetSdResult holds device-resident zero-conv down and mid residual
// tensors produced by gpu_controlnet_sd_forward (owned by the caller's GpuBufScope).
pub struct GpuControlNetSdResult {
pub:
	down_res []voidptr
	down_ch  []int
	down_h   []int
	down_w   []int
	mid_res  voidptr = unsafe { nil }
	mid_ch   int
	mid_h    int
	mid_w    int
}

fn ldm_split_param_suffix(key string) (string, string) {
	for sfx in ['.trellis', '.suh', '.svh', '.mcg', '.mul1', '.weight', '.bias'] {
		if key.ends_with(sfx) {
			return key[..key.len - sfx.len], sfx
		}
	}
	return key, ''
}

pub fn is_ldm_non_model_buffer(key string) bool {
	if key in [
		'alphas_cumprod',
		'alphas_cumprod_prev',
		'betas',
		'log_one_minus_alphas_cumprod',
		'posterior_log_variance_clipped',
		'posterior_mean_coef1',
		'posterior_mean_coef2',
		'posterior_variance',
		'sqrt_alphas_cumprod',
		'sqrt_one_minus_alphas_cumprod',
		'sqrt_recip_alphas_cumprod',
		'sqrt_recipm1_alphas_cumprod',
	] {
		return true
	}
	return key.ends_with('.embeddings.position_ids') || key.ends_with('.logit_scale')
}

fn map_ldm_resnet_subkey(sub string) string {
	if sub.starts_with('in_layers.0') {
		return 'norm1' + sub['in_layers.0'.len..]
	}
	if sub.starts_with('in_layers.2') {
		return 'conv1' + sub['in_layers.2'.len..]
	}
	if sub.starts_with('emb_layers.1') {
		return 'time_proj' + sub['emb_layers.1'.len..]
	}
	if sub.starts_with('out_layers.0') {
		return 'norm2' + sub['out_layers.0'.len..]
	}
	if sub.starts_with('out_layers.3') {
		return 'conv2' + sub['out_layers.3'.len..]
	}
	if sub.starts_with('skip_connection') {
		return 'conv_shortcut' + sub['skip_connection'.len..]
	}
	return sub
}

fn map_ldm_transformer_subkey(sub string) string {
	mut s := sub
	s = s.replace('.ff.net.0.proj', '.ff.net.0')
	s = s.replace('.attn1.to_out.0', '.attn1.to_out')
	s = s.replace('.attn2.to_out.0', '.attn2.to_out')
	return s
}

fn map_ldm_vae_subkey(rel string) string {
	mut r := rel
	if r.starts_with('encoder.down.') {
		rest := r['encoder.down.'.len..]
		dot := rest.index_u8(`.`)
		if dot > 0 {
			idx := rest[..dot]
			tail := rest[dot + 1..]
			if tail.starts_with('block.') {
				t2 := tail['block.'.len..].replace('nin_shortcut', 'conv_shortcut')
				return 'encoder.down_blocks.${idx}.resnets.${t2}'
			}
			if tail.starts_with('downsample.conv') {
				return 'encoder.down_blocks.${idx}.downsamplers.0.conv' + tail['downsample.conv'.len..]
			}
		}
	}
	if r.starts_with('decoder.up.') {
		rest := r['decoder.up.'.len..]
		dot := rest.index_u8(`.`)
		if dot > 0 {
			ldm_idx := rest[..dot].int()
			rev_idx := 3 - ldm_idx
			if rev_idx >= 0 && rev_idx <= 3 {
				tail := rest[dot + 1..]
				if tail.starts_with('block.') {
					t2 := tail['block.'.len..].replace('nin_shortcut', 'conv_shortcut')
					return 'decoder.up_blocks.${rev_idx}.resnets.${t2}'
				}
				if tail.starts_with('upsample.conv') {
					return 'decoder.up_blocks.${rev_idx}.upsamplers.0.conv' + tail['upsample.conv'.len..]
				}
			}
		}
	}
	for side in ['encoder', 'decoder'] {
		mp := '${side}.mid.'
		if r.starts_with(mp) {
			tail := r[mp.len..]
			if tail.starts_with('block_1.') {
				return '${side}.mid_block.resnets.0.' + tail['block_1.'.len..]
			}
			if tail.starts_with('block_2.') {
				return '${side}.mid_block.resnets.1.' + tail['block_2.'.len..]
			}
			if tail.starts_with('attn_1.') {
				at := tail['attn_1.'.len..]
				if at.starts_with('norm.') {
					return '${side}.mid_block.attentions.0.group_norm.' + at['norm.'.len..]
				}
				if at.starts_with('q.') {
					return '${side}.mid_block.attentions.0.to_q.' + at['q.'.len..]
				}
				if at.starts_with('k.') {
					return '${side}.mid_block.attentions.0.to_k.' + at['k.'.len..]
				}
				if at.starts_with('v.') {
					return '${side}.mid_block.attentions.0.to_v.' + at['v.'.len..]
				}
				if at.starts_with('proj_out.') {
					return '${side}.mid_block.attentions.0.to_out.0.' + at['proj_out.'.len..]
				}
			}
		}
		np := '${side}.norm_out.'
		if r.starts_with(np) {
			return '${side}.conv_norm_out.' + r[np.len..]
		}
	}
	return r
}

fn map_ldm_openclip_g_subkey(rel string) (string, bool) {
	if rel.starts_with('ln_final.') {
		return 'clip_g.text_model.final_layer_norm.' + rel['ln_final.'.len..], true
	}
	if rel == 'token_embedding.weight' {
		return 'clip_g.text_model.embeddings.token_embedding.weight', true
	}
	if rel == 'positional_embedding' {
		return 'clip_g.text_model.embeddings.position_embedding.weight', true
	}
	if rel == 'text_projection' {
		return 'clip_g.text_projection.weight', true
	}
	if rel.starts_with('transformer.resblocks.') {
		rest := rel['transformer.resblocks.'.len..]
		dot := rest.index_u8(`.`)
		if dot > 0 {
			li := rest[..dot]
			tail := rest[dot + 1..]
			pfx := 'clip_g.text_model.encoder.layers.${li}'
			if tail.starts_with('ln_1.') {
				return '${pfx}.layer_norm1.' + tail['ln_1.'.len..], true
			}
			if tail.starts_with('ln_2.') {
				return '${pfx}.layer_norm2.' + tail['ln_2.'.len..], true
			}
			if tail.starts_with('mlp.c_fc.') {
				return '${pfx}.mlp.fc1.' + tail['mlp.c_fc.'.len..], true
			}
			if tail.starts_with('mlp.c_proj.') {
				return '${pfx}.mlp.fc2.' + tail['mlp.c_proj.'.len..], true
			}
			if tail.starts_with('attn.out_proj.') {
				return '${pfx}.self_attn.out_proj.' + tail['attn.out_proj.'.len..], true
			}
			if tail == 'attn.in_proj_weight' || tail == 'attn.in_proj_bias' {
				return '${pfx}.self_attn.${tail['attn.'.len..]}', true
			}
		}
	}
	return rel, false
}

// map_ldm_key_to_canonical translates a single-file LDM/SGM checkpoint tensor key
// (standard dense or EXL3 .trellis/.suh/.svh/.mcg/.mul1) into the canonical
// key expected by gpu_unet_sd, gpu_te_clip_t5, and gpu_vae_kl.
// Returns (mapped_key, true) if recognized, or (raw_key, false) otherwise.
pub fn map_ldm_key_to_canonical(raw_key string, arch core.DiffusionArch) (string, bool) {
	if is_ldm_non_model_buffer(raw_key) {
		return raw_key, true
	}
	if raw_key.starts_with('cond_stage_model.transformer.') {
		return 'clip_l.' + raw_key['cond_stage_model.transformer.'.len..], true
	}
	if raw_key.starts_with('conditioner.embedders.0.transformer.') {
		return 'clip_l.' + raw_key['conditioner.embedders.0.transformer.'.len..], true
	}
	if raw_key.starts_with('conditioner.embedders.1.model.') {
		return map_ldm_openclip_g_subkey(raw_key['conditioner.embedders.1.model.'.len..])
	}
	if raw_key.starts_with('first_stage_model.') {
		return map_ldm_vae_subkey(raw_key['first_stage_model.'.len..]), true
	}
	_ = arch
	rel := if raw_key.starts_with('model.diffusion_model.') {
		raw_key['model.diffusion_model.'.len..]
	} else if raw_key.starts_with('diffusion_model.') {
		raw_key['diffusion_model.'.len..]
	} else {
		return raw_key, false
	}
	base, sfx := ldm_split_param_suffix(rel)
	if base == 'time_embed.0' {
		return 'time_mlp1${sfx}', true
	}
	if base == 'time_embed.2' {
		return 'time_mlp2${sfx}', true
	}
	if base == 'label_emb.0.0' {
		return 'add_linear1${sfx}', true
	}
	if base == 'label_emb.0.2' {
		return 'add_linear2${sfx}', true
	}
	if base == 'out.0' {
		return 'norm_out${sfx}', true
	}
	if base == 'out.2' {
		return 'conv_out${sfx}', true
	}
	if base == 'input_blocks.0.0' {
		return 'conv_in${sfx}', true
	}
	if base.starts_with('input_blocks.') {
		parts := base.split('.')
		if parts.len >= 3 {
			idx := parts[1].int()
			sub_idx := parts[2]
			rest := if parts.len > 3 { parts[3..].join('.') } else { '' }
			if idx > 0 && idx % 3 == 0 && sub_idx == '0' && rest == 'op' {
				return 'down_blocks.${idx / 3 - 1}.downsample${sfx}', true
			}
			lvl := idx / 3
			pos := (idx % 3) - 1
			if lvl >= 0 && pos >= 0 {
				if sub_idx == '0' && rest.len > 0 {
					return 'down_blocks.${lvl}.resnets.${pos}.${map_ldm_resnet_subkey(rest)}${sfx}', true
				}
				if sub_idx == '1' && rest.len > 0 {
					return 'down_blocks.${lvl}.attentions.${pos}.${map_ldm_transformer_subkey(rest)}${sfx}', true
				}
			}
		}
	}
	if base.starts_with('middle_block.') {
		parts := base.split('.')
		if parts.len >= 3 {
			sub_idx := parts[1]
			rest := parts[2..].join('.')
			if sub_idx == '0' {
				return 'mid_block.resnet1.${map_ldm_resnet_subkey(rest)}${sfx}', true
			}
			if sub_idx == '1' {
				return 'mid_block.attentions.0.${map_ldm_transformer_subkey(rest)}${sfx}', true
			}
			if sub_idx == '2' {
				return 'mid_block.resnet2.${map_ldm_resnet_subkey(rest)}${sfx}', true
			}
		}
	}
	if base.starts_with('output_blocks.') {
		parts := base.split('.')
		if parts.len >= 3 {
			idx := parts[1].int()
			sub_idx := parts[2]
			rest := if parts.len > 3 { parts[3..].join('.') } else { '' }
			lvl := idx / 3
			pos := idx % 3
			if sub_idx == '0' && rest.len > 0 {
				return 'up_blocks.${lvl}.resnets.${pos}.${map_ldm_resnet_subkey(rest)}${sfx}', true
			}
			if sub_idx == '1' {
				if rest == 'conv' {
					return 'up_blocks.${lvl}.upsample${sfx}', true
				}
				if rest.len > 0 {
					return 'up_blocks.${lvl}.attentions.${pos}.${map_ldm_transformer_subkey(rest)}${sfx}', true
				}
			}
			if sub_idx == '2' && rest == 'conv' {
				return 'up_blocks.${lvl}.upsample${sfx}', true
			}
		}
	}
	return raw_key, false
}

fn split_openclip_in_proj_buf(mut w gpu_weights.GpuModelWeights, key string, buf gpu_weights.GpuTensorBuf, stream cuda.Stream) ! {
	if buf.bytes == 0 || buf.bytes % 3 != 0 || buf.shape.len == 0 || buf.shape[0] % 3 != 0 {
		return error('split_openclip_in_proj_buf: invalid packed QKV shape ${buf.shape} for ${key}')
	}
	is_weight := key.ends_with('.in_proj_weight')
	sfx := if is_weight { 'weight' } else { 'bias' }
	base := if is_weight {
		key[..key.len - 'in_proj_weight'.len]
	} else {
		key[..key.len - 'in_proj_bias'.len]
	}
	part_bytes := buf.bytes / 3
	mut part_shape := buf.shape.clone()
	part_shape[0] = buf.shape[0] / 3
	names := ['${base}q_proj.${sfx}', '${base}k_proj.${sfx}', '${base}v_proj.${sfx}']
	mut allocated := []voidptr{cap: 3}
	mut launched := false
	for i, name in names {
		dst := cuda.malloc_device(part_bytes) or {
			if launched {
				core.sync_stream_log(stream, 'split_openclip_in_proj_buf.alloc_err')
			}
			for p in allocated {
				cuda.free_device(p)
			}
			return err
		}
		allocated << dst
		src := unsafe { voidptr(u64(buf.dev_ptr) + u64(i) * part_bytes) }
		rc := cuda.memcpy_async(dst, src, part_bytes, cuda.cuda_memcpy_device_to_device, stream)
		if rc != 0 {
			if launched {
				core.sync_stream_log(stream, 'split_openclip_in_proj_buf.copy_err')
			}
			for p in allocated {
				cuda.free_device(p)
			}
			return error('split_openclip_in_proj_buf: D2D split failed for ${name} rc=${rc}')
		}
		launched = true
	}
	d2_check_rc(cuda.stream_synchronize(stream), 'split_openclip_in_proj_buf.sync') or {
		for p in allocated {
			cuda.free_device(p)
		}
		return err
	}
	for i, name in names {
		if name in w.dense_tensors {
			cuda.free_device(allocated[i])
			continue
		}
		w.dense_tensors[name] = gpu_weights.GpuTensorBuf{
			name:    name
			dev_ptr: allocated[i]
			bytes:   part_bytes
			dtype:   buf.dtype
			shape:   part_shape.clone()
		}
	}
	core.sync_stream_log(stream, 'split_openclip_in_proj_buf.free_src')
	cuda.free_device(buf.dev_ptr)
}

fn transpose_2d_tensor_buf(buf gpu_weights.GpuTensorBuf, new_name string, stream cuda.Stream) !gpu_weights.GpuTensorBuf {
	if buf.shape.len != 2 {
		return error('transpose_2d_tensor_buf: expected rank-2 tensor for ${new_name}, got ${buf.shape}')
	}
	rows := int(buf.shape[0])
	cols := int(buf.shape[1])
	if rows <= 0 || cols <= 0 {
		return error('transpose_2d_tensor_buf: non-positive shape ${buf.shape} for ${new_name}')
	}
	dt := buf.dtype.trim_space().to_upper()
	elem_sz := match dt {
		'BF16', 'BFLOAT16', 'F16', 'FP16', 'FLOAT16' { u64(2) }
		'F32', 'FP32', 'FLOAT32' { u64(4) }
		else {
			return error('transpose_2d_tensor_buf: unsupported dtype ${buf.dtype} for ${new_name}')
		}
	}
	elems := core.checked_mul_u64(u64(rows), u64(cols))!
	total_bytes := core.checked_mul_u64(elems, elem_sz)!
	if buf.bytes < total_bytes {
		return error('transpose_2d_tensor_buf: buffer too small for ${new_name} (${buf.bytes} < ${total_bytes})')
	}
	d_new := cuda.malloc_device(total_bytes)!
	if dt == 'BF16' || dt == 'BFLOAT16' {
		rc_t := cuda.diff_transpose_2d_bf16(buf.dev_ptr, d_new, i32(rows), i32(cols), stream)
		if rc_t != 0 {
			cuda.free_device(d_new)
			return error('transpose_2d_tensor_buf: GPU transpose failed for ${new_name} rc=${rc_t}')
		}
		d2_check_rc(cuda.stream_synchronize(stream), 'transpose_2d.sync_gpu') or {
			cuda.free_device(d_new)
			return err
		}
		cuda.free_device(buf.dev_ptr)
		return gpu_weights.GpuTensorBuf{
			name:    new_name
			dev_ptr: d_new
			bytes:   total_bytes
			dtype:   buf.dtype
			shape:   [buf.shape[1], buf.shape[0]]
		}
	}
	d2_check_rc(cuda.stream_synchronize(stream), 'transpose_2d.sync_before_d2h') or {
		cuda.free_device(d_new)
		return err
	}
	mut src_host := []u8{len: int(total_bytes)}
	d2_check_rc(cuda.memcpy_sync(src_host.data, buf.dev_ptr, total_bytes,
		cuda.cuda_memcpy_device_to_host), 'transpose_2d.d2h') or {
		cuda.free_device(d_new)
		return err
	}
	mut dst_host := []u8{len: int(total_bytes)}
	es := int(elem_sz)
	for r in 0 .. rows {
		for c in 0 .. cols {
			src_off := (r * cols + c) * es
			dst_off := (c * rows + r) * es
			for b in 0 .. es {
				dst_host[dst_off + b] = src_host[src_off + b]
			}
		}
	}
	rc_h2d := cuda.memcpy_async(d_new, dst_host.data, total_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_h2d != 0 {
		cuda.free_device(d_new)
		return error('transpose_2d_tensor_buf: H2D failed for ${new_name} rc=${rc_h2d}')
	}
	d2_check_rc(cuda.stream_synchronize(stream), 'transpose_2d.sync_after_h2d') or {
		cuda.free_device(d_new)
		return err
	}
	cuda.free_device(buf.dev_ptr)
	return gpu_weights.GpuTensorBuf{
		name:    new_name
		dev_ptr: d_new
		bytes:   total_bytes
		dtype:   buf.dtype
		shape:   [buf.shape[1], buf.shape[0]]
	}
}

// canonicalize_ldm_gpu_weights renames single-file LDM/SGM dense and EXL3 entries
// in-place (preserving 1-to-1 device pointer ownership), transposes OpenCLIP-G
// text_projection [in,out] -> [out,in] for diff_linear_bf16, and splits packed
// in_proj_weight / in_proj_bias tensors into q_proj / k_proj / v_proj.
pub fn canonicalize_ldm_gpu_weights(mut w gpu_weights.GpuModelWeights, arch core.DiffusionArch, stream cuda.Stream) !int {
	mut mapped_count := 0
	mut old_exl3_keys := w.exl3_layers.keys()
	old_exl3_keys.sort()
	for k in old_exl3_keys {
		nk, ok := map_ldm_key_to_canonical(k, arch)
		if ok && nk != k {
			if nk in w.exl3_layers {
				return error('canonicalize_ldm_gpu_weights: duplicate canonical exl3 key ${nk} (from ${k})')
			}
			layer := w.exl3_layers[k] or { continue }
			w.exl3_layers.delete(k)
			w.exl3_layers[nk] = gpu_weights.GpuExl3Layer{
				name:         nk
				trellis:      layer.trellis
				suh:          layer.suh
				svh:          layer.svh
				in_features:  layer.in_features
				out_features: layer.out_features
				bits:         layer.bits
				codebook_id:  layer.codebook_id
				total_bytes:  layer.total_bytes
			}
			mapped_count++
		}
	}
	mut old_dense_keys := w.dense_tensors.keys()
	old_dense_keys.sort()
	mut to_split := map[string]gpu_weights.GpuTensorBuf{}
	for k in old_dense_keys {
		nk, ok := map_ldm_key_to_canonical(k, arch)
		if !ok {
			continue
		}
		if nk.ends_with('.in_proj_weight') || nk.ends_with('.in_proj_bias') {
			if nk in to_split {
				for _, sbuf in to_split {
					cuda.free_device(sbuf.dev_ptr)
				}
				return error('canonicalize_ldm_gpu_weights: duplicate canonical dense key ${nk} (from ${k})')
			}
			buf := w.dense_tensors[k] or { continue }
			w.dense_tensors.delete(k)
			to_split[nk] = buf
			mapped_count++
			continue
		}
		if nk != k {
			if nk in w.dense_tensors {
				for _, sbuf in to_split {
					cuda.free_device(sbuf.dev_ptr)
				}
				return error('canonicalize_ldm_gpu_weights: duplicate canonical dense key ${nk} (from ${k})')
			}
			buf := w.dense_tensors[k] or { continue }
			w.dense_tensors.delete(k)
			if k == 'conditioner.embedders.1.model.text_projection' && buf.shape.len == 2 {
				tbuf := transpose_2d_tensor_buf(buf, nk, stream) or {
					cuda.free_device(buf.dev_ptr)
					for _, sbuf in to_split {
						cuda.free_device(sbuf.dev_ptr)
					}
					return err
				}
				w.dense_tensors[nk] = tbuf
			} else {
				w.dense_tensors[nk] = gpu_weights.GpuTensorBuf{
					name:    nk
					dev_ptr: buf.dev_ptr
					bytes:   buf.bytes
					dtype:   buf.dtype
					shape:   buf.shape
				}
			}
			mapped_count++
		}
	}
	mut split_keys := to_split.keys()
	split_keys.sort()
	for si, sk in split_keys {
		sbuf := to_split[sk] or { continue }
		split_openclip_in_proj_buf(mut w, sk, sbuf, stream) or {
			for sj := si; sj < split_keys.len; sj++ {
				if rem := to_split[split_keys[sj]] {
					cuda.free_device(rem.dev_ptr)
				}
			}
			return err
		}
	}
	return mapped_count
}

fn unet_loras_for(loras_by_key map[string][]gpu_weights.GpuLoraAdapter, key string) []gpu_weights.GpuLoraAdapter {
	return loras_by_key[key] or { []gpu_weights.GpuLoraAdapter{} }
}

fn unet_conv2d_dims(h_in int, w_in int, kh int, kw int, stride_h int, stride_w int, pad_h int, pad_w int) !(int, int) {
	h_out := (h_in + 2 * pad_h - kh) / stride_h + 1
	w_out := (w_in + 2 * pad_w - kw) / stride_w + 1
	if h_out <= 0 || w_out <= 0 {
		return error('unet_conv2d_dims: non-positive output dims ${h_out}x${w_out}')
	}
	return h_out, w_out
}

pub fn unet_conv2d_bf16(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, key string, d_x voidptr, h_in int, w_in int, stride_h int, stride_w int, pad_h int, pad_w int, d_extra_bias voidptr, stream cuda.Stream) !(voidptr, int, int, int) {
	w_key := if '${key}.weight' in w.dense_tensors { '${key}.weight' } else { key }
	b_key := '${key}.bias'
	buf := w.dense_tensors[w_key] or {
		return error('gpu_unet_sd: missing conv weight ${w_key}')
	}
	if buf.shape.len != 4 && buf.shape.len != 2 {
		return error('gpu_unet_sd: conv weight ${w_key} must have rank 4 or 2, got ${buf.shape.len}')
	}
	out_ch := int(buf.shape[0])
	in_ch := int(buf.shape[1])
	kh := if buf.shape.len == 4 { int(buf.shape[2]) } else { 1 }
	kw := if buf.shape.len == 4 { int(buf.shape[3]) } else { 1 }
	h_out, w_out := unet_conv2d_dims(h_in, w_in, kh, kw, stride_h, stride_w, pad_h, pad_w)!
	d_w := d2_require_bf16_ptr(mut w, mut scope, w_key, i64(out_ch) * i64(in_ch) * i64(kh) * i64(kw),
		stream)!
	mut d_b := d2_optional_bf16_ptr(mut w, mut scope, b_key, i64(out_ch), stream)!
	if d_extra_bias != unsafe { nil } {
		d_comb := scope.alloc(u64(out_ch) * 2)!
		if d_b != unsafe { nil } {
			d2_check_rc(cuda.diff_add_bias_bf16(d_b, d_extra_bias, d_comb, 1, out_ch, 0, 1.0,
				stream), 'unet.conv.bias_add(${key})')!
		} else {
			d2_check_rc(cuda.memcpy_async(d_comb, d_extra_bias, u64(out_ch) * 2,
				cuda.cuda_memcpy_device_to_device, stream), 'unet.conv.bias_copy(${key})')!
		}
		d_b = d_comb
	}
	d_out := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(out_ch), u64(h_out))!,
		core.checked_mul_u64(u64(w_out), 2)!)!)!
	gpu_weights.conv2d_bf16(d_x, d_w, d_b, d_out, 1, in_ch, h_in, w_in, out_ch, kh, kw, stride_h,
		stride_w, pad_h, pad_w, stream)!
	return d_out, out_ch, h_out, w_out
}

fn unet_groupnorm_gpu(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, prefix string, d_x voidptr, ch int, hw int, num_groups int, eps f32, with_silu bool, stream cuda.Stream) !voidptr {
	d_g := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.gamma', '${prefix}.weight'],
		i64(ch), stream)!
	d_b := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.beta', '${prefix}.bias'], i64(ch),
		stream)!
	d_out := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(ch), u64(hw))!, 2)!)!
	gpu_weights.groupnorm_silu_bf16(d_x, d_g, d_b, d_out, 1, ch, hw, num_groups, eps, with_silu, stream)!
	return d_out
}

fn unet_layernorm_gpu(mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, prefix string, d_x voidptr, rows int, dim int, eps f32, stream cuda.Stream) !voidptr {
	d_g := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.gamma', '${prefix}.weight'],
		i64(dim), stream)!
	d_b := d2_require_bf16_ptr_any(mut w, mut scope, ['${prefix}.beta', '${prefix}.bias'], i64(dim),
		stream)!
	d_out := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(rows), u64(dim))!, 2)!)!
	d2_check_rc(cuda.diff_layernorm_bf16(d_x, d_g, d_b, d_out, rows, dim, eps, stream),
		'unet.layernorm(${prefix})')!
	return d_out
}

// unet_resnet_gpu executes one 2D ResNet block with GroupNorm+SiLU, 3x3 convs, fused
// time_emb_proj bias injection into conv1, and optional 1x1 shortcut projection.
fn unet_resnet_gpu(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, prefix string, d_x voidptr, in_ch int, out_ch int, h_in int, w_in int, d_t_silu voidptr, stream cuda.Stream) !voidptr {
	hw := h_in * w_in
	d_n1 := unet_groupnorm_gpu(mut w, mut scope, '${prefix}.norm1', d_x, in_ch, hw, cfg.num_groups,
		cfg.norm_eps, true, stream)!

	// Project timestep embedding and fuse directly into conv1 bias (mathematically identical
	// to adding t_proj[c] across every spatial pixel [c, p] after conv1).
	d_t_proj := scope.alloc(u64(out_ch) * 2)!
	d2_linear_bf16(mut w, mut scope, '${prefix}.time_proj', d_t_silu, d_t_proj, 1,
		cfg.time_embed_dim, out_ch, []gpu_weights.GpuLoraAdapter{}, stream)!
	d_h1, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.conv1', d_n1, h_in, w_in,
		1, 1, 1, 1, d_t_proj, stream)!

	d_n2 := unet_groupnorm_gpu(mut w, mut scope, '${prefix}.norm2', d_h1, out_ch, hw,
		cfg.num_groups, cfg.norm_eps, true, stream)!
	d_h2, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.conv2', d_n2, h_in, w_in,
		1, 1, 1, 1, unsafe { nil }, stream)!

	d_sc := if in_ch != out_ch || '${prefix}.conv_shortcut.weight' in w.dense_tensors {
		sc, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.conv_shortcut', d_x, h_in,
			w_in, 1, 1, 0, 0, unsafe { nil }, stream)!
		sc
	} else {
		d_x
	}
	d_out := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(out_ch), u64(hw))!, 2)!)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_h2, d_sc, d_out, out_ch, hw, 0, 1.0, stream),
		'unet.resnet.add(${prefix})')!
	return d_out
}

fn unet_lora_epoch(loras_by_key map[string][]gpu_weights.GpuLoraAdapter) u64 {
	mut keys := loras_by_key.keys()
	keys.sort()
	mut h := u64(14695981039346656037)
	for k in keys {
		list := loras_by_key[k] or { continue }
		for b in k.bytes() {
			h = (h ^ u64(b)) * u64(1099511628211)
		}
		h = (h ^ u64(0xff)) * u64(1099511628211)
		for ad in list {
			if ad.scale == 0.0 {
				continue
			}
			h = (h ^ u64(ad.a_mat)) * u64(1099511628211)
			h = (h ^ u64(ad.b_mat)) * u64(1099511628211)
			h = (h ^ u64(ad.in_dim)) * u64(1099511628211)
			h = (h ^ u64(ad.out_dim)) * u64(1099511628211)
			h = (h ^ u64(ad.rank)) * u64(1099511628211)
			h = (h ^ u64(math.f32_bits(ad.scale))) * u64(1099511628211)
		}
		h = (h ^ u64(0xfe)) * u64(1099511628211)
	}
	return h
}

fn unet_ctx_sample_hash(ptr voidptr, bytes u64, stream cuda.Stream) !u64 {
	if ptr == unsafe { nil } || bytes == 0 {
		return error('gpu_unet_sd: cannot hash nil or empty context buffer')
	}
	if bytes > u64(64 * 1024 * 1024) {
		return error('gpu_unet_sd: context buffer too large to hash (${bytes} bytes)')
	}
	if stream != unsafe { nil } {
		d2_check_rc(cuda.stream_synchronize(stream), 'unet.ctx_hash.sync')!
	}
	mut host := []u8{len: int(bytes)}
	d2_check_rc(cuda.memcpy_sync(voidptr(host.data), ptr, bytes,
		cuda.cuda_memcpy_device_to_host), 'unet.ctx_hash.d2h')!
	mut h := u64(14695981039346656037)
	h ^= bytes
	h *= u64(1099511628211)
	for b in host {
		h ^= u64(b)
		h *= u64(1099511628211)
	}
	return if h == 0 { u64(1) } else { h }
}

// unet_cross_kv_get_or_project_ns is the single canonical helper for UNet cross-attention
// K/V projection. When cross_kv is non-nil it binds strictly to (weights_ptr, weights_epoch,
// d_context, ctx_len, ctx_hash, lora_epoch) and caches static attn2.to_k / attn2.to_v outputs
// across denoising steps for one request.
fn unet_cross_kv_get_or_project_ns(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, cross_kv &GpuUnetCrossKvCache, kv_ns string, bp string, d_context voidptr, ctx_len int, ch int, loras_by_key map[string][]gpu_weights.GpuLoraAdapter, stream cuda.Stream) !(voidptr, voidptr) {
	cache_key := if kv_ns.len > 0 { '${kv_ns}:${bp}' } else { bp }
	mut use_cache := cross_kv != unsafe { nil }
	req_epoch := unet_lora_epoch(loras_by_key)
	if use_cache {
		mut ck := unsafe { &GpuUnetCrossKvCache(cross_kv) }
		w_ptr := voidptr(&w)
		w_epoch := if ck.fwd_weights_ptr == w_ptr && ck.fwd_weights_epoch != 0 {
			ck.fwd_weights_epoch
		} else {
			unet_weights_epoch(&w)
		}
		ctx_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(ctx_len), u64(cfg.context_dim))!, 2)!
		req_hash := if ck.fwd_ctx_hash != 0 {
			ck.fwd_ctx_hash
		} else {
			unet_ctx_sample_hash(d_context, ctx_bytes, stream)!
		}
		if ck.ctx_ptr == unsafe { nil } {
			if ck.ctx_hash != 0 && ck.ctx_hash != req_hash {
				return error('gpu_unet_sd: cross_kv context content hash mismatch (cached=${ck.ctx_hash} vs req=${req_hash})')
			}
			ck.weights_ptr = w_ptr
			ck.weights_epoch = w_epoch
			ck.ctx_hash = req_hash
			ck.ctx_ptr = d_context
			ck.ctx_len = ctx_len
			ck.lora_epoch = req_epoch
			ck.stream = stream
		} else if ck.weights_ptr != w_ptr || ck.weights_epoch != w_epoch
			|| ck.ctx_ptr != d_context || ck.ctx_len != ctx_len
			|| ck.ctx_hash != req_hash || ck.lora_epoch != req_epoch {
			return error('gpu_unet_sd: cross_kv context/lora/weights mismatch (cached we=${ck.weights_epoch} len=${ck.ctx_len} hash=${ck.ctx_hash} epoch=${ck.lora_epoch} vs req we=${w_epoch} len=${ctx_len} hash=${req_hash} epoch=${req_epoch})')
		}
		if cached_k := ck.k_by_key[cache_key] {
			if cached_v := ck.v_by_key[cache_key] {
				ck.hits++
				return cached_k, cached_v
			}
		}
	}
	kv_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(ctx_len), u64(ch))!, 2)!
	d_k2 := if use_cache {
		mut ck := unsafe { &GpuUnetCrossKvCache(cross_kv) }
		ck.arena.alloc(kv_bytes)!
	} else {
		scope.alloc(kv_bytes)!
	}
	d_v2 := if use_cache {
		mut ck := unsafe { &GpuUnetCrossKvCache(cross_kv) }
		ck.arena.alloc(kv_bytes)!
	} else {
		scope.alloc(kv_bytes)!
	}
	d2_linear_bf16(mut w, mut scope, '${bp}.attn2.to_k', d_context, d_k2, ctx_len,
		cfg.context_dim, ch, unet_loras_for(loras_by_key, '${bp}.attn2.to_k'), stream)!
	d2_linear_bf16(mut w, mut scope, '${bp}.attn2.to_v', d_context, d_v2, ctx_len,
		cfg.context_dim, ch, unet_loras_for(loras_by_key, '${bp}.attn2.to_v'), stream)!
	if use_cache {
		mut ck := unsafe { &GpuUnetCrossKvCache(cross_kv) }
		ck.k_by_key[cache_key] = d_k2
		ck.v_by_key[cache_key] = d_v2
		ck.misses++
	}
	return d_k2, d_v2
}

// unet_spatial_transformer_gpu executes GroupNorm, 1x1 proj_in, depth BasicTransformerBlocks
// (self-attn, cross-attn vs CLIP/CLIP-G, GEGLU FF), and 1x1 proj_out + residual on GPU.
fn unet_spatial_transformer_gpu(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, prefix string, d_x voidptr, ch int, h_in int, w_in int, d_context voidptr, ctx_len int, depth int, loras_by_key map[string][]gpu_weights.GpuLoraAdapter, cross_kv &GpuUnetCrossKvCache, pag_perturb bool, tome_ratio f32, stream cuda.Stream) !voidptr {
	return unet_spatial_transformer_gpu_ns(cfg, mut w, mut scope, '', prefix, d_x, ch, h_in, w_in,
		d_context, ctx_len, depth, loras_by_key, cross_kv, pag_perturb, tome_ratio, stream)
}

fn unet_spatial_transformer_gpu_ns(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, kv_ns string, prefix string, d_x voidptr, ch int, h_in int, w_in int, d_context voidptr, ctx_len int, depth int, loras_by_key map[string][]gpu_weights.GpuLoraAdapter, cross_kv &GpuUnetCrossKvCache, pag_perturb bool, tome_ratio f32, stream cuda.Stream) !voidptr {
	hw := h_in * w_in
	num_heads, head_dim := cfg.resolve_attn_heads_and_dim(ch)!
	sm_scale := f32(1.0 / math.sqrt(f64(head_dim)))

	d_norm := unet_groupnorm_gpu(mut w, mut scope, '${prefix}.norm', d_x, ch, hw, cfg.num_groups,
		cfg.norm_eps, false, stream)!
	d_pin, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.proj_in', d_norm, h_in, w_in,
		1, 1, 0, 0, unsafe { nil }, stream)!

	// NCHW [ch, hw] -> [hw, ch] on device.
	d_seq := scope.alloc(u64(hw * ch) * 2)!
	d2_transpose_bf16_d2d(d_pin, d_seq, ch, hw, stream)!

	// Query ff.net.0 output dimension dynamically to match checkpoint FF ratio.
	for bi in 0 .. depth {
		blk_mark := scope.save_mark()
		bp := unet_tb_pfx(prefix, bi)
		// Self-attention
		d_n1 := unet_layernorm_gpu(mut w, mut scope, unet_sub_key(bp, 'norm1'), d_seq, hw, ch,
			cfg.norm_eps, stream)!
		mut d_o1 := voidptr(unsafe { nil })
		if tome_ratio > 0.0 && hw >= 2 {
			d_o1 = gpu_unet_apply_tome_self_attn(cfg, mut w, mut scope, bp, d_n1, hw, ch,
				num_heads, head_dim, sm_scale, loras_by_key, pag_perturb && bi == depth / 2,
				tome_ratio, stream)!
		} else {
			d_q1 := scope.alloc(u64(hw * ch) * 2)!
			d_k1 := scope.alloc(u64(hw * ch) * 2)!
			d_v1 := scope.alloc(u64(hw * ch) * 2)!
			d_a1 := scope.alloc(u64(hw * ch) * 2)!
			d_o1_full := scope.alloc(u64(hw * ch) * 2)!
			q1k := unet_sub_key(bp, 'attn1.to_q')
			k1k := unet_sub_key(bp, 'attn1.to_k')
			v1k := unet_sub_key(bp, 'attn1.to_v')
			o1k := unet_sub_key(bp, 'attn1.to_out')
			d2_linear_bf16(mut w, mut scope, q1k, d_n1, d_q1, hw, ch, ch,
				unet_loras_for(loras_by_key, q1k), stream)!
			d2_linear_bf16(mut w, mut scope, k1k, d_n1, d_k1, hw, ch, ch,
				unet_loras_for(loras_by_key, k1k), stream)!
			d2_linear_bf16(mut w, mut scope, v1k, d_n1, d_v1, hw, ch, ch,
				unet_loras_for(loras_by_key, v1k), stream)!
			if pag_perturb && bi == depth / 2 {
				d2_check_rc(cuda.memcpy_async(d_a1, d_v1, u64(hw * ch) * 2,
					cuda.cuda_memcpy_device_to_device, stream), 'unet.attn1.pag_id')!
			} else {
				d2_check_rc(cuda.diff_gqa_sdpa_bf16(d_q1, d_k1, d_v1, d_a1, hw, hw, num_heads,
					num_heads, head_dim, 0, sm_scale, stream), 'unet.attn1.sdpa')!
			}
			d2_linear_bf16(mut w, mut scope, o1k, d_a1, d_o1_full, hw, ch, ch,
				unet_loras_for(loras_by_key, o1k), stream)!
			d_o1 = d_o1_full
		}
		d2_check_rc(cuda.diff_add_bias_bf16(d_seq, d_o1, d_seq, hw, ch, 0, 1.0, stream),
			'unet.attn1.res')!

		// Cross-attention
		d_n2 := unet_layernorm_gpu(mut w, mut scope, unet_sub_key(bp, 'norm2'), d_seq, hw, ch,
			cfg.norm_eps, stream)!
		d_q2 := scope.alloc(u64(hw * ch) * 2)!
		d_a2 := scope.alloc(u64(hw * ch) * 2)!
		d_o2 := scope.alloc(u64(hw * ch) * 2)!
		q2k := unet_sub_key(bp, 'attn2.to_q')
		o2k := unet_sub_key(bp, 'attn2.to_out')
		d2_linear_bf16(mut w, mut scope, q2k, d_n2, d_q2, hw, ch, ch,
			unet_loras_for(loras_by_key, q2k), stream)!
		d_k2, d_v2 := unet_cross_kv_get_or_project_ns(cfg, mut w, mut scope, cross_kv, kv_ns, bp,
			d_context, ctx_len, ch, loras_by_key, stream)!
		d2_check_rc(cuda.diff_gqa_sdpa_bf16(d_q2, d_k2, d_v2, d_a2, hw, ctx_len, num_heads,
			num_heads, head_dim, 0, sm_scale, stream), 'unet.attn2.sdpa')!
		d2_linear_bf16(mut w, mut scope, o2k, d_a2, d_o2, hw, ch, ch,
			unet_loras_for(loras_by_key, o2k), stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_seq, d_o2, d_seq, hw, ch, 0, 1.0, stream),
			'unet.attn2.res')!

		// GEGLU feed-forward: first half is value (up), second half is gate (GELU).
		d_n3 := unet_layernorm_gpu(mut w, mut scope, unet_sub_key(bp, 'norm3'), d_seq, hw, ch,
			cfg.norm_eps, stream)!
		ff1_key := unet_sub_key(bp, 'ff.net.0')
		ff1_out_dim := unet_dense_out_dim(&w, ff1_key, ch * 8)
		if ff1_out_dim <= 0 || ff1_out_dim % 2 != 0 {
			return error('gpu_unet_sd: invalid ff1_out_dim=${ff1_out_dim} at ${ff1_key}')
		}
		ff_dim := ff1_out_dim / 2
		d_vg := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(hw), u64(ff1_out_dim))!, 2)!)!
		d2_linear_bf16(mut w, mut scope, ff1_key, d_n3, d_vg, hw, ch, ff1_out_dim,
			unet_loras_for(loras_by_key, ff1_key), stream)!

		d_act := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(hw), u64(ff_dim))!, 2)!)!
		d2_check_rc(cuda.diff_swiglu_strided_bf16(d_vg, i32(ff1_out_dim), i32(ff_dim), 0, d_act,
			i32(hw), i32(ff_dim), 1, stream), 'unet.geglu.act')!

		d_fo := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(hw), u64(ch))!, 2)!)!
		ff2_key := unet_sub_key(bp, 'ff.net.2')
		d2_linear_bf16(mut w, mut scope, ff2_key, d_act, d_fo, hw, ff_dim, ch,
			unet_loras_for(loras_by_key, ff2_key), stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_seq, d_fo, d_seq, hw, ch, 0, 1.0, stream),
			'unet.ff.res')!
		scope.restore_mark(blk_mark)
	}

	// [hw, ch] -> NCHW [ch, hw] on device.
	d_nchw := scope.alloc(u64(ch * hw) * 2)!
	d2_transpose_bf16_d2d(d_seq, d_nchw, hw, ch, stream)!
	d_pout, _, _, _ := unet_conv2d_bf16(mut w, mut scope, '${prefix}.proj_out', d_nchw, h_in,
		w_in, 1, 1, 0, 0, unsafe { nil }, stream)!
	d_out := scope.alloc(u64(ch * hw) * 2)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_x, d_pout, d_out, ch, hw, 0, 1.0, stream),
		'${prefix}.proj_out.res')!
	return d_out
}

// unet_time_embedding_gpu computes sinusoidal t embedding + MLP (+ SDXL add_embedding micro-cond) on GPU.
fn unet_time_embedding_gpu(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, sigma f32, d_pooled voidptr, micro cpu_arch.SdxlMicroCond, stream cuda.Stream) !voidptr {
	t_in_dim := if l := w.exl3_layers['time_mlp1'] {
		l.in_features
	} else if b := w.dense_tensors['time_mlp1.weight'] {
		int(b.shape[1])
	} else if b := w.dense_tensors['time_mlp1'] {
		int(b.shape[1])
	} else {
		cfg.block_channels[0]
	}
	t_val := cpu_arch.sd_unet_sigma_to_timestep(sigma)
	d_t_in := scope.alloc(u64(t_in_dim) * 2)!
	d2_check_rc(cuda.diff_sinusoidal_embed_bf16(t_val, d_t_in, t_in_dim, 10000.0, 1.0, 1,
		stream), 'unet.time_sinusoidal')!

	d_t_h := scope.alloc(u64(cfg.time_embed_dim) * 2)!
	d2_linear_bf16(mut w, mut scope, 'time_mlp1', d_t_in, d_t_h, 1, t_in_dim, cfg.time_embed_dim,
		[]gpu_weights.GpuLoraAdapter{}, stream)!
	d2_check_rc(cuda.diff_act_bf16(d_t_h, d_t_h, i64(cfg.time_embed_dim), 0, stream),
		'unet.time_mlp1.silu')!
	d_t_emb := scope.alloc(u64(cfg.time_embed_dim) * 2)!
	d2_linear_bf16(mut w, mut scope, 'time_mlp2', d_t_h, d_t_emb, 1, cfg.time_embed_dim,
		cfg.time_embed_dim, []gpu_weights.GpuLoraAdapter{}, stream)!

	if cfg.use_micro_cond {
		if d_pooled == unsafe { nil } {
			return error('gpu_unet_sd: SDXL micro_cond requires non-nil d_pooled')
		}
		d_add := scope.alloc(u64(cfg.projection_dim) * 2)!
		d2_check_rc(cuda.memcpy_async(d_add, d_pooled, u64(cfg.pooled_dim) * 2,
			cuda.cuda_memcpy_device_to_device, stream), 'unet.add_pooled')!
		fields := [micro.orig_h, micro.orig_w, micro.crop_y, micro.crop_x, micro.target_h,
			micro.target_w]
		for fi, fv in fields {
			if !core.is_finite_f32(fv) {
				return error('gpu_unet_sd: non-finite micro_cond field')
			}
			dst := d2_slice_bf16(d_add, cfg.pooled_dim + fi * cfg.add_time_proj_dim)
			d2_check_rc(cuda.diff_sinusoidal_embed_bf16(fv, dst, cfg.add_time_proj_dim,
				10000.0, 1.0, 1, stream), 'unet.micro_sinusoidal.${fi}')!
		}
		d_ah := scope.alloc(u64(cfg.time_embed_dim) * 2)!
		d2_linear_bf16(mut w, mut scope, 'add_linear1', d_add, d_ah, 1, cfg.projection_dim,
			cfg.time_embed_dim, []gpu_weights.GpuLoraAdapter{}, stream)!
		d2_check_rc(cuda.diff_act_bf16(d_ah, d_ah, i64(cfg.time_embed_dim), 0, stream),
			'unet.add_linear1.silu')!
		d_a_emb := scope.alloc(u64(cfg.time_embed_dim) * 2)!
		d2_linear_bf16(mut w, mut scope, 'add_linear2', d_ah, d_a_emb, 1, cfg.time_embed_dim,
			cfg.time_embed_dim, []gpu_weights.GpuLoraAdapter{}, stream)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_t_emb, d_a_emb, d_t_emb, 1, cfg.time_embed_dim,
			0, 1.0, stream), 'unet.add_time_sum')!
	}
	return d_t_emb
}

// gpu_controlnet_sd_forward_kv executes a real Classic ControlNet encoder on GPU:
// cond_embed_convs stem on preprocessed hint map + mirrored encoder + 1x1 zero-convs.
pub fn gpu_controlnet_sd_forward_kv(cfg &cpu_arch.SdUnetConfig, cn &GpuClassicControlNet, mut scope gpu_weights.GpuBufScope, d_scaled_lat voidptr, lat_h int, lat_w int, d_t_silu voidptr, d_context voidptr, ctx_len int, d_hint_nchw voidptr, hint_h int, hint_w int, cross_kv &GpuUnetCrossKvCache, stream cuda.Stream) !GpuControlNetSdResult {
	if cfg == unsafe { nil } || cn == unsafe { nil } {
		return error('gpu_controlnet_sd_forward: cfg and cn must be non-nil')
	}
	if cn.weights == unsafe { nil } {
		return error('gpu_controlnet_sd_forward: controlnet ${cn.name} has nil weights')
	}
	if d_hint_nchw == unsafe { nil } {
		return error('gpu_controlnet_sd_forward: controlnet ${cn.name} has nil hint buffer')
	}
	mut cw := cn.weights
	if cn.hint_strides.len == 0 {
		return error('gpu_controlnet_sd_forward: controlnet ${cn.name} empty hint_strides')
	}

	// 1. ControlNet conditioning embedding conv stem.
	mut d_cond_feat := voidptr(d_hint_nchw)
	mut ch_h := hint_h
	mut ch_w := hint_w
	mut cond_ch := 3
	for ci, st in cn.hint_strides {
		d_next, oc, nh, nw := unet_conv2d_bf16(mut cw, mut scope, unet_idx_key('cond_embed_convs', ci),
			d_cond_feat, ch_h, ch_w, st, st, 1, 1, unsafe { nil }, stream)!
		d_cond_feat = d_next
		cond_ch = oc
		ch_h = nh
		ch_w = nw
		if ci < cn.hint_strides.len - 1 {
			d2_check_rc(cuda.diff_act_bf16(d_cond_feat, d_cond_feat, i64(cond_ch * ch_h * ch_w),
				0, stream), 'cn.cond_embed.silu')!
		}
	}
	if ch_h != lat_h || ch_w != lat_w {
		return error('gpu_controlnet_sd_forward(${cn.name}): hint output ${ch_h}x${ch_w} != latent ${lat_h}x${lat_w}')
	}

	// 2. conv_in + hint feature addition.
	d_in, mut cur_ch, mut cur_h, mut cur_w := unet_conv2d_bf16(mut cw, mut scope, 'conv_in',
		d_scaled_lat, lat_h, lat_w, 1, 1, 1, 1, unsafe { nil }, stream)!
	if cond_ch != cur_ch {
		return error('gpu_controlnet_sd_forward(${cn.name}): hint channels ${cond_ch} != conv_in ${cur_ch}')
	}
	mut d_h := scope.alloc(u64(cur_ch * cur_h * cur_w) * 2)!
	d2_check_rc(cuda.diff_add_bias_bf16(d_in, d_cond_feat, d_h, cur_ch, cur_h * cur_w, 0,
		1.0, stream), 'cn.add_hint')!

	mut raw_down := [d_h]
	mut raw_ch := [cur_ch]
	mut raw_h := [cur_h]
	mut raw_w := [cur_w]

	cn_loras := cn.loras_by_key
	cn_ns := 'cn:${cn.name}'
	for li, out_ch in cfg.block_channels {
		depth := cfg.transformer_depths[li]
		for ji in 0 .. cfg.layers_per_block {
			rp := unet_blk_pfx('down_blocks', li, 'resnets', ji)
			d_h = unet_resnet_gpu(cfg, mut cw, mut scope, rp, d_h, cur_ch, out_ch, cur_h,
				cur_w, d_t_silu, stream)!
			cur_ch = out_ch
			if depth > 0 {
				ap := unet_blk_pfx('down_blocks', li, 'attentions', ji)
				d_h = unet_spatial_transformer_gpu_ns(cfg, mut cw, mut scope, cn_ns, ap,
					d_h, cur_ch, cur_h, cur_w, d_context, ctx_len, depth, cn_loras, cross_kv,
					false, 0.0, stream)!
			}
			raw_down << d_h
			raw_ch << cur_ch
			raw_h << cur_h
			raw_w << cur_w
		}
		if li < cfg.block_channels.len - 1 {
			d_ds, ds_c, ds_h, ds_w := unet_conv2d_bf16(mut cw, mut scope,
				unet_stage_key('down_blocks', li, 'downsample'), d_h, cur_h, cur_w, 2, 2, 1, 1, unsafe { nil },
				stream)!
			d_h = d_ds
			cur_ch = ds_c
			cur_h = ds_h
			cur_w = ds_w
			raw_down << d_h
			raw_ch << cur_ch
			raw_h << cur_h
			raw_w << cur_w
		}
	}

	// 3. Mid block.
	mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mid_depth := cfg.resolved_mid_depth()
	d_h = unet_resnet_gpu(cfg, mut cw, mut scope, 'mid_block.resnet1', d_h, mid_ch, mid_ch,
		cur_h, cur_w, d_t_silu, stream)!
	if mid_depth > 0 {
		d_h = unet_spatial_transformer_gpu_ns(cfg, mut cw, mut scope, 'cn:${cn.name}',
			'mid_block.attentions.0', d_h, mid_ch, cur_h, cur_w, d_context, ctx_len, mid_depth,
			cn_loras, cross_kv, false, 0.0, stream)!
	}
	d_h = unet_resnet_gpu(cfg, mut cw, mut scope, 'mid_block.resnet2', d_h, mid_ch, mid_ch,
		cur_h, cur_w, d_t_silu, stream)!

	// 4. 1x1 zero-convs on every down residual and mid output.
	mut down_res := []voidptr{cap: raw_down.len}
	for k in 0 .. raw_down.len {
		d_z, _, _, _ := unet_conv2d_bf16(mut cw, mut scope, unet_idx_key('down_zero_convs', k),
			raw_down[k], raw_h[k], raw_w[k], 1, 1, 0, 0, unsafe { nil }, stream)!
		down_res << d_z
	}
	d_mid_z, mid_zc, mid_zh, mid_zw := unet_conv2d_bf16(mut cw, mut scope, 'mid_zero_conv',
		d_h, cur_h, cur_w, 1, 1, 0, 0, unsafe { nil }, stream)!

	return GpuControlNetSdResult{
		down_res: down_res
		down_ch:  raw_ch
		down_h:   raw_h
		down_w:   raw_w
		mid_res:  d_mid_z
		mid_ch:   mid_zc
		mid_h:    mid_zh
		mid_w:    mid_zw
	}
}

// gpu_unet_sd_forward_with_scope executes full-graph BF16 SDXL / SD1.5 UNet2DConditionModel
// using a caller-owned reusable GpuBufScope bump arena so denoising loops reuse VRAM with zero leaks
// and zero cross-request retention of prompt-derived tensors.
pub fn gpu_unet_sd_forward_with_scope(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, params &GpuSdUnetForwardParams, stream cuda.Stream) ! {
	return unet_sd_forward_core(cfg, mut w, mut scope, params, unsafe { nil }, unsafe { nil },
		false, false, stream)
}

fn unet_sd_forward_core(cfg &cpu_arch.SdUnetConfig, mut w gpu_weights.GpuModelWeights, mut scope gpu_weights.GpuBufScope, params &GpuSdUnetForwardParams, d_scaled_override voidptr, d_t_silu_override voidptr, skip_ctx_hash bool, defer_finite_check bool, stream cuda.Stream) ! {
	cfg.validate()!
	if params.d_latent == unsafe { nil } || params.d_context == unsafe { nil }
		|| params.d_out_eps == unsafe { nil } {
		return error('gpu_unet_sd_forward: latent, context, and out_eps pointers must be non-nil')
	}
	if params.width <= 0 || params.height <= 0 || params.ctx_len <= 0 {
		return error('gpu_unet_sd_forward: width, height, and ctx_len must be positive')
	}
	if !core.is_finite_f32(params.sigma) || params.sigma < 0.0 || !core.is_finite_f32(params.step_frac) {
		return error('gpu_unet_sd_forward: invalid sigma or step_frac')
	}
	if !core.is_finite_f32(params.tome_ratio) || params.tome_ratio < f32(0.0)
		|| params.tome_ratio > f32(0.7) {
		return error('gpu_unet_sd_forward: invalid tome_ratio=${params.tome_ratio} (must be finite in [0.0, 0.7])')
	}
	if params.control_units.len != params.control_hints.len {
		return error('gpu_unet_sd_forward: control_units (${params.control_units.len}) != control_hints (${params.control_hints.len})')
	}
	mut ck_fwd := unsafe { &GpuUnetCrossKvCache(nil) }
	mut prom_snap := UnetWeightsPromSnap{}
	defer {
		if ck_fwd != unsafe { nil } {
			ck_fwd.fwd_ctx_hash = 0
			ck_fwd.fwd_weights_ptr = unsafe { nil }
			ck_fwd.fwd_weights_epoch = 0
			if ck_fwd.ctx_ptr == unsafe { nil } {
				ck_fwd.ctx_hash = 0
			}
		}
	}
	if params.cross_kv != unsafe { nil } {
		mut ck := unsafe { &GpuUnetCrossKvCache(params.cross_kv) }
		w_ptr := voidptr(&w)
		w_epoch := unet_weights_epoch(&w)
		ctx_bytes := core.checked_mul_u64(core.checked_mul_u64(u64(params.ctx_len),
			u64(cfg.context_dim))!, 2)!
		req_hash := if skip_ctx_hash && ck.ctx_hash != 0 {
			if ck.weights_ptr != w_ptr || ck.weights_epoch != w_epoch
				|| ck.ctx_ptr != params.d_context || ck.ctx_len != params.ctx_len {
				return error('gpu_unet_sd: cross_kv binding mismatch in graph capture')
			}
			ck.ctx_hash
		} else {
			unet_ctx_sample_hash(params.d_context, ctx_bytes, stream)!
		}
		if ck.ctx_hash != 0 && ck.ctx_hash != req_hash {
			return error('gpu_unet_sd: cross_kv context content hash mismatch (cached=${ck.ctx_hash} vs req=${req_hash})')
		}
		if ck.ctx_ptr != unsafe { nil } && (ck.weights_ptr != w_ptr || ck.weights_epoch != w_epoch) {
			return error('gpu_unet_sd: cross_kv weights mismatch (cached we=${ck.weights_epoch} vs req we=${w_epoch})')
		}
		if ck.ctx_ptr == unsafe { nil } {
			ck.ctx_hash = req_hash
		}
		ck.fwd_ctx_hash = req_hash
		ck.fwd_weights_ptr = w_ptr
		ck.fwd_weights_epoch = w_epoch
		ck_fwd = ck
		prom_snap = unet_capture_prom_snap(&w, w_epoch)
	}

	// Precondition noisy latent: scaled_lat = c_in * latent on GPU (or reuse graph-owned buffer).
	d_scaled := if d_scaled_override != unsafe { nil } {
		d_scaled_override
	} else {
		c_in := f32(1.0 / math.sqrt(f64(params.sigma) * f64(params.sigma) + 1.0))
		lat_elems_u64 := core.checked_mul_u64(core.checked_mul_u64(u64(cfg.in_channels),
			u64(params.height))!, u64(params.width))!
		lat_elems := int(lat_elems_u64)
		lat_bytes := core.checked_mul_u64(lat_elems_u64, 2)!
		d_zero := scope.alloc(lat_bytes)!
		d2_check_rc(cuda.memset_async(d_zero, 0, lat_bytes, stream), 'unet.zero_lat')!
		d_sc := scope.alloc(lat_bytes)!
		d2_check_rc(cuda.diff_add_bias_bf16(d_zero, params.d_latent, d_sc, 1, lat_elems, 0,
			c_in, stream), 'unet.scale_lat')!
		d_sc
	}

	// Time embedding (+ SDXL add_embedding micro-conditioning), or reuse graph-owned d_t_silu.
	d_t_silu := if d_t_silu_override != unsafe { nil } {
		d_t_silu_override
	} else {
		d_t_emb := unet_time_embedding_gpu(cfg, mut w, mut scope, params.sigma, params.d_pooled,
			params.micro_cond, stream)!
		d_ts := scope.alloc(u64(cfg.time_embed_dim) * 2)!
		d2_check_rc(cuda.diff_act_bf16(d_t_emb, d_ts, i64(cfg.time_embed_dim), 0, stream),
			'unet.t_emb.silu')!
		d_ts
	}

	// Optional Classic Multi-ControlNet forward passes (fail-fast if requested without weights).
	mut cn_results := []GpuControlNetSdResult{len: params.control_units.len, init: GpuControlNetSdResult{
		mid_res: unsafe { nil }
	}}
	mut cn_active := []bool{len: params.control_units.len}
	for ui, unit in params.control_units {
		if !unit.enabled {
			continue
		}
		if !core.is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
			return error('gpu_unet_sd_forward: invalid controlnet weight ${unit.weight}')
		}
		if unit.weight == 0.0 || params.step_frac < unit.guidance_start
			|| params.step_frac > unit.guidance_end {
			continue
		}
		mut found := false
		for cn in params.controlnets {
			if cn.name == unit.model {
				// Do not share the UNet cross_kv cache with ControlNet (distinct weights/LoRAs).
				cn_results[ui] = gpu_controlnet_sd_forward_kv(cfg, &cn, mut scope, d_scaled,
					params.height, params.width, d_t_silu, params.d_context, params.ctx_len,
					params.control_hints[ui], params.hint_h, params.hint_w,
					unsafe { &GpuUnetCrossKvCache(nil) }, stream)!
				cn_active[ui] = true
				found = true
				break
			}
		}
		if !found {
			return error('gpu_unet_sd_forward: controlnet ${unit.model} requested without loaded weights')
		}
	}

	// Encoder: conv_in -> down_blocks.
	mut d_h, mut cur_ch, mut cur_h, mut cur_w := unet_conv2d_bf16(mut w, mut scope, 'conv_in',
		d_scaled, params.height, params.width, 1, 1, 1, 1, unsafe { nil }, stream)!
	mut down_res := [d_h]
	mut down_ch := [cur_ch]
	mut down_h := [cur_h]
	mut down_w := [cur_w]

	for li, out_ch in cfg.block_channels {
		depth := cfg.transformer_depths[li]
		for ji in 0 .. cfg.layers_per_block {
			rp := unet_blk_pfx('down_blocks', li, 'resnets', ji)
			d_h = unet_resnet_gpu(cfg, mut w, mut scope, rp, d_h, cur_ch, out_ch, cur_h, cur_w,
				d_t_silu, stream)!
			cur_ch = out_ch
			if depth > 0 {
				ap := unet_blk_pfx('down_blocks', li, 'attentions', ji)
				d_h = unet_spatial_transformer_gpu(cfg, mut w, mut scope, ap, d_h, cur_ch,
					cur_h, cur_w, params.d_context, params.ctx_len, depth, params.loras_by_key,
					params.cross_kv, false, params.tome_ratio, stream)!
			}
			down_res << d_h
			down_ch << cur_ch
			down_h << cur_h
			down_w << cur_w
		}
		if li < cfg.block_channels.len - 1 {
			d_ds, ds_c, ds_h, ds_w := unet_conv2d_bf16(mut w, mut scope,
				unet_stage_key('down_blocks', li, 'downsample'), d_h, cur_h, cur_w, 2, 2, 1, 1, unsafe { nil },
				stream)!
			d_h = d_ds
			cur_ch = ds_c
			cur_h = ds_h
			cur_w = ds_w
			down_res << d_h
			down_ch << cur_ch
			down_h << cur_h
			down_w << cur_w
		}
	}

	// Bottleneck mid block.
	mid_ch := cfg.block_channels[cfg.block_channels.len - 1]
	mid_depth := cfg.resolved_mid_depth()
	d_h = unet_resnet_gpu(cfg, mut w, mut scope, 'mid_block.resnet1', d_h, mid_ch, mid_ch,
		cur_h, cur_w, d_t_silu, stream)!
	if mid_depth > 0 {
		d_h = unet_spatial_transformer_gpu(cfg, mut w, mut scope, 'mid_block.attentions.0',
			d_h, mid_ch, cur_h, cur_w, params.d_context, params.ctx_len, mid_depth,
			params.loras_by_key, params.cross_kv, params.pag_perturb_mid, params.tome_ratio,
			stream)!
	}
	d_h = unet_resnet_gpu(cfg, mut w, mut scope, 'mid_block.resnet2', d_h, mid_ch, mid_ch,
		cur_h, cur_w, d_t_silu, stream)!

	// Inject summed Classic Multi-ControlNet residuals onto down_res and mid output.
	if params.control_units.len > 0 {
		total_res := down_res.len + 1
		for k in 0 .. down_res.len {
			elems := down_ch[k] * down_h[k] * down_w[k]
			for ui, unit in params.control_units {
				if !cn_active[ui] || cn_results[ui].down_res.len <= k {
					continue
				}
				eff := core.controlnet_effective_weight(&unit, params.step_frac, k, total_res)
				if eff == 0.0 {
					continue
				}
				d2_check_rc(cuda.diff_add_bias_bf16(down_res[k], cn_results[ui].down_res[k],
					down_res[k], 1, elems, 0, eff, stream), 'unet.cn.down')!
			}
		}
		mid_elems := cur_ch * cur_h * cur_w
		for ui, unit in params.control_units {
			if !cn_active[ui] || cn_results[ui].mid_res == unsafe { nil } {
				continue
			}
			eff := core.controlnet_effective_weight(&unit, params.step_frac, total_res - 1, total_res)
			if eff == 0.0 {
				continue
			}
			d2_check_rc(cuda.diff_add_bias_bf16(d_h, cn_results[ui].mid_res, d_h, 1, mid_elems,
				0, eff, stream), 'unet.cn.mid')!
		}
	}

	// Decoder: up_blocks with skip connections popped in reverse order.
	for ui in 0 .. cfg.block_channels.len {
		level := cfg.block_channels.len - 1 - ui
		out_ch := cfg.block_channels[level]
		depth := cfg.transformer_depths[level]
		n_res := cfg.layers_per_block + 1
		for ji in 0 .. n_res {
			if down_res.len == 0 {
				return error('gpu_unet_sd_forward: skip connection underflow at up.${ui}.${ji}')
			}
			d_skip := down_res.pop()
			sk_ch := down_ch.pop()
			sk_h := down_h.pop()
			sk_w := down_w.pop()
			if sk_h != cur_h || sk_w != cur_w {
				return error('gpu_unet_sd_forward: skip spatial mismatch ${sk_h}x${sk_w} vs ${cur_h}x${cur_w}')
			}
			hw_u64 := core.checked_mul_u64(u64(cur_h), u64(cur_w))!
			bytes_h := core.checked_mul_u64(core.checked_mul_u64(u64(cur_ch), hw_u64)!, 2)!
			bytes_sk := core.checked_mul_u64(core.checked_mul_u64(u64(sk_ch), hw_u64)!, 2)!
			d_cat := scope.alloc(core.checked_add_u64(bytes_h, bytes_sk)!)!
			eff_sb := if !guidance.spectral_balance_is_unity(params.spectral_balance) {
				params.spectral_balance
			} else {
				cfg.spectral_balance
			}
			// Apply FreeU once per matching decoder stage (ji == 0) directly in BF16 on GPU.
			if ui < 2 && ji == 0 && !guidance.spectral_balance_is_unity(eff_sb) {
				b_gain := if ui == 0 { eff_sb.b1 } else { eff_sb.b2 }
				s_gain := if ui == 0 { eff_sb.s1 } else { eff_sb.s2 }
				d2_check_rc(cuda.diff_spectral_balance_bf16(d_h, d_cat, i32(cur_ch), d_skip,
					unsafe { voidptr(u64(d_cat) + bytes_h) }, i32(sk_ch), i32(cur_h), i32(cur_w),
					b_gain, s_gain, stream), 'unet.sb.gpu')!
			} else {
				d2_check_rc(cuda.memcpy_async(d_cat, d_h, bytes_h,
					cuda.cuda_memcpy_device_to_device, stream), 'unet.skip.h')!
				d2_check_rc(cuda.memcpy_async(unsafe { voidptr(u64(d_cat) + bytes_h) }, d_skip,
					bytes_sk, cuda.cuda_memcpy_device_to_device, stream), 'unet.skip.s')!
			}

			rp := unet_blk_pfx('up_blocks', ui, 'resnets', ji)
			d_h = unet_resnet_gpu(cfg, mut w, mut scope, rp, d_cat, cur_ch + sk_ch, out_ch,
				cur_h, cur_w, d_t_silu, stream)!
			cur_ch = out_ch
			if depth > 0 {
				ap := unet_blk_pfx('up_blocks', ui, 'attentions', ji)
				d_h = unet_spatial_transformer_gpu(cfg, mut w, mut scope, ap, d_h, cur_ch,
					cur_h, cur_w, params.d_context, params.ctx_len, depth, params.loras_by_key,
					params.cross_kv, false, params.tome_ratio, stream)!
			}
		}
		if level > 0 {
			up_h := cur_h * 2
			up_w := cur_w * 2
			d_up := scope.alloc(core.checked_mul_u64(core.checked_mul_u64(u64(cur_ch), u64(up_h))!,
				core.checked_mul_u64(u64(up_w), 2)!)!)!
			gpu_weights.upsample2d_nearest_bf16(d_h, d_up, 1, cur_ch, cur_h, cur_w, 2, stream)!
			if down_h.len == 0 || down_w.len == 0 {
				return error('gpu_unet_sd_forward: skip underflow before up.${ui}')
			}
			d_al, al_h, al_w := maybe_crop_upsample_bf16_gpu(mut scope, d_up, 1, cur_ch, up_h,
				up_w, down_h.last(), down_w.last(), stream, 'gpu_unet_sd.up')!
			d_uc, uc_c, uc_h, uc_w := unet_conv2d_bf16(mut w, mut scope,
				unet_stage_key('up_blocks', ui, 'upsample'), d_al, al_h, al_w, 1, 1, 1, 1, unsafe { nil },
				stream)!
			d_h = d_uc
			cur_ch = uc_c
			cur_h = uc_h
			cur_w = uc_w
		}
	}
	if down_res.len != 0 {
		return error('gpu_unet_sd_forward: unconsumed skip connections (${down_res.len})')
	}

	// Final GroupNorm+SiLU and conv_out directly into caller's d_out_eps.
	d_norm_out := unet_groupnorm_gpu(mut w, mut scope, 'norm_out', d_h, cur_ch, cur_h * cur_w,
		cfg.num_groups, cfg.norm_eps, true, stream)!
	d_conv_out, oc, oh, ow := unet_conv2d_bf16(mut w, mut scope, 'conv_out', d_norm_out,
		cur_h, cur_w, 1, 1, 1, 1, unsafe { nil }, stream)!
	if oc != cfg.out_channels || oh != params.height || ow != params.width {
		return error('gpu_unet_sd_forward: output shape ${oc}x${oh}x${ow} != expected ${cfg.out_channels}x${params.height}x${params.width}')
	}
	out_elems := i64(oc) * i64(oh) * i64(ow)
	d2_check_rc(cuda.memcpy_async(params.d_out_eps, d_conv_out, u64(out_elems) * 2,
		cuda.cuda_memcpy_device_to_device, stream), 'unet.conv_out.copy')!

	if !defer_finite_check && params.d_nonfinite != unsafe { nil } {
		gpu_weights.check_finite_bf16_accum(params.d_out_eps, out_elems, params.d_nonfinite, stream)!
	}
	unet_sync_promoted_cross_kv(&w, &prom_snap, ck_fwd, unsafe { &GpuUnetCrossKvCache(nil) })
}
