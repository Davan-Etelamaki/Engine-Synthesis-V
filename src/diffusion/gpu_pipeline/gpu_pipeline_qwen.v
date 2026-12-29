module gpu_pipeline

import cuda
import math
import os
import tokenizer
import x.json2
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_qwen
import diffusion.gpu_weights
import diffusion.guidance
import diffusion.imaging

// GpuQwenImageRuntime owns device-resident Qwen-Image 2.1 / 2.1-Turbo or
// Qwen-Image v1 text encoder, DiT backbone, VAE, and optional ControlNet
// weights on a dedicated non-blocking CUDA stream.
pub struct GpuQwenImageRuntime {
pub mut:
	arch                 core.DiffusionArch
	model_dir            string
	dit_dir              string
	te_dir               string
	vae_dir              string
	te_weights           &gpu_weights.GpuModelWeights = unsafe { nil }
	dit_weights          &gpu_weights.GpuModelWeights = unsafe { nil }
	vae_weights          &gpu_weights.GpuModelWeights = unsafe { nil }
	controlnet_weights   &gpu_weights.GpuModelWeights = unsafe { nil }
	has_controlnet       bool
	controlnet_cache_key string
	te_cfg               cpu_arch_te.QwenTextEncoderConfig
	dit_cfg              cpu_arch.QwenDitConfig
	vae_cfg              cpu_arch.QwenVaeConfig
	tok                  tokenizer.BpeTokenizer
	has_tok              bool
	stream               cuda.Stream
	has_stream           bool
	d_nonfinite          voidptr
	default_loras        map[string][]gpu_weights.GpuLoraAdapter
	neg_emb_patch        &core.PromptEmbeddingPatch = unsafe { nil }
	cancel_check         fn () bool            = unsafe { nil }
	progress_cb          fn (int, int)         = unsafe { nil }
	preview_cb           fn (string)           = unsafe { nil }
	preview_interval     int                   = 4
	control_loras        map[string][]gpu_weights.GpuLoraAdapter
	has_control_lora     bool
	control_hint         []f32
	control_lora_scale   f32 = 1.0
}

// resolve_qwen_dit_dir resolves the directory containing the Qwen-Image DiT
// quantization manifest or transformer config. Default-DENY if none exists.
pub fn resolve_qwen_dit_dir(model_dir string) !string {
	clean := model_dir.trim_space()
	if clean.len == 0 || !os.is_dir(clean) {
		return error('qwen model directory does not exist: ${model_dir}')
	}
	candidates := [
		os.join_path(clean, 'quantization.json'),
		os.join_path(clean, '5bit', 'quantization.json'),
		os.join_path(clean, '4bit', 'quantization.json'),
		os.join_path(clean, '3bit', 'quantization.json'),
		os.join_path(clean, 'transformer', 'quantization.json'),
		os.join_path(clean, 'transformer', 'config.json'),
	]
	for path in candidates {
		if os.is_file(path) {
			return os.dir(path)
		}
	}
	return error('no Qwen DiT quantization.json or transformer/config.json found under ${clean}')
}

fn resolve_qwen_te_dir(model_dir string, dit_dir string, text_encoder_dir string) !string {
	explicit := text_encoder_dir.trim_space()
	if explicit.len > 0 {
		if !os.is_dir(explicit) {
			return error('explicit text encoder directory does not exist: ${explicit}')
		}
		return explicit
	}
	// os.is_dir follows symlinks so shared text_encoder symlinks resolve cleanly.
	local_te := os.join_path(model_dir, 'text_encoder')
	if os.is_dir(local_te) {
		return local_te
	}
	if dit_dir.len > 0 && dit_dir != model_dir {
		nested_te := os.join_path(dit_dir, 'text_encoder')
		if os.is_dir(nested_te) {
			return nested_te
		}
	}
	return error('missing Qwen text encoder directory (expected ${local_te} or explicit text_encoder_dir)')
}

fn resolve_qwen_vae_dir(model_dir string, dit_dir string) !string {
	local_vae := os.join_path(model_dir, 'vae')
	if os.is_dir(local_vae) {
		return local_vae
	}
	if dit_dir.len > 0 && dit_dir != model_dir {
		nested_vae := os.join_path(dit_dir, 'vae')
		if os.is_dir(nested_vae) {
			return nested_vae
		}
	}
	return error('missing Qwen VAE directory: ${local_vae}')
}

fn parse_qwen_dit_axes(m map[string]json2.Any, fallback [3]int) [3]int {
	if raw := m['axes_dims_rope'] {
		if raw is []json2.Any {
			arr := raw.as_array()
			if arr.len == 3 {
				return [arr[0].int(), arr[1].int(), arr[2].int()]!
			}
		}
	}
	return fallback
}

fn load_qwen_dit_config_local(dit_dir string, arch core.DiffusionArch) !cpu_arch.QwenDitConfig {
	base := cpu_arch.qwen_dit_preset(arch)!
	tc_path := os.join_path(dit_dir, 'transformer_config.json')
	cfg_path := os.join_path(dit_dir, 'config.json')
	target := if os.is_file(tc_path) {
		tc_path
	} else if os.is_file(cfg_path) {
		cfg_path
	} else {
		return base
	}
	raw := os.read_file(target)!
	root_any := json2.decode[json2.Any](raw)!
	if root_any !is map[string]json2.Any {
		return error('DiT config JSON root must be an object: ${target}')
	}
	m := root_any.as_map()
	n_heads := core.json_int(m, ['num_attention_heads'], base.num_attention_heads)
	head_dim := core.json_int(m, ['attention_head_dim'], base.attention_head_dim)
	default_hidden := if n_heads > 0 && head_dim > 0 {
		n_heads * head_dim
	} else {
		base.hidden_size
	}
	hidden := core.json_int(m, ['hidden_size'], default_hidden)
	mlp_ratio := core.json_int(m, ['mlp_ratio'], base.mlp_ratio)
	inter := core.json_int(m, ['intermediate_size'], if mlp_ratio > 0 {
		hidden * mlp_ratio
	} else {
		base.intermediate_size
	})
	has_quant := os.is_file(os.join_path(dit_dir, 'quantization.json'))
	fmt := if has_quant { cpu_arch.QwenDitWeightFormat.exl3 } else { base.weight_format }
	cfg := cpu_arch.QwenDitConfig{
		arch:                arch
		num_layers:          core.json_int(m, ['num_layers', 'num_hidden_layers'], base.num_layers)
		hidden_size:         hidden
		num_attention_heads: n_heads
		attention_head_dim:  head_dim
		mlp_ratio:           mlp_ratio
		intermediate_size:   inter
		axes_dims_rope:      parse_qwen_dit_axes(m, base.axes_dims_rope)
		causal_condition:    core.json_bool(m, ['causal_condition'], base.causal_condition)
		context_in_dim:      core.json_int(m, ['context_in_dim', 'joint_attention_dim'], base.context_in_dim)
		in_channels:         core.json_int(m, ['in_channels'], base.in_channels)
		out_channels:        core.json_int(m, ['out_channels'], base.out_channels)
		patch_size:          core.json_int(m, ['patch_size'], base.patch_size)
		eps:                 core.json_f64(m, ['eps', 'norm_eps'], base.eps)
		rope_theta:          core.json_f64(m, ['rope_theta'], base.rope_theta)
		weight_format:       fmt
	}
	cfg.validate()!
	return cfg
}

fn load_qwen_te_config_local_or_preset(te_dir string, arch core.DiffusionArch) !cpu_arch_te.QwenTextEncoderConfig {
	cfg_path := os.join_path(te_dir, 'config.json')
	if os.is_file(cfg_path) {
		return cpu_arch_te.load_qwen_text_encoder_config_local(te_dir, .exl3)
	}
	preset := if arch == .qwen_image_21 {
		cpu_arch_te.QwenTextEncoderPreset.qwen3_vl_8b
	} else {
		cpu_arch_te.QwenTextEncoderPreset.qwen2_5_vl_7b
	}
	return cpu_arch_te.qwen_text_encoder_preset(preset)
}

fn load_qwen_vae_config_local_or_preset(vae_dir string, arch core.DiffusionArch) !cpu_arch.QwenVaeConfig {
	cfg_path := os.join_path(vae_dir, 'config.json')
	if os.is_file(cfg_path) {
		return cpu_arch.load_qwen21_vae_config_local(vae_dir)
	}
	preset := if arch == .qwen_image_21 {
		cpu_arch.QwenVaePreset.qwen_image_21
	} else {
		cpu_arch.QwenVaePreset.qwen_image_v1
	}
	return cpu_arch.qwen_vae_preset(preset)
}

fn find_dense_dit_safetensors(dit_dir string) !string {
	primary := os.join_path(dit_dir, 'diffusion_pytorch_model.safetensors')
	if os.is_file(primary) {
		return primary
	}
	entries := os.ls(dit_dir)!
	mut candidates := []string{}
	for e in entries {
		if e.ends_with('.safetensors') {
			full := os.join_path(dit_dir, e)
			if os.is_file(full) {
				candidates << full
			}
		}
	}
	candidates.sort()
	if candidates.len == 0 {
		return error('no DiT .safetensors file found in ${dit_dir}')
	}
	return candidates[0]
}

fn load_qwen_te_weights_device(te_dir string, arch core.DiffusionArch, stream cuda.Stream) !gpu_weights.GpuModelWeights {
	index_path := os.join_path(te_dir, 'model.safetensors.index.json')
	single_path := os.join_path(te_dir, 'model.safetensors')
	if os.is_file(index_path) {
		return gpu_weights.load_gpu_sharded_exl3_weights(te_dir, arch, stream)
	}
	if os.is_file(single_path) {
		hdr := core.read_safetensors_header(single_path)!
		mut has_trellis := false
		for k, _ in hdr.tensors {
			if k.ends_with('.trellis') {
				has_trellis = true
				break
			}
		}
		if has_trellis {
			return gpu_weights.load_gpu_sharded_exl3_weights(te_dir, arch, stream)
		}
		mut w := gpu_weights.load_gpu_safetensors_subset(single_path, '', stream)!
		w.arch = arch
		return w
	}
	return gpu_weights.load_gpu_sharded_exl3_weights(te_dir, arch, stream)
}

fn load_qwen_bpe_tokenizer_required(te_dir string, model_dir string) !tokenizer.BpeTokenizer {
	candidates := [
		os.join_path(te_dir, 'tokenizer.json'),
		os.join_path(model_dir, 'tokenizer', 'tokenizer.json'),
	]
	for p in candidates {
		if os.is_file(p) {
			return tokenizer.load_bpe_tokenizer(p) or {
				return error('load_gpu_qwen_runtime: failed to load tokenizer ${p}: ${err}')
			}
		}
	}
	return error('load_gpu_qwen_runtime: missing required tokenizer.json (checked: ${candidates.join(', ')})')
}

// load_gpu_qwen_runtime validates local Qwen-Image directories, loads text
// encoder, DiT backbone, and VAE weights onto a dedicated non-blocking CUDA
// stream, and strictly rolls back every device allocation on any failure.
pub fn load_gpu_qwen_runtime(model_dir string, text_encoder_dir string, arch core.DiffusionArch) !GpuQwenImageRuntime {
	if arch != .qwen_image_21 && arch != .qwen_image_v1 {
		return error('load_gpu_qwen_runtime: unsupported arch ${arch.str()}')
	}
	dit_dir := resolve_qwen_dit_dir(model_dir)!
	te_dir := resolve_qwen_te_dir(model_dir, dit_dir, text_encoder_dir)!
	vae_dir := resolve_qwen_vae_dir(model_dir, dit_dir)!
	vae_sf_path := os.join_path(vae_dir, 'diffusion_pytorch_model.safetensors')
	if !os.is_file(vae_sf_path) {
		return error('missing Qwen VAE weights file: ${vae_sf_path}')
	}
	if !cuda.is_cuda_enabled() {
		return error('load_gpu_qwen_runtime: CUDA support is not enabled in this build')
	}

	te_cfg := load_qwen_te_config_local_or_preset(te_dir, arch)!
	dit_cfg := load_qwen_dit_config_local(dit_dir, arch)!
	vae_cfg := load_qwen_vae_config_local_or_preset(vae_dir, arch)!
	tok := load_qwen_bpe_tokenizer_required(te_dir, model_dir)!

	mut rt := GpuQwenImageRuntime{
		arch:      arch
		model_dir: model_dir
		dit_dir:   dit_dir
		te_dir:    te_dir
		vae_dir:   vae_dir
		te_cfg:    te_cfg
		dit_cfg:   dit_cfg
		vae_cfg:   vae_cfg
		tok:       tok
		has_tok:   true
	}
	mut loaded := false
	defer {
		if !loaded {
			rt.free()
		}
	}

	stream := cuda.stream_create_non_blocking()
	if stream == unsafe { nil } {
		return error('load_gpu_qwen_runtime: cuda stream creation failed')
	}
	rt.stream = stream
	rt.has_stream = true
	rt.d_nonfinite = cuda.malloc_device(u64(sizeof(int)))!

	mut te_w := load_qwen_te_weights_device(te_dir, arch, rt.stream)!
	rt.te_weights = gpu_weights.box_gpu_weights(mut te_w)

	dit_manifest_path := os.join_path(dit_dir, 'quantization.json')
	if os.is_file(dit_manifest_path) {
		mut dit_w := gpu_weights.load_gpu_exl3_manifest_weights(dit_dir, arch, rt.stream)!
		rt.dit_weights = gpu_weights.box_gpu_weights(mut dit_w)
	} else {
		dense_path := find_dense_dit_safetensors(dit_dir)!
		mut dit_w := gpu_weights.load_gpu_safetensors_subset(dense_path, '', rt.stream)!
		dit_w.arch = arch
		rt.dit_weights = gpu_weights.box_gpu_weights(mut dit_w)
	}

	vae_hdr := core.read_safetensors_header(vae_sf_path)!
	mut vae_shapes := map[string][]i64{}
	for k, info in vae_hdr.tensors {
		vae_shapes[k] = info.shape.clone()
	}
	_ = cpu_arch.validate_qwen21_vae_tensor_shapes(vae_shapes, &vae_cfg)!
	mut vae_w := gpu_weights.load_gpu_safetensors_subset(vae_sf_path, '', rt.stream)!
	vae_w.arch = arch
	rt.vae_weights = gpu_weights.box_gpu_weights(mut vae_w)
	if rt.resident_bytes() == 0 {
		return error('load_gpu_qwen_runtime: loaded zero resident VRAM bytes for ${model_dir}')
	}

	loaded = true
	return rt
}

// load_controlnet_weights loads real ControlNet safetensors weights onto device
// so control_maps can run through block-residual injection.
pub fn (mut rt GpuQwenImageRuntime) load_controlnet_weights(path string) ! {
	if !rt.has_stream || rt.stream == unsafe { nil } {
		return error('load_controlnet_weights: runtime stream not initialized')
	}
	if !os.is_file(path) {
		return error('load_controlnet_weights: file does not exist: ${path}')
	}
	if rt.has_controlnet {
		rc_sync := cuda.stream_synchronize(rt.stream)
		if rc_sync != 0 {
			return error('load_controlnet_weights: stream_synchronize before replacing controlnet failed rc=${rc_sync}')
		}
		if rt.controlnet_weights != unsafe { nil } {
			mut cn := unsafe { rt.controlnet_weights }
			gpu_weights.free_gpu_weights(mut cn)
			rt.controlnet_weights = unsafe { nil }
		}
		rt.has_controlnet = false
		rt.controlnet_cache_key = ''
	}
	mut w := gpu_weights.load_gpu_safetensors_subset(path, '', rt.stream)!
	w.arch = rt.arch
	rt.controlnet_weights = gpu_weights.box_gpu_weights(mut w)
	rt.has_controlnet = true
}

// resident_bytes returns total device VRAM bytes held by rt's loaded components.
pub fn (rt &GpuQwenImageRuntime) resident_bytes() u64 {
	mut total := u64(0)
	if rt.te_weights != unsafe { nil } {
		total += rt.te_weights.total_vram_bytes
	}
	if rt.dit_weights != unsafe { nil } {
		total += rt.dit_weights.total_vram_bytes
	}
	if rt.vae_weights != unsafe { nil } {
		total += rt.vae_weights.total_vram_bytes
	}
	if rt.controlnet_weights != unsafe { nil } {
		total += rt.controlnet_weights.total_vram_bytes
	}
	return total
}

// free syncs the runtime stream, then releases all device-resident weights,
// finite-check counter, and CUDA stream owned by rt. Safe to call repeatedly.
pub fn (mut rt GpuQwenImageRuntime) free() {
	if rt.has_stream && rt.stream != unsafe { nil } {
		core.sync_stream_log(rt.stream, 'GpuQwenImageRuntime.free')
	}
	rt.te_weights = unsafe { free_gpu_weights_slot(rt.te_weights) }
	rt.dit_weights = unsafe { free_gpu_weights_slot(rt.dit_weights) }
	rt.vae_weights = unsafe { free_gpu_weights_slot(rt.vae_weights) }
	if rt.has_controlnet || rt.controlnet_weights != unsafe { nil } {
		rt.controlnet_weights = unsafe { free_gpu_weights_slot(rt.controlnet_weights) }
		rt.has_controlnet = false
		rt.controlnet_cache_key = ''
	}
	rt.clear_control_lora()
	if rt.d_nonfinite != unsafe { nil } {
		cuda.free_device(rt.d_nonfinite)
		rt.d_nonfinite = unsafe { nil }
	}
	if rt.has_stream && rt.stream != unsafe { nil } {
		release_diffusion_stream(rt.stream)
		rt.stream = unsafe { nil }
		rt.has_stream = false
	}
}

pub fn qp_blend_output_pixels(gen_pixels []u8, width int, height int, out_ch int, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, denoise f32, soft_blend core.SoftBlendConfig) ![]u8 {
	_ = denoise
	init_img := init_image or { return gen_pixels }
	m := mask or { return gen_pixels }
	if width <= 0 || height <= 0 || out_ch <= 0
		|| i64(gen_pixels.len) < i64(width) * i64(height) * i64(out_ch) {
		return gen_pixels
	}
	if m.width <= 0 || m.height <= 0 || m.channels <= 0
		|| i64(m.pixels.len) != i64(m.width) * i64(m.height) * i64(m.channels) {
		return gen_pixels
	}
	if init_img.width <= 0 || init_img.height <= 0 || init_img.channels !in [1, 2, 3, 4]
		|| i64(init_img.pixels.len) != i64(init_img.width) * i64(init_img.height) * i64(init_img.channels) {
		return gen_pixels
	}
	// Resize init image (RGB + alpha when ch==4) and single-channel gray mask with one
	// canonical half-pixel-center filter to eliminate resize misalignment and RGBA halo cliffs.
	fit_init := imaging.mask_resize_bilinear(&init_img, width, height)
	m_n := m.width * m.height
	mut m_gray_px := []u8{len: m_n}
	for i := 0; i < m_n; i++ {
		m_gray_px[i] = imaging.mask_clamp_u8_f32(core.mask_pixel_luma_f32(m.pixels, i * m.channels, m.channels) * f32(255.0))
	}
	gray_mask := core.DecodedPixels{
		pixels:   m_gray_px
		width:    m.width
		height:   m.height
		channels: 1
		mime:     m.mime
	}
	fit_mask := if gray_mask.width != width || gray_mask.height != height {
		imaging.mask_resize_bilinear(&gray_mask, width, height)
	} else {
		gray_mask
	}
	n_px := width * height
	mut mask_vals := []f32{len: n_px}
	for i := 0; i < n_px; i++ {
		mask_vals[i] = f32(fit_mask.pixels[i]) / f32(255.0)
	}
	eff_vals := if soft_blend.enabled {
		imaging.compute_soft_blend_mask(mask_vals, f32(1.0), soft_blend)!
	} else {
		mask_vals
	}
	mut blended := gen_pixels.clone()
	for y := 0; y < height; y++ {
		for x := 0; x < width; x++ {
			alpha := eff_vals[y * width + x]
			inv := f32(1.0) - alpha
			base := (y * width + x) * out_ch
			init_base := (y * width + x) * fit_init.channels
			for ch := 0; ch < out_ch; ch++ {
				gv := f32(gen_pixels[base + ch])
				iv := if ch < 3 {
					if fit_init.channels >= 3 {
						f32(fit_init.pixels[init_base + ch])
					} else {
						f32(fit_init.pixels[init_base])
					}
				} else if fit_init.channels == 4 {
					f32(fit_init.pixels[init_base + 3])
				} else {
					f32(255.0)
				}
				blended[base + ch] = imaging.mask_clamp_u8_f32(alpha * gv + inv * iv)
			}
		}
	}
	return blended
}

// normalize_init_image_for_vae preserves 4-channel RGBA when keep_rgba is true
// (e.g. Qwen-Image 2.1 transparent edits on 4ch VAE) and otherwise returns RGB.
fn normalize_init_image_for_vae(img &core.DecodedPixels, target_w int, target_h int, keep_rgba bool) !core.DecodedPixels {
	if keep_rgba && img != unsafe { nil } && img.channels == 4 {
		if img.width <= 0 || img.height <= 0 || target_w <= 0 || target_h <= 0 {
			return error('normalize_init_image_for_vae: invalid dims ${img.width}x${img.height} -> ${target_w}x${target_h}')
		}
		if img.width == target_w && img.height == target_h {
			return core.DecodedPixels{
				pixels:   img.pixels.clone()
				width:    img.width
				height:   img.height
				channels: 4
				mime:     img.mime
			}
		}
		return imaging.mask_resize_bilinear(img, target_w, target_h)
	}
	return normalize_init_image_rgb(img, target_w, target_h)
}

// normalize_init_image_rgb validates img, converts grayscale (c=1), gray+alpha (c=2),
// or RGBA (c=4) buffers to 3-channel RGB, and bilinearly resizes to (target_w, target_h)
// when dimensions differ.
pub fn normalize_init_image_rgb(img &core.DecodedPixels, target_w int, target_h int) !core.DecodedPixels {
	if img == unsafe { nil } {
		return error('normalize_init_image_rgb: img must be non-nil')
	}
	if img.width <= 0 || img.height <= 0 || target_w <= 0 || target_h <= 0 {
		return error('normalize_init_image_rgb: invalid dims ${img.width}x${img.height} -> ${target_w}x${target_h}')
	}
	if img.channels !in [1, 2, 3, 4] {
		return error('normalize_init_image_rgb: unsupported channel count ${img.channels} (expected 1..4)')
	}
	hw64 := core.checked_mul_u64(u64(img.width), u64(img.height))!
	src_bytes := core.checked_mul_u64(hw64, u64(img.channels))!
	if src_bytes == 0 || src_bytes > u64(max_i32) || u64(img.pixels.len) != src_bytes {
		return error('normalize_init_image_rgb: pixel buffer len ${img.pixels.len} != ${src_bytes} for ${img.width}x${img.height}x${img.channels}')
	}
	dst_hw64 := core.checked_mul_u64(u64(target_w), u64(target_h))!
	dst_bytes := core.checked_mul_u64(dst_hw64, u64(3))!
	if dst_bytes == 0 || dst_bytes > u64(max_i32) {
		return error('normalize_init_image_rgb: target buffer size overflow for ${target_w}x${target_h}x3')
	}
	if img.channels == 3 {
		return imaging.mask_resize_bilinear(img, target_w, target_h)
	}
	n_px := int(hw64)
	mut rgb := []u8{len: n_px * 3}
	ch := img.channels
	if ch == 4 {
		for i := 0; i < n_px; i++ {
			base := i * 4
			dst := i * 3
			rgb[dst] = img.pixels[base]
			rgb[dst + 1] = img.pixels[base + 1]
			rgb[dst + 2] = img.pixels[base + 2]
		}
	} else {
		for i := 0; i < n_px; i++ {
			g := img.pixels[i * ch]
			dst := i * 3
			rgb[dst] = g
			rgb[dst + 1] = g
			rgb[dst + 2] = g
		}
	}
	rgb_img := core.DecodedPixels{
		pixels:   rgb
		width:    img.width
		height:   img.height
		channels: 3
		mime:     img.mime
	}
	if img.width == target_w && img.height == target_h {
		return rgb_img
	}
	return imaging.mask_resize_bilinear(&rgb_img, target_w, target_h)
}

pub fn qp_downsample_mask_to_latent(mask &core.DecodedPixels, lat_h int, lat_w int) []f32 {
	if mask == unsafe { nil } || lat_h <= 0 || lat_w <= 0 || mask.width <= 0 || mask.height <= 0
		|| mask.channels <= 0 {
		return []f32{len: if lat_h > 0 && lat_w > 0 { lat_h * lat_w } else { 0 }}
	}
	mut out := []f32{len: lat_h * lat_w}
	for ly := 0; ly < lat_h; ly++ {
		y0 := (ly * mask.height) / lat_h
		y1_raw := ((ly + 1) * mask.height) / lat_h
		y1 := if y1_raw > y0 { y1_raw } else { y0 + 1 }
		for lx := 0; lx < lat_w; lx++ {
			x0 := (lx * mask.width) / lat_w
			x1_raw := ((lx + 1) * mask.width) / lat_w
			x1 := if x1_raw > x0 { x1_raw } else { x0 + 1 }
			mut acc := f64(0.0)
			mut cnt := 0
			for py := y0; py < y1 && py < mask.height; py++ {
				for px := x0; px < x1 && px < mask.width; px++ {
					v := f64(core.mask_pixel_luma_f32(mask.pixels, (py * mask.width + px) * mask.channels,
						mask.channels))
					acc += if v < 0.0 {
						0.0
					} else if v > 1.0 {
						1.0
					} else {
						v
					}
					cnt++
				}
			}
			avg := if cnt > 0 { acc / f64(cnt) } else { 0.0 }
			out[ly * lat_w + lx] = if avg < 0.0 {
				f32(0.0)
			} else if avg > 1.0 {
				f32(1.0)
			} else {
				f32(avg)
			}
		}
	}
	return out
}

// qp_inpaint_blend_latent_f32 is the canonical CPU reference matching GPU
// diff_edm_precond_f32 + diff_inpaint_blend_spatial_f32:
//   known = (1 - sigma_next) * init_lat + sigma_next * eps_init
//   out   = m * lat + (1 - m) * known
// with strict [0, 1] mask clamping so unmasked regions (m == 0) never drift.
pub fn qp_inpaint_blend_latent_f32(mut lat []f32, init_lat []f32, eps_init []f32, mask_lat []f32, z_dim int, hw int, sigma_next f32) ! {
	if z_dim <= 0 || hw <= 0 {
		return error('qp_inpaint_blend_latent_f32: invalid dims z_dim=${z_dim} hw=${hw}')
	}
	total := z_dim * hw
	if lat.len != total || init_lat.len != total || eps_init.len != total || mask_lat.len != hw {
		return error('qp_inpaint_blend_latent_f32: length mismatch lat=${lat.len} init=${init_lat.len} eps=${eps_init.len} mask=${mask_lat.len}')
	}
	if !core.is_finite_f32(sigma_next) {
		return error('qp_inpaint_blend_latent_f32: non-finite sigma_next=${sigma_next}')
	}
	one_m := f64(1.0) - f64(sigma_next)
	sn := f64(sigma_next)
	for p := 0; p < hw; p++ {
		raw_m := mask_lat[p]
		if !core.is_finite_f32(raw_m) {
			return error('qp_inpaint_blend_latent_f32: non-finite mask value at p=${p}')
		}
		m := if raw_m <= 0.0 {
			f64(0.0)
		} else if raw_m >= 1.0 {
			f64(1.0)
		} else {
			f64(raw_m)
		}
		for ch := 0; ch < z_dim; ch++ {
			idx := ch * hw + p
			known := one_m * f64(init_lat[idx]) + sn * f64(eps_init[idx])
			lat[idx] = f32(m * f64(lat[idx]) + (1.0 - m) * known)
		}
	}
}

fn qp_nchw_f32_to_u8_pixels(nchw []f32, dec_w int, dec_h int, dec_ch int, out_w int, out_h int, out_ch int) []u8 {
	dhw := dec_h * dec_w
	mut pixels := []u8{len: out_w * out_h * out_ch}
	for y := 0; y < out_h; y++ {
		sy := (y * dec_h) / out_h
		for x := 0; x < out_w; x++ {
			sx := (x * dec_w) / out_w
			dst := (y * out_w + x) * out_ch
			for ch := 0; ch < out_ch; ch++ {
				if ch < dec_ch {
					v := nchw[ch * dhw + sy * dec_w + sx]
					if !core.is_finite_f32(v) {
						eprintln('WARN: qp_nchw_f32_to_u8_pixels saw non-finite value at (${x},${y}) ch=${ch}')
						pixels[dst + ch] = 0
						continue
					}
					normed := (f64(v) + 1.0) * 127.5
					clamped := if normed < 0.0 {
						0.0
					} else if normed > 255.0 {
						255.0
					} else {
						normed
					}
					pixels[dst + ch] = u8(math.round(clamped))
				} else {
					pixels[dst + ch] = 255
				}
			}
		}
	}
	return pixels
}

// encode_prompt_gpu delegates full-graph Qwen-VL prompt encoding to Lane C1's
// device implementation (gpu_qwen_encode_prompt_device), returning an owned
// BF16 GpuTensorBuf whose dev_ptr the caller releases via cuda.free_device.
pub fn (mut rt GpuQwenImageRuntime) encode_prompt_gpu(prompt string, patch &core.PromptEmbeddingPatch) !gpu_weights.GpuTensorBuf {
	if !rt.has_stream || rt.stream == unsafe { nil } || rt.d_nonfinite == unsafe { nil } {
		return error('encode_prompt_gpu: runtime stream or finite buffer not initialized')
	}
	d_nf := unsafe { &int(rt.d_nonfinite) }
	tok_ptr := if rt.has_tok { &rt.tok } else { unsafe { &tokenizer.BpeTokenizer(nil) } }
	buf, _ := gpu_qwen.gpu_qwen_encode_prompt_device(mut rt.te_weights, &rt.te_cfg, tok_ptr, prompt,
		patch, d_nf, rt.stream)!
	return buf
}

fn qp_round_up_stride(v int, stride int) int {
	if stride <= 1 {
		return v
	}
	rem := v % stride
	if rem == 0 {
		return v
	}
	return v + (stride - rem)
}

fn qp_resolve_stage_dims(stage &core.WorkflowStage, prev_w int, prev_h int, stride int) !(int, int) {
	mut w := stage.width
	mut h := stage.height
	if stage.upscale_factor > 1.0 && prev_w > 0 && prev_h > 0 && w == prev_w && h == prev_h
		&& (stage.kind == .hires_refine || stage.kind == .upscale) {
		w = qp_round_up_stride(int(math.round(f64(prev_w) * f64(stage.upscale_factor))), stride)
		h = qp_round_up_stride(int(math.round(f64(prev_h) * f64(stage.upscale_factor))), stride)
	}
	if stride <= 0 || w <= 0 || h <= 0 || w % stride != 0 || h % stride != 0 {
		return error('generate_gpu: stage dims ${w}x${h} not divisible by ${stride}')
	}
	return w, h
}

fn qp_control_weights_for_step(stage &core.WorkflowStage, num_layers int, step_frac f32) ![]f32 {
	mut unit := core.ControlNetUnit{}
	mut found := false
	for u in stage.controlnets {
		if u.enabled {
			unit = u
			found = true
			break
		}
	}
	if !found {
		return error('qp_control_weights_for_step: missing enabled stage.controlnets unit')
	}
	mut weights := []f32{len: num_layers}
	for l := 0; l < num_layers; l++ {
		weights[l] = core.controlnet_effective_weight(&unit, step_frac, l, num_layers)
	}
	return weights
}

fn qp_d2h_f32(ptr voidptr, count int, stream cuda.Stream, label string) ![]f32 {
	bytes := core.checked_mul_u64(u64(count), u64(sizeof(f32)))!
	mut host := []f32{len: count}
	if cuda.stream_synchronize(stream) != 0 {
		return error('${label}: stream sync before D2H failed')
	}
	if cuda.memcpy_sync(unsafe { voidptr(host.data) }, ptr, bytes, cuda.cuda_memcpy_device_to_host) != 0 {
		return error('${label}: D2H copy failed')
	}
	return host
}

pub fn qp_apply_zero_snr_sigmas(sigmas []f64) ![]f64 {
	if sigmas.len < 2 {
		return sigmas.clone()
	}
	n := sigmas.len
	// Build betas in ascending noise order (cleanest -> noisiest) required by enforce_zero_terminal_snr.
	mut betas := []f64{len: n - 1}
	for j := 0; j < n - 1; j++ {
		s_lo := sigmas[n - 1 - j]
		s_hi := sigmas[n - 2 - j]
		a_hi := math.max(1e-6, 1.0 - s_hi)
		a_lo := math.max(1e-6, 1.0 - s_lo)
		ratio := (a_hi * a_hi) / (a_lo * a_lo)
		b := 1.0 - ratio
		betas[j] = math.max(1e-6, math.min(0.9999, b))
	}
	rescaled := guidance.enforce_zero_terminal_snr(betas)!
	// Accumulate alpha_bar in ascending noise order, then map descending (index 0 = max noise -> 0.0).
	mut ab_asc := []f64{len: n - 1}
	mut ab := 1.0
	for j := 0; j < n - 1; j++ {
		ab *= (1.0 - rescaled[j])
		ab_asc[j] = ab
	}
	mut out := []f64{len: n}
	for i := 0; i < n - 1; i++ {
		out[i] = math.sqrt(math.max(0.0, 1.0 - ab_asc[n - 2 - i]))
	}
	out[n - 1] = 0.0
	// Ensure monotonically decreasing non-negative sigmas.
	for i := n - 2; i >= 0; i-- {
		if out[i] < out[i + 1] {
			out[i] = out[i + 1]
		}
	}
	return out
}

fn qp_f32_to_f64(src []f32) []f64 {
	mut dst := []f64{len: src.len}
	for i, v in src {
		dst[i] = f64(v)
	}
	return dst
}

fn qp_f64_to_f32(src []f64) []f32 {
	mut dst := []f32{len: src.len}
	for i, v in src {
		dst[i] = f32(v)
	}
	return dst
}

pub fn qp_effective_guidance_mode(mode core.GuidanceMode, pag_scale f32) core.GuidanceMode {
	if mode == .pag && pag_scale <= 0.0 {
		return .cfg
	}
	return mode
}

fn qp_apply_guidance_gpu(plan &core.WorkflowPlan, d_cond_vel voidptr, d_uncond_vel voidptr, d_pert_vel voidptr, d_cfg voidptr, n int, token_rows int, token_dim int, lat_h int, lat_w int, eff_guidance f32, use_cfg bool, step_idx int, mut apg_state guidance.ProjectedGuidanceState, d_tmp_pair &f64, stream cuda.Stream) ! {
	uncond_ptr := if use_cfg { d_uncond_vel } else { d_cond_vel }
	eff_mode := qp_effective_guidance_mode(plan.guidance_mode, plan.pag_scale)
	use_clamp := use_cfg && plan.guidance_clamp.enabled && plan.guidance_clamp.percentile < 1.0
	use_blur := plan.blur_contrast.scale > 0.0 && plan.blur_contrast.blur_radius > 0
		&& lat_h > 0 && lat_w > 0 && token_rows > 0 && token_rows * lat_h * lat_w == n
	if eff_mode == .pag {
		if d_pert_vel == unsafe { nil } {
			return error('guidance_mode=pag requires non-nil perturbed-attention velocity buffer')
		}
		if !use_blur {
			unc_arg := if use_cfg { unsafe { &f32(d_uncond_vel) } } else { unsafe { &f32(nil) } }
			cfg_arg := if use_cfg { eff_guidance } else { f32(1.0) }
			gpu_qwen.qwen_dit_checked_ok(cuda.diff_pag_combine_f32(unsafe { &f32(d_cond_vel) }, unc_arg,
				unsafe { &f32(d_pert_vel) }, unsafe { &f32(d_cfg) }, cfg_arg, plan.pag_scale,
				i64(n), stream), 'pag.combine_gpu')!
			return
		}
		c64 := qp_f32_to_f64(qp_d2h_f32(d_cond_vel, n, stream, 'pag.cond')!)
		p64_raw := qp_f32_to_f64(qp_d2h_f32(d_pert_vel, n, stream, 'pag.pert')!)
		p64 := if token_rows > 0 && token_dim > 0 && token_rows * token_dim == n {
			guidance.identity_attention_passthrough_f64(p64_raw, token_rows, token_dim)!
		} else {
			guidance.identity_attention_passthrough_f64(p64_raw, 1, n)!
		}
		mut out64 := if use_cfg {
			uncond64 := qp_f32_to_f64(qp_d2h_f32(d_uncond_vel, n, stream, 'pag.uncond')!)
			guidance.apply_perturbed_guidance_f64(c64, uncond64, p64, guidance.PerturbedGuidanceConfig{
				cfg_scale:       f64(eff_guidance)
				perturbed_scale: f64(plan.pag_scale)
			})!
		} else {
			guidance.apply_perturbed_guidance_single_f64(c64, p64, f64(plan.pag_scale))!
		}
		out32 := guidance.apply_blur_contrast_guidance_f32(qp_f64_to_f32(out64), token_rows, lat_h,
			lat_w, plan.blur_contrast)!
		qp_h2d_f32(d_cfg, out32, stream, 'pag.out')!
		return
	}
	if (eff_mode == .cfg || !use_cfg) && !use_clamp && !use_blur {
		gpu_weights.cfg_combine_f32(unsafe { &f32(uncond_ptr) }, unsafe { &f32(d_cond_vel) },
			unsafe { &f32(d_cfg) }, i64(n), eff_guidance, plan.rescale_phi, stream)!
		if use_cfg && eff_guidance > f32(1.0) && plan.rescale_phi <= f32(0.0) {
			// Apply canonical cfg_norm (clamp ||v_comb||_2 <= ||v_cond||_2).
			c_h := qp_d2h_f32(d_cond_vel, n, stream, 'cfg_norm.cond')!
			mut g_h := qp_d2h_f32(d_cfg, n, stream, 'cfg_norm.comb')!
			core.apply_cfg_norm_f32(mut g_h, c_h)
			qp_h2d_f32(d_cfg, g_h, stream, 'cfg_norm.out')!
		}
		return
	}
	if eff_mode == .cfg_zero_star && !use_clamp && !use_blur {
		if step_idx < 0 {
			return error('cfg_zero_star: step_idx must be >= 0, got ${step_idx}')
		}
		if step_idx < plan.zero_init_steps {
			gpu_qwen.qwen_dit_checked_ok(cuda.memset_async(d_cfg, 0,
				core.checked_mul_u64(u64(n), u64(sizeof(f32)))!, stream), 'cfg_zero_star.zero_init')!
			return
		}
		gpu_qwen.qwen_dit_checked_ok(cuda.diff_cfg_zero_star_f32(unsafe { &f32(d_cond_vel) },
			unsafe { &f32(d_uncond_vel) }, unsafe { &f32(d_cfg) }, eff_guidance, d_tmp_pair,
			i64(n), stream), 'cfg_zero_star.combine_gpu')!
		return
	}
	if eff_mode == .apg {
		c32 := qp_d2h_f32(d_cond_vel, n, stream, 'guidance.cond')!
		uncond32 := if use_cfg {
			qp_d2h_f32(d_uncond_vel, n, stream, 'guidance.uncond')!
		} else {
			c32.clone()
		}
		mut out32 := guidance.apply_projected_guidance_f32(mut apg_state, c32, uncond32,
			guidance.ProjectedGuidanceConfig{
				guidance_scale:  f64(eff_guidance)
				parallel_weight: f64(plan.apg_parallel_weight)
				momentum_beta:   f64(plan.apg_momentum)
				norm_threshold:  f64(plan.apg_norm_threshold)
			}, f32(0.0))!
		if use_blur {
			out32 = guidance.apply_blur_contrast_guidance_f32(out32, token_rows, lat_h, lat_w,
				plan.blur_contrast)!
		}
		qp_h2d_f32(d_cfg, out32, stream, 'guidance.out')!
		return
	}
	c64 := qp_f32_to_f64(qp_d2h_f32(d_cond_vel, n, stream, 'guidance.cond')!)
	uncond64 := if use_cfg {
		qp_f32_to_f64(qp_d2h_f32(d_uncond_vel, n, stream, 'guidance.uncond')!)
	} else {
		c64.clone()
	}
	out64 := match eff_mode {
		.cfg {
			if use_clamp {
				mut clamped := guidance.apply_guidance_percentile_clamp_f64(uncond64, c64, f64(eff_guidance),
					plan.guidance_clamp)!
				core.apply_cfg_rescale_f64(mut clamped, c64, f64(plan.rescale_phi))
				clamped
			} else if use_cfg {
				mut comb := core.cfg_combine_f64(uncond64, c64, f64(eff_guidance), f64(plan.rescale_phi))!
				if eff_guidance > f32(1.0) && plan.rescale_phi <= f32(0.0) {
					core.apply_cfg_norm_f64(mut comb, c64)
				}
				comb
			} else {
				c64
			}
		}
		.cfg_zero_star {
			guidance.apply_scaled_guidance_f64(c64, uncond64, step_idx, guidance.ScaledGuidanceConfig{
				guidance_scale:  f64(eff_guidance)
				zero_init_steps: plan.zero_init_steps
			})!
		}
		.apg {
			c64
		}
		.nag {
			// Note: applies normalized guidance in latent velocity token space as an
			// approximation to cross-attention output-space NAG.
			nag_cfg := guidance.AttnGuidanceConfig{
				phi:   f64(plan.nag_scale)
				tau:   f64(plan.nag_tau)
				alpha: f64(plan.nag_alpha)
			}
			if token_rows > 0 && token_dim > 0 && token_rows * token_dim == n {
				guidance.apply_normalized_attn_guidance_tokens_f64(c64, uncond64, token_rows,
					token_dim, nag_cfg)!
			} else {
				guidance.apply_normalized_attn_guidance_f64(c64, uncond64, nag_cfg)!
			}
		}
		.pag {
			c64
		}
	}
	mut out32 := qp_f64_to_f32(out64)
	if use_blur {
		out32 = guidance.apply_blur_contrast_guidance_f32(out32, token_rows, lat_h, lat_w,
			plan.blur_contrast)!
	}
	qp_h2d_f32(d_cfg, out32, stream, 'guidance.out')!
}

fn qp_stage_needs_cfg(plan &core.WorkflowPlan, stage &core.WorkflowStage) bool {
	nag_active := plan.guidance_mode == .nag && core.is_finite_f32(plan.nag_scale)
		&& plan.nag_scale > f32(1.0)
	return math.abs(f64(stage.cfg_scale) - 1.0) > 1e-6 || nag_active
}

fn qp_validate_plan_features(arch core.DiffusionArch, plan &core.WorkflowPlan, dit_weights &gpu_weights.GpuModelWeights, has_init_image bool) ! {
	if !guidance.spectral_balance_is_unity(plan.spectral_balance) {
		return error('generate_gpu: spectral_balance (FreeU) is only supported on UNet arches (sd15/sdxl), not ${arch.str()}')
	}
	if plan.clip_skip >= 2 {
		return error('generate_gpu: clip_skip=${plan.clip_skip} is not supported for non-CLIP arch ${arch.str()}')
	}
	if plan.reference_guide.weight > f32(0.0) && !has_init_image
		&& plan.reference_images_b64.len == 0 {
		return error('generate_gpu: reference_guide.weight=${plan.reference_guide.weight} requires a reference latent (init_image or reference_images_b64)')
	}
	validate_loaded_quant_mode(plan.quant_mode, dit_weights, arch)!
}

// generate_gpu runs full-graph end-to-end Qwen-Image generation with prompt
// encoding, optional real VAE encode (img2img/inpaint), multi-stage latent
// chaining across plan.stages (device-resident, zero stage->VAE host bounce),
// real ControlNet block-residual injection, CFG variance rescaling
// (plan.rescale_phi), keyed per-layer multi-LoRAs, and real VAE decode.
pub fn (mut rt GpuQwenImageRuntime) generate_gpu(plan &core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, loras map[string][]gpu_weights.GpuLoraAdapter, lora_epoch u64, emb_patch &core.PromptEmbeddingPatch, use_prefix_kv bool) !core.EncodedImage {
	if !rt.has_stream || rt.stream == unsafe { nil } || rt.d_nonfinite == unsafe { nil } {
		return error('generate_gpu: runtime not initialized')
	}
	if rt.resident_bytes() == 0 {
		return error('generate_gpu: zero resident VRAM bytes (weights not loaded)')
	}
	if plan.stages.len == 0 {
		return error('generate_gpu: workflow plan has zero stages')
	}
	core.validate_rescale_phi(plan.rescale_phi)!
	if plan.background == .transparent && !rt.arch.supports_rgba() {
		return error('generate_gpu: transparent background not supported for ${rt.arch.str()}')
	}
	if control_maps.len > 0 && !rt.has_controlnet {
		return error('generate_gpu: control_maps requested (${control_maps.len}) without loaded real ControlNet weights')
	}
	if plan.control_lora.len > 0 && !rt.has_control_lora && rt.control_loras.len == 0 {
		return error('generate_gpu: control_lora requested (${plan.control_lora[0].name}) without bound Control-LoRA adapters')
	}
	if !core.is_finite_f32(plan.token_merge_ratio) || plan.token_merge_ratio < f32(0.0)
		|| plan.token_merge_ratio > f32(0.7) {
		return error('generate_gpu: token_merge_ratio must be finite in [0.0, 0.7], got ${plan.token_merge_ratio}')
	}
	qp_validate_plan_features(rt.arch, plan, rt.dit_weights, init_image != none)!
	sf := rt.vae_cfg.scale_factor_spatial
	ps := rt.dit_cfg.patch_size
	stride := sf * ps
	z_dim := rt.vae_cfg.z_dim
	v1_packed_ok := rt.arch == .qwen_image_v1 && rt.dit_cfg.out_channels == z_dim
		&& rt.dit_cfg.in_channels == z_dim * ps * ps
	if rt.dit_cfg.out_channels != rt.dit_cfg.in_channels && !v1_packed_ok {
		return error('generate_gpu: DiT in_channels (${rt.dit_cfg.in_channels}) != out_channels (${rt.dit_cfg.out_channels}) requires explicit latent channel adapter')
	}
	if z_dim != rt.dit_cfg.in_channels && !v1_packed_ok {
		return error('generate_gpu: VAE z_dim (${z_dim}) != DiT in_channels (${rt.dit_cfg.in_channels})')
	}
	d_nf := unsafe { &int(rt.d_nonfinite) }

	// Encode positive (and optional negative if any stage uses CFG) prompt once
	// and compute each 64-bit conditioning hash once (zero per-step D2H hashing).
	mut cond_buf := rt.encode_prompt_gpu(plan.prompt, emb_patch)!
	defer {
		if cond_buf.dev_ptr != unsafe { nil } {
			core.sync_stream_log(rt.stream, 'qwen_generate_gpu.cond_buf_defer')
			cuda.free_device(cond_buf.dev_ptr)
		}
	}
	cond_buf, _ = qp_apply_prompt_cutoff_and_tome_buf(plan.prompt, cond_buf,
		rt.dit_cfg.context_in_dim, &plan.attribute_cutoff, plan.token_merge_ratio, rt.stream)!
	cond_bytes := core.checked_mul_u64(u64(cond_buf.shape[0]) * u64(rt.dit_cfg.context_in_dim), u64(2))!
	cond_hash := gpu_weights.qwen_dit_hash_bf16_device(cond_buf.dev_ptr, cond_bytes, rt.stream)!

	// Contract: cfg_scale != 1.0 or NAG (nag_scale > 1.0) enables negative conditioning.
	mut any_cfg := false
	for st in plan.stages {
		if qp_stage_needs_cfg(plan, &st) {
			any_cfg = true
			break
		}
	}
	mut uncond_buf := gpu_weights.GpuTensorBuf{}
	mut uncond_hash := u64(0)
	defer {
		if uncond_buf.dev_ptr != unsafe { nil } {
			core.sync_stream_log(rt.stream, 'qwen_generate_gpu.uncond_buf_defer')
			cuda.free_device(uncond_buf.dev_ptr)
		}
	}
	if any_cfg {
		uncond_buf = rt.encode_prompt_gpu(plan.negative_prompt, rt.neg_emb_patch)!
		if plan.token_merge_ratio > f32(0.0) {
			uncond_buf, _ = qp_apply_prompt_cutoff_and_tome_buf(plan.negative_prompt, uncond_buf,
				rt.dit_cfg.context_in_dim, unsafe { nil }, plan.token_merge_ratio, rt.stream)!
		}
		uncond_bytes := core.checked_mul_u64(u64(uncond_buf.shape[0]) * u64(rt.dit_cfg.context_in_dim),
			u64(2))!
		uncond_hash = gpu_weights.qwen_dit_hash_bf16_device(uncond_buf.dev_ptr, uncond_bytes, rt.stream)!
	}

	// Chain device-resident latents across every stage in plan.stages.
	mut prev_lat := GpuStageLatent{}
	defer {
		if prev_lat.ptr != unsafe { nil } {
			core.sync_stream_log(rt.stream, 'qwen_generate_gpu.prev_lat_defer')
			cuda.free_device(prev_lat.ptr)
			prev_lat.ptr = unsafe { nil }
		}
	}
	mut out_w := 0
	mut out_h := 0
	mut last_denoise := f32(1.0)
	for stage_idx, stage in plan.stages {
		stage_w, stage_h := qp_resolve_stage_dims(&stage, out_w, out_h, stride)!
		lat_w := stage_w / sf
		lat_h := stage_h / sf
		use_cfg := qp_stage_needs_cfg(plan, &stage)
		stage_seed := seed + i64(stage_idx)
		next_lat := rt.run_qwen_stage_gpu(plan, &stage, stage_idx, stage_seed, stage_w, stage_h,
			lat_w, lat_h, cond_buf, cond_hash, uncond_buf, uncond_hash, use_cfg, prev_lat,
			init_image, mask, control_maps, loras, lora_epoch, emb_patch, use_prefix_kv)!
		if prev_lat.ptr != unsafe { nil } {
			rc_sync := cuda.stream_synchronize(rt.stream)
			if rc_sync != 0 {
				if next_lat.ptr != unsafe { nil } {
					cuda.free_device(next_lat.ptr)
				}
				return error('generate_gpu: stream_synchronize before releasing stage ${stage_idx} latent failed rc=${rc_sync}')
			}
			cuda.free_device(prev_lat.ptr)
		}
		prev_lat = next_lat
		out_w = stage_w
		out_h = stage_h
		last_denoise = stage.denoise
	}

	// Cast device-resident FP32 final latent -> BF16 directly on device (zero D2H->H2D).
	final_elems := i64(prev_lat.elems)
	d_lat_bf16 := gpu_qwen.qwen_dit_alloc_bf16(final_elems)!
	defer {
		core.sync_stream_log(rt.stream, 'qwen_generate_gpu.d_lat_bf16_defer')
		cuda.free_device(d_lat_bf16)
	}
	if cuda.diff_cast_bf16_f32(prev_lat.ptr, d_lat_bf16, final_elems, 1, rt.stream) != 0 {
		return error('generate_gpu: final latent F32->BF16 cast failed')
	}
	gpu_weights.assert_finite_bf16(d_lat_bf16, final_elems, d_nf, rt.stream)!

	nchw_f32, dec_ch, dec_h, dec_w := gpu_qwen.gpu_qwen_vae_decode(mut rt.vae_weights, &rt.vae_cfg,
		d_lat_bf16, prev_lat.h, prev_lat.w, d_nf, rt.stream)!
	out_ch := if plan.background == .transparent && rt.arch == .qwen_image_21 { 4 } else { 3 }
	raw_pixels := qp_nchw_f32_to_u8_pixels(nchw_f32, dec_w, dec_h, dec_ch, out_w, out_h, out_ch)
	// Avoid double-denoise ghost blend when mask == none; only blend explicitly masked edits.
	final_pixels := if mask != none {
		qp_blend_output_pixels(raw_pixels, out_w, out_h, out_ch, init_image, mask, last_denoise,
			plan.soft_blend)!
	} else {
		raw_pixels
	}
	return imaging.encode_image(final_pixels, out_w, out_h, out_ch, plan.output_format,
		plan.output_compression, seed)
}

pub const qwen_host_prompt_cache_max_entries = 64

// QwenHostPromptCache is a bounded FIFO host-side embedding cache used by
// prompt_schedule switching and CPU/tiled conditioning paths.
pub struct QwenHostPromptCache {
pub mut:
	entries map[string][]f32
	order   []string
	hits    int
	misses  int
}

// get_or_encode returns cached embeddings on hit or invokes encode_fn once on miss.
pub fn (mut c QwenHostPromptCache) get_or_encode(prompt string, encode_fn fn (string) ![]f32) ![]f32 {
	if existing := c.entries[prompt] {
		c.hits++
		return existing
	}
	c.misses++
	val := encode_fn(prompt)!
	for c.entries.len >= qwen_host_prompt_cache_max_entries && c.order.len > 0 {
		evict_key := c.order[0]
		c.order.delete(0)
		c.entries.delete(evict_key)
	}
	if c.entries.len >= qwen_host_prompt_cache_max_entries {
		c.entries.clear()
		c.order.clear()
	}
	c.entries[prompt] = val
	c.order << prompt
	return val
}
