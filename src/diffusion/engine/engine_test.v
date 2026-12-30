// Unit tests for DiffusionEngine: architecture detection (all 8 families, nested EXL3),
// hot-swap shared-component reuse, LoRA/ControlNet LRU & GPU adapter cleanup,
// mtime asset refresh, stateless preprocessing, and default-DENY guards.
module engine

import cuda
import encoding.base64
import encoding.binary
import os
import diffusion.core
import diffusion.gpu_pipeline
import diffusion.gpu_weights
import diffusion.imaging
import diffusion.preproc
import sync.stdatomic

struct TinyTestTE {
	hidden int = 4
}

fn (t TinyTestTE) encode_prompt(prompt string, negative_prompt string, embeddings []core.EmbeddingUnit) !([]f32, []f32, int) {
	_ = embeddings
	mut cond := []f32{len: t.hidden, init: f32(prompt.len % 17) / f32(17.0)}
	mut uncond := []f32{len: t.hidden, init: f32(negative_prompt.len % 11) / f32(11.0)}
	return cond, uncond, 1
}

fn (t TinyTestTE) hidden_size() int {
	return t.hidden
}

struct TinyTestBackbone {
	kind core.DiffusionArch
}

fn (b TinyTestBackbone) predict(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int, controls [][]f32) ![]f32 {
	_ = cond_len
	_ = width
	_ = height
	_ = controls
	bias := if cond.len > 0 { cond[0] } else { f32(0.0) }
	mut out := []f32{len: latent.len}
	for i, v in latent {
		out[i] = v * f32(0.25) + bias * sigma
	}
	return out
}

fn (b TinyTestBackbone) arch() core.DiffusionArch {
	return b.kind
}

struct TinyTestVae {
	factor int = 16
}

fn (v TinyTestVae) encode(pixels []u8, width int, height int, channels int) !([]f32, int, int) {
	lw := width / v.factor
	lh := height / v.factor
	mut lat := []f32{len: lw * lh * 4}
	for i := 0; i < lat.len; i++ {
		pi := (i * channels) % pixels.len
		lat[i] = f32(pixels[pi]) / f32(255.0)
	}
	return lat, lw, lh
}

fn (v TinyTestVae) decode(latent []f32, latent_w int, latent_h int, output_channels int) ![]u8 {
	w := latent_w * v.factor
	h := latent_h * v.factor
	mut out := []u8{len: w * h * output_channels}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			li := ((y / v.factor) * latent_w + (x / v.factor)) % latent.len
			val := latent[li]
			mut b := int(val * 64.0 + 128.0)
			if b < 0 {
				b = 0
			}
			if b > 255 {
				b = 255
			}
			base := (y * w + x) * output_channels
			out[base] = u8(b)
			out[base + 1] = u8((b + x) & 0xff)
			out[base + 2] = u8((b + y) & 0xff)
			if output_channels == 4 {
				out[base + 3] = 200
			}
		}
	}
	return out
}

fn (v TinyTestVae) spatial_factor() int {
	return v.factor
}

fn make_temp_dir(tag string) string {
	d := os.join_path(os.temp_dir(), 'esv_diff_engine_${tag}_${os.getpid()}')
	os.rmdir_all(d) or {}
	os.mkdir_all(d) or { panic(err) }
	return d
}

fn write_text_file(path string, content string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	os.write_file(path, content) or { panic(err) }
}

fn write_dummy_bytes(path string, size int) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	buf := []u8{len: size, init: u8(0x41)}
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_detect_diffusion_arch_all_7_and_default_deny() {
	root := make_temp_dir('arch7')
	defer {
		os.rmdir_all(root) or {}
	}
	cases := [
		['q21', 'model_index.json', '{"_class_name":"QwenImage21Pipeline","in_channels":64}',
			'qwen_image_21'],
		['qv1', 'model_index.json', '{"_class_name":"QwenImagePipeline","in_channels":16}',
			'qwen_image_v1'],
		['fx1', 'model_index.json', '{"_class_name":"FluxPipeline"}', 'flux1'],
		['fx2', 'transformer_config.json', '{"architecture":"flux2_dit","in_channels":16}', 'flux2'],
		['s35', 'model_index.json', '{"_class_name":"StableDiffusion3Pipeline"}', 'sd35'],
		['sxl', 'model_index.json', '{"_class_name":"StableDiffusionXLPipeline"}', 'sdxl'],
		['s15', 'config.json', '{"model_type":"sd15","in_channels":4,"cross_attention_dim":768}',
			'sd15'],
		['qnt', 'quantization.json', '{"transformer_config":{"architecture":"sd3.5"}}', 'sd35'],
	]
	for c in cases {
		d := os.join_path(root, c[0])
		write_text_file(os.join_path(d, c[1]), c[2])
		got := detect_diffusion_arch(d) or { panic('failed for ${c[0]}: ${err}') }
		assert got.str() == c[3], 'case ${c[0]} expected ${c[3]}, got ${got.str()}'
	}
	// Recognize FLUX.3 Image Klein EXL3 natively as DiffusionArch.flux3_klein.
	fx3 := os.join_path(root, 'fx3_klein')
	write_text_file(os.join_path(fx3, 'transformer_config.json'), '{"_class_name":"Flux3Transformer2DModel","in_channels":128,"cond_in_channels":128,"axes_dims_rope":[32,32,32,32]}')
	assert detect_diffusion_arch_name(fx3)! == 'flux3_klein'
	assert detect_diffusion_arch(fx3)! == .flux3_klein

	// Default-DENY on missing and unrecognized dirs
	if _ := detect_diffusion_arch(os.join_path(root, 'does_not_exist')) {
		assert false, 'missing dir must fail'
	}
	unk := os.join_path(root, 'mystery')
	write_text_file(os.join_path(unk, 'config.json'), '{"foo":"bar"}')
	if _ := detect_diffusion_arch(unk) {
		assert false, 'unknown arch must fail'
	}
}

fn test_hot_swap_shared_component_reuse_and_unload() {
	root := make_temp_dir('hotswap')
	defer {
		os.rmdir_all(root) or {}
	}
	models_dir := os.join_path(root, 'models')
	m1 := os.join_path(models_dir, 'qwen_21_base')
	m2 := os.join_path(models_dir, 'qwen_21_turbo')
	m3 := os.join_path(models_dir, 'sdxl_alt')

	te_cfg := '{"hidden_size":3584,"model_type":"qwen_vl"}'
	vae_cfg := '{"in_channels":64,"out_channels":4}'
	write_text_file(os.join_path(m1, 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}')
	write_text_file(os.join_path(m1, 'text_encoder', 'config.json'), te_cfg)
	write_text_file(os.join_path(m1, 'vae', 'config.json'), vae_cfg)
	write_dummy_bytes(os.join_path(m1, 'backbone.safetensors'), 2048)

	write_text_file(os.join_path(m2, 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}')
	write_text_file(os.join_path(m2, 'text_encoder', 'config.json'), te_cfg)
	write_text_file(os.join_path(m2, 'vae', 'config.json'), vae_cfg)
	write_dummy_bytes(os.join_path(m2, 'backbone.safetensors'), 1024)

	write_text_file(os.join_path(m3, 'model_index.json'), '{"_class_name":"StableDiffusionXLPipeline"}')
	write_text_file(os.join_path(m3, 'text_encoder', 'config.json'), '{"model_type":"clip"}')
	write_text_file(os.join_path(m3, 'vae', 'config.json'), '{"in_channels":4}')
	write_dummy_bytes(os.join_path(m3, 'backbone.safetensors'), 1024)

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        models_dir
		vram_budget_bytes: 16384
	})
	rep := eng.refresh_assets()!
	assert rep.models_count == 3

	st1 := eng.load_model('qwen_21_base')!
	assert st1.loaded && st1.arch == 'qwen_image_21'
	assert st1.loaded_components == 3 && st1.reused_components == 0

	// Swap to Turbo variant sharing exact TE & VAE configs: 2 reused, only backbone loaded!
	st2 := eng.load_model('qwen_21_turbo')!
	assert st2.loaded && st2.arch == 'qwen_image_21'
	assert st2.reused_components == 2, 'expected TE+VAE reused, got ${st2.reused_components}'
	assert st2.loaded_components == 1, 'expected only backbone loaded, got ${st2.loaded_components}'
	assert st2.evicted_components == 1, 'expected old backbone evicted, got ${st2.evicted_components}'

	// Switching to unrelated SDXL model must load new components cleanly.
	st3 := eng.load_model('sdxl_alt')!
	assert st3.loaded && st3.arch == 'sdxl' && st3.loaded_components == 3

	// Failed load_model (missing & invalid arch) must fail closed and preserve active state.
	write_text_file(os.join_path(models_dir, 'bad_arch', 'config.json'), '{"foo":"bar"}')
	before_rb := eng.health_summary()
	before_leases := eng.active_leases.len
	if _ := eng.load_model('does_not_exist') {
		assert false, 'missing model must fail'
	}
	if _ := eng.load_model('bad_arch') {
		assert false, 'invalid arch must fail'
	}
	after_rb := eng.health_summary()
	assert after_rb.active_model == 'sdxl_alt' && after_rb.active_arch == 'sdxl'
	assert eng.has_active_model && eng.active_leases.len == before_leases
	assert after_rb.resident_bytes == before_rb.resident_bytes

	// Default-DENY unloading a non-active model
	if _ := eng.unload_model('qwen_21_base') {
		assert false, 'unloading inactive model must fail'
	}
	eng.unload_model('sdxl_alt')!
	after_u := eng.health_summary()
	assert !eng.has_active_model && after_u.active_model == '' && after_u.active_arch == ''
	assert eng.active_leases.len == 0 && after_u.resident_bytes == 0
	assert after_u.lora_resident_bytes == 0 && after_u.controlnet_resident_bytes == 0
	assert after_u.evict_count > before_rb.evict_count
}

fn test_lru_lora_controlnet_and_mtime_refresh() {
	root := make_temp_dir('lru_refresh')
	defer {
		os.rmdir_all(root) or {}
	}
	lora_dir := os.join_path(root, 'loras')
	cn_dir := os.join_path(root, 'controlnets')
	emb_dir := os.join_path(root, 'embeddings')
	models_dir := os.join_path(root, 'models')
	os.mkdir_all(emb_dir) or { panic(err) }
	os.mkdir_all(models_dir) or { panic(err) }

	style_a_path := os.join_path(lora_dir, 'style_a.safetensors')
	write_minimal_lora_safetensors(style_a_path)
	write_minimal_lora_safetensors(os.join_path(lora_dir, 'style_b.safetensors'))
	write_minimal_lora_safetensors(os.join_path(lora_dir, 'style_c.safetensors'))
	lora_sz := os.file_size(style_a_path)
	write_dummy_bytes(os.join_path(cn_dir, 'canny_v1.safetensors'), 150)
	write_dummy_bytes(os.join_path(cn_dir, 'scribble_v1.safetensors'), 150)

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		embeddings_dir:         emb_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      4096
		lora_cache_bytes:       lora_sz * 2 + 20
		controlnet_cache_bytes: 200
	})
	rep1 := eng.refresh_assets()!
	assert rep1.loras_count == 3
	assert rep1.controlnets_count == 2
	assert rep1.residency_changed == 5

	// Touch 3 LoRAs with budget fitting only 2 -> oldest evicted.
	eng.touch_lora('style_a')!
	eng.touch_lora('style_b')!
	eng.touch_lora('style_c')!
	h1 := eng.health_summary()
	assert h1.lora_resident_bytes == lora_sz * 2
	assert h1.evict_count >= 1

	// Touch 2 ControlNets with budget fitting only 1 -> oldest evicted.
	eng.touch_controlnet('canny_v1')!
	eng.touch_controlnet('scribble_v1')!
	h2 := eng.health_summary()
	assert h2.controlnet_resident_bytes == 150
	assert h2.evict_count >= 2

	// Add a new model on disk and refresh with zero restart.
	m_new := os.join_path(models_dir, 'flux_live')
	write_text_file(os.join_path(m_new, 'model_index.json'), '{"_class_name":"FluxPipeline"}')
	rep2 := eng.refresh_assets()!
	assert rep2.models_count == 1
	assert rep2.residency_changed >= 1
	assert eng.list_samplers().len == 7
	assert eng.list_samplers()[0].schedulers.contains('flow_map_klein')
	assert eng.list_presets().len == 3
	assert eng.list_preprocessors().len == 15
	assert eng.list_models().len == 1
	assert eng.list_loras().len == 3
	assert eng.list_embeddings().len == 0
	assert eng.list_controlnets().len == 2
	eng.register_backend('custom_test_arch', RegisteredBackend{
		arch:        .flux3_klein
		name:        'custom_test_arch'
		generate_fn: fn (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = plan
			_ = seed
			_ = init_image
			_ = mask
			_ = control_maps
			_ = strength
			_ = mask_feather
			return error('unloaded test backend')
		}
	})!
	assert eng.list_models().len == 2
}

fn test_stateless_preprocess_generate_edit_and_zero_disk_writes() {
	root := make_temp_dir('gen_edit')
	defer {
		os.rmdir_all(root) or {}
	}
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        root
		vram_budget_bytes: 1024 * 1024
	})
	te := TinyTestTE{
		hidden: 4
	}
	bb_q21 := TinyTestBackbone{
		kind: .qwen_image_21
	}
	bb_sdxl := TinyTestBackbone{
		kind: .sdxl
	}
	vae := TinyTestVae{
		factor: 16
	}
	eng.register_pipeline_components('qwen21_mem', .qwen_image_21, te, bb_q21, vae)!
	eng.register_pipeline_components('sdxl_mem', .sdxl, te, bb_sdxl, vae)!

	// Build an in-memory 64x64 RGBA test PNG and preprocess statelessly.
	mut rgba := []u8{len: 64 * 64 * 4}
	for y := 0; y < 64; y++ {
		for x := 0; x < 64; x++ {
			i := (y * 64 + x) * 4
			v := if x > 20 && x < 44 && y > 20 && y < 44 { u8(255) } else { u8(0) }
			rgba[i] = v
			rgba[i + 1] = v
			rgba[i + 2] = v
			rgba[i + 3] = 255
		}
	}
	src_png := imaging.encode_image(rgba, 64, 64, 4, .png, 100, 1)!
	src_b64 := base64.encode(src_png.data)

	prev := eng.preprocess_image(src_b64, .canny, core.PreprocParams{})!
	assert prev.mime_type == 'image/png' && prev.width == 64 && prev.height == 64
	assert prev.channels == 3

	// Generate RGBA transparent PNG via canonical workflow plan.
	gen_res := eng.generate(&core.ImageGenRequest{
		model:                  'qwen21_mem'
		prompt:                 'minimal test emblem'
		width:                  64
		height:                 64
		steps:                  2
		cfg_scale:              1.5
		sampler:                .dpmpp_2m
		scheduler:              .flow_match_turbo
		seed:                   7
		output_format:          .png
		background:             .transparent
		return_control_preview: true
		controlnets:            [
			core.ControlNetUnit{
				model:        'canny'
				image_b64:    src_b64
				preprocessor: .scribble
				weight:       0.8
			},
		]
	})!
	assert gen_res.stateless
	assert gen_res.images.len == 1
	assert gen_res.images[0].channels == 4
	assert gen_res.images[0].mime_type == 'image/png'
	assert gen_res.control_previews.len == 1

	// Edit (inpaint with mask) via canonical edit workflow plan.
	edit_res := eng.edit(core.ImageEditRequest{
		base:      core.ImageGenRequest{
			model:     'qwen21_mem'
			prompt:    'refined center'
			width:     64
			height:    64
			steps:     2
			cfg_scale: 1.0
			seed:      9
		}
		image_b64: src_b64
		mask_b64:  src_b64
		strength:  0.6
	})!
	assert edit_res.stateless && edit_res.images.len == 1
	decoded_edit := imaging.decode_image(edit_res.images[0].data)!
	assert decoded_edit.width == 64 && decoded_edit.height == 64

	// Default-DENY: transparent background on SDXL must fail.
	if _ := eng.generate(&core.ImageGenRequest{
		model:      'sdxl_mem'
		prompt:     'fail rgba'
		width:      64
		height:     64
		steps:      2
		background: .transparent
	}) {
		assert false, 'transparent background on SDXL must be rejected'
	}

	// Default-DENY: unknown model without weights/backend must fail.
	if _ := eng.generate(&core.ImageGenRequest{
		model:  'missing_weights_model'
		prompt: 'fail'
		width:  64
		height: 64
		steps:  2
	}) {
		assert false, 'missing model must be rejected'
	}

	// Verify ZERO image files written to models_dir!
	entries := os.ls(root)!
	assert entries.len == 0, 'stateless engine must write zero files to disk, found ${entries}'

	sum := eng.health_summary()
	assert sum.generations_total == 1
	assert sum.edits_total == 1
	assert sum.preprocesses_total == 2
	assert sum.errors_total >= 2
}

fn test_nested_quant_dir_discovery_qwen_and_flux3() {
	root := make_temp_dir('nested_5bit')
	defer {
		os.rmdir_all(root) or {}
	}
	models_dir := os.join_path(root, 'models')

	qdir := os.join_path(models_dir, 'Qwen-Image-2.1-Turbo-EXL3-5bit')
	write_text_file(os.join_path(qdir, '5bit', 'quantization.json'), '{"format":"exl3","bits":5,"layers":[]}')
	write_text_file(os.join_path(qdir, '5bit', 'transformer_config.json'), '{"_class_name":"QwenImageTransformer2DModel","in_channels":64}')
	write_text_file(os.join_path(qdir, 'vae', 'config.json'), '{"in_channels":64,"out_channels":4}')
	assert gpu_pipeline.resolve_nested_quant_dir(qdir) == os.join_path(qdir, '5bit')
	assert has_diffusion_runtime_manifest(qdir)
	assert detect_diffusion_arch_name(qdir)! == 'qwen_image_21'
	assert detect_diffusion_arch(qdir)! == .qwen_image_21

	fdir := os.join_path(models_dir, 'FLUX.3-Image-Klein-EXL3')
	write_text_file(os.join_path(fdir, '5bit', 'quantization.json'), '{"transformer_config":{"_class_name":"Flux3Transformer2DModel","in_channels":128}}')
	write_text_file(os.join_path(fdir, 'vae', 'config.json'), '{"in_channels":16,"out_channels":3}')
	assert gpu_pipeline.resolve_nested_quant_dir(fdir) == os.join_path(fdir, '5bit')
	assert has_diffusion_runtime_manifest(fdir)
	assert detect_diffusion_arch_name(fdir)! == 'flux3_klein'
	assert detect_diffusion_arch(fdir)! == .flux3_klein

	q4 := os.join_path(root, 'Qwen-Image-2.1-Turbo-EXL3-4bit')
	write_text_file(os.join_path(q4, '4bit', 'quantization.json'), '{"format":"exl3","bits":4,"layers":[]}')
	assert gpu_pipeline.resolve_nested_quant_dir(q4) == os.join_path(q4, '4bit')
	assert detect_diffusion_arch(q4)! == .qwen_image_21

	f3 := os.join_path(root, 'flux3_nested_3bit')
	write_text_file(os.join_path(f3, '3bit', 'transformer_config.json'), '{"in_channels":128,"cond_in_channels":128}')
	assert gpu_pipeline.resolve_nested_quant_dir(f3) == ''
	assert has_diffusion_runtime_manifest(f3)
	assert detect_diffusion_arch(f3)! == .flux3_klein

	empty_dir := os.join_path(root, 'empty_model')
	os.mkdir_all(empty_dir) or { panic(err) }
	assert gpu_pipeline.resolve_nested_quant_dir(empty_dir) == ''
	assert !has_diffusion_runtime_manifest(empty_dir)

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        models_dir
		vram_budget_bytes: 64 * 1024
	})
	_ = eng.refresh_assets()!
	models := eng.list_models()
	assert models.len == 2
	mut saw_qwen := false
	mut saw_flux3 := false
	for m in models {
		if m.name == 'Qwen-Image-2.1-Turbo-EXL3-5bit' {
			assert m.arch == 'qwen_image_21'
			saw_qwen = true
		}
		if m.name == 'FLUX.3-Image-Klein-EXL3' {
			assert m.arch == 'flux3_klein'
			saw_flux3 = true
		}
	}
	assert saw_qwen && saw_flux3
}

fn write_minimal_lora_safetensors(path string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	hdr_json := '{"model.blocks.0.attn.qkv.lora_A.weight":{"dtype":"F32","shape":[1,2],"data_offsets":[0,8]},"model.blocks.0.attn.qkv.lora_B.weight":{"dtype":"F32","shape":[2,1],"data_offsets":[8,16]}}'
	hdr := hdr_json.bytes()
	mut buf := []u8{len: 8 + hdr.len + 16}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr.len))
	for i, b in hdr {
		buf[8 + i] = b
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_gpu_lora_cache_eviction_and_idempotent_unload() {
	root := make_temp_dir('gpu_adapter_lru')
	defer {
		os.rmdir_all(root) or {}
	}
	models_dir := os.join_path(root, 'models')
	lora_dir := os.join_path(root, 'loras')
	cn_dir := os.join_path(root, 'controlnets')
	os.mkdir_all(models_dir) or { panic(err) }
	os.mkdir_all(lora_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }

	m_dir := os.join_path(models_dir, 'dummy_qwen')
	write_text_file(os.join_path(m_dir, 'model_index.json'), '{"_class_name":"QwenImage21Pipeline","in_channels":64}')
	valid_lora := os.join_path(lora_dir, 'valid.safetensors')
	write_minimal_lora_safetensors(valid_lora)
	bad_lora := os.join_path(lora_dir, 'bad.safetensors')
	write_text_file(bad_lora, 'not a safetensors file')

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:             models_dir
		lora_dir:               lora_dir
		controlnet_dir:         cn_dir
		vram_budget_bytes:      64 * 1024
		lora_cache_bytes:       220
		controlnet_cache_bytes: 200
	})
	null_stream := cuda.Stream(unsafe { nil })

	no_pins := map[string]bool{}
	if _ := eng.load_gpu_lora_cached_pinned('', valid_lora, no_pins, null_stream) {
		assert false, 'empty lora name must fail'
	}
	if _ := eng.load_gpu_lora_cached_pinned('missing', os.join_path(lora_dir, 'missing.safetensors'), no_pins, null_stream) {
		assert false, 'missing lora file must fail'
	}
	if _ := eng.load_gpu_lora_cached_pinned('bad', bad_lora, no_pins, null_stream) {
		assert false, 'corrupt lora safetensors must fail'
	}
	$if !cuda ? {
		if _ := eng.load_gpu_lora_cached_pinned('valid', valid_lora, no_pins, null_stream) {
			assert false, 'CPU-only build must reject GPU lora upload'
		}
		assert eng.gpu_lora_cache.len == 0
	}

	// Verify LRU budget eviction across both GPU LoRA and ControlNet caches
	// using zero-pointer metadata-only entries (safe on CPU without CUDA).
	eng.gpu_lora_cache['l1'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 100
	}
	eng.lora_lru['l1'] = CachedAssetMeta{
		size_bytes: 100
		seq:        1
	}
	eng.gpu_lora_cache['l2'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 100
	}
	eng.lora_lru['l2'] = CachedAssetMeta{
		size_bytes: 100
		seq:        2
	}
	eng.gpu_lora_cache['l3'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 100
	}
	eng.lora_lru['l3'] = CachedAssetMeta{
		size_bytes: 100
		seq:        3
	}
	eng.gpu_controlnet_cache['c1'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 150
	}
	eng.controlnet_lru['c1'] = CachedAssetMeta{
		size_bytes: 150
		seq:        1
	}
	eng.gpu_controlnet_cache['c2'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 150
	}
	eng.controlnet_lru['c2'] = CachedAssetMeta{
		size_bytes: 150
		seq:        2
	}

	eng.evict_idle_gpu_adapters()
	assert 'l1' !in eng.gpu_lora_cache
	assert 'l2' in eng.gpu_lora_cache && 'l3' in eng.gpu_lora_cache
	assert 'c1' !in eng.gpu_controlnet_cache
	assert 'c2' in eng.gpu_controlnet_cache

	// Load and unload must clear every cached GPU runtime and adapter map cleanly.
	_ = eng.refresh_assets()!
	_ = eng.load_model('dummy_qwen')!
	eng.unload_model('dummy_qwen')!
	assert eng.active_qwen_rt == unsafe { nil }
	assert eng.active_multi_rt == unsafe { nil }
	assert eng.active_gpu_weights == unsafe { nil }
	assert eng.active_gpu_backend_model == ''
	assert eng.gpu_lora_cache.len == 0
	assert eng.gpu_controlnet_cache.len == 0
	assert eng.lora_lru.len == 0
	assert eng.controlnet_lru.len == 0

	// Repeated unload fails cleanly and leaves caches empty (idempotent cleanup).
	if _ := eng.unload_model('') {
		assert false, 'second unload must fail when no model is active'
	}
	free_all_gpu_resources(mut eng)
	assert eng.gpu_lora_cache.len == 0 && eng.gpu_controlnet_cache.len == 0
}

@[heap]
struct EngineCbTestState {
mut:
	cancel_now bool
	events     []string
}

const global_engine_cb_state = &EngineCbTestState{}

fn eng_cb_cancel() bool {
	return global_engine_cb_state.cancel_now
}

fn eng_cb_progress(active bool, step int, total int, pct f64) {
	_ = pct
	mut st := unsafe { global_engine_cb_state }
	st.events << '${active}:${step}/${total}'
}

fn test_engine_set_callbacks_and_evict_adapter() {
	root := make_temp_dir('cb_and_evict')
	defer {
		os.rmdir_all(root) or {}
	}
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        root
		vram_budget_bytes: 1024 * 1024
	})
	te := TinyTestTE{
		hidden: 4
	}
	bb := TinyTestBackbone{
		kind: .sdxl
	}
	vae := TinyTestVae{
		factor: 8
	}
	eng.register_pipeline_components('sdxl_cb', .sdxl, te, bb, vae)!

	mut st := unsafe { global_engine_cb_state }
	st.cancel_now = false
	st.events = []string{}
	eng.set_callbacks(eng_cb_cancel, eng_cb_progress)

	// Normal generation fires active then terminal progress callbacks.
	ok_res := eng.generate(&core.ImageGenRequest{
		model:  'sdxl_cb'
		prompt: 'mountain lake'
		width:  64
		height: 64
		steps:  1
		n:      2
	})!
	assert ok_res.images.len == 2
	assert st.events.len == 3
	assert st.events[0] == 'true:0/2'
	assert st.events[1] == 'true:1/2'
	assert st.events[2] == 'false:2/2'

	// Cooperative cancellation aborts generate and notifies progress_cb(false, ...).
	st.cancel_now = true
	st.events = []string{}
	mut cancelled := false
	_ = eng.generate(&core.ImageGenRequest{
		model:  'sdxl_cb'
		prompt: 'cancel me'
		width:  64
		height: 64
		steps:  1
		n:      2
	}) or {
		cancelled = true
		ImageGenResult{}
	}
	assert cancelled
	assert st.events.len == 1 && st.events[0] == 'false:0/2'

	// Clearing callbacks restores uninterrupted generation with zero further events.
	st.events = []string{}
	eng.set_callbacks(unsafe { nil }, unsafe { nil })
	after_clear := eng.generate(&core.ImageGenRequest{
		model:  'sdxl_cb'
		prompt: 'cleared'
		width:  64
		height: 64
		steps:  1
		n:      1
	})!
	assert after_clear.images.len == 1
	assert st.events.len == 0

	// evict_adapter clears LoRA (with + without .safetensors), bumps lora_epoch,
	// clears ControlNet, removes embeddings, and ignores blank/unknown kinds safely.
	eng.gpu_lora_cache['style_a'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 64
	}
	eng.lora_lru['style_a'] = CachedAssetMeta{
		size_bytes: 64
		seq:        1
	}
	eng.gpu_lora_cache['style_b.safetensors'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 64
	}
	eng.lora_lru['style_b.safetensors'] = CachedAssetMeta{
		size_bytes: 64
		seq:        2
	}
	eng.gpu_controlnet_cache['cn_depth'] = &gpu_weights.GpuModelWeights{
		total_vram_bytes: 128
	}
	eng.controlnet_lru['cn_depth'] = CachedAssetMeta{
		size_bytes: 128
		seq:        1
	}
	eng.embeddings.entries['my_ti'] = core.LoadedEmbedding{
		name:    'my_ti'
		trigger: 'my_ti'
	}

	epoch0 := eng.lora_epoch
	eng.evict_adapter('lora', '  ')
	assert eng.lora_epoch == epoch0
	assert 'style_a' in eng.gpu_lora_cache
	eng.evict_adapter('unknown_kind', 'style_a')
	assert eng.lora_epoch == epoch0
	assert 'style_a' in eng.gpu_lora_cache

	eng.evict_adapter('lora', 'style_a.safetensors')
	assert eng.lora_epoch == epoch0 + 1
	assert 'style_a' !in eng.gpu_lora_cache && 'style_a' !in eng.lora_lru
	assert 'style_b.safetensors' in eng.gpu_lora_cache

	eng.evict_adapter('loras', 'style_b.safetensors')
	assert eng.lora_epoch == epoch0 + 2
	assert 'style_b.safetensors' !in eng.gpu_lora_cache

	eng.evict_adapter('controlnet', 'cn_depth.safetensors')
	assert 'cn_depth' !in eng.gpu_controlnet_cache && 'cn_depth' !in eng.controlnet_lru

	eng.evict_adapter('embedding', 'my_ti.safetensors')
	assert eng.embeddings.get('my_ti') == none
}

fn make_test_gpu_weights_by_value(ws_bytes u64, vram_bytes u64) gpu_weights.GpuModelWeights {
	return gpu_weights.GpuModelWeights{
		arch:             .qwen_image_21
		workspace_bytes:  ws_bytes
		total_vram_bytes: vram_bytes
	}
}

fn make_test_qwen_rt_by_value(model_dir string) gpu_pipeline.GpuQwenImageRuntime {
	return gpu_pipeline.GpuQwenImageRuntime{
		arch:        .qwen_image_21
		model_dir:   model_dir
		dit_weights: &gpu_weights.GpuModelWeights{}
	}
}

fn make_test_multi_rt_by_value(model_path string) gpu_pipeline.GpuMultiArchRuntime {
	return gpu_pipeline.GpuMultiArchRuntime{
		arch:             .flux3_klein
		model_path:       model_path
		backbone_weights: &gpu_weights.GpuModelWeights{}
	}
}

fn test_engine_active_gpu_pointer_ownership_no_copy_loss() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        make_temp_dir('ptr_own')
		vram_budget_bytes: 1024 * 1024
	})
	defer {
		os.rmdir_all(eng.cfg.models_dir) or {}
	}

	gw_val := make_test_gpu_weights_by_value(4096, 8192)
	eng.active_gpu_weights = &gpu_weights.GpuModelWeights{
		...gw_val
	}
	qw_val := make_test_qwen_rt_by_value('/tmp/qwen_ptr_test')
	eng.active_qwen_rt = &gpu_pipeline.GpuQwenImageRuntime{ ...qw_val }
	mr_val := make_test_multi_rt_by_value('/tmp/multi_ptr_test')
	eng.active_multi_rt = &gpu_pipeline.GpuMultiArchRuntime{ ...mr_val }

	gw_ptr0 := voidptr(eng.active_gpu_weights)
	qw_ptr0 := voidptr(eng.active_qwen_rt)
	mr_ptr0 := voidptr(eng.active_multi_rt)
	assert gw_ptr0 != unsafe { nil }
	assert qw_ptr0 != unsafe { nil }
	assert mr_ptr0 != unsafe { nil }

	// Mutating active GPU pointers through a closure must persist identically on eng.
	mutate_fn := fn [mut eng] (delta u64) (voidptr, voidptr, voidptr) {
		if eng.active_gpu_weights != unsafe { nil } {
			mut gw := eng.active_gpu_weights
			gw.workspace_bytes += delta
			gw.total_vram_bytes += delta
		}
		if eng.active_qwen_rt != unsafe { nil } {
			mut qrt := eng.active_qwen_rt
			qrt.dit_weights.workspace_bytes += delta
		}
		if eng.active_multi_rt != unsafe { nil } {
			mut mrt := eng.active_multi_rt
			mrt.backbone_weights.workspace_bytes += delta
		}
		return voidptr(eng.active_gpu_weights), voidptr(eng.active_qwen_rt), voidptr(eng.active_multi_rt)
	}

	g1, q1, m1 := mutate_fn(1024)
	g2, q2, m2 := mutate_fn(2048)
	assert g1 == gw_ptr0 && g2 == gw_ptr0
	assert q1 == qw_ptr0 && q2 == qw_ptr0
	assert m1 == mr_ptr0 && m2 == mr_ptr0
	assert eng.active_gpu_weights.workspace_bytes == 4096 + 3072
	assert eng.active_gpu_weights.total_vram_bytes == 8192 + 3072
	assert eng.active_qwen_rt.dit_weights.workspace_bytes == 3072
	assert eng.active_multi_rt.backbone_weights.workspace_bytes == 3072

	free_all_gpu_resources(mut eng)
	assert eng.active_gpu_weights == unsafe { nil }
	assert eng.active_qwen_rt == unsafe { nil }
	assert eng.active_multi_rt == unsafe { nil }
}

fn write_incomplete_sd15_safetensors(path string) {
	parent := os.dir(path)
	os.mkdir_all(parent) or { panic(err) }
	hdr_json := '{"model.diffusion_model.input_blocks.0.0.weight":{"dtype":"BF16","shape":[4,4,3,3],"data_offsets":[0,288]}}'
	hdr := hdr_json.bytes()
	mut buf := []u8{len: 8 + hdr.len + 288}
	binary.little_endian_put_u64(mut buf[..8], u64(hdr.len))
	for i, b in hdr {
		buf[8 + i] = b
	}
	os.write_file_array(path, buf) or { panic(err) }
}

fn test_resolve_target_model_and_backend_autoload_and_fail_closed() {
	root := make_temp_dir('autoload_resolve')
	defer {
		os.rmdir_all(root) or {}
	}
	models_dir := os.join_path(root, 'models')
	sf_path := os.join_path(models_dir, 'incomplete_sd15.safetensors')
	write_incomplete_sd15_safetensors(sf_path)

	dir_nomf := os.join_path(models_dir, 'sd15_cold_nomf')
	write_text_file(os.join_path(dir_nomf, 'model_index.json'), '{"_class_name":"StableDiffusionPipeline"}')
	write_text_file(os.join_path(dir_nomf, 'text_encoder', 'config.json'), '{"model_type":"clip"}')
	write_text_file(os.join_path(dir_nomf, 'vae', 'config.json'), '{"in_channels":4}')
	write_dummy_bytes(os.join_path(dir_nomf, 'backbone.safetensors'), 1024)

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        models_dir
		vram_budget_bytes: 16384
	})
	rep := eng.refresh_assets()!
	assert rep.models_count == 2
	assert !eng.has_active_model

	// 1. Unknown model must still fail closed before load_model.
	mut got_missing := ''
	if _, _, _ := eng.resolve_target_model_and_backend('missing_model') {
		assert false, 'unknown model must fail'
	} else {
		got_missing = err.msg()
	}
	assert got_missing.contains('model not loaded / weights missing: missing_model'), 'unexpected error: ${got_missing}'

	// 2. Discovered single-file model absent from backend maps must invoke load_model first
	// and surface the loader error rather than backend-missing.
	mut got_sf_err := ''
	if _, _, _ := eng.resolve_target_model_and_backend('incomplete_sd15.safetensors') {
		assert false, 'incomplete single-file checkpoint must fail'
	} else {
		got_sf_err = err.msg()
	}
	assert got_sf_err.contains('checkpoint incomplete'), 'expected load_model error, got: ${got_sf_err}'
	assert !eng.has_active_model

	// 3. Discovered directory model whose load_model succeeds without registering a backend
	// must run load_model and still fail closed with backend-missing.
	mut got_nomf_err := ''
	if _, _, _ := eng.resolve_target_model_and_backend('sd15_cold_nomf') {
		assert false, 'model without registered backend must fail closed'
	} else {
		got_nomf_err = err.msg()
	}
	assert eng.has_active_model && eng.active_model == 'sd15_cold_nomf'
	assert got_nomf_err == 'model not loaded / backend weights missing for sd15_cold_nomf (arch=sd15)', 'unexpected error: ${got_nomf_err}'

	// 4. Registered backend fast path succeeds and switches active model cleanly.
	eng.register_pipeline_components('sdxl_fast', .sdxl, TinyTestTE{}, TinyTestBackbone{
		kind: .sdxl
	}, TinyTestVae{})!
	target, arch, be := eng.resolve_target_model_and_backend('sdxl_fast')!
	assert target == 'sdxl_fast'
	assert arch == .sdxl
	assert be.name == 'sdxl_fast'
	assert eng.active_model == 'sdxl_fast'
}

fn test_engine_prompt_schedule_cpu_step_switching() {
	te := TinyTestTE{
		hidden: 4
	}
	sched_plan := core.WorkflowPlan{
		prompt:          'short'
		negative_prompt: 'bad'
		prompt_schedule: [
			core.StepPromptEntry{
				step:   0
				prompt: 'short'
			},
			core.StepPromptEntry{
				step:   2
				prompt: 'much longer prompt'
			},
		]
		stages:          [
			core.WorkflowStage{
				kind:      .txt2img
				width:     64
				height:    64
				steps:     4
				cfg_scale: 1.0
				sampler:   .euler
				scheduler: .flow_match
			},
		]
	}
	mut cache, uncond, uncond_len := prepare_stage_prompt_cond(&sched_plan, 4, te)!
	assert uncond.len == 4 && uncond_len == 1
	c0, l0 := cache.cond_for_step(0, &sched_plan, te)!
	c1, l1 := cache.cond_for_step(1, &sched_plan, te)!
	c2, l2 := cache.cond_for_step(2, &sched_plan, te)!
	c3, l3 := cache.cond_for_step(3, &sched_plan, te)!
	assert l0 == 1 && l1 == 1 && l2 == 1 && l3 == 1
	assert c0 == c1 && c2 == c3 && c0 != c2

	// Verify CPU generation loop switches prompts end-to-end across steps.
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		vram_budget_bytes: 16384
	})
	eng.register_pipeline_components('sched_m', .qwen_image_21, te, TinyTestBackbone{
		kind: .qwen_image_21
	}, TinyTestVae{})!
	static_res := eng.generate(&core.ImageGenRequest{
		model:     'sched_m'
		prompt:    'short'
		width:     64
		height:    64
		steps:     4
		cfg_scale: 1.0
		seed:      123
		sampler:   .euler
		scheduler: .flow_match
	})!
	sched_res := eng.generate(&core.ImageGenRequest{
		model:     'sched_m'
		prompt:    '[short:much longer prompt:2]'
		width:     64
		height:    64
		steps:     4
		cfg_scale: 1.0
		seed:      123
		sampler:   .euler
		scheduler: .flow_match
	})!
	assert static_res.images.len == 1 && sched_res.images.len == 1
	assert static_res.images[0].data != sched_res.images[0].data
}

fn test_engine_tiled_tome_active_delta() {
	tokens := [
		f32(1.0),
		0.0,
		f32(0.95),
		0.05,
		f32(0.0),
		1.0,
		f32(0.05),
		0.95,
	]
	out0, len0 := apply_cond_cutoff_and_tome('a b c d', tokens, 4, unsafe { nil }, f32(0.0))!
	assert len0 == 4 && out0 == tokens

	out25, len25 := apply_cond_cutoff_and_tome('a b c d', tokens, 4, unsafe { nil }, f32(0.25))!
	assert len25 == 3 && out25.len == 6 && out25 != tokens
	mut finite_ok := true
	for v in out25 {
		if !core.is_finite_f32(v) {
			finite_ok = false
			break
		}
	}
	assert finite_ok

	if _, _ := apply_cond_cutoff_and_tome('a b c d', tokens, 4, unsafe { nil }, f32(0.9)) {
		assert false, 'out-of-range token_merge_ratio must fail closed'
	}
}

fn test_engine_edit_normalizes_rgba_non_aligned_init() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_edit_rgba_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	mut seen := []int{len: 3}
	eng.register_backend('rgba_edit_m', RegisteredBackend{
		arch:        .flux3_klein
		name:        'rgba_edit_m'
		generate_fn: fn [mut seen] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = mask
			_ = control_maps
			_ = strength
			_ = mask_feather
			src := init_image or { return error('expected init_image') }
			seen[0] = src.channels
			seen[1] = src.width
			seen[2] = src.height
			st := plan.stages[0]
			out := []u8{len: st.width * st.height * 3, init: 123}
			return imaging.encode_image(out, st.width, st.height, 3, plan.output_format,
				plan.output_compression, seed)
		}
	})!
	mut rgba := []u8{len: 40 * 56 * 4}
	for i := 0; i < 40 * 56; i++ {
		rgba[i * 4] = u8(30 + (i % 150))
		rgba[i * 4 + 1] = u8(60 + (i % 120))
		rgba[i * 4 + 2] = u8(90 + (i % 100))
		rgba[i * 4 + 3] = 200
	}
	src_png := imaging.encode_image(rgba, 40, 56, 4, .png, 100, 1)!
	src_b64 := base64.encode(src_png.data)
	res := eng.edit(core.ImageEditRequest{
		base:         core.ImageGenRequest{
			model:     'rgba_edit_m'
			prompt:    'clean portrait'
			width:     64
			height:    64
			steps:     2
			cfg_scale: 1.0
			seed:      42
		}
		image_b64:    src_b64
		mask_b64:     src_b64
		inpaint_fill: .fill_blur
		strength:     0.75
	})!
	assert res.images.len == 1
	// Requested 64x64 target dimensions are honored rather than keeping 40x56 init dims.
	assert seen == [3, 64, 64], 'got seen=${seen}'
}

fn test_engine_edit_honors_target_dims_512_to_1024() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_edit_1024_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	mut got_init := []int{len: 2}
	mut got_mask := []int{len: 2}
	mut got_ctrl := []int{len: 2}
	mut got_stage := []int{len: 2}
	eng.register_backend('scale_edit_m', RegisteredBackend{
		arch:        .sd15
		name:        'scale_edit_m'
		generate_fn: fn [mut got_init, mut got_mask, mut got_ctrl, mut got_stage] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			_ = strength
			_ = mask_feather
			src := init_image or { return error('expected init_image') }
			m := mask or { return error('expected mask') }
			st := plan.stages[0]
			got_init[0] = src.width
			got_init[1] = src.height
			got_mask[0] = m.width
			got_mask[1] = m.height
			got_stage[0] = st.width
			got_stage[1] = st.height
			if control_maps.len > 0 {
				got_ctrl[0] = control_maps[0].width
				got_ctrl[1] = control_maps[0].height
			} else {
				got_ctrl[0] = 0
				got_ctrl[1] = 0
			}
			out := []u8{len: st.width * st.height * 3, init: u8(((u32(index) * u32(0x9e3779b1)) >> 16) ^ (u32(index) * u32(0x45d9f3b)))}
			return imaging.encode_image(out, st.width, st.height, 3, plan.output_format,
				plan.output_compression, seed)
		}
	})!
	init_rgb := []u8{len: 512 * 512 * 3, init: u8(((u32(index) * u32(0x9e3779b1)) >> 16) ^ (u32(index) * u32(0x45d9f3b)))}
	init_png := imaging.encode_image(init_rgb, 512, 512, 3, .png, 100, 1)!
	init_b64 := base64.encode(init_png.data)
	// Small centered mask so inpaint_full_res activates cropping below 1024x1024.
	mut mask_rgb := []u8{len: 512 * 512 * 3, init: 0}
	for y := 220; y < 292; y++ {
		for x := 220; x < 292; x++ {
			off := (y * 512 + x) * 3
			mask_rgb[off] = 255
			mask_rgb[off + 1] = 255
			mask_rgb[off + 2] = 255
		}
	}
	mask_png := imaging.encode_image(mask_rgb, 512, 512, 3, .png, 100, 1)!
	mask_b64 := base64.encode(mask_png.data)

	// 1. inpaint_full_res=false: init, mask, control map, stage, and output must all be 1024x1024.
	r_full := eng.edit(core.ImageEditRequest{
		base:             core.ImageGenRequest{
			model:       'scale_edit_m'
			prompt:      'upscale edit'
			width:       1024
			height:      1024
			steps:       2
			cfg_scale:   7.0
			seed:        7
			controlnets: [
				core.ControlNetUnit{
					model:        'canny'
					image_b64:    init_b64
					preprocessor: .canny
					weight:       0.7
				},
			]
		}
		image_b64:        init_b64
		mask_b64:         mask_b64
		inpaint_full_res: false
		strength:         0.75
	})!
	assert r_full.images[0].width == 1024 && r_full.images[0].height == 1024
	assert got_init == [1024, 1024]
	assert got_mask == [1024, 1024]
	assert got_ctrl == [1024, 1024]
	assert got_stage == [1024, 1024]

	// 2. inpaint_full_res=true: crop box is computed in 1024x1024 space, composited output is 1024x1024.
	r_crop := eng.edit(core.ImageEditRequest{
		base:                     core.ImageGenRequest{
			model:       'scale_edit_m'
			prompt:      'upscale full res crop edit'
			width:       1024
			height:      1024
			steps:       2
			cfg_scale:   7.0
			seed:        8
			controlnets: [
				core.ControlNetUnit{
					model:        'canny'
					image_b64:    init_b64
					preprocessor: .canny
					weight:       0.7
				},
			]
		}
		image_b64:                init_b64
		mask_b64:                 mask_b64
		inpaint_full_res:         true
		inpaint_full_res_padding: 16
		strength:                 0.75
	})!
	assert r_crop.images[0].width == 1024 && r_crop.images[0].height == 1024
	assert got_init[0] < 1024 && got_init[1] < 1024
	assert got_ctrl == got_init
	assert got_stage == got_init
	assert got_mask == got_init
}

fn test_engine_single_feather_contract_and_gen_fn_guards() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_feather_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	mut seen_feather := [-1]
	eng.register_backend('feather_probe', RegisteredBackend{
		name:        'feather_probe'
		arch:        .sd15
		generate_fn: fn [mut seen_feather] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
			seen_feather[0] = mask_feather
			w := if plan.stages.len > 0 { plan.stages[0].width } else { 8 }
			h := if plan.stages.len > 0 { plan.stages[0].height } else { 8 }
			return imaging.encode_image([]u8{len: w * h * 3, init: u8(128)}, w, h, 3, .png, 90, seed)
		}
	})!
	img_b64 := base64.encode(imaging.encode_png([]u8{len: 8 * 8 * 3, init: u8(64)}, 8, 8, 3) or {
		panic(err)
	})
	mask_b64 := base64.encode(imaging.encode_png([]u8{len: 8 * 8 * 3, init: u8(255)}, 8, 8, 3) or {
		panic(err)
	})
	_ = eng.edit(core.ImageEditRequest{
		base:         core.ImageGenRequest{
			model:  'feather_probe'
			prompt: 'single feather'
			width:  8
			height: 8
			steps:  2
		}
		image_b64:    img_b64
		mask_b64:     mask_b64
		mask_feather: 4
		strength:     0.5
	})!
	// engine.edit() pre-feathers once via process_inpaint_mask and must pass mask_feather=0.
	assert seen_feather[0] == 0

	// Verify register_pipeline_components rejects unsupported clip_skip & pag_scale!=0.0 loudly.
	mut eng2 := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_comp_guard_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	_, ch_nested, _ := extract_json_arch_signals('{"transformer_config":{"in_channels":16}}')
	_, ch_top, _ := extract_json_arch_signals('{"in_channels":4,"transformer_config":{"in_channels":16}}')
	assert ch_nested == 16 && ch_top == 4
	if _ := eng2.register_pipeline_components('   ', .sd15, TinyTestTE{}, TinyTestBackbone{
		kind: .sd15
	}, TinyTestVae{}) {
		assert false, 'empty model_name must fail loudly'
	}
	eng2.register_pipeline_components('comp_guard', .sd15, TinyTestTE{}, TinyTestBackbone{
		kind: .sd15
	}, TinyTestVae{})!
	if _ := eng2.generate(&core.ImageGenRequest{
		model:     'comp_guard'
		prompt:    'bad clip_skip'
		width:     16
		height:    16
		steps:     2
		cfg_scale: 1.5
		clip_skip: 2
	}) {
		assert false, 'unsupported clip_skip=2 must fail loudly'
	}
	if _ := eng2.generate(&core.ImageGenRequest{
		model:         'comp_guard'
		prompt:        'bad pag'
		width:         16
		height:        16
		steps:         2
		cfg_scale:     1.5
		guidance_mode: .pag
		pag_scale:     1.0
	}) {
		assert false, 'unsupported guidance_mode=pag must fail loudly'
	}
}

// Test: test_inpaint_full_res_color_match_uses_unfilled_ref
// Purpose: Verify engine.edit() matches generated colors against the un-filled source crop
// (not work_init after apply_inpaint_fill) when inpaint_full_res and color_match are enabled.
fn test_inpaint_full_res_color_match_uses_unfilled_ref() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_cm_ref_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	eng.register_backend('cm_ref_probe', RegisteredBackend{
		name:        'cm_ref_probe'
		arch:        .qwen_image_21
		generate_fn: fn (_ core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, _ ?core.DecodedPixels, _ []core.EncodedImage, _ f32, _ int) !core.EncodedImage {
			init_px := init_image or { return error('missing init_px') }
			// Return a mid-gray-varying patch so match_color_stats shifts mean toward ref_px.
			mut out := []u8{len: init_px.width * init_px.height * 3}
			for i := 0; i < init_px.width * init_px.height; i++ {
				v := u8(100 + (i % 41))
				out[i * 3] = v
				out[i * 3 + 1] = v
				out[i * 3 + 2] = v
			}
			return imaging.encode_image(out, init_px.width, init_px.height, 3, .png, 90, seed)
		}
	})!
	// Source image is bright red-ish (R=200, G=180, B=160); mask fills center with noise/neutral.
	w := 128
	h := 128
	mut src := []u8{len: w * h * 3}
	for i := 0; i < w * h; i++ {
		d := i % 11
		src[i * 3] = u8(200 + d)
		src[i * 3 + 1] = u8(180 + d)
		src[i * 3 + 2] = u8(160 + d)
	}
	// Small center mask so inpaint_full_res crop is strictly smaller than 128x128.
	mut m := []u8{len: w * h * 3, init: u8(0)}
	for y := 48; y < 80; y++ {
		for x := 48; x < 80; x++ {
			off := (y * w + x) * 3
			m[off] = 255
			m[off + 1] = 255
			m[off + 2] = 255
		}
	}
	img_b64 := base64.encode(imaging.encode_png(src, w, h, 3) or { panic(err) })
	mask_b64 := base64.encode(imaging.encode_png(m, w, h, 3) or { panic(err) })
	res := eng.edit(core.ImageEditRequest{
		base:                     core.ImageGenRequest{
			model:       'cm_ref_probe'
			prompt:      'match unfilled ref'
			width:       w
			height:      h
			steps:       2
			color_match: 'stats'
		}
		image_b64:                img_b64
		mask_b64:                 mask_b64
		inpaint_fill:             .latent_noise
		inpaint_full_res:         true
		inpaint_full_res_padding: 8
		mask_feather:             0
		strength:                 0.8
	})!
	dec := imaging.decode_image(res.images[0].data) or { panic(err) }
	// Center pixel (masked) must reflect warm R > G > B from unfilled source, not neutral noise.
	off := (64 * w + 64) * 3
	r := int(dec.pixels[off])
	g := int(dec.pixels[off + 1])
	b := int(dec.pixels[off + 2])
	assert r > g && g > b, 'expected warm R>G>B from unfilled ref, got (${r},${g},${b})'
	assert r > 180, 'expected bright R>180 from unfilled ref, got ${r}'
}

// Test: test_tiled_upscale_edge_tile_stride_alignment
// Purpose: Verify tiled_upscale pads non-aligned edge tiles up to arch_pixel_stride before
// invoking backend.generate_fn and crops returned tiles back to exact spec.w x spec.h.
fn test_tiled_upscale_edge_tile_stride_alignment() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		models_dir:        '/tmp/nonexistent_tiled_align_models'
		vram_budget_bytes: u64(512) * u64(1024) * u64(1024)
	})
	mut seen_calls := [0]
	eng.register_backend('tiled_align_probe', RegisteredBackend{
		name:        'tiled_align_probe'
		arch:        .sd15
		generate_fn: fn [mut seen_calls] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, _ ?core.DecodedPixels, _ []core.EncodedImage, _ f32, _ int) !core.EncodedImage {
			init_px := init_image or { return error('missing init_px') }
			seen_calls[0]++
			assert init_px.width % 64 == 0, 'tile width ${init_px.width} not aligned to 64'
			assert init_px.height % 64 == 0, 'tile height ${init_px.height} not aligned to 64'
			assert plan.stages[0].width == init_px.width
			assert plan.stages[0].height == init_px.height
			return imaging.encode_image(init_px.pixels, init_px.width, init_px.height, init_px.channels,
				.png, 90, seed)
		}
	})!
	// 100x80 with scale=1.5 -> canvas 150x120 (not divisible by SD1.5 stride 64).
	src := []u8{len: 100 * 80 * 3, init: u8(120)}
	img_b64 := base64.encode(imaging.encode_png(src, 100, 80, 3) or { panic(err) })
	res := eng.edit(core.ImageEditRequest{
		base:          core.ImageGenRequest{
			model:  'tiled_align_probe'
			prompt: 'upscale'
			width:  128
			height: 128
			steps:  2
		}
		image_b64:     img_b64
		tiled_upscale: core.TiledUpscaleConfig{
			enabled:   true
			scale:     1.5
			tile_size: 128
			overlap:   32
			denoise:   0.35
		}
	})!
	assert seen_calls[0] > 0
	dec := imaging.decode_image(res.images[0].data) or { panic(err) }
	assert dec.width == 150 && dec.height == 120

	// Combining inpaint_full_res and tiled_upscale must fail fast.
	mask_b64 := base64.encode(imaging.encode_png([]u8{len: 100 * 80 * 3, init: u8(255)}, 100, 80, 3) or {
		panic(err)
	})
	if _ := eng.edit(core.ImageEditRequest{
		base:             core.ImageGenRequest{
			model:  'tiled_align_probe'
			prompt: 'conflict'
			width:  128
			height: 128
			steps:  2
		}
		image_b64:        img_b64
		mask_b64:         mask_b64
		inpaint_full_res: true
		tiled_upscale:    core.TiledUpscaleConfig{
			enabled:   true
			scale:     1.5
			tile_size: 128
			overlap:   32
			denoise:   0.35
		}
	}) {
		assert false, 'expected inpaint_full_res + tiled_upscale conflict to fail'
	}
}

fn test_engine_wave5_pub_fn_coverage() {
	eng := DiffusionEngine{}
	mut cancel := stdatomic.new_atomic(false)
	ctx := eng.new_request_ctx(cancel, 1, fn (_ f32, _ string) {}, 0)
	eng.check_request_ctx(&ctx, 'prep', f32(0.1), 0) or { panic(err) }
	cancel.store(true)
	if _ := eng.check_request_ctx(&ctx, 'cancelled', f32(0.2), 0) {
		assert false, 'cancelled request ctx must fail'
	}

	entries, _ := prepare_live_lora_entries(&eng, []core.LoraUnit{}, 0) or { panic(err) }
	assert entries.len == 0
	validate_resolved_lora_compat(entries, .sdxl, &gpu_weights.GpuModelWeights{}) or { panic(err) }

	mut eng_mut := DiffusionEngine{}
	mut rt := gpu_pipeline.GpuQwenImageRuntime{}
	if _ := run_qwen_wired_generate(mut eng_mut, mut rt, '', .qwen_image_21, &core.WorkflowPlan{}, 1, none, none, []core.EncodedImage{}) {
		assert false, 'uninitialized qwen wired generate must fail'
	}

	// Verify preprocess_image_b64 normalizes RGBA PNG -> RGB, runs canny, and fails on bad input.
	mut rgba := []u8{len: 16 * 16 * 4, init: u8(255)}
	for y in 4 .. 12 {
		for x in 4 .. 12 {
			off := (y * 16 + x) * 4
			rgba[off] = 20
			rgba[off + 1] = 20
			rgba[off + 2] = 20
		}
	}
	rgba_b64 := base64.encode(imaging.encode_png(rgba, 16, 16, 4) or { panic(err) })
	mut cache := preproc.NeuralPreprocCache{}
	enc := preprocess_image_b64(mut cache, '', unsafe { nil }, rgba_b64, .canny,
		core.PreprocParams{}) or { panic(err) }
	assert enc.mime_type == 'image/png'
	dec := imaging.decode_image(enc.data) or { panic(err) }
	assert dec.width == 16 && dec.height == 16 && dec.channels == 3
	// Verify real canny edges on the dark square boundary, with dark background and interior.
	mut boundary_edges := 0
	for y in 0 .. 16 {
		for x in 0 .. 16 {
			v := dec.pixels[(y * 16 + x) * 3]
			on_edge_band := ((x == 3 || x == 4 || x == 11 || x == 12) && y >= 3 && y <= 12)
				|| ((y == 3 || y == 4 || y == 11 || y == 12) && x >= 3 && x <= 12)
			if on_edge_band && v > 0 {
				boundary_edges++
			}
		}
	}
	assert boundary_edges > 0, 'canny output must contain non-zero boundary edge pixels'
	assert dec.pixels[0] == 0 && dec.pixels[(8 * 16 + 8) * 3] == 0, 'canny background and square interior must stay dark'
	mut eng_cmp := DiffusionEngine{}
	eng_enc := eng_cmp.preprocess_image(rgba_b64, .canny, core.PreprocParams{}) or { panic(err) }
	assert enc.mime_type == eng_enc.mime_type && enc.width == eng_enc.width
		&& enc.height == eng_enc.height && enc.data == eng_enc.data
	if _ := preprocess_image_b64(mut cache, '', unsafe { nil }, 'not-valid-png', .canny,
		core.PreprocParams{}) {
		assert false, 'invalid base64 image must fail preprocess_image_b64'
	}
}
