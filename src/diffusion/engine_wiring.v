module diffusion

import cuda
import media
import os
import tokenizer

// has_diffusion_runtime_manifest reports whether model_dir has a root or nested
// (5bit/4bit/3bit) quantization.json or transformer_config.json manifest, or a
// diffusers-style transformer/ or unet/ directory containing safetensors shards.
fn has_diffusion_runtime_manifest(model_dir string) bool {
	if resolve_nested_quant_dir(model_dir).len > 0 {
		return true
	}
	if os.is_file(os.join_path(model_dir, 'transformer_config.json')) {
		return true
	}
	for sub in ['5bit', '4bit', '3bit'] {
		if os.is_file(os.join_path(os.join_path(model_dir, sub), 'transformer_config.json')) {
			return true
		}
	}
	return dir_has_safetensors_file(os.join_path(model_dir, 'transformer'))
		|| dir_has_safetensors_file(os.join_path(model_dir, 'unet'))
}

fn resolve_runtime_text_encoder_dir(cfg_te_dir string, model_dir string) string {
	local_te := os.join_path(model_dir, 'text_encoder')
	if dir_has_te_component_files(local_te) {
		return local_te
	}
	if cfg_te_dir.trim_space().len > 0 && os.is_dir(cfg_te_dir) {
		return cfg_te_dir
	}
	return local_te
}

fn resolve_runtime_vae_dir(model_dir string, quant_dir string) string {
	root_vae := os.join_path(model_dir, 'vae')
	if os.is_dir(root_vae) {
		return root_vae
	}
	if quant_dir.len > 0 && quant_dir != model_dir {
		nested_vae := os.join_path(quant_dir, 'vae')
		if os.is_dir(nested_vae) {
			return nested_vae
		}
	}
	return root_vae
}

// scan_nested_manifest_models discovers model directories under models_dir that
// hold root or nested (5bit/4bit/3bit) quantization.json or transformer_config.json
// manifests missed by top-level residency scanning.
fn scan_nested_manifest_models(mut eng DiffusionEngine, mut live_names map[string]bool, mut errs []string) int {
	models_dir := eng.cfg.models_dir.trim_space()
	if models_dir.len == 0 || !os.is_dir(models_dir) {
		return 0
	}
	entries := os.ls(models_dir) or { return 0 }
	mut discovered := 0
	for name in entries {
		if name.len == 0 || name.starts_with('.') || name in live_names {
			continue
		}
		full := os.join_path(models_dir, name)
		if !os.is_dir(full) || !has_diffusion_runtime_manifest(full) {
			continue
		}
		live_names[name] = true
		mtime := os.file_last_mod_unix(full)
		prev_mtime := eng.model_mtimes[name] or { i64(-1) }
		if prev_mtime != mtime || name !in eng.model_archs {
			arch_name := detect_diffusion_arch_name(full) or {
				errs << 'arch detection failed for ${name}: ${err}'
				continue
			}
			arch := parse_diffusion_arch(arch_name) or {
				errs << 'arch parse failed for ${name}: ${err}'
				continue
			}
			eng.model_archs[name] = arch
			if resolve_nested_quant_dir(full).len > 0 {
				_ = inspect_exl3_model_dir(full, arch) or {
					errs << 'exl3 manifest validation warning for ${name}: ${err}'
					0
				}
			}
			eng.model_paths[name] = full
			eng.model_sizes[name] = dir_or_file_size_bytes(full)
			eng.model_mtimes[name] = mtime
			eng.pipelines.register(media.MediaPipelineInfo{
				id:                  name
				kind:                .image
				arch:                arch.str()
				supports_rgba:       arch.supports_rgba()
				supports_edit:       true
				supports_controlnet: true
			}) or {}
			discovered++
		}
	}
	return discovered
}

// inspect_exl3_model_dir validates an EXL3 diffusion checkpoint directory's
// quantization.json manifest (at root or nested 5bit/4bit/3bit) and
// architecture-specific key contract.
fn inspect_exl3_model_dir(model_dir string, arch DiffusionArch) !int {
	nested_dir := resolve_nested_quant_dir(model_dir)
	quant_dir := if nested_dir.len > 0 { nested_dir } else { model_dir }
	manifest, descs := load_exl3_diffusion_descriptors(quant_dir, false)!
	mut max_scratch := u64(0)
	for d in descs {
		sc := exl3_scratch_bytes(1, d.in_features, d.out_features)
		if sc > max_scratch {
			max_scratch = sc
		}
	}
	match arch {
		.qwen_image_21, .qwen_image_v1 {
			preset := qwen_dit_preset(arch)!
			_ = validate_qwen21_dit_exl3_manifest(&manifest, preset.num_layers)!
			vae_dir := resolve_runtime_vae_dir(model_dir, quant_dir)
			if os.is_dir(vae_dir) {
				_ = load_qwen21_vae_config_local(vae_dir)!
			}
		}
		.flux3_klein {
			cfg := flux3_klein_default_config()
			mut keys := []string{cap: descs.len}
			for d in descs {
				keys << d.name
			}
			flux3_klein_validate_exl3_manifest(keys, cfg)!
			_ = flux3_klein_flow_map_sigmas(cfg.default_steps, cfg.default_shift)!
		}
		.flux1, .flux2 {
			_ = build_arch_flux_config(arch, false)!
			_ = build_arch_vae_kl_config(arch)!
		}
		.sd35 {
			_ = build_arch_sd35_config('large')!
			_ = build_arch_vae_kl_config(arch)!
		}
		.sdxl, .sd15 {
			_ = build_arch_unet_config(arch)!
			_ = build_arch_vae_kl_config(arch)!
		}
	}
	return descs.len
}

// inspect_text_encoder_exl3_dir validates sharded EXL3 safetensors triplets
// for Qwen-VL or CLIP/T5 text encoders and builds canonical key mappings.
fn inspect_text_encoder_exl3_dir(dir string, arch DiffusionArch) !int {
	match arch {
		.qwen_image_21, .qwen_image_v1 {
			layout := load_qwen_text_encoder_exl3_layout(dir)!
			if os.is_file(os.join_path(dir, 'config.json')) {
				cfg := load_qwen_text_encoder_config_local(dir, .exl3)!
				_ = build_qwen_text_encoder_tensor_map(&cfg)
			}
			return layout.layers.len
		}
		else {
			layout := load_clip_t5_exl3_layout(dir)!
			return layout.layers.len
		}
	}
}

// inspect_lora_safetensors_header reads LoRA pair metadata, remaps keys into
// the active architecture's canonical module namespace, and optionally verifies
// (A, B) FP32 payload matrices.
fn inspect_lora_safetensors_header(path string, name string, arch DiffusionArch, verify_payloads bool) !int {
	parsed := parse_lora_safetensors(path, name)!
	mut mapped := 0
	for pair in parsed.pairs {
		_ = remap_lora_key(pair.target_key, arch)
		if verify_payloads {
			_, _ := load_lora_weights_f32_pair(path, pair)!
		}
		mapped++
	}
	return mapped
}

// build_arch_vae_kl_config returns the canonical AutoencoderKL config for non-Qwen architectures.
fn build_arch_vae_kl_config(arch DiffusionArch) !VaeKlConfig {
	return match arch {
		.flux1 { vae_kl_flux_16ch_config() }
		.flux2, .flux3_klein { vae_kl_flux2_32ch_config() }
		.sd35 { vae_kl_sd35_16ch_config() }
		.sdxl { vae_kl_sdxl_4ch_config() }
		.sd15 { vae_kl_sd15_4ch_config() }
		else { error('arch ${arch.str()} does not use AutoencoderKL') }
	}
}

// build_arch_flux_config returns the canonical Flux DiT config preset.
fn build_arch_flux_config(arch DiffusionArch, distilled bool) !FluxConfig {
	return match arch {
		.flux1 {
			if distilled { flux1_schnell_config() } else { flux1_dev_config() }
		}
		.flux2 {
			flux2_config(3072, 24, 4096, 64, 19, 38)
		}
		else {
			error('arch ${arch.str()} does not use FluxConfig')
		}
	}
}

// build_arch_sd35_config returns the canonical SD3.5 DiT preset for the requested variant.
fn build_arch_sd35_config(variant string) !Sd35Config {
	return match variant.trim_space().to_lower() {
		'large', 'sd35_large' { sd35_large_config() }
		'medium', 'sd35_medium' { sd35_medium_config() }
		'turbo', 'sd35_turbo' { sd35_turbo_config() }
		else { error('unknown sd35 variant: ${variant}') }
	}
}

// build_arch_unet_config returns the canonical UNet preset for SDXL or SD1.5.
fn build_arch_unet_config(arch DiffusionArch) !SdUnetConfig {
	return match arch {
		.sdxl { sdxl_unet_config() }
		.sd15 { sd15_unet_config() }
		else { error('arch ${arch.str()} does not use SdUnetConfig') }
	}
}

// evict_adapter immediately evicts a deleted LoRA, ControlNet, or embedding entry
// by kind ('lora', 'controlnet', 'embedding') and name (with or without .safetensors).
pub fn (mut e DiffusionEngine) evict_adapter(kind string, name string) {
	clean := name.trim_space()
	if clean.len == 0 {
		return
	}
	base := clean.all_before_last('.safetensors')
	match kind.trim_space().to_lower() {
		'lora', 'loras' {
			for k in [clean, base] {
				e.evict_cached_adapter_by_id(k, .lora)
				e.lora_lru.delete(k)
			}
			e.lora_epoch++
		}
		'controlnet', 'controlnets', 'cn' {
			for k in [clean, base] {
				e.evict_cached_adapter_by_id(k, .controlnet)
				e.controlnet_lru.delete(k)
			}
		}
		'embedding', 'embeddings', 'textual_inversion' {
			_ = e.embeddings.remove(clean)
			if base != clean {
				_ = e.embeddings.remove(base)
			}
		}
		else {}
	}
}

fn active_gpu_stream(eng &DiffusionEngine) cuda.Stream {
	if eng.active_multi_rt != unsafe { nil } && eng.active_multi_rt.has_stream
		&& eng.active_multi_rt.stream != unsafe { nil } {
		return eng.active_multi_rt.stream
	}
	if eng.active_qwen_rt != unsafe { nil } && eng.active_qwen_rt.stream != unsafe { nil } {
		return eng.active_qwen_rt.stream
	}
	return unsafe { nil }
}

// evict_cached_adapter_by_id releases a single cached GPU LoRA or ControlNet
// entry when evicted by VramResidencyManager.
fn (mut e DiffusionEngine) evict_cached_adapter_by_id(id string, role media.ComponentRole) {
	act_stream := active_gpu_stream(&e)
	if role == .lora {
		if mut w := e.gpu_lora_cache[id] {
			if act_stream != unsafe { nil } {
				sync_stream_log(act_stream, 'evict_cached_adapter_by_id.lora')
			}
			free_gpu_weights(mut w)
			e.gpu_lora_cache.delete(id)
			e.lora_lru.delete(id)
		}
	} else if role == .controlnet {
		if mut w := e.gpu_controlnet_cache[id] {
			if act_stream != unsafe { nil } {
				sync_stream_log(act_stream, 'evict_cached_adapter_by_id.controlnet')
			}
			free_gpu_weights(mut w)
			e.gpu_controlnet_cache.delete(id)
			e.controlnet_lru.delete(id)
		}
	}
}

// free_active_gpu_runtimes releases the active Qwen or multi-arch GPU runtime
// if loaded and removes any dynamically auto-wired GPU backend entry.
fn free_active_gpu_runtimes(mut eng DiffusionEngine) {
	if eng.active_qwen_rt != unsafe { nil } {
		eng.active_qwen_rt.free()
		eng.active_qwen_rt = unsafe { nil }
	}
	if eng.active_multi_rt != unsafe { nil } {
		if eng.active_multi_rt.has_stream && eng.active_multi_rt.stream != unsafe { nil } {
			sync_stream_log(eng.active_multi_rt.stream, 'free_active_gpu_runtimes')
		}
		eng.active_multi_rt.free()
		eng.active_multi_rt = unsafe { nil }
	}
	if eng.active_gpu_backend_model.len > 0 {
		eng.backends_by_model.delete(eng.active_gpu_backend_model)
		eng.active_gpu_backend_model = ''
	}
}

// free_gpu_adapter_caches releases all cached GPU LoRA and ControlNet weights
// and clears their LRU tracking maps. Idempotent.
fn free_gpu_adapter_caches(mut eng DiffusionEngine) {
	act_stream := active_gpu_stream(&eng)
	if act_stream != unsafe { nil } {
		sync_stream_log(act_stream, 'free_gpu_adapter_caches')
	}
	lora_keys := eng.gpu_lora_cache.keys()
	for k in lora_keys {
		mut w := eng.gpu_lora_cache[k] or { continue }
		free_gpu_weights(mut w)
		eng.gpu_lora_cache.delete(k)
	}
	eng.lora_lru.clear()
	cn_keys := eng.gpu_controlnet_cache.keys()
	for k in cn_keys {
		mut w := eng.gpu_controlnet_cache[k] or { continue }
		free_gpu_weights(mut w)
		eng.gpu_controlnet_cache.delete(k)
	}
	eng.controlnet_lru.clear()
}

// free_all_gpu_resources releases every active GPU runtime, checkpoint weight
// buffer, and cached LoRA/ControlNet adapter owned by eng. Idempotent.
fn free_all_gpu_resources(mut eng DiffusionEngine) {
	act_stream := active_gpu_stream(&eng)
	if act_stream != unsafe { nil } {
		sync_stream_log(act_stream, 'free_all_gpu_resources')
	}
	free_active_gpu_runtimes(mut eng)
	if eng.active_gpu_weights != unsafe { nil } {
		free_gpu_weights(mut eng.active_gpu_weights)
		eng.active_gpu_weights = unsafe { nil }
	}
	free_gpu_adapter_caches(mut eng)
}

fn evict_gpu_cache_lru(mut cache map[string]GpuModelWeights, mut lru map[string]CachedAssetMeta, budget u64, pinned map[string]bool, act_stream cuda.Stream) {
	if budget == 0 {
		return
	}
	mut total := u64(0)
	for k, w in cache {
		sz := if w.total_vram_bytes > 0 {
			w.total_vram_bytes
		} else if meta := lru[k] {
			meta.size_bytes
		} else {
			u64(0)
		}
		total += sz
	}
	mut synced := false
	for total > budget && cache.len > 0 {
		mut oldest_key := ''
		mut oldest_seq := max_u64
		for k, _ in cache {
			if pinned[k] {
				continue
			}
			seq := if meta := lru[k] { meta.seq } else { u64(0) }
			if oldest_key.len == 0 || seq < oldest_seq {
				oldest_seq = seq
				oldest_key = k
			}
		}
		if oldest_key.len == 0 {
			break
		}
		if !synced && act_stream != unsafe { nil } {
			sync_stream_log(act_stream, 'evict_gpu_cache_lru')
			synced = true
		}
		mut w := cache[oldest_key] or { break }
		evicted_sz := if w.total_vram_bytes > 0 {
			w.total_vram_bytes
		} else if meta := lru[oldest_key] {
			meta.size_bytes
		} else {
			u64(0)
		}
		free_gpu_weights(mut w)
		cache.delete(oldest_key)
		lru.delete(oldest_key)
		if evicted_sz >= total {
			total = 0
		} else {
			total -= evicted_sz
		}
	}
}

// evict_idle_gpu_adapters evicts least-recently-used GPU LoRA and ControlNet
// weights until each cache respects its configured byte budget.
pub fn (mut e DiffusionEngine) evict_idle_gpu_adapters() {
	s := active_gpu_stream(&e)
	no_pins := map[string]bool{}
	evict_gpu_cache_lru(mut e.gpu_lora_cache, mut e.lora_lru, e.cfg.lora_cache_bytes, no_pins, s)
	evict_gpu_cache_lru(mut e.gpu_controlnet_cache, mut e.controlnet_lru,
		e.cfg.controlnet_cache_bytes, no_pins, s)
}

fn (mut e DiffusionEngine) load_gpu_lora_cached_pinned(name string, path string, pinned map[string]bool, stream cuda.Stream) ! {
	key := name.trim_space()
	if key.len == 0 {
		return error('load_gpu_lora_cached: lora name must not be empty')
	}
	if !e.has_active_model {
		return error('load_gpu_lora_cached: no active model loaded for ${key}')
	}
	if path.trim_space().len == 0 || !os.is_file(path) {
		return error('load_gpu_lora_cached: lora file does not exist for ${key}: ${path}')
	}
	file_sz := os.file_size(path)
	if e.cfg.lora_cache_bytes > 0 && file_sz > e.cfg.lora_cache_bytes {
		return error('load_gpu_lora_cached: lora ${key} (${file_sz}B) exceeds lora_cache_bytes (${e.cfg.lora_cache_bytes}B)')
	}
	if key in e.gpu_lora_cache {
		e.lora_lru_seq++
		e.lora_epoch++
		mut meta := e.lora_lru[key] or { CachedAssetMeta{} }
		if w := e.gpu_lora_cache[key] {
			if w.total_vram_bytes > 0 {
				meta.size_bytes = w.total_vram_bytes
			}
		}
		meta.seq = e.lora_lru_seq
		e.lora_lru[key] = meta
		return
	}
	_ = inspect_lora_safetensors_header(path, key, e.active_arch, false)!
	$if cuda ? {
		mut loaded := load_gpu_safetensors_subset(path, '', stream)!
		e.lora_lru_seq++
		e.lora_epoch++
		sz := if loaded.total_vram_bytes > 0 { loaded.total_vram_bytes } else { file_sz }
		e.gpu_lora_cache[key] = loaded
		e.lora_lru[key] = CachedAssetMeta{
			size_bytes: sz
			seq:        e.lora_lru_seq
		}
		evict_gpu_cache_lru(mut e.gpu_lora_cache, mut e.lora_lru, e.cfg.lora_cache_bytes,
			pinned, stream)
	} $else {
		return error('load_gpu_lora_cached requires CUDA build for ${key}')
	}
}

// build_clip_t5_preset_configs returns the canonical EXL3-default CLIP-L, CLIP-G, and T5-XXL configs.
fn build_clip_t5_preset_configs() (ClipEncoderConfig, ClipEncoderConfig, T5EncoderConfig) {
	return clip_l_config(), clip_g_config(), t5_xxl_config()
}

// wire_qwen_runtime_pipeline constructs and registers a QwenImagePipeline with
// optional LoRA stacks, ControlNet adapters, and shared embedding registry.
fn wire_qwen_runtime_pipeline(mut eng DiffusionEngine, model_name string, arch DiffusionArch, te_cfg QwenTextEncoderConfig, te_w QwenTextEncoderWeights, dit_cfg QwenDitConfig, dit_w QwenDitWeights, vae_cfg QwenVaeConfig, vae_w QwenVaeWeights, loras map[string]map[string][]RuntimeLoraLayer, adapters []ControlAdapter, emb_reg EmbeddingRegistry) ! {
	te := new_qwen_text_encoder(te_cfg, te_w)!
	dit := new_qwen21_dit(dit_cfg, dit_w)!
	vae := new_qwen21_vae(vae_cfg, vae_w, 512, 64, .cosine, false)!
	mut pipe := new_qwen_image_pipeline(arch, te, dit, vae, eng.residency, true)!
	pipe.set_embedding_registry(emb_reg)
	for lname, lmap in loras {
		pipe.register_lora(lname, lmap)!
	}
	for ad in adapters {
		pipe.register_control_adapter(ad)!
	}
	eng.register_pipeline_components(model_name, arch, pipe.text_encoder, pipe.dit, pipe.vae)!
}

// wire_flux_runtime_backend constructs a FluxPipeline and registers a backend
// handler dispatching txt2img, img2img, inpaint, and hires_refine stages.
fn wire_flux_runtime_backend(mut eng DiffusionEngine, model_name string, arch DiffusionArch, distilled bool, flux_w FluxModelWeights, clip_w ClipTextWeights, t5_w T5TextWeights, vae_w VaeKlWeights, bpe_tok &tokenizer.BpeTokenizer, uni_tok &tokenizer.UnigramTokenizer) ! {
	f_cfg := build_arch_flux_config(arch, distilled)!
	model_v := new_flux_model(f_cfg, flux_w)!
	model := &FluxModel{ ...model_v }
	c_cfg, _, t_cfg := build_clip_t5_preset_configs()
	mut clip_v := new_clip_encoder(c_cfg, clip_w)!
	clip_v.set_bpe_tokenizer(bpe_tok)
	clip_enc := &ClipTextEncoder{ ...clip_v }
	mut t5_v := new_t5_encoder(t_cfg, t5_w)!
	t5_v.set_unigram_tokenizer(uni_tok)
	t5_enc := &T5TextEncoder{ ...t5_v }
	v_cfg := build_arch_vae_kl_config(arch)!
	vae_v := new_autoencoder_kl(v_cfg, vae_w)!
	vae := &AutoencoderKL{ ...vae_v }
	mut pipe := FluxPipeline{
		model:    model
		clip_enc: clip_enc
		t5_enc:   t5_enc
		vae:      vae
	}
	gen_fn := fn [mut pipe, mut eng] (plan WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage, strength f32, mask_feather int) !EncodedImage {
		_ = control_maps
		if plan.stages.len == 0 {
			return error('flux workflow plan has no stages')
		}
		pipe.rescale_phi = plan.rescale_phi
		empty_loras := FluxLoraBundle{}
		clip_patch := build_prompt_embedding_patch(&eng.embeddings, plan.prompt, plan.embeddings,
			'clip_l', 768)!
		t5_patch := build_prompt_embedding_patch(&eng.embeddings, plan.prompt, plan.embeddings,
			't5_xxl', 4096)!
		mut last_img := EncodedImage{}
		for st in plan.stages {
			req := ImageGenRequest{
				model:              plan.model
				prompt:             plan.prompt
				negative_prompt:    plan.negative_prompt
				width:              st.width
				height:             st.height
				steps:              st.steps
				cfg_scale:          st.cfg_scale
				sampler:            st.sampler
				scheduler:          st.scheduler
				seed:               seed
				output_format:      plan.output_format
				output_compression: plan.output_compression
				background:         plan.background
			}
			last_img = match st.kind {
				.txt2img {
					pipe.generate_txt2img(req, &empty_loras, []FluxControlInput{}, &clip_patch,
						&t5_patch)!
				}
				.img2img {
					_ = init_image or { return error('img2img requires init image') }
					edit_req := ImageEditRequest{
						base:         req
						strength:     strength
						mask_feather: mask_feather
					}
					pipe.generate_img2img(edit_req, &empty_loras, []FluxControlInput{},
						&clip_patch, &t5_patch)!
				}
				.inpaint {
					_ = mask or { return error('inpaint requires mask image') }
					edit_req := ImageEditRequest{
						base:         req
						strength:     strength
						mask_feather: mask_feather
					}
					pipe.generate_inpaint(edit_req, &empty_loras, []FluxControlInput{},
						&clip_patch, &t5_patch)!
				}
				.hires_refine, .upscale {
					pipe.generate_hires_refine(req, st.width, st.height, st.steps, st.denoise,
						&empty_loras, []FluxControlInput{}, &clip_patch, &t5_patch)!
				}
			}
		}
		return last_img
	}
	eng.register_backend(model_name, RegisteredBackend{
		arch:        arch
		name:        model_name
		generate_fn: gen_fn
	})!
}

// validate_flux3_klein_cpu_contract enforces fail-fast weight and flow-map
// schedule checks for FLUX.3 Klein on CPU-only builds without registering a
// fake backend.
fn validate_flux3_klein_cpu_contract(cfg Flux3KleinConfig, weights Flux3KleinWeights) ! {
	model := new_flux3_klein_model(cfg, weights)!
	pairs := flux3_klein_flow_map_sigmas(cfg.default_steps, cfg.default_shift)!
	if pairs.len == 0 {
		return error('flux3_klein flow-map schedule is empty')
	}
	empty_loras := FluxLoraBundle{}
	p0 := pairs[0]
	_ = model.forward_flow_map([]f32{}, 1, 1, []f32{}, 1, 1, []f32{}, 1, f32(p0.t),
		f32(p0.target_t), f32(0.0), &empty_loras, []Flux3KleinControlInput{})!
	return error('flux3_klein GPU runtime backend wiring requires CUDA build')
}

// classify_loaded_single_file_key classifies either raw single-file keys or
// canonicalized post-load keys into their owning component namespace.
fn classify_loaded_single_file_key(k string) SingleFileNamespace {
	ns, _ := classify_single_file_namespace(k)
	if ns == .text_encoder || ns == .vae {
		return ns
	}
	if k.starts_with('clip_l.') || k.starts_with('clip_g.') || k.starts_with('t5.') {
		return .text_encoder
	}
	if k.starts_with('encoder.') || k.starts_with('decoder.') || k.starts_with('quant_conv.')
		|| k.starts_with('post_quant_conv.') {
		return .vae
	}
	return .backbone
}

// split_single_file_gpu_weights partitions a single-file GpuModelWeights bundle
// into (backbone, text_encoder, vae) by moving each tensor/EXL3 layer into its
// owning namespace map with zero VRAM duplication and zero double-free risk.
fn split_single_file_gpu_weights(mut src GpuModelWeights) (GpuModelWeights, GpuModelWeights, GpuModelWeights) {
	mut bb := GpuModelWeights{
		arch:                src.arch
		exl3_layers:         map[string]GpuExl3Layer{}
		dense_tensors:       map[string]GpuTensorBuf{}
		workspace_ptr:       src.workspace_ptr
		workspace_bytes:     src.workspace_bytes
		total_vram_bytes:    src.workspace_bytes
		fp8_stream:          src.fp8_stream
		allow_unscaled_fp8:  src.allow_unscaled_fp8
		use_native_fp8_gemm: src.use_native_fp8_gemm
		svdquant_group_size: src.svdquant_group_size
	}
	mut te := GpuModelWeights{
		arch:                src.arch
		exl3_layers:         map[string]GpuExl3Layer{}
		dense_tensors:       map[string]GpuTensorBuf{}
		fp8_stream:          src.fp8_stream
		allow_unscaled_fp8:  src.allow_unscaled_fp8
		use_native_fp8_gemm: src.use_native_fp8_gemm
		svdquant_group_size: src.svdquant_group_size
	}
	mut vae := GpuModelWeights{
		arch:                src.arch
		exl3_layers:         map[string]GpuExl3Layer{}
		dense_tensors:       map[string]GpuTensorBuf{}
		fp8_stream:          src.fp8_stream
		allow_unscaled_fp8:  src.allow_unscaled_fp8
		use_native_fp8_gemm: src.use_native_fp8_gemm
		svdquant_group_size: src.svdquant_group_size
	}
	for k, layer in src.exl3_layers {
		ns := classify_loaded_single_file_key(k)
		match ns {
			.text_encoder {
				te.exl3_layers[k] = layer
				te.total_vram_bytes += layer.total_bytes
			}
			.vae {
				vae.exl3_layers[k] = layer
				vae.total_vram_bytes += layer.total_bytes
			}
			else {
				bb.exl3_layers[k] = layer
				bb.total_vram_bytes += layer.total_bytes
			}
		}
	}
	for k, buf in src.dense_tensors {
		ns := classify_loaded_single_file_key(k)
		match ns {
			.text_encoder {
				te.dense_tensors[k] = buf
				te.total_vram_bytes += buf.bytes
			}
			.vae {
				vae.dense_tensors[k] = buf
				vae.total_vram_bytes += buf.bytes
			}
			else {
				bb.dense_tensors[k] = buf
				bb.total_vram_bytes += buf.bytes
			}
		}
	}
	// Detach moved allocations from src so it cannot double-free.
	src.exl3_layers.clear()
	src.dense_tensors.clear()
	src.workspace_ptr = unsafe { nil }
	src.workspace_bytes = 0
	src.total_vram_bytes = 0
	return bb, te, vae
}

struct LiveLoraAccum {
mut:
	by_key   map[string][]GpuLoraAdapter
	flat     []GpuLoraAdapter
	overlays []LycorisGpuOverlay
}

struct LycorisGpuOverlay {
	key             string
	has_orig_cache  bool
	orig_cache_buf  GpuTensorBuf
	orig_dense_buf  GpuTensorBuf
	merged_dev_ptr  voidptr
	merged_bytes    u64
	is_first_on_key bool
}

fn read_gpu_tensor_as_f32(buf &GpuTensorBuf, stream cuda.Stream) ![]f32 {
	if buf.dev_ptr == unsafe { nil } || buf.bytes == 0 {
		return error('read_gpu_tensor_as_f32: empty or nil buffer for ${buf.name}')
	}
	d2_check_rc(cuda.stream_synchronize(stream), 'lycoris.base_sync(${buf.name})')!
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'F32' || dt == 'FP32' || dt == 'FLOAT32' {
		n := int(buf.bytes / 4)
		mut out := []f32{len: n}
		d2_check_rc(cuda.memcpy_sync(out.data, buf.dev_ptr, buf.bytes,
			cuda.cuda_memcpy_device_to_host), 'lycoris.base_d2h_f32(${buf.name})')!
		return out
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		n := int(buf.bytes / 2)
		mut raw := []u16{len: n}
		d2_check_rc(cuda.memcpy_sync(raw.data, buf.dev_ptr, buf.bytes,
			cuda.cuda_memcpy_device_to_host), 'lycoris.base_d2h_bf16(${buf.name})')!
		mut out := []f32{len: n}
		for i, bv in raw {
			out[i] = bf16_bits_to_f32(bv)
		}
		return out
	}
	if dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16' {
		n := int(buf.bytes / 2)
		mut raw := []u16{len: n}
		d2_check_rc(cuda.memcpy_sync(raw.data, buf.dev_ptr, buf.bytes,
			cuda.cuda_memcpy_device_to_host), 'lycoris.base_d2h_f16(${buf.name})')!
		mut out := []f32{len: n}
		for i, hv in raw {
			out[i] = f16_bits_to_f32(hv)
		}
		return out
	}
	return error('read_gpu_tensor_as_f32: unsupported base dtype ${buf.dtype} for ${buf.name}')
}

fn find_lycoris_base_key(w &GpuModelWeights, mapped_key string, target_key string) string {
	for k in [mapped_key, '${mapped_key}.weight', target_key, '${target_key}.weight'] {
		if k.len > 0 && k in w.dense_tensors {
			return k
		}
	}
	return ''
}

fn apply_lycoris_gpu_overlay(mut w GpuModelWeights, path string, pair LoraPair, mapped_key string, strength f32, stream cuda.Stream, mut overlays []LycorisGpuOverlay) ! {
	base_key := find_lycoris_base_key(&w, mapped_key, pair.target_key)
	if base_key.len == 0 {
		return error('LyCORIS ${pair.format.str()} target ${mapped_key} (${pair.target_key}) has no dense base weight in active backbone')
	}
	cur_buf := w.dense_tensors[base_key] or {
		return error('LyCORIS base weight missing for ${base_key}')
	}
	base_f32 := read_gpu_tensor_as_f32(&cur_buf, stream)!
	merged_bf16 := materialize_lycoris_overlay_bf16(path, pair, base_f32, strength, f32(1e-6))!
	merged_bytes := checked_mul_u64(u64(merged_bf16.len), u64(2))!
	d_merged := cuda.malloc_device(merged_bytes)!
	rc_h2d := cuda.memcpy_async(d_merged, merged_bf16.data, merged_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_h2d != 0 {
		cuda.free_device(d_merged)
		return error('LyCORIS H2D upload failed for ${base_key} rc=${rc_h2d}')
	}
	d2_check_rc(cuda.stream_synchronize(stream), 'lycoris.overlay_sync(${base_key})') or {
		cuda.free_device(d_merged)
		return err
	}
	mut is_first := true
	for ov in overlays {
		if ov.key == base_key {
			is_first = false
			break
		}
	}
	orig_cache_buf, has_orig_cache := if cached := w.bf16_cache[base_key] {
		cached, true
	} else {
		GpuTensorBuf{}, false
	}
	if is_first && has_orig_cache {
		w.bf16_cache.delete(base_key)
	}
	overlays << LycorisGpuOverlay{
		key:             base_key
		has_orig_cache:  has_orig_cache
		orig_cache_buf:  orig_cache_buf
		orig_dense_buf:  cur_buf
		merged_dev_ptr:  d_merged
		merged_bytes:    merged_bytes
		is_first_on_key: is_first
	}
	w.dense_tensors[base_key] = GpuTensorBuf{
		name:    cur_buf.name
		dev_ptr: d_merged
		bytes:   merged_bytes
		dtype:   'BF16'
		shape:   cur_buf.shape.clone()
	}
}

fn restore_and_free_lycoris_overlays(mut w GpuModelWeights, overlays []LycorisGpuOverlay, stream cuda.Stream) {
	if overlays.len == 0 {
		return
	}
	sync_stream_log(stream, 'restore_and_free_lycoris_overlays')
	for i := overlays.len - 1; i >= 0; i-- {
		ov := overlays[i]
		if ov.is_first_on_key {
			w.dense_tensors[ov.key] = ov.orig_dense_buf
			if ov.has_orig_cache {
				w.bf16_cache[ov.key] = ov.orig_cache_buf
			} else {
				w.bf16_cache.delete(ov.key)
			}
		}
		if ov.merged_dev_ptr != unsafe { nil } {
			cuda.free_device(ov.merged_dev_ptr)
		}
	}
}

fn cleanup_live_lora_accum(mut bb_mut GpuModelWeights, mut acc LiveLoraAccum, stream cuda.Stream) {
	if bb_mut != unsafe { nil } {
		restore_and_free_lycoris_overlays(mut bb_mut, acc.overlays, stream)
	}
	free_live_gpu_lora_temps(acc.flat, stream)
}

fn resolve_live_lora_and_adapters(mut eng DiffusionEngine, plan &WorkflowPlan, arch DiffusionArch, bb_opt &GpuModelWeights, stream cuda.Stream) !(map[string][]GpuLoraAdapter, []GpuLoraAdapter, []LycorisGpuOverlay, u64, PromptEmbeddingPatch) {
	mut acc := LiveLoraAccum{}
	mut bb_mut := unsafe { &GpuModelWeights(bb_opt) }
	// Load optional T2I/IP adapters through confined paths (fail closed on unsupported arch);
	// Qwen Control-LoRA is bound via bind_qwen_control_lora on GpuQwenImageRuntime.
	if arch == .qwen_image_21 || arch == .qwen_image_v1 {
		if plan.t2i_adapters.len > 0 || plan.ip_adapters.len > 0 {
			no_ctrl := WorkflowPlan{
				t2i_adapters: plan.t2i_adapters
				ip_adapters:  plan.ip_adapters
			}
			_ = resolve_live_optional_adapters(eng, &no_ctrl, arch)!
		}
	}
	// Pin every active LoRA and Control-LoRA key in this request so LRU eviction cannot UAF.
	mut pinned := map[string]bool{}
	for lu in plan.loras {
		if lu.weight != 0.0 {
			pinned[lu.name.trim_space()] = true
		}
	}
	for cl in plan.control_lora {
		if cl_path := media.resolve_confined_safetensors_path(eng.cfg.lora_dir, cl.path) {
			pinned['ctrl_lora:${cl_path}'] = true
		}
	}
	mut max_rows := u64(4096)
	stride := arch.spatial_stride()
	for st in plan.stages {
		if st.width > 0 && st.height > 0 && stride > 0 {
			tok := u64((st.width / stride) * (st.height / stride)) + u64(512)
			if tok * u64(2) > max_rows {
				max_rows = tok * u64(2)
			}
		}
	}
	if max_rows > u64(65536) {
		max_rows = u64(65536)
	}
	mut shared_tmp := voidptr(unsafe { nil })
	mut shared_tmp_transferred := false
	defer {
		if !shared_tmp_transferred && shared_tmp != unsafe { nil } {
			sync_stream_log(stream, 'resolve_live_lora_and_adapters.drop_tmp')
			cuda.free_device(shared_tmp)
		}
	}
	// Pre-compute max shared_tmp_bytes across ALL active LoRAs before allocating shared_tmp.
	resolved_loras, max_shared_tmp_bytes := prepare_live_lora_entries(eng, plan.loras, max_rows) or {
		cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
		return err
	}
	validate_resolved_lora_compat(resolved_loras, arch, bb_opt) or {
		cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
		return err
	}
	mut shared_tmp_bytes := max_shared_tmp_bytes
	if shared_tmp_bytes > 0 {
		shared_tmp = cuda.malloc_device(shared_tmp_bytes) or {
			cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
			return err
		}
	}
	for entry in resolved_loras {
		lu := entry.unit
		lora_key := lu.name.trim_space()
		found_path := entry.path
		parsed := entry.parsed
		if entry.has_standard {
			eng.load_gpu_lora_cached_pinned(lora_key, found_path, pinned, stream) or {
				cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
				return err
			}
		}
		gw := if entry.has_standard {
			eng.gpu_lora_cache[lora_key] or {
				cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
				return error('LoRA ${lora_key} missing from GPU cache after load')
			}
		} else {
			GpuModelWeights{}
		}
		for pair in parsed.pairs {
			mapped_key := remap_lora_key(pair.target_key, arch)
			if pair.format in [.lycoris_locon, .lycoris_loha, .lycoris_lokr, .lycoris_dora] {
				if bb_mut == unsafe { nil } {
					free_live_gpu_lora_temps(acc.flat, stream)
					return error('LoRA ${lora_key} uses ${pair.format.str()} format; active dense backbone weights required')
				}
				apply_lycoris_gpu_overlay(mut bb_mut, found_path, pair, mapped_key,
					resolve_lora_block_gain(&lu, mapped_key, 0), stream, mut acc.overlays) or {
					cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
					return err
				}
				continue
			}
			a_buf := gw.dense_tensors[pair.down_key] or { continue }
			b_buf := gw.dense_tensors[pair.up_key] or { continue }
			need_bytes := checked_mul_u64(checked_mul_u64(max_rows, u64(pair.rank)) or {
				cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
				return err
			}, u64(sizeof(f32))) or {
				cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
				return err
			}
			if need_bytes > shared_tmp_bytes {
				new_tmp := cuda.malloc_device(need_bytes) or {
					cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
					return err
				}
				if shared_tmp != unsafe { nil } {
					sync_stream_log(stream, 'resolve_live_lora_and_adapters.grow_tmp')
					cuda.free_device(shared_tmp)
				}
				shared_tmp = new_tmp
				shared_tmp_bytes = need_bytes
				rebind_lora_shared_tmp(mut acc, shared_tmp, shared_tmp_bytes)
			}
			ad := GpuLoraAdapter{
				a_mat:          a_buf.dev_ptr
				b_mat:          b_buf.dev_ptr
				in_dim:         pair.in_dim
				out_dim:        pair.out_dim
				rank:           pair.rank
				scale:          pair.alpha / f32(pair.rank) * resolve_lora_block_gain(&lu, mapped_key, 0)
				tmp_rank:       unsafe { &f32(shared_tmp) }
				tmp_rank_bytes: shared_tmp_bytes
			}
			mut bucket := acc.by_key[mapped_key] or { []GpuLoraAdapter{cap: 1} }
			bucket << ad
			acc.by_key[mapped_key] = bucket
			acc.flat << ad
			shared_tmp_transferred = true
		}
	}
	if shared_tmp != unsafe { nil } && acc.flat.len == 0 {
		sync_stream_log(stream, 'resolve_live_lora_and_adapters.unused_tmp')
		cuda.free_device(shared_tmp)
		shared_tmp = unsafe { nil }
	}
	emb_patch := if plan.embeddings.len > 0 {
		resolve_arch_embedding_patch(&eng.embeddings, plan.prompt, plan.embeddings, arch) or {
			cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
			return err
		}
	} else {
		PromptEmbeddingPatch{}
	}
	return acc.by_key, acc.flat, acc.overlays, eng.lora_epoch, emb_patch
}

fn free_live_gpu_lora_temps(loras_flat []GpuLoraAdapter, stream cuda.Stream) {
	if loras_flat.len == 0 {
		return
	}
	sync_stream_log(stream, 'free_live_gpu_lora_temps')
	mut seen := map[u64]bool{}
	for ad in loras_flat {
		p := u64(ad.tmp_rank)
		if ad.tmp_rank != unsafe { nil } && !seen[p] {
			seen[p] = true
			cuda.free_device(voidptr(ad.tmp_rank))
		}
	}
}

// wire_model_runtime_backend loads a real GPU runtime pipeline for arch under
// CUDA builds and registers its backend handler on eng. Returns an explicit
// error when required components are absent or on CPU-only builds; never
// registers fake or synthetic backends.
fn wire_model_runtime_backend(mut eng DiffusionEngine, model_name string, arch DiffusionArch, path string) ! {
	if path.trim_space().len == 0 {
		return error('cannot wire runtime backend for ${model_name}: empty model path')
	}
	if os.is_file(path) && path.ends_with('.safetensors') {
		part := partition_single_file_safetensors(path)!
		has_bb_part := part.backbone_exl3.len > 0 || part.backbone_dense.len > 0
		has_te_part := part.text_encoder_exl3.len > 0 || part.text_encoder_dense.len > 0
		has_vae_part := part.vae_keys.len > 0
		if !has_bb_part || !has_te_part || !has_vae_part {
			mut missing := []string{}
			if !has_bb_part {
				missing << 'backbone'
			}
			if !has_te_part {
				missing << 'text_encoder'
			}
			if !has_vae_part {
				missing << 'vae'
			}
			return error('single-file ${part.arch.str()} (${part.precision}) checkpoint incomplete for ${model_name}: missing ${missing.join(', ')} (backbone_exl3=${part.backbone_exl3.len}, backbone_dense=${part.backbone_dense.len}, te_exl3=${part.text_encoder_exl3.len}, te_dense=${part.text_encoder_dense.len}, vae_keys=${part.vae_keys.len})')
		}
		$if cuda ? {
			if !is_multi_arch_supported(part.arch) {
				return error('single-file ${part.arch.str()} (${part.precision}) is not supported by GpuMultiArchRuntime for ${model_name}')
			}
			free_active_gpu_runtimes(mut eng)
			// Never substitute an unrelated external text_encoder_dir (e.g. Qwen3-VL-8B)
			// for a self-contained single-file checkpoint whose TE/VAE are bundled.
			mut rt := load_gpu_multi_runtime(path, '', part.arch)!
			bb_w, te_w, vae_w := split_single_file_gpu_weights(mut rt.backbone_weights)
			rt.backbone_weights = bb_w
			rt.te_weights = te_w
			rt.vae_weights = vae_w
			if !multi_has_weights(&rt.backbone_weights) || !multi_has_weights(&rt.te_weights)
				|| !multi_has_weights(&rt.vae_weights) {
				has_bb := multi_has_weights(&rt.backbone_weights)
				has_te := multi_has_weights(&rt.te_weights)
				has_vae := multi_has_weights(&rt.vae_weights)
				rt.free()
				return error('single-file ${part.arch.str()} (${part.precision}) runtime components incomplete for ${model_name}: backbone=${has_bb} te=${has_te} vae=${has_vae} (backbone_exl3=${part.backbone_exl3.len}, backbone_dense=${part.backbone_dense.len}, te_exl3=${part.text_encoder_exl3.len}, te_dense=${part.text_encoder_dense.len}, vae_keys=${part.vae_keys.len})')
			}
			eng.active_multi_rt = &GpuMultiArchRuntime{
				...rt
			}
			eng.active_gpu_backend_model = model_name
			target_arch := part.arch
			is_distilled := (target_arch == .sdxl || target_arch == .sd15) && (is_distilled_diffusion_model(model_name) || is_distilled_diffusion_model(path))
			gen_fn := fn [mut eng, model_name, target_arch, is_distilled] (plan WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage, strength f32, mask_feather int) !EncodedImage {
				eff_plan, eff_mask := prepare_wired_edit_args(plan, init_image, mask, strength, mask_feather)!
				if eng.active_multi_rt != unsafe { nil } {
					mut active_rt := eng.active_multi_rt
					loras_by_key, loras_flat, overlays, _, emb_patch := resolve_live_lora_and_adapters(mut eng,
						&eff_plan, target_arch, &active_rt.backbone_weights, active_rt.stream)!
					defer {
						restore_and_free_lycoris_overlays(mut active_rt.backbone_weights,
							overlays, active_rt.stream)
						free_live_gpu_lora_temps(loras_flat, active_rt.stream)
					}
					mut unet_cns := if target_arch == .sd15 || target_arch == .sdxl {
						resolve_live_unet_controlnets(eng.cfg.controlnet_dir, &eff_plan, target_arch,
							active_rt.stream)!
					} else {
						[]GpuClassicControlNet{}
					}
					defer {
						free_live_unet_controlnets(mut unet_cns, active_rt.stream)
					}
					opt_adapters := resolve_live_optional_adapters(&eng, &eff_plan, target_arch)!
					active_rt.set_run_callbacks(eng.preview_cb, eng.cancel_check, bridge_step_progress_cb(eng.progress_cb))
					defer { active_rt.set_run_callbacks(unsafe { nil }, unsafe { nil }, unsafe { nil }) }
					return active_rt.generate_gpu_full(eff_plan, seed, init_image, eff_mask, control_maps,
						&emb_patch, opt_adapters.apply_to_multi_cfg(GpuMultiArchGenerateConfig{
							loras_flat:       loras_flat
							loras_by_key:     loras_by_key
							unet_controlnets: unet_cns
							is_distilled:     is_distilled
						}))
				}
				return error('${target_arch.str()} GPU runtime is not loaded for ${model_name}')
			}
			eng.register_backend(model_name, RegisteredBackend{
				arch:        part.arch
				name:        model_name
				generate_fn: gen_fn
			}) or {
				free_active_gpu_runtimes(mut eng)
				return err
			}
			return
		} $else {
			return error('single-file ${part.arch.str()} (${part.precision}) GPU runtime backend wiring requires CUDA build for ${model_name}')
		}
	}
	if !os.is_dir(path) {
		return error('model path does not exist for ${model_name}: ${path}')
	}
	$if cuda ? {
		match arch {
			.qwen_image_21, .qwen_image_v1 {
				dit_dir := resolve_qwen_dit_dir(path)!
				te_dir := resolve_runtime_text_encoder_dir(eng.cfg.text_encoder_dir, path)
				vae_dir := resolve_runtime_vae_dir(path, dit_dir)
				if !os.is_file(os.join_path(te_dir, 'config.json'))
					|| !os.is_file(os.join_path(vae_dir, 'config.json')) {
					return error('qwen GPU runtime components incomplete for ${model_name} in ${path} (dit=${dit_dir}, te=${te_dir}, vae=${vae_dir})')
				}
				free_active_gpu_runtimes(mut eng)
				mut rt := load_gpu_qwen_runtime(path, te_dir, arch)!
				cn_dir := find_optional_subdir(path, dit_dir, 'controlnet')
				if cn_dir.len > 0 {
					mut cn_file := os.join_path(cn_dir, 'model.safetensors')
					if !os.is_file(cn_file) {
						mut entries := os.ls(cn_dir) or { []string{} }
						entries.sort()
						for entry in entries {
							if entry.ends_with('.safetensors') {
								cn_file = os.join_path(cn_dir, entry)
								break
							}
						}
					}
					if os.is_file(cn_file) {
						rt.load_controlnet_weights(cn_file) or {
							rt.free()
							return err
						}
					}
				}
				eng.active_qwen_rt = &GpuQwenImageRuntime{
					...rt
				}
				eng.active_gpu_backend_model = model_name
				gen_fn := fn [mut eng, model_name, arch] (plan WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage, strength f32, mask_feather int) !EncodedImage {
					eff_plan, eff_mask := prepare_wired_edit_args(plan, init_image, mask, strength, mask_feather)!
					if eng.active_qwen_rt != unsafe { nil } {
						mut active_rt := eng.active_qwen_rt
						ctrl_flat := bind_qwen_control_lora(mut eng, mut active_rt, &eff_plan,
							arch)!
						defer {
							active_rt.clear_control_lora()
							free_live_gpu_lora_temps(ctrl_flat, active_rt.stream)
						}
						active_rt.set_preview_callback(eng.preview_cb, if eng.preview_cb != unsafe { nil } { 4 } else { 0 })
						active_rt.cancel_check = eng.cancel_check
						active_rt.progress_cb = bridge_step_progress_cb(eng.progress_cb)
						defer {
							active_rt.set_preview_callback(unsafe { nil }, 0)
							active_rt.cancel_check = unsafe { nil }
							active_rt.progress_cb = unsafe { nil }
						}
						return run_qwen_wired_generate(mut eng, mut active_rt, model_name, arch,
							eff_plan, seed, init_image, eff_mask, control_maps)
					}
					return error('qwen GPU runtime is not loaded for ${model_name}')
				}
				eng.register_backend(model_name, RegisteredBackend{
					arch:        arch
					name:        model_name
					generate_fn: gen_fn
				}) or {
					free_active_gpu_runtimes(mut eng)
					return err
				}
				return
			}
			.flux3_klein, .flux1, .flux2, .sd35, .sdxl, .sd15 {
				bb_dir := resolve_multi_backbone_dir(path)!
				te_dir := resolve_runtime_text_encoder_dir(eng.cfg.text_encoder_dir, path)
				vae_dir := resolve_runtime_vae_dir(path, bb_dir)
				has_te := dir_has_te_component_files(te_dir)
				has_vae := os.is_dir(vae_dir)
				if !has_te || !has_vae {
					return error('${arch.str()} GPU runtime components incomplete for ${model_name} in ${path} (backbone=${bb_dir}, te_exists=${has_te}, vae_exists=${has_vae})')
				}
				if arch == .flux1 {
					te2_dir := resolve_secondary_text_encoder_dir(path)
					if !dir_has_te_component_files(te2_dir) {
						return error('flux1 GPU runtime missing required text_encoder_2 for ${model_name} in ${path}')
					}
				}
				if arch == .flux3_klein && !os.is_file(os.join_path(te_dir, 'config.json')) {
					return error('flux3_klein GPU runtime missing text_encoder/config.json for ${model_name} in ${te_dir}')
				}
				free_active_gpu_runtimes(mut eng)
				mut rt := load_gpu_multi_runtime(path, te_dir, arch)!
				eng.active_multi_rt = &GpuMultiArchRuntime{
					...rt
				}
				eng.active_gpu_backend_model = model_name
				is_distilled := (arch == .sdxl || arch == .sd15) && (is_distilled_diffusion_model(model_name) || is_distilled_diffusion_model(path))
				gen_fn := fn [mut eng, model_name, arch, is_distilled] (plan WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage, strength f32, mask_feather int) !EncodedImage {
					eff_plan, eff_mask := prepare_wired_edit_args(plan, init_image, mask, strength, mask_feather)!
					if eng.active_multi_rt != unsafe { nil } {
						mut active_rt := eng.active_multi_rt
						loras_by_key, loras_flat, overlays, _, emb_patch := resolve_live_lora_and_adapters(mut eng,
							&eff_plan, arch, &active_rt.backbone_weights, active_rt.stream)!
						defer {
							restore_and_free_lycoris_overlays(mut active_rt.backbone_weights,
								overlays, active_rt.stream)
							free_live_gpu_lora_temps(loras_flat, active_rt.stream)
						}
						mut unet_cns := if arch == .sd15 || arch == .sdxl {
							resolve_live_unet_controlnets(eng.cfg.controlnet_dir, &eff_plan, arch,
								active_rt.stream)!
						} else {
							[]GpuClassicControlNet{}
						}
						defer {
							free_live_unet_controlnets(mut unet_cns, active_rt.stream)
						}
						qwen_taps := if arch == .flux3_klein {
							flux3_klein_default_tap_layers.clone()
						} else {
							[]int{}
						}
						opt_adapters := resolve_live_optional_adapters(&eng, &eff_plan, arch)!
						active_rt.set_run_callbacks(eng.preview_cb, eng.cancel_check, bridge_step_progress_cb(eng.progress_cb))
						defer { active_rt.set_run_callbacks(unsafe { nil }, unsafe { nil }, unsafe { nil }) }
						return active_rt.generate_gpu_full(eff_plan, seed, init_image, eff_mask, control_maps,
							&emb_patch, opt_adapters.apply_to_multi_cfg(GpuMultiArchGenerateConfig{
								loras_flat:       loras_flat
								loras_by_key:     loras_by_key
								unet_controlnets: unet_cns
								qwen_tap_layers:  qwen_taps
								is_distilled:     is_distilled
							}))
					}
					return error('${arch.str()} GPU runtime is not loaded for ${model_name}')
				}
				eng.register_backend(model_name, RegisteredBackend{
					arch:        arch
					name:        model_name
					generate_fn: gen_fn
				}) or {
					free_active_gpu_runtimes(mut eng)
					return err
				}
				return
			}
		}
	} $else {
		match arch {
			.qwen_image_21, .qwen_image_v1 {
				te_dir := resolve_runtime_text_encoder_dir(eng.cfg.text_encoder_dir, path)
				vae_dir := resolve_runtime_vae_dir(path, resolve_nested_quant_dir(path))
				if !os.is_file(os.join_path(te_dir, 'config.json'))
					|| !os.is_file(os.join_path(vae_dir, 'config.json')) {
					return error('GPU runtime backend wiring requires CUDA build for ${model_name} (arch=${arch.str()})')
				}
				te_cfg := load_qwen_text_encoder_config_local(te_dir, .exl3)!
				dit_cfg := qwen_dit_preset(arch)!
				vae_cfg := load_qwen21_vae_config_local(vae_dir)!
				wire_qwen_runtime_pipeline(mut eng, model_name, arch, te_cfg,
					QwenTextEncoderWeights{}, dit_cfg, QwenDitWeights{}, vae_cfg,
					QwenVaeWeights{}, map[string]map[string][]RuntimeLoraLayer{},
					[]ControlAdapter{}, eng.embeddings)!
			}
			.flux1, .flux2 {
				bpe_path := os.join_path(path, 'tokenizer', 'tokenizer.json')
				uni_path := os.join_path(path, 'tokenizer_2', 'tokenizer.json')
				if !os.is_file(bpe_path) || !os.is_file(uni_path) {
					return error('GPU runtime backend wiring requires CUDA build for ${model_name} (arch=${arch.str()})')
				}
				bpe_v := tokenizer.load_bpe_tokenizer(bpe_path)!
				uni_v := tokenizer.load_unigram_tokenizer(uni_path)!
				bpe_tok := &tokenizer.BpeTokenizer{ ...bpe_v }
				uni_tok := &tokenizer.UnigramTokenizer{ ...uni_v }
				distilled := model_name.to_lower().contains('schnell')
				wire_flux_runtime_backend(mut eng, model_name, arch, distilled, FluxModelWeights{},
					ClipTextWeights{}, T5TextWeights{}, VaeKlWeights{}, bpe_tok, uni_tok)!
			}
			.flux3_klein {
				cfg := flux3_klein_default_config()
				validate_flux3_klein_cpu_contract(cfg, Flux3KleinWeights{})!
			}
			.sd35 {
				cfg := build_arch_sd35_config('large')!
				eng.register_backend(model_name, RegisteredBackend{
					arch:        arch
					name:        model_name
					generate_fn: fn [cfg] (plan WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage, strength f32, mask_feather int) !EncodedImage {
						_ = init_image
						_ = mask
						_ = control_maps
						_ = strength
						_ = mask_feather
						if plan.stages.len == 0 {
							return error('sd35 CPU backend: empty workflow stages')
						}
						for st in plan.stages {
							mut cns := []Sd35ControlNet{}
							for cu in st.controlnets {
								cns << init_sd35_controlnet_deterministic(cfg, cu.model, u64(seed),
									1, 1.0)!
							}
							pipe := Sd35Pipeline{
								cfg:         cfg
								controlnets: cns
								rescale_phi: plan.rescale_phi
							}
							_ = run_sd35_denoising(&pipe, Sd35DenoiseParams{
								width:     st.width
								height:    st.height
								steps:     st.steps
								cfg_scale: st.cfg_scale
								scheduler: st.scheduler
								sampler:   st.sampler
								seed:      u64(seed)
							})!
						}
						return error('sd35 CPU backend: VAE decode weights unavailable on non-CUDA build')
					}
				})!
			}
			.sdxl, .sd15 {
				cfg := build_arch_unet_config(arch)!
				eng.register_backend(model_name, RegisteredBackend{
					arch:        arch
					name:        model_name
					generate_fn: fn [cfg, arch] (plan WorkflowPlan, seed i64, init_image ?DecodedPixels, mask ?DecodedPixels, control_maps []EncodedImage, strength f32, mask_feather int) !EncodedImage {
						_ = init_image
						_ = mask
						_ = control_maps
						_ = strength
						_ = mask_feather
						if plan.stages.len == 0 {
							return error('${arch.str()} CPU backend: empty workflow stages')
						}
						for st in plan.stages {
							mut cns := []ClassicControlNet{}
							for cu in st.controlnets {
								cns << init_classic_controlnet_deterministic(cfg, cu.model,
									u64(seed), [1], 1.0)!
							}
							pipe := SdUnetPipeline{
								cfg:         cfg
								controlnets: cns
								rescale_phi: plan.rescale_phi
							}
							_ = run_sd_unet_denoising(&pipe, SdUnetDenoiseParams{
								width:     st.width
								height:    st.height
								steps:     st.steps
								cfg_scale: st.cfg_scale
								scheduler: st.scheduler
								sampler:   st.sampler
								seed:      u64(seed)
							})!
						}
						return error('${arch.str()} CPU backend: VAE decode weights unavailable on non-CUDA build')
					}
				})!
			}
			else {
				return error('GPU runtime backend wiring requires CUDA build for ${model_name} (arch=${arch.str()})')
			}
		}
	}
}

// wire_gpu_checkpoint_weights loads a diffusion checkpoint's EXL3 or dense
// tensors onto device, ensures a bounded reusable workspace, and registers
// GPU residency on eng. Ownership of all device buffers transfers strictly to
// eng.active_gpu_weights; previously active GPU weights are freed first so
// model swaps never leak VRAM. Returns the total resident VRAM bytes loaded.
pub fn wire_gpu_checkpoint_weights(mut eng DiffusionEngine, model_name string, arch DiffusionArch, path string, stream cuda.Stream) !u64 {
	if model_name.trim_space().len == 0 {
		return error('wire_gpu_checkpoint_weights: model_name must not be empty')
	}
	if path.trim_space().len == 0 {
		return error('wire_gpu_checkpoint_weights: empty path for ${model_name}')
	}
	mut loaded := if os.is_file(path) && path.ends_with('.safetensors') {
		load_gpu_singlefile_weights(path, stream)!
	} else if os.is_dir(path) {
		nested_quant := resolve_nested_quant_dir(path)
		if nested_quant.len > 0 {
			load_gpu_exl3_manifest_weights(nested_quant, arch, stream)!
		} else if os.is_file(os.join_path(path, 'model.safetensors.index.json')) {
			load_gpu_sharded_exl3_weights(path, arch, stream)!
		} else if os.is_file(os.join_path(path, 'model.safetensors')) {
			load_gpu_safetensors_subset(os.join_path(path, 'model.safetensors'), '', stream)!
		} else {
			load_gpu_sharded_exl3_weights(path, arch, stream)!
		}
	} else {
		return error('wire_gpu_checkpoint_weights: path does not exist for ${model_name}: ${path}')
	}
	// Reserve a baseline reusable scratch allocation when the checkpoint has tensors.
	if loaded.workspace_bytes == 0 && (loaded.exl3_layers.len > 0 || loaded.dense_tensors.len > 0) {
		ensure_gpu_workspace(mut loaded, u64(4096)) or {
			free_gpu_weights(mut loaded)
			return err
		}
	}
	if eng.active_gpu_weights != unsafe { nil } {
		free_gpu_weights(mut eng.active_gpu_weights)
		eng.active_gpu_weights = unsafe { nil }
	}
	eng.active_gpu_weights = &GpuModelWeights{
		...loaded
	}
	eng.active_model = model_name
	eng.active_arch = arch
	eng.has_active_model = true
	eng.model_archs[model_name] = arch
	eng.model_paths[model_name] = path
	eng.model_sizes[model_name] = loaded.total_vram_bytes
	return loaded.total_vram_bytes
}

// run_gpu_stage_step dispatches one architecture-appropriate GPU runner stage
// against the active loaded GPU weights, updating engine GPU execution telemetry.
pub fn (mut e DiffusionEngine) run_gpu_stage_step(x_bf16 voidptr, norm_out voidptr, w_conv voidptr, b_conv voidptr, conv_out voidptr, up_out voidptr, gamma voidptr, beta voidptr, mean &f32, std &f32, shift voidptr, scale voidptr, gate voidptr, q voidptr, k voidptr, v voidptr, attn_out voidptr, out_bf16 voidptr, pos_buf &int, rope_dims []int, theta f32, n int, c_in int, h_in int, w_in int, c_out int, num_heads int, head_dim int, eps f32, sm_scale f32, d_nonfinite &int, stream cuda.Stream) ! {
	if e.active_gpu_weights != unsafe { nil } {
		gw := e.active_gpu_weights
		match gw.arch {
			.qwen_image_21 {
				gpu_qwen21_vae_stage(x_bf16, gamma, norm_out, w_conv, b_conv, conv_out, mean,
					std, up_out, n, c_in, h_in, w_in, c_out, eps, true, up_out != unsafe { nil },
					mean != unsafe { nil } && std != unsafe { nil }, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
			.sdxl, .sd15 {
				gpu_unet_resnet_step(x_bf16, gamma, beta, norm_out, w_conv, b_conv, conv_out,
					unsafe { nil }, up_out, n, c_in, h_in, w_in, c_out, 32, eps,
					up_out != unsafe { nil }, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
			.flux3_klein, .flux2, .flux1, .sd35, .qwen_image_v1 {
				is_4d := gw.arch == .flux3_klein
				seq_len := h_in * w_in
				gpu_dit_attention_block(x_bf16, shift, scale, gate, norm_out, q, k, v, attn_out,
					out_bf16, pos_buf, is_4d, rope_dims, theta, seq_len, seq_len, num_heads,
					head_dim, 0, eps, sm_scale, d_nonfinite, stream)!
				e.gpu_run_stats.finite_checks++
			}
		}
		e.gpu_run_stats.steps++
		return
	}
	return error('run_gpu_stage_step: no active GPU weights loaded')
}

// run_gpu_linear_and_denoise invokes gpu_linear_bf16 on a named EXL3 or dense
// layer from active_gpu_weights and optionally runs a single FP32 denoise step.
pub fn (mut e DiffusionEngine) run_gpu_linear_and_denoise(layer_name string, x_bf16 voidptr, out_bf16 voidptr, rows int, k_dim int, n_dim int, loras []GpuLoraAdapter, x_f32 &f32, uncond_f32 &f32, cond_f32 &f32, cfg_out_f32 &f32, d_prev_f32 &f32, next_x_f32 &f32, lat_n i64, guidance_scale f32, dt f32, use_dpmpp bool, stream cuda.Stream) ! {
	if e.active_gpu_weights != unsafe { nil } {
		mut gw := e.active_gpu_weights
		exl3_opt := if layer := gw.exl3_layers[layer_name] {
			?GpuExl3Layer(layer)
		} else {
			?GpuExl3Layer(none)
		}
		dense_opt := if d := gw.dense_tensors[layer_name] {
			?GpuTensorBuf(d)
		} else {
			?GpuTensorBuf(none)
		}
		gpu_linear_bf16(x_bf16, exl3_opt, dense_opt, out_bf16, rows, k_dim, n_dim, mut gw,
			loras, stream)!
		e.gpu_run_stats.linear_calls++
		e.gpu_run_stats.lora_calls += u64(loras.len)
		if lat_n > 0 {
			c_cur := if use_dpmpp && d_prev_f32 != unsafe { nil } { f32(1.5) * dt } else { dt }
			c_prev := if use_dpmpp && d_prev_f32 != unsafe { nil } { f32(-0.5) * dt } else { f32(0.0) }
			gpu_denoise_step_f32(x_f32, uncond_f32, cond_f32, cfg_out_f32, d_prev_f32, next_x_f32,
				lat_n, guidance_scale, e.default_rescale_phi, dt, use_dpmpp, 1.0, c_cur, c_prev, stream)!
			e.gpu_run_stats.steps++
		}
		return
	}
	return error('run_gpu_linear_and_denoise: no active GPU weights loaded')
}
