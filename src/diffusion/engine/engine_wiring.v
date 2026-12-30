module engine

import cuda
import media
import os
import tokenizer
import diffusion.core
import diffusion.cpu_arch
import diffusion.cpu_arch_te
import diffusion.gpu_pipeline
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.imaging

// has_diffusion_runtime_manifest reports whether model_dir has a root or nested
// (5bit/4bit/3bit) quantization.json or transformer_config.json manifest, or a
// diffusers-style transformer/ or unet/ directory containing safetensors shards.
fn has_diffusion_runtime_manifest(model_dir string) bool {
	if gpu_pipeline.resolve_nested_quant_dir(model_dir).len > 0 {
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
	return gpu_pipeline.dir_has_safetensors_file(os.join_path(model_dir, 'transformer'))
		|| gpu_pipeline.dir_has_safetensors_file(os.join_path(model_dir, 'unet'))
}

fn resolve_runtime_text_encoder_dir(cfg_te_dir string, model_dir string) string {
	local_te := os.join_path(model_dir, 'text_encoder')
	if gpu_pipeline.dir_has_te_component_files(local_te) {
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
	entries := os.ls(models_dir) or {
		errs << 'os.ls failed for ${models_dir}: ${err}'
		return 0
	}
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
			arch := core.parse_diffusion_arch(arch_name) or {
				errs << 'arch parse failed for ${name}: ${err}'
				continue
			}
			eng.model_archs[name] = arch
			if gpu_pipeline.resolve_nested_quant_dir(full).len > 0 {
				layer_cnt := inspect_exl3_model_dir(full, arch) or {
					errs << 'exl3 manifest validation warning for ${name}: ${err}'
					-1
				}
				if layer_cnt == 0 {
					errs << 'exl3 manifest validation warning for ${name}: 0 descriptors'
				}
			}
			eng.model_paths[name] = full
			eng.model_sizes[name] = core.dir_or_file_size_bytes(full)
			eng.model_mtimes[name] = mtime
			eng.pipelines.register(media.MediaPipelineInfo{
				id:                  name
				kind:                .image
				arch:                arch.str()
				supports_rgba:       arch.supports_rgba()
				supports_edit:       true
				supports_controlnet: true
			}) or {
				errs << 'pipeline registration failed for ${name}: ${err}'
			}
			discovered++
		}
	}
	return discovered
}

// inspect_exl3_model_dir validates an EXL3 diffusion checkpoint directory's
// quantization.json manifest (at root or nested 5bit/4bit/3bit) and
// architecture-specific key contract.
fn inspect_exl3_model_dir(model_dir string, arch core.DiffusionArch) !int {
	nested_dir := gpu_pipeline.resolve_nested_quant_dir(model_dir)
	quant_dir := if nested_dir.len > 0 { nested_dir } else { model_dir }
	manifest, descs := core.load_exl3_diffusion_descriptors(quant_dir, false)!
	mut max_scratch := u64(0)
	for d in descs {
		sc := core.exl3_scratch_bytes(1, d.in_features, d.out_features)
		if sc > max_scratch {
			max_scratch = sc
		}
	}
	match arch {
		.qwen_image_21, .qwen_image_v1 {
			preset := cpu_arch.qwen_dit_preset(arch)!
			dit_layers := cpu_arch.validate_qwen21_dit_exl3_manifest(&manifest, preset.num_layers)!
			if dit_layers <= 0 {
				return error('qwen dit exl3 manifest has 0 layers for ${arch.str()}')
			}
			vae_dir := resolve_runtime_vae_dir(model_dir, quant_dir)
			if os.is_dir(vae_dir) {
				vae_cfg := cpu_arch.load_qwen21_vae_config_local(vae_dir)!
				if vae_cfg.base_dim <= 0 {
					return error('qwen vae config has invalid base_dim for ${arch.str()}')
				}
			}
		}
		.flux3_klein {
			cfg := cpu_arch.flux3_klein_default_config()
			mut keys := []string{cap: descs.len}
			for d in descs {
				keys << d.name
			}
			cpu_arch.flux3_klein_validate_exl3_manifest(keys, &cfg)!
			pairs := cpu_arch.flux3_klein_flow_map_sigmas(cfg.default_steps, cfg.default_shift)!
			if pairs.len == 0 { return error('flux3_klein flow-map schedule is empty') }
		}
		.flux1, .flux2 {
			fc := cpu_arch.build_arch_flux_config(arch, false)!
			vc := cpu_arch.build_arch_vae_kl_config(arch)!
			if fc.hidden_size <= 0 || vc.z_channels <= 0 {
				return error('invalid flux/vae config for ${arch.str()}')
			}
		}
		.sd35 {
			sc := cpu_arch.build_arch_sd35_config('large')!
			vc := cpu_arch.build_arch_vae_kl_config(arch)!
			if sc.hidden_size <= 0 || vc.z_channels <= 0 {
				return error('invalid sd35/vae config for ${arch.str()}')
			}
		}
		.sdxl, .sd15 {
			uc := cpu_arch.build_arch_unet_config(arch)!
			vc := cpu_arch.build_arch_vae_kl_config(arch)!
			if uc.in_channels <= 0 || vc.z_channels <= 0 {
				return error('invalid unet/vae config for ${arch.str()}')
			}
		}
	}
	return descs.len
}

// inspect_text_encoder_exl3_dir validates sharded EXL3 safetensors triplets
// for Qwen-VL or CLIP/T5 text encoders and builds canonical key mappings.
fn inspect_text_encoder_exl3_dir(dir string, arch core.DiffusionArch) !int {
	match arch {
		.qwen_image_21, .qwen_image_v1 {
			layout := cpu_arch_te.load_qwen_text_encoder_exl3_layout(dir)!
			if os.is_file(os.join_path(dir, 'config.json')) {
				cfg := cpu_arch_te.load_qwen_text_encoder_config_local(dir, .exl3)!
				tmap := cpu_arch_te.build_qwen_text_encoder_tensor_map(&cfg)
				if tmap.layer_keys.len == 0 {
					return error('qwen text encoder tensor map is empty in ${dir}')
				}
			}
			return layout.layers.len
		}
		else {
			layout := cpu_arch_te.load_clip_t5_exl3_layout(dir)!
			return layout.layers.len
		}
	}
}

// inspect_lora_safetensors_header reads LoRA pair metadata, remaps keys into
// the active architecture's canonical module namespace, and optionally verifies
// (A, B) FP32 payload matrices.
fn inspect_lora_safetensors_header(path string, name string, arch core.DiffusionArch, verify_payloads bool) !int {
	parsed := core.parse_lora_safetensors(path, name)!
	mut mapped := 0
	for pair in parsed.pairs {
		remapped := core.remap_lora_key(pair.target_key, arch)
		if remapped.len == 0 {
			return error('failed to remap lora key ${pair.target_key} for ${arch.str()}')
		}
		if verify_payloads {
			_, _ := core.load_lora_weights_f32_pair(path, &pair)!
		}
		mapped++
	}
	return mapped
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
			removed := e.embeddings.remove(clean)
			if base != clean && !e.embeddings.remove(base) && !removed {
				eprintln('[diffusion] evict_adapter: embedding ${clean} not present')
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

// free_active_gpu_runtimes releases the active Qwen or multi-arch GPU runtime
// if loaded and removes any dynamically auto-wired GPU backend entry.
fn free_active_gpu_runtimes(mut eng DiffusionEngine) {
	if eng.active_qwen_rt != unsafe { nil } {
		if eng.active_qwen_rt.has_stream && eng.active_qwen_rt.stream != unsafe { nil } {
			core.sync_stream_log(eng.active_qwen_rt.stream, 'free_active_gpu_runtimes.qwen')
			detach_runtime_stream(mut eng, eng.active_qwen_rt.stream)
		}
		eng.active_qwen_rt.free()
		eng.active_qwen_rt = unsafe { nil }
	}
	if eng.active_multi_rt != unsafe { nil } {
		if eng.active_multi_rt.has_stream && eng.active_multi_rt.stream != unsafe { nil } {
			core.sync_stream_log(eng.active_multi_rt.stream, 'free_active_gpu_runtimes')
			detach_runtime_stream(mut eng, eng.active_multi_rt.stream)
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
		core.sync_stream_log(act_stream, 'free_gpu_adapter_caches')
	}
	lora_keys := eng.gpu_lora_cache.keys()
	for k in lora_keys {
		mut w := eng.gpu_lora_cache[k] or { continue }
		gpu_weights.free_gpu_weights(mut w)
		eng.gpu_lora_cache.delete(k)
	}
	eng.lora_lru.clear()
	cn_keys := eng.gpu_controlnet_cache.keys()
	for k in cn_keys {
		mut w := eng.gpu_controlnet_cache[k] or { continue }
		gpu_weights.free_gpu_weights(mut w)
		eng.gpu_controlnet_cache.delete(k)
	}
	eng.controlnet_lru.clear()
}

// free_all_gpu_resources releases every active GPU runtime, checkpoint weight
// buffer, and cached LoRA/ControlNet adapter owned by eng. Idempotent.
fn free_all_gpu_resources(mut eng DiffusionEngine) {
	act_stream := active_gpu_stream(&eng)
	if act_stream != unsafe { nil } {
		core.sync_stream_log(act_stream, 'free_all_gpu_resources')
	}
	free_active_gpu_runtimes(mut eng)
	if eng.active_gpu_weights != unsafe { nil } {
		gpu_weights.free_gpu_weights(mut eng.active_gpu_weights)
		eng.active_gpu_weights = unsafe { nil }
	}
	free_gpu_adapter_caches(mut eng)
}

pub fn evict_gpu_cache_lru(mut cache map[string]&gpu_weights.GpuModelWeights, mut lru map[string]CachedAssetMeta, budget u64, pinned map[string]bool, act_stream cuda.Stream) {
	evict_gpu_cache_lru_ex(mut cache, mut lru, budget, false, pinned, act_stream)
}

fn evict_gpu_cache_lru_ex(mut cache map[string]&gpu_weights.GpuModelWeights, mut lru map[string]CachedAssetMeta, budget u64, evict_all bool, pinned map[string]bool, act_stream cuda.Stream) {
	if !evict_all && budget == 0 {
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
	for (evict_all || total > budget) && cache.len > 0 {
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
			core.sync_stream_log(act_stream, 'evict_gpu_cache_lru')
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
		gpu_weights.free_gpu_weights(mut w)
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

fn normalize_gpu_lora_weights_bf16(mut loaded gpu_weights.GpuModelWeights, stream cuda.Stream) ! {
	keys := loaded.dense_tensors.keys()
	mut to_free := []voidptr{}
	mut drop_keys := []string{}
	mut sync_needed := false
	defer {
		if to_free.len > 0 {
			if sync_needed {
				core.sync_stream_log(stream, 'normalize_gpu_lora_weights_bf16.cleanup')
			}
			for ptr in to_free {
				if ptr != unsafe { nil } {
					cuda.free_device(ptr)
				}
			}
		}
	}
	for k in keys {
		buf := loaded.dense_tensors[k] or { continue }
		if k.ends_with('.alpha') {
			drop_keys << k
			if buf.dev_ptr != unsafe { nil } {
				to_free << buf.dev_ptr
			}
			if loaded.total_vram_bytes >= buf.bytes {
				loaded.total_vram_bytes -= buf.bytes
			}
			continue
		}
		dt := core.validate_lora_tensor_dtype_supported(buf.dtype, k)!
		if dt == 'BF16' {
			if buf.dtype != 'BF16' {
				loaded.dense_tensors[k] = gpu_weights.GpuTensorBuf{
					...buf
					dtype: 'BF16'
				}
			}
			continue
		}
		elem_bytes := if dt == 'F16' { u64(2) } else { u64(4) }
		if buf.dev_ptr == unsafe { nil } || buf.bytes == 0 || buf.bytes % elem_bytes != 0 {
			return error('load_gpu_lora_cached: invalid ${dt} LoRA buffer for ${k} (bytes=${buf.bytes})')
		}
		elems := buf.bytes / elem_bytes
		out_bytes := core.checked_mul_u64(elems, u64(2))!
		d_bf16 := cuda.malloc_device(out_bytes)!
		rc := if dt == 'F16' {
			cuda.diff_cast_bf16_f16(buf.dev_ptr, d_bf16, i64(elems), 1, stream)
		} else {
			cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, i64(elems), 1, stream)
		}
		if rc != 0 {
			cuda.free_device(d_bf16)
			return error('load_gpu_lora_cached: ${dt}->BF16 cast failed for ${k} rc=${rc}')
		}
		base_vram := if loaded.total_vram_bytes >= buf.bytes {
			loaded.total_vram_bytes - buf.bytes
		} else {
			u64(0)
		}
		new_total := core.checked_add_u64(base_vram, out_bytes) or {
			core.sync_stream_log(stream, 'normalize_gpu_lora_weights_bf16.add_err')
			cuda.free_device(d_bf16)
			return err
		}
		sync_needed = true
		to_free << buf.dev_ptr
		loaded.total_vram_bytes = new_total
		loaded.dense_tensors[k] = gpu_weights.GpuTensorBuf{
			name:    buf.name
			dev_ptr: d_bf16
			bytes:   out_bytes
			dtype:   'BF16'
			shape:   buf.shape.clone()
		}
	}
	for k in drop_keys {
		loaded.dense_tensors.delete(k)
	}
	if sync_needed {
		rc_s := cuda.stream_synchronize(stream)
		if rc_s != 0 {
			return error('load_gpu_lora_cached: stream_synchronize after BF16 cast failed rc=${rc_s}')
		}
		sync_needed = false
	}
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
	pair_cnt := inspect_lora_safetensors_header(path, key, e.active_arch, false)!
	if pair_cnt <= 0 { return error('load_gpu_lora_cached: lora ${key} contains 0 tensor pairs') }
	hdr := core.read_safetensors_header(path)!
	for tk, ti in hdr.tensors {
		if tk.ends_with('.alpha') {
			continue
		}
		core.validate_lora_tensor_dtype_supported(ti.dtype, tk)!
	}
	$if cuda ? {
		mut loaded := gpu_weights.load_gpu_safetensors_subset(path, '', stream)!
		normalize_gpu_lora_weights_bf16(mut loaded, stream) or {
			gpu_weights.free_gpu_weights(mut loaded)
			return err
		}
		e.lora_lru_seq++
		e.lora_epoch++
		sz := if loaded.total_vram_bytes > 0 { loaded.total_vram_bytes } else { file_sz }
		e.gpu_lora_cache[key] = &gpu_weights.GpuModelWeights{
			...loaded
		}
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
fn build_clip_t5_preset_configs() (cpu_arch_te.ClipEncoderConfig, cpu_arch_te.ClipEncoderConfig, cpu_arch_te.T5EncoderConfig) {
	return cpu_arch_te.clip_l_config(), cpu_arch_te.clip_g_config(), cpu_arch_te.t5_xxl_config()
}

// wire_flux_runtime_backend constructs a FluxPipeline and registers a backend
// handler dispatching txt2img, img2img, inpaint, and hires_refine stages.
fn wire_flux_runtime_backend(mut eng DiffusionEngine, model_name string, arch core.DiffusionArch, distilled bool, flux_w &cpu_arch.FluxModelWeights, clip_w cpu_arch_te.ClipTextWeights, t5_w cpu_arch_te.T5TextWeights, vae_w &cpu_arch.VaeKlWeights, bpe_tok &tokenizer.BpeTokenizer, uni_tok &tokenizer.UnigramTokenizer) ! {
	f_cfg := cpu_arch.build_arch_flux_config(arch, distilled)!
	model_v := cpu_arch.new_flux_model(&f_cfg, flux_w)!
	model := &cpu_arch.FluxModel{ ...model_v }
	c_cfg, _, t_cfg := build_clip_t5_preset_configs()
	mut clip_v := cpu_arch_te.new_clip_encoder(&c_cfg, clip_w)!
	clip_v.set_bpe_tokenizer(bpe_tok)
	clip_enc := &cpu_arch_te.ClipTextEncoder{ ...clip_v }
	mut t5_v := cpu_arch_te.new_t5_encoder(&t_cfg, t5_w)!
	t5_v.set_unigram_tokenizer(uni_tok)
	t5_enc := &cpu_arch_te.T5TextEncoder{ ...t5_v }
	v_cfg := cpu_arch.build_arch_vae_kl_config(arch)!
	vae_v := cpu_arch.new_autoencoder_kl(&v_cfg, vae_w)!
	vae := &cpu_arch.AutoencoderKL{ ...vae_v }
	mut pipe := cpu_arch.FluxPipeline{
		model:    model
		clip_enc: clip_enc
		t5_enc:   t5_enc
		vae:      vae
	}
	gen_fn := fn [mut pipe, mut eng] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
		_ = control_maps
		if plan.stages.len == 0 {
			return error('flux workflow plan has no stages')
		}
		pipe.rescale_phi = plan.rescale_phi
		empty_loras := cpu_arch.FluxLoraBundle{}
		clip_patch := core.build_prompt_embedding_patch(&eng.embeddings, plan.prompt, plan.embeddings,
			'clip_l', 768)!
		t5_patch := core.build_prompt_embedding_patch(&eng.embeddings, plan.prompt, plan.embeddings,
			't5_xxl', 4096)!
		mut last_img := core.EncodedImage{}
		for st in plan.stages {
			req := core.ImageGenRequest{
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
					pipe.generate_txt2img(&req, &empty_loras, []cpu_arch.FluxControlInput{}, &clip_patch,
						&t5_patch)!
				}
				.img2img {
					_ = init_image or { return error('img2img requires init image') }
					edit_req := core.ImageEditRequest{
						base:         req
						strength:     strength
						mask_feather: mask_feather
					}
					pipe.generate_img2img(&edit_req, &empty_loras, []cpu_arch.FluxControlInput{},
						&clip_patch, &t5_patch)!
				}
				.inpaint {
					_ = mask or { return error('inpaint requires mask image') }
					edit_req := core.ImageEditRequest{
						base:         req
						strength:     strength
						mask_feather: mask_feather
					}
					pipe.generate_inpaint(&edit_req, &empty_loras, []cpu_arch.FluxControlInput{},
						&clip_patch, &t5_patch)!
				}
				.hires_refine, .upscale {
					pipe.generate_hires_refine(&req, st.width, st.height, st.steps, st.denoise,
						&empty_loras, []cpu_arch.FluxControlInput{}, &clip_patch, &t5_patch)!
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
fn validate_flux3_klein_cpu_contract(cfg &cpu_arch.Flux3KleinConfig, weights &cpu_arch.Flux3KleinWeights) ! {
	model := cpu_arch.new_flux3_klein_model(cfg, weights)!
	pairs := cpu_arch.flux3_klein_flow_map_sigmas(cfg.default_steps, cfg.default_shift)!
	if pairs.len == 0 {
		return error('flux3_klein flow-map schedule is empty')
	}
	empty_loras := cpu_arch.FluxLoraBundle{}
	p0 := pairs[0]
	vel := model.forward_flow_map([]f32{}, 1, 1, []f32{}, 1, 1, []f32{}, 1, f32(p0.t),
		f32(p0.target_t), f32(0.0), &empty_loras, []cpu_arch.Flux3KleinControlInput{})!
	if vel.len == 0 { return error('flux3_klein forward_flow_map returned empty velocity') }
	return error('flux3_klein GPU runtime backend wiring requires CUDA build')
}

// classify_loaded_single_file_key classifies either raw single-file keys or
// canonicalized post-load keys into their owning component namespace.
fn classify_loaded_single_file_key(k string) core.SingleFileNamespace {
	ns, _ := core.classify_single_file_namespace(k)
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
fn split_single_file_gpu_weights(mut src gpu_weights.GpuModelWeights) (gpu_weights.GpuModelWeights, gpu_weights.GpuModelWeights, gpu_weights.GpuModelWeights) {
	mut bb := gpu_weights.GpuModelWeights{
		arch:                src.arch
		exl3_layers:         map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors:       map[string]gpu_weights.GpuTensorBuf{}
		workspace_ptr:       src.workspace_ptr
		workspace_bytes:     src.workspace_bytes
		total_vram_bytes:    src.workspace_bytes
		fp8_stream:          src.fp8_stream
		allow_unscaled_fp8:  src.allow_unscaled_fp8
		use_native_fp8_gemm: src.use_native_fp8_gemm
		svdquant_group_size: src.svdquant_group_size
	}
	mut te := gpu_weights.GpuModelWeights{
		arch:                src.arch
		exl3_layers:         map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors:       map[string]gpu_weights.GpuTensorBuf{}
		fp8_stream:          src.fp8_stream
		allow_unscaled_fp8:  src.allow_unscaled_fp8
		use_native_fp8_gemm: src.use_native_fp8_gemm
		svdquant_group_size: src.svdquant_group_size
	}
	mut vae := gpu_weights.GpuModelWeights{
		arch:                src.arch
		exl3_layers:         map[string]gpu_weights.GpuExl3Layer{}
		dense_tensors:       map[string]gpu_weights.GpuTensorBuf{}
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

fn read_gpu_tensor_as_f32(buf &gpu_weights.GpuTensorBuf, stream cuda.Stream) ![]f32 {
	if buf.dev_ptr == unsafe { nil } || buf.bytes == 0 {
		return error('read_gpu_tensor_as_f32: empty or nil buffer for ${buf.name}')
	}
	gpu_sd_flux.d2_check_rc(cuda.stream_synchronize(stream), 'lycoris.base_sync(${buf.name})')!
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'F32' || dt == 'FP32' || dt == 'FLOAT32' {
		n := int(buf.bytes / 4)
		mut out := []f32{len: n}
		gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(out.data, buf.dev_ptr, buf.bytes,
			cuda.cuda_memcpy_device_to_host), 'lycoris.base_d2h_f32(${buf.name})')!
		return out
	}
	if dt == 'BF16' || dt == 'BFLOAT16' {
		n := int(buf.bytes / 2)
		mut raw := []u16{len: n}
		gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(raw.data, buf.dev_ptr, buf.bytes,
			cuda.cuda_memcpy_device_to_host), 'lycoris.base_d2h_bf16(${buf.name})')!
		mut out := []f32{len: n}
		for i, bv in raw {
			out[i] = core.bf16_bits_to_f32(bv)
		}
		return out
	}
	if dt == 'F16' || dt == 'FP16' || dt == 'FLOAT16' {
		n := int(buf.bytes / 2)
		mut raw := []u16{len: n}
		gpu_sd_flux.d2_check_rc(cuda.memcpy_sync(raw.data, buf.dev_ptr, buf.bytes,
			cuda.cuda_memcpy_device_to_host), 'lycoris.base_d2h_f16(${buf.name})')!
		mut out := []f32{len: n}
		for i, hv in raw {
			out[i] = core.f16_bits_to_f32(hv)
		}
		return out
	}
	return error('read_gpu_tensor_as_f32: unsupported base dtype ${buf.dtype} for ${buf.name}')
}

fn find_lycoris_base_key(w &gpu_weights.GpuModelWeights, mapped_key string, target_key string) string {
	for k in [mapped_key, '${mapped_key}.weight', target_key, '${target_key}.weight'] {
		if k.len > 0 && k in w.dense_tensors {
			return k
		}
	}
	return ''
}

fn apply_lycoris_gpu_overlay(mut w gpu_weights.GpuModelWeights, path string, pair &core.LoraPair, mapped_key string, strength f32, stream cuda.Stream, mut overlays []gpu_weights.LycorisGpuOverlay) ! {
	base_key := find_lycoris_base_key(&w, mapped_key, pair.target_key)
	if base_key.len == 0 {
		return error('LyCORIS ${pair.format.str()} target ${mapped_key} (${pair.target_key}) has no dense base weight in active backbone')
	}
	cur_buf := w.dense_tensors[base_key] or {
		return error('LyCORIS base weight missing for ${base_key}')
	}
	base_f32 := read_gpu_tensor_as_f32(&cur_buf, stream)!
	merged_bf16 := core.materialize_lycoris_overlay_bf16(path, pair, base_f32, strength, f32(1e-6))!
	merged_bytes := core.checked_mul_u64(u64(merged_bf16.len), u64(2))!
	d_merged := cuda.malloc_device(merged_bytes)!
	rc_h2d := cuda.memcpy_async(d_merged, merged_bf16.data, merged_bytes,
		cuda.cuda_memcpy_host_to_device, stream)
	if rc_h2d != 0 {
		cuda.free_device(d_merged)
		return error('LyCORIS H2D upload failed for ${base_key} rc=${rc_h2d}')
	}
	gpu_sd_flux.d2_check_rc(cuda.stream_synchronize(stream), 'lycoris.overlay_sync(${base_key})') or {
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
		gpu_weights.GpuTensorBuf{}, false
	}
	if is_first && has_orig_cache {
		w.bf16_cache.delete(base_key)
	}
	overlays << gpu_weights.LycorisGpuOverlay{
		key:             base_key
		has_orig_cache:  has_orig_cache
		orig_cache_buf:  orig_cache_buf
		orig_dense_buf:  cur_buf
		merged_dev_ptr:  d_merged
		merged_bytes:    merged_bytes
		is_first_on_key: is_first
	}
	w.dense_tensors[base_key] = gpu_weights.GpuTensorBuf{
		name:    cur_buf.name
		dev_ptr: d_merged
		bytes:   merged_bytes
		dtype:   'BF16'
		shape:   cur_buf.shape.clone()
	}
}

fn restore_and_free_lycoris_overlays(mut w gpu_weights.GpuModelWeights, overlays []gpu_weights.LycorisGpuOverlay, stream cuda.Stream) {
	if overlays.len == 0 {
		return
	}
	core.sync_stream_log(stream, 'restore_and_free_lycoris_overlays')
	for i := overlays.len - 1; i >= 0; i-- {
		ov := overlays[i]
		if ov.is_first_on_key {
			w.dense_tensors[ov.key] = ov.orig_dense_buf
			if cur := w.bf16_cache[ov.key] {
				if cur.dev_ptr != unsafe { nil }
					&& (!ov.has_orig_cache || cur.dev_ptr != ov.orig_cache_buf.dev_ptr)
					&& cur.dev_ptr != ov.merged_dev_ptr {
					cuda.free_device(cur.dev_ptr)
				}
			}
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

fn cleanup_live_lora_accum(mut bb_mut gpu_weights.GpuModelWeights, mut acc gpu_weights.LiveLoraAccum, stream cuda.Stream) {
	if bb_mut != unsafe { nil } {
		restore_and_free_lycoris_overlays(mut bb_mut, acc.overlays, stream)
	}
	free_live_gpu_lora_temps(acc.flat, stream)
	acc.by_key.clear()
	acc.flat.clear()
	acc.overlays.clear()
}

pub fn resolve_live_lora_and_adapters(mut eng DiffusionEngine, plan &core.WorkflowPlan, arch core.DiffusionArch, bb_opt &gpu_weights.GpuModelWeights, stream cuda.Stream) !(map[string][]gpu_weights.GpuLoraAdapter, []gpu_weights.GpuLoraAdapter, []gpu_weights.LycorisGpuOverlay, u64, core.PromptEmbeddingPatch) {
	mut acc := gpu_weights.LiveLoraAccum{}
	mut bb_mut := unsafe { &gpu_weights.GpuModelWeights(bb_opt) }
	// Load optional T2I/IP adapters through confined paths (fail closed on unsupported arch);
	// Qwen Control-LoRA is bound via bind_qwen_control_lora on GpuQwenImageRuntime.
	if arch == .qwen_image_21 || arch == .qwen_image_v1 {
		if plan.t2i_adapters.len > 0 || plan.ip_adapters.len > 0 {
			no_ctrl := core.WorkflowPlan{
				t2i_adapters: plan.t2i_adapters
				ip_adapters:  plan.ip_adapters
			}
			opt := resolve_live_optional_adapters(eng, &no_ctrl, arch)!
			if opt.has_t2i || opt.has_ip {
				eprintln('[diffusion] optional adapters active for ${arch.str()}: t2i=${opt.has_t2i} ip=${opt.has_ip}')
			}
		}
	}
	// Pin every active LoRA (top-level + per-stage) and Control-LoRA key so LRU eviction cannot UAF.
	eff_loras := collect_effective_plan_loras(plan)
	mut pinned := map[string]bool{}
	for lu in eff_loras {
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
			core.sync_stream_log(stream, 'resolve_live_lora_and_adapters.drop_tmp')
			cuda.free_device(shared_tmp)
		}
	}
	// Pre-compute max shared_tmp_bytes across ALL active LoRAs before allocating shared_tmp.
	resolved_loras, max_shared_tmp_bytes := prepare_live_lora_entries(eng, eff_loras, max_rows) or {
		cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
		return err
	}
	for entry in resolved_loras {
		validate_lora_unit_runtime_support(entry) or {
			cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
			return err
		}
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
			&gpu_weights.GpuModelWeights{}
		}
		for pair in parsed.pairs {
			mapped_key := core.remap_lora_key(pair.target_key, arch)
			total_blocks := core.arch_lora_total_blocks(arch, mapped_key)
			if pair.format in [.lycoris_locon, .lycoris_loha, .lycoris_lokr, .lycoris_dora] {
				if bb_mut == unsafe { nil } {
					free_live_gpu_lora_temps(acc.flat, stream)
					return error('LoRA ${lora_key} uses ${pair.format.str()} format; active dense backbone weights required')
				}
				apply_lycoris_gpu_overlay(mut bb_mut, found_path, &pair, mapped_key,
					core.resolve_lora_block_gain(&lu, mapped_key, total_blocks), stream, mut acc.overlays) or {
					cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
					return err
				}
				continue
			}
			a_buf := gw.dense_tensors[pair.down_key] or { continue }
			b_buf := gw.dense_tensors[pair.up_key] or { continue }
			if !gpu_weights.is_bf16_dtype(a_buf.dtype) || !gpu_weights.is_bf16_dtype(b_buf.dtype) {
				cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
				return error('LoRA ${lora_key} tensor ${mapped_key} must be BF16 in gpu_lora_cache (got ${a_buf.dtype}/${b_buf.dtype})')
			}
			need_bytes := core.checked_mul_u64(core.checked_mul_u64(max_rows, u64(pair.rank)) or {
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
					core.sync_stream_log(stream, 'resolve_live_lora_and_adapters.grow_tmp')
					cuda.free_device(shared_tmp)
				}
				shared_tmp = new_tmp
				shared_tmp_bytes = need_bytes
				rebind_lora_shared_tmp(mut acc, shared_tmp, shared_tmp_bytes)
			}
			ad := gpu_weights.GpuLoraAdapter{
				a_mat:          a_buf.dev_ptr
				b_mat:          b_buf.dev_ptr
				in_dim:         pair.in_dim
				out_dim:        pair.out_dim
				rank:           pair.rank
				scale:          pair.scale * core.resolve_lora_block_gain(&lu, mapped_key, total_blocks)
				tmp_rank:       unsafe { &f32(shared_tmp) }
				tmp_rank_bytes: shared_tmp_bytes
			}
			mut bucket := acc.by_key[mapped_key] or { []gpu_weights.GpuLoraAdapter{cap: 1} }
			bucket << ad
			acc.by_key[mapped_key] = bucket
			acc.flat << ad
			shared_tmp_transferred = true
		}
	}
	if shared_tmp != unsafe { nil } && acc.flat.len == 0 {
		core.sync_stream_log(stream, 'resolve_live_lora_and_adapters.unused_tmp')
		cuda.free_device(shared_tmp)
		shared_tmp = unsafe { nil }
	}
	emb_patch := if plan.embeddings.len > 0 || eng.embeddings.entries.len > 0 {
		core.resolve_arch_embedding_patch(&eng.embeddings, plan.prompt, plan.embeddings, arch) or {
			cleanup_live_lora_accum(mut bb_mut, mut acc, stream)
			return err
		}
	} else {
		core.PromptEmbeddingPatch{}
	}
	return acc.by_key, acc.flat, acc.overlays, eng.lora_epoch, emb_patch
}

fn free_live_gpu_lora_temps(loras_flat []gpu_weights.GpuLoraAdapter, stream cuda.Stream) {
	if loras_flat.len == 0 {
		return
	}
	core.sync_stream_log(stream, 'free_live_gpu_lora_temps')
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
fn wire_model_runtime_backend(mut eng DiffusionEngine, model_name string, arch core.DiffusionArch, path string) ! {
	if path.trim_space().len == 0 {
		return error('cannot wire runtime backend for ${model_name}: empty model path')
	}
	if os.is_file(path) && path.ends_with('.safetensors') {
		part := core.partition_single_file_safetensors(path)!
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
			if !gpu_pipeline.is_multi_arch_supported(part.arch) {
				return error('single-file ${part.arch.str()} (${part.precision}) is not supported by GpuMultiArchRuntime for ${model_name}')
			}
			free_active_gpu_runtimes(mut eng)
			free_gpu_adapter_caches(mut eng)
			// Never substitute an unrelated external text_encoder_dir (e.g. Qwen3-VL-8B)
			// for a self-contained single-file checkpoint whose TE/VAE are bundled.
			mut rt := gpu_pipeline.load_gpu_multi_runtime(path, '', part.arch)!
			mut bb_w, mut te_w, mut vae_w := split_single_file_gpu_weights(mut rt.backbone_weights)
			rt.backbone_weights = gpu_weights.box_gpu_weights(mut bb_w)
			rt.te_weights = gpu_weights.box_gpu_weights(mut te_w)
			rt.vae_weights = gpu_weights.box_gpu_weights(mut vae_w)
			if !gpu_pipeline.multi_has_weights(rt.backbone_weights) || !gpu_pipeline.multi_has_weights(rt.te_weights)
				|| !gpu_pipeline.multi_has_weights(rt.vae_weights) {
				has_bb := gpu_pipeline.multi_has_weights(rt.backbone_weights)
				has_te := gpu_pipeline.multi_has_weights(rt.te_weights)
				has_vae := gpu_pipeline.multi_has_weights(rt.vae_weights)
				rt.free()
				return error('single-file ${part.arch.str()} (${part.precision}) runtime components incomplete for ${model_name}: backbone=${has_bb} te=${has_te} vae=${has_vae} (backbone_exl3=${part.backbone_exl3.len}, backbone_dense=${part.backbone_dense.len}, te_exl3=${part.text_encoder_exl3.len}, te_dense=${part.text_encoder_dense.len}, vae_keys=${part.vae_keys.len})')
			}
			eng.active_multi_rt = &gpu_pipeline.GpuMultiArchRuntime{
				...rt
			}
			eng.active_gpu_backend_model = model_name
			target_arch := part.arch
			is_distilled := (target_arch == .sdxl || target_arch == .sd15) && (gpu_pipeline.is_distilled_diffusion_model(model_name) || gpu_pipeline.is_distilled_diffusion_model(path))
			gen_fn := fn [mut eng, model_name, target_arch, is_distilled] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
				if eng.active_multi_rt == unsafe { nil } {
					return error('${target_arch.str()} GPU runtime is not loaded for ${model_name}')
				}
				mut active_rt := eng.active_multi_rt
				active_rt.set_run_callbacks(eng.preview_cb, eng.cancel_check,
					gpu_pipeline.bridge_step_progress_cb(eng.progress_cb))
				defer {
					active_rt.set_run_callbacks(unsafe { nil }, unsafe { nil }, unsafe { nil })
				}
				return run_multi_arch_wired_generate(mut eng, model_name, target_arch,
					is_distilled, &plan, seed, init_image, mask, control_maps, strength,
					mask_feather)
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
				dit_dir := gpu_pipeline.resolve_qwen_dit_dir(path)!
				te_dir := resolve_runtime_text_encoder_dir(eng.cfg.text_encoder_dir, path)
				vae_dir := resolve_runtime_vae_dir(path, dit_dir)
				if !os.is_file(os.join_path(te_dir, 'config.json'))
					|| !os.is_file(os.join_path(vae_dir, 'config.json')) {
					return error('qwen GPU runtime components incomplete for ${model_name} in ${path} (dit=${dit_dir}, te=${te_dir}, vae=${vae_dir})')
				}
				free_active_gpu_runtimes(mut eng)
				free_gpu_adapter_caches(mut eng)
				mut rt := gpu_pipeline.load_gpu_qwen_runtime(path, te_dir, arch)!
				cn_dir := gpu_pipeline.find_optional_subdir(path, dit_dir, 'controlnet')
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
				eng.active_qwen_rt = &gpu_pipeline.GpuQwenImageRuntime{
					...rt
				}
				eng.active_gpu_backend_model = model_name
				gen_fn := fn [mut eng, model_name, arch] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
					eff_plan, eff_mask := imaging.prepare_wired_edit_args(&plan, init_image, mask, strength, mask_feather)!
					if eng.active_qwen_rt != unsafe { nil } {
						mut active_rt := eng.active_qwen_rt
						ctrl_flat := bind_qwen_control_lora(mut eng, mut active_rt, &eff_plan,
							arch)!
						defer {
							active_rt.clear_control_lora()
							free_live_gpu_lora_temps(ctrl_flat, active_rt.stream)
						}
						active_rt.set_preview_callback(eng.preview_cb, if eng.preview_cb != unsafe { nil } {
							4
						} else {
							0
						})
						active_rt.cancel_check = eng.cancel_check
						active_rt.progress_cb = gpu_pipeline.bridge_step_progress_cb(eng.progress_cb)
						defer {
							active_rt.set_preview_callback(unsafe { nil }, 0)
							active_rt.cancel_check = unsafe { nil }
							active_rt.progress_cb = unsafe { nil }
						}
						return run_qwen_wired_generate(mut eng, mut active_rt, model_name, arch,
							&eff_plan, seed, init_image, eff_mask, control_maps)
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
				bb_dir := gpu_pipeline.resolve_multi_backbone_dir(path)!
				te_dir := resolve_runtime_text_encoder_dir(eng.cfg.text_encoder_dir, path)
				vae_dir := resolve_runtime_vae_dir(path, bb_dir)
				has_te := gpu_pipeline.dir_has_te_component_files(te_dir)
				has_vae := os.is_dir(vae_dir)
				if !has_te || !has_vae {
					return error('${arch.str()} GPU runtime components incomplete for ${model_name} in ${path} (backbone=${bb_dir}, te_exists=${has_te}, vae_exists=${has_vae})')
				}
				if arch == .flux1 {
					te2_dir := gpu_pipeline.resolve_secondary_text_encoder_dir(path)
					if !gpu_pipeline.dir_has_te_component_files(te2_dir) {
						return error('flux1 GPU runtime missing required text_encoder_2 for ${model_name} in ${path}')
					}
				}
				if arch == .flux3_klein && !os.is_file(os.join_path(te_dir, 'config.json')) {
					return error('flux3_klein GPU runtime missing text_encoder/config.json for ${model_name} in ${te_dir}')
				}
				free_active_gpu_runtimes(mut eng)
				free_gpu_adapter_caches(mut eng)
				mut rt := gpu_pipeline.load_gpu_multi_runtime(path, te_dir, arch)!
				eng.active_multi_rt = &gpu_pipeline.GpuMultiArchRuntime{
					...rt
				}
				eng.active_gpu_backend_model = model_name
				is_distilled := (arch == .sdxl || arch == .sd15) && (gpu_pipeline.is_distilled_diffusion_model(model_name) || gpu_pipeline.is_distilled_diffusion_model(path))
				gen_fn := fn [mut eng, model_name, arch, is_distilled] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
					if eng.active_multi_rt == unsafe { nil } {
						return error('${arch.str()} GPU runtime is not loaded for ${model_name}')
					}
					mut active_rt := eng.active_multi_rt
					active_rt.set_run_callbacks(eng.preview_cb, eng.cancel_check,
						gpu_pipeline.bridge_step_progress_cb(eng.progress_cb))
					defer {
						active_rt.set_run_callbacks(unsafe { nil }, unsafe { nil }, unsafe { nil })
					}
					return run_multi_arch_wired_generate(mut eng, model_name, arch, is_distilled,
						&plan, seed, init_image, mask, control_maps, strength, mask_feather)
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
				vae_dir := resolve_runtime_vae_dir(path, gpu_pipeline.resolve_nested_quant_dir(path))
				if !os.is_file(os.join_path(te_dir, 'config.json'))
					|| !os.is_file(os.join_path(vae_dir, 'config.json')) {
					return error('GPU runtime backend wiring requires CUDA build for ${model_name} (arch=${arch.str()})')
				}
				te_cfg := cpu_arch_te.load_qwen_text_encoder_config_local(te_dir, .exl3)!
				dit_cfg := cpu_arch.qwen_dit_preset(arch)!
				vae_cfg := cpu_arch.load_qwen21_vae_config_local(vae_dir)!
				wire_qwen_runtime_pipeline(mut eng, model_name, arch, &te_cfg,
					cpu_arch_te.QwenTextEncoderWeights{}, &dit_cfg, &cpu_arch.QwenDitWeights{}, &vae_cfg,
					&cpu_arch.QwenVaeWeights{}, map[string]map[string][]core.RuntimeLoraLayer{},
					[]core.ControlAdapter{}, eng.embeddings)!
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
				wire_flux_runtime_backend(mut eng, model_name, arch, distilled, &cpu_arch.FluxModelWeights{},
					cpu_arch_te.ClipTextWeights{}, cpu_arch_te.T5TextWeights{}, &cpu_arch.VaeKlWeights{}, bpe_tok, uni_tok)!
			}
			.flux3_klein {
				cfg := cpu_arch.flux3_klein_default_config()
				validate_flux3_klein_cpu_contract(&cfg, &cpu_arch.Flux3KleinWeights{})!
			}
			.sd35 {
				cfg := cpu_arch.build_arch_sd35_config('large')!
				eng.register_backend(model_name, RegisteredBackend{
					arch:        arch
					name:        model_name
					generate_fn: fn [cfg] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
						_ = init_image
						_ = mask
						_ = control_maps
						_ = strength
						_ = mask_feather
						if plan.stages.len == 0 {
							return error('sd35 CPU backend: empty workflow stages')
						}
						for st in plan.stages {
							mut cns := []cpu_arch.Sd35ControlNet{}
							for cu in st.controlnets {
								cns << cpu_arch.init_sd35_controlnet_deterministic(&cfg, cu.model, u64(seed),
									1, 1.0)!
							}
							pipe := cpu_arch.Sd35Pipeline{
								cfg:         cfg
								controlnets: cns
								rescale_phi: plan.rescale_phi
							}
							res := cpu_arch.run_sd35_denoising(&pipe, &cpu_arch.Sd35DenoiseParams{
								width:     st.width
								height:    st.height
								steps:     st.steps
								cfg_scale: st.cfg_scale
								scheduler: st.scheduler
								sampler:   st.sampler
								seed:      u64(seed)
							})!
							if res.latent.len == 0 {
								return error('sd35 CPU backend: denoising returned empty latent')
							}
						}
						return error('sd35 CPU backend: VAE decode weights unavailable on non-CUDA build')
					}
				})!
			}
			.sdxl, .sd15 {
				cfg := cpu_arch.build_arch_unet_config(arch)!
				eng.register_backend(model_name, RegisteredBackend{
					arch:        arch
					name:        model_name
					generate_fn: fn [cfg, arch] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
						_ = init_image
						_ = mask
						_ = control_maps
						_ = strength
						_ = mask_feather
						if plan.stages.len == 0 {
							return error('${arch.str()} CPU backend: empty workflow stages')
						}
						for st in plan.stages {
							mut cns := []cpu_arch.ClassicControlNet{}
							for cu in st.controlnets {
								cns << cpu_arch.init_classic_controlnet_deterministic(&cfg, cu.model,
									u64(seed), [1], 1.0)!
							}
							pipe := cpu_arch.SdUnetPipeline{
								cfg:         cfg
								controlnets: cns
								rescale_phi: plan.rescale_phi
							}
							res := cpu_arch.run_sd_unet_denoising(&pipe, &cpu_arch.SdUnetDenoiseParams{
								width:     st.width
								height:    st.height
								steps:     st.steps
								cfg_scale: st.cfg_scale
								scheduler: st.scheduler
								sampler:   st.sampler
								seed:      u64(seed)
							})!
							if res.latent.len == 0 {
								return error('${arch.str()} CPU backend: denoising returned empty latent')
							}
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
