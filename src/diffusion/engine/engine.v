module engine

import cuda
import math
import os
import time
import x.json2
import media
import sync.stdatomic
import diffusion.core
import diffusion.gpu_pipeline
import diffusion.gpu_weights
import diffusion.guidance
import diffusion.imaging
import diffusion.preproc

pub type BackendGenerateFn = fn (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage

pub struct RegisteredBackend {
pub:
	arch        core.DiffusionArch
	name        string
	generate_fn BackendGenerateFn @[required]
}

pub struct DiffusionEngineConfig {
pub:
	models_dir             string
	text_encoder_dir       string
	lora_dir               string
	embeddings_dir         string
	controlnet_dir         string
	vram_budget_bytes      u64
	lora_cache_bytes       u64
	controlnet_cache_bytes u64
	default_model          string
	audio_ready            bool
}

pub struct AssetRefreshReport {
pub:
	models_count       int
	loras_count        int
	embeddings_count   int
	controlnets_count  int
	residency_changed  int
	embeddings_updated int
	errors             []string
}

pub struct ModelInfo {
pub:
	name                string
	path                string
	arch                string
	size_bytes          u64
	mtime_sec           i64
	loaded              bool
	supports_rgba       bool
	supports_edit       bool
	supports_controlnet bool
}

pub struct ModelStatus {
pub:
	name               string
	arch               string
	loaded             bool
	residency_mode     string
	reused_components  int
	loaded_components  int
	evicted_components int
	resident_bytes     u64
	epoch              u64
}

pub struct LoraInfo {
pub:
	name          string
	arch          string = 'unknown'
	path          string
	size_bytes    u64
	mtime_sec     i64
	cached        bool
	trigger_words []string
}

pub struct EmbeddingInfo {
pub:
	name       string
	trigger    string
	path       string
	size_bytes u64
	mtime_sec  i64
	num_tokens int
	loaded     bool
}

pub struct ControlNetInfo {
pub:
	name       string
	arch       string = 'unknown'
	path       string
	size_bytes u64
	mtime_sec  i64
	cached     bool
}

pub struct SamplerInfo {
pub:
	id         string
	name       string
	schedulers []string
}

pub struct ImageGenResult {
pub:
	images           []core.EncodedImage
	model            string
	arch             core.DiffusionArch
	plan             core.WorkflowPlan
	control_previews []core.EncodedImage
	seed             i64
	steps_completed  int
	duration_ms      f64
	stateless        bool = true
}

pub struct EngineHealthSummary {
pub:
	ready                     bool
	audio_ready               bool
	active_model              string
	active_arch               string
	models_count              int
	loras_count               int
	embeddings_count          int
	controlnets_count         int
	resident_bytes            u64
	scratch_vram_bytes        u64
	budget_bytes              u64
	lora_cache_bytes          u64
	lora_resident_bytes       u64
	controlnet_cache_bytes    u64
	controlnet_resident_bytes u64
	load_count                u64
	reuse_count               u64
	evict_count               u64
	generations_total         u64
	edits_total               u64
	preprocesses_total        u64
	errors_total              u64
	stateless                 bool = true
}

pub struct CachedAssetMeta {
pub mut:
	size_bytes u64
	seq        u64
}

pub struct DiffusionEngine {
pub mut:
	cfg                      DiffusionEngineConfig
	residency                media.VramResidencyManager
	pipelines                media.MediaPipelineRegistry
	embeddings               core.EmbeddingRegistry
	model_archs              map[string]core.DiffusionArch
	model_paths              map[string]string
	model_sizes              map[string]u64
	model_mtimes             map[string]i64
	backends_by_model        map[string]RegisteredBackend
	backends_by_arch         map[string]RegisteredBackend
	backends_by_arch_order   []string
	active_model             string
	active_arch              core.DiffusionArch
	has_active_model         bool
	active_leases            []media.ComponentLease
	active_gpu_weights       &gpu_weights.GpuModelWeights     = unsafe { nil }
	active_qwen_rt           &gpu_pipeline.GpuQwenImageRuntime = unsafe { nil }
	active_multi_rt          &gpu_pipeline.GpuMultiArchRuntime = unsafe { nil }
	active_gpu_backend_model string
	gpu_lora_cache           map[string]&gpu_weights.GpuModelWeights
	gpu_controlnet_cache     map[string]&gpu_weights.GpuModelWeights
	neural_preproc           &preproc.NeuralPreprocCache = unsafe { nil }
	gpu_run_stats            gpu_weights.GpuRunStats
	default_rescale_phi      f32
	lora_epoch               u64
	cancel_check             fn () bool               = unsafe { nil }
	progress_cb              fn (bool, int, int, f64) = unsafe { nil }
	preview_cb               fn (string)              = unsafe { nil }
	lora_lru                 map[string]CachedAssetMeta
	lora_lru_seq             u64
	controlnet_lru           map[string]CachedAssetMeta
	controlnet_seq           u64
	seed_counter             u64 = 1
	generations_total        u64
	edits_total              u64
	preproc_total            u64
	errors_total             u64
}

pub fn new_diffusion_engine(cfg DiffusionEngineConfig) DiffusionEngine {
	mut rm := media.new_residency_manager(cfg.vram_budget_bytes, cfg.lora_cache_bytes,
		cfg.controlnet_cache_bytes)
	rm.configure_dirs(cfg.models_dir, cfg.lora_dir, cfg.embeddings_dir, cfg.controlnet_dir)
	return DiffusionEngine{
		cfg:                  cfg
		residency:            rm
		pipelines:            media.new_pipeline_registry()
		embeddings:           core.new_embedding_registry()
		model_archs:          map[string]core.DiffusionArch{}
		model_paths:          map[string]string{}
		model_sizes:          map[string]u64{}
		model_mtimes:         map[string]i64{}
		backends_by_model:    map[string]RegisteredBackend{}
		backends_by_arch:     map[string]RegisteredBackend{}
		lora_lru:             map[string]CachedAssetMeta{}
		controlnet_lru:       map[string]CachedAssetMeta{}
		gpu_lora_cache:       map[string]&gpu_weights.GpuModelWeights{}
		gpu_controlnet_cache: map[string]&gpu_weights.GpuModelWeights{}
	}
}

fn classify_arch_hint(raw string, latent_ch int, cross_attn_dim int) ?core.DiffusionArch {
	s := raw.to_lower()
	if s.contains('qwen') {
		if s.contains('2.1') || s.contains('2_1') || s.contains('2-1') || s.contains('v21')
			|| s.contains('rgba') || latent_ch == 64 {
			return .qwen_image_21
		}
		if s.contains('image') || s.contains('qwenimage') || latent_ch == 16 {
			return .qwen_image_v1
		}
	}
	if s.contains('flux3') || s.contains('flux.3') || s.contains('flux_3') || s.contains('flux-3')
		|| s.contains('flux3transformer2dmodel') || s.contains('flux3_klein') || latent_ch == 128 {
		return .flux3_klein
	}
	if s.contains('flux2') || s.contains('flux.2') || s.contains('flux_2') || s.contains('flux-2') {
		return .flux2
	}
	if s.contains('flux1') || s.contains('flux.1') || s.contains('flux_1') || s.contains('flux-1')
		|| s.contains('fluxpipeline') || s.contains('fluxtransformer') {
		return .flux1
	}
	if s.contains('sd35') || s.contains('sd3.5') || s.contains('sd3_5') || s.contains('sd-3.5')
		|| s.contains('sd3transformer') || s.contains('stablediffusion3') || s.contains('sd3') {
		return .sd35
	}
	if s.contains('sdxl') || s.contains('stablediffusionxl') {
		return .sdxl
	}
	if s.contains('sd15') || s.contains('sd1.5') || s.contains('sd_1_5') || s.contains('sd-1.5')
		|| s.contains('stablediffusionpipeline') {
		return .sd15
	}
	if latent_ch == 64 {
		return .qwen_image_21
	}
	if cross_attn_dim == 2048 && latent_ch == 4 {
		return .sdxl
	}
	if cross_attn_dim == 768 && latent_ch == 4 {
		return .sd15
	}
	return none
}

fn extract_json_arch_signals(txt string) (string, int, int) {
	decoded := json2.decode[json2.Any](txt) or { return '', 0, 0 }
	if decoded !is map[string]json2.Any {
		return '', 0, 0
	}
	m := decoded.as_map()
	mut parts := []string{}
	for key in ['_class_name', 'architecture', 'arch', 'model_type', 'pipeline_class', 'base_model',
		'family', 'model_id', 'transformer_class'] {
		if v := m[key] {
			parts << v.str()
		}
	}
	if archs_any := m['architectures'] {
		if archs_any is []json2.Any {
			for a in archs_any.as_array() {
				parts << a.str()
			}
		}
	}
	mut latent_ch := 0
	for ck in ['in_channels', 'out_channels', 'latent_channels'] {
		if v := m[ck] {
			c := v.int()
			if c > 0 {
				latent_ch = c
				break
			}
		}
	}
	cross_attn_dim := if v := m['cross_attention_dim'] { v.int() } else { 0 }
	// Nested transformer_config / model metadata inside quantization.json
	if nested := m['transformer_config'] {
		if nested is map[string]json2.Any {
			nm := nested.as_map()
			for key in ['_class_name', 'architecture', 'arch', 'model_type'] {
				if v := nm[key] {
					parts << v.str()
				}
			}
			if latent_ch == 0 {
				if v := nm['in_channels'] {
					latent_ch = v.int()
				}
			}
		}
	}
	return parts.join(' '), latent_ch, cross_attn_dim
}

// detect_diffusion_arch inspects a single-file .safetensors checkpoint header or
// model_index.json, transformer_config.json, quantization.json, or config.json
// (including nested 5bit/4bit/3bit precision subdirectories) inside model_dir
// to classify the checkpoint into one of the 8 supported DiffusionArch variants.
pub fn detect_diffusion_arch(model_dir string) !core.DiffusionArch {
	if model_dir.trim_space().len == 0 {
		return error('diffusion model path does not exist: ${model_dir}')
	}
	if os.is_file(model_dir) && model_dir.ends_with('.safetensors') {
		return core.detect_single_file_arch_from_path(model_dir)
	}
	if !os.is_dir(model_dir) {
		return error('diffusion model directory does not exist: ${model_dir}')
	}
	mut combined_hints := []string{}
	mut best_latent_ch := 0
	mut best_cross_attn := 0
	for fname in ['model_index.json', 'transformer_config.json', 'quantization.json', 'config.json',
		'transformer/config.json', '5bit/quantization.json', '4bit/quantization.json',
		'3bit/quantization.json', '5bit/transformer_config.json', '4bit/transformer_config.json',
		'3bit/transformer_config.json'] {
		fpath := os.join_path(model_dir, fname)
		if !os.is_file(fpath) {
			continue
		}
		txt := os.read_file(fpath) or {
			eprintln('[diffusion] os.read_file failed for ${fpath}: ${err}')
			continue
		}
		hints, lch, cad := extract_json_arch_signals(txt)
		if hints.len > 0 {
			combined_hints << hints
		}
		if lch > 0 && best_latent_ch == 0 {
			best_latent_ch = lch
		}
		if cad > 0 && best_cross_attn == 0 {
			best_cross_attn = cad
		}
		if arch := classify_arch_hint(hints, lch, cad) {
			return arch
		}
	}
	if combined_hints.len > 0 || best_latent_ch > 0 || best_cross_attn > 0 {
		if arch := classify_arch_hint(combined_hints.join(' '), best_latent_ch, best_cross_attn) {
			return arch
		}
	}
	base_name := os.file_name(model_dir.trim_right('/'))
	if arch := classify_arch_hint(base_name, best_latent_ch, best_cross_attn) {
		return arch
	}
	return error('unable to detect diffusion architecture for ${model_dir}')
}

// detect_diffusion_arch_name returns the canonical architecture name string.
pub fn detect_diffusion_arch_name(model_dir string) !string {
	return detect_diffusion_arch(model_dir)!.str()
}

// set_callbacks installs optional host cancellation and progress callbacks
// (e.g. wired by server image_routes.v without introducing a circular import).
pub fn (mut e DiffusionEngine) set_callbacks(cancel_check fn () bool, progress_cb fn (bool, int, int, f64)) {
	e.cancel_check = cancel_check
	e.progress_cb = progress_cb
}

// set_preview_callback installs an optional live latent preview PNG base64 callback.
pub fn (mut e DiffusionEngine) set_preview_callback(preview_cb fn (string)) {
	e.preview_cb = preview_cb
}

// new_request_ctx constructs a request-scoped RequestExecCtx bound to optional
// lock-free cancellation atomic, epoch, progress callback, and monotonic deadline.
pub fn (e &DiffusionEngine) new_request_ctx(cancel &stdatomic.AtomicVal[bool], epoch u64, progress fn (f32, string), deadline_ns i64) core.RequestExecCtx {
	_ = e
	return core.new_request_exec_ctx(cancel, epoch, progress, deadline_ns)
}

// check_request_ctx enforces cooperative cancellation and deadline expiry on ctx
// before reporting stage progress outside engine locks.
pub fn (e &DiffusionEngine) check_request_ctx(ctx &core.RequestExecCtx, stage string, frac f32, now_ns i64) ! {
	_ = e
	if ctx.is_cancelled() {
		return error('image generation cancelled')
	}
	if ctx.is_expired(now_ns) {
		return error('image generation deadline exceeded at ${stage}')
	}
	ctx.report_progress(frac, stage)
}

// register_backend registers a concrete architecture or per-model backend adapter.
pub fn (mut e DiffusionEngine) register_backend(model_or_arch string, backend RegisteredBackend) ! {
	key := model_or_arch.trim_space()
	if key.len == 0 {
		return error('backend registration key must not be empty')
	}
	if parsed_arch := core.parse_diffusion_arch(key) {
		arch_key := parsed_arch.str()
		if arch_key in e.backends_by_arch {
			for i, k in e.backends_by_arch_order {
				if k == arch_key {
					e.backends_by_arch_order.delete(i)
					break
				}
			}
		} else if e.backends_by_arch.len >= 32 {
			mut evict_key := ''
			if e.backends_by_arch_order.len > 0 {
				evict_key = e.backends_by_arch_order[0]
				e.backends_by_arch_order.delete(0)
			} else {
				mut keys := e.backends_by_arch.keys()
				keys.sort()
				if keys.len > 0 {
					evict_key = keys[0]
				}
			}
			if evict_key.len > 0 {
				e.backends_by_arch.delete(evict_key)
			}
		}
		e.backends_by_arch[arch_key] = backend
		e.backends_by_arch_order << arch_key
		return
	}
	e.pipelines.register(media.MediaPipelineInfo{
		id:                  key
		kind:                .image
		arch:                backend.arch.str()
		supports_rgba:       backend.arch.supports_rgba()
		supports_edit:       true
		supports_controlnet: true
	})!
	e.backends_by_model[key] = backend
	e.model_archs[key] = backend.arch
}

fn (mut e DiffusionEngine) release_residency_leases(leases []media.ComponentLease, ctx string) []string {
	mut errs := []string{}
	for lease in leases {
		e.residency.release(lease) or {
			e.errors_total++
			msg := '${ctx}: lease ${lease.id} (${lease.role.str()}): ${err}'
			eprintln('[diffusion] warning: ${msg}')
			errs << msg
		}
	}
	return errs
}

// register_pipeline_components wraps DiffusionTextEncoder, DiffusionBackbone, and
// DiffusionVae interfaces from types.v into a registered deterministic Euler/Heun/
// DPM++2M/UniPC backend for model_name.
pub fn (mut e DiffusionEngine) register_pipeline_components(model_name string, arch core.DiffusionArch, te core.DiffusionTextEncoder, backbone core.DiffusionBackbone, vae core.DiffusionVae) ! {
	if model_name.trim_space().len == 0 {
		return error('model_name must not be empty')
	}
	preview_cb := e.preview_cb
	gen_fn := fn [arch, te, backbone, vae, preview_cb] (plan core.WorkflowPlan, seed i64, init_image ?core.DecodedPixels, mask ?core.DecodedPixels, control_maps []core.EncodedImage, strength f32, mask_feather int) !core.EncodedImage {
		if plan.stages.len == 0 {
			return error('workflow plan has no stages')
		}
		if plan.clip_skip != 0 && plan.clip_skip != 1 {
			return error('register_pipeline_components: clip_skip=${plan.clip_skip} is not supported by generic DiffusionTextEncoder (use GPU runtime path)')
		}
		if plan.guidance_mode == .pag && plan.pag_scale != 0.0 {
			return error('register_pipeline_components: guidance_mode=pag is not supported without attention perturbation hook')
		}
		// Single-feather contract: engine.edit() pre-feathers once and passes mask_feather=0.
		mut eff_mask := mask
		if mask_feather > 0 {
			if m := mask {
				eff_mask = imaging.process_inpaint_mask(&m, 0, mask_feather, false)!
			}
		}
		pred_type := match arch {
			.sd15, .sdxl { core.PredictionType.eps }
			else { core.PredictionType.flow }
		}
		stride := arch.spatial_stride()
		lat_ch := arch.latent_channels()
		mut prev_lat := []f32{}
		mut ref_lat := []f32{}
		mut final_w := 0
		mut final_h := 0
		mut zone_cond_cache := map[string][]f32{}
		mut zone_len_cache := map[string]int{}
		for stage_idx, stage in plan.stages {
			mut step_cond_cache, uncond, uncond_len := prepare_stage_prompt_cond(&plan,
				stage.steps, te)!
			lat_w := stage.width / stride
			lat_h := stage.height / stride
			final_w = stage.width
			final_h = stage.height
			lat_len := lat_w * lat_h * lat_ch
			sigmas := core.build_sigmas(stage.scheduler, stage.steps, lat_w * lat_h)!
			mut start_idx := 0
			mut latent := core.philox_randn_f32(u64(seed + i64(stage_idx)), lat_len)
			if stage_idx == 0 {
				if src := init_image {
					src_lat, _, _ := vae.encode(src.pixels, src.width, src.height, src.channels)!
					ref_lat = src_lat.clone()
					if strength > 0.0 && strength < 1.0 && stage.steps > 1 {
						start_idx = int(math.round(f64(stage.steps) * (1.0 - f64(strength))))
						if start_idx < 0 {
							start_idx = 0
						} else if start_idx >= stage.steps {
							start_idx = stage.steps - 1
						}
					}
					s0 := f32(sigmas[start_idx])
					n := if src_lat.len < latent.len { src_lat.len } else { latent.len }
					for i := 0; i < n; i++ {
						latent[i] = src_lat[i] * (f32(1.0) - s0) + latent[i] * s0
					}
				}
			} else if prev_lat.len == lat_len {
				if stage.denoise > 0.0 && stage.denoise < 1.0 && stage.steps > 1 {
					start_idx = int(math.round(f64(stage.steps) * (1.0 - f64(stage.denoise))))
					if start_idx < 0 {
						start_idx = 0
					} else if start_idx >= stage.steps {
						start_idx = stage.steps - 1
					}
				}
				s0 := f32(sigmas[start_idx])
				for i := 0; i < lat_len; i++ {
					latent[i] = prev_lat[i] * (f32(1.0) - s0) + latent[i] * s0
				}
			}
			ctrl_nchw := decode_control_maps_nchw(control_maps, stage.width, stage.height)!
			mut prev_denoised := []f64{}
			mut apg_state := guidance.ProjectedGuidanceState{}
			zone_cond_cache.clear()
			zone_len_cache.clear()
			for z in plan.regional_zones {
				if z.prompt !in zone_cond_cache {
					zc, _, zc_len := te.encode_prompt(z.prompt, plan.negative_prompt,
						plan.embeddings)!
					zone_cond_cache[z.prompt] = zc
					zone_len_cache[z.prompt] = zc_len
				}
			}
			for step := start_idx; step < stage.steps; step++ {
				cond, cond_len := step_cond_cache.cond_for_step(step, &plan, te)!
				sigma := sigmas[step]
				sigma_next := sigmas[step + 1]
				step_frac := if stage.steps > 1 {
					f32(step) / f32(stage.steps - 1)
				} else {
					f32(1.0)
				}
				cn_sched := core.schedule_controlnets_for_step(stage.controlnets, arch, step_frac, 0, 1)
				if stage.controlnets.len > 0 && cn_sched.len != stage.controlnets.len {
					return error('controlnet schedule count mismatch: got ${cn_sched.len}, expected ${stage.controlnets.len}')
				}
				raw_pred_cond := backbone.predict(latent, f32(sigma), cond, cond_len, stage.width,
					stage.height, ctrl_nchw)!
				raw_pred_uncond := if math.abs(f64(stage.cfg_scale) - 1.0) > 1e-6 && uncond.len > 0 {
					backbone.predict(latent, f32(sigma), uncond, uncond_len, stage.width,
						stage.height, ctrl_nchw)!
				} else {
					[]f32{}
				}
				pred_cond, pred_uncond := apply_regional_and_ref_cond(raw_pred_cond,
					raw_pred_uncond, latent, f32(sigma), lat_ch, lat_h, lat_w, &stage, &plan, te,
					backbone, ref_lat, pred_type, zone_cond_cache, zone_len_cache, ctrl_nchw)!
				mut pred_f64 := []f64{}
				if math.abs(f64(stage.cfg_scale) - 1.0) > 1e-6 && pred_uncond.len > 0 {
					c64 := core.f32_slice_to_f64(pred_cond)
					u64_arr := core.f32_slice_to_f64(pred_uncond)
					pred_f64 = match plan.guidance_mode {
						.cfg, .pag {
							core.cfg_combine_f64(u64_arr, c64, f64(stage.cfg_scale),
								f64(plan.rescale_phi))!
						}
						.cfg_zero_star {
							guidance.apply_scaled_guidance_f64(c64, u64_arr, step, guidance.ScaledGuidanceConfig{
								guidance_scale:  f64(stage.cfg_scale)
								zero_init_steps: plan.zero_init_steps
							})!
						}
						.apg {
							apg_f32 := guidance.apply_projected_guidance_f32(mut apg_state, pred_cond,
								pred_uncond, guidance.ProjectedGuidanceConfig{
									guidance_scale:  f64(stage.cfg_scale)
									parallel_weight: f64(plan.apg_parallel_weight)
									momentum_beta:   f64(plan.apg_momentum)
									norm_threshold:  f64(plan.apg_norm_threshold)
								}, f32(0.0))!
							core.f32_slice_to_f64(apg_f32)
						}
						.nag {
							guidance.apply_normalized_attn_guidance_f64(c64, u64_arr, guidance.AttnGuidanceConfig{
								phi:   f64(plan.nag_scale)
								tau:   f64(plan.nag_tau)
								alpha: f64(plan.nag_alpha)
							})!
						}
					}
				} else {
					pred_f64 = core.f32_slice_to_f64(pred_cond)
				}
				s64 := core.f32_slice_to_f64(latent)
				x0_f64 := if stage.sampler in [.dpmpp_2m, .dpmpp_2m_sde, .unipc] {
					core.convert_pred_to_x0_f64(s64, pred_f64, sigma, pred_type)!
				} else {
					[]f64{}
				}
				sigma_prev := if step > start_idx { sigmas[step - 1] } else { sigma }
				pd := if prev_denoised.len == x0_f64.len { prev_denoised } else { x0_f64 }
				next_s64 := match stage.sampler {
					.euler {
						core.flow_euler_step_f64(s64, pred_f64, sigma, sigma_next)!
					}
					.euler_a {
						na := core.f32_slice_to_f64(core.philox_randn_f32(u64(seed) ^ (u64(step) + 1) * 0x9e3779b97f4a7c15, s64.len))
						core.euler_a_step_f64(s64, pred_f64, sigma, sigma_next, na, 1.0)!
					}
					.heun {
						if sigma_next > 0.0 {
							eul := core.flow_euler_step_f64(s64, pred_f64, sigma, sigma_next)!
							mut eul32 := []f32{len: eul.len}
							for i, v in eul {
								eul32[i] = f32(v)
							}
							c2 := backbone.predict(eul32, f32(sigma_next), cond, cond_len,
								stage.width, stage.height, ctrl_nchw)!
							c2_64 := core.f32_slice_to_f64(c2)
							p2 := if math.abs(f64(stage.cfg_scale) - 1.0) > 1e-6 && uncond.len > 0 {
								u2 := backbone.predict(eul32, f32(sigma_next), uncond, uncond_len,
									stage.width, stage.height, ctrl_nchw)!
								core.cfg_combine_f64(core.f32_slice_to_f64(u2), c2_64, f64(stage.cfg_scale),
									f64(plan.rescale_phi))!
							} else {
								c2_64
							}
							core.heun_step_f64(s64, pred_f64, p2, sigma, sigma_next)!
						} else {
							core.flow_euler_step_f64(s64, pred_f64, sigma, sigma_next)!
						}
					}
					.dpmpp_2m {
						core.dpmpp_2m_step_f64(s64, x0_f64, pd, sigma, sigma_next, sigma_prev)!
					}
					.dpmpp_2m_sde {
						sde_n := core.f32_slice_to_f64(core.philox_randn_f32(u64(seed) ^ (u64(step) + 1) * 0x9e3779b97f4a7c15,
							s64.len))
						core.dpmpp_2m_sde_step_f64(s64, x0_f64, pd, sigma, sigma_next, sigma_prev,
							sde_n, 1.0, 'midpoint')!
					}
					.unipc {
						core.unipc_step_f64(s64, x0_f64, pd, sigma, sigma_next, sigma_prev)!
					}
					.ddim {
						// Exact deterministic Flow ODE step (matches Flow-coordinate DDIM).
						if sigma <= 1e-6 || sigma_next == 0.0 {
							core.flow_euler_step_f64(s64, pred_f64, sigma, sigma_next)!
						} else {
							mut out64 := []f64{len: s64.len}
							for i := 0; i < s64.len; i++ {
								x0 := s64[i] - sigma * pred_f64[i]
								eps := if sigma >= 1.0 - 1e-6 {
									s64[i] + (1.0 - sigma) * pred_f64[i]
								} else {
									(s64[i] - (1.0 - sigma) * x0) / sigma
								}
								out64[i] = (1.0 - sigma_next) * x0 + sigma_next * eps
							}
							out64
						}
					}
				}
				prev_denoised = if x0_f64.len == pred_f64.len {
					x0_f64.clone()
				} else {
					pred_f64.clone()
				}
				for i := 0; i < latent.len; i++ {
					latent[i] = f32(next_s64[i])
				}
				if preview_cb != unsafe { nil } {
					if b64 := imaging.render_latent_preview_png_b64(latent, lat_ch, lat_h, lat_w, 256) {
						preview_cb(b64)
					}
				}
			}
			prev_lat = latent.clone()
		}
		out_ch := if plan.background == .transparent && arch.supports_rgba() { 4 } else { 3 }
		final_lw := final_w / stride
		final_lh := final_h / stride
		mut pixels := vae.decode(prev_lat, final_lw, final_lh, out_ch)!
		if src := init_image {
			if m := eff_mask {
				// Preserve unmasked source pixels when mask is provided.
				imaging.blend_decoded_inpaint_mask(mut pixels, &src, &m, out_ch, plan.soft_blend)!
			}
		}
		return imaging.encode_image(pixels, final_w, final_h, out_ch, plan.output_format,
			plan.output_compression, seed)
	}
	e.register_backend(model_name, RegisteredBackend{
		arch:        arch
		name:        model_name
		generate_fn: gen_fn
	})!
}

fn (e &DiffusionEngine) resolve_model_arch(name string) !core.DiffusionArch {
	if arch := e.model_archs[name] {
		return arch
	}
	if path := e.model_paths[name] {
		if os.is_dir(path) || (os.is_file(path) && path.ends_with('.safetensors')) {
			return detect_diffusion_arch(path)
		}
	}
	if be := e.backends_by_model[name] {
		return be.arch
	}
	if parsed := core.parse_diffusion_arch(name) {
		return parsed
	}
	return error('unknown model: ${name}')
}

// load_model hot-swaps to model_name using VramResidencyManager.swap_model so
// shared text encoders and VAEs remain hot across compatible model switches.
pub fn (mut e DiffusionEngine) load_model(model_name string) !ModelStatus {
	target := model_name.trim_space()
	if target.len == 0 {
		return error('model name must not be empty')
	}
	if target !in e.model_paths && target !in e.backends_by_model {
		if e.cfg.models_dir.len > 0 && os.is_dir(e.cfg.models_dir) {
			_ = e.refresh_assets()!
		}
	}
	if target !in e.model_paths && target !in e.backends_by_model {
		return error('model not found: ${target}')
	}
	arch := e.resolve_model_arch(target)!
	path := e.model_paths[target] or { '' }
	size_bytes := e.model_sizes[target] or { u64(0) }
	is_single_file := path.len > 0 && os.is_file(path) && path.ends_with('.safetensors')
	if is_single_file {
		part := core.partition_single_file_safetensors(path)!
		mut missing := []string{}
		if part.backbone_exl3.len == 0 && part.backbone_dense.len == 0 {
			missing << 'backbone'
		}
		if part.text_encoder_exl3.len == 0 && part.text_encoder_dense.len == 0 {
			missing << 'text_encoder'
		}
		if part.vae_keys.len == 0 {
			missing << 'vae'
		}
		if missing.len > 0 {
			return error('single-file ${part.arch.str()} (${part.precision}) checkpoint incomplete for ${target}: missing ${missing.join(', ')} (backbone_exl3=${part.backbone_exl3.len}, backbone_dense=${part.backbone_dense.len}, te_exl3=${part.text_encoder_exl3.len}, te_dense=${part.text_encoder_dense.len}, vae_keys=${part.vae_keys.len})')
		}
	}
	next_specs := if is_single_file {
		core.build_single_file_component_specs(target, path, e.cfg.text_encoder_dir, size_bytes)!
	} else {
		build_model_component_specs(target, path, e.cfg.text_encoder_dir, arch, size_bytes)
	}

	before_stats := e.residency.stats()
	// Non-destructive hot-swap: validate & load replacement leases first while
	// keeping the previous model active until swap_model and runtime wiring succeed.
	prev_leases := e.active_leases.clone()
	prev_model := e.active_model
	prev_arch := e.active_arch
	prev_has := e.has_active_model
	on_load := fn [arch] (spec media.ComponentSpec) ! {
		if spec.role == .backbone && spec.path.len > 0 {
			if os.is_file(spec.path) && spec.path.ends_with('.safetensors') {
				_ = core.partition_single_file_safetensors(spec.path)!
			} else if gpu_pipeline.resolve_nested_quant_dir(spec.path).len > 0 {
				_ = inspect_exl3_model_dir(spec.path, arch)!
			}
		}
	}
	on_evict := fn [mut e] (id string, role media.ComponentRole, sz u64) {
		_ = sz
		e.evict_cached_adapter_by_id(id, role)
	}
	new_leases := e.residency.swap_model(next_specs, on_load, on_evict)!
	if target !in e.backends_by_model && path.len > 0 {
		should_wire := if is_single_file {
			$if cuda ? {
				true
			} $else {
				false
			}
		} else {
			has_diffusion_runtime_manifest(path)
		}
		if should_wire {
			prev_gpu_rt := e.active_qwen_rt != unsafe { nil } || e.active_multi_rt != unsafe { nil } || e.active_gpu_backend_model.len > 0
			wire_model_runtime_backend(mut e, target, arch, path) or {
				mut rb_errs := e.release_residency_leases(new_leases, 'load_model.rollback_new')
				if prev_gpu_rt && e.active_qwen_rt == unsafe { nil } && e.active_multi_rt == unsafe { nil } && e.active_gpu_backend_model.len == 0 {
					rb_errs << e.release_residency_leases(prev_leases, 'load_model.rollback_prev')
					e.active_leases.clear()
					e.active_model = ''
					e.has_active_model = false
				} else {
					e.active_leases = prev_leases
					e.active_model = prev_model
					e.active_arch = prev_arch
					e.has_active_model = prev_has
				}
				_ = e.residency.evict_all_idle(on_evict)
				if rb_errs.len > 0 {
					return error('${err}; release errors: ${rb_errs.join('; ')}')
				}
				return err
			}
		}
	}
	_ = e.release_residency_leases(prev_leases, 'load_model.prev')
	_ = e.residency.evict_all_idle(on_evict)
	e.active_leases = new_leases
	e.active_model = target
	e.active_arch = arch
	e.has_active_model = true
	e.model_archs[target] = arch

	after_stats := e.residency.stats()
	mode := e.residency.select_mode(size_bytes)
	return ModelStatus{
		name:               target
		arch:               arch.str()
		loaded:             true
		residency_mode:     if mode == .resident { 'resident' } else { 'staged' }
		reused_components:  int(after_stats.reuse_count - before_stats.reuse_count)
		loaded_components:  int(after_stats.load_count - before_stats.load_count)
		evicted_components: int(after_stats.evict_count - before_stats.evict_count)
		resident_bytes:     after_stats.resident_bytes
		epoch:              after_stats.epoch
	}
}

pub fn (e &DiffusionEngine) ready_neural_preprocessors() []string {
	if e.neural_preproc == unsafe { nil } {
		empty := preproc.NeuralPreprocCache{}
		return empty.ready_neural_preprocessors(e.cfg.controlnet_dir)
	}
	return e.neural_preproc.ready_neural_preprocessors(e.cfg.controlnet_dir)
}

fn (mut e DiffusionEngine) clear_neural_preproc_cache() {
	if e.neural_preproc != unsafe { nil } {
		e.neural_preproc.clear()
		e.neural_preproc = unsafe { nil }
	}
}

// unload_model releases active leases for model_name (or the current active model
// when model_name is empty) and evicts its unshared components immediately.
pub fn (mut e DiffusionEngine) unload_model(model_name string) ! {
	target := model_name.trim_space()
	if !e.has_active_model {
		e.clear_neural_preproc_cache()
		free_all_gpu_resources(mut e)
		return error('no model is currently loaded')
	}
	if target.len > 0 && target != e.active_model {
		return error('model ${target} is not currently loaded (active=${e.active_model})')
	}
	release_errs := e.release_residency_leases(e.active_leases, 'unload_model')
	e.active_leases.clear()
	e.evict_idle_gpu_adapters()
	e.clear_neural_preproc_cache()
	free_all_gpu_resources(mut e)
	e.has_active_model = false
	e.active_model = ''
	// Evict all idle components (including shared TE/VAE and adapters) so resident_bytes drops to 0.
	on_evict := fn [mut e] (id string, role media.ComponentRole, sz u64) {
		_ = sz
		e.evict_cached_adapter_by_id(id, role)
	}
	_ = e.residency.evict_all_idle(on_evict)
	if release_errs.len > 0 {
		return error('unload_model: ${release_errs.join('; ')}')
	}
}

// preprocess_image_b64 decodes base64 image data in-memory, normalizes to RGB,
// runs the conditioning preprocessor via cache, and returns an encoded PNG.
pub fn preprocess_image_b64(mut cache preproc.NeuralPreprocCache, controlnet_dir string, cancel_check fn () bool, image_b64 string, kind core.PreprocessorKind, params core.PreprocParams) !core.EncodedImage {
	_, raw := imaging.decode_base64_image(image_b64)!
	decoded := imaging.decode_image(raw)!
	norm := gpu_pipeline.normalize_init_image_rgb(&decoded, decoded.width, decoded.height)!
	out_rgb := cache.run_preproc_rgb(controlnet_dir, cancel_check, kind, norm.pixels,
		decoded.height, decoded.width, &params)!
	return imaging.encode_image(out_rgb, decoded.width, decoded.height, 3, .png, 100, 0)
}

// preprocess_image decodes base64 image data in-memory, runs the pure-V
// conditioning preprocessor, and returns an encoded PNG without touching disk.
pub fn (mut e DiffusionEngine) preprocess_image(image_b64 string, kind core.PreprocessorKind, params core.PreprocParams) !core.EncodedImage {
	if e.neural_preproc == unsafe { nil } {
		e.neural_preproc = &preproc.NeuralPreprocCache{}
	}
	enc := preprocess_image_b64(mut e.neural_preproc, e.cfg.controlnet_dir, e.cancel_check,
		image_b64, kind, params) or {
		e.errors_total++
		return err
	}
	e.preproc_total++
	return enc
}

fn (mut e DiffusionEngine) resolve_target_name(requested string) !string {
	mut target := requested.trim_space()
	if target.len == 0 {
		target = if e.has_active_model { e.active_model } else { e.cfg.default_model.trim_space() }
	}
	if target.len == 0 {
		return error('no model requested and no active model loaded')
	}
	if target !in e.backends_by_model && target !in e.model_paths {
		return error('model not loaded / weights missing: ${target}')
	}
	return target
}

fn (mut e DiffusionEngine) resolve_target_model_and_backend(requested string) !(string, core.DiffusionArch, RegisteredBackend) {
	target := e.resolve_target_name(requested)!
	arch := e.resolve_model_arch(target)!
	if be := e.backends_by_model[target] {
		if !e.has_active_model || e.active_model != target {
			e.load_model(target)!
		}
		return target, arch, be
	}
	if be := e.backends_by_arch[arch.str()] {
		if !e.has_active_model || e.active_model != target {
			e.load_model(target)!
		}
		return target, arch, be
	}
	if target in e.model_paths {
		e.load_model(target)!
		if be := e.backends_by_model[target] {
			return target, arch, be
		}
		if be := e.backends_by_arch[arch.str()] {
			return target, arch, be
		}
	}
	return error('model not loaded / backend weights missing for ${target} (arch=${arch.str()})')
}

fn (mut e DiffusionEngine) next_seed(req_seed i64) i64 {
	if req_seed >= 0 {
		return req_seed
	}
	s := i64(time.now().unix_nano() ^ i64(e.seed_counter * 0x9e3779b97f4a7c15))
	e.seed_counter++
	return if s < 0 { -s } else { s }
}

fn (mut e DiffusionEngine) prepare_control_previews(plan &core.WorkflowPlan) ![]core.EncodedImage {
	mut previews := []core.EncodedImage{}
	for st in plan.stages {
		for cn in st.controlnets {
			if e.cancel_check != unsafe { nil } && e.cancel_check() {
				return error('image generation cancelled during controlnet preprocessing')
			}
			if !cn.enabled {
				continue
			}
			e.touch_controlnet(cn.model)!
			low_t, high_t := core.effective_canny_thresholds(&cn)
			params := core.PreprocParams{
				invert:        cn.invert
				dilate_radius: cn.dilate_radius
				threshold:     cn.threshold
				low_thresh:    low_t
				high_thresh:   high_t
				blur_radius:   cn.blur_radius
			}
			mut prev := e.preprocess_image(cn.image_b64, cn.preprocessor, params)!
			if cn.pixel_perfect {
				_, raw_cn := imaging.decode_base64_image(cn.image_b64)!
				dec_cn := imaging.decode_image(raw_cn)!
				opt_w, opt_h := core.compute_optimal_control_size(dec_cn.width, dec_cn.height,
					st.width, st.height, cn.resize_mode)!
				prev_dec := imaging.decode_image(prev.data)!
				if prev_dec.width != opt_w || prev_dec.height != opt_h {
					resized := imaging.resize_lanczos3(&prev_dec, opt_w, opt_h)!
					prev = imaging.encode_image(resized.pixels, resized.width, resized.height,
						resized.channels, prev.format, 100, prev.seed)!
				}
			}
			previews << prev
		}
	}
	return previews
}

// generate validates req through the canonical build_workflow_plan helper and
// executes completely in memory with zero disk image writes.
pub fn (mut e DiffusionEngine) generate(req &core.ImageGenRequest) !ImageGenResult {
	t0 := time.sys_mono_now()
	target_name := e.resolve_target_name(req.model) or {
		e.errors_total++
		return err
	}
	target_arch := e.resolve_model_arch(target_name) or {
		e.errors_total++
		return err
	}
	plan := build_workflow_plan(*req, target_arch) or {
		e.errors_total++
		return err
	}
	target, arch, backend := e.resolve_target_model_and_backend(target_name) or {
		e.errors_total++
		return err
	}
	need_cm, cm_ref_px := resolve_gen_color_match_ref(&plan) or {
		e.errors_total++
		return err
	}
	for lu in collect_effective_plan_loras(&plan) {
		e.touch_lora(lu.name) or {
			e.errors_total++
			return err
		}
	}
	ctrl_maps := e.prepare_control_previews(&plan) or {
		e.errors_total++
		return err
	}
	base_seed := e.next_seed(req.seed)
	req_ctx := e.new_request_ctx(unsafe { nil }, e.seed_counter, unsafe { nil }, 0)
	no_px := ?core.DecodedPixels(none)
	mut images := []core.EncodedImage{cap: req.n}
	for i := 0; i < req.n; i++ {
		e.check_request_ctx(&req_ctx, 'generate', f32(i) / f32(req.n), 0) or {
			e.errors_total++
			return err
		}
		if e.cancel_check != unsafe { nil } && e.cancel_check() {
			if e.progress_cb != unsafe { nil } {
				e.progress_cb(false, i, req.n, 0.0)
			}
			return error('image generation cancelled')
		}
		if e.progress_cb != unsafe { nil } {
			e.progress_cb(true, i, req.n, 0.0)
		}
		img_seed := base_seed + i64(i)
		mut img := backend.generate_fn(plan, img_seed, no_px, no_px, ctrl_maps, f32(1.0), 0) or {
			if e.progress_cb != unsafe { nil } {
				e.progress_cb(false, i, req.n, 0.0)
			}
			e.errors_total++
			return err
		}
		if need_cm {
			img = apply_color_match_encoded(img, &cm_ref_px, plan.color_match,
				plan.output_format, plan.output_compression, img_seed) or {
				e.errors_total++
				return err
			}
		}
		images << attach_png_metadata(img, &plan, img_seed, target, arch)
	}
	if e.progress_cb != unsafe { nil } {
		e.progress_cb(false, req.n, req.n, 0.0)
	}
	mut total_steps := 0
	for st in plan.stages {
		total_steps += st.steps
	}
	e.generations_total++
	elapsed_ms := f64(time.sys_mono_now() - t0) / 1_000_000.0
	return ImageGenResult{
		images:           images
		model:            target
		arch:             arch
		plan:             plan
		control_previews: if req.return_control_preview { ctrl_maps } else { []core.EncodedImage{} }
		seed:             base_seed
		steps_completed:  total_steps
		duration_ms:      elapsed_ms
		stateless:        true
	}
}

pub fn (e &DiffusionEngine) health_summary() EngineHealthSummary {
	if e == unsafe { nil } {
		return EngineHealthSummary{
			ready:     false
			stateless: true
		}
	}
	st := e.residency.stats()
	scratch_vram := if e.active_multi_rt != unsafe { nil } {
		e.active_multi_rt.fwd_arena.total_vram_bytes()
	} else {
		u64(0)
	}
	return EngineHealthSummary{
		ready:                     true
		audio_ready:               e.cfg.audio_ready
		active_model:              if e.has_active_model { e.active_model } else { '' }
		active_arch:               if e.has_active_model { e.active_arch.str() } else { '' }
		models_count:              e.list_models().len
		loras_count:               e.list_loras().len
		embeddings_count:          e.list_embeddings().len
		controlnets_count:         e.list_controlnets().len
		resident_bytes:            st.resident_bytes
		scratch_vram_bytes:        scratch_vram
		budget_bytes:              st.budget_bytes
		lora_cache_bytes:          st.lora_cache_bytes
		lora_resident_bytes:       st.lora_resident_bytes
		controlnet_cache_bytes:    st.controlnet_cache_bytes
		controlnet_resident_bytes: st.controlnet_resident_bytes
		load_count:                st.load_count
		reuse_count:               st.reuse_count
		evict_count:               st.evict_count
		generations_total:         e.generations_total
		edits_total:               e.edits_total
		preprocesses_total:        e.preproc_total
		errors_total:              e.errors_total
		stateless:                 true
	}
}

// GpuStageDiagnosticParams supplies a real checkpoint path and optional device
// buffers for DiffusionEngine.run_gpu_stage_diagnostic.
pub struct GpuStageDiagnosticParams {
pub:
	model_name      string
	arch            core.DiffusionArch
	checkpoint_path string
	run_stage       bool
	layer_name      string
	x_bf16          voidptr
	norm_out        voidptr
	w_conv          voidptr
	b_conv          voidptr
	conv_out        voidptr
	up_out          voidptr
	gamma           voidptr
	beta            voidptr
	mean            &f32 = unsafe { nil }
	std             &f32 = unsafe { nil }
	shift           voidptr
	scale           voidptr
	gate            voidptr
	q               voidptr
	k               voidptr
	v               voidptr
	attn_out        voidptr
	out_bf16        voidptr
	pos_buf         &int = unsafe { nil }
	rope_dims       []int
	theta           f32
	n               int
	c_in            int
	h_in            int
	w_in            int
	c_out           int
	num_heads       int
	head_dim        int
	eps             f32
	sm_scale        f32
	d_nonfinite     &int = unsafe { nil }
	rows            int
	k_dim           int
	n_dim           int
	x_f32           &f32 = unsafe { nil }
	uncond_f32      &f32 = unsafe { nil }
	cond_f32        &f32 = unsafe { nil }
	cfg_out_f32     &f32 = unsafe { nil }
	d_prev_f32      &f32 = unsafe { nil }
	next_x_f32      &f32 = unsafe { nil }
	lat_n           i64
	guidance_scale  f32
	dt              f32
	use_dpmpp       bool
	stream          cuda.Stream
}

// run_gpu_stage_diagnostic loads real checkpoint weights onto GPU, optionally
// pre-quantizes shared activations when SVDQuant layers are resident, and runs
// the requested single-stage / linear diagnostic probes.
pub fn (mut e DiffusionEngine) run_gpu_stage_diagnostic(params GpuStageDiagnosticParams) !u64 {
	loaded_bytes := wire_gpu_checkpoint_weights(mut e, params.model_name, params.arch,
		params.checkpoint_path, params.stream)!
	if params.x_bf16 != unsafe { nil } && params.rows > 0 && params.k_dim > 0 {
		if e.active_gpu_weights != unsafe { nil } {
			mut gw := e.active_gpu_weights
			if gw.svdquant_layers.len > 0 {
				sq_gs := if sq := gw.svdquant_layers[params.layer_name] {
					sq.group_size
				} else {
					gw.svdquant_group_size
				}
				sq_sym := if sq := gw.svdquant_layers[params.layer_name] {
					sq.symmetric
				} else {
					true
				}
				if sq_gs > 0 && (sq_gs & 31) == 0 && (params.k_dim % sq_gs) == 0 {
					unsafe {
						sq_q, sq_s, sq_z := gpu_weights.svdquant_quant_shared_act_w4(params.x_bf16,
							params.rows, params.k_dim, sq_gs, sq_sym, mut gw,
							params.stream) or { return err }
						if sq_q == nil || sq_s == nil || (!sq_sym && sq_z == nil) {
							return error('svdquant_quant_shared_act_w4 returned nil buffer')
						}
					}
				}
			}
		}
	}
	if params.run_stage {
		e.run_gpu_stage_step(params.x_bf16, params.norm_out, params.w_conv, params.b_conv,
			params.conv_out, params.up_out, params.gamma, params.beta, params.mean, params.std,
			params.shift, params.scale, params.gate, params.q, params.k, params.v,
			params.attn_out, params.out_bf16, params.pos_buf, params.rope_dims, params.theta,
			params.n, params.c_in, params.h_in, params.w_in, params.c_out, params.num_heads,
			params.head_dim, params.eps, params.sm_scale, params.d_nonfinite, params.stream)!
	}
	if params.layer_name.trim_space().len > 0 {
		e.run_gpu_linear_and_denoise(params.layer_name, params.x_bf16, params.out_bf16,
			params.rows, params.k_dim, params.n_dim, []gpu_weights.GpuLoraAdapter{}, params.x_f32,
			params.uncond_f32, params.cond_f32, params.cfg_out_f32, params.d_prev_f32,
			params.next_x_f32, params.lat_n, params.guidance_scale, params.dt, params.use_dpmpp,
			params.stream)!
	}
	return loaded_bytes
}
