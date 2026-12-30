module image_routes
import server.infra
import server.wire

import diffusion.core
import diffusion.engine
import diffusion.imaging
import diffusion.ops
import diffusion.preproc
import encoding.base64
import json2
import math
import media
import net.http
import strings
import sync
import time

@[heap]
pub struct ImageServerState {
pub mut:
	mu               sync.Mutex
	preproc_mu       sync.Mutex
	preproc_cache    &preproc.NeuralPreprocCache = unsafe { nil }
	upload_mu        sync.Mutex
	health_mu        sync.Mutex
	health_snap      ImageHealthSnapshot
	health_version   u64
	catalog_mu       sync.Mutex
	catalog_snap     ImageCatalogSnapshot
	upload_tmp_by_id map[string]string
	upload_ts_by_id  map[string]i64
	engine           &engine.DiffusionEngine = unsafe { nil }
	image_ext        &ImageExtState          = unsafe { nil }
	pipelines        media.MediaPipelineRegistry = media.new_pipeline_registry()
	enabled            bool
	models_dir         string
	lora_dir           string
	embeddings_dir     string
	controlnet_dir     string
	free_disk_bytes_fn fn (string) u64 = unsafe { nil }
}

pub fn new_image_server_state() &ImageServerState {
	return &ImageServerState{}
}

fn sync_image_pipeline_registry_locked(mut st ImageServerState) {
	st.pipelines = media.new_pipeline_registry()
	if st.engine == unsafe { nil } {
		return
	}
	for m in st.engine.list_models() {
		st.pipelines.register(media.MediaPipelineInfo{
			id:                  m.name
			kind:                .image
			arch:                m.arch
			supports_rgba:       m.supports_rgba
			supports_edit:       m.supports_edit
			supports_controlnet: m.supports_controlnet
		}) or {
			eprintln('[engine-synthesis] pipeline registry skip ${m.name}: ${err}')
		}
	}
}

pub fn configure_image_engine_with_opts(mut st ImageServerState, mut eng engine.DiffusionEngine, opts ImageWatchdogOptions) {
	if st.image_ext == unsafe { nil } {
		st.image_ext = &ImageExtState{}
	}
	if opts.gen_timeout_ms > 0 {
		mut ex := st.image_ext
		ex.set_gen_timeout_ms(opts.gen_timeout_ms) or {
			eprintln('[engine-synthesis] invalid image_gen_timeout_ms=${opts.gen_timeout_ms}: ${err}')
		}
	}
	mut cb_irh := &ImageRoutesHandler{
		image_state: st
		image_ext:   st.image_ext
	}
	eng.set_callbacks(fn [mut cb_irh] () bool {
		return is_image_gen_interrupted(mut cb_irh)
	}, fn [mut cb_irh] (active bool, step int, total_steps int, eta_relative f64) {
		set_image_gen_progress(mut cb_irh, active, step, total_steps, eta_relative)
	})
	eng.set_preview_callback(fn [mut cb_irh] (b64 string) {
		set_image_preview_b64(mut cb_irh, b64)
	})
	st.preproc_mu.@lock()
	st.mu.@lock()
	clear_preproc_cache_locked(mut st)
	st.engine = eng
	st.enabled = true
	sync_image_pipeline_registry_locked(mut st)
	update_image_health_snapshot_locked(st)
	update_image_catalog_snapshot_locked(st)
	st.mu.unlock()
	st.preproc_mu.unlock()
	_ = reap_stale_upload_tmps_on(mut st)
}

pub fn clear_image_engine(mut irh ImageRoutesHandler) {
	mut st := irh.image_state
	st.preproc_mu.@lock()
	st.mu.@lock()
	clear_preproc_cache_locked(mut st)
	st.engine = unsafe { nil }
	st.pipelines = media.new_pipeline_registry()
	st.enabled = false
	st.models_dir = ''
	st.lora_dir = ''
	st.embeddings_dir = ''
	st.controlnet_dir = ''
	update_image_health_snapshot_locked(st)
	update_image_catalog_snapshot_locked(st)
	st.mu.unlock()
	st.preproc_mu.unlock()
	reset_image_runtime_options(mut irh)
}

pub fn image_engine_is_active(mut irh ImageRoutesHandler) bool {
	return read_image_health_snapshot(mut irh).enabled
}

pub fn image_engine_health_json(mut irh ImageRoutesHandler) string {
	s := read_image_health_snapshot(mut irh)
	if !s.enabled {
		return '{"enabled":false}'
	}
	return '{"enabled":true,"ready":${s.ready},"audio_ready":${s.audio_ready},"active_model":${wire.jstr(s.active_model)},"active_arch":${wire.jstr(s.active_arch)},"models_count":${s.models_count},"loras_count":${s.loras_count},"embeddings_count":${s.embeddings_count},"controlnets_count":${s.controlnets_count},"resident_bytes":${s.resident_bytes},"budget_bytes":${s.budget_bytes},"generations_total":${s.generations_total},"edits_total":${s.edits_total},"preprocesses_total":${s.preprocesses_total},"errors_total":${s.errors_total},"stateless":true}'
}

fn image_metrics_prometheus_block(mut irh ImageRoutesHandler) string {
	s := read_image_health_snapshot(mut irh)
	if !s.enabled {
		return ''
	}
	mut sb := strings.new_builder(512)
	sb.write_string('# HELP es_image_models_total Discovered diffusion models\n')
	sb.write_string('# TYPE es_image_models_total gauge\n')
	sb.write_string('es_image_models_total ${s.models_count}\n')
	sb.write_string('# HELP es_image_loras_total Discovered LoRA adapters\n')
	sb.write_string('# TYPE es_image_loras_total gauge\n')
	sb.write_string('es_image_loras_total ${s.loras_count}\n')
	sb.write_string('# HELP es_image_embeddings_total Discovered textual inversion embeddings\n')
	sb.write_string('# TYPE es_image_embeddings_total gauge\n')
	sb.write_string('es_image_embeddings_total ${s.embeddings_count}\n')
	sb.write_string('# HELP es_image_controlnets_total Discovered ControlNet adapters\n')
	sb.write_string('# TYPE es_image_controlnets_total gauge\n')
	sb.write_string('es_image_controlnets_total ${s.controlnets_count}\n')
	sb.write_string('# HELP es_image_resident_bytes Resident media VRAM bytes\n')
	sb.write_string('# TYPE es_image_resident_bytes gauge\n')
	sb.write_string('es_image_resident_bytes ${s.resident_bytes}\n')
	sb.write_string('# HELP es_image_lora_resident_bytes Resident LoRA cache bytes\n')
	sb.write_string('# TYPE es_image_lora_resident_bytes gauge\n')
	sb.write_string('es_image_lora_resident_bytes ${s.lora_resident_bytes}\n')
	sb.write_string('# HELP es_image_controlnet_resident_bytes Resident ControlNet cache bytes\n')
	sb.write_string('# TYPE es_image_controlnet_resident_bytes gauge\n')
	sb.write_string('es_image_controlnet_resident_bytes ${s.controlnet_resident_bytes}\n')
	sb.write_string('# HELP es_image_component_reuses_total Shared TE/VAE component reuses during hot-swap\n')
	sb.write_string('# TYPE es_image_component_reuses_total counter\n')
	sb.write_string('es_image_component_reuses_total ${s.reuse_count}\n')
	sb.write_string('# HELP es_image_generations_total Completed stateless image generations\n')
	sb.write_string('# TYPE es_image_generations_total counter\n')
	sb.write_string('es_image_generations_total ${s.generations_total}\n')
	sb.write_string('# HELP es_image_edits_total Completed stateless image edits\n')
	sb.write_string('# TYPE es_image_edits_total counter\n')
	sb.write_string('es_image_edits_total ${s.edits_total}\n')
	sb.write_string('# HELP es_image_preprocesses_total Completed stateless control-map preprocess calls\n')
	sb.write_string('# TYPE es_image_preprocesses_total counter\n')
	sb.write_string('es_image_preprocesses_total ${s.preprocesses_total}\n')
	sb.write_string('# HELP es_image_errors_total Image engine request errors\n')
	sb.write_string('# TYPE es_image_errors_total counter\n')
	sb.write_string('es_image_errors_total ${s.errors_total}\n')
	return sb.str()
}

pub fn (mut irh ImageRoutesHandler) handle_metrics_with_image(req http.Request, query map[string]string) http.Response {
	if irh.handle_metrics_fn == unsafe { nil } {
		return wire.err_resp(.service_unavailable, 'metrics handler unavailable', 'metrics_unavailable')
	}
	resp := irh.handle_metrics_fn(req, query)
	if !image_engine_is_active(mut irh) || resp.status_code != 200 {
		return resp
	}
	ct := wire.header_get_opt(resp.header, .content_type)
	if ct.contains('application/json') && resp.body.ends_with('}') {
		ij := image_engine_health_json(mut irh)
		return wire.json_resp(.ok, '${resp.body[..resp.body.len - 1]},"image_engine":${ij}}')
	}
	block := image_metrics_prometheus_block(mut irh)
	if block.len == 0 {
		return resp
	}
	mut hdr := resp.header
	hdr.set(.content_type, ct)
	return http.Response{
		status_code: resp.status_code
		header:      hdr
		body:        '${resp.body}${block}'
	}
}

fn parse_json_stages(any json2.Any, default_w int, default_h int, default_steps int, default_cfg f32) ![]core.WorkflowStage {
	if any !is []json2.Any {
		return error('stages must be a JSON array')
	}
	mut out := []core.WorkflowStage{}
	for item in any.as_array() {
		if item !is map[string]json2.Any {
			return error('each stage entry must be an object')
		}
		m := item.as_map()
		kind := parse_stage_kind(if v := m['kind'] { v.str() } else { 'txt2img' })!
		sampler := if v := m['sampler'] {
			core.parse_sampler_kind(v.str())!
		} else {
			core.SamplerKind.euler
		}
		sched := if v := m['scheduler'] {
			core.parse_scheduler_kind(v.str())!
		} else {
			core.SchedulerKind.flow_match_turbo
		}
		loras := if v := m['loras'] { ops.parse_json_lora_units(v)! } else { []core.LoraUnit{} }
		cns := if v := m['controlnets'] {
			parse_json_controlnet_units(v)!
		} else {
			[]core.ControlNetUnit{}
		}
		out << core.WorkflowStage{
			kind:           kind
			width:          if v := m['width'] { v.int() } else { default_w }
			height:         if v := m['height'] { v.int() } else { default_h }
			steps:          if v := m['steps'] { v.int() } else { default_steps }
			cfg_scale:      if v := m['cfg_scale'] { f32(v.f64()) } else { default_cfg }
			denoise:        if v := m['denoise'] { f32(v.f64()) } else { f32(1.0) }
			sampler:        sampler
			scheduler:      sched
			upscale_factor: if v := m['upscale_factor'] { f32(v.f64()) } else { f32(1.0) }
			loras:          loras
			controlnets:    cns
		}
	}
	return out
}

fn validate_image_gen_bounds(w int, h int, steps int, cfg_sc f32, n_imgs int) ! {
	if w < 16 || w > 8192 || h < 16 || h > 8192 {
		return error('width/height must be in [16, 8192], got ${w}x${h}')
	}
	if i64(w) * i64(h) > i64(4096 * 4096) {
		return error('image dimensions ${w}x${h} exceed max pixel budget')
	}
	if steps < 1 || steps > 200 {
		return error('steps must be in [1, 200], got ${steps}')
	}
	if math.is_nan(f64(cfg_sc)) || math.is_inf(f64(cfg_sc), 0) || cfg_sc < 0.0 || cfg_sc > 50.0 {
		return error('cfg_scale must be finite in [0.0, 50.0], got ${cfg_sc}')
	}
	if n_imgs < 1 || n_imgs > 16 {
		return error('n must be in [1, 16], got ${n_imgs}')
	}
}

fn resolve_output_compression(m map[string]json2.Any) int {
	comp := if v := m['output_compression'] {
		v.int()
	} else if v := m['quality'] {
		qstr := v.str()
		if qstr == 'high' {
			95
		} else if qstr == 'low' {
			75
		} else if qstr == 'medium' || qstr == 'auto' {
			90
		} else {
			v.int()
		}
	} else {
		90
	}
	return if comp > 0 { comp } else { 90 }
}

pub fn parse_openai_image_gen_request_with_state(mut irh ImageRoutesHandler, m map[string]json2.Any, accept_hdr string) !core.ImageGenRequest {
	model_name := if v := m['model'] { v.str() } else { '' }
	defs := resolve_request_image_defaults(model_name)
	mut w := if v := m['width'] {
		if v is json2.Null { defs.width } else { v.int() }
	} else {
		defs.width
	}
	mut h := if v := m['height'] {
		if v is json2.Null { defs.height } else { v.int() }
	} else {
		defs.height
	}
	if sv := m['size'] {
		w, h = parse_size_pair(sv.str(), w, h)!
	}
	steps := if v := m['steps'] {
		if v is json2.Null { defs.steps } else { v.int() }
	} else {
		defs.steps
	}
	cfg_sc := if v := m['cfg_scale'] {
		if v is json2.Null { defs.cfg_scale } else { f32(v.f64()) }
	} else {
		defs.cfg_scale
	}
	n_imgs := if v := m['n'] {
		if v is json2.Null { 1 } else { v.int() }
	} else {
		1
	}
	validate_image_gen_bounds(w, h, steps, cfg_sc, n_imgs)!
	sampler := if v := m['sampler'] {
		if v is json2.Null {
			defs.sampler
		} else {
			core.parse_sampler_kind(v.str())!
		}
	} else {
		defs.sampler
	}
	mut sched_omitted := true
	sched_raw := if v := m['scheduler'] {
		if v is json2.Null {
			defs.scheduler
		} else {
			sched_omitted = false
			core.parse_scheduler_kind(v.str())!
		}
	} else {
		defs.scheduler
	}
	sched := couple_sampler_scheduler(sampler, sched_omitted, sched_raw, &defs)
	mut fmt := core.OutputFormat.png
	if v := m['output_format'] {
		fmt = core.parse_output_format(v.str())!
	} else if v := m['format'] {
		fmt = core.parse_output_format(v.str())!
	} else if accept_hdr.contains('image/jpeg') {
		fmt = .jpeg
	} else if accept_hdr.contains('image/webp') {
		fmt = .webp
	}
	comp := resolve_output_compression(m)
	bg := if v := m['background'] {
		parse_background_mode(v.str())!
	} else {
		core.BackgroundMode.opaque
	}
	loras := if v := m['loras'] { ops.parse_json_lora_units(v)! } else { []core.LoraUnit{} }
	embs := if v := m['embeddings'] {
		parse_json_embedding_units(v)!
	} else {
		[]core.EmbeddingUnit{}
	}
	cns := if v := m['controlnets'] {
		parse_json_controlnet_units_with_top_level(v, m)!
	} else {
		[]core.ControlNetUnit{}
	}
	stages := if v := m['stages'] {
		parse_json_stages(v, w, h, steps, cfg_sc)!
	} else {
		[]core.WorkflowStage{}
	}
	adv := parse_image_advanced_params(mut irh, m)!
	ref_imgs := parse_json_reference_images_b64(m)!
	base_req := apply_image_advanced_params(&core.ImageGenRequest{
		model:                  if v := m['model'] { v.str() } else { '' }
		prompt:                 if v := m['prompt'] { v.str() } else { '' }
		negative_prompt:        if v := m['negative_prompt'] { v.str() } else { '' }
		n:                      n_imgs
		width:                  w
		height:                 h
		steps:                  steps
		cfg_scale:              cfg_sc
		sampler:                sampler
		scheduler:              sched
		seed:                   if v := m['seed'] {
			if v is json2.Null { i64(-1) } else { v.i64() }
		} else {
			i64(-1)
		}
		output_format:          fmt
		output_compression:     comp
		background:             bg
		response_format:        if v := m['response_format'] { v.str() } else { 'b64_json' }
		loras:                  loras
		embeddings:             embs
		controlnets:            cns
		stages:                 stages
		preset:                 if v := m['preset'] { v.str() } else { '' }
		return_control_preview: if v := m['return_control_preview'] { v.bool() } else { false }
	}, &adv)!
	raw_req := apply_wave_params_to_gen_req(&base_req, normalize_wave_alias_map(m))!
	eff_req, _ := attach_edit_reference_images(&raw_req, ref_imgs)
	return eff_req
}

pub fn parse_json_reference_images_b64(m map[string]json2.Any) ![]string {
	raw := m['reference_images_b64'] or { return []string{} }
	if raw is json2.Null {
		return []string{}
	}
	if raw !is []json2.Any {
		return error('reference_images_b64 must be an array')
	}
	arr := raw.as_array()
	if arr.len > core.max_reference_images {
		return error('reference_images_b64 exceeds maximum of ${core.max_reference_images} images')
	}
	mut out := []string{cap: arr.len}
	for i, item in arr {
		if item !is string {
			return error('reference_images_b64[${i}] must be a string')
		}
		s := item.str().trim_space()
		_, _ := imaging.decode_base64_image(s) or {
			return error('reference_images_b64[${i}] invalid base64 image: ${err.msg()}')
		}
		out << s
	}
	return out
}

pub fn attach_edit_reference_images(base &core.ImageGenRequest, ref_imgs []string) (core.ImageGenRequest, []string) {
	if ref_imgs.len == 0 {
		return *base, []string{}
	}
	ref_guide := if base.reference_guide.weight > 0.0 {
		base.reference_guide
	} else {
		core.ReferenceGuideConfig{
			weight:         0.35
			style_fidelity: 0.50
		}
	}
	return core.ImageGenRequest{
		...(*base)
		reference_guide:      ref_guide
		reference_images_b64: ref_imgs.clone()
	}, ref_imgs.clone()
}

pub fn parse_json_edit_resize_mode(m map[string]json2.Any) !core.EditResizeMode {
	if v := m['resize_mode'] {
		if v is string {
			return core.parse_edit_resize_mode(v)
		} else if v !is json2.Null {
			return error('resize_mode must be a string')
		}
	}
	return .pad
}

fn multipart_opt_f32(fields map[string]string, key string, fallback f32) !f32 {
	if s := fields[key] {
		if s.len > 0 {
			v := s.f64()
			if math.is_nan(v) || math.is_inf(v, 0) {
				return error('multipart field ${key} must be finite')
			}
			return f32(v)
		}
	}
	return fallback
}

fn multipart_opt_int(fields map[string]string, key string, fallback int) int {
	if s := fields[key] {
		if s.len > 0 {
			return s.int()
		}
	}
	return fallback
}

fn sync_image_snapshots_after_run_locked(st &ImageServerState, prev &engine.EngineHealthSummary, used_adapters bool) {
	update_image_health_snapshot_locked(st)
	cur := st.engine.health_summary()
	if used_adapters || cur.active_model != prev.active_model
		|| cur.active_arch != prev.active_arch || cur.resident_bytes != prev.resident_bytes {
		update_image_catalog_snapshot_locked(st)
	}
}

pub fn parse_multipart_edit_request(mut irh ImageRoutesHandler, req http.Request, ct string, accept_hdr string) !core.ImageEditRequest {
	parts := parse_multipart_form(req.data, ct)!
	mut fields := map[string]string{}
	mut image_b64 := ''
	mut mask_b64 := ''
	for p in parts {
		if p.name == 'image' || p.name == 'image[]' {
			if p.filename.len > 0 {
				image_b64 = base64.encode(p.body)
			} else if p.body.len > 0 {
				image_b64 = p.body.bytestr()
			}
		} else if p.name == 'mask' {
			if p.filename.len > 0 {
				mask_b64 = base64.encode(p.body)
			} else {
				mask_b64 = p.body.bytestr()
			}
		} else {
			fields[p.name] = p.body.bytestr().trim_space()
		}
	}
	if image_b64.len == 0 {
		return error('multipart edit request missing image field')
	}
	defs := resolve_request_image_defaults(fields['model'] or { '' })
	mut w := if s := fields['width'] {
		if s.len > 0 { s.int() } else { defs.width }
	} else {
		defs.width
	}
	mut h := if s := fields['height'] {
		if s.len > 0 { s.int() } else { defs.height }
	} else {
		defs.height
	}
	if s := fields['size'] {
		w, h = parse_size_pair(s, w, h)!
	}
	steps := if s := fields['steps'] {
		if s.len > 0 { s.int() } else { defs.steps }
	} else {
		defs.steps
	}
	cfg_sc := if s := fields['cfg_scale'] {
		if s.len > 0 { f32(s.f64()) } else { defs.cfg_scale }
	} else {
		defs.cfg_scale
	}
	n_imgs := if s := fields['n'] {
		if s.len > 0 { s.int() } else { 1 }
	} else {
		1
	}
	validate_image_gen_bounds(w, h, steps, cfg_sc, n_imgs)!
	sampler := if s := fields['sampler'] {
		core.parse_sampler_kind(s)!
	} else {
		defs.sampler
	}
	mut sched_omitted := true
	sched_raw := if s := fields['scheduler'] {
		if s.len > 0 {
			sched_omitted = false
			core.parse_scheduler_kind(s)!
		} else {
			defs.scheduler
		}
	} else {
		defs.scheduler
	}
	sched := couple_sampler_scheduler(sampler, sched_omitted, sched_raw, &defs)
	mut fmt := core.OutputFormat.png
	if s := fields['output_format'] {
		fmt = core.parse_output_format(s)!
	} else if accept_hdr.contains('image/jpeg') {
		fmt = .jpeg
	} else if accept_hdr.contains('image/webp') {
		fmt = .webp
	}
	bg := if s := fields['background'] {
		parse_background_mode(s)!
	} else {
		core.BackgroundMode.opaque
	}
	mut loras := []core.LoraUnit{}
	if s := fields['loras'] {
		if s.len > 0 {
			loras = ops.parse_json_lora_units(json2.decode[json2.Any](s)!)!
		}
	}
	mut embs := []core.EmbeddingUnit{}
	if s := fields['embeddings'] {
		if s.len > 0 {
			embs = parse_json_embedding_units(json2.decode[json2.Any](s)!)!
		}
	}
	mut cns := []core.ControlNetUnit{}
	if s := fields['controlnets'] {
		if s.len > 0 {
			mut root_map := map[string]json2.Any{}
			if cb := fields['control_image_b64'] {
				root_map['control_image_b64'] = json2.Any(cb)
			}
			cns = parse_json_controlnet_units_with_top_level(json2.decode[json2.Any](s)!, root_map)!
		}
	}
	eopts := parse_multipart_edit_options(fields, mask_b64.trim_space().len > 0)!
	resize_mode := if s := fields['resize_mode'] {
		core.parse_edit_resize_mode(s)!
	} else {
		core.EditResizeMode.pad
	}
	mut stages := []core.WorkflowStage{}
	if s := fields['stages'] {
		if s.len > 0 {
			stages = parse_json_stages(json2.decode[json2.Any](s)!, w, h, steps, cfg_sc)!
		}
	}
	t2i_adapters, ip_adapters, control_lora := parse_multipart_adapters(fields)!
	mut wave_m := map[string]json2.Any{}
	for key in ['reference_images_b64', 'soft_blend', 'differential_diffusion', 'tiled_upscale',
		'regional_zones', 'guidance_clamp', 'blur_contrast', 'sag', 'spectral_balance', 'freeu'] {
		if s := fields[key] {
			if s.len > 0 {
				wave_m[key] = json2.decode[json2.Any](s) or {
					return error('invalid JSON in multipart field ${key}')
				}
			}
		}
	}
	for key in ['color_match', 'quality'] {
		if s := fields[key] {
			if s.len > 0 {
				wave_m[key] = json2.Any(s)
			}
		}
	}
	if s := fields['output_compression'] {
		if s.len > 0 {
			wave_m['output_compression'] = json2.decode[json2.Any](s) or {
				return error('invalid numeric value in multipart field output_compression')
			}
		}
	}
	wave_norm := normalize_wave_alias_map(wave_m)
	ref_imgs := parse_json_reference_images_b64(wave_norm)!
	defaults := get_image_runtime_options(mut irh)
	rescale_phi := multipart_opt_f32(fields, 'rescale_phi', defaults.rescale_phi)!
	core.validate_rescale_phi(rescale_phi)!
	raw_base := apply_wave_params_to_gen_req(&core.ImageGenRequest{
		model:                  fields['model'] or { '' }
		prompt:                 fields['prompt'] or { '' }
		negative_prompt:        fields['negative_prompt'] or { '' }
		n:                      n_imgs
		width:                  w
		height:                 h
		steps:                  steps
		cfg_scale:              cfg_sc
		sampler:                sampler
		scheduler:              sched
		seed:                   if s := fields['seed'] { s.i64() } else { i64(-1) }
		output_format:          fmt
		output_compression:     resolve_output_compression(wave_norm)
		background:             bg
		response_format:        fields['response_format'] or { 'b64_json' }
		loras:                  loras
		embeddings:             embs
		controlnets:            cns
		t2i_adapters:           t2i_adapters
		ip_adapters:            ip_adapters
		control_lora:           control_lora
		stages:                 stages
		preset:                 fields['preset'] or { '' }
		return_control_preview: (fields['return_control_preview'] or { '' }) == 'true'
		guidance_mode:          if s := fields['guidance_mode'] {
			core.parse_guidance_mode(s)!
		} else {
			defaults.guidance_mode
		}
		rescale_phi:            rescale_phi
		zero_init_steps:        multipart_opt_int(fields, 'zero_init_steps', 0)
		apg_momentum:           multipart_opt_f32(fields, 'apg_momentum', f32(0.0))!
		apg_norm_threshold:     multipart_opt_f32(fields, 'apg_norm_threshold', f32(0.0))!
		apg_parallel_weight:    multipart_opt_f32(fields, 'apg_parallel_weight', f32(1.0))!
		pag_scale:              multipart_opt_f32(fields, 'pag_scale', f32(0.0))!
		nag_scale:              multipart_opt_f32(fields, 'nag_scale', f32(1.0))!
		nag_tau:                multipart_opt_f32(fields, 'nag_tau', f32(1.0))!
		nag_alpha:              multipart_opt_f32(fields, 'nag_alpha', f32(1.0))!
		clip_skip:              multipart_opt_int(fields, 'clip_skip', defaults.clip_skip)
		enforce_zero_snr:       if s := fields['enforce_zero_snr'] {
			s == 'true'
		} else {
			defaults.enforce_zero_snr
		}
		edm_precond:            if s := fields['edm_precond'] {
			s == 'true'
		} else {
			defaults.edm_precond
		}
		cache_mode:             if s := fields['cache_mode'] {
			core.parse_step_cache_mode(s)!
		} else {
			defaults.cache_mode
		}
		cache_thresh:           multipart_opt_f32(fields, 'cache_thresh', f32(0.0))!
		cache_order:            multipart_opt_int(fields, 'cache_order', 0)
		cache_interval:         multipart_opt_int(fields, 'cache_interval', 0)
		attn_backend:           if s := fields['attn_backend'] {
			core.parse_attention_backend(s)!
		} else {
			defaults.attn_backend
		}
		use_hadamard:           if s := fields['use_hadamard'] {
			s == 'true'
		} else {
			defaults.use_hadamard
		}
		quant_mode:             fields['quant_mode'] or { defaults.quant_mode }
	}, wave_norm)!
	eff_base, eff_refs := attach_edit_reference_images(&raw_base, ref_imgs)
	edit_base := build_edit_req_from_opts(&eff_base, image_b64, mask_b64,
		&eopts, resize_mode, eff_refs)
	return apply_wave_opts_to_edit_req(&edit_base, wave_norm)
}

fn format_image_gen_result_json(res &engine.ImageGenResult) string {
	mut data_items := []string{cap: res.images.len}
	for img in res.images {
		if res.plan.response_format == 'url' {
			data_uri := imaging.encode_data_uri(img.data, img.mime_type)
			data_items << '{"url":${wire.jstr(data_uri)},"mime_type":${wire.jstr(img.mime_type)},"width":${img.width},"height":${img.height},"channels":${img.channels},"seed":${img.seed}}'
		} else if res.plan.response_format == 'data_uri' {
			b64 := base64.encode(img.data)
			data_uri := 'data:${img.mime_type};base64,${b64}'
			data_items << '{"b64_json":${wire.jstr(b64)},"mime_type":${wire.jstr(img.mime_type)},"width":${img.width},"height":${img.height},"channels":${img.channels},"seed":${img.seed},"url":${wire.jstr(data_uri)}}'
		} else {
			b64 := base64.encode(img.data)
			data_items << '{"b64_json":${wire.jstr(b64)},"mime_type":${wire.jstr(img.mime_type)},"width":${img.width},"height":${img.height},"channels":${img.channels},"seed":${img.seed}}'
		}
	}
	mut prev_items := []string{cap: res.control_previews.len}
	for pv in res.control_previews {
		prev_items << '{"b64_json":${wire.jstr(base64.encode(pv.data))},"mime_type":${wire.jstr(pv.mime_type)},"width":${pv.width},"height":${pv.height}}'
	}
	return '{"created":${time.now().unix()},"model":${wire.jstr(res.model)},"arch":${wire.jstr(res.arch.str())},"seed":${res.seed},"steps_completed":${res.steps_completed},"duration_ms":${res.duration_ms:.2f},"stateless":true,"data":[${data_items.join(',')}],"control_previews":[${prev_items.join(',')}]}'
}

pub fn parse_a1111_base_request_with_state(mut irh ImageRoutesHandler, m map[string]json2.Any) !core.ImageGenRequest {
	mut model_name := ''
	if ov := m['override_settings'] {
		if ov is map[string]json2.Any {
			if ckpt := ov.as_map()['sd_model_checkpoint'] {
				model_name = ckpt.str()
			}
		}
	}
	if model_name.len == 0 {
		if mv := m['model'] {
			model_name = mv.str()
		}
	}
	defs := resolve_request_image_defaults(model_name)
	w := if v := m['width'] {
		if v is json2.Null { defs.width } else { v.int() }
	} else {
		defs.width
	}
	h := if v := m['height'] {
		if v is json2.Null { defs.height } else { v.int() }
	} else {
		defs.height
	}
	if w < 16 || w > 8192 || h < 16 || h > 8192 {
		return error('width/height must be in [16, 8192], got ${w}x${h}')
	}
	if i64(w) * i64(h) > i64(4096 * 4096) {
		return error('image dimensions ${w}x${h} exceed max pixel budget')
	}
	steps := if v := m['steps'] {
		if v is json2.Null { defs.steps } else { v.int() }
	} else {
		defs.steps
	}
	if steps < 1 || steps > 200 {
		return error('steps must be in [1, 200], got ${steps}')
	}
	cfg_sc := if v := m['cfg_scale'] {
		if v is json2.Null { defs.cfg_scale } else { f32(v.f64()) }
	} else {
		defs.cfg_scale
	}
	if math.is_nan(f64(cfg_sc)) || math.is_inf(f64(cfg_sc), 0) || cfg_sc < 0.0 || cfg_sc > 50.0 {
		return error('cfg_scale must be finite in [0.0, 50.0], got ${cfg_sc}')
	}
	sampler := if v := m['sampler_name'] {
		parse_a1111_sampler_name(v.str())
	} else if v := m['sampler_index'] {
		parse_a1111_sampler_name(v.str())
	} else {
		defs.sampler
	}
	mut sched_omitted := true
	sched_raw := if v := m['scheduler'] {
		if v is json2.Null {
			defs.scheduler
		} else {
			sched_omitted = false
			core.parse_scheduler_kind(v.str()) or { defs.scheduler }
		}
	} else {
		defs.scheduler
	}
	sched := couple_sampler_scheduler(sampler, sched_omitted, sched_raw, &defs)
	batch_size := if v := m['batch_size'] { v.int() } else { 1 }
	if batch_size < 1 || batch_size > 16 {
		return error('batch_size must be in [1, 16], got ${batch_size}')
	}
	loras := if v := m['loras'] { ops.parse_json_lora_units(v)! } else { []core.LoraUnit{} }
	embs := if v := m['embeddings'] {
		parse_json_embedding_units(v)!
	} else {
		[]core.EmbeddingUnit{}
	}
	cns := parse_a1111_controlnets(m)!
	adv := parse_image_advanced_params(mut irh, m)!
	mut stages := []core.WorkflowStage{}
	enable_hr := if v := m['enable_hr'] { v.bool() } else { false }
	if enable_hr {
		hr_scale := if v := m['hr_scale'] { f32(v.f64()) } else { f32(1.5) }
		if math.is_nan(f64(hr_scale)) || math.is_inf(f64(hr_scale), 0) || hr_scale <= 0.0
			|| hr_scale > 8.0
		{
			return error('hr_scale must be finite in (0.0, 8.0], got ${hr_scale}')
		}
		hr_w := i64(f64(w) * f64(hr_scale))
		hr_h := i64(f64(h) * f64(hr_scale))
		if hr_w < 16 || hr_h < 16 || hr_w > 8192 || hr_h > 8192 || hr_w * hr_h > i64(4096 * 4096) {
			return error('hires target dimensions ${hr_w}x${hr_h} out of bounds')
		}
		hr_steps := if v := m['hr_second_pass_steps'] { v.int() } else { 6 }
		if hr_steps < 0 || hr_steps > 200 {
			return error('hr_second_pass_steps must be in [0, 200], got ${hr_steps}')
		}
		hr_denoise := if v := m['denoising_strength'] { f32(v.f64()) } else { f32(0.45) }
		if math.is_nan(f64(hr_denoise)) || math.is_inf(f64(hr_denoise), 0) || hr_denoise <= 0.0
			|| hr_denoise > 1.0
		{
			return error('denoising_strength must be finite in (0.0, 1.0], got ${hr_denoise}')
		}
		stages << core.WorkflowStage{
			kind:           .txt2img
			width:          w
			height:         h
			steps:          steps
			cfg_scale:      cfg_sc
			denoise:        1.0
			sampler:        sampler
			scheduler:      sched
			upscale_factor: 1.0
			controlnets:    cns
		}
		stages << core.WorkflowStage{
			kind:           .hires_refine
			width:          int(hr_w)
			height:         int(hr_h)
			steps:          if hr_steps > 0 { hr_steps } else { 6 }
			cfg_scale:      cfg_sc
			denoise:        hr_denoise
			sampler:        sampler
			scheduler:      sched
			upscale_factor: hr_scale
		}
	}
	ref_imgs := parse_json_reference_images_b64(m)!
	base_req := apply_image_advanced_params(&core.ImageGenRequest{
		model:           model_name
		prompt:          if v := m['prompt'] { v.str() } else { '' }
		negative_prompt: if v := m['negative_prompt'] { v.str() } else { '' }
		n:               if batch_size > 0 { batch_size } else { 1 }
		width:           w
		height:          h
		steps:           steps
		cfg_scale:       cfg_sc
		sampler:         sampler
		scheduler:       sched
		seed:            if v := m['seed'] { v.i64() } else { i64(-1) }
		output_format:   .png
		loras:           loras
		embeddings:      embs
		controlnets:     cns
		stages:          stages
	}, &adv)!
	raw_req := apply_wave_params_to_gen_req(&base_req, normalize_wave_alias_map(m))!
	eff_req, _ := attach_edit_reference_images(&raw_req, ref_imgs)
	return eff_req
}

fn (mut irh ImageRoutesHandler) handle_image_gen_v1(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/images/generations', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	accept_hdr := wire.header_get_opt(req.header, .accept).to_lower()
	gen_req := parse_openai_image_gen_request_with_state(mut irh, m, accept_hdr) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_image_request')
	}
	if gen_req.rescale_phi != 0.0 {
		_ = (core.WorkflowPlan{}).with_rescale_phi(gen_req.rescale_phi) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_rescale_phi')
		}
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	mut st := irh.image_state
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return infra.image_err_resp(.conflict, 'image generation cancelled', 'image_generation_cancelled')
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	prev_sum := st.engine.health_summary()
	used_adapters := gen_req.loras.len > 0 || gen_req.embeddings.len > 0
		|| gen_req.controlnets.len > 0 || gen_req.t2i_adapters.len > 0
		|| gen_req.ip_adapters.len > 0 || gen_req.control_lora.len > 0
	timeout_ms := get_image_gen_timeout_ms(mut irh)
	begin_image_gen_watchdog(mut irh, timeout_ms)
	res := st.engine.generate(&gen_req) or {
		timed_out, cancelled := end_image_gen_watchdog(mut irh, true, err.msg())
		sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
		st.mu.unlock()
		if timed_out {
			return infra.image_err_resp(.request_timeout, 'Image generation exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		if cancelled {
			return infra.image_err_resp(.conflict, err.msg(), 'image_generation_cancelled')
		}
		return infra.image_err_resp(.bad_request, err.msg(), 'image_generation_failed')
	}
	timed_out, _ := end_image_gen_watchdog(mut irh, false, '')
	sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
	st.mu.unlock()
	if timed_out {
		return infra.image_err_resp(.request_timeout, 'Image generation exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
	}
	if req_accepts_image(req) && res.images.len > 0 {
		return image_binary_resp(res.images[0])
	}
	return infra.image_json_resp(.ok, format_image_gen_result_json(&res))
}

pub fn (mut irh ImageRoutesHandler) handle_image_edit_v1(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/images/edits', 'method_not_allowed')
	}
	ct := wire.header_get_opt(req.header, .content_type).trim_space()
	accept_hdr := wire.header_get_opt(req.header, .accept).to_lower()
	edit_req := if ct.to_lower().contains('multipart/form-data') {
		parse_multipart_edit_request(mut irh, req, ct, accept_hdr) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_multipart_request')
		}
	} else {
		m := wire.decode_json_object(req.data) or {
			return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
		ref_imgs := parse_json_reference_images_b64(m) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
		}
		base := parse_openai_image_gen_request_with_state(mut irh, m, accept_hdr) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_image_request')
		}
		img_b64 := if v := m['image_b64'] {
			v.str()
		} else if v := m['image'] {
			v.str()
		} else {
			''
		}
		mask_b64 := if v := m['mask_b64'] {
			v.str()
		} else if v := m['mask'] {
			v.str()
		} else {
			''
		}
		eopts := parse_json_edit_options(m, mask_b64.trim_space().len > 0, false) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
		}
		resize_mode := parse_json_edit_resize_mode(m) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
		}
		eff_base, eff_refs := attach_edit_reference_images(&base, ref_imgs)
		edit_base := build_edit_req_from_opts(&eff_base, img_b64, mask_b64,
			&eopts, resize_mode, eff_refs)
		apply_wave_opts_to_edit_req(&edit_base, normalize_wave_alias_map(m)) or {
			return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
		}
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	mut st := irh.image_state
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return infra.image_err_resp(.conflict, 'image generation cancelled', 'image_generation_cancelled')
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	prev_sum := st.engine.health_summary()
	used_adapters := edit_req.base.loras.len > 0 || edit_req.base.embeddings.len > 0
		|| edit_req.base.controlnets.len > 0
	timeout_ms := get_image_gen_timeout_ms(mut irh)
	begin_image_gen_watchdog(mut irh, timeout_ms)
	res := st.engine.edit(edit_req) or {
		timed_out, cancelled := end_image_gen_watchdog(mut irh, true, err.msg())
		sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
		st.mu.unlock()
		if timed_out {
			return infra.image_err_resp(.request_timeout, 'Image edit exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		if cancelled {
			return infra.image_err_resp(.conflict, err.msg(), 'image_generation_cancelled')
		}
		return infra.image_err_resp(.bad_request, err.msg(), 'image_edit_failed')
	}
	timed_out, _ := end_image_gen_watchdog(mut irh, false, '')
	sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
	st.mu.unlock()
	if timed_out {
		return infra.image_err_resp(.request_timeout, 'Image edit exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
	}
	if req_accepts_image(req) && res.images.len > 0 {
		return image_binary_resp(res.images[0])
	}
	return infra.image_json_resp(.ok, format_image_gen_result_json(&res))
}

fn (mut irh ImageRoutesHandler) handle_sdapi_txt2img(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /sdapi/v1/txt2img', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	gen_req := parse_a1111_base_request_with_state(mut irh, m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_sdapi_request')
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	mut st := irh.image_state
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return infra.image_err_resp(.conflict, 'image generation cancelled', 'image_generation_cancelled')
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	prev_sum := st.engine.health_summary()
	used_adapters := gen_req.loras.len > 0 || gen_req.embeddings.len > 0
		|| gen_req.controlnets.len > 0 || gen_req.t2i_adapters.len > 0
		|| gen_req.ip_adapters.len > 0 || gen_req.control_lora.len > 0
	timeout_ms := get_image_gen_timeout_ms(mut irh)
	begin_image_gen_watchdog(mut irh, timeout_ms)
	res := st.engine.generate(&gen_req) or {
		timed_out, cancelled := end_image_gen_watchdog(mut irh, true, err.msg())
		sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
		st.mu.unlock()
		if timed_out {
			return infra.image_err_resp(.request_timeout, 'Image generation exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		if cancelled {
			return infra.image_err_resp(.conflict, err.msg(), 'image_generation_cancelled')
		}
		return infra.image_err_resp(.bad_request, err.msg(), 'sdapi_txt2img_failed')
	}
	timed_out, _ := end_image_gen_watchdog(mut irh, false, '')
	sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
	st.mu.unlock()
	if timed_out {
		return infra.image_err_resp(.request_timeout, 'Image generation exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
	}
	mut imgs := []string{cap: res.images.len}
	for im in res.images {
		imgs << wire.jstr(base64.encode(im.data))
	}
	params := format_sdapi_sanitized_params_json(&gen_req, false, 1.0, false)
	info := '{"model":${wire.jstr(res.model)},"arch":${wire.jstr(res.arch.str())},"seed":${res.seed},"steps":${res.steps_completed},"stateless":true}'
	return infra.image_json_resp(.ok, '{"images":[${imgs.join(',')}],"parameters":${params},"info":${wire.jstr(info)}}')
}

fn (mut irh ImageRoutesHandler) handle_sdapi_img2img(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /sdapi/v1/img2img', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	base := parse_a1111_base_request_with_state(mut irh, m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_sdapi_request')
	}
	mut init_b64 := ''
	if imgs_any := m['init_images'] {
		if imgs_any is []json2.Any {
			arr := imgs_any.as_array()
			if arr.len > 1 {
				return infra.image_err_resp(.bad_request, 'init_images supports at most 1 image, got ${arr.len}', 'invalid_sdapi_request')
			}
			if arr.len > 0 {
				init_b64 = arr[0].str()
			}
		}
	}
	if init_b64.len == 0 {
		return infra.image_err_resp(.bad_request, 'init_images requires at least one image', 'invalid_sdapi_request')
	}
	if ni := m['n_iter'] {
		if ni !is json2.Null {
			n_iter := ni.int()
			if n_iter != 1 {
				return infra.image_err_resp(.bad_request, 'n_iter=${n_iter} is not supported on /sdapi/v1/img2img (only 1)', 'invalid_sdapi_request')
			}
		}
	}
	mask_b64 := if v := m['mask'] { v.str() } else { '' }
	eopts := parse_json_edit_options(m, mask_b64.trim_space().len > 0, true) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
	}
	resize_mode := parse_json_edit_resize_mode(m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
	}
	ref_imgs := parse_json_reference_images_b64(m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
	}
	eff_base, eff_refs := attach_edit_reference_images(&base, ref_imgs)
	edit_base := build_edit_req_from_opts(&eff_base, init_b64, mask_b64,
		&eopts, resize_mode, eff_refs)
	edit_req := apply_wave_opts_to_edit_req(&edit_base, normalize_wave_alias_map(m)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_edit_options')
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	mut st := irh.image_state
	st.mu.@lock()
	if get_image_interrupt_epoch(mut irh) != entry_epoch {
		st.mu.unlock()
		return infra.image_err_resp(.conflict, 'image generation cancelled', 'image_generation_cancelled')
	}
	if !st.enabled || st.engine == unsafe { nil } {
		st.mu.unlock()
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	prev_sum := st.engine.health_summary()
	used_adapters := edit_req.base.loras.len > 0 || edit_req.base.embeddings.len > 0
		|| edit_req.base.controlnets.len > 0
	timeout_ms := get_image_gen_timeout_ms(mut irh)
	begin_image_gen_watchdog(mut irh, timeout_ms)
	res := st.engine.edit(edit_req) or {
		timed_out, cancelled := end_image_gen_watchdog(mut irh, true, err.msg())
		sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
		st.mu.unlock()
		if timed_out {
			return infra.image_err_resp(.request_timeout, 'Image edit exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
		}
		if cancelled {
			return infra.image_err_resp(.conflict, err.msg(), 'image_generation_cancelled')
		}
		return infra.image_err_resp(.bad_request, err.msg(), 'sdapi_img2img_failed')
	}
	timed_out, _ := end_image_gen_watchdog(mut irh, false, '')
	sync_image_snapshots_after_run_locked(st, &prev_sum, used_adapters)
	st.mu.unlock()
	if timed_out {
		return infra.image_err_resp(.request_timeout, 'Image edit exceeded ${timeout_ms}ms watchdog', 'image_generation_timeout')
	}
	mut imgs := []string{cap: res.images.len}
	for im in res.images {
		imgs << wire.jstr(base64.encode(im.data))
	}
	params := format_sdapi_sanitized_params_json(&base, true, edit_req.strength, edit_req.mask_b64.len > 0)
	info := '{"model":${wire.jstr(res.model)},"arch":${wire.jstr(res.arch.str())},"seed":${res.seed},"steps":${res.steps_completed},"stateless":true}'
	return infra.image_json_resp(.ok, '{"images":[${imgs.join(',')}],"parameters":${params},"info":${wire.jstr(info)}}')
}

fn (mut irh ImageRoutesHandler) handle_image_catalog(req http.Request, path string) http.Response {
	if req.method != .get {
		return infra.image_err_resp(.method_not_allowed, 'GET required on ${path}', 'method_not_allowed')
	}
	snap := read_image_catalog_snapshot(mut irh)
	if !snap.enabled {
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	return match path {
		'/v1/image/models' { infra.image_json_resp(.ok, snap.models_json) }
		'/v1/image/loras' { infra.image_json_resp(.ok, snap.loras_json) }
		'/v1/image/embeddings' { infra.image_json_resp(.ok, snap.embeddings_json) }
		'/v1/image/controlnets' { infra.image_json_resp(.ok, snap.controlnets_json) }
		'/v1/image/preprocessors' { infra.image_json_resp(.ok, snap.preprocessors_json) }
		'/v1/image/samplers' { infra.image_json_resp(.ok, snap.samplers_json) }
		'/v1/image/presets' { infra.image_json_resp(.ok, snap.presets_json) }
		else { infra.image_err_resp(.not_found, 'Unknown image catalog endpoint ${path}', 'not_found') }
	}
}

fn (mut irh ImageRoutesHandler) handle_image_preprocess(req http.Request) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on /v1/image/preprocess', 'method_not_allowed')
	}
	m := wire.decode_json_object(req.data) or {
		return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	img_b64 := if v := m['image_b64'] {
		v.str()
	} else if v := m['image'] {
		v.str()
	} else {
		''
	}
	pre_str := if v := m['preprocessor'] {
		v.str()
	} else if v := m['kind'] {
		v.str()
	} else {
		'none'
	}
	pre_lower := pre_str.trim_space().to_lower()
	if pre_lower == 'palette' || pre_lower == 'patch_shuffle' {
		return irh.handle_image_preprocess_extra(pre_lower, img_b64, m)
	}
	kind := core.parse_preprocessor_kind(pre_str) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preprocessor')
	}
	low_thresh, high_thresh := parse_preprocess_thresholds(m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_thresholds')
	}
	thr_u8 := parse_preprocess_threshold_u8(m) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_threshold')
	}
	dilate_radius := parse_opt_int(m, 'dilate_radius', 1) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	blur_radius := parse_opt_int(m, 'blur_radius', 2) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	gain := parse_opt_f32(m, 'gain', f32(1.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	normal_strength := parse_opt_f32(m, 'normal_strength', f32(1.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	mlsd_grad_thresh := parse_opt_f32(m, 'mlsd_grad_thresh', f32(0.08)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	mlsd_min_len := parse_opt_f32(m, 'mlsd_min_len', f32(10.0)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	mlsd_angle_tol := parse_opt_f32(m, 'mlsd_angle_tol', f32(22.5)) or {
		return infra.image_err_resp(.bad_request, err.msg(), 'invalid_preproc_param')
	}
	if dilate_radius < 0 || dilate_radius > 32 || blur_radius < 0 || blur_radius > 64 {
		return infra.image_err_resp(.bad_request, 'dilate_radius must be in [0, 32] and blur_radius in [0, 64]', 'invalid_preproc_param')
	}
	if gain <= 0.0 || gain > 16.0 || normal_strength <= 0.0 || normal_strength > 16.0 {
		return infra.image_err_resp(.bad_request, 'gain and normal_strength must be finite in (0.0, 16.0]', 'invalid_preproc_param')
	}
	if mlsd_grad_thresh <= 0.0 || mlsd_grad_thresh > 1.0 || mlsd_min_len < 1.0
		|| mlsd_min_len > 4096.0 || mlsd_angle_tol <= 0.0 || mlsd_angle_tol > 90.0
	{
		return infra.image_err_resp(.bad_request, 'mlsd parameters out of valid finite range', 'invalid_preproc_param')
	}
	params := core.PreprocParams{
		invert:            if v := m['invert'] { v.bool() } else { false }
		dilate_radius:     dilate_radius
		threshold:         thr_u8
		low_thresh:        low_thresh
		high_thresh:       high_thresh
		gain:              gain
		blur_radius:       blur_radius
		normal_from_depth: if v := m['normal_from_depth'] { v.bool() } else { false }
		normal_strength:   normal_strength
		normal_sobel:      if v := m['normal_sobel'] { v.bool() } else { false }
		mlsd_grad_thresh:  mlsd_grad_thresh
		mlsd_min_len:      mlsd_min_len
		mlsd_angle_tol:    mlsd_angle_tol
	}
	entry_epoch := get_image_interrupt_epoch(mut irh)
	enc, err_kind, err_msg := irh.run_image_preprocess_outside_mu(img_b64, kind, params, entry_epoch)
	if err_kind == 'cancelled' {
		return infra.image_err_resp(.conflict, err_msg, 'image_generation_cancelled')
	}
	if err_kind == 'unavailable' {
		return infra.image_err_resp(.service_unavailable, err_msg, 'image_engine_unavailable')
	}
	if err_kind.len > 0 {
		return infra.image_err_resp(.bad_request, err_msg, err_kind)
	}
	return infra.image_json_resp(.ok, '{"image_b64":${wire.jstr(base64.encode(enc.data))},"mime_type":${wire.jstr(enc.mime_type)},"width":${enc.width},"height":${enc.height},"stateless":true}')
}

fn (mut irh ImageRoutesHandler) handle_image_control(req http.Request, path string) http.Response {
	if req.method != .post {
		return infra.image_err_resp(.method_not_allowed, 'POST required on ${path}', 'method_not_allowed')
	}
	mut st := irh.image_state
	// Global lock order: st.preproc_mu -> st.mu (prevents deadlock with preprocess routes).
	clear_preproc := path == '/v1/image/models/unload'
	if clear_preproc {
		st.preproc_mu.@lock()
	}
	defer {
		if clear_preproc {
			st.preproc_mu.unlock()
		}
	}
	st.mu.@lock()
	defer {
		st.mu.unlock()
	}
	if !st.enabled || st.engine == unsafe { nil } {
		return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
	}
	match path {
		'/v1/image/models/load' {
			m := wire.decode_json_object(req.data) or {
				return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
			}
			model_name := (m['model'] or { return infra.image_err_resp(.bad_request, 'Missing model field', 'missing_model') }).str()
			ms := st.engine.load_model(model_name) or {
				update_image_health_snapshot_locked(st)
				update_image_catalog_snapshot_locked(st)
				return infra.image_err_resp(.bad_request, err.msg(), 'model_load_failed')
			}
			update_image_health_snapshot_locked(st)
			update_image_catalog_snapshot_locked(st)
			return infra.image_json_resp(.ok, '{"name":${wire.jstr(ms.name)},"active_model":${wire.jstr(ms.name)},"arch":${wire.jstr(ms.arch)},"loaded":${ms.loaded},"residency_mode":${wire.jstr(ms.residency_mode)},"reused_components":${ms.reused_components},"loaded_components":${ms.loaded_components},"evicted_components":${ms.evicted_components},"resident_bytes":${ms.resident_bytes},"epoch":${ms.epoch}}')
		}
		'/v1/image/models/unload' {
			mut model_name := ''
			if req.data.trim_space().len > 0 {
				m := wire.decode_json_object(req.data) or {
					return infra.image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
				}
				model_name = if v := m['model'] { v.str() } else { '' }
			}
			st.engine.unload_model(model_name) or {
				if err.msg().contains('no model is currently loaded') {
					clear_preproc_cache_locked(mut st)
				}
				update_image_health_snapshot_locked(st)
				update_image_catalog_snapshot_locked(st)
				return infra.image_err_resp(.bad_request, err.msg(), 'model_unload_failed')
			}
			clear_preproc_cache_locked(mut st)
			update_image_health_snapshot_locked(st)
			update_image_catalog_snapshot_locked(st)
			return infra.image_json_resp(.ok, '{"ok":true,"unloaded":${wire.jstr(model_name)}}')
		}
		'/v1/image/refresh' {
			st.engine.evict_idle_gpu_adapters()
			rep := st.engine.refresh_assets() or {
				update_image_health_snapshot_locked(st)
				update_image_catalog_snapshot_locked(st)
				return infra.image_err_resp(.internal_server_error, err.msg(), 'refresh_failed')
			}
			sync_image_pipeline_registry_locked(mut st)
			update_image_health_snapshot_locked(st)
			update_image_catalog_snapshot_locked(st)
			mut err_json := []string{cap: rep.errors.len}
			for e in rep.errors {
				err_json << wire.jstr(e)
			}
			return infra.image_json_resp(.ok, '{"models_count":${rep.models_count},"loras_count":${rep.loras_count},"embeddings_count":${rep.embeddings_count},"controlnets_count":${rep.controlnets_count},"residency_changed":${rep.residency_changed},"embeddings_updated":${rep.embeddings_updated},"errors":[${err_json.join(',')}]}')
		}
		else {
			return infra.image_err_resp(.not_found, 'Unknown image control endpoint ${path}', 'not_found')
		}
	}
}

pub fn (mut irh ImageRoutesHandler) try_handle_image_route(req http.Request, path string, query map[string]string) ?http.Response {
	match path {
		'/v1/images/generations' {
			if image_engine_is_active(mut irh) {
				return irh.handle_image_gen_v1(req)
			}
			return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
		}
		'/v1/images/edits' {
			ct := wire.header_get_opt(req.header, .content_type).to_lower()
			if image_engine_is_active(mut irh) || ct.contains('multipart/form-data') {
				return irh.handle_image_edit_v1(req)
			}
			return infra.image_err_resp(.service_unavailable, 'Image engine not configured', 'image_engine_unavailable')
		}
		'/sdapi/v1/txt2img' {
			return irh.handle_sdapi_txt2img(req)
		}
		'/sdapi/v1/img2img' {
			return irh.handle_sdapi_img2img(req)
		}
		'/sdapi/v1/options' {
			if req.method == .get {
				return irh.handle_sdapi_options_get(req)
			}
			if req.method == .post {
				return irh.handle_sdapi_options_post(req)
			}
			return infra.image_err_resp(.method_not_allowed, 'GET or POST required on /sdapi/v1/options', 'method_not_allowed')
		}
		'/sdapi/v1/progress' {
			return irh.handle_sdapi_progress(req)
		}
		'/sdapi/v1/interrupt' {
			return irh.handle_sdapi_interrupt(req)
		}
		'/sdapi/v1/extra-networks' {
			return irh.handle_sdapi_extra_networks(req)
		}
		'/v1/image/assets' {
			if irh.handle_image_assets_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'image assets handler unavailable', 'assets_unavailable')
			}
			return irh.handle_image_assets_fn(req, query)
		}
		'/v1/image/assets/upload' {
			if irh.handle_image_asset_upload_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'image asset upload handler unavailable', 'assets_unavailable')
			}
			return irh.handle_image_asset_upload_fn(req, query)
		}
		'/v1/image/models', '/v1/image/loras', '/v1/image/embeddings', '/v1/image/controlnets',
		'/v1/image/preprocessors', '/v1/image/samplers', '/v1/image/presets' {
			return irh.handle_image_catalog(req, path)
		}
		'/v1/image/preprocess' {
			return irh.handle_image_preprocess(req)
		}
		'/v1/image/postprocess' {
			return irh.handle_image_postprocess(req)
		}
		'/v1/image/ops' {
			return irh.handle_image_ops_route(req)
		}
		'/v1/image/agent/commit' {
			if irh.handle_image_agent_commit_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'image agent commit handler unavailable', 'agent_unavailable')
			}
			return irh.handle_image_agent_commit_fn(req)
		}
		'/v1/image/agent/steer' {
			if irh.handle_image_agent_steer_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'image agent steer handler unavailable', 'agent_unavailable')
			}
			return irh.handle_image_agent_steer_fn(req)
		}
		'/v1/image/agent/skills' {
			if req.method == .post {
				if irh.handle_image_agent_skills_save_fn == unsafe { nil } {
					return wire.err_resp(.service_unavailable, 'image agent skills save handler unavailable', 'agent_unavailable')
				}
				return irh.handle_image_agent_skills_save_fn(req)
			}
			if irh.handle_image_agent_skills_list_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'image agent skills list handler unavailable', 'agent_unavailable')
			}
			return irh.handle_image_agent_skills_list_fn(req)
		}
		'/v1/image/loopback' {
			return irh.handle_image_loopback(req)
		}
		'/v1/image/tokenize' {
			return irh.handle_image_tokenize(req)
		}
		'/v1/image/prompt-assist/status' {
			if irh.handle_image_prompt_assist_stat_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'prompt assist status handler unavailable', 'prompt_assist_unavailable')
			}
			return irh.handle_image_prompt_assist_stat_fn(req)
		}
		'/v1/image/prompt-assist' {
			if irh.handle_image_prompt_assist_fn == unsafe { nil } {
				return wire.err_resp(.service_unavailable, 'prompt assist handler unavailable', 'prompt_assist_unavailable')
			}
			return irh.handle_image_prompt_assist_fn(req)
		}
		'/v1/image/models/load', '/v1/image/models/unload', '/v1/image/refresh' {
			return irh.handle_image_control(req, path)
		}
		else {
			if path.starts_with('/v1/image/agent/skills/') {
				if irh.handle_image_agent_skills_del_fn == unsafe { nil } {
					return wire.err_resp(.service_unavailable, 'image agent skills delete handler unavailable', 'agent_unavailable')
				}
				return irh.handle_image_agent_skills_del_fn(req, path['/v1/image/agent/skills/'.len..])
			}
			return none
		}
	}
}
