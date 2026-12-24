module server

import diffusion
import json2
import math
import media
import net.http
import os
import sync
import sync.stdatomic
import time

pub struct ImagePresetDefaults {
pub:
	width              int                     = 1024
	height             int                     = 1024
	steps              int                     = 8
	cfg_scale          f32                     = 1.0
	sampler            diffusion.SamplerKind   = .euler
	scheduler          diffusion.SchedulerKind = .flow_match_turbo
	is_distilled       bool
	native_base_px     int      = 1024
	max_recommended_px int      = 2048
	stride_px          int      = 16
	valid_schedulers   []string = ['flow_match_turbo', 'flow_match']
	supports_clip_skip bool
}

// recommended_defaults_json formats ImagePresetDefaults as the shared JSON contract
// emitted on GET /v1/image/models and GET /v1/image/assets.
pub fn recommended_defaults_json(d ImagePresetDefaults) string {
	mut sch := []string{cap: d.valid_schedulers.len}
	for s in d.valid_schedulers {
		sch << jstr(s)
	}
	return '{"width":${d.width},"height":${d.height},"steps":${d.steps},"cfg_scale":${d.cfg_scale:.2f},"sampler":${jstr(d.sampler.str())},"scheduler":${jstr(d.scheduler.str())},"is_distilled":${d.is_distilled},"native_base_px":${d.native_base_px},"max_recommended_px":${d.max_recommended_px},"stride_px":${d.stride_px},"valid_schedulers":[${sch.join(',')}],"supports_clip_skip":${d.supports_clip_skip}}'
}

fn couple_sampler_scheduler(sampler diffusion.SamplerKind, sched_omitted bool, current diffusion.SchedulerKind, defs ImagePresetDefaults) diffusion.SchedulerKind {
	if sched_omitted && sampler == .ddim && 'ddim' in defs.valid_schedulers {
		return .ddim
	}
	return current
}

fn image_name_has_any(lower string, keywords []string) bool {
	for kw in keywords {
		if lower.contains(kw) {
			return true
		}
	}
	return false
}

fn infer_image_arch_from_name(model_name string) string {
	n := model_name.trim_space().to_lower()
	if n.len == 0 {
		return ''
	}
	if n.contains('sdxl') {
		return 'sdxl'
	}
	if image_name_has_any(n, ['sd15', 'sd1.5', 'sd-1.5', 'sd_15']) {
		return 'sd15'
	}
	if image_name_has_any(n, ['sd35', 'sd3.5', 'sd-3.5', 'sd_35']) {
		return 'sd35'
	}
	if image_name_has_any(n, ['flux3', 'klein']) {
		return 'flux3_klein'
	}
	if image_name_has_any(n, ['flux2', 'flux.2', 'flux_2', 'flux-2']) {
		return 'flux2'
	}
	if n.contains('flux') {
		return 'flux1'
	}
	if image_name_has_any(n, ['qwen_image_v1', 'qwen-image-v1']) {
		return 'qwen_image_v1'
	}
	if n.contains('qwen') {
		return 'qwen_image_21'
	}
	return ''
}

// recommended_image_defaults returns canonical model/arch-aware generation defaults
// matching the Image Studio UI auto-preset table.
pub fn recommended_image_defaults(model_name string, arch string) ImagePresetDefaults {
	n := model_name.trim_space().to_lower()
	mut a := arch.trim_space().to_lower()
	if a.len == 0 || a == 'unknown' {
		a = infer_image_arch_from_name(n)
	}
	match a {
		'qwen_image_21', 'qwen_image_v1' {
			if image_name_has_any(n, ['turbo', 'lightning']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              8
					cfg_scale:          1.0
					sampler:            .euler
					scheduler:          .flow_match_turbo
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 2048
					stride_px:          16
					valid_schedulers:   ['flow_match_turbo', 'flow_match']
					supports_clip_skip: false
				}
			}
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              28
				cfg_scale:          4.0
				sampler:            .euler
				scheduler:          .flow_match
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_match_turbo', 'flow_match']
				supports_clip_skip: false
			}
		}
		'sd15' {
			if image_name_has_any(n, ['hyper', 'lightning', 'turbo', 'lcm']) {
				return ImagePresetDefaults{
					width:              512
					height:             512
					steps:              8
					cfg_scale:          2.0
					sampler:            .dpmpp_2m
					scheduler:          .karras
					is_distilled:       true
					native_base_px:     512
					max_recommended_px: 768
					stride_px:          64
					valid_schedulers:   ['karras', 'ddim']
					supports_clip_skip: true
				}
			}
			return ImagePresetDefaults{
				width:              512
				height:             512
				steps:              20
				cfg_scale:          7.0
				sampler:            .dpmpp_2m
				scheduler:          .karras
				is_distilled:       false
				native_base_px:     512
				max_recommended_px: 768
				stride_px:          64
				valid_schedulers:   ['karras', 'ddim']
				supports_clip_skip: true
			}
		}
		'sdxl' {
			if image_name_has_any(n, ['lightning', 'turbo', 'hyper', 'lcm']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              6
					cfg_scale:          2.0
					sampler:            .dpmpp_2m
					scheduler:          .karras
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 1536
					stride_px:          64
					valid_schedulers:   ['karras', 'ddim']
					supports_clip_skip: true
				}
			}
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              25
				cfg_scale:          7.0
				sampler:            .dpmpp_2m
				scheduler:          .karras
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 1536
				stride_px:          64
				valid_schedulers:   ['karras', 'ddim']
				supports_clip_skip: true
			}
		}
		'flux1', 'flux2' {
			if image_name_has_any(n, ['schnell', 'turbo']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              4
					cfg_scale:          1.0
					sampler:            .euler
					scheduler:          .flow_match
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 2048
					stride_px:          16
					valid_schedulers:   ['flow_match', 'flow_match_turbo']
					supports_clip_skip: false
				}
			}
			is_f2 := a == 'flux2'
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              if is_f2 { 28 } else { 20 }
				cfg_scale:          if is_f2 { f32(4.0) } else { f32(3.5) }
				sampler:            .euler
				scheduler:          .flow_match
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_match', 'flow_match_turbo']
				supports_clip_skip: false
			}
		}
		'flux3_klein' {
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              4
				cfg_scale:          1.0
				sampler:            .euler
				scheduler:          .flow_map_klein
				is_distilled:       true
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_map_klein', 'flow_match']
				supports_clip_skip: false
			}
		}
		'sd35' {
			if image_name_has_any(n, ['turbo']) {
				return ImagePresetDefaults{
					width:              1024
					height:             1024
					steps:              4
					cfg_scale:          1.0
					sampler:            .euler
					scheduler:          .flow_match
					is_distilled:       true
					native_base_px:     1024
					max_recommended_px: 2048
					stride_px:          16
					valid_schedulers:   ['flow_match', 'flow_match_turbo']
					supports_clip_skip: true
				}
			}
			return ImagePresetDefaults{
				width:              1024
				height:             1024
				steps:              28
				cfg_scale:          4.5
				sampler:            .euler
				scheduler:          .flow_match
				is_distilled:       false
				native_base_px:     1024
				max_recommended_px: 2048
				stride_px:          16
				valid_schedulers:   ['flow_match', 'flow_match_turbo']
				supports_clip_skip: true
			}
		}
		else {
			return ImagePresetDefaults{}
		}
	}
}

fn lookup_image_model_arch(model_name string) string {
	return catalog_lookup_model_arch(model_name)
}

fn resolve_request_image_defaults(model_name string) ImagePresetDefaults {
	arch := lookup_image_model_arch(model_name)
	return recommended_image_defaults(model_name, arch)
}

pub const default_image_gen_timeout_ms = i64(300_000)
pub const max_image_gen_timeout_ms = i64(600_000)

// ImageRuntimeOptions stores stateless in-memory generation defaults exposed via
// GET/POST /sdapi/v1/options (zero disk persistence).
pub struct ImageRuntimeOptions {
pub:
	clip_skip        int
	sampler          diffusion.SamplerKind      = .euler
	attn_backend     diffusion.AttentionBackend = .fa3_bf16
	guidance_mode    diffusion.GuidanceMode     = .cfg
	cache_mode       diffusion.StepCacheMode    = .none
	rescale_phi      f32
	enforce_zero_snr bool
	edm_precond      bool
	use_hadamard     bool
	quant_mode       string
}

// ImageProgressSnapshot is a prompt-free, image-free atomic progress snapshot
// exposed via GET /sdapi/v1/progress.
pub struct ImageProgressSnapshot {
pub:
	active       bool
	progress     f64
	step         int
	total_steps  int
	eta_relative f64
	interrupted  bool
}

struct ImageAdvancedParams {
	t2i_adapters        []diffusion.AdapterSpec
	ip_adapters         []diffusion.AdapterSpec
	control_lora        []diffusion.AdapterSpec
	guidance_mode       diffusion.GuidanceMode = .cfg
	rescale_phi         f32
	zero_init_steps     int
	apg_momentum        f32
	apg_norm_threshold  f32
	apg_parallel_weight f32 = 1.0
	pag_scale           f32
	nag_scale           f32 = 1.0
	nag_tau             f32 = 1.0
	nag_alpha           f32 = 1.0
	clip_skip           int
	enforce_zero_snr    bool
	edm_precond         bool
	cache_mode          diffusion.StepCacheMode = .none
	cache_thresh        f32
	cache_order         int
	cache_interval      int
	attn_backend        diffusion.AttentionBackend = .fa3_bf16
	use_hadamard        bool
	quant_mode          string
}

@[heap]
struct ImageExtState {
mut:
	mu               sync.Mutex
	opts             ImageRuntimeOptions
	interrupt        i64
	interrupt_epoch  i64
	active           i64
	step             i64
	total_steps      i64
	eta_bits         i64
	timeout_ms       i64 = default_image_gen_timeout_ms
	deadline_mono_ns i64
	timed_out        i64
	preview_b64      string
}

const global_image_ext = &ImageExtState{}

// set_image_gen_timeout_ms configures the bounded per-request generation watchdog
// timeout in milliseconds (strictly in [1, max_image_gen_timeout_ms]).
pub fn set_image_gen_timeout_ms(ms i64) ! {
	if ms <= 0 || ms > max_image_gen_timeout_ms {
		return error('image generation timeout_ms=${ms} out of bounds [1, ${max_image_gen_timeout_ms}]')
	}
	mut ex := unsafe { global_image_ext }
	stdatomic.store_i64(&ex.timeout_ms, ms)
}

// get_image_gen_timeout_ms returns the active per-request generation watchdog
// timeout in milliseconds, defaulting to default_image_gen_timeout_ms.
pub fn get_image_gen_timeout_ms() i64 {
	mut ex := unsafe { global_image_ext }
	v := stdatomic.load_i64(&ex.timeout_ms)
	if v <= 0 || v > max_image_gen_timeout_ms {
		return default_image_gen_timeout_ms
	}
	return v
}

fn begin_image_gen_watchdog(timeout_ms i64) {
	mut ex := unsafe { global_image_ext }
	bounded := if timeout_ms > 0 && timeout_ms <= max_image_gen_timeout_ms {
		timeout_ms
	} else {
		default_image_gen_timeout_ms
	}
	stdatomic.store_i64(&ex.interrupt, 0)
	stdatomic.store_i64(&ex.timed_out, 0)
	stdatomic.store_i64(&ex.deadline_mono_ns, time.sys_mono_now() + bounded * 1_000_000)
}

fn end_image_gen_watchdog(failed bool, err_msg string) (bool, bool) {
	mut ex := unsafe { global_image_ext }
	mut did_timeout := stdatomic.load_i64(&ex.timed_out) != 0
	deadline := stdatomic.load_i64(&ex.deadline_mono_ns)
	if !did_timeout && deadline > 0 && time.sys_mono_now() >= deadline {
		did_timeout = true
	}
	was_interrupted := stdatomic.load_i64(&ex.interrupt) != 0
	did_cancel := failed && was_interrupted && err_msg.contains('cancelled')
	stdatomic.store_i64(&ex.deadline_mono_ns, 0)
	stdatomic.store_i64(&ex.timed_out, 0)
	stdatomic.store_i64(&ex.active, 0)
	if did_timeout || did_cancel {
		stdatomic.store_i64(&ex.interrupt, 0)
	}
	set_image_preview_b64('')
	return did_timeout, did_cancel
}

// set_image_preview_b64 updates the thread-safe live latent preview PNG base64 slot
// exposed as optional current_image on GET /sdapi/v1/progress. Empty string clears it.
pub fn set_image_preview_b64(b64 string) {
	mut ex := unsafe { global_image_ext }
	ex.mu.@lock()
	ex.preview_b64 = b64
	ex.mu.unlock()
}

// get_image_preview_b64 returns the current live preview PNG base64 (or empty string).
pub fn get_image_preview_b64() string {
	mut ex := unsafe { global_image_ext }
	ex.mu.@lock()
	b64 := ex.preview_b64
	ex.mu.unlock()
	return b64
}

// is_image_gen_interrupted reports whether POST /sdapi/v1/interrupt requested
// cooperative cancellation or the bounded per-request watchdog expired.
pub fn is_image_gen_interrupted() bool {
	mut ex := unsafe { global_image_ext }
	if stdatomic.load_i64(&ex.interrupt) != 0 {
		return true
	}
	deadline := stdatomic.load_i64(&ex.deadline_mono_ns)
	if deadline > 0 && time.sys_mono_now() >= deadline {
		stdatomic.store_i64(&ex.timed_out, 1)
		return true
	}
	return false
}

// clear_image_gen_interrupt clears the cooperative cancellation flag at the
// start or teardown of an image generation run.
pub fn clear_image_gen_interrupt() {
	mut ex := unsafe { global_image_ext }
	stdatomic.store_i64(&ex.interrupt, 0)
}

// request_image_gen_interrupt sets the cooperative cancellation flag checked
// between denoising steps and bumps the monotonic interrupt epoch so queued
// waiters abort before clearing the flag or starting work.
pub fn request_image_gen_interrupt() {
	mut ex := unsafe { global_image_ext }
	stdatomic.add_i64(&ex.interrupt_epoch, 1)
	stdatomic.store_i64(&ex.interrupt, 1)
}

// get_image_interrupt_epoch returns the current monotonic interrupt epoch.
pub fn get_image_interrupt_epoch() i64 {
	mut ex := unsafe { global_image_ext }
	return stdatomic.load_i64(&ex.interrupt_epoch)
}

// set_image_gen_progress updates the stateless live atomic progress snapshot
// (zero prompt, user, or image content).
pub fn set_image_gen_progress(active bool, step int, total_steps int, eta_relative f64) {
	mut ex := unsafe { global_image_ext }
	safe_step := if step < 0 { 0 } else { step }
	safe_total := if total_steps < 0 { 0 } else { total_steps }
	safe_eta := if math.is_nan(eta_relative) || math.is_inf(eta_relative, 0) || eta_relative < 0.0 {
		0.0
	} else {
		eta_relative
	}
	ex.mu.@lock()
	stdatomic.store_i64(&ex.active, if active { i64(1) } else { i64(0) })
	stdatomic.store_i64(&ex.step, i64(safe_step))
	stdatomic.store_i64(&ex.total_steps, i64(safe_total))
	stdatomic.store_i64(&ex.eta_bits, i64(math.f64_bits(safe_eta)))
	ex.mu.unlock()
}

// get_image_gen_progress returns the current consistent progress snapshot.
pub fn get_image_gen_progress() ImageProgressSnapshot {
	mut ex := unsafe { global_image_ext }
	ex.mu.@lock()
	active := stdatomic.load_i64(&ex.active) != 0
	step := int(stdatomic.load_i64(&ex.step))
	total := int(stdatomic.load_i64(&ex.total_steps))
	eta_raw := math.f64_from_bits(u64(stdatomic.load_i64(&ex.eta_bits)))
	ex.mu.unlock()
	eta := if math.is_nan(eta_raw) || math.is_inf(eta_raw, 0) || eta_raw < 0.0 {
		0.0
	} else {
		eta_raw
	}
	mut prog := 0.0
	if total > 0 {
		prog = f64(step) / f64(total)
		if prog > 1.0 {
			prog = 1.0
		}
		if prog < 0.0 {
			prog = 0.0
		}
	}
	return ImageProgressSnapshot{
		active:       active
		progress:     prog
		step:         step
		total_steps:  total
		eta_relative: eta
		interrupted:  stdatomic.load_i64(&ex.interrupt) != 0
	}
}

// get_image_runtime_options returns a copy of the stateless in-memory options.
pub fn get_image_runtime_options() ImageRuntimeOptions {
	mut ex := unsafe { global_image_ext }
	ex.mu.@lock()
	o := ex.opts
	ex.mu.unlock()
	return o
}

// reset_image_runtime_options restores default stateless runtime options and
// clears interrupt/progress atomics (used in tests and clean teardown).
pub fn reset_image_runtime_options() {
	mut ex := unsafe { global_image_ext }
	ex.mu.@lock()
	ex.opts = ImageRuntimeOptions{}
	ex.preview_b64 = ''
	ex.mu.unlock()
	stdatomic.store_i64(&ex.timeout_ms, default_image_gen_timeout_ms)
	stdatomic.store_i64(&ex.deadline_mono_ns, 0)
	stdatomic.store_i64(&ex.timed_out, 0)
	clear_image_gen_interrupt()
	set_image_gen_progress(false, 0, 0, 0.0)
}

fn json_is_numeric(v json2.Any) bool {
	return v is i64 || v is int || v is f64 || v is f32 || v is u64 || v is u32 || v is i32
		|| v is i16 || v is u16 || v is i8 || v is u8
}

fn parse_opt_f32(m map[string]json2.Any, key string, fallback f32) !f32 {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if !json_is_numeric(v) {
		return error('${key} must be a finite number')
	}
	f := f32(v.f64())
	if math.is_nan(f64(f)) || math.is_inf(f64(f), 0) {
		return error('${key} must be finite')
	}
	return f
}

fn parse_opt_int(m map[string]json2.Any, key string, fallback int) !int {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if !json_is_numeric(v) {
		return error('${key} must be an integer')
	}
	return v.int()
}

fn parse_opt_bool(m map[string]json2.Any, key string, fallback bool) !bool {
	v := m[key] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if v !is bool {
		return error('${key} must be a boolean')
	}
	return v.bool()
}

fn parse_opt_quant_mode(m map[string]json2.Any, fallback string) !string {
	v := m['quant_mode'] or { return fallback }
	if v is json2.Null {
		return fallback
	}
	if v !is string {
		return error('quant_mode must be a string')
	}
	qm := v.str().trim_space().to_lower()
	if qm !in ['', 'exl3', 'fp8', 'svdquant'] {
		return error('unsupported quant_mode: ${v.str()}')
	}
	return qm
}

fn validate_adapter_rel_path(path string, kind string) ! {
	if path.len == 0 {
		return
	}
	if path.contains('\x00') || path.contains('\\') || path.starts_with('/') {
		return error('${kind} path must be a relative .safetensors filename (no leading slash, backslash, or NUL)')
	}
	if !path.to_lower().ends_with('.safetensors') {
		return error('${kind} path must end with .safetensors')
	}
	for seg in path.split('/') {
		if seg.len == 0 || seg == '.' || seg == '..' {
			return error('${kind} path contains invalid traversal segment')
		}
	}
}

fn parse_one_adapter_spec(item json2.Any, kind string) !diffusion.AdapterSpec {
	if item !is map[string]json2.Any {
		return error('each ${kind} entry must be an object')
	}
	m := item.as_map()
	name := if v := m['name'] { v.str().trim_space() } else { '' }
	path := if v := m['path'] { v.str().trim_space() } else { '' }
	if name.len == 0 && path.len == 0 {
		return error('${kind} entry requires non-empty name or path')
	}
	validate_adapter_rel_path(path, kind)!
	scale := parse_opt_f32(m, 'scale', f32(1.0))!
	if scale < 0.0 || scale > 4.0 {
		return error('${kind} scale must be finite in [0.0, 4.0]')
	}
	start_s := parse_opt_f32(m, 'start_step', f32(0.0))!
	end_s := parse_opt_f32(m, 'end_step', f32(1.0))!
	if start_s < 0.0 || end_s > 1.0 || start_s > end_s {
		return error('${kind} step range must satisfy 0.0 <= start_step <= end_step <= 1.0')
	}
	img_b64 := if v := m['image_b64'] {
		v.str()
	} else if v := m['image'] {
		v.str()
	} else {
		''
	}
	return diffusion.AdapterSpec{
		name:       name
		path:       path
		scale:      scale
		image_b64:  img_b64
		start_step: start_s
		end_step:   end_s
	}
}

fn parse_json_adapter_specs(any json2.Any, kind string, allow_single bool) ![]diffusion.AdapterSpec {
	if any is json2.Null {
		return []diffusion.AdapterSpec{}
	}
	if allow_single && any is map[string]json2.Any {
		return [parse_one_adapter_spec(any, kind)!]
	}
	if any !is []json2.Any {
		return error('${kind} must be a JSON array')
	}
	mut out := []diffusion.AdapterSpec{}
	for item in any.as_array() {
		out << parse_one_adapter_spec(item, kind)!
	}
	return out
}

fn parse_image_advanced_params(m map[string]json2.Any) !ImageAdvancedParams {
	defaults := get_image_runtime_options()
	guidance_mode := if v := m['guidance_mode'] {
		if v is json2.Null {
			defaults.guidance_mode
		} else {
			diffusion.parse_guidance_mode(v.str())!
		}
	} else {
		defaults.guidance_mode
	}
	cache_mode := if v := m['cache_mode'] {
		if v is json2.Null {
			defaults.cache_mode
		} else {
			diffusion.parse_step_cache_mode(v.str())!
		}
	} else {
		defaults.cache_mode
	}
	attn_backend := if v := m['attn_backend'] {
		if v is json2.Null {
			defaults.attn_backend
		} else {
			diffusion.parse_attention_backend(v.str())!
		}
	} else {
		defaults.attn_backend
	}
	rescale_phi := parse_opt_f32(m, 'rescale_phi', defaults.rescale_phi)!
	diffusion.validate_rescale_phi(rescale_phi)!
	zero_init_steps := parse_opt_int(m, 'zero_init_steps', 0)!
	apg_momentum := parse_opt_f32(m, 'apg_momentum', f32(0.0))!
	apg_norm_threshold := parse_opt_f32(m, 'apg_norm_threshold', f32(0.0))!
	apg_parallel_weight := parse_opt_f32(m, 'apg_parallel_weight', f32(1.0))!
	pag_scale := parse_opt_f32(m, 'pag_scale', f32(0.0))!
	nag_scale := parse_opt_f32(m, 'nag_scale', f32(1.0))!
	nag_tau := parse_opt_f32(m, 'nag_tau', f32(1.0))!
	nag_alpha := parse_opt_f32(m, 'nag_alpha', f32(1.0))!
	clip_skip := parse_opt_int(m, 'clip_skip', defaults.clip_skip)!
	if clip_skip < 0 || clip_skip > 12 {
		return error('clip_skip=${clip_skip} out of bounds [0, 12]')
	}
	enforce_zero_snr := parse_opt_bool(m, 'enforce_zero_snr', defaults.enforce_zero_snr)!
	edm_precond := parse_opt_bool(m, 'edm_precond', defaults.edm_precond)!
	cache_thresh := parse_opt_f32(m, 'cache_thresh', f32(0.0))!
	cache_order := parse_opt_int(m, 'cache_order', 0)!
	cache_interval := parse_opt_int(m, 'cache_interval', 0)!
	use_hadamard := parse_opt_bool(m, 'use_hadamard', defaults.use_hadamard)!
	quant_mode := parse_opt_quant_mode(m, defaults.quant_mode)!
	t2i := if v := m['t2i_adapters'] {
		parse_json_adapter_specs(v, 't2i_adapters', false)!
	} else {
		[]diffusion.AdapterSpec{}
	}
	ipa := if v := m['ip_adapters'] {
		parse_json_adapter_specs(v, 'ip_adapters', false)!
	} else {
		[]diffusion.AdapterSpec{}
	}
	clora := if v := m['control_lora'] {
		parse_json_adapter_specs(v, 'control_lora', true)!
	} else {
		[]diffusion.AdapterSpec{}
	}
	return ImageAdvancedParams{
		t2i_adapters:        t2i
		ip_adapters:         ipa
		control_lora:        clora
		guidance_mode:       guidance_mode
		rescale_phi:         rescale_phi
		zero_init_steps:     zero_init_steps
		apg_momentum:        apg_momentum
		apg_norm_threshold:  apg_norm_threshold
		apg_parallel_weight: apg_parallel_weight
		pag_scale:           pag_scale
		nag_scale:           nag_scale
		nag_tau:             nag_tau
		nag_alpha:           nag_alpha
		clip_skip:           clip_skip
		enforce_zero_snr:    enforce_zero_snr
		edm_precond:         edm_precond
		cache_mode:          cache_mode
		cache_thresh:        cache_thresh
		cache_order:         cache_order
		cache_interval:      cache_interval
		attn_backend:        attn_backend
		use_hadamard:        use_hadamard
		quant_mode:          quant_mode
	}
}

fn format_image_options_json(o ImageRuntimeOptions) string {
	return '{"clip_skip":${o.clip_skip},"sampler":${jstr(o.sampler.str())},"attn_backend":${jstr(o.attn_backend.str())},"guidance_mode":${jstr(o.guidance_mode.str())},"cache_mode":${jstr(o.cache_mode.str())},"rescale_phi":${o.rescale_phi:.4f},"enforce_zero_snr":${o.enforce_zero_snr},"edm_precond":${o.edm_precond},"use_hadamard":${o.use_hadamard},"quant_mode":${jstr(o.quant_mode)},"stateless":true}'
}

struct ImageHealthSnapshot {
	enabled                   bool
	ready                     bool
	audio_ready               bool
	active_model              string
	active_arch               string
	models_count              int
	loras_count               int
	embeddings_count          int
	controlnets_count         int
	resident_bytes            u64
	budget_bytes              u64
	lora_resident_bytes       u64
	controlnet_resident_bytes u64
	reuse_count               u64
	generations_total         u64
	edits_total               u64
	preprocesses_total        u64
	errors_total              u64
}

fn update_image_health_snapshot_locked(st &ImageServerState) {
	mut snap := ImageHealthSnapshot{}
	if st.enabled && st.engine != unsafe { nil } {
		s := st.engine.health_summary()
		snap = ImageHealthSnapshot{
			enabled:                   true
			ready:                     s.ready
			audio_ready:               s.audio_ready
			active_model:              s.active_model
			active_arch:               s.active_arch
			models_count:              s.models_count
			loras_count:               s.loras_count
			embeddings_count:          s.embeddings_count
			controlnets_count:         s.controlnets_count
			resident_bytes:            s.resident_bytes
			budget_bytes:              s.budget_bytes
			lora_resident_bytes:       s.lora_resident_bytes
			controlnet_resident_bytes: s.controlnet_resident_bytes
			reuse_count:               s.reuse_count
			generations_total:         s.generations_total
			edits_total:               s.edits_total
			preprocesses_total:        s.preprocesses_total
			errors_total:              s.errors_total
		}
	}
	mut sst := unsafe { st }
	sst.health_mu.@lock()
	sst.health_snap = snap
	sst.health_mu.unlock()
}

fn read_image_health_snapshot() ImageHealthSnapshot {
	mut st := unsafe { global_image_state }
	st.health_mu.@lock()
	snap := st.health_snap
	st.health_mu.unlock()
	return snap
}

fn image_err_resp(status http.Status, msg string, code string) http.Response {
	mut resp := err_resp(status, msg, code)
	resp.header.set(.cache_control, 'no-store')
	resp.header.set_custom('X-Image-Stateless', 'true') or {}
	return resp
}

fn format_sdapi_sanitized_params_json(r diffusion.ImageGenRequest, is_img2img bool, strength f32, has_mask bool) string {
	base := '"width":${r.width},"height":${r.height},"steps":${r.steps},"cfg_scale":${r.cfg_scale:.4f},"sampler":${jstr(r.sampler.str())},"scheduler":${jstr(r.scheduler.str())},"seed":${r.seed},"batch_size":${r.n},"stateless":true'
	if is_img2img {
		return '{${base},"denoising_strength":${strength:.4f},"has_mask":${has_mask}}'
	}
	return '{${base}}'
}

fn (mut h Handler) handle_sdapi_options(req http.Request) http.Response {
	if req.method == .get {
		return image_json_resp(.ok, format_image_options_json(get_image_runtime_options()))
	}
	if req.method != .post {
		return image_err_resp(.method_not_allowed, 'GET or POST required on /sdapi/v1/options', 'method_not_allowed')
	}
	m := decode_json_object(req.data) or {
		return image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
	}
	mut ex := unsafe { global_image_ext }
	ex.mu.@lock()
	cur := ex.opts
	ex.mu.unlock()

	clip_skip := parse_opt_int(m, 'clip_skip', cur.clip_skip) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	if clip_skip < 0 || clip_skip > 12 {
		return image_err_resp(.bad_request, 'clip_skip=${clip_skip} out of bounds [0, 12]', 'invalid_option')
	}
	sampler := if v := m['sampler'] {
		diffusion.parse_sampler_kind(v.str()) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_option')
		}
	} else {
		cur.sampler
	}
	attn_backend := if v := m['attn_backend'] {
		diffusion.parse_attention_backend(v.str()) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_option')
		}
	} else {
		cur.attn_backend
	}
	guidance_mode := if v := m['guidance_mode'] {
		diffusion.parse_guidance_mode(v.str()) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_option')
		}
	} else {
		cur.guidance_mode
	}
	cache_mode := if v := m['cache_mode'] {
		diffusion.parse_step_cache_mode(v.str()) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_option')
		}
	} else {
		cur.cache_mode
	}
	rescale_phi := parse_opt_f32(m, 'rescale_phi', cur.rescale_phi) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	diffusion.validate_rescale_phi(rescale_phi) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	enforce_zero_snr := parse_opt_bool(m, 'enforce_zero_snr', cur.enforce_zero_snr) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	edm_precond := parse_opt_bool(m, 'edm_precond', cur.edm_precond) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	use_hadamard := parse_opt_bool(m, 'use_hadamard', cur.use_hadamard) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	quant_mode := parse_opt_quant_mode(m, cur.quant_mode) or {
		return image_err_resp(.bad_request, err.msg(), 'invalid_option')
	}
	if 'generation_timeout_ms' in m {
		to_ms := parse_opt_int(m, 'generation_timeout_ms', int(get_image_gen_timeout_ms())) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_option')
		}
		set_image_gen_timeout_ms(i64(to_ms)) or {
			return image_err_resp(.bad_request, err.msg(), 'invalid_option')
		}
	}

	next := ImageRuntimeOptions{
		clip_skip:        clip_skip
		sampler:          sampler
		attn_backend:     attn_backend
		guidance_mode:    guidance_mode
		cache_mode:       cache_mode
		rescale_phi:      rescale_phi
		enforce_zero_snr: enforce_zero_snr
		edm_precond:      edm_precond
		use_hadamard:     use_hadamard
		quant_mode:       quant_mode
	}
	ex.mu.@lock()
	ex.opts = next
	ex.mu.unlock()
	return image_json_resp(.ok, format_image_options_json(next))
}

fn (mut h Handler) handle_sdapi_progress(req http.Request) http.Response {
	if req.method != .get {
		return image_err_resp(.method_not_allowed, 'GET required on /sdapi/v1/progress', 'method_not_allowed')
	}
	snap := get_image_gen_progress()
	// Strip live current_image preview for non-admin callers when scoped auth is configured.
	mut allow_preview := true
	if h.scoped_auth.is_configured() {
		raw_key := extract_presented_api_key(req)
		allow_preview = h.scoped_auth.authorize(raw_key, .admin)
	}
	prev_b64 := if allow_preview { get_image_preview_b64() } else { '' }
	prev_field := if prev_b64.len > 0 { ',"current_image":${jstr(prev_b64)}' } else { '' }
	return image_json_resp(.ok, '{"active":${snap.active},"progress":${snap.progress:.4f},"step":${snap.step},"total_steps":${snap.total_steps},"eta_relative":${snap.eta_relative:.3f},"interrupted":${snap.interrupted}${prev_field},"stateless":true}')
}

fn (mut h Handler) handle_sdapi_interrupt(req http.Request) http.Response {
	if req.method != .post {
		return image_err_resp(.method_not_allowed, 'POST required on /sdapi/v1/interrupt', 'method_not_allowed')
	}
	if req.data.trim_space().len > 0 {
		_ = decode_json_object(req.data) or {
			return image_err_resp(.bad_request, 'Invalid JSON body', 'invalid_json')
		}
	}
	request_image_gen_interrupt()
	return image_json_resp(.ok, '{"ok":true,"interrupted":true,"stateless":true}')
}

fn list_extra_dir_files(dir string, category string) []string {
	if dir.trim_space().len == 0 || !os.is_dir(dir) {
		return []string{}
	}
	entries := os.ls(dir) or { return []string{} }
	mut sorted := entries.clone()
	sorted.sort()
	mut rows := []string{}
	for name in sorted {
		if name.starts_with('.') {
			continue
		}
		if !has_allowed_asset_ext(name) {
			continue
		}
		full := os.join_path(dir, name)
		if !media.path_is_inside_allowed_roots(dir, full) {
			continue
		}
		if !os.is_file(full) {
			continue
		}
		stem := name.all_before_last('.')
		sz := os.file_size(full)
		rows << '{"name":${jstr(stem)},"filename":${jstr(name)},"type":${jstr(category)},"size_bytes":${sz}}'
	}
	return rows
}

fn (mut h Handler) handle_sdapi_extra_networks(req http.Request) http.Response {
	if req.method != .get {
		return image_err_resp(.method_not_allowed, 'GET required on /sdapi/v1/extra-networks', 'method_not_allowed')
	}
	snap := read_image_catalog_snapshot()
	lora_dir := snap.lora_dir
	emb_dir := snap.embeddings_dir
	cn_dir := snap.controlnet_dir
	mut lora_rows := snap.sdapi_lora_rows.clone()
	mut emb_rows := snap.sdapi_emb_rows.clone()
	mut cn_rows := snap.sdapi_cn_rows.clone()
	if lora_rows.len == 0 {
		lora_rows = list_extra_dir_files(lora_dir, 'lora')
	}
	if emb_rows.len == 0 {
		emb_rows = list_extra_dir_files(emb_dir, 'embedding')
	}
	if cn_rows.len == 0 {
		cn_rows = list_extra_dir_files(cn_dir, 'controlnet')
	}
	return image_json_resp(.ok, '{"loras":[${lora_rows.join(',')}],"embeddings":[${emb_rows.join(',')}],"controlnets":[${cn_rows.join(',')}],"adapters":[${cn_rows.join(',')}],"stateless":true}')
}

// parse_preprocess_thresholds resolves low_threshold/high_threshold (0-255 or 0-1)
// and/or low_thresh/high_thresh (0-1) for POST /v1/image/preprocess without
// double-scaling. Scales both values together by 1/255 when either exceeds 1.0.
fn parse_preprocess_thresholds(m map[string]json2.Any) !(f32, f32) {
	mut raw_low := f32(0.1)
	if 'low_threshold' in m {
		raw_low = parse_opt_f32(m, 'low_threshold', f32(0.1))!
	} else if 'low_thresh' in m {
		raw_low = parse_opt_f32(m, 'low_thresh', f32(0.1))!
	}
	mut raw_high := f32(0.25)
	if 'high_threshold' in m {
		raw_high = parse_opt_f32(m, 'high_threshold', f32(0.25))!
	} else if 'high_thresh' in m {
		raw_high = parse_opt_f32(m, 'high_thresh', f32(0.25))!
	}
	mut low := raw_low
	mut high := raw_high
	if (raw_low > 1.0 && raw_low <= 255.0) || (raw_high > 1.0 && raw_high <= 255.0) {
		low = raw_low / f32(255.0)
		high = raw_high / f32(255.0)
	}
	if math.is_nan(f64(low)) || math.is_inf(f64(low), 0) || math.is_nan(f64(high))
		|| math.is_inf(f64(high), 0) {
		return error('preprocess thresholds must be finite')
	}
	if low < 0.0 || high > 1.0 || low > high {
		return error('preprocess thresholds must satisfy 0.0 <= low_threshold <= high_threshold <= 1.0')
	}
	return low, high
}

fn parse_json_controlnet_units(any json2.Any) ![]diffusion.ControlNetUnit {
	if any !is []json2.Any {
		return error('controlnets must be a JSON array')
	}
	mut out := []diffusion.ControlNetUnit{}
	for item in any.as_array() {
		if item !is map[string]json2.Any {
			return error('each controlnet entry must be an object')
		}
		m := item.as_map()
		enabled := parse_opt_bool(m, 'enabled', true)!
		model := if v := m['model'] {
			v.str()
		} else if !enabled {
			''
		} else {
			return error('controlnet entry missing model')
		}
		img_b64 := if v := m['image_b64'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := m['image'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := m['input_image'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}
		pre_str := if v := m['preprocessor'] {
			if v is json2.Null { 'none' } else { v.str() }
		} else if v := m['module'] {
			if v is json2.Null { 'none' } else { v.str() }
		} else {
			'none'
		}
		pre := diffusion.parse_preprocessor_kind(pre_str)!
		mode_str := if v := m['control_mode'] {
			if v is json2.Null { 'balanced' } else { v.str() }
		} else {
			'balanced'
		}
		cmode := diffusion.parse_control_mode(mode_str)!
		rmode_str := if v := m['resize_mode'] {
			if v is json2.Null { 'crop' } else { v.str() }
		} else {
			'crop'
		}
		rmode := diffusion.parse_control_resize_mode(rmode_str)!
		curve_str := if v := m['timestep_curve'] {
			if v is json2.Null { '' } else { v.str() }
		} else { '' }
		tcurve := diffusion.parse_control_timestep_curve(curve_str)!
		union_mode := (if v := m['union_mode'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := m['control_type'] {
			if v is json2.Null { '' } else { v.str() }
		} else {
			''
		}).trim_space().to_lower()
		def_w, def_gs, def_ge := if union_mode.len > 0 {
			diffusion.default_union_cn_preset(union_mode)
		} else {
			f32(1.0), f32(0.0), f32(1.0)
		}
		pre_low := parse_opt_f32(m, 'preprocessor_low', f32(0.0))!
		pre_high := parse_opt_f32(m, 'preprocessor_high', f32(0.0))!
		low_t := parse_opt_f32(m, 'low_thresh', f32(0.1))!
		high_t := parse_opt_f32(m, 'high_thresh', f32(0.25))!
		cn_weight := parse_opt_f32(m, 'weight', def_w)!
		if cn_weight < 0.0 || cn_weight > 4.0 {
			return error('controlnet weight must be finite in [0.0, 4.0]')
		}
		cn_start := parse_opt_f32(m, 'guidance_start', def_gs)!
		cn_end := parse_opt_f32(m, 'guidance_end', def_ge)!
		if cn_start < 0.0 || cn_end > 1.0 || cn_start > cn_end {
			return error('controlnet guidance range must satisfy 0.0 <= guidance_start <= guidance_end <= 1.0')
		}
		cn_thr := parse_opt_int(m, 'threshold', 128)!
		if cn_thr < 0 || cn_thr > 255 {
			return error('controlnet threshold must be in [0, 255]')
		}
		cn_dilate := parse_opt_int(m, 'dilate_radius', 1)!
		if cn_dilate < 0 || cn_dilate > 32 {
			return error('controlnet dilate_radius must be in [0, 32]')
		}
		cn_blur := parse_opt_int(m, 'blur_radius', 2)!
		if cn_blur < 0 || cn_blur > 64 {
			return error('controlnet blur_radius must be in [0, 64]')
		}
		if math.is_nan(f64(low_t)) || math.is_inf(f64(low_t), 0) || low_t < 0.0 || low_t > 1.0
			|| math.is_nan(f64(high_t)) || math.is_inf(f64(high_t), 0) || high_t < 0.0 || high_t > 1.0
			|| low_t > high_t {
			return error('controlnet low_thresh/high_thresh must be finite with 0.0 <= low_thresh <= high_thresh <= 1.0')
		}
		if math.is_nan(f64(pre_low)) || math.is_inf(f64(pre_low), 0) || pre_low < 0.0 || pre_low > 255.0
			|| math.is_nan(f64(pre_high)) || math.is_inf(f64(pre_high), 0) || pre_high < 0.0 || pre_high > 255.0
			|| pre_low > pre_high {
			return error('controlnet preprocessor_low/preprocessor_high must be finite in [0.0, 255.0]')
		}
		out << diffusion.ControlNetUnit{
			model:             model
			image_b64:         img_b64
			enabled:           enabled
			preprocessor:      pre
			weight:            cn_weight
			guidance_start:    cn_start
			guidance_end:      cn_end
			control_mode:      cmode
			union_mode:        union_mode
			resize_mode:       rmode
			threshold:         u8(cn_thr)
			invert:            parse_opt_bool(m, 'invert', false)!
			dilate_radius:     cn_dilate
			low_thresh:        low_t
			high_thresh:       high_t
			blur_radius:       cn_blur
			preprocessor_low:  pre_low
			preprocessor_high: pre_high
			pixel_perfect:     parse_opt_bool(m, 'pixel_perfect', false)!
			timestep_curve:    tcurve
		}
	}
	return out
}

struct ParsedEditOptions {
	strength                 f32
	mask_feather             int
	mask_expand              int
	invert_mask              bool
	inpaint_fill             diffusion.InpaintFillMode
	inpaint_full_res         bool
	inpaint_full_res_padding int
}

fn parse_strict_inpaint_fill(raw string) !diffusion.InpaintFillMode {
	s := raw.trim_space().to_lower()
	if s !in ['', 'original', 'fill_blur', 'fill', 'blur', 'latent_noise', 'noise'] {
		return error('invalid inpaint_fill: ${raw} (expected original, fill_blur, or latent_noise)')
	}
	return diffusion.parse_inpaint_fill_mode(raw)
}

fn validate_edit_option_bounds(opts ParsedEditOptions) !ParsedEditOptions {
	if math.is_nan(f64(opts.strength)) || math.is_inf(f64(opts.strength), 0)
		|| opts.strength <= 0.0 || opts.strength > 1.0 {
		return error('strength must be finite in (0.0, 1.0], got ${opts.strength}')
	}
	if opts.mask_feather < 0 || opts.mask_feather > 64 {
		return error('mask_feather=${opts.mask_feather} out of bounds [0, 64]')
	}
	if opts.mask_expand < -64 || opts.mask_expand > 64 {
		return error('mask_expand=${opts.mask_expand} out of bounds [-64, 64]')
	}
	if opts.inpaint_full_res_padding < 0 || opts.inpaint_full_res_padding > 256 {
		return error('inpaint_full_res_padding=${opts.inpaint_full_res_padding} out of bounds [0, 256]')
	}
	return opts
}

fn parse_json_edit_options(m map[string]json2.Any, has_mask bool, is_sdapi bool) !ParsedEditOptions {
	preset_opt := if v := m['task_mode'] {
		if v is json2.Null { ?diffusion.TaskModePreset(none) } else { diffusion.resolve_task_mode_preset(v.str()) }
	} else { ?diffusion.TaskModePreset(none) }
	default_strength := if p := preset_opt { p.strength } else if has_mask { f32(0.85) } else { f32(0.75) }
	strength := if is_sdapi {
		parse_opt_f32(m, 'denoising_strength', default_strength)!
	} else {
		parse_opt_f32(m, 'strength', default_strength)!
	}
	def_feather := if p := preset_opt { p.paste_feather_px } else { 4 }
	feather := if is_sdapi {
		if 'mask_blur' in m { parse_opt_int(m, 'mask_blur', def_feather)! } else { parse_opt_int(m, 'mask_feather', def_feather)! }
	} else {
		parse_opt_int(m, 'mask_feather', def_feather)!
	}
	expand := parse_opt_int(m, 'mask_expand', if p := preset_opt { p.dilation_px } else { 0 })!
	invert := if is_sdapi {
		if v := m['inpainting_mask_invert'] {
			if v is bool { v.bool() } else { v.int() != 0 }
		} else {
			parse_opt_bool(m, 'invert_mask', false)!
		}
	} else {
		parse_opt_bool(m, 'invert_mask', false)!
	}
	fill_raw := if is_sdapi {
		if v := m['inpainting_fill'] {
			if v is json2.Null {
				'original'
			} else if json_is_numeric(v) {
				match v.int() {
					0 { 'fill_blur' }
					2 { 'latent_noise' }
					else { 'original' }
				}
			} else {
				v.str()
			}
		} else if v := m['inpaint_fill'] {
			if v is json2.Null { 'original' } else { v.str() }
		} else {
			'original'
		}
	} else if v := m['inpaint_fill'] {
		if v is json2.Null { 'original' } else { v.str() }
	} else {
		'original'
	}
	fill := if 'inpaint_fill' !in m && 'inpainting_fill' !in m {
		if p := preset_opt { p.inpaint_fill } else { parse_strict_inpaint_fill(fill_raw)! }
	} else {
		parse_strict_inpaint_fill(fill_raw)!
	}
	full_res := parse_opt_bool(m, 'inpaint_full_res', if p := preset_opt { p.full_res } else { false })!
	full_res_pad := parse_opt_int(m, 'inpaint_full_res_padding', if p := preset_opt { p.expand_px } else { 32 })!
	return validate_edit_option_bounds(ParsedEditOptions{
		strength:                 strength
		mask_feather:             feather
		mask_expand:              expand
		invert_mask:              invert
		inpaint_fill:             fill
		inpaint_full_res:         full_res
		inpaint_full_res_padding: full_res_pad
	})
}

fn parse_multipart_edit_options(fields map[string]string, has_mask bool) !ParsedEditOptions {
	default_strength := if has_mask { f32(0.85) } else { f32(0.75) }
	strength := if s := fields['strength'] {
		if s.len > 0 { f32(s.f64()) } else { default_strength }
	} else {
		default_strength
	}
	feather := if s := fields['mask_feather'] {
		if s.len > 0 { s.int() } else { 4 }
	} else {
		4
	}
	expand := if s := fields['mask_expand'] {
		if s.len > 0 { s.int() } else { 0 }
	} else {
		0
	}
	inv_s := (fields['invert_mask'] or { '' }).to_lower()
	invert := inv_s == 'true' || inv_s == '1'
	fill := parse_strict_inpaint_fill(fields['inpaint_fill'] or { 'original' })!
	fr_s := (fields['inpaint_full_res'] or { '' }).to_lower()
	full_res := fr_s == 'true' || fr_s == '1'
	full_res_pad := if s := fields['inpaint_full_res_padding'] {
		if s.len > 0 { s.int() } else { 32 }
	} else {
		32
	}
	return validate_edit_option_bounds(ParsedEditOptions{
		strength:                 strength
		mask_feather:             feather
		mask_expand:              expand
		invert_mask:              invert
		inpaint_fill:             fill
		inpaint_full_res:         full_res
		inpaint_full_res_padding: full_res_pad
	})
}

// parse_preprocess_threshold_u8 resolves optional threshold in [0,1] or [0,255]
// for POST /v1/image/preprocess (default 128).
fn parse_preprocess_threshold_u8(m map[string]json2.Any) !u8 {
	raw := parse_opt_f32(m, 'threshold', f32(128.0))!
	if math.is_nan(f64(raw)) || math.is_inf(f64(raw), 0) || raw < 0.0 || raw > 255.0 {
		return error('threshold must be finite in [0, 255] or [0, 1], got ${raw}')
	}
	if raw > 0.0 && raw <= 1.0 {
		scaled := int(math.round(f64(raw) * 255.0))
		return u8(if scaled > 255 { 255 } else { scaled })
	}
	return u8(int(math.round(f64(raw))))
}

// bind_top_level_control_images populates empty image_b64 fields on enabled
// ControlNet units from top-level control_images_b64[i] or control_image_b64,
// while strictly preserving any per-unit image_b64 supplied directly.
fn bind_top_level_control_images(units []diffusion.ControlNetUnit, m map[string]json2.Any) []diffusion.ControlNetUnit {
	if units.len == 0 {
		return units
	}
	mut top_single := ''
	if v := m['control_image_b64'] {
		if v !is json2.Null {
			top_single = v.str()
		}
	} else if v := m['control_image'] {
		if v !is json2.Null {
			top_single = v.str()
		}
	}
	mut top_list := []string{}
	if v := m['control_images_b64'] {
		if v is []json2.Any {
			for item in v.as_array() {
				if item is json2.Null {
					top_list << ''
				} else {
					top_list << item.str()
				}
			}
		}
	}
	if top_single.len == 0 && top_list.len == 0 {
		return units
	}
	mut out := []diffusion.ControlNetUnit{cap: units.len}
	for i, u in units {
		if !u.enabled || u.image_b64.trim_space().len > 0 {
			out << u
			continue
		}
		fallback := if i < top_list.len && top_list[i].trim_space().len > 0 {
			top_list[i]
		} else {
			top_single
		}
		if fallback.trim_space().len > 0 {
			out << diffusion.ControlNetUnit{
				...u
				image_b64: fallback
			}
		} else {
			out << u
		}
	}
	return out
}

fn parse_json_controlnet_units_with_top_level(any json2.Any, root map[string]json2.Any) ![]diffusion.ControlNetUnit {
	units := parse_json_controlnet_units(any)!
	return bind_top_level_control_images(units, root)
}

fn parse_a1111_controlnets(m map[string]json2.Any) ![]diffusion.ControlNetUnit {
	mut out := []diffusion.ControlNetUnit{}
	aos := m['alwayson_scripts'] or { return out }
	if aos !is map[string]json2.Any {
		return out
	}
	cn_obj := aos.as_map()['controlnet'] or { return out }
	if cn_obj !is map[string]json2.Any {
		return out
	}
	args_any := cn_obj.as_map()['args'] or { return out }
	if args_any !is []json2.Any {
		return out
	}
	for item in args_any.as_array() {
		if item !is map[string]json2.Any {
			continue
		}
		am := item.as_map()
		if en := am['enabled'] {
			if en !is bool { return error('controlnet enabled must be a boolean') }
			if !en.bool() { continue }
		}
		img_b64 := if v := am['input_image'] { v.str() } else if v := am['image'] { v.str() } else { '' }
		if img_b64.len == 0 { continue }
		pre_str := if v := am['module'] { v.str() } else { 'none' }
		pre := diffusion.parse_preprocessor_kind(pre_str)!
		model_name := if v := am['model'] { v.str() } else { 'default' }
		mode_str := if v := am['control_mode'] { v.str() } else { 'balanced' }
		cmode := diffusion.parse_control_mode(mode_str)!
		union_mode := (if v := am['union_mode'] {
			if v is json2.Null { '' } else { v.str() }
		} else if v := am['control_type'] {
			if v is json2.Null { '' } else { v.str() }
		} else { '' }).trim_space().to_lower()
		def_w, def_gs, def_ge := if union_mode.len > 0 { diffusion.default_union_cn_preset(union_mode) } else { f32(1.0), f32(0.0), f32(1.0) }
		cn_w := parse_opt_f32(am, 'weight', def_w)!
		if cn_w < 0.0 || cn_w > 4.0 { return error('controlnet weight must be finite in [0.0, 4.0]') }
		cn_gs := parse_opt_f32(am, 'guidance_start', def_gs)!
		cn_ge := parse_opt_f32(am, 'guidance_end', def_ge)!
		if cn_gs < 0.0 || cn_ge > 1.0 || cn_gs > cn_ge { return error('controlnet guidance range must satisfy 0.0 <= guidance_start <= guidance_end <= 1.0') }
		out << diffusion.ControlNetUnit{
			model:          model_name
			image_b64:      img_b64
			preprocessor:   pre
			weight:         cn_w
			guidance_start: cn_gs
			guidance_end:   cn_ge
			control_mode:   cmode
			union_mode:     union_mode
			low_thresh:     if v := am['threshold_a'] {
				t := f32(v.f64())
				if t > 1.0 { t / 255.0 } else { t }
			} else {
				f32(0.1)
			}
			high_thresh:    if v := am['threshold_b'] {
				t := f32(v.f64())
				if t > 1.0 { t / 255.0 } else { t }
			} else {
				f32(0.25)
			}
		}
	}
	return out
}
