module diffusion

import cuda
import media
import os

const preproc_depth_v2_small_filename = 'depth_anything_v2_small.safetensors'
const preproc_openpose_body18_filename = 'openpose_body18.safetensors'
const preproc_segformer_b0_filename = 'segformer_b0_ade20k.safetensors'
const preproc_depth_max_side = 392

struct NeuralPreprocCache {
mut:
	loaded         bool
	path           string
	depth_model    &DepthModelWeights = unsafe { nil }
	openpose_path  string
	openpose_model &CmuOpenPoseWeights = unsafe { nil }
	seg_path       string
	seg_model      &SegFormerB0Weights = unsafe { nil }
}

fn (e &DiffusionEngine) resolve_preproc_dir() string {
	env_dir := os.getenv('ES_PREPROC_DIR').trim_space()
	if env_dir.len > 0 {
		return env_dir
	}
	cn_dir := e.cfg.controlnet_dir.trim_space().trim_right('/')
	if cn_dir.len > 0 {
		return os.join_path(os.dir(cn_dir), 'preprocessors')
	}
	return ''
}

fn (e &DiffusionEngine) resolve_preproc_model_path(filename string) !string {
	dir := e.resolve_preproc_dir()
	if dir.len == 0 || !os.is_dir(dir) {
		return error('preproc_runtime: preprocessor directory unavailable')
	}
	cand := os.join_path(dir, filename)
	if !media.path_is_inside_allowed_roots(dir, cand) {
		return error('preproc_runtime: model path escapes preprocessor directory: ${cand}')
	}
	if !os.is_file(cand) {
		return error('preproc_runtime: missing model file: ${cand}')
	}
	return cand
}

fn (e &DiffusionEngine) resolve_depth_model_path() !string {
	return e.resolve_preproc_model_path(preproc_depth_v2_small_filename)
}

fn validate_depth_model_header(path string) ! {
	hdr := read_safetensors_header(path)!
	if 'backbone.patch_embed.weight' !in hdr.tensors || 'head.conv3.weight' !in hdr.tensors {
		return error('preproc_runtime: invalid depth model header in ${path}')
	}
}

// ready_neural_preprocessors returns neural preprocessor names whose backing
// safetensors weights exist inside the confined preprocessor directory and pass
// header validation. Returns an empty slice when missing or invalid (fail-closed).
pub fn (e &DiffusionEngine) ready_neural_preprocessors() []string {
	mut ready := []string{}
	if path := e.resolve_depth_model_path() {
		if _ := validate_depth_model_header(path) {
			ready << 'depth'
			ready << 'normal'
		}
	}
	if path := e.resolve_preproc_model_path(preproc_openpose_body18_filename) {
		if _ := validate_openpose_model_header(path) {
			ready << 'openpose'
		}
	}
	if path := e.resolve_preproc_model_path(preproc_segformer_b0_filename) {
		if _ := validate_segformer_model_header(path) {
			ready << 'seg'
		}
	}
	return ready
}

fn (mut e DiffusionEngine) clear_neural_preproc_cache() {
	if e.neural_preproc == unsafe { nil } {
		return
	}
	e.neural_preproc.loaded = false
	e.neural_preproc.path = ''
	e.neural_preproc.depth_model = unsafe { nil }
	e.neural_preproc.openpose_path = ''
	e.neural_preproc.openpose_model = unsafe { nil }
	e.neural_preproc.seg_path = ''
	e.neural_preproc.seg_model = unsafe { nil }
	e.neural_preproc = unsafe { nil }
}

fn (mut e DiffusionEngine) ensure_depth_model_loaded(path string) !&DepthModelWeights {
	if e.neural_preproc == unsafe { nil } {
		e.neural_preproc = &NeuralPreprocCache{}
	}
	if !e.neural_preproc.loaded || e.neural_preproc.path != path
		|| e.neural_preproc.depth_model == unsafe { nil } {
		dcfg := depth_anything_v2_small_config()
		model := load_depth_weights(path, &dcfg)!
		e.neural_preproc.depth_model = &model
		e.neural_preproc.path = path
		e.neural_preproc.loaded = true
	}
	return e.neural_preproc.depth_model
}

fn (mut e DiffusionEngine) ensure_openpose_model_loaded(path string) !&CmuOpenPoseWeights {
	if e.neural_preproc == unsafe { nil } {
		e.neural_preproc = &NeuralPreprocCache{}
	}
	if e.neural_preproc.openpose_path != path || e.neural_preproc.openpose_model == unsafe { nil } {
		model := load_cmu_openpose_weights(path)!
		e.neural_preproc.openpose_model = &model
		e.neural_preproc.openpose_path = path
	}
	return e.neural_preproc.openpose_model
}

fn (mut e DiffusionEngine) ensure_seg_model_loaded(path string) !&SegFormerB0Weights {
	if e.neural_preproc == unsafe { nil } {
		e.neural_preproc = &NeuralPreprocCache{}
	}
	if e.neural_preproc.seg_path != path || e.neural_preproc.seg_model == unsafe { nil } {
		model := load_segformer_b0_weights(path)!
		e.neural_preproc.seg_model = &model
		e.neural_preproc.seg_path = path
	}
	return e.neural_preproc.seg_model
}

fn (mut e DiffusionEngine) try_run_neural_preproc(kind PreprocessorKind, rgb []u8, h int, w int, params &PreprocParams) !(bool, []u8) {
	pn_check_cancelled(e.cancel_check, 'try_run_neural_preproc')!
	cancel_opt := PreprocCancelOpt{
		cancel_check: e.cancel_check
	}
	match kind {
		.depth, .normal {
			path := e.resolve_depth_model_path() or { return false, []u8{} }
			validate_depth_model_header(path) or { return false, []u8{} }
			model := e.ensure_depth_model_loaded(path)!
			depth_rgb, depth_hw := depth_preprocess_rgb_resized(model, rgb, h, w,
				preproc_depth_max_side, params.invert, cancel_opt)!
			if kind == .depth {
				return true, depth_rgb
			}
			strength := if params.normal_strength > 0.0 {
				params.normal_strength
			} else {
				f32(2.0)
			}
			op := if params.normal_sobel { NormalOperator.sobel } else { NormalOperator.scharr }
			return true, depth_to_normal_rgb(depth_hw, h, w, strength, op)!
		}
		.openpose {
			path := e.resolve_preproc_model_path(preproc_openpose_body18_filename) or {
				return false, []u8{}
			}
			validate_openpose_model_header(path) or { return false, []u8{} }
			model := e.ensure_openpose_model_loaded(path)!
			return true, cmu_openpose_preprocess_rgb(model, rgb, h, w, cancel_opt)!
		}
		.seg {
			path := e.resolve_preproc_model_path(preproc_segformer_b0_filename) or {
				return false, []u8{}
			}
			validate_segformer_model_header(path) or { return false, []u8{} }
			model := e.ensure_seg_model_loaded(path)!
			return true, segformer_b0_preprocess_rgb(model, rgb, h, w, cancel_opt)!
		}
		else {
			return false, []u8{}
		}
	}
}

fn (mut e DiffusionEngine) run_preproc_rgb(kind PreprocessorKind, rgb []u8, h int, w int, params &PreprocParams) ![]u8 {
	ran, neural_rgb := e.try_run_neural_preproc(kind, rgb, h, w, params)!
	if ran {
		return neural_rgb
	}
	return gpu_preprocess_control(kind, rgb, h, w, params, cuda.Stream(unsafe { nil }))
}
