module preproc

import cuda
import media
import os
import diffusion.core

pub const preproc_depth_v2_small_filename = 'depth_anything_v2_small.safetensors'
pub const preproc_openpose_body18_filename = 'openpose_body18.safetensors'
pub const preproc_segformer_b0_filename = 'segformer_b0_ade20k.safetensors'
const preproc_depth_max_side = 392

pub struct NeuralPreprocCache {
pub mut:
	loaded         bool
	path           string
	depth_model    &DepthModelWeights = unsafe { nil }
	openpose_path  string
	openpose_model &CmuOpenPoseWeights = unsafe { nil }
	seg_path       string
	seg_model      &SegFormerB0Weights = unsafe { nil }
}

pub fn (c &NeuralPreprocCache) resolve_preproc_dir(controlnet_dir string) string {
	_ = c
	env_dir := os.getenv('ES_PREPROC_DIR').trim_space()
	if env_dir.len > 0 {
		return env_dir
	}
	cn_dir := controlnet_dir.trim_space().trim_right('/')
	if cn_dir.len > 0 {
		return os.join_path(os.dir(cn_dir), 'preprocessors')
	}
	return ''
}

pub fn (c &NeuralPreprocCache) resolve_preproc_model_path(controlnet_dir string, filename string) !string {
	dir := c.resolve_preproc_dir(controlnet_dir)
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

pub fn (c &NeuralPreprocCache) resolve_depth_model_path(controlnet_dir string) !string {
	return c.resolve_preproc_model_path(controlnet_dir, preproc_depth_v2_small_filename)
}

fn validate_depth_model_header(path string) ! {
	hdr := core.read_safetensors_header(path)!
	if 'backbone.patch_embed.weight' !in hdr.tensors || 'head.conv3.weight' !in hdr.tensors {
		return error('preproc_runtime: invalid depth model header in ${path}')
	}
}

// ready_neural_preprocessors returns neural preprocessor names whose backing
// safetensors weights exist inside the confined preprocessor directory and pass
// header validation. Returns an empty slice when missing or invalid (fail-closed).
pub fn (c &NeuralPreprocCache) ready_neural_preprocessors(controlnet_dir string) []string {
	mut ready := []string{}
	if path := c.resolve_depth_model_path(controlnet_dir) {
		if _ := validate_depth_model_header(path) {
			ready << 'depth'
			ready << 'normal'
		}
	}
	if path := c.resolve_preproc_model_path(controlnet_dir, preproc_openpose_body18_filename) {
		if _ := validate_openpose_model_header(path) {
			ready << 'openpose'
		}
	}
	if path := c.resolve_preproc_model_path(controlnet_dir, preproc_segformer_b0_filename) {
		if _ := validate_segformer_model_header(path) {
			ready << 'seg'
		}
	}
	return ready
}

pub fn (mut c NeuralPreprocCache) clear() {
	c.loaded = false
	c.path = ''
	c.depth_model = unsafe { nil }
	c.openpose_path = ''
	c.openpose_model = unsafe { nil }
	c.seg_path = ''
	c.seg_model = unsafe { nil }
}

pub fn (mut c NeuralPreprocCache) ensure_depth_model_loaded(path string) !&DepthModelWeights {
	if !c.loaded || c.path != path || c.depth_model == unsafe { nil } {
		dcfg := depth_anything_v2_small_config()
		model := load_depth_weights(path, &dcfg)!
		c.depth_model = &model
		c.path = path
		c.loaded = true
	}
	return c.depth_model
}

pub fn (mut c NeuralPreprocCache) ensure_openpose_model_loaded(path string) !&CmuOpenPoseWeights {
	if c.openpose_path != path || c.openpose_model == unsafe { nil } {
		model := load_cmu_openpose_weights(path)!
		c.openpose_model = &model
		c.openpose_path = path
	}
	return c.openpose_model
}

pub fn (mut c NeuralPreprocCache) ensure_seg_model_loaded(path string) !&SegFormerB0Weights {
	if c.seg_path != path || c.seg_model == unsafe { nil } {
		model := load_segformer_b0_weights(path)!
		c.seg_model = &model
		c.seg_path = path
	}
	return c.seg_model
}

pub fn (mut c NeuralPreprocCache) try_run_neural_preproc(controlnet_dir string, cancel_check fn () bool, kind core.PreprocessorKind, rgb []u8, h int, w int, params &core.PreprocParams) !(bool, []u8) {
	pn_check_cancelled(cancel_check, 'try_run_neural_preproc')!
	cancel_opt := PreprocCancelOpt{
		cancel_check: cancel_check
	}
	match kind {
		.depth, .normal {
			path := c.resolve_depth_model_path(controlnet_dir) or { return false, []u8{} }
			validate_depth_model_header(path) or { return false, []u8{} }
			model := c.ensure_depth_model_loaded(path)!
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
			path := c.resolve_preproc_model_path(controlnet_dir, preproc_openpose_body18_filename) or {
				return false, []u8{}
			}
			validate_openpose_model_header(path) or { return false, []u8{} }
			model := c.ensure_openpose_model_loaded(path)!
			return true, cmu_openpose_preprocess_rgb(model, rgb, h, w, cancel_opt)!
		}
		.seg {
			path := c.resolve_preproc_model_path(controlnet_dir, preproc_segformer_b0_filename) or {
				return false, []u8{}
			}
			validate_segformer_model_header(path) or { return false, []u8{} }
			model := c.ensure_seg_model_loaded(path)!
			return true, segformer_b0_preprocess_rgb(model, rgb, h, w, cancel_opt)!
		}
		else {
			return false, []u8{}
		}
	}
}

pub fn (mut c NeuralPreprocCache) run_preproc_rgb(controlnet_dir string, cancel_check fn () bool, kind core.PreprocessorKind, rgb []u8, h int, w int, params &core.PreprocParams) ![]u8 {
	ran, neural_rgb := c.try_run_neural_preproc(controlnet_dir, cancel_check, kind, rgb, h, w, params)!
	if ran {
		return neural_rgb
	}
	return gpu_preprocess_control(kind, rgb, h, w, params, cuda.Stream(unsafe { nil }))
}

// gpu_preprocess_control executes a ControlNet RGB8 preprocessor on GPU when
// CUDA is enabled and the kind has a GPU kernel, falling back cleanly to CPU
// for .none, .invert, .threshold, .mlsd, .xdog, .normal, .depth, .openpose, .seg,
// or CPU-only builds.
pub fn gpu_preprocess_control(kind core.PreprocessorKind, rgb_in []u8, h int, w int, params &core.PreprocParams, stream cuda.Stream) ![]u8 {
	if h <= 0 || w <= 0 {
		return error('gpu_preprocess_control: invalid image dims ${w}x${h}')
	}
	img_len := h * w * 3
	if rgb_in.len != img_len {
		return error('gpu_preprocess_control: expected ${img_len} RGB bytes, got ${rgb_in.len}')
	}
	if kind in [.none, .invert, .threshold, .mlsd, .xdog, .normal, .depth, .openpose, .seg]
		|| !cuda.is_cuda_enabled() {
		return preprocess_rgb_cpu(kind, rgb_in, h, w, params)
	}
	img_bytes := u64(img_len)
	d_in := cuda.malloc_device(img_bytes)!
	defer {
		core.sync_stream_log(stream, 'gpu_preprocess_control.d_in_defer')
		cuda.free_device(d_in)
	}
	d_out := cuda.malloc_device(img_bytes)!
	defer {
		core.sync_stream_log(stream, 'gpu_preprocess_control.d_out_defer')
		cuda.free_device(d_out)
	}
	mut d_scratch := voidptr(unsafe { nil })
	if kind == .canny {
		sc_len := preproc_canny_scratch_len(h, w)!
		d_scratch = cuda.malloc_device(core.checked_mul_u64(u64(sc_len), u64(sizeof(f32)))!)!
	}
	defer {
		if d_scratch != unsafe { nil } {
			core.sync_stream_log(stream, 'gpu_preprocess_control.d_scratch_defer')
			cuda.free_device(d_scratch)
		}
	}
	rc_h2d := cuda.memcpy_async(d_in, rgb_in.data, img_bytes, cuda.cuda_memcpy_host_to_device,
		stream)
	if rc_h2d != 0 {
		return error('gpu_preprocess_control(${kind}): H2D copy failed rc=${rc_h2d}')
	}
	preprocess_rgb_gpu(kind, unsafe { &u8(d_in) }, unsafe { &u8(d_out) }, unsafe { &f32(d_scratch) },
		h, w, params, stream)!
	rc_sync := cuda.stream_synchronize(stream)
	if rc_sync != 0 {
		return error('gpu_preprocess_control(${kind}): stream sync failed rc=${rc_sync}')
	}
	mut rgb_out := []u8{len: img_len}
	rc_d2h := cuda.memcpy_sync(rgb_out.data, d_out, img_bytes, cuda.cuda_memcpy_device_to_host)
	if rc_d2h != 0 {
		return error('gpu_preprocess_control(${kind}): D2H copy failed rc=${rc_d2h}')
	}
	return rgb_out
}
