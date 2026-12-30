// Scope: Unit tests for diffusion ControlNet preprocessor metadata, validation, and CPU reference paths.
// Targets: all_preprocessors, preprocess_info, preproc_canny_scratch_len, preprocess_rgb_cpu, preprocess_rgb_gpu guards.
// Invariants: output shape equals HxWx3, binary/edge/inversion semantics match reference, invalid inputs fail fast.
// Roofline: host-side control/reference validation (small synthetic images).
module preproc

import cuda
import diffusion.core
import math

fn make_step_edge_rgb(h int, w int) []u8 {
	mut img := []u8{len: h * w * 3}
	for y in 0 .. h {
		for x in 0 .. w {
			base := (y * w + x) * 3
			val := if x >= w / 2 { u8(255) } else { u8(0) }
			img[base] = val
			img[base + 1] = val
			img[base + 2] = val
		}
	}
	return img
}

fn test_preprocessor_registry_metadata() {
	infos := all_preprocessors()
	assert infos.len == 15
	assert preprocess_info(.canny).uses_gpu
	assert preprocess_info(.scribble).uses_gpu
	assert preprocess_info(.sketch).uses_gpu
	assert preprocess_info(.softedge).uses_gpu
	assert preprocess_info(.lineart).uses_gpu
	assert preprocess_info(.tile).uses_gpu
	assert !preprocess_info(.invert).uses_gpu
	assert !preprocess_info(.threshold).uses_gpu
	assert !preprocess_info(.none).uses_gpu
	assert !preprocess_info(.mlsd).uses_gpu
	assert !preprocess_info(.mlsd).needs_neural_weights
	assert !preprocess_info(.depth).uses_gpu
	assert preprocess_info(.depth).needs_neural_weights
	assert !preprocess_info(.normal).uses_gpu
	assert preprocess_info(.normal).needs_neural_weights
	assert !preprocess_info(.openpose).uses_gpu
	assert preprocess_info(.openpose).needs_neural_weights
	assert !preprocess_info(.seg).uses_gpu
	assert preprocess_info(.seg).needs_neural_weights
	scratch := preproc_canny_scratch_len(8, 16) or { panic(err) }
	assert scratch == i64(8 * 16 * 3)
}

fn test_preprocess_rgb_cpu_all_variants() {
	h := 16
	w := 16
	img := make_step_edge_rgb(h, w)
	params := core.PreprocParams{
		low_thresh:    0.1
		high_thresh:   0.3
		dilate_radius: 1
		threshold:     128
		gain:          2.0
		blur_radius:   1
	}

	none_out := preprocess_rgb_cpu(.none, img, h, w, &params) or { panic(err) }
	assert none_out == img

	inv_out := preprocess_rgb_cpu(.invert, img, h, w, &params) or { panic(err) }
	assert inv_out[0] == 255
	assert inv_out[(h * w - 1) * 3] == 0

	thr_out := preprocess_rgb_cpu(.threshold, img, h, w, &params) or { panic(err) }
	assert thr_out[0] == 0
	assert thr_out[(w / 2) * 3] == 255

	scr_out := preprocess_rgb_cpu(.scribble, img, h, w, &params) or { panic(err) }
	assert scr_out.len == img.len
	// Flat interior stays 0 while step boundary triggers dilated white stroke.
	assert scr_out[(8 * w + 1) * 3] == 0
	assert scr_out[(8 * w + w / 2) * 3] == 255

	sk_out := preprocess_rgb_cpu(.sketch, img, h, w, &params) or { panic(err) }
	// Sketch is inverted scribble: flat interior is white, dilated step edge is black.
	assert sk_out[(8 * w + 1) * 3] == 255
	assert sk_out[(8 * w + w / 2) * 3] == 0

	se_out := preprocess_rgb_cpu(.softedge, img, h, w, &params) or { panic(err) }
	assert se_out[(8 * w + 1) * 3] == 0
	assert se_out[(8 * w + w / 2) * 3] > 0

	la_out := preprocess_rgb_cpu(.lineart, img, h, w, &params) or { panic(err) }
	assert la_out[(8 * w + 1) * 3] == 0
	assert la_out[(8 * w + w / 2) * 3] > 0

	tile_out := preprocess_rgb_cpu(.tile, img, h, w, &params) or { panic(err) }
	assert tile_out[(8 * w + 1) * 3] == 0
	boundary_mid := tile_out[(8 * w + w / 2) * 3]
	assert boundary_mid > 0 && boundary_mid < 255

	canny_out := preprocess_rgb_cpu(.canny, img, h, w, &params) or { panic(err) }
	mut edge_pixels := 0
	for i in 0 .. h * w {
		if canny_out[i * 3] == 255 {
			edge_pixels++
		}
	}
	assert edge_pixels > 0
	assert canny_out[(8 * w + 1) * 3] == 0
}

fn test_preprocess_validation_and_gpu_guards() {
	mut ok := false
	_ := preprocess_rgb_cpu(.none, [u8(0)], 2, 2, &core.PreprocParams{}) or {
		ok = true
		[]u8{}
	}
	assert ok

	mut bad_rad := false
	_ := preprocess_rgb_cpu(.tile, make_step_edge_rgb(4, 4), 4, 4, &core.PreprocParams{
		blur_radius: 17
	}) or {
		bad_rad = true
		[]u8{}
	}
	assert bad_rad

	// Asymmetric Canny threshold validation (one invalid condition at a time).
	img4_thr := make_step_edge_rgb(4, 4)
	for bad_p in [
		core.PreprocParams{ low_thresh: f32(-0.1), high_thresh: 0.3 },
		core.PreprocParams{ low_thresh: 0.4, high_thresh: 0.2 },
		core.PreprocParams{ low_thresh: f32(math.nan()), high_thresh: 0.3 },
		core.PreprocParams{ low_thresh: 0.1, high_thresh: f32(math.inf(1)) },
	] {
		mut rejected := false
		_ := preprocess_rgb_cpu(.canny, img4_thr, 4, 4, &bad_p) or {
			rejected = true
			[]u8{}
		}
		assert rejected, 'expected canny rejection for low=${bad_p.low_thresh} high=${bad_p.high_thresh}'
	}

	mut gpu_rejected := false
	dummy := u8(0)
	preprocess_rgb_gpu(.invert, &dummy, &dummy, unsafe { nil }, 4, 4, &core.PreprocParams{},
		cuda.Stream(unsafe { nil })) or {
		gpu_rejected = true
	}
	assert gpu_rejected

	mut nil_scratch_rejected := false
	preprocess_rgb_gpu(.canny, &dummy, &dummy, unsafe { nil }, 4, 4, &core.PreprocParams{},
		cuda.Stream(unsafe { nil })) or {
		nil_scratch_rejected = true
	}
	assert nil_scratch_rejected

	// Neural preprocessors fail fast when checkpoint paths are absent (except mlsd fallback).
	img4 := make_step_edge_rgb(4, 4)
	for kind in [core.PreprocessorKind.depth, core.PreprocessorKind.normal,
		core.PreprocessorKind.openpose, core.PreprocessorKind.seg] {
		mut missing_err := false
		_ := preprocess_rgb_cpu_with_neural(kind, img4, 4, 4, &core.PreprocParams{},
			&NeuralPreprocPaths{}) or {
			missing_err = true
			[]u8{}
		}
		assert missing_err, 'expected fail-fast error for ${kind} without neural weights'
	}
	mask_out := preprocess_rgb_cpu_with_neural(.seg, make_step_edge_rgb(2, 2), 2, 2, &core.PreprocParams{},
		&NeuralPreprocPaths{
			seg_mask: [0, 2, 12, 149]
		}) or { panic(err) }
	assert mask_out[0..3] == [u8(120), 120, 120]
	assert mask_out[9..12] == [u8(92), 0, 255]
}

fn test_pixel_perfect_palette_and_patch_shuffle() {
	// B1: compute_optimal_control_size snaps to multiples of 64 (hence 8) clamped [64, 4096].
	cw, ch := core.compute_optimal_control_size(1920, 1080, 1024, 1024, .crop) or { panic(err) }
	assert cw >= 64 && cw <= 4096 && cw % 64 == 0
	assert ch >= 64 && ch <= 4096 && ch % 64 == 0
	assert ch == 1024 && cw > ch

	fw, fh := core.compute_optimal_control_size(1024, 512, 1024, 1024, .fill) or { panic(err) }
	assert fw == 1024 && fh == 512

	jw, jh := core.compute_optimal_control_size(512, 512, 1024, 768, .just_resize) or { panic(err) }
	assert jw == 1024 && jh == 768

	// B2: palette grid quantizes deterministically to <= k_colors unique RGB triples.
	mut grad := []u8{len: 32 * 32 * 3}
	for y := 0; y < 32; y++ {
		for x := 0; x < 32; x++ {
			b := (y * 32 + x) * 3
			grad[b] = u8(x * 8)
			grad[b + 1] = u8(y * 8)
			grad[b + 2] = u8(((x + y) * 4) & 0xff)
		}
	}
	src := core.DecodedPixels{
		pixels:   grad
		width:    32
		height:   32
		channels: 3
		mime:     'image/png'
	}
	p1 := preprocess_palette_grid(&src, 4) or { panic(err) }
	p2 := preprocess_palette_grid(&src, 4) or { panic(err) }
	assert p1.pixels == p2.pixels
	mut seen := map[u32]bool{}
	for i := 0; i < 32 * 32; i++ {
		key := (u32(p1.pixels[i * 3]) << 16) | (u32(p1.pixels[i * 3 + 1]) << 8) | u32(p1.pixels[i * 3 + 2])
		seen[key] = true
	}
	assert seen.len <= 4 && seen.len >= 2

	// B2: patch shuffle is deterministic by seed and preserves exact pixel histogram & energy.
	s1 := preprocess_patch_shuffle(&src, 8, 42) or { panic(err) }
	s2 := preprocess_patch_shuffle(&src, 8, 42) or { panic(err) }
	s3 := preprocess_patch_shuffle(&src, 8, 99) or { panic(err) }
	assert s1.pixels == s2.pixels
	assert s1.pixels != src.pixels
	assert s1.pixels != s3.pixels
	mut h_src := [256]int{}
	mut h_shf := [256]int{}
	mut e_src := i64(0)
	mut e_shf := i64(0)
	for i := 0; i < src.pixels.len; i++ {
		h_src[src.pixels[i]]++
		h_shf[s1.pixels[i]]++
		e_src += i64(src.pixels[i]) * i64(src.pixels[i])
		e_shf += i64(s1.pixels[i]) * i64(s1.pixels[i])
	}
	assert h_src == h_shf
	assert e_src == e_shf
}

fn test_preproc_wave5_pub_fn_coverage() {
	// pn_layernorm_rows matches analytical zero-mean unit-variance normalization.
	ln := pn_layernorm_rows([f32(1.0), 3.0], 1, 2, [f32(1.0), 1.0], [f32(0.0), 0.0], f32(1e-5)) or { panic(err) }
	assert ln.len == 2 && ln[0] < 0.0 && ln[1] > 0.0

	// NeuralPreprocCache path resolution and fail-closed loaders on missing files.
	mut cache := NeuralPreprocCache{}
	assert cache.resolve_preproc_dir('/tmp/es_cn_dir').contains('preprocessors')
	if _ := cache.resolve_preproc_model_path('/tmp/es_nonexistent_cn_dir', 'depth.safetensors') {
		assert false, 'missing preproc model path must fail'
	}
	if _ := cache.resolve_depth_model_path('/tmp/es_nonexistent_cn_dir') {
		assert false, 'missing depth model path must fail'
	}
	if _ := cache.ensure_depth_model_loaded('/tmp/es_nonexistent_depth.safetensors') {
		assert false, 'missing depth weights must fail'
	}
	if _ := cache.ensure_openpose_model_loaded('/tmp/es_nonexistent_openpose.safetensors') {
		assert false, 'missing openpose weights must fail'
	}
	if _ := cache.ensure_seg_model_loaded('/tmp/es_nonexistent_seg.safetensors') {
		assert false, 'missing seg weights must fail'
	}

	rgb := make_step_edge_rgb(8, 8)
	noop_cancel := fn () bool {
		return false
	}
	params := core.PreprocParams{}
	ran_neural, _ := cache.try_run_neural_preproc('/tmp/es_nonexistent_cn_dir', noop_cancel, .canny, rgb, 8, 8, &params) or { panic(err) }
	assert !ran_neural
	edge := cache.run_preproc_rgb('/tmp/es_nonexistent_cn_dir', noop_cancel, .canny, rgb, 8, 8, &params) or { panic(err) }
	assert edge.len == 8 * 8 * 3
}
