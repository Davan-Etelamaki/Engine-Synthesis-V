// Unit tests for aspect-preserving EditResizeMode scaling across init images, masks, and control maps.
// Targets: parse_edit_resize_mode, aspect_cover_crop_box, aspect_contain_fit_rect,
// resize_pixels_for_edit_mode, prepare_edit_init_px, resize_control_maps_to, mask_resize_with_mode.
module engine

import media
import os
import diffusion.core
import diffusion.imaging

fn make_striped_pixels(w int, h int, ch int) core.DecodedPixels {
	mut pixels := []u8{len: w * h * ch}
	for y := 0; y < h; y++ {
		for x := 0; x < w; x++ {
			off := (y * w + x) * ch
			// Distinct vertical stripes: left=red, center=green, right=blue.
			mut r := u8(0)
			mut g := u8(0)
			mut b := u8(0)
			if x < w / 4 {
				r = 240
			} else if x >= (3 * w) / 4 {
				b = 240
			} else {
				g = 240
			}
			// Top half brighter than bottom half so vertical edge replication is distinguishable.
			if y >= h / 2 {
				if r > 0 {
					r = 120
				}
				if g > 0 {
					g = 120
				}
				if b > 0 {
					b = 120
				}
			}
			if ch == 1 {
				pixels[off] = if r > 0 {
					r
				} else if g > 0 {
					g
				} else {
					b
				}
			} else if ch == 3 {
				pixels[off] = r
				pixels[off + 1] = g
				pixels[off + 2] = b
			} else if ch == 4 {
				pixels[off] = r
				pixels[off + 1] = g
				pixels[off + 2] = b
				pixels[off + 3] = 255
			}
		}
	}
	return core.DecodedPixels{
		pixels:   pixels
		width:    w
		height:   h
		channels: ch
		mime:     'image/png'
	}
}

fn test_parse_edit_resize_mode_aliases_and_rejects_invalid() {
	assert core.parse_edit_resize_mode('')! == .pad
	assert core.parse_edit_resize_mode('pad')! == .pad
	assert core.parse_edit_resize_mode('  CONTAIN ')! == .pad
	assert core.parse_edit_resize_mode('pad_transparent')! == .pad
	assert core.parse_edit_resize_mode('crop')! == .crop
	assert core.parse_edit_resize_mode('Cover')! == .crop
	assert core.parse_edit_resize_mode('stretch')! == .stretch
	assert core.parse_edit_resize_mode('resize')! == .stretch

	assert core.EditResizeMode.pad.str() == 'pad'
	assert core.EditResizeMode.crop.str() == 'crop'
	assert core.EditResizeMode.stretch.str() == 'stretch'

	if _ := core.parse_edit_resize_mode('fit_magic') {
		assert false, 'invalid resize_mode must fail closed'
	}
	assert (core.ImageEditRequest{}).resize_mode == .pad
}

fn test_aspect_cover_and_contain_geometry() {
	// Wider: 120x60 -> 64x64.
	fit_w := imaging.aspect_contain_fit_rect(120, 60, 64, 64)
	assert fit_w == core.InpaintCropBox{
		x: 0
		y: 16
		w: 64
		h: 32
	}
	crop_w := imaging.aspect_cover_crop_box(120, 60, 64, 64)
	assert crop_w == core.InpaintCropBox{
		x: 30
		y: 0
		w: 60
		h: 60
	}

	// Taller: 60x120 -> 64x64.
	fit_h := imaging.aspect_contain_fit_rect(60, 120, 64, 64)
	assert fit_h == core.InpaintCropBox{
		x: 16
		y: 0
		w: 32
		h: 64
	}
	crop_h := imaging.aspect_cover_crop_box(60, 120, 64, 64)
	assert crop_h == core.InpaintCropBox{
		x: 0
		y: 30
		w: 60
		h: 60
	}

	// Exact aspect match.
	assert imaging.aspect_contain_fit_rect(120, 60, 60, 30) == core.InpaintCropBox{
		x: 0
		y: 0
		w: 60
		h: 30
	}
	assert imaging.aspect_cover_crop_box(120, 60, 60, 30) == core.InpaintCropBox{
		x: 0
		y: 0
		w: 120
		h: 60
	}

	// Large dimensions use i64 cross-multiply without 32-bit overflow.
	large_fit := imaging.aspect_contain_fit_rect(50000, 25000, 50000, 50000)
	assert large_fit == core.InpaintCropBox{
		x: 0
		y: 12500
		w: 50000
		h: 25000
	}
}

fn test_edit_resize_mode_pad_alignment_and_margins() {
	src_rgba := make_striped_pixels(120, 60, 4)
	trans_plan := core.WorkflowPlan{
		background: .transparent
	}
	out_rgba := prepare_edit_init_px(&src_rgba, &trans_plan, 64, 64, .pad)!
	assert out_rgba.width == 64 && out_rgba.height == 64 && out_rgba.channels == 4
	// Top margin (y=0..15) and bottom margin (y=48..63) are fully transparent [0,0,0,0].
	for y in [0, 8, 15, 48, 56, 63] {
		off := (y * 64 + 32) * 4
		assert out_rgba.pixels[off] == 0
		assert out_rgba.pixels[off + 1] == 0
		assert out_rgba.pixels[off + 2] == 0
		assert out_rgba.pixels[off + 3] == 0
	}
	// Interior center (x=32, y=31/32) retains opaque green stripe.
	mid_off := (24 * 64 + 32) * 4
	assert out_rgba.pixels[mid_off + 1] >= 200
	assert out_rgba.pixels[mid_off + 3] == 255

	// Opaque 3-ch RGB init image edge-replicates border pixels instead of black bars.
	src_rgb := make_striped_pixels(120, 60, 3)
	opaque_plan := core.WorkflowPlan{
		background: .opaque
	}
	out_rgb := prepare_edit_init_px(&src_rgb, &opaque_plan, 64, 64, .pad)!
	assert out_rgb.width == 64 && out_rgb.height == 64 && out_rgb.channels == 3
	for x in [4, 32, 60] {
		top_src := (16 * 64 + x) * 3
		top_pad := (0 * 64 + x) * 3
		bot_src := (47 * 64 + x) * 3
		bot_pad := (63 * 64 + x) * 3
		for c := 0; c < 3; c++ {
			assert out_rgb.pixels[top_pad + c] == out_rgb.pixels[top_src + c]
			assert out_rgb.pixels[bot_pad + c] == out_rgb.pixels[bot_src + c]
		}
	}
	// Confirm edge-replicated center top margin is bright green (not black).
	assert out_rgb.pixels[(0 * 64 + 32) * 3 + 1] >= 200
	// Confirm edge-replicated center bottom margin is darker green (~120).
	assert out_rgb.pixels[(63 * 64 + 32) * 3 + 1] >= 90
	assert out_rgb.pixels[(63 * 64 + 32) * 3 + 1] <= 150

	// Control map gets black [0,0,0] zero-hint margins aligned to (0, 16, 64, 32).
	enc_cm := imaging.encode_image(src_rgb.pixels, src_rgb.width, src_rgb.height, 3, .png, 100,
		7)!
	cm_out := resize_control_maps_to([enc_cm], 64, 64, .pad)!
	dec_cm := imaging.decode_image(cm_out[0].data)!
	assert dec_cm.width == 64 && dec_cm.height == 64 && dec_cm.channels == 3
	for y in [0, 15, 48, 63] {
		off := (y * 64 + 32) * 3
		assert dec_cm.pixels[off] == 0
		assert dec_cm.pixels[off + 1] == 0
		assert dec_cm.pixels[off + 2] == 0
	}
	assert dec_cm.pixels[(24 * 64 + 32) * 3 + 1] >= 200

	// Mask gets zero margins aligned to (0, 16, 64, 32).
	mask_buf := []u8{len: 120 * 60, init: u8(255)}
	mask_px := core.DecodedPixels{
		pixels:   mask_buf
		width:    120
		height:   60
		channels: 1
		mime:     'image/png'
	}
	out_mask := imaging.mask_resize_with_mode(&mask_px, 64, 64, .pad)
	assert out_mask.width == 64 && out_mask.height == 64 && out_mask.channels == 1
	for y in [0, 15, 48, 63] {
		assert out_mask.pixels[y * 64 + 32] == 0
	}
	for y in [16, 32, 47] {
		assert out_mask.pixels[y * 64 + 32] == 255
	}
}

fn test_edit_resize_mode_crop_and_stretch_and_errors() {
	src_rgb := make_striped_pixels(120, 60, 3)

	// .crop center-crops (30, 0, 60, 60) -> removes red left & blue right stripes, keeps green across full 64x64.
	cropped := imaging.resize_pixels_for_edit_mode(&src_rgb, 64, 64, .crop, [u8(0), 0, 0, 0]!, false)!
	assert cropped.width == 64 && cropped.height == 64
	for x in [2, 32, 61] {
		off := (12 * 64 + x) * 3
		assert cropped.pixels[off] < 20
		assert cropped.pixels[off + 1] >= 200
		assert cropped.pixels[off + 2] < 20
	}
	enc_cm := imaging.encode_image(src_rgb.pixels, src_rgb.width, src_rgb.height, 3, .png, 100,
		11)!
	cm_crop := resize_control_maps_to([enc_cm], 64, 64, .crop)!
	dec_cm_crop := imaging.decode_image(cm_crop[0].data)!
	assert dec_cm_crop.pixels[(12 * 64 + 2) * 3 + 1] >= 200
	assert dec_cm_crop.pixels[(12 * 64 + 2) * 3] < 20

	// Mask .crop matches center crop.
	mut left_only_buf := []u8{len: 120 * 60}
	for y := 0; y < 60; y++ {
		for x := 0; x < 30; x++ {
			left_only_buf[y * 120 + x] = 255
		}
	}
	left_only_mask := core.DecodedPixels{
		pixels:   left_only_buf
		width:    120
		height:   60
		channels: 1
		mime:     'image/png'
	}
	m_crop := imaging.mask_resize_with_mode(&left_only_mask, 64, 64, .crop)
	for v in m_crop.pixels {
		assert v == 0
	}

	// .stretch keeps legacy non-aspect-preserving full resize (red stripe visible at x=2, y=12; blue at x=61, y=12).
	stretched := imaging.resize_pixels_for_edit_mode(&src_rgb, 64, 64, .stretch, [u8(0), 0, 0, 0]!,
		false)!
	assert stretched.pixels[(12 * 64 + 2) * 3] >= 200
	assert stretched.pixels[(12 * 64 + 61) * 3 + 2] >= 200
	ref_lanczos := imaging.resize_lanczos3(&src_rgb, 64, 64)!
	assert stretched.pixels == ref_lanczos.pixels

	// Mask .stretch matches mask_resize_bilinear.
	m_stretch := imaging.mask_resize_with_mode(&left_only_mask, 64, 64, .stretch)
	assert m_stretch.pixels[12 * 64 + 2] == 255
	assert m_stretch.pixels[12 * 64 + 61] == 0

	// Same-size fast path returns exact clone.
	same := imaging.resize_pixels_for_edit_mode(&src_rgb, 120, 60, .pad, [u8(0), 0, 0, 0]!, true)!
	assert same.pixels == src_rgb.pixels

	// Fail-closed validation checks.
	if _ := imaging.resize_pixels_for_edit_mode(unsafe { nil }, 64, 64, .pad, [u8(0), 0, 0, 0]!,
		true)
	{
		assert false, 'nil source must fail'
	}
	if _ := imaging.resize_pixels_for_edit_mode(&src_rgb, 0, 64, .pad, [u8(0), 0, 0, 0]!, true) {
		assert false, 'zero target width must fail'
	}
	bad_len := core.DecodedPixels{
		pixels:   [u8(1), 2, 3]
		width:    4
		height:   4
		channels: 3
	}
	if _ := imaging.resize_pixels_for_edit_mode(&bad_len, 8, 8, .pad, [u8(0), 0, 0, 0]!, true) {
		assert false, 'truncated pixel buffer must fail'
	}
}

fn test_arch_pixel_stride_and_edit_dim_snapping() {
	assert core.arch_pixel_stride(.sd15) == 64
	assert core.arch_pixel_stride(.sdxl) == 64
	assert core.arch_pixel_stride(.flux1) == 16
	assert core.arch_pixel_stride(.flux2) == 16
	assert core.arch_pixel_stride(.flux3_klein) == 16
	assert core.arch_pixel_stride(.sd35) == 16
	assert core.arch_pixel_stride(.qwen_image_21) == 16
	assert core.arch_pixel_stride(.qwen_image_v1) == 16

	assert snap_dim_to_stride(648, 64) == 640
	assert snap_dim_to_stride(408, 64) == 384
	assert snap_dim_to_stride(648, 16) == 656
	assert snap_dim_to_stride(647, 16) == 640
	assert snap_dim_to_stride(408, 16) == 416
	assert snap_dim_to_stride(0, 64) == 64
	assert snap_dim_to_stride(-10, 64) == 64
	assert snap_dim_to_stride(5000, 64) == 4096
	assert snap_dim_to_stride(648, 0) == 640

	stages := [core.WorkflowStage{
		width:  648
		height: 408
	}]
	tw, th, use_stage := resolve_edit_target_dims_for_arch(stages, 648, 408, false, .sdxl)
	assert tw == 640 && th == 384 && use_stage == true

	tw_raw, th_raw, use_raw := resolve_edit_target_dims_for_arch([], 648, 408, false, .sd15)
	assert tw_raw == 640 && th_raw == 384 && use_raw == true

	tw_ok, th_ok, use_ok := resolve_edit_target_dims_for_arch([], 640, 384, false, .sd15)
	assert tw_ok == 640 && th_ok == 384 && use_ok == false

	tw_tiled, th_tiled, use_tiled := resolve_edit_target_dims_for_arch(stages, 648, 408, true,
		.sdxl)
	assert tw_tiled == 648 && th_tiled == 408 && use_tiled == false

	plan := core.WorkflowPlan{
		arch:   .sdxl
		stages: [
			core.WorkflowStage{
				width:  648
				height: 408
			},
			core.WorkflowStage{
				width:  700
				height: 500
			},
			core.WorkflowStage{
				width:  0
				height: 0
			},
		]
	}
	aligned_plan, pw, ph, p_use := resolve_edit_plan_and_dims(&plan, 648, 408, false)
	assert pw == 640 && ph == 384 && p_use == true
	assert aligned_plan.stages.len == 3
	assert aligned_plan.stages[0].width == 640 && aligned_plan.stages[0].height == 384
	assert aligned_plan.stages[1].width == 704 && aligned_plan.stages[1].height == 512
	assert aligned_plan.stages[2].width == 0 && aligned_plan.stages[2].height == 0
}

fn test_shared_component_id_swap_with_distinct_and_identical_fingerprints() {
	tmp_root := os.join_path(os.temp_dir(), 'es_shared_comp_id_${os.getpid()}')
	os.rmdir_all(tmp_root) or {}
	defer {
		os.rmdir_all(tmp_root) or {}
	}
	model_a := os.join_path(tmp_root, 'sdxl_a')
	model_b := os.join_path(tmp_root, 'sdxl_b')
	model_c := os.join_path(tmp_root, 'sdxl_c')
	for d in [model_a, model_b, model_c] {
		os.mkdir_all(os.join_path(d, 'text_encoder'))!
		os.mkdir_all(os.join_path(d, 'vae'))!
	}
	os.write_file(os.join_path(model_a, 'text_encoder', 'config.json'), '{"id":"te_a"}')!
	os.write_file(os.join_path(model_a, 'vae', 'config.json'), '{"id":"vae_a"}')!
	os.write_file(os.join_path(model_b, 'text_encoder', 'config.json'), '{"id":"te_b"}')!
	os.write_file(os.join_path(model_b, 'vae', 'config.json'), '{"id":"vae_b"}')!
	// model_c shares identical text_encoder and vae config.json bytes/size with model_a.
	os.write_file(os.join_path(model_c, 'text_encoder', 'config.json'), '{"id":"te_a"}')!
	os.write_file(os.join_path(model_c, 'vae', 'config.json'), '{"id":"vae_a"}')!

	specs_a := build_model_component_specs('sdxl_a', model_a, '', .sdxl, 1000)
	specs_b := build_model_component_specs('sdxl_b', model_b, '', .sdxl, 1000)
	specs_c := build_model_component_specs('sdxl_c', model_c, '', .sdxl, 1000)

	// Distinct fingerprints/sizes produce distinct component IDs.
	assert specs_a[0].id != specs_b[0].id
	assert specs_a[1].id != specs_b[1].id
	assert specs_a[0].id.starts_with('te_sdxl_shared_')
	assert specs_a[1].id.starts_with('vae_sdxl_shared_')

	// Identical fingerprints and sizes produce identical component IDs.
	assert specs_a[0].id == specs_c[0].id
	assert specs_a[1].id == specs_c[1].id
	assert specs_a[2].id != specs_c[2].id

	mut mgr := media.new_residency_manager(0, 0, 0)
	mut loaded := map[string]int{}
	mut load_count := []int{len: 1}
	on_load := fn [mut loaded, mut load_count] (s media.ComponentSpec) ! {
		loaded[s.id] = (loaded[s.id] or { 0 }) + 1
		load_count[0]++
	}
	on_evict := fn (id string, role media.ComponentRole, sz u64) {}

	leases_a := mgr.swap_model(specs_a, on_load, on_evict)!
	assert leases_a.len == 3
	// Swap to model_b with distinct TE/VAE while model_a's leases are still held.
	leases_b := mgr.swap_model(specs_b, on_load, on_evict)!
	assert leases_b.len == 3
	assert leases_b[0].id != leases_a[0].id
	assert leases_b[1].id != leases_a[1].id
	loaded_after_b := load_count[0]
	assert loaded_after_b == 6

	// Swap to model_c sharing model_a's TE/VAE: must reuse both hot without reloading.
	leases_c := mgr.swap_model(specs_c, on_load, on_evict)!
	assert leases_c.len == 3
	assert leases_c[0].id == leases_a[0].id
	assert leases_c[1].id == leases_a[1].id
	assert load_count[0] == loaded_after_b + 1
	assert (loaded['bb_sdxl_c'] or { 0 }) == 1
	assert (loaded[specs_a[0].id] or { 0 }) == 1
	assert (loaded[specs_a[1].id] or { 0 }) == 1

	for l in leases_c {
		mgr.release(l)!
	}
	for l in leases_b {
		mgr.release(l)!
	}
	for l in leases_a {
		mgr.release(l)!
	}
}

fn test_touch_controlnet_skips_lora_header_check_and_resize_rejects_zero_target_dims() ! {
	tmp_root := os.join_path(os.temp_dir(), 'esv_assets_mut_guard_${os.getpid()}')
	cn_dir := os.join_path(tmp_root, 'controlnets')
	os.mkdir_all(cn_dir)!
	defer {
		os.rmdir_all(tmp_root) or {}
	}
	// Non-LoRA ControlNet file: touch_controlnet must NOT invoke LoRA header inspection.
	os.write_file(os.join_path(cn_dir, 'cn_non_lora.safetensors'), 'not-a-lora-safetensors-header')!
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir:         cn_dir
		controlnet_cache_bytes: media.default_controlnet_cache_bytes
	})
	eng.touch_controlnet('cn_non_lora')!
	assert 'cn_non_lora' in eng.controlnet_lru

	// resize_pixels_for_edit_mode must fail closed with 'invalid target dims' on zero target_w or target_h.
	src := core.DecodedPixels{
		pixels:   []u8{len: 2 * 2 * 3, init: u8(128)}
		width:    2
		height:   2
		channels: 3
		mime:     'image/png'
	}
	pad := [u8(0), 0, 0, 255]!
	mut zero_w_err := false
	if _ := imaging.resize_pixels_for_edit_mode(&src, 0, 4, .stretch, pad, false) {
		assert false, 'target_w == 0 must fail closed'
	} else {
		zero_w_err = true
		assert err.msg().contains('invalid target dims')
	}
	assert zero_w_err

	mut zero_h_err := false
	if _ := imaging.resize_pixels_for_edit_mode(&src, 4, 0, .stretch, pad, false) {
		assert false, 'target_h == 0 must fail closed'
	} else {
		zero_h_err = true
		assert err.msg().contains('invalid target dims')
	}
	assert zero_h_err
}

fn test_strip_asset_quant_and_ext_and_match_role_asset_entry() ! {
	assert strip_asset_quant_and_ext('Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors') == 'qwen-image-2.1-fun-controlnet-union'
	assert strip_asset_quant_and_ext('/mnt/models/Foo_Bar_EXL3-4bpw.gguf') == 'foo_bar'
	assert strip_asset_quant_and_ext('Model-BF16.safetensors') == 'model'
	assert strip_asset_quant_and_ext('Model_FP8.ckpt') == 'model'
	assert strip_asset_quant_and_ext('Model-NVFP4.pt') == 'model'
	assert strip_asset_quant_and_ext('Model-exl3.bin') == 'model'
	assert strip_asset_quant_and_ext('Model-exl3-8bit-fp16.safetensors') == 'model'

	assets := [
		media.AssetEntry{
			name: 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'
			path: '/tmp/Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'
		},
		media.AssetEntry{
			name: 'Ambig-CN-EXL3-4bit.safetensors'
			path: '/tmp/Ambig-CN-EXL3-4bit.safetensors'
		},
		media.AssetEntry{
			name: 'Ambig-CN-EXL3-5bit.safetensors'
			path: '/tmp/Ambig-CN-EXL3-5bit.safetensors'
		},
	]
	// Tier 1 exact.
	m1 := match_role_asset_entry(assets, 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit') or {
		panic('expected exact stem match')
	}
	assert m1.name == 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'
	// Tier 2 case-insensitive.
	m2 := match_role_asset_entry(assets, 'qwen-image-2.1-fun-controlnet-union-exl3-5bit') or {
		panic('expected case-insensitive match')
	}
	assert m2.name == 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'
	// Tier 3 unique quant-stripped stem match.
	m3 := match_role_asset_entry(assets, 'Qwen-Image-2.1-Fun-Controlnet-Union') or {
		panic('expected quant-stripped stem match')
	}
	assert m3.name == 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'
	// Ambiguous stem match returns none.
	if _ := match_role_asset_entry(assets, 'Ambig-CN') {
		assert false, 'ambiguous quant stem must return none'
	}
	// Empty / nonexistent returns none.
	if _ := match_role_asset_entry(assets, '   ') {
		assert false, 'empty query must return none'
	}
	if _ := match_role_asset_entry(assets, 'Does-Not-Exist') {
		assert false, 'nonexistent query must return none'
	}

	// End-to-end touch_controlnet resolves quant-stripped stem and tracks canonical base in LRU.
	tmp_root := os.join_path(os.temp_dir(), 'esv_cn_qstem_${os.getpid()}')
	cn_dir := os.join_path(tmp_root, 'controlnets')
	os.mkdir_all(cn_dir)!
	defer {
		os.rmdir_all(tmp_root) or {}
	}
	os.write_file(os.join_path(cn_dir, 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors'),
		'stub-header')!
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir:         cn_dir
		controlnet_cache_bytes: media.default_controlnet_cache_bytes
	})
	eng.touch_controlnet('Qwen-Image-2.1-Fun-Controlnet-Union')!
	assert 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit' in eng.controlnet_lru
}
