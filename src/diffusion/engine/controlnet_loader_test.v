// Unit tests for Classic/SD3.5 ControlNet safetensors resolution and loading
// plus GPU LoRA BF16 normalization: Diffusers key normalization, strict path
// confinement, SD1.5/SDXL/SD3.5 arch fail-closed validation, EXL3/EOF/duplicate
// rejection, GPU upload + D2H numerical parity, and cleanup via free_gpu_weights.
module engine

import math
import media
import os
import diffusion.core
import diffusion.gpu_pipeline
import diffusion.gpu_sd_flux
import diffusion.gpu_weights
import diffusion.imaging

struct CnlTensorSpec {
	name  string
	dtype string
	shape []i64
	bytes int
}

fn cnl_write_safetensors(path string, tensors []CnlTensorSpec, meta map[string]string) {
	mut parts := []string{}
	if meta.len > 0 {
		mut m_parts := []string{}
		mut m_keys := meta.keys()
		m_keys.sort()
		for k in m_keys {
			m_parts << '"${k}":"${meta[k]}"'
		}
		parts << '"__metadata__":{${m_parts.join(',')}}'
	}
	mut offset := u64(0)
	for t in tensors {
		mut s_parts := []string{}
		for d in t.shape {
			s_parts << '${d}'
		}
		end := offset + u64(t.bytes)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${s_parts.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr := '{${parts.join(',')}}'
	hdr_bytes := hdr.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut out := []u8{len: 8 + hdr_bytes.len + int(offset)}
	for i in 0 .. 8 {
		out[i] = u8((hdr_len >> (i * 8)) & u64(0xff))
	}
	for i, b in hdr_bytes {
		out[8 + i] = b
	}
	os.write_file_array(path, out) or { panic(err) }
}

// Scope: Diffusers Classic ControlNet key normalization and hint stride contract.
// Targets: normalize_classic_controlnet_key and classic_controlnet_hint_strides.
// Invariants: Exact gpu_controlnet_sd_forward names, EXL3/dense suffix preservation, idempotence.
fn test_controlnet_key_normalization_and_hint_strides() {
	assert classic_controlnet_hint_strides() == [1, 1, 2, 1, 2, 1, 2, 1]

	// Cond embedding stem 0..7.
	assert core.normalize_classic_controlnet_key('controlnet_cond_embedding.conv_in.weight') == 'cond_embed_convs.0.weight'
	assert core.normalize_classic_controlnet_key('controlnet_cond_embedding.conv_in.bias') == 'cond_embed_convs.0.bias'
	for i in 0 .. 6 {
		src := 'controlnet_cond_embedding.blocks.${i}.weight'
		exp := 'cond_embed_convs.${i + 1}.weight'
		assert core.normalize_classic_controlnet_key(src) == exp
		assert core.normalize_classic_controlnet_key(exp) == exp
	}
	assert core.normalize_classic_controlnet_key('controlnet_cond_embedding.conv_out.weight') == 'cond_embed_convs.7.weight'

	// Zero convs and down/mid block mappings expected by gpu_controlnet_sd_forward.
	assert core.normalize_classic_controlnet_key('controlnet_down_blocks.0.weight') == 'down_zero_convs.0.weight'
	assert core.normalize_classic_controlnet_key('controlnet_down_blocks.11.bias') == 'down_zero_convs.11.bias'
	assert core.normalize_classic_controlnet_key('controlnet_mid_block.weight') == 'mid_zero_conv.weight'
	assert core.normalize_classic_controlnet_key('controlnet_mid_block.bias') == 'mid_zero_conv.bias'
	assert core.normalize_classic_controlnet_key('down_blocks.0.downsamplers.0.conv.weight') == 'down_blocks.0.downsample.weight'
	assert core.normalize_classic_controlnet_key('down_blocks.1.resnets.0.time_emb_proj.weight') == 'down_blocks.1.resnets.0.time_proj.weight'
	assert core.normalize_classic_controlnet_key('mid_block.resnets.0.time_emb_proj.bias') == 'mid_block.resnet1.time_proj.bias'
	assert core.normalize_classic_controlnet_key('mid_block.resnet1.time_emb_proj.weight') == 'mid_block.resnet1.time_proj.weight'
	assert core.normalize_classic_controlnet_key('mid_block.resnets.1.conv2.weight') == 'mid_block.resnet2.conv2.weight'
	assert core.normalize_classic_controlnet_key('mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0.weight') == 'mid_block.attentions.0.transformer_blocks.0.attn1.to_out.weight'
	assert core.normalize_classic_controlnet_key('down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0.bias') == 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.bias'
	assert core.normalize_classic_controlnet_key('down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.proj.weight') == 'down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.weight'

	// Preserved top-level namespaces.
	assert core.normalize_classic_controlnet_key('conv_in.weight') == 'conv_in.weight'
	assert core.normalize_classic_controlnet_key('time_embedding.linear_1.weight') == 'time_embedding.linear_1.weight'
	assert core.normalize_classic_controlnet_key('add_embedding.linear_1.weight') == 'add_embedding.linear_1.weight'
	assert core.normalize_classic_controlnet_key('controlnet.conv_in.weight') == 'conv_in.weight'

	// EXL3 5-bit suffixes preserved verbatim (both q_weight/su/sv and trellis/suh/svh/mcg/mul1).
	for sfx in ['.q_weight', '.su', '.sv', '.trellis', '.suh', '.svh', '.mcg', '.mul1', '.bias'] {
		src := 'down_blocks.2.attentions.0.transformer_blocks.0.attn2.to_out.0${sfx}'
		exp := 'down_blocks.2.attentions.0.transformer_blocks.0.attn2.to_out${sfx}'
		assert core.normalize_classic_controlnet_key(src) == exp
		assert core.normalize_classic_controlnet_key(exp) == exp
		z_src := 'controlnet_down_blocks.3${sfx}'
		z_exp := 'down_zero_convs.3${sfx}'
		assert core.normalize_classic_controlnet_key(z_src) == z_exp
		m_src := 'controlnet_mid_block${sfx}'
		m_exp := 'mid_zero_conv${sfx}'
		assert core.normalize_classic_controlnet_key(m_src) == m_exp
	}
}

// Scope: Safe ControlNet path confinement and naming resolution rules.
// Targets: resolve_controlnet_safetensors_path.
// Invariants: Reject traversal, absolute, NUL, symlink escapes, and sibling-prefix escapes; resolve valid variants.
fn test_controlnet_path_resolution_and_confinement() {
	tmp_root := os.join_path(os.temp_dir(), 'es_cn_loader_test_${os.getpid()}')
	evil_dir := '${tmp_root}_evil'
	cn_dir := os.join_path(tmp_root, 'controlnets')
	os.rmdir_all(tmp_root) or {}
	os.rmdir_all(evil_dir) or {}
	os.mkdir_all(cn_dir) or { panic(err) }
	os.mkdir_all(evil_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_root) or {}
		os.rmdir_all(evil_dir) or {}
	}

	exact_f := os.join_path(cn_dir, 'canny.safetensors')
	exl3_f := os.join_path(cn_dir, 'depth-EXL3-5bit.safetensors')
	sub_model_dir := os.join_path(cn_dir, 'pose')
	sub_alt_dir := os.join_path(cn_dir, 'lineart')
	os.mkdir_all(sub_model_dir) or { panic(err) }
	os.mkdir_all(sub_alt_dir) or { panic(err) }
	sub_model_f := os.join_path(sub_model_dir, 'model.safetensors')
	sub_alt_f := os.join_path(sub_alt_dir, 'alpha.safetensors')
	evil_f := os.join_path(evil_dir, 'escape.safetensors')
	for p in [exact_f, exl3_f, sub_model_f, sub_alt_f, evil_f] {
		os.write_file(p, 'x') or { panic(err) }
	}
	link_escape := os.join_path(cn_dir, 'evil_link.safetensors')
	os.symlink(evil_f, link_escape) or { panic(err) }

	// Valid resolutions.
	assert resolve_controlnet_safetensors_path(cn_dir, 'canny.safetensors')! == os.real_path(exact_f)
	assert resolve_controlnet_safetensors_path(cn_dir, 'canny')! == os.real_path(exact_f)
	assert resolve_controlnet_safetensors_path(cn_dir, 'depth')! == os.real_path(exl3_f)
	assert resolve_controlnet_safetensors_path(cn_dir, 'pose')! == os.real_path(sub_model_f)
	assert resolve_controlnet_safetensors_path(cn_dir, 'lineart')! == os.real_path(sub_alt_f)

	// Fail-closed security & missing-file cases.
	for bad in [
		'',
		'../secret.safetensors',
		'pose/../../escape.safetensors',
		evil_f,
		'/etc/passwd',
		'bad\x00name',
		'evil_link.safetensors',
		'evil_link',
		'does-not-exist',
	] {
		resolve_controlnet_safetensors_path(cn_dir, bad) or { continue }
		assert false, 'expected error for bad ControlNet name: ${bad}'
	}
	resolve_controlnet_safetensors_path('', 'canny') or {
		assert err.msg().contains('not configured')
	}
	resolve_controlnet_safetensors_path(os.join_path(tmp_root, 'missing_dir'), 'canny') or {
		assert err.msg().contains('does not exist')
	}
}

// Scope: Empty plan, zero-weight skipping, and invalid weight fail-closed behavior.
// Targets: resolve_live_unet_controlnets.
// Invariants: Zero I/O and empty slice when no active unit exists; invalid weights fail closed.
fn test_controlnet_empty_and_zero_weight_plans() {
	empty_plan := core.WorkflowPlan{
		stages: [core.WorkflowStage{
			width:  512
			height: 512
			steps:  4
		}]
	}
	res_empty := resolve_live_unet_controlnets(unsafe { nil }, '', &empty_plan, .sdxl, unsafe { nil })!
	assert res_empty.len == 0

	zero_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				width:       512
				height:      512
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:  'nonexistent-cn'
						weight: 0.0
					},
				]
			},
		]
	}
	res_zero := resolve_live_unet_controlnets(unsafe { nil }, '', &zero_plan, .sd15, unsafe { nil })!
	assert res_zero.len == 0

	nan_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				width:       512
				height:      512
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:  'canny'
						weight: f32(math.nan())
					},
				]
			},
		]
	}
	if _ := resolve_live_unet_controlnets(unsafe { nil }, '', &nan_plan, .sdxl, unsafe { nil }) {
		assert false, 'expected NaN weight to fail closed'
	}
}

// Scope: Safe idempotent cleanup of Classic ControlNet slices.
// Targets: free_live_unet_controlnets.
// Invariants: Empty and nil-weight entries clear cleanly without crashing and remain idempotent.
fn test_free_live_unet_controlnets_clears_slice() {
	mut empty_cns := []gpu_sd_flux.GpuClassicControlNet{}
	free_live_unet_controlnets(mut empty_cns, unsafe { nil })
	assert empty_cns.len == 0

	mut nil_weight_cns := [
		gpu_sd_flux.GpuClassicControlNet{
			name:         'canny'
			hint_strides: classic_controlnet_hint_strides()
			weights:      unsafe { nil }
		},
	]
	assert nil_weight_cns.len == 1
	free_live_unet_controlnets(mut nil_weight_cns, unsafe { nil })
	assert nil_weight_cns.len == 0

	// Idempotent repeat call.
	free_live_unet_controlnets(mut nil_weight_cns, unsafe { nil })
	assert nil_weight_cns.len == 0

	// Non-nil weights entry must invoke free_gpu_weights (clearing dense_tensors map).
	mut non_nil_w := gpu_weights.GpuModelWeights{
		dense_tensors: {
			'stub.weight': gpu_weights.GpuTensorBuf{
				name: 'stub.weight'
			}
		}
	}
	mut live_cns := [
		gpu_sd_flux.GpuClassicControlNet{
			name:         'canny'
			hint_strides: classic_controlnet_hint_strides()
			weights:      &non_nil_w
		},
	]
	free_live_unet_controlnets(mut live_cns, unsafe { nil })
	assert live_cns.len == 0
	assert non_nil_w.dense_tensors.len == 0
}

// Scope: SD1.5 vs SDXL ControlNet architecture compatibility validation.
// Targets: validate_classic_controlnet_arch and resolve_live_unet_controlnets.
// Invariants: Reject mismatched metadata, add_embedding, attn2.to_k dim, and contradictory headers.
fn test_controlnet_arch_compatibility_fail_closed() {
	tmp_dir := os.join_path(os.temp_dir(), 'es_cn_arch_test_${os.getpid()}')
	os.rmdir_all(tmp_dir) or {}
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	sd15_p := os.join_path(tmp_dir, 'sd15_cn.safetensors')
	sdxl_p := os.join_path(tmp_dir, 'sdxl_cn.safetensors')
	sdxl_meta_p := os.join_path(tmp_dir, 'sdxl_meta_cn.safetensors')
	conflict_p := os.join_path(tmp_dir, 'conflict_cn.safetensors')
	bare_p := os.join_path(tmp_dir, 'bare_cn.safetensors')
	flux_meta_p := os.join_path(tmp_dir, 'flux_cn.safetensors')

	cnl_write_safetensors(sd15_p, [
		CnlTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 'F16', [
			i64(4),
			i64(768),
		], 4 * 768 * 2},
	], map[string]string{})
	cnl_write_safetensors(sdxl_p, [
		CnlTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(4), i64(2816)], 4 * 2816 * 2},
		CnlTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 'F16', [
			i64(4),
			i64(2048),
		], 4 * 2048 * 2},
	], map[string]string{})
	cnl_write_safetensors(sdxl_meta_p, [
		CnlTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.suh', 'F16', [
			i64(2048),
		], 2048 * 2},
	], {
		'exl3_arch': 'sdxl'
	})
	cnl_write_safetensors(conflict_p, [
		CnlTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 'F16', [
			i64(4),
			i64(768),
		], 4 * 768 * 2},
	], {
		'exl3_arch': 'sdxl'
	})
	cnl_write_safetensors(bare_p, [
		CnlTensorSpec{'conv_in.weight', 'F16', [i64(4), i64(4), i64(3), i64(3)], 4 * 4 * 9 * 2},
	], map[string]string{})
	cnl_write_safetensors(flux_meta_p, [
		CnlTensorSpec{'conv_in.weight', 'F16', [i64(4), i64(4), i64(3), i64(3)], 4 * 4 * 9 * 2},
	], {
		'exl3_arch': 'flux1'
	})

	sd15_hdr := core.read_safetensors_header(sd15_p)!
	sdxl_hdr := core.read_safetensors_header(sdxl_p)!
	sdxl_meta_hdr := core.read_safetensors_header(sdxl_meta_p)!
	conflict_hdr := core.read_safetensors_header(conflict_p)!
	bare_hdr := core.read_safetensors_header(bare_p)!
	flux_hdr := core.read_safetensors_header(flux_meta_p)!

	validate_classic_controlnet_arch(&sd15_hdr, .sd15)!
	validate_classic_controlnet_arch(&sdxl_hdr, .sdxl)!
	validate_classic_controlnet_arch(&sdxl_meta_hdr, .sdxl)!

	// Mismatches fail closed.
	if _ := validate_classic_controlnet_arch(&sd15_hdr, .sdxl) {
		assert false, 'SD1.5 CN must be rejected for SDXL'
	}
	if _ := validate_classic_controlnet_arch(&sdxl_hdr, .sd15) {
		assert false, 'SDXL CN must be rejected for SD1.5'
	}
	if _ := validate_classic_controlnet_arch(&sdxl_meta_hdr, .sd15) {
		assert false, 'SDXL metadata CN must be rejected for SD1.5'
	}
	if _ := validate_classic_controlnet_arch(&conflict_hdr, .sdxl) {
		assert false, 'contradictory header must be rejected'
	}
	if _ := validate_classic_controlnet_arch(&bare_hdr, .sdxl) {
		assert false, 'unverifiable CN header must be rejected'
	}
	if _ := validate_classic_controlnet_arch(&flux_hdr, .sdxl) {
		assert false, 'flux1 CN must be rejected for SDXL'
	}

	// Active plan with mismatched CN fails closed inside resolve_live_unet_controlnets.
	bad_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				width:       1024
				height:      1024
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:  'sd15_cn'
						weight: 1.0
					},
				]
			},
		]
	}
	if _ := resolve_live_unet_controlnets(unsafe { nil }, tmp_dir, &bad_plan, .sdxl, unsafe { nil }) {
		assert false, 'expected arch mismatch to fail closed'
	}

	// Active plan with missing file fails closed.
	missing_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				width:       1024
				height:      1024
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:  'absent_cn'
						weight: 0.8
					},
				]
			},
		]
	}
	if _ := resolve_live_unet_controlnets(unsafe { nil }, tmp_dir, &missing_plan, .sdxl, unsafe { nil }) {
		assert false, 'expected missing CN file to fail closed'
	}

	// Non-CUDA build fails closed loudly when attempting to load a valid CN.
	$if !cuda ? {
		ok_plan := core.WorkflowPlan{
			stages: [
				core.WorkflowStage{
					width:       1024
					height:      1024
					steps:       4
					controlnets: [
						core.ControlNetUnit{
							model:  'sdxl_cn'
							weight: 0.9
						},
					]
				},
			]
		}
		if _ := resolve_live_unet_controlnets(unsafe { nil }, tmp_dir, &ok_plan, .sdxl, unsafe { nil }) {
			assert false, 'expected non-CUDA GPU CN load to fail closed'
		}
	}
}

// Scope: Header-only ControlNet arch classification, resize modes, enabled=false skip, and Canny threshold resolution.
// Targets: classify_controlnet_arch_from_path, resize_pixels_with_mode, effective_canny_thresholds, workflow disabled skip.
// Invariants: metadata precedence, exact crop/fill/just_resize output geometry, disabled units never fail or load weights.
fn test_controlnet_arch_classifier_resize_modes_and_disabled_skip() {
	tmp := os.join_path(os.temp_dir(), 'es_cn_cls_test_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	qwen_p := os.join_path(tmp, 'qwen_fun.safetensors')
	sdxl_p := os.join_path(tmp, 'sdxl_cn.safetensors')
	sd15_p := os.join_path(tmp, 'sd15_cn.safetensors')
	flux_p := os.join_path(tmp, 'flux_cn.safetensors')
	sd35_p := os.join_path(tmp, 'sd35_cn.safetensors')
	unk_p := os.join_path(tmp, 'unk_cn.safetensors')

	cnl_write_safetensors(qwen_p, [
		CnlTensorSpec{'control_img_in.weight', 'BF16', [i64(4), i64(129)], 4 * 129 * 2},
		CnlTensorSpec{'control_blocks.0.after_proj.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	cnl_write_safetensors(sdxl_p, [
		CnlTensorSpec{'label_emb.0.0.weight', 'F16', [i64(4), i64(4)], 32},
	], map[string]string{})
	cnl_write_safetensors(sd15_p, [
		CnlTensorSpec{'down_blocks.0.resnets.0.conv1.weight', 'F16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'controlnet_cond_embedding.conv_in.weight', 'F16', [i64(4), i64(4)], 32},
	], map[string]string{})
	cnl_write_safetensors(flux_p, [
		CnlTensorSpec{'double_blocks.0.img_attn.qkv.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	cnl_write_safetensors(sd35_p, [
		CnlTensorSpec{'joint_blocks.0.x_block.attn.qkv.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	cnl_write_safetensors(unk_p, [
		CnlTensorSpec{'mystery.weight', 'F16', [i64(4), i64(4)], 32},
	], map[string]string{})

	assert classify_controlnet_arch_from_path(qwen_p) == 'qwen_image_21'
	assert classify_controlnet_arch_from_path(sdxl_p) == 'sdxl'
	assert classify_controlnet_arch_from_path(sd15_p) == 'sd15'
	assert classify_controlnet_arch_from_path(flux_p) == 'flux1'
	assert classify_controlnet_arch_from_path(sd35_p) == 'sd35'
	assert classify_controlnet_arch_from_path(unk_p) == 'unknown'
	assert classify_controlnet_arch_from_path(os.join_path(tmp, 'missing.safetensors')) == 'unknown'

	// Resize modes on a 4x2 landscape RGB source into a 4x4 square target.
	mut src_px := []u8{len: 4 * 2 * 3}
	for i := 0; i < 4 * 2; i++ {
		src_px[i * 3] = 200
		src_px[i * 3 + 1] = 100
		src_px[i * 3 + 2] = 50
	}
	src := core.DecodedPixels{
		pixels:   src_px
		width:    4
		height:   2
		channels: 3
		mime:     'image/png'
	}
	cropped := imaging.resize_pixels_with_mode(&src, 4, 4, .crop)
	assert cropped.width == 4 && cropped.height == 4 && cropped.pixels[0] == 200
	filled := imaging.resize_pixels_with_mode(&src, 4, 4, .fill)
	assert filled.width == 4 && filled.height == 4
	// Top row is letterbox pad (0,0,0); center row has source color (200,100,50).
	assert filled.pixels[0] == 0 && filled.pixels[1] == 0 && filled.pixels[2] == 0
	assert filled.pixels[(2 * 4 + 2) * 3] == 200
	stretched := imaging.resize_pixels_with_mode(&src, 4, 4, .just_resize)
	assert stretched.width == 4 && stretched.height == 4 && stretched.pixels[0] == 200

	// Disabled unit skips validation, produces zero effective weight, and is dropped by workflow planner.
	disabled := core.ControlNetUnit{
		model:   ''
		enabled: false
		weight:  1.0
	}
	core.validate_controlnet_unit(disabled, .qwen_image_21)!
	assert core.controlnet_effective_weight(&disabled, 0.5, 0, 8) == 0.0
	assert core.parse_control_mode('controlnet')! == .control_priority
	assert core.parse_control_resize_mode('fill')! == .fill
	assert core.parse_control_resize_mode('just_resize')! == .just_resize
	plan := build_workflow_plan(core.ImageGenRequest{
		prompt:      'test'
		width:       512
		height:      512
		steps:       4
		controlnets: [disabled]
	}, .qwen_image_21)!
	assert plan.stages[0].controlnets.len == 0
	assert (resolve_live_unet_controlnets(unsafe { nil }, '', &plan, .sdxl, unsafe { nil })!).len == 0

	// Canny threshold precedence + [0,255] normalization.
	u_norm := core.ControlNetUnit{
		preprocessor_low:  51.0
		preprocessor_high: 153.0
	}
	lo, hi := core.effective_canny_thresholds(&u_norm)
	assert math.abs(f64(lo) - 0.2) < 1e-3 && math.abs(f64(hi) - 0.6) < 1e-3
}

fn test_gfl_lookup_loras_keyed_not_shape_only_and_classic_cn_cache_hit() {
	// Fix 2: FLUX LoRA lookup matches canonical layer keys only, never by shape alone.
	ad_b0 := gpu_weights.GpuLoraAdapter{
		a_mat:   voidptr(u64(0x1001))
		b_mat:   voidptr(u64(0x1002))
		in_dim:  3072
		out_dim: 9216
		rank:    16
		scale:   0.75
	}
	ad_b1 := gpu_weights.GpuLoraAdapter{
		a_mat:   voidptr(u64(0x2001))
		b_mat:   voidptr(u64(0x2002))
		in_dim:  3072
		out_dim: 9216
		rank:    16
		scale:   0.5
	}
	by_key := {
		'double_blocks.0.img_attn.qkv': [ad_b0]
		'double_blocks.1.img_attn.qkv': [ad_b1]
	}
	hit0 := gpu_sd_flux.gfl_lookup_loras(by_key, ['double_blocks.0.img_attn.qkv'], 3072, 9216)
	assert hit0.len == 1 && hit0[0].scale == f32(0.75)
	hit2 := gpu_sd_flux.gfl_lookup_loras(by_key, ['double_blocks.2.img_attn.qkv'], 3072, 9216)
	assert hit2.len == 0
	// Epoch changes when key changes even for identical adapter pointers/shapes.
	ep_a := gpu_sd_flux.gfl_flux_kv_lora_epoch({
		'double_blocks.0.img_attn.qkv': [ad_b0]
	})
	ep_b := gpu_sd_flux.gfl_flux_kv_lora_epoch({
		'double_blocks.1.img_attn.qkv': [ad_b0]
	})
	assert ep_a != ep_b

	// Fix 7a: Classic ControlNet cached resolver reuses resident entry in eng.gpu_controlnet_cache.
	tmp_dir := os.join_path(os.temp_dir(), 'esv_cn_cache_hit_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	cn_file := os.join_path(tmp_dir, 'sdxl_canny.safetensors')
	cnl_write_safetensors(cn_file, [
		CnlTensorSpec{
			name:  'controlnet_cond_embedding.conv_in.weight'
			dtype: 'BF16'
			shape: [i64(4), 3, 3, 3]
			bytes: 4 * 3 * 3 * 3 * 2
		},
		CnlTensorSpec{
			name:  'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'BF16'
			shape: [i64(4), 2048]
			bytes: 4 * 2048 * 2
		},
	], map[string]string{})
	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir:         tmp_dir
		controlnet_cache_bytes: 1024 * 1024
	})
	eng.gpu_controlnet_cache['sdxl_canny'] = &gpu_weights.GpuModelWeights{
		arch:             .sdxl
		total_vram_bytes: 1024
	}
	plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						model:   'sdxl_canny'
						enabled: true
						weight:  0.8
					},
				]
			},
		]
	}
	cns := resolve_live_unet_controlnets(&eng, tmp_dir, &plan, .sdxl, unsafe { nil }) or {
		panic('expected cache hit to succeed without reload: ${err}')
	}
	assert cns.len == 1 && cns[0].name == 'sdxl_canny' && cns[0].weights != unsafe { nil }
	cached_canny := eng.gpu_controlnet_cache['sdxl_canny'] or { panic('missing cached sdxl_canny') }
	assert voidptr(cns[0].weights) == voidptr(cached_canny)
	assert eng.controlnet_seq == 1
	assert 'sdxl_canny' in eng.controlnet_lru

	// Multi-ControlNet regression: two cached ControlNets must resolve to distinct
	// heap pointers matching gpu_controlnet_cache (zero stack-copy dangling/aliasing).
	cnl_write_safetensors(os.join_path(tmp_dir, 'sdxl_depth.safetensors'), [
		CnlTensorSpec{
			name:  'controlnet_cond_embedding.conv_in.weight'
			dtype: 'BF16'
			shape: [i64(4), 3, 3, 3]
			bytes: 4 * 3 * 3 * 3 * 2
		},
		CnlTensorSpec{
			name:  'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'BF16'
			shape: [i64(4), 2048]
			bytes: 4 * 2048 * 2
		},
	], map[string]string{})
	eng.gpu_controlnet_cache['sdxl_depth'] = &gpu_weights.GpuModelWeights{
		arch:             .sdxl
		total_vram_bytes: 2048
	}
	plan_multi := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						model:   'sdxl_canny'
						enabled: true
						weight:  0.8
					},
					core.ControlNetUnit{
						model:   'sdxl_depth'
						enabled: true
						weight:  0.5
					},
				]
			},
		]
	}
	cns_multi := resolve_live_unet_controlnets(&eng, tmp_dir, &plan_multi, .sdxl, unsafe { nil }) or {
		panic('expected multi-CN cache hit to succeed: ${err}')
	}
	assert cns_multi.len == 2
	cached_depth := eng.gpu_controlnet_cache['sdxl_depth'] or { panic('missing cached sdxl_depth') }
	assert voidptr(cns_multi[0].weights) != voidptr(cns_multi[1].weights)
	assert voidptr(cns_multi[0].weights) == voidptr(cached_canny)
	assert voidptr(cns_multi[1].weights) == voidptr(cached_depth)
	assert cns_multi[0].weights.total_vram_bytes == 1024
	assert cns_multi[1].weights.total_vram_bytes == 2048

	// Boundary checks for is_ascii_digits ('0', '9', '/', ':', '') and track_max_bf16_tensor_bytes.
	assert core.is_ascii_digits('0')
	assert core.is_ascii_digits('9')
	assert core.is_ascii_digits('019')
	assert !core.is_ascii_digits('')
	assert !core.is_ascii_digits('/')
	assert !core.is_ascii_digits(':')
	assert !core.is_ascii_digits('9a')
	assert track_max_bf16_tensor_bytes(100, 'BF16', 200) == 200
	assert track_max_bf16_tensor_bytes(200, 'BF16', 100) == 200
	assert track_max_bf16_tensor_bytes(200, 'BF16', 200) == 200
	assert track_max_bf16_tensor_bytes(100, 'F32', 500) == 100
	assert track_max_bf16_tensor_bytes(100, 'F16', 500) == 100
}

// Scope: CPU fail-closed guard test for empty EXL3 prefix in SD3.5 ControlNet loader.
// Targets: load_gpu_sd35_controlnet_weights.
// Invariants: A '.trellis' tensor with empty prefix fails closed before any GPU allocation.
fn test_sd35_controlnet_rejects_empty_exl3_prefix() {
	tmp := os.join_path(os.temp_dir(), 'esv_sd35_empty_pfx_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	p := os.join_path(tmp, 'empty_pfx.safetensors')
	cnl_write_safetensors(p, [
		CnlTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'joint_blocks.0.attn.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'.trellis', 'U16', [i64(4)], 8},
	], map[string]string{})
	mut got_err := ''
	load_gpu_sd35_controlnet_weights(p, unsafe { nil }) or { got_err = err.msg() }
	assert got_err.contains('empty EXL3 layer prefix'), 'expected empty EXL3 prefix guard, got: ${got_err}'
}

// Scope: Quant-stripped stem resolution, symlinked allowed_model_roots, and ambiguous stem rejection.
// Targets: resolve_controlnet_safetensors_path.
// Invariants: Unique quant-stem matches resolve cleanly across allowed roots; ambiguous stems and escaping symlinks fail closed.
fn test_controlnet_quant_stem_resolution_and_allowed_roots() ! {
	tmp_root := os.join_path(os.temp_dir(), 'esv_cn_stem_res_${os.getpid()}')
	cn_dir := os.join_path(tmp_root, 'controlnets')
	ext_dir := os.join_path(tmp_root, 'ext_models')
	os.rmdir_all(tmp_root) or {}
	os.mkdir_all(cn_dir)!
	os.mkdir_all(ext_dir)!
	prev_roots := media.allowed_model_roots()
	media.configure_allowed_model_roots(ext_dir)
	defer {
		media.configure_allowed_model_roots(prev_roots.join(','))
		os.rmdir_all(tmp_root) or {}
	}

	target_f := os.join_path(ext_dir, 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors')
	os.write_file(target_f, 'x')!
	link_f := os.join_path(cn_dir, 'Qwen-Image-2.1-Fun-Controlnet-Union-EXL3-5bit.safetensors')
	os.symlink(target_f, link_f)!

	// Resolves bare stem, case-insensitive stem, and different quant tag suffix via ES_ALLOWED_MODEL_ROOTS.
	resolved := resolve_controlnet_safetensors_path(cn_dir, 'Qwen-Image-2.1-Fun-Controlnet-Union')!
	assert resolved == os.real_path(target_f)
	resolved_ci := resolve_controlnet_safetensors_path(cn_dir, 'qwen-image-2.1-fun-controlnet-union')!
	assert resolved_ci == os.real_path(target_f)
	resolved_alt := resolve_controlnet_safetensors_path(cn_dir, 'Qwen-Image-2.1-Fun-Controlnet-Union-BF16')!
	assert resolved_alt == os.real_path(target_f)

	// Ambiguous quant-stem files fail closed.
	os.write_file(os.join_path(cn_dir, 'Dup-CN-EXL3-4bit.safetensors'), 'a')!
	os.write_file(os.join_path(cn_dir, 'Dup-CN-EXL3-5bit.safetensors'), 'b')!
	mut amb_err := ''
	resolve_controlnet_safetensors_path(cn_dir, 'Dup-CN') or { amb_err = err.msg() }
	assert amb_err.contains('ambiguous'), 'expected ambiguous error, got: ${amb_err}'
}

fn test_resolve_live_qwen_controlnet_guards() ! {
	mut eng := DiffusionEngine{}
	mut rt := gpu_pipeline.GpuQwenImageRuntime{}

	// nil plan returns false without error.
	assert !resolve_live_qwen_controlnet(mut eng, mut rt, unsafe { nil })!

	// Non-nil plan with disabled / zero-weight units returns false.
	inactive_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						enabled: false
						weight:  1.0
						model:   'cn_a'
					},
					core.ControlNetUnit{
						enabled: true
						weight:  0.0
						model:   'cn_b'
					},
				]
			},
		]
	}
	assert !resolve_live_qwen_controlnet(mut eng, mut rt, &inactive_plan)!

	// Enabled unit missing model name fails closed.
	missing_model_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						enabled: true
						weight:  1.0
						model:   '   '
					},
				]
			},
		]
	}
	mut missing_err := ''
	_ = resolve_live_qwen_controlnet(mut eng, mut rt, &missing_model_plan) or {
		missing_err = err.msg()
		false
	}
	assert missing_err.contains('missing model name'), 'unexpected error: ${missing_err}'

	// Two distinct active models fail closed.
	distinct_plan := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						enabled: true
						weight:  0.8
						model:   'cn_one'
					},
					core.ControlNetUnit{
						enabled: true
						weight:  0.5
						model:   'cn_two'
					},
				]
			},
		]
	}
	mut distinct_err := ''
	_ = resolve_live_qwen_controlnet(mut eng, mut rt, &distinct_plan) or {
		distinct_err = err.msg()
		false
	}
	assert distinct_err.contains('one active ControlNet model per request'), 'unexpected error: ${distinct_err}'
}
