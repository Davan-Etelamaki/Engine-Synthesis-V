// Unit tests for Classic/SD3.5 ControlNet safetensors resolution and loading
// plus GPU LoRA BF16 normalization: Diffusers key normalization, strict path
// confinement, SD1.5/SDXL/SD3.5 arch fail-closed validation, EXL3/EOF/duplicate
// rejection, GPU upload + D2H numerical parity, and cleanup via free_gpu_weights.
module diffusion

import cuda
import encoding.binary
import math
import os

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
	assert normalize_classic_controlnet_key('controlnet_cond_embedding.conv_in.weight') == 'cond_embed_convs.0.weight'
	assert normalize_classic_controlnet_key('controlnet_cond_embedding.conv_in.bias') == 'cond_embed_convs.0.bias'
	for i in 0 .. 6 {
		src := 'controlnet_cond_embedding.blocks.${i}.weight'
		exp := 'cond_embed_convs.${i + 1}.weight'
		assert normalize_classic_controlnet_key(src) == exp
		assert normalize_classic_controlnet_key(exp) == exp
	}
	assert normalize_classic_controlnet_key('controlnet_cond_embedding.conv_out.weight') == 'cond_embed_convs.7.weight'

	// Zero convs and down/mid block mappings expected by gpu_controlnet_sd_forward.
	assert normalize_classic_controlnet_key('controlnet_down_blocks.0.weight') == 'down_zero_convs.0.weight'
	assert normalize_classic_controlnet_key('controlnet_down_blocks.11.bias') == 'down_zero_convs.11.bias'
	assert normalize_classic_controlnet_key('controlnet_mid_block.weight') == 'mid_zero_conv.weight'
	assert normalize_classic_controlnet_key('controlnet_mid_block.bias') == 'mid_zero_conv.bias'
	assert normalize_classic_controlnet_key('down_blocks.0.downsamplers.0.conv.weight') == 'down_blocks.0.downsample.weight'
	assert normalize_classic_controlnet_key('down_blocks.1.resnets.0.time_emb_proj.weight') == 'down_blocks.1.resnets.0.time_proj.weight'
	assert normalize_classic_controlnet_key('mid_block.resnets.0.time_emb_proj.bias') == 'mid_block.resnet1.time_proj.bias'
	assert normalize_classic_controlnet_key('mid_block.resnet1.time_emb_proj.weight') == 'mid_block.resnet1.time_proj.weight'
	assert normalize_classic_controlnet_key('mid_block.resnets.1.conv2.weight') == 'mid_block.resnet2.conv2.weight'
	assert normalize_classic_controlnet_key('mid_block.attentions.0.transformer_blocks.0.attn1.to_out.0.weight') == 'mid_block.attentions.0.transformer_blocks.0.attn1.to_out.weight'
	assert normalize_classic_controlnet_key('down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.0.bias') == 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_out.bias'
	assert normalize_classic_controlnet_key('down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.proj.weight') == 'down_blocks.1.attentions.0.transformer_blocks.0.ff.net.0.weight'

	// Preserved top-level namespaces.
	assert normalize_classic_controlnet_key('conv_in.weight') == 'conv_in.weight'
	assert normalize_classic_controlnet_key('time_embedding.linear_1.weight') == 'time_embedding.linear_1.weight'
	assert normalize_classic_controlnet_key('add_embedding.linear_1.weight') == 'add_embedding.linear_1.weight'
	assert normalize_classic_controlnet_key('controlnet.conv_in.weight') == 'conv_in.weight'

	// EXL3 5-bit suffixes preserved verbatim (both q_weight/su/sv and trellis/suh/svh/mcg/mul1).
	for sfx in ['.q_weight', '.su', '.sv', '.trellis', '.suh', '.svh', '.mcg', '.mul1', '.bias'] {
		src := 'down_blocks.2.attentions.0.transformer_blocks.0.attn2.to_out.0${sfx}'
		exp := 'down_blocks.2.attentions.0.transformer_blocks.0.attn2.to_out${sfx}'
		assert normalize_classic_controlnet_key(src) == exp
		assert normalize_classic_controlnet_key(exp) == exp
		z_src := 'controlnet_down_blocks.3${sfx}'
		z_exp := 'down_zero_convs.3${sfx}'
		assert normalize_classic_controlnet_key(z_src) == z_exp
		m_src := 'controlnet_mid_block${sfx}'
		m_exp := 'mid_zero_conv${sfx}'
		assert normalize_classic_controlnet_key(m_src) == m_exp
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
	empty_plan := WorkflowPlan{
		stages: [WorkflowStage{
			width:  512
			height: 512
			steps:  4
		}]
	}
	res_empty := resolve_live_unet_controlnets(unsafe { nil }, '', &empty_plan, .sdxl, unsafe { nil })!
	assert res_empty.len == 0

	zero_plan := WorkflowPlan{
		stages: [
			WorkflowStage{
				width:       512
				height:      512
				steps:       4
				controlnets: [
					ControlNetUnit{
						model:  'nonexistent-cn'
						weight: 0.0
					},
				]
			},
		]
	}
	res_zero := resolve_live_unet_controlnets(unsafe { nil }, '', &zero_plan, .sd15, unsafe { nil })!
	assert res_zero.len == 0

	nan_plan := WorkflowPlan{
		stages: [
			WorkflowStage{
				width:       512
				height:      512
				steps:       4
				controlnets: [
					ControlNetUnit{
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
	mut empty_cns := []GpuClassicControlNet{}
	free_live_unet_controlnets(mut empty_cns, unsafe { nil })
	assert empty_cns.len == 0

	mut nil_weight_cns := [
		GpuClassicControlNet{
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
	mut non_nil_w := GpuModelWeights{
		dense_tensors: {
			'stub.weight': GpuTensorBuf{
				name: 'stub.weight'
			}
		}
	}
	mut live_cns := [
		GpuClassicControlNet{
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

	sd15_hdr := read_safetensors_header(sd15_p)!
	sdxl_hdr := read_safetensors_header(sdxl_p)!
	sdxl_meta_hdr := read_safetensors_header(sdxl_meta_p)!
	conflict_hdr := read_safetensors_header(conflict_p)!
	bare_hdr := read_safetensors_header(bare_p)!
	flux_hdr := read_safetensors_header(flux_meta_p)!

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
	bad_plan := WorkflowPlan{
		stages: [
			WorkflowStage{
				width:       1024
				height:      1024
				steps:       4
				controlnets: [
					ControlNetUnit{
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
	missing_plan := WorkflowPlan{
		stages: [
			WorkflowStage{
				width:       1024
				height:      1024
				steps:       4
				controlnets: [
					ControlNetUnit{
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
		ok_plan := WorkflowPlan{
			stages: [
				WorkflowStage{
					width:       1024
					height:      1024
					steps:       4
					controlnets: [
						ControlNetUnit{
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
	src := DecodedPixels{
		pixels:   src_px
		width:    4
		height:   2
		channels: 3
		mime:     'image/png'
	}
	cropped := resize_pixels_with_mode(&src, 4, 4, .crop)
	assert cropped.width == 4 && cropped.height == 4 && cropped.pixels[0] == 200
	filled := resize_pixels_with_mode(&src, 4, 4, .fill)
	assert filled.width == 4 && filled.height == 4
	// Top row is letterbox pad (0,0,0); center row has source color (200,100,50).
	assert filled.pixels[0] == 0 && filled.pixels[1] == 0 && filled.pixels[2] == 0
	assert filled.pixels[(2 * 4 + 2) * 3] == 200
	stretched := resize_pixels_with_mode(&src, 4, 4, .just_resize)
	assert stretched.width == 4 && stretched.height == 4 && stretched.pixels[0] == 200

	// Disabled unit skips validation, produces zero effective weight, and is dropped by workflow planner.
	disabled := ControlNetUnit{
		model:   ''
		enabled: false
		weight:  1.0
	}
	validate_controlnet_unit(disabled, .qwen_image_21)!
	assert controlnet_effective_weight(&disabled, 0.5, 0, 8) == 0.0
	assert parse_control_mode('controlnet')! == .control_priority
	assert parse_control_resize_mode('fill')! == .fill
	assert parse_control_resize_mode('just_resize')! == .just_resize
	plan := build_workflow_plan(ImageGenRequest{
		prompt:      'test'
		width:       512
		height:      512
		steps:       4
		controlnets: [disabled]
	}, .qwen_image_21)!
	assert plan.stages[0].controlnets.len == 0
	assert (resolve_live_unet_controlnets(unsafe { nil }, '', &plan, .sdxl, unsafe { nil })!).len == 0

	// Canny threshold precedence + [0,255] normalization.
	u_norm := ControlNetUnit{
		preprocessor_low:  51.0
		preprocessor_high: 153.0
	}
	lo, hi := effective_canny_thresholds(&u_norm)
	assert math.abs(f64(lo) - 0.2) < 1e-3 && math.abs(f64(hi) - 0.6) < 1e-3
}

fn test_gfl_lookup_loras_keyed_not_shape_only_and_classic_cn_cache_hit() {
	// Fix 2: FLUX LoRA lookup matches canonical layer keys only, never by shape alone.
	ad_b0 := GpuLoraAdapter{
		a_mat:   voidptr(u64(0x1001))
		b_mat:   voidptr(u64(0x1002))
		in_dim:  3072
		out_dim: 9216
		rank:    16
		scale:   0.75
	}
	ad_b1 := GpuLoraAdapter{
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
	hit0 := gfl_lookup_loras(by_key, ['double_blocks.0.img_attn.qkv'], 3072, 9216)
	assert hit0.len == 1 && hit0[0].scale == f32(0.75)
	hit2 := gfl_lookup_loras(by_key, ['double_blocks.2.img_attn.qkv'], 3072, 9216)
	assert hit2.len == 0
	// Epoch changes when key changes even for identical adapter pointers/shapes.
	ep_a := gfl_flux_kv_lora_epoch({
		'double_blocks.0.img_attn.qkv': [ad_b0]
	})
	ep_b := gfl_flux_kv_lora_epoch({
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
	eng.gpu_controlnet_cache['sdxl_canny'] = GpuModelWeights{
		arch:             .sdxl
		total_vram_bytes: 1024
	}
	plan := WorkflowPlan{
		stages: [
			WorkflowStage{
				controlnets: [
					ControlNetUnit{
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
	assert eng.controlnet_seq == 1
	assert 'sdxl_canny' in eng.controlnet_lru

	// Boundary checks for is_ascii_digits ('0', '9', '/', ':', '') and track_max_bf16_tensor_bytes.
	assert is_ascii_digits('0')
	assert is_ascii_digits('9')
	assert is_ascii_digits('019')
	assert !is_ascii_digits('')
	assert !is_ascii_digits('/')
	assert !is_ascii_digits(':')
	assert !is_ascii_digits('9a')
	assert track_max_bf16_tensor_bytes(100, 'BF16', 200) == 200
	assert track_max_bf16_tensor_bytes(200, 'BF16', 100) == 200
	assert track_max_bf16_tensor_bytes(200, 'BF16', 200) == 200
	assert track_max_bf16_tensor_bytes(100, 'F32', 500) == 100
	assert track_max_bf16_tensor_bytes(100, 'F16', 500) == 100
}

struct CnlRawTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn cnl_write_safetensors_with_data(path string, tensors []CnlRawTensor, meta map[string]string) {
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
		end := offset + u64(t.data.len)
		parts << '"${t.name}":{"dtype":"${t.dtype}","shape":[${s_parts.join(',')}],"data_offsets":[${offset},${end}]}'
		offset = end
	}
	hdr_bytes := '{${parts.join(',')}}'.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut out := []u8{len: 8 + hdr_bytes.len + int(offset)}
	binary.little_endian_put_u64(mut out[..8], hdr_len)
	for i, b in hdr_bytes {
		out[8 + i] = b
	}
	mut pos := 8 + hdr_bytes.len
	for t in tensors {
		for b in t.data {
			out[pos] = b
			pos++
		}
	}
	os.write_file_array(path, out) or { panic(err) }
}

fn cnl_f32_to_bf16_u16(v f32) u16 {
	bits := math.f32_bits(v)
	// IEEE-754 round-to-nearest-even from FP32 to BF16.
	lsb := (bits >> 16) & u32(1)
	return u16((bits + u32(0x7fff) + lsb) >> 16)
}

fn cnl_bf16_u16_to_f32(b u16) f32 {
	return math.f32_from_bits(u32(b) << 16)
}

fn cnl_f32_to_f16_u16(v f32) u16 {
	bits := math.f32_bits(v)
	sign := u16((bits >> 16) & u32(0x8000))
	exp := int((bits >> 23) & u32(0xff)) - 127 + 15
	frac := bits & u32(0x007fffff)
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | u16(0x7c00)
	}
	return sign | u16(exp << 10) | u16(frac >> 13)
}

// Scope: Direct unit and GPU tests for load_gpu_classic_controlnet_weights.
// Targets: load_gpu_classic_controlnet_weights.
// Invariants: Reject missing/corrupt/mismatched-arch/unsupported-EXL3/empty-prefix/incomplete-EXL3/
// truncated-EOF/duplicate-normalized-key files; on CUDA verify exact key normalization, VRAM/workspace
// accounting, D2H payload parity, and clean rollback/free.
fn test_load_gpu_classic_controlnet_weights_validation_and_gpu() {
	tmp := os.join_path(os.temp_dir(), 'esv_classic_cn_load_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Missing file and corrupt header fail closed.
	if _ := load_gpu_classic_controlnet_weights(os.join_path(tmp, 'missing.safetensors'),
		.sdxl, unsafe { nil })
	{
		assert false, 'missing classic CN file must fail'
	}
	corrupt_p := os.join_path(tmp, 'corrupt.safetensors')
	os.write_file_array(corrupt_p, [u8(0xff), 0x00, 0x01]) or { panic(err) }
	if _ := load_gpu_classic_controlnet_weights(corrupt_p, .sdxl, unsafe { nil }) {
		assert false, 'corrupt classic CN header must fail'
	}

	// 2. Arch mismatch fails closed.
	sd15_p := os.join_path(tmp, 'sd15_only.safetensors')
	cnl_write_safetensors(sd15_p, [
		CnlTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 'F16', [
			i64(2),
			i64(768),
		], 2 * 768 * 2},
	], map[string]string{})
	if _ := load_gpu_classic_controlnet_weights(sd15_p, .sdxl, unsafe { nil }) {
		assert false, 'SD1.5 classic CN loaded as SDXL must fail'
	}

	// 3. Unsupported EXL3 .q_weight suffix fails closed.
	bad_exl3_p := os.join_path(tmp, 'bad_qweight.safetensors')
	cnl_write_safetensors(bad_exl3_p, [
		CnlTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
		CnlTensorSpec{'down_blocks.0.resnets.0.conv1.q_weight', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	load_gpu_classic_controlnet_weights(bad_exl3_p, .sdxl, unsafe { nil }) or {
		assert err.msg().contains('unsupported EXL3 tensor layout'), 'unexpected err: ${err}'
	}
	if _ := load_gpu_classic_controlnet_weights(bad_exl3_p, .sdxl, unsafe { nil }) {
		assert false, 'unsupported .q_weight layout must fail'
	}

	// 4. Empty EXL3 prefix ('.trellis') fails closed with exact guard message.
	empty_pfx_p := os.join_path(tmp, 'empty_exl3_pfx.safetensors')
	cnl_write_safetensors(empty_pfx_p, [
		CnlTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
		CnlTensorSpec{'.trellis', 'U16', [i64(4)], 8},
	], map[string]string{})
	mut classic_empty_pfx_err := ''
	load_gpu_classic_controlnet_weights(empty_pfx_p, .sdxl, unsafe { nil }) or {
		classic_empty_pfx_err = err.msg()
	}
	assert classic_empty_pfx_err.contains('empty EXL3 layer prefix'), 'expected empty EXL3 prefix guard, got: ${classic_empty_pfx_err}'

	// 5. Incomplete EXL3 triplet (missing .suh/.svh) fails closed before GPU upload.
	inc_exl3_p := os.join_path(tmp, 'incomplete_exl3.safetensors')
	cnl_write_safetensors(inc_exl3_p, [
		CnlTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
		CnlTensorSpec{'down_blocks.0.resnets.0.conv1.trellis', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _ := load_gpu_classic_controlnet_weights(inc_exl3_p, .sdxl, unsafe { nil }) {
		assert false, 'incomplete EXL3 triplet must fail'
	}

	// 6. Truncated file (data_offsets past EOF) fails closed.
	trunc_p := os.join_path(tmp, 'trunc_sdxl.safetensors')
	cnl_write_safetensors(trunc_p, [
		CnlTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(2), i64(2816)], 2 * 2816 * 2},
	], map[string]string{})
	raw_trunc := os.read_bytes(trunc_p) or { panic(err) }
	os.write_file_array(trunc_p, raw_trunc[..raw_trunc.len - 16]) or { panic(err) }
	if _ := load_gpu_classic_controlnet_weights(trunc_p, .sdxl, unsafe { nil }) {
		assert false, 'truncated classic CN payload must fail'
	}

	// 7. Valid structured Diffusers-keyed SDXL ControlNet + duplicate normalized key case.
	mut cond_payload := []u8{len: 8 * 2}
	for i in 0 .. 8 {
		binary.little_endian_put_u16(mut cond_payload[i * 2..i * 2 + 2], cnl_f32_to_bf16_u16(f32(i +
			1) * 0.5))
	}
	mut mid_payload := []u8{len: 4 * 2}
	for i in 0 .. 4 {
		binary.little_endian_put_u16(mut mid_payload[i * 2..i * 2 + 2], cnl_f32_to_f16_u16(f32(i) - 1.5))
	}
	valid_sdxl_p := os.join_path(tmp, 'valid_sdxl.safetensors')
	cnl_write_safetensors_with_data(valid_sdxl_p, [
		CnlRawTensor{
			name:  'controlnet_cond_embedding.conv_in.weight'
			dtype: 'BF16'
			shape: [i64(2), 4]
			data:  cond_payload
		},
		CnlRawTensor{
			name:  'controlnet_mid_block.weight'
			dtype: 'F16'
			shape: [i64(2), 2]
			data:  mid_payload
		},
		CnlRawTensor{
			name:  'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(1), 2048]
			data:  []u8{len: 2048 * 2, init: u8(0x3c)}
		},
	], map[string]string{})

	dup_norm_p := os.join_path(tmp, 'dup_norm_sdxl.safetensors')
	cnl_write_safetensors_with_data(dup_norm_p, [
		CnlRawTensor{
			name:  'controlnet_mid_block.weight'
			dtype: 'BF16'
			shape: [i64(2), 2]
			data:  mid_payload
		},
		CnlRawTensor{
			name:  'mid_zero_conv.weight'
			dtype: 'BF16'
			shape: [i64(2), 2]
			data:  mid_payload
		},
		CnlRawTensor{
			name:  'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight'
			dtype: 'F16'
			shape: [i64(1), 2048]
			data:  []u8{len: 2048 * 2, init: u8(0x3c)}
		},
	], map[string]string{})

	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		defer {
			cuda.stream_destroy(stream)
		}
		mut w := load_gpu_classic_controlnet_weights(valid_sdxl_p, .sdxl, stream) or {
			panic('expected valid SDXL classic CN load to succeed on CUDA: ${err}')
		}
		defer {
			free_gpu_weights(mut w)
		}
		assert w.arch == .sdxl
		assert 'cond_embed_convs.0.weight' in w.dense_tensors
		assert 'mid_zero_conv.weight' in w.dense_tensors
		assert 'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight' in w.dense_tensors
		assert w.dense_tensors.len == 3
		cond_t := w.dense_tensors['cond_embed_convs.0.weight'] or {
			panic('missing cond_embed_convs.0.weight')
		}
		assert cond_t.dtype == 'BF16' && cond_t.bytes == u64(cond_payload.len)
		assert cond_t.shape == [i64(2), 4]
		assert w.workspace_bytes >= u64(cond_payload.len)
		expected_data_bytes := u64(cond_payload.len + mid_payload.len + 2048 * 2)
		assert w.total_vram_bytes >= expected_data_bytes
		// D2H byte-exact readback verification.
		mut got := []u8{len: cond_payload.len}
		assert cuda.memcpy_async(unsafe { voidptr(got.data) }, cond_t.dev_ptr, u64(cond_payload.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.stream_synchronize(stream) == 0
		assert got == cond_payload

		// Duplicate normalized dense keys must fail closed with rollback.
		if _ := load_gpu_classic_controlnet_weights(dup_norm_p, .sdxl, stream) {
			assert false, 'duplicate normalized dense key must fail closed'
		}
	} $else {
		if _ := load_gpu_classic_controlnet_weights(valid_sdxl_p, .sdxl, unsafe { nil }) {
			assert false, 'classic CN GPU upload must fail closed in CPU stub build'
		}
	}
}

// Scope: Direct unit and GPU tests for load_gpu_sd35_controlnet_weights.
// Targets: load_gpu_sd35_controlnet_weights.
// Invariants: Reject missing/corrupt/wrong-arch/missing-control-proj/zero-blocks/unsupported-EXL3/
// empty-prefix/incomplete-EXL3/truncated files; on CUDA verify Diffusers->native key normalization,
// exact num_blocks return, D2H payload parity, and clean free.
fn test_load_gpu_sd35_controlnet_weights_validation_and_gpu() {
	tmp := os.join_path(os.temp_dir(), 'esv_sd35_cn_load_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}

	// 1. Missing and corrupt files fail closed.
	if _, _ := load_gpu_sd35_controlnet_weights(os.join_path(tmp, 'missing.safetensors'),
		unsafe { nil })
	{
		assert false, 'missing SD3.5 CN file must fail'
	}
	corrupt_p := os.join_path(tmp, 'corrupt.safetensors')
	os.write_file_array(corrupt_p, [u8(1), 2, 3, 4]) or { panic(err) }
	if _, _ := load_gpu_sd35_controlnet_weights(corrupt_p, unsafe { nil }) {
		assert false, 'corrupt SD3.5 CN header must fail'
	}

	// 2. Wrong metadata arch fails closed.
	wrong_arch_p := os.join_path(tmp, 'wrong_arch.safetensors')
	cnl_write_safetensors(wrong_arch_p, [
		CnlTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'transformer_blocks.0.attn.weight', 'BF16', [i64(4), i64(4)], 32},
	], {
		'exl3_arch': 'sdxl'
	})
	if _, _ := load_gpu_sd35_controlnet_weights(wrong_arch_p, unsafe { nil }) {
		assert false, 'wrong arch metadata must fail SD3.5 CN load'
	}

	// 3. Missing control_proj / pos_embed.proj fails closed.
	no_proj_p := os.join_path(tmp, 'no_proj.safetensors')
	cnl_write_safetensors(no_proj_p, [
		CnlTensorSpec{'joint_blocks.0.x_block.attn.qkv.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _, _ := load_gpu_sd35_controlnet_weights(no_proj_p, unsafe { nil }) {
		assert false, 'missing control_proj must fail SD3.5 CN load'
	}

	// 4. Zero joint_blocks / zero_out_projs fails closed.
	no_blocks_p := os.join_path(tmp, 'no_blocks.safetensors')
	cnl_write_safetensors(no_blocks_p, [
		CnlTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _, _ := load_gpu_sd35_controlnet_weights(no_blocks_p, unsafe { nil }) {
		assert false, 'zero joint_blocks must fail SD3.5 CN load'
	}

	// 5. Unsupported EXL3 .q_weight, empty prefix, and incomplete triplet fail closed.
	bad_exl3_p := os.join_path(tmp, 'bad_exl3.safetensors')
	cnl_write_safetensors(bad_exl3_p, [
		CnlTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'transformer_blocks.0.attn.q_weight', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	mut sd35_bad_exl3_err := ''
	load_gpu_sd35_controlnet_weights(bad_exl3_p, unsafe { nil }) or {
		sd35_bad_exl3_err = err.msg()
	}
	assert sd35_bad_exl3_err.contains('unsupported EXL3 tensor layout'), 'expected unsupported EXL3 layout guard, got: ${sd35_bad_exl3_err}'

	empty_pfx_p := os.join_path(tmp, 'empty_pfx.safetensors')
	cnl_write_safetensors(empty_pfx_p, [
		CnlTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'joint_blocks.0.attn.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'.trellis', 'U16', [i64(4)], 8},
	], map[string]string{})
	mut sd35_empty_pfx_err := ''
	load_gpu_sd35_controlnet_weights(empty_pfx_p, unsafe { nil }) or {
		sd35_empty_pfx_err = err.msg()
	}
	assert sd35_empty_pfx_err.contains('empty EXL3 layer prefix'), 'expected empty EXL3 prefix guard, got: ${sd35_empty_pfx_err}'

	inc_exl3_p := os.join_path(tmp, 'inc_exl3.safetensors')
	cnl_write_safetensors(inc_exl3_p, [
		CnlTensorSpec{'pos_embed.proj.weight', 'BF16', [i64(4), i64(4)], 32},
		CnlTensorSpec{'joint_blocks.0.attn.trellis', 'U16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _, _ := load_gpu_sd35_controlnet_weights(inc_exl3_p, unsafe { nil }) {
		assert false, 'incomplete EXL3 triplet must fail SD3.5 CN load'
	}

	// 6. Valid Diffusers-keyed SD3.5 ControlNet (3 blocks: indices 0..2).
	mut proj_payload := []u8{len: 8 * 2}
	for i in 0 .. 8 {
		binary.little_endian_put_u16(mut proj_payload[i * 2..i * 2 + 2], cnl_f32_to_bf16_u16(f32(i) - 2.0))
	}
	blk_payload := []u8{len: 4 * 2, init: u8(0x3f)}
	valid_sd35_p := os.join_path(tmp, 'valid_sd35.safetensors')
	cnl_write_safetensors_with_data(valid_sd35_p, [
		CnlRawTensor{
			name:  'controlnet.pos_embed.proj.weight'
			dtype: 'BF16'
			shape: [i64(2), 4]
			data:  proj_payload
		},
		CnlRawTensor{
			name:  'controlnet.transformer_blocks.0.attn.weight'
			dtype: 'BF16'
			shape: [i64(2), 2]
			data:  blk_payload
		},
		CnlRawTensor{
			name:  'controlnet.controlnet_blocks.2.weight'
			dtype: 'F16'
			shape: [i64(2), 2]
			data:  blk_payload
		},
	], {
		'arch': 'sd35'
	})

	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		defer {
			cuda.stream_destroy(stream)
		}
		mut w, num_blocks := load_gpu_sd35_controlnet_weights(valid_sd35_p, stream) or {
			panic('expected valid SD3.5 CN load to succeed on CUDA: ${err}')
		}
		defer {
			free_gpu_weights(mut w)
		}
		assert num_blocks == 3
		assert w.arch == .sd35
		assert 'control_proj.weight' in w.dense_tensors
		assert 'joint_blocks.0.attn.weight' in w.dense_tensors
		assert 'zero_out_projs.2.weight' in w.dense_tensors
		assert w.dense_tensors.len == 3
		proj_t := w.dense_tensors['control_proj.weight'] or {
			panic('missing control_proj.weight')
		}
		assert proj_t.dtype == 'BF16' && proj_t.bytes == u64(proj_payload.len)
		assert proj_t.shape == [i64(2), 4]
		assert w.workspace_bytes >= u64(proj_payload.len)
		mut got := []u8{len: proj_payload.len}
		assert cuda.memcpy_async(unsafe { voidptr(got.data) }, proj_t.dev_ptr, u64(proj_payload.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.stream_synchronize(stream) == 0
		assert got == proj_payload
	} $else {
		if _, _ := load_gpu_sd35_controlnet_weights(valid_sd35_p, unsafe { nil }) {
			assert false, 'SD3.5 CN GPU upload must fail closed in CPU stub build'
		}
	}
}

// Scope: Behavioral unit and GPU tests for normalize_gpu_lora_weights_bf16.
// Targets: normalize_gpu_lora_weights_bf16.
// Invariants: Empty weights no-op; .alpha tensors dropped and VRAM decremented; BF16/bfloat16
// canonicalized in-place; unsupported dtypes and nil/zero/misaligned F16/F32 buffers fail closed;
// on CUDA verify real F16->BF16 and F32->BF16 cast accuracy via D2H readback and exact VRAM delta.
fn test_normalize_gpu_lora_weights_bf16_behavioral_and_gpu() {
	// 1. Empty weights map is a clean no-op.
	mut empty_w := GpuModelWeights{
		total_vram_bytes: 0
	}
	normalize_gpu_lora_weights_bf16(mut empty_w, unsafe { nil }) or {
		panic('empty weights normalization should succeed: ${err}')
	}
	assert empty_w.dense_tensors.len == 0 && empty_w.total_vram_bytes == 0

	// 2. .alpha tensors are dropped with VRAM accounting, and lowercase/alias BF16 is canonicalized.
	mut bf16_and_alpha := GpuModelWeights{
		total_vram_bytes: 100
		dense_tensors:    {
			'lora_unet_down_0.alpha':        GpuTensorBuf{
				name:    'lora_unet_down_0.alpha'
				dev_ptr: unsafe { nil }
				bytes:   4
				dtype:   'F32'
				shape:   []i64{}
			}
			'lora_unet_down_0.lora_up.weight': GpuTensorBuf{
				name:    'lora_unet_down_0.lora_up.weight'
				dev_ptr: unsafe { nil }
				bytes:   64
				dtype:   'bfloat16'
				shape:   [i64(4), 8]
			}
			'lora_unet_down_0.lora_down.weight': GpuTensorBuf{
				name:    'lora_unet_down_0.lora_down.weight'
				dev_ptr: unsafe { nil }
				bytes:   32
				dtype:   'BF16'
				shape:   [i64(4), 4]
			}
		}
	}
	normalize_gpu_lora_weights_bf16(mut bf16_and_alpha, unsafe { nil }) or {
		panic('bf16 + alpha normalization should succeed: ${err}')
	}
	assert 'lora_unet_down_0.alpha' !in bf16_and_alpha.dense_tensors
	assert bf16_and_alpha.dense_tensors.len == 2
	up_bf16 := bf16_and_alpha.dense_tensors['lora_unet_down_0.lora_up.weight'] or {
		panic('missing lora_up.weight')
	}
	down_bf16 := bf16_and_alpha.dense_tensors['lora_unet_down_0.lora_down.weight'] or {
		panic('missing lora_down.weight')
	}
	assert up_bf16.dtype == 'BF16'
	assert down_bf16.dtype == 'BF16'
	assert bf16_and_alpha.total_vram_bytes == 96

	// 3. Unsupported dtype fails closed.
	for bad_dt in ['I32', 'F8_E4M3', 'U8', ''] {
		mut bad_w := GpuModelWeights{
			dense_tensors: {
				'layer.lora_up.weight': GpuTensorBuf{
					name:  'layer.lora_up.weight'
					bytes: 16
					dtype: bad_dt
					shape: [i64(4)]
				}
			}
		}
		if _ := normalize_gpu_lora_weights_bf16(mut bad_w, unsafe { nil }) {
			assert false, 'unsupported LoRA dtype ${bad_dt} must fail closed'
		}
	}

	// 4. Nil pointer, zero-byte, and misaligned F16/F32 buffers fail closed.
	bad_cases := [
		GpuTensorBuf{
			name:    'nil_f16'
			dev_ptr: unsafe { nil }
			bytes:   16
			dtype:   'F16'
			shape:   [i64(8)]
		},
		GpuTensorBuf{
			name:    'zero_f32'
			dev_ptr: voidptr(u64(0x1000))
			bytes:   0
			dtype:   'F32'
			shape:   []i64{}
		},
		GpuTensorBuf{
			name:    'misaligned_f16'
			dev_ptr: voidptr(u64(0x1000))
			bytes:   3
			dtype:   'F16'
			shape:   [i64(1)]
		},
		GpuTensorBuf{
			name:    'misaligned_f32'
			dev_ptr: voidptr(u64(0x1000))
			bytes:   6
			dtype:   'F32'
			shape:   [i64(1)]
		},
	]
	for bc in bad_cases {
		mut w_bad := GpuModelWeights{
			dense_tensors: {
				bc.name: bc
			}
		}
		if _ := normalize_gpu_lora_weights_bf16(mut w_bad, unsafe { nil }) {
			assert false, 'invalid LoRA buffer ${bc.name} must fail closed'
		}
	}

	$if cuda ? {
		stream := cuda.stream_create_non_blocking()
		defer {
			cuda.stream_destroy(stream)
		}
		f16_vals := [f32(0.0), 1.0, -2.5, 3.25, 0.125, -0.5, 42.0, -100.0]
		f32_vals := [f32(0.0), 1.5, -3.75, 0.0625, 128.0, -0.25, 7.5, -16.25]
		mut f16_host := []u8{len: f16_vals.len * 2}
		for i, v in f16_vals {
			binary.little_endian_put_u16(mut f16_host[i * 2..i * 2 + 2], cnl_f32_to_f16_u16(v))
		}
		mut f32_host := []u8{len: f32_vals.len * 4}
		for i, v in f32_vals {
			binary.little_endian_put_u32(mut f32_host[i * 4..i * 4 + 4], math.f32_bits(v))
		}
		alpha_host := [u8(0), 0, 0x80, 0x3f] // 1.0f

		d_f16 := cuda.malloc_device(u64(f16_host.len)) or { panic(err) }
		d_f32 := cuda.malloc_device(u64(f32_host.len)) or { panic(err) }
		d_alpha := cuda.malloc_device(u64(alpha_host.len)) or { panic(err) }
		assert cuda.memcpy_async(d_f16, unsafe { voidptr(f16_host.data) }, u64(f16_host.len),
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.memcpy_async(d_f32, unsafe { voidptr(f32_host.data) }, u64(f32_host.len),
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.memcpy_async(d_alpha, unsafe { voidptr(alpha_host.data) }, u64(alpha_host.len),
			cuda.cuda_memcpy_host_to_device, stream) == 0
		assert cuda.stream_synchronize(stream) == 0

		init_vram := u64(f16_host.len + f32_host.len + alpha_host.len)
		mut loaded := GpuModelWeights{
			total_vram_bytes: init_vram
			dense_tensors:    {
				'blk0.alpha':          GpuTensorBuf{
					name:    'blk0.alpha'
					dev_ptr: d_alpha
					bytes:   u64(alpha_host.len)
					dtype:   'F32'
					shape:   []i64{}
				}
				'blk0.lora_down.weight': GpuTensorBuf{
					name:    'blk0.lora_down.weight'
					dev_ptr: d_f16
					bytes:   u64(f16_host.len)
					dtype:   'F16'
					shape:   [i64(2), 4]
				}
				'blk0.lora_up.weight': GpuTensorBuf{
					name:    'blk0.lora_up.weight'
					dev_ptr: d_f32
					bytes:   u64(f32_host.len)
					dtype:   'F32'
					shape:   [i64(4), 2]
				}
			}
		}
		defer {
			free_gpu_weights(mut loaded)
		}
		normalize_gpu_lora_weights_bf16(mut loaded, stream) or {
			panic('GPU normalize_gpu_lora_weights_bf16 failed: ${err}')
		}
		assert 'blk0.alpha' !in loaded.dense_tensors
		assert loaded.dense_tensors.len == 2
		// Both F16 (16B) and F32 (32B->16B) are now 16B BF16; alpha (4B) dropped => 32B total.
		assert loaded.total_vram_bytes == u64(32)

		down_t := loaded.dense_tensors['blk0.lora_down.weight'] or {
			panic('missing blk0.lora_down.weight')
		}
		up_t := loaded.dense_tensors['blk0.lora_up.weight'] or {
			panic('missing blk0.lora_up.weight')
		}
		assert down_t.dtype == 'BF16' && down_t.bytes == u64(f16_vals.len * 2)
		assert down_t.shape == [i64(2), 4]
		assert up_t.dtype == 'BF16' && up_t.bytes == u64(f32_vals.len * 2)
		assert up_t.shape == [i64(4), 2]

		mut got_down := []u8{len: f16_vals.len * 2}
		mut got_up := []u8{len: f32_vals.len * 2}
		assert cuda.memcpy_async(unsafe { voidptr(got_down.data) }, down_t.dev_ptr, u64(got_down.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.memcpy_async(unsafe { voidptr(got_up.data) }, up_t.dev_ptr, u64(got_up.len),
			cuda.cuda_memcpy_device_to_host, stream) == 0
		assert cuda.stream_synchronize(stream) == 0

		for i, want in f16_vals {
			got_u16 := binary.little_endian_u16(got_down[i * 2..i * 2 + 2])
			got_v := cnl_bf16_u16_to_f32(got_u16)
			exp_v := cnl_bf16_u16_to_f32(cnl_f32_to_bf16_u16(want))
			assert math.abs(f64(got_v - exp_v)) <= 1e-3, 'F16->BF16[${i}] got=${got_v} want=${exp_v}'
		}
		for i, want in f32_vals {
			got_u16 := binary.little_endian_u16(got_up[i * 2..i * 2 + 2])
			got_v := cnl_bf16_u16_to_f32(got_u16)
			exp_v := cnl_bf16_u16_to_f32(cnl_f32_to_bf16_u16(want))
			assert math.abs(f64(got_v - exp_v)) <= 1e-3, 'F32->BF16[${i}] got=${got_v} want=${exp_v}'
		}
	} $else {
		mut w_cpu_f16 := GpuModelWeights{
			total_vram_bytes: 16
			dense_tensors:    {
				'blk0.lora_down.weight': GpuTensorBuf{
					name:    'blk0.lora_down.weight'
					dev_ptr: voidptr(u64(0x2000))
					bytes:   16
					dtype:   'F16'
					shape:   [i64(2), 4]
				}
			}
		}
		if _ := normalize_gpu_lora_weights_bf16(mut w_cpu_f16, unsafe { nil }) {
			assert false, 'F16->BF16 cast must fail closed in CPU stub build'
		}
	}
}
