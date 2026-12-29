// Scope: CPU-safe unit tests for Qwen-Image 2.1 Fun-ControlNet-Union (VACE).
// Targets: header/weight detection, arch classification, 129-ch packing,
//          layer-injection schedule, and fail-closed cross-arch rejection.
// Invariants: ch 64..128 zero in pure control; exact even layers [0,2,...,30];
//             SD1.5/SDXL ControlNets always rejected for Qwen-Image 2.1.
module engine

import math
import os
import diffusion.core
import diffusion.cpu_arch
import diffusion.gpu_pipeline
import diffusion.gpu_qwen
import diffusion.gpu_weights

struct QfcTensorSpec {
	name  string
	dtype string
	shape []i64
	bytes int
}

fn qfc_write_safetensors(path string, tensors []QfcTensorSpec, meta map[string]string) {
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

fn qfc_fun_header_specs(with_exl3 bool) []QfcTensorSpec {
	mut specs := [
		QfcTensorSpec{'control_img_in.weight', 'BF16', [i64(4), i64(129)], 4 * 129 * 2},
		QfcTensorSpec{'control_img_in.bias', 'BF16', [i64(4)], 8},
		QfcTensorSpec{'control_blocks.0.before_proj.weight', 'BF16', [i64(4), i64(4)], 32},
		QfcTensorSpec{'control_blocks.0.before_proj.bias', 'BF16', [i64(4)], 8},
		QfcTensorSpec{'control_blocks.0.after_proj.weight', 'BF16', [i64(4), i64(4)], 32},
		QfcTensorSpec{'control_blocks.0.after_proj.bias', 'BF16', [i64(4)], 8},
	]
	for sub in ['attn.to_q', 'attn.to_k', 'attn.to_v', 'attn.to_out.0', 'img_mlp.gate_layer',
		'img_mlp.proj', 'img_mlp.out'] {
		if with_exl3 {
			specs << QfcTensorSpec{'control_blocks.0.${sub}.trellis', 'I16', [
				i64(4),
				i64(4),
			], 32}
			specs << QfcTensorSpec{'control_blocks.0.${sub}.suh', 'F16', [i64(4)], 8}
			specs << QfcTensorSpec{'control_blocks.0.${sub}.svh', 'F16', [i64(4)], 8}
		} else {
			specs << QfcTensorSpec{'control_blocks.0.${sub}.weight', 'BF16', [
				i64(4),
				i64(4),
			], 32}
		}
	}
	return specs
}

fn test_qwen21_fun_weight_detection_and_arch_classification() {
	tmp := os.join_path(os.temp_dir(), 'es_qfc_detect_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }

	fun_bf16 := os.join_path(tmp, 'fun_bf16.safetensors')
	fun_exl3 := os.join_path(tmp, 'fun_exl3.safetensors')
	sd15_p := os.join_path(tmp, 'sd15.safetensors')
	sdxl_p := os.join_path(tmp, 'sdxl.safetensors')
	bad_ch_p := os.join_path(tmp, 'bad_ch.safetensors')

	qfc_write_safetensors(fun_bf16, qfc_fun_header_specs(false), map[string]string{})
	qfc_write_safetensors(fun_exl3, qfc_fun_header_specs(true), map[string]string{})
	qfc_write_safetensors(sd15_p, [
		QfcTensorSpec{'down_blocks.0.resnets.0.conv1.weight', 'F16', [i64(2), i64(2), i64(2), i64(2)], 32},
		QfcTensorSpec{'controlnet_cond_embedding.conv_in.weight', 'F16', [i64(2), i64(2), i64(2),
			i64(2)], 32},
	], map[string]string{})
	qfc_write_safetensors(sdxl_p, [
		QfcTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(4), i64(4)], 32},
		QfcTensorSpec{'down_blocks.0.resnets.0.conv1.weight', 'F16', [i64(2), i64(2), i64(2), i64(2)], 32},
	], map[string]string{})
	qfc_write_safetensors(bad_ch_p, [
		QfcTensorSpec{'control_img_in.weight', 'BF16', [i64(4), i64(64)], 4 * 64 * 2},
		QfcTensorSpec{'control_blocks.0.before_proj.weight', 'BF16', [i64(4), i64(4)], 32},
		QfcTensorSpec{'control_blocks.0.after_proj.weight', 'BF16', [i64(4), i64(4)], 32},
	], map[string]string{})

	assert classify_controlnet_arch_from_path(fun_bf16) == 'qwen_image_21'
	assert classify_controlnet_arch_from_path(fun_exl3) == 'qwen_image_21'
	assert classify_controlnet_arch_from_path(sd15_p) == 'sd15'
	assert classify_controlnet_arch_from_path(sdxl_p) == 'sdxl'

	hdr_bf16 := core.read_safetensors_header(fun_bf16)!
	hdr_exl3 := core.read_safetensors_header(fun_exl3)!
	hdr_bad_ch := core.read_safetensors_header(bad_ch_p)!
	assert gpu_qwen.is_qwen21_fun_controlnet_header(&hdr_bf16)
	assert gpu_qwen.is_qwen21_fun_controlnet_header(&hdr_exl3)
	assert core.classify_controlnet_arch_from_header(&hdr_bf16) == 'qwen_image_21'
	assert core.classify_controlnet_arch_from_header(&hdr_exl3) == 'qwen_image_21'
	gpu_qwen.validate_qwen21_fun_controlnet_header(&hdr_bf16)!
	gpu_qwen.validate_qwen21_fun_controlnet_header(&hdr_exl3)!

	// Wrong control_img_in input channel count must fail closed in both validator and loader.
	if _ := gpu_qwen.validate_qwen21_fun_controlnet_header(&hdr_bad_ch) {
		assert false, 'control_img_in with 64 ch instead of 129 must fail closed'
	}
	if _ := gpu_qwen.load_gpu_qwen21_fun_controlnet_weights(bad_ch_p, unsafe { nil }) {
		assert false, 'load_gpu_qwen21_fun_controlnet_weights must fail closed on 64-ch header'
	}
	// Missing file must fail closed.
	if _ := gpu_qwen.load_gpu_qwen21_fun_controlnet_weights(os.join_path(tmp, 'nonexistent.safetensors'), unsafe { nil }) {
		assert false, 'missing safetensors path must fail closed'
	}
	// Incomplete EXL3 triplet (trellis without suh/svh) must fail closed.
	bad_exl3_p := os.join_path(tmp, 'bad_exl3.safetensors')
	qfc_write_safetensors(bad_exl3_p, [
		QfcTensorSpec{'control_img_in.weight', 'BF16', [i64(4), i64(129)], 4 * 129 * 2},
		QfcTensorSpec{'control_blocks.0.attn.to_out.0.trellis', 'I16', [i64(4), i64(4)], 32},
	], map[string]string{})
	if _ := gpu_qwen.load_gpu_qwen21_fun_controlnet_weights(bad_exl3_p, unsafe { nil }) {
		assert false, 'incomplete EXL3 triplet must fail closed'
	}

	// Weight-map detection & contiguous block counting.
	mut w := gpu_weights.GpuModelWeights{}
	assert !gpu_qwen.is_qwen21_fun_controlnet_weights(&w)
	assert gpu_qwen.count_qwen21_fun_control_blocks(&w) == 0
	w.dense_tensors['control_img_in.weight'] = gpu_weights.GpuTensorBuf{}
	for k in 0 .. 16 {
		w.dense_tensors['control_blocks.${k}.after_proj.weight'] = gpu_weights.GpuTensorBuf{}
	}
	assert gpu_qwen.is_qwen21_fun_controlnet_weights(&w)
	assert gpu_qwen.count_qwen21_fun_control_blocks(&w) == 16
	assert gpu_qwen.qwen21_fun_control_layer_indices(16, 32) == [0, 2, 4, 6, 8, 10, 12, 14, 16, 18, 20,
		22, 24, 26, 28, 30]
	assert gpu_qwen.qwen21_fun_control_layer_indices(16, 10) == [0, 2, 4, 6, 8]
}

fn test_qwen21_fun_pack_control_129_layout_and_guards() {
	img_len := 2
	mut ctrl_lat := []f32{len: img_len * 64}
	mut masked_lat := []f32{len: img_len * 64}
	for t in 0 .. img_len {
		for c in 0 .. 64 {
			ctrl_lat[t * 64 + c] = f32(t * 100 + c) + f32(0.5)
			masked_lat[t * 64 + c] = f32(-(t * 100 + c)) - f32(0.25)
		}
	}
	mask := [f32(1.0), f32(0.25)]

	// Pure control mode: raw_mask & init_lat omitted -> ch 64..128 strictly 0.0.
	pure := qwen21_fun_pack_control_129(ctrl_lat, []f32{}, []f32{}, img_len)!
	assert pure.len == img_len * 129
	for t in 0 .. img_len {
		base := t * 129
		for c in 0 .. 64 {
			assert pure[base + c] == ctrl_lat[t * 64 + c]
		}
		for c in 64 .. 129 {
			assert pure[base + c] == f32(0.0)
		}
	}

	// No-mask with init_lat: keep = 1.0, ch 64 = 1.0, ch 65..128 = init_lat.
	nomask_init := qwen21_fun_pack_control_129(ctrl_lat, []f32{}, masked_lat, img_len)!
	assert nomask_init.len == img_len * 129
	for t in 0 .. img_len {
		base := t * 129
		for c in 0 .. 64 {
			assert nomask_init[base + c] == ctrl_lat[t * 64 + c]
			assert nomask_init[base + 65 + c] == masked_lat[t * 64 + c]
		}
		assert nomask_init[base + 64] == f32(1.0)
	}

	// Masked without init_lat: keep = 1.0 - raw_mask, ch 64 = keep, ch 65..128 = 0.0.
	masked_noinit := qwen21_fun_pack_control_129(ctrl_lat, mask, []f32{}, img_len)!
	assert masked_noinit.len == img_len * 129
	for t in 0 .. img_len {
		base := t * 129
		keep := f32(1.0) - mask[t]
		for c in 0 .. 64 {
			assert masked_noinit[base + c] == ctrl_lat[t * 64 + c]
			assert masked_noinit[base + 65 + c] == f32(0.0)
		}
		assert masked_noinit[base + 64] == keep
	}

	// Inpaint mode: control [0..63], keep [64] = 1.0 - raw_mask, masked_lat [65..128] = init_lat * keep.
	inp := qwen21_fun_pack_control_129(ctrl_lat, mask, masked_lat, img_len)!
	assert inp.len == img_len * 129
	for t in 0 .. img_len {
		base := t * 129
		keep := f32(1.0) - mask[t]
		for c in 0 .. 64 {
			assert inp[base + c] == ctrl_lat[t * 64 + c]
			assert inp[base + 65 + c] == masked_lat[t * 64 + c] * keep
		}
		assert inp[base + 64] == keep
	}

	// NCHW packer round-trip matches token-major layout.
	mut ctrl_nchw := []f32{len: 64 * img_len}
	mut masked_nchw := []f32{len: 64 * img_len}
	for c in 0 .. 64 {
		for t in 0 .. img_len {
			ctrl_nchw[c * img_len + t] = ctrl_lat[t * 64 + c]
			masked_nchw[c * img_len + t] = masked_lat[t * 64 + c]
		}
	}
	inp_nchw := qwen21_fun_pack_control_129_nchw(ctrl_nchw, mask, masked_nchw, 64, 1, img_len)!
	assert inp_nchw == inp

	// Shape mismatch and NaN must fail closed.
	if _ := qwen21_fun_pack_control_129(ctrl_lat[..10], []f32{}, []f32{}, img_len) {
		assert false, 'bad control_latents len must fail'
	}
	mut nan_lat := ctrl_lat.clone()
	nan_lat[3] = f32(math.nan())
	if _ := qwen21_fun_pack_control_129(nan_lat, []f32{}, []f32{}, img_len) {
		assert false, 'NaN in control_latents must fail'
	}
	mut inf_lat := ctrl_lat.clone()
	inf_lat[1] = f32(math.inf(1))
	if _ := qwen21_fun_pack_control_129(inf_lat, []f32{}, []f32{}, img_len) {
		assert false, 'Inf in control_latents must fail'
	}
	if _ := qwen21_fun_pack_control_129(ctrl_lat, [f32(0.5)], masked_lat, img_len) {
		assert false, 'short mask must fail'
	}
	if _ := qwen21_fun_pack_control_129(ctrl_lat, mask, masked_lat[..8], img_len) {
		assert false, 'short masked_lat must fail'
	}
	if _ := qwen21_fun_pack_control_129(ctrl_lat, [f32(-0.1), f32(0.5)], masked_lat, img_len) {
		assert false, 'negative mask must fail'
	}
	if _ := qwen21_fun_pack_control_129(ctrl_lat, [f32(1.5), f32(0.5)], masked_lat, img_len) {
		assert false, 'mask > 1.0 must fail'
	}
	if _ := qwen21_fun_pack_control_129_nchw(ctrl_nchw, mask, masked_nchw, 64, 1, 0) {
		assert false, 'img_len <= 0 must fail on NCHW packer'
	}
}

fn test_qwen21_fun_zero_init_identity_and_exact_layer_injection() {
	layers := gpu_qwen.qwen21_fun_control_layer_indices(16, 32)
	assert layers == gpu_qwen.qwen21_fun_control_layers

	base_state := [f32(1.0), -2.0, 3.5, 0.25]
	zero_hint := [f32(0.0), 0.0, 0.0, 0.0]
	nonzero_hint := [f32(2.0), -4.0, 1.0, 8.0]
	mut zero_hints := [][]f32{cap: 16}
	mut active_hints := [][]f32{cap: 16}
	for k in 0 .. 16 {
		zero_hints << zero_hint.clone()
		mut h := nonzero_hint.clone()
		for i in 0 .. h.len {
			h[i] *= f32(k + 1)
		}
		active_hints << h
	}

	// Zero-initialized after_proj hints leave every base layer bit-for-bit identical.
	mut st_zero := base_state.clone()
	for l in 0 .. 32 {
		_ = cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut st_zero, zero_hints, layers, l, f32(0.8))!
	}
	assert st_zero == base_state

	// Non-zero hints inject ONLY at even layers [0, 2, ..., 30] scaled by control scale.
	scale := f32(0.5)
	for l in 0 .. 32 {
		mut st := base_state.clone()
		injected := cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut st, active_hints, layers, l, scale)!
		if l % 2 == 0 {
			k := l / 2
			assert injected
			for i in 0 .. base_state.len {
				exp := base_state[i] + active_hints[k][i] * scale
				assert math.abs(f64(st[i] - exp)) < 1e-6
			}
		} else {
			assert !injected
			assert st == base_state
		}
	}

	// Scale == 0.0 is an exact no-op.
	mut st_sc0 := base_state.clone()
	assert !cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut st_sc0, active_hints, layers, 0, f32(0.0))!
	assert st_sc0 == base_state

	// Negative guards on inject_hints_at_layer_f32.
	mut st_bad := base_state.clone()
	if _ := cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut st_bad, active_hints[..2], layers, 0, f32(0.5)) {
		assert false, 'mismatched hints/layers len must fail'
	}
	if _ := cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut st_bad, active_hints, layers, 0, f32(math.nan())) {
		assert false, 'NaN scale must fail'
	}
	if _ := cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut st_bad, active_hints, layers, 0, f32(-0.5)) {
		assert false, 'negative scale must fail'
	}
	mut short_st := [f32(1.0), 2.0]
	if _ := cpu_arch.qwen21_fun_inject_hints_at_layer_f32(mut short_st, active_hints, layers, 0, f32(0.5)) {
		assert false, 'mismatched st len must fail'
	}
}

fn test_qwen21_fun_rejects_sd15_and_sdxl_controlnet() {
	tmp := os.join_path(os.temp_dir(), 'es_qfc_reject_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer { os.rmdir_all(tmp) or {} }

	sd15_p := os.join_path(tmp, 'sd15_canny.safetensors')
	sdxl_p := os.join_path(tmp, 'sdxl_depth.safetensors')
	qfc_write_safetensors(sd15_p, [
		QfcTensorSpec{'down_blocks.1.attentions.0.transformer_blocks.0.attn2.to_k.weight', 'F16', [
			i64(4),
			i64(4),
		], 32},
	], map[string]string{})
	qfc_write_safetensors(sdxl_p, [
		QfcTensorSpec{'add_embedding.linear_1.weight', 'F16', [i64(4), i64(4)], 32},
	], {
		'exl3_arch': 'sdxl'
	})

	sd15_hdr := core.read_safetensors_header(sd15_p)!
	sdxl_hdr := core.read_safetensors_header(sdxl_p)!
	if _ := gpu_qwen.validate_qwen21_fun_controlnet_header(&sd15_hdr) {
		assert false, 'SD1.5 ControlNet must be rejected for Qwen-Image 2.1'
	}
	if _ := gpu_qwen.validate_qwen21_fun_controlnet_header(&sdxl_hdr) {
		assert false, 'SDXL ControlNet must be rejected for Qwen-Image 2.1'
	}

	mut eng := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir: tmp
	})
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch: .qwen_image_21
	}
	for bad_name in ['sd15_canny', 'sdxl_depth'] {
		plan := core.WorkflowPlan{
			arch:   .qwen_image_21
			stages: [
				core.WorkflowStage{
					width:       512
					height:      512
					steps:       4
					controlnets: [
						core.ControlNetUnit{
							model:   bad_name
							enabled: true
							weight:  1.0
						},
					]
				},
			]
		}
		mut rejected := false
		_ = resolve_live_qwen_controlnet(mut eng, mut rt, &plan) or {
			rejected = err.msg().contains('arch mismatch')
			false
		}
		assert rejected, 'expected arch mismatch rejection for ${bad_name}'
	}

	// Disabled unit is skipped cleanly with zero I/O or error.
	disabled_plan := core.WorkflowPlan{
		arch:   .qwen_image_21
		stages: [
			core.WorkflowStage{
				width:       512
				height:      512
				steps:       4
				controlnets: [
					core.ControlNetUnit{
						model:   'sd15_canny'
						enabled: false
						weight:  1.0
					},
				]
			},
		]
	}
	assert !resolve_live_qwen_controlnet(mut eng, mut rt, &disabled_plan)!
}

// qwen21_fun_pack_control_129 packs token-major control latents [img_len, 64],
// optional raw inpaint mask [img_len] (1.0=regenerate, 0.0=keep), and optional
// init latents [img_len, 64] into [img_len, 129] matching pack_control_129_bf16_kernel:
//   raw_mask empty && init_lat empty -> keep = 0.0, ch 64..128 strictly 0.0
//   raw_mask empty && init_lat set   -> keep = 1.0, ch 65..128 = init_lat
//   raw_mask set                     -> keep = 1.0 - raw_mask, ch 65..128 = init_lat * keep (or 0.0)
fn qwen21_fun_pack_control_129(control_latents []f32, raw_mask []f32, init_lat []f32, img_len int) ![]f32 {
	if img_len <= 0 {
		return error('qwen21_fun_pack_control_129: img_len must be > 0, got ${img_len}')
	}
	exp_lat := img_len * gpu_qwen.qwen21_fun_latent_channels
	if control_latents.len != exp_lat {
		return error('qwen21_fun_pack_control_129: control_latents len ${control_latents.len} != ${exp_lat}')
	}
	if raw_mask.len != 0 && raw_mask.len != img_len {
		return error('qwen21_fun_pack_control_129: mask len ${raw_mask.len} != 0 or ${img_len}')
	}
	if init_lat.len != 0 && init_lat.len != exp_lat {
		return error('qwen21_fun_pack_control_129: masked_image_latents len ${init_lat.len} != 0 or ${exp_lat}')
	}
	has_mask := raw_mask.len > 0
	has_init := init_lat.len > 0
	mut out := []f32{len: img_len * gpu_qwen.qwen21_fun_in_channels}
	for t := 0; t < img_len; t++ {
		dst_base := t * gpu_qwen.qwen21_fun_in_channels
		lat_base := t * gpu_qwen.qwen21_fun_latent_channels
		for c := 0; c < gpu_qwen.qwen21_fun_latent_channels; c++ {
			v := control_latents[lat_base + c]
			if !core.is_finite_f32(v) {
				return error('qwen21_fun_pack_control_129: non-finite control_latents[${lat_base + c}]')
			}
			out[dst_base + c] = v
		}
		mut keep := if has_init { f32(1.0) } else { f32(0.0) }
		if has_mask {
			mv := raw_mask[t]
			if !core.is_finite_f32(mv) || mv < f32(0.0) || mv > f32(1.0) {
				return error('qwen21_fun_pack_control_129: mask[${t}] must be finite in [0.0, 1.0], got ${mv}')
			}
			keep = f32(1.0) - mv
		}
		out[dst_base + gpu_qwen.qwen21_fun_latent_channels] = keep
		if has_init {
			for c := 0; c < gpu_qwen.qwen21_fun_latent_channels; c++ {
				iv := init_lat[lat_base + c]
				if !core.is_finite_f32(iv) {
					return error('qwen21_fun_pack_control_129: non-finite masked_image_latents[${lat_base + c}]')
				}
				out[dst_base + gpu_qwen.qwen21_fun_latent_channels + 1 + c] = if has_mask {
					iv * keep
				} else {
					iv
				}
			}
		}
	}
	return out
}

// qwen21_fun_pack_control_129_nchw converts NCHW [64, lat_h, lat_w] control and
// optional masked image latents plus [lat_h, lat_w] mask into token-major
// [lat_h * lat_w, 129] layout expected by control_img_in.
fn qwen21_fun_pack_control_129_nchw(control_nchw []f32, mask_hw []f32, masked_nchw []f32, z_dim int, lat_h int, lat_w int) ![]f32 {
	if z_dim != gpu_qwen.qwen21_fun_latent_channels || lat_h <= 0 || lat_w <= 0 {
		return error('qwen21_fun_pack_control_129_nchw: expected z_dim=${gpu_qwen.qwen21_fun_latent_channels} and positive dims, got (${z_dim}, ${lat_h}, ${lat_w})')
	}
	img_len := lat_h * lat_w
	exp_lat := z_dim * img_len
	if control_nchw.len != exp_lat {
		return error('qwen21_fun_pack_control_129_nchw: control_nchw len ${control_nchw.len} != ${exp_lat}')
	}
	if masked_nchw.len != 0 && masked_nchw.len != exp_lat {
		return error('qwen21_fun_pack_control_129_nchw: masked_nchw len ${masked_nchw.len} != 0 or ${exp_lat}')
	}
	mut ctrl_tok := []f32{len: exp_lat}
	for t := 0; t < img_len; t++ {
		base := t * z_dim
		for c := 0; c < z_dim; c++ {
			ctrl_tok[base + c] = control_nchw[c * img_len + t]
		}
	}
	mut masked_tok := []f32{}
	if masked_nchw.len > 0 {
		masked_tok = []f32{len: exp_lat}
		for t := 0; t < img_len; t++ {
			base := t * z_dim
			for c := 0; c < z_dim; c++ {
				masked_tok[base + c] = masked_nchw[c * img_len + t]
			}
		}
	}
	return qwen21_fun_pack_control_129(ctrl_tok, mask_hw, masked_tok, img_len)
}

fn test_resolve_live_qwen_controlnet_rejects_distinct_models() {
	mut eng := new_diffusion_engine(DiffusionEngineConfig{})
	mut rt := gpu_pipeline.GpuQwenImageRuntime{
		arch: .qwen_image_21
	}
	multi_distinct := core.WorkflowPlan{
		stages: [
			core.WorkflowStage{
				controlnets: [
					core.ControlNetUnit{
						model:   'qwen_canny'
						enabled: true
						weight:  0.8
					},
					core.ControlNetUnit{
						model:   'qwen_depth'
						enabled: true
						weight:  0.6
					},
				]
			},
		]
	}
	mut rejected := false
	_ = resolve_live_qwen_controlnet(mut eng, mut rt, &multi_distinct) or {
		rejected = true
		assert err.msg().contains('distinct models')
		false
	}
	assert rejected, 'resolve_live_qwen_controlnet must fail closed on distinct ControlNet models'
}
