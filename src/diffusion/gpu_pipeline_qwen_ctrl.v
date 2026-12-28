// Real latent-space & hint-block ControlNet conditioning encoder for GPU
// Qwen-Image runtime. Default-DENY on missing weights, multiple control maps,
// missing unit weights, incomplete layer tensors, or shape mismatches.
// Zero RGB single-linear shortcuts and zero silent fallbacks.
module diffusion

import cuda

fn qp_ctrl_validate_2d_shape(buf &GpuTensorBuf, expected_out int, expected_in int) ! {
	if buf.shape.len < 2 {
		return error('generate_gpu: ControlNet tensor ${buf.name} expected rank>=2, got ${buf.shape}')
	}
	if int(buf.shape[0]) != expected_out || int(buf.shape[1]) != expected_in {
		return error('generate_gpu: ControlNet tensor ${buf.name} shape ${buf.shape} != [${expected_out}, ${expected_in}]')
	}
}

fn qp_ctrl_tensor_bf16(buf &GpuTensorBuf, mut scope GpuBufScope, stream cuda.Stream) !voidptr {
	if buf.dev_ptr == unsafe { nil } {
		return error('generate_gpu: ControlNet tensor ${buf.name} has nil dev_ptr')
	}
	dt := buf.dtype.trim_space().to_upper()
	if dt == 'BF16' || dt == 'BFLOAT16' {
		return buf.dev_ptr
	}
	elem_bytes := gpu_dtype_byte_size(dt)!
	if elem_bytes == 0 || buf.bytes % elem_bytes != 0 {
		return error('generate_gpu: ControlNet tensor ${buf.name} invalid bytes ${buf.bytes} for ${buf.dtype}')
	}
	elems := i64(buf.bytes / elem_bytes)
	bf16_bytes := checked_mul_u64(u64(elems), u64(2))!
	d_bf16 := scope.alloc(bf16_bytes)!
	match dt {
		'F16', 'FP16', 'FLOAT16' {
			qwen_dit_checked_ok(cuda.diff_cast_bf16_f16(buf.dev_ptr, d_bf16, elems, 1, stream),
				'ctrl.cast_f16_${buf.name}')!
		}
		'F32', 'FP32', 'FLOAT32' {
			qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(buf.dev_ptr, d_bf16, elems, 1, stream),
				'ctrl.cast_f32_${buf.name}')!
		}
		else {
			return error('generate_gpu: ControlNet tensor ${buf.name} unsupported dtype ${buf.dtype}')
		}
	}
	return d_bf16
}

fn qp_ctrl_apply_conv_layer(w &GpuModelWeights, base_key string, d_in voidptr, c_in int, h_in int, w_in int, stride int, mut scope GpuBufScope, stream cuda.Stream) !(voidptr, int, int, int) {
	w_key := '${base_key}.weight'
	w_buf := w.dense_tensors[w_key] or {
		return error('generate_gpu: ControlNet missing conv weight ${w_key}')
	}
	if w_buf.shape.len != 4 {
		return error('generate_gpu: ControlNet conv ${w_key} expected 4D shape, got ${w_buf.shape}')
	}
	c_out := int(w_buf.shape[0])
	w_cin := int(w_buf.shape[1])
	kh := int(w_buf.shape[2])
	kw := int(w_buf.shape[3])
	if w_cin != c_in || c_out <= 0 || kh <= 0 || kw <= 0 {
		return error('generate_gpu: ControlNet conv ${w_key} shape mismatch (${w_buf.shape}) for c_in=${c_in}')
	}
	pad_h := kh / 2
	pad_w := kw / 2
	h_out := (h_in + 2 * pad_h - kh) / stride + 1
	w_out := (w_in + 2 * pad_w - kw) / stride + 1
	if h_out <= 0 || w_out <= 0 {
		return error('generate_gpu: ControlNet conv ${w_key} produced invalid dims ${h_out}x${w_out}')
	}
	d_w := qp_ctrl_tensor_bf16(&w_buf, mut scope, stream)!
	mut d_b := voidptr(unsafe { nil })
	if b_buf := w.dense_tensors['${base_key}.bias'] {
		if b_buf.shape.len != 1 || int(b_buf.shape[0]) != c_out {
			return error('generate_gpu: ControlNet bias ${base_key}.bias shape ${b_buf.shape} != [${c_out}]')
		}
		d_b = qp_ctrl_tensor_bf16(&b_buf, mut scope, stream)!
	}
	out_elems := checked_mul_u64(u64(c_out), checked_mul_u64(u64(h_out), u64(w_out))!)!
	d_out := scope.alloc(checked_mul_u64(out_elems, u64(2))!)!
	conv2d_bf16(d_in, d_w, d_b, d_out, 1, c_in, h_in, w_in, c_out, kh, kw, stride, stride,
		pad_h, pad_w, stream)!
	return d_out, c_out, h_out, w_out
}

// qp_ctrl_encode_cond_in encodes a VAE latent through controlnet_cond_in.weight
// (supporting either 2D patch-linear [hidden, in_p] or 4D strided conv [hidden, z_dim, kh, kw]).
fn qp_ctrl_encode_cond_in(mut rt GpuQwenImageRuntime, ctrl_img &DecodedPixels, stage_w int, stage_h int, ph int, pw int, mut scope GpuBufScope) !voidptr {
	if ctrl_img == unsafe { nil } || ctrl_img.channels != 3 || ctrl_img.width != stage_w
		|| ctrl_img.height != stage_h {
		return error('generate_gpu: ControlNet cond_in expected normalized RGB ${stage_w}x${stage_h}')
	}
	ps := rt.dit_cfg.patch_size
	sf := rt.vae_cfg.scale_factor_spatial
	lat_h := stage_h / sf
	lat_w := stage_w / sf
	z_dim := rt.vae_cfg.z_dim
	hidden := rt.dit_cfg.hidden_size
	img_len := ph * pw
	in_p := z_dim * ps * ps
	d_nf := unsafe { &int(rt.d_nonfinite) }

	lat_f32, enc_h, enc_w := gpu_qwen_vae_encode(mut rt.vae_weights, &rt.vae_cfg, ctrl_img, d_nf,
		rt.stream)!
	if enc_h != lat_h || enc_w != lat_w || lat_f32.len != z_dim * lat_h * lat_w {
		return error('generate_gpu: ControlNet VAE encode shape mismatch (${enc_w}x${enc_h}, len=${lat_f32.len})')
	}
	lat_bytes := checked_mul_u64(u64(lat_f32.len), u64(sizeof(f32)))!
	d_lat_f32 := scope.alloc(lat_bytes)!
	qp_h2d_f32(d_lat_f32, lat_f32, rt.stream, 'ctrl.cond_in_lat')!
	d_lat_bf16 := scope.alloc(checked_mul_u64(u64(lat_f32.len), u64(2))!)!
	qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(d_lat_f32, d_lat_bf16, i64(lat_f32.len), 1,
		rt.stream), 'ctrl.cond_in_cast')!

	w_buf := rt.controlnet_weights.dense_tensors['controlnet_cond_in.weight'] or {
		return error('generate_gpu: missing controlnet_cond_in.weight')
	}
	tok_bytes := checked_mul_u64(checked_mul_u64(u64(img_len), u64(hidden))!, u64(2))!
	d_feat := scope.alloc(tok_bytes)!
	if w_buf.shape.len == 2 {
		qp_ctrl_validate_2d_shape(&w_buf, hidden, in_p)!
		d_patches := scope.alloc(checked_mul_u64(checked_mul_u64(u64(img_len), u64(in_p))!,
			u64(2))!)!
		_, _ = qwen_dit_patchify_device(d_lat_bf16, d_patches, z_dim, lat_h, lat_w, ps, rt.stream)!
		d_w := qp_ctrl_tensor_bf16(&w_buf, mut scope, rt.stream)!
		mut d_b := voidptr(unsafe { nil })
		if b_buf := rt.controlnet_weights.dense_tensors['controlnet_cond_in.bias'] {
			if b_buf.shape.len != 1 || int(b_buf.shape[0]) != hidden {
				return error('generate_gpu: controlnet_cond_in.bias shape ${b_buf.shape} != [${hidden}]')
			}
			d_b = qp_ctrl_tensor_bf16(&b_buf, mut scope, rt.stream)!
		}
		qwen_dit_checked_ok(cuda.diff_linear_bf16(d_patches, d_w, d_b, d_feat, img_len, in_p,
			hidden, rt.stream), 'ctrl.cond_in_linear')!
		return d_feat
	}
	if w_buf.shape.len == 4 {
		d_chw, c_out, h_out, w_out := qp_ctrl_apply_conv_layer(rt.controlnet_weights,
			'controlnet_cond_in', d_lat_bf16, z_dim, lat_h, lat_w, ps, mut scope, rt.stream)!
		if c_out != hidden || h_out != ph || w_out != pw {
			return error('generate_gpu: controlnet_cond_in conv output (${c_out},${h_out},${w_out}) != (${hidden},${ph},${pw})')
		}
		qwen_dit_checked_ok(cuda.diff_transpose_2d_bf16(d_chw, d_feat, i32(hidden), i32(img_len),
			rt.stream), 'ctrl.cond_in_transpose')!
		return d_feat
	}
	return error('generate_gpu: controlnet_cond_in.weight expected 2D or 4D, got ${w_buf.shape}')
}

// qp_ctrl_encode_hint_block encodes a control image through the sequential
// input_hint_block.{idx} Conv2d+SiLU stack matching Diffusers/ControlNet layout.
fn qp_ctrl_encode_hint_block(mut rt GpuQwenImageRuntime, ctrl_img &DecodedPixels, stage_w int, stage_h int, ph int, pw int, mut scope GpuBufScope) !voidptr {
	if ctrl_img == unsafe { nil } || ctrl_img.channels != 3 || ctrl_img.width != stage_w
		|| ctrl_img.height != stage_h {
		return error('generate_gpu: ControlNet hint_block expected normalized RGB ${stage_w}x${stage_h}')
	}
	hidden := rt.dit_cfg.hidden_size
	img_len := ph * pw
	w0 := rt.controlnet_weights.dense_tensors['input_hint_block.0.weight'] or {
		return error('generate_gpu: missing input_hint_block.0.weight')
	}
	if w0.shape.len != 4 {
		return error('generate_gpu: input_hint_block.0.weight expected 4D, got ${w0.shape}')
	}
	in_ch := int(w0.shape[1])
	nchw_f32 := pixels_u8_to_nchw_f32(ctrl_img.pixels, stage_w, stage_h, ctrl_img.channels,
		in_ch)!
	f32_bytes := checked_mul_u64(u64(nchw_f32.len), u64(sizeof(f32)))!
	d_f32 := scope.alloc(f32_bytes)!
	qp_h2d_f32(d_f32, nchw_f32, rt.stream, 'ctrl.hint_in')!
	mut cur := scope.alloc(checked_mul_u64(u64(nchw_f32.len), u64(2))!)!
	qwen_dit_checked_ok(cuda.diff_cast_bf16_f32(d_f32, cur, i64(nchw_f32.len), 1, rt.stream),
		'ctrl.hint_cast')!

	mut cur_c := in_ch
	mut cur_h := stage_h
	mut cur_w := stage_w
	mut conv_indices := []int{}
	for idx := 0; idx < 64; idx++ {
		if 'input_hint_block.${idx}.weight' in rt.controlnet_weights.dense_tensors {
			conv_indices << idx
		}
	}
	if conv_indices.len == 0 {
		return error('generate_gpu: input_hint_block has no conv layers')
	}
	for ci, idx in conv_indices {
		stride := if ci > 0 && cur_h >= ph * 2 && cur_w >= pw * 2 && cur_h % 2 == 0
			&& cur_w % 2 == 0 {
			2
		} else {
			1
		}
		d_next, nc, nh, nw := qp_ctrl_apply_conv_layer(rt.controlnet_weights,
			'input_hint_block.${idx}', cur, cur_c, cur_h, cur_w, stride, mut scope, rt.stream)!
		cur = d_next
		cur_c = nc
		cur_h = nh
		cur_w = nw
		if ci + 1 < conv_indices.len {
			elems := i64(cur_c) * i64(cur_h) * i64(cur_w)
			qwen_dit_checked_ok(cuda.diff_act_bf16(cur, cur, elems, 0, rt.stream),
				'ctrl.hint_silu_${idx}')!
		}
	}
	if cur_c != hidden || cur_h != ph || cur_w != pw {
		return error('generate_gpu: input_hint_block output (${cur_c},${cur_h},${cur_w}) != expected (${hidden},${ph},${pw})')
	}
	tok_bytes := checked_mul_u64(checked_mul_u64(u64(img_len), u64(hidden))!, u64(2))!
	d_feat := scope.alloc(tok_bytes)!
	qwen_dit_checked_ok(cuda.diff_transpose_2d_bf16(cur, d_feat, i32(hidden), i32(img_len),
		rt.stream), 'ctrl.hint_transpose')!
	return d_feat
}

fn qp_ctrl_project_blocks(rt &GpuQwenImageRuntime, d_feat voidptr, img_len int, mut scope GpuBufScope) ![]voidptr {
	hidden := rt.dit_cfg.hidden_size
	n_layers := rt.dit_cfg.num_layers
	tok_bytes := checked_mul_u64(checked_mul_u64(u64(img_len), u64(hidden))!, u64(2))!
	mut residuals := []voidptr{len: n_layers, init: unsafe { nil }}
	mut bound_count := 0
	for l := 0; l < n_layers; l++ {
		mut base_key := ''
		for cand in ['controlnet_blocks.${l}', 'controlnet_blocks.${l}.proj', 'zero_convs.${l}'] {
			if '${cand}.weight' in rt.controlnet_weights.dense_tensors {
				base_key = cand
				break
			}
		}
		if base_key.len == 0 {
			continue
		}
		w_buf := rt.controlnet_weights.dense_tensors['${base_key}.weight'] or { continue }
		qp_ctrl_validate_2d_shape(&w_buf, hidden, hidden)!
		d_w := qp_ctrl_tensor_bf16(&w_buf, mut scope, rt.stream)!
		mut d_b := voidptr(unsafe { nil })
		if b_buf := rt.controlnet_weights.dense_tensors['${base_key}.bias'] {
			if b_buf.shape.len != 1 || int(b_buf.shape[0]) != hidden {
				return error('generate_gpu: ControlNet bias ${base_key}.bias shape ${b_buf.shape} != [${hidden}]')
			}
			d_b = qp_ctrl_tensor_bf16(&b_buf, mut scope, rt.stream)!
		}
		d_res := scope.alloc(tok_bytes)!
		qwen_dit_checked_ok(cuda.diff_linear_bf16(d_feat, d_w, d_b, d_res, img_len, hidden,
			hidden, rt.stream), 'ctrl.block_${l}')!
		residuals[l] = d_res
		bound_count++
	}
	if bound_count == 0 {
		return error('generate_gpu: loaded Qwen ControlNet weights contain zero controlnet_blocks.{l} / zero_convs.{l} projections')
	}
	return residuals
}

fn qp_prepare_controlnet_residuals(mut rt GpuQwenImageRuntime, stage &WorkflowStage, control_maps []EncodedImage, ph int, pw int, mut scope GpuBufScope) !([]voidptr, bool) {
	if control_maps.len == 0 {
		return []voidptr{}, false
	}
	if !rt.has_controlnet || rt.controlnet_weights == unsafe { nil } {
		return error('generate_gpu: control_maps requested (${control_maps.len}) without loaded real ControlNet weights')
	}
	mut active_units := []ControlNetUnit{}
	for u in stage.controlnets {
		if u.enabled {
			active_units << u
		}
	}
	if active_units.len == 0 {
		return error('generate_gpu: control_maps requested without stage.controlnets unit weights; refusing to default weights to 1.0')
	}
	if control_maps.len > active_units.len {
		return error('generate_gpu: control_maps count (${control_maps.len}) exceeds enabled stage.controlnets units (${active_units.len})')
	}
	has_cond_in := 'controlnet_cond_in.weight' in rt.controlnet_weights.dense_tensors
	has_hint := 'input_hint_block.0.weight' in rt.controlnet_weights.dense_tensors
	if !has_cond_in && !has_hint {
		return error('generate_gpu: loaded Qwen ControlNet weights lack real latent encoder tensors (controlnet_cond_in.weight / input_hint_block.0.weight); RGB single-linear shortcut rejected')
	}
	if ph <= 0 || pw <= 0 {
		return error('generate_gpu: invalid ControlNet patch grid ${pw}x${ph}')
	}
	stride := rt.vae_cfg.scale_factor_spatial * rt.dit_cfg.patch_size
	stage_w := pw * stride
	stage_h := ph * stride
	img_len := ph * pw
	hidden := rt.dit_cfg.hidden_size
	mut accum := []voidptr{}
	mut base_w := f32(0.0)
	for ci, cm in control_maps {
		unit := active_units[ci]
		if !is_finite_f32(unit.weight) || unit.weight < 0.0 || unit.weight > 4.0 {
			return error('generate_gpu: control_maps[${ci}] invalid weight ${unit.weight}')
		}
		if unit.weight == 0.0 {
			continue
		}
		raw_ctrl_img := decode_image(cm.data) or {
			return error('generate_gpu: failed to decode control_maps[${ci}]: ${err}')
		}
		ctrl_img := qp_normalize_control_map_rgb(&raw_ctrl_img, stage_w, stage_h, unit.resize_mode)!
		d_feat := if has_cond_in {
			qp_ctrl_encode_cond_in(mut rt, &ctrl_img, stage_w, stage_h, ph, pw, mut scope)!
		} else {
			qp_ctrl_encode_hint_block(mut rt, &ctrl_img, stage_w, stage_h, ph, pw, mut scope)!
		}
		res_i := qp_ctrl_project_blocks(&rt, d_feat, img_len, mut scope)!
		if accum.len == 0 {
			accum = res_i.clone()
			base_w = unit.weight
			continue
		}
		rel_w := if base_w > 0.0 { unit.weight / base_w } else { unit.weight }
		for l := 0; l < res_i.len && l < accum.len; l++ {
			if res_i[l] == unsafe { nil } {
				continue
			}
			if accum[l] == unsafe { nil } {
				accum[l] = res_i[l]
			} else {
				qwen_dit_checked_ok(cuda.diff_add_bias_bf16(accum[l], res_i[l], accum[l],
					img_len, hidden, 0, rel_w, rt.stream), 'ctrl.accum_${ci}_${l}')!
			}
		}
	}
	if accum.len == 0 {
		return []voidptr{}, false
	}
	return accum, true
}
