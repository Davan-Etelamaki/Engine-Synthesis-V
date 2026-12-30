// Unit tests and analytical oracles for neural conditioning preprocessors.
// Covers depth ViT+fusion, surface normals, pose heatmaps+PAF+rasterizer,
// line-segment inverted-residual FPN + gradient LSD, and PPM+FPN segmentation
// with strict default-DENY safetensors validation and finite-value guards.
module engine

import encoding.base64
import encoding.binary
import math
import os
import x.json2
import diffusion.core
import diffusion.imaging
import diffusion.preproc
import sys.cpu_ops

struct PnTestTensor {
	shape []i64
	vals  []f32
}

fn pn_write_safetensors(path string, tensors map[string]PnTestTensor) ! {
	mut header := map[string]json2.Any{}
	mut payload := []u8{}
	mut names := tensors.keys()
	names.sort()
	for name in names {
		t := tensors[name]
		start := u64(payload.len)
		mut shape_any := []json2.Any{cap: t.shape.len}
		for d in t.shape {
			shape_any << json2.Any(d)
		}
		for v in t.vals {
			mut b := [u8(0), 0, 0, 0]!
			binary.little_endian_put_u32(mut b, math.f32_bits(v))
			payload << b[0..4]
		}
		end := u64(payload.len)
		mut entry := map[string]json2.Any{}
		entry['dtype'] = json2.Any('F32')
		entry['shape'] = json2.Any(shape_any)
		entry['data_offsets'] = json2.Any([json2.Any(i64(start)), json2.Any(i64(end))])
		header[name] = json2.Any(entry)
	}
	hdr_bytes := json2.encode(header).bytes()
	mut file_buf := []u8{cap: 8 + hdr_bytes.len + payload.len}
	mut len_b := [u8(0), 0, 0, 0, 0, 0, 0, 0]!
	binary.little_endian_put_u64(mut len_b, u64(hdr_bytes.len))
	file_buf << len_b[0..8]
	file_buf << hdr_bytes
	file_buf << payload
	os.write_file_array(path, file_buf)!
}

fn pn_det_vals(seed int, n int, scale f32) []f32 {
	mut out := []f32{len: n}
	for i in 0 .. n {
		out[i] = f32(math.sin(f64(seed * 97 + i * 13 + 7)) * f64(scale))
	}
	return out
}

fn pn_add_conv(mut m map[string]PnTestTensor, prefix string, c_out int, c_in int, k int, with_bias bool, transpose bool, seed int) {
	shape := if transpose {
		[i64(c_in), i64(c_out), i64(k), i64(k)]
	} else {
		[i64(c_out), i64(c_in), i64(k), i64(k)]
	}
	n := c_out * c_in * k * k
	m['${prefix}.weight'] = PnTestTensor{shape, pn_det_vals(seed, n, 0.15)}
	if with_bias {
		m['${prefix}.bias'] = PnTestTensor{[i64(c_out)], pn_det_vals(seed + 11, c_out, 0.05)}
	}
}

fn pn_add_conv_bn(mut m map[string]PnTestTensor, prefix string, c_out int, c_in_g int, k int, seed int) {
	n := c_out * c_in_g * k * k
	m['${prefix}.conv.weight'] = PnTestTensor{[i64(c_out), i64(c_in_g), i64(k), i64(k)], pn_det_vals(seed,
		n, 0.15)}
	m['${prefix}.bn.weight'] = PnTestTensor{[i64(c_out)], []f32{len: c_out, init: 1.0}}
	m['${prefix}.bn.bias'] = PnTestTensor{[i64(c_out)], []f32{len: c_out, init: 0.0}}
	m['${prefix}.bn.running_mean'] = PnTestTensor{[i64(c_out)], []f32{len: c_out, init: 0.0}}
	m['${prefix}.bn.running_var'] = PnTestTensor{[i64(c_out)], []f32{len: c_out, init: 1.0}}
}

fn pn_add_pair(mut m map[string]PnTestTensor, prefix string, w_shape []i64, b_len int, seed int) {
	mut n := 1
	for d in w_shape {
		n *= int(d)
	}
	m['${prefix}.weight'] = PnTestTensor{w_shape, pn_det_vals(seed, n, 0.15)}
	m['${prefix}.bias'] = PnTestTensor{[i64(b_len)], pn_det_vals(seed + 5, b_len, 0.02)}
}

fn test_depth_normalize_and_safety() {
	mut ramp := []f32{len: 16}
	for i in 0 .. 16 {
		ramp[i] = f32(i) * 2.0 + 5.0
	}
	rgb := preproc.normalize_depth_to_rgb(ramp, 4, 4, false)!
	assert rgb.len == 48
	assert rgb[0] == 0 && rgb[1] == 0 && rgb[2] == 0
	assert rgb[45] == 255 && rgb[46] == 255 && rgb[47] == 255
	inv := preproc.normalize_depth_to_rgb(ramp, 4, 4, true)!
	assert inv[0] == 255 && inv[45] == 0
	// Constant/zero depth field must yield all-zero RGB without NaN or div-by-zero.
	flat := preproc.normalize_depth_to_rgb([]f32{len: 9, init: 42.0}, 3, 3, false)!
	for v in flat {
		assert v == 0
	}
	zero := preproc.normalize_depth_to_rgb([]f32{len: 9, init: 0.0}, 3, 3, true)!
	for v in zero {
		assert v == 0
	}
	// Non-finite values must fail closed.
	mut bad := ramp.clone()
	bad[3] = f32(math.nan())
	if _ := preproc.normalize_depth_to_rgb(bad, 4, 4, false) {
		assert false, 'expected NaN rejection'
	}
}

fn build_tiny_depth_tensors(cfg preproc.DepthVitConfig) map[string]PnTestTensor {
	mut m := map[string]PnTestTensor{}
	d, f, ps := cfg.embed_dim, cfg.fusion_dim, cfg.patch_size
	pn_add_conv(mut m, 'backbone.patch_embed', d, 3, ps, true, false, 1)
	m['backbone.cls_token'] = PnTestTensor{[i64(1), i64(d)], pn_det_vals(2, d, 0.1)}
	m['backbone.pos_embed'] = PnTestTensor{[
		i64(1 + cfg.base_grid_h * cfg.base_grid_w),
		i64(d),
	], pn_det_vals(3,
		(1 + cfg.base_grid_h * cfg.base_grid_w) * d, 0.1)}
	for i in 0 .. cfg.num_layers {
		bp := 'backbone.blocks.${i}'
		m['${bp}.ln1.weight'] = PnTestTensor{[i64(d)], []f32{len: d, init: 1.0}}
		m['${bp}.ln1.bias'] = PnTestTensor{[i64(d)], []f32{len: d, init: 0.0}}
		pn_add_pair(mut m, '${bp}.attn.qkv', [i64(3 * d), i64(d)], 3 * d, 10 + i)
		pn_add_pair(mut m, '${bp}.attn.proj', [i64(d), i64(d)], d, 20 + i)
		m['${bp}.ln2.weight'] = PnTestTensor{[i64(d)], []f32{len: d, init: 1.0}}
		m['${bp}.ln2.bias'] = PnTestTensor{[i64(d)], []f32{len: d, init: 0.0}}
		pn_add_pair(mut m, '${bp}.mlp.fc1', [i64(cfg.mlp_dim), i64(d)], cfg.mlp_dim, 30 + i)
		pn_add_pair(mut m, '${bp}.mlp.fc2', [i64(d), i64(cfg.mlp_dim)], d, 40 + i)
	}
	for i in 0 .. 4 {
		rd := cfg.reassemble_dims[i]
		if cfg.readout_mode == 'project' {
			pn_add_pair(mut m, 'reassemble.${i}.readout', [i64(d), i64(2 * d)], d, 50 + i)
		}
		pn_add_conv(mut m, 'reassemble.${i}.proj', rd, d, 1, true, false, 60 + i)
		match i {
			0 { pn_add_conv(mut m, 'reassemble.${i}.resize', rd, rd, 4, true, true, 70) }
			1 { pn_add_conv(mut m, 'reassemble.${i}.resize', rd, rd, 2, true, true, 71) }
			2 { pn_add_conv(mut m, 'reassemble.${i}.resize', rd, rd, 1, true, false, 72) }
			else { pn_add_conv(mut m, 'reassemble.${i}.resize', rd, rd, 3, true, false, 73) }
		}
		pn_add_conv(mut m, 'layer_rn.${i}', f, rd, 3, false, false, 80 + i)
		fp := 'fusion.${i}'
		pn_add_conv(mut m, '${fp}.res1.conv1', f, f, 3, true, false, 90 + i)
		pn_add_conv(mut m, '${fp}.res1.conv2', f, f, 3, true, false, 100 + i)
		pn_add_conv(mut m, '${fp}.res2.conv1', f, f, 3, true, false, 110 + i)
		pn_add_conv(mut m, '${fp}.res2.conv2', f, f, 3, true, false, 120 + i)
		pn_add_conv(mut m, '${fp}.out_conv', f, f, 1, true, false, 130 + i)
	}
	pn_add_conv(mut m, 'head.conv1', f / 2, f, 3, true, false, 140)
	pn_add_conv(mut m, 'head.conv2', f / 4, f / 2, 3, true, false, 141)
	pn_add_conv(mut m, 'head.conv3', 1, f / 4, 1, true, false, 142)
	return m
}

fn test_depth_vit_loader_and_forward() {
	cfg := preproc.DepthVitConfig{
		patch_size:      2
		embed_dim:       4
		num_heads:       2
		mlp_dim:         8
		num_layers:      4
		hook_layers:     [0, 1, 2, 3]!
		reassemble_dims: [4, 4, 4, 4]!
		fusion_dim:      4
		readout_mode:    'project'
		base_grid_h:     2
		base_grid_w:     2
	}
	tmp_ok := os.join_path(os.temp_dir(), 'pn_depth_ok.safetensors')
	tmp_miss := os.join_path(os.temp_dir(), 'pn_depth_missing.safetensors')
	tmp_trunc := os.join_path(os.temp_dir(), 'pn_depth_trunc.safetensors')
	defer {
		os.rm(tmp_ok) or {}
		os.rm(tmp_miss) or {}
		os.rm(tmp_trunc) or {}
	}
	// Default-DENY: nonexistent file.
	if _ := preproc.load_depth_weights('/nonexistent/depth_model.safetensors', &cfg) {
		assert false, 'expected missing file error'
	}
	// Default-DENY: truncated file.
	os.write_file_array(tmp_trunc, [u8(1), 2, 3, 4])!
	if _ := preproc.load_depth_weights(tmp_trunc, &cfg) {
		assert false, 'expected truncated file error'
	}
	// Default-DENY: missing required tensor.
	mut tensors := build_tiny_depth_tensors(cfg)
	mut incomplete := tensors.clone()
	incomplete.delete('head.conv3.weight')
	pn_write_safetensors(tmp_miss, incomplete)!
	if _ := preproc.load_depth_weights(tmp_miss, &cfg) {
		assert false, 'expected missing tensor error'
	}
	// Valid full-graph forward pass (non-square/resized 8x8 -> 4x4 patch grid).
	pn_write_safetensors(tmp_ok, tensors)!
	model := preproc.load_depth_weights(tmp_ok, &cfg)!
	mut rgb := []u8{len: 8 * 8 * 3}
	for i in 0 .. rgb.len {
		rgb[i] = u8((i * 37) % 256)
	}
	depth_rgb := preproc.depth_preprocess_rgb(&model, rgb, 8, 8, false)!
	assert depth_rgb.len == 8 * 8 * 3
	nchw := []f32{len: 3 * 8 * 8, init: f32(index % 17) / 17.0}
	out := preproc.depth_forward_nchw(&model, nchw, 8, 8)!
	assert out.len == 64
	for v in out {
		assert core.is_finite_f32(v) && v >= 0.0
	}
	// Non-divisible dims (7x9 with patch_size=2) pad cleanly and return exact 7x9 output.
	odd_out := preproc.depth_forward_nchw(&model, []f32{len: 3 * 7 * 9, init: 0.25}, 7, 9)!
	assert odd_out.len == 63
	for v in odd_out {
		assert core.is_finite_f32(v) && v >= 0.0
	}

	// Verify exact bicubic kernel weights (Keys a=-0.75), constant preservation, and diff vs bilinear.
	assert math.abs(preproc.pn_cubic_weight(0.5) - 0.59375) < 1e-12
	assert math.abs(preproc.pn_cubic_weight(1.5) - (-0.09375)) < 1e-12
	const_in := []f32{len: 16, init: 3.25}
	const_bc := preproc.pn_bicubic_resize_nchw(const_in, 1, 4, 4, 7, 9, false)!
	for v in const_bc {
		assert math.abs(f64(v) - 3.25) < 1e-5
	}
	mut impulse := []f32{len: 16, init: 0.0}
	impulse[5] = 1.0
	bc_imp := preproc.pn_bicubic_resize_nchw(impulse, 1, 4, 4, 8, 8, false)!
	bl_imp := preproc.pn_bilinear_resize_nchw(impulse, 1, 4, 4, 8, 8, false)!
	mut max_diff := 0.0
	for i in 0 .. bc_imp.len {
		max_diff = math.max(max_diff, math.abs(f64(bc_imp[i] - bl_imp[i])))
	}
	assert max_diff > 1e-2, 'expected bicubic to differ from bilinear on impulse (diff=${max_diff})'

	// Verify exact ImageNet & custom normalization presets (not silently MiDaS).
	cfg_in := preproc.DepthVitConfig{
		patch_size:      2
		embed_dim:       4
		num_heads:       2
		mlp_dim:         8
		num_layers:      4
		hook_layers:     [0, 1, 2, 3]!
		reassemble_dims: [4, 4, 4, 4]!
		fusion_dim:      4
		readout_mode:    'project'
		base_grid_h:     2
		base_grid_w:     2
		input_norm:      .imagenet
	}
	im_mean, im_std := preproc.depth_norm_params(&cfg_in)!
	assert math.abs(f64(im_mean[0]) - 0.485) < 1e-6 && math.abs(f64(im_mean[1]) - 0.456) < 1e-6
		&& math.abs(f64(im_mean[2]) - 0.406) < 1e-6
	assert math.abs(f64(im_std[0]) - 0.229) < 1e-6 && math.abs(f64(im_std[1]) - 0.224) < 1e-6
		&& math.abs(f64(im_std[2]) - 0.225) < 1e-6
	// Build a non-saturated head (positive weights, zero biases) so ImageNet vs MiDaS norms
	// produce strictly distinct depth outputs through depth_preprocess_rgb.
	mut tensors_in := tensors.clone()
	tensors_in['head.conv1.weight'] = PnTestTensor{[i64(2), i64(4), i64(3), i64(3)], []f32{len: 72, init: 0.2}}
	tensors_in['head.conv1.bias'] = PnTestTensor{[i64(2)], []f32{len: 2, init: 0.5}}
	tensors_in['head.conv2.weight'] = PnTestTensor{[i64(1), i64(2), i64(3), i64(3)], []f32{len: 18, init: 0.2}}
	tensors_in['head.conv2.bias'] = PnTestTensor{[i64(1)], []f32{len: 1, init: 0.5}}
	tensors_in['head.conv3.weight'] = PnTestTensor{[i64(1), i64(1), i64(1), i64(1)], [f32(1.0)]}
	tensors_in['head.conv3.bias'] = PnTestTensor{[i64(1)], [f32(0.0)]}
	tmp_in := os.join_path(os.temp_dir(), 'pn_depth_in.safetensors')
	defer {
		os.rm(tmp_in) or {}
	}
	pn_write_safetensors(tmp_in, tensors_in)!
	model_in := preproc.load_depth_weights(tmp_in, &cfg_in)!
	model_mi := preproc.load_depth_weights(tmp_in, &cfg)!
	depth_in := preproc.depth_preprocess_rgb(&model_in, rgb, 8, 8, false)!
	assert depth_in.len == 8 * 8 * 3
	// Confirm ImageNet normalization produces distinct input tensor and output from MiDaS.
	mut nchw_in := []f32{len: 3 * 8 * 8}
	mut nchw_mi := []f32{len: 3 * 8 * 8}
	for i in 0 .. 64 {
		for ch in 0 .. 3 {
			px := f32(rgb[i * 3 + ch]) / 255.0
			nchw_in[ch * 64 + i] = (px - im_mean[ch]) / im_std[ch]
			nchw_mi[ch * 64 + i] = (px - 0.5) / 0.5
		}
	}
	out_in_direct := preproc.depth_forward_nchw(&model_in, nchw_in, 8, 8)!
	out_mi_direct := preproc.depth_forward_nchw(&model_mi, nchw_mi, 8, 8)!
	assert preproc.normalize_depth_to_rgb(out_in_direct, 8, 8, false)! == depth_in
	assert out_in_direct != out_mi_direct

	// Custom invalid norm_std <= 0 must fail closed at load time.
	cfg_bad_norm := preproc.DepthVitConfig{
		patch_size:      2
		embed_dim:       4
		num_heads:       2
		mlp_dim:         8
		num_layers:      4
		hook_layers:     [0, 1, 2, 3]!
		reassemble_dims: [4, 4, 4, 4]!
		fusion_dim:      4
		readout_mode:    'project'
		base_grid_h:     2
		base_grid_w:     2
		input_norm:      .custom
		norm_mean:       [f32(0.5), 0.5, 0.5]!
		norm_std:        [f32(0.5), 0.0, 0.5]!
	}
	if _ := preproc.load_depth_weights(tmp_ok, &cfg_bad_norm) {
		assert false, 'expected invalid custom norm_std rejection'
	}
}

fn test_normal_tilted_plane_oracle_and_head() {
	h, w := 8, 8
	a, b, strength := f32(0.35), f32(-0.20), f32(2.0)
	mut plane := []f32{len: h * w}
	for y in 0 .. h {
		for x in 0 .. w {
			plane[y * w + x] = a * f32(x) + b * f32(y) + 10.0
		}
	}
	nx := -f64(strength) * f64(a)
	ny := -f64(strength) * f64(b)
	inv := 1.0 / math.sqrt(nx * nx + ny * ny + 1.0)
	exp_r := preproc.clamp_u8_f32(f32((nx * inv + 1.0) * 127.5))
	exp_g := preproc.clamp_u8_f32(f32((ny * inv + 1.0) * 127.5))
	exp_b := preproc.clamp_u8_f32(f32((inv + 1.0) * 127.5))
	for op in [preproc.NormalOperator.sobel, .scharr] {
		nrgb := preproc.depth_to_normal_rgb(plane, h, w, strength, op)!
		assert nrgb.len == h * w * 3
		for y in 1 .. h - 1 {
			for x in 1 .. w - 1 {
				base := (y * w + x) * 3
				assert math.abs(int(nrgb[base]) - int(exp_r)) <= 1
				assert math.abs(int(nrgb[base + 1]) - int(exp_g)) <= 1
				assert math.abs(int(nrgb[base + 2]) - int(exp_b)) <= 1
			}
		}
	}
	// DirectX convention flips Y relative to OpenGL.
	n_gl := preproc.depth_to_normal_rgb_with_convention(plane, h, w, strength, .scharr, .opengl)!
	n_dx := preproc.depth_to_normal_rgb_with_convention(plane, h, w, strength, .scharr, .directx)!
	mid_b := (4 * w + 4) * 3
	assert n_gl[mid_b] == n_dx[mid_b] && n_gl[mid_b + 2] == n_dx[mid_b + 2]
	assert math.abs(int(n_dx[mid_b + 1]) - (255 - int(n_gl[mid_b + 1]))) <= 1
	// Constant depth -> exact front-facing normal (128, 128, 255).
	flat := preproc.depth_to_normal_rgb([]f32{len: 25, init: 3.0}, 5, 5, 1.0, .scharr)!
	assert flat[12 * 3] == 128 && flat[12 * 3 + 1] == 128 && flat[12 * 3 + 2] == 255
	// Default-DENY + neural normal head forward oracle.
	ncfg := preproc.NormalHeadConfig{ in_channels: 4, hidden_channels: 4 }
	if _ := preproc.load_normal_head_weights('/nonexistent/normal.safetensors', ncfg) {
		assert false, 'expected missing normal head error'
	}
	tmp_n := os.join_path(os.temp_dir(), 'pn_normal_head.safetensors')
	defer {
		os.rm(tmp_n) or {}
	}
	mut nm := map[string]PnTestTensor{}
	pn_add_conv(mut nm, 'normal.conv1', 4, 4, 3, true, false, 200)
	pn_add_conv(mut nm, 'normal.conv2', 4, 4, 3, true, false, 201)
	pn_add_conv(mut nm, 'normal.conv3', 3, 4, 1, true, false, 202)
	pn_write_safetensors(tmp_n, nm)!
	nmodel := preproc.load_normal_head_weights(tmp_n, ncfg)!
	feat := pn_det_vals(210, 4 * 4 * 4, 0.5)
	pred := preproc.normal_head_forward_rgb_with_convention(&nmodel, feat, 4, 4, ncfg.convention)!
	assert pred.len == 4 * 4 * 3
	pred_gl := preproc.normal_head_forward_rgb_with_convention(&nmodel, feat, 4, 4, .opengl)!
	assert pred_gl == pred
	pred_dx := preproc.normal_head_forward_rgb_with_convention(&nmodel, feat, 4, 4, .directx)!
	assert pred_dx.len == pred_gl.len
	for i in 0 .. 16 {
		vx := f64(pred[i * 3]) / 127.5 - 1.0
		vy := f64(pred[i * 3 + 1]) / 127.5 - 1.0
		vz := f64(pred[i * 3 + 2]) / 127.5 - 1.0
		norm := math.sqrt(vx * vx + vy * vy + vz * vz)
		assert math.abs(norm - 1.0) < 0.05
		// DirectX flips Y handedness while preserving X (R) and Z (B) exactly.
		assert pred_dx[i * 3] == pred_gl[i * 3]
		assert pred_dx[i * 3 + 2] == pred_gl[i * 3 + 2]
		assert math.abs(f64(pred_dx[i * 3 + 1]) - f64(255 - int(pred_gl[i * 3 + 1]))) <= 1.0
	}
}

fn test_pose_peaks_paf_association_raster_and_cnn() {
	h, w := 32, 32
	hw := h * w
	// Place all 18 joints of one synthetic upright person.
	coords := [
		[16, 4],
		[16, 8],
		[12, 8],
		[10, 13],
		[10, 18],
		[20, 8],
		[22, 13],
		[22, 18],
		[14, 16],
		[14, 22],
		[14, 28],
		[18, 16],
		[18, 22],
		[18, 28],
		[15, 3],
		[17, 3],
		[13, 4],
		[19, 4],
	]
	mut hm := []f32{len: 19 * hw}
	for p in 0 .. 18 {
		cx, cy := coords[p][0], coords[p][1]
		hm[p * hw + cy * w + cx] = 0.95
		if cx > 0 {
			hm[p * hw + cy * w + (cx - 1)] = 0.4
		}
		if cx + 1 < w {
			hm[p * hw + cy * w + (cx + 1)] = 0.4
		}
	}
	peaks := preproc.pose_extract_peaks(hm, h, w, 0.5)!
	for p in 0 .. 18 {
		assert peaks[p].len == 1
		assert int(peaks[p][0].x) == coords[p][0]
		assert int(peaks[p][0].y) == coords[p][1]
	}
	// Build aligned PAF field along all 19 limbs.
	mut pafs := []f32{len: 38 * hw}
	for k in 0 .. 19 {
		pa, pb := int(preproc.body18_limbs_flat[k * 2]), int(preproc.body18_limbs_flat[k * 2 + 1])
		ax, ay := f64(coords[pa][0]), f64(coords[pa][1])
		bx, by := f64(coords[pb][0]), f64(coords[pb][1])
		dx, dy := bx - ax, by - ay
		n := math.sqrt(dx * dx + dy * dy)
		ux, uy := f32(dx / n), f32(dy / n)
		cx, cy := int(preproc.body18_paf_flat[k * 2]) * hw, int(preproc.body18_paf_flat[k * 2 + 1]) * hw
		for s in 0 .. 10 {
			t := f64(s) / 9.0
			sx := core.clamp_i(int(math.round(ax + t * dx)), 0, w - 1)
			sy := core.clamp_i(int(math.round(ay + t * dy)), 0, h - 1)
			pafs[cx + sy * w + sx] = ux
			pafs[cy + sy * w + sx] = uy
		}
	}
	flat, persons := preproc.pose_associate_skeletons(peaks, pafs, h, w, 0.05, 4, 0.4)!
	assert persons.len == 1
	assert persons[0].valid_count == 18
	// Limbs 17 (r_shoulder 2 -> r_ear 16) and 18 (l_shoulder 5 -> l_ear 17) fill missing ears via found==1.
	mut p_ears_only := [][]preproc.PoseKeypoint{len: 18}
	p_ears_only[1] = [preproc.PoseKeypoint{ x: 16, y: 8, score: 0.9, id: 0 }]
	p_ears_only[2] = [preproc.PoseKeypoint{ x: 12, y: 8, score: 0.9, id: 1 }]
	p_ears_only[16] = [preproc.PoseKeypoint{ x: 13, y: 4, score: 0.9, id: 2 }]
	_, ear_persons := preproc.pose_associate_skeletons(p_ears_only, pafs, h, w, 0.05, 3, 0.4)!
	assert ear_persons.len == 1 && ear_persons[0].valid_count == 3 && ear_persons[0].keypoints[16] == 2
	// found==1 reverse fill (ia == -1, ib already matched) and found==2 overlap safety.
	mut p_rev := [][]preproc.PoseKeypoint{len: 18}
	p_rev[2] = [preproc.PoseKeypoint{ x: 12, y: 8, score: 0.9, id: 0 }]
	p_rev[3] = [preproc.PoseKeypoint{ x: 10, y: 13, score: 0.9, id: 1 }]
	p_rev[1] = [preproc.PoseKeypoint{ x: 16, y: 8, score: 0.9, id: 2 }]
	p_rev[16] = [preproc.PoseKeypoint{ x: 13, y: 4, score: 0.9, id: 3 }]
	_, rev_persons := preproc.pose_associate_skeletons(p_rev, pafs, h, w, 0.05, 4, 0.4)!
	assert rev_persons.len == 1 && rev_persons[0].valid_count == 4 && rev_persons[0].keypoints[1] == 2
	// Build two overlapping subsets sharing nose/neck (part 1) and verify no overwrite or double-count.
	mut p_ov := [][]preproc.PoseKeypoint{len: 18}
	p_ov[1] = [preproc.PoseKeypoint{ x: 16, y: 8, score: 0.9, id: 0 }]
	p_ov[2] = [preproc.PoseKeypoint{ x: 12, y: 8, score: 0.9, id: 1 },
		preproc.PoseKeypoint{ x: 12, y: 8, score: 0.85, id: 2 }]
	p_ov[16] = [preproc.PoseKeypoint{ x: 13, y: 4, score: 0.9, id: 3 }]
	_, ov_persons := preproc.pose_associate_skeletons(p_ov, pafs, h, w, 0.05, 2, 0.4)!
	for op in ov_persons {
		mut actual := 0
		for kp_id in op.keypoints {
			if kp_id >= 0 {
				actual++
			}
		}
		assert op.valid_count == actual
	}
	// Misaligned (zero) PAF field must reject association.
	_, none_persons := preproc.pose_associate_skeletons(peaks, []f32{len: 38 * hw}, h, w, 0.05, 4, 0.4)!
	assert none_persons.len == 0
	// Rasterizer must draw exact joint color at neck (index 1: [255, 85, 0]).
	canvas := preproc.pose_rasterize_skeletons(flat, persons, h, w, 1.0, 1.0, 1, 2)!
	neck_base := (coords[1][1] * w + coords[1][0]) * 3
	assert canvas[neck_base] == 255 && canvas[neck_base + 1] == 85 && canvas[neck_base + 2] == 0
	// Default-DENY + 2-stage pose CNN forward pass.
	pcfg := preproc.PoseNetConfig{ in_channels: 3, stem_channels: 4, mid_channels: 4, num_stages: 2 }
	if _ := preproc.load_pose_net_weights('/nonexistent/pose.safetensors', pcfg) {
		assert false, 'expected missing pose model error'
	}
	tmp_p := os.join_path(os.temp_dir(), 'pn_pose.safetensors')
	defer {
		os.rm(tmp_p) or {}
	}
	mut pm := map[string]PnTestTensor{}
	pn_add_conv(mut pm, 'pose.stem.0', 4, 3, 3, true, false, 300)
	pn_add_conv(mut pm, 'pose.stem.1', 4, 4, 3, true, false, 301)
	for s in 0 .. 2 {
		in_c := if s == 0 { 4 } else { 4 + 19 + 38 }
		sp := 'pose.stage.${s}'
		pn_add_conv(mut pm, '${sp}.hm.0', 4, in_c, 3, true, false, 310 + s * 10)
		pn_add_conv(mut pm, '${sp}.hm.1', 4, 4, 3, true, false, 311 + s * 10)
		pn_add_conv(mut pm, '${sp}.hm.2', 19, 4, 1, true, false, 312 + s * 10)
		pn_add_conv(mut pm, '${sp}.paf.0', 4, in_c, 3, true, false, 313 + s * 10)
		pn_add_conv(mut pm, '${sp}.paf.1', 4, 4, 3, true, false, 314 + s * 10)
		pn_add_conv(mut pm, '${sp}.paf.2', 38, 4, 1, true, false, 315 + s * 10)
	}
	pn_write_safetensors(tmp_p, pm)!
	pmodel := preproc.load_pose_net_weights(tmp_p, pcfg)!
	out_hm, out_paf, fh, fw := preproc.pose_net_forward(&pmodel, pn_det_vals(350, 3 * 6 * 6, 0.2), 6, 6)!
	assert fh == 6 && fw == 6 && out_hm.len == 19 * 36 && out_paf.len == 38 * 36
}

fn test_line_segment_grad_decode_raster_and_fpn() {
	// Synthetic white rectangle on black background -> crisp segments along edges.
	h, w := 32, 32
	mut rect := []u8{len: h * w * 3}
	for y in 8 .. 24 {
		for x in 6 .. 26 {
			base := (y * w + x) * 3
			rect[base], rect[base + 1], rect[base + 2] = 255, 255, 255
		}
	}
	segs := preproc.detect_line_segments_grad(rect, h, w, 10.0, 10.0, 20.0)!
	assert segs.len >= 4
	mut horiz, mut vert := 0, 0
	for s in segs {
		dx, dy := math.abs(f64(s.x2 - s.x1)), math.abs(f64(s.y2 - s.y1))
		if dx > dy * 3.0 {
			horiz++
		} else if dy > dx * 3.0 {
			vert++
		}
	}
	assert horiz >= 2 && vert >= 2
	// Rasterizer renders non-black anti-aliased pixels.
	drawn := preproc.rasterize_line_segments(segs, h, w, [u8(255), 255, 255]!)!
	mut lit := 0
	for i in 0 .. h * w {
		if drawn[i * 3] > 128 {
			lit++
		}
	}
	assert lit >= 40
	// Double-angle undirected orientation: thin white bar on black has antiparallel +/-180 edges.
	mut bar := []u8{len: h * w * 3}
	for x in 4 .. 28 {
		for y in 15 .. 17 {
			base := (y * w + x) * 3
			bar[base], bar[base + 1], bar[base + 2] = 255, 255, 255
		}
	}
	bar_segs := preproc.detect_line_segments_grad(bar, h, w, 10.0, 12.0, 15.0)!
	assert bar_segs.len >= 1
	// Verify double-angle difference between 1 deg and 179 deg is 2 deg.
	a1, a2 := 1.0 * math.pi / 180.0, 179.0 * math.pi / 180.0
	d2_bar := 2.0 * (a2 - a1)
	assert 0.5 * math.abs(math.atan2(math.sin(d2_bar), math.cos(d2_bar))) * 180.0 / math.pi < 2.01
	// Heatmap decoder exact coordinate & min_len filter.
	mut sc := []f32{len: 16}
	mut dp := []f32{len: 64}
	sc[5] = 0.9
	dp[5], dp[16 + 5], dp[32 + 5], dp[48 + 5] = -1.0, 0.0, 2.0, 0.0
	sc[10] = 0.9
	dp[10], dp[16 + 10], dp[32 + 10], dp[48 + 10] = 0.0, 0.0, 0.2, 0.0
	dec := preproc.line_seg_decode_heatmap(sc, dp, 4, 4, 0.5, 2.0, 2.0, 2.0)!
	assert dec.len == 1
	assert math.abs(f64(dec[0].x1) - 0.0) < 1e-4 && math.abs(f64(dec[0].x2) - 6.0) < 1e-4
	// Out-of-bounds heatmap displacement clamps cleanly to [0, fw*scale_x - 1].
	mut oob_dp := []f32{len: 64}
	oob_dp[5], oob_dp[16 + 5], oob_dp[32 + 5], oob_dp[48 + 5] = -10.0, -10.0, 20.0, 20.0
	dec_oob := preproc.line_seg_decode_heatmap(sc, oob_dp, 4, 4, 0.5, 1.0, 2.0, 2.0)!
	assert dec_oob.len == 1
	assert dec_oob[0].x1 == 0.0 && dec_oob[0].y1 == 0.0 && dec_oob[0].x2 == 7.0 && dec_oob[0].y2 == 7.0
	// Liang-Barsky clips extreme coordinates cleanly and rejects non-finite endpoints.
	clipped := preproc.rasterize_line_segments([preproc.LineSegment{ x1: -1e5, y1: 16.0, x2: 1e5, y2: 16.0, score: 1.0 }], h, w, [
		u8(255),
		255,
		255,
	]!)!
	assert clipped[(16 * w + 16) * 3] == 255
	if _ := preproc.rasterize_line_segments([preproc.LineSegment{ x1: f32(math.nan()), y1: 0.0, x2: 5.0, y2: 5.0, score: 1.0 }], h, w, [
		u8(255),
		255,
		255,
	]!) {
		assert false, 'expected non-finite endpoint rejection'
	}
	// Default-DENY + inverted-residual FPN forward pass.
	lcfg := preproc.LineSegConfig{ in_channels: 3, stem_channels: 4, hidden_channels: 4, expand_ratio: 2 }
	if _ := preproc.load_line_seg_weights('/nonexistent/lineseg.safetensors', lcfg) {
		assert false, 'expected missing lineseg model error'
	}
	tmp_l := os.join_path(os.temp_dir(), 'pn_lineseg.safetensors')
	defer {
		os.rm(tmp_l) or {}
	}
	mut lm := map[string]PnTestTensor{}
	pn_add_conv_bn(mut lm, 'lineseg.stem', 4, 3, 3, 400)
	specs := [[4, 4], [4, 4], [4, 4]]
	for bi in 0 .. 3 {
		ci, co := specs[bi][0], specs[bi][1]
		cm := ci * 2
		pn_add_conv_bn(mut lm, 'lineseg.block.${bi}.exp', cm, ci, 1, 410 + bi * 10)
		pn_add_conv_bn(mut lm, 'lineseg.block.${bi}.dw', cm, 1, 3, 411 + bi * 10)
		pn_add_conv_bn(mut lm, 'lineseg.block.${bi}.proj', co, cm, 1, 412 + bi * 10)
	}
	pn_add_conv(mut lm, 'lineseg.fpn.lat1', 4, 4, 1, true, false, 450)
	pn_add_conv(mut lm, 'lineseg.fpn.lat2', 4, 4, 1, true, false, 451)
	pn_add_conv(mut lm, 'lineseg.head.score', 1, 4, 1, true, false, 452)
	pn_add_conv(mut lm, 'lineseg.head.disp', 4, 4, 1, true, false, 453)
	pn_write_safetensors(tmp_l, lm)!
	lmodel := preproc.load_line_seg_weights(tmp_l, lcfg)!
	lsc, ldp, lfh, lfw := preproc.line_seg_head_forward(&lmodel, pn_det_vals(460, 3 * 8 * 8, 0.3), 8, 8)!
	assert lfh == 4 && lfw == 4 && lsc.len == 16 && ldp.len == 64
	for v in lsc {
		assert v >= 0.0 && v <= 1.0
	}
}

fn test_seg_palette_argmax_and_ppm_fpn_oracle() {
	pal := preproc.seg_palette_150()
	assert pal.len == 150
	assert pal[0] == [u8(120), 120, 120]!
	assert pal[2] == [u8(6), 230, 230]!
	assert pal[12] == [u8(150), 5, 61]!
	assert pal[48] == pal[6] // Official dataset palette shares [140, 140, 140] for road & skyscraper.
	assert pal[149] == [u8(92), 0, 255]!
	mut seen := map[u32]bool{}
	for c in pal {
		seen[(u32(c[0]) << 16) | (u32(c[1]) << 8) | u32(c[2])] = true
	}
	assert seen.len == 149
	// Mask rendering & out-of-range rejection.
	mrgb := preproc.seg_mask_to_rgb([0, 2, 12, 149], 2, 2)!
	assert mrgb[0..3] == [u8(120), 120, 120]
	assert mrgb[9..12] == [u8(92), 0, 255]
	if _ := preproc.seg_mask_to_rgb([150], 1, 1) {
		assert false, 'expected out-of-range class rejection'
	}
	// Argmax logits oracle.
	mut logits := []f32{len: 4 * 2 * 2, init: -1.0}
	logits[0 * 4 + 0] = 3.0
	logits[1 * 4 + 1] = 3.0
	logits[2 * 4 + 2] = 3.0
	logits[3 * 4 + 3] = 3.0
	argb := preproc.seg_argmax_to_rgb(logits, 4, 2, 2)!
	assert argb == preproc.seg_mask_to_rgb([0, 1, 2, 3], 2, 2)!
	// Adaptive average pool exact FP64 oracle (4x4 -> 2x2).
	mut grid := []f32{len: 16}
	for i in 0 .. 16 {
		grid[i] = f32(i + 1)
	}
	pooled := preproc.pn_adaptive_avg_pool2d(grid, 1, 4, 4, 2, 2)!
	assert math.abs(f64(pooled[0]) - 3.5) < 1e-6
	assert math.abs(f64(pooled[1]) - 5.5) < 1e-6
	assert math.abs(f64(pooled[2]) - 11.5) < 1e-6
	assert math.abs(f64(pooled[3]) - 13.5) < 1e-6
	// Default-DENY + PPM(1,2,3,6)+FPN forward pass.
	scfg := preproc.SegHeadConfig{ in_channels: [4, 4, 4, 4], fpn_dim: 4, num_classes: 150 }
	if _ := preproc.load_seg_head_weights('/nonexistent/seg.safetensors', scfg) {
		assert false, 'expected missing seg model error'
	}
	tmp_s := os.join_path(os.temp_dir(), 'pn_seg.safetensors')
	defer {
		os.rm(tmp_s) or {}
	}
	mut sm := map[string]PnTestTensor{}
	for i in 0 .. 4 {
		pn_add_conv_bn(mut sm, 'seg.ppm.${i}', 4, 4, 1, 500 + i)
	}
	pn_add_conv_bn(mut sm, 'seg.ppm_bottleneck', 4, 4 + 16, 3, 510)
	for i in 0 .. 3 {
		pn_add_conv_bn(mut sm, 'seg.lat.${i}', 4, 4, 1, 520 + i)
		pn_add_conv_bn(mut sm, 'seg.fpn.${i}', 4, 4, 3, 530 + i)
	}
	pn_add_conv_bn(mut sm, 'seg.fpn_bottleneck', 4, 16, 3, 540)
	pn_add_conv(mut sm, 'seg.cls', 150, 4, 1, true, false, 550)
	pn_write_safetensors(tmp_s, sm)!
	smodel := preproc.load_seg_head_weights(tmp_s, scfg)!
	feats := [
		pn_det_vals(560, 4 * 8 * 8, 0.2),
		pn_det_vals(561, 4 * 4 * 4, 0.2),
		pn_det_vals(562, 4 * 2 * 2, 0.2),
		pn_det_vals(563, 4 * 1 * 1, 0.2),
	]
	out_logits, oh, ow := preproc.seg_head_forward(&smodel, feats, [8, 4, 2, 1], [8, 4, 2, 1])!
	assert oh == 8 && ow == 8 && out_logits.len == 150 * 64
	seg_img := preproc.seg_argmax_to_rgb(out_logits, 150, oh, ow)!
	assert seg_img.len == 8 * 8 * 3
}

fn test_preprocess_rgb_cpu_with_neural_all_branches() {
	tmp_d := os.join_path(os.temp_dir(), 'pn_dispatch_depth.safetensors')
	tmp_n := os.join_path(os.temp_dir(), 'pn_dispatch_normal.safetensors')
	tmp_p := os.join_path(os.temp_dir(), 'pn_dispatch_pose.safetensors')
	tmp_l := os.join_path(os.temp_dir(), 'pn_dispatch_lineseg.safetensors')
	tmp_s := os.join_path(os.temp_dir(), 'pn_dispatch_seg.safetensors')
	defer {
		for fp in [tmp_d, tmp_n, tmp_p, tmp_l, tmp_s] {
			os.rm(fp) or {}
		}
	}
	mut rgb8 := []u8{len: 8 * 8 * 3}
	for i in 0 .. rgb8.len {
		rgb8[i] = u8((i * 29) % 256)
	}
	// 1. Depth dispatch.
	dcfg := preproc.DepthVitConfig{
		patch_size:      2
		embed_dim:       4
		num_heads:       2
		mlp_dim:         8
		num_layers:      4
		hook_layers:     [0, 1, 2, 3]!
		reassemble_dims: [4, 4, 4, 4]!
		fusion_dim:      4
		readout_mode:    'project'
		base_grid_h:     2
		base_grid_w:     2
	}
	pn_write_safetensors(tmp_d, build_tiny_depth_tensors(dcfg))!
	d_out := preproc.preprocess_rgb_cpu_with_neural(.depth, rgb8, 8, 8, &core.PreprocParams{},
		&preproc.NeuralPreprocPaths{
			depth_path: tmp_d
			depth_cfg:  &dcfg
		})!
	assert d_out.len == rgb8.len

	// 2. Normal dispatch (in_channels=4 constructs RGB+luma features; DirectX flips Y).
	ncfg := preproc.NormalHeadConfig{
		in_channels:     4
		hidden_channels: 4
		convention:      .directx
	}
	mut nm := map[string]PnTestTensor{}
	pn_add_conv(mut nm, 'normal.conv1', 4, 4, 3, true, false, 600)
	pn_add_conv(mut nm, 'normal.conv2', 4, 4, 3, true, false, 601)
	pn_add_conv(mut nm, 'normal.conv3', 3, 4, 1, true, false, 602)
	pn_write_safetensors(tmp_n, nm)!
	n_out := preproc.preprocess_rgb_cpu_with_neural(.normal, rgb8, 8, 8, &core.PreprocParams{},
		&preproc.NeuralPreprocPaths{
			normal_path: tmp_n
			normal_cfg:  ncfg
		})!
	assert n_out.len == rgb8.len

	// 3. OpenPose dispatch.
	pcfg := preproc.PoseNetConfig{
		in_channels:   3
		stem_channels: 4
		mid_channels:  4
		num_stages:    1
	}
	mut pm := map[string]PnTestTensor{}
	pn_add_conv(mut pm, 'pose.stem.0', 4, 3, 3, true, false, 610)
	pn_add_conv(mut pm, 'pose.stem.1', 4, 4, 3, true, false, 611)
	pn_add_conv(mut pm, 'pose.stage.0.hm.0', 4, 4, 3, true, false, 612)
	pn_add_conv(mut pm, 'pose.stage.0.hm.1', 4, 4, 3, true, false, 613)
	pn_add_conv(mut pm, 'pose.stage.0.hm.2', 19, 4, 1, true, false, 614)
	pn_add_conv(mut pm, 'pose.stage.0.paf.0', 4, 4, 3, true, false, 615)
	pn_add_conv(mut pm, 'pose.stage.0.paf.1', 4, 4, 3, true, false, 616)
	pn_add_conv(mut pm, 'pose.stage.0.paf.2', 38, 4, 1, true, false, 617)
	pn_write_safetensors(tmp_p, pm)!
	p_out := preproc.preprocess_rgb_cpu_with_neural(.openpose, rgb8, 8, 8, &core.PreprocParams{},
		&preproc.NeuralPreprocPaths{
			pose_path: tmp_p
			pose_cfg:  pcfg
		})!
	assert p_out.len == rgb8.len

	// 4. MLSD neural dispatch.
	lcfg := preproc.LineSegConfig{
		in_channels:     3
		stem_channels:   4
		hidden_channels: 4
		expand_ratio:    2
	}
	mut lm := map[string]PnTestTensor{}
	pn_add_conv_bn(mut lm, 'lineseg.stem', 4, 3, 3, 620)
	for bi in 0 .. 3 {
		pn_add_conv_bn(mut lm, 'lineseg.block.${bi}.exp', 8, 4, 1, 630 + bi * 10)
		pn_add_conv_bn(mut lm, 'lineseg.block.${bi}.dw', 8, 1, 3, 631 + bi * 10)
		pn_add_conv_bn(mut lm, 'lineseg.block.${bi}.proj', 4, 8, 1, 632 + bi * 10)
	}
	pn_add_conv(mut lm, 'lineseg.fpn.lat1', 4, 4, 1, true, false, 660)
	pn_add_conv(mut lm, 'lineseg.fpn.lat2', 4, 4, 1, true, false, 661)
	pn_add_conv(mut lm, 'lineseg.head.score', 1, 4, 1, true, false, 662)
	pn_add_conv(mut lm, 'lineseg.head.disp', 4, 4, 1, true, false, 663)
	pn_write_safetensors(tmp_l, lm)!
	l_out := preproc.preprocess_rgb_cpu_with_neural(.mlsd, rgb8, 8, 8, &core.PreprocParams{},
		&preproc.NeuralPreprocPaths{
			line_seg_path: tmp_l
			line_seg_cfg:  lcfg
		})!
	assert l_out.len == rgb8.len

	// 5. Seg head dispatch (requires pyramid backbone features; fails fast if omitted).
	scfg := preproc.SegHeadConfig{
		in_channels: [4, 4, 4, 4]
		fpn_dim:     4
		num_classes: 150
	}
	mut sm := map[string]PnTestTensor{}
	for i in 0 .. 4 {
		pn_add_conv_bn(mut sm, 'seg.ppm.${i}', 4, 4, 1, 670 + i)
	}
	pn_add_conv_bn(mut sm, 'seg.ppm_bottleneck', 4, 20, 3, 680)
	for i in 0 .. 3 {
		pn_add_conv_bn(mut sm, 'seg.lat.${i}', 4, 4, 1, 690 + i)
		pn_add_conv_bn(mut sm, 'seg.fpn.${i}', 4, 4, 3, 700 + i)
	}
	pn_add_conv_bn(mut sm, 'seg.fpn_bottleneck', 4, 16, 3, 710)
	pn_add_conv(mut sm, 'seg.cls', 150, 4, 1, true, false, 720)
	pn_write_safetensors(tmp_s, sm)!
	mut no_feat_err := false
	_ := preproc.preprocess_rgb_cpu_with_neural(.seg, rgb8, 8, 8, &core.PreprocParams{},
		&preproc.NeuralPreprocPaths{
			seg_path: tmp_s
			seg_cfg:  scfg
		}) or {
		no_feat_err = true
		[]u8{}
	}
	assert no_feat_err
	seg_feats := [
		pn_det_vals(730, 4 * 8 * 8, 0.2),
		pn_det_vals(731, 4 * 4 * 4, 0.2),
		pn_det_vals(732, 4 * 2 * 2, 0.2),
		pn_det_vals(733, 4 * 1 * 1, 0.2),
	]
	s_out := preproc.preprocess_rgb_cpu_with_neural(.seg, rgb8, 8, 8, &core.PreprocParams{},
		&preproc.NeuralPreprocPaths{
			seg_path:     tmp_s
			seg_cfg:      scfg
			seg_features: seg_feats
			seg_heights:  [8, 4, 2, 1]
			seg_widths:   [8, 4, 2, 1]
		})!
	assert s_out.len == rgb8.len
}

fn test_depth_anything_v2_small_config_and_optional_layers() {
	v2 := preproc.depth_anything_v2_small_config()
	assert v2.patch_size == 14
	assert v2.embed_dim == 384
	assert v2.num_heads == 6
	assert v2.mlp_dim == 1536
	assert v2.num_layers == 12
	assert v2.hook_layers == [2, 5, 8, 11]!
	assert v2.reassemble_dims == [48, 96, 192, 384]!
	assert v2.fusion_dim == 64
	assert v2.head_mid_dim == 32
	assert v2.base_grid_h == 37
	assert v2.base_grid_w == 37
	assert v2.readout_mode == 'ignore'
	assert v2.input_norm == .imagenet

	// Tiny config exercising head_mid_dim != fusion_dim/4, ls1/ls2, and backbone.layernorm.
	cfg := preproc.DepthVitConfig{
		patch_size:      2
		embed_dim:       4
		num_heads:       2
		mlp_dim:         8
		num_layers:      4
		hook_layers:     [0, 1, 2, 3]!
		reassemble_dims: [4, 4, 4, 4]!
		fusion_dim:      8
		head_mid_dim:    6
		readout_mode:    'ignore'
		base_grid_h:     2
		base_grid_w:     2
		input_norm:      .imagenet
	}
	tmp_base := os.join_path(os.temp_dir(), 'pn_depth_opt_base.safetensors')
	tmp_ls := os.join_path(os.temp_dir(), 'pn_depth_opt_ls.safetensors')
	tmp_bln := os.join_path(os.temp_dir(), 'pn_depth_opt_bln.safetensors')
	tmp_bad_bln := os.join_path(os.temp_dir(), 'pn_depth_opt_bad_bln.safetensors')
	defer {
		os.rm(tmp_base) or {}
		os.rm(tmp_ls) or {}
		os.rm(tmp_bln) or {}
		os.rm(tmp_bad_bln) or {}
	}
	mut tensors := build_tiny_depth_tensors(cfg)
	// Override head.conv2 / head.conv3 for head_mid_dim=6 (instead of fusion_dim/4=2).
	pn_add_conv(mut tensors, 'head.conv2', 6, 4, 3, true, false, 141)
	pn_add_conv(mut tensors, 'head.conv3', 1, 6, 1, true, false, 142)
	// Ensure head biases/weights can produce distinct positive non-flat outputs.
	pn_write_safetensors(tmp_base, tensors)!
	m_base := preproc.load_depth_weights(tmp_base, &cfg)!
	assert m_base.head_c2.c_out == 6 && m_base.head_c3.c_in == 6

	mut with_ls := tensors.clone()
	for i in 0 .. cfg.num_layers {
		with_ls['backbone.blocks.${i}.ls1.weight'] = PnTestTensor{[i64(4)], [
			f32(0.25),
			0.5,
			0.75,
			1.25,
		]}
		with_ls['backbone.blocks.${i}.ls2.weight'] = PnTestTensor{[i64(4)], [f32(1.5), 0.4, 0.8,
			0.2]}
	}
	pn_write_safetensors(tmp_ls, with_ls)!
	m_ls := preproc.load_depth_weights(tmp_ls, &cfg)!
	assert m_ls.blocks[0].ls1.len == 4 && m_ls.blocks[0].ls2.len == 4

	mut with_bln := with_ls.clone()
	with_bln['backbone.layernorm.weight'] = PnTestTensor{[i64(4)], [f32(1.3), 0.7, 1.1, 0.9]}
	with_bln['backbone.layernorm.bias'] = PnTestTensor{[i64(4)], [f32(0.1), -0.2, 0.15, -0.05]}
	pn_write_safetensors(tmp_bln, with_bln)!
	m_bln := preproc.load_depth_weights(tmp_bln, &cfg)!
	assert m_bln.backbone_ln.w.len == 4 && m_bln.backbone_ln.b.len == 4

	// Partial backbone.layernorm (weight without bias) must fail loudly.
	mut bad_bln := with_ls.clone()
	bad_bln['backbone.layernorm.weight'] = PnTestTensor{[i64(4)], [f32(1.0), 1.0, 1.0, 1.0]}
	pn_write_safetensors(tmp_bad_bln, bad_bln)!
	if _ := preproc.load_depth_weights(tmp_bad_bln, &cfg) {
		assert false, 'expected incomplete backbone.layernorm error'
	}

	nchw := []f32{len: 3 * 8 * 8, init: f32(index % 23) / 23.0}
	out_base := preproc.depth_forward_nchw(&m_base, nchw, 8, 8)!
	out_ls := preproc.depth_forward_nchw(&m_ls, nchw, 8, 8)!
	out_bln := preproc.depth_forward_nchw(&m_bln, nchw, 8, 8)!
	assert out_base.len == 64 && out_ls.len == 64 && out_bln.len == 64
	mut diff_ls := 0.0
	mut diff_bln := 0.0
	for i in 0 .. 64 {
		assert core.is_finite_f32(out_base[i]) && core.is_finite_f32(out_ls[i]) && core.is_finite_f32(out_bln[i])
		diff_ls += math.abs(f64(out_ls[i] - out_base[i]))
		diff_bln += math.abs(f64(out_bln[i] - out_ls[i]))
	}
	assert diff_ls > 1e-6, 'expected ls1/ls2 scaling to change forward output'
	assert diff_bln > 1e-6, 'expected backbone.layernorm to change forward output'

	// Verify depth_preprocess_rgb_resized preserves exact target HxW on non-square input.
	mut rgb := []u8{len: 28 * 42 * 3}
	for i in 0 .. rgb.len {
		rgb[i] = u8((i * 29 + 11) % 256)
	}
	rgb_out, depth_hw := preproc.depth_preprocess_rgb_resized(&m_bln, rgb, 28, 42, 16, false)!
	assert rgb_out.len == 28 * 42 * 3
	assert depth_hw.len == 28 * 42
	for v in depth_hw {
		assert core.is_finite_f32(v)
	}
}

fn test_neural_preproc_runtime_ready_and_engine_preprocess() {
	base_dir := os.join_path(os.temp_dir(), 'pn_rt_preproc_${os.getpid()}')
	env_dir := os.join_path(base_dir, 'env_preprocs')
	cn_parent := os.join_path(base_dir, 'models')
	cn_dir := os.join_path(cn_parent, 'controlnet')
	fb_dir := os.join_path(cn_parent, 'preprocessors')
	os.mkdir_all(env_dir) or { panic(err) }
	os.mkdir_all(cn_dir) or { panic(err) }
	os.mkdir_all(fb_dir) or { panic(err) }
	prev_env := os.getenv('ES_PREPROC_DIR')
	defer {
		if prev_env.len > 0 {
			os.setenv('ES_PREPROC_DIR', prev_env, true)
		} else {
			os.unsetenv('ES_PREPROC_DIR')
		}
		os.rmdir_all(base_dir) or {}
	}

	// 1. Missing file -> empty ready list.
	os.setenv('ES_PREPROC_DIR', env_dir, true)
	mut e := new_diffusion_engine(DiffusionEngineConfig{
		controlnet_dir: cn_dir
	})
	assert e.ready_neural_preprocessors() == []string{}

	// 2. Invalid header (missing required tensor) -> empty ready list (fail-closed).
	env_model := os.join_path(env_dir, preproc.preproc_depth_v2_small_filename)
	mut bad_hdr := map[string]PnTestTensor{}
	bad_hdr['backbone.patch_embed.weight'] = PnTestTensor{[i64(4), 3, 2, 2], pn_det_vals(1, 48, 0.1)}
	pn_write_safetensors(env_model, bad_hdr)!
	assert e.ready_neural_preprocessors() == []string{}

	// 3. Valid header in ES_PREPROC_DIR -> ['depth', 'normal'].
	cfg := preproc.DepthVitConfig{
		patch_size:      2
		embed_dim:       4
		num_heads:       2
		mlp_dim:         8
		num_layers:      4
		hook_layers:     [0, 1, 2, 3]!
		reassemble_dims: [4, 4, 4, 4]!
		fusion_dim:      4
		readout_mode:    'ignore'
		base_grid_h:     2
		base_grid_w:     2
	}
	mut tensors := build_tiny_depth_tensors(cfg)
	tensors['head.conv1.bias'] = PnTestTensor{[i64(2)], [f32(0.5), 0.5]}
	tensors['head.conv2.weight'] = PnTestTensor{[i64(1), 2, 3, 3], pn_det_vals(141, 18, 0.5)}
	tensors['head.conv2.bias'] = PnTestTensor{[i64(1)], [f32(1.0)]}
	tensors['head.conv3.weight'] = PnTestTensor{[i64(1), 1, 1, 1], [f32(1.0)]}
	tensors['head.conv3.bias'] = PnTestTensor{[i64(1)], [f32(0.25)]}
	pn_write_safetensors(env_model, tensors)!
	assert e.ready_neural_preprocessors() == ['depth', 'normal']

	// 4. Unset ES_PREPROC_DIR -> fallback to <parent(controlnet_dir)>/preprocessors.
	os.unsetenv('ES_PREPROC_DIR')
	assert e.ready_neural_preprocessors() == []string{}
	fb_model := os.join_path(fb_dir, preproc.preproc_depth_v2_small_filename)
	pn_write_safetensors(fb_model, tensors)!
	assert e.ready_neural_preprocessors() == ['depth', 'normal']

	// 5. End-to-end engine.preprocess_image for .depth and .normal via cached model.
	tiny_model := preproc.load_depth_weights(fb_model, &cfg)!
	e.neural_preproc = &preproc.NeuralPreprocCache{
		loaded:      true
		path:        fb_model
		depth_model: &tiny_model
	}
	mut src_rgb := []u8{len: 8 * 8 * 3}
	for y in 0 .. 8 {
		for x in 0 .. 8 {
			i := (y * 8 + x) * 3
			src_rgb[i] = u8(x * 32)
			src_rgb[i + 1] = u8(y * 32)
			src_rgb[i + 2] = u8(((x + y) * 18) % 256)
		}
	}
	src_png := imaging.encode_image(src_rgb, 8, 8, 3, .png, 100, 0)!
	src_b64 := base64.encode(src_png.data)

	d_enc := e.preprocess_image(src_b64, .depth, core.PreprocParams{})!
	d_dec := imaging.decode_image(d_enc.data)!
	assert d_dec.width == 8 && d_dec.height == 8
	mut d_min := u8(255)
	mut d_max := u8(0)
	for v in d_dec.pixels {
		if v < d_min {
			d_min = v
		}
		if v > d_max {
			d_max = v
		}
	}
	assert d_max > d_min, 'expected non-flat neural depth PNG output'

	n_enc := e.preprocess_image(src_b64, .normal, core.PreprocParams{ normal_strength: 2.5 })!
	n_dec := imaging.decode_image(n_enc.data)!
	assert n_dec.width == 8 && n_dec.height == 8
	mut n_min := u8(255)
	mut n_max := u8(0)
	for v in n_dec.pixels {
		if v < n_min {
			n_min = v
		}
		if v > n_max {
			n_max = v
		}
	}
	assert n_max > n_min, 'expected non-flat neural normal PNG output'
}

fn pn_im2col_nhwc_ref(x_g []f32, in_g int, h int, w int, ow int, kh int, kw int, stride int, pad int, col0 int, nc int) []f32 {
	k_dim := in_g * kh * kw
	mut out := []f32{len: nc * k_dim}
	in_hw := h * w
	for j in 0 .. nc {
		p := col0 + j
		oy := p / ow
		ox := p % ow
		iy0 := oy * stride - pad
		ix0 := ox * stride - pad
		mut idx := 0
		for ic in 0 .. in_g {
			for ky in 0 .. kh {
				iy := iy0 + ky
				for kx in 0 .. kw {
					ix := ix0 + kx
					if iy >= 0 && iy < h && ix >= 0 && ix < w {
						out[j * k_dim + idx] = x_g[ic * in_hw + iy * w + ix]
					}
					idx++
				}
			}
		}
	}
	return out
}

fn pn_col2im_nhwc_ref(col_t []f32, h int, w int, c_out int, oh int, ow int, kh int, kw int, stride int, pad int, bias []f32) []f32 {
	out_hw := oh * ow
	ksz := kh * kw
	m_dim := c_out * ksz
	mut out := []f32{len: c_out * out_hw}
	for oc in 0 .. c_out {
		bv := if bias.len > 0 { bias[oc] } else { f32(0.0) }
		for i in 0 .. out_hw {
			out[oc * out_hw + i] = bv
		}
		col_base := oc * ksz
		for iy in 0 .. h {
			for ix in 0 .. w {
				row_off := (iy * w + ix) * m_dim + col_base
				for ky in 0 .. kh {
					oy := iy * stride - pad + ky
					if oy < 0 || oy >= oh {
						continue
					}
					for kx in 0 .. kw {
						ox := ix * stride - pad + kx
						if ox >= 0 && ox < ow {
							out[oc * out_hw + oy * ow + ox] += col_t[row_off + ky * kw + kx]
						}
					}
				}
			}
		}
	}
	return out
}

fn test_preproc_kernels_nhwc_helpers_and_guards() {
	nil_f := &f32(unsafe { nil })
	dummy := [f32(1.0)]
	mut dummy_out := [f32(0.0)]

	// Invalid/null argument guards across all public C preprocessor kernels.
	assert cpu_ops.preproc_linear_f32(nil_f, 1, 1, dummy.data, nil_f, 1, dummy_out.data) == -1
	assert cpu_ops.preproc_linear_f32(dummy.data, 0, 1, dummy.data, nil_f, 1, dummy_out.data) == -1
	assert cpu_ops.preproc_conv2d_nchw_f32(nil_f, 1, 1, 1, dummy.data, nil_f, 1, 1, 1, 1, 0, 1,
		dummy_out.data) == -1
	assert cpu_ops.preproc_conv2d_nchw_f32(dummy.data, 3, 2, 2, dummy.data, nil_f, 2, 1, 1, 1, 0, 2,
		dummy_out.data) == -1
	assert cpu_ops.preproc_conv_transpose2d_nchw_f32(nil_f, 1, 1, 1, dummy.data, nil_f, 1, 1, 1, 1,
		0, dummy_out.data) == -1
	assert cpu_ops.preproc_conv_transpose2d_nchw_f32(dummy.data, 1, 1, 1, dummy.data, nil_f, 1, 1, 1,
		1, 5, dummy_out.data) == -1
	assert cpu_ops.preproc_mhsa_f32(nil_f, 4, dummy.data, 4, dummy.data, 4, 1, 1, 4, 2, dummy_out.data) == -1
	assert cpu_ops.preproc_mhsa_f32(dummy.data, 4, dummy.data, 4, dummy.data, 4, 1, 1, 5, 2,
		dummy_out.data) == -1
	assert cpu_ops.preproc_im2col_nhwc_f32(nil_f, 1, 2, 2, 2, 2, 3, 3, 1, 1, 0, 4, dummy_out.data) == -1
	assert cpu_ops.preproc_im2col_nhwc_f32(dummy.data, 1, 2, 2, 2, 2, 3, 3, 1, -1, 0, 4,
		dummy_out.data) == -1
	assert cpu_ops.preproc_transpose_add_bias_f32(nil_f, 2, 2, nil_f, 0, 4, dummy_out.data) == -1
	assert cpu_ops.preproc_transpose_add_bias_f32(dummy.data, 3, 2, nil_f, 2, 4, dummy_out.data) == -1
	assert cpu_ops.preproc_col2im_nhwc_f32(nil_f, 2, 2, 1, 4, 4, 3, 3, 2, 1, nil_f, dummy_out.data) == -1
	assert cpu_ops.preproc_col2im_nhwc_f32(dummy.data, 2, 2, 1, 4, 4, 3, 3, 0, 1, nil_f,
		dummy_out.data) == -1

	// im2col_nhwc: small single-threaded with padding boundaries (iy<0, iy>=h, ix<0, ix>=w) and col0>0.
	{
		in_g, h, w, oh, ow, kh, kw, stride, pad, col0, nc := 2, 4, 4, 4, 4, 3, 3, 1, 1, 3, 13
		x_g := pn_det_vals(201, in_g * h * w, 1.0)
		mut got := []f32{len: nc * in_g * kh * kw, init: -999.0}
		rc := cpu_ops.preproc_im2col_nhwc_f32(x_g.data, i32(in_g), i32(h), i32(w), i32(oh), i32(ow),
			i32(kh), i32(kw), i32(stride), i32(pad), i32(col0), i32(nc), got.data)
		assert rc == 0
		ref := pn_im2col_nhwc_ref(x_g, in_g, h, w, ow, kh, kw, stride, pad, col0, nc)
		for i in 0 .. ref.len {
			assert got[i] == ref[i], 'im2col small idx=${i} got=${got[i]} ref=${ref[i]}'
		}
	}

	// im2col_nhwc: large multi-threaded path (>= 16384 output elements).
	{
		in_g, h, w, oh, ow, kh, kw, stride, pad, col0, nc := 8, 16, 16, 16, 16, 3, 3, 1, 1, 0, 256
		x_g := pn_det_vals(202, in_g * h * w, 1.0)
		mut got := []f32{len: nc * in_g * kh * kw, init: -999.0}
		rc := cpu_ops.preproc_im2col_nhwc_f32(x_g.data, i32(in_g), i32(h), i32(w), i32(oh), i32(ow),
			i32(kh), i32(kw), i32(stride), i32(pad), i32(col0), i32(nc), got.data)
		assert rc == 0
		ref := pn_im2col_nhwc_ref(x_g, in_g, h, w, ow, kh, kw, stride, pad, col0, nc)
		for i in 0 .. ref.len {
			assert got[i] == ref[i], 'im2col mt idx=${i} got=${got[i]} ref=${ref[i]}'
		}
	}

	// transpose_add_bias: small with/without bias and non-zero col0 sentinel preservation.
	{
		nc, out_g, col0, out_hw := 7, 5, 3, 12
		y_t := pn_det_vals(203, nc * out_g, 1.0)
		bias := pn_det_vals(204, out_g, 0.5)
		sentinel := f32(-77.5)
		mut got_b := []f32{len: out_g * out_hw, init: sentinel}
		rc_b := cpu_ops.preproc_transpose_add_bias_f32(y_t.data, i32(nc), i32(out_g), bias.data,
			i32(col0), i32(out_hw), got_b.data)
		assert rc_b == 0
		for oc in 0 .. out_g {
			for p in 0 .. out_hw {
				v := got_b[oc * out_hw + p]
				if p >= col0 && p < col0 + nc {
					expected := y_t[(p - col0) * out_g + oc] + bias[oc]
					assert math.abs(f64(v - expected)) < 1e-6
				} else {
					assert v == sentinel, 'transpose_add_bias overwrote out-of-range oc=${oc} p=${p}'
				}
			}
		}

		mut got_nb := []f32{len: out_g * out_hw, init: sentinel}
		rc_nb := cpu_ops.preproc_transpose_add_bias_f32(y_t.data, i32(nc), i32(out_g), nil_f,
			i32(col0), i32(out_hw), got_nb.data)
		assert rc_nb == 0
		for oc in 0 .. out_g {
			for j in 0 .. nc {
				assert got_nb[oc * out_hw + col0 + j] == y_t[j * out_g + oc]
			}
		}
	}

	// transpose_add_bias: large multi-threaded path (>= 16384 elements).
	{
		nc, out_g, col0, out_hw := 256, 80, 0, 256
		y_t := pn_det_vals(205, nc * out_g, 1.0)
		bias := pn_det_vals(206, out_g, 0.25)
		mut got := []f32{len: out_g * out_hw, init: -999.0}
		rc := cpu_ops.preproc_transpose_add_bias_f32(y_t.data, i32(nc), i32(out_g), bias.data,
			i32(col0), i32(out_hw), got.data)
		assert rc == 0
		for oc in 0 .. out_g {
			for j in 0 .. nc {
				expected := y_t[j * out_g + oc] + bias[oc]
				assert math.abs(f64(got[oc * out_hw + j] - expected)) < 1e-6
			}
		}
	}

	// col2im_nhwc: small single-threaded with overlap + out-of-bounds (with and without bias).
	{
		h, w, c_out, oh, ow, kh, kw, stride, pad := 3, 4, 3, 6, 8, 3, 3, 2, 1
		col_t := pn_det_vals(207, h * w * c_out * kh * kw, 0.5)
		bias := pn_det_vals(208, c_out, 0.3)
		mut got_b := []f32{len: c_out * oh * ow, init: -999.0}
		rc_b := cpu_ops.preproc_col2im_nhwc_f32(col_t.data, i32(h), i32(w), i32(c_out), i32(oh),
			i32(ow), i32(kh), i32(kw), i32(stride), i32(pad), bias.data, got_b.data)
		assert rc_b == 0
		ref_b := pn_col2im_nhwc_ref(col_t, h, w, c_out, oh, ow, kh, kw, stride, pad, bias)
		for i in 0 .. ref_b.len {
			assert math.abs(f64(got_b[i] - ref_b[i])) < 1e-5
		}

		mut got_nb := []f32{len: c_out * oh * ow, init: -999.0}
		rc_nb := cpu_ops.preproc_col2im_nhwc_f32(col_t.data, i32(h), i32(w), i32(c_out), i32(oh),
			i32(ow), i32(kh), i32(kw), i32(stride), i32(pad), nil_f, got_nb.data)
		assert rc_nb == 0
		ref_nb := pn_col2im_nhwc_ref(col_t, h, w, c_out, oh, ow, kh, kw, stride, pad, []f32{})
		for i in 0 .. ref_nb.len {
			assert math.abs(f64(got_nb[i] - ref_nb[i])) < 1e-5
		}
	}

	// col2im_nhwc: large multi-threaded path (>= 16384 elements).
	{
		h, w, c_out, oh, ow, kh, kw, stride, pad := 16, 16, 16, 32, 32, 2, 2, 2, 0
		col_t := pn_det_vals(209, h * w * c_out * kh * kw, 0.25)
		bias := pn_det_vals(210, c_out, 0.1)
		mut got := []f32{len: c_out * oh * ow, init: -999.0}
		rc := cpu_ops.preproc_col2im_nhwc_f32(col_t.data, i32(h), i32(w), i32(c_out), i32(oh),
			i32(ow), i32(kh), i32(kw), i32(stride), i32(pad), bias.data, got.data)
		assert rc == 0
		ref := pn_col2im_nhwc_ref(col_t, h, w, c_out, oh, ow, kh, kw, stride, pad, bias)
		for i in 0 .. ref.len {
			assert math.abs(f64(got[i] - ref[i])) < 1e-5
		}
	}

	// MHSA heap-allocated scores path (n_kv = 2049 > 2048 stack buffer) vs FP64 oracle.
	{
		n_q, n_kv, dim, num_heads := 1, 2049, 4, 2
		hd_dim := dim / num_heads
		scale := 1.0 / math.sqrt(f64(hd_dim))
		q := [f32(1.0), 0.0, 0.0, 1.0]
		mut k := []f32{len: n_kv * dim}
		mut v := []f32{len: n_kv * dim}
		for j in 0 .. n_kv {
			for d in 0 .. dim {
				k[j * dim + d] = f32(math.sin(f64((j + 1) * 7 + (d + 1) * 13) * 0.1))
				v[j * dim + d] = f32(math.cos(f64((j + 1) * 5 + (d + 1) * 11) * 0.1))
			}
		}
		mut got := []f32{len: n_q * dim}
		rc := cpu_ops.preproc_mhsa_f32(q.data, i32(dim), k.data, i32(dim), v.data, i32(dim),
			i32(n_q), i32(n_kv), i32(dim), i32(num_heads), got.data)
		assert rc == 0
		for hd in 0 .. num_heads {
			ho := hd * hd_dim
			mut ms := -1e30
			mut scores := []f64{len: n_kv}
			for j in 0 .. n_kv {
				mut dot := 0.0
				for d in 0 .. hd_dim {
					dot += f64(q[ho + d]) * f64(k[j * dim + ho + d])
				}
				s := dot * scale
				scores[j] = s
				if s > ms {
					ms = s
				}
			}
			mut es := 0.0
			for j in 0 .. n_kv {
				e := math.exp(scores[j] - ms)
				scores[j] = e
				es += e
			}
		for d in 0 .. hd_dim {
			mut acc := 0.0
			for j in 0 .. n_kv {
				acc += (scores[j] / es) * f64(v[j * dim + ho + d])
			}
			assert math.abs(f64(got[ho + d]) - acc) < 1e-5, 'mhsa heap hd=${hd} d=${d} got=${got[ho + d]} ref=${acc}'
		}
		}
	}
}

fn test_pn_gpu_scratch_reuse_free_and_groups_guard() {
	// Zero/negative groups must return an error cleanly instead of dividing by zero.
	if _, _, _ := preproc.pn_conv2d_nchw([]f32{len: 4}, 1, 2, 2, []f32{len: 1}, []f32{}, 1, 1, 1,
		1, 0, 0) {
		assert false, 'groups=0 must fail cleanly'
	}
	if _, _, _ := preproc.pn_conv2d_nchw([]f32{len: 4}, 1, 2, 2, []f32{len: 1}, []f32{}, 1, 1, 1,
		1, 0, -2) {
		assert false, 'groups<0 must fail cleanly'
	}

	// External caller can pass a reusable PnGpuScratch and explicitly free() it.
	mut sc := preproc.PnGpuScratch{}
	defer {
		sc.free()
	}
	x_lin := []f32{len: 64 * 64, init: f32((index % 13) - 6) * 0.05}
	w_lin := []f32{len: 64 * 64, init: f32((index % 11) - 5) * 0.03}
	b_lin := []f32{len: 64, init: f32(index) * 0.01}
	y1 := preproc.pn_linear_rows(x_lin, 64, 64, w_lin, b_lin, 64, scratch: &sc) or { panic(err) }
	y2 := preproc.pn_linear_rows(x_lin, 64, 64, w_lin, b_lin, 64) or { panic(err) }
	assert y1.len == y2.len
	for i in 0 .. y1.len {
		assert math.abs(f64(y1[i] - y2[i])) < 1e-4, 'pn_linear_rows scratch mismatch at ${i}'
	}

	xc := []f32{len: 16 * 16 * 16, init: f32((index % 7) - 3) * 0.1}
	wc := []f32{len: 16 * 16 * 9, init: f32((index % 5) - 2) * 0.05}
	bc := []f32{len: 16, init: 0.02}
	c1, oh1, ow1 := preproc.pn_conv2d_nchw(xc, 16, 16, 16, wc, bc, 16, 3, 3, 1, 1, 1,
		scratch: &sc) or { panic(err) }
	c2, oh2, ow2 := preproc.pn_conv2d_nchw(xc, 16, 16, 16, wc, bc, 16, 3, 3, 1, 1, 1) or {
		panic(err)
	}
	assert oh1 == oh2 && ow1 == ow2 && c1.len == c2.len
	for i in 0 .. c1.len {
		assert math.abs(f64(c1[i] - c2[i])) < 1e-4, 'pn_conv2d_nchw scratch mismatch at ${i}'
	}

	xt := []f32{len: 16 * 12 * 12, init: f32((index % 9) - 4) * 0.07}
	wt := []f32{len: 16 * 16 * 16, init: f32((index % 7) - 3) * 0.04}
	bt := []f32{len: 16, init: -0.01}
	t1, th1, tw1 := preproc.pn_conv_transpose2d_nchw(xt, 16, 12, 12, wt, bt, 16, 4, 4, 4, 0,
		scratch: &sc) or { panic(err) }
	t2, th2, tw2 := preproc.pn_conv_transpose2d_nchw(xt, 16, 12, 12, wt, bt, 16, 4, 4, 4, 0) or {
		panic(err)
	}
	assert th1 == th2 && tw1 == tw2 && t1.len == t2.len
	for i in 0 .. t1.len {
		assert math.abs(f64(t1[i] - t2[i])) < 1e-4, 'pn_conv_transpose2d_nchw scratch mismatch at ${i}'
	}
	// Explicit free() + idempotent second free() via defer must succeed cleanly.
	sc.free()
}
