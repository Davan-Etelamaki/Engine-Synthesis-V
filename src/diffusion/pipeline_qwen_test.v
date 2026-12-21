// Scope: End-to-end QwenImagePipeline txt2img, img2img/inpaint, RGBA, LoRA, ControlNet, and zero disk writes.
// Targets: same-seed determinism, seed delta, RGBA PNG alpha output, mask blend, CN w=0 identity, LoRA swap.
// Invariants: zero temp/output files written on disk, prefix KV-cache reused across steps, no cross-request bleed.
module diffusion

import encoding.base64
import math
import media
import os
import tokenizer

struct MockControlAdapter {
	adapter_name string
	tok_len      int
	hidden_dim   int
}

fn (m MockControlAdapter) forward(control_rgb []u8, width int, height int, latent []f32, sigma f32, weight f32, mode ControlMode) ![]f32 {
	_ = width
	_ = height
	_ = latent
	_ = sigma
	_ = weight
	_ = mode
	if control_rgb.len == 0 {
		return error('MockControlAdapter: empty control_rgb')
	}
	// Emit a non-constant channel residual per token so LayerNorm does not annihilate it.
	mut out := []f32{len: m.tok_len * m.hidden_dim}
	for t := 0; t < m.tok_len; t++ {
		for d := 0; d < m.hidden_dim; d++ {
			idx := t * m.hidden_dim + d
			px := f32(control_rgb[idx % control_rgb.len]) / f32(255.0)
			sign := if d % 2 == 0 { f32(1.0) } else { f32(-1.0) }
			phase := f32((t * 3 + d) % 7) * f32(0.125)
			out[idx] = sign * (px + f32(0.25) + phase)
		}
	}
	return out
}

fn (m MockControlAdapter) name() string {
	return m.adapter_name
}

fn build_tiny_qwen_bpe_tokenizer() &tokenizer.BpeTokenizer {
	mut vocab := map[string]u32{}
	vocab[' '] = u32(1)
	for i := 0; i < 26; i++ {
		ch := u8(`a` + i)
		vocab[ch.ascii_str()] = u32(2 + i)
	}
	tok := tokenizer.new_bpe_tokenizer(vocab, []string{}, map[string]u32{})
	return &tok
}

fn build_tiny_qwen_pipeline(arch DiffusionArch) !QwenImagePipeline {
	te_cfg := QwenTextEncoderConfig{
		preset:              if arch == .qwen_image_21 { .qwen3_vl_8b } else { .qwen2_5_vl_7b }
		num_hidden_layers:   1
		hidden_size:         16
		intermediate_size:   32
		num_attention_heads: 4
		num_key_value_heads: 2
		head_dim:            4
		vocab_size:          256
		rope_theta:          5000000.0
		rms_norm_eps:        1e-6
		mrope_section:       [1, 1, 0]!
		interleaved_mrope:   arch == .qwen_image_21
		has_vision:          false
		weight_format:       .bf16
	}
	te_w := init_qwen_text_encoder_weights_deterministic(&te_cfg, u64(11))!
	te_base := new_qwen_text_encoder(te_cfg, te_w)!
	te := QwenTextEncoder{
		cfg:     te_base.cfg
		weights: te_base.weights
		bpe:     build_tiny_qwen_bpe_tokenizer()
	}

	dit_cfg := QwenDitConfig{
		arch:                arch
		num_layers:          2
		hidden_size:         16
		num_attention_heads: 2
		attention_head_dim:  8
		mlp_ratio:           2
		intermediate_size:   32
		axes_dims_rope:      [2, 2, 4]!
		causal_condition:    arch == .qwen_image_21
		context_in_dim:      16
		in_channels:         4
		out_channels:        4
		patch_size:          1
		eps:                 1e-6
		rope_theta:          10000.0
		weight_format:       .bf16
	}
	dit_w := init_qwen21_dit_weights_deterministic(&dit_cfg, u64(22))!
	dit := new_qwen21_dit(dit_cfg, dit_w)!

	vae_cfg := QwenVaeConfig{
		preset:               if arch == .qwen_image_21 { .qwen_image_21 } else { .qwen_image_v1 }
		base_dim:             8
		decoder_base_dim:     8
		dim_mult:             [1, 2]
		in_channels:          if arch == .qwen_image_21 { 4 } else { 3 }
		out_channels:         if arch == .qwen_image_21 { 4 } else { 3 }
		z_dim:                4
		scale_factor_spatial: 2
		num_res_blocks:       1
		use_channel_rmsnorm:  arch == .qwen_image_21
		time_conv_2d:         arch == .qwen_image_21
		eps:                  1e-6
		latents_mean:         []f32{len: 4, init: f32(0.0)}
		latents_std:          []f32{len: 4, init: f32(1.0)}
		has_calibrated_stats: true
	}
	vae_w := init_qwen21_vae_weights_deterministic(&vae_cfg, u64(33), 1)!
	vae := new_qwen21_vae(vae_cfg, vae_w, 0, 0, .cosine, false)!

	res := media.new_residency_manager(u64(1024 * 1024 * 1024), u64(256 * 1024 * 1024), u64(256 * 1024 * 1024))
	return new_qwen_image_pipeline(arch, te, dit, vae, res, false)
}

fn test_qwen_pipeline_determinism_seed_delta_and_rgba() {
	mut pipe := build_tiny_qwen_pipeline(.qwen_image_21) or { panic(err) }
	pipe.set_embedding_registry(new_embedding_registry())
	assert pipe.select_residency_mode(u64(1024)) == .resident

	req := ImageGenRequest{
		model:         'qwen-image-2.1-turbo'
		prompt:        'a lantern glowing in fog'
		n:             1
		width:         4
		height:        4
		steps:         8
		cfg_scale:     1.0
		sampler:       .euler
		scheduler:     .flow_match_turbo
		seed:          1234
		output_format: .png
		background:    .transparent
	}
	imgs_a := pipe.generate(req) or { panic(err) }
	assert imgs_a.len == 1
	assert imgs_a[0].channels == 4
	assert imgs_a[0].mime_type == 'image/png'
	assert pipe.last_stats.steps_executed == 8
	assert pipe.last_stats.prefix_cache_misses == 1
	assert pipe.last_stats.prefix_cache_hits == 7

	imgs_b := pipe.generate(req) or { panic(err) }
	assert imgs_a[0].data == imgs_b[0].data

	// Different seed yields distinct output.
	req_diff := ImageGenRequest{
		model:         req.model
		prompt:        req.prompt
		n:             1
		width:         4
		height:        4
		steps:         8
		cfg_scale:     1.0
		sampler:       .euler
		scheduler:     .flow_match_turbo
		seed:          5678
		output_format: .png
		background:    .transparent
	}
	imgs_c := pipe.generate(req_diff) or { panic(err) }
	assert imgs_c[0].data != imgs_a[0].data

	// Multi-stage hires_refine executes cleanly.
	req_hires := ImageGenRequest{
		model:         req.model
		prompt:        req.prompt
		n:             1
		width:         4
		height:        4
		steps:         4
		cfg_scale:     1.0
		sampler:       .dpmpp_2m
		scheduler:     .flow_match
		seed:          42
		output_format: .png
		background:    .opaque
		stages:        [
			WorkflowStage{
				kind:      .txt2img
				width:     4
				height:    4
				steps:     3
				cfg_scale: 1.0
				denoise:   1.0
				sampler:   .euler
				scheduler: .flow_match
			},
			WorkflowStage{
				kind:      .hires_refine
				width:     8
				height:    8
				steps:     3
				cfg_scale: 1.0
				denoise:   0.5
				sampler:   .unipc
				scheduler: .flow_match
			},
		]
	}
	hires := pipe.generate(req_hires) or { panic(err) }
	assert hires[0].width == 8 && hires[0].height == 8
	assert pipe.last_stats.stages_executed == 2

	// Confirm zero temp/output files created inside a fresh scratch dir.
	check_dir := os.join_path(os.temp_dir(), 'qwen_pipe_zero_io_${os.getpid()}')
	os.mkdir_all(check_dir) or { panic(err) }
	defer {
		os.rmdir_all(check_dir) or {}
	}
	prev_cwd := os.getwd()
	os.chdir(check_dir) or { panic(err) }
	_ = pipe.generate(req) or { panic(err) }
	files := os.ls(check_dir) or { panic(err) }
	os.chdir(prev_cwd) or {}
	assert files.len == 0
}

fn test_qwen_pipeline_lora_hotswap_and_controlnet_identity() {
	mut pipe := build_tiny_qwen_pipeline(.qwen_image_21) or { panic(err) }
	base_req := ImageGenRequest{
		model:         'qwen-image-2.1-turbo'
		prompt:        'ceramic mug on stone'
		n:             1
		width:         4
		height:        4
		steps:         4
		cfg_scale:     1.0
		sampler:       .euler
		scheduler:     .flow_match_turbo
		seed:          77
		output_format: .png
		background:    .opaque
	}
	base_img := pipe.generate(base_req) or { panic(err) }

	// Register LoRA and verify A -> none restores bit-for-bit baseline.
	pipe.register_lora('style_a', {
		'transformer_blocks.0.attn.to_v':   [
			RuntimeLoraLayer{
				a_weights: philox_randn_f32(u64(101), 2 * 16)
				b_weights: philox_randn_f32(u64(102), 16 * 2)
				rank:      2
				in_dim:    16
				out_dim:   16
				scale:     4.0
			},
		]
		'transformer_blocks.1.img_mlp.out': [
			RuntimeLoraLayer{
				a_weights: philox_randn_f32(u64(103), 2 * 32)
				b_weights: philox_randn_f32(u64(104), 16 * 2)
				rank:      2
				in_dim:    32
				out_dim:   16
				scale:     4.0
			},
		]
	}) or { panic(err) }
	lora_req := ImageGenRequest{
		model:         base_req.model
		prompt:        base_req.prompt
		n:             1
		width:         4
		height:        4
		steps:         4
		cfg_scale:     1.0
		sampler:       .euler
		scheduler:     .flow_match_turbo
		seed:          77
		output_format: .png
		background:    .opaque
		loras:         [LoraUnit{ name: 'style_a', weight: 1.0 }]
	}
	lora_img := pipe.generate(lora_req) or { panic(err) }
	assert lora_img[0].data != base_img[0].data

	after_img := pipe.generate(base_req) or { panic(err) }
	assert after_img[0].data == base_img[0].data

	// ControlNet weight=0 exact identity and weight>0 measurable delta.
	mut ctrl_px := []u8{len: 4 * 4 * 3, init: 200}
	ctrl_png := encode_png(ctrl_px, 4, 4, 3) or { panic(err) }
	ctrl_b64 := base64.encode(ctrl_png)
	pipe.register_control_adapter(MockControlAdapter{
		adapter_name: 'mock-ctrl'
		tok_len:      4
		hidden_dim:   16
	}) or { panic(err) }

	cn0_req := ImageGenRequest{
		model:         base_req.model
		prompt:        base_req.prompt
		n:             1
		width:         4
		height:        4
		steps:         4
		cfg_scale:     1.0
		sampler:       .euler
		scheduler:     .flow_match_turbo
		seed:          77
		output_format: .png
		background:    .opaque
		controlnets:   [
			ControlNetUnit{
				model:     'mock-ctrl'
				image_b64: ctrl_b64
				weight:    0.0
			},
		]
	}
	cn0_img := pipe.generate(cn0_req) or { panic(err) }
	assert cn0_img[0].data == base_img[0].data
	assert pipe.last_stats.controlnet_active_steps == 0

	cn1_req := ImageGenRequest{
		model:         base_req.model
		prompt:        base_req.prompt
		n:             1
		width:         4
		height:        4
		steps:         4
		cfg_scale:     1.0
		sampler:       .euler
		scheduler:     .flow_match_turbo
		seed:          77
		output_format: .png
		background:    .opaque
		controlnets:   [
			ControlNetUnit{
				model:     'mock-ctrl'
				image_b64: ctrl_b64
				weight:    0.9
			},
		]
	}
	cn1_img := pipe.generate(cn1_req) or { panic(err) }
	assert cn1_img[0].data != base_img[0].data
	assert pipe.last_stats.controlnet_active_steps == 4
}

fn test_qwen_pipeline_img2img_and_inpaint_mask_blend() {
	mut pipe := build_tiny_qwen_pipeline(.qwen_image_21) or { panic(err) }
	// 4x4 RGBA base image with distinct left/right halves.
	mut base_px := []u8{len: 4 * 4 * 4}
	mut mask_px := []u8{len: 4 * 4 * 3}
	for y := 0; y < 4; y++ {
		for x := 0; x < 4; x++ {
			idx := y * 4 + x
			base_px[idx * 4] = 10
			base_px[idx * 4 + 1] = 200
			base_px[idx * 4 + 2] = 30
			base_px[idx * 4 + 3] = 255
			// Left half masked out (0 = preserve exact original), right half editable (255).
			mv := if x < 2 { u8(0) } else { u8(255) }
			mask_px[idx * 3] = mv
			mask_px[idx * 3 + 1] = mv
			mask_px[idx * 3 + 2] = mv
		}
	}
	base_b64 := base64.encode(encode_png(base_px, 4, 4, 4) or { panic(err) })
	mask_b64 := base64.encode(encode_png(mask_px, 4, 4, 3) or { panic(err) })

	edit_req := ImageEditRequest{
		base:         ImageGenRequest{
			model:         'qwen-image-2.1-turbo'
			prompt:        'golden sparks'
			n:             1
			width:         4
			height:        4
			steps:         4
			cfg_scale:     1.0
			sampler:       .heun
			scheduler:     .flow_match
			seed:          99
			output_format: .png
			background:    .transparent
		}
		image_b64:    base_b64
		mask_b64:     mask_b64
		strength:     0.75
		mask_feather: 0
	}
	edited := pipe.edit(edit_req) or { panic(err) }
	assert edited.len == 1
	decoded := decode_image(edited[0].data) or { panic(err) }
	assert decoded.width == 4 && decoded.height == 4 && decoded.channels == 4
	// Unmasked left-half pixel (x=0,y=0) must match base pixel verbatim.
	assert decoded.pixels[0] == base_px[0]
	assert decoded.pixels[1] == base_px[1]
	assert decoded.pixels[2] == base_px[2]
	assert decoded.pixels[3] == base_px[3]

	// Verify Qwen-Image v1 RGB pipeline also works end-to-end.
	mut pipe_v1 := build_tiny_qwen_pipeline(.qwen_image_v1) or { panic(err) }
	v1_imgs := pipe_v1.generate(ImageGenRequest{
		model:         'qwen-image-v1'
		prompt:        'mountain lake'
		n:             1
		width:         4
		height:        4
		steps:         3
		cfg_scale:     1.5
		sampler:       .euler
		scheduler:     .flow_match
		seed:          7
		output_format: .png
		background:    .opaque
	}) or { panic(err) }
	assert v1_imgs.len == 1
	assert v1_imgs[0].channels == 3
}

// init_qwen_text_encoder_weights_deterministic creates deterministic, finite,
// properly scaled FP32 weights for tiny-scale CPU parity and integration testing.
fn scaled_philox_vec(seed u64, count int, scale f32) []f32 {
	mut v := philox_randn_f32(seed, count)
	for i := 0; i < v.len; i++ {
		v[i] *= scale
	}
	return v
}

fn init_qwen_text_encoder_weights_deterministic(cfg &QwenTextEncoderConfig, seed u64) !QwenTextEncoderWeights {
	cfg.validate()!
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv_dim := cfg.num_key_value_heads * cfg.head_dim
	inv_h := f32(1.0 / math.sqrt(f64(h)))
	inv_i := f32(1.0 / math.sqrt(f64(inter)))
	embed := scaled_philox_vec(seed ^ u64(0x1001), cfg.vocab_size * h, f32(0.5))
	mut final_norm := []f32{len: h, init: f32(1.0)}
	mut layers := []QwenEncoderLayerWeights{cap: cfg.num_hidden_layers}
	for l := 0; l < cfg.num_hidden_layers; l++ {
		base := seed ^ (u64(l + 1) * u64(0x9E3779B97F4A7C15))
		layers << QwenEncoderLayerWeights{
			input_norm: []f32{len: h, init: f32(1.0)}
			post_norm:  []f32{len: h, init: f32(1.0)}
			wq:         scaled_philox_vec(base ^ u64(11), h * h, inv_h)
			wk:         scaled_philox_vec(base ^ u64(17), kv_dim * h, inv_h)
			wv:         scaled_philox_vec(base ^ u64(23), kv_dim * h, inv_h)
			wo:         scaled_philox_vec(base ^ u64(29), h * h, inv_h)
			w_gate:     scaled_philox_vec(base ^ u64(31), inter * h, inv_h)
			w_up:       scaled_philox_vec(base ^ u64(37), inter * h, inv_h)
			w_down:     scaled_philox_vec(base ^ u64(41), h * inter, inv_i)
		}
	}
	return QwenTextEncoderWeights{
		embed_tokens: embed
		final_norm:   final_norm
		layers:       layers
	}
}

// init_qwen21_dit_weights_deterministic creates deterministic, finite, properly
// scaled FP32 weights matching cfg for tiny-scale CPU proofs and pipeline tests.
fn init_qwen21_dit_weights_deterministic(cfg &QwenDitConfig, seed u64) !QwenDitWeights {
	cfg.validate()!
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	in_p := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_p := cfg.out_channels * cfg.patch_size * cfg.patch_size
	inv_h := f32(0.5 / math.sqrt(f64(h)))
	inv_i := f32(0.5 / math.sqrt(f64(inter)))
	inv_in := f32(0.5 / math.sqrt(f64(in_p)))
	inv_ctx := f32(0.5 / math.sqrt(f64(cfg.context_in_dim)))

	mut blocks := []QwenDitBlockWeights{cap: cfg.num_layers}
	for l := 0; l < cfg.num_layers; l++ {
		b := seed ^ (u64(l + 1) * u64(0x9E3779B97F4A7C15))
		blocks << QwenDitBlockWeights{
			norm_q:       []f32{len: cfg.attention_head_dim, init: f32(1.0)}
			norm_k:       []f32{len: cfg.attention_head_dim, init: f32(1.0)}
			to_q:         scaled_philox_vec(b ^ u64(11), h * h, inv_h)
			to_k:         scaled_philox_vec(b ^ u64(13), h * h, inv_h)
			to_v:         scaled_philox_vec(b ^ u64(17), h * h, inv_h)
			to_out:       scaled_philox_vec(b ^ u64(19), h * h, inv_h)
			mlp_gate:     scaled_philox_vec(b ^ u64(23), inter * h, inv_h)
			mlp_proj:     scaled_philox_vec(b ^ u64(29), inter * h, inv_h)
			mlp_out:      scaled_philox_vec(b ^ u64(31), h * inter, inv_i)
			pre_norm_eps: cfg.eps
		}
	}
	return QwenDitWeights{
		img_in:        scaled_philox_vec(seed ^ u64(101), h * in_p, inv_in)
		modulation_w:  scaled_philox_vec(seed ^ u64(103), 4 * h * h, inv_h)
		norm_out_w:    scaled_philox_vec(seed ^ u64(107), h * h, inv_h)
		proj_out_w:    scaled_philox_vec(seed ^ u64(109), out_p * h, inv_h)
		time_lin1:     scaled_philox_vec(seed ^ u64(113), h * h, inv_h)
		time_lin2:     scaled_philox_vec(seed ^ u64(127), h * h, inv_h)
		txt_in_layer:  scaled_philox_vec(seed ^ u64(131), h * cfg.context_in_dim, inv_ctx)
		txt_out_layer: scaled_philox_vec(seed ^ u64(137), h * h, inv_h)
		txt_norm:      []f32{len: cfg.context_in_dim, init: f32(1.0)}
		blocks:        blocks
	}
}

fn init_conv2d_det(seed u64, c_out int, c_in int, kh int, kw int) QwenVaeConv2d {
	scale := f32(0.5 / math.sqrt(f64(c_in * kh * kw)))
	return QwenVaeConv2d{
		weight: scaled_philox_vec(seed, c_out * c_in * kh * kw, scale)
		bias:   []f32{len: c_out, init: f32(0.0)}
		c_out:  c_out
		c_in:   c_in
		kh:     kh
		kw:     kw
	}
}

fn init_res_block_det(seed u64, c_in int, c_out int, kh int, kw int, with_time bool) QwenVaeResBlock {
	has_short := c_in != c_out
	short := if has_short {
		init_conv2d_det(seed ^ u64(51), c_out, c_in, 1, 1)
	} else {
		QwenVaeConv2d{}
	}
	tconv := if with_time {
		init_conv2d_det(seed ^ u64(73), c_out, c_out, 1, 1)
	} else {
		QwenVaeConv2d{}
	}
	return QwenVaeResBlock{
		norm1_gamma: []f32{len: c_in, init: f32(1.0)}
		conv1:       init_conv2d_det(seed ^ u64(11), c_out, c_in, kh, kw)
		norm2_gamma: []f32{len: c_out, init: f32(1.0)}
		conv2:       init_conv2d_det(seed ^ u64(23), c_out, c_out, kh, kw)
		shortcut:    short
		has_short:   has_short
		time_conv:   tconv
		has_time:    with_time
	}
}

fn init_mid_attn_det(seed u64, c int) QwenVaeMidAttn {
	return QwenVaeMidAttn{
		norm_gamma: []f32{len: c, init: f32(1.0)}
		to_q:       init_conv2d_det(seed ^ u64(101), c, c, 1, 1)
		to_k:       init_conv2d_det(seed ^ u64(103), c, c, 1, 1)
		to_v:       init_conv2d_det(seed ^ u64(107), c, c, 1, 1)
		to_out:     init_conv2d_det(seed ^ u64(109), c, c, 1, 1)
	}
}

// init_qwen21_vae_weights_deterministic constructs compact 2D-only FP32 weights
// matching cfg for CPU reference, RGBA preservation, and tiling proofs.
fn init_qwen21_vae_weights_deterministic(cfg &QwenVaeConfig, seed u64, kernel_size int) !QwenVaeWeights {
	cfg.validate()!
	if kernel_size != 1 && kernel_size != 3 {
		return error('vae kernel_size must be 1 or 3, got ${kernel_size}')
	}
	eb := cfg.base_dim
	db := cfg.decoder_base_dim
	z := cfg.z_dim
	mut enc_blocks := []QwenVaeResBlock{cap: cfg.num_res_blocks}
	for i := 0; i < cfg.num_res_blocks; i++ {
		enc_blocks << init_res_block_det(seed ^ u64(200 + i * 31), eb, eb, kernel_size, kernel_size, cfg.time_conv_2d)
	}
	mut dec_blocks := []QwenVaeResBlock{cap: cfg.num_res_blocks}
	for i := 0; i < cfg.num_res_blocks; i++ {
		dec_blocks << init_res_block_det(seed ^ u64(600 + i * 31), db, db, kernel_size, kernel_size, cfg.time_conv_2d)
	}
	return QwenVaeWeights{
		enc_conv_in:     init_conv2d_det(seed ^ u64(1), eb, cfg.in_channels, kernel_size, kernel_size)
		enc_blocks:      enc_blocks
		enc_mid_attn:    init_mid_attn_det(seed ^ u64(400), eb)
		enc_norm_out:    []f32{len: eb, init: f32(1.0)}
		enc_conv_out:    init_conv2d_det(seed ^ u64(2), 2 * z, eb, kernel_size, kernel_size)
		quant_conv:      init_conv2d_det(seed ^ u64(3), 2 * z, 2 * z, 1, 1)
		post_quant_conv: init_conv2d_det(seed ^ u64(4), z, z, 1, 1)
		dec_conv_in:     init_conv2d_det(seed ^ u64(5), db, z, kernel_size, kernel_size)
		dec_mid_attn:    init_mid_attn_det(seed ^ u64(800), db)
		dec_blocks:      dec_blocks
		dec_norm_out:    []f32{len: db, init: f32(1.0)}
		dec_conv_out:    init_conv2d_det(seed ^ u64(6), cfg.out_channels, db, kernel_size, kernel_size)
	}
}

fn test_qwen_edit_forwards_all_gen_request_fields_and_dims() {
	mut pipe := build_tiny_qwen_pipeline(.qwen_image_21) or { panic(err) }
	base_px := []u8{len: 4 * 4 * 3, init: u8(120)}
	base_b64 := base64.encode(encode_png(base_px, 4, 4, 3) or { panic(err) })
	mask_b64 := base64.encode(encode_png([]u8{len: 4 * 4 * 3, init: u8(255)}, 4, 4, 3) or {
		panic(err)
	})
	// Explicit user dims (0 falls back to base_img dims; explicit non-zero dims honored).
	zero_dim_imgs := pipe.edit(ImageEditRequest{
		base:      ImageGenRequest{
			model:           'qwen-image-2.1-turbo'
			prompt:          'soft light'
			n:               1
			width:           0
			height:          0
			steps:           2
			cfg_scale:       1.5
			sampler:         .euler
			scheduler:       .flow_match
			seed:            11
			guidance_mode:   .apg
			rescale_phi:     0.5
			clip_skip:       2
			cache_mode:      .teacache
			attn_backend:    .sage2
			pag_scale:       1.2
			nag_scale:       1.1
			apg_momentum:    0.2
			color_match:     'stats'
			regional_zones:  [PromptZone{ x1: 0.0, y1: 0.0, x2: 1.0, y2: 1.0, prompt: 'sky', weight: 1.0 }]
			reference_guide: ReferenceGuideConfig{ weight: 0.5, style_fidelity: 0.5 }
			output_format:   .png
			background:      .opaque
		}
		image_b64: base_b64
		strength:  0.5
	}) or { panic(err) }
	assert zero_dim_imgs.len == 1 && zero_dim_imgs[0].width == 4 && zero_dim_imgs[0].height == 4
	// Masked edit with mismatched explicit output dims fails loudly instead of corrupting blend.
	if _ := pipe.edit(ImageEditRequest{
		base:      ImageGenRequest{
			model:     'qwen-image-2.1-turbo'
			prompt:    'mismatch'
			width:     8
			height:    8
			steps:     2
			cfg_scale: 1.0
			sampler:   .euler
			scheduler: .flow_match
		}
		image_b64: base_b64
		mask_b64:  mask_b64
		strength:  0.5
	}) {
		assert false, 'masked edit with mismatched user output dims must fail'
	}
}
