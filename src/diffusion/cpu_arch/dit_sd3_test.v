// Scope: SD3.5 MMDiT configs, patchify round-trip, joint-block FP64 parity, ControlNet, LoRA, denoising.
// Targets: large/medium/turbo configs, dual and non-dual blocks, zero-weight identity, non-destructive LoRA.
// Invariants: FP64 differential parity < 1e-5, exact baseline identity on LoRA revert/weight=0, NaN rejected.
module cpu_arch

import math
import diffusion.core
import diffusion.guidance

fn ref64_silu(x f64) f64 {
	return x / (1.0 + math.exp(-x))
}

fn ref64_gelu(x f64) f64 {
	k := math.sqrt(2.0 / math.pi)
	return 0.5 * x * (1.0 + math.tanh(k * (x + 0.044715 * x * x * x)))
}

fn ref64_linear(x []f64, w &Sd35Linear, rows int) []f64 {
	mut out := []f64{len: rows * w.out_dim}
	has_b := w.bias.len == w.out_dim
	for r := 0; r < rows; r++ {
		for o := 0; o < w.out_dim; o++ {
			mut acc := if has_b { f64(w.bias[o]) } else { 0.0 }
			for i := 0; i < w.in_dim; i++ {
				acc += x[r * w.in_dim + i] * f64(w.weight[o * w.in_dim + i])
			}
			out[r * w.out_dim + o] = acc
		}
	}
	return out
}

fn ref64_adaln(x []f64, shift []f64, scale []f64, rows int, dim int, eps f64) []f64 {
	mut out := []f64{len: x.len}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut sum := 0.0
		for j := 0; j < dim; j++ {
			sum += x[off + j]
		}
		mean := sum / f64(dim)
		mut var := 0.0
		for j := 0; j < dim; j++ {
			d := x[off + j] - mean
			var += d * d
		}
		inv := 1.0 / math.sqrt(var / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = (1.0 + scale[j]) * (x[off + j] - mean) * inv + shift[j]
		}
	}
	return out
}

fn ref64_rmsnorm(mut qk []f64, gamma []f32, rows int, heads int, hdim int, eps f64) {
	h := heads * hdim
	for r := 0; r < rows; r++ {
		for hd := 0; hd < heads; hd++ {
			off := r * h + hd * hdim
			mut ss := 0.0
			for d := 0; d < hdim; d++ {
				ss += qk[off + d] * qk[off + d]
			}
			inv := 1.0 / math.sqrt(ss / f64(hdim) + eps)
			for d := 0; d < hdim; d++ {
				qk[off + d] *= inv * f64(gamma[d])
			}
		}
	}
}

fn ref64_sdpa(q []f64, k []f64, v []f64, rows int, heads int, hdim int) []f64 {
	h := heads * hdim
	scale := 1.0 / math.sqrt(f64(hdim))
	mut out := []f64{len: rows * h}
	for hd := 0; hd < heads; hd++ {
		for qi := 0; qi < rows; qi++ {
			mut sc := []f64{len: rows}
			mut mx := -1e300
			for ki := 0; ki < rows; ki++ {
				mut dot := 0.0
				for d := 0; d < hdim; d++ {
					dot += q[qi * h + hd * hdim + d] * k[ki * h + hd * hdim + d]
				}
				sc[ki] = dot * scale
				if sc[ki] > mx {
					mx = sc[ki]
				}
			}
			mut denom := 0.0
			for ki := 0; ki < rows; ki++ {
				sc[ki] = math.exp(sc[ki] - mx)
				denom += sc[ki]
			}
			for d := 0; d < hdim; d++ {
				mut acc := 0.0
				for ki := 0; ki < rows; ki++ {
					acc += (sc[ki] / denom) * v[ki * h + hd * hdim + d]
				}
				out[qi * h + hd * hdim + d] = acc
			}
		}
	}
	return out
}

fn ref64_joint_block(img_in []f32, img_len int, txt_in []f32, txt_len int, cond_vec []f32, blk &Sd35JointBlockWeights, cfg &Sd35Config) ([]f64, []f64) {
	h := cfg.hidden_size
	mut img := []f64{len: img_in.len}
	for i, v in img_in {
		img[i] = f64(v)
	}
	mut txt := []f64{len: txt_in.len}
	for i, v in txt_in {
		txt[i] = f64(v)
	}
	mut c_silu := []f64{len: h}
	for i, v in cond_vec {
		c_silu[i] = ref64_silu(f64(v))
	}
	im := ref64_linear(c_silu, &blk.img_ada_proj, 1)
	tm := ref64_linear(c_silu, &blk.txt_ada_proj, 1)

	inorm := ref64_adaln(img, im[0..h], im[h..2 * h], img_len, h, f64(cfg.norm_eps))
	tnorm := ref64_adaln(txt, tm[0..h], tm[h..2 * h], txt_len, h, f64(cfg.norm_eps))
	iqkv := ref64_linear(inorm, &blk.img_qkv, img_len)
	tqkv := ref64_linear(tnorm, &blk.txt_qkv, txt_len)

	mut iq := []f64{len: img_len * h}
	mut ik := []f64{len: img_len * h}
	mut iv := []f64{len: img_len * h}
	for r := 0; r < img_len; r++ {
		for j := 0; j < h; j++ {
			iq[r * h + j] = iqkv[r * 3 * h + j]
			ik[r * h + j] = iqkv[r * 3 * h + h + j]
			iv[r * h + j] = iqkv[r * 3 * h + 2 * h + j]
		}
	}
	mut tq := []f64{len: txt_len * h}
	mut tk := []f64{len: txt_len * h}
	mut tv := []f64{len: txt_len * h}
	for r := 0; r < txt_len; r++ {
		for j := 0; j < h; j++ {
			tq[r * h + j] = tqkv[r * 3 * h + j]
			tk[r * h + j] = tqkv[r * 3 * h + h + j]
			tv[r * h + j] = tqkv[r * 3 * h + 2 * h + j]
		}
	}
	ref64_rmsnorm(mut iq, blk.img_q_norm, img_len, cfg.num_heads, cfg.head_dim, f64(cfg.qk_norm_eps))
	ref64_rmsnorm(mut ik, blk.img_k_norm, img_len, cfg.num_heads, cfg.head_dim, f64(cfg.qk_norm_eps))
	ref64_rmsnorm(mut tq, blk.txt_q_norm, txt_len, cfg.num_heads, cfg.head_dim, f64(cfg.qk_norm_eps))
	ref64_rmsnorm(mut tk, blk.txt_k_norm, txt_len, cfg.num_heads, cfg.head_dim, f64(cfg.qk_norm_eps))

	mut qa := []f64{cap: (img_len + txt_len) * h}
	qa << iq
	qa << tq
	mut ka := []f64{cap: (img_len + txt_len) * h}
	ka << ik
	ka << tk
	mut va := []f64{cap: (img_len + txt_len) * h}
	va << iv
	va << tv
	attn := ref64_sdpa(qa, ka, va, img_len + txt_len, cfg.num_heads, cfg.head_dim)
	ip := ref64_linear(attn[..img_len * h], &blk.img_proj, img_len)
	tp := ref64_linear(attn[img_len * h..], &blk.txt_proj, txt_len)

	mut ix := []f64{len: img_len * h}
	for r := 0; r < img_len; r++ {
		for j := 0; j < h; j++ {
			ix[r * h + j] = img[r * h + j] + im[2 * h + j] * ip[r * h + j]
		}
	}
	if blk.has_dual_attn {
		dn := ref64_adaln(img, im[6 * h..7 * h], im[7 * h..8 * h], img_len, h, f64(cfg.norm_eps))
		dqkv := ref64_linear(dn, &blk.dual_qkv, img_len)
		mut dq := []f64{len: img_len * h}
		mut dk := []f64{len: img_len * h}
		mut dv := []f64{len: img_len * h}
		for r := 0; r < img_len; r++ {
			for j := 0; j < h; j++ {
				dq[r * h + j] = dqkv[r * 3 * h + j]
				dk[r * h + j] = dqkv[r * 3 * h + h + j]
				dv[r * h + j] = dqkv[r * 3 * h + 2 * h + j]
			}
		}
		ref64_rmsnorm(mut dq, blk.dual_q_norm, img_len, cfg.num_heads, cfg.head_dim,
			f64(cfg.qk_norm_eps))
		ref64_rmsnorm(mut dk, blk.dual_k_norm, img_len, cfg.num_heads, cfg.head_dim,
			f64(cfg.qk_norm_eps))
		da := ref64_sdpa(dq, dk, dv, img_len, cfg.num_heads, cfg.head_dim)
		dp := ref64_linear(da, &blk.dual_proj, img_len)
		for r := 0; r < img_len; r++ {
			for j := 0; j < h; j++ {
				ix[r * h + j] += im[8 * h + j] * dp[r * h + j]
			}
		}
	}
	mut tx := []f64{len: txt_len * h}
	for r := 0; r < txt_len; r++ {
		for j := 0; j < h; j++ {
			tx[r * h + j] = txt[r * h + j] + tm[2 * h + j] * tp[r * h + j]
		}
	}

	in2 := ref64_adaln(ix, im[3 * h..4 * h], im[4 * h..5 * h], img_len, h, f64(cfg.norm_eps))
	mut ih := ref64_linear(in2, &blk.img_mlp_fc1, img_len)
	for i := 0; i < ih.len; i++ {
		ih[i] = ref64_gelu(ih[i])
	}
	imo := ref64_linear(ih, &blk.img_mlp_fc2, img_len)
	mut iout := []f64{len: ix.len}
	for r := 0; r < img_len; r++ {
		for j := 0; j < h; j++ {
			iout[r * h + j] = ix[r * h + j] + im[5 * h + j] * imo[r * h + j]
		}
	}

	tn2 := ref64_adaln(tx, tm[3 * h..4 * h], tm[4 * h..5 * h], txt_len, h, f64(cfg.norm_eps))
	mut th := ref64_linear(tn2, &blk.txt_mlp_fc1, txt_len)
	for i := 0; i < th.len; i++ {
		th[i] = ref64_gelu(th[i])
	}
	tmo := ref64_linear(th, &blk.txt_mlp_fc2, txt_len)
	mut tout := []f64{len: tx.len}
	for r := 0; r < txt_len; r++ {
		for j := 0; j < h; j++ {
			tout[r * h + j] = tx[r * h + j] + tm[5 * h + j] * tmo[r * h + j]
		}
	}
	return iout, tout
}

fn tiny_sd35_cfg() Sd35Config {
	return Sd35Config{
		variant:               'tiny'
		depth:                 2
		hidden_size:           16
		num_heads:             2
		head_dim:              8
		patch_size:            2
		in_channels:           4
		out_channels:          4
		joint_attention_dim:   12
		pooled_projection_dim: 8
		time_freq_dim:         8
		mlp_hidden_override:   24
		dual_attention_layers: [0]
		pos_embed_max_size:    16
		norm_eps:              1e-6
		qk_norm_eps:           1e-6
		is_turbo:              false
	}
}

fn max_abs_diff_32_64(a []f32, b []f64) f64 {
	mut mx := 0.0
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - b[i])
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn max_abs_diff_32(a []f32, b []f32) f64 {
	mut mx := 0.0
	for i := 0; i < a.len; i++ {
		d := math.abs(f64(a[i]) - f64(b[i]))
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn test_sd35_configs_and_validation() {
	lg := sd35_large_config()
	lg.validate() or { panic(err) }
	assert lg.depth == 38
	assert lg.hidden_size == 2432
	assert lg.num_heads == 38
	assert lg.head_dim == 64
	assert lg.patch_size == 2
	assert lg.in_channels == 16
	assert lg.joint_attention_dim == 4096
	assert lg.pooled_projection_dim == 2048
	assert lg.dual_attention_layers.len == 13
	assert !lg.is_turbo

	md := sd35_medium_config()
	md.validate() or { panic(err) }
	assert md.depth == 24
	assert md.hidden_size == 1536
	assert md.num_heads == 24

	tb := sd35_turbo_config()
	tb.validate() or { panic(err) }
	assert tb.is_turbo
	assert tb.depth == 38

	bad := Sd35Config{
		depth:       2
		hidden_size: 16
		num_heads:   3
		head_dim:    8
	}
	mut failed := false
	bad.validate() or { failed = true }
	assert failed

	bad_dual := Sd35Config{
		depth:                 2
		hidden_size:           16
		num_heads:             2
		head_dim:              8
		dual_attention_layers: [2]
	}
	mut failed_dual := false
	bad_dual.validate() or { failed_dual = true }
	assert failed_dual
}

fn test_sd35_patchify_unpatchify_and_embeddings() {
	latent := core.philox_randn_f32(42, 4 * 6 * 8)
	tokens, h_p, w_p := sd35_patchify(latent, 4, 6, 8, 2) or { panic(err) }
	assert h_p == 3
	assert w_p == 4
	assert tokens.len == 12 * (4 * 2 * 2)
	restored := sd35_unpatchify(tokens, 4, h_p, w_p, 2) or { panic(err) }
	assert restored == latent

	pos := sd35_sinusoidal_pos_embed_2d(3, 4, 16, 16) or { panic(err) }
	assert pos.len == 12 * 16
	assert max_abs_diff_32(pos[0..16], pos[16..32]) > 1e-3

	t0 := sd35_timestep_embed(0.0, 8) or { panic(err) }
	assert t0.len == 8
	for i := 0; i < 4; i++ {
		assert math.abs(f64(t0[i]) - 1.0) < 1e-6
		assert math.abs(f64(t0[4 + i])) < 1e-6
	}
}

fn test_sd35_joint_block_fp64_parity() {
	cfg := tiny_sd35_cfg()
	weights := init_sd35_deterministic_weights(cfg, 1001) or { panic(err) }
	img_len := 4
	txt_len := 3
	img_in := core.philox_randn_f32(2001, img_len * cfg.hidden_size)
	txt_in := core.philox_randn_f32(2002, txt_len * cfg.hidden_size)
	cond := core.philox_randn_f32(2003, cfg.hidden_size)

	// Block 0: with SD3.5 dual self-attention
	assert weights.blocks[0].has_dual_attn
	got_i0, got_t0 := sd35_joint_block_forward(img_in, img_len, txt_in, txt_len, cond,
		&weights.blocks[0], &cfg, 0, [], []) or { panic(err) }
	ref_i0, ref_t0 := ref64_joint_block(img_in, img_len, txt_in, txt_len, cond, &weights.blocks[0],
		&cfg)
	assert max_abs_diff_32_64(got_i0, ref_i0) < 1e-5
	assert max_abs_diff_32_64(got_t0, ref_t0) < 1e-5

	// Block 1: standard joint attention without dual self-attention
	assert !weights.blocks[1].has_dual_attn
	got_i1, got_t1 := sd35_joint_block_forward(got_i0, img_len, got_t0, txt_len, cond,
		&weights.blocks[1], &cfg, 1, [], []) or { panic(err) }
	ref_i1, ref_t1 := ref64_joint_block(got_i0, img_len, got_t0, txt_len, cond, &weights.blocks[1],
		&cfg)
	assert max_abs_diff_32_64(got_i1, ref_i1) < 1e-5
	assert max_abs_diff_32_64(got_t1, ref_t1) < 1e-5
}

fn test_sd35_controlnet_zero_identity_and_delta() {
	cfg := tiny_sd35_cfg()
	weights := init_sd35_deterministic_weights(cfg, 3001) or { panic(err) }
	cn := init_sd35_controlnet_deterministic(&cfg, 'depth-ctrl', 4001, cfg.depth, 0.4) or {
		panic(err)
	}
	pipe := Sd35Pipeline{
		cfg:         cfg
		weights:     weights
		controlnets: [cn]
	}
	latent := core.philox_randn_f32(5001, cfg.in_channels * 4 * 4)
	ctrl_map := core.philox_randn_f32(5002, cfg.in_channels * 4 * 4)
	ctx := core.philox_randn_f32(5003, 3 * cfg.joint_attention_dim)
	pooled := core.philox_randn_f32(5004, cfg.pooled_projection_dim)

	base := sd35_forward(&pipe, latent, 4, 4, 0.7, ctx, 3, pooled, [], [], [], 0.5) or {
		panic(err)
	}
	zero_unit := core.ControlNetUnit{
		model:          'depth-ctrl'
		image_b64:      'AA'
		weight:         0.0
		guidance_start: 0.0
		guidance_end:   1.0
	}
	with_zero := sd35_forward(&pipe, latent, 4, 4, 0.7, ctx, 3, pooled, [], [zero_unit],
		[ctrl_map], 0.5) or { panic(err) }
	assert with_zero == base

	active_unit := core.ControlNetUnit{
		model:          'depth-ctrl'
		image_b64:      'AA'
		weight:         1.0
		guidance_start: 0.0
		guidance_end:   1.0
		control_mode:   .control_priority
	}
	with_ctrl := sd35_forward(&pipe, latent, 4, 4, 0.7, ctx, 3, pooled, [], [active_unit],
		[ctrl_map], 0.5) or { panic(err) }
	assert max_abs_diff_32(with_ctrl, base) > 1e-3

	// Outside guidance window must preserve exact baseline identity.
	outside_unit := core.ControlNetUnit{
		model:          'depth-ctrl'
		image_b64:      'AA'
		weight:         1.5
		guidance_start: 0.6
		guidance_end:   1.0
	}
	outside := sd35_forward(&pipe, latent, 4, 4, 0.7, ctx, 3, pooled, [], [outside_unit],
		[ctrl_map], 0.2) or { panic(err) }
	assert outside == base
}

fn test_sd35_lora_non_destructive_a_b_none() {
	cfg := tiny_sd35_cfg()
	weights := init_sd35_deterministic_weights(cfg, 6001) or { panic(err) }
	h := cfg.hidden_size
	mk_adapter := fn (name string, seed u64, dim int) Sd35LoraAdapter {
		mut layers := map[string]core.RuntimeLoraLayer{}
		layers['joint_blocks.0.img_proj'] = core.RuntimeLoraLayer{
			a_weights: core.philox_randn_f32(seed, 2 * dim)
			b_weights: core.philox_randn_f32(seed + 1, dim * 2)
			rank:      2
			in_dim:    dim
			out_dim:   dim
			scale:     0.5
		}
		return Sd35LoraAdapter{
			name:   name
			layers: layers
		}
	}
	pipe := Sd35Pipeline{
		cfg:           cfg
		weights:       weights
		lora_adapters: [mk_adapter('lora_a', 6100, h), mk_adapter('lora_b', 6200, h)]
	}
	latent := core.philox_randn_f32(6300, cfg.in_channels * 4 * 4)
	ctx := core.philox_randn_f32(6301, 2 * cfg.joint_attention_dim)
	pooled := core.philox_randn_f32(6302, cfg.pooled_projection_dim)

	base := sd35_forward(&pipe, latent, 4, 4, 0.5, ctx, 2, pooled, [], [], [], 0.5) or {
		panic(err)
	}
	out_a := sd35_forward(&pipe, latent, 4, 4, 0.5, ctx, 2, pooled, [
		core.LoraUnit{
			name:       'lora_a'
			weight:     1.0
			start_step: 0.0
			end_step:   1.0
		},
	], [], [], 0.5) or { panic(err) }
	out_b := sd35_forward(&pipe, latent, 4, 4, 0.5, ctx, 2, pooled, [
		core.LoraUnit{
			name:       'lora_b'
			weight:     1.0
			start_step: 0.0
			end_step:   1.0
		},
	], [], [], 0.5) or { panic(err) }
	reverted := sd35_forward(&pipe, latent, 4, 4, 0.5, ctx, 2, pooled, [], [], [], 0.5) or {
		panic(err)
	}
	assert max_abs_diff_32(out_a, base) > 1e-4
	assert max_abs_diff_32(out_b, base) > 1e-4
	assert max_abs_diff_32(out_a, out_b) > 1e-4
	assert reverted == base
}

fn test_sd35_denoising_and_nan_rejection() {
	cfg := tiny_sd35_cfg()
	weights := init_sd35_deterministic_weights(cfg, 7001) or { panic(err) }
	pipe := Sd35Pipeline{
		cfg:     cfg
		weights: weights
	}
	pos_ctx := core.philox_randn_f32(7100, 2 * cfg.joint_attention_dim)
	neg_ctx := core.philox_randn_f32(7101, 2 * cfg.joint_attention_dim)
	pos_p := core.philox_randn_f32(7102, cfg.pooled_projection_dim)
	neg_p := core.philox_randn_f32(7103, cfg.pooled_projection_dim)

	step_lat := core.philox_randn_f32(7104, cfg.in_channels * 4 * 4)
	step_out := sd35_denoise_step_rescaled(&pipe, step_lat, 4, 4, 0.8, 0.4, 3.5, pipe.rescale_phi,
		pos_ctx, 2, pos_p, neg_ctx, 2, neg_p, [], [], [], 0.25) or { panic(err) }
	assert step_out.len == step_lat.len
	assert max_abs_diff_32(step_out, step_lat) > 1e-4

	// Explicit rescale_phi=0.0 matches default rescale_phi exactly; phi=0.7 matches CFG rescale oracle.
	step_r0 := sd35_denoise_step_rescaled(&pipe, step_lat, 4, 4, 0.8, 0.4, 3.5, 0.0, pos_ctx,
		2, pos_p, neg_ctx, 2, neg_p, [], [], [], 0.25) or { panic(err) }
	assert step_r0 == step_out
	step_r7 := sd35_denoise_step_rescaled(&pipe, step_lat, 4, 4, 0.8, 0.4, 3.5, 0.7, pos_ctx,
		2, pos_p, neg_ctx, 2, neg_p, [], [], [], 0.25) or { panic(err) }
	assert step_r7.len == step_lat.len
	for v in step_r7 {
		assert core.is_finite_f32(v)
	}
	assert max_abs_diff_32(step_r7, step_r0) > 1e-5
	for bad_phi in [f32(-0.1), f32(1.1), f32(math.nan())] {
		mut rejected := false
		_ = sd35_denoise_step_rescaled(&pipe, step_lat, 4, 4, 0.8, 0.4, 3.5, bad_phi, pos_ctx,
			2, pos_p, neg_ctx, 2, neg_p, [], [], [], 0.25) or {
			rejected = true
			[]f32{}
		}
		assert rejected, 'expected reject for bad rescale_phi=${bad_phi}'
	}

	params := Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   3.0
		denoise:     1.0
		scheduler:   .flow_match
		seed:        99
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}
	res1 := run_sd35_denoising(&pipe, &params) or { panic(err) }
	res2 := run_sd35_denoising(&pipe, &params) or { panic(err) }
	assert res1.steps_run == 4
	assert res1.sigmas.len == 5
	assert res1.latent == res2.latent

	// Img2img partial denoise executes fewer steps.
	img2img_res := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   1.0
		denoise:     0.5
		scheduler:   .flow_match_turbo
		seed:        99
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		init_latent: step_lat
	}) or { panic(err) }
	assert img2img_res.steps_run == 2

	// NaN injection must fail loudly.
	mut bad_lat := step_lat.clone()
	bad_lat[0] = f32(math.nan())
	mut caught_nan := false
	sd35_forward(&pipe, bad_lat, 4, 4, 0.5, pos_ctx, 2, pos_p, [], [], [], 0.5) or {
		caught_nan = true
	}
	assert caught_nan
}

fn ref_sd35_guided_vel(pipe &Sd35Pipeline, lat []f32, sigma f32, cfg_scale f32, rescale_phi f32, pos_ctx []f32, pos_p []f32, neg_ctx []f32, neg_p []f32, step_frac f32) []f64 {
	eval_raw := fn [pipe, cfg_scale, rescale_phi, pos_ctx, pos_p, neg_ctx, neg_p, step_frac] (in64 []f64, sig f64) ![]f64 {
		mut in32 := []f32{len: in64.len}
		for j, v in in64 {
			in32[j] = f32(v)
		}
		c := sd35_forward(pipe, in32, 4, 4, f32(sig), pos_ctx, 2, pos_p, [], [], [], step_frac)!
		if cfg_scale == 1.0 {
			return core.f32_slice_to_f64(c)
		}
		u := sd35_forward(pipe, in32, 4, 4, f32(sig), neg_ctx, 2, neg_p, [], [], [], step_frac)!
		if rescale_phi != 0.0 {
			return core.cfg_combine_f64(core.f32_slice_to_f64(u), core.f32_slice_to_f64(c),
				f64(cfg_scale), f64(rescale_phi))
		}
		mut out := []f64{len: c.len}
		for j := 0; j < c.len; j++ {
			uv := f64(u[j])
			cv := f64(c[j])
			out[j] = uv + f64(cfg_scale) * (cv - uv)
		}
		return out
	}
	in64 := core.f32_slice_to_f64(lat)
	if pipe.edm_precond && sigma > 0.0 {
		return guidance.apply_precond_denoiser_f64(in64, f64(sigma), 0.5, eval_raw) or {
			panic(err)
		}
	}
	return eval_raw(in64, f64(sigma)) or { panic(err) }
}

fn ref_sd35_run_heun(pipe &Sd35Pipeline, seed u64, n_elems int, sigmas []f64, cfg_scale f32, s1_phi f32, s2_phi f32, s2_cond_only bool, pos_ctx []f32, pos_p []f32, neg_ctx []f32, neg_p []f32) []f32 {
	mut lat := core.philox_randn_f32(seed, n_elems)
	for i := 0; i < sigmas.len - 1; i++ {
		sf := if sigmas.len > 2 { f32(i) / f32(sigmas.len - 2) } else { f32(0.0) }
		s0 := sigmas[i]
		s1 := sigmas[i + 1]
		s64 := core.f32_slice_to_f64(lat)
		g1 := ref_sd35_guided_vel(pipe, lat, f32(s0), cfg_scale, s1_phi, pos_ctx, pos_p, neg_ctx,
			neg_p, sf)
		p64 := core.flow_euler_step_f64(s64, g1, s0, s1) or { panic(err) }
		mut p32 := []f32{len: p64.len}
		for j, pv in p64 {
			p32[j] = f32(pv)
		}
		inv_dt := 1.0 / (s1 - s0)
		mut v1 := []f64{len: s64.len}
		for j := 0; j < s64.len; j++ {
			v1[j] = (f64(p32[j]) - s64[j]) * inv_dt
		}
		v2 := if s1 > 0.0 {
			if s2_cond_only {
				core.f32_slice_to_f64(sd35_forward(pipe, p32, 4, 4, f32(s1), pos_ctx, 2, pos_p,
					[], [], [], sf) or { panic(err) })
			} else {
				ref_sd35_guided_vel(pipe, p32, f32(s1), cfg_scale, s2_phi, pos_ctx, pos_p,
					neg_ctx, neg_p, sf)
			}
		} else {
			v1.clone()
		}
		n64 := core.heun_predictor_corrector_step_f64(s64, v1, v2, s0, s1) or { panic(err) }
		for j, nv in n64 {
			lat[j] = f32(nv)
		}
	}
	return lat
}

fn ref_sd35_run_unipc(pipe &Sd35Pipeline, seed u64, n_elems int, sigmas []f64, cfg_scale f32, s1_phi f32, s2_phi f32, s2_cond_only bool, pos_ctx []f32, pos_p []f32, neg_ctx []f32, neg_p []f32) []f32 {
	mut lat := core.philox_randn_f32(seed, n_elems)
	mut prev_d := []f64{}
	mut prev_s := 0.0
	for i := 0; i < sigmas.len - 1; i++ {
		sf := if sigmas.len > 2 { f32(i) / f32(sigmas.len - 2) } else { f32(0.0) }
		s0 := sigmas[i]
		s1 := sigmas[i + 1]
		s64 := core.f32_slice_to_f64(lat)
		g1 := ref_sd35_guided_vel(pipe, lat, f32(s0), cfg_scale, s1_phi, pos_ctx, pos_p, neg_ctx,
			neg_p, sf)
		p64 := core.flow_euler_step_f64(s64, g1, s0, s1) or { panic(err) }
		mut p32 := []f32{len: p64.len}
		for j, pv in p64 {
			p32[j] = f32(pv)
		}
		inv_dt := 1.0 / (s1 - s0)
		mut v1 := []f64{len: s64.len}
		for j := 0; j < s64.len; j++ {
			v1[j] = (f64(p32[j]) - s64[j]) * inv_dt
		}
		d0 := core.convert_pred_to_x0_f64(s64, v1, s0, .flow) or { panic(err) }
		dn := if s1 > 0.0 {
			v2 := if s2_cond_only {
				core.f32_slice_to_f64(sd35_forward(pipe, p32, 4, 4, f32(s1), pos_ctx, 2, pos_p,
					[], [], [], sf) or { panic(err) })
			} else {
				ref_sd35_guided_vel(pipe, p32, f32(s1), cfg_scale, s2_phi, pos_ctx, pos_p,
					neg_ctx, neg_p, sf)
			}
			core.convert_pred_to_x0_f64(core.f32_slice_to_f64(p32), v2, s1, .flow) or { panic(err) }
		} else {
			d0.clone()
		}
		n64 := core.unipc_corrector_step_f64(s64, d0, prev_d, dn, s0, s1, prev_s) or {
			panic(err)
		}
		prev_d = d0.clone()
		prev_s = s0
		for j, nv in n64 {
			lat[j] = f32(nv)
		}
	}
	return lat
}

fn test_sd35_heun_and_unipc_stage2_apply_cfg() {
	cfg := tiny_sd35_cfg()
	weights := init_sd35_deterministic_weights(cfg, 8101) or { panic(err) }
	pipe := Sd35Pipeline{
		cfg:     cfg
		weights: weights
	}
	precond_pipe := Sd35Pipeline{
		cfg:         cfg
		weights:     weights
		edm_precond: true
	}
	pos_ctx := core.philox_randn_f32(8200, 2 * cfg.joint_attention_dim)
	neg_ctx := core.philox_randn_f32(8201, 2 * cfg.joint_attention_dim)
	pos_p := core.philox_randn_f32(8202, cfg.pooled_projection_dim)
	neg_p := core.philox_randn_f32(8203, cfg.pooled_projection_dim)
	seed := u64(777)
	n_elems := cfg.in_channels * 4 * 4
	sigmas_2 := core.build_sigmas(.flow_match, 2, 4) or { panic(err) }
	sigmas_3 := core.build_sigmas(.flow_match, 3, 4) or { panic(err) }
	assert sigmas_2[1] > 0.0
	assert sigmas_2[2] == 0.0

	// Heun: cfg_scale=5.0, isolated Stage-2 rescale_phi=0.7, cfg_scale=0.0, and edm_precond=true.
	heun_c0 := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       2
		cfg_scale:   0.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .heun
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	heun_c1 := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       2
		cfg_scale:   1.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .heun
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	heun_c5 := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       2
		cfg_scale:   5.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .heun
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	heun_c5_phi := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       2
		cfg_scale:   5.0
		rescale_phi: 0.7
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .heun
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	heun_pre := run_sd35_denoising(&precond_pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       2
		cfg_scale:   5.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .heun
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	assert max_abs_diff_32(heun_c5.latent, heun_c1.latent) > 1e-3
	assert max_abs_diff_32(heun_c0.latent, heun_c1.latent) > 1e-3
	assert max_abs_diff_32(heun_c5_phi.latent, heun_c5.latent) > 1e-4
	assert max_abs_diff_32(heun_pre.latent, heun_c5.latent) > 1e-3

	ref_h := ref_sd35_run_heun(&pipe, seed, n_elems, sigmas_2, 5.0, 0.0, 0.0, false, pos_ctx,
		pos_p, neg_ctx, neg_p)
	buggy_h := ref_sd35_run_heun(&pipe, seed, n_elems, sigmas_2, 5.0, 0.0, 0.0, true, pos_ctx,
		pos_p, neg_ctx, neg_p)
	ref_h_phi := ref_sd35_run_heun(&pipe, seed, n_elems, sigmas_2, 5.0, 0.7, 0.7, false, pos_ctx,
		pos_p, neg_ctx, neg_p)
	buggy_h_s2_nophi := ref_sd35_run_heun(&pipe, seed, n_elems, sigmas_2, 5.0, 0.7, 0.0, false,
		pos_ctx, pos_p, neg_ctx, neg_p)
	ref_h_c0 := ref_sd35_run_heun(&pipe, seed, n_elems, sigmas_2, 0.0, 0.0, 0.0, false, pos_ctx,
		pos_p, neg_ctx, neg_p)
	ref_h_pre := ref_sd35_run_heun(&precond_pipe, seed, n_elems, sigmas_2, 5.0, 0.0, 0.0, false,
		pos_ctx, pos_p, neg_ctx, neg_p)
	assert max_abs_diff_32(heun_c5.latent, ref_h) < 1e-4
	assert max_abs_diff_32(heun_c5.latent, buggy_h) > 1e-3
	assert max_abs_diff_32(heun_c5_phi.latent, ref_h_phi) < 1e-4
	assert max_abs_diff_32(heun_c5_phi.latent, buggy_h_s2_nophi) > 1e-4
	assert max_abs_diff_32(heun_c0.latent, ref_h_c0) < 1e-4
	assert max_abs_diff_32(heun_pre.latent, ref_h_pre) < 1e-4

	// UniPC (3 steps exercises both order-1 and order-2 corrector with sigma_next > 0).
	unipc_c0 := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       3
		cfg_scale:   0.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .unipc
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	unipc_c1 := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       3
		cfg_scale:   1.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .unipc
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	unipc_c5 := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       3
		cfg_scale:   5.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .unipc
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	unipc_c5_phi := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       3
		cfg_scale:   5.0
		rescale_phi: 0.7
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .unipc
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	unipc_pre := run_sd35_denoising(&precond_pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       3
		cfg_scale:   5.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .unipc
		seed:        seed
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	assert max_abs_diff_32(unipc_c5.latent, unipc_c1.latent) > 1e-3
	assert max_abs_diff_32(unipc_c0.latent, unipc_c1.latent) > 1e-3
	assert max_abs_diff_32(unipc_c5_phi.latent, unipc_c5.latent) > 1e-4
	assert max_abs_diff_32(unipc_pre.latent, unipc_c5.latent) > 1e-3

	ref_u := ref_sd35_run_unipc(&pipe, seed, n_elems, sigmas_3, 5.0, 0.0, 0.0, false, pos_ctx,
		pos_p, neg_ctx, neg_p)
	buggy_u := ref_sd35_run_unipc(&pipe, seed, n_elems, sigmas_3, 5.0, 0.0, 0.0, true, pos_ctx,
		pos_p, neg_ctx, neg_p)
	ref_u_phi := ref_sd35_run_unipc(&pipe, seed, n_elems, sigmas_3, 5.0, 0.7, 0.7, false, pos_ctx,
		pos_p, neg_ctx, neg_p)
	buggy_u_s2_nophi := ref_sd35_run_unipc(&pipe, seed, n_elems, sigmas_3, 5.0, 0.7, 0.0, false,
		pos_ctx, pos_p, neg_ctx, neg_p)
	ref_u_c0 := ref_sd35_run_unipc(&pipe, seed, n_elems, sigmas_3, 0.0, 0.0, 0.0, false, pos_ctx,
		pos_p, neg_ctx, neg_p)
	ref_u_pre := ref_sd35_run_unipc(&precond_pipe, seed, n_elems, sigmas_3, 5.0, 0.0, 0.0, false,
		pos_ctx, pos_p, neg_ctx, neg_p)
	assert max_abs_diff_32(unipc_c5.latent, ref_u) < 1e-4
	assert max_abs_diff_32(unipc_c5.latent, buggy_u) > 1e-3
	assert max_abs_diff_32(unipc_c5_phi.latent, ref_u_phi) < 1e-4
	assert max_abs_diff_32(unipc_c5_phi.latent, buggy_u_s2_nophi) > 1e-4
	assert max_abs_diff_32(unipc_c0.latent, ref_u_c0) < 1e-4
	assert max_abs_diff_32(unipc_pre.latent, ref_u_pre) < 1e-4
}

fn test_sd35_eval_guided_f64_guards_and_edm_zero_sigma() {
	cfg := tiny_sd35_cfg()
	weights := init_sd35_deterministic_weights(cfg, 9101) or { panic(err) }
	pipe := Sd35Pipeline{
		cfg:     cfg
		weights: weights
	}
	precond_pipe := Sd35Pipeline{
		cfg:         cfg
		weights:     weights
		edm_precond: true
	}
	lat := core.philox_randn_f32(9200, cfg.in_channels * 4 * 4)
	lat64 := core.f32_slice_to_f64(lat)
	pos_ctx := core.philox_randn_f32(9201, 2 * cfg.joint_attention_dim)
	neg_ctx := core.philox_randn_f32(9202, 2 * cfg.joint_attention_dim)
	pos_p := core.philox_randn_f32(9203, cfg.pooled_projection_dim)
	neg_p := core.philox_randn_f32(9204, cfg.pooled_projection_dim)

	// Asymmetric non-finite inputs kill `|| -> &&` on line 959 of dit_sd3.v.
	bad_cases := [
		[math.nan(), 2.0],
		[0.5, math.nan()],
		[math.inf(1), 1.0],
		[0.5, math.inf(-1)],
	]
	for bc in bad_cases {
		mut err_msg := ''
		_ = sd35_eval_guided_f64(&pipe, lat64, 4, 4, bc[0], f32(bc[1]), 0.0, pos_ctx, 2, pos_p,
			neg_ctx, 2, neg_p, [], [], [], 0.25) or {
			err_msg = err.msg()
			[]f64{}
		}
		assert err_msg == 'sd35_eval_guided_f64: non-finite sigma or cfg_scale', 'sigma=${bc[0]} cfg=${bc[1]} got=${err_msg}'
	}

	// edm_precond=true at sigma == 0.0 must bypass preconditioning (kills `> -> >=` on line 987).
	got_zero := sd35_eval_guided_f64(&precond_pipe, lat64, 4, 4, 0.0, 3.0, 0.0, pos_ctx, 2, pos_p,
		neg_ctx, 2, neg_p, [], [], [], 0.25) or { panic(err) }
	ref_zero := ref_sd35_guided_vel(&pipe, lat, 0.0, 3.0, 0.0, pos_ctx, pos_p, neg_ctx, neg_p,
		0.25)
	assert got_zero.len == ref_zero.len
	mut max_zero_diff := 0.0
	for i := 0; i < got_zero.len; i++ {
		d := math.abs(got_zero[i] - ref_zero[i])
		if d > max_zero_diff {
			max_zero_diff = d
		}
	}
	assert max_zero_diff < 1e-12

	// edm_precond=true at sigma > 0.0 must apply preconditioning and differ from raw guided vel.
	got_pos := sd35_eval_guided_f64(&precond_pipe, lat64, 4, 4, 0.5, 3.0, 0.0, pos_ctx, 2, pos_p,
		neg_ctx, 2, neg_p, [], [], [], 0.25) or { panic(err) }
	raw_pos := ref_sd35_guided_vel(&pipe, lat, 0.5, 3.0, 0.0, pos_ctx, pos_p, neg_ctx, neg_p, 0.25)
	ref_pos := ref_sd35_guided_vel(&precond_pipe, lat, 0.5, 3.0, 0.0, pos_ctx, pos_p, neg_ctx,
		neg_p, 0.25)
	mut max_pos_diff := 0.0
	mut max_raw_diff := 0.0
	for i := 0; i < got_pos.len; i++ {
		dp := math.abs(got_pos[i] - ref_pos[i])
		dr := math.abs(got_pos[i] - raw_pos[i])
		if dp > max_pos_diff {
			max_pos_diff = dp
		}
		if dr > max_raw_diff {
			max_raw_diff = dr
		}
	}
	assert max_pos_diff < 1e-12
	assert max_raw_diff > 1e-3

	// 4-step .dpmpp_2m exercises MultistepSolverState.current_order() ramp 0->1->2->3->3.
	dpm := run_sd35_denoising(&pipe, &Sd35DenoiseParams{
		width:       4
		height:      4
		steps:       4
		cfg_scale:   3.0
		denoise:     1.0
		scheduler:   .flow_match
		sampler:     .dpmpp_2m
		seed:        9205
		pos_context: pos_ctx
		pos_txt_len: 2
		pos_pooled:  pos_p
		neg_context: neg_ctx
		neg_txt_len: 2
		neg_pooled:  neg_p
	}) or { panic(err) }
	assert dpm.steps_run == 4 && dpm.latent.len == cfg.in_channels * 4 * 4
}

// init_sd35_deterministic_weights constructs deterministic seeded FP32 weights matching cfg.
fn init_sd35_deterministic_weights(cfg Sd35Config, seed u64) !Sd35ModelWeights {
	cfg.validate()!
	h := cfg.hidden_size
	in_patch := cfg.in_channels * cfg.patch_size * cfg.patch_size
	out_patch := cfg.out_channels * cfg.patch_size * cfg.patch_size
	mut blocks := []Sd35JointBlockWeights{cap: cfg.depth}
	for i := 0; i < cfg.depth; i++ {
		blocks << sd35_det_block(&cfg, seed + u64((i + 1) * 100), cfg.has_dual_attn(i))
	}
	return Sd35ModelWeights{
		patch_proj:     sd35_det_linear(seed + 1, in_patch, h, 0.6, true)
		context_proj:   sd35_det_linear(seed + 2, cfg.joint_attention_dim, h, 0.6, true)
		time_mlp1:      sd35_det_linear(seed + 3, cfg.time_freq_dim, h, 0.5, true)
		time_mlp2:      sd35_det_linear(seed + 4, h, h, 0.5, true)
		pooled_mlp1:    sd35_det_linear(seed + 5, cfg.pooled_projection_dim, h, 0.5, true)
		pooled_mlp2:    sd35_det_linear(seed + 6, h, h, 0.5, true)
		blocks:         blocks
		final_ada_proj: sd35_det_linear(seed + 7, h, 2 * h, 0.4, true)
		final_proj:     sd35_det_linear(seed + 8, h, out_patch, 0.5, true)
	}
}
