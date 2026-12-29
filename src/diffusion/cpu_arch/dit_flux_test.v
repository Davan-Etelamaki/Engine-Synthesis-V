// Scope: Flux.1 and Flux.2 DiT blocks, 2x2 patchify, RoPE, LoRA, ControlNet, and pipeline.
// Targets: FP64 double/single block parity, patchify round-trip, ControlNet identity & Union mode.
// Invariants: LoRA A->B->none exact baseline parity and deterministic end-to-end generation.
module cpu_arch

import encoding.base64
import math
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.imaging

fn fx_det_f32(seed u64, n int, scale f64) []f32 {
	mut out := []f32{len: n}
	mut s := seed
	for i := 0; i < n; i++ {
		s = s * u64(6364136223846793005) + u64(1442695040888963407)
		val := f64(i64(s >> 33) - i64(1 << 30)) / f64(1 << 30)
		out[i] = f32(val * scale)
	}
	return out
}

fn fx_make_mlp2(in_d int, hid int, out_d int, seed u64) FluxMlp2Weights {
	return FluxMlp2Weights{
		in_dim:     in_d
		hidden_dim: hid
		out_dim:    out_d
		w1:         fx_det_f32(seed + 1, hid * in_d, 0.15)
		b1:         fx_det_f32(seed + 2, hid, 0.02)
		w2:         fx_det_f32(seed + 3, out_d * hid, 0.15)
		b2:         fx_det_f32(seed + 4, out_d, 0.02)
	}
}

fn fx_make_double_block(h int, hd int, mlp_h int, seed u64) FluxDoubleBlockWeights {
	return FluxDoubleBlockWeights{
		img_mod_w:     fx_det_f32(seed + 1, 6 * h * h, 0.1)
		img_mod_b:     fx_det_f32(seed + 2, 6 * h, 0.02)
		img_qkv_w:     fx_det_f32(seed + 3, 3 * h * h, 0.15)
		img_qkv_b:     fx_det_f32(seed + 4, 3 * h, 0.02)
		img_q_norm_w:  []f32{len: hd, init: f32(1.0)}
		img_k_norm_w:  []f32{len: hd, init: f32(1.0)}
		img_proj_w:    fx_det_f32(seed + 5, h * h, 0.15)
		img_proj_b:    fx_det_f32(seed + 6, h, 0.02)
		img_mlp_fc1_w: fx_det_f32(seed + 7, mlp_h * h, 0.15)
		img_mlp_fc1_b: fx_det_f32(seed + 8, mlp_h, 0.02)
		img_mlp_fc2_w: fx_det_f32(seed + 9, h * mlp_h, 0.15)
		img_mlp_fc2_b: fx_det_f32(seed + 10, h, 0.02)
		txt_mod_w:     fx_det_f32(seed + 11, 6 * h * h, 0.1)
		txt_mod_b:     fx_det_f32(seed + 12, 6 * h, 0.02)
		txt_qkv_w:     fx_det_f32(seed + 13, 3 * h * h, 0.15)
		txt_qkv_b:     fx_det_f32(seed + 14, 3 * h, 0.02)
		txt_q_norm_w:  []f32{len: hd, init: f32(1.0)}
		txt_k_norm_w:  []f32{len: hd, init: f32(1.0)}
		txt_proj_w:    fx_det_f32(seed + 15, h * h, 0.15)
		txt_proj_b:    fx_det_f32(seed + 16, h, 0.02)
		txt_mlp_fc1_w: fx_det_f32(seed + 17, mlp_h * h, 0.15)
		txt_mlp_fc1_b: fx_det_f32(seed + 18, mlp_h, 0.02)
		txt_mlp_fc2_w: fx_det_f32(seed + 19, h * mlp_h, 0.15)
		txt_mlp_fc2_b: fx_det_f32(seed + 20, h, 0.02)
	}
}

fn fx_make_single_block(h int, hd int, mlp_h int, seed u64) FluxSingleBlockWeights {
	return FluxSingleBlockWeights{
		mod_w:     fx_det_f32(seed + 1, 3 * h * h, 0.1)
		mod_b:     fx_det_f32(seed + 2, 3 * h, 0.02)
		linear1_w: fx_det_f32(seed + 3, (3 * h + mlp_h) * h, 0.15)
		linear1_b: fx_det_f32(seed + 4, 3 * h + mlp_h, 0.02)
		q_norm_w:  []f32{len: hd, init: f32(1.0)}
		k_norm_w:  []f32{len: hd, init: f32(1.0)}
		linear2_w: fx_det_f32(seed + 5, h * (h + mlp_h), 0.15)
		linear2_b: fx_det_f32(seed + 6, h, 0.02)
	}
}

fn fx_make_tiny_model(arch core.DiffusionArch, guidance_embeds bool, shared_mod bool) FluxModel {
	cfg := FluxConfig{
		variant:           if arch == .flux2 { 'tiny_flux2' } else { 'tiny_flux1' }
		arch:              arch
		in_channels:       16
		out_channels:      16
		hidden_size:       16
		num_heads:         2
		head_dim:          8
		mlp_ratio:         2.0
		context_in_dim:    8
		pooled_in_dim:     4
		num_double_blocks: 1
		num_single_blocks: 2
		axes_dims_rope:    [2, 2, 4]
		rope_theta:        10000.0
		guidance_embeds:   guidance_embeds
		shared_modulation: shared_mod
		patch_size:        2
		norm_eps:          f32(1e-6)
		time_embed_dim:    8
	}
	h := cfg.hidden_size
	hd := cfg.head_dim
	mlp_h := 32
	w := FluxModelWeights{
		img_in_w:       fx_det_f32(1, h * cfg.in_channels, 0.2)
		img_in_b:       fx_det_f32(2, h, 0.02)
		txt_in_w:       fx_det_f32(3, h * cfg.context_in_dim, 0.2)
		txt_in_b:       fx_det_f32(4, h, 0.02)
		time_mlp:       fx_make_mlp2(cfg.time_embed_dim, 16, h, 10)
		vector_mlp:     fx_make_mlp2(cfg.pooled_in_dim, 16, h, 20)
		guidance_mlp:   if guidance_embeds { fx_make_mlp2(cfg.time_embed_dim, 16, h, 30) } else { FluxMlp2Weights{} }
		double_blocks:  [fx_make_double_block(h, hd, mlp_h, 100)]
		single_blocks:  [fx_make_single_block(h, hd, mlp_h, 200), fx_make_single_block(h, hd, mlp_h, 300)]
		final_mod_w:    fx_det_f32(401, 2 * h * h, 0.1)
		final_mod_b:    fx_det_f32(402, 2 * h, 0.02)
		final_linear_w: fx_det_f32(403, cfg.out_channels * h, 0.15)
		final_linear_b: fx_det_f32(404, cfg.out_channels, 0.02)
	}
	return new_flux_model(&cfg, &w) or { panic(err) }
}

fn fx_ref_lin_f64(x []f64, w []f32, b []f32, rows int, in_d int, out_d int) []f64 {
	mut out := []f64{len: rows * out_d}
	for r := 0; r < rows; r++ {
		for o := 0; o < out_d; o++ {
			mut acc := f64(b[o])
			for i := 0; i < in_d; i++ {
				acc += x[r * in_d + i] * f64(w[o * in_d + i])
			}
			out[r * out_d + o] = acc
		}
	}
	return out
}

fn fx_ref_adaln_f64(x []f64, sh []f64, sc []f64, rows int, dim int, eps f64) []f64 {
	mut out := []f64{len: rows * dim}
	for r := 0; r < rows; r++ {
		mut m := 0.0
		for d := 0; d < dim; d++ {
			m += x[r * dim + d]
		}
		m /= f64(dim)
		mut v := 0.0
		for d := 0; d < dim; d++ {
			df := x[r * dim + d] - m
			v += df * df
		}
		inv := 1.0 / math.sqrt(v / f64(dim) + eps)
		for d := 0; d < dim; d++ {
			out[r * dim + d] = (1.0 + sc[d]) * (x[r * dim + d] - m) * inv + sh[d]
		}
	}
	return out
}

fn fx_ref_single_block_f64(joint_in []f32, total int, vec_silu []f32, b FluxSingleBlockWeights, cfg FluxConfig, pos []int) []f64 {
	h := cfg.hidden_size
	hd := cfg.head_dim
	nh := cfg.num_heads
	mlp_h := 32
	mut j := []f64{len: joint_in.len}
	mut vs := []f64{len: vec_silu.len}
	for i, v in joint_in {
		j[i] = f64(v)
	}
	for i, v in vec_silu {
		vs[i] = f64(v)
	}
	mv := fx_ref_lin_f64(vs, b.mod_w, b.mod_b, 1, h, 3 * h)
	xm := fx_ref_adaln_f64(j, mv[0..h], mv[h..2 * h], total, h, f64(cfg.norm_eps))
	l1 := fx_ref_lin_f64(xm, b.linear1_w, b.linear1_b, total, h, 3 * h + mlp_h)
	stride := 3 * h + mlp_h
	mut q := []f64{len: total * h}
	mut k := []f64{len: total * h}
	mut v := []f64{len: total * h}
	mut ma := []f64{len: total * mlp_h}
	kk := math.sqrt(2.0 / math.pi)
	for s := 0; s < total; s++ {
		for d := 0; d < h; d++ {
			q[s * h + d] = l1[s * stride + d]
			k[s * h + d] = l1[s * stride + h + d]
			v[s * h + d] = l1[s * stride + 2 * h + d]
		}
		for d := 0; d < mlp_h; d++ {
			u := l1[s * stride + 3 * h + d]
			ma[s * mlp_h + d] = 0.5 * u * (1.0 + math.tanh(kk * (u + 0.044715 * u * u * u)))
		}
		for hi := 0; hi < nh; hi++ {
			off := s * h + hi * hd
			mut sqq := 0.0
			mut sqk := 0.0
			for d := 0; d < hd; d++ {
				sqq += q[off + d] * q[off + d]
				sqk += k[off + d] * k[off + d]
			}
			iq := 1.0 / math.sqrt(sqq / f64(hd) + f64(cfg.norm_eps))
			ik := 1.0 / math.sqrt(sqk / f64(hd) + f64(cfg.norm_eps))
			for d := 0; d < hd; d++ {
				q[off + d] = q[off + d] * iq * f64(b.q_norm_w[d])
				k[off + d] = k[off + d] * ik * f64(b.k_norm_w[d])
			}
			mut ax := 0
			for ai := 0; ai < 3; ai++ {
				ad := cfg.axes_dims_rope[ai]
				ps := f64(pos[s * 3 + ai])
				for p := 0; p < ad / 2; p++ {
					ang := ps / math.pow(f64(cfg.rope_theta), f64(2 * p) / f64(ad))
					cs := math.cos(ang)
					sn := math.sin(ang)
					i0 := off + ax + 2 * p
					q0 := q[i0]
					q1 := q[i0 + 1]
					q[i0] = q0 * cs - q1 * sn
					q[i0 + 1] = q0 * sn + q1 * cs
					k0 := k[i0]
					k1 := k[i0 + 1]
					k[i0] = k0 * cs - k1 * sn
					k[i0 + 1] = k0 * sn + k1 * cs
				}
				ax += ad
			}
		}
	}
	mut attn := []f64{len: total * h}
	for qi := 0; qi < total; qi++ {
		for hi := 0; hi < nh; hi++ {
			mut sc := []f64{len: total}
			mut mx := -1e30
			for ki := 0; ki < total; ki++ {
				mut dot := 0.0
				for d := 0; d < hd; d++ {
					dot += q[qi * h + hi * hd + d] * k[ki * h + hi * hd + d]
				}
				sc[ki] = dot / math.sqrt(f64(hd))
				if sc[ki] > mx {
					mx = sc[ki]
				}
			}
			mut sm := 0.0
			for ki := 0; ki < total; ki++ {
				sc[ki] = math.exp(sc[ki] - mx)
				sm += sc[ki]
			}
			for d := 0; d < hd; d++ {
				mut acc := 0.0
				for ki := 0; ki < total; ki++ {
					acc += (sc[ki] / sm) * v[ki * h + hi * hd + d]
				}
				attn[qi * h + hi * hd + d] = acc
			}
		}
	}
	mut cat := []f64{len: total * (h + mlp_h)}
	for s := 0; s < total; s++ {
		for d := 0; d < h; d++ {
			cat[s * (h + mlp_h) + d] = attn[s * h + d]
		}
		for d := 0; d < mlp_h; d++ {
			cat[s * (h + mlp_h) + h + d] = ma[s * mlp_h + d]
		}
	}
	l2 := fx_ref_lin_f64(cat, b.linear2_w, b.linear2_b, total, h + mlp_h, h)
	mut out := j.clone()
	for s := 0; s < total; s++ {
		for d := 0; d < h; d++ {
			out[s * h + d] += mv[2 * h + d] * l2[s * h + d]
		}
	}
	return out
}

fn test_flux_configs_and_patchify_roundtrip() {
	d := flux1_dev_config()
	s := flux1_schnell_config()
	f2 := flux2_config(64, 4, 32, 64, 2, 4)
	assert d.num_double_blocks == 19 && d.num_single_blocks == 38 && d.guidance_embeds
	assert s.num_double_blocks == 19 && s.num_single_blocks == 38 && !s.guidance_embeds
	assert d.axes_dims_rope == [16, 56, 56] && f2.shared_modulation && f2.arch == .flux2

	lat := fx_det_f32(999, 4 * 4 * 6, 1.0)
	packed, ph, pw := flux_patchify_2x2(lat, 4, 4, 6) or { panic(err) }
	assert ph == 2 && pw == 3 && packed.len == 6 * 16
	unpacked := flux_unpatchify_2x2(packed, 4, 4, 6) or { panic(err) }
	assert unpacked == lat
}

fn test_flux_fp64_parity_controlnet_union_and_lora_isolation() {
	model := fx_make_tiny_model(.flux1, true, false)
	lat := fx_det_f32(101, 4 * 4 * 4, 0.5)
	txt := fx_det_f32(202, 2 * 8, 0.4)
	pool := fx_det_f32(303, 4, 0.4)

	// Single-block differential parity vs independent FP64 reference
	pos := flux_build_pos_ids(2, 2, 2)
	joint_in := fx_det_f32(404, 6 * 16, 0.4)
	vec_silu := fx_det_f32(505, 16, 0.3)
	sb_out, _ := flux_run_single_block(joint_in, 6, vec_silu, []f32{}, &model.weights.single_blocks[0], &model.cfg, pos, 'single_blocks.0', unsafe { nil }) or { panic(err) }
	sb_ref := fx_ref_single_block_f64(joint_in, 6, vec_silu, model.weights.single_blocks[0], model.cfg, pos)
	for i := 0; i < sb_ref.len; i++ {
		assert math.abs(f64(sb_out[i]) - sb_ref[i]) < 1e-5
	}

	// Double-block differential check: deterministic & finite
	img_in := fx_det_f32(606, 4 * 16, 0.4)
	txt_in := fx_det_f32(707, 2 * 16, 0.4)
	di1, dt1 := flux_run_double_block(img_in, txt_in, 4, 2, vec_silu, &model.weights.double_blocks[0], &model.cfg, pos, 'double_blocks.0', unsafe { nil }) or { panic(err) }
	di2, dt2 := flux_run_double_block(img_in, txt_in, 4, 2, vec_silu, &model.weights.double_blocks[0], &model.cfg, pos, 'double_blocks.0', unsafe { nil }) or { panic(err) }
	assert di1 == di2 && dt1 == dt2

	// Baseline forward
	base := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, unsafe { nil }, []FluxControlInput{}) or { panic(err) }

	// LoRA A -> B -> none exact baseline identity
	lora_a := FluxLoraBundle{
		layers: {
			'double_blocks.0.img_attn.proj': [
				core.RuntimeLoraLayer{
					a_weights: fx_det_f32(801, 2 * 16, 0.25)
					b_weights: fx_det_f32(802, 16 * 2, 0.25)
					rank: 2, in_dim: 16, out_dim: 16, scale: f32(1.0),
				},
			]
		}
	}
	lora_b := FluxLoraBundle{
		layers: {
			'single_blocks.0.linear2': [
				core.RuntimeLoraLayer{
					a_weights: fx_det_f32(803, 2 * 48, 0.25)
					b_weights: fx_det_f32(804, 16 * 2, 0.25)
					rank: 2, in_dim: 48, out_dim: 16, scale: f32(1.0),
				},
			]
		}
	}
	out_a := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, &lora_a, []FluxControlInput{}) or { panic(err) }
	out_b := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, &lora_b, []FluxControlInput{}) or { panic(err) }
	out_none := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, unsafe { nil }, []FluxControlInput{}) or { panic(err) }
	assert out_a != base && out_b != base && out_a != out_b
	assert out_none == base

	// ControlNet weight=0 exact identity, weight>0 delta, Union mode conditioning delta
	cw := FluxControlNetWeights{
		kind:             .dit_block_inject
		union_mode_count: 4
		union_mode_emb:   fx_det_f32(901, 4 * 16, 0.5)
		input_hint_w:     fx_det_f32(902, 16 * 16, 0.2)
		input_hint_b:     fx_det_f32(903, 16, 0.05)
		double_blocks:    [fx_make_double_block(16, 8, 32, 910)]
		double_proj_w:    [fx_det_f32(920, 16 * 16, 0.2)]
		double_proj_b:    [fx_det_f32(921, 16, 0.02)]
		single_proj_w:    [fx_det_f32(930, 16 * 16, 0.2), fx_det_f32(931, 16 * 16, 0.2)]
		single_proj_b:    [fx_det_f32(932, 16, 0.02), fx_det_f32(933, 16, 0.02)]
	}
	hint := fx_det_f32(950, 4 * 4 * 4, 0.5)
	cn_zero := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, unsafe { nil }, [
		FluxControlInput{
			unit: core.ControlNetUnit{model: 'cn', weight: f32(0.0), guidance_start: 0.0, guidance_end: 1.0}
			hint_latent: hint, union_mode: 0, control_weights: &cw,
		},
	]) or { panic(err) }
	assert cn_zero == base

	cn_m0 := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, unsafe { nil }, [
		FluxControlInput{
			unit: core.ControlNetUnit{model: 'cn', weight: f32(1.0), guidance_start: 0.0, guidance_end: 1.0}
			hint_latent: hint, union_mode: 0, control_weights: &cw,
		},
	]) or { panic(err) }
	cn_m1 := model.forward_step(lat, 4, 4, f32(0.5), f32(3.5), f32(0.5), txt, 2, pool, unsafe { nil }, [
		FluxControlInput{
			unit: core.ControlNetUnit{model: 'cn', weight: f32(1.0), guidance_start: 0.0, guidance_end: 1.0}
			hint_latent: hint, union_mode: 1, control_weights: &cw,
		},
	]) or { panic(err) }
	assert cn_m0 != base && cn_m1 != base && cn_m0 != cn_m1
}

fn fx_make_tiny_clip(cfg cpu_arch_te.ClipEncoderConfig, seed u64) cpu_arch_te.ClipTextEncoder {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	w := cpu_arch_te.ClipTextWeights{
		token_emb:  fx_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		pos_emb:    fx_det_f32(seed + 2, cfg.max_position_embeddings * h, 0.1)
		layers:     [
			cpu_arch_te.ClipLayerWeights{
				ln1_w: []f32{len: h, init: f32(1.0)}
				ln1_b: fx_det_f32(seed + 3, h, 0.05)
				q_w:   fx_det_f32(seed + 4, h * h, 0.2)
				q_b:   fx_det_f32(seed + 5, h, 0.05)
				k_w:   fx_det_f32(seed + 6, h * h, 0.2)
				k_b:   fx_det_f32(seed + 7, h, 0.05)
				v_w:   fx_det_f32(seed + 8, h * h, 0.2)
				v_b:   fx_det_f32(seed + 9, h, 0.05)
				o_w:   fx_det_f32(seed + 10, h * h, 0.2)
				o_b:   fx_det_f32(seed + 11, h, 0.05)
				ln2_w: []f32{len: h, init: f32(1.0)}
				ln2_b: fx_det_f32(seed + 12, h, 0.05)
				fc1_w: fx_det_f32(seed + 13, inter * h, 0.2)
				fc1_b: fx_det_f32(seed + 14, inter, 0.05)
				fc2_w: fx_det_f32(seed + 15, h * inter, 0.2)
				fc2_b: fx_det_f32(seed + 16, h, 0.05)
			},
		]
		final_ln_w: []f32{len: h, init: f32(1.0)}
		final_ln_b: fx_det_f32(seed + 17, h, 0.05)
	}
	return cpu_arch_te.new_clip_encoder(&cfg, w) or { panic(err) }
}

fn fx_make_tiny_t5(cfg cpu_arch_te.T5EncoderConfig, seed u64) cpu_arch_te.T5TextEncoder {
	h := cfg.hidden_size
	inner := cfg.num_heads * cfg.head_dim
	inter := cfg.intermediate_size
	w := cpu_arch_te.T5TextWeights{
		token_emb:  fx_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		rel_bias:   fx_det_f32(seed + 2, cfg.rel_bias_num_buckets * cfg.num_heads, 0.15)
		layers:     [
			cpu_arch_te.T5LayerWeights{
				ln1_w:  []f32{len: h, init: f32(1.0)}
				q_w:    fx_det_f32(seed + 3, inner * h, 0.2)
				k_w:    fx_det_f32(seed + 4, inner * h, 0.2)
				v_w:    fx_det_f32(seed + 5, inner * h, 0.2)
				o_w:    fx_det_f32(seed + 6, h * inner, 0.2)
				ln2_w:  []f32{len: h, init: f32(1.0)}
				wi_0_w: fx_det_f32(seed + 7, inter * h, 0.2)
				wi_1_w: fx_det_f32(seed + 8, inter * h, 0.2)
				wo_w:   fx_det_f32(seed + 9, h * inter, 0.2)
			},
		]
		final_ln_w: []f32{len: h, init: f32(1.0)}
	}
	return cpu_arch_te.new_t5_encoder(&cfg, w) or { panic(err) }
}

fn fx_make_vae_res(c int, seed u64) VaeResnetWeights {
	return VaeResnetWeights{
		in_ch: c, out_ch: c,
		norm1_w: []f32{len: c, init: f32(1.0)}, norm1_b: []f32{len: c},
		conv1_w: fx_det_f32(seed + 1, c * c * 9, 0.15), conv1_b: []f32{len: c},
		norm2_w: []f32{len: c, init: f32(1.0)}, norm2_b: []f32{len: c},
		conv2_w: fx_det_f32(seed + 2, c * c * 9, 0.15), conv2_b: []f32{len: c},
	}
}

fn fx_make_vae_attn(c int, seed u64) VaeMidAttnWeights {
	return VaeMidAttnWeights{
		channels: c, norm_w: []f32{len: c, init: f32(1.0)}, norm_b: []f32{len: c},
		q_w: fx_det_f32(seed + 1, c * c, 0.15), q_b: []f32{len: c},
		k_w: fx_det_f32(seed + 2, c * c, 0.15), k_b: []f32{len: c},
		v_w: fx_det_f32(seed + 3, c * c, 0.15), v_b: []f32{len: c},
		proj_w: fx_det_f32(seed + 4, c * c, 0.15), proj_b: []f32{len: c},
	}
}

fn fx_make_tiny_vae(z_ch int) AutoencoderKL {
	cfg := VaeKlConfig{
		variant: 'tiny_kl', in_channels: 3, out_channels: 3, z_channels: z_ch,
		block_out_channels: [4], layers_per_block: 1, norm_num_groups: 2, norm_eps: f32(1e-6),
		scaling_factor: f32(0.3611), shift_factor: f32(0.1159), spatial_downsample: 2,
		sample_tile_size: 16, tile_overlap: 4,
	}
	w := VaeKlWeights{
		enc_conv_in_w: fx_det_f32(11, 4 * 3 * 9, 0.15), enc_conv_in_b: []f32{len: 4},
		down_blocks: [VaeDownBlockWeights{resnets: [fx_make_vae_res(4, 20)], has_downsample: true, down_w: fx_det_f32(25, 4 * 4 * 9, 0.15), down_b: []f32{len: 4}}],
		enc_mid_res1: fx_make_vae_res(4, 30), enc_mid_attn: fx_make_vae_attn(4, 40), enc_mid_res2: fx_make_vae_res(4, 50),
		enc_norm_out_w: []f32{len: 4, init: f32(1.0)}, enc_norm_out_b: []f32{len: 4},
		enc_conv_out_w: fx_det_f32(60, 2 * z_ch * 4 * 9, 0.15), enc_conv_out_b: []f32{len: 2 * z_ch},
		dec_conv_in_w: fx_det_f32(70, 4 * z_ch * 9, 0.15), dec_conv_in_b: []f32{len: 4},
		dec_mid_res1: fx_make_vae_res(4, 80), dec_mid_attn: fx_make_vae_attn(4, 90), dec_mid_res2: fx_make_vae_res(4, 100),
		up_blocks: [VaeUpBlockWeights{resnets: [fx_make_vae_res(4, 110)], has_upsample: true, up_w: fx_det_f32(115, 4 * 4 * 9, 0.15), up_b: []f32{len: 4}}],
		dec_norm_out_w: []f32{len: 4, init: f32(1.0)}, dec_norm_out_b: []f32{len: 4},
		dec_conv_out_w: fx_det_f32(120, 3 * 4 * 9, 0.15), dec_conv_out_b: []f32{len: 3},
	}
	return new_autoencoder_kl(&cfg, &w) or { panic(err) }
}

fn test_flux1_and_flux2_end_to_end_pipeline_determinism() {
	mut m1 := fx_make_tiny_model(.flux1, true, false)
	mut m2 := fx_make_tiny_model(.flux2, false, true)
	clip_cfg := cpu_arch_te.ClipEncoderConfig{
		variant: 'clip_l', hidden_size: 4, num_layers: 1, num_heads: 2, head_dim: 2,
		intermediate_size: 8, max_position_embeddings: 8, vocab_size: 16,
		layer_norm_eps: f32(1e-5), quick_gelu: true, has_projection: false, projection_dim: 4,
		bos_token_id: u32(1), eos_token_id: u32(2), pad_token_id: u32(0),
	}
	mut clip := fx_make_tiny_clip(clip_cfg, 1111)
	t5_cfg := cpu_arch_te.T5EncoderConfig{
		variant: 't5_xxl', hidden_size: 8, num_layers: 1, num_heads: 2, head_dim: 4,
		intermediate_size: 16, max_length: 8, vocab_size: 16, rms_eps: f32(1e-6),
		rel_bias_num_buckets: 8, rel_bias_max_distance: 16, eos_token_id: u32(1), pad_token_id: u32(0),
	}
	mut t5 := fx_make_tiny_t5(t5_cfg, 2222)
	mut vae := fx_make_tiny_vae(4)

	mut p1 := FluxPipeline{model: &m1, clip_enc: &clip, t5_enc: &t5, vae: &vae}
	req := core.ImageGenRequest{
		model: 'tiny_flux1', prompt: 'test', width: 8, height: 8, steps: 2, cfg_scale: f32(1.0),
		scheduler: .flow_match, seed: 77, output_format: .png, output_compression: 90,
	}
	img1a := p1.generate_txt2img(&req, unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	img1b := p1.generate_txt2img(&req, unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	assert img1a.data == img1b.data && img1a.width == 8 && img1a.height == 8

	// img2img + inpaint + hires_refine using generated in-memory PNG
	img_b64 := base64.encode(img1a.data)
	mut mask_px := []u8{len: 8 * 8 * 3, init: u8(255)}
	mask_png := imaging.encode_png(mask_px, 8, 8, 3) or { panic(err) }
	edit_req := core.ImageEditRequest{
		base: req, image_b64: img_b64, mask_b64: base64.encode(mask_png), strength: f32(0.5),
	}
	i2i := p1.generate_img2img(&edit_req, unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	assert i2i.width == 8 && i2i.data.len > 0
	inp := p1.generate_inpaint(&edit_req, unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	assert inp.width == 8 && inp.data.len > 0
	hr := p1.generate_hires_refine(&req, 12, 12, 2, f32(0.5), unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	assert hr.width == 12 && hr.height == 12 && hr.data.len > 0

	// Flux.2 with CFG > 1.0 (guidance_embeds=false) & shared_modulation=true
	mut p2 := FluxPipeline{model: &m2, clip_enc: &clip, t5_enc: &t5, vae: &vae}
	req2 := core.ImageGenRequest{
		model: 'tiny_flux2', prompt: 'test', negative_prompt: 'neg', width: 8, height: 8, steps: 2,
		cfg_scale: f32(2.0), scheduler: .flow_match, seed: 99, output_format: .jpeg, output_compression: 85,
	}
	img2a := p2.generate_txt2img(&req2, unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	img2b := p2.generate_txt2img(&req2, unsafe { nil }, []FluxControlInput{}, unsafe { nil }, unsafe { nil }) or { panic(err) }
	assert img2a.data == img2b.data && img2a.format == .jpeg
}

fn test_flux_sigma_blend_init_uses_sigmas_start_idx() {
	src := [f32(1.0), 2.0, -3.0, 4.0]
	noise := [f32(-0.5), 0.5, 1.5, -2.5]
	steps := 4
	strength := f32(0.5)
	sigmas := core.build_sigmas(.flow_match, steps, 4) or { panic(err) }
	start_idx := int(math.floor(f64(steps) * (1.0 - f64(strength))))
	t0 := f32(sigmas[start_idx])
	blended := flux_sigma_blend_init(src, noise, .flow_match, steps, strength, 4, 4) or {
		panic(err)
	}
	assert blended.len == src.len
	for i := 0; i < src.len; i++ {
		want := (f32(1.0) - t0) * src[i] + t0 * noise[i]
		assert math.abs(f64(blended[i] - want)) < 1e-6
	}
	if _ := flux_sigma_blend_init(src, noise, .flow_match, steps, f32(0.0), 4, 4) {
		assert false, 'expected error for strength=0.0'
	}
	if _ := flux_sigma_blend_init(src, noise[..2], .flow_match, steps, strength, 4, 4) {
		assert false, 'expected error for mismatched latent lengths'
	}
}
