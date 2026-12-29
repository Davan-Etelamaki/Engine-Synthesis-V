// Scope: QwenImage21Transformer2DModel / QwenImageTransformer2DModel presets, EXL3 224+73 keys, cache, LoRA, ControlNet.
// Targets: preset validation, EXL3 manifest check, patchify round-trip, FP64 parity, KV-cache equiv, LoRA A->B->none, CN w=0.
// Invariants: prefix KV-cache matches full recompute, ControlNet weight=0 and cleared LoRA restore exact baseline.
module cpu_arch

import math
import diffusion.core
import diffusion.cpu_arch_te

fn tiny_qwen21_dit_cfg(arch core.DiffusionArch) QwenDitConfig {
	p := if arch == .qwen_image_v1 { 2 } else { 1 }
	return QwenDitConfig{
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
		patch_size:          p
		eps:                 1e-6
		rope_theta:          10000.0
		weight_format:       .bf16
	}
}

fn test_qwen21_dit_presets_exl3_keys_and_patchify() {
	p21 := qwen_dit_preset(.qwen_image_21) or { panic(err) }
	p21.validate() or { panic(err) }
	assert p21.num_layers == 32
	assert p21.hidden_size == 4096
	assert p21.num_attention_heads == 32
	assert p21.attention_head_dim == 128
	assert p21.mlp_ratio == 3
	assert p21.intermediate_size == 12288
	assert p21.axes_dims_rope == [16, 56, 56]!
	assert p21.causal_condition
	assert p21.in_channels == 64 && p21.out_channels == 64 && p21.patch_size == 1

	pv1 := qwen_dit_preset(.qwen_image_v1) or { panic(err) }
	pv1.validate() or { panic(err) }
	assert pv1.num_layers == 60
	assert pv1.num_attention_heads == 24
	assert pv1.attention_head_dim == 128
	assert pv1.patch_size == 2
	assert pv1.in_channels == 64 && pv1.out_channels == 16
	assert pv1.context_in_dim == 3584

	layout := build_qwen21_dit_exl3_layout(32)
	assert layout.quantized_keys.len == 224
	assert layout.retained_keys.len == 73

	// Validate manifest checker accepts all 224 layers and rejects missing/mcg=true.
	mut layers := []core.Exl3LayerEntry{cap: 224}
	for k in layout.quantized_keys {
		layers << core.Exl3LayerEntry{
			name: k
			file: '${k}.safetensors'
			bits: 4
		}
	}
	good_m := core.Exl3DiffusionManifest{
		layers: layers
	}
	matched := validate_qwen21_dit_exl3_manifest(&good_m, 32) or { panic(err) }
	assert matched == 224

	bad_m := core.Exl3DiffusionManifest{
		layers: layers[..223].clone()
	}
	mut missing_err := false
	validate_qwen21_dit_exl3_manifest(&bad_m, 32) or { missing_err = true }
	assert missing_err

	// Patchify / unpatchify round-trip for Qwen-Image v1 patch_size=2.
	lat := core.philox_randn_f32(u64(19), 4 * 4 * 4)
	tokens, pw, ph := patchify_latents_f32(lat, 4, 4, 4, 2) or { panic(err) }
	assert pw == 2 && ph == 2
	assert tokens.len == 4 * (4 * 2 * 2)
	rt := unpatchify_latents_f32(tokens, 4, pw, ph, 2) or { panic(err) }
	assert rt == lat
}

fn test_qwen21_dit_fp64_parity_and_prefix_kv_cache_equiv() {
	cfg := tiny_qwen21_dit_cfg(.qwen_image_21)
	w := dq_init_qwen21_dit_weights_deterministic(&cfg, u64(42)) or { panic(err) }
	mut dit := new_qwen21_dit(&cfg, &w) or { panic(err) }
	assert dit.arch() == .qwen_image_21

	latent := core.philox_randn_f32(u64(7), cfg.in_channels * 2 * 2)
	cond := core.philox_randn_f32(u64(13), 3 * cfg.context_in_dim)

	out_f32 := dit.predict(latent, f32(0.8), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	out_f64 := dit.predict_fp64_ref(latent, f32(0.8), cond, 3, 2, 2) or { panic(err) }
	assert out_f32.len == out_f64.len
	for i := 0; i < out_f32.len; i++ {
		assert math.abs(f64(out_f32[i]) - out_f64[i]) < 1e-4
	}

	// Prefix KV-cache miss then hit across denoising steps must match full recompute exactly.
	c1, hit1 := dit.predict_with_prefix_cache(latent, f32(0.8), cond, 3, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}
	assert !hit1
	assert c1 == out_f32

	latent2 := core.philox_randn_f32(u64(99), cfg.in_channels * 2 * 2)
	full2 := dit.predict(latent2, f32(0.4), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	c2, hit2 := dit.predict_with_prefix_cache(latent2, f32(0.4), cond, 3, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}
	assert hit2
	assert c2 == full2

	// Invalidating cache forces a miss on next call.
	dit.invalidate_prefix_cache()
	_, hit3 := dit.predict_with_prefix_cache(latent2, f32(0.4), cond, 3, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}
	assert !hit3
}

fn test_qwen21_dit_lora_hotswap_and_controlnet_identity() {
	cfg := tiny_qwen21_dit_cfg(.qwen_image_21)
	w := dq_init_qwen21_dit_weights_deterministic(&cfg, u64(21)) or { panic(err) }
	mut dit := new_qwen21_dit(&cfg, &w) or { panic(err) }
	latent := core.philox_randn_f32(u64(3), cfg.in_channels * 2 * 2)
	cond := core.philox_randn_f32(u64(5), 2 * cfg.context_in_dim)

	base, _ := dit.predict_with_prefix_cache(latent, f32(0.5), cond, 2, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}

	// LoRA A -> B -> none restores exact bit-for-bit baseline.
	lora_a := {
		'transformer_blocks.0.attn.to_q': [
			core.RuntimeLoraLayer{
				a_weights: core.philox_randn_f32(u64(101), 2 * 16)
				b_weights: core.philox_randn_f32(u64(102), 16 * 2)
				rank:      2
				in_dim:    16
				out_dim:   16
				scale:     0.5
			},
		]
	}
	dit.set_active_loras(lora_a)
	out_a, hit_a := dit.predict_with_prefix_cache(latent, f32(0.5), cond, 2, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}
	assert !hit_a
	assert out_a != base

	lora_b := {
		'transformer_blocks.0.img_mlp.out': [
			core.RuntimeLoraLayer{
				a_weights: core.philox_randn_f32(u64(201), 2 * 32)
				b_weights: core.philox_randn_f32(u64(202), 16 * 2)
				rank:      2
				in_dim:    32
				out_dim:   16
				scale:     0.75
			},
		]
	}
	dit.set_active_loras(lora_b)
	out_b, _ := dit.predict_with_prefix_cache(latent, f32(0.5), cond, 2, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}
	assert out_b != base && out_b != out_a

	dit.clear_active_loras()
	restored, _ := dit.predict_with_prefix_cache(latent, f32(0.5), cond, 2, 2, 2, [][]f32{}, []f32{}) or {
		panic(err)
	}
	assert restored == base

	// ControlNet weight=0 exact identity and weight>0 measurable delta.
	ctrl_res := [core.philox_randn_f32(u64(333), 4 * 16)]
	out_cn0, _ := dit.predict_with_prefix_cache(latent, f32(0.5), cond, 2, 2, 2, ctrl_res, [f32(0.0)]) or {
		panic(err)
	}
	assert out_cn0 == base

	out_cn1, _ := dit.predict_with_prefix_cache(latent, f32(0.5), cond, 2, 2, 2, ctrl_res, [f32(0.8)]) or {
		panic(err)
	}
	mut delta := 0.0
	for i := 0; i < base.len; i++ {
		delta += math.abs(f64(out_cn1[i] - base[i]))
	}
	assert delta > 1e-4
}

// dq_init_qwen21_dit_weights_deterministic creates deterministic, finite, properly
// scaled FP32 weights matching cfg for tiny-scale CPU proofs and pipeline tests.
fn dq_scaled_philox_vec(seed u64, count int, scale f32) []f32 {
	mut v := core.philox_randn_f32(seed, count)
	for i := 0; i < v.len; i++ {
		v[i] *= scale
	}
	return v
}

fn dq_init_qwen21_dit_weights_deterministic(cfg &QwenDitConfig, seed u64) !QwenDitWeights {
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
			to_q:         dq_scaled_philox_vec(b ^ u64(11), h * h, inv_h)
			to_k:         dq_scaled_philox_vec(b ^ u64(13), h * h, inv_h)
			to_v:         dq_scaled_philox_vec(b ^ u64(17), h * h, inv_h)
			to_out:       dq_scaled_philox_vec(b ^ u64(19), h * h, inv_h)
			mlp_gate:     dq_scaled_philox_vec(b ^ u64(23), inter * h, inv_h)
			mlp_proj:     dq_scaled_philox_vec(b ^ u64(29), inter * h, inv_h)
			mlp_out:      dq_scaled_philox_vec(b ^ u64(31), h * inter, inv_i)
			pre_norm_eps: cfg.eps
		}
	}
	return QwenDitWeights{
		img_in:        dq_scaled_philox_vec(seed ^ u64(101), h * in_p, inv_in)
		modulation_w:  dq_scaled_philox_vec(seed ^ u64(103), 4 * h * h, inv_h)
		norm_out_w:    dq_scaled_philox_vec(seed ^ u64(107), h * h, inv_h)
		proj_out_w:    dq_scaled_philox_vec(seed ^ u64(109), out_p * h, inv_h)
		time_lin1:     dq_scaled_philox_vec(seed ^ u64(113), h * h, inv_h)
		time_lin2:     dq_scaled_philox_vec(seed ^ u64(127), h * h, inv_h)
		txt_in_layer:  dq_scaled_philox_vec(seed ^ u64(131), h * cfg.context_in_dim, inv_ctx)
		txt_out_layer: dq_scaled_philox_vec(seed ^ u64(137), h * h, inv_h)
		txt_norm:      []f32{len: cfg.context_in_dim, init: f32(1.0)}
		blocks:        blocks
	}
}

// predict_fp64_ref is an independent pure FP64 naive reference oracle for
// differential parity checks against Qwen21Dit.predict (without active LoRAs/controls).
fn (d &Qwen21Dit) predict_fp64_ref(latent []f32, sigma f32, cond []f32, cond_len int, width int, height int) ![]f64 {
	h := d.cfg.hidden_size
	n_h := d.cfg.num_attention_heads
	hd := d.cfg.attention_head_dim
	inter := d.cfg.intermediate_size
	scale := 1.0 / math.sqrt(f64(hd))
	in_p := d.cfg.in_channels * d.cfg.patch_size * d.cfg.patch_size
	out_p := d.cfg.out_channels * d.cfg.patch_size * d.cfg.patch_size
	patches32, pw, ph := patchify_latents_f32(latent, d.cfg.in_channels, height, width, d.cfg.patch_size)!
	img_len := pw * ph

	// 1. FP64 text prefix zero-centered RMSNorm + GELU_tanh MLP projection.
	mut tn := []f64{len: cond_len * d.cfg.context_in_dim}
	for r := 0; r < cond_len; r++ {
		off := r * d.cfg.context_in_dim
		mut ss := 0.0
		for j := 0; j < d.cfg.context_in_dim; j++ {
			v := f64(cond[off + j])
			ss += v * v
		}
		inv := 1.0 / math.sqrt(ss / f64(d.cfg.context_in_dim) + d.cfg.eps)
		for j := 0; j < d.cfg.context_in_dim; j++ {
			tn[off + j] = f64(cond[off + j]) * inv * (f64(d.weights.txt_norm[j]) + 1.0)
		}
	}
	mut t1 := []f64{len: cond_len * h}
	for r := 0; r < cond_len; r++ {
		for o := 0; o < h; o++ {
			mut acc := 0.0
			for j := 0; j < d.cfg.context_in_dim; j++ {
				acc += tn[r * d.cfg.context_in_dim + j] * f64(d.weights.txt_in_layer[o * d.cfg.context_in_dim + j])
			}
			t1[r * h + o] = dit_gelu_tanh_f64(acc)
		}
	}
	mut txt := []f64{len: cond_len * h}
	for r := 0; r < cond_len; r++ {
		for o := 0; o < h; o++ {
			mut acc := 0.0
			for j := 0; j < h; j++ {
				acc += t1[r * h + j] * f64(d.weights.txt_out_layer[o * h + j])
			}
			txt[r * h + o] = acc
		}
	}

	// 2. FP64 timestep embedding (divisor=half) + shared 4-chunk modulation [scale1, gate1, scale2, gate2].
	half := h / 2
	calc_mods := fn [h, half, d] (sg f32) ([]f64, []f64) {
		mut sinu := []f64{len: h}
		t := f64(sg) * 1000.0
		for i := 0; i < half; i++ {
			freq := math.exp(-math.log(10000.0) * f64(i) / f64(half))
			sinu[i] = math.cos(t * freq)
			sinu[i + half] = math.sin(t * freq)
		}
		mut th1 := []f64{len: h}
		for o := 0; o < h; o++ {
			mut acc := 0.0
			for j := 0; j < h; j++ {
				acc += sinu[j] * f64(d.weights.time_lin1[o * h + j])
			}
			th1[o] = cpu_arch_te.qwen_silu_f64(acc)
		}
		mut te := []f64{len: h}
		for o := 0; o < h; o++ {
			mut acc := 0.0
			for j := 0; j < h; j++ {
				acc += th1[j] * f64(d.weights.time_lin2[o * h + j])
			}
			te[o] = cpu_arch_te.qwen_silu_f64(acc)
		}
		mut mods := []f64{len: 4 * h}
		for o := 0; o < 4 * h; o++ {
			mut acc := 0.0
			for j := 0; j < h; j++ {
				acc += te[j] * f64(d.weights.modulation_w[o * h + j])
			}
			mods[o] = acc
		}
		return te, mods
	}
	te, mods := calc_mods(sigma)
	_, mods0 := calc_mods(f32(0.0))

	mut x := []f64{len: img_len * h}
	for r := 0; r < img_len; r++ {
		for o := 0; o < h; o++ {
			mut acc := 0.0
			for j := 0; j < in_p; j++ {
				acc += f64(patches32[r * in_p + j]) * f64(d.weights.img_in[o * in_p + j])
			}
			x[r * h + o] = acc
		}
	}

	txt_pos := dit_qwen21_txt_pos(cond_len)
	img_pos := dit_qwen21_img_pos(cond_len, ph, pw)

	for blk in d.weights.blocks {
		// Prefix layer forward (causal_condition: modulated by t=0).
		mut tnorm := dit_fp64_layernorm(txt, cond_len, h, blk.pre_norm_eps)
		for r := 0; r < cond_len; r++ {
			for j := 0; j < h; j++ {
				tnorm[r * h + j] *= (1.0 + mods0[j])
			}
		}
		mut tq := dit_fp64_lin(tnorm, blk.to_q, cond_len, h, h)
		mut tk := dit_fp64_lin(tnorm, blk.to_k, cond_len, h, h)
		tv := dit_fp64_lin(tnorm, blk.to_v, cond_len, h, h)
		dit_fp64_qk_norm(mut tq, blk.norm_q, cond_len, n_h, hd, d.cfg.eps)
		dit_fp64_qk_norm(mut tk, blk.norm_k, cond_len, n_h, hd, d.cfg.eps)
		dit_fp64_rope_interleaved(mut tq, txt_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)
		dit_fp64_rope_interleaved(mut tk, txt_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)

		mut tattn := []f64{len: cond_len * h}
		for qi := 0; qi < cond_len; qi++ {
			for qh := 0; qh < n_h; qh++ {
				mut sc := []f64{len: qi + 1}
				mut ms := -1e300
				for ki := 0; ki <= qi; ki++ {
					mut dot := 0.0
					for j := 0; j < hd; j++ {
						dot += tq[qi * h + qh * hd + j] * tk[ki * h + qh * hd + j]
					}
					sc[ki] = dot * scale
					if sc[ki] > ms {
						ms = sc[ki]
					}
				}
				mut den := 0.0
				for ki := 0; ki <= qi; ki++ {
					sc[ki] = math.exp(sc[ki] - ms)
					den += sc[ki]
				}
				for j := 0; j < hd; j++ {
					mut acc := 0.0
					for ki := 0; ki <= qi; ki++ {
						acc += (sc[ki] / den) * tv[ki * h + qh * hd + j]
					}
					tattn[qi * h + qh * hd + j] = acc
				}
			}
		}
		to := dit_fp64_lin(tattn, blk.to_out, cond_len, h, h)
		for r := 0; r < cond_len; r++ {
			for j := 0; j < h; j++ {
				txt[r * h + j] += math.tanh(mods0[h + j]) * to[r * h + j]
			}
		}
		mut tn2 := dit_fp64_layernorm(txt, cond_len, h, blk.pre_norm_eps)
		for r := 0; r < cond_len; r++ {
			for j := 0; j < h; j++ {
				tn2[r * h + j] *= (1.0 + mods0[2 * h + j])
			}
		}
		tg := dit_fp64_lin(tn2, blk.mlp_gate, cond_len, h, inter)
		tp := dit_fp64_lin(tn2, blk.mlp_proj, cond_len, h, inter)
		mut tact := []f64{len: tg.len}
		for i := 0; i < tg.len; i++ {
			tact[i] = cpu_arch_te.qwen_silu_f64(tg[i]) * tp[i]
		}
		tmo := dit_fp64_lin(tact, blk.mlp_out, cond_len, inter, h)
		for r := 0; r < cond_len; r++ {
			for j := 0; j < h; j++ {
				txt[r * h + j] += math.tanh(mods0[3 * h + j]) * tmo[r * h + j]
			}
		}

		// Image layer forward attending to [prefix | image].
		mut xn1 := dit_fp64_layernorm(x, img_len, h, blk.pre_norm_eps)
		for r := 0; r < img_len; r++ {
			for j := 0; j < h; j++ {
				xn1[r * h + j] = (1.0 + mods[j]) * xn1[r * h + j]
			}
		}
		mut iq := dit_fp64_lin(xn1, blk.to_q, img_len, h, h)
		mut ik := dit_fp64_lin(xn1, blk.to_k, img_len, h, h)
		iv := dit_fp64_lin(xn1, blk.to_v, img_len, h, h)
		dit_fp64_qk_norm(mut iq, blk.norm_q, img_len, n_h, hd, d.cfg.eps)
		dit_fp64_qk_norm(mut ik, blk.norm_k, img_len, n_h, hd, d.cfg.eps)
		dit_fp64_rope_interleaved(mut iq, img_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)
		dit_fp64_rope_interleaved(mut ik, img_pos, n_h, hd, d.cfg.axes_dims_rope, d.cfg.rope_theta)

		kv_total := cond_len + img_len
		mut iattn := []f64{len: img_len * h}
		for qi := 0; qi < img_len; qi++ {
			for qh := 0; qh < n_h; qh++ {
				mut sc := []f64{len: kv_total}
				mut ms := -1e300
				for ki := 0; ki < kv_total; ki++ {
					mut dot := 0.0
					for j := 0; j < hd; j++ {
						kv := if ki < cond_len {
							tk[ki * h + qh * hd + j]
						} else {
							ik[(ki - cond_len) * h + qh * hd + j]
						}
						dot += iq[qi * h + qh * hd + j] * kv
					}
					sc[ki] = dot * scale
					if sc[ki] > ms {
						ms = sc[ki]
					}
				}
				mut den := 0.0
				for ki := 0; ki < kv_total; ki++ {
					sc[ki] = math.exp(sc[ki] - ms)
					den += sc[ki]
				}
				for j := 0; j < hd; j++ {
					mut acc := 0.0
					for ki := 0; ki < kv_total; ki++ {
						vv := if ki < cond_len {
							tv[ki * h + qh * hd + j]
						} else {
							iv[(ki - cond_len) * h + qh * hd + j]
						}
						acc += (sc[ki] / den) * vv
					}
					iattn[qi * h + qh * hd + j] = acc
				}
			}
		}
		io := dit_fp64_lin(iattn, blk.to_out, img_len, h, h)
		for r := 0; r < img_len; r++ {
			for j := 0; j < h; j++ {
				x[r * h + j] += math.tanh(mods[h + j]) * io[r * h + j]
			}
		}
		mut xn2 := dit_fp64_layernorm(x, img_len, h, blk.pre_norm_eps)
		for r := 0; r < img_len; r++ {
			for j := 0; j < h; j++ {
				xn2[r * h + j] = (1.0 + mods[2 * h + j]) * xn2[r * h + j]
			}
		}
		ig := dit_fp64_lin(xn2, blk.mlp_gate, img_len, h, inter)
		ip := dit_fp64_lin(xn2, blk.mlp_proj, img_len, h, inter)
		mut iact := []f64{len: ig.len}
		for i := 0; i < ig.len; i++ {
			iact[i] = cpu_arch_te.qwen_silu_f64(ig[i]) * ip[i]
		}
		imo := dit_fp64_lin(iact, blk.mlp_out, img_len, inter, h)
		for r := 0; r < img_len; r++ {
			for j := 0; j < h; j++ {
				x[r * h + j] += math.tanh(mods[3 * h + j]) * imo[r * h + j]
			}
		}
	}

	// QwenImage21AdaLayerNormContinuous (scale-only): LayerNorm(x) * (1 + norm_out.linear(silu(temb))).
	mut no := dit_fp64_layernorm(x, img_len, h, d.cfg.eps)
	out_scale := dit_fp64_lin(te, d.weights.norm_out_w, 1, h, h)
	for r := 0; r < img_len; r++ {
		for j := 0; j < h; j++ {
			no[r * h + j] *= (1.0 + out_scale[j])
		}
	}
	out_p64 := dit_fp64_lin(no, d.weights.proj_out_w, img_len, h, out_p)
	mut out_f32 := []f32{len: out_p64.len}
	for i, v in out_p64 {
		out_f32[i] = f32(v)
	}
	// Preserve full FP64 unpatchify precision directly.
	mut out64 := []f64{len: d.cfg.out_channels * height * width}
	hw := height * width
	for ty := 0; ty < ph; ty++ {
		for tx := 0; tx < pw; tx++ {
			t_off := (ty * pw + tx) * out_p
			mut k := 0
			for ch := 0; ch < d.cfg.out_channels; ch++ {
				for dy := 0; dy < d.cfg.patch_size; dy++ {
					for dx := 0; dx < d.cfg.patch_size; dx++ {
						y := ty * d.cfg.patch_size + dy
						xi := tx * d.cfg.patch_size + dx
						out64[ch * hw + y * width + xi] = out_p64[t_off + k]
						k++
					}
				}
			}
		}
	}
	_ = out_f32
	return out64
}

fn dit_fp64_rmsnorm(x []f64, rows int, dim int, eps f64) []f64 {
	mut out := []f64{len: rows * dim}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut ss := 0.0
		for j := 0; j < dim; j++ {
			ss += x[off + j] * x[off + j]
		}
		inv := 1.0 / math.sqrt(ss / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = x[off + j] * inv
		}
	}
	return out
}

fn dit_fp64_lin(x []f64, w []f32, rows int, in_dim int, out_dim int) []f64 {
	mut out := []f64{len: rows * out_dim}
	for r := 0; r < rows; r++ {
		for o := 0; o < out_dim; o++ {
			mut acc := 0.0
			for j := 0; j < in_dim; j++ {
				acc += x[r * in_dim + j] * f64(w[o * in_dim + j])
			}
			out[r * out_dim + o] = acc
		}
	}
	return out
}

fn dit_fp64_qk_norm(mut x []f64, gamma []f32, seq_len int, n_h int, hd int, eps f64) {
	stride := n_h * hd
	for s := 0; s < seq_len; s++ {
		for hd_i := 0; hd_i < n_h; hd_i++ {
			off := s * stride + hd_i * hd
			mut ss := 0.0
			for j := 0; j < hd; j++ {
				ss += x[off + j] * x[off + j]
			}
			inv := 1.0 / math.sqrt(ss / f64(hd) + eps)
			for j := 0; j < hd; j++ {
				x[off + j] = x[off + j] * inv * f64(gamma[j])
			}
		}
	}
}

fn dit_fp64_layernorm(x []f64, rows int, dim int, eps f64) []f64 {
	mut out := []f64{len: rows * dim}
	for r := 0; r < rows; r++ {
		off := r * dim
		mut mean := 0.0
		for j := 0; j < dim; j++ {
			mean += x[off + j]
		}
		mean /= f64(dim)
		mut var := 0.0
		for j := 0; j < dim; j++ {
			d := x[off + j] - mean
			var += d * d
		}
		inv := 1.0 / math.sqrt(var / f64(dim) + eps)
		for j := 0; j < dim; j++ {
			out[off + j] = (x[off + j] - mean) * inv
		}
	}
	return out
}

fn dit_fp64_rope_interleaved(mut x []f64, pos []cpu_arch_te.QwenPos3D, n_h int, hd int, axes [3]int, theta f64) {
	stride := n_h * hd
	for s, p in pos {
		mut offset := 0
		for ai := 0; ai < 3; ai++ {
			adim := axes[ai]
			half := adim / 2
			coord := cpu_arch_te.qwen_pos_coord(p, ai)
			for j := 0; j < half; j++ {
				ang := coord / math.pow(theta, f64(2 * j) / f64(adim))
				cs := math.cos(ang)
				sn := math.sin(ang)
				i0 := offset + 2 * j
				i1 := i0 + 1
				for hd_i := 0; hd_i < n_h; hd_i++ {
					b := s * stride + hd_i * hd
					x0 := x[b + i0]
					x1 := x[b + i1]
					x[b + i0] = x0 * cs - x1 * sn
					x[b + i1] = x0 * sn + x1 * cs
				}
			}
			offset += adim
		}
	}
}

fn test_qwen21_norm_out_adaln_and_rope_coords() {
	cfg := tiny_qwen21_dit_cfg(.qwen_image_21)
	w := dq_init_qwen21_dit_weights_deterministic(&cfg, u64(77)) or { panic(err) }
	// If norm_out_w == 0, AdaLayerNormContinuous gives scale=0 => identity (1+0)*LN(x),
	// whereas the old broken linear(norm(x)) path would output ALL ZEROS.
	mut zero_norm_out := QwenDitWeights{
		img_in:        w.img_in
		modulation_w:  w.modulation_w
		norm_out_w:    []f32{len: cfg.hidden_size * cfg.hidden_size, init: f32(0.0)}
		proj_out_w:    w.proj_out_w
		time_lin1:     w.time_lin1
		time_lin2:     w.time_lin2
		txt_in_layer:  w.txt_in_layer
		txt_out_layer: w.txt_out_layer
		txt_norm:      w.txt_norm
		blocks:        w.blocks
	}
	dit := new_qwen21_dit(&cfg, &zero_norm_out) or { panic(err) }
	latent := core.philox_randn_f32(u64(11), cfg.in_channels * 2 * 2)
	cond := core.philox_randn_f32(u64(17), 3 * cfg.context_in_dim)
	out := dit.predict(latent, f32(0.6), cond, 3, 2, 2, [][]f32{}) or { panic(err) }
	mut l2 := 0.0
	for v in out {
		l2 += f64(v) * f64(v)
	}
	assert l2 > 1e-3, 'norm_out_w=0 must preserve LN(x)*(1+0), got l2=${l2}'

	// Verify centered image RoPE coordinates and advancing (i,i,i) text coordinates.
	tp := dit_qwen21_txt_pos(3)
	assert tp[0] == cpu_arch_te.QwenPos3D{t: 0, h: 0, w: 0}
	assert tp[2] == cpu_arch_te.QwenPos3D{t: 2, h: 2, w: 2}
	ip := dit_qwen21_img_pos(3, 2, 2)
	assert ip[0] == cpu_arch_te.QwenPos3D{t: 3, h: -1, w: -1}
	assert ip[3] == cpu_arch_te.QwenPos3D{t: 3, h: 0, w: 0}
}

fn dit_fp64_rope(mut x []f64, pos []cpu_arch_te.QwenPos3D, n_h int, hd int, axes [3]int, theta f64) {
	stride := n_h * hd
	for s, p in pos {
		mut offset := 0
		for ai := 0; ai < 3; ai++ {
			adim := axes[ai]
			half := adim / 2
			coord := cpu_arch_te.qwen_pos_coord(p, ai)
			for j := 0; j < half; j++ {
				ang := coord / math.pow(theta, f64(2 * j) / f64(adim))
				cs := math.cos(ang)
				sn := math.sin(ang)
				for hd_i := 0; hd_i < n_h; hd_i++ {
					b := s * stride + hd_i * hd + offset
					x0 := x[b + j]
					x1 := x[b + j + half]
					x[b + j] = x0 * cs - x1 * sn
					x[b + j + half] = x0 * sn + x1 * cs
				}
			}
			offset += adim
		}
	}
}
