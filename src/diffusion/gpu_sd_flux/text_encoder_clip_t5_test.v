// Scope: Shared CLIP-L, CLIP-G, and T5-XXL text encoders plus immutable TI splicing.
// Targets: FP64 differential parity, tokenizer integration, TI splice delta, default-DENY checks.
// Invariants: zero cross-request bleed across prompts, dim mismatch reject, NaN/Inf rejection.
module gpu_sd_flux

import encoding.binary
import math
import os
import tokenizer
import diffusion.core
import diffusion.cpu_arch_te
import diffusion.gpu_weights

fn te_det_f32(seed u64, n int, scale f64) []f32 {
	mut out := []f32{len: n}
	mut s := seed
	for i := 0; i < n; i++ {
		s = s * u64(6364136223846793005) + u64(1442695040888963407)
		val := f64(i64(s >> 33) - i64(1 << 30)) / f64(1 << 30)
		out[i] = f32(val * scale)
	}
	return out
}

fn te_make_tiny_clip_weights(cfg cpu_arch_te.ClipEncoderConfig, seed u64) cpu_arch_te.ClipTextWeights {
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	mut layers := []cpu_arch_te.ClipLayerWeights{cap: cfg.num_layers}
	for li := 0; li < cfg.num_layers; li++ {
		ls := seed + u64(li + 1) * u64(100)
		layers << cpu_arch_te.ClipLayerWeights{
			ln1_w: []f32{len: h, init: f32(1.0)}
			ln1_b: te_det_f32(ls + 1, h, 0.05)
			q_w:   te_det_f32(ls + 2, h * h, 0.2)
			q_b:   te_det_f32(ls + 3, h, 0.05)
			k_w:   te_det_f32(ls + 4, h * h, 0.2)
			k_b:   te_det_f32(ls + 5, h, 0.05)
			v_w:   te_det_f32(ls + 6, h * h, 0.2)
			v_b:   te_det_f32(ls + 7, h, 0.05)
			o_w:   te_det_f32(ls + 8, h * h, 0.2)
			o_b:   te_det_f32(ls + 9, h, 0.05)
			ln2_w: []f32{len: h, init: f32(1.0)}
			ln2_b: te_det_f32(ls + 10, h, 0.05)
			fc1_w: te_det_f32(ls + 11, inter * h, 0.2)
			fc1_b: te_det_f32(ls + 12, inter, 0.05)
			fc2_w: te_det_f32(ls + 13, h * inter, 0.2)
			fc2_b: te_det_f32(ls + 14, h, 0.05)
		}
	}
	return cpu_arch_te.ClipTextWeights{
		token_emb:   te_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		pos_emb:     te_det_f32(seed + 2, cfg.max_position_embeddings * h, 0.1)
		layers:      layers
		final_ln_w:  []f32{len: h, init: f32(1.0)}
		final_ln_b:  te_det_f32(seed + 3, h, 0.05)
		text_proj_w: if cfg.has_projection {
			te_det_f32(seed + 4, cfg.projection_dim * h, 0.25)
		} else {
			[]f32{}
		}
	}
}

fn te_make_tiny_t5_weights(cfg cpu_arch_te.T5EncoderConfig, seed u64) cpu_arch_te.T5TextWeights {
	h := cfg.hidden_size
	inner := cfg.num_heads * cfg.head_dim
	inter := cfg.intermediate_size
	mut layers := []cpu_arch_te.T5LayerWeights{cap: cfg.num_layers}
	for li := 0; li < cfg.num_layers; li++ {
		ls := seed + u64(li + 1) * u64(100)
		layers << cpu_arch_te.T5LayerWeights{
			ln1_w:  []f32{len: h, init: f32(1.0)}
			q_w:    te_det_f32(ls + 1, inner * h, 0.2)
			k_w:    te_det_f32(ls + 2, inner * h, 0.2)
			v_w:    te_det_f32(ls + 3, inner * h, 0.2)
			o_w:    te_det_f32(ls + 4, h * inner, 0.2)
			ln2_w:  []f32{len: h, init: f32(1.0)}
			wi_0_w: te_det_f32(ls + 5, inter * h, 0.2)
			wi_1_w: te_det_f32(ls + 6, inter * h, 0.2)
			wo_w:   te_det_f32(ls + 7, h * inter, 0.2)
		}
	}
	return cpu_arch_te.T5TextWeights{
		token_emb:  te_det_f32(seed + 1, cfg.vocab_size * h, 0.3)
		rel_bias:   te_det_f32(seed + 2, cfg.rel_bias_num_buckets * cfg.num_heads, 0.15)
		layers:     layers
		final_ln_w: []f32{len: h, init: f32(1.0)}
	}
}

fn ref_clip_ln_f64(x []f64, w []f32, b []f32, seq int, dim int, eps f64) []f64 {
	mut out := []f64{len: seq * dim}
	for s := 0; s < seq; s++ {
		mut m := 0.0
		for d := 0; d < dim; d++ {
			m += x[s * dim + d]
		}
		m /= f64(dim)
		mut v := 0.0
		for d := 0; d < dim; d++ {
			df := x[s * dim + d] - m
			v += df * df
		}
		inv := 1.0 / math.sqrt(v / f64(dim) + eps)
		for d := 0; d < dim; d++ {
			out[s * dim + d] = (x[s * dim + d] - m) * inv * f64(w[d]) + f64(b[d])
		}
	}
	return out
}

fn ref_matvec_f64(x []f64, w []f32, b []f32, rows int, in_d int, out_d int) []f64 {
	mut out := []f64{len: rows * out_d}
	for r := 0; r < rows; r++ {
		for o := 0; o < out_d; o++ {
			mut acc := if b.len == out_d { f64(b[o]) } else { 0.0 }
			for i := 0; i < in_d; i++ {
				acc += x[r * in_d + i] * f64(w[o * in_d + i])
			}
			out[r * out_d + o] = acc
		}
	}
	return out
}

fn ref_clip_forward_f64(cfg cpu_arch_te.ClipEncoderConfig, w cpu_arch_te.ClipTextWeights, ids []u32) ([]f64, []f64) {
	seq := ids.len
	h := cfg.hidden_size
	hd := cfg.head_dim
	inter := cfg.intermediate_size
	mut x := []f64{len: seq * h}
	for s, tid in ids {
		for d := 0; d < h; d++ {
			x[s * h + d] = f64(w.token_emb[int(tid) * h + d]) + f64(w.pos_emb[s * h + d])
		}
	}
	for l in w.layers {
		n1 := ref_clip_ln_f64(x, l.ln1_w, l.ln1_b, seq, h, f64(cfg.layer_norm_eps))
		q := ref_matvec_f64(n1, l.q_w, l.q_b, seq, h, h)
		k := ref_matvec_f64(n1, l.k_w, l.k_b, seq, h, h)
		v := ref_matvec_f64(n1, l.v_w, l.v_b, seq, h, h)
		mut ao := []f64{len: seq * h}
		for qi := 0; qi < seq; qi++ {
			for hi := 0; hi < cfg.num_heads; hi++ {
				mut sc := []f64{len: qi + 1}
				mut mx := -1e30
				for ki := 0; ki <= qi; ki++ {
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
				for ki := 0; ki <= qi; ki++ {
					sc[ki] = math.exp(sc[ki] - mx)
					sm += sc[ki]
				}
				for d := 0; d < hd; d++ {
					mut acc := 0.0
					for ki := 0; ki <= qi; ki++ {
						acc += (sc[ki] / sm) * v[ki * h + hi * hd + d]
					}
					ao[qi * h + hi * hd + d] = acc
				}
			}
		}
		o := ref_matvec_f64(ao, l.o_w, l.o_b, seq, h, h)
		for i := 0; i < x.len; i++ {
			x[i] += o[i]
		}
		n2 := ref_clip_ln_f64(x, l.ln2_w, l.ln2_b, seq, h, f64(cfg.layer_norm_eps))
		mut fc1 := ref_matvec_f64(n2, l.fc1_w, l.fc1_b, seq, h, inter)
		kk := math.sqrt(2.0 / math.pi)
		for i := 0; i < fc1.len; i++ {
			u := fc1[i]
			fc1[i] = if cfg.quick_gelu {
				u / (1.0 + math.exp(-1.702 * u))
			} else {
				0.5 * u * (1.0 + math.tanh(kk * (u + 0.044715 * u * u * u)))
			}
		}
		fc2 := ref_matvec_f64(fc1, l.fc2_w, l.fc2_b, seq, inter, h)
		for i := 0; i < x.len; i++ {
			x[i] += fc2[i]
		}
	}
	fh := ref_clip_ln_f64(x, w.final_ln_w, w.final_ln_b, seq, h, f64(cfg.layer_norm_eps))
	mut eos_pos := seq - 1
	for i, tid in ids {
		if tid == cfg.eos_token_id {
			eos_pos = i
			break
		}
	}
	psrc := fh[eos_pos * h..(eos_pos + 1) * h].clone()
	pooled := if cfg.has_projection {
		ref_matvec_f64(psrc, w.text_proj_w, []f32{}, 1, h, cfg.projection_dim)
	} else {
		psrc
	}
	return fh, pooled
}

fn ref_t5_rms_f64(x []f64, w []f32, seq int, dim int, eps f64) []f64 {
	mut out := []f64{len: seq * dim}
	for s := 0; s < seq; s++ {
		mut sq := 0.0
		for d := 0; d < dim; d++ {
			v := x[s * dim + d]
			sq += v * v
		}
		inv := 1.0 / math.sqrt(sq / f64(dim) + eps)
		for d := 0; d < dim; d++ {
			out[s * dim + d] = x[s * dim + d] * inv * f64(w[d])
		}
	}
	return out
}

fn ref_t5_forward_f64(cfg cpu_arch_te.T5EncoderConfig, w cpu_arch_te.T5TextWeights, ids []u32) []f64 {
	seq := ids.len
	h := cfg.hidden_size
	hd := cfg.head_dim
	inner := cfg.num_heads * hd
	inter := cfg.intermediate_size
	mut x := []f64{len: seq * h}
	for s, tid in ids {
		for d := 0; d < h; d++ {
			x[s * h + d] = f64(w.token_emb[int(tid) * h + d])
		}
	}
	for l in w.layers {
		n1 := ref_t5_rms_f64(x, l.ln1_w, seq, h, f64(cfg.rms_eps))
		q := ref_matvec_f64(n1, l.q_w, []f32{}, seq, h, inner)
		k := ref_matvec_f64(n1, l.k_w, []f32{}, seq, h, inner)
		v := ref_matvec_f64(n1, l.v_w, []f32{}, seq, h, inner)
		mut ao := []f64{len: seq * inner}
		for qi := 0; qi < seq; qi++ {
			for hi := 0; hi < cfg.num_heads; hi++ {
				mut sc := []f64{len: seq}
				mut mx := -1e30
				for ki := 0; ki < seq; ki++ {
					mut dot := 0.0
					for d := 0; d < hd; d++ {
						dot += q[qi * inner + hi * hd + d] * k[ki * inner + hi * hd + d]
					}
					half := cfg.rel_bias_num_buckets / 2
					mut rel := ki - qi
					mut bk := 0
					if rel > 0 {
						bk += half
					} else {
						rel = -rel
					}
					m_ex := half / 2
					if rel < m_ex {
						bk += rel
					} else {
						r := math.log(f64(rel) / f64(m_ex)) / math.log(f64(cfg.rel_bias_max_distance) / f64(m_ex))
						mut vl := m_ex + int(r * f64(half - m_ex))
						if vl >= half {
							vl = half - 1
						}
						bk += vl
					}
					sc[ki] = dot + f64(w.rel_bias[bk * cfg.num_heads + hi])
					if sc[ki] > mx {
						mx = sc[ki]
					}
				}
				mut sm := 0.0
				for ki := 0; ki < seq; ki++ {
					sc[ki] = math.exp(sc[ki] - mx)
					sm += sc[ki]
				}
				for d := 0; d < hd; d++ {
					mut acc := 0.0
					for ki := 0; ki < seq; ki++ {
						acc += (sc[ki] / sm) * v[ki * inner + hi * hd + d]
					}
					ao[qi * inner + hi * hd + d] = acc
				}
			}
		}
		o := ref_matvec_f64(ao, l.o_w, []f32{}, seq, inner, h)
		for i := 0; i < x.len; i++ {
			x[i] += o[i]
		}
		n2 := ref_t5_rms_f64(x, l.ln2_w, seq, h, f64(cfg.rms_eps))
		g0 := ref_matvec_f64(n2, l.wi_0_w, []f32{}, seq, h, inter)
		g1 := ref_matvec_f64(n2, l.wi_1_w, []f32{}, seq, h, inter)
		mut gg := []f64{len: g0.len}
		kk := math.sqrt(2.0 / math.pi)
		for i := 0; i < g0.len; i++ {
			u := g0[i]
			gg[i] = 0.5 * u * (1.0 + math.tanh(kk * (u + 0.044715 * u * u * u))) * g1[i]
		}
		wo := ref_matvec_f64(gg, l.wo_w, []f32{}, seq, inter, h)
		for i := 0; i < x.len; i++ {
			x[i] += wo[i]
		}
	}
	return ref_t5_rms_f64(x, w.final_ln_w, seq, h, f64(cfg.rms_eps))
}

fn test_clip_l_clip_g_t5_presets_and_fp64_parity() {
	cl := cpu_arch_te.clip_l_config()
	assert cl.hidden_size == 768 && cl.num_layers == 12 && cl.num_heads == 12
	assert cl.intermediate_size == 3072 && cl.max_position_embeddings == 77
	assert cl.vocab_size == 49408 && cl.quick_gelu && !cl.has_projection

	cg := cpu_arch_te.clip_g_config()
	assert cg.hidden_size == 1280 && cg.num_layers == 32 && cg.num_heads == 20
	assert cg.intermediate_size == 5120 && !cg.quick_gelu && cg.has_projection

	t5c := cpu_arch_te.t5_xxl_config()
	assert t5c.hidden_size == 4096 && t5c.num_layers == 24 && t5c.num_heads == 64
	assert t5c.head_dim == 64 && t5c.intermediate_size == 10240 && t5c.max_length == 512
	assert t5c.vocab_size == 32128 && math.abs(f64(t5c.rms_eps) - 1e-6) < 1e-12

	// Tiny CLIP-L FP64 parity
	cfg_l := cpu_arch_te.ClipEncoderConfig{
		variant:                 'clip_l'
		hidden_size:             8
		num_layers:              2
		num_heads:               2
		head_dim:                4
		intermediate_size:       16
		max_position_embeddings: 16
		vocab_size:              32
		layer_norm_eps:          f32(1e-5)
		quick_gelu:              true
		has_projection:          false
		projection_dim:          8
		bos_token_id:            u32(1)
		eos_token_id:            u32(2)
		pad_token_id:            u32(0)
	}
	wl := te_make_tiny_clip_weights(cfg_l, 1001)
	enc_l := cpu_arch_te.new_clip_encoder(&cfg_l, wl) or { panic(err) }
	ids_l := [u32(1), 5, 9, 2]
	out_l := enc_l.forward_ids(ids_l, unsafe { nil }) or { panic(err) }
	ref_lh, ref_lp := ref_clip_forward_f64(cfg_l, wl, ids_l)
	for i := 0; i < ref_lh.len; i++ {
		assert math.abs(f64(out_l.hidden_states[i]) - ref_lh[i]) < 1e-5
	}
	for i := 0; i < ref_lp.len; i++ {
		assert math.abs(f64(out_l.pooled_output[i]) - ref_lp[i]) < 1e-5
	}

	// Tiny CLIP-G (with projection + GELU_tanh) FP64 parity
	cfg_g := cpu_arch_te.ClipEncoderConfig{
		variant:                 'clip_g'
		hidden_size:             8
		num_layers:              2
		num_heads:               2
		head_dim:                4
		intermediate_size:       16
		max_position_embeddings: 16
		vocab_size:              32
		layer_norm_eps:          f32(1e-5)
		quick_gelu:              false
		has_projection:          true
		projection_dim:          6
		bos_token_id:            u32(1)
		eos_token_id:            u32(2)
		pad_token_id:            u32(0)
	}
	wg := te_make_tiny_clip_weights(cfg_g, 2002)
	enc_g := cpu_arch_te.new_clip_encoder(&cfg_g, wg) or { panic(err) }
	out_g := enc_g.forward_ids(ids_l, unsafe { nil }) or { panic(err) }
	ref_gh, ref_gp := ref_clip_forward_f64(cfg_g, wg, ids_l)
	assert out_g.pooled_dim == 6
	for i := 0; i < ref_gh.len; i++ {
		assert math.abs(f64(out_g.hidden_states[i]) - ref_gh[i]) < 1e-5
	}
	for i := 0; i < ref_gp.len; i++ {
		assert math.abs(f64(out_g.pooled_output[i]) - ref_gp[i]) < 1e-5
	}

	// Tiny T5-XXL (RMSNorm + RelBias + GEGLU) FP64 parity
	cfg_t5 := cpu_arch_te.T5EncoderConfig{
		variant:               't5_xxl'
		hidden_size:           8
		num_layers:            2
		num_heads:             2
		head_dim:              4
		intermediate_size:     16
		max_length:            16
		vocab_size:            32
		rms_eps:               f32(1e-6)
		rel_bias_num_buckets:  8
		rel_bias_max_distance: 16
		eos_token_id:          u32(1)
		pad_token_id:          u32(0)
	}
	wt5 := te_make_tiny_t5_weights(cfg_t5, 3003)
	enc_t5 := cpu_arch_te.new_t5_encoder(&cfg_t5, wt5) or { panic(err) }
	ids_t5 := [u32(4), 7, 11, 13, 1]
	out_t5 := enc_t5.forward_ids(ids_t5, unsafe { nil }) or { panic(err) }
	ref_t5 := ref_t5_forward_f64(cfg_t5, wt5, ids_t5)
	for i := 0; i < ref_t5.len; i++ {
		assert math.abs(f64(out_t5.hidden_states[i]) - ref_t5[i]) < 1e-5
	}
}

fn test_ti_splice_delta_zero_bleed_and_tokenizers() {
	cfg_l := cpu_arch_te.ClipEncoderConfig{
		variant:                 'clip_l'
		hidden_size:             4
		num_layers:              1
		num_heads:               2
		head_dim:                2
		intermediate_size:       8
		max_position_embeddings: 16
		vocab_size:              64
		layer_norm_eps:          f32(1e-5)
		quick_gelu:              true
		has_projection:          false
		projection_dim:          4
		bos_token_id:            u32(1)
		eos_token_id:            u32(2)
		pad_token_id:            u32(0)
	}
	mut enc_l := cpu_arch_te.new_clip_encoder(&cfg_l, te_make_tiny_clip_weights(cfg_l, 4004)) or { panic(err) }
	mut bpe_vocab := map[string]u32{}
	bpe_vocab['c'] = 5
	bpe_vocab['a'] = 6
	bpe_vocab['t'] = 7
	bpe_vocab[' '] = 8
	bpe_vocab['d'] = 9
	bpe_vocab['o'] = 10
	bpe_vocab['g'] = 11
	bpe := tokenizer.new_bpe_tokenizer(bpe_vocab, []string{}, map[string]u32{})
	enc_l.set_bpe_tokenizer(&bpe)

	base_clip_tok := enc_l.weights.token_emb.clone()
	plain_a := enc_l.encode_prompt('cat dog', unsafe { nil }) or { panic(err) }
	patch := core.PromptEmbeddingPatch{
		embedding_names: ['gem']
		cleaned_prompt:  'cat <gem> dog'
		hidden_dim:      4
		slices:          [
			core.EmbeddingPatchSlice{
				token_pos:  4
				trigger:    'gem'
				weight:     1.0
				vectors:    [f32(1.5), -0.8, 0.7, 1.2]
				num_tokens: 1
				hidden_dim: 4
			},
		]
	}
	with_ti := enc_l.encode_prompt('cat <gem> dog', &patch) or { panic(err) }
	assert with_ti.seq_len != plain_a.seq_len
	plain_b := enc_l.encode_prompt('cat dog', unsafe { nil }) or { panic(err) }
	assert plain_b.seq_len == plain_a.seq_len
	for i := 0; i < plain_a.hidden_states.len; i++ {
		assert plain_a.hidden_states[i] == plain_b.hidden_states[i]
	}
	assert enc_l.weights.token_emb == base_clip_tok

	// Direct apply_prompt_embedding_patch_f32 verification
	base_emb := [f32(1.0), 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
	spliced, slen := cpu_arch_te.apply_prompt_embedding_patch_f32(base_emb, 2, 4, &core.PromptEmbeddingPatch{
		hidden_dim: 4
		slices:     [core.EmbeddingPatchSlice{
			token_pos:  1
			trigger:    't'
			weight:     1.0
			vectors:    [
				f32(9.0),
				9.0,
				9.0,
				9.0,
			]
			num_tokens: 1
			hidden_dim: 4
		}]
	}) or { panic(err) }
	assert slen == 3
	assert spliced[4] == f32(9.0) && base_emb[4] == f32(5.0)

	// Unigram tokenizer integration for T5-XXL
	cfg_t5 := cpu_arch_te.T5EncoderConfig{
		variant:               't5_xxl'
		hidden_size:           4
		num_layers:            1
		num_heads:             2
		head_dim:              2
		intermediate_size:     8
		max_length:            16
		vocab_size:            32
		rms_eps:               f32(1e-6)
		rel_bias_num_buckets:  8
		rel_bias_max_distance: 16
		eos_token_id:          u32(1)
		pad_token_id:          u32(0)
	}
	mut enc_t5 := cpu_arch_te.new_t5_encoder(&cfg_t5, te_make_tiny_t5_weights(cfg_t5, 5005)) or { panic(err) }
	uni := tokenizer.new_unigram_tokenizer_from_pieces([
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '</s>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<s>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '\u2581cat', score: -1.0 },
		tokenizer.UnigramPiece{ token: '\u2581dog', score: -1.0 },
	])
	enc_t5.set_unigram_tokenizer(&uni)
	t5_plain := enc_t5.encode_prompt('cat dog', unsafe { nil }) or { panic(err) }
	t5_ti := enc_t5.encode_prompt('cat <gem> dog', &patch) or { panic(err) }
	assert t5_ti.seq_len > t5_plain.seq_len
	t5_plain2 := enc_t5.encode_prompt('cat dog', unsafe { nil }) or { panic(err) }
	assert t5_plain2.hidden_states == t5_plain.hidden_states
}

fn test_ti_dim_mismatch_and_nonfinite_rejected() {
	base := [f32(1.0), 2.0, 3.0, 4.0]
	bad_dim := core.PromptEmbeddingPatch{
		hidden_dim: 8
		slices:     [core.EmbeddingPatchSlice{
			token_pos:  0
			trigger:    'x'
			weight:     1.0
			vectors:    [
				f32(1.0),
				2.0,
				3.0,
				4.0,
				5.0,
				6.0,
				7.0,
				8.0,
			]
			num_tokens: 1
			hidden_dim: 8
		}]
	}
	mut dim_err := false
	cpu_arch_te.apply_prompt_embedding_patch_f32(base, 1, 4, &bad_dim) or { dim_err = true }
	assert dim_err

	nan_base := [f32(math.nan()), 2.0, 3.0, 4.0]
	mut nan_err := false
	cpu_arch_te.apply_prompt_embedding_patch_f32(nan_base, 1, 4, unsafe { nil }) or { nan_err = true }
	assert nan_err

	inf_patch := core.PromptEmbeddingPatch{
		hidden_dim: 4
		slices:     [core.EmbeddingPatchSlice{
			token_pos:  0
			trigger:    'x'
			weight:     1.0
			vectors:    [
				f32(math.inf(1)),
				0.0,
				0.0,
				0.0,
			]
			num_tokens: 1
			hidden_dim: 4
		}]
	}
	mut inf_err := false
	cpu_arch_te.apply_prompt_embedding_patch_f32(base, 1, 4, &inf_patch) or { inf_err = true }
	assert inf_err
}

fn test_clip_t5_exl3_defaults_and_layout() {
	assert cpu_arch_te.clip_l_config().weight_format == .exl3
	assert cpu_arch_te.clip_g_config().weight_format == .exl3
	assert cpu_arch_te.t5_xxl_config().weight_format == .exl3
	tmp := os.join_path(os.temp_dir(), 'esv_clip_t5_exl3_${os.getpid()}')
	os.rmdir_all(tmp) or {}
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	hdr := '{"encoder.block.0.layer.0.SelfAttention.q.trellis":{"dtype":"I16","shape":[8,16,64],"data_offsets":[0,16384]},"encoder.block.0.layer.0.SelfAttention.q.suh":{"dtype":"F16","shape":[128],"data_offsets":[16384,16640]},"encoder.block.0.layer.0.SelfAttention.q.svh":{"dtype":"F16","shape":[256],"data_offsets":[16640,17152]}}'
	hdr_bytes := hdr.bytes()
	mut st_buf := []u8{len: 8 + hdr_bytes.len + 18000}
	binary.little_endian_put_u64(mut st_buf[..8], u64(hdr_bytes.len))
	for i, b in hdr_bytes {
		st_buf[8 + i] = b
	}
	os.write_file_array(os.join_path(tmp, 'model.safetensors'), st_buf) or { panic(err) }
	layout := cpu_arch_te.load_clip_t5_exl3_layout(tmp) or { panic(err) }
	assert layout.layers.len == 1
	assert layout.layers[0].bits_per_weight == 4
	if _ := cpu_arch_te.load_clip_t5_exl3_layout(os.join_path(tmp, 'missing')) {
		assert false, 'missing clip/t5 te dir must fail'
	}
}

fn test_clip_layernorm_key_resolution() {
	cases := [
		['clip_l', '1', 'weight', 'clip_l.text_model.encoder.layers.0.layer_norm1.weight'],
		['clip_l', '1', 'bias', 'clip_l.text_model.encoder.layers.0.layer_norm1.bias'],
		['clip_g', '2', 'weight', 'clip_g.text_model.encoder.layers.0.layer_norm2.weight'],
		['clip_g', '2', 'bias', 'clip_g.text_model.encoder.layers.0.layer_norm2.bias'],
		['', '1', 'weight', 'text_model.encoder.layers.0.layer_norm1.weight'],
	]
	for c in cases {
		prefix := c[0]
		norm_idx := c[1].int()
		param := c[2]
		expected := c[3]
		keys := gct_clip_ln_keys(prefix, 0, norm_idx, param)
		assert keys.len > 0
		assert keys[0] == expected
		for k in keys {
			assert !k.contains('.encoder.layers.0.text_model.')
			assert !k.contains('.encoder.layers.0.encoder.layers.')
		}
		mut w := gpu_weights.GpuModelWeights{}
		w.dense_tensors[expected] = gpu_weights.GpuTensorBuf{
			name: expected
		}
		if prefix.len > 0 {
			fallback_key := 'text_model.encoder.layers.0.layer_norm${norm_idx}.${param}'
			w.dense_tensors[fallback_key] = gpu_weights.GpuTensorBuf{
				name: fallback_key
			}
		}
		found := gct_find_dense(&w, keys) or {
			assert false, 'failed to resolve ${expected}'
			return
		}
		assert found.name == expected
	}

	// Standalone encoder.layers.* key resolves for both prefixed and unprefixed lookups.
	standalone := 'encoder.layers.0.layer_norm1.weight'
	mut ws := gpu_weights.GpuModelWeights{}
	ws.dense_tensors[standalone] = gpu_weights.GpuTensorBuf{
		name: standalone
	}
	for pfx in ['clip_l', ''] {
		found := gct_find_dense(&ws, gct_clip_ln_keys(pfx, 0, 1, 'weight')) or {
			assert false, 'failed to resolve standalone ${standalone} for prefix=${pfx}'
			return
		}
		assert found.name == standalone
	}
}
