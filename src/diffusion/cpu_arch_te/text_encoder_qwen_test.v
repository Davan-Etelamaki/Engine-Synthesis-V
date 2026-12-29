// Scope: Qwen3-VL / Qwen2.5-VL text encoder presets, loader maps, 3D mRoPE parity, TI splice, and guards.
// Targets: preset validation, config.json parsing, FP64 oracle parity, TI zero bleed, vision interleaving, NaN reject.
// Invariants: base embed_tokens are immutable across requests and all non-finite/mismatched inputs fail default-DENY.
module cpu_arch_te

import encoding.binary
import math
import os
import tokenizer
import diffusion.core

fn tiny_qwen_text_cfg(preset QwenTextEncoderPreset) QwenTextEncoderConfig {
	return QwenTextEncoderConfig{
		preset:              preset
		num_hidden_layers:   2
		hidden_size:         16
		intermediate_size:   32
		num_attention_heads: 4
		num_key_value_heads: 2
		head_dim:            4
		vocab_size:          64
		rope_theta:          5000000.0
		rms_norm_eps:        1e-6
		mrope_section:       [1, 1, 0]!
		interleaved_mrope:   preset == .qwen3_vl_8b
		has_vision:          true
		vit:                 QwenVitConfig{
			depth:              1
			hidden_size:        8
			intermediate_size:  16
			num_heads:          2
			patch_size:         4
			spatial_merge_size: 2
			out_hidden_size:    16
			in_channels:        3
		}
		weight_format:       .bf16
	}
}

fn test_qwen_text_encoder_presets_and_config_parsing() {
	q3 := qwen_text_encoder_preset(.qwen3_vl_8b)
	q3.validate() or { panic(err) }
	assert q3.num_hidden_layers == 36
	assert q3.hidden_size == 4096
	assert q3.intermediate_size == 12288
	assert q3.num_attention_heads == 32
	assert q3.num_key_value_heads == 8
	assert q3.head_dim == 128
	assert q3.vocab_size == 151936
	assert q3.rope_theta == 5000000.0
	assert q3.rms_norm_eps == 1e-6
	assert q3.interleaved_mrope
	assert q3.mrope_section == [24, 20, 20]!
	assert q3.vit.depth == 27
	assert q3.vit.hidden_size == 1152
	assert q3.vit.intermediate_size == 4304
	assert q3.vit.num_heads == 16
	assert q3.vit.patch_size == 16
	assert q3.vit.spatial_merge_size == 2
	assert q3.vit.out_hidden_size == 4096
	assert q3.weight_format == .exl3

	q25 := qwen_text_encoder_preset(.qwen2_5_vl_7b)
	q25.validate() or { panic(err) }
	assert q25.num_hidden_layers == 28
	assert q25.hidden_size == 3584
	assert q25.intermediate_size == 18944
	assert q25.num_attention_heads == 28
	assert q25.num_key_value_heads == 4
	assert q25.weight_format == .exl3

	json_q3 := '{"model_type":"qwen3_vl","text_config":{"num_hidden_layers":36,"hidden_size":4096,"intermediate_size":12288,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"rope_theta":5000000,"rms_norm_eps":1e-6,"rope_scaling":{"mrope_interleaved":true,"mrope_section":[24,20,20]}},"vision_config":{"depth":27,"hidden_size":1152,"intermediate_size":4304,"num_heads":16,"patch_size":16,"spatial_merge_size":2,"out_hidden_size":4096}}'
	parsed_exl3 := parse_qwen_text_encoder_config_json(json_q3, .exl3) or { panic(err) }
	assert parsed_exl3.weight_format == .exl3
	assert parsed_exl3.preset == .qwen3_vl_8b
	tmap_exl3 := build_qwen_text_encoder_tensor_map(&parsed_exl3)
	assert tmap_exl3.layer_keys.len == 36
	assert tmap_exl3.layer_keys[0]['q_proj'].ends_with('.trellis')

	parsed_gguf := parse_qwen_text_encoder_config_json(json_q3, .gguf) or { panic(err) }
	tmap_gguf := build_qwen_text_encoder_tensor_map(&parsed_gguf)
	assert tmap_gguf.embed_tokens == 'token_embd.weight'
	assert tmap_gguf.layer_keys[0]['q_proj'] == 'blk.0.attn_q.weight'

	tmp_dir := os.join_path(os.temp_dir(), 'qwen_te_cfg_test_${os.getpid()}')
	os.mkdir_all(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}
	os.write_file(os.join_path(tmp_dir, 'config.json'), json_q3) or { panic(err) }
	loaded := load_qwen_text_encoder_config_local(tmp_dir, .fp8) or { panic(err) }
	assert loaded.weight_format == .fp8
	assert loaded.hidden_size == 4096
	mut missing_failed := false
	load_qwen_text_encoder_config_local(os.join_path(tmp_dir, 'missing'), .bf16) or {
		missing_failed = true
	}
	assert missing_failed
}

fn test_qwen_text_encoder_fp64_parity_and_vision_interleave() {
	cfg := tiny_qwen_text_cfg(.qwen3_vl_8b)
	w := teq_init_qwen_text_encoder_weights_deterministic(&cfg, u64(42)) or { panic(err) }
	te := new_qwen_text_encoder(&cfg, w) or { panic(err) }
	assert te.hidden_size() == 16

	tokens := [3, 7, 11, 15]
	positions := [
		QwenPos3D{ t: 0, h: 0, w: 0 },
		QwenPos3D{ t: 0, h: 1, w: 2 },
		QwenPos3D{ t: 1, h: 1, w: 3 },
		QwenPos3D{ t: 2, h: 0, w: 4 },
	]
	vis := core.philox_randn_f32(u64(99), 2 * cfg.hidden_size)
	out_f32, seq_f32 := te.encode_tokens_f32(tokens, positions, none, vis, 1) or { panic(err) }
	out_f64, seq_f64 := te.encode_tokens_fp64_ref(tokens, positions, none, vis, 1) or { panic(err) }
	assert seq_f32 == 6
	assert seq_f64 == 6
	assert out_f32.len == out_f64.len
	mut max_err := 0.0
	for i := 0; i < out_f32.len; i++ {
		d := math.abs(f64(out_f32[i]) - out_f64[i])
		if d > max_err {
			max_err = d
		}
	}
	assert max_err < 1e-4

	// Also verify Qwen2.5-VL contiguous mRoPE parity.
	cfg25 := tiny_qwen_text_cfg(.qwen2_5_vl_7b)
	w25 := teq_init_qwen_text_encoder_weights_deterministic(&cfg25, u64(77)) or { panic(err) }
	te25 := new_qwen_text_encoder(&cfg25, w25) or { panic(err) }
	o25_32, _ := te25.encode_tokens_f32(tokens, positions, none, []f32{}, 0) or { panic(err) }
	o25_64, _ := te25.encode_tokens_fp64_ref(tokens, positions, none, []f32{}, 0) or { panic(err) }
	for i := 0; i < o25_32.len; i++ {
		assert math.abs(f64(o25_32[i]) - o25_64[i]) < 1e-4
	}
}

fn test_qwen_text_encoder_ti_splice_zero_bleed_and_guards() {
	cfg := tiny_qwen_text_cfg(.qwen3_vl_8b)
	w := teq_init_qwen_text_encoder_weights_deterministic(&cfg, u64(123)) or { panic(err) }
	embed_snapshot := w.embed_tokens.clone()
	te := new_qwen_text_encoder(&cfg, w) or { panic(err) }

	tokens := [1, 2, 3]
	base_out, base_len := te.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	patch := core.PromptEmbeddingPatch{
		embedding_names: ['style_tok']
		cleaned_prompt:  'a style_tok cat'
		hidden_dim:      16
		slices:          [
			core.EmbeddingPatchSlice{
				token_pos:  1
				trigger:    'style_tok'
				weight:     1.0
				vectors:    []f32{len: 16, init: f32(2.5)}
				num_tokens: 1
				hidden_dim: 16
			},
		]
	}
	ti_out, ti_len := te.encode_tokens_f32(tokens, []QwenPos3D{}, patch, []f32{}, 0) or {
		panic(err)
	}
	assert ti_len == base_len + 1
	assert ti_out.len != base_out.len
	// Verify base weights unchanged and subsequent request has zero cross-request bleed.
	assert te.weights.embed_tokens == embed_snapshot
	after_out, after_len := te.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	assert after_len == base_len
	assert after_out == base_out

	// Dimension mismatch default-DENY.
	bad_patch := core.PromptEmbeddingPatch{
		hidden_dim: 8
		slices:     [
			core.EmbeddingPatchSlice{
				token_pos:  0
				trigger:    'bad'
				weight:     1.0
				vectors:    []f32{len: 8, init: f32(1.0)}
				num_tokens: 1
				hidden_dim: 8
			},
		]
	}
	mut dim_err := false
	te.encode_tokens_f32(tokens, []QwenPos3D{}, bad_patch, []f32{}, 0) or { dim_err = true }
	assert dim_err

	// NaN rejection at constructor boundary.
	mut nan_w := teq_init_qwen_text_encoder_weights_deterministic(&cfg, u64(5)) or { panic(err) }
	mut bad_embed := nan_w.embed_tokens.clone()
	bad_embed[0] = f32(math.nan())
	nan_w2 := QwenTextEncoderWeights{
		embed_tokens: bad_embed
		final_norm:   nan_w.final_norm
		layers:       nan_w.layers
	}
	mut nan_err := false
	new_qwen_text_encoder(&cfg, nan_w2) or { nan_err = true }
	assert nan_err

	// Fail-closed: nil tokenizer must be rejected on all string-prompt entrypoints.
	mut nil_tok_err := false
	te.encode_prompt('hello world', '', []core.EmbeddingUnit{}) or { nil_tok_err = true }
	assert nil_tok_err, 'encode_prompt must fail closed without a BpeTokenizer'
	mut nil_w_err := false
	te.encode_weighted_prompt('(hello:1.5) world', '', []core.EmbeddingUnit{}, true) or {
		nil_w_err = true
	}
	assert nil_w_err, 'encode_weighted_prompt must fail closed without a BpeTokenizer'
	reg := core.new_embedding_registry()
	mut nil_reg_err := false
	te.encode_prompt_with_registry('hello world', '', &reg, []core.EmbeddingUnit{}) or {
		nil_reg_err = true
	}
	assert nil_reg_err, 'encode_prompt_with_registry must fail closed without a BpeTokenizer'

	// Real minimal BpeTokenizer attached: encode_prompt, weighted parity, and registry path.
	mut vocab := map[string]u32{}
	vocab['hello'] = u32(4)
	vocab['world'] = u32(5)
	vocab[' '] = u32(6)
	vocab['h'] = u32(7)
	vocab['e'] = u32(8)
	vocab['l'] = u32(9)
	vocab['o'] = u32(10)
	vocab['w'] = u32(11)
	vocab['r'] = u32(12)
	vocab['d'] = u32(13)
	mut tok := tokenizer.new_bpe_tokenizer(vocab, []string{}, map[string]u32{})
	mut te_tok := QwenTextEncoder{
		cfg:     te.cfg
		weights: te.weights
		bpe:     &tok
	}
	cond, uncond, clen := te_tok.encode_prompt('hello world', '', []core.EmbeddingUnit{}) or {
		panic(err)
	}
	assert clen > 0
	assert cond.len == clen * 16
	assert uncond.len == 16
	cond_w, uncond_w, clen_w := te_tok.encode_weighted_prompt('hello world', '', []core.EmbeddingUnit{},
		true) or { panic(err) }
	assert clen_w == clen && cond_w == cond && uncond_w == uncond
	cond_emph, _, clen_emph := te_tok.encode_weighted_prompt('(hello:1.8) world', '',
		[]core.EmbeddingUnit{}, true) or { panic(err) }
	assert clen_emph == clen && cond_emph != cond
	cond2, uncond2, clen2 := te_tok.encode_prompt_with_registry('hello world', '', &reg,
		[]core.EmbeddingUnit{}) or { panic(err) }
	assert clen2 == clen
	assert cond2 == cond
	assert uncond2 == uncond

	// Out-of-vocab token ID from attached tokenizer must fail closed.
	mut oov_vocab := map[string]u32{}
	oov_vocab['x'] = u32(cfg.vocab_size + 5)
	mut oov_tok := tokenizer.new_bpe_tokenizer(oov_vocab, []string{}, map[string]u32{})
	te_oov := QwenTextEncoder{
		cfg:     te.cfg
		weights: te.weights
		bpe:     &oov_tok
	}
	mut oov_err := false
	te_oov.encode_prompt('x', '', []core.EmbeddingUnit{}) or { oov_err = true }
	assert oov_err, 'out-of-vocab token ID must fail closed'

	// Verify EXL3 sharded text encoder layout discovery + default-DENY on missing dir.
	te_dir := os.join_path(os.temp_dir(), 'esv_qwen_te_exl3_${os.getpid()}')
	os.rmdir_all(te_dir) or {}
	os.mkdir_all(te_dir) or { panic(err) }
	defer {
		os.rmdir_all(te_dir) or {}
	}
	te_hdr := '{"model.language_model.layers.0.self_attn.q_proj.trellis":{"dtype":"I16","shape":[8,16,64],"data_offsets":[0,16384]},"model.language_model.layers.0.self_attn.q_proj.suh":{"dtype":"F16","shape":[128],"data_offsets":[16384,16640]},"model.language_model.layers.0.self_attn.q_proj.svh":{"dtype":"F16","shape":[256],"data_offsets":[16640,17152]}}'
	hdr_bytes := te_hdr.bytes()
	mut st_buf := []u8{len: 8 + hdr_bytes.len + 18000}
	binary.little_endian_put_u64(mut st_buf[..8], u64(hdr_bytes.len))
	for i, b in hdr_bytes {
		st_buf[8 + i] = b
	}
	os.write_file_array(os.join_path(te_dir, 'model.safetensors'), st_buf) or { panic(err) }
	te_layout := load_qwen_text_encoder_exl3_layout(te_dir) or { panic(err) }
	assert te_layout.layers.len == 1
	assert te_layout.layers[0].bits_per_weight == 4
	if _ := load_qwen_text_encoder_exl3_layout(os.join_path(te_dir, 'missing')) {
		assert false, 'missing qwen te dir must fail'
	}
}

// teq_init_qwen_text_encoder_weights_deterministic creates deterministic, finite,
// properly scaled FP32 weights for tiny-scale CPU parity and integration testing.
fn teq_scaled_philox_vec(seed u64, count int, scale f32) []f32 {
	mut v := core.philox_randn_f32(seed, count)
	for i := 0; i < v.len; i++ {
		v[i] *= scale
	}
	return v
}

fn teq_init_qwen_text_encoder_weights_deterministic(cfg &QwenTextEncoderConfig, seed u64) !QwenTextEncoderWeights {
	cfg.validate()!
	h := cfg.hidden_size
	inter := cfg.intermediate_size
	kv_dim := cfg.num_key_value_heads * cfg.head_dim
	inv_h := f32(1.0 / math.sqrt(f64(h)))
	inv_i := f32(1.0 / math.sqrt(f64(inter)))
	embed := teq_scaled_philox_vec(seed ^ u64(0x1001), cfg.vocab_size * h, f32(0.5))
	mut final_norm := []f32{len: h, init: f32(1.0)}
	mut layers := []QwenEncoderLayerWeights{cap: cfg.num_hidden_layers}
	for l := 0; l < cfg.num_hidden_layers; l++ {
		base := seed ^ (u64(l + 1) * u64(0x9E3779B97F4A7C15))
		layers << QwenEncoderLayerWeights{
			input_norm: []f32{len: h, init: f32(1.0)}
			post_norm:  []f32{len: h, init: f32(1.0)}
			wq:         teq_scaled_philox_vec(base ^ u64(11), h * h, inv_h)
			wk:         teq_scaled_philox_vec(base ^ u64(17), kv_dim * h, inv_h)
			wv:         teq_scaled_philox_vec(base ^ u64(23), kv_dim * h, inv_h)
			wo:         teq_scaled_philox_vec(base ^ u64(29), h * h, inv_h)
			w_gate:     teq_scaled_philox_vec(base ^ u64(31), inter * h, inv_h)
			w_up:       teq_scaled_philox_vec(base ^ u64(37), inter * h, inv_h)
			w_down:     teq_scaled_philox_vec(base ^ u64(41), h * inter, inv_i)
		}
	}
	return QwenTextEncoderWeights{
		embed_tokens: embed
		final_norm:   final_norm
		layers:       layers
	}
}

// encode_tokens_fp64_ref is an independent pure FP64 naive reference oracle for
// differential parity verification against encode_tokens_f32.
fn (te &QwenTextEncoder) encode_tokens_fp64_ref(token_ids []int, positions []QwenPos3D, patch ?core.PromptEmbeddingPatch, vision_tokens []f32, vision_insert_pos int) !([]f64, int) {
	flat32, seq_pos := build_request_hidden_f32(te, token_ids, positions, patch, vision_tokens, vision_insert_pos)!
	seq_len := seq_pos.len
	h := te.cfg.hidden_size
	inter := te.cfg.intermediate_size
	n_q := te.cfg.num_attention_heads
	n_kv := te.cfg.num_key_value_heads
	hd := te.cfg.head_dim
	kv_dim := n_kv * hd
	gqa_group := n_q / n_kv
	scale := 1.0 / math.sqrt(f64(hd))
	half := hd / 2

	mut x := []f64{len: flat32.len}
	for i, v in flat32 {
		x[i] = f64(v)
	}

	for ly in te.weights.layers {
		mut n1 := []f64{len: seq_len * h}
		for r := 0; r < seq_len; r++ {
			off := r * h
			mut ss := 0.0
			for j := 0; j < h; j++ {
				ss += x[off + j] * x[off + j]
			}
			inv := 1.0 / math.sqrt(ss / f64(h) + te.cfg.rms_norm_eps)
			for j := 0; j < h; j++ {
				n1[off + j] = x[off + j] * inv * f64(ly.input_norm[j])
			}
		}
		mut q := []f64{len: seq_len * h}
		mut k := []f64{len: seq_len * kv_dim}
		mut v := []f64{len: seq_len * kv_dim}
		for r := 0; r < seq_len; r++ {
			for o := 0; o < h; o++ {
				mut aq := 0.0
				for j := 0; j < h; j++ {
					aq += n1[r * h + j] * f64(ly.wq[o * h + j])
				}
				q[r * h + o] = aq
			}
			for o := 0; o < kv_dim; o++ {
				mut ak := 0.0
				mut av := 0.0
				for j := 0; j < h; j++ {
					ak += n1[r * h + j] * f64(ly.wk[o * h + j])
					av += n1[r * h + j] * f64(ly.wv[o * h + j])
				}
				k[r * kv_dim + o] = ak
				v[r * kv_dim + o] = av
			}
		}
		for s, pos in seq_pos {
			for p := 0; p < half; p++ {
				axis := qwen_mrope_axis_for_pair(p, te.cfg.mrope_section, te.cfg.interleaved_mrope)
				angle := qwen_pos_coord(pos, axis) / math.pow(te.cfg.rope_theta, f64(2 * p) / f64(hd))
				cs := math.cos(angle)
				sn := math.sin(angle)
				for qh := 0; qh < n_q; qh++ {
					b := s * h + qh * hd
					a0 := q[b + p]
					a1 := q[b + p + half]
					q[b + p] = a0 * cs - a1 * sn
					q[b + p + half] = a0 * sn + a1 * cs
				}
				for kvh := 0; kvh < n_kv; kvh++ {
					b := s * kv_dim + kvh * hd
					a0 := k[b + p]
					a1 := k[b + p + half]
					k[b + p] = a0 * cs - a1 * sn
					k[b + p + half] = a0 * sn + a1 * cs
				}
			}
		}
		mut attn := []f64{len: seq_len * h}
		for qi := 0; qi < seq_len; qi++ {
			for qh := 0; qh < n_q; qh++ {
				kvh := qh / gqa_group
				mut sc := []f64{len: qi + 1}
				mut ms := -1e300
				for ki := 0; ki <= qi; ki++ {
					mut dot := 0.0
					for d := 0; d < hd; d++ {
						dot += q[qi * h + qh * hd + d] * k[ki * kv_dim + kvh * hd + d]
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
				for d := 0; d < hd; d++ {
					mut acc := 0.0
					for ki := 0; ki <= qi; ki++ {
						acc += (sc[ki] / den) * v[ki * kv_dim + kvh * hd + d]
					}
					attn[qi * h + qh * hd + d] = acc
				}
			}
		}
		for r := 0; r < seq_len; r++ {
			for o := 0; o < h; o++ {
				mut ao := 0.0
				for j := 0; j < h; j++ {
					ao += attn[r * h + j] * f64(ly.wo[o * h + j])
				}
				x[r * h + o] += ao
			}
		}
		mut n2 := []f64{len: seq_len * h}
		for r := 0; r < seq_len; r++ {
			off := r * h
			mut ss := 0.0
			for j := 0; j < h; j++ {
				ss += x[off + j] * x[off + j]
			}
			inv := 1.0 / math.sqrt(ss / f64(h) + te.cfg.rms_norm_eps)
			for j := 0; j < h; j++ {
				n2[off + j] = x[off + j] * inv * f64(ly.post_norm[j])
			}
		}
		mut act := []f64{len: seq_len * inter}
		for r := 0; r < seq_len; r++ {
			for o := 0; o < inter; o++ {
				mut ag := 0.0
				mut au := 0.0
				for j := 0; j < h; j++ {
					ag += n2[r * h + j] * f64(ly.w_gate[o * h + j])
					au += n2[r * h + j] * f64(ly.w_up[o * h + j])
				}
				act[r * inter + o] = qwen_silu_f64(ag) * au
			}
		}
		for r := 0; r < seq_len; r++ {
			for o := 0; o < h; o++ {
				mut ad := 0.0
				for j := 0; j < inter; j++ {
					ad += act[r * inter + j] * f64(ly.w_down[o * inter + j])
				}
				x[r * h + o] += ad
			}
		}
	}
	mut out := []f64{len: seq_len * h}
	if te.cfg.preset == .qwen3_vl_8b {
		out = x.clone()
	} else {
		for r := 0; r < seq_len; r++ {
			off := r * h
			mut ss := 0.0
			for j := 0; j < h; j++ {
				ss += x[off + j] * x[off + j]
			}
			inv := 1.0 / math.sqrt(ss / f64(h) + te.cfg.rms_norm_eps)
			for j := 0; j < h; j++ {
				out[off + j] = x[off + j] * inv * f64(te.weights.final_norm[j])
			}
		}
	}
	return out, seq_len
}

fn test_qwen3_vl_4b_preset_and_8layer_tap_concat() {
	q4 := qwen_text_encoder_preset(.qwen3_vl_4b)
	q4.validate() or { panic(err) }
	assert q4.num_hidden_layers == 36
	assert q4.hidden_size == 2560
	assert q4.intermediate_size == 9728
	assert q4.num_attention_heads == 32
	assert q4.num_key_value_heads == 8
	assert q4.head_dim == 128
	assert q4.tap_layers == [4, 8, 12, 16, 20, 24, 28, 32]
	assert q4.tap_layers.len * q4.hidden_size == 20480
	assert q4.vit.depth == 24 && q4.vit.hidden_size == 1024 && q4.vit.out_hidden_size == 2560

	json_q4 := '{"model_type":"qwen3_vl","text_config":{"num_hidden_layers":36,"hidden_size":2560,"intermediate_size":9728,"num_attention_heads":32,"num_key_value_heads":8,"head_dim":128,"vocab_size":151936,"rope_theta":5000000,"rms_norm_eps":1e-6,"rope_scaling":{"mrope_interleaved":true,"mrope_section":[24,20,20]}},"vision_config":{"depth":24,"hidden_size":1024,"intermediate_size":4096,"num_heads":16,"patch_size":16,"spatial_merge_size":2,"out_hidden_size":2560}}'
	parsed_q4 := parse_qwen_text_encoder_config_json(json_q4, .exl3) or { panic(err) }
	assert parsed_q4.preset == .qwen3_vl_4b
	assert parsed_q4.tap_layers == [4, 8, 12, 16, 20, 24, 28, 32]
	tmap_q4 := build_qwen_text_encoder_tensor_map(&parsed_q4)
	assert tmap_q4.embed_tokens == 'model.language_model.embed_tokens.weight'
	assert tmap_q4.vision_keys['patch_embed'] == 'model.visual.patch_embed.proj.weight'

	// Tiny decoupled-head_dim qwen3_vl_4b encoder: hidden=16, q_heads=4, head_dim=6 -> q_dim=24.
	cfg_tiny := QwenTextEncoderConfig{
		preset:              .qwen3_vl_4b
		num_hidden_layers:   4
		hidden_size:         16
		intermediate_size:   32
		num_attention_heads: 4
		num_key_value_heads: 2
		head_dim:            6
		vocab_size:          64
		rope_theta:          5000000.0
		rms_norm_eps:        1e-6
		mrope_section:       [1, 1, 1]!
		interleaved_mrope:   true
		has_vision:          false
		weight_format:       .bf16
		tap_layers:          [1, 2, 4]
	}
	cfg_tiny.validate() or { panic(err) }
	q_dim := cfg_tiny.num_attention_heads * cfg_tiny.head_dim
	kv_dim := cfg_tiny.num_key_value_heads * cfg_tiny.head_dim
	mut layers := []QwenEncoderLayerWeights{cap: cfg_tiny.num_hidden_layers}
	for li := 0; li < cfg_tiny.num_hidden_layers; li++ {
		seed := u64(700 + li * 31)
		layers << QwenEncoderLayerWeights{
			input_norm: []f32{len: cfg_tiny.hidden_size, init: f32(1.0)}
			post_norm:  []f32{len: cfg_tiny.hidden_size, init: f32(1.0)}
			wq:         core.philox_randn_f32(seed + 1, q_dim * cfg_tiny.hidden_size)
			wk:         core.philox_randn_f32(seed + 2, kv_dim * cfg_tiny.hidden_size)
			wv:         core.philox_randn_f32(seed + 3, kv_dim * cfg_tiny.hidden_size)
			wo:         core.philox_randn_f32(seed + 4, cfg_tiny.hidden_size * q_dim)
			w_gate:     core.philox_randn_f32(seed + 5, cfg_tiny.intermediate_size * cfg_tiny.hidden_size)
			w_up:       core.philox_randn_f32(seed + 6, cfg_tiny.intermediate_size * cfg_tiny.hidden_size)
			w_down:     core.philox_randn_f32(seed + 7, cfg_tiny.hidden_size * cfg_tiny.intermediate_size)
		}
	}
	w := QwenTextEncoderWeights{
		embed_tokens: core.philox_randn_f32(u64(500), cfg_tiny.vocab_size * cfg_tiny.hidden_size)
		final_norm:   []f32{len: cfg_tiny.hidden_size, init: f32(1.0)}
		layers:       layers
	}
	te := new_qwen_text_encoder(&cfg_tiny, w) or { panic(err) }
	tapped, seq_len, concat_dim := te.encode_tokens_tapped_f32([2, 5, 9], []QwenPos3D{}, none,
		[]f32{}, 0, [1, 2, 4])!
	assert seq_len == 3
	assert concat_dim == 3 * 16
	assert tapped.len == seq_len * concat_dim
	// Out-of-bounds tap layer rejected.
	mut bad_tap := false
	te.encode_tokens_tapped_f32([2, 5], []QwenPos3D{}, none, []f32{}, 0, [5]) or {
		bad_tap = true
	}
	assert bad_tap
}

fn test_qwen21_te_skips_final_norm_and_template() {
	// Verify Qwen-Image 2.1 (qwen3_vl_8b) skips final RMSNorm while Qwen-Image v1 (qwen2_5_vl_7b) applies it.
	tokens := [2, 5, 9]

	cfg21 := tiny_qwen_text_cfg(.qwen3_vl_8b)
	w21_a := teq_init_qwen_text_encoder_weights_deterministic(&cfg21, u64(401)) or { panic(err) }
	mut fn_scaled_21 := w21_a.final_norm.clone()
	for i := 0; i < fn_scaled_21.len; i++ {
		fn_scaled_21[i] *= f32(3.0)
	}
	w21_b := QwenTextEncoderWeights{
		embed_tokens: w21_a.embed_tokens
		final_norm:   fn_scaled_21
		layers:       w21_a.layers
	}
	te21_a := new_qwen_text_encoder(&cfg21, w21_a) or { panic(err) }
	te21_b := new_qwen_text_encoder(&cfg21, w21_b) or { panic(err) }
	out21_a, _ := te21_a.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	out21_b, _ := te21_b.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	assert out21_a == out21_b, 'qwen_image_21 must skip final RMSNorm'

	cfg1 := tiny_qwen_text_cfg(.qwen2_5_vl_7b)
	w1_a := teq_init_qwen_text_encoder_weights_deterministic(&cfg1, u64(401)) or { panic(err) }
	mut fn_scaled_1 := w1_a.final_norm.clone()
	for i := 0; i < fn_scaled_1.len; i++ {
		fn_scaled_1[i] *= f32(3.0)
	}
	w1_b := QwenTextEncoderWeights{
		embed_tokens: w1_a.embed_tokens
		final_norm:   fn_scaled_1
		layers:       w1_a.layers
	}
	te1_a := new_qwen_text_encoder(&cfg1, w1_a) or { panic(err) }
	te1_b := new_qwen_text_encoder(&cfg1, w1_b) or { panic(err) }
	out1_a, _ := te1_a.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	out1_b, _ := te1_b.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or {
		panic(err)
	}
	assert out1_a.len == out1_b.len
	for i := 0; i < out1_a.len; i++ {
		assert math.abs(f64(out1_b[i] - out1_a[i] * f32(3.0))) < 1e-4, 'qwen_image_v1 must apply final RMSNorm'
	}

	// Verify Qwen-Image 2.1 system prompt template drops only the system block and retains "<|im_start|>user\n".
	drop21, kept21, sfx21 := qwen_te_template_parts(true)
	assert drop21 == '<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n'
	assert kept21 == '<|im_start|>user\n'
	assert sfx21 == '<|im_end|>\n<|im_start|>assistant\n'

	drop1, kept1, sfx1 := qwen_te_template_parts(false)
	assert drop1.contains('Describe the image by detailing')
	assert drop1.ends_with('<|im_start|>user\n')
	assert kept1 == ''
	assert sfx1 == '<|im_end|>\n<|im_start|>assistant\n'
}

fn test_qwen_encode_weighted_tokens_parity_and_scaling() {
	cfg := tiny_qwen_text_cfg(.qwen2_5_vl_7b)
	w := teq_init_qwen_text_encoder_weights_deterministic(&cfg, u64(777)) or { panic(err) }
	te := new_qwen_text_encoder(&cfg, w) or { panic(err) }
	tokens := [1, 2, 3]
	base, base_len := te.encode_tokens_f32(tokens, []QwenPos3D{}, none, []f32{}, 0) or { panic(err) }
	unit, unit_len := te.encode_weighted_tokens_f32(tokens, [f32(1.0), 1.0, 1.0], false,
		[]QwenPos3D{}, none, []f32{}, 0) or { panic(err) }
	assert unit_len == base_len
	assert unit == base
	boost, boost_len := te.encode_weighted_tokens_f32(tokens, [f32(1.0), 1.8, 0.7], true,
		[]QwenPos3D{}, none, []f32{}, 0) or { panic(err) }
	assert boost_len == base_len && boost != base
}

fn test_cpu_arch_te_wave5_pub_fn_coverage() {
	// t2i_ip_adapter helpers.
	pooled, ph, pw := adapter_avgpool2d_f32([f32(1), 3, 5, 7], 1, 1, 2, 2, 2) or { panic(err) }
	assert ph == 1 && pw == 1 && math.abs(f64(pooled[0]) - 4.0) < 1e-6
	validate_spatial_hint_config(&SpatialHintConfig{}) or { panic(err) }
	if _ := validate_spatial_hint_config(&SpatialHintConfig{
		channels: []int{}
	}) {
		assert false, 'empty channels SpatialHintConfig must fail'
	}
	if _ := validate_visual_encoder_weights(&VisualEncoderWeights{}) {
		assert false, 'empty VisualEncoderWeights must fail'
	}

	// text_encoder_clip_t5 helpers.
	if _ := clip_validate_config(&ClipEncoderConfig{}) {
		assert false, 'empty ClipEncoderConfig must fail'
	}
	if _ := t5_validate_config(&T5EncoderConfig{}) {
		assert false, 'empty T5EncoderConfig must fail'
	}
	te_assert_all_finite([f32(1.0), -1.0], 'ok') or { panic(err) }
	if _ := te_assert_all_finite([f32(math.nan())], 'nan') {
		assert false, 'NaN must fail te_assert_all_finite'
	}
	assert te_relative_position_bucket(0, 32, 128) == 0
	assert te_relative_position_bucket(5, 32, 128) != te_relative_position_bucket(-5, 32, 128)
	base_emb := [f32(1), 1, 2, 2]
	spliced, out_len := te_splice_slices_at_positions(base_emb, 2, 2, []core.EmbeddingPatchSlice{}, []int{}) or { panic(err) }
	assert out_len == 2 && spliced == base_emb
	ids_sp, sl_sp, pos_sp := te_split_prompt_for_patch('hello', &core.PromptEmbeddingPatch{}, fn (s string) []u32 {
		return [u32(s.len)]
	}, 1, 2, true, true)
	assert ids_sp.len >= 3 && sl_sp.len == 0 && pos_sp.len == 0

	// text_encoder_qwen helpers.
	qids := qte_validate_and_cast_ids([u32(0), 3], 10) or { panic(err) }
	assert qids == [0, 3]
	if _ := qte_validate_and_cast_ids([u32(10)], 10) {
		assert false, 'out-of-range id must fail'
	}
	lin := qwen_linear_f32([f32(1), 2], [f32(3), 4], 1, 2, 1)
	assert lin.len == 1 && math.abs(f64(lin[0]) - 11.0) < 1e-6
	rn := qwen_rmsnorm_f32([f32(3), 4], [f32(1), 1], 1, 2, 1e-6)
	assert rn.len == 2 && rn[1] > rn[0]
}
