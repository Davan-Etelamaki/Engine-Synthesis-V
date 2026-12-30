// Scope: Nemochonk hybrid GPU integration covering MTP, snapshots, GDN milestones, DSA growth, and graphs.
// Targets: hybrid+MTP step, slot restore/commit, dynamic KV growth, image splice bypass, and sampled decode.
// Invariants: updated GPU pointer tables after realloc, clean milestone isolation, and graph telemetry parity.
module nemochonk

import config
import cuda
import loader.manifest
import math
import model.qwen4.infra

fn nc_test_f32_to_f16(v f32) u16 {
	bits := unsafe { *(&u32(&v)) }
	sign := u16((bits >> 16) & 0x8000)
	exp := int((bits >> 23) & 0xff) - 127 + 15
	mant := bits & 0x007fffff
	if exp <= 0 {
		return sign
	}
	if exp >= 31 {
		return sign | 0x7c00
	}
	return sign | u16(exp << 10) | u16(mant >> 13)
}

fn nc_test_upload_f16(vals []f32, mut allocs []voidptr) !voidptr {
	mut h := []u16{len: vals.len}
	for i, v in vals {
		h[i] = nc_test_f32_to_f16(v)
	}
	bytes := u64(h.len * 2)
	ptr := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(ptr, voidptr(h.data), bytes, 1) == 0
	allocs << ptr
	return ptr
}

fn nc_test_upload_f32(vals []f32, mut allocs []voidptr) !&f32 {
	bytes := u64(vals.len * 4)
	ptr := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(ptr, voidptr(vals.data), bytes, 1) == 0
	allocs << ptr
	return unsafe { &f32(ptr) }
}

fn nc_test_det_vec(n int, seed int, scale f32) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		x := math.sin(f64((i + 1) * (seed + 7)) * 0.37)
		out[i] = f32(x) * scale
	}
	return out
}

fn nc_test_ones(n int) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		out[i] = 1.0
	}
	return out
}

fn nc_test_cpu_rmsnorm(x []f32, w []f32, eps f32) []f32 {
	mut ss := f64(0.0)
	for v in x {
		ss += f64(v) * f64(v)
	}
	inv := f32(1.0 / math.sqrt(ss / f64(x.len) + f64(eps)))
	mut out := []f32{len: x.len}
	for i := 0; i < x.len; i++ {
		out[i] = x[i] * inv * w[i]
	}
	return out
}

fn nc_test_cpu_gemv(x []f32, w []f32, k int, n int) []f32 {
	mut out := []f32{len: n}
	for j := 0; j < n; j++ {
		mut acc := f64(0.0)
		for i := 0; i < k; i++ {
			acc += f64(x[i]) * f64(w[j * k + i])
		}
		out[j] = f32(acc)
	}
	return out
}

fn nc_test_cpu_clamped_sq_relu(x []f32, scale f32) []f32 {
	mut out := []f32{len: x.len}
	for i, v in x {
		r := if v > 0.0 { v } else { f32(0.0) }
		sq := r * r
		out[i] = scale * f32(math.tanh(f64(sq / scale)))
	}
	return out
}

fn nc_test_rel_l2(a []f32, b []f32) f64 {
	mut num := f64(0.0)
	mut den := f64(0.0)
	for i := 0; i < a.len; i++ {
		d := f64(a[i] - b[i])
		num += d * d
		den += f64(b[i]) * f64(b[i])
	}
	if den < 1e-12 {
		return math.sqrt(num)
	}
	return math.sqrt(num / den)
}

fn test_nemochonk_gpu_integration_hybrid_and_mtp() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	defer {
		for p in allocs {
			cuda.free_device(p)
		}
	}

	h := 32
	inter := 64
	moe_inter := 32
	latent_dim := 16
	vocab := 64
	num_res := 3
	n_exp := 4
	top_k := 2
	q_heads := 2
	kv_heads := 1
	hd := 16
	gdp_hv := 2
	gdp_dk := 128
	gdp_dv := 64
	n_hh := 3
	gdp_k := 4
	dsa_nh := 2
	dsa_hd := 16
	dsa_topk := 4
	rms_eps := f32(1e-5)
	clamp_scale := f32(25.0)

	// Hybrid pattern: M (GDP-3), - (Dense FFN), * (DSA NoPE + indexer), E (Latent Shortcut MoE)
	pattern := 'M-*E'
	specs, n_containers := manifest.parse_hybrid_layer_pattern(pattern, true)
	assert specs.len == 4
	assert n_containers == 3

	arch_reg := infra.new_default_arch_registry()
	nc_arch := arch_reg.resolve_by_hf_arch('nemochonk') or { panic(err) }

	mut cfg := manifest.ModelConfig{
		arch:                          'mistral5'
		model_type:                    'nemochonk'
		hidden_size:                   h
		intermediate_size:             inter
		moe_intermediate_size:         moe_inter
		shared_expert_intermediate_size: moe_inter
		num_experts:                   n_exp
		num_experts_per_tok:           top_k
		num_attention_heads:           q_heads
		num_key_value_heads:           kv_heads
		head_dim:                      hd
		vocab_size:                    vocab
		max_position_embeddings:       64
		rms_norm_eps:                  rms_eps
		nope:                          true
		squared_relu_tanh_clamp_scale: clamp_scale
		hybrid_layer_pattern:          pattern
		layer_specs:                   specs
		num_weight_layers:             n_containers
		dsa_topk:                      dsa_topk
		dsa_n_heads:                   dsa_nh
		dsa_head_dim:                  dsa_hd
		dsa_norm_eps:                  rms_eps
		moe_routed_scale:              1.0
		moe_expert_latent_dim:         latent_dim
		moe_expert_latent_rms_norm:    true
		moe_shortcut_moe_pos1:         true
		gdp_n_qk_heads:                gdp_hv
		gdp_n_v_heads:                 gdp_hv
		gdp_qk_head_dim:               gdp_dk
		gdp_v_head_dim:                gdp_dv
		gdp_conv_kernel_size:          gdp_k
		wide_residual_num_residuals:   num_res
		wide_residual_max_forget:      0.5
		mtp_depth:                     3
	}

	embed_h := nc_test_det_vec(vocab * h, 1, 0.25)
	out_h := nc_test_det_vec(vocab * h, 2, 0.2)
	ones_h := nc_test_ones(h)
	zeros_res := [f32(0.0), 0.0, 0.0]

	d_embed := nc_test_upload_f16(embed_h, mut allocs) or { panic(err) }
	d_final_norm := nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
	d_out := nc_test_upload_f16(out_h, mut allocs) or { panic(err) }
	d_ro_logit := nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }

	mut layers := []NemoChonkLayerWeights{cap: n_containers}
	// Container 0: M (GDP-3)
	layers << NemoChonkLayerWeights{
		container_idx:  0
		attn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		attention_norm: nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		gdp_wq:         infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * h, 10, 0.1), mut allocs) or { panic(err) } }
		gdp_wk:         infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * h, 11, 0.1), mut allocs) or { panic(err) } }
		gdp_wv:         infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dv * h, 12, 0.1), mut allocs) or { panic(err) } }
		gdp_wo_gate:    infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dv * h, 13, 0.1), mut allocs) or { panic(err) } }
		gdp_w_decay:    infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(gdp_hv * h, 14, 0.1), mut allocs) or { panic(err) } }
		gdp_w_beta:     infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(gdp_hv * h, 15, 0.1), mut allocs) or { panic(err) } }
		gdp_q_conv1d:   nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * gdp_k, 16, 0.1), mut allocs) or { panic(err) }
		gdp_k_conv1d:   nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * gdp_k, 17, 0.1), mut allocs) or { panic(err) }
		gdp_v_conv1d:   nc_test_upload_f16(nc_test_det_vec(gdp_hv * gdp_dv * gdp_k, 18, 0.1), mut allocs) or { panic(err) }
		gdp_a_log:      nc_test_upload_f32([f32(-1.0), -1.0], mut allocs) or { panic(err) }
		gdp_dt_bias:    nc_test_upload_f32([f32(0.1), 0.1], mut allocs) or { panic(err) }
		gdp_o_norm:     nc_test_upload_f16(nc_test_ones(gdp_dv), mut allocs) or { panic(err) }
		gdp_wo:         infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(h * gdp_hv * gdp_dv, 19, 0.1), mut allocs) or { panic(err) } }
	}

	// Container 1: - (Dense Squared-ReLU FFN)
	layers << NemoChonkLayerWeights{
		container_idx: 1
		ffn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		ffn_norm:      nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		dense_w1:      infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(inter * h, 20, 0.1), mut allocs) or { panic(err) } }
		dense_w2:      infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(h * inter, 21, 0.1), mut allocs) or { panic(err) } }
	}

	// Container 2: * (DSA NoPE + indexer) + E (Latent Shortcut MoE)
	mut exps := []NemoChonkExpertWeights{cap: n_exp}
	for e := 0; e < n_exp; e++ {
		exps << NemoChonkExpertWeights{
			w1: infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(moe_inter * latent_dim, 40 + e * 2, 0.1), mut allocs) or { panic(err) } }
			w2: infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(latent_dim * moe_inter, 41 + e * 2, 0.1), mut allocs) or { panic(err) } }
		}
	}
	layers << NemoChonkLayerWeights{
		container_idx:             2
		attn_conn:                 NemoChonkConnectionWeights{
			read_logit:      nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		ffn_conn:                  NemoChonkConnectionWeights{
			read_logit:      nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		attention_norm:            nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		ffn_norm:                  nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		dsa_wq:                    infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(q_heads * hd * h, 30, 0.1), mut allocs) or { panic(err) } }
		dsa_wk:                    infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(kv_heads * hd * h, 31, 0.1), mut allocs) or { panic(err) } }
		dsa_wv:                    infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(kv_heads * hd * h, 32, 0.1), mut allocs) or { panic(err) } }
		dsa_wo:                    infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(h * q_heads * hd, 33, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_q_input_norm:      nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		dsa_idx_wq_b:              infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(dsa_nh * dsa_hd * h, 34, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_wk:                infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(dsa_hd * h, 35, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_k_norm_w:          nc_test_upload_f16(nc_test_ones(dsa_hd), mut allocs) or { panic(err) }
		dsa_idx_k_norm_b:          nc_test_upload_f16([]f32{len: dsa_hd}, mut allocs) or { panic(err) }
		dsa_idx_weights_proj:      infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(dsa_nh * h, 36, 0.1), mut allocs) or { panic(err) } }
		shortcut_moe_reader_logit: nc_test_upload_f32(zeros_res, mut allocs) or { panic(err) }
		shortcut_moe_pre_norm:     nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		moe_gate:                  nc_test_upload_f16(nc_test_det_vec(n_exp * h, 37, 0.1), mut allocs) or { panic(err) }
		moe_router_biases:         nc_test_upload_f32([f32(0.0), 0.01, -0.01, 0.02], mut allocs) or { panic(err) }
		routed_expert_down_proj:   infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(latent_dim * h, 38, 0.1), mut allocs) or { panic(err) } }
		routed_expert_norm:        nc_test_upload_f16(nc_test_ones(latent_dim), mut allocs) or { panic(err) }
		routed_expert_up_proj:     infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(h * latent_dim, 39, 0.1), mut allocs) or { panic(err) } }
		experts:                   exps
		shared_w1:                 infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(moe_inter * h, 50, 0.1), mut allocs) or { panic(err) } }
		shared_w2:                 infra.LinearTensor{ w: nc_test_upload_f16(nc_test_det_vec(h * moe_inter, 51, 0.1), mut allocs) or { panic(err) } }
	}

	// MTP depth-3 weights
	mtp_lin_h := nc_test_det_vec(h * (2 * h), 60, 0.1)
	mtp_w1_h := nc_test_det_vec(inter * h, 61, 0.1)
	mtp_w2_h := nc_test_det_vec(h * inter, 62, 0.1)
	mtp := NemoChonkMtpWeights{
		active:     true
		mtp_norm_h: nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		mtp_norm_e: nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		mtp_linear: infra.LinearTensor{ w: nc_test_upload_f16(mtp_lin_h, mut allocs) or { panic(err) } }
		mtp_norm:   nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
		layer:      NemoChonkLayerWeights{
			ffn_norm: nc_test_upload_f16(ones_h, mut allocs) or { panic(err) }
			dense_w1: infra.LinearTensor{ w: nc_test_upload_f16(mtp_w1_h, mut allocs) or { panic(err) } }
			dense_w2: infra.LinearTensor{ w: nc_test_upload_f16(mtp_w2_h, mut allocs) or { panic(err) } }
		}
	}

	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{ cfg: cfg }
		cfg:         config.RuntimeConfig{}
		streams:     cuda.new_stream_pair()
		active_arch: nc_arch
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{
				loaded:                 true
				tok_embeddings:         d_embed
				final_norm:             d_final_norm
				output_lin:             infra.LinearTensor{ w: d_out, out_dim: vocab }
				wide_res_readout_logit: d_ro_logit
				layers:                 layers
				mtp:                    mtp
			}
		}
	}

	// 1. Prefill + decode step 1 & step 2 (finite non-NaN logits)
	res1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [i32(1), 5, 9]
		positions:     [i32(0), 1, 2]
		is_prefill:    true
		want_logprobs: true
	}) or { panic(err) }
	assert res1.candidate_logits.len == vocab
	for v in res1.candidate_logits {
		assert !math.is_nan(v) && !math.is_inf(v, 0), 'non-finite logit in prefill'
	}

	res2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [res1.next_tokens[0]]
		positions:     [i32(3)]
		want_logprobs: true
	}) or { panic(err) }
	assert res2.candidate_logits.len == vocab
	for v in res2.candidate_logits {
		assert !math.is_nan(v) && !math.is_inf(v, 0), 'non-finite logit in decode'
	}

	// 2. Deterministic multi-step decode check
	res1_rep := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [i32(1), 5, 9]
		positions:     [i32(0), 1, 2]
		is_prefill:    true
		want_logprobs: true
	}) or { panic(err) }
	res2_rep := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [res1_rep.next_tokens[0]]
		positions:     [i32(3)]
		want_logprobs: true
	}) or { panic(err) }
	assert res1_rep.next_tokens[0] == res1.next_tokens[0]
	assert res2_rep.next_tokens[0] == res2.next_tokens[0]
	assert nc_test_rel_l2(res2.candidate_logits, res2_rep.candidate_logits) < 1e-6

	// 3. MTP depth-3 rollout + CPU FP32 reference parity on MTP step 0
	mut h_prev_cpu := []u16{len: h}
	assert cuda.memcpy_sync(voidptr(h_prev_cpu.data), mdl.nc.scratch.last_hidden_f16, u64(h * 2), 2) == 0
	mut cur_tok := res2.next_tokens[0]
	for d := 0; d < 3; d++ {
		cur_hidden := if d == 0 { mdl.nc.scratch.last_hidden_f16 } else { mdl.nc.scratch.mtp_proj_buf }
		next_t := mdl.run_nemochonk_mtp_step(cur_hidden, cur_tok, 0, i32(d),
			mdl.streams.compute) or { panic(err) }
		assert next_t >= 0 && int(next_t) < vocab, 'MTP token out of range at depth ${d}: ${next_t}'
		if d == 0 {
			// CPU FP32 reference for MTP step 0 ([e, h] concat order)
			e_raw := embed_h[int(cur_tok) * h..(int(cur_tok) + 1) * h]
			e_norm := nc_test_cpu_rmsnorm(e_raw, ones_h, rms_eps)
			mut h_f32 := []f32{len: h}
			for i := 0; i < h; i++ {
				// Convert f16 bits back to f32 for exact input match
				b := h_prev_cpu[i]
				s := u32(b >> 15) << 31
				ex := int((b >> 10) & 0x1f)
				mn := u32(b & 0x3ff)
				mut fbits := u32(0)
				if ex > 0 && ex < 31 {
					fbits = s | u32(ex - 15 + 127) << 23 | (mn << 13)
				}
				h_f32[i] = unsafe { *(&f32(&fbits)) }
			}
			h_norm := nc_test_cpu_rmsnorm(h_f32, ones_h, rms_eps)
			mut cat := []f32{len: 2 * h}
			for i := 0; i < h; i++ {
				cat[i] = e_norm[i]
				cat[h + i] = h_norm[i]
			}
			proj := nc_test_cpu_gemv(cat, mtp_lin_h, 2 * h, h)
			fn_in := nc_test_cpu_rmsnorm(proj, ones_h, rms_eps)
			h1 := nc_test_cpu_gemv(fn_in, mtp_w1_h, h, inter)
			act := nc_test_cpu_clamped_sq_relu(h1, clamp_scale)
			h2 := nc_test_cpu_gemv(act, mtp_w2_h, inter, h)
			mut resid := []f32{len: h}
			for i := 0; i < h; i++ {
				resid[i] = proj[i] + h2[i]
			}
			out_norm := nc_test_cpu_rmsnorm(resid, ones_h, rms_eps)
			ref_logits := nc_test_cpu_gemv(out_norm, out_h, h, vocab)
			mut ref_best := i32(0)
			mut ref_best_v := ref_logits[0]
			for i := 1; i < ref_logits.len; i++ {
				if ref_logits[i] > ref_best_v {
					ref_best_v = ref_logits[i]
					ref_best = i32(i)
				}
			}
			assert next_t == ref_best, 'MTP GPU argmax (${next_t}) != CPU FP32 reference (${ref_best})'
		}
		cur_tok = next_t
	}
}

fn test_nemochonk_slot_snapshot_restore_and_commit_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	gdp_hv := 2
	gdp_dk := 4
	gdp_dv := 4
	n_hh := 2
	gdp_k := 4
	conv_q_n := gdp_hv * gdp_dk * gdp_k
	conv_k_n := gdp_hv * n_hh * gdp_dk * gdp_k
	conv_v_n := gdp_hv * n_hh * gdp_dv * gdp_k
	ssm_n := gdp_hv * gdp_dk * gdp_dv

	mut mdl := NemoChonkEngine{
		manifest: manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				gdp_n_v_heads:        gdp_hv
				gdp_qk_head_dim:      gdp_dk
				gdp_v_head_dim:       gdp_dv
				gdp_num_householder:  n_hh
				gdp_conv_kernel_size: gdp_k
			}
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams: cuda.new_stream_pair()
	}
	mdl.nc.weights.loaded = true
	mdl.nc.gdp.max_slots = 1
	mdl.nc.dsa.dsa_kv_lens = [7]

	cq_dev := cuda.malloc_device(u64(conv_q_n * 2)) or { panic(err) }
	ck_dev := cuda.malloc_device(u64(conv_k_n * 2)) or { panic(err) }
	cv_dev := cuda.malloc_device(u64(conv_v_n * 2)) or { panic(err) }
	ssm_dev := unsafe { &f32(cuda.malloc_device(u64(ssm_n * 4)) or { panic(err) }) }
	mdl.nc.gdp.gdp_conv_q = [[cq_dev]]
	mdl.nc.gdp.gdp_conv_k = [[ck_dev]]
	mdl.nc.gdp.gdp_conv_v = [[cv_dev]]
	mdl.nc.gdp.gdp_ssm_state = [[ssm_dev]]

	mut orig_q := []u16{len: conv_q_n, init: u16(0x3c00 + index)}
	mut orig_k := []u16{len: conv_k_n, init: u16(0x4000 + index)}
	mut orig_v := []u16{len: conv_v_n, init: u16(0x4200 + index)}
	mut orig_ssm := []f32{len: ssm_n, init: f32(index) * 0.25 + 1.5}

	assert cuda.memcpy_sync(cq_dev, voidptr(orig_q.data), u64(conv_q_n * 2), 1) == 0
	assert cuda.memcpy_sync(ck_dev, voidptr(orig_k.data), u64(conv_k_n * 2), 1) == 0
	assert cuda.memcpy_sync(cv_dev, voidptr(orig_v.data), u64(conv_v_n * 2), 1) == 0
	assert cuda.memcpy_sync(voidptr(ssm_dev), voidptr(orig_ssm.data), u64(ssm_n * 4), 1) == 0

	// 1. Snapshot slot 0
	mdl.snapshot_nemochonk_slot(0) or { panic(err) }
	assert mdl.nc.slots.stage_slot_valid[0]
	assert mdl.nc.slots.saved_dsa_kv_lens[0] == 7

	// 2. Poison live state (simulating speculative verify of 4 tokens)
	mut poison_q := []u16{len: conv_q_n, init: u16(0x7e00)}
	mut poison_k := []u16{len: conv_k_n, init: u16(0x7e00)}
	mut poison_v := []u16{len: conv_v_n, init: u16(0x7e00)}
	mut poison_ssm := []f32{len: ssm_n, init: f32(-999.0)}
	assert cuda.memcpy_sync(cq_dev, voidptr(poison_q.data), u64(conv_q_n * 2), 1) == 0
	assert cuda.memcpy_sync(ck_dev, voidptr(poison_k.data), u64(conv_k_n * 2), 1) == 0
	assert cuda.memcpy_sync(cv_dev, voidptr(poison_v.data), u64(conv_v_n * 2), 1) == 0
	assert cuda.memcpy_sync(voidptr(ssm_dev), voidptr(poison_ssm.data), u64(ssm_n * 4), 1) == 0
	mdl.nc.dsa.dsa_kv_lens[0] = 11

	// 3. Restore slot 0 and verify exact GDP/DSA restoration
	mdl.restore_nemochonk_slot(0) or { panic(err) }
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	assert mdl.nc.dsa.dsa_kv_lens[0] == 7

	mut got_q := []u16{len: conv_q_n}
	mut got_k := []u16{len: conv_k_n}
	mut got_v := []u16{len: conv_v_n}
	mut got_ssm := []f32{len: ssm_n}
	assert cuda.memcpy_sync(voidptr(got_q.data), cq_dev, u64(conv_q_n * 2), 2) == 0
	assert cuda.memcpy_sync(voidptr(got_k.data), ck_dev, u64(conv_k_n * 2), 2) == 0
	assert cuda.memcpy_sync(voidptr(got_v.data), cv_dev, u64(conv_v_n * 2), 2) == 0
	assert cuda.memcpy_sync(voidptr(got_ssm.data), voidptr(ssm_dev), u64(ssm_n * 4), 2) == 0
	assert got_q == orig_q
	assert got_k == orig_k
	assert got_v == orig_v
	assert got_ssm == orig_ssm

	// 4. Full-accept commit keeps live state and clears valid flag
	mdl.snapshot_nemochonk_slot(0) or { panic(err) }
	mdl.nc.dsa.dsa_kv_lens[0] = 11
	mdl.commit_nemochonk_verify_slot(0, 4, 7) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 11
	assert !mdl.nc.slots.stage_slot_valid[0]

	// 5. Partial-accept commit restores snapshot and sets dsa_kv_lens back to base_pos
	mdl.snapshot_nemochonk_slot(0) or { panic(err) }
	mdl.nc.dsa.dsa_kv_lens[0] = 15
	mdl.commit_nemochonk_verify_slot(0, 2, 11) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 11
	assert !mdl.nc.slots.stage_slot_valid[0]
}

fn test_nemochonk_gdn_milestone_isolation_and_realloc_gpu() {
	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				arch:                    'mistral5'
				model_type:              'nemochonk'
				max_position_embeddings: 1048576
			}
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: 1
			max_seq_len:    4096
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{ loaded: true }
			dsa:     NcDsaState{ dsa_kv_cap: 4096 }
			graphs:  NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
			}
		}
	}
	mdl.nc.graphs.decode_graph_captured[1] = true
	mdl.nc.graphs.verify_graph_captured[4] = true

	// 1. Unallocated .nemochonk returns 0 and fails closed on snapshot/restore
	gdn_b0 := mdl.nc_gdp_milestone_bytes()
	assert gdn_b0 == u64(0), 'unallocated nemochonk nc_gdp_milestone_bytes gdn=${gdn_b0} != 0'
	mut snap_failed := false
	mdl.snapshot_nc_slot_milestone(0, unsafe { nil }) or {
		snap_failed = true
	}
	assert snap_failed, 'snapshot_nc_slot_milestone must fail when GDP buffers are unallocated'
	mut rest_failed := false
	mdl.restore_nc_slot_milestone(0, unsafe { nil }, []i64{}, 0) or {
		rest_failed = true
	}
	assert rest_failed, 'restore_nc_slot_milestone must fail when GDP buffers are unallocated'
	// reallocate_kv_gdn_arenas assertions moved to src/model/qwen4/qwen4_arenas_realloc_test.v
	// (reallocate_kv_gdn_arenas lives on Qwen4ExpModel/Qwen4Arenas; importing qwen4 here would cycle).
}

fn test_nemochonk_dsa_slot_cap_dynamic_grow_preserves_kv_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	kv_heads := 2
	hd := 256
	dsa_hd := 128
	max_slots := 2
	max_cap := 65536
	prefix_rows := 128
	kv_row_elems := kv_heads * hd
	ik_row_elems := dsa_hd

	specs, n_containers := manifest.parse_hybrid_layer_pattern('*', true)
	assert n_containers == 1
	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{
			cfg: manifest.ModelConfig{
				arch:                    'mistral5'
				model_type:              'nemochonk'
				num_key_value_heads:     kv_heads
				head_dim:                hd
				dsa_head_dim:            dsa_hd
				max_position_embeddings: max_cap
				hybrid_layer_pattern:    '*'
				layer_specs:             specs
				num_weight_layers:       n_containers
			}
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{ loaded: true }
			gdp:     NcGdpState{ max_slots: max_slots }
			dsa:     NcDsaState{
				dsa_kv_cap:  max_cap
				dsa_kv_lens: [0, 0]
			}
		}
	}
	defer {
		for s in 0 .. mdl.nc.dsa.dsa_k_cache.len {
			for p in mdl.nc.dsa.dsa_k_cache[s] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
			for p in mdl.nc.dsa.dsa_v_cache[s] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
			for p in mdl.nc.dsa.dsa_idx_k_cache[s] {
				if p != unsafe { nil } {
					cuda.free_device(p)
				}
			}
		}
		for p in mdl.nc.dsa.d_dsa_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in mdl.nc.dsa.d_dsa_v_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
		for p in mdl.nc.dsa.d_dsa_idx_k_ptrs {
			if p != unsafe { nil } {
				cuda.free_device(voidptr(p))
			}
		}
	}

	// 1. Initial lazy allocation starts at 16384 (default-ON FP8 KV cache, 1 B/elem)
	mdl.ensure_nemochonk_dsa_slot_cap(0, 0) or { panic(err) }
	assert mdl.nc.dsa.dsa_use_fp8
	assert mdl.nc.dsa.dsa_slot_caps[0] == 16384, 'initial dsa_slot_caps[0]=${mdl.nc.dsa.dsa_slot_caps[0]} != 16384'
	old_cap := mdl.nc.dsa.dsa_slot_caps[0]
	old_k := mdl.nc.dsa.dsa_k_cache[0][0]
	old_v := mdl.nc.dsa.dsa_v_cache[0][0]
	old_ik := mdl.nc.dsa.dsa_idx_k_cache[0][0]
	assert old_k != unsafe { nil } && old_v != unsafe { nil } && old_ik != unsafe { nil }
	assert mdl.nc.dsa.dsa_k_scale[0][0] != unsafe { nil } && mdl.nc.dsa.dsa_v_scale[0][0] != unsafe { nil } && mdl.nc.dsa.dsa_idx_k_scale[0][0] != unsafe { nil }

	// 2. Write unique bit-exact prefix and FP8 NaN-poison (0x7f) the ENTIRE tail [prefix_rows..old_cap-1]
	mut orig_k := []u8{len: prefix_rows * kv_row_elems}
	mut orig_v := []u8{len: prefix_rows * kv_row_elems}
	mut orig_ik := []u8{len: prefix_rows * ik_row_elems}
	for i in 0 .. orig_k.len {
		orig_k[i] = u8(0x12 ^ ((i * 37) & 0x7e))
		orig_v[i] = u8(0x24 ^ ((i * 53) & 0x7e))
	}
	for i in 0 .. orig_ik.len {
		orig_ik[i] = u8(0x36 ^ ((i * 29) & 0x7e))
	}
	tail_rows := old_cap - prefix_rows
	mut tail_kv_poison := []u8{len: tail_rows * kv_row_elems, init: u8(0x7f)}
	mut tail_ik_poison := []u8{len: tail_rows * ik_row_elems, init: u8(0x7f)}
	kv_prefix_bytes := u64(orig_k.len)
	ik_prefix_bytes := u64(orig_ik.len)
	assert cuda.memcpy_sync(old_k, voidptr(orig_k.data), kv_prefix_bytes, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(old_v, voidptr(orig_v.data), kv_prefix_bytes, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(old_ik, voidptr(orig_ik.data), ik_prefix_bytes, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(unsafe { voidptr(u64(old_k) + kv_prefix_bytes) }, voidptr(tail_kv_poison.data),
		u64(tail_kv_poison.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(unsafe { voidptr(u64(old_v) + kv_prefix_bytes) }, voidptr(tail_kv_poison.data),
		u64(tail_kv_poison.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(unsafe { voidptr(u64(old_ik) + ik_prefix_bytes) }, voidptr(tail_ik_poison.data),
		u64(tail_ik_poison.len), cuda.cuda_memcpy_host_to_device) == 0
	mdl.nc.dsa.dsa_kv_lens[0] = prefix_rows

	// 3. Force dynamic grow 16384 -> 32768
	mdl.ensure_nemochonk_dsa_slot_cap(0, 20000) or { panic(err) }
	assert mdl.nc.dsa.dsa_slot_caps[0] == 32768, 'grown dsa_slot_caps[0]=${mdl.nc.dsa.dsa_slot_caps[0]} != 32768'
	new_k := mdl.nc.dsa.dsa_k_cache[0][0]
	new_v := mdl.nc.dsa.dsa_v_cache[0][0]
	new_ik := mdl.nc.dsa.dsa_idx_k_cache[0][0]
	assert new_k != unsafe { nil } && new_v != unsafe { nil } && new_ik != unsafe { nil }
	new_ks := mdl.nc.dsa.dsa_k_scale[0][0]
	new_vs := mdl.nc.dsa.dsa_v_scale[0][0]
	new_iks := mdl.nc.dsa.dsa_idx_k_scale[0][0]
	assert new_ks != unsafe { nil } && new_vs != unsafe { nil } && new_iks != unsafe { nil }

	// Verify GPU pointer tables (payload + FP8 scales) updated to the newly allocated buffers
	ptr_tbl_bytes := u64(max_slots) * u64(sizeof(voidptr))
	mut dev_tbl := []voidptr{len: max_slots, init: unsafe { nil }}
	for pair in [[voidptr(mdl.nc.dsa.d_dsa_k_ptrs[0]), new_k], [voidptr(mdl.nc.dsa.d_dsa_v_ptrs[0]), new_v],
		[voidptr(mdl.nc.dsa.d_dsa_idx_k_ptrs[0]), new_ik], [voidptr(mdl.nc.dsa.d_dsa_k_scale_ptrs[0]), new_ks],
		[voidptr(mdl.nc.dsa.d_dsa_v_scale_ptrs[0]), new_vs], [voidptr(mdl.nc.dsa.d_dsa_idx_k_scale_ptrs[0]), new_iks]] {
		assert cuda.memcpy_sync(voidptr(dev_tbl.data), pair[0], ptr_tbl_bytes, cuda.cuda_memcpy_device_to_host) == 0
		assert dev_tbl[0] == pair[1]
	}

	// 4. Verify prefix is BIT-EXACT after D2D copy
	mut got_k := []u8{len: orig_k.len}
	mut got_v := []u8{len: orig_v.len}
	mut got_ik := []u8{len: orig_ik.len}
	assert cuda.memcpy_sync(voidptr(got_k.data), new_k, kv_prefix_bytes, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_v.data), new_v, kv_prefix_bytes, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(got_ik.data), new_ik, ik_prefix_bytes, cuda.cuda_memcpy_device_to_host) == 0
	assert got_k == orig_k, 'dsa_k_cache prefix corrupted during 16384->32768 grow'
	assert got_v == orig_v, 'dsa_v_cache prefix corrupted during 16384->32768 grow'
	assert got_ik == orig_ik, 'dsa_idx_k_cache prefix corrupted during 16384->32768 grow'

	// 5. Verify tail rows are cleanly zeroed (poisoned 0x7f did not leak into grown buffer)
	mut check_row_kv := []u8{len: kv_row_elems}
	mut check_row_ik := []u8{len: ik_row_elems}
	for row_idx in [prefix_rows, 16383, 16384, 32767] {
		kv_off := u64(row_idx * kv_row_elems)
		ik_off := u64(row_idx * ik_row_elems)
		assert cuda.memcpy_sync(voidptr(check_row_kv.data), unsafe { voidptr(u64(new_k) + kv_off) },
			u64(kv_row_elems), cuda.cuda_memcpy_device_to_host) == 0
		for v in check_row_kv {
			assert v == 0, 'dsa_k_cache tail row ${row_idx} not zeroed: got 0x${v:x}'
		}
		assert cuda.memcpy_sync(voidptr(check_row_kv.data), unsafe { voidptr(u64(new_v) + kv_off) },
			u64(kv_row_elems), cuda.cuda_memcpy_device_to_host) == 0
		for v in check_row_kv {
			assert v == 0, 'dsa_v_cache tail row ${row_idx} not zeroed: got 0x${v:x}'
		}
		assert cuda.memcpy_sync(voidptr(check_row_ik.data), unsafe { voidptr(u64(new_ik) + ik_off) },
			u64(ik_row_elems), cuda.cuda_memcpy_device_to_host) == 0
		for v in check_row_ik {
			assert v == 0, 'dsa_idx_k_cache tail row ${row_idx} not zeroed: got 0x${v:x}'
		}
	}

	// 6. Over-capacity request returns explicit error
	mut over_cap_failed := false
	mdl.ensure_nemochonk_dsa_slot_cap(0, max_cap) or {
		assert err.msg().contains('exceeds dsa_kv_cap')
		over_cap_failed = true
	}
	assert over_cap_failed, 'ensure_nemochonk_dsa_slot_cap must reject needed_pos >= dsa_kv_cap'
}

fn nc_test_checked_upload_f16(vals []f32, mut allocs []voidptr) !voidptr {
	mut h := []u16{len: vals.len}
	for i, v in vals {
		h[i] = nc_test_f32_to_f16(v)
	}
	bytes := u64(h.len * 2)
	ptr := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(ptr, voidptr(h.data), bytes, cuda.cuda_memcpy_host_to_device) == 0
	allocs << ptr
	return ptr
}

fn nc_test_checked_upload_f32(vals []f32, mut allocs []voidptr) !&f32 {
	bytes := u64(vals.len * 4)
	ptr := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(ptr, voidptr(vals.data), bytes, cuda.cuda_memcpy_host_to_device) == 0
	allocs << ptr
	return unsafe { &f32(ptr) }
}

fn test_nemochonk_image_spans_splice_clamp_and_graph_bypass_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	defer {
		for p in allocs {
			cuda.free_device(p)
		}
	}

	h := 32
	inter := 64
	vocab := 64
	num_res := 3
	q_heads := 2
	kv_heads := 1
	hd := 16
	gdp_hv := 2
	gdp_dk := 128
	gdp_dv := 64
	n_hh := 3
	gdp_k := 4
	dsa_nh := 2
	dsa_hd := 16
	dsa_topk := 4
	rms_eps := f32(1e-5)
	clamp_scale := f32(25.0)

	// Pure M-* pattern (no MoE) so can_use_graph_moe == true for positive-control graph capture check
	pattern := 'M-*'
	specs, n_containers := manifest.parse_hybrid_layer_pattern(pattern, true)
	assert specs.len == 3 && n_containers == 3
	arch_reg := infra.new_default_arch_registry()
	nc_arch := arch_reg.resolve_by_hf_arch('nemochonk') or { panic(err) }

	cfg := manifest.ModelConfig{
		arch:                          'mistral5'
		model_type:                    'nemochonk'
		hidden_size:                   h
		intermediate_size:             inter
		num_attention_heads:           q_heads
		num_key_value_heads:           kv_heads
		head_dim:                      hd
		vocab_size:                    vocab
		max_position_embeddings:       64
		rms_norm_eps:                  rms_eps
		nope:                          true
		squared_relu_tanh_clamp_scale: clamp_scale
		hybrid_layer_pattern:          pattern
		layer_specs:                   specs
		num_weight_layers:             n_containers
		dsa_topk:                      dsa_topk
		dsa_n_heads:                   dsa_nh
		dsa_head_dim:                  dsa_hd
		dsa_norm_eps:                  rms_eps
		gdp_n_qk_heads:                gdp_hv
		gdp_n_v_heads:                 gdp_hv
		gdp_qk_head_dim:               gdp_dk
		gdp_v_head_dim:                gdp_dv
		gdp_conv_kernel_size:          gdp_k
		wide_residual_num_residuals:   num_res
		wide_residual_max_forget:      0.5
	}

	ones_h := nc_test_ones(h)
	zeros_res := [f32(0.0), 0.0, 0.0]
	d_embed := nc_test_checked_upload_f16(nc_test_det_vec(vocab * h, 1, 0.25), mut allocs) or { panic(err) }
	d_final_norm := nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
	d_out := nc_test_checked_upload_f16(nc_test_det_vec(vocab * h, 2, 0.2), mut allocs) or { panic(err) }
	d_ro_logit := nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }

	mut layers := []NemoChonkLayerWeights{cap: n_containers}
	layers << NemoChonkLayerWeights{
		container_idx:  0
		attn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		attention_norm: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		gdp_wq:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * h, 10, 0.1), mut allocs) or { panic(err) } }
		gdp_wk:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dk * h, 11, 0.1), mut allocs) or { panic(err) } }
		gdp_wv:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dv * h, 12, 0.1), mut allocs) or { panic(err) } }
		gdp_wo_gate:    infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * gdp_dv * h, 13, 0.1), mut allocs) or { panic(err) } }
		gdp_w_decay:    infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * h, 14, 0.1), mut allocs) or { panic(err) } }
		gdp_w_beta:     infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * h, 15, 0.1), mut allocs) or { panic(err) } }
		gdp_q_conv1d:   nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * gdp_k, 16, 0.1), mut allocs) or { panic(err) }
		gdp_k_conv1d:   nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dk * gdp_k, 17, 0.1), mut allocs) or { panic(err) }
		gdp_v_conv1d:   nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dv * gdp_k, 18, 0.1), mut allocs) or { panic(err) }
		gdp_a_log:      nc_test_checked_upload_f32([f32(-1.0), -1.0], mut allocs) or { panic(err) }
		gdp_dt_bias:    nc_test_checked_upload_f32([f32(0.1), 0.1], mut allocs) or { panic(err) }
		gdp_o_norm:     nc_test_checked_upload_f16(nc_test_ones(gdp_dv), mut allocs) or { panic(err) }
		gdp_wo:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * gdp_hv * gdp_dv, 19, 0.1), mut allocs) or { panic(err) } }
	}
	layers << NemoChonkLayerWeights{
		container_idx: 1
		ffn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		ffn_norm:      nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		dense_w1:      infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(inter * h, 20, 0.1), mut allocs) or { panic(err) } }
		dense_w2:      infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * inter, 21, 0.1), mut allocs) or { panic(err) } }
	}
	layers << NemoChonkLayerWeights{
		container_idx:        2
		attn_conn:            NemoChonkConnectionWeights{
			read_logit:      nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		attention_norm:       nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		dsa_wq:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(q_heads * hd * h, 30, 0.1), mut allocs) or { panic(err) } }
		dsa_wk:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(kv_heads * hd * h, 31, 0.1), mut allocs) or { panic(err) } }
		dsa_wv:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(kv_heads * hd * h, 32, 0.1), mut allocs) or { panic(err) } }
		dsa_wo:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * q_heads * hd, 33, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_q_input_norm: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		dsa_idx_wq_b:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(dsa_nh * dsa_hd * h, 34, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_wk:           infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(dsa_hd * h, 35, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_k_norm_w:     nc_test_checked_upload_f16(nc_test_ones(dsa_hd), mut allocs) or { panic(err) }
		dsa_idx_k_norm_b:     nc_test_checked_upload_f16([]f32{len: dsa_hd}, mut allocs) or { panic(err) }
		dsa_idx_weights_proj: infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(dsa_nh * h, 36, 0.1), mut allocs) or { panic(err) } }
	}

	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{ cfg: cfg }
		cfg:         config.RuntimeConfig{}
		streams:     cuda.new_stream_pair()
		active_arch: nc_arch
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{
				loaded:                 true
				tok_embeddings:         d_embed
				final_norm:             d_final_norm
				output_lin:             infra.LinearTensor{ w: d_out, out_dim: vocab }
				wide_res_readout_logit: d_ro_logit
				layers:                 layers
			}
			gdp:     NcGdpState{ max_slots: 1 }
			dsa:     NcDsaState{ dsa_kv_cap: 64 }
			graphs:  NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
			}
		}
	}

	mut img_a := []u16{len: 2 * h}
	mut img_b := []u16{len: 2 * h}
	for i in 0 .. 2 * h {
		img_a[i] = nc_test_f32_to_f16(f32(math.sin(f64(i + 1) * 0.41) * 0.9))
		img_b[i] = nc_test_f32_to_f16(f32(math.cos(f64(i + 1) * 0.67) * -0.9))
	}
	span_a := infra.ImageEmbedSpan{
		start_pos:  1
		num_tokens: 2
		embeds_f16: img_a
	}
	span_b := infra.ImageEmbedSpan{
		start_pos:  1
		num_tokens: 2
		embeds_f16: img_b
	}

	// 1. Synthetic out-of-range token IDs (>= vocab) clamped to 0 produce BIT-EXACT logits as explicit 0
	r_oob_a := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(1), u32(vocab + 99), u32(vocab + 100), u32(7)]
		positions:     [i32(0), 1, 2, 3]
		is_prefill:    true
		temperature:   0.7
		want_logprobs: true
		image_spans:   [span_a]
	}) or { panic(err) }
	r_zero_a := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(1), u32(0), u32(0), u32(7)]
		positions:     [i32(0), 1, 2, 3]
		is_prefill:    true
		temperature:   0.7
		want_logprobs: true
		image_spans:   [span_a]
	}) or { panic(err) }
	assert r_oob_a.candidate_logits.len == vocab
	for v in r_oob_a.candidate_logits {
		assert !math.is_nan(v) && !math.is_inf(v, 0), 'non-finite logit with image_span'
	}
	assert nc_test_rel_l2(r_oob_a.candidate_logits, r_zero_a.candidate_logits) == 0.0, 'OOB token IDs must clamp identically to 0'

	// 2. Splicing different image embeddings into m.nc.scratch.norm_buf MUST change logits meaningfully
	r_oob_b := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(1), u32(vocab + 99), u32(vocab + 100), u32(7)]
		positions:     [i32(0), 1, 2, 3]
		is_prefill:    true
		temperature:   0.7
		want_logprobs: true
		image_spans:   [span_b]
	}) or { panic(err) }
	r_no_img := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(1), u32(0), u32(0), u32(7)]
		positions:     [i32(0), 1, 2, 3]
		is_prefill:    true
		temperature:   0.7
		want_logprobs: true
	}) or { panic(err) }
	diff_ab := nc_test_rel_l2(r_oob_a.candidate_logits, r_oob_b.candidate_logits)
	diff_a_no := nc_test_rel_l2(r_oob_a.candidate_logits, r_no_img.candidate_logits)
	assert diff_ab > 1e-3, 'image_spans splicing had no effect between img_a and img_b: rel_l2=${diff_ab}'
	assert diff_a_no > 1e-3, 'image_spans splicing had no effect vs un-spliced text: rel_l2=${diff_a_no}'

	// 3. CUDA graph bypass when image_spans.len > 0 (all other graph conditions TRUE: stride=1, bsz=1, temp=0, kv_len>0)
	_ = mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), u32(5), u32(9)]
		positions:   [i32(0), 1, 2]
		is_prefill:  true
		temperature: 0.0
	}) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 3
	span_dec := infra.ImageEmbedSpan{
		start_pos:  3
		num_tokens: 1
		embeds_f16: img_a[..h].clone()
	}
	r_dec_img := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(vocab + 1234)]
		positions:      [i32(3)]
		temperature:    0.0
		use_cuda_graph: true
		image_spans:    [span_dec]
	}) or { panic(err) }
	assert r_dec_img.next_tokens.len == 1
	assert r_dec_img.next_tokens[0] >= 0 && int(r_dec_img.next_tokens[0]) < vocab
	assert !mdl.nc.graphs.decode_graph_captured[1], 'CUDA graph MUST be bypassed when image_spans.len > 0'
	assert mdl.nc.graphs.decode_graph.buckets.len == 0, 'decode_graph must not be initialized when bypassed by image_spans'

	// Positive control: next decode WITHOUT image_spans captures the graph
	r_dec_txt := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(r_dec_img.next_tokens[0])]
		positions:      [i32(4)]
		temperature:    0.0
		use_cuda_graph: true
	}) or { panic(err) }
	assert r_dec_txt.next_tokens.len == 1
	assert mdl.nc.graphs.decode_graph_captured[1], 'positive control failed: normal decode should capture CUDA graph'

	// 4. Short embeds_f16 returns explicit error
	mut short_failed := false
	mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), u32(vocab + 5)]
		positions:   [i32(0), 1]
		is_prefill:  true
		temperature: 0.7
		image_spans: [infra.ImageEmbedSpan{
			start_pos:  1
			num_tokens: 1
			embeds_f16: []u16{len: h - 1}
		}]
	}) or {
		assert err.msg().contains('embeds_f16 too short'), 'unexpected error: ${err.msg()}'
		short_failed = true
	}
	assert short_failed, 'short image span embeds_f16 must return explicit error'
}

fn test_nemochonk_graphed_sampled_decode_and_telemetry_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	defer {
		for p in allocs {
			cuda.free_device(p)
		}
	}

	h := 32
	inter := 64
	vocab := 64
	num_res := 3
	q_heads := 2
	kv_heads := 1
	hd := 16
	gdp_hv := 2
	gdp_dk := 128
	gdp_dv := 64
	n_hh := 3
	gdp_k := 4
	dsa_nh := 2
	dsa_hd := 16
	dsa_topk := 4
	rms_eps := f32(1e-5)
	clamp_scale := f32(25.0)

	pattern := 'M-*'
	specs, n_containers := manifest.parse_hybrid_layer_pattern(pattern, true)
	assert specs.len == 3 && n_containers == 3
	arch_reg := infra.new_default_arch_registry()
	nc_arch := arch_reg.resolve_by_hf_arch('nemochonk') or { panic(err) }

	cfg := manifest.ModelConfig{
		arch:                          'mistral5'
		model_type:                    'nemochonk'
		hidden_size:                   h
		intermediate_size:             inter
		num_attention_heads:           q_heads
		num_key_value_heads:           kv_heads
		head_dim:                      hd
		vocab_size:                    vocab
		max_position_embeddings:       64
		rms_norm_eps:                  rms_eps
		nope:                          true
		squared_relu_tanh_clamp_scale: clamp_scale
		hybrid_layer_pattern:          pattern
		layer_specs:                   specs
		num_weight_layers:             n_containers
		dsa_topk:                      dsa_topk
		dsa_n_heads:                   dsa_nh
		dsa_head_dim:                  dsa_hd
		dsa_norm_eps:                  rms_eps
		gdp_n_qk_heads:                gdp_hv
		gdp_n_v_heads:                 gdp_hv
		gdp_qk_head_dim:               gdp_dk
		gdp_v_head_dim:                gdp_dv
		gdp_conv_kernel_size:          gdp_k
		wide_residual_num_residuals:   num_res
		wide_residual_max_forget:      0.5
	}

	ones_h := nc_test_ones(h)
	zeros_res := [f32(0.0), 0.0, 0.0]
	d_embed := nc_test_checked_upload_f16(nc_test_det_vec(vocab * h, 3, 0.25), mut allocs) or {
		panic(err)
	}
	d_final_norm := nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
	// Keep output weights moderate so multiple tokens stay within top_k=16, top_p=0.9 at temp=0.8.
	d_out := nc_test_checked_upload_f16(nc_test_det_vec(vocab * h, 4, 0.12), mut allocs) or {
		panic(err)
	}
	d_ro_logit := nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }

	mut layers := []NemoChonkLayerWeights{cap: n_containers}
	layers << NemoChonkLayerWeights{
		container_idx:  0
		attn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		attention_norm: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		gdp_wq:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * h, 10, 0.1), mut allocs) or { panic(err) } }
		gdp_wk:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dk * h, 11, 0.1), mut allocs) or { panic(err) } }
		gdp_wv:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dv * h, 12, 0.1), mut allocs) or { panic(err) } }
		gdp_wo_gate:    infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * gdp_dv * h, 13, 0.1), mut allocs) or { panic(err) } }
		gdp_w_decay:    infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * h, 14, 0.1), mut allocs) or { panic(err) } }
		gdp_w_beta:     infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * h, 15, 0.1), mut allocs) or { panic(err) } }
		gdp_q_conv1d:   nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * gdp_dk * gdp_k, 16, 0.1), mut allocs) or { panic(err) }
		gdp_k_conv1d:   nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dk * gdp_k, 17, 0.1), mut allocs) or { panic(err) }
		gdp_v_conv1d:   nc_test_checked_upload_f16(nc_test_det_vec(gdp_hv * n_hh * gdp_dv * gdp_k, 18, 0.1), mut allocs) or { panic(err) }
		gdp_a_log:      nc_test_checked_upload_f32([f32(-1.0), -1.0], mut allocs) or { panic(err) }
		gdp_dt_bias:    nc_test_checked_upload_f32([f32(0.1), 0.1], mut allocs) or { panic(err) }
		gdp_o_norm:     nc_test_checked_upload_f16(nc_test_ones(gdp_dv), mut allocs) or { panic(err) }
		gdp_wo:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * gdp_hv * gdp_dv, 19, 0.1), mut allocs) or { panic(err) } }
	}
	layers << NemoChonkLayerWeights{
		container_idx: 1
		ffn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		ffn_norm:      nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		dense_w1:      infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(inter * h, 20, 0.1), mut allocs) or { panic(err) } }
		dense_w2:      infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * inter, 21, 0.1), mut allocs) or { panic(err) } }
	}
	layers << NemoChonkLayerWeights{
		container_idx:        2
		attn_conn:            NemoChonkConnectionWeights{
			read_logit:      nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			write_logit:     nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
			retention_logit: nc_test_checked_upload_f32(zeros_res, mut allocs) or { panic(err) }
		}
		attention_norm:       nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		dsa_wq:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(q_heads * hd * h, 30, 0.1), mut allocs) or { panic(err) } }
		dsa_wk:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(kv_heads * hd * h, 31, 0.1), mut allocs) or { panic(err) } }
		dsa_wv:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(kv_heads * hd * h, 32, 0.1), mut allocs) or { panic(err) } }
		dsa_wo:               infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * q_heads * hd, 33, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_q_input_norm: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		dsa_idx_wq_b:         infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(dsa_nh * dsa_hd * h, 34, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_wk:           infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(dsa_hd * h, 35, 0.1), mut allocs) or { panic(err) } }
		dsa_idx_k_norm_w:     nc_test_checked_upload_f16(nc_test_ones(dsa_hd), mut allocs) or { panic(err) }
		dsa_idx_k_norm_b:     nc_test_checked_upload_f16([]f32{len: dsa_hd}, mut allocs) or { panic(err) }
		dsa_idx_weights_proj: infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(dsa_nh * h, 36, 0.1), mut allocs) or { panic(err) } }
	}

	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{ cfg: cfg }
		cfg:         config.RuntimeConfig{}
		streams:     cuda.new_stream_pair()
		active_arch: nc_arch
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{
				loaded:                 true
				tok_embeddings:         d_embed
				final_norm:             d_final_norm
				output_lin:             infra.LinearTensor{ w: d_out, out_dim: vocab }
				wide_res_readout_logit: d_ro_logit
				layers:                 layers
			}
			gdp:     NcGdpState{ max_slots: 1 }
			dsa:     NcDsaState{ dsa_kv_cap: 64 }
			graphs:  NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
			}
		}
	}

	// 1. Greedy graphed decode: 1st call captures, 2nd call replays with graph_replayed == true.
	_ = mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), u32(5), u32(9)]
		positions:   [i32(0), 1, 2]
		is_prefill:  true
		temperature: 0.0
	}) or { panic(err) }
	r_g1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(9)]
		positions:      [i32(3)]
		temperature:    0.0
		use_cuda_graph: true
	}) or { panic(err) }
	assert mdl.nc.graphs.decode_graph_captured[1], 'greedy decode should capture CUDA graph'
	assert r_g1.next_tokens.len == 1 && r_g1.next_tokens[0] >= 0 && int(r_g1.next_tokens[0]) < vocab
	assert r_g1.candidate_logits.len == 0

	r_g2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(r_g1.next_tokens[0])]
		positions:      [i32(4)]
		temperature:    0.0
		use_cuda_graph: true
	}) or { panic(err) }
	assert r_g2.graph_replayed, '2nd greedy graphed decode must report graph_replayed == true'
	assert r_g2.next_tokens.len == 1 && r_g2.next_tokens[0] >= 0 && int(r_g2.next_tokens[0]) < vocab
	assert r_g2.candidate_logits.len == 0

	// 2. Sampled graphed decode (raw f16 top-k<=32 path): graph_replayed == true, no full-logits D2H.
	r_s1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(r_g2.next_tokens[0])]
		positions:      [i32(5)]
		temperature:    0.8
		top_k:          16
		top_p:          0.9
		rng_seed:       42
		use_cuda_graph: true
	}) or { panic(err) }
	assert r_s1.graph_replayed, 'sampled graphed decode (call 1) must report graph_replayed == true'
	assert r_s1.next_tokens.len == 1 && r_s1.next_tokens[0] >= 0 && int(r_s1.next_tokens[0]) < vocab
	assert r_s1.candidate_logits.len == 0

	r_s2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(r_s1.next_tokens[0])]
		positions:      [i32(6)]
		temperature:    0.8
		top_k:          16
		top_p:          0.9
		rng_seed:       42
		use_cuda_graph: true
	}) or { panic(err) }
	assert r_s2.graph_replayed, '2nd sampled graphed decode must report graph_replayed == true'
	assert r_s2.next_tokens.len == 1 && r_s2.next_tokens[0] >= 0 && int(r_s2.next_tokens[0]) < vocab
	assert r_s2.candidate_logits.len == 0

	// 3. Fallback FP32 sampler path (top_k == 0) also stays graphed and valid.
	r_sf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(r_s2.next_tokens[0])]
		positions:      [i32(7)]
		temperature:    0.8
		top_k:          0
		top_p:          0.9
		rng_seed:       77
		use_cuda_graph: true
	}) or { panic(err) }
	assert r_sf.graph_replayed, 'sampled graphed decode (FP32 fallback top_k=0) must report graph_replayed == true'
	assert r_sf.next_tokens.len == 1 && r_sf.next_tokens[0] >= 0 && int(r_sf.next_tokens[0]) < vocab

	// 4. Positive control: identical rng_seed is deterministic; distinct rng_seed values vary output.
	run_sampled_at_seed := fn (mut m NemoChonkEngine, seed u64) infra.ForwardResult {
		_ = m.run_nemochonk_forward(&infra.ForwardBatch{
			token_ids:   [u32(1), u32(5), u32(9)]
			positions:   [i32(0), 1, 2]
			is_prefill:  true
			temperature: 0.0
		}) or { panic(err) }
		return m.run_nemochonk_forward(&infra.ForwardBatch{
			token_ids:      [u32(9)]
			positions:      [i32(3)]
			temperature:    0.8
			top_k:          16
			top_p:          0.9
			rng_seed:       seed
			use_cuda_graph: true
		}) or { panic(err) }
	}
	det_a := run_sampled_at_seed(mut mdl, 12345)
	det_b := run_sampled_at_seed(mut mdl, 12345)
	assert det_a.graph_replayed && det_b.graph_replayed
	assert det_a.next_tokens[0] == det_b.next_tokens[0], 'same rng_seed must be deterministic: ${det_a.next_tokens[0]} vs ${det_b.next_tokens[0]}'

	mut distinct := map[i32]bool{}
	distinct[det_a.next_tokens[0]] = true
	for seed in [u64(1), 2, 7, 19, 42, 99, 1337, 99999, 314159, 2718281, 88888888, 123456789] {
		rs := run_sampled_at_seed(mut mdl, seed)
		assert rs.graph_replayed
		assert rs.next_tokens[0] >= 0 && int(rs.next_tokens[0]) < vocab
		distinct[rs.next_tokens[0]] = true
	}
	assert distinct.len >= 2, 'sampled decode must vary across distinct rng_seed values, got only ${distinct.keys()}'
}

fn nc_test_minimal_cfg(pattern string) manifest.ModelConfig {
	specs, _ := manifest.parse_hybrid_layer_pattern(pattern, true)
	return manifest.ModelConfig{
		hidden_size:                   32
		intermediate_size:             64
		vocab_size:                    64
		num_attention_heads:           2
		num_key_value_heads:           1
		head_dim:                      16
		dsa_n_heads:                   2
		dsa_head_dim:                  16
		dsa_topk:                      4
		gdp_n_v_heads:                 2
		gdp_qk_head_dim:               4
		gdp_v_head_dim:                4
		gdp_num_householder:           2
		gdp_conv_kernel_size:          4
		rms_norm_eps:                  1e-5
		squared_relu_tanh_clamp_scale: 25.0
		max_position_embeddings:       16
		wide_residual_num_residuals:   3
		mtp_depth:                     3
		layer_specs:                   specs
	}
}

fn test_nemochonk_slot_lifecycle_commit_resize_free_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{ cfg: nc_test_minimal_cfg('M*') }
		cfg:         config.RuntimeConfig{ max_seq_len: 16 }
		active_arch: infra.ArchFamilyDescriptor{ family: .nemochonk }
		streams:     cuda.new_stream_pair()
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{ loaded: true }
			gdp:     NcGdpState{ max_slots: 1 }
			dsa:     NcDsaState{ dsa_kv_cap: 16 }
			graphs:  NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
			}
		}
	}
	defer { mdl.free_nemochonk_resources() }
	mdl.ensure_nc_scratch(1) or { panic(err) }
	mdl.ensure_nemochonk_verify_slot(0) or { panic(err) }
	mdl.nc.slots.stage_slot_valid = [true]
	mdl.nc.slots.verify_slot_stride = [3]

	// commit_nemochonk_stage_slots ignores calls while unloaded and skips out-of-range ids.
	mdl.nc.weights.loaded = false
	mdl.commit_nemochonk_stage_slots([0])
	assert mdl.nc.slots.stage_slot_valid[0] && mdl.nc.slots.verify_slot_stride[0] == 3
	mdl.nc.weights.loaded = true
	mdl.commit_nemochonk_stage_slots([-1, 0, 99])
	assert !mdl.nc.slots.stage_slot_valid[0] && mdl.nc.slots.verify_slot_stride[0] == 0

	// resize_nemochonk_slots rejects invalid sizes and treats non-growing calls as no-ops.
	mut bad_resize := false
	mdl.resize_nemochonk_slots(0) or {
		assert err.msg().contains('invalid new_max_batch')
		bad_resize = true
	}
	assert bad_resize
	mdl.resize_nemochonk_slots(1) or { panic(err) }
	assert mdl.nc.gdp.max_slots == 1

	// Grow 1 -> 3 slots: invalidates graph maps and rebuilds GDP, DSA, and verify pointer tables.
	mdl.nc.graphs.decode_graph_captured[1] = true
	mdl.nc.graphs.verify_graph_captured[1] = true
	mdl.resize_nemochonk_slots(3) or { panic(err) }
	assert mdl.nc.gdp.max_slots == 3 && mdl.nc.gdp.gdp_ssm_state.len == 3
	assert mdl.nc.dsa.dsa_kv_lens.len == 3 && mdl.nc.dsa.dsa_slot_caps.len == 3
	assert mdl.nc.dsa.mtp_dsa_kv_lens.len == 3 && mdl.nc.slots.stage_slot_valid.len == 3
	assert mdl.nc.slots.verify_slot_stride.len == 3 && mdl.nc.slots.pending_mtp_h.len == 3
	assert mdl.nc.graphs.decode_graph_captured.len == 0 && mdl.nc.graphs.verify_graph_captured.len == 0
	assert mdl.nc.io.d_slot_ids != unsafe { nil } && mdl.nc.io.d_positions != unsafe { nil }
	assert mdl.nc.io.h_pinned_meta != unsafe { nil } && mdl.nc.io.h_pinned_out != unsafe { nil }
	assert mdl.nc.scratch.logits_f16_buf != unsafe { nil }

	ptr_bytes := u64(sizeof(voidptr))
	mut gdp_tbl := []voidptr{len: 3, init: unsafe { nil }}
	assert cuda.memcpy_sync(voidptr(gdp_tbl.data), voidptr(mdl.nc.gdp.d_gdp_ssm_ptrs[0]), u64(3) * ptr_bytes, 2) == 0
	for sid := 0; sid < 3; sid++ {
		assert mdl.nc.gdp.gdp_ssm_state[sid][0] != unsafe { nil }
		assert gdp_tbl[sid] == voidptr(mdl.nc.gdp.gdp_ssm_state[sid][0])
	}
	mut dsa_tbl := []voidptr{len: 3, init: unsafe { nil }}
	assert cuda.memcpy_sync(voidptr(dsa_tbl.data), voidptr(mdl.nc.dsa.d_dsa_k_ptrs[0]), u64(3) * ptr_bytes, 2) == 0
	assert dsa_tbl[0] != unsafe { nil } && dsa_tbl[0] == mdl.nc.dsa.dsa_k_cache[0][0]
	assert dsa_tbl[1] == unsafe { nil } && dsa_tbl[2] == unsafe { nil }
	mut v_tbl := []voidptr{len: 24, init: unsafe { nil }}
	assert cuda.memcpy_sync(voidptr(v_tbl.data), voidptr(mdl.nc.gdp.d_verify_gdp_ssm_ptrs[0]), u64(24) * ptr_bytes, 2) == 0
	for i := 0; i < 24; i++ {
		want := if i < 8 { voidptr(mdl.nc.slots.verify_gdp_ssm_state[0][i][0]) } else { unsafe { nil } }
		assert v_tbl[i] == want
	}

	// free_nemochonk_resources releases GPU/pinned buffers and clears runtime metadata.
	mdl.free_nemochonk_resources()
	assert !mdl.nc.weights.loaded && mdl.nc.gdp.max_slots == 0 && mdl.nc.dsa.dsa_kv_cap == 0 && mdl.nc.scratch.scratch_rows_cap == 0
	assert mdl.nc.gdp.gdp_ssm_state.len == 0 && mdl.nc.gdp.d_gdp_ssm_ptrs.len == 0 && mdl.nc.dsa.d_dsa_k_ptrs.len == 0
	assert mdl.nc.gdp.d_verify_gdp_ssm_ptrs.len == 0 && mdl.nc.dsa.dsa_kv_lens.len == 0
	assert mdl.nc.io.d_slot_ids == unsafe { nil } && mdl.nc.io.d_positions == unsafe { nil }
	assert mdl.nc.io.h_pinned_meta == unsafe { nil } && mdl.nc.io.h_pinned_out == unsafe { nil }
	assert mdl.nc.scratch.logits_f16_buf == unsafe { nil } && mdl.nc.scratch.last_hidden_f16 == unsafe { nil }
}

fn test_nemochonk_mtp_seed_and_draft_guards_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	defer { for p in allocs { cuda.free_device(p) } }

	h, inter, vocab := 32, 64, 64
	ones_h := nc_test_ones(h)
	d_embed := nc_test_checked_upload_f16(nc_test_det_vec(vocab * h, 5, 0.2), mut allocs) or { panic(err) }
	d_out := nc_test_checked_upload_f16(nc_test_det_vec(vocab * h, 6, 0.2), mut allocs) or { panic(err) }
	h_seed_dev := nc_test_checked_upload_f16(nc_test_det_vec(4 * h, 7, 0.2), mut allocs) or { panic(err) }
	mtp := NemoChonkMtpWeights{
		active:     true
		mtp_norm_h: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		mtp_norm_e: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		mtp_linear: infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * 2 * h, 8, 0.1), mut allocs) or { panic(err) } }
		mtp_norm:   nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
		layer:      NemoChonkLayerWeights{
			ffn_norm: nc_test_checked_upload_f16(ones_h, mut allocs) or { panic(err) }
			dense_w1: infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(inter * h, 9, 0.1), mut allocs) or { panic(err) } }
			dense_w2: infra.LinearTensor{ w: nc_test_checked_upload_f16(nc_test_det_vec(h * inter, 10, 0.1), mut allocs) or { panic(err) } }
		}
	}
	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{ cfg: nc_test_minimal_cfg('*') }
		cfg:         config.RuntimeConfig{ max_seq_len: 16, draft_mode: 'mtp' }
		active_arch: infra.ArchFamilyDescriptor{ family: .nemochonk }
		streams:     cuda.new_stream_pair()
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{
				loaded:         true
				tok_embeddings: d_embed
				output_lin:     infra.LinearTensor{ w: d_out, out_dim: vocab }
				mtp:            mtp
			}
			gdp:     NcGdpState{ max_slots: 1 }
			dsa:     NcDsaState{ dsa_kv_cap: 16 }
			graphs:  NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
			}
		}
	}
	defer { mdl.free_nemochonk_resources() }
	mdl.ensure_nc_scratch(4) or { panic(err) }
	toks := [u32(1), 5, 9, 2]

	// seed_nemochonk_mtp_kv: inactive and n<=0 are no-ops; bad slot and OOB ranges fail closed.
	mdl.nc.weights.mtp.active = false
	mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 0, 0, 2, mdl.streams.compute) or { panic(err) }
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 0
	mdl.nc.weights.mtp.active = true
	mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 0, 0, 0, mdl.streams.compute) or { panic(err) }
	for rng in [[-1, 2], [16, 2]] {
		mut oob := false
		mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 0, rng[0], rng[1], mdl.streams.compute) or {
			oob = err.msg().contains('exceeds dsa_kv_cap')
		}
		assert oob
	}
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 0
	mut seed_oob := false
	mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 1, 0, 2, mdl.streams.compute) or {
		assert err.msg().contains('out of range')
		seed_oob = true
	}
	assert seed_oob

	// seed_nemochonk_mtp_kv happy path, overflow rejection, and exact dsa_kv_cap boundary.
	mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 0, 0, 3, mdl.streams.compute) or { panic(err) }
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3 && mdl.nc.dsa.mtp_dsa_k_cache[0] != unsafe { nil }
	mut seed_ovr := false
	mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 0, 14, 4, mdl.streams.compute) or {
		seed_ovr = err.msg().contains('exceeds dsa_kv_cap')
	}
	assert seed_ovr && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3
	mdl.seed_nemochonk_mtp_kv(h_seed_dev, toks, 0, 14, 2, mdl.streams.compute) or { panic(err) }
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 16

	// propose_nemochonk_mtp_draft: out-of-range slot errors; num_drafts<=0 and desync return empty.
	mut draft_oob := false
	_ = mdl.propose_nemochonk_mtp_draft(u32(5), 2, -1) or {
		assert err.msg().contains('out of range')
		draft_oob = true
		[]u32{}
	}
	assert draft_oob
	assert (mdl.propose_nemochonk_mtp_draft(u32(5), 0, 0) or { panic(err) }).len == 0
	mdl.nc.dsa.dsa_kv_lens[0] = 0
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 0
	assert (mdl.propose_nemochonk_mtp_draft(u32(5), 2, 0) or { panic(err) }).len == 0
	mdl.nc.dsa.dsa_kv_lens[0] = 4
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 2
	assert (mdl.propose_nemochonk_mtp_draft(u32(5), 2, 0) or { panic(err) }).len == 0
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 4
	assert (mdl.propose_nemochonk_mtp_draft(u32(5), 2, 0) or { panic(err) }).len == 0

	// propose_nemochonk_mtp_draft happy path when base_pos == dsa_kv_lens[0] - 1.
	assert cuda.memcpy_sync(mdl.nc.scratch.last_hidden_f16, h_seed_dev, u64(h * 2), 3) == 0
	mdl.nc.dsa.dsa_kv_lens[0] = 4
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 3
	drafts := mdl.propose_nemochonk_mtp_draft(u32(5), 2, 0) or { panic(err) }
	assert drafts.len == 2
	for tok in drafts { assert int(tok) >= 0 && int(tok) < vocab }
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
}
