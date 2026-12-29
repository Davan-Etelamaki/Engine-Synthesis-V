// Scope: NemoChonk MTP KV lifecycle invariants, verify-commit hole guard, full-accept fast skip, bsz>1, vision, top_logprobs, and meta_cap >= nc_proj_keep_max_stride (64) bounds.
// Targets: run_nemochonk_forward, commit_nemochonk_verify_slot, propose_nemochonk_mtp_draft, restore_nemochonk_slot, ensure_nc_scratch, resize_nemochonk_slots.
// Invariants & Bounds: mtp_dsa_kv_lens[sid] == dsa_kv_lens[sid] - 1 across transitions (a)-(i); mtp_desync_skips == 0; full-accept fast skip bit-exact; descending top_logprobs; meta_cap >= 64 across max_slots < stride <= 64.
// Roofline: metadata H2D/D2H <= 3*max(max_slots,64)*4 B; pending MTP D2D = 2*H B per decode step; zero extra seed on steady-state MTP decode; full-accept skips 128 GDP + last_hidden D2D copies.
module nemochonk

import config
import cuda
import loader.manifest
import math
import model.qwen4.infra

fn nc_lc_f32_to_f16(v f32) u16 {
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

fn nc_lc_upload_f16(vals []f32, mut allocs []voidptr) !voidptr {
	mut h := []u16{len: vals.len}
	for i, v in vals {
		h[i] = nc_lc_f32_to_f16(v)
	}
	bytes := u64(h.len * 2)
	dev := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(dev, voidptr(h.data), bytes, cuda.cuda_memcpy_host_to_device) == 0
	allocs << dev
	return dev
}

fn nc_lc_upload_f32(vals []f32, mut allocs []voidptr) !&f32 {
	bytes := u64(vals.len * 4)
	dev := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(dev, voidptr(vals.data), bytes, cuda.cuda_memcpy_host_to_device) == 0
	allocs << dev
	return unsafe { &f32(dev) }
}

fn nc_lc_dense_lin(rows int, cols int, seed int, mut allocs []voidptr) !infra.LinearTensor {
	n := rows * cols
	mut vals := []f32{len: n}
	for i := 0; i < n; i++ {
		vals[i] = f32(math.sin(f64(i * 17 + seed * 31) * 0.13)) * 0.05
	}
	return infra.LinearTensor{
		w: nc_lc_upload_f16(vals, mut allocs)!
	}
}

fn nc_lc_build_model(max_slots int, mut allocs []voidptr) !NemoChonkEngine {
	return nc_lc_build_model_pos(max_slots, 64, mut allocs)
}

fn nc_lc_build_model_pos(max_slots int, max_pos int, mut allocs []voidptr) !NemoChonkEngine {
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

	pattern := 'M-*'
	specs, n_containers := manifest.parse_hybrid_layer_pattern(pattern, true)
	assert specs.len == 3
	assert n_containers == 3
	assert specs[0].container_idx == 0
	assert specs[1].container_idx == 1
	assert specs[2].container_idx == 2

	cfg := manifest.ModelConfig{
		arch:                          'mistral5'
		model_type:                    'nemochonk'
		hidden_size:                   h
		intermediate_size:             inter
		num_attention_heads:           q_heads
		num_key_value_heads:           kv_heads
		head_dim:                      hd
		vocab_size:                    vocab
		max_position_embeddings:       max_pos
		rms_norm_eps:                  rms_eps
		nope:                          true
		squared_relu_tanh_clamp_scale: 25.0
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
		gdp_num_householder:           n_hh
		gdp_conv_kernel_size:          gdp_k
		wide_residual_num_residuals:   num_res
		wide_residual_max_forget:      0.5
		mtp_depth:                     2
	}

	ones_h := []f32{len: h, init: 1.0}
	zeros_res := []f32{len: num_res, init: 0.0}
	zeros_hv := []f32{len: gdp_hv, init: 0.0}
	ones_dk := []f32{len: gdp_dk, init: 1.0}
	ones_dsa := []f32{len: dsa_hd, init: 1.0}
	zeros_dsa := []f32{len: dsa_hd, init: 0.0}

	mut layers := []NemoChonkLayerWeights{cap: n_containers}
	// Container 0: M (GDP-3)
	layers << NemoChonkLayerWeights{
		container_idx:  0
		attn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_lc_upload_f32(zeros_res, mut allocs)!
			write_logit:     nc_lc_upload_f32(zeros_res, mut allocs)!
			retention_logit: nc_lc_upload_f32(zeros_res, mut allocs)!
		}
		attention_norm: nc_lc_upload_f16(ones_h, mut allocs)!
		gdp_wq:         nc_lc_dense_lin(gdp_hv * gdp_dk, h, 1, mut allocs)!
		gdp_wk:         nc_lc_dense_lin(gdp_hv * n_hh * gdp_dk, h, 2, mut allocs)!
		gdp_wv:         nc_lc_dense_lin(gdp_hv * n_hh * gdp_dv, h, 3, mut allocs)!
		gdp_wo_gate:    nc_lc_dense_lin(gdp_hv * gdp_dv, h, 4, mut allocs)!
		gdp_w_decay:    nc_lc_dense_lin(gdp_hv, h, 5, mut allocs)!
		gdp_w_beta:     nc_lc_dense_lin(gdp_hv * n_hh, h, 6, mut allocs)!
		gdp_q_conv1d:   nc_lc_upload_f16([]f32{len: gdp_hv * gdp_dk * gdp_k, init: 0.1}, mut allocs)!
		gdp_k_conv1d:   nc_lc_upload_f16([]f32{len: gdp_hv * n_hh * gdp_dk * gdp_k, init: 0.1}, mut allocs)!
		gdp_v_conv1d:   nc_lc_upload_f16([]f32{len: gdp_hv * n_hh * gdp_dv * gdp_k, init: 0.1}, mut allocs)!
		gdp_a_log:      nc_lc_upload_f32(zeros_hv, mut allocs)!
		gdp_dt_bias:    nc_lc_upload_f32(zeros_hv, mut allocs)!
		gdp_o_norm:     nc_lc_upload_f16(ones_dk, mut allocs)!
		gdp_wo:         nc_lc_dense_lin(h, gdp_hv * gdp_dv, 7, mut allocs)!
	}
	// Container 1: - (Dense FFN)
	layers << NemoChonkLayerWeights{
		container_idx: 1
		ffn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_lc_upload_f32(zeros_res, mut allocs)!
			write_logit:     nc_lc_upload_f32(zeros_res, mut allocs)!
			retention_logit: nc_lc_upload_f32(zeros_res, mut allocs)!
		}
		ffn_norm:      nc_lc_upload_f16(ones_h, mut allocs)!
		dense_w1:      nc_lc_dense_lin(inter, h, 8, mut allocs)!
		dense_w2:      nc_lc_dense_lin(h, inter, 9, mut allocs)!
	}
	// Container 2: * (DSA NoPE + indexer)
	layers << NemoChonkLayerWeights{
		container_idx:        2
		attn_conn:            NemoChonkConnectionWeights{
			read_logit:      nc_lc_upload_f32(zeros_res, mut allocs)!
			write_logit:     nc_lc_upload_f32(zeros_res, mut allocs)!
			retention_logit: nc_lc_upload_f32(zeros_res, mut allocs)!
		}
		attention_norm:       nc_lc_upload_f16(ones_h, mut allocs)!
		dsa_wq:               nc_lc_dense_lin(q_heads * hd, h, 10, mut allocs)!
		dsa_wk:               nc_lc_dense_lin(kv_heads * hd, h, 11, mut allocs)!
		dsa_wv:               nc_lc_dense_lin(kv_heads * hd, h, 12, mut allocs)!
		dsa_wo:               nc_lc_dense_lin(h, q_heads * hd, 13, mut allocs)!
		dsa_idx_q_input_norm: nc_lc_upload_f16(ones_h, mut allocs)!
		dsa_idx_wq_b:         nc_lc_dense_lin(dsa_nh * dsa_hd, h, 14, mut allocs)!
		dsa_idx_wk:           nc_lc_dense_lin(dsa_hd, h, 15, mut allocs)!
		dsa_idx_k_norm_w:     nc_lc_upload_f16(ones_dsa, mut allocs)!
		dsa_idx_k_norm_b:     nc_lc_upload_f16(zeros_dsa, mut allocs)!
		dsa_idx_weights_proj: nc_lc_dense_lin(dsa_nh, h, 16, mut allocs)!
	}

	mtp_layer := NemoChonkLayerWeights{
		attention_norm:       nc_lc_upload_f16(ones_h, mut allocs)!
		ffn_norm:             nc_lc_upload_f16(ones_h, mut allocs)!
		dsa_wq:               nc_lc_dense_lin(q_heads * hd, h, 20, mut allocs)!
		dsa_wk:               nc_lc_dense_lin(kv_heads * hd, h, 21, mut allocs)!
		dsa_wv:               nc_lc_dense_lin(kv_heads * hd, h, 22, mut allocs)!
		dsa_wo:               nc_lc_dense_lin(h, q_heads * hd, 23, mut allocs)!
		dsa_idx_q_input_norm: nc_lc_upload_f16(ones_h, mut allocs)!
		dsa_idx_wq_b:         nc_lc_dense_lin(dsa_nh * dsa_hd, h, 24, mut allocs)!
		dsa_idx_wk:           nc_lc_dense_lin(dsa_hd, h, 25, mut allocs)!
		dsa_idx_k_norm_w:     nc_lc_upload_f16(ones_dsa, mut allocs)!
		dsa_idx_k_norm_b:     nc_lc_upload_f16(zeros_dsa, mut allocs)!
		dsa_idx_weights_proj: nc_lc_dense_lin(dsa_nh, h, 26, mut allocs)!
		dense_w1:             nc_lc_dense_lin(inter, h, 27, mut allocs)!
		dense_w2:             nc_lc_dense_lin(h, inter, 28, mut allocs)!
	}

	embed := nc_lc_dense_lin(vocab, h, 30, mut allocs)!
	out_lin := nc_lc_dense_lin(vocab, h, 31, mut allocs)!

	mut mdl := NemoChonkEngine{
		manifest:    manifest.ModelManifest{
			cfg: cfg
		}
		cfg:         config.RuntimeConfig{
			max_batch_size: max_slots
			max_seq_len:    64
			draft_mode:     'mtp'
		}
		active_arch: infra.ArchFamilyDescriptor{
			family: .nemochonk
		}
		streams:     cuda.new_stream_pair()
		nc:          NemoChonkRuntimeState{
			weights: NcWeightsState{
				loaded:                 true
				tok_embeddings:         embed.w
				tok_embeddings_lin:     embed
				final_norm:             nc_lc_upload_f16(ones_h, mut allocs)!
				output_lin:             out_lin
				wide_res_readout_logit: nc_lc_upload_f32(zeros_res, mut allocs)!
				layers:                 layers
				mtp:                    NemoChonkMtpWeights{
					active:     true
					mtp_norm_h: nc_lc_upload_f16(ones_h, mut allocs)!
					mtp_norm_e: nc_lc_upload_f16(ones_h, mut allocs)!
					mtp_linear: nc_lc_dense_lin(h, h * 2, 32, mut allocs)!
					mtp_norm:   nc_lc_upload_f16(ones_h, mut allocs)!
					layer:      mtp_layer
				}
			}
			gdp:     NcGdpState{
				max_slots: max_slots
			}
			graphs:  NcGraphsState{
				decode_graph_captured: map[int]bool{}
				verify_graph_captured: map[int]bool{}
				mtp_graph_captured:    map[int]bool{}
			}
		}
	}
	return mdl
}

fn test_nemochonk_mtp_prefill_to_decode_and_skipped_draft_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	// Case (a): prefill leaves pending_mtp_valid[0] == true at pos 3.
	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3, 4]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert pf.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 3

	// Decode step 1 with 0 drafts flushes pos 3 pre-decode and stashes pos 4 post-decode.
	d1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(pf.next_tokens[0])]
		positions:   [i32(4)]
		slot_ids:    [i32(0)]
		is_prefill:  false
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert d1.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 5
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 4

	// Case (b): consecutive 0-draft decode self-heals pos 4 -> invariant holds at len 6.
	d2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(d1.next_tokens[0])]
		positions:   [i32(5)]
		slot_ids:    [i32(0)]
		is_prefill:  false
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert d2.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 6
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 5
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 5

	// Proposing drafts advances mtp_dsa_kv_lens to dsa_kv_lens and clears pending_mtp_valid.
	drafts := mdl.propose_nemochonk_mtp_draft(u32(d2.next_tokens[0]), 2, 0) or { panic(err) }
	assert drafts.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 6
	assert !mdl.nc.slots.pending_mtp_valid[0]

	// After a stride=1 decode, the guarded draft call advances mtp_dsa_kv_lens to
	// dsa_kv_lens and clears pending_mtp_valid.
	d3 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(d2.next_tokens[0])]
		positions:   [i32(6)]
		slot_ids:    [i32(0)]
		is_prefill:  false
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert d3.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 7
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 6
	assert mdl.nc.slots.pending_mtp_valid[0] && mdl.nc.slots.pending_mtp_pos[0] == 6
	d3_dr := mdl.propose_nemochonk_mtp_draft(u32(d3.next_tokens[0]), 2, 0) or { panic(err) }
	assert d3_dr.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 7
	assert !mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.telemetry.mtp_desync_skips == 0
}

fn test_nemochonk_mtp_verify_commit_and_hole_guard_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(5), 6, 7, 8]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	next0 := u32(pf.next_tokens[0])
	drafts0 := mdl.propose_nemochonk_mtp_draft(next0, 3, 0) or { panic(err) }
	assert drafts0.len == 2 // clamped by cfg.mtp_depth == 2
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4

	// Case (c): <= 8-row verify partial accept (keep_n == 3) -> mtp_dsa_kv_lens == 6 == 7 - 1.
	v1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [next0, drafts0[0], drafts0[1], u32(9)]
		positions:     [i32(4), 5, 6, 7]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert v1.next_tokens.len == 4
	mdl.commit_nemochonk_verify_slot(0, 3, 4) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 7
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 6
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 6

	// Case (c): keep_n == 1 (all drafts rejected) -> mtp_dsa_kv_lens stays at base_pos == 7 == 8 - 1.
	next1 := u32(v1.next_tokens[2])
	drafts1 := mdl.propose_nemochonk_mtp_draft(next1, 2, 0) or { panic(err) }
	assert drafts1.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 7
	v2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [next1, drafts1[0], drafts1[1], u32(10)]
		positions:     [i32(7), 8, 9, 10]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert v2.next_tokens.len == 4
	mdl.commit_nemochonk_verify_slot(0, 1, 7) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 8
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 7
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 7

	// Case (c) hole-jump guard: stale mtp_dsa_kv_lens (5 != base_pos 8) must NOT jump forward.
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 5
	v3 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(11), 12, 13, 14]
		positions:     [i32(8), 9, 10, 11]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert v3.next_tokens.len == 4
	mdl.commit_nemochonk_verify_slot(0, 3, 8) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 11
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 5
	assert !mdl.nc.slots.pending_mtp_valid[0]
}

fn test_nemochonk_mtp_large_verify_partial_replay_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 3, 5, 7]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	next0 := u32(pf.next_tokens[0])
	d0 := mdl.propose_nemochonk_mtp_draft(next0, 2, 0) or { panic(err) }
	assert d0.len == 2
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4

	// Case (e): >8-row staged verify followed by restore + partial replay (keep_end == 1 and keep_end == 3).
	mut big_toks := []u32{len: 10}
	mut big_pos := []i32{len: 10}
	for i := 0; i < 10; i++ {
		big_toks[i] = u32((int(next0) + i) % 64)
		big_pos[i] = i32(4 + i)
	}
	vbig := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     big_toks
		positions:     big_pos
		slot_ids:      [i32(0)]
		sample_last_n: 10
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert vbig.next_tokens.len == 10
	assert mdl.nc.dsa.dsa_kv_lens[0] == 14
	mdl.restore_nemochonk_slot(0) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
	assert !mdl.nc.slots.pending_mtp_valid[0]

	// Subcase (e1): keep_end == 1 replay.
	r1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     big_toks[..1].clone()
		positions:     big_pos[..1].clone()
		slot_ids:      [i32(0)]
		sample_last_n: 1
		is_prefill:    false
		staged_gdn:    false
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert r1.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 5
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 4

	// Subcase (e2): restore back to 4, replay keep_end == 3.
	mdl.restore_nemochonk_slot(0) or { panic(err) }
	assert !mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
	r3 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     big_toks[..3].clone()
		positions:     big_pos[..3].clone()
		slot_ids:      [i32(0)]
		sample_last_n: 1
		is_prefill:    false
		staged_gdn:    false
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert r3.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 7
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 6
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 6
}

fn test_nemochonk_mtp_large_verify_full_accept_replay_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(2), 4, 6, 8]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	next0 := u32(pf.next_tokens[0])
	d0 := mdl.propose_nemochonk_mtp_draft(next0, 2, 0) or { panic(err) }
	assert d0.len == 2
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4

	// Case (d): >8-row staged verify full-accept replays keep_n - 1 rows from verify_hidden_large_f16.
	mut big_toks := []u32{len: 10}
	mut big_pos := []i32{len: 10}
	for i := 0; i < 10; i++ {
		big_toks[i] = u32((int(next0) + i) % 64)
		big_pos[i] = i32(4 + i)
	}
	vbig := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     big_toks
		positions:     big_pos
		slot_ids:      [i32(0)]
		sample_last_n: 10
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert vbig.next_tokens.len == 10
	assert mdl.nc.dsa.dsa_kv_lens[0] == 14
	assert mdl.nc.slots.verify_slot_stride[0] == 0
	assert mdl.nc.slots.verify_hidden_caps[0] >= 10
	assert mdl.nc.slots.verify_hidden_large_f16[0] != unsafe { nil }
	assert mdl.nc.slots.verify_slot_toks[0].len == 10
	mdl.commit_nemochonk_verify_slot(0, 10, 4) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 14
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 13
	assert mdl.nc.slots.verify_slot_toks[0].len == 0
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 13

	d1 := mdl.propose_nemochonk_mtp_draft(u32(vbig.next_tokens[9]), 2, 0) or { panic(err) }
	assert d1.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 14

	// Case (d) grow + hole-jump guard: stale mtp_dsa_kv_lens (11 != base_pos 14) must NOT jump.
	mut grow_toks := []u32{len: 12}
	mut grow_pos := []i32{len: 12}
	for i := 0; i < 12; i++ {
		grow_toks[i] = u32((14 + i) % 64)
		grow_pos[i] = i32(14 + i)
	}
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 11
	vgrow := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     grow_toks
		positions:     grow_pos
		slot_ids:      [i32(0)]
		sample_last_n: 12
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert vgrow.next_tokens.len == 12
	assert mdl.nc.slots.verify_hidden_caps[0] >= 12
	mdl.commit_nemochonk_verify_slot(0, 12, 14) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 26
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 11
	assert mdl.nc.slots.verify_slot_toks[0].len == 0
	assert !mdl.nc.slots.pending_mtp_valid[0]
}

fn test_nemochonk_meta_cap_min_8_and_verify_buckets_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	mdl.ensure_nc_scratch(1) or { panic(err) }
	assert mdl.nc.io.d_slot_ids != unsafe { nil }
	assert mdl.nc.io.d_positions != unsafe { nil }
	assert mdl.nc.io.h_pinned_meta != unsafe { nil }
	assert mdl.nc.io.h_pinned_out != unsafe { nil }
	assert mdl.nc.scratch.logits_f16_buf != unsafe { nil }

	// Resize max_slots 2 -> 4 (still < 8) must keep meta_cap >= 8 without OOB.
	mdl.resize_nemochonk_slots(4) or { panic(err) }
	assert mdl.nc.gdp.max_slots == 4

	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3]
		positions:   [i32(0), 1, 2]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert pf.next_tokens.len == 1
	mut base := mdl.nc.dsa.dsa_kv_lens[0]
	gdp_hv0 := mdl.manifest.cfg.gdp_n_v_heads
	gdp_dk0 := mdl.manifest.cfg.gdp_qk_head_dim
	gdp_dv0 := mdl.manifest.cfg.gdp_v_head_dim
	ssm_elems0 := gdp_hv0 * gdp_dk0 * gdp_dv0
	for stride in 2 .. 9 {
		mut toks := []u32{len: stride}
		mut pos := []i32{len: stride}
		for t := 0; t < stride; t++ {
			toks[t] = u32((base + t) % 64)
			pos[t] = i32(base + t)
		}
		vr := mdl.run_nemochonk_forward(&infra.ForwardBatch{
			token_ids:     toks
			positions:     pos
			slot_ids:      [i32(0)]
			sample_last_n: stride
			staged_gdn:    true
			temperature:   0.0
			top_k:         1
			top_p:         1.0
			rep_penalty:   1.0
		}) or { panic(err) }
		assert vr.next_tokens.len == stride
		mdl.commit_nemochonk_verify_slot(0, stride, base) or { panic(err) }
		assert mdl.nc.dsa.dsa_kv_lens[0] == base + stride
		assert mdl.nc.slots.verify_slot_stride[0] == 0
		assert cuda.stream_synchronize(mdl.streams.compute) == 0
		mut ssm_live := []u32{len: ssm_elems0}
		mut ssm_ckpt := []u32{len: ssm_elems0}
		assert cuda.memcpy_sync(voidptr(ssm_live.data), voidptr(mdl.nc.gdp.gdp_ssm_state[0][0]),
			u64(ssm_elems0 * 4), cuda.cuda_memcpy_device_to_host) == 0
		assert cuda.memcpy_sync(voidptr(ssm_ckpt.data),
			voidptr(mdl.nc.slots.verify_gdp_ssm_state[0][stride - 1][0]), u64(ssm_elems0 * 4),
			cuda.cuda_memcpy_device_to_host) == 0
		assert ssm_live == ssm_ckpt, 'full-accept stride=${stride}: gdp_ssm_state[0][0] != verify_gdp_ssm_state[0][${stride - 1}][0]'
		base = mdl.nc.dsa.dsa_kv_lens[0]
	}
}

fn test_nemochonk_mtp_prefill_to_verify_and_full_accept_bitexact_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	// Case (f1): prefill (pending_mtp_valid == true) -> stride>=2 verify (partial accept keep_n=2).
	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(1), 2, 3, 4]
		positions:     [i32(0), 1, 2, 3]
		slot_ids:      [i32(0)]
		is_prefill:    true
		want_logprobs: true
		top_logprobs:  3
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert pf.next_tokens.len == 1
	assert pf.top_logprobs.len == 1
	assert pf.top_logprobs[0].len == 3
	assert pf.top_logprobs[0][0].logprob >= pf.top_logprobs[0][1].logprob
	assert pf.top_logprobs[0][1].logprob >= pf.top_logprobs[0][2].logprob
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 3

	next0 := u32(pf.next_tokens[0])
	v1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [next0, u32(10), u32(11), u32(12)]
		positions:     [i32(4), 5, 6, 7]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert v1.next_tokens.len == 4
	// Flush before snapshot must have advanced saved_mtp_dsa_kv_lens to 4.
	assert mdl.nc.slots.saved_mtp_dsa_kv_lens[0] == 4
	mdl.commit_nemochonk_verify_slot(0, 2, 4) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 6
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 5
	assert mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.slots.pending_mtp_pos[0] == 5
	d1 := mdl.propose_nemochonk_mtp_draft(u32(v1.next_tokens[1]), 2, 0) or { panic(err) }
	assert d1.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 6
	assert mdl.nc.telemetry.mtp_desync_skips == 0

	// Case (f2): full accept (keep_n == stride) must leave live GDP SSM state equal to
	// verify_gdp_ssm_state[0][stride-1][0], changed from pre-verify ssm_before, and matching
	// an independent sequential stride=1 reference run (state + logits), while last_hidden_f16
	// matches verify_hidden_f16[0][stride-1] bit-exact.
	h := mdl.manifest.cfg.hidden_size
	vocab := mdl.manifest.cfg.vocab_size
	gdp_hv := mdl.manifest.cfg.gdp_n_v_heads
	gdp_dk := mdl.manifest.cfg.gdp_qk_head_dim
	gdp_dv := mdl.manifest.cfg.gdp_v_head_dim
	ssm_elems := gdp_hv * gdp_dk * gdp_dv
	mut all_vocab := []u32{len: vocab}
	for i := 0; i < vocab; i++ {
		all_vocab[i] = u32(i)
	}
	v2_toks := [u32(v1.next_tokens[1]), d1[0], d1[1]]
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	mut ssm_before := []u32{len: ssm_elems}
	assert cuda.memcpy_sync(voidptr(ssm_before.data), voidptr(mdl.nc.gdp.gdp_ssm_state[0][0]),
		u64(ssm_elems * 4), cuda.cuda_memcpy_device_to_host) == 0
	v2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:           v2_toks
		positions:           [i32(6), 7, 8]
		slot_ids:            [i32(0)]
		sample_last_n:       3
		staged_gdn:          true
		candidate_token_ids: all_vocab
		temperature:         0.0
		top_k:               1
		top_p:               1.0
		rep_penalty:         1.0
	}) or { panic(err) }
	assert v2.next_tokens.len == 3
	assert v2.batch_candidate_logits.len == 3
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	mut lh_before := []u16{len: h}
	assert cuda.memcpy_sync(voidptr(lh_before.data), mdl.nc.scratch.last_hidden_f16, u64(h * 2),
		cuda.cuda_memcpy_device_to_host) == 0
	// Full accept skips memcpy_async because verify kernel writes final s directly to g_state.
	mdl.commit_nemochonk_verify_slot(0, 3, 6) or { panic(err) }
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	mut lh_after := []u16{len: h}
	assert cuda.memcpy_sync(voidptr(lh_after.data), mdl.nc.scratch.last_hidden_f16, u64(h * 2),
		cuda.cuda_memcpy_device_to_host) == 0
	mut ssm_after := []u32{len: ssm_elems}
	assert cuda.memcpy_sync(voidptr(ssm_after.data), voidptr(mdl.nc.gdp.gdp_ssm_state[0][0]),
		u64(ssm_elems * 4), cuda.cuda_memcpy_device_to_host) == 0
	mut vssm_last := []u32{len: ssm_elems}
	assert cuda.memcpy_sync(voidptr(vssm_last.data), voidptr(mdl.nc.slots.verify_gdp_ssm_state[0][2][0]),
		u64(ssm_elems * 4), cuda.cuda_memcpy_device_to_host) == 0
	assert lh_after == lh_before
	assert ssm_after == vssm_last, 'full-accept gdp_ssm_state[0][0] != verify_gdp_ssm_state[0][2][0]'
	assert ssm_after != ssm_before, 'full-accept gdp_ssm_state[0][0] remained frozen at pre-verify state'
	mut v_last_h := []u16{len: h}
	src_last := unsafe { voidptr(u64(mdl.nc.slots.verify_hidden_f16[0]) + u64(2) * u64(h) * 2) }
	assert cuda.memcpy_sync(voidptr(v_last_h.data), src_last, u64(h * 2),
		cuda.cuda_memcpy_device_to_host) == 0
	assert lh_after == v_last_h
	assert mdl.nc.dsa.dsa_kv_lens[0] == 9
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 8
	d2 := mdl.propose_nemochonk_mtp_draft(u32(v2.next_tokens[2]), 2, 0) or { panic(err) }
	assert d2.len == 2
	assert mdl.nc.telemetry.mtp_desync_skips == 0

	// Independent sequential stride=1 reference oracle on slot 1 for the exact same token sequence.
	_ = mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:      [u32(1), 2, 3, 4]
		positions:      [i32(0), 1, 2, 3]
		slot_ids:       [i32(1)]
		is_prefill:     true
		use_cuda_graph: false
		temperature:    0.0
		top_k:          1
		top_p:          1.0
		rep_penalty:    1.0
	}) or { panic(err) }
	for step_t, tok in [next0, u32(10)] {
		_ = mdl.run_nemochonk_forward(&infra.ForwardBatch{
			token_ids:      [tok]
			positions:      [i32(4 + step_t)]
			slot_ids:       [i32(1)]
			use_cuda_graph: false
			temperature:    0.0
			top_k:          1
			top_p:          1.0
			rep_penalty:    1.0
		}) or { panic(err) }
	}
	for t, tok in v2_toks {
		rr := mdl.run_nemochonk_forward(&infra.ForwardBatch{
			token_ids:           [tok]
			positions:           [i32(6 + t)]
			slot_ids:            [i32(1)]
			candidate_token_ids: all_vocab
			use_cuda_graph:      false
			temperature:         0.0
			top_k:               1
			top_p:               1.0
			rep_penalty:         1.0
		}) or { panic(err) }
		assert rr.next_tokens[0] == v2.next_tokens[t], 'step ${t}: verify token != sequential oracle'
		assert rr.candidate_logits.len == vocab
		assert v2.batch_candidate_logits[t].len == vocab
		for j := 0; j < vocab; j++ {
			diff := math.abs(f64(rr.candidate_logits[j] - v2.batch_candidate_logits[t][j]))
			assert diff < 1e-2, 'step ${t} logit[${j}] verify=${v2.batch_candidate_logits[t][j]} oracle=${rr.candidate_logits[j]}'
		}
	}
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	mut ssm_after_f32 := []f32{len: ssm_elems}
	mut ssm_oracle_f32 := []f32{len: ssm_elems}
	assert cuda.memcpy_sync(voidptr(ssm_after_f32.data), voidptr(mdl.nc.gdp.gdp_ssm_state[0][0]),
		u64(ssm_elems * 4), cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(voidptr(ssm_oracle_f32.data), voidptr(mdl.nc.gdp.gdp_ssm_state[1][0]),
		u64(ssm_elems * 4), cuda.cuda_memcpy_device_to_host) == 0
	for i := 0; i < ssm_elems; i++ {
		diff := math.abs(f64(ssm_after_f32[i] - ssm_oracle_f32[i]))
		assert diff < 1e-4, 'ssm_state[${i}] verify=${ssm_after_f32[i]} oracle=${ssm_oracle_f32[i]}'
	}
}

fn test_nemochonk_mtp_bsz2_decode_and_vision_verify_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}

	// Case (g): prefill two slots -> bsz=2 graphed decode -> bsz=1 MTP draft on both slots.
	pf0 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3]
		positions:   [i32(0), 1, 2]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	pf1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(4), 5, 6, 7]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(1)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 3 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 2
	assert mdl.nc.dsa.dsa_kv_lens[1] == 4 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 3

	bd1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(pf0.next_tokens[0]), u32(pf1.next_tokens[0])]
		positions:   [i32(3), 4]
		slot_ids:    [i32(0), 1]
		is_prefill:  false
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert bd1.next_tokens.len == 2
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3
	assert mdl.nc.dsa.dsa_kv_lens[1] == 5 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 4
	assert mdl.nc.slots.pending_mtp_valid[0] && mdl.nc.slots.pending_mtp_pos[0] == 3
	assert mdl.nc.slots.pending_mtp_valid[1] && mdl.nc.slots.pending_mtp_pos[1] == 4

	// Eager bsz=2 decode with logprobs + top_logprobs also preserves MTP invariant on both slots.
	bd2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(bd1.next_tokens[0]), u32(bd1.next_tokens[1])]
		positions:     [i32(4), 5]
		slot_ids:      [i32(0), 1]
		is_prefill:    false
		want_logprobs: true
		top_logprobs:  3
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert bd2.next_tokens.len == 2
	assert bd2.top_logprobs.len == 2
	assert bd2.top_logprobs[0].len == 3 && bd2.top_logprobs[1].len == 3
	assert mdl.nc.dsa.dsa_kv_lens[0] == 5 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.dsa_kv_lens[1] == 6 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 5

	d0 := mdl.propose_nemochonk_mtp_draft(u32(bd2.next_tokens[0]), 2, 0) or { panic(err) }
	d1 := mdl.propose_nemochonk_mtp_draft(u32(bd2.next_tokens[1]), 2, 1) or { panic(err) }
	assert d0.len == 2 && d1.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 5 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 6
	assert mdl.nc.telemetry.mtp_desync_skips == 0

	// Case (h): vision prefill (placeholder token >= vocab) -> verify -> MTP draft.
	h := mdl.manifest.cfg.hidden_size
	mut img_emb := []u16{len: 2 * h}
	for i := 0; i < img_emb.len; i++ {
		img_emb[i] = nc_lc_f32_to_f16(0.02 * f32(i % 7))
	}
	vpf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), u32(999), u32(1000), u32(2)]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		image_spans: [infra.ImageEmbedSpan{
			start_pos:  1
			num_tokens: 2
			embeds_f16: img_emb
		}]
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert vpf.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3
	vv := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(vpf.next_tokens[0]), u32(10)]
		positions:     [i32(4), 5]
		slot_ids:      [i32(0)]
		sample_last_n: 2
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert vv.next_tokens.len == 2
	mdl.commit_nemochonk_verify_slot(0, 1, 4) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 5
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 4
	dv := mdl.propose_nemochonk_mtp_draft(u32(vv.next_tokens[0]), 2, 0) or { panic(err) }
	assert dv.len == 2
	assert mdl.nc.telemetry.mtp_desync_skips == 0
}

fn test_nemochonk_max_slots_lt_stride_verify_graph_proj_keep_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	// Case (i): max_slots=6 < stride=16 (and < nc_proj_keep_max_stride=64) must execute
	// via verify_graph + proj_keep with zero OOB on metadata/logits/staging buffers.
	mut mdl := nc_lc_build_model(6, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}
	vocab := mdl.manifest.cfg.vocab_size
	assert mdl.nc.gdp.max_slots == 6
	assert nc_meta_cap(mdl.nc.gdp.max_slots) == nc_proj_keep_max_stride

	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3, 4]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert pf.next_tokens.len == 1
	assert pf.next_tokens[0] >= 0 && pf.next_tokens[0] < vocab
	assert mdl.nc.dsa.dsa_kv_lens[0] == 4
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 3

	// First stride=16 verify: captures verify_graph[16] + proj_keep, partial accept keep_n=10.
	stride := 16
	mut toks1 := []u32{len: stride}
	mut pos1 := []i32{len: stride}
	toks1[0] = u32(pf.next_tokens[0])
	pos1[0] = 4
	for i := 1; i < stride; i++ {
		toks1[i] = u32((10 + i) % vocab)
		pos1[i] = i32(4 + i)
	}
	vr1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     toks1
		positions:     pos1
		slot_ids:      [i32(0)]
		sample_last_n: stride
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert vr1.next_tokens.len == stride
	for tok in vr1.next_tokens {
		assert tok >= 0 && tok < vocab
	}
	assert mdl.nc.graphs.verify_graph_captured[stride]
	assert mdl.nc.slots.proj_keep_slot_stride[0] == stride
	assert mdl.nc.slots.verify_slot_stride[0] == 0
	assert mdl.nc.slots.verify_hidden_caps[0] >= stride
	assert mdl.nc.slots.verify_hidden_large_f16[0] != unsafe { nil }
	mdl.commit_nemochonk_verify_slot(0, 10, 4) or { panic(err) }
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	assert mdl.nc.dsa.dsa_kv_lens[0] == 14
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 13
	assert mdl.nc.slots.proj_keep_slot_stride[0] == 0
	assert mdl.nc.telemetry.mtp_desync_skips == 0
	d1 := mdl.propose_nemochonk_mtp_draft(u32(vr1.next_tokens[9]), 2, 0) or { panic(err) }
	assert d1.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 14
	assert mdl.nc.telemetry.mtp_desync_skips == 0

	// Second stride=16 verify: replays verify_graph[16] + proj_keep, full accept keep_n=16.
	mut toks2 := []u32{len: stride}
	mut pos2 := []i32{len: stride}
	toks2[0] = u32(vr1.next_tokens[9])
	toks2[1] = d1[0]
	toks2[2] = d1[1]
	pos2[0] = 14
	pos2[1] = 15
	pos2[2] = 16
	for i := 3; i < stride; i++ {
		toks2[i] = u32((20 + i) % vocab)
		pos2[i] = i32(14 + i)
	}
	vr2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     toks2
		positions:     pos2
		slot_ids:      [i32(0)]
		sample_last_n: stride
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert vr2.next_tokens.len == stride
	for tok in vr2.next_tokens {
		assert tok >= 0 && tok < vocab
	}
	assert mdl.nc.slots.proj_keep_slot_stride[0] == stride
	mdl.commit_nemochonk_verify_slot(0, stride, 14) or { panic(err) }
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	assert mdl.nc.dsa.dsa_kv_lens[0] == 30
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 29
	assert mdl.nc.slots.proj_keep_slot_stride[0] == 0
	assert mdl.nc.telemetry.mtp_desync_skips == 0
	d2 := mdl.propose_nemochonk_mtp_draft(u32(vr2.next_tokens[stride - 1]), 2, 0) or { panic(err) }
	assert d2.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 30
	assert mdl.nc.telemetry.mtp_desync_skips == 0
}

fn test_nemochonk_commit_fallback_path_missing_hidden_loud_error() {
	mut mdl := NemoChonkEngine{
		cfg: config.RuntimeConfig{
			draft_mode: 'mtp'
		}
		nc:  NemoChonkRuntimeState{
			weights: NcWeightsState{
				mtp: NemoChonkMtpWeights{
					active: true
				}
			}
			gdp:     NcGdpState{
				max_slots: 1
			}
			dsa:     NcDsaState{
				dsa_kv_lens:     [10]
				mtp_dsa_kv_lens: [6]
			}
			slots:   NcSlotsState{
				verify_slot_stride:      [0]
				proj_keep_slot_stride:   [0]
				verify_hidden_f16:       [voidptr(unsafe { nil })]
				verify_hidden_large_f16: [voidptr(unsafe { nil })]
				verify_hidden_caps:      [0]
				verify_slot_toks:        [[]u32{}]
			}
		}
	}
	mut got_err := ''
	mdl.commit_nemochonk_verify_slot(0, 4, 6) or { got_err = err.msg() }
	assert got_err.contains('fast_skip'), 'expected loud fast_skip error, got: ${got_err}'
}

fn test_nemochonk_mtp_shortlist_and_fp8_ffi_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	_ = cuda.supports_fp8_tc()
	sp := cuda.new_stream_pair()
	defer {
		mut s := sp
		s.destroy()
	}
	k_dim := 128
	n_dim := 128
	mut allocs := []voidptr{}
	defer {
		for p in allocs {
			cuda.free_device(p)
		}
	}
	w_f16 := nc_lc_upload_f16([]f32{len: n_dim * k_dim, init: 0.25}, mut allocs) or { panic(err) }
	x_f16 := nc_lc_upload_f16([]f32{len: k_dim, init: 1.0}, mut allocs) or { panic(err) }
	y_f16 := cuda.malloc_device(u64(n_dim * 2)) or { panic(err) }
	allocs << y_f16
	w_fp8 := cuda.malloc_device(u64(n_dim * k_dim)) or { panic(err) }
	allocs << w_fp8
	sc_f32 := cuda.malloc_device(u64(n_dim * 4)) or { panic(err) }
	allocs << sc_f32
	assert cuda.nc_quant_f16_to_fp8_e4m3_rowwise(w_f16, w_fp8, unsafe { &f32(sc_f32) },
		i32(n_dim), i32(k_dim), sp.compute) == cuda.es_ok
	assert cuda.nc_gemv_fp8_e4m3_rowwise_f16(x_f16, w_fp8, unsafe { &f32(sc_f32) }, y_f16,
		1, i32(k_dim), i32(n_dim), sp.compute) == cuda.es_ok
	assert cuda.nc_gemv_fp8_e4m3_rowwise_f16(x_f16, w_fp8, unsafe { &f32(sc_f32) }, y_f16,
		0, i32(k_dim), i32(n_dim), sp.compute) == cuda.es_ok
	assert cuda.nc_quant_f16_to_fp8_e4m3_rowwise(unsafe { nil }, w_fp8, unsafe { &f32(sc_f32) },
		i32(n_dim), i32(k_dim), sp.compute) == cuda.es_err_invalid_arg

	trellis_bytes := u64(8 * 8 * 48 * 4)
	trellis := cuda.malloc_device(trellis_bytes) or { panic(err) }
	allocs << trellis
	assert cuda.memset_async(trellis, 0x11, trellis_bytes, sp.compute) == 0
	sl_vals := cuda.malloc_device(u64(256 * 4)) or { panic(err) }
	allocs << sl_vals
	sl_ids := cuda.malloc_device(u64(256 * 4)) or { panic(err) }
	allocs << sl_ids
	out_tok := cuda.malloc_device(4) or { panic(err) }
	allocs << out_tok
	assert cuda.nc_mtp_shortlist_argmax_6b_f16(x_f16, trellis, unsafe { nil }, unsafe { nil },
		unsafe { nil }, 1, i32(k_dim), i32(n_dim), unsafe { &i32(out_tok) },
		unsafe { &f32(sl_vals) }, unsafe { &i32(sl_ids) }, sp.compute) == cuda.es_ok
	assert cuda.stream_synchronize(sp.compute) == 0
	mut tok_id := i32(-1)
	assert cuda.memcpy_sync(voidptr(&tok_id), out_tok, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert tok_id >= 0 && tok_id < n_dim
	assert cuda.nc_mtp_shortlist_argmax_6b_f16(unsafe { nil }, trellis, unsafe { nil },
		unsafe { nil }, unsafe { nil }, 1, i32(k_dim), i32(n_dim), unsafe { &i32(out_tok) },
		unsafe { &f32(sl_vals) }, unsafe { &i32(sl_ids) }, sp.compute) == cuda.es_err_invalid_arg
}

fn test_nemochonk_sink_ring_treewy_coprune_invariants() {
	// 1. Windowed sink=128 + page-aligned sliding ring MTP KV (>16K ctx)
	cap := 16384
	assert nc_mtp_kv_sink_len(cap) == 128
	assert nc_mtp_kv_ring_len(cap) == 16256
	for pos in [0, 127, 128, 16383, 16384, 16385, 32767, 100001] {
		phys := nc_mtp_kv_phys_slot(pos, cap)
		assert phys >= 0 && phys < cap
		assert phys % 4 == pos % 4, 'page alignment broken for pos=${pos} phys=${phys}'
		if pos >= cap {
			assert phys >= 128, 'ring overwrote sink for pos=${pos} phys=${phys}'
		}
	}
	assert nc_mtp_kv_eff_len(20000, cap) == cap

	// 2. TreeWY [2,1] vs chain(3) entropy gate (p2 > p1^3) + exact sibling recovery
	assert nc_should_use_treewy_2_1(0.4, 0.24, true)
	assert !nc_should_use_treewy_2_1(0.8, 0.08, true)
	assert !nc_should_use_treewy_2_1(0.4, 0.24, false)
	assert nc_treewy_parent_indices(true) == [i32(-1), 0, 0, 1]
	assert nc_treewy_parent_indices(false) == [i32(-1), 0, 1, 2]
	keep_sib, emit_sib, recovered := nc_treewy_recover_sibling([u32(10), 20, 30, 40], [u32(30), 99, 77], true)
	assert recovered && keep_sib == 2 && emit_sib == 77
	keep_miss, emit_miss, rec_miss := nc_treewy_recover_sibling([u32(10), 20, 30, 40], [u32(55), 99, 77], true)
	assert !rec_miss && keep_miss == 1 && emit_miss == 55

	// 3. Draft-only CoPrune core-expert window reuse preserves routed mass
	ids := [i32(10), 11, 12, 13, 20, 21]
	ws := [f32(0.30), 0.25, 0.20, 0.10, 0.08, 0.07]
	win := [i32(10), 21]
	cp_ids, cp_ws, next_win, reused := nc_coprune_select_window_experts(ids, ws, win, 2)
	assert cp_ids.len == 6 && cp_ids[0] == 10 && cp_ids[1] == 11 && cp_ids[2] == 21
	assert reused >= 2 && next_win.len >= 2
	mut s_before := f32(0.0)
	mut s_after := f32(0.0)
	for v in ws {
		s_before += v
	}
	for v in cp_ws {
		s_after += v
	}
	assert math.abs(f64(s_after - s_before)) < 1e-5
}

fn test_nemochonk_batch3_gate9_ffi_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	sp := cuda.new_stream_pair()
	defer {
		mut s := sp
		s.destroy()
	}
	mut allocs := []voidptr{}
	defer {
		for p in allocs {
			cuda.free_device(p)
		}
	}

	// 1. nc_mtp_subvocab_int8_argmax_f16 (dynamic INT8 sub-vocab)
	k_dim := 128
	cap := 64
	x_sv := nc_lc_upload_f16([]f32{len: k_dim, init: 1.0}, mut allocs) or { panic(err) }
	mut w_sv := []i8{len: cap * k_dim, init: 1}
	for c := 0; c < k_dim; c++ {
		w_sv[17 * k_dim + c] = 100
	}
	sc_sv := []f32{len: cap, init: 0.01}
	mut ids_sv := []i32{len: cap}
	for r := 0; r < cap; r++ {
		ids_sv[r] = i32(500 + r)
	}
	d_w_sv := cuda.malloc_device(u64(w_sv.len)) or { panic(err) }
	d_sc_sv := cuda.malloc_device(u64(sc_sv.len * 4)) or { panic(err) }
	d_ids_sv := cuda.malloc_device(u64(ids_sv.len * 4)) or { panic(err) }
	d_out_sv := cuda.malloc_device(4) or { panic(err) }
	d_sv_v := cuda.malloc_device(u64(512 * 4)) or { panic(err) }
	d_sv_i := cuda.malloc_device(u64(512 * 4)) or { panic(err) }
	allocs << [d_w_sv, d_sc_sv, d_ids_sv, d_out_sv, d_sv_v, d_sv_i]
	assert cuda.memcpy_sync(d_w_sv, w_sv.data, u64(w_sv.len), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_sc_sv, sc_sv.data, u64(sc_sv.len * 4), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(d_ids_sv, ids_sv.data, u64(ids_sv.len * 4), cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.nc_mtp_subvocab_int8_argmax_f16(x_sv, unsafe { &i8(d_w_sv) },
		unsafe { &f32(d_sc_sv) }, unsafe { &i32(d_ids_sv) }, i32(cap), i32(k_dim),
		unsafe { &i32(d_out_sv) }, unsafe { &f32(d_sv_v) }, unsafe { &i32(d_sv_i) },
		sp.compute) == cuda.es_ok
	assert cuda.stream_synchronize(sp.compute) == 0
	mut sv_tok := i32(-1)
	assert cuda.memcpy_sync(voidptr(&sv_tok), d_out_sv, 4, cuda.cuda_memcpy_device_to_host) == 0
	assert sv_tok == 517, 'expected subvocab winner 517, got ${sv_tok}'

	// 2. nc_gemv_lmhead_pruned_f16 (4-plane bit-plane pruned LM-head)
	vocab := 64
	k_p := 128
	n_planes := 4
	d_xp := nc_lc_upload_f16([]f32{len: k_p, init: 0.25}, mut allocs) or { panic(err) }
	d_wp := cuda.malloc_device(u64(n_planes * vocab * (k_p / 32) * 4)) or { panic(err) }
	d_rsp := nc_lc_upload_f16([]f32{len: vocab, init: 1.0}, mut allocs) or { panic(err) }
	d_lp := cuda.malloc_device(u64(vocab * 4)) or { panic(err) }
	d_tip := cuda.malloc_device(4) or { panic(err) }
	d_tvp := cuda.malloc_device(4) or { panic(err) }
	d_surv := cuda.malloc_device(4) or { panic(err) }
	allocs << [d_wp, d_lp, d_tip, d_tvp, d_surv]
	assert cuda.memset_async(d_wp, 0, u64(n_planes * vocab * (k_p / 32) * 4), sp.compute) == 0
	assert cuda.nc_gemv_lmhead_pruned_f16(d_xp, d_wp, d_rsp, unsafe { &f32(d_lp) },
		unsafe { &i32(d_tip) }, unsafe { &f32(d_tvp) }, unsafe { &i32(d_surv) },
		1, i32(vocab), i32(k_p), i32(n_planes), 1, 0.0, 0, sp.compute) == cuda.es_ok

	// 3. nc_gemv_4b6b_qkvgate_f16 (fused QKV+Gate decode GEMV sharing suh)
	n_o := 128
	t4_bytes := u64(8 * 8 * 32 * 4)
	d_xq := nc_lc_upload_f16([]f32{len: k_dim, init: 0.25}, mut allocs) or { panic(err) }
	d_suh := nc_lc_upload_f16([]f32{len: k_dim, init: 1.0}, mut allocs) or { panic(err) }
	d_svh := nc_lc_upload_f16([]f32{len: n_o, init: 1.0}, mut allocs) or { panic(err) }
	d_tq := cuda.malloc_device(t4_bytes) or { panic(err) }
	d_yq := cuda.malloc_device(u64(n_o * 2)) or { panic(err) }
	d_yk := cuda.malloc_device(u64(n_o * 2)) or { panic(err) }
	d_yv := cuda.malloc_device(u64(n_o * 2)) or { panic(err) }
	d_yg := cuda.malloc_device(u64(n_o * 2)) or { panic(err) }
	allocs << [d_tq, d_yq, d_yk, d_yv, d_yg]
	assert cuda.memset_async(d_tq, 0, t4_bytes, sp.compute) == 0
	assert cuda.nc_gemv_4b6b_qkvgate_f16(d_xq, d_suh, d_tq, d_svh, d_yq, i32(n_o), 4,
		d_tq, d_svh, d_yk, i32(n_o), 4, d_tq, d_svh, d_yv, i32(n_o), 4,
		d_tq, d_svh, d_yg, i32(n_o), 4, unsafe { nil }, 1, i32(k_dim), sp.compute) == cuda.es_ok
	assert cuda.stream_synchronize(sp.compute) == 0
}

fn test_nemochonk_mtp_skip_after_verify_commit_flushes_pending_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model(2, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}
	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3, 4]
		positions:   [i32(0), 1, 2, 3]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	// First verify: commit keep_n=2, then skip propose_nemochonk_mtp_draft (skip_mtp=true).
	v1 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(pf.next_tokens[0]), 10, 11, 12]
		positions:     [i32(4), 5, 6, 7]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	mdl.commit_nemochonk_verify_slot(0, 2, 4) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 6 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 5
	assert mdl.nc.slots.pending_mtp_valid[0] && mdl.nc.slots.pending_mtp_pos[0] == 5
	// Next verify pass must flush pending_mtp_h before snapshot; commit keep_n=1 and skip again.
	v2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(v1.next_tokens[1]), 13, 14, 15]
		positions:     [i32(6), 7, 8, 9]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert mdl.nc.slots.saved_mtp_dsa_kv_lens[0] == 6
	assert !mdl.nc.slots.pending_mtp_valid[0]
	mdl.commit_nemochonk_verify_slot(0, 1, 6) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 7 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 6
	assert mdl.nc.slots.pending_mtp_valid[0] && mdl.nc.slots.pending_mtp_pos[0] == 6
	// Third verify pass flushes pos 6; commit keep_n=3 then draft must stay fully synced.
	v3 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:     [u32(v2.next_tokens[0]), 16, 17, 18]
		positions:     [i32(7), 8, 9, 10]
		slot_ids:      [i32(0)]
		sample_last_n: 4
		staged_gdn:    true
		temperature:   0.0
		top_k:         1
		top_p:         1.0
		rep_penalty:   1.0
	}) or { panic(err) }
	assert mdl.nc.slots.saved_mtp_dsa_kv_lens[0] == 7
	mdl.commit_nemochonk_verify_slot(0, 3, 7) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[0] == 10 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 9
	assert mdl.nc.slots.pending_mtp_valid[0] && mdl.nc.slots.pending_mtp_pos[0] == 9
	d := mdl.propose_nemochonk_mtp_draft(u32(v3.next_tokens[2]), 2, 0) or { panic(err) }
	assert d.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == mdl.nc.dsa.dsa_kv_lens[0]
	assert !mdl.nc.slots.pending_mtp_valid[0]
	assert mdl.nc.telemetry.mtp_desync_skips == 0
}

fn test_nemochonk_verify_graph_16_grow_32_prefill_128_replay_16_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_lc_build_model_pos(6, 256, mut allocs) or { panic(err) }
	mdl.cfg.max_seq_len = 256
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}
	vocab := mdl.manifest.cfg.vocab_size
	make_batch := fn (tok0 u32, start int, n int, vocab_sz int, staged bool, prefill bool) &infra.ForwardBatch {
		mut toks := []u32{len: n}
		mut pos := []i32{len: n}
		toks[0] = tok0
		pos[0] = i32(start)
		for i := 1; i < n; i++ {
			toks[i] = u32((start + i) % vocab_sz)
			pos[i] = i32(start + i)
		}
		return &infra.ForwardBatch{
			token_ids:     toks
			positions:     pos
			slot_ids:      [i32(0)]
			sample_last_n: if staged { n } else { 1 }
			staged_gdn:    staged
			is_prefill:    prefill
			temperature:   0.0
			top_k:         1
			top_p:         1.0
			rep_penalty:   1.0
		}
	}
	pf0 := mdl.run_nemochonk_forward(make_batch(u32(1), 0, 4, vocab, false, true)) or { panic(err) }
	// 1. Capture verify_graph[16].
	v16_a := mdl.run_nemochonk_forward(make_batch(u32(pf0.next_tokens[0]), 4, 16, vocab, true, false)) or { panic(err) }
	assert v16_a.next_tokens.len == 16 && mdl.nc.graphs.verify_graph_captured[16]
	mdl.commit_nemochonk_verify_slot(0, 16, 4) or { panic(err) }
	// 2. Grow scratch & capture verify_graph[32].
	v32 := mdl.run_nemochonk_forward(make_batch(u32(v16_a.next_tokens[15]), 20, 32, vocab, true, false)) or { panic(err) }
	assert v32.next_tokens.len == 32 && mdl.nc.graphs.verify_graph_captured[32]
	mdl.commit_nemochonk_verify_slot(0, 32, 20) or { panic(err) }
	// 3. Eager rows=128 prefill (grows scratch & invalidates captured graphs under Rule 23).
	pf128 := mdl.run_nemochonk_forward(make_batch(u32(2), 0, 128, vocab, false, true)) or { panic(err) }
	assert pf128.next_tokens.len == 1 && mdl.nc.dsa.dsa_kv_lens[0] == 128
	assert mdl.nc.scratch.scratch_rows_cap >= 128
	// 4. Re-capture and replay verify_graph[16] with zero faults.
	v16_b := mdl.run_nemochonk_forward(make_batch(u32(pf128.next_tokens[0]), 128, 16, vocab, true, false)) or { panic(err) }
	assert v16_b.next_tokens.len == 16 && mdl.nc.graphs.verify_graph_captured[16]
	mdl.commit_nemochonk_verify_slot(0, 16, 128) or { panic(err) }
	v16_c := mdl.run_nemochonk_forward(make_batch(u32(v16_b.next_tokens[15]), 144, 16, vocab, true, false)) or { panic(err) }
	assert v16_c.next_tokens.len == 16 && v16_c.graph_replayed
	mdl.commit_nemochonk_verify_slot(0, 16, 144) or { panic(err) }
	assert cuda.stream_synchronize(mdl.streams.compute) == 0
	assert mdl.nc.dsa.dsa_kv_lens[0] == 160 && mdl.nc.dsa.mtp_dsa_kv_lens[0] == 159
	assert mdl.nc.telemetry.mtp_desync_skips == 0
}
