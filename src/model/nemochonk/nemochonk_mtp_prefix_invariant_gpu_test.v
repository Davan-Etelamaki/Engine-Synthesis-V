// Focused GPU regression coverage for the NemoChonk MTP KV-length invariant across
// prefix page cache capture/restore and prefill/decode transitions:
//  - restored partial MTP page (one-row tail + pending hidden) restores pending state
//  - restored full-page MTP coverage advances mtp_dsa_kv_lens on prefill/decode
//  - capture fails closed for a partial page with no pending hidden
//  - a legacy cached partial page (mtp_rows == ps-1, flag=0) is rejected on restore,
//    leaves the slot clean, and a clean re-prefill + draft succeeds with skips == 0.
// Invariants & Bounds: mtp_dsa_kv_lens[sid] in {dsa_kv_lens[sid], dsa_kv_lens[sid]-1 with
// pending_mtp_valid}; mtp_desync_skips == 0; verify/stage/proj-keep/saved state cleared.
module nemochonk

import config
import cuda
import loader.manifest
import math
import model.qwen4.infra

fn nc_pi_f32_to_f16(v f32) u16 {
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

fn nc_pi_upload_f16(vals []f32, mut allocs []voidptr) !voidptr {
	mut h := []u16{len: vals.len}
	for i, v in vals {
		h[i] = nc_pi_f32_to_f16(v)
	}
	bytes := u64(h.len * 2)
	dev := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(dev, voidptr(h.data), bytes, cuda.cuda_memcpy_host_to_device) == 0
	allocs << dev
	return dev
}

fn nc_pi_upload_f32(vals []f32, mut allocs []voidptr) !&f32 {
	bytes := u64(vals.len * 4)
	dev := cuda.malloc_device(bytes)!
	assert cuda.memcpy_sync(dev, voidptr(vals.data), bytes, cuda.cuda_memcpy_host_to_device) == 0
	allocs << dev
	return unsafe { &f32(dev) }
}

fn nc_pi_dense_lin(rows int, cols int, seed int, mut allocs []voidptr) !infra.LinearTensor {
	n := rows * cols
	mut vals := []f32{len: n}
	for i := 0; i < n; i++ {
		vals[i] = f32(math.sin(f64(i * 17 + seed * 31) * 0.13)) * 0.05
	}
	return infra.LinearTensor{
		w: nc_pi_upload_f16(vals, mut allocs)!
	}
}

fn nc_pi_build_model(max_slots int, mut allocs []voidptr) !NemoChonkEngine {
	return nc_pi_build_model_pos(max_slots, 64, mut allocs)
}

fn nc_pi_build_model_pos(max_slots int, max_pos int, mut allocs []voidptr) !NemoChonkEngine {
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
			read_logit:      nc_pi_upload_f32(zeros_res, mut allocs)!
			write_logit:     nc_pi_upload_f32(zeros_res, mut allocs)!
			retention_logit: nc_pi_upload_f32(zeros_res, mut allocs)!
		}
		attention_norm: nc_pi_upload_f16(ones_h, mut allocs)!
		gdp_wq:         nc_pi_dense_lin(gdp_hv * gdp_dk, h, 1, mut allocs)!
		gdp_wk:         nc_pi_dense_lin(gdp_hv * n_hh * gdp_dk, h, 2, mut allocs)!
		gdp_wv:         nc_pi_dense_lin(gdp_hv * n_hh * gdp_dv, h, 3, mut allocs)!
		gdp_wo_gate:    nc_pi_dense_lin(gdp_hv * gdp_dv, h, 4, mut allocs)!
		gdp_w_decay:    nc_pi_dense_lin(gdp_hv, h, 5, mut allocs)!
		gdp_w_beta:     nc_pi_dense_lin(gdp_hv * n_hh, h, 6, mut allocs)!
		gdp_q_conv1d:   nc_pi_upload_f16([]f32{len: gdp_hv * gdp_dk * gdp_k, init: 0.1}, mut allocs)!
		gdp_k_conv1d:   nc_pi_upload_f16([]f32{len: gdp_hv * n_hh * gdp_dk * gdp_k, init: 0.1}, mut allocs)!
		gdp_v_conv1d:   nc_pi_upload_f16([]f32{len: gdp_hv * n_hh * gdp_dv * gdp_k, init: 0.1}, mut allocs)!
		gdp_a_log:      nc_pi_upload_f32(zeros_hv, mut allocs)!
		gdp_dt_bias:    nc_pi_upload_f32(zeros_hv, mut allocs)!
		gdp_o_norm:     nc_pi_upload_f16(ones_dk, mut allocs)!
		gdp_wo:         nc_pi_dense_lin(h, gdp_hv * gdp_dv, 7, mut allocs)!
	}
	// Container 1: - (Dense FFN)
	layers << NemoChonkLayerWeights{
		container_idx: 1
		ffn_conn:      NemoChonkConnectionWeights{
			read_logit:      nc_pi_upload_f32(zeros_res, mut allocs)!
			write_logit:     nc_pi_upload_f32(zeros_res, mut allocs)!
			retention_logit: nc_pi_upload_f32(zeros_res, mut allocs)!
		}
		ffn_norm:      nc_pi_upload_f16(ones_h, mut allocs)!
		dense_w1:      nc_pi_dense_lin(inter, h, 8, mut allocs)!
		dense_w2:      nc_pi_dense_lin(h, inter, 9, mut allocs)!
	}
	// Container 2: * (DSA NoPE + indexer)
	layers << NemoChonkLayerWeights{
		container_idx:        2
		attn_conn:            NemoChonkConnectionWeights{
			read_logit:      nc_pi_upload_f32(zeros_res, mut allocs)!
			write_logit:     nc_pi_upload_f32(zeros_res, mut allocs)!
			retention_logit: nc_pi_upload_f32(zeros_res, mut allocs)!
		}
		attention_norm:       nc_pi_upload_f16(ones_h, mut allocs)!
		dsa_wq:               nc_pi_dense_lin(q_heads * hd, h, 10, mut allocs)!
		dsa_wk:               nc_pi_dense_lin(kv_heads * hd, h, 11, mut allocs)!
		dsa_wv:               nc_pi_dense_lin(kv_heads * hd, h, 12, mut allocs)!
		dsa_wo:               nc_pi_dense_lin(h, q_heads * hd, 13, mut allocs)!
		dsa_idx_q_input_norm: nc_pi_upload_f16(ones_h, mut allocs)!
		dsa_idx_wq_b:         nc_pi_dense_lin(dsa_nh * dsa_hd, h, 14, mut allocs)!
		dsa_idx_wk:           nc_pi_dense_lin(dsa_hd, h, 15, mut allocs)!
		dsa_idx_k_norm_w:     nc_pi_upload_f16(ones_dsa, mut allocs)!
		dsa_idx_k_norm_b:     nc_pi_upload_f16(zeros_dsa, mut allocs)!
		dsa_idx_weights_proj: nc_pi_dense_lin(dsa_nh, h, 16, mut allocs)!
	}

	mtp_layer := NemoChonkLayerWeights{
		attention_norm:       nc_pi_upload_f16(ones_h, mut allocs)!
		ffn_norm:             nc_pi_upload_f16(ones_h, mut allocs)!
		dsa_wq:               nc_pi_dense_lin(q_heads * hd, h, 20, mut allocs)!
		dsa_wk:               nc_pi_dense_lin(kv_heads * hd, h, 21, mut allocs)!
		dsa_wv:               nc_pi_dense_lin(kv_heads * hd, h, 22, mut allocs)!
		dsa_wo:               nc_pi_dense_lin(h, q_heads * hd, 23, mut allocs)!
		dsa_idx_q_input_norm: nc_pi_upload_f16(ones_h, mut allocs)!
		dsa_idx_wq_b:         nc_pi_dense_lin(dsa_nh * dsa_hd, h, 24, mut allocs)!
		dsa_idx_wk:           nc_pi_dense_lin(dsa_hd, h, 25, mut allocs)!
		dsa_idx_k_norm_w:     nc_pi_upload_f16(ones_dsa, mut allocs)!
		dsa_idx_k_norm_b:     nc_pi_upload_f16(zeros_dsa, mut allocs)!
		dsa_idx_weights_proj: nc_pi_dense_lin(dsa_nh, h, 26, mut allocs)!
		dense_w1:             nc_pi_dense_lin(inter, h, 27, mut allocs)!
		dense_w2:             nc_pi_dense_lin(h, inter, 28, mut allocs)!
	}

	embed := nc_pi_dense_lin(vocab, h, 30, mut allocs)!
	out_lin := nc_pi_dense_lin(vocab, h, 31, mut allocs)!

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
				final_norm:             nc_pi_upload_f16(ones_h, mut allocs)!
				output_lin:             out_lin
				wide_res_readout_logit: nc_pi_upload_f32(zeros_res, mut allocs)!
				layers:                 layers
				mtp:                    NemoChonkMtpWeights{
					active:     true
					mtp_norm_h: nc_pi_upload_f16(ones_h, mut allocs)!
					mtp_norm_e: nc_pi_upload_f16(ones_h, mut allocs)!
					mtp_linear: nc_pi_dense_lin(h, h * 2, 32, mut allocs)!
					mtp_norm:   nc_pi_upload_f16(ones_h, mut allocs)!
					layer:      mtp_layer
				}
			}
			gdp:     NcGdpState{ max_slots: max_slots }
			dsa:     NcDsaState{
				dsa_kv_lens:     []int{len: max_slots, init: 0}
				mtp_dsa_kv_lens: []int{len: max_slots, init: 0}
			}
			slots:   NcSlotsState{
				saved_dsa_kv_lens:     []int{len: max_slots, init: 0}
				saved_mtp_dsa_kv_lens: []int{len: max_slots, init: 0}
				stage_slot_valid:      []bool{len: max_slots, init: false}
				verify_slot_stride:    []int{len: max_slots, init: 0}
				verify_slot_toks:      [][]u32{len: max_slots}
				proj_keep_slot_stride: []int{len: max_slots, init: 0}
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

fn test_nemochonk_mtp_prefix_restore_prefill_invariant_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut allocs := []voidptr{}
	mut mdl := nc_pi_build_model_pos(2, 64, mut allocs) or { panic(err) }
	defer {
		mdl.free_nemochonk_resources()
		for p in allocs {
			cuda.free_device(p)
		}
	}
	ps := 4
	pf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3, 4, 5, 6, 7, 8]
		positions:   [i32(0), 1, 2, 3, 4, 5, 6, 7]
		slot_ids:    [i32(0)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert pf.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[0] == 8
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 7
	assert mdl.nc.slots.pending_mtp_valid[0] && mdl.nc.slots.pending_mtp_pos[0] == 7

	// Capture a page pair whose last page carries a one-row MTP tail + pending hidden.
	mdl.capture_nc_prefix_pages(0, [10, 11], ps) or { panic(err) }
	raw11 := mdl.export_nc_kv_page_bytes(11) or { panic(err) }
	assert int(nc_get_u32_le(raw11, 36)) == ps - 1
	assert nc_get_u32_le(raw11, 40) == nc_dsa_page_flag_pending_mtp_h

	// Seed stale slot-1 verify/proj-keep/saved markers to prove the restore clears them.
	mdl.nc.slots.stage_slot_valid[1] = true
	mdl.nc.slots.verify_slot_stride[1] = 4
	mdl.nc.slots.proj_keep_slot_stride[1] = 4
	mdl.nc.slots.verify_slot_toks[1] = [u32(1), 2]
	mdl.nc.slots.saved_dsa_kv_lens[1] = 123
	mdl.nc.slots.saved_mtp_dsa_kv_lens[1] = 122

	// Restore into slot 1 and verify both MTP lengths and the full verify-state clear.
	mdl.restore_nc_prefix_pages(1, [10, 11], ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[1] == 8
	assert mdl.nc.dsa.mtp_dsa_kv_lens[1] == 7
	assert mdl.nc.slots.pending_mtp_valid[1] && mdl.nc.slots.pending_mtp_pos[1] == 7
	assert !mdl.nc.slots.stage_slot_valid[1]
	assert mdl.nc.slots.verify_slot_stride[1] == 0
	assert mdl.nc.slots.proj_keep_slot_stride[1] == 0
	assert mdl.nc.slots.verify_slot_toks[1].len == 0
	assert mdl.nc.slots.saved_dsa_kv_lens[1] == 0
	assert mdl.nc.slots.saved_mtp_dsa_kv_lens[1] == 0

	// Prefix restore followed by multi-token prefill must advance MTP in lockstep.
	cf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(9), 10, 11]
		positions:   [i32(8), 9, 10]
		slot_ids:    [i32(1)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert cf.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[1] == 11
	assert mdl.nc.dsa.mtp_dsa_kv_lens[1] == 10
	assert mdl.nc.slots.pending_mtp_valid[1] && mdl.nc.slots.pending_mtp_pos[1] == 10
	dr := mdl.propose_nemochonk_mtp_draft(u32(cf.next_tokens[0]), 2, 1) or { panic(err) }
	assert dr.len == 2
	assert mdl.nc.dsa.mtp_dsa_kv_lens[1] == 11
	assert mdl.nc.telemetry.mtp_desync_skips == 0

	// Full-page MTP coverage: propose once so mtp==dsa, capture, restore, prefill.
	pr0 := mdl.propose_nemochonk_mtp_draft(u32(pf.next_tokens[0]), 1, 0) or { panic(err) }
	assert pr0.len == 1
	assert mdl.nc.dsa.mtp_dsa_kv_lens[0] == 8 && !mdl.nc.slots.pending_mtp_valid[0]
	mdl.capture_nc_prefix_pages(0, [20, 21], ps) or { panic(err) }
	raw21 := mdl.export_nc_kv_page_bytes(21) or { panic(err) }
	assert int(nc_get_u32_le(raw21, 36)) == ps
	assert nc_get_u32_le(raw21, 40) == 0
	mdl.restore_nc_prefix_pages(1, [20, 21], ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[1] == 8 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 8
	assert !mdl.nc.slots.pending_mtp_valid[1]
	cf2 := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(3), 4, 5]
		positions:   [i32(8), 9, 10]
		slot_ids:    [i32(1)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert cf2.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[1] == 11 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 10
	assert mdl.nc.slots.pending_mtp_valid[1] && mdl.nc.slots.pending_mtp_pos[1] == 10
	dr2 := mdl.propose_nemochonk_mtp_draft(u32(cf2.next_tokens[0]), 2, 1) or { panic(err) }
	assert dr2.len == 2 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 11 && mdl.nc.telemetry.mtp_desync_skips == 0

	// Full-page restore followed by a stride=1 decode also advances consistently.
	mdl.restore_nc_prefix_pages(1, [20, 21], ps) or { panic(err) }
	assert mdl.nc.dsa.dsa_kv_lens[1] == 8 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 8
	dc := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(7)]
		positions:   [i32(8)]
		slot_ids:    [i32(1)]
		is_prefill:  false
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert dc.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[1] == 9 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 8
	assert mdl.nc.slots.pending_mtp_valid[1] && mdl.nc.slots.pending_mtp_pos[1] == 8
	dr3 := mdl.propose_nemochonk_mtp_draft(u32(dc.next_tokens[0]), 1, 1) or { panic(err) }
	assert dr3.len == 1 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 9 && mdl.nc.telemetry.mtp_desync_skips == 0

	// Capture fails closed for a partial page with no pending hidden.
	mdl.nc.dsa.mtp_dsa_kv_lens[0] = 7
	mdl.nc.slots.pending_mtp_valid[0] = false
	mut cap_err := ''
	mdl.capture_nc_prefix_pages(0, [30, 31], ps) or { cap_err = err.msg() }
	assert cap_err.contains('pending_mtp_h'), 'expected pending_mtp_h guard, got: ${cap_err}'

	// A legacy cached page with a one-row MTP tail but flag=0 must be rejected on
	// restore (not silently restored into a permanent desync), leaving the slot clean.
	pend_h_bytes := nc_mtp_pending_h_bytes(&mdl.manifest.cfg)
	assert pend_h_bytes > 0 && raw11.len > int(pend_h_bytes)
	mut legacy11 := raw11[..raw11.len - int(pend_h_bytes)].clone()
	nc_put_u32_le(mut legacy11, 40, u32(0))
	mdl.import_nc_kv_page_bytes(12, legacy11) or { panic(err) }
	mdl.nc.slots.stage_slot_valid[1] = true
	mdl.nc.slots.verify_slot_stride[1] = 4
	mut rest_err := ''
	mdl.restore_nc_prefix_pages(1, [10, 12], ps) or { rest_err = err.msg() }
	assert rest_err.contains('MTP KV coverage desync'), 'expected desync guard, got: ${rest_err}'
	assert mdl.nc.dsa.dsa_kv_lens[1] == 0 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 0
	assert !mdl.nc.slots.pending_mtp_valid[1]
	assert !mdl.nc.slots.stage_slot_valid[1]
	assert mdl.nc.slots.verify_slot_stride[1] == 0 && mdl.nc.slots.proj_keep_slot_stride[1] == 0

	// Scheduler fallback after a rejected restore: clean re-prefill + draft work.
	rf := mdl.run_nemochonk_forward(&infra.ForwardBatch{
		token_ids:   [u32(1), 2, 3, 4, 5, 6, 7, 8]
		positions:   [i32(0), 1, 2, 3, 4, 5, 6, 7]
		slot_ids:    [i32(1)]
		is_prefill:  true
		temperature: 0.0
		top_k:       1
		top_p:       1.0
		rep_penalty: 1.0
	}) or { panic(err) }
	assert rf.next_tokens.len == 1
	assert mdl.nc.dsa.dsa_kv_lens[1] == 8 && mdl.nc.dsa.mtp_dsa_kv_lens[1] == 7
	rd := mdl.propose_nemochonk_mtp_draft(u32(rf.next_tokens[0]), 2, 1) or { panic(err) }
	assert rd.len == 2 && mdl.nc.telemetry.mtp_desync_skips == 0
}
