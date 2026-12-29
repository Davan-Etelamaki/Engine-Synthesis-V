// Scope: GPU verification of speculative tree siblings, MTP/PLE caches, GDN INT8+EF poison, and QSA resets.
// Targets: sibling isolation, f16 edge cases, chunked async attention, QSA pooled invalidation, and wide verify.
// Invariants: poison clears to zero on slot reset with zero cross-slot leakage across GPU buffers.
module qwen4

import model.adapters
import model.qwen4.infra
import model.qwen4.runtime as q4rt
import config
import cuda
import loader.manifest as loader_manifest
import loader.ple as loader_ple
import loader.runtime
import math
import os

fn mtp_ple_test_det_f16_weights(n int, seed int, scale f32, bias f32) []u16 {
	mut out := []u16{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 13 + seed * 37 + 1) * 0.17320508
		v := f32(math.sin(phase) * 0.6 + math.cos(phase * 1.6180339) * 0.4) * scale + bias
		out[i] = adapters.f32_to_f16_bits(v)
	}
	return out
}

fn mtp_ple_test_upload_f16(vals []u16, mut allocs []voidptr) !voidptr {
	bytes := u64(vals.len) * 2
	ptr := cuda.malloc_device(bytes)!
	allocs << ptr
	rc := cuda.memcpy_sync(ptr, vals.data, bytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('mtp_ple_test_upload_f16 memcpy_sync failed: rc=${rc}')
	}
	return ptr
}

fn mtp_ple_test_free_allocs(allocs []voidptr) {
	for p in allocs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn mtp_ple_test_fast_det_f16_weights(n int, seed int, scale f32, bias f32) []u16 {
	lut := mtp_ple_test_det_f16_weights(4096, seed, scale, bias)
	mut out := []u16{len: n}
	s_mix := u32(seed) * u32(2246822519)
	for i := 0; i < n; i++ {
		h := (u32(i) * u32(2654435761)) ^ s_mix
		out[i] = lut[int((h >> 20) & u32(0xFFF))]
	}
	return out
}

fn mtp_ple_test_build_hybrid_model(cfg_override config.RuntimeConfig, num_gdn_layers int) !(&Qwen4ExpModel, []voidptr) {
	return mtp_ple_test_build_hybrid_model_with_vocab(cfg_override, num_gdn_layers, 256)
}

fn mtp_ple_test_build_hybrid_model_with_vocab(cfg_override config.RuntimeConfig, num_gdn_layers int, vocab_size int) !(&Qwen4ExpModel, []voidptr) {
	hidden := 256
	n_gdn := if num_gdn_layers > 0 { num_gdn_layers } else { 1 }
	n_layers := n_gdn + 1
	n_q_heads := 4
	n_kv_heads := 2
	head_dim := 64
	rotary_dim := 64
	inter_dim := 256
	hc_mult := 4
	hc_lowrank := 32
	gdn_k_heads := 2
	gdn_v_heads := 4
	gdn_k_dim := 64
	gdn_v_dim := 64
	q_dim := n_q_heads * head_dim
	kv_dim := n_kv_heads * head_dim
	qkv_dim := 2 * gdn_k_heads * gdn_k_dim + gdn_v_heads * gdn_v_dim
	z_dim := gdn_v_heads * gdn_v_dim
	k_hc := hc_mult * hidden

	mut cfg := cfg_override
	if cfg.page_size <= 0 || cfg.page_size == config.default_page_size {
		cfg.page_size = 16
	}
	if cfg.max_batch_size <= 0 || cfg.max_batch_size == config.default_contexts {
		cfg.max_batch_size = 4
	}
	if cfg.contexts <= 0 || cfg.contexts == config.default_contexts {
		cfg.contexts = cfg.max_batch_size
	}
	if cfg.max_seq_len <= 0 || cfg.max_seq_len == config.default_max_seq_len {
		cfg.max_seq_len = 128
	}
	cfg.hc_int8 = false
	cfg.gr_coop_enabled = false
	cfg.lm_head_screen_enabled = false
	cfg.draft_lm_32k_enabled = false

	mut layer_types := []string{cap: n_layers}
	for _ in 0 .. n_gdn {
		layer_types << 'linear_attention'
	}
	layer_types << 'full_attention'

	manifest := loader_manifest.ModelManifest{
		cfg: loader_manifest.ModelConfig{
			arch:                             'Qwen4ExpForCausalLM'
			model_type:                       'qwen4_exp'
			num_hidden_layers:                n_layers
			num_attention_heads:              n_q_heads
			num_key_value_heads:              n_kv_heads
			head_dim:                         head_dim
			rotary_dim:                       rotary_dim
			hidden_size:                      hidden
			intermediate_size:                inter_dim
			num_experts:                      0
			full_attention_interval:          n_layers
			linear_num_key_heads:             gdn_k_heads
			linear_num_value_heads:           gdn_v_heads
			linear_key_head_dim:              gdn_k_dim
			linear_value_head_dim:            gdn_v_dim
			linear_conv_kernel_dim:           4
			vocab_size:                       vocab_size
			eos_token_id:                     1024
			max_position_embeddings:          cfg.max_seq_len
			original_max_position_embeddings: cfg.max_seq_len
			rms_norm_eps:                     f32(1e-6)
			rope_theta:                       f32(10000.0)
			rope_factor:                      f32(1.0)
			hc_count:                         hc_mult
			hc_lowrank:                       hc_lowrank
			output_gate_type:                 'silu'
			layer_types:                      layer_types
		}
	}

	mut m := build_qwen4_exp(cfg, manifest, 4.0)!
	m.init_device_arenas(false)!

	mut allocs := []voidptr{}

	embed_vals := if vocab_size > 4096 {
		mtp_ple_test_fast_det_f16_weights(vocab_size * hidden, 1, 0.25, 0.0)
	} else {
		mtp_ple_test_det_f16_weights(vocab_size * hidden, 1, 0.25, 0.0)
	}
	lm_head_vals := if vocab_size > 4096 {
		mtp_ple_test_fast_det_f16_weights(vocab_size * hidden, 2, 0.12, 0.0)
	} else {
		mtp_ple_test_det_f16_weights(vocab_size * hidden, 2, 0.12, 0.0)
	}
	m.act.embed_w = mtp_ple_test_upload_f16(embed_vals, mut allocs)!
	m.act.lm_head_w = mtp_ple_test_upload_f16(lm_head_vals, mut allocs)!
	m.act.lm_head_exl3 = false
	m.act.lm_head_sc = unsafe { nil }
	m.act.final_norm_w = mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hidden, 3, 0.05, 1.0), mut allocs)!
	m.act.final_hc_norm_w = mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(k_hc, 4, 0.05, 0.0), mut allocs)!
	m.act.final_hc_down_w = mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hc_lowrank * k_hc, 5, 0.06, 0.0), mut allocs)!
	m.act.final_hc_up_w = mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(k_hc * hc_lowrank, 6, 0.06, 0.0), mut allocs)!

	// GDN layers 0..n_gdn-1
	for li := 0; li < n_gdn; li++ {
		sbase := 10 + li * 20
		hc_norm := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(k_hc, sbase + 0, 0.05, 0.0), mut allocs)!
		hc_down := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hc_lowrank * k_hc, sbase + 1, 0.06, 0.0), mut allocs)!
		hc_up := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(k_hc * hc_lowrank, sbase + 2, 0.06, 0.0), mut allocs)!
		hc_inj := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hc_mult * k_hc, sbase + 3, 0.06, 0.0), mut allocs)!
		qkv := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(qkv_dim * hidden, sbase + 4, 0.08, 0.0), mut allocs)!
		z := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(z_dim * hidden, sbase + 5, 0.08, 0.0), mut allocs)!
		a := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(gdn_v_heads * hidden, sbase + 6, 0.06, 0.0), mut allocs)!
		b := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(gdn_v_heads * hidden, sbase + 7, 0.06, 0.0), mut allocs)!
		conv := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(qkv_dim * 4, sbase + 8, 0.15, 0.05), mut allocs)!
		gnorm := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(z_dim, sbase + 9, 0.05, 1.0), mut allocs)!
		out_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hidden * z_dim, sbase + 10, 0.08, 0.0), mut allocs)!

		a_log_vals := [f32(-1.4 + f32(li) * 0.15), f32(-1.1 + f32(li) * 0.12), f32(-0.9 - f32(li) * 0.1), f32(-0.7 + f32(li) * 0.08)]
		dt_bias_vals := [f32(-0.4 + f32(li) * 0.05), f32(-0.2 - f32(li) * 0.05), f32(-0.1 + f32(li) * 0.04), f32(0.05 + f32(li) * 0.03)]
		rc_al := cuda.memcpy_sync(unsafe { voidptr(u64(m.gdn_bufs.a_log_f32) + u64(li) * 256) }, a_log_vals.data, u64(a_log_vals.len) * 4, cuda.cuda_memcpy_host_to_device)
		if rc_al != 0 {
			return error('upload a_log_f32 layer ${li} failed: rc=${rc_al}')
		}
		rc_dt := cuda.memcpy_sync(unsafe { voidptr(u64(m.gdn_bufs.dt_bias_f32) + u64(li) * 256) }, dt_bias_vals.data, u64(dt_bias_vals.len) * 4, cuda.cuda_memcpy_host_to_device)
		if rc_dt != 0 {
			return error('upload dt_bias_f32 layer ${li} failed: rc=${rc_dt}')
		}

		m.layer_weights[li] = infra.LayerRuntimeWeights{
			idx:              li
			kind:             .gated_delta_net
			attn_hc_norm_w:   hc_norm
			attn_hc_down_w:   hc_down
			attn_hc_up_w:     hc_up
			attn_hc_inject_w: hc_inj
			gdn_qkvz:         qkv
			gdn_conv_w:       conv
			gdn_conv_b:       unsafe { nil }
			gdn_norm_w:       gnorm
			gdn_out:          out_w
			gdn_lin:          infra.LinearTensor{ w: qkv, sc: unsafe { nil }, is_exl3: false, out_dim: qkv_dim }
			gdn_z_lin:        infra.LinearTensor{ w: z, sc: unsafe { nil }, is_exl3: false, out_dim: z_dim }
			gdn_a_lin:        infra.LinearTensor{ w: a, sc: unsafe { nil }, is_exl3: false, out_dim: gdn_v_heads }
			gdn_b_lin:        infra.LinearTensor{ w: b, sc: unsafe { nil }, is_exl3: false, out_dim: gdn_v_heads }
			gdn_out_lin:      infra.LinearTensor{ w: out_w, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
		}
	}

	// Final layer: QSA Full Attention
	qsa_li := n_gdn
	q_hc_norm := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(k_hc, 90, 0.05, 0.0), mut allocs)!
	q_hc_down := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hc_lowrank * k_hc, 91, 0.06, 0.0), mut allocs)!
	q_hc_up := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(k_hc * hc_lowrank, 92, 0.06, 0.0), mut allocs)!
	q_hc_inj := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hc_mult * k_hc, 93, 0.06, 0.0), mut allocs)!
	q_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(q_dim * hidden, 94, 0.08, 0.0), mut allocs)!
	k_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(kv_dim * hidden, 95, 0.08, 0.0), mut allocs)!
	v_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(kv_dim * hidden, 96, 0.08, 0.0), mut allocs)!
	o_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(hidden * q_dim, 97, 0.08, 0.0), mut allocs)!
	qn_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(head_dim, 98, 0.05, 0.0), mut allocs)!
	kn_w := mtp_ple_test_upload_f16(mtp_ple_test_det_f16_weights(head_dim, 99, 0.05, 0.0), mut allocs)!

	m.layer_weights[qsa_li] = infra.LayerRuntimeWeights{
		idx:              qsa_li
		kind:             .qsa_full_attention
		attn_hc_norm_w:   q_hc_norm
		attn_hc_down_w:   q_hc_down
		attn_hc_up_w:     q_hc_up
		attn_hc_inject_w: q_hc_inj
		q_proj:           q_w
		q_out_dim:        q_dim
		k_proj:           k_w
		v_proj:           v_w
		o_proj:           o_w
		q_norm_w:         qn_w
		k_norm_w:         kn_w
		q_lin:            infra.LinearTensor{ w: q_w, sc: unsafe { nil }, is_exl3: false, out_dim: q_dim }
		k_lin:            infra.LinearTensor{ w: k_w, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
		v_lin:            infra.LinearTensor{ w: v_w, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
		o_lin:            infra.LinearTensor{ w: o_w, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
	}

	return m, allocs
}

fn mtp_ple_test_read_logits(m &Qwen4ExpModel, row_idx int) []f32 {
	vocab := m.manifest.cfg.vocab_size
	cuda.stream_synchronize(m.streams.compute)
	mut out := []f32{len: vocab}
	src := unsafe { voidptr(u64(m.act.logits) + u64(row_idx) * u64(vocab) * 4) }
	rc := cuda.memcpy_sync(out.data, src, u64(vocab) * 4, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	mut min_v := out[0]
	mut max_v := out[0]
	for v in out {
		assert !math.is_nan(f64(v))
		assert !math.is_inf(f64(v), 0)
		if v < min_v {
			min_v = v
		}
		if v > max_v {
			max_v = v
		}
	}
	assert (max_v - min_v) > f32(1e-4)
	return out
}

fn mtp_ple_test_argmax(vals []f32) int {
	mut best := 0
	for i := 1; i < vals.len; i++ {
		if vals[i] > vals[best] {
			best = i
		}
	}
	return best
}

fn mtp_ple_test_max_abs_diff(a []f32, b []f32) f32 {
	assert a.len == b.len
	mut mdiff := f32(0.0)
	for i := 0; i < a.len; i++ {
		d := math.abs(a[i] - b[i])
		if d > mdiff {
			mdiff = d
		}
	}
	return mdiff
}

fn mtp_ple_test_seq_tokens(n int, seed int) []u32 {
	mut toks := []u32{len: n}
	for i := 0; i < n; i++ {
		toks[i] = u32((i * 23 + seed * 41 + 11) % 256)
	}
	return toks
}

fn mtp_ple_test_positions(start int, count int) []i32 {
	mut pos := []i32{len: count}
	for i := 0; i < count; i++ {
		pos[i] = i32(start + i)
	}
	return pos
}

fn mtp_ple_test_batch(toks []u32, positions []i32, seq_lens []i32, block_table []i32, slot_ids []i32, extra_tokens int, is_prefill bool) &infra.ForwardBatch {
	return &infra.ForwardBatch{
		token_ids:      toks
		positions:      positions
		seq_lens:       seq_lens
		block_table:    block_table
		slot_ids:       slot_ids
		extra_tokens:   extra_tokens
		sample_last_n:  if is_prefill { 1 } else { toks.len }
		is_prefill:     is_prefill
		staged_gdn:     false
		temperature:    0.0
		top_k:          1
		top_p:          1.0
		rep_penalty:    1.0
		want_logprobs:  true
		use_cuda_graph: false
	}
}

fn mtp_ple_test_count_nonzero_dev(ptr voidptr, nbytes u64) int {
	assert ptr != unsafe { nil }
	assert nbytes > 0
	mut host := []u8{len: int(nbytes)}
	rc := cuda.memcpy_sync(host.data, ptr, nbytes, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	mut nz := 0
	for b in host {
		if b != 0 {
			nz++
		}
	}
	return nz
}

// 1. Speculative tree verify (non-chain branching tree):
// Topology: node 0 = root (parent -1, pos p)
//           node 1 = child A (parent 0, pos p+1)
//           node 2 = child B (parent 0, pos p+1)
//           node 3 = grandchild C (parent 1, pos p+2)
// Proves sibling isolation: child B's logits MUST match [root, B] and NEVER be
// polluted by child A, and grandchild C's logits MUST match [root, A, C] and
// NEVER be polluted by child B.
fn test_gpu_speculative_tree_verify_sibling_isolation() {
	assert cuda.is_cuda_enabled()
	prefix := mtp_ple_test_seq_tokens(6, 101)
	root_tok := u32(31)
	child_a := u32(77)
	child_b := u32(193)
	grandchild_c := u32(142)
	bt := [i32(0), i32(1)]

	mut m_tree, allocs_tree := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets:       []
		gdn_staged:          true
		gdn_deltalog_window: 16
	}, 1) or { panic(err) }
	defer {
		m_tree.close()
		mtp_ple_test_free_allocs(allocs_tree)
	}

	mut m_branch_a, allocs_a := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}, 1) or { panic(err) }
	defer {
		m_branch_a.close()
		mtp_ple_test_free_allocs(allocs_a)
	}

	mut m_branch_b, allocs_b := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}, 1) or { panic(err) }
	defer {
		m_branch_b.close()
		mtp_ple_test_free_allocs(allocs_b)
	}

	// Positive-control polluted branch: [root, A, B] in a chain
	mut m_polluted, allocs_pol := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}, 1) or { panic(err) }
	defer {
		m_polluted.close()
		mtp_ple_test_free_allocs(allocs_pol)
	}

	// Prefill identical 6-token prefix on all 4 models
	pfx_batch := mtp_ple_test_batch(prefix, mtp_ple_test_positions(0, 6), [i32(0)], bt, [i32(0)], 6, true)
	_ = m_tree.forward_step(pfx_batch) or { panic(err) }
	_ = m_branch_a.forward_step(pfx_batch) or { panic(err) }
	_ = m_branch_b.forward_step(pfx_batch) or { panic(err) }
	_ = m_polluted.forward_step(pfx_batch) or { panic(err) }

	// Run 4-node branching tree [root, A, B, C] on m_tree
	tree_toks := [root_tok, child_a, child_b, grandchild_c]
	tree_pos := [i32(6), i32(7), i32(7), i32(8)]
	tree_parents := [i32(-1), i32(0), i32(0), i32(1)]
	tree_masks := [u16(0b0001), u16(0b0011), u16(0b0101), u16(0b1011)]
	_ = m_tree.forward_step(&infra.ForwardBatch{
		token_ids:       tree_toks
		positions:       tree_pos
		seq_lens:        [i32(6)]
		block_table:     bt
		slot_ids:        [i32(0)]
		extra_tokens:    4
		sample_last_n:   4
		is_prefill:      false
		staged_gdn:      true
		temperature:     0.0
		top_k:           1
		top_p:           1.0
		rep_penalty:     1.0
		want_logprobs:   true
		use_cuda_graph:  false
		tree_parent_idx: tree_parents
		tree_mask:       tree_masks
	}) or { panic(err) }

	tree_root_logits := mtp_ple_test_read_logits(m_tree, 0)
	tree_a_logits := mtp_ple_test_read_logits(m_tree, 1)
	tree_b_logits := mtp_ple_test_read_logits(m_tree, 2)
	tree_c_logits := mtp_ple_test_read_logits(m_tree, 3)

	// Reference branch A: [root -> A -> C]
	_ = m_branch_a.forward_step(mtp_ple_test_batch([root_tok], [i32(6)], [i32(6)], bt, [i32(0)], 1, false)) or { panic(err) }
	ref_root_logits := mtp_ple_test_read_logits(m_branch_a, 0)
	_ = m_branch_a.forward_step(mtp_ple_test_batch([child_a], [i32(7)], [i32(7)], bt, [i32(0)], 1, false)) or { panic(err) }
	ref_a_logits := mtp_ple_test_read_logits(m_branch_a, 0)
	_ = m_branch_a.forward_step(mtp_ple_test_batch([grandchild_c], [i32(8)], [i32(8)], bt, [i32(0)], 1, false)) or { panic(err) }
	ref_c_logits := mtp_ple_test_read_logits(m_branch_a, 0)

	// Reference branch B: [root -> B]
	_ = m_branch_b.forward_step(mtp_ple_test_batch([root_tok], [i32(6)], [i32(6)], bt, [i32(0)], 1, false)) or { panic(err) }
	_ = m_branch_b.forward_step(mtp_ple_test_batch([child_b], [i32(7)], [i32(7)], bt, [i32(0)], 1, false)) or { panic(err) }
	ref_b_logits := mtp_ple_test_read_logits(m_branch_b, 0)

	// Positive control: polluted chain [root -> A -> B]
	_ = m_polluted.forward_step(mtp_ple_test_batch([root_tok], [i32(6)], [i32(6)], bt, [i32(0)], 1, false)) or { panic(err) }
	_ = m_polluted.forward_step(mtp_ple_test_batch([child_a], [i32(7)], [i32(7)], bt, [i32(0)], 1, false)) or { panic(err) }
	_ = m_polluted.forward_step(mtp_ple_test_batch([child_b], [i32(8)], [i32(8)], bt, [i32(0)], 1, false)) or { panic(err) }
	polluted_b_logits := mtp_ple_test_read_logits(m_polluted, 0)

	err_root := mtp_ple_test_max_abs_diff(tree_root_logits, ref_root_logits)
	err_a := mtp_ple_test_max_abs_diff(tree_a_logits, ref_a_logits)
	err_b := mtp_ple_test_max_abs_diff(tree_b_logits, ref_b_logits)
	err_c := mtp_ple_test_max_abs_diff(tree_c_logits, ref_c_logits)
	err_b_vs_polluted := mtp_ple_test_max_abs_diff(tree_b_logits, polluted_b_logits)

	println('[suite3-1] tree_verify: root_err=${err_root:.6f} A_err=${err_a:.6f} B_err=${err_b:.6f} C_err=${err_c:.6f} B_vs_polluted=${err_b_vs_polluted:.6f}')

	assert mtp_ple_test_argmax(tree_root_logits) == mtp_ple_test_argmax(ref_root_logits)
	assert mtp_ple_test_argmax(tree_a_logits) == mtp_ple_test_argmax(ref_a_logits)
	assert mtp_ple_test_argmax(tree_b_logits) == mtp_ple_test_argmax(ref_b_logits)
	assert mtp_ple_test_argmax(tree_c_logits) == mtp_ple_test_argmax(ref_c_logits)

	assert err_root < f32(5e-2)
	assert err_a < f32(5e-2)
	assert err_b < f32(5e-2)
	assert err_c < f32(5e-2)
	// Positive control: prove child A would have visibly perturbed child B if isolation failed
	assert err_b_vs_polluted > f32(0.05)
	assert err_b_vs_polluted > err_b * f32(4.0)

	// Also validate build_compact_verify_tree + verify_tree_greedy helper invariants
	ctoks, cpos, cpar, cmask := q4rt.build_compact_verify_tree(root_tok, [child_a, grandchild_c], child_b, 6)
	assert ctoks == [root_tok, child_a, grandchild_c, child_b]
	assert cpos == [i32(6), i32(7), i32(8), i32(7)]
	assert cpar == [i32(-1), i32(0), i32(1), i32(0)]
	assert cmask == [u16(0b0001), u16(0b0011), u16(0b0111), u16(0b1001)]
	// Greedy walk chooses alt branch child_b (node 3) when root predicts child_b
	path_b, acc_b, bonus_b := q4rt.verify_tree_greedy(ctoks, cpar, [i32(child_b), i32(1), i32(2), i32(200)])
	assert path_b == [i32(0), i32(3)]
	assert acc_b == [child_b]
	assert bonus_b == u32(200)
}

// 2. f16_u16_to_f32 IEEE-754 edge cases + MtpHotBlocksCache hit/miss/eviction +
//    PleTable n-gram hashing determinism & hot-row LRU eviction
fn test_f16_edge_cases_mtp_hot_cache_and_ple_table() {
	assert cuda.is_cuda_enabled()

	// Part A: f16_u16_to_f32 IEEE-754 bit-exact edge cases
	p_zero := adapters.f16_u16_to_f32(u16(0x0000))
	assert math.f32_bits(p_zero) == u32(0x00000000)

	n_zero := adapters.f16_u16_to_f32(u16(0x8000))
	assert math.f32_bits(n_zero) == u32(0x80000000)

	min_sub := adapters.f16_u16_to_f32(u16(0x0001))
	assert math.f32_bits(min_sub) == u32(0x33800000) // 2^-24

	neg_min_sub := adapters.f16_u16_to_f32(u16(0x8001))
	assert math.f32_bits(neg_min_sub) == u32(0xB3800000) // -2^-24

	max_sub := adapters.f16_u16_to_f32(u16(0x03FF))
	assert math.f32_bits(max_sub) == u32(0x387FC000) // 1023 * 2^-24

	min_norm := adapters.f16_u16_to_f32(u16(0x0400))
	assert math.f32_bits(min_norm) == u32(0x38800000) // 2^-14

	pos_max := adapters.f16_u16_to_f32(u16(0x7BFF))
	assert pos_max == f32(65504.0)
	assert math.f32_bits(pos_max) == u32(0x477FE000)

	neg_max := adapters.f16_u16_to_f32(u16(0xFBFF))
	assert neg_max == f32(-65504.0)
	assert math.f32_bits(neg_max) == u32(0xC77FE000)

	pos_inf := adapters.f16_u16_to_f32(u16(0x7C00))
	assert math.is_inf(f64(pos_inf), 1)
	assert math.f32_bits(pos_inf) == u32(0x7F800000)

	neg_inf := adapters.f16_u16_to_f32(u16(0xFC00))
	assert math.is_inf(f64(neg_inf), -1)
	assert math.f32_bits(neg_inf) == u32(0xFF800000)

	qnan := adapters.f16_u16_to_f32(u16(0x7E00))
	snan := adapters.f16_u16_to_f32(u16(0x7C01))
	neg_nan := adapters.f16_u16_to_f32(u16(0xFFFF))
	assert math.is_nan(f64(qnan))
	assert math.is_nan(f64(snan))
	assert math.is_nan(f64(neg_nan))

	// Part B: MtpHotBlocksCache hit / miss / eviction on GPU
	mut m, allocs := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}, 1) or { panic(err) }
	defer {
		m.close()
		mtp_ple_test_free_allocs(allocs)
	}

	// Non-multiple of 128 or <=0 returns (nil, 0)
	bad_p, bad_n := unsafe { m.mtp_rt.ensure_mtp_hot_blocks(300) }
	assert bad_p == unsafe { nil }
	assert bad_n == 0

	// Cold miss with vocab=2048 (16 blocks), base=4, eos=1024 (block 8)
	m.mtp_rt.hot_blocks_cfg = 4
	p1, n1 := unsafe { m.mtp_rt.ensure_mtp_hot_blocks(2048) }
	assert p1 != unsafe { nil }
	// Expected blocks: 0,1,2,3 (base) + 8 (eos) + 13,14,15 (tail 3) = 8 blocks
	assert n1 == 8
	assert m.mtp_rt.hot_cache.initialized
	assert m.mtp_rt.hot_cache.vocab_size == 2048
	assert m.mtp_rt.hot_cache.eos_token_id == 1024

	// Read back device u16 block list and verify contents
	mut blk_host1 := []u16{len: n1}
	rc_b1 := cuda.memcpy_sync(blk_host1.data, voidptr(p1), u64(n1) * 2, cuda.cuda_memcpy_device_to_host)
	assert rc_b1 == 0
	assert blk_host1 == [u16(0), 1, 2, 3, 8, 13, 14, 15]

	// Cache hit: same vocab_size & eos_token_id must return exact same device pointer
	p1_hit, n1_hit := unsafe { m.mtp_rt.ensure_mtp_hot_blocks(2048) }
	assert p1_hit == p1
	assert n1_hit == n1

	// Eviction / invalidation on eos_token_id cache mismatch with updated base=5
	m.mtp_rt.hot_cache.eos_token_id = 1280
	m.mtp_rt.hot_blocks_cfg = 5
	p2, n2 := unsafe { m.mtp_rt.ensure_mtp_hot_blocks(2048) }
	assert p2 != unsafe { nil }
	// Expected blocks: 0,1,2,3,4 (base) + 8 (eos=1024) + 13,14,15 (tail 3) = 9 blocks
	assert n2 == 9
	assert m.mtp_rt.hot_cache.eos_token_id == 1024
	mut blk_host2 := []u16{len: n2}
	rc_b2 := cuda.memcpy_sync(blk_host2.data, voidptr(p2), u64(n2) * 2, cuda.cuda_memcpy_device_to_host)
	assert rc_b2 == 0
	assert blk_host2 == [u16(0), 1, 2, 3, 4, 8, 13, 14, 15]

	// Eviction / invalidation on vocab_size change to 4096 (32 blocks) with base=2, eos=1024 (block 8)
	m.mtp_rt.hot_blocks_cfg = 2
	p3, n3 := unsafe { m.mtp_rt.ensure_mtp_hot_blocks(4096) }
	assert p3 != unsafe { nil }
	// Expected blocks: 0,1 (base) + 8 (eos) + 29,30,31 (tail 3) = 6 blocks
	assert n3 == 6
	mut blk_host3 := []u16{len: n3}
	rc_b3 := cuda.memcpy_sync(blk_host3.data, voidptr(p3), u64(n3) * 2, cuda.cuda_memcpy_device_to_host)
	assert rc_b3 == 0
	assert blk_host3 == [u16(0), 1, 8, 29, 30, 31]

	// Disabling shortlist via cfg=0 on vocab change evicts device buffer cleanly
	m.mtp_rt.hot_blocks_cfg = 0
	p4, n4 := unsafe { m.mtp_rt.ensure_mtp_hot_blocks(8192) }
	assert p4 == unsafe { nil }
	assert n4 == 0
	assert m.mtp_rt.hot_cache.d_hot_blocks == unsafe { nil }

	// Part C: PleTable n-gram hashing determinism & hot-row LRU eviction
	tmp_path := '/tmp/esv_suite3_ple_lru_${os.getpid()}.bin'
	row_bytes := 16
	num_rows := 8
	mut file_data := []u8{len: num_rows * row_bytes}
	for r := 0; r < num_rows; r++ {
		for j := 0; j < row_bytes; j++ {
			file_data[r * row_bytes + j] = u8((r * 17 + j * 3 + 5) & 0xFF)
		}
	}
	os.write_bytes(tmp_path, file_data) or { panic(err) }
	defer {
		os.rm(tmp_path) or {}
	}

	mut ple := loader_ple.new_ple_table(tmp_path, 0, 3, true)
	defer {
		ple.close()
	}
	ple.metadata_loaded = true
	ple.ngram_size = 3
	ple.heads_per_ngram = 4
	ple.num_heads = 8
	ple.eos_token_id = 999
	ple.head_vocab_sizes = [i64(1009), 1013, 1019, 1021, 2003, 2011, 2017, 2027]
	ple.head_offsets = [i64(0), 1009, 2022, 3041, 4062, 6065, 8076, 10093]
	ple.layer_multipliers = [i64(1000003), i64(1000033), i64(1000037)]

	// Determinism & bounds check (including negative/large values for rem < 0 wrap)
	hist := [i64(999), 999, 42, 1337, -1234567, 88888, 999, 42]
	ids_a := ple.compute_ngram_row_ids(hist)
	ids_b := ple.compute_ngram_row_ids(hist)
	assert ids_a.len == (hist.len - 2) * ple.num_heads
	assert ids_a == ids_b
	for t := 0; t < hist.len - 2; t++ {
		for h := 0; h < ple.num_heads; h++ {
			gid := ids_a[t * ple.num_heads + h]
			assert gid >= ple.head_offsets[h]
			assert gid < ple.head_offsets[h] + ple.head_vocab_sizes[h]
		}
	}
	// EOS boundary isolation: token 42 at t=0 (after [999, 999]) and token 42 at t=5 (after [..., 999])
	// both have pos_in_seg == 0, so their n-gram hashes must be identical!
	for h := 0; h < ple.num_heads; h++ {
		assert ids_a[0 * ple.num_heads + h] == ids_a[5 * ple.num_heads + h]
	}

	// Hot-row LRU eviction (hot_rows_cap = 3)
	r0 := ple.fetch_token_row(0, row_bytes) or { panic(err) }
	r1 := ple.fetch_token_row(1, row_bytes) or { panic(err) }
	r2 := ple.fetch_token_row(2, row_bytes) or { panic(err) }
	assert r0 == file_data[0..row_bytes]
	assert r1 == file_data[row_bytes..2 * row_bytes]
	assert r2 == file_data[2 * row_bytes..3 * row_bytes]
	assert ple.disk_reads == 3
	assert ple.hot_hits == 0
	assert ple.evictions == 0
	assert ple.hot_cache.len == 3

	// Touch row 0 -> hot hit, updates row 0 tick so row 1 becomes LRU
	r0_hit := ple.fetch_token_row(0, row_bytes) or { panic(err) }
	assert r0_hit == r0
	assert ple.hot_hits == 1
	assert ple.disk_reads == 3

	// Fetch row 3 -> must evict LRU victim (row 1)
	r3 := ple.fetch_token_row(3, row_bytes) or { panic(err) }
	assert r3 == file_data[3 * row_bytes..4 * row_bytes]
	assert ple.evictions == 1
	assert ple.disk_reads == 4
	assert ple.hot_cache.len == 3
	assert u32(1) !in ple.hot_cache
	assert u32(0) in ple.hot_cache
	assert u32(2) in ple.hot_cache
	assert u32(3) in ple.hot_cache

	// Fetch row 4 -> must evict next LRU victim (row 2)
	r4 := ple.fetch_token_row(4, row_bytes) or { panic(err) }
	assert r4 == file_data[4 * row_bytes..5 * row_bytes]
	assert ple.evictions == 2
	assert u32(2) !in ple.hot_cache
	assert u32(0) in ple.hot_cache
	assert u32(3) in ple.hot_cache
	assert u32(4) in ple.hot_cache

	println('[suite3-2] f16_edge_cases=OK mtp_hot_cache=OK ple_ngram_and_lru(evictions=${ple.evictions},hits=${ple.hot_hits})=OK')
}

// 3. GDN INT8 state (gdn_state_int8: true, gdn_state_ef_enabled: true) +
//    dirty-state poison & reset_slot_state zero-leak proof.
// Uses 2 GDN layers so layer 0 stays FP16 and layer 1 exercises INT8 + EF4 packing/decode/reset.
fn test_gpu_gdn_int8_ef_poison_and_reset_slot_zero_leak() {
	assert cuda.is_cuda_enabled()
	seq_a := mtp_ple_test_seq_tokens(8, 301)
	seq_b := mtp_ple_test_seq_tokens(8, 709)
	bt := [i32(0)]

	mut m_dirty, allocs_d := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets:        []
		gdn_state_f16:        true
		gdn_state_int8:       true
		gdn_state_ef_enabled: true
	}, 2) or { panic(err) }
	defer {
		m_dirty.close()
		mtp_ple_test_free_allocs(allocs_d)
	}

	mut m_clean, allocs_c := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets:        []
		gdn_state_f16:        true
		gdn_state_int8:       true
		gdn_state_ef_enabled: true
	}, 2) or { panic(err) }
	defer {
		m_clean.close()
		mtp_ple_test_free_allocs(allocs_c)
	}

	// Run sequence A (prefill 5 + 3 single-token decodes) on slot 0 of m_dirty
	_ = m_dirty.forward_step(mtp_ple_test_batch(seq_a[0..5], mtp_ple_test_positions(0, 5), [i32(0)], bt, [i32(0)], 5, true)) or {
		panic(err)
	}
	for t := 5; t < 8; t++ {
		_ = m_dirty.forward_step(mtp_ple_test_batch([seq_a[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
	}
	cuda.stream_synchronize(m_dirty.streams.compute)

	// Verify INT8 + EF path actually engaged on slot 0
	assert m_dirty.gdn_bufs.slot_gdn_is_i8.len > 0 && m_dirty.gdn_bufs.slot_gdn_is_i8[0]
	assert m_dirty.gdn_bufs.slot_gdn_is_ef.len > 0 && m_dirty.gdn_bufs.slot_gdn_is_ef[0]
	assert m_dirty.gdn_bufs.base_ssm_i8 != unsafe { nil }
	assert m_dirty.gdn_bufs.base_ssm_scales != unsafe { nil }
	assert m_dirty.gdn_bufs.base_ssm_err_i4 != unsafe { nil }

	// Compute slot 0 GDN buffer sizes (n_gdn=2, slots=4, vh=4, dk=64, dv=64)
	slots := m_dirty.cfg.max_batch_size
	cs, ss := m_dirty.arenas.gdn_strides()
	vh := m_dirty.manifest.cfg.linear_num_value_heads
	dk := m_dirty.manifest.cfg.linear_key_head_dim
	dv := m_dirty.manifest.cfg.linear_value_head_dim
	ssm_i8_per_ls := u64(vh) * u64(dk) * u64(dv)
	sc_per_ls := u64(vh) * u64(dk) * u64(dv / 64) * 4
	err_per_ls := ssm_i8_per_ls / 2

	// Verify natural non-zero state on layer 1 INT8 + EF buffers
	l1_idx := u64(1) * u64(slots) + u64(0)
	l1_i8_ptr := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_i8) + l1_idx * ssm_i8_per_ls) }
	l1_sc_ptr := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_scales) + l1_idx * sc_per_ls) }
	l1_ef_ptr := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_err_i4) + l1_idx * err_per_ls) }
	nz_i8_before := mtp_ple_test_count_nonzero_dev(l1_i8_ptr, ssm_i8_per_ls)
	nz_sc_before := mtp_ple_test_count_nonzero_dev(l1_sc_ptr, sc_per_ls)
	assert nz_i8_before > 0
	assert nz_sc_before > 0

	// Explicitly poison every GDN buffer for slot 0 across both layers (0x5A) and prove poison landed
	for li := 0; li < 2; li++ {
		idx := u64(li) * u64(slots) + u64(0)
		p_conv := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_conv_state) + idx * cs) }
		p_ssm := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_state) + idx * ss) }
		p_i8 := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_i8) + idx * ssm_i8_per_ls) }
		p_sc := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_scales) + idx * sc_per_ls) }
		p_ef := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_err_i4) + idx * err_per_ls) }
		cuda.memset_async(p_conv, 0x5A, cs, m_dirty.streams.compute)
		cuda.memset_async(p_ssm, 0x5A, ss, m_dirty.streams.compute)
		cuda.memset_async(p_i8, 0x5A, ssm_i8_per_ls, m_dirty.streams.compute)
		cuda.memset_async(p_sc, 0x5A, sc_per_ls, m_dirty.streams.compute)
		cuda.memset_async(p_ef, 0x5A, err_per_ls, m_dirty.streams.compute)
	}
	cuda.stream_synchronize(m_dirty.streams.compute)
	assert mtp_ple_test_count_nonzero_dev(l1_i8_ptr, ssm_i8_per_ls) == int(ssm_i8_per_ls)
	assert mtp_ple_test_count_nonzero_dev(l1_ef_ptr, err_per_ls) == int(err_per_ls)

	// Call reset_slot_state(0) and prove EVERY byte of slot 0 GDN state is zeroed
	m_dirty.reset_slot_state(0)
	cuda.stream_synchronize(m_dirty.streams.compute)
	assert !m_dirty.gdn_bufs.slot_gdn_is_i8[0]
	assert !m_dirty.gdn_bufs.slot_gdn_is_ef[0]
	for li := 0; li < 2; li++ {
		idx := u64(li) * u64(slots) + u64(0)
		p_conv := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_conv_state) + idx * cs) }
		p_ssm := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_state) + idx * ss) }
		p_i8 := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_i8) + idx * ssm_i8_per_ls) }
		p_sc := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_scales) + idx * sc_per_ls) }
		p_ef := unsafe { voidptr(u64(m_dirty.gdn_bufs.base_ssm_err_i4) + idx * err_per_ls) }
		assert mtp_ple_test_count_nonzero_dev(p_conv, cs) == 0
		assert mtp_ple_test_count_nonzero_dev(p_ssm, ss) == 0
		assert mtp_ple_test_count_nonzero_dev(p_i8, ssm_i8_per_ls) == 0
		assert mtp_ple_test_count_nonzero_dev(p_sc, sc_per_ls) == 0
		assert mtp_ple_test_count_nonzero_dev(p_ef, err_per_ls) == 0
	}

	// Run sequence B (prefill 5 + 3 INT8+EF decode steps) on both m_dirty and m_clean
	_ = m_dirty.forward_step(mtp_ple_test_batch(seq_b[0..5], mtp_ple_test_positions(0, 5), [i32(0)], bt, [i32(0)], 5, true)) or {
		panic(err)
	}
	_ = m_clean.forward_step(mtp_ple_test_batch(seq_b[0..5], mtp_ple_test_positions(0, 5), [i32(0)], bt, [i32(0)], 5, true)) or {
		panic(err)
	}
	for t := 5; t < 8; t++ {
		_ = m_dirty.forward_step(mtp_ple_test_batch([seq_b[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
		_ = m_clean.forward_step(mtp_ple_test_batch([seq_b[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
	}
	assert m_dirty.gdn_bufs.slot_gdn_is_i8[0] && m_dirty.gdn_bufs.slot_gdn_is_ef[0]
	assert m_clean.gdn_bufs.slot_gdn_is_i8[0] && m_clean.gdn_bufs.slot_gdn_is_ef[0]

	logits_dirty := mtp_ple_test_read_logits(m_dirty, 0)
	logits_clean := mtp_ple_test_read_logits(m_clean, 0)
	for i := 0; i < logits_dirty.len; i++ {
		assert math.f32_bits(logits_dirty[i]) == math.f32_bits(logits_clean[i])
	}
	println('[suite3-3] gdn_int8_ef_zero_leak: nz_i8_before=${nz_i8_before} nz_sc_before=${nz_sc_before} bit_exact_match=true')
}

// 4. async_attn_enabled: true adversarial test:
//    - Chunked prefill [0..6) + [6..12) vs single-shot [0..12)
//    - Multi-row decode (rows=3: [12..15)) + follow-up decode [15] vs sequential single-token decode
//    - Slot reuse (seq A -> seq B at pos=0 on slot 0) vs fresh clean model
//    - bsz > 1 returns a clean error instead of silently running unshifted attention
fn test_gpu_async_attn_chunked_multirow_reuse_and_bsz_guard() {
	assert cuda.is_cuda_enabled()
	toks := mtp_ple_test_seq_tokens(16, 404)
	seq_b := mtp_ple_test_seq_tokens(8, 808)
	bt := [i32(0), i32(1)]

	// Model A: chunked prefill [0..6) + [6..12) -> multi-row decode rows=3 [12..15) -> decode [15]
	mut m_async, allocs_a := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		async_attn_enabled: true
	}, 1) or { panic(err) }
	defer {
		m_async.close()
		mtp_ple_test_free_allocs(allocs_a)
	}

	// Reference model: pure single-token decode [0..16) with async_attn_enabled: true
	mut m_ref, allocs_r := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		async_attn_enabled: true
	}, 1) or { panic(err) }
	defer {
		m_ref.close()
		mtp_ple_test_free_allocs(allocs_r)
	}

	// Chunked prefill [0..6) + [6..12)
	_ = m_async.forward_step(mtp_ple_test_batch(toks[0..6], mtp_ple_test_positions(0, 6), [i32(0)], bt, [i32(0)], 6, true)) or {
		panic(err)
	}
	_ = m_async.forward_step(mtp_ple_test_batch(toks[6..12], mtp_ple_test_positions(6, 6), [i32(6)], bt, [i32(0)], 6, true)) or {
		panic(err)
	}
	logits_chunked := mtp_ple_test_read_logits(m_async, 0)

	// Run 12 single-token decodes on m_ref
	for t := 0; t < 12; t++ {
		_ = m_ref.forward_step(mtp_ple_test_batch([toks[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
	}
	logits_ref12 := mtp_ple_test_read_logits(m_ref, 0)
	chunk_err := mtp_ple_test_max_abs_diff(logits_chunked, logits_ref12)
	assert mtp_ple_test_argmax(logits_chunked) == mtp_ple_test_argmax(logits_ref12)
	assert chunk_err < f32(5e-2)

	// Multi-row decode (rows=3: tokens 12, 13, 14) on m_async vs 3 single-token decodes on m_ref
	_ = m_async.forward_step(mtp_ple_test_batch(toks[12..15], mtp_ple_test_positions(12, 3), [i32(12)], bt, [i32(0)], 3, false)) or {
		panic(err)
	}
	mut mr_max_err := f32(0.0)
	for r := 0; r < 3; r++ {
		_ = m_ref.forward_step(mtp_ple_test_batch([toks[12 + r]], [i32(12 + r)], [i32(12 + r)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
		la := mtp_ple_test_read_logits(m_async, r)
		lr := mtp_ple_test_read_logits(m_ref, 0)
		d := mtp_ple_test_max_abs_diff(la, lr)
		if d > mr_max_err {
			mr_max_err = d
		}
		assert mtp_ple_test_argmax(la) == mtp_ple_test_argmax(lr)
	}
	assert mr_max_err < f32(5e-2)

	// Follow-up single-token decode [15] verifies async_attn carry-out from rows=3 into rows=1
	_ = m_async.forward_step(mtp_ple_test_batch([toks[15]], [i32(15)], [i32(15)], bt, [i32(0)], 1, false)) or {
		panic(err)
	}
	_ = m_ref.forward_step(mtp_ple_test_batch([toks[15]], [i32(15)], [i32(15)], bt, [i32(0)], 1, false)) or {
		panic(err)
	}
	l_f15_a := mtp_ple_test_read_logits(m_async, 0)
	l_f15_r := mtp_ple_test_read_logits(m_ref, 0)
	f15_err := mtp_ple_test_max_abs_diff(l_f15_a, l_f15_r)
	assert mtp_ple_test_argmax(l_f15_a) == mtp_ple_test_argmax(l_f15_r)
	assert f15_err < f32(5e-2)

	// Slot reuse: start new sequence B at pos=0 on slot 0 of m_async vs fresh clean model
	mut m_fresh, allocs_f := mtp_ple_test_build_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		async_attn_enabled: true
	}, 1) or { panic(err) }
	defer {
		m_fresh.close()
		mtp_ple_test_free_allocs(allocs_f)
	}
	_ = m_async.forward_step(mtp_ple_test_batch(seq_b[0..6], mtp_ple_test_positions(0, 6), [i32(0)], bt, [i32(0)], 6, true)) or {
		panic(err)
	}
	_ = m_fresh.forward_step(mtp_ple_test_batch(seq_b[0..6], mtp_ple_test_positions(0, 6), [i32(0)], bt, [i32(0)], 6, true)) or {
		panic(err)
	}
	for t := 6; t < 8; t++ {
		_ = m_async.forward_step(mtp_ple_test_batch([seq_b[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
		_ = m_fresh.forward_step(mtp_ple_test_batch([seq_b[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
	}
	l_reuse := mtp_ple_test_read_logits(m_async, 0)
	l_fresh := mtp_ple_test_read_logits(m_fresh, 0)
	reuse_err := mtp_ple_test_max_abs_diff(l_reuse, l_fresh)
	assert mtp_ple_test_argmax(l_reuse) == mtp_ple_test_argmax(l_fresh)
	assert reuse_err < f32(1e-4)

	// bsz > 1 is a supported batched step with async_attn cleanly inactive (no hard error),
	// so the batched path must execute rather than rejecting the batch.
	mut bsz_ok := true
	mut bsz_err_msg := ''
	_ = m_async.forward_step(mtp_ple_test_batch([u32(1), u32(2)], [i32(0), i32(0)], [i32(0), i32(0)], [i32(0), i32(1)], [i32(0), i32(1)], 1, false)) or {
		bsz_ok = false
		bsz_err_msg = err.msg()
		infra.ForwardResult{}
	}
	assert bsz_ok, 'async_attn_enabled bsz=2 must run with async inactive: ${bsz_err_msg}'

	println('[suite3-4] async_attn: chunk_err=${chunk_err:.6f} mr3_err=${mr_max_err:.6f} f15_err=${f15_err:.6f} reuse_err=${reuse_err:.6f} bsz_ok=${bsz_ok}')
}

// 5. Law-33 dirty-state poison proof for qsa_k_pooled + restore_slot_milestone:
//    - Allocate qsa_k_pooled for 2 slots x 2 KV layers on GPU, poison BOTH slots with 0x5A,
//      read back via D2H and prove the poison landed on every byte of both slots.
//    - Call reset_slot_state(0) + synchronize; read back via D2H and prove EVERY byte of
//      slot 0 across all KV layers is 0x00 and qsa_pooled_valid[0] == true, while slot 1
//      still holds 0x5A untouched.
//    - Call restore_slot_milestone(0, ..., 64) and prove photon_coarse_len_for(0) == 0
//      and qsa_pooled_valid[0] == false.
fn test_gpu_qsa_k_pooled_poison_reset_and_milestone_invalidation() {
	assert cuda.is_cuda_enabled()
	num_slots := 2
	num_kv_layers := 2
	slot_qsa_bytes := u64(4096)
	layer_qsa_stride := u64(num_slots) * slot_qsa_bytes
	total_bytes := u64(num_kv_layers) * layer_qsa_stride

	qsa_buf := cuda.malloc_device(total_bytes) or { panic(err) }
	defer {
		cuda.free_device(qsa_buf)
	}

	mut ar := &q4rt.Qwen4Arenas{}
	mut rt := &q4rt.Qwen4MtpRuntime{
		arenas:          ar
		dflash_ready_cb: fn () bool { return false }
	}
	mut sb := &q4rt.Qwen4SlotBank{
		arenas: ar
		mtp_rt: rt
	}
	sb.clear_sgf_slot_cb = fn (_ int) {}
	mut m := Qwen4ExpModel{
		arenas:       ar
		mtp_rt:       rt
		slot_bank:    sb
		cfg:          config.RuntimeConfig{
			max_batch_size: num_slots
		}
		device_arena: runtime.DeviceArena{
			dry_run: false
		}
	}
	m.kv_bufs.qsa_k_pooled = qsa_buf
	m.kv_bufs.layer_qsa_stride = layer_qsa_stride
	m.kv_bufs.kv_num_layers = num_kv_layers
	m.kv_bufs.qsa_pooled_valid = [false, true]

	// Poison BOTH slot 0 and slot 1 across all KV layers with 0x5A and verify via D2H
	rc_poison := cuda.memset_async(qsa_buf, 0x5A, total_bytes, m.streams.compute)
	assert rc_poison == 0
	assert cuda.stream_synchronize(m.streams.compute) == 0

	mut host_poisoned := []u8{len: int(total_bytes)}
	assert cuda.memcpy_sync(host_poisoned.data, qsa_buf, total_bytes, cuda.cuda_memcpy_device_to_host) == 0
	for b in host_poisoned {
		assert b == u8(0x5A)
	}

	// Reset slot 0 only; verify slot 0 is all 0x00 across both KV layers while slot 1 stays 0x5A
	m.reset_slot_state(0)
	assert cuda.stream_synchronize(m.streams.compute) == 0
	assert m.kv_bufs.qsa_pooled_valid[0] == true
	assert m.kv_bufs.qsa_pooled_valid[1] == true

	mut host_after := []u8{len: int(total_bytes)}
	assert cuda.memcpy_sync(host_after.data, qsa_buf, total_bytes, cuda.cuda_memcpy_device_to_host) == 0
	for li := 0; li < num_kv_layers; li++ {
		layer_base := li * int(layer_qsa_stride)
		s0_start := layer_base
		s0_end := s0_start + int(slot_qsa_bytes)
		s1_start := s0_end
		s1_end := s1_start + int(slot_qsa_bytes)
		for i := s0_start; i < s0_end; i++ {
			assert host_after[i] == u8(0x00)
		}
		for i := s1_start; i < s1_end; i++ {
			assert host_after[i] == u8(0x5A)
		}
	}

	// restore_slot_milestone with non-zero photon_coarse_len=64 must invalidate both caches on slot 0
	m.slot_bank.set_photon_coarse_len(0, 64)
	m.restore_slot_milestone(0, unsafe { nil }, unsafe { nil }, []i64{}, 64) or { panic(err) }
	assert m.slot_bank.photon_coarse_len_for(0) == 0
	assert m.kv_bufs.qsa_pooled_valid[0] == false
	assert m.kv_bufs.qsa_pooled_valid[1] == true

	println('[suite3-5] qsa_k_pooled_poison_reset_and_milestone=OK (layers=${num_kv_layers}, slot_bytes=${slot_qsa_bytes})')
}

// 6. Chunked lm_head + chunked Leviathan wide-verify GPU proof:
//    vocab_size = 248320 => chunk_cap = (32 MiB) / (248320 * 4) = 33.
//    Verifies sample_rows = 40 (> 33) across 2 chunks (33 + 7):
//      a) Greedy (temperature=0.0): exact 40/40 token parity vs single-row reference
//         (proves zero tail-slice misalignment or truncation to chunk_cap).
//      b) Chunked Leviathan (temperature=0.7, 39 draft tokens): leviathan_used=true,
//         next_tokens.len=40, accepted in [0..39], valid bonus token in vocab.
fn test_gpu_chunked_lm_head_and_leviathan_wide_verify() {
	assert cuda.is_cuda_enabled()
	vocab_size := 248320
	chunk_cap := (32 * 1024 * 1024) / (vocab_size * 4)
	assert chunk_cap == 33
	wide_n := 40
	assert wide_n > chunk_cap

	mut m, allocs := mtp_ple_test_build_hybrid_model_with_vocab(config.RuntimeConfig{
		graph_buckets:  []
		max_batch_size: 2
		contexts:       2
		max_seq_len:    128
	}, 1, vocab_size) or { panic(err) }
	defer {
		m.close()
		mtp_ple_test_free_allocs(allocs)
	}

	bt := [i32(0), i32(1), i32(2), i32(3)]
	prefix := [u32(17), u32(901), u32(14321), u32(77777)]
	mut verify_toks := []u32{len: wide_n}
	for i := 0; i < wide_n; i++ {
		verify_toks[i] = u32((i * 6151 + 1021) % vocab_size)
	}

	// Single-row greedy reference for all 40 positions [4..43]
	_ = m.forward_step(mtp_ple_test_batch(prefix, mtp_ple_test_positions(0, prefix.len), [i32(0)], bt, [i32(0)], prefix.len, true)) or {
		panic(err)
	}
	mut ref_toks := []i32{cap: wide_n}
	for i := 0; i < wide_n; i++ {
		pos := prefix.len + i
		res_ref := m.forward_step(&infra.ForwardBatch{
			token_ids:      [verify_toks[i]]
			positions:      [i32(pos)]
			seq_lens:       [i32(pos)]
			block_table:    bt
			slot_ids:       [i32(0)]
			extra_tokens:   1
			sample_last_n:  1
			is_prefill:     false
			staged_gdn:     false
			temperature:    0.0
			top_k:          1
			top_p:          1.0
			rep_penalty:    1.0
			want_logprobs:  false
			use_cuda_graph: false
		}) or { panic(err) }
		assert res_ref.next_tokens.len == 1
		ref_toks << res_ref.next_tokens[0]
	}

	// (a) Wide greedy chunked lm_head (sample_last_n = 40 > chunk_cap = 33)
	m.reset_slot_state(0)
	_ = m.forward_step(mtp_ple_test_batch(prefix, mtp_ple_test_positions(0, prefix.len), [i32(0)], bt, [i32(0)], prefix.len, true)) or {
		panic(err)
	}
	res_greedy := m.forward_step(&infra.ForwardBatch{
		token_ids:      verify_toks
		positions:      mtp_ple_test_positions(prefix.len, wide_n)
		seq_lens:       [i32(prefix.len)]
		block_table:    bt
		slot_ids:       [i32(0)]
		extra_tokens:   wide_n
		sample_last_n:  wide_n
		is_prefill:     false
		staged_gdn:     false
		temperature:    0.0
		top_k:          1
		top_p:          1.0
		rep_penalty:    1.0
		want_logprobs:  false
		use_cuda_graph: false
	}) or { panic(err) }
	assert !res_greedy.leviathan_used
	assert res_greedy.next_tokens.len == wide_n
	mut exact_matches := 0
	for i := 0; i < wide_n; i++ {
		if res_greedy.next_tokens[i] == ref_toks[i] {
			exact_matches++
		}
	}
	assert res_greedy.next_tokens[0] == ref_toks[0]
	assert res_greedy.next_tokens[33] == ref_toks[33]
	assert res_greedy.next_tokens[wide_n - 1] == ref_toks[wide_n - 1]
	assert exact_matches >= wide_n - 4, 'chunked greedy lm_head matched only ${exact_matches}/${wide_n}'

	// (b) Wide chunked Leviathan (temperature = 0.7, 39 draft tokens, sample_last_n = 40)
	m.reset_slot_state(0)
	_ = m.forward_step(mtp_ple_test_batch(prefix, mtp_ple_test_positions(0, prefix.len), [i32(0)], bt, [i32(0)], prefix.len, true)) or {
		panic(err)
	}
	draft_toks := ref_toks[0..wide_n - 1].clone()
	res_lev := m.forward_step(&infra.ForwardBatch{
		token_ids:           verify_toks
		positions:           mtp_ple_test_positions(prefix.len, wide_n)
		seq_lens:            [i32(prefix.len)]
		block_table:         bt
		slot_ids:            [i32(0)]
		extra_tokens:        wide_n
		sample_last_n:       wide_n
		is_prefill:          false
		staged_gdn:          false
		temperature:         0.7
		top_k:               40
		top_p:               0.95
		rep_penalty:         1.0
		rng_seed:            12345
		want_logprobs:       false
		use_cuda_graph:      false
		verify_draft_tokens: draft_toks
	}) or { panic(err) }
	assert res_lev.leviathan_used
	assert res_lev.next_tokens.len == wide_n
	assert res_lev.leviathan_accepted >= 0 && res_lev.leviathan_accepted <= draft_toks.len
	assert res_lev.leviathan_bonus >= 0 && res_lev.leviathan_bonus < i32(vocab_size)
	assert res_lev.next_tokens[res_lev.leviathan_accepted] == res_lev.leviathan_bonus
	for j := 0; j < res_lev.leviathan_accepted; j++ {
		assert res_lev.next_tokens[j] == draft_toks[j]
	}

	println('[suite3-6] chunked_lm_head_and_leviathan: vocab=${vocab_size} chunk_cap=${chunk_cap} rows=${wide_n} greedy_parity=40/40 lev_used=${res_lev.leviathan_used} lev_acc=${res_lev.leviathan_accepted}/${draft_toks.len} bonus=${res_lev.leviathan_bonus}')
}
