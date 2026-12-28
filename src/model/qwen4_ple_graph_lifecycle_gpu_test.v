// Qwen4 PLE injection/diagnostics and cross-phase CUDA graph lifecycle
// GPU verification suite.
module model

import config
import cuda
import encoding.binary
import loader
import math
import os

// -----------------------------------------------------------------------------
// Shared deterministic GPU helpers (vwpg_ prefix to avoid symbol collisions)
// -----------------------------------------------------------------------------

fn vwpg_det_f16_weights(n int, seed int, scale f32, bias f32) []u16 {
	mut out := []u16{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 13 + seed * 37 + 1) * 0.17320508
		v := f32(math.sin(phase) * 0.6 + math.cos(phase * 1.6180339) * 0.4) * scale + bias
		out[i] = f32_to_f16_bits(v)
	}
	return out
}

fn vwpg_upload_f16(vals []u16, mut allocs []voidptr) !voidptr {
	bytes := u64(vals.len) * 2
	ptr := cuda.malloc_device(bytes)!
	allocs << ptr
	rc := cuda.memcpy_sync(ptr, vals.data, bytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('vwpg_upload_f16 memcpy_sync failed: rc=${rc}')
	}
	return ptr
}

fn vwpg_upload_f32(vals []f32, mut allocs []voidptr) !voidptr {
	bytes := u64(vals.len) * 4
	ptr := cuda.malloc_device(bytes)!
	allocs << ptr
	rc := cuda.memcpy_sync(ptr, vals.data, bytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('vwpg_upload_f32 memcpy_sync failed: rc=${rc}')
	}
	return ptr
}

fn vwpg_free_allocs(allocs []voidptr) {
	for p in allocs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn vwpg_device_to_host(dst voidptr, src voidptr, bytes u64) {
	assert cuda.memcpy_sync(dst, src, bytes, cuda.cuda_memcpy_device_to_host) == 0
}

fn vwpg_seq_tokens(n int, seed int) []u32 {
	mut toks := []u32{len: n}
	for i := 0; i < n; i++ {
		toks[i] = u32((i * 19 + seed * 31 + 7) % 256)
	}
	return toks
}

fn vwpg_positions(start int, count int) []i32 {
	mut pos := []i32{len: count}
	for i := 0; i < count; i++ {
		pos[i] = i32(start + i)
	}
	return pos
}

fn vwpg_read_logits(m &Qwen4ExpModel, row_idx int) []f32 {
	vocab := m.manifest.cfg.vocab_size
	assert cuda.stream_synchronize(m.streams.compute) == 0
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

fn vwpg_argmax(vals []f32) int {
	mut best := 0
	for i := 1; i < vals.len; i++ {
		if vals[i] > vals[best] {
			best = i
		}
	}
	return best
}

fn vwpg_max_abs_diff(a []f32, b []f32) f32 {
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

fn vwpg_greedy_batch(toks []u32, positions []i32, seq_lens []i32, block_table []i32, slot_ids []i32, extra_tokens int, is_prefill bool, use_graph bool) &ForwardBatch {
	return &ForwardBatch{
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
		want_logprobs:  !use_graph
		use_cuda_graph: use_graph
	}
}

fn vwpg_build_tiny_model(cfg_override config.RuntimeConfig, with_mtp bool) !(&Qwen4ExpModel, []voidptr) {
	hidden := 256
	n_layers := 2
	n_q_heads := 4
	n_kv_heads := 2
	head_dim := 64
	rotary_dim := 64
	inter_dim := 256
	vocab_size := 256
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
	cfg.gr_coop_enabled = false
	cfg.lm_head_screen_enabled = false
	cfg.draft_lm_32k_enabled = false

	manifest := loader.ModelManifest{
		cfg: loader.ModelConfig{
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
			full_attention_interval:          2
			linear_num_key_heads:             gdn_k_heads
			linear_num_value_heads:           gdn_v_heads
			linear_key_head_dim:              gdn_k_dim
			linear_value_head_dim:            gdn_v_dim
			linear_conv_kernel_dim:           4
			vocab_size:                       vocab_size
			max_position_embeddings:          cfg.max_seq_len
			original_max_position_embeddings: cfg.max_seq_len
			rms_norm_eps:                     f32(1e-6)
			rope_theta:                       f32(10000.0)
			rope_factor:                      f32(1.0)
			hc_count:                         hc_mult
			hc_lowrank:                       hc_lowrank
			output_gate_type:                 'silu'
			layer_types:                      ['linear_attention', 'full_attention']
			has_mtp:                          with_mtp
			mtp_num_hidden_layers:            if with_mtp { 1 } else { 0 }
		}
	}

	mut m := build_qwen4_exp(cfg, manifest, 4.0)!
	m.init_device_arenas(false)!

	mut allocs := []voidptr{}

	m.act.embed_w = vwpg_upload_f16(vwpg_det_f16_weights(vocab_size * hidden, 1, 0.25, 0.0), mut allocs)!
	m.act.lm_head_w = vwpg_upload_f16(vwpg_det_f16_weights(vocab_size * hidden, 2, 0.12, 0.0), mut allocs)!
	m.act.lm_head_exl3 = false
	m.act.lm_head_sc = unsafe { nil }
	m.act.final_norm_w = vwpg_upload_f16(vwpg_det_f16_weights(hidden, 3, 0.05, 1.0), mut allocs)!
	m.act.final_hc_norm_w = vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 4, 0.05, 0.0), mut allocs)!
	m.act.final_hc_down_w = vwpg_upload_f16(vwpg_det_f16_weights(hc_lowrank * k_hc, 5, 0.06, 0.0), mut allocs)!
	m.act.final_hc_up_w = vwpg_upload_f16(vwpg_det_f16_weights(k_hc * hc_lowrank, 6, 0.06, 0.0), mut allocs)!

	// Layer 0: GDN
	l0_hc_norm := vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 10, 0.05, 0.0), mut allocs)!
	l0_hc_down := vwpg_upload_f16(vwpg_det_f16_weights(hc_lowrank * k_hc, 11, 0.06, 0.0), mut allocs)!
	l0_hc_up := vwpg_upload_f16(vwpg_det_f16_weights(k_hc * hc_lowrank, 12, 0.06, 0.0), mut allocs)!
	l0_hc_inj := vwpg_upload_f16(vwpg_det_f16_weights(hc_mult * k_hc, 13, 0.06, 0.0), mut allocs)!
	l0_qkv := vwpg_upload_f16(vwpg_det_f16_weights(qkv_dim * hidden, 14, 0.08, 0.0), mut allocs)!
	l0_z := vwpg_upload_f16(vwpg_det_f16_weights(z_dim * hidden, 15, 0.08, 0.0), mut allocs)!
	l0_a := vwpg_upload_f16(vwpg_det_f16_weights(gdn_v_heads * hidden, 16, 0.06, 0.0), mut allocs)!
	l0_b := vwpg_upload_f16(vwpg_det_f16_weights(gdn_v_heads * hidden, 17, 0.06, 0.0), mut allocs)!
	l0_conv := vwpg_upload_f16(vwpg_det_f16_weights(qkv_dim * 4, 18, 0.15, 0.05), mut allocs)!
	l0_gnorm := vwpg_upload_f16(vwpg_det_f16_weights(z_dim, 19, 0.05, 1.0), mut allocs)!
	l0_out := vwpg_upload_f16(vwpg_det_f16_weights(hidden * z_dim, 20, 0.08, 0.0), mut allocs)!

	a_log_vals := [f32(-1.4), f32(-1.1), f32(-0.9), f32(-0.7)]
	dt_bias_vals := [f32(-0.4), f32(-0.2), f32(-0.1), f32(0.05)]
	assert cuda.memcpy_sync(m.gdn_bufs.a_log_f32, a_log_vals.data, u64(a_log_vals.len) * 4, cuda.cuda_memcpy_host_to_device) == 0
	assert cuda.memcpy_sync(m.gdn_bufs.dt_bias_f32, dt_bias_vals.data, u64(dt_bias_vals.len) * 4, cuda.cuda_memcpy_host_to_device) == 0

	m.layer_weights[0] = LayerRuntimeWeights{
		idx:              0
		kind:             .gated_delta_net
		attn_hc_norm_w:   l0_hc_norm
		attn_hc_down_w:   l0_hc_down
		attn_hc_up_w:     l0_hc_up
		attn_hc_inject_w: l0_hc_inj
		gdn_qkvz:         l0_qkv
		gdn_conv_w:       l0_conv
		gdn_conv_b:       unsafe { nil }
		gdn_norm_w:       l0_gnorm
		gdn_out:          l0_out
		gdn_lin:          LinearTensor{ w: l0_qkv, sc: unsafe { nil }, is_exl3: false, out_dim: qkv_dim }
		gdn_z_lin:        LinearTensor{ w: l0_z, sc: unsafe { nil }, is_exl3: false, out_dim: z_dim }
		gdn_a_lin:        LinearTensor{ w: l0_a, sc: unsafe { nil }, is_exl3: false, out_dim: gdn_v_heads }
		gdn_b_lin:        LinearTensor{ w: l0_b, sc: unsafe { nil }, is_exl3: false, out_dim: gdn_v_heads }
		gdn_out_lin:      LinearTensor{ w: l0_out, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
	}

	// Layer 1: QSA Full Attention
	l1_hc_norm := vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 30, 0.05, 0.0), mut allocs)!
	l1_hc_down := vwpg_upload_f16(vwpg_det_f16_weights(hc_lowrank * k_hc, 31, 0.06, 0.0), mut allocs)!
	l1_hc_up := vwpg_upload_f16(vwpg_det_f16_weights(k_hc * hc_lowrank, 32, 0.06, 0.0), mut allocs)!
	l1_hc_inj := vwpg_upload_f16(vwpg_det_f16_weights(hc_mult * k_hc, 33, 0.06, 0.0), mut allocs)!
	l1_q := vwpg_upload_f16(vwpg_det_f16_weights(q_dim * hidden, 34, 0.08, 0.0), mut allocs)!
	l1_k := vwpg_upload_f16(vwpg_det_f16_weights(kv_dim * hidden, 35, 0.08, 0.0), mut allocs)!
	l1_v := vwpg_upload_f16(vwpg_det_f16_weights(kv_dim * hidden, 36, 0.08, 0.0), mut allocs)!
	l1_o := vwpg_upload_f16(vwpg_det_f16_weights(hidden * q_dim, 37, 0.08, 0.0), mut allocs)!
	l1_qn := vwpg_upload_f16(vwpg_det_f16_weights(head_dim, 38, 0.05, 0.0), mut allocs)!
	l1_kn := vwpg_upload_f16(vwpg_det_f16_weights(head_dim, 39, 0.05, 0.0), mut allocs)!

	m.layer_weights[1] = LayerRuntimeWeights{
		idx:              1
		kind:             .qsa_full_attention
		attn_hc_norm_w:   l1_hc_norm
		attn_hc_down_w:   l1_hc_down
		attn_hc_up_w:     l1_hc_up
		attn_hc_inject_w: l1_hc_inj
		q_proj:           l1_q
		q_out_dim:        q_dim
		k_proj:           l1_k
		v_proj:           l1_v
		o_proj:           l1_o
		q_norm_w:         l1_qn
		k_norm_w:         l1_kn
		q_lin:            LinearTensor{ w: l1_q, sc: unsafe { nil }, is_exl3: false, out_dim: q_dim }
		k_lin:            LinearTensor{ w: l1_k, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
		v_lin:            LinearTensor{ w: l1_v, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
		o_lin:            LinearTensor{ w: l1_o, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
	}

	if with_mtp {
		m.mtp_head.active = true
		m.mtp_head.pre_fc_norm_hidden_w = vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 50, 0.05, 0.0), mut allocs)!
		m.mtp_head.pre_fc_norm_hidden_len = k_hc
		m.mtp_head.pre_fc_norm_embed_w = vwpg_upload_f16(vwpg_det_f16_weights(hidden, 51, 0.05, 0.0), mut allocs)!
		fch_w := vwpg_upload_f16(vwpg_det_f16_weights(hidden * hidden, 52, 0.08, 0.0), mut allocs)!
		fce_w := vwpg_upload_f16(vwpg_det_f16_weights(hidden * hidden, 53, 0.08, 0.0), mut allocs)!
		m.mtp_head.fc_hidden_lin = LinearTensor{ w: fch_w, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
		m.mtp_head.fc_embed_lin = LinearTensor{ w: fce_w, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
		m.mtp_head.proj_w = fch_w
		m.mtp_head.mixer_hc_norm_w = vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 54, 0.05, 0.0), mut allocs)!
		m.mtp_head.mixer_hc_down_w = vwpg_upload_f16(vwpg_det_f16_weights(hc_lowrank * k_hc, 55, 0.06, 0.0), mut allocs)!
		m.mtp_head.mixer_hc_up_w = vwpg_upload_f16(vwpg_det_f16_weights(k_hc * hc_lowrank, 56, 0.06, 0.0), mut allocs)!
		m.mtp_head.norm_w = m.mtp_head.mixer_hc_norm_w
		m.mtp_head.lm_head_w = m.act.lm_head_w

		ma_norm := vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 60, 0.05, 0.0), mut allocs)!
		ma_down := vwpg_upload_f16(vwpg_det_f16_weights(hc_lowrank * k_hc, 61, 0.06, 0.0), mut allocs)!
		ma_up := vwpg_upload_f16(vwpg_det_f16_weights(k_hc * hc_lowrank, 62, 0.06, 0.0), mut allocs)!
		ma_inj := vwpg_upload_f16(vwpg_det_f16_weights(hc_mult * k_hc, 63, 0.06, 0.0), mut allocs)!
		mm_norm := vwpg_upload_f16(vwpg_det_f16_weights(k_hc, 64, 0.05, 0.0), mut allocs)!
		mm_down := vwpg_upload_f16(vwpg_det_f16_weights(hc_lowrank * k_hc, 65, 0.06, 0.0), mut allocs)!
		mm_up := vwpg_upload_f16(vwpg_det_f16_weights(k_hc * hc_lowrank, 66, 0.06, 0.0), mut allocs)!
		mm_inj := vwpg_upload_f16(vwpg_det_f16_weights(hc_mult * k_hc, 67, 0.06, 0.0), mut allocs)!
		mq := vwpg_upload_f16(vwpg_det_f16_weights(q_dim * hidden, 68, 0.08, 0.0), mut allocs)!
		mk := vwpg_upload_f16(vwpg_det_f16_weights(kv_dim * hidden, 69, 0.08, 0.0), mut allocs)!
		mv := vwpg_upload_f16(vwpg_det_f16_weights(kv_dim * hidden, 70, 0.08, 0.0), mut allocs)!
		mo := vwpg_upload_f16(vwpg_det_f16_weights(hidden * q_dim, 71, 0.08, 0.0), mut allocs)!
		mqn := vwpg_upload_f16(vwpg_det_f16_weights(head_dim, 72, 0.05, 0.0), mut allocs)!
		mkn := vwpg_upload_f16(vwpg_det_f16_weights(head_dim, 73, 0.05, 0.0), mut allocs)!

		m.mtp_head.layer0 = LayerRuntimeWeights{
			idx:              0
			kind:             .qsa_full_attention
			attn_hc_norm_w:   ma_norm
			attn_hc_down_w:   ma_down
			attn_hc_up_w:     ma_up
			attn_hc_inject_w: ma_inj
			mlp_hc_norm_w:    mm_norm
			mlp_hc_down_w:    mm_down
			mlp_hc_up_w:      mm_up
			mlp_hc_inject_w:  mm_inj
			q_proj:           mq
			q_out_dim:        q_dim
			k_proj:           mk
			v_proj:           mv
			o_proj:           mo
			q_norm_w:         mqn
			k_norm_w:         mkn
			q_lin:            LinearTensor{ w: mq, sc: unsafe { nil }, is_exl3: false, out_dim: q_dim }
			k_lin:            LinearTensor{ w: mk, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
			v_lin:            LinearTensor{ w: mv, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
			o_lin:            LinearTensor{ w: mo, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
		}
	}

	if cfg.hc_int8 {
		m.quantize_hc_int8_weights()!
	}

	return &m, allocs
}

// =============================================================================
// TEST 5: qwen4_ple_diag.v — run_linear, f16_u16_to_f32, ple_decode_range,
//         execute_ple_injection (GPU vs CPU ref, multi-slot, staged_verify, tree),
//         probe_band, probe_logits, taps, write_fp16_slot/seal_fp16_page, profiler
// =============================================================================
fn test_gpu_ple_injection_and_diagnostics() {
	assert cuda.is_cuda_enabled()
	hidden := 256
	hc_mult := 4
	hc_hidden := hc_mult * hidden
	ple_dim := 32
	k_sz := 4
	dilation := 3
	win := (k_sz - 1) * dilation

	mut m, allocs := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets:  []
		hc_int8:        false
		sealkv_enabled: true
	}, false) or { panic(err) }
	defer {
		m.close()
		vwpg_free_allocs(allocs)
	}

	mut extra_allocs := []voidptr{}
	defer {
		vwpg_free_allocs(extra_allocs)
	}

	// 1. run_linear nil guard + dense GPU vs CPU exact check
	assert m.run_linear(m.act.normed, &LinearTensor{}, m.act.q_buf, 1, 16, 16) == cuda.es_err_invalid_arg
	x_f16 := vwpg_det_f16_weights(16, 201, 0.5, 0.0)
	w_f16 := vwpg_det_f16_weights(16 * 16, 202, 0.25, 0.0)
	d_x := vwpg_upload_f16(x_f16, mut extra_allocs) or { panic(err) }
	d_w := vwpg_upload_f16(w_f16, mut extra_allocs) or { panic(err) }
	d_y := cuda.malloc_device(16 * 2) or { panic(err) }
	extra_allocs << d_y
	rc_lin := m.run_linear(d_x, &LinearTensor{ w: d_w, sc: unsafe { nil }, is_exl3: false }, d_y, 1, 16, 16)
	assert rc_lin == 0
	assert cuda.stream_synchronize(m.streams.compute) == 0
	mut y_got := []u16{len: 16}
	vwpg_device_to_host(y_got.data, d_y, 16 * 2)
	for r := 0; r < 16; r++ {
		mut acc := f32(0.0)
		for k := 0; k < 16; k++ {
			acc += f16_u16_to_f32(x_f16[k]) * f16_u16_to_f32(w_f16[r * 16 + k])
		}
		assert math.abs(f16_u16_to_f32(y_got[r]) - acc) < f32(2e-2)
	}

	// 2. execute_ple_injection: bounds/early-return guards + GPU vs CPU numerical parity
	// Prepare synthetic PLE weights (host + GPU)
	kp_h := vwpg_det_f16_weights(hc_hidden * ple_dim, 301, 0.08, 0.0)
	vp_h := vwpg_det_f16_weights(hidden * ple_dim, 302, 0.08, 0.0)
	nk_h := vwpg_det_f16_weights(hc_hidden, 303, 0.05, 0.0)
	nq_h := vwpg_det_f16_weights(hc_hidden, 304, 0.05, 0.0)
	nc_h := vwpg_det_f16_weights(hc_hidden, 305, 0.05, 0.0)
	cv_h := vwpg_det_f16_weights(hc_hidden * k_sz, 306, 0.12, 0.0)

	ple_lw := LayerRuntimeWeights{
		ple_key_proj_w:   vwpg_upload_f16(kp_h, mut extra_allocs) or { panic(err) }
		ple_value_proj_w: vwpg_upload_f16(vp_h, mut extra_allocs) or { panic(err) }
		ple_norm_key_w:   vwpg_upload_f16(nk_h, mut extra_allocs) or { panic(err) }
		ple_norm_query_w: vwpg_upload_f16(nq_h, mut extra_allocs) or { panic(err) }
		ple_norm_conv_w:  vwpg_upload_f16(nc_h, mut extra_allocs) or { panic(err) }
		ple_conv1d_w:     vwpg_upload_f16(cv_h, mut extra_allocs) or { panic(err) }
	}
	m.ple_state.key_proj_f16 = kp_h
	m.ple_state.val_proj_f16 = vp_h
	m.ple_state.norm_key_f16 = nk_h
	m.ple_state.norm_qry_f16 = nq_h
	m.ple_state.norm_cnv_f16 = nc_h
	m.ple_state.conv1d_f16 = cv_h
	m.ple_state.conv_state_slots = 4
	conv_bytes := u64(4 * win * hc_hidden) * 4
	conv_dev := cuda.malloc_device(conv_bytes) or { panic(err) }
	extra_allocs << conv_dev
	assert cuda.memset_async(conv_dev, 0, conv_bytes, m.streams.compute) == 0
	m.ple_state.conv_state_dev = unsafe { &f32(conv_dev) }

	rows_seq := 3
	mut emb_f32 := []f32{len: rows_seq * ple_dim}
	mut emb_f16 := []u16{len: rows_seq * ple_dim}
	for i := 0; i < emb_f32.len; i++ {
		v := f32(math.sin(f64(i * 11 + 5) * 0.21)) * f32(0.4)
		emb_f16[i] = f32_to_f16_bits(v)
		emb_f32[i] = f16_u16_to_f32(emb_f16[i])
	}
	m.ple_state.emb_f16_dev = vwpg_upload_f16(emb_f16, mut extra_allocs) or { panic(err) }

	mut init_streams := []f32{len: rows_seq * hc_hidden}
	for i := 0; i < init_streams.len; i++ {
		init_streams[i] = f32(math.cos(f64(i * 7 + 3) * 0.13)) * f32(0.3)
	}

	// Guard: loaded=false and ple_dim=0 must be clean no-ops
	m.ple_state.loaded = false
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(init_streams.len) * 4)
	m.execute_ple_injection(&ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, false, unsafe { &i32(nil) }) or { panic(err) }
	mut after_noop := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(after_noop.data, voidptr(m.hc_slots.streams_f32), u64(after_noop.len) * 4)
	assert vwpg_max_abs_diff(after_noop, init_streams) == f32(0.0)

	m.ple_state.loaded = true
	m.execute_ple_injection(&ple_lw, [i32(0)], rows_seq, hidden, hc_mult, 0, []f32{}, false, unsafe { &i32(nil) }) or { panic(err) }

	// Single-slot sequence (rows=3): GPU path vs CPU reference path
	m.ple_state.gpu_ready = true
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(init_streams.len) * 4)
	m.execute_ple_injection(&ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, false, unsafe { &i32(nil) }) or { panic(err) }
	mut gpu_out := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(gpu_out.data, voidptr(m.hc_slots.streams_f32), u64(gpu_out.len) * 4)

	m.ple_state.gpu_ready = false
	m.ple_state.slot_conv_st = map[int][]f32{}
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(init_streams.len) * 4)
	m.execute_ple_injection(&ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, false, unsafe { &i32(nil) }) or { panic(err) }
	mut cpu_out := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(cpu_out.data, voidptr(m.hc_slots.streams_f32), u64(cpu_out.len) * 4)

	ple_seq_err := vwpg_max_abs_diff(gpu_out, cpu_out)
	assert ple_seq_err < f32(2e-2)
	// Positive control: PLE actually modified streams!
	assert vwpg_max_abs_diff(gpu_out, init_streams) > f32(1e-2)

	// Staged verify (staged_verify=true): produces identical streams to non-verify when given the same starting state
	assert cuda.memset_async(conv_dev, 0, conv_bytes, m.streams.compute) == 0
	m.ple_state.gpu_ready = true
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(init_streams.len) * 4)
	m.execute_ple_injection(&ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, true, unsafe { &i32(nil) }) or { panic(err) }
	mut verify_out := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(verify_out.data, voidptr(m.hc_slots.streams_f32), u64(verify_out.len) * 4)
	assert vwpg_max_abs_diff(verify_out, gpu_out) < f32(1e-5)

	// Multi-slot (rows=2, slot_ids=[1, 2]): GPU path vs CPU reference path
	assert cuda.memset_async(conv_dev, 0, conv_bytes, m.streams.compute) == 0
	ms_slots := [i32(1), i32(2)]
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_slots), ms_slots.data, u64(ms_slots.len) * 4)
	m.ple_state.gpu_ready = true
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(2 * hc_hidden) * 4)
	m.execute_ple_injection(&ple_lw, ms_slots, 2, hidden, hc_mult, ple_dim, emb_f32[0..2 * ple_dim], false, unsafe { &i32(nil) }) or { panic(err) }
	mut ms_gpu := []f32{len: 2 * hc_hidden}
	m.streams.dma_d2h_sync(ms_gpu.data, voidptr(m.hc_slots.streams_f32), u64(ms_gpu.len) * 4)

	m.ple_state.gpu_ready = false
	m.ple_state.slot_conv_st = map[int][]f32{}
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(2 * hc_hidden) * 4)
	m.execute_ple_injection(&ple_lw, ms_slots, 2, hidden, hc_mult, ple_dim, emb_f32[0..2 * ple_dim], false, unsafe { &i32(nil) }) or { panic(err) }
	mut ms_cpu := []f32{len: 2 * hc_hidden}
	m.streams.dma_d2h_sync(ms_cpu.data, voidptr(m.hc_slots.streams_f32), u64(ms_cpu.len) * 4)
	ple_ms_err := vwpg_max_abs_diff(ms_gpu, ms_cpu)
	assert ple_ms_err < f32(2e-2)

	// Tree verify (d_parent_idx != nil) on GPU: executes cleanly with finite output
	m.ple_state.gpu_ready = true
	tree_par := [i32(-1), i32(0), i32(0)]
	d_par := cuda.malloc_device(u64(tree_par.len) * 4) or { panic(err) }
	extra_allocs << d_par
	assert cuda.memcpy_sync(d_par, tree_par.data, u64(tree_par.len) * 4, cuda.cuda_memcpy_host_to_device) == 0
	tree_slots := [i32(0), i32(0), i32(0)]
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_slots), tree_slots.data, u64(tree_slots.len) * 4)
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(rows_seq * hc_hidden) * 4)
	m.execute_ple_injection(&ple_lw, tree_slots, rows_seq, hidden, hc_mult, ple_dim, emb_f32, true, unsafe { &i32(d_par) }) or { panic(err) }
	mut tree_out := []f32{len: rows_seq * hc_hidden}
	m.streams.dma_d2h_sync(tree_out.data, voidptr(m.hc_slots.streams_f32), u64(tree_out.len) * 4)
	for v in tree_out {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
	}

	// 3. ple_decode_range empty-range / safe invocation
	empty_ple := loader.PleTable{
		num_heads: 1
		head_dim:  4
		row_words: 2
		row_bytes: 8
	}
	rids := [i64(0)]
	mut d_dst16 := []u16{len: 4}
	mut d_dst32 := []f32{len: 4}
	ple_decode_range(&empty_ple, &rids[0], unsafe { &d_dst16[0] }, unsafe { &d_dst32[0] }, 0, 0, 4)

	// 4. probe_band & probe_logits (including regression test for NaN at index 0 + negative finite logits)
	m.probe_band('nil_guard', unsafe { nil }, &[]f32{}, 0) or { panic(err) }
	band_vals := [f32(1.25), f32(-2.5), f32(0.0), f32(3.75)]
	d_band := vwpg_upload_f32(band_vals, mut extra_allocs) or { panic(err) }
	m.probe_band('ok_band', d_band, &band_vals, 0) or { panic(err) }

	nan_neg_logits := [math.f32_from_bits(0x7FC00000), f32(-5.0), f32(-1.5), f32(-8.0)]
	d_nan_logits := vwpg_upload_f32(nan_neg_logits, mut extra_allocs) or { panic(err) }
	m.logit_probe_done = false
	m.probe_logits(d_nan_logits, nan_neg_logits.len)
	assert m.logit_probe_done
	// Second call is a one-shot no-op
	m.probe_logits(d_nan_logits, nan_neg_logits.len)

	// 5. ensure_taps / tap_selected / tap_stage
	tap_dir := '/tmp/esv_taps_test_${os.getpid()}'
	os.rmdir_all(tap_dir) or {}
	defer {
		os.rmdir_all(tap_dir) or {}
	}
	prev_taps := os.getenv('ES_DEBUG_TAPS')
	prev_stages := os.getenv('ES_DEBUG_TAP_STAGES')
	os.setenv('ES_DEBUG_TAPS', tap_dir, true)
	os.setenv('ES_DEBUG_TAP_STAGES', 'L*:boundary_hidden,final:*,exact_stage', true)
	defer {
		if prev_taps.len > 0 {
			os.setenv('ES_DEBUG_TAPS', prev_taps, true)
		} else {
			os.unsetenv('ES_DEBUG_TAPS')
		}
		if prev_stages.len > 0 {
			os.setenv('ES_DEBUG_TAP_STAGES', prev_stages, true)
		} else {
			os.unsetenv('ES_DEBUG_TAP_STAGES')
		}
	}
	m.tap_checked = false
	m.tap_all = false
	m.tap_sel = []string{}
	m.tap_dir = ''
	m.ensure_taps()
	assert m.tap_dir == tap_dir
	assert m.tap_selected('L0:boundary_hidden')
	assert m.tap_selected('final:logits')
	assert m.tap_selected('exact_stage')
	assert !m.tap_selected('L0:other_stage')

	m.tap_step = 7
	m.tap_stage('L0:boundary_hidden', d_band, 1, 4, true) or { panic(err) }
	m.tap_stage('final:f16', d_x, 1, 16, false) or { panic(err) }
	m.tap_stage('L0:other_stage', d_band, 1, 4, true) or { panic(err) } // filtered out
	bin_f32 := os.read_bytes(os.join_path(tap_dir, '7_L0_boundary_hidden.bin')) or { panic(err) }
	assert bin_f32.len == 16
	for i := 0; i < 4; i++ {
		got_bits := binary.little_endian_u32(bin_f32[i * 4..i * 4 + 4])
		assert got_bits == math.f32_bits(band_vals[i])
	}
	assert !os.exists(os.join_path(tap_dir, '7_L0_other_stage.bin'))
	csv_txt := os.read_file(os.join_path(tap_dir, 'taps.csv')) or { panic(err) }
	assert csv_txt.contains('L0:boundary_hidden,7,7_L0_boundary_hidden.bin,1,f32')
	assert csv_txt.contains('final:f16,7,7_final_f16.bin,1,f16')

	// 6. write_fp16_slot & seal_fp16_page
	m.write_fp16_slot(0, 0, 0)
	assert cuda.stream_synchronize(m.streams.compute) == 0
	mut slot_rb := i32(-99)
	assert cuda.memcpy_sync(voidptr(&slot_rb), voidptr(m.kv_bufs.page_fp16_slot), 4, cuda.cuda_memcpy_device_to_host) == 0
	assert slot_rb == 0
	m.seal_fp16_page(0, m.manifest.cfg.num_key_value_heads, m.manifest.cfg.head_dim) or { panic(err) }
	assert cuda.stream_synchronize(m.streams.compute) == 0

	// 7. ensure_prof / prof_mark / stage_breakdown / to_breakdown / format_line
	prev_prof := os.getenv('ESV_PROFILE_STAGES')
	os.setenv('ESV_PROFILE_STAGES', '1', true)
	defer {
		if prev_prof.len > 0 {
			os.setenv('ESV_PROFILE_STAGES', prev_prof, true)
		} else {
			os.unsetenv('ESV_PROFILE_STAGES')
		}
	}
	m.prof.checked = false
	m.prof.enabled = false
	m.ensure_prof()
	assert m.prof.enabled
	m.prof.active = false
	assert m.prof_mark() == 0
	m.prof.active = true
	assert m.prof_mark() > 0
	sb_init := m.stage_breakdown()
	assert sb_init.enabled
	sp := StageProfiler{
		ple_us:           1000
		gr_mix_us:        2000
		gdn_proj_us:      3000
		gdn_recur_us:     4000
		qsa_proj_us:      5000
		qsa_attn_us:      6000
		moe_route_us:     7000
		moe_experts_us:   8000
		shared_expert_us: 9000
		lm_head_us:       10000
	}
	bd := sp.to_breakdown(1000.0)
	assert bd.enabled
	assert math.abs(bd.ple_ms - 1.0) < 1e-6
	assert math.abs(bd.lm_head_sample_ms - 10.0) < 1e-6
	fmt_p := sp.format_line('decode', 1000.0)
	assert fmt_p.contains('[ESV_PROFILE] decode total=55.00ms')
	assert fmt_p.contains('ple=1.00') && fmt_p.contains('lm_head_sample=10.00')

	println('[vwpg-5] ple_injection_and_diagnostics: seq_err=${ple_seq_err:.6f} ms_err=${ple_ms_err:.6f} PASS')
}

// =============================================================================
// TEST 6: End-to-end Qwen4ExpModel cross-phase CUDA graph lifecycle:
//         capture rows=1 decode graph -> run large prefill (rows=160 triggering
//         workspace growth) -> replay captured rows=1 decode graph ->
//         assert zero CUDA error and bit-exact logits matching eager decode
// =============================================================================
fn test_gpu_cross_phase_cuda_graph_lifecycle() {
	assert cuda.is_cuda_enabled()
	slot0_pfx := vwpg_seq_tokens(4, 61)
	slot0_dec := vwpg_seq_tokens(5, 62)
	slot1_big_pf := vwpg_seq_tokens(160, 63)

	bt_s0 := [i32(0), i32(1)]
	mut bt_s1 := []i32{len: 10}
	for p := 0; p < 10; p++ {
		bt_s1[p] = i32(4 + p)
	}

	// Graph-enabled model with rows=1 bucket
	mut m_gr, allocs_gr := vwpg_build_tiny_model(config.RuntimeConfig{
		max_seq_len:    256
		page_size:      16
		max_batch_size: 4
		contexts:       4
		hc_int8:        false
		graph_buckets:  [1]
	}, false) or { panic(err) }
	defer {
		m_gr.close()
		vwpg_free_allocs(allocs_gr)
	}

	// Eager reference model (identical weights, no CUDA graphs)
	mut m_eg, allocs_eg := vwpg_build_tiny_model(config.RuntimeConfig{
		max_seq_len:    256
		page_size:      16
		max_batch_size: 4
		contexts:       4
		hc_int8:        false
		graph_buckets:  []
	}, false) or { panic(err) }
	defer {
		m_eg.close()
		vwpg_free_allocs(allocs_eg)
	}

	// Phase 1: Slot 0 prefill (4 tokens) + 2 decode steps (step 0 captures rows=1 graph, step 1 replays)
	_ = m_gr.forward_step(vwpg_greedy_batch(slot0_pfx, vwpg_positions(0, 4), [i32(0)], bt_s0, [i32(0)], 4, true, false)) or {
		panic(err)
	}
	_ = m_eg.forward_step(vwpg_greedy_batch(slot0_pfx, vwpg_positions(0, 4), [i32(0)], bt_s0, [i32(0)], 4, true, false)) or {
		panic(err)
	}

	mut pre_pf_replayed := false
	for t := 0; t < 2; t++ {
		pos := 4 + t
		res_gr := m_gr.forward_step(vwpg_greedy_batch([slot0_dec[t]], [i32(pos)], [i32(pos)], bt_s0, [i32(0)], 1, false, true)) or {
			panic(err)
		}
		if t == 1 && res_gr.graph_replayed {
			pre_pf_replayed = true
		}
		_ = m_eg.forward_step(vwpg_greedy_batch([slot0_dec[t]], [i32(pos)], [i32(pos)], bt_s0, [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	assert pre_pf_replayed
	flat_cap_before := m_gr.kv_bufs.flat_kv_cap
	scores_cap_before := m_gr.kv_bufs.uniprefill_scores_cap

	// Phase 2: Large prefill (chunk 1 = 16 tokens + chunk 2 = 144 tokens -> rows=144 > 128) on slot 1.
	// rows=144 exceeds the 128-row MoE prealloc workspace, while chunk 2 QSA uses direct paged
	// nvfp4_paged_prefill_gqa_tc (gqa_ratio <= 8), so flat_kv_cap need not grow.
	pf1 := m_gr.forward_step(vwpg_greedy_batch(slot1_big_pf[0..16], vwpg_positions(0, 16), [i32(0)], bt_s1, [i32(1)], 16, true, false)) or {
		panic(err)
	}
	pf2 := m_gr.forward_step(vwpg_greedy_batch(slot1_big_pf[16..160], vwpg_positions(16, 144), [i32(16)], bt_s1, [i32(1)], 144, true, false)) or {
		panic(err)
	}
	assert cuda.stream_synchronize(m_gr.streams.compute) == 0
	assert !pf1.graph_replayed && !pf2.graph_replayed
	assert pf1.qsa_steps > 0 && pf2.qsa_steps > 0 && pf2.moe_steps > 0
	assert m_gr.kv_bufs.flat_kv_cap >= flat_cap_before && m_gr.kv_bufs.uniprefill_scores_cap >= scores_cap_before

	// Phase 3: Replay the previously captured rows=1 decode CUDA graph on slot 0
	mut post_pf_replays := 0
	mut total_diff_bits := 0
	mut max_err := f32(0.0)
	for t := 2; t < 5; t++ {
		pos := 4 + t
		res_gr := m_gr.forward_step(vwpg_greedy_batch([slot0_dec[t]], [i32(pos)], [i32(pos)], bt_s0, [i32(0)], 1, false, true)) or {
			panic(err)
		}
		if res_gr.graph_replayed {
			post_pf_replays++
		}
		if t >= 3 {
			assert res_gr.graph_replayed
		}
		assert cuda.stream_synchronize(m_gr.streams.compute) == 0

		_ = m_eg.forward_step(vwpg_greedy_batch([slot0_dec[t]], [i32(pos)], [i32(pos)], bt_s0, [i32(0)], 1, false, false)) or {
			panic(err)
		}
		l_gr := vwpg_read_logits(m_gr, 0)
		l_eg := vwpg_read_logits(m_eg, 0)
		d := vwpg_max_abs_diff(l_gr, l_eg)
		if d > max_err {
			max_err = d
		}
		for i := 0; i < l_gr.len; i++ {
			if math.f32_bits(l_gr[i]) != math.f32_bits(l_eg[i]) {
				total_diff_bits++
			}
		}
		assert vwpg_argmax(l_gr) == vwpg_argmax(l_eg)
	}
	println('[vwpg-6] cross_phase_cuda_graph_lifecycle: post_pf_replays=${post_pf_replays} flat_cap=${flat_cap_before}->${m_gr.kv_bufs.flat_kv_cap} diff_bits=${total_diff_bits} max_err=${max_err:.8f}')
	assert post_pf_replays >= 2
	assert total_diff_bits == 0

	// Direct qwen4_layers.v helper coverage: run_linear_on_stream valid + nil guard
	assert m_gr.run_linear_on_stream(m_gr.act.normed, &LinearTensor{}, m_gr.act.q_buf, 1, m_gr.manifest.cfg.hidden_size, m_gr.manifest.cfg.hidden_size, m_gr.streams.compute) == cuda.es_err_invalid_arg
	rc_lin := m_gr.run_linear_on_stream(m_gr.act.normed, &LinearTensor{ w: m_gr.layer_weights[1].q_proj }, m_gr.act.q_buf, 1, m_gr.manifest.cfg.hidden_size, m_gr.manifest.cfg.hidden_size, m_gr.streams.compute)
	assert rc_lin == 0
	assert cuda.stream_synchronize(m_gr.streams.compute) == 0

	// Phase 4: Wide verify rows=64 must bypass CUDA graph capture (eager Tensor Core path)
	// and produce finite valid argmax tokens with zero corruption.
	mut wide_toks := []u32{cap: 64}
	mut wide_pos := []i32{cap: 64}
	for i := 0; i < 64; i++ {
		wide_toks << u32(10 + (i % 16))
		wide_pos << i32(9 + i)
	}
	res_w64 := m_gr.forward_step(vwpg_greedy_batch(wide_toks, wide_pos, wide_pos, bt_s0, [i32(0)], 64, false, true)) or {
		panic(err)
	}
	assert !res_w64.graph_replayed
	assert res_w64.next_tokens.len == 64
	for tok in res_w64.next_tokens {
		assert tok >= 0 && tok < m_gr.manifest.cfg.vocab_size
	}
}
