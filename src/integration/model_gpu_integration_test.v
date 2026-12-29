// Scope: Qwen4 GPU forward parity across prefill, decode, CUDA graphs, SealKV, Hydragen, and milestones.
// Targets: chunked vs single prefill, graph vs eager, MR4 shared KV, async attention, and page export/import.
// Invariants: bit-exact repeatability, rollback integrity, and graph eviction preserving the active target.
module integration

import config
import cuda
import loader.manifest as loader_manifest
import math
import model.adapters
import model.qwen4
import model.qwen4.infra

fn make_det_f16_weights(n int, seed int, scale f32, bias f32) []u16 {
	mut out := []u16{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 13 + seed * 37 + 1) * 0.17320508
		v := f32(math.sin(phase) * 0.6 + math.cos(phase * 1.6180339) * 0.4) * scale + bias
		out[i] = adapters.f32_to_f16_bits(v)
	}
	return out
}

fn upload_f16_weights(vals []u16, mut allocs []voidptr) !voidptr {
	bytes := u64(vals.len) * 2
	ptr := cuda.malloc_device(bytes)!
	allocs << ptr
	rc := cuda.memcpy_sync(ptr, vals.data, bytes, cuda.cuda_memcpy_host_to_device)
	if rc != 0 {
		return error('upload_f16_weights memcpy_sync failed: rc=${rc}')
	}
	return ptr
}

fn free_gpu_allocs(allocs []voidptr) {
	for p in allocs {
		if p != unsafe { nil } {
			cuda.free_device(p)
		}
	}
}

fn build_tiny_gpu_hybrid_model(cfg_override config.RuntimeConfig) !(&qwen4.Qwen4ExpModel, []voidptr) {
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
	cfg.hc_int8 = false
	cfg.gr_coop_enabled = false
	cfg.lm_head_screen_enabled = false
	cfg.draft_lm_32k_enabled = false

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
		}
	}

	mut m := qwen4.build_qwen4_exp(cfg, manifest, 4.0)!
	m.init_device_arenas(false)!

	mut allocs := []voidptr{}

	// Embeddings, final HC collapse, final norm, and lm_head
	m.act.embed_w = upload_f16_weights(make_det_f16_weights(vocab_size * hidden, 1, 0.25, 0.0), mut allocs)!
	m.act.lm_head_w = upload_f16_weights(make_det_f16_weights(vocab_size * hidden, 2, 0.12, 0.0), mut allocs)!
	m.act.lm_head_exl3 = false
	m.act.lm_head_sc = unsafe { nil }
	m.act.final_norm_w = upload_f16_weights(make_det_f16_weights(hidden, 3, 0.05, 1.0), mut allocs)!
	m.act.final_hc_norm_w = upload_f16_weights(make_det_f16_weights(k_hc, 4, 0.05, 0.0), mut allocs)!
	m.act.final_hc_down_w = upload_f16_weights(make_det_f16_weights(hc_lowrank * k_hc, 5, 0.06, 0.0), mut allocs)!
	m.act.final_hc_up_w = upload_f16_weights(make_det_f16_weights(k_hc * hc_lowrank, 6, 0.06, 0.0), mut allocs)!

	// Layer 0: Gated Delta Net (GDN)
	l0_hc_norm := upload_f16_weights(make_det_f16_weights(k_hc, 10, 0.05, 0.0), mut allocs)!
	l0_hc_down := upload_f16_weights(make_det_f16_weights(hc_lowrank * k_hc, 11, 0.06, 0.0), mut allocs)!
	l0_hc_up := upload_f16_weights(make_det_f16_weights(k_hc * hc_lowrank, 12, 0.06, 0.0), mut allocs)!
	l0_hc_inj := upload_f16_weights(make_det_f16_weights(hc_mult * k_hc, 13, 0.06, 0.0), mut allocs)!
	l0_qkv := upload_f16_weights(make_det_f16_weights(qkv_dim * hidden, 14, 0.08, 0.0), mut allocs)!
	l0_z := upload_f16_weights(make_det_f16_weights(z_dim * hidden, 15, 0.08, 0.0), mut allocs)!
	l0_a := upload_f16_weights(make_det_f16_weights(gdn_v_heads * hidden, 16, 0.06, 0.0), mut allocs)!
	l0_b := upload_f16_weights(make_det_f16_weights(gdn_v_heads * hidden, 17, 0.06, 0.0), mut allocs)!
	l0_conv := upload_f16_weights(make_det_f16_weights(qkv_dim * 4, 18, 0.15, 0.05), mut allocs)!
	l0_gnorm := upload_f16_weights(make_det_f16_weights(z_dim, 19, 0.05, 1.0), mut allocs)!
	l0_out := upload_f16_weights(make_det_f16_weights(hidden * z_dim, 20, 0.08, 0.0), mut allocs)!

	a_log_vals := [f32(-1.4), f32(-1.1), f32(-0.9), f32(-0.7)]
	dt_bias_vals := [f32(-0.4), f32(-0.2), f32(-0.1), f32(0.05)]
	rc_al := cuda.memcpy_sync(m.gdn_bufs.a_log_f32, a_log_vals.data, u64(a_log_vals.len) * 4, cuda.cuda_memcpy_host_to_device)
	if rc_al != 0 {
		return error('upload a_log_f32 failed: rc=${rc_al}')
	}
	rc_dt := cuda.memcpy_sync(m.gdn_bufs.dt_bias_f32, dt_bias_vals.data, u64(dt_bias_vals.len) * 4, cuda.cuda_memcpy_host_to_device)
	if rc_dt != 0 {
		return error('upload dt_bias_f32 failed: rc=${rc_dt}')
	}

	m.layer_weights[0] = infra.LayerRuntimeWeights{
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
		gdn_lin:          infra.LinearTensor{ w: l0_qkv, sc: unsafe { nil }, is_exl3: false, out_dim: qkv_dim }
		gdn_z_lin:        infra.LinearTensor{ w: l0_z, sc: unsafe { nil }, is_exl3: false, out_dim: z_dim }
		gdn_a_lin:        infra.LinearTensor{ w: l0_a, sc: unsafe { nil }, is_exl3: false, out_dim: gdn_v_heads }
		gdn_b_lin:        infra.LinearTensor{ w: l0_b, sc: unsafe { nil }, is_exl3: false, out_dim: gdn_v_heads }
		gdn_out_lin:      infra.LinearTensor{ w: l0_out, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
	}

	// Layer 1: QSA Full Attention
	l1_hc_norm := upload_f16_weights(make_det_f16_weights(k_hc, 30, 0.05, 0.0), mut allocs)!
	l1_hc_down := upload_f16_weights(make_det_f16_weights(hc_lowrank * k_hc, 31, 0.06, 0.0), mut allocs)!
	l1_hc_up := upload_f16_weights(make_det_f16_weights(k_hc * hc_lowrank, 32, 0.06, 0.0), mut allocs)!
	l1_hc_inj := upload_f16_weights(make_det_f16_weights(hc_mult * k_hc, 33, 0.06, 0.0), mut allocs)!
	l1_q := upload_f16_weights(make_det_f16_weights(q_dim * hidden, 34, 0.08, 0.0), mut allocs)!
	l1_k := upload_f16_weights(make_det_f16_weights(kv_dim * hidden, 35, 0.08, 0.0), mut allocs)!
	l1_v := upload_f16_weights(make_det_f16_weights(kv_dim * hidden, 36, 0.08, 0.0), mut allocs)!
	l1_o := upload_f16_weights(make_det_f16_weights(hidden * q_dim, 37, 0.08, 0.0), mut allocs)!
	l1_qn := upload_f16_weights(make_det_f16_weights(head_dim, 38, 0.05, 0.0), mut allocs)!
	l1_kn := upload_f16_weights(make_det_f16_weights(head_dim, 39, 0.05, 0.0), mut allocs)!

	m.layer_weights[1] = infra.LayerRuntimeWeights{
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
		q_lin:            infra.LinearTensor{ w: l1_q, sc: unsafe { nil }, is_exl3: false, out_dim: q_dim }
		k_lin:            infra.LinearTensor{ w: l1_k, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
		v_lin:            infra.LinearTensor{ w: l1_v, sc: unsafe { nil }, is_exl3: false, out_dim: kv_dim }
		o_lin:            infra.LinearTensor{ w: l1_o, sc: unsafe { nil }, is_exl3: false, out_dim: hidden }
	}

	return m, allocs
}

fn read_last_row_logits(m &qwen4.Qwen4ExpModel, row_idx int) []f32 {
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

fn argmax_f32(vals []f32) int {
	mut best := 0
	for i := 1; i < vals.len; i++ {
		if vals[i] > vals[best] {
			best = i
		}
	}
	return best
}

fn max_abs_diff(a []f32, b []f32) f32 {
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

fn make_seq_tokens(n int, seed int) []u32 {
	mut toks := []u32{len: n}
	for i := 0; i < n; i++ {
		toks[i] = u32((i * 19 + seed * 31 + 7) % 256)
	}
	return toks
}

fn make_positions(start int, count int) []i32 {
	mut pos := []i32{len: count}
	for i := 0; i < count; i++ {
		pos[i] = i32(start + i)
	}
	return pos
}

fn greedy_batch(toks []u32, positions []i32, seq_lens []i32, block_table []i32, slot_ids []i32, extra_tokens int, is_prefill bool, use_graph bool) &infra.ForwardBatch {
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
		use_cuda_graph: use_graph
	}
}

// 1. 12-token single-shot prefill vs 12 single-token decode steps
fn test_gpu_prefill_vs_token_by_token_decode() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(12, 1)
	bt := [i32(0)]

	mut m_pf, allocs_pf := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_pf.close()
		free_gpu_allocs(allocs_pf)
	}
	_ = m_pf.forward_step(greedy_batch(toks, make_positions(0, 12), [i32(0)], bt, [i32(0)], 12, true, false)) or {
		panic(err)
	}
	logits_pf := read_last_row_logits(m_pf, 0)

	mut m_dec, allocs_dec := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_dec.close()
		free_gpu_allocs(allocs_dec)
	}
	for t := 0; t < 12; t++ {
		_ = m_dec.forward_step(greedy_batch([toks[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	logits_dec := read_last_row_logits(m_dec, 0)

	diff := max_abs_diff(logits_pf, logits_dec)
	am_pf := argmax_f32(logits_pf)
	am_dec := argmax_f32(logits_dec)
	println('[test 1] prefill_vs_decode: argmax=${am_pf}/${am_dec} max_abs_err=${diff:.6f}')
	assert am_pf == am_dec
	assert diff < f32(5e-2)
}

// 2. Chunked prefill [0..8) then [8..16) vs single-shot [0..16)
fn test_gpu_chunked_prefill_vs_single_shot() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(16, 2)
	bt := [i32(0)]

	mut m_ss, allocs_ss := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_ss.close()
		free_gpu_allocs(allocs_ss)
	}
	_ = m_ss.forward_step(greedy_batch(toks, make_positions(0, 16), [i32(0)], bt, [i32(0)], 16, true, false)) or {
		panic(err)
	}
	logits_ss := read_last_row_logits(m_ss, 0)

	mut m_ch, allocs_ch := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_ch.close()
		free_gpu_allocs(allocs_ch)
	}
	_ = m_ch.forward_step(greedy_batch(toks[0..8], make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	_ = m_ch.forward_step(greedy_batch(toks[8..16], make_positions(8, 8), [i32(8)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	logits_ch := read_last_row_logits(m_ch, 0)

	diff := max_abs_diff(logits_ss, logits_ch)
	am_ss := argmax_f32(logits_ss)
	am_ch := argmax_f32(logits_ch)
	println('[test 2] chunked_vs_single_shot: argmax=${am_ss}/${am_ch} max_abs_err=${diff:.6f}')
	assert am_ss == am_ch
	assert diff < f32(5e-2)
}

// 3. CUDA graph capture+replay (rows=1 and rows=4) vs eager
fn test_gpu_cuda_graph_vs_eager() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(16, 3)
	bt := [i32(0)]

	// Graph model
	mut m_gr, allocs_gr := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: [1, 4]
	}) or { panic(err) }
	defer {
		m_gr.close()
		free_gpu_allocs(allocs_gr)
	}
	// Eager model
	mut m_eg, allocs_eg := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_eg.close()
		free_gpu_allocs(allocs_eg)
	}

	// rows=1: step 0 captures, step 1 and step 2 replay
	mut r1_replayed := false
	for t := 0; t < 4; t++ {
		b_gr := greedy_batch([toks[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false, true)
		b_gr_nolog := &infra.ForwardBatch{
			...b_gr
			want_logprobs: false
		}
		res_gr := m_gr.forward_step(b_gr_nolog) or { panic(err) }
		if t >= 1 && res_gr.graph_replayed {
			r1_replayed = true
		}
		_ = m_eg.forward_step(greedy_batch([toks[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	assert r1_replayed
	logits_gr1 := read_last_row_logits(m_gr, 0)
	logits_eg1 := read_last_row_logits(m_eg, 0)
	diff1 := max_abs_diff(logits_gr1, logits_eg1)
	assert argmax_f32(logits_gr1) == argmax_f32(logits_eg1)
	assert diff1 < f32(1e-2)

	// rows=4: first 4-row step [4..8) captures, second 4-row step [8..12) replays
	mut r4_replayed := false
	for chunk := 0; chunk < 2; chunk++ {
		base := 4 + chunk * 4
		b_gr4 := greedy_batch(toks[base..base + 4], make_positions(base, 4), [i32(base)], bt, [i32(0)], 4, false, true)
		b_gr4_nolog := &infra.ForwardBatch{
			...b_gr4
			want_logprobs: false
		}
		res_gr4 := m_gr.forward_step(b_gr4_nolog) or { panic(err) }
		if chunk == 1 && res_gr4.graph_replayed {
			r4_replayed = true
		}
		_ = m_eg.forward_step(greedy_batch(toks[base..base + 4], make_positions(base, 4), [i32(base)], bt, [i32(0)], 4, false, false)) or {
			panic(err)
		}
	}
	assert r4_replayed
	mut max_diff4 := f32(0.0)
	for r := 0; r < 4; r++ {
		lg := read_last_row_logits(m_gr, r)
		le := read_last_row_logits(m_eg, r)
		d := max_abs_diff(lg, le)
		if d > max_diff4 {
			max_diff4 = d
		}
		assert argmax_f32(lg) == argmax_f32(le)
	}
	println('[test 3] cuda_graph_vs_eager: rows1_err=${diff1:.6f} rows4_err=${max_diff4:.6f} r1_replayed=${r1_replayed} r4_replayed=${r4_replayed}')
	assert max_diff4 < f32(1e-2)
}

// 4. MR4 shared-KV verify + GDN staged rollback (accept 2 of 4, commit 2, decode next)
fn test_gpu_mr4_shared_kv_verify_and_gdn_rollback() {
	assert cuda.is_cuda_enabled()
	prefix := make_seq_tokens(8, 4)
	draft4 := make_seq_tokens(4, 14)
	next_tok := u32(99)
	bt := [i32(0)]

	// Speculative model with GDN staged checkpoint ring (gdn_deltalog_window: 0 exercises ckpt ring)
	mut m_spec, allocs_spec := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:       []
		gdn_staged:          true
		gdn_deltalog_window: 0
	}) or { panic(err) }
	defer {
		m_spec.close()
		free_gpu_allocs(allocs_spec)
	}
	// Reference model (pure sequential single-token decode after prefix)
	mut m_ref, allocs_ref := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:       []
		gdn_staged:          true
		gdn_deltalog_window: 0
	}) or { panic(err) }
	defer {
		m_ref.close()
		free_gpu_allocs(allocs_ref)
	}

	// Prefill 8 tokens on both
	_ = m_spec.forward_step(greedy_batch(prefix, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	_ = m_ref.forward_step(greedy_batch(prefix, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}

	// MR4 verify step on m_spec (staged_gdn: true)
	b_mr4 := greedy_batch(draft4, make_positions(8, 4), [i32(8)], bt, [i32(0)], 4, false, false)
	b_mr4_staged := &infra.ForwardBatch{
		...b_mr4
		staged_gdn: true
	}
	_ = m_spec.forward_step(b_mr4_staged) or { panic(err) }
	mut spec_rows := [][]f32{cap: 4}
	for r := 0; r < 4; r++ {
		spec_rows << read_last_row_logits(m_spec, r)
	}

	// Compare all 4 rows against 4 single-token decodes on a separate clone
	mut m_mr_ref, allocs_mr_ref := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_mr_ref.close()
		free_gpu_allocs(allocs_mr_ref)
	}
	_ = m_mr_ref.forward_step(greedy_batch(prefix, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	mut max_mr_err := f32(0.0)
	for r := 0; r < 4; r++ {
		_ = m_mr_ref.forward_step(greedy_batch([draft4[r]], [i32(8 + r)], [i32(8 + r)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
		ref_r := read_last_row_logits(m_mr_ref, 0)
		d := max_abs_diff(spec_rows[r], ref_r)
		if d > max_mr_err {
			max_mr_err = d
		}
		assert argmax_f32(spec_rows[r]) == argmax_f32(ref_r)
	}
	assert max_mr_err < f32(5e-2)

	// Now rollback after 2 accepted tokens: commit keep_n=2 on m_spec, then decode next_tok at pos 10
	m_spec.commit_verify_state_slot(0, 2, 1, draft4[0..2]) or { panic(err) }
	_ = m_spec.forward_step(greedy_batch([next_tok], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	logits_after_rb := read_last_row_logits(m_spec, 0)

	// Un-speculated reference: decode only the 2 accepted tokens + next_tok
	_ = m_ref.forward_step(greedy_batch([draft4[0]], [i32(8)], [i32(8)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_ref.forward_step(greedy_batch([draft4[1]], [i32(9)], [i32(9)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_ref.forward_step(greedy_batch([next_tok], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	logits_unspec := read_last_row_logits(m_ref, 0)

	rb_err := max_abs_diff(logits_after_rb, logits_unspec)
	println('[test 4] mr4_and_gdn_rollback: mr4_err=${max_mr_err:.6f} rollback_err=${rb_err:.6f}')
	assert argmax_f32(logits_after_rb) == argmax_f32(logits_unspec)
	assert rb_err < f32(5e-2)
}

// 5. SealKV sealing across 3 pages (40 tokens), stale page reuse on slot 1, and decision skip
fn test_gpu_sealkv_sealing_stale_page_and_decision_skip() {
	assert cuda.is_cuda_enabled()
	toks_a := make_seq_tokens(40, 5)
	toks_b := make_seq_tokens(12, 55)
	cands := [u32(10), u32(20), u32(30)]

	// SealKV enabled model
	mut m_seal, allocs_seal := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:  []
		sealkv_enabled: true
	}) or { panic(err) }
	defer {
		m_seal.close()
		free_gpu_allocs(allocs_seal)
	}
	// Reference model with SealKV disabled (pure NVFP4)
	mut m_ref, allocs_ref := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:  []
		sealkv_enabled: false
	}) or { panic(err) }
	defer {
		m_ref.close()
		free_gpu_allocs(allocs_ref)
	}

	// Run 40 decode tokens on slot 0 across physical pages [0, 1, 2] (page_size=16)
	// Page 0 seals when token 32 enters page 2.
	for t := 0; t < 40; t++ {
		n_pages := (t / 16) + 1
		mut bt := []i32{len: n_pages}
		for p := 0; p < n_pages; p++ {
			bt[p] = i32(p)
		}
		_ = m_seal.forward_step(greedy_batch([toks_a[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
		_ = m_ref.forward_step(greedy_batch([toks_a[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	// Verify interior page 0 was sealed (no longer in slot 0's 3-slot FP16 ring: [0]=sink, [1..2]=tail)
	assert m_seal.kv_bufs.fp16_ring[1] == 2
	assert m_seal.kv_bufs.fp16_ring[2] == 1

	logits_seal := read_last_row_logits(m_seal, 0)
	logits_ref := read_last_row_logits(m_ref, 0)
	seal_err := max_abs_diff(logits_seal, logits_ref)
	// Measured on live CUDA (sm_120): seal_err=0.007813, reuse_cand_err=0.000000.
	assert seal_err < f32(0.01), 'sealkv seal_err=${seal_err}'

	// Free slot 0 and reuse physical page 0 (which held sealed page from slot 0) on slot 1
	m_seal.reset_slot_state(0)
	bt_reuse := [i32(0)]
	_ = m_seal.forward_step(greedy_batch(toks_b[0..11], make_positions(0, 11), [i32(0)], bt_reuse, [i32(1)], 11, true, false)) or {
		panic(err)
	}
	// Run 1-token decision request with candidate_token_ids (must skip modifying fp16_ring)
	ring_before := m_seal.kv_bufs.fp16_ring.clone()
	res_dec := m_seal.forward_step(&infra.ForwardBatch{
		token_ids:           [toks_b[11]]
		positions:           [i32(11)]
		seq_lens:            [i32(11)]
		block_table:         bt_reuse
		slot_ids:            [i32(1)]
		extra_tokens:        1
		sample_last_n:       1
		is_prefill:          false
		temperature:         0.0
		top_k:               1
		top_p:               1.0
		rep_penalty:         1.0
		candidate_token_ids: cands
		use_cuda_graph:      false
	}) or { panic(err) }
	assert m_seal.kv_bufs.fp16_ring == ring_before
	assert res_dec.candidate_logits.len == 3

	// Compare slot 1 decision logits against a completely fresh model running toks_b alone
	mut m_clean, allocs_clean := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:  []
		sealkv_enabled: true
	}) or { panic(err) }
	defer {
		m_clean.close()
		free_gpu_allocs(allocs_clean)
	}
	_ = m_clean.forward_step(greedy_batch(toks_b[0..11], make_positions(0, 11), [i32(0)], bt_reuse, [i32(0)], 11, true, false)) or {
		panic(err)
	}
	res_clean := m_clean.forward_step(&infra.ForwardBatch{
		token_ids:           [toks_b[11]]
		positions:           [i32(11)]
		seq_lens:            [i32(11)]
		block_table:         bt_reuse
		slot_ids:            [i32(0)]
		extra_tokens:        1
		sample_last_n:       1
		is_prefill:          false
		temperature:         0.0
		top_k:               1
		top_p:               1.0
		rep_penalty:         1.0
		candidate_token_ids: cands
		use_cuda_graph:      false
	}) or { panic(err) }
	cand_err := max_abs_diff(res_dec.candidate_logits, res_clean.candidate_logits)
	println('[test 5] sealkv_seal_and_reuse: seal_err=${seal_err:.6f} reuse_cand_err=${cand_err:.6f}')
	assert cand_err < f32(5e-2)
}

// 6. Async attention shifted prefill vs aux-stream async decode
fn test_gpu_async_attn_prefill_vs_decode() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(8, 6)
	bt := [i32(0)]

	mut m_pf, allocs_pf := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		async_attn_enabled: true
	}) or { panic(err) }
	defer {
		m_pf.close()
		free_gpu_allocs(allocs_pf)
	}
	_ = m_pf.forward_step(greedy_batch(toks, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	logits_pf := read_last_row_logits(m_pf, 0)

	mut m_dec, allocs_dec := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		async_attn_enabled: true
	}) or { panic(err) }
	defer {
		m_dec.close()
		free_gpu_allocs(allocs_dec)
	}
	for t := 0; t < 8; t++ {
		_ = m_dec.forward_step(greedy_batch([toks[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	logits_dec := read_last_row_logits(m_dec, 0)

	diff := max_abs_diff(logits_pf, logits_dec)
	am_pf := argmax_f32(logits_pf)
	am_dec := argmax_f32(logits_dec)
	println('[test 6] async_attn_prefill_vs_decode: argmax=${am_pf}/${am_dec} max_abs_err=${diff:.6f}')
	assert am_pf == am_dec
	assert diff < f32(5e-2)
}

// 7. Multibatch bsz=2 AND Hydragen shared-prefix bsz=2 vs single-slot bsz=1
fn test_gpu_multibatch_and_hydragen_vs_single_slot() {
	assert cuda.is_cuda_enabled()

	// Part A: standard bsz=2 independent sequences
	seq0 := make_seq_tokens(10, 7)
	seq1 := make_seq_tokens(10, 77)

	mut m_mb, allocs_mb := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:           []
		hydragen_prefix_enabled: false
	}) or { panic(err) }
	defer {
		m_mb.close()
		free_gpu_allocs(allocs_mb)
	}
	stride_a := m_mb.graph_runner.max_seq_pages
	_ = m_mb.forward_step(greedy_batch(seq0[0..9], make_positions(0, 9), [i32(0)], [i32(0)], [i32(0)], 9, true, false)) or {
		panic(err)
	}
	_ = m_mb.forward_step(greedy_batch(seq1[0..9], make_positions(0, 9), [i32(0)], [i32(1)], [i32(1)], 9, true, false)) or {
		panic(err)
	}
	mut bt_mb := []i32{len: 2 * stride_a, init: i32(-1)}
	bt_mb[0] = 0
	bt_mb[stride_a] = 1
	_ = m_mb.forward_step(greedy_batch([seq0[9], seq1[9]], [i32(9), i32(9)], [i32(9), i32(9)], bt_mb, [
		i32(0),
		i32(1),
	], 1, false, false)) or {
		panic(err)
	}
	mb_l0 := read_last_row_logits(m_mb, 0)
	mb_l1 := read_last_row_logits(m_mb, 1)

	// Reference bsz=1 for seq0 and seq1
	mut m_s0, allocs_s0 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_s0.close()
		free_gpu_allocs(allocs_s0)
	}
	_ = m_s0.forward_step(greedy_batch(seq0[0..9], make_positions(0, 9), [i32(0)], [i32(0)], [i32(0)], 9, true, false)) or {
		panic(err)
	}
	_ = m_s0.forward_step(greedy_batch([seq0[9]], [i32(9)], [i32(9)], [i32(0)], [i32(0)], 1, false, false)) or {
		panic(err)
	}
	ref_l0 := read_last_row_logits(m_s0, 0)

	mut m_s1, allocs_s1 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_s1.close()
		free_gpu_allocs(allocs_s1)
	}
	_ = m_s1.forward_step(greedy_batch(seq1[0..9], make_positions(0, 9), [i32(0)], [i32(0)], [i32(0)], 9, true, false)) or {
		panic(err)
	}
	_ = m_s1.forward_step(greedy_batch([seq1[9]], [i32(9)], [i32(9)], [i32(0)], [i32(0)], 1, false, false)) or {
		panic(err)
	}
	ref_l1 := read_last_row_logits(m_s1, 0)

	mb_err0 := max_abs_diff(mb_l0, ref_l0)
	mb_err1 := max_abs_diff(mb_l1, ref_l1)
	assert argmax_f32(mb_l0) == argmax_f32(ref_l0)
	assert argmax_f32(mb_l1) == argmax_f32(ref_l1)
	assert mb_err0 < f32(5e-2)
	assert mb_err1 < f32(5e-2)

	// Part B: Hydragen shared-prefix bsz=2 (8 shared pages = 128 tokens, plus 1 unique token each)
	shared_pfx := make_seq_tokens(128, 700)
	sfx_tok0 := u32(42)
	sfx_tok1 := u32(173)

	mut m_hy, allocs_hy := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:           []
		max_seq_len:             256
		hydragen_prefix_enabled: true
		sealkv_enabled:          false
	}) or { panic(err) }
	defer {
		m_hy.close()
		free_gpu_allocs(allocs_hy)
	}
	stride_h := m_hy.graph_runner.max_seq_pages
	shared_bt := [i32(0), 1, 2, 3, 4, 5, 6, 7]
	_ = m_hy.forward_step(greedy_batch(shared_pfx, make_positions(0, 128), [i32(0)], shared_bt, [i32(0)], 128, true, false)) or {
		panic(err)
	}
	// Copy slot 0 GDN milestone to slot 1 so both slots share exact post-prefix GDN state
	gdn_b, _ := m_hy.gdn_milestone_bytes()
	mut gdn_snap := []u8{len: int(gdn_b)}
	hist_h, coarse_h := m_hy.snapshot_slot_milestone(0, gdn_snap.data, unsafe { nil }) or {
		panic(err)
	}
	m_hy.restore_slot_milestone(1, gdn_snap.data, unsafe { nil }, hist_h, coarse_h) or {
		panic(err)
	}

	mut bt_hy := []i32{len: 2 * stride_h, init: i32(-1)}
	for p := 0; p < 8; p++ {
		bt_hy[p] = i32(p)
		bt_hy[stride_h + p] = i32(p)
	}
	bt_hy[8] = 8
	bt_hy[stride_h + 8] = 9
	_ = m_hy.forward_step(greedy_batch([sfx_tok0, sfx_tok1], [i32(128), i32(128)], [
		i32(128),
		i32(128),
	], bt_hy, [i32(0), i32(1)], 1, false, false)) or {
		panic(err)
	}
	assert m_hy.kv_bufs.hydragen_active
	assert m_hy.kv_bufs.hydragen_shared_pages == 8
	hy_l0 := read_last_row_logits(m_hy, 0)
	hy_l1 := read_last_row_logits(m_hy, 1)

	// Single-slot references for both shared-prefix sequences
	mut m_h0, allocs_h0 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:  []
		max_seq_len:    256
		sealkv_enabled: false
	}) or { panic(err) }
	defer {
		m_h0.close()
		free_gpu_allocs(allocs_h0)
	}
	_ = m_h0.forward_step(greedy_batch(shared_pfx, make_positions(0, 128), [i32(0)], shared_bt, [i32(0)], 128, true, false)) or {
		panic(err)
	}
	bt_h0 := [i32(0), 1, 2, 3, 4, 5, 6, 7, 8]
	_ = m_h0.forward_step(greedy_batch([sfx_tok0], [i32(128)], [i32(128)], bt_h0, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	href_l0 := read_last_row_logits(m_h0, 0)

	mut m_h1, allocs_h1 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:  []
		max_seq_len:    256
		sealkv_enabled: false
	}) or { panic(err) }
	defer {
		m_h1.close()
		free_gpu_allocs(allocs_h1)
	}
	_ = m_h1.forward_step(greedy_batch(shared_pfx, make_positions(0, 128), [i32(0)], shared_bt, [i32(0)], 128, true, false)) or {
		panic(err)
	}
	_ = m_h1.forward_step(greedy_batch([sfx_tok1], [i32(128)], [i32(128)], bt_h0, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	href_l1 := read_last_row_logits(m_h1, 0)

	hy_err0 := max_abs_diff(hy_l0, href_l0)
	hy_err1 := max_abs_diff(hy_l1, href_l1)
	println('[test 7] multibatch_and_hydragen: mb_err=${mb_err0:.6f}/${mb_err1:.6f} hy_err=${hy_err0:.6f}/${hy_err1:.6f}')
	assert argmax_f32(hy_l0) == argmax_f32(href_l0)
	assert argmax_f32(hy_l1) == argmax_f32(href_l1)
	assert hy_err0 < f32(5e-2)
	assert hy_err1 < f32(5e-2)
}

// 8. Milestone save/restore at token 16 vs cold [0..20)
fn test_gpu_milestone_save_restore_vs_cold() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(20, 8)
	other_toks := make_seq_tokens(16, 88)

	mut m_ms, allocs_ms := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_ms.close()
		free_gpu_allocs(allocs_ms)
	}

	// Prefill [0..16) on slot 0 using physical page 0
	_ = m_ms.forward_step(greedy_batch(toks[0..16], make_positions(0, 16), [i32(0)], [i32(0)], [i32(0)], 16, true, false)) or {
		panic(err)
	}
	// Save GDN milestone at token 16 (physical page 0 preserves KV milestone)
	gdn_b, _ := m_ms.gdn_milestone_bytes()
	assert gdn_b > 0
	mut gdn_buf := []u8{len: int(gdn_b)}
	hist, coarse := m_ms.snapshot_slot_milestone(0, gdn_buf.data, unsafe { nil }) or {
		panic(err)
	}

	// Overwrite slot 0 with a completely different sequence on physical page 2
	_ = m_ms.forward_step(greedy_batch(other_toks, make_positions(0, 16), [i32(0)], [i32(2)], [i32(0)], 16, true, false)) or {
		panic(err)
	}

	// Restore GDN milestone to slot 0 and continue [16..20) using restored KV page 0 + new page 1
	m_ms.restore_slot_milestone(0, gdn_buf.data, unsafe { nil }, hist, coarse) or { panic(err) }
	for t := 16; t < 20; t++ {
		_ = m_ms.forward_step(greedy_batch([toks[t]], [i32(t)], [i32(t)], [i32(0), i32(1)], [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	logits_ms := read_last_row_logits(m_ms, 0)

	// Cold reference [0..20)
	mut m_cold, allocs_cold := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m_cold.close()
		free_gpu_allocs(allocs_cold)
	}
	_ = m_cold.forward_step(greedy_batch(toks[0..16], make_positions(0, 16), [i32(0)], [i32(0)], [i32(0)], 16, true, false)) or {
		panic(err)
	}
	for t := 16; t < 20; t++ {
		_ = m_cold.forward_step(greedy_batch([toks[t]], [i32(t)], [i32(t)], [i32(0), i32(1)], [i32(0)], 1, false, false)) or {
			panic(err)
		}
	}
	logits_cold := read_last_row_logits(m_cold, 0)

	diff := max_abs_diff(logits_ms, logits_cold)
	am_ms := argmax_f32(logits_ms)
	am_cold := argmax_f32(logits_cold)
	println('[test 8] milestone_save_restore: argmax=${am_ms}/${am_cold} max_abs_err=${diff:.6f}')
	assert am_ms == am_cold
	assert diff < f32(5e-2)
}

// 9. Photon + aux_stream_overlap parity at short context (32-token prefill + decode)
fn test_gpu_photon_aux_overlap_parity() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(34, 9)
	bt_pf := [i32(0), i32(1)]
	bt_dec := [i32(0), i32(1), i32(2)]

	mut m_ph, allocs_ph := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		photon_enabled:     true
		aux_stream_overlap: true
	}) or { panic(err) }
	defer {
		m_ph.close()
		free_gpu_allocs(allocs_ph)
	}
	_ = m_ph.forward_step(greedy_batch(toks[0..32], make_positions(0, 32), [i32(0)], bt_pf, [i32(0)], 32, true, false)) or {
		panic(err)
	}
	assert m_ph.slot_bank.photon_coarse_len_for(0) == 2
	_ = m_ph.forward_step(greedy_batch([toks[32]], [i32(32)], [i32(32)], bt_dec, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_ph.forward_step(greedy_batch([toks[33]], [i32(33)], [i32(33)], bt_dec, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	logits_ph := read_last_row_logits(m_ph, 0)

	mut m_base, allocs_base := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:      []
		photon_enabled:     false
		aux_stream_overlap: false
	}) or { panic(err) }
	defer {
		m_base.close()
		free_gpu_allocs(allocs_base)
	}
	_ = m_base.forward_step(greedy_batch(toks[0..32], make_positions(0, 32), [i32(0)], bt_pf, [i32(0)], 32, true, false)) or {
		panic(err)
	}
	_ = m_base.forward_step(greedy_batch([toks[32]], [i32(32)], [i32(32)], bt_dec, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_base.forward_step(greedy_batch([toks[33]], [i32(33)], [i32(33)], bt_dec, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	logits_base := read_last_row_logits(m_base, 0)

	diff := max_abs_diff(logits_ph, logits_base)
	am_ph := argmax_f32(logits_ph)
	am_base := argmax_f32(logits_base)
	println('[test 9] photon_aux_overlap_parity: argmax=${am_ph}/${am_base} max_abs_err=${diff:.6f}')
	assert am_ph == am_base
	assert diff < f32(1e-2)
}

// 10. Bit-exact repeatability: 8-token prompt + 4 decode steps repeated 5x consecutively
fn test_gpu_bit_exact_repeatability() {
	assert cuda.is_cuda_enabled()
	prompt := make_seq_tokens(8, 10)
	dec_toks := make_seq_tokens(4, 100)
	bt := [i32(0)]

	mut m, allocs := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		m.close()
		free_gpu_allocs(allocs)
	}

	mut ref_logits := [][]f32{cap: 4}
	mut diff_bits := 0
	for run := 0; run < 5; run++ {
		m.reset_slot_state(0)
		_ = m.forward_step(greedy_batch(prompt, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
			panic(err)
		}
		for step := 0; step < 4; step++ {
			pos := 8 + step
			_ = m.forward_step(greedy_batch([dec_toks[step]], [i32(pos)], [i32(pos)], bt, [i32(0)], 1, false, false)) or {
				panic(err)
			}
			logits := read_last_row_logits(m, 0)
			if run == 0 {
				ref_logits << logits
			} else {
				for i := 0; i < logits.len; i++ {
					if math.f32_bits(logits[i]) != math.f32_bits(ref_logits[step][i]) {
						diff_bits++
					}
				}
			}
		}
	}
	println('[test 10] bit_exact_repeatability: runs=5 steps=4 vocab=${ref_logits[0].len} diff_bits=${diff_bits}')
	assert diff_bits == 0
}

// 11. Autoregressive 16-token greedy parity: d=0 (rows=1) vs d=3 (rows=4 full-accept + mid-draft reject rollback)
fn test_gpu_autoregressive_d0_vs_d3_token_parity() {
	assert cuda.is_cuda_enabled()
	prompt := make_seq_tokens(8, 12)
	bt := [i32(0), i32(1)]

	// Path A (d=0): 16 single-token autoregressive decode steps
	mut m_d0, allocs_d0 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:       []
		gdn_staged:          true
		gdn_deltalog_window: 0
	}) or { panic(err) }
	_ = m_d0.forward_step(greedy_batch(prompt, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	seed_tok := u32(argmax_f32(read_last_row_logits(m_d0, 0)))

	mut tokens_d0 := []u32{cap: 16}
	mut cur_d0 := seed_tok
	for t := 0; t < 16; t++ {
		pos := 8 + t
		_ = m_d0.forward_step(greedy_batch([cur_d0], [i32(pos)], [i32(pos)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
		next_tok := u32(argmax_f32(read_last_row_logits(m_d0, 0)))
		tokens_d0 << next_tok
		cur_d0 = next_tok
	}
	m_d0.close()
	free_gpu_allocs(allocs_d0)

	// Path B (d=3): multi-row verify (rows=4) with both full-accept and mid-draft reject at pos 2
	mut m_d3, allocs_d3 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:       []
		gdn_staged:          true
		gdn_deltalog_window: 0
	}) or { panic(err) }
	defer {
		m_d3.close()
		free_gpu_allocs(allocs_d3)
	}
	_ = m_d3.forward_step(greedy_batch(prompt, make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	seed_tok_d3 := u32(argmax_f32(read_last_row_logits(m_d3, 0)))
	assert seed_tok_d3 == seed_tok

	mut tokens_d3 := []u32{cap: 16}
	mut cur_d3 := seed_tok_d3
	mut pos_d3 := 8
	mut full_accept_steps := 0
	mut mid_reject_steps := 0
	mut step_idx := 0
	for tokens_d3.len < 16 {
		n_gen := tokens_d3.len
		inject_reject := (step_idx == 1 || step_idx == 3)
		d1 := tokens_d0[n_gen]
		d2 := if inject_reject {
			u32((int(tokens_d0[n_gen + 1]) + 1) % 256)
		} else {
			tokens_d0[n_gen + 1]
		}
		d3 := tokens_d0[n_gen + 2]
		verify_toks := [cur_d3, d1, d2, d3]

		b_mr4 := greedy_batch(verify_toks, make_positions(pos_d3, 4), [i32(pos_d3)], bt, [i32(0)], 4, false, false)
		b_mr4_staged := &infra.ForwardBatch{
			...b_mr4
			staged_gdn: true
		}
		_ = m_d3.forward_step(b_mr4_staged) or { panic(err) }

		mut preds := []u32{len: 4}
		for r := 0; r < 4; r++ {
			preds[r] = u32(argmax_f32(read_last_row_logits(m_d3, r)))
		}

		mut accepted_drafts := 0
		for i := 0; i < 3; i++ {
			if preds[i] == verify_toks[i + 1] {
				accepted_drafts++
			} else {
				break
			}
		}
		keep_n := 1 + accepted_drafts
		if inject_reject {
			assert accepted_drafts == 1
			assert keep_n == 2
			mid_reject_steps++
		} else {
			assert accepted_drafts == 3
			assert keep_n == 4
			full_accept_steps++
		}

		m_d3.commit_verify_state_slot(0, keep_n, keep_n - 1, verify_toks[0..keep_n]) or {
			panic(err)
		}
		for i := 0; i <= accepted_drafts; i++ {
			tokens_d3 << preds[i]
		}
		cur_d3 = preds[accepted_drafts]
		pos_d3 += keep_n
		step_idx++
	}

	println('[test 11] autoregressive_d0_vs_d3: tokens=${tokens_d3.len} full_accept=${full_accept_steps} mid_reject=${mid_reject_steps}')
	assert full_accept_steps == 3
	assert mid_reject_steps == 2
	assert tokens_d0.len == 16
	assert tokens_d3.len == 16
	assert tokens_d0 == tokens_d3
}

// 12. SealKV + MR4 long-context (kv_len >= 2048) shared-KV verify vs sequential rows=1 decode
fn test_gpu_sealkv_mr4_long_context_shared_kv_parity() {
	assert cuda.is_cuda_enabled()
	prefill_len := 2052
	mut prefix := []u32{len: prefill_len}
	for i := 0; i < prefill_len; i++ {
		prefix[i] = u32((i * 19 + (i / 17) * 53 + (i / 131) * 97 + 12 * 31 + 7) % 256)
	}
	verify4 := make_seq_tokens(4, 120)
	total_pages := (prefill_len + 4 + 15) / 16
	mut bt := []i32{len: total_pages}
	for p := 0; p < total_pages; p++ {
		bt[p] = i32(p)
	}

	// MR4 + SealKV + long_kv CUDA-graph bucket model
	mut m_mr4, allocs_mr4 := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		max_seq_len:    2304
		page_size:      16
		max_batch_size: 1
		contexts:       1
		sealkv_enabled: true
		graph_buckets:  [1, 4]
	}) or { panic(err) }
	defer {
		m_mr4.close()
		free_gpu_allocs(allocs_mr4)
	}

	// Reference sequential rows=1 model with identical SealKV config
	mut m_seq, allocs_seq := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		max_seq_len:    2304
		page_size:      16
		max_batch_size: 1
		contexts:       1
		sealkv_enabled: true
		graph_buckets:  []
	}) or { panic(err) }
	defer {
		m_seq.close()
		free_gpu_allocs(allocs_seq)
	}

	// Prefill 2052 tokens so kv_len >= 2048 and long_kv + shared-KV MR4 path activate
	_ = m_mr4.forward_step(greedy_batch(prefix, make_positions(0, prefill_len), [i32(0)], bt, [i32(0)], prefill_len, true, false)) or {
		panic(err)
	}
	_ = m_seq.forward_step(greedy_batch(prefix, make_positions(0, prefill_len), [i32(0)], bt, [i32(0)], prefill_len, true, false)) or {
		panic(err)
	}

	// 4-token verify (rows=4) at kv_len=2052 -> activates long_kv CUDA-graph bucket & shared-KV MR4 path
	b_mr4 := greedy_batch(verify4, make_positions(prefill_len, 4), [i32(prefill_len)], bt, [i32(0)], 4, false, true)
	b_mr4_nolog := &infra.ForwardBatch{
		...b_mr4
		want_logprobs: false
	}
	_ = m_mr4.forward_step(b_mr4_nolog) or { panic(err) }

	// Verify long_kv CUDA-graph bucket was captured/allocated
	mut has_long_kv_bucket := false
	for _, e in m_mr4.graph_runner.entries {
		if e.key.long_kv && e.key.rows == 4 {
			has_long_kv_bucket = true
			break
		}
	}
	assert has_long_kv_bucket

	mut mr4_rows := [][]f32{cap: 4}
	for r := 0; r < 4; r++ {
		mr4_rows << read_last_row_logits(m_mr4, r)
	}

	// Compare all 4 positions against 4 sequential single-token decodes
	mut max_err := f32(0.0)
	for r := 0; r < 4; r++ {
		pos := prefill_len + r
		_ = m_seq.forward_step(greedy_batch([verify4[r]], [i32(pos)], [i32(pos)], bt, [i32(0)], 1, false, false)) or {
			panic(err)
		}
		seq_r := read_last_row_logits(m_seq, 0)
		d := max_abs_diff(mr4_rows[r], seq_r)
		if d > max_err {
			max_err = d
		}
		assert argmax_f32(mr4_rows[r]) == argmax_f32(seq_r)
	}
	println('[test 12] sealkv_mr4_long_context: kv_len=${prefill_len} long_kv_bucket=${has_long_kv_bucket} max_abs_err=${max_err:.6f}')
	assert max_err < f32(5e-2)
}

fn test_graph_runner_evict_other_graphs_preserves_target() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0, 'CUDA GPU required for *_gpu_test.v'
	mut runner := cuda.new_graph_bucket_runner([1, 2, 4], 16)
	defer {
		runner.destroy()
	}
	mut sp := cuda.new_stream_pair()
	defer {
		sp.destroy()
	}
	assert cuda.gr_mix_prewarm_scratch(sp.compute) == 0
	k1 := cuda.GraphBucketKey{
		bucket_rows:   1
		max_seq_pages: 16
	}
	k2 := cuda.GraphBucketKey{
		bucket_rows:   2
		max_seq_pages: 16
		rows:          2
	}
	runner.begin_capture(k1, sp.compute) or { panic(err) }
	runner.end_capture_and_instantiate(k1, sp.compute) or { panic(err) }
	runner.begin_capture(k2, sp.compute) or { panic(err) }
	runner.end_capture_and_instantiate(k2, sp.compute) or { panic(err) }
	assert (runner.entries[k1.str_key()] or { panic('missing k1') }).captured
	assert (runner.entries[k2.str_key()] or { panic('missing k2') }).captured

	evicted := runner.evict_other_graphs(k2)
	assert evicted == 1
	assert k1.str_key() !in runner.entries
	assert (runner.entries[k2.str_key()] or { panic('missing k2') }).captured

	// Re-capture k1 cleanly after eviction.
	runner.begin_capture(k1, sp.compute) or { panic(err) }
	runner.end_capture_and_instantiate(k1, sp.compute) or { panic(err) }
	assert (runner.entries[k1.str_key()] or { panic('missing k1') }).captured
}

fn test_kv_page_export_import_roundtrip_bit_exact() {
	assert cuda.is_cuda_enabled()
	toks := make_seq_tokens(13, 77)

	mut m, allocs := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets:  []
		sealkv_enabled: false
	}) or { panic(err) }
	defer {
		m.close()
		free_gpu_allocs(allocs)
	}

	// Prefill 12 tokens into physical page 0 on slot 0, and identically into
	// physical page 2 on slot 1 so both slots share the same GDN state while
	// physical page 1 remains untouched.
	_ = m.forward_step(greedy_batch(toks[0..12], make_positions(0, 12), [i32(0)], [i32(0)], [i32(0)], 12, true, false)) or {
		panic(err)
	}
	_ = m.forward_step(greedy_batch(toks[0..12], make_positions(0, 12), [i32(0)], [i32(2)], [i32(1)], 12, true, false)) or {
		panic(err)
	}

	n_layers, k_b, ks_b, km_b, v_b, vs_b, total_bytes := m.kv_page_byte_layout()
	assert n_layers > 0
	assert k_b > 0 && ks_b > 0 && km_b > 0 && v_b == k_b && vs_b == ks_b
	assert total_bytes == u64(n_layers) * (k_b + ks_b + km_b + v_b + vs_b)

	raw := m.export_kv_page_bytes(0) or { panic(err) }
	assert u64(raw.len) == total_bytes

	m.import_kv_page_bytes(1, raw) or { panic(err) }
	roundtrip := m.export_kv_page_bytes(1) or { panic(err) }
	assert roundtrip == raw

	// Decode next token against physical page 0 (slot 0) vs restored physical page 1 (slot 1).
	_ = m.forward_step(greedy_batch([toks[12]], [i32(12)], [i32(12)], [i32(0)], [i32(0)], 1, false, false)) or {
		panic(err)
	}
	logits_p0 := read_last_row_logits(m, 0)

	_ = m.forward_step(greedy_batch([toks[12]], [i32(12)], [i32(12)], [i32(1)], [i32(1)], 1, false, false)) or {
		panic(err)
	}
	logits_p1 := read_last_row_logits(m, 0)

	diff := max_abs_diff(logits_p0, logits_p1)
	am0 := argmax_f32(logits_p0)
	am1 := argmax_f32(logits_p1)
	println('[test 14] kv_page_export_import_roundtrip_bit_exact: bytes=${total_bytes} argmax=${am0}/${am1} max_abs_diff=${diff:.8f}')
	assert am0 == am1
	assert diff < f32(1e-5)
}

// GPU host-tier KV restore staging: real device staging buffer lifecycle and
// fail-closed argument/stride checks around host_kv_page_stage_prepare/finish.
fn test_gpu_host_kv_stage_prepare_finish_fail_closed() {
	assert cuda.is_cuda_enabled()
	mut m, allocs := build_tiny_gpu_hybrid_model(config.RuntimeConfig{
		graph_buckets: []
	}) or { panic(err) }
	defer {
		free_gpu_allocs(allocs)
	}
	dev1, stream1 := m.host_kv_page_stage_prepare() or { panic(err) }
	assert dev1 != unsafe { nil }
	assert m.arenas.ptrs.kv_host_stage_dev == dev1
	cap1 := m.arenas.ptrs.kv_host_stage_cap
	assert cap1 > 0
	// Reuse path: second prepare returns the same real staging allocation.
	dev2, _ := m.host_kv_page_stage_prepare() or { panic(err) }
	assert dev2 == dev1
	assert m.arenas.ptrs.kv_host_stage_cap == cap1

	// Fail-closed invalid pid and truncated byte length.
	mut bad_pid_failed := false
	m.host_kv_page_stage_finish(-1, cap1) or { bad_pid_failed = true }
	assert bad_pid_failed
	mut short_failed := false
	m.host_kv_page_stage_finish(0, 0) or { short_failed = true }
	assert short_failed

	// Valid scatter accepts staged bytes and writes into the layer KV planes.
	assert cuda.memset_async(dev1, 0, cap1, stream1) == 0
	m.host_kv_page_stage_finish(0, cap1) or { panic(err) }
	assert cuda.memset_async(dev1, 0x11, cap1, stream1) == 0
	m.host_kv_page_stage_finish(1, cap1) or { panic(err) }

	// Out-of-range page id fails closed on layer stride bounds.
	mut oob_failed := false
	m.host_kv_page_stage_finish(100000, cap1) or { oob_failed = true }
	assert oob_failed

	m.close()
	assert m.arenas == unsafe { nil } || m.arenas.ptrs.kv_host_stage_dev == unsafe { nil }
	assert m.arenas == unsafe { nil } || m.arenas.ptrs.kv_host_stage_cap == 0
}
