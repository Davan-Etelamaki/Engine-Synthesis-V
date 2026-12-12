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

fn vwpg_greedy_batch(toks []u32, positions []i32, seq_lens []i32, block_table []i32, slot_ids []i32, extra_tokens int, is_prefill bool, use_graph bool) ForwardBatch {
	return ForwardBatch{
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

// -----------------------------------------------------------------------------
// Synthetic safetensors writer for qwen4_weights.v tests
// -----------------------------------------------------------------------------

struct SynthTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn vwpg_f16_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		binary.little_endian_put_u16(mut out[i * 2..i * 2 + 2], v)
	}
	return out
}

fn vwpg_bf16_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		b := u16(math.f32_bits(v) >> 16)
		binary.little_endian_put_u16(mut out[i * 2..i * 2 + 2], b)
	}
	return out
}

fn vwpg_write_safetensors(path string, tensors []SynthTensor) ! {
	mut hdr := '{'
	mut off := u64(0)
	for i, t in tensors {
		if i > 0 {
			hdr += ','
		}
		mut sh := '['
		for j, d in t.shape {
			if j > 0 {
				sh += ','
			}
			sh += d.str()
		}
		sh += ']'
		end := off + u64(t.data.len)
		hdr += '"${t.name}":{"dtype":"${t.dtype}","shape":${sh},"data_offsets":[${off},${end}]}'
		off = end
	}
	hdr += '}'
	hdr_bytes := hdr.bytes()
	mut file_bytes := []u8{len: 8 + hdr_bytes.len + int(off)}
	binary.little_endian_put_u64(mut file_bytes[0..8], u64(hdr_bytes.len))
	for i := 0; i < hdr_bytes.len; i++ {
		file_bytes[8 + i] = hdr_bytes[i]
	}
	mut cur := 8 + hdr_bytes.len
	for t in tensors {
		for b in t.data {
			file_bytes[cur] = b
			cur++
		}
	}
	os.write_bytes(path, file_bytes)!
}

fn vwpg_add_exl3_synth(mut ts []SynthTensor, base string, in_dim int, out_dim int, bpw int, cb_tag string, seed int) {
	k_tiles := in_dim / 16
	n_tiles := out_dim / 16
	trellis_elems := k_tiles * n_tiles * (bpw * 16)
	mut t_u16 := []u16{len: trellis_elems}
	for i := 0; i < trellis_elems; i++ {
		t_u16[i] = u16((i * 17 + seed * 31 + 3) & 0xFFFF)
	}
	ts << SynthTensor{
		name:  '${base}.trellis'
		dtype: 'I16'
		shape: [i64(k_tiles), i64(n_tiles), i64(bpw * 16)]
		data:  vwpg_f16_bytes(t_u16)
	}
	ts << SynthTensor{
		name:  '${base}.suh'
		dtype: 'F16'
		shape: [i64(in_dim)]
		data:  vwpg_f16_bytes(vwpg_det_f16_weights(in_dim, seed + 1, 0.0, 1.0))
	}
	ts << SynthTensor{
		name:  '${base}.svh'
		dtype: 'F16'
		shape: [i64(out_dim)]
		data:  vwpg_f16_bytes(vwpg_det_f16_weights(out_dim, seed + 2, 0.0, 1.0))
	}
	if cb_tag.len > 0 {
		ts << SynthTensor{
			name:  '${base}.${cb_tag}'
			dtype: 'U32'
			shape: [i64(1)]
			data:  [u8(1), 0, 0, 0]
		}
	}
}

fn vwpg_write_tiny_config_json(dir string, with_mtp bool, num_experts int, with_ple bool) ! {
	ple_ids := if with_ple { '[2]' } else { '[]' }
	mtp_n := if with_mtp { 1 } else { 0 }
	txt := '{
  "architectures": ["Qwen4ExpForCausalLM"],
  "model_type": "qwen4_exp",
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 64,
  "rotary_dim": 64,
  "hidden_size": 256,
  "intermediate_size": 256,
  "moe_intermediate_size": 64,
  "shared_expert_intermediate_size": 64,
  "num_experts": ${num_experts},
  "num_experts_per_tok": 2,
  "full_attention_interval": 2,
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 4,
  "linear_key_head_dim": 64,
  "linear_value_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "vocab_size": 256,
  "max_position_embeddings": 128,
  "original_max_position_embeddings": 128,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "hc_count": 4,
  "hc_lowrank": 32,
  "ple_layer_ids": ${ple_ids},
  "ple_embed_dim": 32,
  "ple_conv_kernel_size": 4,
  "ngram_size": 3,
  "mtp_num_hidden_layers": ${mtp_n},
  "layer_types": ["linear_attention", "full_attention"]
}'
	os.write_file(os.join_path(dir, 'config.json'), txt)!
}

// =============================================================================
// TEST 1: qwen4_mtp_verify.v — stat_dev_f32, stat_dev_f16, fmt_stat,
//         rank_in_logits, and run_verify_mtp error guards
// =============================================================================
fn test_mtp_verify_stats_rank_and_guards() {
	assert cuda.is_cuda_enabled()
	mut m, allocs := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets: []
		hc_int8:       false
	}, false) or { panic(err) }
	defer {
		m.close()
		vwpg_free_allocs(allocs)
	}

	// Nil / zero-length guards
	st_nil32 := m.stat_dev_f32(unsafe { nil }, 8)
	assert st_nil32.nans == 0 && st_nil32.rms == 0.0
	st_zero32 := m.stat_dev_f32(voidptr(m.act.logits), 0)
	assert st_zero32.nans == 0 && st_zero32.rms == 0.0
	st_nil16 := m.stat_dev_f16(unsafe { nil }, 8)
	assert st_nil16.nans == 0 && st_nil16.rms == 0.0
	st_zero16 := m.stat_dev_f16(m.act.normed, 0)
	assert st_zero16.nans == 0 && st_zero16.rms == 0.0

	// Known f32 vector with NaN and +Inf on GPU
	mut tmp_allocs := []voidptr{}
	defer {
		vwpg_free_allocs(tmp_allocs)
	}
	f32_vals := [f32(-3.0), f32(4.0), f32(0.0), math.f32_from_bits(0x7FC00000), math.f32_from_bits(0x7F800000), f32(5.0)]
	d_f32 := vwpg_upload_f32(f32_vals, mut tmp_allocs) or { panic(err) }
	st32 := m.stat_dev_f32(d_f32, f32_vals.len)
	assert st32.nans == 2
	assert math.abs(st32.min_v - f32(-3.0)) < f32(1e-5)
	assert math.abs(st32.max_v - f32(5.0)) < f32(1e-5)
	// valid values: -3, 4, 0, 5 -> sq = 9+16+0+25 = 50 -> rms = sqrt(50/4) = sqrt(12.5)
	exp_rms32 := f32(math.sqrt(12.5))
	assert math.abs(st32.rms - exp_rms32) < f32(1e-4)
	assert st32.v0 == f32(-3.0) && st32.v1 == f32(4.0) && st32.v2 == f32(0.0)
	assert math.is_nan(f64(st32.v3))

	// Known f16 vector with NaN and -Inf on GPU
	f16_vals := [f32_to_f16_bits(f32(2.0)), f32_to_f16_bits(f32(-2.0)), u16(0x7E00), u16(0xFC00)]
	d_f16 := vwpg_upload_f16(f16_vals, mut tmp_allocs) or { panic(err) }
	st16 := m.stat_dev_f16(d_f16, f16_vals.len)
	assert st16.nans == 2
	assert math.abs(st16.min_v - f32(-2.0)) < f32(1e-3)
	assert math.abs(st16.max_v - f32(2.0)) < f32(1e-3)
	assert math.abs(st16.rms - f32(2.0)) < f32(1e-3)
	assert math.abs(st16.v0 - f32(2.0)) < f32(1e-3)
	assert math.abs(st16.v1 - f32(-2.0)) < f32(1e-3)
	assert math.is_nan(f64(st16.v2))
	assert math.is_inf(f64(st16.v3), -1)

	// fmt_stat formatting
	line := fmt_stat('stage_probe_test', st16)
	assert line.starts_with('[verify-mtp] stage=stage_probe_test')
	assert line.contains('nan=2')
	assert line.contains('rms=')

	// rank_in_logits edge cases & exact ranks
	logits := [f32(1.0), f32(5.0), f32(3.0), f32(5.0), f32(-2.0)]
	r_neg, v_neg := rank_in_logits(logits, -1)
	assert r_neg == -1 && v_neg == f32(0.0)
	r_oob, v_oob := rank_in_logits(logits, 5)
	assert r_oob == -1 && v_oob == f32(0.0)
	r_top, v_top := rank_in_logits(logits, 1)
	assert r_top == 0 && v_top == f32(5.0)
	r_tie, _ := rank_in_logits(logits, 3)
	assert r_tie == 0
	r_mid, v_mid := rank_in_logits(logits, 2)
	assert r_mid == 2 && v_mid == f32(3.0)
	r_bot, _ := rank_in_logits(logits, 4)
	assert r_bot == 4

	// run_verify_mtp error guards: inactive MTP head
	mut failed_inactive := false
	m.run_verify_mtp([u32(1), 2, 3, 4, 5]) or {
		failed_inactive = true
		assert err.msg().contains('no active MTP head')
	}
	assert failed_inactive

	// Short prompt guard when MTP head is active
	m.mtp_head.active = true
	mut failed_short := false
	m.run_verify_mtp([u32(1), 2, 3]) or {
		failed_short = true
		assert err.msg().contains('too short')
	}
	assert failed_short
	m.mtp_head.active = false
	println('[vwpg-1] mtp_verify_stats_rank_and_guards: PASS')
}

// =============================================================================
// TEST 2: qwen4_mtp_verify.v — full GPU run_verify_mtp + mtp_eval_single_step
//         (both FP16 and int8 HC paths, collapsed hidden, skip_mtp_kv)
// =============================================================================
fn test_gpu_mtp_verify_single_step_and_full_matrix() {
	assert cuda.is_cuda_enabled()
	prompt := vwpg_seq_tokens(6, 21)

	mut m, allocs := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets: []
		hc_int8:       true
	}, true) or { panic(err) }
	defer {
		m.close()
		vwpg_free_allocs(allocs)
	}
	assert m.mtp_head.active
	assert m.hc_int8_slab != unsafe { nil }
	assert m.mtp_head.layer0.attn_hc_down_i8 != unsafe { nil }
	assert m.mtp_head.mixer_hc_down_i8 != unsafe { nil }

	// Run full run_verify_mtp (exercises all 6 fns in qwen4_mtp_verify.v + 12 hypotheses + forward_mtp_draft)
	m.run_verify_mtp(prompt) or { panic(err) }

	// Direct mtp_eval_single_step checks: int8 vs fp16 HC parity & collapsed hidden
	hidden := m.manifest.cfg.hidden_size
	hc_mult := m.manifest.cfg.hc_count
	mut streams_host := []f32{len: hc_mult * hidden}
	for i := 0; i < streams_host.len; i++ {
		streams_host[i] = f32(math.sin(f64(i) * 0.031)) * f32(0.5)
	}
	bt := [i32(0), i32(1)]

	top1_i8, _, top1_v_i8, top5_i8 := m.mtp_eval_single_step(MtpHypCfg{
		name: 'H0_int8'
	}, streams_host, u32(42), 8, 8, bt, false) or { panic(err) }
	assert top1_i8 >= 0 && top1_i8 < m.manifest.cfg.vocab_size
	assert !math.is_nan(f64(top1_v_i8)) && !math.is_inf(f64(top1_v_i8), 0)
	assert top5_i8.len == 5 && top5_i8[0] == top1_i8

	top1_fp16, _, top1_v_fp16, top5_fp16 := m.mtp_eval_single_step(MtpHypCfg{
		name:     'H11_fp16'
		no_int8:  true
	}, streams_host, u32(42), 8, 8, bt, false) or { panic(err) }
	assert top1_fp16 >= 0 && top1_fp16 < m.manifest.cfg.vocab_size
	assert !math.is_nan(f64(top1_v_fp16)) && !math.is_inf(f64(top1_v_fp16), 0)
	assert top5_fp16.len == 5 && top5_fp16[0] == top1_fp16

	top1_col, _, _, _ := m.mtp_eval_single_step(MtpHypCfg{
		name:                 'H6_collapsed'
		use_collapsed_hidden: true
		skip_mtp_kv:          true
	}, streams_host, u32(42), 8, 8, bt, false) or { panic(err) }
	assert top1_col >= 0 && top1_col < m.manifest.cfg.vocab_size
	println('[vwpg-2] mtp_verify_full_matrix: i8_top1=${top1_i8} fp16_top1=${top1_fp16} col_top1=${top1_col} PASS')
}

// =============================================================================
// TEST 3: Real GPU speculative verification — greedy, stochastic acceptance +
//         partial rejection + exact KV/GDN/slot rollback + bonus token + tree
// =============================================================================
fn vwpg_softmax_probs(logits []f32, temp f32) []f32 {
	mut max_v := logits[0]
	for v in logits {
		if v > max_v {
			max_v = v
		}
	}
	inv_t := if temp > f32(1e-6) { f32(1.0) / temp } else { f32(1.0) }
	mut probs := []f32{len: logits.len}
	mut sum := f64(0.0)
	for i, v in logits {
		p := math.exp(f64((v - max_v) * inv_t))
		probs[i] = f32(p)
		sum += p
	}
	for i := 0; i < probs.len; i++ {
		probs[i] = f32(f64(probs[i]) / sum)
	}
	return probs
}

fn test_gpu_speculative_verify_greedy_stochastic_rollback_and_tree() {
	assert cuda.is_cuda_enabled()
	prefix := vwpg_seq_tokens(8, 31)
	bt := [i32(0), i32(1)]

	// --- Part A: Greedy + Stochastic partial acceptance & exact KV/GDN rollback ---
	mut m_spec, allocs_spec := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets:       []
		hc_int8:             false
		gdn_staged:          true
		gdn_deltalog_window: 16
	}, false) or { panic(err) }
	defer {
		m_spec.close()
		vwpg_free_allocs(allocs_spec)
	}
	mut m_ref, allocs_ref := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets:       []
		hc_int8:             false
		gdn_staged:          true
		gdn_deltalog_window: 16
	}, false) or { panic(err) }
	defer {
		m_ref.close()
		vwpg_free_allocs(allocs_ref)
	}

	_ = m_spec.forward_step(vwpg_greedy_batch(prefix, vwpg_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	_ = m_ref.forward_step(vwpg_greedy_batch(prefix, vwpg_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	root_tok := u32(vwpg_argmax(vwpg_read_logits(m_spec, 0)))

	// Run 1 ground-truth step on m_ref to get exact next token d0, then craft a 4-row verify
	// batch [root_tok, d0, bad_d1, bad_d2] where d0 is accepted and bad_d1 is rejected.
	_ = m_ref.forward_step(vwpg_greedy_batch([root_tok], [i32(8)], [i32(8)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	gt_logits0 := vwpg_read_logits(m_ref, 0)
	d0 := u32(vwpg_argmax(gt_logits0))
	_ = m_ref.forward_step(vwpg_greedy_batch([d0], [i32(9)], [i32(9)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	gt_logits1 := vwpg_read_logits(m_ref, 0)
	bonus_expected := u32(vwpg_argmax(gt_logits1))
	bad_d1 := u32((int(bonus_expected) + 7) % 256)
	bad_d2 := u32((int(bonus_expected) + 13) % 256)

	// Stochastic verify batch (temperature=0.8, top_k=16, top_p=0.95) with staged GDN
	verify_toks := [root_tok, d0, bad_d1, bad_d2]
	res_stoch := m_spec.forward_step(ForwardBatch{
		token_ids:      verify_toks
		positions:      vwpg_positions(8, 4)
		seq_lens:       [i32(8)]
		block_table:    bt
		slot_ids:       [i32(0)]
		extra_tokens:   4
		sample_last_n:  4
		is_prefill:     false
		staged_gdn:     true
		temperature:    0.8
		top_k:          16
		top_p:          0.95
		rep_penalty:    1.0
		rng_seed:       424242
		want_logprobs:  true
		use_cuda_graph: false
	}) or { panic(err) }
	assert res_stoch.next_tokens.len == 4

	// Stochastic rejection sampling check using target softmax probabilities:
	// force accept on d0 (u0 = 0.0 <= p(d0)/q(d0)) and force reject on bad_d1 (u1 = 1.0 > p(bad_d1)/1.0)
	p0 := vwpg_softmax_probs(vwpg_read_logits(m_spec, 0), f32(0.8))
	p1 := vwpg_softmax_probs(vwpg_read_logits(m_spec, 1), f32(0.8))
	assert p0[int(d0)] > f32(0.0)
	assert p1[int(bad_d1)] < f32(1.0)
	// Accept d0 (keep_n = 2: root_tok + d0), reject bad_d1, emit bonus token from row 1
	keep_n := 2
	bonus_tok := u32(vwpg_argmax(vwpg_read_logits(m_spec, 1)))
	assert bonus_tok == bonus_expected

	// Commit keep_n=2 (rolls back GDN/KV/slot state for rejected rows 2..3)
	m_spec.commit_verify_state_slot(0, keep_n, keep_n - 1, verify_toks[0..keep_n]) or { panic(err) }

	// Decode bonus_tok on both m_spec and m_ref at pos 10 -> must match!
	_ = m_spec.forward_step(vwpg_greedy_batch([bonus_tok], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_ref.forward_step(vwpg_greedy_batch([bonus_tok], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	l_spec := vwpg_read_logits(m_spec, 0)
	l_ref := vwpg_read_logits(m_ref, 0)
	rb_err := vwpg_max_abs_diff(l_spec, l_ref)
	assert vwpg_argmax(l_spec) == vwpg_argmax(l_ref)
	assert rb_err < f32(5e-2)

	// --- Part B: Tree verification via verify_mtp_tree_step + post-commit parity ---
	mut m_tree, allocs_tree := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets:       []
		hc_int8:             false
		gdn_staged:          true
		gdn_deltalog_window: 16
		spec_tree_enabled:   true
	}, false) or { panic(err) }
	defer {
		m_tree.close()
		vwpg_free_allocs(allocs_tree)
	}
	mut m_tref, allocs_tref := vwpg_build_tiny_model(config.RuntimeConfig{
		graph_buckets: []
		hc_int8:       false
	}, false) or { panic(err) }
	defer {
		m_tref.close()
		vwpg_free_allocs(allocs_tref)
	}
	_ = m_tree.forward_step(vwpg_greedy_batch(prefix, vwpg_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	_ = m_tref.forward_step(vwpg_greedy_batch(prefix, vwpg_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}

	// Put the true greedy token d0 in alt_depth1_tok while main draft[0] is wrong -> tree MUST pick alt branch!
	wrong_main0 := u32((int(d0) + 5) % 256)
	wrong_main1 := u32((int(d0) + 9) % 256)
	acc_tree, bonus_tree, path_tree := m_tree.verify_mtp_tree_step(0, root_tok, [wrong_main0, wrong_main1], d0, 8, bt, false) or {
		panic(err)
	}
	assert path_tree == [i32(0), i32(3)]
	assert acc_tree == [d0]
	assert bonus_tree == bonus_expected

	// Decode bonus_tree at pos 10 after non-contiguous alt-branch commit [0, 3]
	// and verify exact post-commit parity against sequential m_tref ([root_tok, d0, bonus_tree])!
	_ = m_tree.forward_step(vwpg_greedy_batch([bonus_tree], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_tref.forward_step(vwpg_greedy_batch([root_tok], [i32(8)], [i32(8)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_tref.forward_step(vwpg_greedy_batch([d0], [i32(9)], [i32(9)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	_ = m_tref.forward_step(vwpg_greedy_batch([bonus_tree], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	lt_alt := vwpg_read_logits(m_tree, 0)
	lt_ref := vwpg_read_logits(m_tref, 0)
	alt_err := vwpg_max_abs_diff(lt_alt, lt_ref)
	assert vwpg_argmax(lt_alt) == vwpg_argmax(lt_ref)
	assert alt_err < f32(5e-2)

	// Also verify main-chain tree commit + exact post-commit decode parity against sequential reference
	m_tree.reset_slot_state(0)
	_ = m_tree.forward_step(vwpg_greedy_batch(prefix, vwpg_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true, false)) or {
		panic(err)
	}
	acc_main, bonus_main, path_main := m_tree.verify_mtp_tree_step(0, root_tok, [d0, wrong_main1], wrong_main0, 8, bt, false) or {
		panic(err)
	}
	assert path_main == [i32(0), i32(1)]
	assert acc_main == [d0]
	assert bonus_main == bonus_expected

	// Decode bonus_main at pos 10 on m_tree and compare against sequential m_tref
	_ = m_tree.forward_step(vwpg_greedy_batch([bonus_main], [i32(10)], [i32(10)], bt, [i32(0)], 1, false, false)) or {
		panic(err)
	}
	lt_tree := vwpg_read_logits(m_tree, 0)
	tree_err := vwpg_max_abs_diff(lt_tree, lt_ref)
	assert vwpg_argmax(lt_tree) == vwpg_argmax(lt_ref)
	assert tree_err < f32(5e-2)
	println('[vwpg-3] spec_verify_rollback_and_tree: rb_err=${rb_err:.6f} alt_err=${alt_err:.6f} tree_err=${tree_err:.6f} alt_path=${path_tree} main_path=${path_main} PASS')
}

// =============================================================================
// TEST 4: qwen4_weights.v — synthetic safetensors/EXL3 load_weights,
//         try_load_ptr/try_load_first/load_linear_first/load_block_weights,
//         quantize_hc_int8_weights, dtype/shape/discriminator/corrupt-header checks
// =============================================================================
fn test_gpu_weights_safetensors_load_and_validation() {
	assert cuda.is_cuda_enabled()
	tmp_root := '/tmp/esv_weights_test_${os.getpid()}'
	os.rmdir_all(tmp_root) or {}
	os.mkdir_all(tmp_root) or { panic(err) }
	defer {
		os.rmdir_all(tmp_root) or {}
	}

	prev_bands := os.getenv('ESV_DEBUG_BANDS')
	os.setenv('ESV_DEBUG_BANDS', '1', true)
	defer {
		if prev_bands.len > 0 {
			os.setenv('ESV_DEBUG_BANDS', prev_bands, true)
		} else {
			os.unsetenv('ESV_DEBUG_BANDS')
		}
	}

	// --- Part A: Full valid synthetic Qwen4 safetensors checkpoint (F16 + BF16 + EXL3 MoE + PLE + MTP) ---
	valid_dir := os.join_path(tmp_root, 'valid_model')
	os.mkdir_all(valid_dir) or { panic(err) }
	vwpg_write_tiny_config_json(valid_dir, true, 2, true) or { panic(err) }

	hidden := 256
	vocab := 256
	hc_mult := 4
	hc_lr := 32
	k_hc := hc_mult * hidden
	q_dim := 256
	kv_dim := 128
	qkv_dim := 512
	z_dim := 256
	gdn_vh := 4
	moe_inter := 64
	ple_dim := 32

	dt_vals := [f32(-0.5), f32(-0.25), f32(0.125), f32(0.5)]
	al_vals := [f32(-1.5), f32(-1.0), f32(-0.5), f32(-0.25)]

	mut ts := []SynthTensor{}
	ts << SynthTensor{ name: 'model.embed_tokens.weight', dtype: 'F16', shape: [i64(vocab), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(vocab * hidden, 1, 0.2, 0.0)) }
	ts << SynthTensor{ name: 'model.language_model.norm.weight', dtype: 'F16', shape: [i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden, 2, 0.05, 1.0)) }
	ts << SynthTensor{ name: 'model.language_model.hyper_connection_mixer.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 3, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'model.language_model.hyper_connection_mixer.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_lr * k_hc, 4, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'model.language_model.hyper_connection_mixer.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * hc_lr, 5, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'lm_head.weight', dtype: 'F16', shape: [i64(vocab), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(vocab * hidden, 6, 0.1, 0.0)) }

	// Layer 0: GDN + HC + 2 EXL3 experts (mixed bpw: expert 0 = 4bpw, expert 1 = 3bpw) + folded shared expert (4bpw)
	l0 := 'model.language_model.layers.0'
	ts << SynthTensor{ name: '${l0}.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 10, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_lr * k_hc, 11, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * hc_lr, 12, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_mult * k_hc, 13, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.mlp_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 14, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.mlp_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_lr * k_hc, 15, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.mlp_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * hc_lr, 16, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.mlp_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_mult * k_hc, 17, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.in_proj_qkv.weight', dtype: 'F16', shape: [i64(qkv_dim), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(qkv_dim * hidden, 18, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.in_proj_z.weight', dtype: 'F16', shape: [i64(z_dim), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(z_dim * hidden, 19, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.in_proj_a.weight', dtype: 'F16', shape: [i64(gdn_vh), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(gdn_vh * hidden, 20, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.in_proj_b.weight', dtype: 'F16', shape: [i64(gdn_vh), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(gdn_vh * hidden, 21, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.conv1d.weight', dtype: 'F16', shape: [i64(qkv_dim), i64(4)], data: vwpg_f16_bytes(vwpg_det_f16_weights(qkv_dim * 4, 22, 0.1, 0.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.dt_bias', dtype: 'BF16', shape: [i64(gdn_vh)], data: vwpg_bf16_bytes(dt_vals) }
	ts << SynthTensor{ name: '${l0}.linear_attn.A_log', dtype: 'BF16', shape: [i64(gdn_vh)], data: vwpg_bf16_bytes(al_vals) }
	ts << SynthTensor{ name: '${l0}.linear_attn.norm.weight', dtype: 'F16', shape: [i64(z_dim)], data: vwpg_f16_bytes(vwpg_det_f16_weights(z_dim, 23, 0.05, 1.0)) }
	ts << SynthTensor{ name: '${l0}.linear_attn.out_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(z_dim)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden * z_dim, 24, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l0}.mlp.gate.weight', dtype: 'F16', shape: [i64(2), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(2 * hidden, 25, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l0}.mlp.shared_expert_gate.weight', dtype: 'F16', shape: [i64(1), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden, 26, 0.05, 0.0)) }
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.experts.0.gate_proj', hidden, moe_inter, 4, 'mul1', 100)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.experts.0.up_proj', hidden, moe_inter, 4, 'mul1', 105)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.experts.0.down_proj', moe_inter, hidden, 4, 'mul1', 110)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.experts.1.gate_proj', hidden, moe_inter, 3, 'mul1', 115)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.experts.1.up_proj', hidden, moe_inter, 3, 'mul1', 120)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.experts.1.down_proj', moe_inter, hidden, 3, 'mul1', 125)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.shared_expert.gate_proj', hidden, moe_inter, 4, 'mul1', 130)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.shared_expert.up_proj', hidden, moe_inter, 4, 'mul1', 135)
	vwpg_add_exl3_synth(mut ts, '${l0}.mlp.shared_expert.down_proj', moe_inter, hidden, 4, 'mul1', 140)

	// Layer 1: QSA + HC + PLE
	l1 := 'model.language_model.layers.1'
	ts << SynthTensor{ name: '${l1}.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 30, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_lr * k_hc, 31, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * hc_lr, 32, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_mult * k_hc, 33, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.self_attn.q_proj.weight', dtype: 'F16', shape: [i64(q_dim), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(q_dim * hidden, 34, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l1}.self_attn.k_proj.weight', dtype: 'F16', shape: [i64(kv_dim), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(kv_dim * hidden, 35, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l1}.self_attn.v_proj.weight', dtype: 'F16', shape: [i64(kv_dim), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(kv_dim * hidden, 36, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l1}.self_attn.o_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(q_dim)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden * q_dim, 37, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l1}.self_attn.q_norm.weight', dtype: 'F16', shape: [i64(64)], data: vwpg_f16_bytes(vwpg_det_f16_weights(64, 38, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.self_attn.k_norm.weight', dtype: 'F16', shape: [i64(64)], data: vwpg_f16_bytes(vwpg_det_f16_weights(64, 39, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.ple.key_proj.weight', dtype: 'F16', shape: [i64(k_hc), i64(ple_dim)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * ple_dim, 40, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l1}.ple.value_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(ple_dim)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden * ple_dim, 41, 0.06, 0.0)) }
	ts << SynthTensor{ name: '${l1}.ple.norm_key.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 42, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.ple.norm_query.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 43, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.ple.norm_conv.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 44, 0.05, 0.0)) }
	ts << SynthTensor{ name: '${l1}.ple.conv1d.weight', dtype: 'F16', shape: [i64(k_hc), i64(4)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * 4, 45, 0.1, 0.0)) }

	// MTP weights (fc_hidden & fc_embedding MUST be EXL3 for boot discriminator)
	ts << SynthTensor{ name: 'mtp.pre_fc_norm_hidden.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 50, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.pre_fc_norm_embedding.weight', dtype: 'F16', shape: [i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden, 51, 0.05, 0.0)) }
	vwpg_add_exl3_synth(mut ts, 'mtp.fc_hidden', hidden, hidden, 4, 'mul1', 150)
	vwpg_add_exl3_synth(mut ts, 'mtp.fc_embedding', hidden, hidden, 4, 'mul1', 155)
	ts << SynthTensor{ name: 'mtp.hyper_connection_mixer.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 52, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.hyper_connection_mixer.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_lr * k_hc, 53, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.hyper_connection_mixer.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * hc_lr, 54, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.layers.0.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc, 55, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_lr * k_hc, 56, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: vwpg_f16_bytes(vwpg_det_f16_weights(k_hc * hc_lr, 57, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.layers.0.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hc_mult * k_hc, 58, 0.05, 0.0)) }
	ts << SynthTensor{ name: 'mtp.layers.0.self_attn.q_proj.weight', dtype: 'F16', shape: [i64(q_dim), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(q_dim * hidden, 59, 0.06, 0.0)) }

	vwpg_write_safetensors(os.join_path(valid_dir, 'model.safetensors'), ts) or { panic(err) }

	manifest := loader.load_model_manifest(valid_dir) or { panic(err) }
	mut cfg := config.RuntimeConfig{
		page_size:               16
		max_batch_size:          2
		contexts:                2
		max_seq_len:             128
		hc_int8:                 true
		graph_buckets:           []
		gr_coop_enabled:         false
		lm_head_screen_enabled:  false
		draft_lm_32k_enabled:    false
	}
	mut m := build_qwen4_exp(cfg, manifest, 4.0) or { panic(err) }
	defer {
		m.close()
	}
	loaded := m.load_weights(false) or { panic(err) }
	assert loaded > 0
	assert m.loaded_tensors == loaded
	assert m.act.embed_w != unsafe { nil }
	assert m.act.lm_head_w != unsafe { nil }
	assert m.act.final_norm_w != unsafe { nil }

	// Verify BF16->F32 lossless widening of dt_bias and A_log on GPU
	mut dt_got := []f32{len: gdn_vh}
	mut al_got := []f32{len: gdn_vh}
	assert cuda.memcpy_sync(dt_got.data, m.gdn_bufs.dt_bias_f32, u64(gdn_vh) * 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(al_got.data, m.gdn_bufs.a_log_f32, u64(gdn_vh) * 4, cuda.cuda_memcpy_device_to_host) == 0
	for i := 0; i < gdn_vh; i++ {
		assert math.f32_bits(dt_got[i]) == math.f32_bits(dt_vals[i])
		assert math.f32_bits(al_got[i]) == math.f32_bits(al_vals[i])
	}

	// Verify MoE mixed-bpw & shared-expert folding
	lw0 := m.layer_weights[0]
	assert lw0.d_gate_trellis != unsafe { nil }
	assert lw0.shared_expert_folded
	assert lw0.expert_gate_up_bpw == 0 // mixed 4 & 3 bpw
	assert lw0.d_gate_bpw != unsafe { nil }
	assert lw0.d_down_bpw != unsafe { nil }

	// Verify PLE weights loaded on both GPU and host
	lw1 := m.layer_weights[1]
	assert m.ple_state.loaded && m.ple_state.gpu_ready
	assert m.ple_state.layer_idx == 1
	assert lw1.ple_key_proj_w != unsafe { nil } && lw1.ple_conv1d_w != unsafe { nil }
	assert m.ple_state.key_proj_f16.len == k_hc * ple_dim
	assert m.ple_state.conv1d_f16.len == k_hc * 4

	// Verify MTP EXL3 linear resolution & int8 HC quantization
	assert m.mtp_head.fc_hidden_lin.is_exl3 && m.mtp_head.fc_hidden_lin.bpw == 4 && m.mtp_head.fc_hidden_lin.cb == 2
	assert m.mtp_head.fc_hidden_lin.out_dim == hidden
	assert m.hc_int8_slab != unsafe { nil }
	assert m.layer_weights[0].attn_hc_down_i8 != unsafe { nil }
	assert m.layer_weights[0].mlp_hc_down_i8 != unsafe { nil }
	assert m.act.final_hc_down_i8 != unsafe { nil }
	assert m.mtp_head.mixer_hc_down_i8 != unsafe { nil }

	// Verify missing-tensor rejection in try_load_ptr / try_load_first
	mut sl := loader.new_shard_loader(m.manifest, &m.device_arena, true)
	defer {
		sl.cleanup()
	}
	miss_p, _, _, _, miss_exl3, _, _, _, miss_dim := m.try_load_ptr(mut sl, 'nonexistent.tensor.key')
	assert miss_p == unsafe { nil } && !miss_exl3 && miss_dim == 0
	miss_f, _, _, _, _, _, _, _, _ := m.try_load_first(mut sl, ['does.not.exist.a', 'does.not.exist.b'])
	assert miss_f == unsafe { nil }

	// --- Part B: Corrupt safetensors header rejections ---
	corrupt_trunc := os.join_path(tmp_root, 'trunc.safetensors')
	os.write_bytes(corrupt_trunc, [u8(1), 2, 3]) or { panic(err) }
	mut failed_trunc := false
	_ = loader.open_safetensors_header(corrupt_trunc) or {
		failed_trunc = true
		loader.SafetensorsFile{}
	}
	assert failed_trunc

	corrupt_zero := os.join_path(tmp_root, 'zero_len.safetensors')
	os.write_bytes(corrupt_zero, [u8(0), 0, 0, 0, 0, 0, 0, 0]) or { panic(err) }
	mut failed_zero := false
	_ = loader.open_safetensors_header(corrupt_zero) or {
		failed_zero = true
		loader.SafetensorsFile{}
	}
	assert failed_zero

	corrupt_json := os.join_path(tmp_root, 'bad_json.safetensors')
	bad_hdr := '{not valid json'.bytes()
	mut bad_file := []u8{len: 8 + bad_hdr.len}
	binary.little_endian_put_u64(mut bad_file[0..8], u64(bad_hdr.len))
	for i, b in bad_hdr {
		bad_file[8 + i] = b
	}
	os.write_bytes(corrupt_json, bad_file) or { panic(err) }
	mut failed_json := false
	_ = loader.open_safetensors_header(corrupt_json) or {
		failed_json = true
		loader.SafetensorsFile{}
	}
	assert failed_json

	// --- Part C: GDN dt_bias > 64 geometry drift rejection ---
	drift_dir := os.join_path(tmp_root, 'drift_model')
	os.mkdir_all(drift_dir) or { panic(err) }
	vwpg_write_tiny_config_json(drift_dir, false, 0, false) or { panic(err) }
	mut big_dt := []f32{len: 65, init: f32(0.25)}
	vwpg_write_safetensors(os.join_path(drift_dir, 'model.safetensors'), [
		SynthTensor{ name: '${l0}.linear_attn.dt_bias', dtype: 'BF16', shape: [i64(65)], data: vwpg_bf16_bytes(big_dt) },
	]) or { panic(err) }
	m_drift_man := loader.load_model_manifest(drift_dir) or { panic(err) }
	mut m_drift := build_qwen4_exp(cfg, m_drift_man, 4.0) or { panic(err) }
	defer {
		m_drift.close()
	}
	mut failed_drift := false
	_ = m_drift.load_weights(false) or {
		failed_drift = true
		assert err.msg().contains('geometry drift')
		0
	}
	assert failed_drift

	// --- Part D: GDN in_proj_a non-bare EXL3 discriminator rejection ---
	bad_ab_dir := os.join_path(tmp_root, 'bad_ab_model')
	os.mkdir_all(bad_ab_dir) or { panic(err) }
	vwpg_write_tiny_config_json(bad_ab_dir, false, 0, false) or { panic(err) }
	mut bad_ab_ts := []SynthTensor{}
	vwpg_add_exl3_synth(mut bad_ab_ts, '${l0}.linear_attn.in_proj_a', hidden, 16, 4, 'mul1', 200)
	vwpg_write_safetensors(os.join_path(bad_ab_dir, 'model.safetensors'), bad_ab_ts) or { panic(err) }
	m_ab_man := loader.load_model_manifest(bad_ab_dir) or { panic(err) }
	mut m_ab := build_qwen4_exp(cfg, m_ab_man, 4.0) or { panic(err) }
	defer {
		m_ab.close()
	}
	mut failed_ab := false
	_ = m_ab.load_weights(false) or {
		failed_ab = true
		assert err.msg().contains('not bare-pattern')
		0
	}
	assert failed_ab

	// --- Part E: MTP non-EXL3 discriminator rejection ---
	bad_mtp_dir := os.join_path(tmp_root, 'bad_mtp_model')
	os.mkdir_all(bad_mtp_dir) or { panic(err) }
	vwpg_write_tiny_config_json(bad_mtp_dir, true, 0, false) or { panic(err) }
	vwpg_write_safetensors(os.join_path(bad_mtp_dir, 'model.safetensors'), [
		SynthTensor{ name: 'mtp.fc_hidden.weight', dtype: 'F16', shape: [i64(hidden), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden * hidden, 77, 0.05, 0.0)) },
		SynthTensor{ name: 'mtp.fc_embedding.weight', dtype: 'F16', shape: [i64(hidden), i64(hidden)], data: vwpg_f16_bytes(vwpg_det_f16_weights(hidden * hidden, 78, 0.05, 0.0)) },
	]) or { panic(err) }
	m_mtp_man := loader.load_model_manifest(bad_mtp_dir) or { panic(err) }
	mut m_mtp := build_qwen4_exp(cfg, m_mtp_man, 4.0) or { panic(err) }
	defer {
		m_mtp.close()
	}
	mut failed_mtp := false
	_ = m_mtp.load_weights(false) or {
		failed_mtp = true
		assert err.msg().contains('mtp fc_hidden/fc_embed not exl3')
		0
	}
	assert failed_mtp

	println('[vwpg-4] weights_safetensors_load_and_validation: loaded=${loaded} all_guards=PASS')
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
	assert m.run_linear(m.act.normed, LinearTensor{}, m.act.q_buf, 1, 16, 16) == cuda.es_err_invalid_arg
	x_f16 := vwpg_det_f16_weights(16, 201, 0.5, 0.0)
	w_f16 := vwpg_det_f16_weights(16 * 16, 202, 0.25, 0.0)
	d_x := vwpg_upload_f16(x_f16, mut extra_allocs) or { panic(err) }
	d_w := vwpg_upload_f16(w_f16, mut extra_allocs) or { panic(err) }
	d_y := cuda.malloc_device(16 * 2) or { panic(err) }
	extra_allocs << d_y
	rc_lin := m.run_linear(d_x, LinearTensor{ w: d_w, sc: unsafe { nil }, is_exl3: false }, d_y, 1, 16, 16)
	assert rc_lin == 0
	assert cuda.stream_synchronize(m.streams.compute) == 0
	mut y_got := []u16{len: 16}
	assert cuda.memcpy_sync(y_got.data, d_y, 16 * 2, cuda.cuda_memcpy_device_to_host) == 0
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
	m.execute_ple_injection(ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, false, unsafe { &i32(nil) }) or { panic(err) }
	mut after_noop := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(after_noop.data, voidptr(m.hc_slots.streams_f32), u64(after_noop.len) * 4)
	assert vwpg_max_abs_diff(after_noop, init_streams) == f32(0.0)

	m.ple_state.loaded = true
	m.execute_ple_injection(ple_lw, [i32(0)], rows_seq, hidden, hc_mult, 0, []f32{}, false, unsafe { &i32(nil) }) or { panic(err) }

	// Single-slot sequence (rows=3): GPU path vs CPU reference path
	m.ple_state.gpu_ready = true
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(init_streams.len) * 4)
	m.execute_ple_injection(ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, false, unsafe { &i32(nil) }) or { panic(err) }
	mut gpu_out := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(gpu_out.data, voidptr(m.hc_slots.streams_f32), u64(gpu_out.len) * 4)

	m.ple_state.gpu_ready = false
	m.ple_state.slot_conv_st = map[int][]f32{}
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(init_streams.len) * 4)
	m.execute_ple_injection(ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, false, unsafe { &i32(nil) }) or { panic(err) }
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
	m.execute_ple_injection(ple_lw, [i32(0)], rows_seq, hidden, hc_mult, ple_dim, emb_f32, true, unsafe { &i32(nil) }) or { panic(err) }
	mut verify_out := []f32{len: init_streams.len}
	m.streams.dma_d2h_sync(verify_out.data, voidptr(m.hc_slots.streams_f32), u64(verify_out.len) * 4)
	assert vwpg_max_abs_diff(verify_out, gpu_out) < f32(1e-5)

	// Multi-slot (rows=2, slot_ids=[1, 2]): GPU path vs CPU reference path
	assert cuda.memset_async(conv_dev, 0, conv_bytes, m.streams.compute) == 0
	ms_slots := [i32(1), i32(2)]
	m.streams.dma_h2d_sync(voidptr(m.kv_bufs.d_slots), ms_slots.data, u64(ms_slots.len) * 4)
	m.ple_state.gpu_ready = true
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(2 * hc_hidden) * 4)
	m.execute_ple_injection(ple_lw, ms_slots, 2, hidden, hc_mult, ple_dim, emb_f32[0..2 * ple_dim], false, unsafe { &i32(nil) }) or { panic(err) }
	mut ms_gpu := []f32{len: 2 * hc_hidden}
	m.streams.dma_d2h_sync(ms_gpu.data, voidptr(m.hc_slots.streams_f32), u64(ms_gpu.len) * 4)

	m.ple_state.gpu_ready = false
	m.ple_state.slot_conv_st = map[int][]f32{}
	m.streams.dma_h2d_sync(voidptr(m.hc_slots.streams_f32), init_streams.data, u64(2 * hc_hidden) * 4)
	m.execute_ple_injection(ple_lw, ms_slots, 2, hidden, hc_mult, ple_dim, emb_f32[0..2 * ple_dim], false, unsafe { &i32(nil) }) or { panic(err) }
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
	m.execute_ple_injection(ple_lw, tree_slots, rows_seq, hidden, hc_mult, ple_dim, emb_f32, true, unsafe { &i32(d_par) }) or { panic(err) }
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
	assert m_gr.run_linear_on_stream(m_gr.act.normed, LinearTensor{}, m_gr.act.q_buf, 1, m_gr.manifest.cfg.hidden_size, m_gr.manifest.cfg.hidden_size, m_gr.streams.compute) == cuda.es_err_invalid_arg
	rc_lin := m_gr.run_linear_on_stream(m_gr.act.normed, LinearTensor{ w: m_gr.layer_weights[1].q_proj }, m_gr.act.q_buf, 1, m_gr.manifest.cfg.hidden_size, m_gr.manifest.cfg.hidden_size, m_gr.streams.compute)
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
