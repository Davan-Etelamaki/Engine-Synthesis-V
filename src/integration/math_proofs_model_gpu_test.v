// Scope: GPU mathematical properties of Qwen4 and EmbeddingGemma2 forward passes.
// Targets: strict causality, chunked prefill associativity, milestone rollback, and Matryoshka unit-norm nesting.
// Invariants: zero-bit causality leakage and bit-exact rollback idempotence on GPU buffers.
module integration

import config
import cuda
import loader.ple as loader_ple
import loader.runtime
import math
import model.adapters
import model.embed
import model.qwen4
import model.qwen4.infra
import os
import tokenizer

// ============================================================================
// Helpers for Synthetic Full Hybrid Qwen4Exp GPU Model (GDN + QSA + MoE + HC + PLE)
// ============================================================================

struct MpSynthTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn mp_det_f16_weights(n int, seed int, scale f32, bias f32) []u16 {
	mut out := []u16{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 13 + seed * 37 + 1) * 0.17320508
		v := f32(math.sin(phase) * 0.6 + math.cos(phase * 1.6180339) * 0.4) * scale + bias
		out[i] = adapters.f32_to_f16_bits(v)
	}
	return out
}

fn mp_f16_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn mp_bf16_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		bits := math.f32_bits(v)
		bf := u16(bits >> 16)
		out[i * 2] = u8(bf & 0xff)
		out[i * 2 + 1] = u8((bf >> 8) & 0xff)
	}
	return out
}

fn mp_add_exl3_synth(mut ts []MpSynthTensor, base string, in_dim int, out_dim int, bpw int, seed int) {
	k_tiles := in_dim / 16
	n_tiles := out_dim / 16
	trellis_elems := k_tiles * n_tiles * 16 * bpw
	mut trellis := []u16{len: trellis_elems}
	for i := 0; i < trellis_elems; i++ {
		trellis[i] = u16(((i * 31 + seed * 17 + 5) & 0x7fff))
	}
	mut suh := []u16{len: in_dim}
	for i := 0; i < in_dim; i++ {
		suh[i] = adapters.f32_to_f16_bits(if (i + seed) % 2 == 0 { f32(1.0) } else { f32(-1.0) })
	}
	mut svh := []u16{len: out_dim}
	for i := 0; i < out_dim; i++ {
		svh[i] = adapters.f32_to_f16_bits(f32(0.02))
	}
	ts << MpSynthTensor{
		name:  '${base}.trellis'
		dtype: 'I16'
		shape: [i64(k_tiles), i64(n_tiles), i64(16 * bpw)]
		data:  mp_f16_bytes(trellis)
	}
	ts << MpSynthTensor{
		name:  '${base}.suh'
		dtype: 'F16'
		shape: [i64(in_dim)]
		data:  mp_f16_bytes(suh)
	}
	ts << MpSynthTensor{
		name:  '${base}.svh'
		dtype: 'F16'
		shape: [i64(out_dim)]
		data:  mp_f16_bytes(svh)
	}
	ts << MpSynthTensor{
		name:  '${base}.mul1'
		dtype: 'U32'
		shape: [i64(1)]
		data:  [u8(1), 0, 0, 0]
	}
}

fn mp_write_safetensors(path string, tensors []MpSynthTensor) ! {
	mut off := u64(0)
	mut hdr := '{'
	for i, t in tensors {
		if i > 0 {
			hdr += ','
		}
		mut sh := '['
		for j, d in t.shape {
			if j > 0 {
				sh += ','
			}
			sh += '${d}'
		}
		sh += ']'
		end_off := off + u64(t.data.len)
		hdr += '"${t.name}":{"dtype":"${t.dtype}","shape":${sh},"data_offsets":[${off},${end_off}]}'
		off = end_off
	}
	hdr += '}'
	hdr_bytes := hdr.bytes()
	hdr_len := u64(hdr_bytes.len)
	mut file_bytes := []u8{cap: 8 + hdr_bytes.len + int(off)}
	for b := 0; b < 8; b++ {
		file_bytes << u8((hdr_len >> u64(b * 8)) & 0xff)
	}
	file_bytes << hdr_bytes
	for t in tensors {
		file_bytes << t.data
	}
	os.write_bytes(path, file_bytes)!
}

fn mp_write_tiny_hybrid_checkpoint(dir string) !string {
	os.mkdir_all(dir)!
	cfg_txt := '{
  "architectures": ["Qwen4ExpForCausalLM"],
  "model_type": "qwen4_exp",
  "num_hidden_layers": 2,
  "num_attention_heads": 4,
  "num_key_value_heads": 2,
  "head_dim": 64,
  "rotary_dim": 64,
  "hidden_size": 256,
  "intermediate_size": 256,
  "moe_intermediate_size": 128,
  "shared_expert_intermediate_size": 128,
  "num_experts": 2,
  "num_experts_per_tok": 2,
  "full_attention_interval": 2,
  "linear_num_key_heads": 2,
  "linear_num_value_heads": 4,
  "linear_key_head_dim": 64,
  "linear_value_head_dim": 64,
  "linear_conv_kernel_dim": 4,
  "vocab_size": 256,
  "eos_token_id": 255,
  "max_position_embeddings": 128,
  "original_max_position_embeddings": 128,
  "rms_norm_eps": 1e-6,
  "rope_theta": 10000.0,
  "hc_count": 4,
  "hc_lowrank": 32,
  "ple_layer_ids": [2],
  "ple_embed_dim": 32,
  "ple_conv_kernel_size": 4,
  "ngram_size": 3,
  "mtp_num_hidden_layers": 0,
  "layer_types": ["linear_attention", "full_attention"]
}'
	os.write_file(os.join_path(dir, 'config.json'), cfg_txt)!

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
	moe_inter := 128
	ple_dim := 32

	mut ts := []MpSynthTensor{}
	ts << MpSynthTensor{ name: 'model.language_model.embed_tokens.weight', dtype: 'F16', shape: [i64(vocab), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(vocab * hidden, 1, 0.20, 0.0)) }
	ts << MpSynthTensor{ name: 'lm_head.weight', dtype: 'F16', shape: [i64(vocab), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(vocab * hidden, 2, 0.12, 0.0)) }
	ts << MpSynthTensor{ name: 'model.language_model.norm.weight', dtype: 'F16', shape: [i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(hidden, 3, 0.05, 1.0)) }
	ts << MpSynthTensor{ name: 'model.language_model.final_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 4, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: 'model.language_model.final_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_lr * k_hc, 5, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: 'model.language_model.final_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * hc_lr, 6, 0.05, 0.0)) }

	// Layer 0: GDN + HC + EXL3 MoE + Shared Expert
	l0 := 'model.language_model.layers.0'
	ts << MpSynthTensor{ name: '${l0}.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 10, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_lr * k_hc, 11, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * hc_lr, 12, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_mult * k_hc, 13, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.mlp_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 14, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.mlp_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_lr * k_hc, 15, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.mlp_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * hc_lr, 16, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.mlp_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_mult * k_hc, 17, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.in_proj_qkv.weight', dtype: 'F16', shape: [i64(qkv_dim), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(qkv_dim * hidden, 18, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.in_proj_z.weight', dtype: 'F16', shape: [i64(z_dim), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(z_dim * hidden, 19, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.in_proj_a.weight', dtype: 'F16', shape: [i64(gdn_vh), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(gdn_vh * hidden, 20, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.in_proj_b.weight', dtype: 'F16', shape: [i64(gdn_vh), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(gdn_vh * hidden, 21, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.conv1d.weight', dtype: 'F16', shape: [i64(qkv_dim), i64(4)], data: mp_f16_bytes(mp_det_f16_weights(qkv_dim * 4, 22, 0.12, 0.04)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.dt_bias', dtype: 'BF16', shape: [i64(gdn_vh)], data: mp_bf16_bytes([f32(-0.4), f32(-0.2), f32(-0.1), f32(0.05)]) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.A_log', dtype: 'BF16', shape: [i64(gdn_vh)], data: mp_bf16_bytes([f32(-1.4), f32(-1.1), f32(-0.9), f32(-0.7)]) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.norm.weight', dtype: 'F16', shape: [i64(z_dim)], data: mp_f16_bytes(mp_det_f16_weights(z_dim, 23, 0.05, 1.0)) }
	ts << MpSynthTensor{ name: '${l0}.linear_attn.out_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(z_dim)], data: mp_f16_bytes(mp_det_f16_weights(hidden * z_dim, 24, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.mlp.gate.weight', dtype: 'F16', shape: [i64(2), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(2 * hidden, 25, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l0}.mlp.shared_expert_gate.weight', dtype: 'F16', shape: [i64(1), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(hidden, 26, 0.05, 0.0)) }
	mp_add_exl3_synth(mut ts, '${l0}.mlp.experts.0.gate_proj', hidden, moe_inter, 4, 100)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.experts.0.up_proj', hidden, moe_inter, 4, 105)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.experts.0.down_proj', moe_inter, hidden, 4, 110)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.experts.1.gate_proj', hidden, moe_inter, 4, 115)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.experts.1.up_proj', hidden, moe_inter, 4, 120)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.experts.1.down_proj', moe_inter, hidden, 4, 125)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.shared_expert.gate_proj', hidden, moe_inter, 4, 130)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.shared_expert.up_proj', hidden, moe_inter, 4, 135)
	mp_add_exl3_synth(mut ts, '${l0}.mlp.shared_expert.down_proj', moe_inter, hidden, 4, 140)

	// Layer 1: QSA + HC + PLE + EXL3 MoE + Shared Expert
	l1 := 'model.language_model.layers.1'
	ts << MpSynthTensor{ name: '${l1}.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 30, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_lr * k_hc, 31, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * hc_lr, 32, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_mult * k_hc, 33, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.mlp_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 34, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.mlp_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_lr * k_hc, 35, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.mlp_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * hc_lr, 36, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.mlp_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(hc_mult * k_hc, 37, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.self_attn.q_proj.weight', dtype: 'F16', shape: [i64(q_dim), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(q_dim * hidden, 38, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.self_attn.k_proj.weight', dtype: 'F16', shape: [i64(kv_dim), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(kv_dim * hidden, 39, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.self_attn.v_proj.weight', dtype: 'F16', shape: [i64(kv_dim), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(kv_dim * hidden, 40, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.self_attn.o_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(q_dim)], data: mp_f16_bytes(mp_det_f16_weights(hidden * q_dim, 41, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.self_attn.q_norm.weight', dtype: 'F16', shape: [i64(64)], data: mp_f16_bytes(mp_det_f16_weights(64, 42, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.self_attn.k_norm.weight', dtype: 'F16', shape: [i64(64)], data: mp_f16_bytes(mp_det_f16_weights(64, 43, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.ple.key_proj.weight', dtype: 'F16', shape: [i64(k_hc), i64(ple_dim)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * ple_dim, 44, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.ple.value_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(ple_dim)], data: mp_f16_bytes(mp_det_f16_weights(hidden * ple_dim, 45, 0.06, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.ple.norm_key.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 46, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.ple.norm_query.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 47, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.ple.norm_conv.weight', dtype: 'F16', shape: [i64(k_hc)], data: mp_f16_bytes(mp_det_f16_weights(k_hc, 48, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.ple.conv1d.weight', dtype: 'F16', shape: [i64(k_hc), i64(4)], data: mp_f16_bytes(mp_det_f16_weights(k_hc * 4, 49, 0.10, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.mlp.gate.weight', dtype: 'F16', shape: [i64(2), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(2 * hidden, 50, 0.05, 0.0)) }
	ts << MpSynthTensor{ name: '${l1}.mlp.shared_expert_gate.weight', dtype: 'F16', shape: [i64(1), i64(hidden)], data: mp_f16_bytes(mp_det_f16_weights(hidden, 51, 0.05, 0.0)) }
	mp_add_exl3_synth(mut ts, '${l1}.mlp.experts.0.gate_proj', hidden, moe_inter, 4, 200)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.experts.0.up_proj', hidden, moe_inter, 4, 205)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.experts.0.down_proj', moe_inter, hidden, 4, 210)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.experts.1.gate_proj', hidden, moe_inter, 4, 215)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.experts.1.up_proj', hidden, moe_inter, 4, 220)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.experts.1.down_proj', moe_inter, hidden, 4, 225)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.shared_expert.gate_proj', hidden, moe_inter, 4, 230)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.shared_expert.up_proj', hidden, moe_inter, 4, 235)
	mp_add_exl3_synth(mut ts, '${l1}.mlp.shared_expert.down_proj', moe_inter, hidden, 4, 240)

	mp_write_safetensors(os.join_path(dir, 'model.safetensors'), ts)!

	// Create tiny synthetic raw BF16 PLE embedding table (152 rows x 8 head_dim)
	ple_path := os.join_path(dir, 'ple_table.bin')
	total_ple_rows := 31 + 37 + 41 + 43 // 152 rows across 4 heads
	head_dim_ple := 8
	mut ple_vals := []f32{len: total_ple_rows * head_dim_ple}
	for i := 0; i < ple_vals.len; i++ {
		ple_vals[i] = f32(math.sin(f64(i * 19 + 7) * 0.23)) * f32(0.25)
	}
	os.write_bytes(ple_path, mp_bf16_bytes(ple_vals))!
	return ple_path
}

fn mp_load_full_hybrid_gpu_model(dir string, ple_path string) !&qwen4.Qwen4ExpModel {
	manifest := runtime.load_model_manifest(dir)!
	cfg := config.RuntimeConfig{
		page_size:              16
		max_batch_size:         4
		contexts:               4
		max_seq_len:            128
		hc_int8:                false
		graph_buckets:          []
		gr_coop_enabled:        false
		lm_head_screen_enabled: false
		draft_lm_32k_enabled:   false
	}
	mut m := qwen4.build_qwen4_exp(cfg, manifest, 4.0)!
	loaded := m.load_weights(false)!
	assert loaded > 0
	assert m.ple_state.loaded && m.ple_state.gpu_ready

	// Attach synthetic PleTable so full PLE n-gram lookup + GPU conv1d injection executes in forward_step
	mut ple := loader_ple.new_ple_table(ple_path, 0, 256, true)
	ple.metadata_loaded = true
	ple.ngram_size = 3
	ple.heads_per_ngram = 2
	ple.num_heads = 4
	ple.head_dim = 8
	ple.eos_token_id = 255
	ple.head_vocab_sizes = [i64(31), 37, 41, 43]
	ple.head_offsets = [i64(0), 31, 68, 109]
	ple.layer_multipliers = [i64(1000003), i64(1000033), i64(1000037)]
	ple.raw_bf16 = true
	ple.row_bytes = 16
	ple.rows_per_shard = 152
	ple.total_rows = 152
	ple.shards = [loader_ple.PleShardLoc{
		offset:   0
		num_rows: 152
	}]
	m.ple = &ple
	return m
}

fn mp_read_logits_row(m &qwen4.Qwen4ExpModel, row_idx int) []f32 {
	vocab := m.manifest.cfg.vocab_size
	cuda.stream_synchronize(m.streams.compute)
	mut out := []f32{len: vocab}
	src := unsafe { voidptr(u64(m.act.logits) + u64(row_idx) * u64(vocab) * 4) }
	rc := cuda.memcpy_sync(out.data, src, u64(vocab) * 4, cuda.cuda_memcpy_device_to_host)
	assert rc == 0
	for v in out {
		assert !math.is_nan(f64(v)) && !math.is_inf(f64(v), 0)
	}
	return out
}

fn mp_count_diff_bits(a []f32, b []f32) int {
	assert a.len == b.len
	mut diffs := 0
	for i := 0; i < a.len; i++ {
		if math.f32_bits(a[i]) != math.f32_bits(b[i]) {
			diffs++
		}
	}
	return diffs
}

fn mp_max_abs_diff(a []f32, b []f32) f32 {
	assert a.len == b.len
	mut mx := f32(0.0)
	for i := 0; i < a.len; i++ {
		d := math.abs(a[i] - b[i])
		if d > mx {
			mx = d
		}
	}
	return mx
}

fn mp_argmax(vals []f32) int {
	mut best := 0
	for i := 1; i < vals.len; i++ {
		if vals[i] > vals[best] {
			best = i
		}
	}
	return best
}

fn mp_make_positions(start int, count int) []i32 {
	mut p := []i32{len: count}
	for i := 0; i < count; i++ {
		p[i] = i32(start + i)
	}
	return p
}

fn mp_forward_batch(toks []u32, positions []i32, seq_lens []i32, block_table []i32, slot_ids []i32, sample_last_n int, is_prefill bool) &infra.ForwardBatch {
	return &infra.ForwardBatch{
		token_ids:      toks
		positions:      positions
		seq_lens:       seq_lens
		block_table:    block_table
		slot_ids:       slot_ids
		extra_tokens:   toks.len
		sample_last_n:  sample_last_n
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

// ============================================================================
// GPU Proof 1: Full-Model Strict Causality Proof (EXACTLY 0 differing bits)
// ============================================================================

fn test_math_gpu_qwen4_strict_causality_zero_bit_diff() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	tmp_dir := '/tmp/esv_mp_causality_${os.getpid()}'
	ple_path := mp_write_tiny_hybrid_checkpoint(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	seq_a := [u32(11), 27, 43, 59, 75, 91, 107, 123]
	mut seq_b := seq_a.clone()
	seq_b[7] = u32((int(seq_a[7]) + 97) % 250 + 1) // perturb ONLY token 7!
	bt := [i32(0)]

	mut m_a := mp_load_full_hybrid_gpu_model(tmp_dir, ple_path) or { panic(err) }
	defer {
		m_a.close()
	}
	_ = m_a.forward_step(mp_forward_batch(seq_a, mp_make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true)) or {
		panic(err)
	}
	mut logits_a := [][]f32{cap: 8}
	for r := 0; r < 8; r++ {
		logits_a << mp_read_logits_row(m_a, r)
	}

	mut m_b := mp_load_full_hybrid_gpu_model(tmp_dir, ple_path) or { panic(err) }
	defer {
		m_b.close()
	}
	_ = m_b.forward_step(mp_forward_batch(seq_b, mp_make_positions(0, 8), [i32(0)], bt, [i32(0)], 8, true)) or {
		panic(err)
	}
	mut logits_b := [][]f32{cap: 8}
	for r := 0; r < 8; r++ {
		logits_b << mp_read_logits_row(m_b, r)
	}

	// Positions 0..6 MUST have EXACTLY 0 differing bits (strict causality across GDN + QSA + MoE + HC + PLE)
	for pos := 0; pos < 7; pos++ {
		diff_bits := mp_count_diff_bits(logits_a[pos], logits_b[pos])
		assert diff_bits == 0, 'causality violation at pos=${pos}: ${diff_bits} differing bits (max_abs_diff=${mp_max_abs_diff(logits_a[pos], logits_b[pos])})'
	}

	// Positive control: perturbed position 7 MUST actually differ
	diff_bits_7 := mp_count_diff_bits(logits_a[7], logits_b[7])
	assert diff_bits_7 > 0 && diff_bits_7 <= logits_a[7].len * 32, 'positive control failed: perturbing token 7 produced invalid differing bit count ${diff_bits_7}'
}

// ============================================================================
// GPU Proof 2: Prefill-Chunking Associativity Proof
//   chunk(12) == chunk(4) + chunk(8) == sequential 1-by-1 decode
//   across full hybrid GDN + QSA + MoE + HC + PLE model
// ============================================================================

fn test_math_gpu_qwen4_prefill_chunking_associativity() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	tmp_dir := '/tmp/esv_mp_chunk_assoc_${os.getpid()}'
	ple_path := mp_write_tiny_hybrid_checkpoint(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	toks := [u32(7), 23, 41, 58, 73, 89, 104, 119, 137, 152, 168, 183]
	bt := [i32(0)]

	// Path A: single chunk(12)
	mut m_c12 := mp_load_full_hybrid_gpu_model(tmp_dir, ple_path) or { panic(err) }
	defer {
		m_c12.close()
	}
	_ = m_c12.forward_step(mp_forward_batch(toks, mp_make_positions(0, 12), [i32(0)], bt, [i32(0)], 1, true)) or {
		panic(err)
	}
	logits_c12 := mp_read_logits_row(m_c12, 0)

	// Path B: chunk(4) + chunk(8)
	mut m_c48 := mp_load_full_hybrid_gpu_model(tmp_dir, ple_path) or { panic(err) }
	defer {
		m_c48.close()
	}
	_ = m_c48.forward_step(mp_forward_batch(toks[0..4].clone(), mp_make_positions(0, 4), [i32(0)], bt, [i32(0)], 1, true)) or {
		panic(err)
	}
	_ = m_c48.forward_step(mp_forward_batch(toks[4..12].clone(), mp_make_positions(4, 8), [i32(4)], bt, [i32(0)], 1, true)) or {
		panic(err)
	}
	logits_c48 := mp_read_logits_row(m_c48, 0)

	// Path C: sequential 1-by-1 decode across all 12 tokens
	mut m_seq := mp_load_full_hybrid_gpu_model(tmp_dir, ple_path) or { panic(err) }
	defer {
		m_seq.close()
	}
	for t := 0; t < toks.len; t++ {
		_ = m_seq.forward_step(mp_forward_batch([toks[t]], [i32(t)], [i32(t)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
	}
	logits_seq := mp_read_logits_row(m_seq, 0)

	err_c12_c48 := mp_max_abs_diff(logits_c12, logits_c48)
	err_c12_seq := mp_max_abs_diff(logits_c12, logits_seq)
	err_c48_seq := mp_max_abs_diff(logits_c48, logits_seq)

	arg_c12 := mp_argmax(logits_c12)
	arg_c48 := mp_argmax(logits_c48)
	arg_seq := mp_argmax(logits_seq)

	assert arg_c12 == arg_c48, 'chunk(12) argmax=${arg_c12} != chunk(4)+chunk(8) argmax=${arg_c48}'
	assert arg_c12 == arg_seq, 'chunk(12) argmax=${arg_c12} != seq 1-by-1 argmax=${arg_seq}'
	assert err_c12_c48 < f32(5e-2), 'chunk(12) vs chunk(4)+chunk(8) max_err=${err_c12_c48} >= 5e-2'
	assert err_c12_seq < f32(5e-2), 'chunk(12) vs seq 1-by-1 max_err=${err_c12_seq} >= 5e-2'
	assert err_c48_seq < f32(5e-2), 'chunk(4)+chunk(8) vs seq 1-by-1 max_err=${err_c48_seq} >= 5e-2'
}

// ============================================================================
// GPU Proof 3: Milestone Rollback Idempotence Proof (EXACTLY 0 differing bits)
//   save_milestone -> advance 4 decode steps -> restore_milestone -> advance same 4 steps
// ============================================================================

fn test_math_gpu_qwen4_milestone_rollback_idempotence_bit_exact() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	tmp_dir := '/tmp/esv_mp_milestone_${os.getpid()}'
	ple_path := mp_write_tiny_hybrid_checkpoint(tmp_dir) or { panic(err) }
	defer {
		os.rmdir_all(tmp_dir) or {}
	}

	mut m := mp_load_full_hybrid_gpu_model(tmp_dir, ple_path) or { panic(err) }
	defer {
		m.close()
	}

	bt := [i32(0)]
	prefix := [u32(15), 31, 47, 63, 79, 95]
	_ = m.forward_step(mp_forward_batch(prefix, mp_make_positions(0, prefix.len), [i32(0)], bt, [i32(0)], 1, true)) or {
		panic(err)
	}

	// Save milestone (both GDN state AND PLE conv state + hist!)
	gdn_bytes, ple_bytes := m.gdn_milestone_bytes()
	assert gdn_bytes > 0 && ple_bytes > 0
	mut gdn_snap := []u8{len: int(gdn_bytes)}
	mut ple_snap := []u8{len: int(ple_bytes)}
	saved_hist, saved_coarse := m.snapshot_slot_milestone(0, gdn_snap.data, ple_snap.data) or {
		panic(err)
	}

	// Advance 4 decode steps (first pass)
	decode_toks := [u32(111), 127, 143, 159]
	mut pass1_logits := [][]f32{cap: 4}
	for s := 0; s < decode_toks.len; s++ {
		pos := prefix.len + s
		_ = m.forward_step(mp_forward_batch([decode_toks[s]], [i32(pos)], [i32(pos)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
		pass1_logits << mp_read_logits_row(m, 0)
	}

	// Restore milestone back to position prefix.len
	m.restore_slot_milestone(0, gdn_snap.data, ple_snap.data, saved_hist, saved_coarse) or {
		panic(err)
	}

	// Advance the EXACT same 4 decode steps (second pass)
	for s := 0; s < decode_toks.len; s++ {
		pos := prefix.len + s
		_ = m.forward_step(mp_forward_batch([decode_toks[s]], [i32(pos)], [i32(pos)], bt, [i32(0)], 1, false)) or {
			panic(err)
		}
		pass2 := mp_read_logits_row(m, 0)
		diff_bits := mp_count_diff_bits(pass1_logits[s], pass2)
		assert diff_bits == 0, 'milestone rollback drift at decode step ${s}: ${diff_bits} differing bits (max_abs_diff=${mp_max_abs_diff(pass1_logits[s], pass2)})'
	}
}

// ============================================================================
// GPU Proof 4: EmbeddingGemma2 Unit-Norm & Matryoshka Prefix Nesting Proof
//   ||e_d||_2 == 1.0 (within 1e-4) and e_d == normalize(e_768[0..d])
//   for every Matryoshka dim d in {128, 256, 512, 768}
// ============================================================================

fn mp_det_f32(n int, seed int, scale f32) []f32 {
	mut out := []f32{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 17 + seed * 43 + 3) * 0.13720508
		out[i] = f32(math.sin(phase) * 0.65 + math.cos(phase * 1.41421356) * 0.35) * scale
	}
	return out
}

fn mp_l2_norm(v []f32) f64 {
	mut sq := f64(0.0)
	for x in v {
		sq += f64(x) * f64(x)
	}
	return math.sqrt(sq)
}

fn mp_build_eg2_gpu_engine() embed.EmbeddingGemma2Engine {
	pieces := [
		tokenizer.UnigramPiece{ token: '<pad>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<eos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<bos>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '<unk>', score: 0.0 },
		tokenizer.UnigramPiece{ token: '\u2581alpha', score: -1.0 },
		tokenizer.UnigramPiece{ token: '\u2581beta', score: -1.0 },
		tokenizer.UnigramPiece{ token: '\u2581gamma', score: -1.0 },
		tokenizer.UnigramPiece{ token: '\u2581delta', score: -1.0 },
		tokenizer.UnigramPiece{ token: '\u2581matryoshka', score: -1.0 },
		tokenizer.UnigramPiece{ token: '\u2581embedding', score: -1.0 },
	]
	tok := tokenizer.new_unigram_tokenizer_from_pieces(pieces)
	vocab := 16

	mut layers := []embed.Eg2LayerWeights{cap: 2}
	for l := 0; l < 2; l++ {
		hdim := embed.eg2_head_dim(l)
		n_kv := embed.eg2_num_kv_heads(l)
		q_dim := 4 * hdim
		kv_dim := n_kv * hdim
		s := 400 + l * 47
		layers << embed.Eg2LayerWeights{
			input_layernorm:            mp_det_f32(embed.eg2_hidden_size, s + 1, 0.05)
			post_attention_layernorm:   mp_det_f32(embed.eg2_hidden_size, s + 2, 0.05)
			pre_feedforward_layernorm:  mp_det_f32(embed.eg2_hidden_size, s + 3, 0.05)
			post_feedforward_layernorm: mp_det_f32(embed.eg2_hidden_size, s + 4, 0.05)
			q_norm:                     mp_det_f32(hdim, s + 5, 0.05)
			k_norm:                     mp_det_f32(hdim, s + 6, 0.05)
			q_proj:                     mp_det_f32(q_dim * embed.eg2_hidden_size, s + 7, 0.04)
			k_proj:                     mp_det_f32(kv_dim * embed.eg2_hidden_size, s + 8, 0.04)
			v_proj:                     mp_det_f32(kv_dim * embed.eg2_hidden_size, s + 9, 0.04)
			o_proj:                     mp_det_f32(embed.eg2_hidden_size * q_dim, s + 10, 0.04)
			gate_proj:                  mp_det_f32(embed.eg2_intermediate * embed.eg2_hidden_size, s + 11, 0.04)
			up_proj:                    mp_det_f32(embed.eg2_intermediate * embed.eg2_hidden_size, s + 12, 0.04)
			down_proj:                  mp_det_f32(embed.eg2_hidden_size * embed.eg2_intermediate, s + 13, 0.04)
			layer_scalar:               if l == 0 { f32(0.92) } else { f32(1.08) }
		}
	}

	return embed.EmbeddingGemma2Engine{
		model_dir:            'synthetic_mp_eg2'
		tok:                  tok
		embed_tokens:         mp_det_f32(vocab * embed.eg2_hidden_size, 501, 0.14)
		final_norm:           mp_det_f32(embed.eg2_hidden_size, 502, 0.05)
		embedding_projection: mp_det_f32(embed.eg2_embedding_dim * embed.eg2_hidden_size, 503, 0.05)
		layers:               layers
	}
}

fn test_math_gpu_embedding_gemma2_unit_norm_and_matryoshka_nesting() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0

	mut eng := mp_build_eg2_gpu_engine()
	embed.eg2_upload_weights_gpu(mut eng)
	defer {
		eng.free_gpu()
	}
	assert eng.gpu_ready, 'EmbeddingGemma2Engine failed to upload GPU weights'

	// Invariant: EmbeddingGemma-2 24-layer pattern is 5 sliding : 1 full -> [5, 11, 17, 23] == MQA layers.
	assert embed.eg2_full_layers == [5, 11, 17, 23]
	for l := 0; l < embed.eg2_layers; l++ {
		assert embed.eg2_is_full_attention(l) == embed.eg2_is_mqa(l), 'layer ${l}: full_attention != mqa'
		assert embed.eg2_is_full_attention(l) == (l % 6 == 5), 'layer ${l}: expected 5 sliding : 1 full'
	}

	texts := [
		'alpha beta gamma',
		'matryoshka embedding delta',
		'alpha delta embedding',
	]
	mrl_dims := [128, 256, 512, 768]

	for mode in ['mean', 'last'] {
		eng.pooling_mode = mode
		emb_768 := eng.encode_embeddings(texts, 768) or { panic(err) }
		assert emb_768.len == texts.len

		for d in mrl_dims {
			emb_d := eng.encode_embeddings(texts, d) or { panic(err) }
			assert emb_d.len == texts.len
			for b := 0; b < texts.len; b++ {
				v := emb_d[b]
				assert v.len == d, 'mode=${mode} text[${b}] dim=${d}: got len=${v.len}'
				for x in v {
					assert !math.is_nan(f64(x)) && !math.is_inf(f64(x), 0)
				}
				// Unit-norm proof: | ||e_d||_2 - 1.0 | < 1e-4
				norm_d := mp_l2_norm(v)
				assert math.abs(norm_d - 1.0) < 1e-4, 'mode=${mode} text[${b}] dim=${d}: ||e_d||_2=${norm_d} != 1.0'

				// Matryoshka prefix nesting proof: e_d == e_768[0..d] / ||e_768[0..d]||_2
				prefix := emb_768[b][..d]
				pnorm := mp_l2_norm(prefix)
				assert pnorm > 1e-6, 'mode=${mode} text[${b}] dim=${d}: degenerate prefix norm=${pnorm}'
				mut max_nest_err := f64(0.0)
				for i := 0; i < d; i++ {
					expected := f64(prefix[i]) / pnorm
					err := math.abs(f64(v[i]) - expected)
					if err > max_nest_err {
						max_nest_err = err
					}
				}
				assert max_nest_err < 1e-4, 'mode=${mode} text[${b}] dim=${d}: Matryoshka prefix nesting max_err=${max_nest_err} >= 1e-4'
			}
		}
	}
}
