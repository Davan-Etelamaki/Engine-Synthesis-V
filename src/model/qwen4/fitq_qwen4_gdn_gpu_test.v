module qwen4

// Scope: FITQ model load through the real Qwen4Exp loader and GDN f32 bands.
// Targets: fitq_preload_weights, build_qwen4_exp, Qwen4ExpModel.load_weights, load_widened_f32 on FITQ.
// Invariants: exact FITQ records retain dtype/precision, GDN dt_bias/A_log reach GPU f32 bands unchanged.

import config
import crypto.sha256
import cuda
import model.adapters
import loader.manifest as loader_manifest
import loader.runtime
import math
import os

struct FqGdnTensor {
	name  string
	dtype string
	shape []i64
	data  []u8
}

fn fq_det_f16_weights(n int, seed int, scale f32, bias f32) []u16 {
	mut out := []u16{len: n}
	for i := 0; i < n; i++ {
		phase := f64(i * 13 + seed * 37 + 1) * 0.17320508
		v := f32(math.sin(phase) * 0.6 + math.cos(phase * 1.6180339) * 0.4) * scale + bias
		out[i] = adapters.f32_to_f16_bits(v)
	}
	return out
}

fn fq_f16_bytes(vals []u16) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		out[i * 2] = u8(v & 0xff)
		out[i * 2 + 1] = u8((v >> 8) & 0xff)
	}
	return out
}

fn fq_bf16_bytes(vals []f32) []u8 {
	mut out := []u8{len: vals.len * 2}
	for i, v in vals {
		bits := math.f32_bits(v)
		bf := u16(bits >> 16)
		out[i * 2] = u8(bf & 0xff)
		out[i * 2 + 1] = u8((bf >> 8) & 0xff)
	}
	return out
}

fn fq_add_f16_synth(mut ts []FqGdnTensor, base string, in_dim int, out_dim int, seed int) {
	ts << FqGdnTensor{
		name:  base
		dtype: 'F16'
		shape: [i64(out_dim), i64(in_dim)]
		data:  fq_f16_bytes(fq_det_f16_weights(out_dim * in_dim, seed, 0.04, 0.0))
	}
}

fn fq_tensor_json(s FqGdnTensor, off u64) string {
	mut sh := []string{}
	for d in s.shape {
		sh << '${d}'
	}
	return '{"dtype":"${s.dtype}","kind":"exact","layer":-1,"parts":{"data":[${off},${s.data.len}]},"role":"weight","shape":[${sh.join(',')}]}'
}

fn fq_write_exact_fitq(path string, names_json string, meta_extra string, specs []FqGdnTensor) ! {
	mut payload := []u8{}
	mut ent := []string{}
	mut ts_ent := []string{}
	mut ordered := specs.clone()
	ordered.sort(a.name < b.name)
	for s in ordered {
		if payload.len > 0 {
			pad := (64 - payload.len % 64) % 64
			for _ in 0 .. pad {
				payload << u8(0)
			}
		}
		off := u64(payload.len)
		payload << s.data
		ent << '"${s.name}":${fq_tensor_json(s, off)}'
		ts_ent << '"${s.name}":"${sha256.sum(s.data).hex()}"'
	}
	tensors_json := '{' + ent.join(',') + '}'
	ts_json := '{' + ts_ent.join(',') + '}'
	weights_sha := sha256.sum('{"tensor_sha256":${ts_json},"tensors":${tensors_json}}'.bytes()).hex()
	mut sig_buf := []string{len: 64, init: '0'}
	sig_placeholder := sig_buf.join('')
	text := '{"format":"FITQ","meta":{"names":${names_json},${meta_extra}"partial":null,"signature":"${sig_placeholder}","snapshot":"1.0","tensor_sha256":${ts_json},"weights_sha256":"${weights_sha}"},"tensors":${tensors_json},"version":1}'
	pad := (64 - (16 + text.len) % 64) % 64
	sig := sha256.sum(text.bytes()).hex()
	idx := text.index('"signature":"') or { return error('signature placeholder missing') }
	final_hdr := text[..idx + '"signature":"'.len] + sig + text[idx + '"signature":"'.len + 64..] + ' '.repeat(pad)
	mut out := []u8{}
	out << 'FITQ'.bytes()
	out << [u8(1), 0, 0, 0]
	hl := u64(final_hdr.len)
	for i in 0 .. 8 {
		out << u8((hl >> (i * 8)) & 0xff)
	}
	out << final_hdr.bytes()
	out << payload
	os.write_file(path, out.bytestr()) or { return error('write ${path}: ${err}') }
}

fn fq_bf16_round(v f32) f32 {
	bits := math.f32_bits(v)
	bf := bits >> 16
	rb := u32(bf) << 16
	return math.f32_from_bits(rb)
}

fn test_fitq_qwen4_real_load_gdn_f32_bands_gpu() {
	assert cuda.is_cuda_enabled() && cuda.device_count() > 0
	tmp := os.join_path(os.temp_dir(), 'es_fitq_qwen4_${os.getpid()}')
	os.mkdir_all(tmp) or { panic(err) }
	defer {
		os.rmdir_all(tmp) or {}
	}
	fq_build_hybrid_fitq_checkpoint(tmp) or { panic(err) }
	manifest := runtime.load_model_manifest(tmp) or { panic(err) }
	assert loader_manifest.fitq_manifest_is_fitq(&manifest)
	cfg := config.RuntimeConfig{
		page_size:              16
		max_batch_size:         1
		contexts:               1
		max_seq_len:            64
		hc_int8:                false
		graph_buckets:          []
		gr_coop_enabled:        false
		lm_head_screen_enabled: false
		draft_lm_32k_enabled:   false
	}
	mut m := build_qwen4_exp(cfg, manifest, 4.0) or { panic(err) }
	defer {
		m.close()
	}
	loaded := m.load_weights(false) or { panic(err) }
	assert loaded > 0
	// Real GDN load path consumed exact FITQ BF16 dt_bias/A_log via load_widened_f32.
	mut dt_got := []f32{len: 4}
	mut al_got := []f32{len: 4}
	assert cuda.memcpy_sync(dt_got.data, m.gdn_bufs.dt_bias_f32, u64(4) * 4, cuda.cuda_memcpy_device_to_host) == 0
	assert cuda.memcpy_sync(al_got.data, m.gdn_bufs.a_log_f32, u64(4) * 4, cuda.cuda_memcpy_device_to_host) == 0
	dt_exp := [fq_bf16_round(f32(-0.4)), fq_bf16_round(f32(-0.2)), fq_bf16_round(f32(-0.1)), fq_bf16_round(f32(0.05))]
	al_exp := [fq_bf16_round(f32(-1.4)), fq_bf16_round(f32(-1.1)), fq_bf16_round(f32(-0.9)), fq_bf16_round(f32(-0.7))]
	for i in 0 .. 4 {
		assert dt_got[i] == dt_exp[i], 'dt_bias[${i}] ${dt_got[i]} != ${dt_exp[i]}'
		assert al_got[i] == al_exp[i], 'A_log[${i}] ${al_got[i]} != ${al_exp[i]}'
	}
}
fn fq_build_hybrid_fitq_checkpoint(dir string) ! {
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
  "ple_layer_ids": [],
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

	mut ts := []FqGdnTensor{}
	ts << FqGdnTensor{ name: 'model.language_model.embed_tokens.weight', dtype: 'F16', shape: [i64(vocab), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(vocab * hidden, 1, 0.20, 0.0)) }
	ts << FqGdnTensor{ name: 'lm_head.weight', dtype: 'F16', shape: [i64(vocab), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(vocab * hidden, 2, 0.12, 0.0)) }
	ts << FqGdnTensor{ name: 'model.language_model.norm.weight', dtype: 'F16', shape: [i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(hidden, 3, 0.05, 1.0)) }
	ts << FqGdnTensor{ name: 'model.language_model.final_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 4, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: 'model.language_model.final_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_lr * k_hc, 5, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: 'model.language_model.final_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * hc_lr, 6, 0.05, 0.0)) }

	// Layer 0: GDN + HC + EXL3 MoE + Shared Expert
	l0 := 'model.language_model.layers.0'
	ts << FqGdnTensor{ name: '${l0}.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 10, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_lr * k_hc, 11, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * hc_lr, 12, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_mult * k_hc, 13, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.mlp_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 14, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.mlp_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_lr * k_hc, 15, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.mlp_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * hc_lr, 16, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.mlp_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_mult * k_hc, 17, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.in_proj_qkv.weight', dtype: 'F16', shape: [i64(qkv_dim), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(qkv_dim * hidden, 18, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.in_proj_z.weight', dtype: 'F16', shape: [i64(z_dim), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(z_dim * hidden, 19, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.in_proj_a.weight', dtype: 'F16', shape: [i64(gdn_vh), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(gdn_vh * hidden, 20, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.in_proj_b.weight', dtype: 'F16', shape: [i64(gdn_vh), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(gdn_vh * hidden, 21, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.conv1d.weight', dtype: 'F16', shape: [i64(qkv_dim), i64(4)], data: fq_f16_bytes(fq_det_f16_weights(qkv_dim * 4, 22, 0.12, 0.04)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.dt_bias', dtype: 'BF16', shape: [i64(gdn_vh)], data: fq_bf16_bytes([f32(-0.4), f32(-0.2), f32(-0.1), f32(0.05)]) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.A_log', dtype: 'BF16', shape: [i64(gdn_vh)], data: fq_bf16_bytes([f32(-1.4), f32(-1.1), f32(-0.9), f32(-0.7)]) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.norm.weight', dtype: 'F16', shape: [i64(z_dim)], data: fq_f16_bytes(fq_det_f16_weights(z_dim, 23, 0.05, 1.0)) }
	ts << FqGdnTensor{ name: '${l0}.linear_attn.out_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(z_dim)], data: fq_f16_bytes(fq_det_f16_weights(hidden * z_dim, 24, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.mlp.gate.weight', dtype: 'F16', shape: [i64(2), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(2 * hidden, 25, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l0}.mlp.shared_expert_gate.weight', dtype: 'F16', shape: [i64(1), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(hidden, 26, 0.05, 0.0)) }
	fq_add_f16_synth(mut ts, '${l0}.mlp.experts.0.gate_proj', hidden, moe_inter, 100)
	fq_add_f16_synth(mut ts, '${l0}.mlp.experts.0.up_proj', hidden, moe_inter, 105)
	fq_add_f16_synth(mut ts, '${l0}.mlp.experts.0.down_proj', moe_inter, hidden, 110)
	fq_add_f16_synth(mut ts, '${l0}.mlp.experts.1.gate_proj', hidden, moe_inter, 115)
	fq_add_f16_synth(mut ts, '${l0}.mlp.experts.1.up_proj', hidden, moe_inter, 120)
	fq_add_f16_synth(mut ts, '${l0}.mlp.experts.1.down_proj', moe_inter, hidden, 125)
	fq_add_f16_synth(mut ts, '${l0}.mlp.shared_expert.gate_proj', hidden, moe_inter, 130)
	fq_add_f16_synth(mut ts, '${l0}.mlp.shared_expert.up_proj', hidden, moe_inter, 135)
	fq_add_f16_synth(mut ts, '${l0}.mlp.shared_expert.down_proj', moe_inter, hidden, 140)

	// Layer 1: QSA + HC + PLE + EXL3 MoE + Shared Expert
	l1 := 'model.language_model.layers.1'
	ts << FqGdnTensor{ name: '${l1}.attn_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 30, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.attn_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_lr * k_hc, 31, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.attn_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * hc_lr, 32, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.attn_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_mult * k_hc, 33, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.mlp_hyper_connection.hc_norm.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 34, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.mlp_hyper_connection.input_mix_weight_down.weight', dtype: 'F16', shape: [i64(hc_lr), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_lr * k_hc, 35, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.mlp_hyper_connection.input_mix_weight_up.weight', dtype: 'F16', shape: [i64(k_hc), i64(hc_lr)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * hc_lr, 36, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.mlp_hyper_connection.block_inject_weight.weight', dtype: 'F16', shape: [i64(hc_mult), i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(hc_mult * k_hc, 37, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.self_attn.q_proj.weight', dtype: 'F16', shape: [i64(q_dim), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(q_dim * hidden, 38, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.self_attn.k_proj.weight', dtype: 'F16', shape: [i64(kv_dim), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(kv_dim * hidden, 39, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.self_attn.v_proj.weight', dtype: 'F16', shape: [i64(kv_dim), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(kv_dim * hidden, 40, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.self_attn.o_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(q_dim)], data: fq_f16_bytes(fq_det_f16_weights(hidden * q_dim, 41, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.self_attn.q_norm.weight', dtype: 'F16', shape: [i64(64)], data: fq_f16_bytes(fq_det_f16_weights(64, 42, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.self_attn.k_norm.weight', dtype: 'F16', shape: [i64(64)], data: fq_f16_bytes(fq_det_f16_weights(64, 43, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.ple.key_proj.weight', dtype: 'F16', shape: [i64(k_hc), i64(ple_dim)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * ple_dim, 44, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.ple.value_proj.weight', dtype: 'F16', shape: [i64(hidden), i64(ple_dim)], data: fq_f16_bytes(fq_det_f16_weights(hidden * ple_dim, 45, 0.06, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.ple.norm_key.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 46, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.ple.norm_query.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 47, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.ple.norm_conv.weight', dtype: 'F16', shape: [i64(k_hc)], data: fq_f16_bytes(fq_det_f16_weights(k_hc, 48, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.ple.conv1d.weight', dtype: 'F16', shape: [i64(k_hc), i64(4)], data: fq_f16_bytes(fq_det_f16_weights(k_hc * 4, 49, 0.10, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.mlp.gate.weight', dtype: 'F16', shape: [i64(2), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(2 * hidden, 50, 0.05, 0.0)) }
	ts << FqGdnTensor{ name: '${l1}.mlp.shared_expert_gate.weight', dtype: 'F16', shape: [i64(1), i64(hidden)], data: fq_f16_bytes(fq_det_f16_weights(hidden, 51, 0.05, 0.0)) }
	fq_add_f16_synth(mut ts, '${l1}.mlp.experts.0.gate_proj', hidden, moe_inter, 200)
	fq_add_f16_synth(mut ts, '${l1}.mlp.experts.0.up_proj', hidden, moe_inter, 205)
	fq_add_f16_synth(mut ts, '${l1}.mlp.experts.0.down_proj', moe_inter, hidden, 210)
	fq_add_f16_synth(mut ts, '${l1}.mlp.experts.1.gate_proj', hidden, moe_inter, 215)
	fq_add_f16_synth(mut ts, '${l1}.mlp.experts.1.up_proj', hidden, moe_inter, 220)
	fq_add_f16_synth(mut ts, '${l1}.mlp.experts.1.down_proj', moe_inter, hidden, 225)
	fq_add_f16_synth(mut ts, '${l1}.mlp.shared_expert.gate_proj', hidden, moe_inter, 230)
	fq_add_f16_synth(mut ts, '${l1}.mlp.shared_expert.up_proj', hidden, moe_inter, 235)
	fq_add_f16_synth(mut ts, '${l1}.mlp.shared_expert.down_proj', moe_inter, hidden, 240)


	// Provenance: bind config/tokenizer/stats sidecars by size+sha256.
	os.write_file(os.join_path(dir, 'tokenizer.json'), '{}')!
	os.write_file(os.join_path(dir, 'tokenizer_config.json'), '{}')!
	os.write_file(os.join_path(dir, 'fitq_stats.json'), '{"stats":{}}')!
	mut sf := []string{}
	for fname in ['config.json', 'tokenizer.json', 'tokenizer_config.json', 'fitq_stats.json'] {
		raw := os.read_file(os.join_path(dir, fname))!
		sf << '"${fname}":{"bytes":${raw.len},"sha256":"${sha256.sum(raw.bytes()).hex()}"}'
	}
	meta_extra := '"model":{"model_type":"qwen4_exp","config_sha256":"${sha256.sum(cfg_txt.bytes()).hex()}"},"source_files":{${sf.join(',')}},'
	fq_write_exact_fitq(os.join_path(dir, 'model.fitq'), '{"embedding":"model.language_model.embed_tokens.weight","experts":"mlp.experts","head":"lm_head.weight","layers":"model.language_model.layers."}', meta_extra, ts)!
}
